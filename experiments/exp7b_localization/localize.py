"""Experiment 7b extension: patch localization on hash-verified external meshes."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP))
from exp7b_equivariance_showdown import build_vit_tiny_p8_wm, norm_u8_chw

TASKS = ("thin_wall", "unsupported_span")
MODELS = ("position", "pixels_edges", "untrained", "orbit", "morph_patch", "dino")
# None of the 20 calibration assets is an animal or character.
FIGURES = {
    "common3d_" + n + ".obj"
    for n in (
        "alligator",
        "beetle",
        "cheburashka",
        "cow",
        "homer",
        "spot",
        "suzanne",
        "woody",
    )
} | {"trimesh_rabbit.obj", "trimesh_duck.glb", "trimesh_monkey.glb"}
# Exclude source variants of the plain cube already in calibration, even with
# different triangulation, texturing or vertex colors. Keep shaped test cubes.
CUBE_ALIASES = {
    "trimesh_" + n
    for n in (
        "cube.glb",
        "cubevc.glb",
        "box.stl",
        "boxtextured.glb",
        "boxinterleaved.glb",
        "7_8ths_cube.stl",
    )
}
CALIBRATION = {p.name for p in (EXP / "data/real_meshes_pool").iterdir() if p.is_file()}


def model_for(name, device):
    if name == "dino":
        from cleanjepa.models.dinov2 import DINOV2_REVISION

        repo = Path(torch.hub.get_dir()) / "facebookresearch_dinov2_main"
        if repo.exists():
            net = torch.hub.load(
                str(repo), "dinov2_vits14", source="local", pretrained=False
            )
            weights = (
                Path(torch.hub.get_dir()) / "checkpoints/dinov2_vits14_pretrain.pth"
            )
            net.load_state_dict(
                torch.load(weights, map_location="cpu", weights_only=True)
            )
        else:
            net = torch.hub.load(
                f"facebookresearch/dinov2:{DINOV2_REVISION}", "dinov2_vits14"
            )
        return net.eval().to(device)
    if name in ("untrained", "orbit", "morph_patch"):
        wm = build_vit_tiny_p8_wm(seed=42)
        if name != "untrained":
            fname = (
                "model_a_static_orbit.pt"
                if name == "orbit"
                else "model_b_morph_patch.pt"
            )
            ckpt = torch.load(
                EXP / "results/exp7b_equivariance_showdown/checkpoints" / fname,
                map_location="cpu",
                weights_only=False,
            )
            wm.load_state_dict(ckpt["state_dict"])
        return wm.encoder.eval().to(device)
    return None


def patches(x):
    return (
        x.reshape(-1, 16, 8, 16, 8).transpose(0, 1, 3, 2, 4).reshape(len(x), 256, 8, 8)
    )


@torch.inference_mode()
def features(name, net, rgb, device):
    if name in ("pixels_edges", "position"):
        y, x = np.indices((16, 16), dtype=np.float32)
        xy = np.stack(
            (x / 15, y / 15, ((x - 7.5) / 7.5) ** 2, ((y - 7.5) / 7.5) ** 2), axis=-1
        ).reshape(1, 256, 4)
        xy = np.broadcast_to(xy, (len(rgb), 256, 4))
        if name == "position":
            return xy
        gray = rgb.astype(np.float32).mean(-1) / 255.0
        dy, dx = np.gradient(gray, axis=(1, 2))
        # Raw subpatches and unsigned gradient summaries from the same 128px frame.
        raw = (
            patches(gray).reshape(-1, 256, 4, 2, 4, 2).mean((3, 5)).reshape(-1, 256, 16)
        )
        return np.concatenate(
            (
                xy,
                raw,
                np.abs(patches(dx)).mean((2, 3))[..., None],
                np.abs(patches(dy)).mean((2, 3))[..., None],
                patches(gray).std((2, 3))[..., None],
            ),
            axis=-1,
        )
    x = norm_u8_chw(rgb.copy(), device)
    if name == "dino":
        x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
        z = net.forward_features(x)["x_norm_patchtokens"]
    else:
        z = net(x, return_tokens="patches", pool=1)
    assert z.shape[:2] == (len(rgb), 256)
    return z.cpu().numpy()


def fit_head(x, y):
    # Class-balanced ridge, fixed penalty. Only visible calibration tokens.
    x = x.astype(np.float64)
    mu = x.mean(0)
    sd = np.maximum(x.std(0), max(np.median(x.std(0)) * 0.05, 1e-4))
    x = (x - mu) / sd
    coefs = []
    for task in range(2):
        labels = y[:, task]
        assert 0 < labels.sum() < len(labels)
        w = np.where(labels, 0.5 / labels.sum(), 0.5 / (~labels).sum())
        xmu = w @ x
        centered = x - xmu
        cov = (centered.T * w) @ centered
        cov.flat[:: len(cov) + 1] += 0.1
        weights = np.linalg.solve(cov, centered.T @ (w * (labels - 0.5)))
        coefs.append((weights / sd, 0.5 - xmu @ weights - (mu / sd) @ weights))
    return np.stack([v[0] for v in coefs], 1), np.array([v[1] for v in coefs])


def patch_targets(mask):
    n = len(mask)
    sums = np.stack(
        [patches((mask & bit) > 0).sum((2, 3)) for bit in (1, 2, 4)], axis=-1
    )
    eligible = sums[:, :, 0] >= 4
    positive = (10 * sums[:, :, 1:] >= sums[:, :, :1]) & (sums[:, :, 1:] > 0)
    assert positive.shape == (n, 256, 2)
    return eligible, positive


def score_models(work, out, models, device):
    records = json.loads((work / "records.json").read_text())
    rgb = np.memmap(
        work / "rgb.bin", dtype=np.uint8, mode="r", shape=(len(records), 128, 128, 3)
    )
    mask = np.memmap(
        work / "labels.bin", dtype=np.uint8, mode="r", shape=(len(records), 128, 128)
    )
    eligible, positive = patch_targets(mask)
    tr = np.array([i for i, r in enumerate(records) if r["name"] in CALIBRATION])
    for name in models:
        model = model_for(name, device)
        xx = []
        yy = []
        for j in range(0, len(tr), 24):
            ii = tr[j : j + 24]
            xx.append(features(name, model, rgb[ii], device)[eligible[ii]])
            yy.append(positive[ii][eligible[ii]])
        w, b = fit_head(np.concatenate(xx), np.concatenate(yy))
        scores = []
        for j in range(0, len(records), 24):
            z = features(name, model, rgb[j : j + 24], device)
            scores.append((z @ w + b).astype(np.float32))
        pred = np.concatenate(scores)
        assert np.isfinite(pred).all()
        np.savez_compressed(work / (name + "_scores.npz"), pred=pred, weights=w, bias=b)
        del model
        print(name, "complete", flush=True)


def average_precision(y, s):
    # Tied scores share their precision. This returns prevalence for a constant map.
    order = np.argsort(-s, kind="stable")
    y = y[order]
    s = s[order]
    ends = np.r_[np.flatnonzero(s[:-1] != s[1:]), len(s) - 1]
    tp = np.cumsum(y)[ends]
    return float((np.diff(np.r_[0, tp]) * (tp / (ends + 1))).sum() / tp[-1])


def family_cluster(name):
    # Paired bootstrap unit. Keep recognizably related variants together.
    for cluster, substr in {
        "suzanne": ("suzanne", "monkey"),
        "fandisk": ("fandisk",),
        "icosphere": ("ico4",),
        "prusa-a": ("prusa_test_a.", "prusa_test_a_"),
        "concave_cube": ("cube_with_concave_hole",),
        "delta": ("deltacomb_dc",),
        "dagoma": ("cura_dagoma_",),
        "hellbot": ("cura_hellbot_",),
    }.items():
        if any(x in name for x in substr):
            return cluster
    return name


def summarize(work, out):
    records = json.loads((work / "records.json").read_text())
    rgb = np.memmap(
        work / "rgb.bin", dtype=np.uint8, mode="r", shape=(len(records), 128, 128, 3)
    )
    mask = np.memmap(
        work / "labels.bin", dtype=np.uint8, mode="r", shape=(len(records), 128, 128)
    )
    eligible, positive = patch_targets(mask)
    # Disallow any external file with an identical complete set of rendered views
    # to a calibration file (can occur across differently serialized meshes).
    import hashlib

    names = np.array([r["name"] for r in records])
    signatures = {
        n: hashlib.sha256(rgb[names == n].tobytes()).hexdigest() for n in set(names)
    }
    excluded = sorted(
        n
        for n in set(names) - CALIBRATION
        if n in CUBE_ALIASES or signatures[n] in {signatures[t] for t in CALIBRATION}
    )
    ext = sorted(set(names) - CALIBRATION - set(excluded))
    scores = {m: np.load(work / (m + "_scores.npz"))["pred"] for m in MODELS}
    by_part = {}
    for n in ext:
        part_scores = {}
        for ti, t in enumerate(TASKS):
            vals = {m: [] for m in MODELS}
            prev = []
            random_ap = []
            hits = {m: [] for m in MODELS}
            views = np.flatnonzero(names == n)
            for vi in views:
                elig = eligible[vi]
                yy = positive[vi, :, ti][elig]
                if not yy.any() or yy.all():
                    continue
                prev.append(yy.mean())
                k, n_tokens = yy.sum(), len(yy)
                harmonic_mean = (1.0 / np.arange(1, n_tokens + 1)).mean()
                random_ap.append(
                    harmonic_mean + (k - 1) / (n_tokens - 1) * (1 - harmonic_mean)
                )
                for m, pp in scores.items():
                    ss = pp[vi, :, ti][elig]
                    vals[m].append(average_precision(yy, ss))
                    hits[m].append(yy[ss == ss.max()].mean())
            part_scores[t] = {
                "mixed_views": len(prev),
                "audit_positive_views": sum(
                    records[v]["thin_faces" if ti == 0 else "bridge_faces"] > 0
                    for v in views
                ),
                "visible_positive_views": int(
                    (positive[views, :, ti] & eligible[views]).any(1).sum()
                ),
                "chance": np.mean(prev).item() if prev else None,
                "random_ap": float(np.mean(random_ap)) if prev else None,
                "ap": {m: float(np.mean(vals[m])) for m in MODELS} if prev else {},
                "pointing": {m: float(np.mean(hits[m])) for m in MODELS}
                if prev
                else {},
            }
        by_part[n] = part_scores
    groups = {"external": ext, "held_out_figures": sorted(FIGURES)}
    summary = {}
    for g, ns in groups.items():
        assert set(ns) <= set(ext)
        tested = np.isin(names, ns)
        rows = {}
        for ti, t in enumerate(TASKS):
            part = [n for n in ns if by_part[n][t]["mixed_views"]]
            if not part:
                rows[t] = {"positive_meshes": 0}
                continue
            rid = np.flatnonzero(tested)
            fg = eligible[rid]
            ys = positive[rid, :, ti][fg]
            clusters = sorted({family_cluster(n) for n in part})
            unit = np.array([clusters.index(family_cluster(n)) for n in part])
            # Resample clusters with replacement, retaining every member's original weight.
            rng = np.random.default_rng(73016)
            counts = np.stack(
                [
                    np.bincount(r, minlength=len(clusters))
                    for r in rng.integers(len(clusters), size=(2000, len(clusters)))
                ]
            )[:, unit]
            model_metrics = {}
            for m in MODELS:
                ap = np.array([by_part[n][t]["ap"][m] for n in part])
                ref = np.array([by_part[n][t]["ap"]["pixels_edges"] for n in part])
                orbit = np.array([by_part[n][t]["ap"]["orbit"] for n in part])
                dino = np.array([by_part[n][t]["ap"]["dino"] for n in part])

                def ci(v, cluster_counts):
                    return np.percentile(
                        (cluster_counts @ v) / cluster_counts.sum(1), [2.5, 97.5]
                    ).tolist()

                model_metrics[m] = {
                    "mesh_macro_ap": ap.mean(),
                    "ap_ci95": ci(ap, counts),
                    "paired_ap_minus_pixels_ci95": ci(ap - ref, counts),
                    "paired_ap_minus_orbit_ci95": ci(ap - orbit, counts),
                    "paired_ap_minus_dino_ci95": ci(ap - dino, counts),
                    "pointing": float(
                        np.mean([by_part[n][t]["pointing"][m] for n in part])
                    ),
                    "pooled_ap": average_precision(ys, scores[m][rid, :, ti][fg]),
                }
            rows[t] = {
                "positive_meshes": len(part),
                "meshes": len(ns),
                "bootstrap_clusters": len(clusters),
                "mixed_views": sum(by_part[n][t]["mixed_views"] for n in ns),
                "visible_positive_views": sum(
                    by_part[n][t]["visible_positive_views"] for n in ns
                ),
                "audit_positive_views": sum(
                    by_part[n][t]["audit_positive_views"] for n in ns
                ),
                "foreground_tokens": int(ys.size),
                "positive_tokens": int(ys.sum()),
                "pooled_prevalence": float(ys.mean()),
                "mean_view_prevalence": float(
                    np.mean([by_part[n][t]["chance"] for n in part])
                ),
                "random_ranking_macro_ap": float(
                    np.mean([by_part[n][t]["random_ap"] for n in part])
                ),
                "models": model_metrics,
            }
        summary[g] = rows
    # Verify the mesh/pose audit independent of any visibility or patch threshold.
    prior = json.loads(
        (EXP / "results/exp8_rung3/real_stl_audit_v2_224/manifest.json").read_text()
    )
    prior_flags = {
        (r["filename"], r["scale_mm"], r["orientation"]): (
            r["thin_wall_flag"],
            r["bridge_flag"],
        )
        for r in prior["entries"]
    }
    poses = ("upright_0", "side_x90", "side_y90", "inverted_180")
    disagreements = []
    for r in records:
        if r["camera"] != 0:
            continue
        key = (r["name"], r["size_mm"], poses[r["pose"]])
        actual = (r["thin_faces"] > 0, r["bridge_faces"] > 0)
        if prior_flags[key] != actual:
            disagreements.append(
                {"key": key, "original": prior_flags[key], "face_flags": actual}
            )
    assert len(prior_flags) * 3 == len(records)
    out.mkdir(exist_ok=True, parents=True)
    readouts = {}
    for model_name in MODELS:
        with np.load(work / (model_name + "_scores.npz")) as model_data:
            for key in ("weights", "bias"):
                readouts[f"{model_name}_{key}"] = model_data[key]
    np.savez_compressed(out / "frozen_readouts.npz", **readouts)
    # Preserve every eligible held-out token, including defect-free views, for re-scoring.
    view, token = np.nonzero(eligible & np.isin(names, ext)[:, None])
    np.savez_compressed(
        out / "heldout_patch_scores.npz",
        view=view.astype(np.uint16),
        token=token.astype(np.uint8),
        targets=positive[view, token],
        scores=np.stack([scores[m][view, token] for m in MODELS], axis=-1),
        models=np.array(MODELS),
        tasks=np.array(TASKS),
        mesh_by_view=names,
        camera_by_view=np.array([r["camera"] for r in records], dtype=np.uint8),
        pose_by_view=np.array([r["pose"] for r in records], dtype=np.uint8),
        size_mm_by_view=np.array([r["size_mm"] for r in records], dtype=np.uint8),
    )
    (out / "results.json").write_text(
        json.dumps(
            {
                "calibration": sorted(CALIBRATION),
                "original_audit_configs": len(prior_flags),
                "original_audit_flag_disagreements": disagreements,
                "excluded": excluded,
                "groups": groups,
                "metrics": summary,
                "by_mesh": by_part,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    for g, rows in summary.items():
        for t, r in rows.items():
            print(
                g,
                t,
                r["positive_meshes"],
                {
                    m: round(k["mesh_macro_ap"], 3)
                    for m, k in r.get("models", {}).items()
                },
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["score", "summarize"])
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    a = p.parse_args()
    if a.stage == "score":
        score_models(a.work, a.out, a.models, torch.device(a.device))
    else:
        summarize(a.work, a.out)
