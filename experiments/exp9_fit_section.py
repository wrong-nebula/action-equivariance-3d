"""Experiment 9. Matched section-resolution and fit-constrained repair experiments."""

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import exp8_rung3_adapt_and_repair as e8
from exp7b_equivariance_showdown import load_dinov2_small

EXP = Path(__file__).resolve().parent
BASE = EXP / "results/exp8_rung3"
BIN = EXP.parents[1] / "target/release/forma-jepa"
DEVICE = torch.device("cuda")
METHODS = ("random_mutation", "forma_dfm_tiny", "dinov2_forma_jepa")


def roc_auc_score(labels, scores):
    """Pairwise ranking probability, awarding half credit for tied scores."""
    positive = scores[labels]
    negative = np.sort(scores[~labels])
    lo = np.searchsorted(negative, positive, side="left")
    hi = np.searchsorted(negative, positive, side="right")
    return float(np.mean((lo + hi) / (2 * len(negative))))


def read(path):
    return json.loads(path.read_text())


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def student():
    model = e8.build_vit_tiny_p8_wm()
    e8.configure_tiny_224(model)
    ckpt = torch.load(
        BASE / "checkpoints/forma_dfm_tiny_distilled.pt",
        map_location="cpu",
        weights_only=True,
    )
    model.load_state_dict(ckpt["state_dict"])
    return model.to(DEVICE).eval()


def extract(model, pixels, tiny):
    fn = e8.extract_vit_pmm_from_224 if tiny else e8.extract_dino_pmm_from_224
    return fn(model, pixels, DEVICE, use_fp16=True)


def fit_probe(features, labels, regularization):
    bank = e8.LinearProbeBank(
        features.mean(0, keepdims=True), features.std(0, keepdims=True) + 1e-6
    )
    x = torch.from_numpy((features - bank.mu) / bank.sd).to(DEVICE)
    for name, y in labels.items():
        positives = int(y.sum())
        pos_weight = min((len(y) - positives) / positives, 8.0)
        w, b = e8._fit_l2_logistic_torch(
            x,
            torch.from_numpy(y.astype(np.float32)).to(DEVICE),
            regularization[name],
            pos_weight,
        )
        bank.weights[name] = (w.cpu().numpy(), b.item())
    return bank


def regularization(model):
    checks = read(BASE / "exp8_rung3_results.json")["showdown"]["models"][model][
        "per_check"
    ]
    return {k: row["best_C"] for k, row in checks.items()}


def fit_signature(req):
    """Nominal mating features; AABB faces are measured on the rebuilt solid separately."""
    f, v = req["family_id"], req["variant"]
    a, b, c, d = req["p"]
    wall = 0.44 * 13.6**b
    if f == 0:
        w = 26 + 40 * a
        depth = w * (0.84 if v & 1 == 0 else 1.0)
        bore = 2.8 + (max(3.5, min(w, depth) * 0.25) - 2.8) * c
        return {
            "bore_diameter": 2 * bore,
            "bore_x": 0.18 * w if v & 2 else 0.0,
            "boss_diameter": 2 * min(bore + 3 + 5 * b, 0.42 * depth),
            "mount_plate": max(0.45, wall),
        }
    if f == 1:
        return {
            "mount_width": 24 + 32 * a,
            "mount_depth": 20 + 30 * (a if v & 1 == 0 else 0.85 * a + 0.15),
            "upright_height": 18 + 38 * d,
        }
    if f == 2:
        w, depth, h = 26 + 36 * a, 22 + 32 * (0.85 * a + 0.15 * (v & 1)), 14 + 30 * d
        t = min(max(0.45, min(5.5, wall)), 0.24 * min(w, depth))
        iw = w - 2 * t
        return {
            "cavity_width": iw,
            "cavity_depth": depth - 2 * t,
            "floor": t,
            "port_width": 4 + (max(5.0, iw * 0.82) - 4) * (c - 0.15) / 0.85
            if c > 0.15
            else 0.0,
            "port_height": max(2.5, min(max(4.0, h * (0.28 + 0.24 * d)), h - 2.2 * t))
            if c > 0.15
            else 0.0,
        }
    if f == 3:
        if v & 1:
            ro = 11 + 18 * a
            return {
                "OD": 2 * ro,
                "ID": 2 * (ro - min(max(0.45, min(wall, 6.5)), ro - 3.0)),
                "length": 16 + 40 * d,
                "sideways": int(c > 0.52),
            }
        h = 16 + 32 * d
        return {
            "clear_span": 6 + 38 * c,
            "underpass_height": h - min(max(0.5, min(wall, 8.5)), 0.4 * h),
            "foot_width": 4.5 + 7 * a,
            "depth": 14 + 20 * a,
        }
    if f == 4:
        teeth = 10 + (v * 3) % 12
        module = 1.5 + 1.5 * a
        bore = 2.2 + (max(3.0, teeth * module * 0.5 * 0.44) - 2.2) * c
        return {
            "teeth": teeth,
            "module": module,
            "bore_diameter": 2 * bore,
            "face_width": max(0.5, wall),
        }
    if f == 5:
        scale = 0.55 + 0.63 * a
        return {
            "base_diameter": 2 * (22 - 17.8 * c) * scale,
            "rim_diameter": 2 * (7 + 27 * c) * scale,
            "height": 14 + 34 * d,
        }
    w = 24 + 32 * a
    depth = 22 + 26 * a
    return {
        "base_width": w,
        "base_depth": depth,
        "base_thickness": max(0.65, wall),
        "tower_diameter": 2 * (4.5 + 7.5 * b),
        "tower_x": (-1 if v & 1 else 1) * 0.16 * w,
        "tower_y": (-1 if v & 2 else 1) * 0.12 * depth,
    }


def tower_offset(p2):
    return 1.2 + 12.8 * (p2 - 0.42) / 0.58 if p2 > 0.42 else -0.4


def project_fit(base, proposal):
    """Vary only free template coordinates. Preserve the multipart tower's top plane."""
    p = base["p"].copy()
    fam = base["family_id"]
    if fam == 1:
        p[1:3] = proposal[1:3]
    elif fam == 5:
        p[1] = proposal[1]
    elif fam == 6:
        p[2] = proposal[2]
        p[3] = round(p[3] + (tower_offset(base["p"][2]) - tower_offset(p[2])) / 20, 5)
        if not 0 <= p[3] <= 1:
            return base["p"].copy()
    return p


class FitGuard:
    def __init__(self, cohort, tmp):
        self.cohort = cohort
        self.tmp = tmp
        self.cache = {}
        self.original = self.bounds(cohort)
        self.rejected = 0

    def bounds(self, rows):
        keys = [
            json.dumps([r["family_id"], r["variant"], r["allow_flip"], r["p"]])
            for r in rows
        ]
        missing = {k: r for k, r in zip(keys, rows) if k not in self.cache}
        if missing:
            path = self.tmp / "measure.json"
            save(path, list(missing.values()))
            measured = json.loads(
                subprocess.check_output([BIN, "measure-morph-bounds", path])
            )
            if len(measured) != len(missing) or not np.isfinite(measured).all():
                raise ValueError("Incomplete mesh bounds")
            self.cache.update(zip(missing, measured))
        return np.asarray([self.cache[k] for k in keys])

    def __call__(self, rows, best_p):
        n = len(rows) // len(self.cohort)
        for j, r in enumerate(rows):
            r["p"] = project_fit(self.cohort[j // n], r["p"])
        err = np.max(
            np.abs(self.bounds(rows) - np.repeat(self.original, n, axis=0)), axis=1
        )
        for j in np.flatnonzero(err > 0.001):
            rows[j]["p"] = best_p[j // n].tolist()
        self.rejected += int((err > 0.001).sum())


def load_repair_critics():
    tiny = student()
    dino, _ = load_dinov2_small(DEVICE)
    dino.load_state_dict(
        torch.load(
            BASE / "checkpoints/dinov2_forma_jepa.pt",
            map_location="cpu",
            weights_only=True,
        )["backbone_state_dict"]
    )
    dino.eval()
    with tempfile.TemporaryDirectory() as t:
        split = e8.generate_eval_quartet_split(BIN, 2000, 224, 910000, Path(t))
        features = extract(dino, split["pixels"], False)
        labels = {name: split["states"][:, col] > 0.5 for name, col in e8.DFM_CHECKS}
        cb = fit_probe(features, labels, regularization("dinov2_forma_jepa"))
        del split, features
    db = e8.LinearProbeBank.load(BASE / "checkpoints/forma_dfm_tiny_probes.npz")
    return tiny, dino, cb, db


def repair_scorer(method, tiny, dino, cb, db):
    def score(px, volumes, init_volumes):
        small = method == "forma_dfm_tiny"
        bank = db if small else cb
        pr = bank.predict_all(extract(tiny if small else dino, px, small))
        penalty = np.maximum(
            0.0, (volumes - init_volumes) / np.maximum(init_volumes, 1.0) - 0.25
        )
        return (
            pr["printable"]
            - 0.15
            * (
                pr["overhangs"]
                + pr["thin_wall"]
                + pr["bridges"]
                + pr["floating_islands"]
            )
            - 0.10 * penalty
        )
    return score


def repair(out):
    tiny, dino, cb, db = load_repair_critics()
    if (out / "real224/pixels.bin").exists():
        m = read(BASE / "real_stl_audit_v2_224/manifest.json")
        pixels = np.memmap(
            out / "real224/pixels.bin",
            dtype=np.uint8,
            mode="r",
            shape=(len(m["entries"]), 4, 224, 224, 3),
        )
        raw = cb.predict_all(extract(dino, pixels, False))
        ref = read(BASE / "exp8_rung3_results.json")["showdown"]["models"][
            "dinov2_forma_jepa"
        ]["per_check"]
        scores = {}
        states = np.fromfile(
            BASE / "real_stl_audit_v2_224/states.bin", np.float32
        ).reshape(-1, 18)
        for name, col in e8.DFM_CHECKS:
            scores[name] = float(roc_auc_score(states[:, col] > 0.5, raw[name]))
            if abs(scores[name] - ref[name]["ood_auroc"]) > 0.005:
                raise ValueError(
                    f"Model C probe replication mismatch for {name}: {scores[name]}"
                )
        save(out / "model_c_probe_check.json", scores)
    cohort = read(EXP / "exp8_repair_cohort.json")
    original = read(BASE / "exp8_rung3_results.json")["rung3b_cad_repair"]["methods"]
    results = {}
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        work = Path(tmp)
        before = e8.call_eval_morph_batch(
            BIN, cohort, 64, work / "baseline", audit=True
        )
        assert len(cohort) == 35 and not before["states"][:, 1].any()
        for method in METHODS:
            guard = FitGuard(cohort, work)

            score = repair_scorer(method, tiny, dino, cb, db)
            run = e8.run_visual_cad_repair(
                method,
                cohort,
                before["volumes"],
                BIN,
                work,
                None if method == "random_mutation" else score,
                render_size=224,
                n_iters=5,
                n_cands=12,
                seed=101,
                constrain_candidates=guard,
            )
            final = [{**r, "p": a["p"]} for r, a in zip(cohort, run["final_entries"])]
            deltas = np.abs(guard.bounds(final) - guard.original).max(axis=1)
            rows = []
            old = read(BASE / "rung3b_repair" / f"repair_after_{method}" / "meta.json")[
                "entries"
            ]
            for i, (base, req) in enumerate(zip(cohort, final)):
                b, a = fit_signature(base), fit_signature(req)
                sigerr = max(abs(a[k] - b[k]) for k in b)
                assert (
                    sigerr < 1e-9
                    and deltas[i] <= 0.001
                    and req["variant"] == base["variant"]
                )
                rows.append(
                    {
                        "id": i,
                        "family": base["family_id"],
                        "start": base["p"],
                        "final": req["p"],
                        "fit_dimensions": a,
                        "start_bounds_mm": guard.original[i].tolist(),
                        "max_bounds_delta_mm": float(deltas[i]),
                        "max_interface_delta": sigerr,
                        "pass": run["final_entries"][i]["printable"],
                        "exp8_pass": old[i]["printable"],
                    }
                )
            result = e8.summarize_repair_outcome(
                before["states"], before["volumes"], run
            )
            result.update(
                exp8_passes=original[method]["n_repaired_pass"],
                parts=rows,
                retained=sum(r["pass"] and r["exp8_pass"] for r in rows),
                max_bounds_delta_mm=float(deltas.max()),
                envelope_rejections=guard.rejected,
            )
            results[method] = result
            save(out / "repair.json", results)
            print(
                method,
                result["n_repaired_pass"],
                "retained",
                result["retained"],
                flush=True,
            )
            shutil.copytree(
                work / f"repair_after_{method}" / "heatmaps",
                out / "heatmaps" / method,
                dirs_exist_ok=True,
            )


def paired_features(model, low, high):
    # Each branch sees identical 224px exterior views and four identically located
    # section tiles. Only the spatial samples that reach the tiles differ.
    outputs = {"224": [], "448": []}
    for start in range(0, len(low), 16):
        native = np.array(low[start : start + 16])
        n = len(native)
        exterior = extract(model, native[:, :3], True)
        section = torch.from_numpy(native[:, 3]).permute(0, 3, 1, 2).float()
        up = F.interpolate(
            section, size=(448, 448), mode="bilinear", align_corners=False
        )
        up = up.round().byte().permute(0, 2, 3, 1).numpy()
        for key, sec in [("224", up), ("448", high[start : start + 16, 3])]:
            tiles = (
                sec.reshape(n, 2, 224, 2, 224, 3)
                .transpose(0, 1, 3, 2, 4, 5)
                .reshape(n, 4, 224, 224, 3)
            )
            outputs[key].append(
                np.concatenate([exterior, extract(model, tiles, True)], axis=1)
            )
    return {k: np.concatenate(v) for k, v in outputs.items()}


def matched_auroc(y, scores, names):
    values = {k: float(roc_auc_score(y, s)) for k, s in scores.items()}
    groups = [np.flatnonzero(names == name) for name in np.unique(names)]
    rng = np.random.default_rng(81357)
    diffs = []
    for _ in range(2000):
        rows = np.concatenate(
            [groups[i] for i in rng.integers(len(groups), size=len(groups))]
        )
        if len(np.unique(y[rows])) == 2:
            diffs.append(
                roc_auc_score(y[rows], scores["448"][rows])
                - roc_auc_score(y[rows], scores["224"][rows])
            )
    return {
        "configs": len(y),
        "meshes": len(groups),
        "thin_wall_flags": int(y.sum()),
        "auroc": values,
        "delta": values["448"] - values["224"],
        "paired_mesh_bootstrap_95ci": np.percentile(diffs, [2.5, 97.5]).tolist(),
        "valid_resamples": len(diffs),
    }


def section(out):
    model = student()
    features = {"224": [], "448": []}
    labels = []
    for i in range(8):
        with tempfile.TemporaryDirectory(dir=out) as t:
            train = [
                e8.generate_eval_quartet_split(
                    BIN, 128, size, 931000 + i, Path(t) / str(size)
                )
                for size in (224, 448)
            ]
            assert np.array_equal(train[0]["params"], train[1]["params"])
            assert np.array_equal(train[0]["states"], train[1]["states"])
            result = paired_features(model, train[0]["pixels"], train[1]["pixels"])
            for key, block in result.items():
                features[key].append(block)
            labels.extend(train[0]["states"][:, 4] > 0.5)
        del train
    banks = {
        key: fit_probe(
            np.concatenate(blocks),
            {"thin_wall": np.array(labels)},
            regularization("forma_dfm_tiny"),
        )
        for key, blocks in features.items()
    }
    ref = read(BASE / "real_stl_audit_v2_224/manifest.json")["entries"]
    states = np.fromfile(BASE / "real_stl_audit_v2_224/states.bin", np.float32).reshape(
        -1, 18
    )
    key = lambda e: (e["filename"], e["scale_mm"], e["orientation"])
    arrays = []
    for size in (224, 448):
        path = out / f"real{size}"
        assert list(map(key, read(path / "manifest.json")["entries"])) == list(
            map(key, ref)
        )
        lab = np.fromfile(path / "states.bin", np.float32).reshape(-1, 18)
        np.testing.assert_allclose(lab[:, [4, 7]], states[:, [4, 7]], atol=0.0001)
        arrays.append(
            np.memmap(
                path / "pixels.bin",
                mode="r",
                dtype=np.uint8,
                shape=(len(ref), 4, size, size, 3),
            )
        )
    feats = paired_features(model, *arrays)
    scores = {k: banks[k].predict_proba(x, "thin_wall") for k, x in feats.items()}
    names = np.array([e["filename"] for e in ref])
    near = (states[:, 7] >= 0.6) & (states[:, 7] <= 1.0)
    results = {
        "training_configs": len(labels),
        "train_thin_wall_flags": int(sum(labels)),
        "regularization_C": regularization("forma_dfm_tiny")["thin_wall"],
    }
    for name, mask in [("all", np.ones(len(ref), bool)), ("wall_0.6_to_1.0_mm", near)]:
        results[name] = matched_auroc(
            states[mask, 4] > 0.5, {k: p[mask] for k, p in scores.items()}, names[mask]
        )
    results["scores"] = [
        {
            "mesh": e["filename"],
            "scale_mm": e["scale_mm"],
            "pose": e["orientation"],
            "wall_mm": float(states[i, 7]),
            "thin": bool(states[i, 4]),
            "near": bool(near[i]),
            **{k: float(p[i]) for k, p in scores.items()},
        }
        for i, e in enumerate(ref)
    ]
    save(out / "section.json", results)
    print({k: v for k, v in results.items() if k != "scores"}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["section", "repair"])
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (section if args.stage == "section" else repair)(args.out)
