"""Paired frozen patch comparisons for textured and directionally lit bores."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from bore_patch_classifier import LAYERS, evaluate, scores_for, select
from bore_patch_localizer import STRUCTURE, _largest, patch_weights
from presets import MODEL_PRESETS
from scale_trainer import build_scaled_world_model, load_checkpoint
from scipy import ndimage
from streams import normalize_clip_tensor
from textured_bore_panel import SPLITS, TEXTURES, get_panel, render
from two_view_classification import EXP, VIEWS, dump, fit_readout, interval, predict

OUT = EXP / "results/exp4_textured_bores"
METHODS = {
    "patch": VIEWS,
    "uniform": VIEWS,
    "cls": VIEWS,
    "legacy": ("both",),
    "extrema": ("both",),
}


def region_weights(batch):
    all_weights = []
    for image in batch:
        rgb = image.astype(np.float32)
        background = np.median(
            np.concatenate([rgb[:, :4], rgb[:, -4:]], axis=1), axis=1, keepdims=True
        )
        contrast = np.abs(rgb - background).max(2)
        outer = ndimage.binary_fill_holes(_largest(contrast >= 8), structure=STRUCTURE)
        interior = ndimage.binary_erosion(outer, structure=STRUCTURE, iterations=2)
        pocket = _largest(interior & (contrast <= 4))
        ys, xs = np.nonzero(pocket)
        if len(xs) >= 12 and min(np.ptp(xs), np.ptp(ys)) >= 2:
            weight = pocket.astype(float)
        elif interior.any():
            lum = rgb @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
            residual = np.abs(
                ndimage.gaussian_filter(lum, 1.5) - ndimage.gaussian_filter(lum, 5)
            )
            salient = (
                np.maximum(residual - np.quantile(residual[interior], 0.90), 0)
                * interior
            )
            weight = interior.astype(float) / interior.sum()
            if salient.sum() > 0:
                weight = 0.1 * weight + 0.9 * salient / salient.sum()
        else:
            weight = outer.astype(float) if outer.any() else np.ones(contrast.shape)
        grid = weight.reshape(8, 16, 8, 16).sum((1, 3))
        all_weights.append(grid / grid.sum())
    return np.asarray(all_weights, np.float32)


def describe(encoder, input_rgb, weight, legacy):
    mid = []

    def store_mid(module, args, out):
        mid.append(out)

    hook = encoder.blocks[5].register_forward_hook(store_mid)
    try:
        last = encoder(input_rgb, return_tokens="all")
    finally:
        hook.remove()
    values = {}
    for layer, tokens in zip(LAYERS, (encoder.norm(mid[0]), last), strict=True):
        patch = tokens[:, 1:]
        assert patch.shape == (len(input_rgb), 64, 192)
        values["patch", layer] = (patch * weight).sum(1)
        values["legacy", layer] = (patch * legacy).sum(1)
        values["uniform", layer] = patch.mean(1)
        values["cls", layer] = tokens[:, 0]
        high = patch.topk(4, dim=1).values.mean(1)
        low = patch.topk(4, dim=1, largest=False).values.mean(1)
        values["extrema", layer] = torch.cat([high, low], dim=1)
    return {k: v.cpu().numpy() for k, v in values.items()}


def extract(rows, encoders, device):
    pieces = {}
    spatial = {v: [] for v in VIEWS[:2]}
    with torch.inference_mode():
        for start in range(0, len(rows), 24):
            for view in VIEWS[:2]:
                rgb = render(None, rows[start : start + 24], view)
                w = region_weights(rgb)
                old = patch_weights(rgb)
                for weights in (w, old):
                    assert np.isfinite(weights).all() and (weights >= 0).all()
                    np.testing.assert_allclose(weights.sum((1, 2)), 1, atol=1e-5)
                spatial[view].append(w.reshape(len(w), 64))
                focal, legacy = (
                    torch.as_tensor(a.reshape(-1, 64, 1), device=device)
                    for a in (w, old)
                )
                image = normalize_clip_tensor(
                    torch.from_numpy(rgb).to(device).permute(0, 3, 1, 2).float() / 255
                )
                for model, encoder in encoders.items():
                    for (kind, layer), x in describe(
                        encoder, image, focal, legacy
                    ).items():
                        pieces.setdefault((model, kind, layer, view), []).append(x)
    return {k: np.concatenate(v) for k, v in pieces.items()}, np.column_stack(
        [np.concatenate(spatial[v]) for v in VIEWS[:2]]
    )


def verify_panels(rows):
    seen = set()
    for split, rg in rows.items():
        groups = {tuple(r["state"][:3]) for r in rg}
        n, _, repeats = SPLITS[split]
        assert (
            len(groups) == n and len(rg) == n * 2 * repeats and seen.isdisjoint(groups)
        )
        seen.update(groups)
        for blind, through in zip(rg[::2], rg[1::2], strict=True):
            assert (
                blind["state"][:3] == through["state"][:3]
                and blind["state"][3] < 0.64 <= through["state"][3]
            )
            for field in ("group", "upper", "lower", "finish", "appearance"):
                assert blind[field] == through[field]


def breakdown(rows, scores, metrics):
    truth = np.array([r["state"][3] >= 0.64 for r in rows])
    textures = np.array([r["appearance"]["texture"] for r in rows])
    for name, entry in metrics["readouts"].items():
        predictions = scores[name] >= entry["threshold"]
        entry["by_texture"] = {}
        for i, t in enumerate(TEXTURES):
            use = textures == i
            entry["by_texture"][t] = {
                "n": int(use.sum()),
                "correct": int((predictions[use] == truth[use]).sum()),
                "blind_correct": int((~predictions[use & ~truth]).sum()),
                "through_correct": int(predictions[use & truth].sum()),
            }
    draws = np.random.default_rng(581039).integers(
        len(rows) // 2, size=(4000, len(rows) // 2)
    )
    for m in ("trained", "random"):
        primary = f"{m}_patch_both"
        if primary not in scores:
            continue
        for base in (f"{m}_legacy_both", f"{m}_extrema_both", "weights_both"):
            hits = []
            for name in (primary, base):
                threshold = metrics["readouts"][name]["threshold"]
                hits.append(
                    ((scores[name] >= threshold) == truth).reshape(-1, 2).mean(1)
                )
            gain = hits[0] - hits[1]
            metrics["paired"][f"{primary}_minus_{base}"] = {
                "gain": float(gain.mean()),
                "ci95": interval(gain, draws),
            }
    return textures


def run(a):
    if a.out == OUT and (set(a.models) != {"trained", "random"} or a.random_seed != 99):
        raise ValueError(
            "Set --out to a separate directory for alternate seed or subset runs"
        )
    a.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(a.device)
    encoders = {}
    digest = None
    if "trained" in a.models:
        wm, meta = load_checkpoint(a.checkpoint, device)
        digest = hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()
        official = json.loads((a.checkpoint.parent / "scores.json").read_text())
        assert (
            meta["step"] == 4096
            and meta["env"] == "cad3d"
            and digest == official["checkpoint_sha256"]["extended"]
        )
        encoders["trained"] = wm.encoder.eval()
    if "random" in a.models:
        encoders["random"] = (
            build_scaled_world_model(4, MODEL_PRESETS["vit-tiny"], seed=a.random_seed)
            .encoder.to(device)
            .eval()
        )
    rows = {s: get_panel(s) for s in SPLITS}
    verify_panels(rows)
    train, w_fit = extract(rows["fit"], encoders, device)
    print("Fit embeddings ready", flush=True)
    val, w_val = extract(rows["validation"], encoders, device)
    fy = np.tile([0, 1], len(rows["fit"]) // 2)
    vy = np.tile([0, 1], len(rows["validation"]) // 2)
    centers = np.random.default_rng(3019).choice(len(fy), 256, replace=False)
    weight_head = fit_readout(w_fit, fy, w_val, vy)
    chosen = {}
    for m in encoders:
        for k, views in METHODS.items():
            for v in views:
                chosen[m, k, v] = select(train, val, m, k, v, fy, vy, centers)
        print(m, "heads ready", flush=True)
    del train, val
    rec, _ = extract(rows["reconstruction"], encoders, device)
    pred = {
        f"{m}_{k}": scores_for(rec, (m, k, "both"), chosen[m, k, "both"])[1]
        for m in encoders
        for k in ("patch", "cls")
    }
    dump(
        a.out / "reconstruction_calls.json",
        [
            {
                "state": r["state"],
                "group": r["group"],
                **{k: bool(p[i]) for k, p in pred.items()},
            }
            for i, r in enumerate(rows["reconstruction"])
        ],
    )
    print("Reconstruction calls ready", flush=True)
    out = {
        "checkpoint_sha256": digest,
        "random_seed": a.random_seed,
        "splits": SPLITS,
        "textures": TEXTURES,
        "panels": {},
    }
    for s in ("test", "confirmation"):
        rg = rows[s]
        data, w = extract(rg, encoders, device)
        metrics, scores = evaluate(rg, data, chosen)
        p, q = predict(w, weight_head)
        truth = np.array([r["state"][3] >= 0.64 for r in rg])
        scores["weights_both"] = p
        metrics["readouts"]["weights_both"] = {
            **{
                k: weight_head[k] for k in ("alpha", "threshold", "validation_accuracy")
            },
            "n": len(rg),
            "correct": int((truth == q).sum()),
            "blind_correct": int((~q[~truth]).sum()),
            "through_correct": int(q[truth].sum()),
        }
        textures = breakdown(rg, scores, metrics)
        out["panels"][s] = metrics
        np.savez_compressed(
            a.out / f"{s}_scores.npz",
            **scores,
            state=np.array([r["state"] for r in rg]),
            group=np.array([r["group"] for r in rg]),
            texture=textures,
        )
        print(
            s,
            {
                k: metrics["readouts"][k]["correct"]
                for k in metrics["readouts"]
                if k.endswith("both")
            },
            flush=True,
        )
    dump(a.out / "scores.json", out)


def verify(out):
    summary = json.loads((out / "scores.json").read_text())
    first_heads = {}
    for split, result in summary["panels"].items():
        rows = get_panel(split)
        arrays = np.load(out / f"{split}_scores.npz")
        truth = np.array([r["state"][3] >= 0.64 for r in rows])
        texture = np.array([r["appearance"]["texture"] for r in rows])
        np.testing.assert_array_equal(arrays["state"], [r["state"] for r in rows])
        np.testing.assert_array_equal(arrays["group"], [r["group"] for r in rows])
        np.testing.assert_array_equal(arrays["texture"], texture)
        for name, entry in result["readouts"].items():
            scores = arrays[name]
            assert scores.shape == truth.shape and np.isfinite(scores).all()
            call = scores >= entry["threshold"]
            matched = call == truth
            assert entry["correct"] == matched.sum()
            assert entry["through_correct"] == matched[truth].sum()
            assert entry["blind_correct"] == matched[~truth].sum()
            for idx, label in enumerate(TEXTURES):
                sub = entry["by_texture"][label]
                mask = texture == idx
                assert sub["n"] == mask.sum() == 128
                assert sub["correct"] == matched[mask].sum()
                assert sub["through_correct"] == matched[mask & truth].sum()
                assert sub["blind_correct"] == matched[mask & ~truth].sum()
            key = tuple(entry.get(k) for k in ("layer", "family", "alpha", "threshold"))
            if name in first_heads:
                assert key == first_heads[name]
            first_heads[name] = key
        print(
            f"{split}: verified {len(result['readouts'])} score arrays, all texture counts and individual decisions"
        )
    rec = json.loads((out / "reconstruction_calls.json").read_text())
    keys = {
        k.removesuffix("_both")
        for k in first_heads
        if k.endswith(("_patch_both", "_cls_both"))
    }
    for saved, expected in zip(rec, get_panel("reconstruction"), strict=True):
        assert (
            saved["group"] == expected["group"] and saved["state"] == expected["state"]
        )
        assert set(saved) == keys | {"state", "group"} and all(
            type(saved[k]) is bool for k in keys
        )
    print(f"Verified {len(rec)} reconstruction joins")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu")
    p.add_argument(
        "--models",
        choices=("trained", "random"),
        nargs="+",
        default=["trained", "random"],
    )
    p.add_argument("--random-seed", type=int, default=99)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument(
        "--checkpoint",
        type=Path,
        default=EXP / "results/exp4_shape_vision/cad3d_extended.pt",
    )
    p.add_argument("--verify-only", action="store_true")
    args = p.parse_args()
    if args.verify_only:
        verify(args.out)
    else:
        run(args)
        verify(args.out)
