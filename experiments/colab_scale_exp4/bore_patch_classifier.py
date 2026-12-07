"""Compare trained and random bore-region, uniform-patch and CLS representations."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from bore_patch_localizer import patch_weights
from patch_bore_panel import SPLITS, get_panel
from presets import MODEL_PRESETS
from scale_trainer import build_scaled_world_model, load_checkpoint
from streams import normalize_clip_tensor
from two_view_classification import EXP, VIEWS, dump, fit_readout, interval, predict
from two_view_panel import render

LAYERS = (6, 12)
KINDS = ("patch", "uniform", "cls")
OUT = EXP / "results/exp4_bore_patches"


def features(rgb, weights, encoder, device):
    image = torch.from_numpy(rgb).to(device).permute(0, 3, 1, 2)
    image = normalize_clip_tensor(image.float().div_(255))
    w = torch.from_numpy(weights.reshape(len(image), 64)).to(device)
    mid = []

    def capture(module, args, output):
        mid.append(output)

    handle = encoder.blocks[5].register_forward_hook(capture)
    try:
        final = encoder(image, return_tokens="all")
    finally:
        handle.remove()
    assert len(mid) == 1 and final.shape == (len(image), 65, 192)
    desc = {}
    for layer, tokens in zip(LAYERS, (encoder.norm(mid[0]), final), strict=True):
        patches = tokens[:, 1:]
        desc["patch", layer] = (w[:, :, None] * patches).sum(1).cpu().numpy()
        desc["uniform", layer] = patches.mean(1).cpu().numpy()
        desc["cls", layer] = tokens[:, 0].cpu().numpy()
    return desc


def extract(rows, encoders, device):
    pieces = {}
    with torch.inference_mode():
        for start in range(0, len(rows), 24):
            for view in VIEWS[:2]:
                rgb = render(None, rows[start : start + 24], view)
                w = np.asarray(patch_weights(rgb), dtype=np.float32)
                assert (
                    w.shape == (len(rgb), 8, 8)
                    and np.all(w >= 0)
                    and np.isfinite(w).all()
                )
                np.testing.assert_allclose(w.sum((1, 2)), 1, atol=1e-5)
                for model, enc in encoders.items():
                    for (kind, layer), x in features(rgb, w, enc, device).items():
                        pieces.setdefault((model, kind, layer, view), []).append(x)
    return {k: np.concatenate(v) for k, v in pieces.items()}


def view_array(split, model, kind, layer, view):
    if view == "both":
        return np.column_stack([split[model, kind, layer, v] for v in VIEWS[:2]])
    return split[model, kind, layer, view]


def squared_distance(x, centers):
    return np.maximum(
        np.sum(x * x, axis=1)[:, None]
        + np.sum(centers * centers, axis=1)
        - 2 * (x @ centers.T),
        0,
    )


def radial_basis(x, basis):
    mu, sd, centers, width = basis
    return np.exp(-squared_distance((x - mu) / sd, centers) / (2 * width))


def select(train, val, model, kind, view, fit_y, val_y, center_idx):
    best = None
    for family in ("linear", "radial"):
        for layer in LAYERS:
            x = view_array(train, model, kind, layer, view).astype(float)
            v = view_array(val, model, kind, layer, view).astype(float)
            basis = None
            if family == "radial":
                mu = x.mean(0)
                sd = x.std(0).clip(1e-6)
                centers = (x[center_idx] - mu) / sd
                dist = squared_distance(centers, centers)
                width = float(np.median(dist[np.triu_indices(len(centers), 1)]))
                assert width > 0
                basis = (mu, sd, centers, width)
                x, v = radial_basis(x, basis), radial_basis(v, basis)
            head = fit_readout(x, fit_y, v, val_y)
            if (
                best is None
                or head["validation_accuracy"] > best["head"]["validation_accuracy"]
            ):
                best = {"head": head, "layer": layer, "family": family, "basis": basis}
    return best


def scores_for(data, key, picked):
    model, kind, view = key
    x = view_array(data, model, kind, picked["layer"], view)
    if picked["basis"] is not None:
        x = radial_basis(x, picked["basis"])
    return predict(x, picked["head"])


def evaluate(rows, data, chosen):
    results = {}
    saved = {}
    correct = {}
    y = np.asarray([r["state"][3] >= 0.64 for r in rows])
    draws = np.random.default_rng(581039).integers(
        len(rows) // 2, size=(4000, len(rows) // 2)
    )
    for key, head in chosen.items():
        p, call = scores_for(data, key, head)
        label = "_".join(key)
        saved[label] = p
        correct[key] = (call == y).reshape(-1, 2).mean(1)
        results[label] = {
            "layer": head["layer"],
            "family": head["family"],
            **{
                k: head["head"][k]
                for k in ("threshold", "alpha", "validation_accuracy")
            },
            "n": len(rows),
            "correct": int((call == y).sum()),
            "blind_correct": int((~call[~y]).sum()),
            "through_correct": int(call[y].sum()),
            "accuracy_ci95": interval(correct[key], draws),
        }
    comparisons = {}
    for m, k, v in chosen:
        if k == "patch":
            baselines = [(m, b, v) for b in ("cls", "uniform")]
            if v == "both":
                baselines.extend((m, k, b) for b in ("upper", "lower"))
            if m == "trained" and ("random", k, v) in chosen:
                baselines.append(("random", k, v))
            for base in baselines:
                gain = correct[m, k, v] - correct[base]
                comparisons[f"{m}_{k}_{v}" + "_minus_" + "_".join(base)] = {
                    "gain": float(gain.mean()),
                    "ci95": interval(gain, draws),
                }
    return {"readouts": results, "paired": comparisons}, saved


def run(a):
    if a.out == OUT and (a.random_seed != 99 or set(a.models) != {"trained", "random"}):
        raise ValueError(
            "Set --out to a separate directory for control-only or alternate-seed runs"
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
    seen = set()
    for s, rg in rows.items():
        unique = {tuple(r["state"][:3]) for r in rg}
        n, _, repeats = SPLITS[s]
        assert (
            len(unique) == n and seen.isdisjoint(unique) and len(rg) == n * 2 * repeats
        )
        assert np.array_equal(
            [r["state"][3] >= 0.64 for r in rg], np.tile([False, True], len(rg) // 2)
        )
        seen.update(unique)
    train = extract(rows["fit"], encoders, device)
    print("Fit embeddings ready", flush=True)
    val = extract(rows["validation"], encoders, device)
    fy = np.tile([0, 1], len(rows["fit"]) // 2)
    vy = np.tile([0, 1], len(rows["validation"]) // 2)
    idx = np.random.default_rng(3019).choice(len(fy), 256, replace=False)
    chosen = {}
    for m in encoders:
        for k in KINDS:
            for v in VIEWS:
                chosen[m, k, v] = select(train, val, m, k, v, fy, vy, idx)
        print(m, "readouts ready", flush=True)
    del train, val
    rec = extract(rows["reconstruction"], encoders, device)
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
                **{key: bool(p[i]) for key, p in pred.items()},
            }
            for i, r in enumerate(rows["reconstruction"])
        ],
    )
    print("Reconstruction calls ready", flush=True)
    summary = {
        "checkpoint_sha256": digest,
        "random_seed": a.random_seed,
        "splits": SPLITS,
        "panels": {},
    }
    for s in ("test", "confirmation"):
        rg = rows[s]
        metrics, scores = evaluate(rg, extract(rg, encoders, device), chosen)
        summary["panels"][s] = metrics
        np.savez_compressed(
            a.out / f"{s}_scores.npz",
            **scores,
            state=np.asarray([r["state"] for r in rg]),
            group=np.asarray([r["group"] for r in rg]),
        )
        print(
            s,
            {m: metrics["readouts"][f"{m}_patch_both"]["correct"] for m in encoders},
            flush=True,
        )
    dump(a.out / "scores.json", summary)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="cpu")
    ap.add_argument(
        "--models",
        choices=("trained", "random"),
        nargs="+",
        default=["trained", "random"],
    )
    ap.add_argument("--random-seed", type=int, default=99)
    ap.add_argument(
        "--checkpoint",
        type=Path,
        default=EXP / "results/exp4_shape_vision/cad3d_extended.pt",
    )
    ap.add_argument("--out", type=Path, default=OUT)
    run(ap.parse_args())
