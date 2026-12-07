"""Measure camera/finish augmentation for frozen classifiers across independent CADs."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from presets import MODEL_PRESETS
from scale_trainer import build_scaled_world_model, load_checkpoint
from two_view_boundaries import CONFIRM_COLORS, CONFIRM_RIGS, CONFIRM_SEED
from two_view_classification import (
    EXP,
    MODELS,
    VIEWS,
    collect,
    dump,
    fit_readout,
    interval,
    predict,
)
from two_view_panel import TEST_COLORS, TEST_RIGS, generate_panel, panel

REGIMES = ("augmented", "fixed")
RANDOM_VIEWS = {"fit": (12, 61208441), "validation": (4, 61208467)}


def vary(rows, split):
    count, seed = RANDOM_VIEWS[split]
    rng = np.random.default_rng(seed)
    excluded_cameras = {camera for rig in (*TEST_RIGS, *CONFIRM_RIGS) for camera in rig}
    excluded_colors = {*TEST_COLORS, *CONFIRM_COLORS}
    output = []
    for repeat in range(count):
        for blind, through in zip(rows[::2], rows[1::2], strict=True):
            assert blind["state"][:3] == through["state"][:3]
            upper = [rng.uniform(0, 360), rng.uniform(20, 82)]
            lower = [rng.uniform(0, 360), rng.uniform(-82, -24)]
            color = rng.uniform(0.30, 0.82, 3).tolist()
            assert (
                tuple(upper) not in excluded_cameras
                and tuple(lower) not in excluded_cameras
            )
            assert tuple(color) not in excluded_colors
            for shape in (blind, through):
                output.append(dict(shape, upper=upper, lower=lower, finish=color))
    return output


def get_features(rows, nets, device):
    features, _ = collect(rows, nets, None, device, 24)
    return features


def fit(rows, nets, device, regime):
    split_rows = {
        s: vary(rows[s], s) if regime == "augmented" else rows[s] for s in RANDOM_VIEWS
    }
    features = {}
    for s, r in split_rows.items():
        features[s] = get_features(r, nets, device)
        print(regime, s, len(r), "individual examples per view", flush=True)
    labels = {s: np.tile([0, 1], len(r) // 2) for s, r in split_rows.items()}
    return {
        m: {
            v: fit_readout(
                features["fit"][m][v],
                labels["fit"],
                features["validation"][m][v],
                labels["validation"],
            )
            for v in VIEWS
        }
        for m in MODELS
    }


def export_calls(path, rows, features, heads):
    calls = {
        v: predict(features["extended"][v], heads["extended"][v])[1]
        for v in ("upper", "both")
    }
    dump(
        path,
        [
            {
                "state": r["state"],
                "group": r["group"],
                "upper": bool(calls["upper"][i]),
                "both": bool(calls["both"][i]),
            }
            for i, r in enumerate(rows)
        ],
    )


def evaluate(rows, features, heads, draws):
    truth = np.tile([False, True], len(rows) // 2)
    calls = {}
    correct = {}
    stats = {}
    for regime, collection in heads.items():
        stats[regime] = {}
        for m, models in collection.items():
            stats[regime][m] = {}
            for view, head in models.items():
                score, pred = predict(features[m][view], head)
                key = f"{regime}_{m}_{view}"
                calls[key] = score
                correct[key] = (truth == pred).reshape(-1, 2).mean(axis=1)
                stats[regime][m][view] = {
                    "accuracy": float(correct[key].mean()),
                    "blind_correct": int((~pred[::2]).sum()),
                    "through_correct": int(pred[1::2].sum()),
                    "alpha": head["alpha"],
                    "threshold": head["threshold"],
                    "validation_accuracy": head["validation_accuracy"],
                }
    comparisons = {}
    for m in MODELS:
        for v in VIEWS:
            a, b = f"augmented_{m}_{v}", f"fixed_{m}_{v}"
            gain = correct[a] - correct[b]
            comparisons[f"{m}_{v}_augmentation"] = {
                "gain": float(gain.mean()),
                "ci95": interval(gain, draws),
            }
        for single in ("upper", "lower"):
            gain = correct[f"augmented_{m}_both"] - correct[f"augmented_{m}_{single}"]
            comparisons[f"{m}_both_minus_{single}"] = {
                "gain": float(gain.mean()),
                "ci95": interval(gain, draws),
            }
    return {"stats": stats, "comparisons": comparisons}, calls


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    extended, meta = load_checkpoint(args.checkpoint, device)
    digest = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    official = json.loads((args.checkpoint.parent / "scores.json").read_text())
    assert (
        meta["step"] == 4096
        and meta["env"] == "cad3d"
        and digest == official["checkpoint_sha256"]["extended"]
    )
    nets = {
        "extended": extended.eval(),
        "random": build_scaled_world_model(4, MODEL_PRESETS["vit-tiny"], seed=99)
        .to(device)
        .eval(),
    }
    rows = {s: panel(s) for s in ("fit", "validation", "test", "reconstruction")}
    rows["confirmation"] = generate_panel(
        256, CONFIRM_SEED, CONFIRM_RIGS, CONFIRM_COLORS
    )
    seen = set()
    for split, trial in rows.items():
        geo = {tuple(r["state"][:3]) for r in trial}
        assert len(geo) * 2 == len(trial) and seen.isdisjoint(geo)
        seen.update(geo)
        assert all(r["state"][3] < 0.64 for r in trial[::2]) and all(
            r["state"][3] >= 0.64 for r in trial[1::2]
        )
    heads = {}
    for regime in REGIMES:
        heads[regime] = fit(rows, nets, device, regime)
        if regime == "augmented":
            rec = rows["reconstruction"]
            export_calls(
                args.out / "reconstruction_calls.json",
                rec,
                get_features(rec, nets, device),
                heads[regime],
            )
            print("augmented reconstruction calls ready", flush=True)
    summary = {
        "checkpoint_sha256": digest,
        "training_augmentations": RANDOM_VIEWS,
        "panels": {},
    }
    for split in ("test", "confirmation"):
        rg = rows[split]
        draws = np.random.default_rng(30662149).integers(
            len(rg) // 2, size=(4000, len(rg) // 2)
        )
        result, scores = evaluate(rg, get_features(rg, nets, device), heads, draws)
        summary["panels"][split] = result
        np.savez_compressed(
            args.out / f"{split}_scores.npz",
            **scores,
            state=np.asarray([r["state"] for r in rg]),
            group=np.asarray([r["group"] for r in rg]),
        )
        print(split, result["stats"]["augmented"]["extended"]["both"], flush=True)
    dump(args.out / "scores.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu")
    p.add_argument(
        "--checkpoint",
        type=Path,
        default=EXP / "results/exp4_shape_vision/cad3d_extended.pt",
    )
    p.add_argument("--out", type=Path, default=EXP / "results/exp4_two_view_augmented")
    run(p.parse_args())
