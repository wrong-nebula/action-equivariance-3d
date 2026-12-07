"""Evaluate individual blind/through decisions from upper and lower RGB images."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from confirm_breakthrough import set_threshold
from presets import MODEL_PRESETS
from scale_trainer import build_scaled_world_model, load_checkpoint
from streams import normalize_clip_tensor
from two_view_panel import panel, render

EXP = Path(__file__).resolve().parents[1]
VIEWS = ("upper", "lower", "both")
MODELS = ("extended", "random", "pixels")
EXPECTED = {"fit": 400, "validation": 128, "test": 256, "reconstruction": 64}


def collect(rows, nets, work, device, batch_size):
    collected = {m: {v: [] for v in VIEWS[:2]} for m in MODELS}
    ties = {"upper": 0, "lower": 0, "both": 0}
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            batch = rows[start : start + batch_size]
            identical = {}
            for view in VIEWS[:2]:
                rgb = render(work, batch, view)
                assert rgb.shape == (len(batch), 128, 128, 3) and rgb.dtype == np.uint8
                identical[view] = np.all(rgb[::2] == rgb[1::2], axis=(1, 2, 3))
                pixel_features = rgb.reshape(-1, 8, 16, 8, 16, 3).mean(axis=(2, 4))
                collected["pixels"][view].append(pixel_features.reshape(len(batch), -1))
                image = torch.from_numpy(rgb.copy()).to(device).permute(0, 3, 1, 2)
                image = normalize_clip_tensor(image.float().div_(255))
                for key, model in nets.items():
                    encoded = model.encode_pixels(image[:, None]).reshape(
                        len(batch), -1
                    )
                    collected[key][view].append(encoded.cpu().numpy())
            for view, flags in identical.items():
                ties[view] += int(flags.sum())
            ties["both"] += int((identical["upper"] & identical["lower"]).sum())
    features = {}
    for model, views in collected.items():
        features[model] = {v: np.concatenate(x) for v, x in views.items()}
        features[model]["both"] = np.column_stack(list(features[model].values()))
    return features, ties


def fit_readout(train, train_y, val, val_y):
    train = train.astype(float)
    mu = train.mean(axis=0)
    sd = train.std(axis=0).clip(1e-6)
    u, singular, vh = np.linalg.svd((train - mu) / sd, full_matrices=False)
    intercept = train_y.mean()
    rhs = u.T @ (train_y - intercept)
    best = None
    for penalty in (0.1, 1, 10, 100, 1000):
        w = vh.T @ (singular / (singular**2 + penalty) * rhs)
        scores = (val - mu) / sd @ w + intercept
        threshold = set_threshold(scores, val_y)
        accuracy = float(np.mean((scores >= threshold) == val_y))
        if best is None or accuracy > best["validation_accuracy"]:
            best = {
                "alpha": penalty,
                "threshold": threshold,
                "validation_accuracy": accuracy,
                "weights": w / sd,
                "intercept": intercept - mu @ (w / sd),
            }
    return best


def predict(features, head):
    scores = features @ head["weights"] + head["intercept"]
    assert np.isfinite(scores).all()
    return scores, scores >= head["threshold"]


def interval(group_values, draws):
    return np.quantile(group_values[draws].mean(axis=1), [0.025, 0.975]).tolist()


def dump(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    assert 2 <= args.batch_size <= 24 and args.batch_size % 2 == 0
    rows = {s: panel(s) for s in EXPECTED}
    seen = set()
    for split, rr in rows.items():
        parts = {tuple(r["state"][:3]) for r in rr}
        assert len(parts) == EXPECTED[split] and len(rr) == len(parts) * 2
        assert seen.isdisjoint(parts)
        seen.update(parts)
        for blind, through in zip(rr[::2], rr[1::2]):
            assert blind["state"][:3] == through["state"][:3]
            assert blind["state"][3] < through["state"][3]
            for attr in ("group", "upper", "lower", "finish"):
                assert blind[attr] == through[attr]
    device = torch.device(args.device)
    extended, meta = load_checkpoint(args.checkpoint, device)
    assert meta["step"] == 4096 and meta["env"] == "cad3d"
    digest = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    official = json.loads((args.checkpoint.parent / "scores.json").read_text())
    assert digest == official["checkpoint_sha256"]["extended"]
    nets = {
        "extended": extended.eval(),
        "random": build_scaled_world_model(4, MODEL_PRESETS["vit-tiny"], seed=99)
        .to(device)
        .eval(),
    }
    data, ties = {}, {}
    with tempfile.TemporaryDirectory() as work:
        for split, rg in rows.items():
            data[split], ties[split] = collect(
                rg, nets, Path(work), device, args.batch_size
            )
            print(split, len(rg), "images per view", flush=True)

    labels = {s: np.tile([0, 1], EXPECTED[s]) for s in ("fit", "validation", "test")}
    heads = {
        m: {
            v: fit_readout(
                data["fit"][m][v],
                labels["fit"],
                data["validation"][m][v],
                labels["validation"],
            )
            for v in VIEWS
        }
        for m in MODELS
    }
    calls = {}
    for view in ("upper", "both"):
        _, calls[view] = predict(
            data["reconstruction"]["extended"][view], heads["extended"][view]
        )
    dump(
        args.out / "reconstruction_calls.json",
        [
            {
                "state": r["state"],
                "group": r["group"],
                "upper": bool(calls["upper"][i]),
                "both": bool(calls["both"][i]),
            }
            for i, r in enumerate(rows["reconstruction"])
        ],
    )
    print("reconstruction calls ready", flush=True)
    truth = labels["test"].astype(bool)
    draws = np.random.default_rng(66802).integers(
        EXPECTED["test"], size=(4000, EXPECTED["test"])
    )
    records = [
        dict(r, through=bool(y), predictions={}) for r, y in zip(rows["test"], truth)
    ]
    output = {
        "checkpoint_sha256": digest,
        "groups": EXPECTED,
        "exact_rgb_tie_pairs": ties,
        "models": {},
    }
    for model in MODELS:
        measures = {}
        correct = {}
        for view in VIEWS:
            head = heads[model][view]
            scores, calls = predict(data["test"][model][view], head)
            correct[view] = (calls == truth).reshape(-1, 2).mean(axis=1)
            measures[view] = {
                k: head[k] for k in ("alpha", "threshold", "validation_accuracy")
            }
            measures[view].update(
                accuracy=float(correct[view].mean()),
                accuracy_ci95=interval(correct[view], draws),
                blind_correct=int((~calls[~truth]).sum()),
                through_correct=int(calls[truth].sum()),
            )
            for item, score, call in zip(records, scores, calls):
                item["predictions"].setdefault(model, {})[view] = {
                    "score": float(score),
                    "through": bool(call),
                }
        for single in VIEWS[:2]:
            delta = correct["both"] - correct[single]
            measures[f"both_minus_{single}"] = {
                "accuracy_delta": float(delta.mean()),
                "paired_ci95": interval(delta, draws),
            }
        output["models"][model] = measures
    dump(args.out / "test_predictions.json", records)
    dump(args.out / "scores.json", output)
    print(json.dumps(output["models"]["extended"], indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument(
        "--checkpoint",
        type=Path,
        default=EXP / "results/exp4_shape_vision/cad3d_extended.pt",
    )
    p.add_argument("--out", type=Path, default=EXP / "results/exp4_two_view")
    run(p.parse_args())
