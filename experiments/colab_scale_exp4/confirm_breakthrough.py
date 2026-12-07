"""Confirm a matched-pair linear bore readout on independently sampled CADs."""

import argparse
import hashlib
import json
import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import shape_transfer as base

SEED = 91023117
N = 512
CONDITIONS = ("reference", "camera_finish")
OUT = base.HERE.parent / "results/exp4_pair_confirmation"
EXTENDED = base.HERE.parent / "results/exp4_shape_vision/cad3d_extended.pt"


def confirmation_rows(view):
    rng = np.random.default_rng(SEED)
    rows = []
    for _ in range(N):
        x = rng.choice([-1, 1]) * rng.uniform(0.38, 0.71)
        y, radius = rng.uniform(-0.44, 0.44), rng.uniform(0.18, 0.48)
        camera = base.CAMERAS[rng.integers(len(base.CAMERAS))]
        for depth in (rng.uniform(0.18, 0.60), rng.uniform(0.70, 0.86)):
            rows.append(
                {
                    "state": [x, y, radius, depth],
                    "camera": camera if view == "camera_finish" else None,
                    "bare": view == "camera_finish",
                    "double_bore": False,
                }
            )
    return rows


def extract(args):
    import torch
    from presets import MODEL_PRESETS
    from scale_trainer import build_scaled_world_model, load_checkpoint
    from streams import normalize_clip_tensor

    previous = {
        tuple(r["state"][:3])
        for split in base.SPLITS
        for r in base.panel(split, "reference")
    }
    groups = {tuple(r["state"][:3]) for r in confirmation_rows("reference")}
    assert len(groups) == N and previous.isdisjoint(groups)
    device = torch.device(args.device)
    nets = {}
    checkpoints = {}
    for name in args.models:
        if name == "pixels":
            continue
        if name == "untrained":
            model = build_scaled_world_model(4, MODEL_PRESETS["vit-tiny"], seed=99).to(
                device
            )
        else:
            path = base.ORIGINAL if name == "original" else args.extended
            model, meta = load_checkpoint(path, device)
            checkpoints[name] = hashlib.sha256(path.read_bytes()).hexdigest()
            if name == "extended":
                assert meta["step"] == 4096 and meta["env"] == "cad3d"
                gold = json.loads((path.parent / "scores.json").read_text())
                assert checkpoints[name] == gold["checkpoint_sha256"]["extended"]
        nets[name] = model.eval()
    args.cache.mkdir(exist_ok=True, parents=True)
    # Check one batch against the reference fit cache, including the final
    # encoder, so a stale intermediate training feature file cannot slip in.
    checks = [("fit_reference", base.panel("fit", "reference")[:8])]
    panels = checks + [(v, confirmation_rows(v)) for v in CONDITIONS]
    reference_labels = None
    for view, rows in panels:
        feats = {name: [] for name in args.models}
        truth = []
        identical = 0
        with tempfile.TemporaryDirectory() as tmp, torch.inference_mode():
            tmp = Path(tmp)
            for j in range(0, len(rows), 32):
                batch = rows[j : j + 32]
                (tmp / "req.json").write_text(json.dumps(batch))
                subprocess.run(
                    [base.BIN, "vision-panel", tmp / "req.json", tmp], check=True
                )
                truth.extend(json.loads((tmp / "labels.json").read_text()))
                px = np.fromfile(tmp / "rgb.bin", np.uint8).reshape(
                    len(batch), 128, 128, 3
                )
                identical += int(np.all(px[::2] == px[1::2], axis=(1, 2, 3)).sum())
                if "pixels" in feats:
                    feats["pixels"].append(
                        px.reshape(-1, 8, 16, 8, 16, 3)
                        .mean((2, 4))
                        .reshape(len(px), -1)
                    )
                x = normalize_clip_tensor(
                    torch.from_numpy(px).to(device).permute(0, 3, 1, 2).float() / 255
                )
                for name, model in nets.items():
                    feats[name].append(
                        model.encode_pixels(x[:, None])
                        .reshape(len(px), -1)
                        .cpu()
                        .numpy()
                    )
        y = np.asarray(truth)
        assert np.array_equal(y[:, 4], np.tile([0, 1], len(rows) // 2))
        if view == "reference":
            reference_labels = y
        if view == "camera_finish":
            np.testing.assert_array_equal(reference_labels, y)
        for name, parts in feats.items():
            x = np.concatenate(parts).astype(np.float32)
            if view == "fit_reference":
                np.testing.assert_allclose(
                    x,
                    np.load(args.fit_cache / f"{view}_{name}.npy")[: len(x)],
                    rtol=0.001,
                    atol=1e-4,
                )
            else:
                np.save(args.cache / f"{view}_{name}.npy", x)
        if view in CONDITIONS:
            np.save(args.cache / f"{view}_labels.npy", y)
            (args.cache / f"{view}_ties.json").write_text(json.dumps(identical))
            print(view, len(rows), identical, "identical RGB pairs", flush=True)
    for name, digest in checkpoints.items():
        (args.cache / f"{name}_checkpoint.sha256").write_text(digest + "\n")


def paired_wins(p):
    margin = p[1::2] - p[::2]
    return (margin > 0).astype(float) + 0.5 * (margin == 0)


def set_threshold(scores, y):
    # Scan both outer thresholds and midpoints of consecutive distinct scores.
    s = np.unique(scores)
    mid = np.r_[
        np.nextafter(s[0], -np.inf), (s[:-1] + s[1:]) / 2, np.nextafter(s[-1], np.inf)
    ]
    acc = ((scores[:, None] >= mid) == y[:, None]).mean(0)
    best = np.flatnonzero(acc == acc.max())
    center = (scores[y == 0].mean() + scores[y == 1].mean()) / 2
    return float(mid[best[np.argmin(abs(mid[best] - center))]])


def learn(x, y, v, vy, kind):
    mu = x.mean(axis=0)
    sd = x.std(axis=0).clip(1e-6)
    x = (x - mu) / sd
    v = (v - mu) / sd
    if kind == "pair":
        design = x[1::2] - x[::2]
        target = np.ones(len(design))
        intercept = 0.0
    else:
        design = x
        intercept = y.mean()
        target = y - intercept
    u, s, vh = np.linalg.svd(design, full_matrices=False)
    right = u.T @ target
    weights = np.stack([vh.T @ (s / (s * s + a) * right) for a in base.ALPHAS])
    val = v @ weights.T + intercept
    qualities = [paired_wins(p).mean() for p in val.T]
    i = int(np.argmax(qualities))
    threshold = set_threshold(val[:, i], vy)
    return mu, sd, weights[i], intercept, threshold, base.ALPHAS[i]


def evaluate(args):
    def get(split, name):
        return np.concatenate(
            [
                np.load(args.fit_cache / f"{split}_{condition}_{name}.npy")
                for condition in ("reference", "calibration")
            ]
        ).astype(float)

    fy = get("fit", "labels")[:, 4]
    vy = get("validation", "labels")[:, 4]
    for split, y in (("fit", fy), ("validation", vy)):
        assert y.size == 4 * base.SPLITS[split][0]
        assert np.array_equal(y, np.tile([0, 1], len(y) // 2))
    draws = np.random.default_rng(2901201).integers(N, size=(2000, N))
    args.out.mkdir(exist_ok=True, parents=True)
    for model in args.models:
        entries = {}
        pred = {}
        fit_x = get("fit", model)
        val_x = get("validation", model)
        readouts = {
            name: learn(fit_x, fy, val_x, vy, name) for name in ("ridge", "pair")
        }
        for view in CONDITIONS:
            pred[view] = {}
            y = np.load(args.cache / f"{view}_labels.npy")[:, 4]
            test = np.load(args.cache / f"{view}_{model}.npy").astype(float)
            assert np.array_equal(y, np.tile([0, 1], N))
            results = {}
            for name, (mu, sd, w, b, threshold, alpha) in readouts.items():
                p = (test - mu) / sd @ w + b
                assert np.isfinite(p).all() and math.isfinite(threshold)
                wins = paired_wins(p)
                correct = ((p >= threshold) == y).reshape(-1, 2).mean(1)
                pred[view][name] = p
                results[name] = np.stack([wins, correct])
                entries.setdefault(view, {})[name] = {
                    "win_rate": float(wins.mean()),
                    "standalone_accuracy": float(correct.mean()),
                    "threshold": threshold,
                    "alpha": alpha,
                    "correct_images": int(correct.sum() * 2),
                    "pair_win_credits": float(wins.sum()),
                }
            gain = results["pair"] - results["ridge"]
            boot = gain[:, draws].mean(axis=2)
            entries[view]["delta"] = {
                k: {
                    "estimate": float(gain[i].mean()),
                    "ci95": np.quantile(boot[i], [0.025, 0.975]).tolist(),
                }
                for i, k in enumerate(("win_rate", "standalone_accuracy"))
            }
            entries[view]["identical_rgb_pairs"] = json.loads(
                (args.cache / f"{view}_ties.json").read_text()
            )
        meta = {"seed": SEED, "groups": N, "model": model, "conditions": entries}
        if model in ("original", "extended"):
            file = base.ORIGINAL if model == "original" else args.extended
            digest = hashlib.sha256(file.read_bytes()).hexdigest()
            assert (
                digest
                == (args.cache / f"{model}_checkpoint.sha256").read_text().strip()
            )
            meta["checkpoint_sha256"] = digest
        (args.out / f"{model}.json").write_text(json.dumps(meta, indent=2) + "\n")
        np.savez_compressed(
            args.out / f"{model}_scores.npz",
            **{
                v + "_" + k: p
                for v, methods in pred.items()
                for k, p in methods.items()
            },
        )
        print(
            model,
            {
                v: [
                    (
                        k,
                        round(entries[v][k]["win_rate"], 3),
                        round(entries[v][k]["standalone_accuracy"], 3),
                    )
                    for k in ("ridge", "pair")
                ]
                for v in CONDITIONS
            },
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("extract", "evaluate"))
    p.add_argument("--fit-cache", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument(
        "--models", nargs="+", choices=base.MODELS, default=list(base.MODELS)
    )
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--extended", type=Path, default=EXTENDED)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    {"extract": extract, "evaluate": evaluate}[args.stage](args)
