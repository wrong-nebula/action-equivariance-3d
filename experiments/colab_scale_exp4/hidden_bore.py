"""Measure which views contain evidence of the diameter of a blind underside pocket."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
from presets import MODEL_PRESETS
from scale_trainer import build_scaled_world_model, load_checkpoint
from shape_transfer import ALPHAS, BIN, ORIGINAL
from streams import normalize_clip_tensor

SPLITS = {"fit": (400, 920401), "validation": (128, 920403), "test": (384, 920407)}
VIEWS = ("upper", "underside")
MODELS = ("pixels", "untrained", "original", "extended")


def generate(split, view):
    n, seed = SPLITS[split]
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        x, y = rng.uniform([-0.65, -0.42], [0.65, 0.42])
        d = rng.uniform(0.19, 0.56)
        az, el = rng.uniform(-180, 180), rng.uniform(30, 70)
        r = rng.uniform(0.18, 0.35)
        delta = rng.uniform(0.05, 0.12)
        for radius in (r, r + delta):
            rows.append(
                {
                    "state": [x, y, radius, d],
                    "camera": [az, el if view == "upper" else -el],
                    "double_bore": False,
                    "bare": True,
                    "underside_bore": True,
                }
            )
    return rows


@torch.inference_mode()
def extract(out, names, ckpt, device):
    nets = {}
    for m in names:
        if m == "pixels":
            continue
        if m == "untrained":
            net = build_scaled_world_model(4, MODEL_PRESETS["vit-tiny"], seed=99).to(
                device
            )
        else:
            net, _ = load_checkpoint(ORIGINAL if m == "original" else ckpt, device)
        nets[m] = net.eval()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for split in SPLITS:
            for view in VIEWS:
                rows = generate(split, view)
                features = {m: [] for m in names}
                ties = []
                changed_counts = []
                peak_differences = []
                for i in range(0, len(rows), 32):
                    rr = rows[i : i + 32]
                    q = work / "req.json"
                    q.write_text(json.dumps(rr))
                    subprocess.run([BIN, "vision-panel", q, work], check=True)
                    rgb = np.fromfile(work / "rgb.bin", np.uint8).reshape(
                        len(rr), 128, 128, 3
                    )
                    labels = np.asarray(json.loads((work / "labels.json").read_text()))
                    assert not labels[:, 4].any()
                    np.testing.assert_allclose(
                        labels[:, 0], [r["state"][2] for r in rr]
                    )
                    difference = np.abs(rgb[::2].astype(np.int16) - rgb[1::2])
                    changed = np.any(difference > 0, axis=3).sum((1, 2))
                    same = changed == 0
                    ties.extend(same)
                    changed_counts.extend(changed)
                    peak_differences.extend(difference.max((1, 2, 3)))
                    if "pixels" in names:
                        features["pixels"].append(
                            rgb.reshape(-1, 8, 16, 8, 16, 3)
                            .mean((2, 4))
                            .reshape(len(rr), -1)
                        )
                    x = normalize_clip_tensor(
                        torch.from_numpy(rgb).to(device).permute(0, 3, 1, 2).float()
                        / 255
                    )
                    for m, net in nets.items():
                        z = (
                            net.encode_pixels(x[:, None])
                            .reshape(len(rr), -1)
                            .cpu()
                            .numpy()
                        )
                        # Identical bytes receive identical scores, regardless of roundoff.
                        z[1::2][same] = z[::2][same]
                        features[m].append(z)
                for m, blocks in features.items():
                    np.save(
                        out / f"{split}_{view}_{m}.npy",
                        np.concatenate(blocks).astype(np.float32),
                    )
                np.save(out / f"{split}_{view}_ties.npy", ties)
                np.savez(
                    out / f"{split}_{view}_pixel_differences.npz",
                    changed_pixels=changed_counts,
                    peak_channel_difference=peak_differences,
                )


def score(out, result):
    rows = []
    pixel_statistics = {}
    for view in VIEWS:
        with np.load(out / f"test_{view}_pixel_differences.npz") as pair_differences:
            pixel_statistics[view] = {
                key: a.tolist() for key, a in pair_differences.items()
            }
        yy = {s: np.array([r["state"][2] for r in generate(s, view)]) for s in SPLITS}
        for m in MODELS:
            x, v, t = [
                np.load(out / f"{s}_{view}_{m}.npy").astype(float) for s in SPLITS
            ]
            mu = x.mean(0)
            scale = x.std(0).clip(1e-6)
            x = (x - mu) / scale
            u, s, vh = np.linalg.svd(x, full_matrices=False)
            y = yy["fit"]
            ym = y.mean()
            rhs = u.T @ (y - ym)
            w = np.stack([vh.T @ (s / (s * s + a) * rhs) for a in ALPHAS])
            idx = np.argmin(
                np.mean(
                    ((v - mu) / scale @ w.T + ym - yy["validation"][:, None]) ** 2,
                    axis=0,
                )
            )
            pred = (t - mu) / scale @ w[idx] + ym
            d = pred[1::2] - pred[::2]
            wins = (d > 0) + 0.5 * (d == 0)
            boot = np.random.default_rng(73).integers(len(wins), size=(1000, len(wins)))
            r2 = 1 - np.sum((pred - yy["test"]) ** 2) / np.sum(
                (yy["test"] - yy["test"].mean()) ** 2
            )
            rows.append(
                {
                    "view": view,
                    "model": m,
                    "r2": r2,
                    "paired_accuracy": wins.mean(),
                    "ci95": np.quantile(wins[boot].mean(1), [0.025, 0.975]).tolist(),
                    "identical_rgb_pairs": int(
                        np.load(out / f"test_{view}_ties.npy").sum()
                    ),
                }
            )
    (result / "hidden_bore.json").write_text(
        json.dumps(
            {
                "splits": SPLITS,
                "metrics": rows,
                "test_pixel_differences": pixel_statistics,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["extract", "score"])
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path)
    p.add_argument("--models", choices=MODELS, nargs="+", default=MODELS)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    if a.stage == "extract":
        a.cache.mkdir(exist_ok=True, parents=True)
        extract(a.cache, a.models, a.checkpoint, a.device)
    else:
        score(a.cache, a.out)
