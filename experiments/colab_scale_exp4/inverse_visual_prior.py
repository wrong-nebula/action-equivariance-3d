"""A frozen shape encoder proposes an inverse CAD edit, refined using RGB only."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from inverse_feature_fit import (
    CAMERAS,
    HI,
    LO,
    calibrate,
    fit,
    metrics,
    render,
    target_sets,
)
from scale_trainer import load_checkpoint
from shape_transfer import ALPHAS, ORIGINAL, panel
from streams import normalize_clip_tensor


def readout(cache, name):
    def data(split):
        feats = np.concatenate(
            [
                np.load(cache / f"{split}_{v}_{name}.npy")
                for v in ("reference", "calibration")
            ]
        )
        y = np.array(
            [r["state"] for v in ("reference", "calibration") for r in panel(split, v)]
        )
        return feats.astype(float), y

    x, y = data("fit")
    v, t = data("validation")
    mean = x.mean(0)
    std = x.std(0).clip(1e-6)
    x = (x - mean) / std
    v = (v - mean) / std

    # Fit blind depth separately because excess through-drill travel is invisible.
    def ridge(train_x, train_y, val_x, val_y):
        mx, my = train_x.mean(0), train_y.mean(0)
        u, s, vh = np.linalg.svd(train_x - mx, full_matrices=False)
        rhs = u.T @ (train_y - my)
        ws = [vh.T @ ((s / (s * s + a))[:, None] * rhs) for a in ALPHAS]
        best = np.argmin(
            [np.mean(((val_x - mx) @ w + my - val_y) ** 2, axis=0) for w in ws], axis=0
        )
        w = np.column_stack([ws[a][:, j] for j, a in enumerate(best)])
        return w, my - mx @ w

    Y = np.c_[y[:, :3], y[:, 3] >= 0.64]
    T = np.c_[t[:, :3], t[:, 3] >= 0.64]
    w, b = ridge(x, Y, v, T)
    wt, bt = ridge(
        x[y[:, 3] < 0.64],
        y[y[:, 3] < 0.64, 3:],
        v[t[:, 3] < 0.64],
        t[t[:, 3] < 0.64, 3:],
    )
    scores = v @ w + b
    thresholds = np.linspace(0.05, 0.95, 91)
    threshold = thresholds[
        np.argmax([((scores[:, 3] >= a) == T[:, 3]).mean() for a in thresholds])
    ]

    def predict(features):
        z = (features - mean) / std
        p = z @ w + b
        p[:, 3] = np.where(
            p[:, 3] >= threshold, 0.74, np.clip((z @ wt + bt)[:, 0], LO[3], 0.61)
        )
        return p.clip(LO, HI)

    return predict


@torch.inference_mode()
def run(cache, out, name, checkpoint, device):
    model, _ = load_checkpoint(checkpoint, device)
    decode = readout(cache, name)
    all_rows = []
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        templates = {}
        for split, (targets, shift) in target_sets().items():
            cameras = [
                CAMERAS[(i // 2) % 4] if shift else None for i in range(len(targets))
            ]
            images = [
                render(work, [p], cam, shift)[0]
                for p, cam in zip(targets, cameras, strict=True)
            ]
            estimates = []
            for start in range(0, len(images), 32):
                x = (
                    torch.from_numpy(np.stack(images[start : start + 32]))
                    .to(device)
                    .permute(0, 3, 1, 2)
                    .float()
                    / 255
                )
                features = model.encode_pixels(
                    normalize_clip_tensor(x)[:, None]
                ).reshape(len(x), -1)
                estimates.extend(decode(features.cpu().numpy()))
            for i, (goal, camera, t, prior) in enumerate(
                zip(images, cameras, targets, estimates, strict=True)
            ):
                if camera not in templates:
                    templates[camera] = calibrate(work, camera, shift)
                state, _ = fit(
                    work,
                    goal,
                    camera,
                    shift,
                    templates[camera],
                    "feature_rgb",
                    90210 + i,
                    prior,
                )
                for method, p in [("direct", prior), ("refined", state)]:
                    all_rows.append(
                        dict(
                            id=i,
                            split=split,
                            model=name + "_" + method,
                            target=t.tolist(),
                            estimate=p.tolist(),
                            **metrics(p, t),
                        )
                    )
            print(split, name, flush=True)
    (out / f"{name}_prior.json").write_text(
        json.dumps(all_rows, separators=(",", ":")) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--name", choices=["original", "extended"], required=True)
    p.add_argument("--checkpoint", type=Path, default=ORIGINAL)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    run(a.cache, a.out, a.name, a.checkpoint, a.device)
