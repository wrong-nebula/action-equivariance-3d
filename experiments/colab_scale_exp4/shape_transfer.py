"""Frozen RGB probes for matched CAD shapes across camera, finish, and construction."""

import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BIN = HERE.parents[2] / "target/release/forma-jepa"
ORIGINAL = HERE / "colab_t4_1m_run/checkpoints/cad3d_levjepa16.pt"
SPLITS = {"fit": (640, 810221), "validation": (192, 810223), "test": (512, 810229)}
VIEWS = ("reference", "camera", "finish", "camera_finish", "double_camera_finish")
TARGETS = ("radius", "edge_ligament", "volume", "section_area", "breakthrough")
MODELS = ("pixels", "untrained", "original", "extended")
# All four elevations lie outside the augmented training range of 28–70 degrees.
CAMERAS = ((35, 18), (146, 22), (215, 76), (312, 80))
ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0)


def panel(split, condition):
    n, seed = SPLITS[split]
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        x = rng.choice([-1, 1]) * rng.uniform(0.38, 0.71)
        y = rng.uniform(-0.44, 0.44)
        radius = rng.uniform(0.18, 0.48)
        choices = (
            ((68, 34), (173, 42), (255, 56), (331, 65))
            if condition == "calibration"
            else CAMERAS
        )
        camera = choices[rng.integers(len(choices))]
        for depth in (rng.uniform(0.18, 0.60), rng.uniform(0.70, 0.86)):
            rows.append(
                {
                    "state": [x, y, radius, depth],
                    "camera": camera
                    if "camera" in condition or condition == "calibration"
                    else None,
                    "bare": "finish" in condition or condition == "calibration",
                    "double_bore": condition.startswith("double"),
                }
            )
    return rows


def extract(out, models, extended, device):
    import torch
    from presets import MODEL_PRESETS
    from scale_trainer import build_scaled_world_model, load_checkpoint
    from streams import normalize_clip_tensor

    device = torch.device(device)
    nets = {}
    for name in models:
        if name == "pixels":
            continue
        if name == "untrained":
            model = build_scaled_world_model(4, MODEL_PRESETS["vit-tiny"], seed=99).to(
                device
            )
        else:
            model, _ = load_checkpoint(
                ORIGINAL if name == "original" else extended, device
            )
        nets[name] = model.eval()
    keys = set()
    for split in SPLITS:
        for cond in VIEWS if split == "test" else ("reference", "calibration"):
            rows = panel(split, cond)
            if cond == "reference":
                shapes = {tuple(r["state"][:3]) for r in rows}
                assert len(shapes) == SPLITS[split][0] and keys.isdisjoint(shapes)
                keys.update(shapes)
            feats = {m: [] for m in models}
            labels = []
            changed_pixels = []
            with tempfile.TemporaryDirectory() as tmp, torch.inference_mode():
                work = Path(tmp)
                for i in range(0, len(rows), 32):
                    batch = rows[i : i + 32]
                    req = work / "batch.json"
                    req.write_text(json.dumps(batch))
                    subprocess.run([BIN, "vision-panel", req, work], check=True)
                    y = json.loads((work / "labels.json").read_text())
                    labels.extend(y)
                    px = np.fromfile(work / "rgb.bin", np.uint8).reshape(
                        len(batch), 128, 128, 3
                    )
                    changed = np.any(px[::2] != px[1::2], axis=-1).mean(axis=(1, 2))
                    changed_pixels.extend(changed)
                    if "pixels" in feats:
                        feats["pixels"].append(
                            px.reshape(-1, 8, 16, 8, 16, 3)
                            .mean(axis=(2, 4))
                            .reshape(len(batch), -1)
                        )
                    x = normalize_clip_tensor(
                        torch.from_numpy(px).to(device).permute(0, 3, 1, 2).float()
                        / 255.0
                    )
                    for name, model in nets.items():
                        z = model.encode_pixels(x[:, None]).reshape(len(batch), -1)
                        values = z.cpu().numpy()
                        equal_rgb = changed == 0
                        values[1::2][equal_rgb] = values[::2][equal_rgb]
                        feats[name].append(values)
            np.save(out / f"{split}_{cond}_visible.npy", np.asarray(changed_pixels))
            labels = np.asarray(labels)
            assert np.array_equal(labels[:, -1], np.tile([0, 1], len(rows) // 2))
            if cond != "reference":
                ref = np.load(out / f"{split}_reference_labels.npy")
                np.testing.assert_allclose(
                    labels if cond != VIEWS[-1] else labels[:, [0, 1, 4]],
                    ref if cond != VIEWS[-1] else ref[:, [0, 1, 4]],
                    atol=1e-8,
                )
            meta = out / f"{split}_{cond}_labels.npy"
            if meta.exists():
                np.testing.assert_array_equal(np.load(meta), labels)
            else:
                np.save(meta, labels)
            for name, parts in feats.items():
                np.save(
                    out / f"{split}_{cond}_{name}.npy",
                    np.concatenate(parts).astype(np.float32),
                )
            print(split, cond, len(rows), models, flush=True)


def score(y, p):
    # Shape pairs are adjacent and ordered blind, through. Ties earn half credit.
    r2 = 1 - np.sum((p[:, :4] - y[:, :4]) ** 2, axis=0) / np.sum(
        (y[:, :4] - y[:, :4].mean(0)) ** 2, axis=0
    )
    margin = p[1::2, -1] - p[::2, -1]
    return np.r_[r2, ((margin > 0) + 0.5 * (margin == 0)).mean()]


def retrieval(gallery, queries):
    """Rank the correct shape among 512 candidates of the same topology."""

    def normalize(x):
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)

    # Fit-set centering is applied by the caller. Average rank for equal similarities.
    ranks = []
    for k in (0, 1):
        sim = normalize(queries[k::2]) @ normalize(gallery[k::2]).T
        diagonal = sim.diagonal()[:, None]
        ranks.append(1 + (sim > diagonal).sum(1) + 0.5 * ((sim == diagonal).sum(1) - 1))
    ranks = np.stack(ranks, axis=1)
    return {
        "top1": float((ranks <= 1).mean()),
        "top10": float((ranks <= 10).mean()),
        "median_rank": float(np.median(ranks)),
    }


def evaluate(out, result, extended, models, calibrated=False):
    def get(split, view, suffix):
        return np.load(out / f"{split}_{view}_{suffix}.npy").astype(float)

    def probe_data(split, suffix):
        views = ("reference", "calibration") if calibrated else ("reference",)
        return np.concatenate([get(split, v, suffix) for v in views])

    rng = np.random.default_rng(9017)
    counts = SPLITS["test"][0]
    samples = rng.integers(counts, size=(1000, counts))
    boot = 2 * samples[:, :, None] + np.arange(2)
    boot = boot.reshape(len(samples), -1)
    preds, scores, boots, alphas = {}, {}, {}, {}
    matches = {}
    for model in models:
        X = probe_data("fit", model)
        y = probe_data("fit", "labels")
        mu, sd = X.mean(0), X.std(0).clip(1e-6)
        X = (X - mu) / sd
        # One decomposition fits the full validation-selected ridge grid.
        u, s, vh = np.linalg.svd(X, full_matrices=False)
        right = u.T @ (y - y.mean(0))
        weights = [vh.T @ ((s / (s * s + a))[:, None] * right) for a in ALPHAS]
        va = (probe_data("validation", model) - mu) / sd
        val_y = probe_data("validation", "labels")
        best = np.argmax([score(val_y, va @ w + y.mean(0)) for w in weights], axis=0)
        W = np.column_stack([weights[a][:, j] for j, a in enumerate(best)])
        alphas[model] = dict(zip(TARGETS, np.array(ALPHAS)[best].tolist()))
        for view in VIEWS:
            key = (model, view)
            if view not in ("reference", "double_camera_finish"):
                matches.setdefault(model, {})[view] = retrieval(
                    get("test", "reference", model) - mu, get("test", view, model) - mu
                )
            Y = get("test", view, "labels")
            P = (get("test", view, model) - mu) / sd @ W + y.mean(0)
            preds[key] = P
            scores[key] = score(Y, P)
            boots[key] = np.stack([score(Y[b], P[b]) for b in boot])
    result.mkdir(exist_ok=True, parents=True)
    measurements = []
    for (model, view), values in scores.items():
        for j, t in enumerate(TARGETS):
            draws = boots[model, view][:, j]
            delta = draws - boots["original", view][:, j]
            measurements.append(
                {
                    "model": model,
                    "condition": view,
                    "target": t,
                    "score": float(values[j]),
                    "ci95": np.quantile(draws, [0.025, 0.975]).tolist(),
                    "delta_from_original": float(
                        values[j] - scores["original", view][j]
                    ),
                    "paired_delta_ci95": np.quantile(delta, [0.025, 0.975]).tolist(),
                }
            )
    hashes = {
        key: hashlib.sha256(p.read_bytes()).hexdigest()
        for key, p in [("original", ORIGINAL), ("extended", extended)]
        if key in models
    }
    (result / "scores.json").write_text(
        json.dumps(
            {
                "splits": SPLITS,
                "cameras": CAMERAS,
                "checkpoint_sha256": hashes,
                "ridge_alpha": alphas,
                "metrics": measurements,
                "retrieval": matches,
                "exact_rgb_tie_pairs": {
                    v: int((np.load(out / f"test_{v}_visible.npy") == 0).sum())
                    for v in VIEWS
                },
            },
            indent=2,
        )
        + "\n"
    )
    np.savez_compressed(
        result / "test_predictions.npz",
        **{f"{model}_{view}": p for (model, view), p in preds.items()},
        **{f"labels_{view}": get("test", view, "labels") for view in VIEWS},
    )
    return measurements


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["extract", "score"])
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path)
    p.add_argument("--models", choices=MODELS, nargs="+", default=list(MODELS))
    p.add_argument("--extended", type=Path)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    if a.stage == "extract":
        a.cache.mkdir(parents=True, exist_ok=True)
        extract(a.cache, a.models, a.extended, a.device)
    else:
        evaluate(a.cache, a.out, a.extended, a.models)
        evaluate(a.cache, a.out / "calibrated", a.extended, a.models, calibrated=True)
