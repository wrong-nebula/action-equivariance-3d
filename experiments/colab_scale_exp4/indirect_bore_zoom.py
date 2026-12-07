"""Localize one bore by rectifying two calibrated captures, then classify magnified patches."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from bore_patch_mil import CKPT, ROOT, fit_head, logits
from indirect_bore_classifier import check_panels, export_recon, grayscale, tokens
from indirect_bore_panel import get_panel, render
from presets import MODEL_PRESETS
from scale_trainer import build_scaled_world_model, load_checkpoint
from scipy.ndimage import gaussian_filter, map_coordinates
from streams import normalize_clip_tensor
from two_view_classification import dump, interval

OUT = ROOT / "results/exp4_indirect_zoom"
FULL = ROOT / "results/exp4_indirect_bores"
VIEWS = ("upper", "lower")
MODELS = ("trained", "random")
SPLITS = ("fit", "validation", "test", "confirmation", "reconstruction")
PITCH = 0.025
AX = np.linspace(-1.3, 1.3, 105)
AY = np.linspace(-1, 1, 81)
XX, YY = np.meshgrid(AX, AY)
INTERIOR = (np.abs(XX) <= 1.00000001) & (np.abs(YY) <= 0.70000001)
COORDS = np.stack((XX, YY, np.full_like(XX, 0.32)))
OFFSETS = (np.arange(128, dtype=np.float32) + 0.5) * 40 / 128 - 20
DX, DY = np.meshgrid(OFFSETS, OFFSETS)


def camera_basis(camera):
    az, el = np.radians(camera)
    right = np.array([np.sin(az), -np.cos(az), 0])
    fwd = np.array([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), -np.sin(el)])
    up = np.cross(right, fwd)
    half = np.array([1.65, 1.35, 0.55])
    scale = 0.92 * 128 / (2 * max(abs(right) @ half, abs(up) @ half))
    return np.stack((-up, right)) * scale


def rectified_pair(frames, cameras):
    aligned = []
    bases = []
    for rgb, cam in zip(frames, cameras, strict=True):
        basis = camera_basis(cam)
        source = 63.5 + (basis @ COORDS.reshape(3, -1)).reshape(2, *XX.shape)
        gray = rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
        aligned.append(map_coordinates(gray, source, order=1, mode="nearest"))
        bases.append(basis)
    return aligned, bases


def locate(aligned, smooth, window):
    # On a common plane, smoothing both registered images and subtracting is
    # equivalent to smoothing their signed residual before computing magnitude.
    residual = np.abs(gaussian_filter(aligned[0] - aligned[1], smooth / PITCH))
    average = gaussian_filter(residual, window / PITCH)
    where = np.argmax(np.where(INTERIOR, average, -np.inf))
    return np.array([XX.ravel()[where], YY.ravel()[where]])


def fit_localizer(rows):
    sample = rows[::2][:96]
    assert len({r["group"] for r in sample}) == len(sample)
    choices = [(s, w) for s in (0.04, 0.08) for w in (0.12, 0.20, 0.28)]
    errors = {k: [] for k in choices}
    for i in range(0, len(sample), 24):
        batch = sample[i : i + 24]
        views = [render(None, batch, v) for v in VIEWS]
        for j, r in enumerate(batch):
            aligned, _ = rectified_pair([x[j] for x in views], [r[v] for v in VIEWS])
            for k in choices:
                errors[k].append(np.linalg.norm(locate(aligned, *k) - r["state"][:2]))
    best = min(choices, key=lambda k: np.mean(errors[k]))
    return best, {str(k): float(np.mean(v)) for k, v in errors.items()}


def zoom_batch(observed, calibration, choice):
    """Inference input is just two RGB arrays and paired camera poses for each part."""
    total = len(calibration)
    normalized = [grayscale(rgb)[..., 0] for rgb in observed]
    zoom = [np.empty((total, 128, 128), dtype=np.float32) for v in VIEWS]
    estimates = []
    for j, cameras in enumerate(calibration):
        aligned, bases = rectified_pair([im[j] for im in observed], cameras)
        center = locate(aligned, *choice)
        estimates.append(center)
        for k, basis in enumerate(bases):
            cy, cx = 63.5 + basis @ np.r_[center, 0.32]
            source = np.stack((cy + DY, cx + DX))
            zoom[k][j] = map_coordinates(
                normalized[k][j].astype(np.float32), source, order=1, mode="nearest"
            )
    return zoom, np.stack(estimates)


@torch.inference_mode()
def extract(encoders, rows, choice, device, projections=None):
    pieces = {m: [] for m in MODELS}
    centers = []
    for i in range(0, len(rows), 24):
        batch = rows[i : i + 24]
        rgbs = [render(None, batch, v) for v in VIEWS]
        zoom, est = zoom_batch(rgbs, [[r[v] for v in VIEWS] for r in batch], choice)
        centers.append(est)
        # Both model inputs use grayscale triplets like the primary classifier.
        x = (
            torch.from_numpy(np.concatenate(zoom))
            .to(device)
            .unsqueeze(1)
            .expand(-1, 3, -1, -1)
            / 255.0
        )
        x = normalize_clip_tensor(x)
        for m, enc in encoders.items():
            z = tokens(enc, x)
            if projections is not None:
                z = (z @ projections[m]).half()
            upper, lower = z.split(len(batch))
            pieces[m].append(torch.stack((upper, lower), dim=1).cpu())
    return {m: torch.cat(blocks) for m, blocks in pieces.items()}, np.concatenate(
        centers
    )


def run(out, device):
    out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    rows = {s: get_panel(s) for s in SPLITS}
    check_panels(rows)
    truth = {s: np.array([r["state"][3] >= 0.64 for r in rr]) for s, rr in rows.items()}
    fit_choice, fit_errors = fit_localizer(rows["fit"])
    print("Fitting-only localization widths", fit_choice, fit_errors, flush=True)
    full, metadata = load_checkpoint(CKPT, device)
    digest = hashlib.sha256(CKPT.read_bytes()).hexdigest()
    base = json.loads((FULL / "scores.json").read_text())
    assert metadata["step"] == 4096 and digest == base["checkpoint_sha256"]
    encs = {
        "trained": full.encoder.eval(),
        "random": build_scaled_world_model(4, MODEL_PRESETS["vit-tiny"], seed=99)
        .encoder.to(device)
        .eval(),
    }
    ids = np.random.default_rng(1442).choice(len(rows["fit"]), 128, replace=False)
    points, _ = extract(encs, [rows["fit"][i] for i in ids], fit_choice, device)
    proj = {}
    for m, z in points.items():
        points_flat = z.numpy().astype(float).reshape(-1, 192)
        vals, vecs = np.linalg.eigh(points_flat.T @ points_flat / len(points_flat))
        proj[m] = torch.as_tensor(
            vecs[:, -48:] / np.sqrt(vals[-48:].clip(1e-6)),
            device=device,
            dtype=torch.float32,
        )
    del points, points_flat
    xs = {}
    for s in ("fit", "validation"):
        xs[s], _ = extract(encs, rows[s], fit_choice, device, proj)
        print(s, "features ready", flush=True)
    heads = {}
    choices = {}
    for m in MODELS:
        heads[m], choices[m] = fit_head({s: v[m] for s, v in xs.items()}, truth)
        torch.save(
            {
                "matrix": proj[m].cpu(),
                "head_state_dict": heads[m].state_dict(),
                "center_widths": fit_choice,
                **choices[m],
            },
            out / f"{m}_readout.pt",
        )
        print(m, "validation selection", choices[m], flush=True)
    del xs
    summary = {
        "checkpoint_sha256": digest,
        "fit_localizer_mean_error": fit_errors,
        "selected_widths": list(fit_choice),
        "heads": choices,
        "panels": {},
    }
    dump(out / "selection.json", summary)
    for s in ("reconstruction", "test", "confirmation"):
        inputs, centers = extract(encs, rows[s], fit_choice, device, proj)
        n = len(centers)
        state = np.array([r["state"] for r in rows[s]])
        data = {
            "state": state,
            "group": np.array([r["group"] for r in rows[s]]),
            "estimated_xy": centers,
        }
        results = {}
        paired = {}
        scores = {}
        calls = {}
        grouped = {}
        draws = np.random.default_rng(7767).integers(n // 2, size=(4000, n // 2))
        baseline = np.load(FULL / f"{s}_logits.npz") if s != "reconstruction" else None
        if baseline is not None:
            np.testing.assert_array_equal(state, baseline["state"])
        for m in MODELS:
            scores[m] = logits(heads[m], inputs[m])
            calls[m] = scores[m] >= choices[m]["threshold"]
            data[m] = scores[m]
            data[m + "_threshold"] = np.array(choices[m]["threshold"])
            hit = calls[m] == truth[s]
            g = hit.reshape(-1, 2).mean(1)
            grouped[m] = g
            results[m] = {
                "correct": int(hit.sum()),
                "parts": n,
                "blind_correct": int(hit[~truth[s]].sum()),
                "through_correct": int(hit[truth[s]].sum()),
                "accuracy_ci95": interval(g, draws),
            }
            ref = (
                baseline[m]
                if baseline is not None
                else np.load(FULL / f"reconstruction_{m}_logits.npy")
            )
            full_hit = (ref >= base["heads"][m]["threshold"]) == truth[s]
            delta = g - full_hit.reshape(-1, 2).mean(1)
            paired[m + "_zoom_minus_full"] = {
                "full_correct": int(full_hit.sum()),
                "difference": float(delta.mean()),
                "ci95": interval(delta, draws),
            }
        if s == "reconstruction":
            export_recon(out, rows[s], calls)
        np.savez_compressed(out / f"{s}_scores.npz", **data)
        err = np.linalg.norm(centers - state[:, :2], axis=1)
        zero = np.linalg.norm(state[:, :2], axis=1)
        delta = grouped["trained"] - grouped["random"]
        paired["trained_minus_random"] = {
            "difference": float(delta.mean()),
            "ci95": interval(delta, draws),
        }
        summary["panels"][s] = {
            "models": results,
            "paired": paired,
            "mean_localization_error": float(err.mean()),
            "median_localization_error": float(np.median(err)),
            "image_center_mean_error": float(zero.mean()),
        }
        dump(out / "scores.json", summary)
        print(s, results, paired, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--device", default="mps")
    a = p.parse_args()
    run(a.out, torch.device(a.device))
