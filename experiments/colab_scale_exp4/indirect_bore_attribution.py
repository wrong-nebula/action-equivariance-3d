"""Audit which pixels change across siblings and test the frozen individual classifiers."""

import json
from pathlib import Path

import numpy as np
import torch
from matplotlib.path import Path as PolygonPath
from scipy.ndimage import binary_dilation

from check_textured_renderer import project_samples
from indirect_bore_classifier import CKPT, MODEL_PRESETS, build_scaled_world_model, load_checkpoint, score_captures
from indirect_bore_panel import get_panel, render
from inverse_feature_fit import RING

ROOT = Path(__file__).resolve().parents[1] / "results"
OUT = ROOT / "indirect_bore_followup"
MODELS = ROOT / "exp4_indirect_bores"
VIEWS = ("upper", "lower")


def pixels(vertices):
    center = np.indices((128, 128)).reshape(2, -1).T
    return PolygonPath(vertices).contains_points(center).reshape(128, 128)


def mouth_region(row, view):
    x, y, radius, _ = row["state"]
    xy = np.array([x, y]) + radius * RING
    rim = project_samples(np.column_stack((xy, np.full(len(xy), 0.32))), row[view]).T
    return binary_dilation(pixels(rim), iterations=2)


def build_exchange():
    parts = get_panel("confirmation")
    images, hybrid, details = {}, {}, {}
    for view in VIEWS:
        frames = np.concatenate([render(None, parts[k:k + 32], view) for k in range(0, len(parts), 32)])
        exchanged = frames.copy()
        details[view] = []
        for index in range(0, len(parts), 2):
            mask = mouth_region(parts[index], view)
            assert mask.any()
            a, b = frames[index:index + 2]
            exchanged[index][mask] = b[mask]
            exchanged[index + 1][mask] = a[mask]
            delta = np.abs(a.astype(np.int16) - b).max(axis=-1)
            details[view].append({
                "outside_mouth_changed": int(np.count_nonzero(delta[~mask])),
                "inside_mouth_changed": int(np.count_nonzero(delta[mask])),
                "outside_mouth_changed_by_8": int(np.count_nonzero(delta[~mask] >= 8)),
                "inside_mouth_changed_by_8": int(np.count_nonzero(delta[mask] >= 8)),
            })
        images[view], hybrid[view] = frames, exchanged
    return parts, images, hybrid, details


def evaluate(device):
    torch.set_num_threads(2)
    parts, original, exchanged, stats = build_exchange()
    true = np.array([r["state"][3] >= 0.64 for r in parts])
    results = {}
    for name in ("trained", "random"):
        snapshot = torch.load(MODELS / f"{name}_readout.pt", map_location="cpu", weights_only=True)
        encoder = (load_checkpoint(CKPT, device)[0] if name == "trained"
                   else build_scaled_world_model(4, MODEL_PRESETS["vit-tiny"], seed=99)).encoder.to(device).eval()
        def apply(data):
            return score_captures(encoder, snapshot, data["upper"], data["lower"], device)
        real, swapped = apply(original), apply(exchanged)
        with np.load(MODELS / "confirmation_logits.npz") as reference:
            np.testing.assert_array_equal(reference["state"], [r["state"] for r in parts])
            np.testing.assert_array_equal(real >= snapshot["threshold"], reference[name] >= snapshot["threshold"])
        calls, other = real >= snapshot["threshold"], swapped >= snapshot["threshold"]
        donor = calls.reshape(-1, 2)[:, ::-1].flatten()
        distinguish = donor != calls
        results[name] = {
            "original_correct": int((calls == true).sum()),
            "hybrid_correct_for_original_label": int((other == true).sum()),
            "hybrid_correct_for_donor_label": int((other != true).sum()),
            "individuals_with_disagreeing_sibling_calls": int(distinguish.sum()),
            "hybrid_follows_donor_among_disagreeing": int((distinguish & (donor == other)).sum()),
        }
        np.save(OUT / f"exchanged_{name}_confirmation_logits.npy", swapped)
    sum_fields = {field: sum(r[field] for v in VIEWS for r in stats[v]) for field in stats["upper"][0]}
    untouched = sum(all(stats[v][i]["outside_mouth_changed"] == 0 for v in VIEWS)
                    for i in range(len(parts) // 2))
    results.update(pixel_counts=sum_fields, both_exteriors_identical_pairs=untouched,
                   pairs=len(parts) // 2)
    (OUT / "attribution.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    evaluate(parser.parse_args().device)
