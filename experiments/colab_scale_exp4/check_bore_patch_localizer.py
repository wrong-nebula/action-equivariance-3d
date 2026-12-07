"""Audit an image-only pocket selector and measure its contribution to blind/through classification."""

import argparse
import json
from pathlib import Path

import numpy as np
from bore_patch_localizer import _region, _weights, patch_weights
from matplotlib.path import Path as PolygonPath
from patch_bore_panel import get_panel
from two_view_classification import fit_readout, predict
from two_view_panel import render

VIEWS = ("upper", "lower")
METHODS = ("weights_only", "weights_local_rgb")
ANGLES = np.arange(24) * 2 * np.pi / 24
RING = np.column_stack((np.cos(ANGLES), np.sin(ANGLES)))
LOCATIONS = np.column_stack(
    (np.tile(np.arange(128) + 0.5, 128), np.repeat(np.arange(128) + 0.5, 128))
)


def features(frame, region):
    w = _weights(region)
    entropy = -(w[w > 0] * np.log(w[w > 0])).sum()
    weights_only = np.r_[w.ravel(), w.max(), (w * w).sum(), entropy]
    px = frame.astype(np.int16)
    backdrop = (px[:, :1, :] + px[:, -1:, :]) / 2
    bg_distance = np.max(np.abs(px - backdrop), axis=2)
    local = px[region] / 255.0
    rgb = np.r_[
        weights_only,
        np.mean(bg_distance[region] <= 3),
        local.mean(0),
        local.std(0),
        np.quantile(local.mean(1), [0.1, 0.9]),
    ]
    return weights_only, rgb


def projected_rim(row, view):
    # Independent audit target from camera projection and the 24 native cutter vertices.
    # Metadata is consumed only here, after image-only extraction, on held-out images.
    az, el = np.radians(row[view])
    direction = np.array(
        [np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), -np.sin(el)]
    )
    right = np.cross(direction, [0, 0, 1])
    right /= np.linalg.norm(right)
    up = np.cross(right, direction)
    bounds = np.array([1.65, 1.35, 0.55])
    extent = 2 * max(np.abs(right) @ bounds, np.abs(up) @ bounds)
    scale = 0.92 * 128 / extent
    x, y, radius, _ = row["state"]
    points = np.column_stack(
        (RING * radius + [x, y], np.full(24, 0.32 if view == "upper" else -0.32))
    )
    poly = np.column_stack((64 + scale * (points @ right), 64 - scale * (points @ up)))
    return PolygonPath(poly).contains_points(LOCATIONS).reshape(128, 128), poly.mean(0)


def extract(split):
    rows = get_panel(split)
    all_features = {}
    audits = {}
    y = np.array([r["state"][3] >= 0.64 for r in rows])
    groups = np.array([r["group"] for r in rows])
    for view in VIEWS:
        features_by_method = {m: [] for m in METHODS}
        audit = []
        for start in range(0, len(rows), 24):
            batch = rows[start : start + 24]
            frames = render(None, batch, view)
            for frame, row in zip(frames, batch, strict=True):
                region, found = _region(frame)
                assert region.any()
                for m, z in zip(METHODS, features(frame, region), strict=True):
                    features_by_method[m].append(z)
                if split not in ("test", "confirmation"):
                    continue
                visible = view == "upper" or row["state"][3] >= 0.64
                measured = {"visible": visible, "found": found}
                if visible:
                    truth, center = projected_rim(row, view)
                    assert truth.any()
                    overlap = (truth & region).sum()
                    measured["iou"] = overlap / (truth | region).sum()
                    ys, xs = np.nonzero(region)
                    measured["center_error_px"] = np.linalg.norm(
                        [xs.mean() + 0.5 - center[0], ys.mean() + 0.5 - center[1]]
                    )
                    measured["image_center_error_px"] = np.linalg.norm(center - 64)
                audit.append(measured)
        all_features[view] = {m: np.stack(v) for m, v in features_by_method.items()}
        if audit:
            visible = [a for a in audit if a["visible"]]
            hidden = [a for a in audit if not a["visible"]]
            audits[view] = {
                "visible": len(visible),
                "enclosed_region_when_visible": sum(a["found"] for a in visible),
                "hidden": len(hidden),
                "enclosed_region_when_hidden": sum(a["found"] for a in hidden),
                **{
                    k: float(np.mean([a[k] for a in visible]))
                    for k in ("iou", "center_error_px", "image_center_error_px")
                },
            }
    all_features["both"] = {
        m: np.column_stack([all_features[v][m] for v in VIEWS]) for m in METHODS
    }
    print(f"{split}: {len(rows)} parts measured in both views", flush=True)
    return all_features, y, groups, audits


def smoke_test():
    frame = np.full((128, 128, 3), 245, dtype=np.uint8)
    frame[22:103, 12:117] = 155
    np.testing.assert_allclose(patch_weights(frame), _weights(frame[:, :, 0] == 155))
    y, x = np.ogrid[:128, :128]
    cut = (x - 78) ** 2 + (y - 65) ** 2 <= 144
    frame[cut] = [90, 60, 75]
    blank = np.zeros_like(frame)
    np.testing.assert_allclose(patch_weights(frame), _weights(cut))
    batch = patch_weights(np.stack([blank, frame]))
    np.testing.assert_array_equal(batch[1], patch_weights(frame))
    np.testing.assert_allclose(batch[0], 1 / 64)
    np.testing.assert_allclose(batch.sum((1, 2)), 1)


def run(out):
    smoke_test()
    tr, y, _, _ = extract("fit")
    va, vy, _, _ = extract("validation")
    heads = {
        (m, v): fit_readout(tr[v][m], y, va[v][m], vy)
        for m in METHODS
        for v in (*VIEWS, "both")
    }
    summary = {
        "heads": {
            m: {
                v: {
                    k: float(heads[m, v][k])
                    for k in ("alpha", "threshold", "validation_accuracy")
                }
                for v in (*VIEWS, "both")
            }
            for m in METHODS
        },
        "panels": {},
    }
    archived = {}
    for split in ("test", "confirmation"):
        feats, truth, groups, audits = extract(split)
        archived[split + "_truth"] = truth
        archived[split + "_group"] = groups
        score = {}
        for m in METHODS:
            score[m] = {}
            for view in (*VIEWS, "both"):
                pred_score, decision = predict(feats[view][m], heads[m, view])
                archived[f"{split}_{m}_{view}"] = pred_score
                right = decision == truth
                seeds = np.random.default_rng(785302).integers(256, size=(2000, 256))
                pair_correct = right.reshape(-1, 2).mean(1)
                np.testing.assert_array_equal(groups[::2], groups[1::2])
                score[m][view] = {
                    "accuracy": right.mean(),
                    "correct": int(right.sum()),
                    "ci95": np.quantile(
                        pair_correct[seeds].mean(1), [0.025, 0.975]
                    ).tolist(),
                    "through_recall": right[truth].mean(),
                    "blind_recall": right[~truth].mean(),
                }
        summary["panels"][split] = {
            "parts": len(truth),
            "groups": len(set(groups)),
            "localization": audits,
            "controls": score,
        }
    out.mkdir(parents=True, exist_ok=True)
    (out / "scores.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    np.savez_compressed(out / "predictions.npz", **archived)
    print(json.dumps(summary["panels"], indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
