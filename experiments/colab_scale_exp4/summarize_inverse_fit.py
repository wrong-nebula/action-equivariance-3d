"""Summarize per-target inverse fits and verify feature IoU against rebuilt solids."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
from inverse_feature_fit import START, STEP, metrics, removed, render

SPLITS = ("original_ten", "fresh_reference", "fresh_camera_finish")
METHODS = (
    "legacy_cem",
    "pixel_rgb",
    "feature_rgb",
    "original_direct",
    "original_refined",
    "extended_direct",
    "extended_refined",
)


def summarize(out):
    by = {}
    legacy = json.loads((out / "legacy_cem.json").read_text())
    by["original_ten", "legacy_cem"] = legacy["rows"]
    for filename in ("fits.json", "original_prior.json", "extended_prior.json"):
        rows = json.loads((out / filename).read_text())
        for r in rows:
            by.setdefault((r["split"], r["model"]), []).append(r)
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for (split, m), rows in sorted(by.items()):
            ref = np.asarray([r["target"] for r in by[split, "pixel_rgb"]])
            assert len(rows) == (10 if split == "original_ten" else 128)
            np.testing.assert_array_equal(ref, np.asarray([r["target"] for r in rows]))
            estimates = np.array([r["estimate"] for r in rows])
            for est, row, t in zip(estimates, rows, ref, strict=True):
                for metric, val in metrics(est, t).items():
                    assert np.isclose(val, row[metric])
                if "history" in row:
                    path = np.vstack([START, row["history"]])
                    assert len(path) == 9 and np.all(
                        np.abs(np.diff(path, axis=0)) < STEP + 1e-8
                    )
            # Independently compare the solid volume with Forma's mesh invariants.
            for a in range(0, len(rows), 32):
                batch = estimates[a : a + 32]
                render(work, batch, None, False)
                observed = json.loads((work / "labels.json").read_text())
                volumes = [
                    2.6 * 2 * 0.64 - geom.area * d for geom, d in map(removed, batch)
                ]
                np.testing.assert_allclose([r[2] for r in observed], volumes, atol=1e-7)
            vals = {
                k: np.array([r[k] for r in rows], float)
                for k in (
                    "bore_iou",
                    "solid_iou",
                    "correct_topology",
                    "center_error",
                    "radius_error",
                    "depth_error",
                )
            }
            stats = {k: float(v.mean()) for k, v in vals.items()}
            if split != "original_ten":
                n = len(rows) // 2
                sample = np.random.default_rng(3067).integers(n, size=(2000, n))
                for label, comparator in (
                    ("pixel", "pixel_rgb"),
                    ("localized", "feature_rgb"),
                    ("original_refined", "original_refined"),
                ):
                    diff = vals["bore_iou"] - np.array(
                        [r["bore_iou"] for r in by[split, comparator]]
                    )
                    bounds = np.quantile(
                        diff.reshape(n, 2).mean(1)[sample].mean(1), [0.025, 0.975]
                    ).tolist()
                    stats[f"bore_delta_vs_{label}"] = float(diff.mean())
                    stats[f"bore_delta_vs_{label}_ci95"] = bounds
            results.append({"split": split, "method": m, "n": len(rows), **stats})
    (out / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    lines = [
        "# Experiment 3 extension · Recovering the machined bore",
        "",
        "The original ten targets and 64 fresh pairs of blind and through cuts were reconstructed from RGB. Each fresh pair shares its bore position and radius. The second rendering of the fresh set changes the camera and removes the material colors and backing plate. The camera and rendering setup are known to the inverse-rendering methods.",
        "",
        "Solid IoU measures the whole plate. Bore IoU measures only the removed 3D volume. We calculated both using the intersection of the actual 24-sided bore polygons and their physical depths, including Forma’s depth snapping. We rebuilt every final estimate and checked the calculated solid volume against Forma. Topology accuracy is the fraction with the correct blind/through verdict.",
        "",
        "| Targets | Method | Bore IoU | Solid IoU | Topology |",
        "|---|---|---:|---:|---:|",
    ]
    labels = {
        "legacy_cem": "Original learned CEM",
        "pixel_rgb": "Pixel search",
        "feature_rgb": "Bore-localized RGB search",
        "original_direct": "Original encoder, direct readout",
        "original_refined": "Original encoder + RGB refinement",
        "extended_direct": "Extended encoder, direct readout",
        "extended_refined": "Extended encoder + RGB refinement",
    }
    for split in SPLITS:
        for m in METHODS:
            r = next(
                (r for r in results if r["split"] == split and r["method"] == m), None
            )
            if r:
                lines.append(
                    f"| {split.replace('_', ' ')} | {labels[m]} | {r['bore_iou']:.3f} | {r['solid_iou']:.3f} | {r['correct_topology']:.1%} |"
                )
    lines += [
        "",
        "The legacy comparison reran the original eight-step CEM planner on its ten targets. The other searches all start at the same neutral plate, evaluate 24 physically reachable candidates per round and accept eight edits. Pixel search minimizes mean RGB error. Bore-localized search adds the location and extent of the image change against a stock template made from four synthetic renders per camera. The hybrid gives one of the same 24 proposal slots to a frozen-encoder readout. The direct readout predicts a CAD state in one pass. It uses labeled single-bore training pairs, separate validation for regularization and the blind/through threshold, and no target CAD values at inference.",
        "",
        "These results measure single-bore reconstruction with a known simulator. The legacy planner searches latent rollouts, while the refinement methods render candidate CAD, so their computation differs. The 128 fresh images in each rendering condition represent 64 independent geometry pairs. Paired bootstrap intervals and per-target estimates are available in [the summary](summary.json) and [search traces](fits.json).",
    ]
    lines += [
        "",
        "## Contribution of the learned proposal",
        "",
        "Each hybrid spends one of its 24 slots per round on a learned proposal. The table shows its change in mean bore IoU relative to the same localized search using all 24 slots for unguided proposals. The interval resamples the 64 matched geometry pairs.",
        "",
        "| Held-out condition | Encoder | Change in bore IoU | Paired 95% interval |",
        "|---|---|---:|---:|",
    ]
    for r in results:
        if r["split"] != "original_ten" and r["method"] in {
            "original_refined",
            "extended_refined",
        }:
            low, high = r["bore_delta_vs_localized_ci95"]
            condition = (
                "Original view"
                if r["split"] == "fresh_reference"
                else "Camera and finish changed"
            )
            encoder = r["method"].split("_")[0].capitalize()
            lines.append(
                f"| {condition} | {encoder} | {r['bore_delta_vs_localized']:+.3f} | [{low:+.3f}, {high:+.3f}] |"
            )
    lines += [
        "",
        "Use [the inverse-fit runner](../../colab_scale_exp4/inverse_feature_fit.py) for the legacy replay and the pixel and localized searches. The [encoder-proposal runner](../../colab_scale_exp4/inverse_visual_prior.py) takes the cached shape-probe fitting features and their matching checkpoint. Individual proposals and final estimates are available for the [original encoder](original_prior.json) and the [extended encoder](extended_prior.json).",
    ]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    summarize(p.parse_args().out)
