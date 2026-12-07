"""Summarize locked calibrated zoom decisions and verify their numerical records."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from indirect_bore_panel import get_panel, render
from indirect_bore_zoom import (
    AX,
    AY,
    MODELS,
    OUT,
    VIEWS,
    locate,
    rectified_pair,
    zoom_batch,
)
from matplotlib.patches import Rectangle
from scipy.ndimage import gaussian_filter


def gallery(out, widths):
    row = get_panel("validation")[0]
    obs = [render(None, [row], v) for v in VIEWS]
    cams = [[row[v] for v in VIEWS]]
    crops, xy = zoom_batch(obs, cams, widths)
    aligned, bases = rectified_pair([v[0] for v in obs], cams[0])
    np.testing.assert_array_equal(xy[0], locate(aligned, *widths))
    fig, ax = plt.subplots(2, 3, figsize=(8, 4.8), layout="constrained")
    for i, basis in enumerate(bases):
        cy, cx = 63.5 + basis @ np.r_[xy[0], 0.32]
        ax[0, i].imshow(obs[i][0])
        ax[0, i].add_patch(
            Rectangle(
                (cx - 20, cy - 20),
                40,
                40,
                fill=False,
                edgecolor="#ff8a31",
                linewidth=1.7,
            )
        )
        ax[0, i].set_title(f"Capture {i + 1}")
        ax[1, i].imshow(crops[i][0], cmap="gray", vmin=0, vmax=255)
    delta = aligned[0] - aligned[1]
    score = gaussian_filter(
        abs(gaussian_filter(delta, widths[0] / 0.025)), widths[1] / 0.025
    )
    ax[0, 2].imshow(
        np.abs(delta),
        origin="lower",
        extent=(AX[0], AX[-1], AY[0], AY[-1]),
        cmap="magma",
    )
    ax[0, 2].set_title("Registered difference")
    ax[1, 2].imshow(
        score, origin="lower", extent=(AX[0], AX[-1], AY[0], AY[-1]), cmap="magma"
    )
    ax[1, 2].plot(*xy[0], "x", color="white", markersize=8)
    ax[1, 0].set_ylabel("3.2× zoom")
    for a in ax.ravel():
        a.set(xticks=[], yticks=[])
        for sp in a.spines.values():
            sp.set_visible(False)
    fig.suptitle("Locating the bore with two calibrated captures", fontweight="bold")
    fig.savefig(out / "zoom_example.png", dpi=150)
    plt.close(fig)


def report(out):
    s = json.loads((out / "scores.json").read_text())
    result = []
    for split in ("test", "confirmation", "reconstruction"):
        sc = s["panels"][split]
        pack = np.load(out / f"{split}_scores.npz")
        aud = np.load(out.parent / "exp4_indirect_panel" / f"{split}_audit.npz")
        assert np.array_equal(aud["state"], pack["state"])
        ties = (aud["changed_pixels_delta8_count_peak_delta"][:, :, 0] == 0).all(1)
        visible = aud["conservative_and_exact_gap_floor_area"][:, :, 2].max(1) > 1e-12
        truth = pack["state"][:, 3] >= 0.64
        errs = np.linalg.norm(pack["estimated_xy"] - pack["state"][:, :2], axis=1)
        r = {
            "parts": len(truth),
            "tied_pairs": int(ties.sum()),
            "median_center_error": float(np.median(errs)),
            "center_error_smaller_than_bore_radius": int(
                (errs < pack["state"][:, 2]).sum()
            ),
            "by_model": {},
        }
        for m in MODELS:
            scores = pack[m]
            pred = scores >= float(pack[m + "_threshold"].item())
            good = pred == truth
            assert int(good.sum()) == sc["models"][m]["correct"]
            # Identical input captures must produce the same individual decision.
            assert np.array_equal(pred[::2][ties], pred[1::2][ties])
            by = {}
            for k, sel in (("visible", visible), ("hidden", ~visible)):
                in_group = np.repeat(sel, 2)
                by[k] = {
                    "parts": int(in_group.sum()),
                    "correct": int(good[in_group].sum()),
                }
            r["by_model"][m] = by
        result.append((split, r))
    (out / "visibility.json").write_text(json.dumps(dict(result), indent=2) + "\n")
    gallery(out, s["selected_widths"])
    lines = [
        "# Calibrated two-view bore magnification",
        "",
        "The calibrated crop improved the trained encoder by 18 individual decisions on test and nine on confirmation. The trained-versus-random difference changed sign between panels, and both paired intervals included zero. The seed-99 encoder gained from the same magnification on both panels.",
        "",
        "Each camera observes the drilled side. Rectification aligns the textured plate surface across views. The bore departs from that plane, giving a residual whose peak selects the center of two fixed 40 px crops. Each crop is magnified 3.2× for the frozen encoder. This method has access to camera calibration and known stock dimensions.",
        "",
        "| Panel | Model | Full frame | Calibrated zoom | Zoom change, percentage points (95% CI) | Blind / through recall |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for split in ("test", "confirmation", "reconstruction"):
        p = s["panels"][split]
        for m in MODELS:
            v = p["models"][m]
            c = p["paired"][m + "_zoom_minus_full"]
            lo, hi = np.array(c["ci95"]) * 100
            n = v["parts"]
            nn = n // 2
            lines.append(
                f"| {split.capitalize()} | {m.capitalize()} | {c['full_correct']}/{n} | {v['correct']}/{n} ({v['correct'] / n:.1%}) | {100 * c['difference']:+.1f} ({lo:+.1f} to {hi:+.1f}) | {v['blind_correct'] / nn:.1%} / {v['through_correct'] / nn:.1%} |"
            )
    lines.extend(
        [
            "",
            "The trained-minus-seed-99 comparison within the calibrated zoom used the same 4,000 paired whole-geometry bootstrap resamples.",
            "",
        ]
    )
    for split in ("test", "confirmation", "reconstruction"):
        v = s["panels"][split]["paired"]["trained_minus_random"]
        lo, hi = np.array(v["ci95"]) * 100
        lines.append(
            f"- {split.capitalize()} gave {100 * v['difference']:+.1f} percentage points (95% interval {lo:+.1f} to {hi:+.1f})."
        )
    lines.extend(
        [
            "",
            "## Localization and available evidence",
            "",
            "| Panel | Estimated center inside the true bore radius | Median error (CAD units) | Trained correct when a blind floor was visible | Trained correct when both views obscured the floor |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for split, r in result:
        a, b = r["by_model"]["trained"].values()
        lines.append(
            f"| {split.capitalize()} | {r['center_error_smaller_than_bore_radius']}/{r['parts']} | {r['median_center_error']:.3f} | {a['correct']}/{a['parts']} | {b['correct']}/{b['parts']} |"
        )
    lines.extend(
        [
            "",
            "An independent CAD audit determined floor visibility after scoring. It also identified pairs with two byte-identical input frames. Every trained and random readout produced the same binary decision for both siblings in those pairs. Interpolation changes sampling scale and supplies no additional sensor observations.",
            "",
            "![Calibration and magnification on the first validation image](zoom_example.png)",
            "",
            "The primary full-frame comparison used identical geometry splits, encoders, grayscale preprocessing, fit-only token whitening, BCE head architecture, optimizer and validation selection. Each encoder retained one threshold across test, confirmation and reconstruction. This is a prospective secondary comparison on panels used earlier for the full-frame experiments. The fit-only localization search used the 96 geometry centers specified in the protocol. No held-out CAD parameter, paired sibling or reference image entered inference.",
            "",
            "Run the experiment and regenerate this report from the worktree root.",
            "",
            "```bash",
            "experiments/cleanjepa/.venv/bin/python experiments/cleanjepa/colab_scale_exp4/indirect_bore_zoom.py --device mps",
            "experiments/cleanjepa/.venv/bin/python experiments/cleanjepa/colab_scale_exp4/report_indirect_zoom.py",
            "```",
            "",
            "[Protocol](PROTOCOL.md) · [Selection](selection.json) · [Scores and comparisons](scores.json) · [Visibility checks](visibility.json) · [Reconstruction calls](reconstruction_calls.json) · [Experiment code](../../colab_scale_exp4/indirect_bore_zoom.py)",
        ]
    )
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    report(Path(OUT))
