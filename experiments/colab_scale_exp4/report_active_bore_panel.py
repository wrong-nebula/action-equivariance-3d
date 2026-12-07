"""Show the per-action geometry and visual signal differences for matched active-view parts."""

import json

import matplotlib.pyplot as plt
import numpy as np
from active_bore_panel import ACTION_OFFSETS, get_panel, render
from check_active_bore_panel import OUT, VIEWS


def example(out):
    # First confirmation pair, irrespective of scores.
    rows = get_panel("confirmation")[:2]
    fig, ax = plt.subplots(2, len(VIEWS), figsize=(10.5, 4.4), layout="constrained")
    deltas = []
    for j, v in enumerate(VIEWS):
        frames = render(None, rows, v)
        delta = np.abs(frames[1].astype(np.int16) - frames[0]).max(-1)
        deltas.append(delta)
        ax[0, j].imshow(frames[0])
        ax[0, j].set_title("First camera" if j == 0 else f"+{ACTION_OFFSETS[j - 1]}°")
    limit = max(1, max(d.max() for d in deltas))
    for j, delta in enumerate(deltas):
        ax[1, j].imshow(delta, cmap="inferno", vmin=0, vmax=limit)
    for a in ax.ravel():
        a.set(xticks=[], yticks=[])
        for sp in a.spines.values():
            sp.set_visible(False)
    ax[0, 0].set_ylabel("Blind part")
    ax[1, 0].set_ylabel("Sibling RGB difference")
    fig.suptitle(
        "One part under the first camera and the four candidate views",
        fontweight="bold",
    )
    fig.supxlabel(
        "Differences use one common brightness scale. Only the offline auditor has both siblings.",
        fontsize=10,
    )
    fig.savefig(out / "camera_menu.png", dpi=150)
    plt.close(fig)


def report(out):
    scores = json.loads((out / "audit.json").read_text())
    controls = json.loads((out / "numerical_controls.json").read_text())
    a, b = scores["test"], scores["confirmation"]
    lines = [
        "# Active camera benchmark · independent geometry and observation audit",
        "",
        "The first camera cannot see a blind floor on any part. All four second cameras have a geometric route to the blind floor, and none has a route through the full stock. The four choices have the same elevation on each part, at azimuth offsets of +45°, +135°, +225° and +315° from the initial camera. Their visible radiometric evidence varies with the material, direction of the world light, camera and bore geometry.",
        "",
        "| Panel | Matched pairs × appearances | First views byte-identical | First views with strong pixel change | Strong second views by action (+45°, +135°, +225°, +315°) | Any strong second view |",
        "|---|---:|---:|---:|---|---:|",
    ]
    for name, m in scores.items():
        strong = ", ".join(str(i) for i in m["second_strong_by_action"])
        lines.append(
            f"| {name.capitalize()} | {m['pair_appearances']} | {m['first_identical']} | {m['first_strong']} | {strong} | {m['any_strong_second']} |"
        )
    lines += [
        "",
        "A strong pixel change means at least four image pixels differ between blind and through siblings by eight or more 8-bit channel levels. Exact equality and geometric visibility are checked separately. The largest single first-view difference was "
        + str(max(r["first_max_channel_delta"] for r in scores.values()))
        + " levels across the five panels.",
        "",
        "## Does camera choice matter?",
        "",
        "The audit uses both sibling images at every camera. The counterfactual utility of one view is the sum over pixels of the largest absolute RGB channel difference, less two levels per pixel, floored at zero. Higher utility indicates more total visible signal. This quantity is available as training supervision. At test time it is reserved for scoring choices after the fact. The oracle selects the best view per pair and shares ties equally. Uniform random choice uses the average over the four actions. The fixed camera was selected once by mean utility in the fit split.",
        "",
        "| Panel | Fit-selected fixed utility | Random expected utility | Oracle utility | Oracle gains over random | Oracle action share (+45°, +135°, +225°, +315°) |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for name, m in scores.items():
        shares = ", ".join(f"{v:.0%}" for v in m["oracle_action_share_ties_split"])
        lines.append(
            f"| {name.capitalize()} | {m['fixed_utility']:.1f} | {m['expected_random_utility']:.1f} | {m['mean_oracle_utility']:.1f} | {m['mean_oracle_utility'] / m['expected_random_utility'] - 1:+.1%} | {shares} |"
        )
    fixed = a["fit_selected_fixed_action"]
    lines.extend(
        [
            "",
            f"The fit-selected action was index {fixed} (+{ACTION_OFFSETS[fixed]}°). It attained oracle utility on {a['fixed_exactly_oracle']}/{a['pair_appearances']} test pairs and {b['fixed_exactly_oracle']}/{b['pair_appearances']} confirmation pairs. Utility measures pixel differences. A utility gain does not establish a classification or repair gain.",
            "",
            "![Camera choices and corresponding RGB changes](camera_menu.png)",
            "",
            "## Construction and leakage checks",
            "",
            "Each group comprises one blind cut and one through cut with exactly matching center, radius, camera poses, base color, procedural texture seed/strength/scale, light and ambient term. The plane is 0.64 CAD units thick. Construction jointly chooses radius and blind depth so the first rays miss the floor, while the steeper second rays reach it. Positive conservative separations are guaranteed by the chosen continuous sampling ranges. The independent auditor also intersects the actual native 24-sided cutter rims under the projected ray displacements in every group and view.",
            "",
            f"Minimum measured separation from the blind floor across all first cameras was {min(r['min_first_floor_gap'] for r in scores.values()):.4f} CAD units. The smallest second-view exit-rim gap was {min(r['min_second_exit_gap'] for r in scores.values()):.4f}; the smallest visible second-view blind-floor area was {min(r['min_second_visible_floor_area_xy'] for r in scores.values()):.6f} square CAD units. Actual RGB is checked at native 128 × 128 with the existing textured renderer.",
            "",
            "The fit split has 256 independent geometries under two randomized camera/material draws. Validation has 96 new geometries. Test and confirmation have 192 each, and reconstruction has 64. Held-out panels have distinct calibrated camera rigs and finishes. Each held-out rig, color and texture-family combination appears equally often within its panel. The auditor checks geometry separation across splits, sibling nuisance equality, second-elevation equality and every action offset.",
            "",
            f"Reordering 24 inputs reproduced exactly the same per-image RGB in all five cameras. Changing only overtravel depth on 24 already-through parts produced a strong RGB change in {sum(x['strong_cases'] for x in controls.values())}/120 comparisons. This checks numerical variation when effective geometry stays fixed.",
            "",
            "The camera selector may use the first image, initial calibrated pose and known candidate poses. Fit/validation sibling utilities are stored separately. The files named test, confirmation, and reconstruction audit contain privileged sibling and future-camera information, and are for evaluation only.",
            "",
            "## Reproduce",
            "",
            "```bash",
            "experiments/cleanjepa/.venv/bin/python experiments/cleanjepa/colab_scale_exp4/check_active_bore_panel.py",
            "experiments/cleanjepa/.venv/bin/python experiments/cleanjepa/colab_scale_exp4/report_active_bore_panel.py",
            "```",
            "",
            "[Audit summaries](audit.json) · [Numerical controls](numerical_controls.json) · [Fit teacher utilities](fit_utilities.npz) · [Validation teacher utilities](validation_utilities.npz) · [Test audit](test_audit.npz) · [Confirmation audit](confirmation_audit.npz) · [Reconstruction audit](reconstruction_audit.npz) · [Generator](../../colab_scale_exp4/active_bore_panel.py) · [Auditor](../../colab_scale_exp4/check_active_bore_panel.py)",
        ]
    )
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")
    example(out)


if __name__ == "__main__":
    report(OUT)
