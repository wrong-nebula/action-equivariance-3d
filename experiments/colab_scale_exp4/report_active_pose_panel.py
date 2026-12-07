"""Publish the physically tilted active-camera panel audit and a matched RGB example."""

import json

import matplotlib.pyplot as plt
import numpy as np
from active_pose_bore_panel import ACTION_OFFSETS, get_panel, render
from check_active_pose_panel import OUT, VIEWS


def example(out):
    rows = get_panel("confirmation")
    with np.load(out / "confirmation_audit.npz") as d:
        areas = d["floor_area"]
        strong = d["observability"][:, 1:, 1] >= 4
        choices = np.flatnonzero(((areas > 0).sum(1) == 1) & strong.any(1))
        i = int(choices[0] if len(choices) else 0)
        a = areas[i].copy()
    fig, axes = plt.subplots(2, 5, figsize=(10.5, 4.6), layout="constrained")
    delta = []
    for j, v in enumerate(VIEWS):
        imgs = render(None, rows[2 * i : 2 * i + 2], v)
        delta.append(abs(imgs[0].astype(np.int16) - imgs[1]).max(-1))
        axes[0, j].imshow(imgs[0])
        axes[0, j].set_title(
            "Initial camera" if v == "first" else f"+{ACTION_OFFSETS[v]}°"
        )
        lab = "Hidden" if v == "first" or a[v] == 0 else "Visible"
        axes[1, j].set_xlabel(f"{lab} floor")
    hi = max(x.max() for x in delta)
    for j, x in enumerate(delta):
        axes[1, j].imshow(x, cmap="inferno", vmin=0, vmax=max(1, hi))
    for ax in axes.ravel():
        ax.set(xticks=[], yticks=[])
        for sp in ax.spines.values():
            sp.set_visible(False)
    axes[0, 0].set_ylabel("Blind part")
    axes[1, 0].set_ylabel("Blind/through difference")
    fig.suptitle(
        "The same tilted plate from five world-fixed cameras", fontweight="bold"
    )
    fig.savefig(out / "tilted_plate_views.png", dpi=150)
    plt.close(fig)


def report(out):
    stats = json.loads((out / "audit.json").read_text())
    t = json.loads((out / "transform_checks.json").read_text())
    test, conf = stats["test"], stats["confirmation"]
    lines = [
        "# Physically tilted bore panel · active camera selection",
        "",
        f"The initial camera missed the blind floor in every group. Every part had at least one second camera that could see its floor and at least one that could not. Choosing the largest geometric opening per part exposed the floor on all {test['pair_appearances']} test and {conf['pair_appearances']} confirmation groups; choosing the fixed angle from the fit split exposed it on {test['visible_fit_fixed']} and {conf['visible_fit_fixed']}, respectively. No camera in any split had a direct sightline through the stock.",
        "",
        "| Panel | Matched pair appearances | First views byte-identical | Views per group that can see a floor (counts with 1 / 2 / 3) | Best angle counts (+45°, +135°, +225°, +315°) |",
        "|---|---:|---:|---|---|",
    ]
    for split, m in stats.items():
        n = m["visible_action_count_histogram"]
        counts = ", ".join(map(str, m["geometric_best_counts"]))
        lines.append(
            f"| {split.capitalize()} | {m['pair_appearances']} | {m['first_exact_rgb_ties']} | {n[1]} / {n[2]} / {n[3]} | {counts} |"
        )
    lines += [
        "",
        "| Panel | Random expected floor exposure | Fit-selected fixed exposure | Maximum exposure | Mean geometric opening, random / oracle (CAD units²) | Strong RGB signal at largest opening |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for split, m in stats.items():
        n = m["pair_appearances"]
        lines.append(
            f"| {split.capitalize()} | {m['mean_random_exposure']:.1%} | {m['visible_fit_fixed']}/{n} | {m['any_visible']}/{n} | {m['mean_random_area']:.4f} / {m['mean_oracle_area']:.4f} | {m['strong_changes_at_max_area']}/{n} |"
        )
    lines += [
        "",
        f"The fixed comparator chose index {test['fit_selected_fixed_action']} (+{ACTION_OFFSETS[test['fit_selected_fixed_action']]}°) using only the fit groups' mean geometric opening. Strong RGB evidence means four or more native-size output pixels differ by at least eight channel levels between the two siblings. The maximum-area camera is evaluated with privileged CAD after the fact.",
        "",
        "![Tilted part and view-specific evidence](tilted_plate_views.png)",
        "",
        "## Geometry and image formation",
        "",
        "All four menu cameras have the same world-frame elevation on a given part. The object rotates 12–14.5° about a horizontal axis whose oriented sector is independently shuffled relative to the color, texture and rig assignments. This changes the effective local elevations of the four candidates. Rotation and all nuisance variables are identical between blind and through siblings. The first camera sees the same rigid pose needed to interpret the menu. The policy may receive its RGB and the calibrated world camera list. Object rotation, the evaluated blind floor, scene material parameters, unseen alternatives and sibling images are reserved for rendering or offline auditing.",
        "",
        "The observation wrapper rotates the world-camera direction and light into the object frame. Forma's native 128 px renderer shades each surface with its object-attached texture; the diffuse light remains fixed in world space. The wrapper maps the resulting samples into the common world-up camera basis with bilinear interpolation and a shared 128 px orthographic field of view, calibrated using world bounds ±(1.65, 1.35, 0.78). The stock rotates about the shared world origin, which remains at the same screen center. Background samples use the original output-row gradient so frame rotation does not introduce a slanted backdrop as a pose cue. This procedure adds one image-resampling step relative to rendering the fully transformed mesh directly.",
        "",
        f"In {t['stocks']} independent checks, projecting the eight physically rotated stock vertices directly into the world sensor agreed with the wrapper’s source coordinates to {t['max_world_to_native_vertex_discrepancy_px']:.2g} pixels. The uncut-stock image mask matched the independently projected convex hull with mean IoU {t['mean_silhouette_iou']:.3f} (minimum {t['min_silhouette_iou']:.3f}). All stock images were unchanged when bore state changed. The camera center had zero measured drift and the largest world-light/normal dot-product discrepancy was {t['max_world_light_dot_error']:.2g}.",
        "",
        f"The independent geometric check intersects the actual local 24-sided near, far and blind-floor rims after transforming each ray. Positive first-floor separation was at least {min(x['min_first_floor_gap'] for x in stats.values()):.4f} CAD units. Positive far-rim separation was at least {min(x['min_exit_gap_all_cameras'] for x in stats.values()):.4f} across the full menu. Small RGB differences can occur at occluded floors through raster precision. Across the classification panels, {test['first_strong_changes'] + conf['first_strong_changes']} of 256 comparisons exceeded the strong-change threshold in the first view. Among {test['geometrically_hidden_seconds'] + conf['geometrically_hidden_seconds']} physically occluded second choices, {test['strong_changes_among_geometrically_hidden_seconds'] + conf['strong_changes_among_geometrically_hidden_seconds']} exceeded that threshold.",
        "",
        "Fit has 128 independent geometries with two pose/appearance draws. Validation, test, confirmation and reconstruction have 64, 128, 128 and 32 disjoint geometries, respectively. Test, confirmation and reconstruction use distinct world camera rigs and finishes. The floor-area teacher returns one row per supplied part and four columns in menu order; it takes each blind sibling’s geometry for fit supervision. The observation path needs only a single part, one camera, and bound scene parameters. Floor area here is expressed in local CAD units².",
        "",
        "## Reproduce",
        "",
        "```bash",
        "experiments/cleanjepa/.venv/bin/python experiments/cleanjepa/colab_scale_exp4/check_active_pose_panel.py",
        "experiments/cleanjepa/.venv/bin/python experiments/cleanjepa/colab_scale_exp4/report_active_pose_panel.py",
        "```",
        "",
        "[Full audit](audit.json) · [Transform checks](transform_checks.json) · [Fit teachers](fit_teachers.npz) · [Validation teachers](validation_teachers.npz) · [Test audit](test_audit.npz) · [Confirmation audit](confirmation_audit.npz) · [Reconstruction audit](reconstruction_audit.npz) · [Generator and renderer](../../colab_scale_exp4/active_pose_bore_panel.py) · [Validation code](../../colab_scale_exp4/check_active_pose_panel.py)",
    ]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")
    example(out)


if __name__ == "__main__":
    report(OUT)
