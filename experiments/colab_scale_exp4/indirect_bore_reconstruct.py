"""Reconstruct a single bore using two indirect observations and a strict image budget."""
import argparse
import json
from pathlib import Path

import numpy as np
from bore_patch_reconstruct import (
    BRANCHES, HERE, audit, check_intersections, metrics, save, solve_observations, summarize,
)
from indirect_bore_panel import get_panel, render, render_stock

OUT = HERE / "results/exp3_indirect_bores"
PANEL_AUDIT = HERE / "results/exp4_indirect_panel/reconstruction_audit.npz"
CALLS = HERE / "results/exp4_indirect_bores/reconstruction_calls.json"
METHODS = {"trained": "Trained detector", "random": "Random-weight detector",
           "upper_free": "Unconstrained"}


def precompute(out, native):
    rows = get_panel("reconstruction")
    observations = {}
    results = []
    replays = 0
    simulated = 0
    for i in range(0, len(rows), 2):
        a, b = rows[i:i + 2]
        assert a["group"] == b["group"]
        setup = {k: a[k] for k in ("upper", "finish", "appearance")}
        assert all(v == b[k] for k, v in setup.items())
        if "size" in a:
            assert a["size"] == b["size"] == 128
            setup["size"] = 128
        key = json.dumps(setup, sort_keys=True)
        if key not in observations:
            observations[key] = render_stock(None, [setup], "upper")[0].astype(np.float32)
        upper = render(None, [a, b], "upper")
        stock = observations[key]
        assert upper.shape == (2, 128, 128, 3) and stock.shape == (128, 128, 3)

        # Only the proposed CAD edits and registered nuisance parameters enter the renderer.
        def proposals(states):
            return render(None, [dict(setup, state=list(p)) for p in states], "upper")

        paths, n = solve_observations(upper, stock, a["group"], proposals, final_candidates=21)
        simulated += n
        if i == 0:
            for j in range(2):
                replay, _ = solve_observations(upper[j:j + 1], stock, a["group"], proposals,
                                               final_candidates=21)
                for branch in BRANCHES:
                    assert replay[0, branch] == paths[j, branch]
                    replays += 1
        for (j, branch), path in paths.items():
            actual = rows[i + j]["state"]
            assert len(path) == 9
            results.append(dict(group=a["group"], index=j, arm=branch, path=path, target=actual,
                                through_call=BRANCHES[branch],
                                estimated_genus=int(path[-1][3] >= .64),
                                target_genus=int(actual[3] >= .64),
                                **metrics(np.asarray(path[-1]), np.asarray(actual))))
        if (i + 2) % 32 == 0:
            print(f"Solved {i+2}/{len(rows)}", flush=True)
    save(out / "branches.json", results)
    print("Saved all three possible individual edit paths", flush=True)
    checks = dict(target_images_per_part=2, stock_images_per_part=1, proposal_images_per_part=189,
                  total_charged_images_per_part=192, native_resolution=[128, 128],
                  actual_shared_upper_proposal_renders=simulated, stock_calibrations=len(observations),
                  individually_replayed_paths=replays, native_meshes=audit(results),
                  native_intersections=check_intersections(results, native))
    save(out / "checks.json", checks)


def score(out, calls):
    parts = get_panel("reconstruction")
    predictions = json.loads(calls.read_text())
    branches = json.loads((out / "branches.json").read_text())
    lookup = {(r["group"], r["index"], r["arm"]): r for r in branches}
    selected = []
    agreement = 0
    for i, (part, row) in enumerate(zip(parts, predictions, strict=True)):
        assert row["group"] == part["group"] and row["state"] == part["state"]
        assert all(isinstance(row[k], bool) for k in ("trained", "random"))
        agreement += row["trained"] == row["random"]
        for arm in METHODS:
            branch = "upper_free" if arm == "upper_free" else ("through" if row[arm] else "blind")
            path = lookup[part["group"], i % 2, branch]
            assert path["target"] == part["state"]
            selected.append(dict(path, arm=arm, branch=branch))
    summary = summarize(selected, METHODS, [("random", "trained"), ("upper_free", "trained"),
                                             ("upper_free", "random")])
    summary["trained_random_decision_agreement"] = agreement
    exact_topology = [p["bore_iou"] for p in branches if p["arm"] != "upper_free" and p["correct_topology"]]
    assert len(exact_topology) == len(parts)
    summary["posthoc_true_topology_mean_iou"] = float(np.mean(exact_topology))
    summary["fixed_branch_iou"] = {
        name: float(np.mean([r["bore_iou"] for r in branches if r["arm"] == name]))
        for name in ("blind", "through")
    }
    for arm, v in summary["arms"].items():
        rows = [r for r in selected if r["arm"] == arm]
        for code, label in enumerate(("blind", "through")):
            v[label + "_count"] = sum(r["estimated_genus"] == r["target_genus"] == code for r in rows)
    # Depth strata refer to the blind member; include its matched through partner.
    strata = {r["group"]: ("shallow" if r["state"][3] < .40 else "deep") for r in parts[::2]}
    by_depth = {}
    for stratum in ("shallow", "deep"):
        subset = [r for r in selected if strata[r["group"]] == stratum]
        by_depth[stratum] = {}
        for arm in METHODS:
            obs = [r for r in subset if r["arm"] == arm]
            by_depth[stratum][arm] = {
                "parts": len(obs), "bore_iou": float(np.mean([r["bore_iou"] for r in obs])),
                "correct_topology": sum(r["correct_topology"] for r in obs),
            }
    summary["by_paired_blind_depth"] = by_depth
    with np.load(PANEL_AUDIT) as geometry_audit:
        assert np.array_equal(geometry_audit["state"], [r["state"] for r in parts])
        changed = geometry_audit["changed_pixels_delta8_count_peak_delta"][:, :, 0]
        equal = set(geometry_audit["group"][(changed == 0).all(1)].tolist())
    all_groups = {r["group"] for r in parts}
    summary["identical_both_groups"] = len(equal)
    summary["image_only_topology_max_correct"] = len(parts) - len(equal)
    summary["by_rgb_equality"] = {}
    for kind, groups in (("identical", equal), ("different", all_groups - equal)):
        by_arm = {}
        for arm in METHODS:
            subset = [r for r in selected if r["arm"] == arm and r["group"] in groups]
            if kind == "identical":
                assert all(a["path"] == b["path"] for a, b in zip(subset[::2], subset[1::2], strict=True))
            by_arm[arm] = {"parts": len(subset),
                           "correct_topology": sum(r["correct_topology"] for r in subset),
                           "bore_iou": float(np.mean([r["bore_iou"] for r in subset]))}
        summary["by_rgb_equality"][kind] = by_arm
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    save(out / "per_part.json", selected)
    return summary


def report(out, summary):
    checks = json.loads((out / "checks.json").read_text())
    arms = summary["arms"]
    d = summary["differences"]["trained minus random"]["bore_iou"]
    lines = ["# Reconstructing bores without an open background ray", "",
             f"On 128 fresh synthetic plates, the trained detector reached **{arms['trained']['bore_iou']:.3f} "
             f"bore IoU**, compared with **{arms['random']['bore_iou']:.3f}** using random encoder weights. "
             f"The mean paired difference was {d[0]:+.4f} with a 95% interval of "
             f"{d[1]:+.4f} to {d[2]:+.4f}. The heads chose the same topology on "
             f"{summary['trained_random_decision_agreement']}/128 individual parts.", "",
             "| Decision source | Bore IoU | Correct topology | Blind correct | Through correct | "
             "Solid IoU | Bore center error | Radius error | Effective depth error |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm, label in METHODS.items():
        v = arms[arm]
        lines.append(f"| {label} | {v['bore_iou']:.3f} | {v['topology_count']}/128 | "
                     f"{v['blind_count']}/64 | {v['through_count']}/64 | {v['solid_iou']:.3f} | "
                     f"{v['center_error']:.3f} | {v['radius_error']:.3f} | {v['depth_error']:.3f} |")
    identical = summary["identical_both_groups"]
    distinguishable = summary["by_rgb_equality"]["different"]
    lines += ["", f"In {identical}/64 pairs the blind and through siblings had byte-identical "
              f"images in both views. This caps deterministic individual image-only topology "
              f"accuracy at {summary['image_only_topology_max_correct']}/128 for this panel. "
              f"On the {distinguishable['trained']['parts']} individuals whose siblings differed "
              f"in at least one pixel, trained, random and unconstrained estimators recovered "
              f"{distinguishable['trained']['correct_topology']}, "
              f"{distinguishable['random']['correct_topology']} and "
              f"{distinguishable['upper_free']['correct_topology']} correct topologies, respectively. "
              "Tiny pixel differences can include rasterization artifacts. "
              "[Independent image and geometry audit](../exp4_indirect_panel/validation.json)",
              "", "Bore IoU is overlap of the removed 3D volumes. Solid IoU also includes the "
              "uncut stock. Errors are in model length units. The stock measures 2.60 × 2.00 × 0.64.", "",
              "| Paired comparison | Mean bore IoU difference [95% interval] | "
              "Topology difference, percentage points [95% interval] |", "|---|---:|---:|"]
    for key, v in summary["differences"].items():
        a, b = key.split(" minus ")
        dv = v["bore_iou"]
        dt = np.asarray(v["correct_topology"]) * 100
        lines.append(f"| {METHODS[a]} minus {METHODS[b]} | {dv[0]:+.4f} [{dv[1]:+.4f}, {dv[2]:+.4f}] | "
                     f"{dt[0]:+.1f} [{dt[1]:+.1f}, {dt[2]:+.1f}] |")
    lines += ["", "| Matched blind-depth stratum | Trained IoU / correct | "
              "Random IoU / correct | Unconstrained IoU / correct |", "|---|---:|---:|---:|"]
    for name, arms_in_stratum in summary["by_paired_blind_depth"].items():
        cells = [f"{m['bore_iou']:.3f} / {m['correct_topology']}/{m['parts']}"
                 for m in arms_in_stratum.values()]
        lines.append("| " + name.capitalize() + " | " + " | ".join(cells) + " |")
    lines += ["", "Each depth stratum includes the through partner of every blind bore in that stratum. "
              "Shallow blind depths range from 0.18 to 0.34 model units and deep blind depths "
              "from 0.42 to 0.60.", "", "The intervals resample 64 complete geometry pairs 10,000 times. One blind and one "
              "through bore in each pair share center, radius, cameras, finish and illumination. The "
              "dataset constrains both oblique observations so no ray crosses the through bore from "
              "opening to background. Other appearance differences may still be visible.", "",
              "## Budget and calibration", "",
              "Every policy is charged two 128 × 128 target views, one upper-view stock reference, "
              "and 189 upper-view candidate renders. The first seven edits have 24 proposals each. "
              "The last uses the first 21 of the same draws. All policies share the same CAD family, "
              "camera calibration, appearance parameters, stock, random proposal draws and edit limits. "
              "The learned and random policies use the detectors' individual two-view topology calls. "
              "The baseline optimizes the upper-image error with no topology constraint.", "",
              "Each individual had three trajectories computed before reading predictions. The solver "
              "saw the observed RGB and known calibration. Target CAD parameters enter only goal "
              "rendering and grading. Retrospectively selecting the true topology on all 128 gives "
              f"mean bore IoU {summary['posthoc_true_topology_mean_iou']:.3f}. "
              "This diagnostic includes the continuous error of fitting center, radius and depth. "
              f"Always choosing blind scored {summary['fixed_branch_iou']['blind']:.3f} and always "
              f"choosing through scored {summary['fixed_branch_iou']['through']:.3f}. Both constants "
              "had exactly 64 correct topologies. A method can improve mean overlap by changing "
              "its depth bias even at the same topology accuracy.", "",
              f"The solver rendered {checks['actual_shared_upper_proposal_renders']:,} distinct "
              "candidates over all counterfactuals after sharing identical proposals within a "
              "geometry pair and round. The first pair reproduced all six trajectories in separate "
              "individual runs. Independent native checks confirmed the genus, watertightness and "
              f"volume of {checks['native_meshes']['unique_states']} distinct target and final meshes, "
              f"with maximum solid-volume error {checks['native_meshes']['max_solid_volume_difference']:.2g}. "
              f"Native Boolean intersections on {checks['native_intersections']['unique_comparisons']} "
              f"distinct final/target pairs reproduced bore IoU within "
              f"{checks['native_intersections']['max_bore_iou_difference']:.2g}.", "",
              "To reproduce from the worktree root using the experiment Python environment.", "",
              "```sh","src=experiments/cleanjepa/colab_scale_exp4/indirect_bore_reconstruct.py",
              'python "$src" precompute --forma /path/to/forma','python "$src" evaluate',"```","",
              "[Frozen protocol](PROTOCOL.md) · [Native audit](checks.json) · "
              "[All possible paths](branches.json) · [Selected paths](per_part.json) · "
              "[Numerical summary](summary.json) · [Individual classifier](../exp4_indirect_bores/REPORT.md)"]
    (out / "REPORT.md").write_text("\n".join(lines)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("precompute", "evaluate"))
    parser.add_argument("--forma", type=Path)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--calls", type=Path, default=CALLS)
    a = parser.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    if a.stage == "precompute":
        if not a.forma:
            parser.error("precompute requires the native Forma CLI path via --forma")
        precompute(a.out, a.forma.resolve())
    else:
        report(a.out, score(a.out, a.calls))


if __name__ == "__main__":
    main()
