"""Compare four frozen image readouts in the same bounded inverse-CAD solver."""
import argparse
import json
from pathlib import Path

import numpy as np
from patch_bore_panel import get_panel
from two_view_reconstruct import (
    HERE, SCALES, START, STEP, UPPER, audit, candidates, check_intersections,
    choose, fit_group, metrics, render, render_stock, signature, summarize,
)

OUT = HERE / "results/exp3_bore_patches"
CALLS = HERE / "results/exp4_bore_patches/reconstruction_calls.json"
BRANCHES = {"blind": False, "through": True, "upper_free": None}
HEADS = ("trained_patch", "random_patch", "trained_cls", "random_cls")


def save(path, data):
    path.write_text(json.dumps(data, separators=(",", ":")) + "\n")


def solve_pair(goals, camera, finish, stock, group):
    def render_proposals(states):
        requests = [dict(state=list(p), upper=camera, finish=finish) for p in states]
        return render(None, requests, "upper")

    return solve_observations(goals, stock, group, render_proposals)


def solve_observations(goals, stock, group, render_proposals, final_candidates=24):
    """Only observed pixels, calibrated proposal rendering and RNG enter the search."""
    offsets_rng = np.random.default_rng(93018 + group)
    paths = {(i, branch): [START.tolist()] for i in range(len(goals)) for branch in BRANCHES}
    target_features = signature(goals, stock)
    render_counts = dict.fromkeys(paths, 0)
    simulated = 0
    for step, scale in enumerate(SCALES):
        offsets = offsets_rng.uniform(-1, 1, size=(24, 4))
        offsets[0] = 0
        offsets[1:9] = np.r_[np.eye(4), -np.eye(4)]
        count = final_candidates if step == len(SCALES) - 1 else 24
        proposals = {key: candidates(np.asarray(path[-1]), offsets, scale)[:count]
                     for key, path in paths.items()}
        unique = list(dict.fromkeys(tuple(p) for states in proposals.values() for p in states))
        frames = render_proposals(unique)
        simulated += len(frames)
        features = signature(frames, stock)
        indices = {p: j for j, p in enumerate(unique)}
        for i, goal in enumerate(goals):
            residual = np.abs(frames.astype(np.float32) - goal).mean((1, 2, 3)) / 255
            moments = np.abs(features - target_features[i]).sum(1)
            losses = residual + (0.09 if step < 4 else 0.025) * moments
            for branch, decision in BRANCHES.items():
                key = (i, branch)
                states = proposals[key]
                loss = losses[[indices[tuple(p)] for p in states]]
                render_counts[key] += len(loss)
                next_state = choose(states, loss, decision)
                assert np.all(np.abs(next_state - paths[key][-1]) <= STEP + 1e-10)
                paths[key].append(next_state.tolist())
    assert all(n == 24 * (len(SCALES) - 1) + final_candidates for n in render_counts.values())
    return paths, simulated


def precompute(out, native):
    rows = get_panel("reconstruction")
    results = []
    stocks = {}
    equiv = 0
    render_total = 0
    for start in range(0, len(rows), 2):
        pair = rows[start:start + 2]
        a, b = pair
        assert all(a[k] == b[k] for k in ("group", "upper", "lower", "finish"))
        key = (tuple(a["upper"]), tuple(a["finish"]))
        if key not in stocks:
            stocks[key] = render_stock(None, [a], "upper")[0].astype(np.float32)
        goals = render(None, pair, "upper")
        paths, count = solve_pair(goals, a["upper"], a["finish"], stocks[key], a["group"])
        render_total += count
        if start < 4:
            refs = {"upper": stocks[key], "lower": render_stock(None, [a], "lower")[0].astype(np.float32)}
            always = [{"blind": False, "through": True} for _ in pair]
            arms = {branch: (UPPER, None if decision is None else branch, 24)
                    for branch, decision in BRANCHES.items()}
            original = fit_group(pair, always, refs, arms)
            for ref in original:
                assert paths[ref["index"], ref["arm"]] == ref["path"]
                equiv += 1
        # Retrieve CAD truth only here, after all six paths have finished.
        for (i, branch), path in paths.items():
            goal = pair[i]["state"]
            results.append(dict(group=a["group"], index=i, arm=branch, target=goal, path=path,
                                through_call=BRANCHES[branch],
                                **metrics(np.asarray(path[-1]), np.asarray(goal))))
        if (start + 2) % 32 == 0:
            print(f"Solved {start + 2}/{len(rows)} parts", flush=True)
    save(out / "branches.json", results)
    checks = dict(native_states=audit(results), intersections=check_intersections(results, native),
                  direct_path_matches=equiv, proposals_per_part_per_policy=24 * len(SCALES),
                  distinct_upper_candidates_rendered=render_total, upper_stock_references=len(stocks))
    save(out / "checks.json", checks)


def score_calls(parts, predictions, branches):
    lookup = {(r["group"], r["index"], r["arm"]): r for r in branches}
    rows = []
    for i, (part, prediction) in enumerate(zip(parts, predictions, strict=True)):
        assert part["group"] == prediction["group"] and part["state"] == prediction["state"]
        for arm in (*HEADS, "upper_free"):
            if arm == "upper_free":
                branch = "upper_free"
            else:
                call = prediction[arm]
                assert isinstance(call, bool)
                branch = "through" if call else "blind"
            row = lookup[part["group"], i % 2, branch]
            assert row["target"] == part["state"]
            rows.append(dict(row, arm=arm, branch=branch))
    comparisons = [(other, "trained_patch") for other in ("random_patch", "trained_cls", "upper_free")]
    scores = summarize(rows, (*HEADS, "upper_free"), comparisons)
    correct_branch = [r for r in branches if r["arm"] in ("through", "blind") and r["correct_topology"]]
    assert len(correct_branch) == len(parts)
    scores["correct_branch_posthoc_mean_iou"] = float(np.mean([r["bore_iou"] for r in correct_branch]))
    for arm, score in scores["arms"].items():
        counts = {}
        for name, through_true in (("blind", False), ("through", True)):
            sub = [r for r in rows if r["arm"] == arm and (r["target"][3] >= .64) == through_true]
            counts[name] = {"parts": len(sub), "correct": sum(r["correct_topology"] for r in sub)}
        score["class_counts"] = counts
    return scores, rows


def evaluate(out, calls_path):
    parts = get_panel("reconstruction")
    predictions = json.loads(calls_path.read_text())
    branches = json.loads((out / "branches.json").read_text())
    scores, rows = score_calls(parts, predictions, branches)
    (out / "summary.json").write_text(json.dumps(scores, indent=2) + "\n")
    save(out / "per_part.json", rows)
    report(out, scores)


def report(out, scores):
    checks = json.loads((out / "checks.json").read_text())
    labels = {"trained_patch": "Trained patch tokens", "random_patch": "Random patch tokens",
              "trained_cls": "Trained CLS", "random_cls": "Random CLS", "upper_free": "Unconstrained"}
    vs_random = scores["differences"]["trained_patch minus random_patch"]["bore_iou"]
    trained = scores["arms"]["trained_patch"]
    random = scores["arms"]["random_patch"]
    lines = [
        "# Predicting topology before inverse CAD reconstruction", "",
        f"The trained patch readout scored **{trained['bore_iou']:.3f} bore IoU** and recovered "
        f"**{trained['topology_count']}/128** topologies. The same pipeline with seed-99 random "
        f"encoder weights scored **{random['bore_iou']:.3f}** and **{random['topology_count']}/128**. "
        f"The paired interval for the trained-minus-random IoU difference was "
        f"[{vs_random[1]:+.4f}, {vs_random[2]:+.4f}].", "",
        "On a new panel of 128 plates, each classifier received upper and underside RGB images. "
        "Its predicted blind/through decision constrained eight physical CAD edits. "
        "The visual objective scored every candidate with the upper camera. "
        "Each arm received 192 proposal renderings per part.", "",
        "| Decision source | Bore IoU | Blind correct | Through correct | Total correct | Solid IoU | "
        "Center error | Radius error | Depth error |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, name in labels.items():
        v = scores["arms"][arm]
        c = v["class_counts"]
        lines.append(f"| {name} | {v['bore_iou']:.3f} | {c['blind']['correct']}/64 | "
                     f"{c['through']['correct']}/64 | {v['topology_count']}/128 | "
                     f"{v['solid_iou']:.3f} | {v['center_error']:.3f} | {v['radius_error']:.3f} | "
                     f"{v['depth_error']:.3f} |")
    lines += ["", "Bore IoU measures the overlap of the removed 3D volumes. Solid IoU includes the "
              "surrounding stock. Center, radius and effective-depth errors are in model units. "
              "The plate measures 2.60 × 2.00 × 0.64.", "",
              "| Trained patch minus comparator | Change in bore IoU [95% interval] | "
              "Change in correct topology, percentage points [95% interval] |",
              "|---|---:|---:|"]
    for arm in ("random_patch", "trained_cls", "upper_free"):
        diff = scores["differences"]["trained_patch minus " + arm]
        iou = diff["bore_iou"]
        top = np.asarray(diff["correct_topology"]) * 100
        lines.append(f"| {labels[arm]} | {iou[0]:+.5f} [{iou[1]:+.4f}, {iou[2]:+.4f}] | "
                     f"{top[0]:+.1f} [{top[1]:+.1f}, {top[2]:+.1f}] |")
    lines += ["", "The intervals use 10,000 paired bootstrap draws over the 64 matched geometry "
              "pairs. Each blind/through pair shared its center, radius, cameras and finish. "
              "These intervals apply to the four tested rigs and four finishes. "
              "Every classifier used both views and the same geometry scoring. A correct final "
              "topology in a constrained arm reflects its upstream call. Selecting the true "
              "topology retrospectively for each part gave mean bore IoU "
              f"{scores['correct_branch_posthoc_mean_iou']:.3f}. The remaining error in that "
              "diagnostic comes from continuous geometry fitting.", "",
              "## Controls and independent checks", "",
              "For each part we precomputed the deterministic trajectories for forced blind, forced "
              "through and unconstrained optimization before loading predictions. Classifiers "
              "selected a path by their decision on that individual part. "
              "At decision time the solver received target RGB, stock RGB, camera and finish "
              "calibration and a group seed. Ground-truth CAD parameters were used to generate "
              "observations and to grade finished reconstructions.", "",
              f"All {checks['direct_path_matches']} trajectories on the first two matched pairs "
              "exactly reproduced the original fitter when called directly. "
              f"The implementation rendered {checks['distinct_upper_candidates_rendered']:,} "
              "distinct upper-view proposals summed over pair and round after reusing identical "
              "proposals across counterfactuals. The online cost of any one policy was 24 candidates "
              "in each of 8 rounds. All classifiers shared the same two target views, and upper-image "
              f"scoring reused {checks['upper_stock_references']} stock references across the panel.", "",
              f"Forma checked watertightness, genus and volume on {checks['native_states']['unique_states']} "
              "distinct target/final solids. The largest absolute volume discrepancy was "
              f"{checks['native_states']['max_solid_volume_difference']:.2g}. "
              f"Independent 3D Boolean intersections on {checks['intersections']['unique_comparisons']} "
              f"distinct target/estimate pairs agreed with bore IoU to "
              f"{checks['intersections']['max_bore_iou_difference']:.2g}.", "",
              "The experiment covers a known stock plate and one circular bore. Every arm uses "
              "registered stock RGB and an accurate simulator for its edit ranking. "
              "Evidence about the classifier comes from changing the readout while holding that "
              "search fixed.", "",
              "To reproduce, run the following with the experiment Python environment from the worktree root.", "",
              "```sh", "src=experiments/cleanjepa/colab_scale_exp4/bore_patch_reconstruct.py",
              'python "$src" precompute --forma /path/to/forma',
              'python "$src" evaluate', "```", "",
              "All native checks, the per-part selected paths and all three possible paths are saved "
              "alongside this report. [Protocol](PROTOCOL.md) · [Native checks](checks.json) · "
              "[Scores and paired intervals](summary.json) · [Selected paths](per_part.json) · "
              "[Classifier experiment](../exp4_bore_patches/REPORT.md)"]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["precompute", "evaluate"])
    p.add_argument("--forma", type=Path, help="Native Forma CLI used to verify bore intersections")
    p.add_argument("--calls", type=Path, default=CALLS)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "precompute":
        if args.forma is None:
            p.error("precompute needs --forma pointing to the native CLI")
        precompute(args.out, args.forma.resolve())
    else:
        evaluate(args.out, args.calls)


if __name__ == "__main__":
    main()
