"""Inverse CAD from textured RGB with matched, calibrated proposal rendering."""
import argparse
import json
from pathlib import Path

import numpy as np
from bore_patch_reconstruct import (
    BRANCHES, HEADS, HERE, audit, check_intersections, metrics, save,
    score_calls, solve_observations,
)
from textured_bore_panel import TEXTURES, get_panel, render, render_stock
from two_view_reconstruct import SCALES, candidates, choose, signature

OUT = HERE / "results/exp3_textured_bores"
CALLS = HERE / "results/exp4_textured_bores/reconstruction_calls.json"


def precompute(out, native):
    rows = get_panel("reconstruction")
    # A legacy binary silently ignores appearance in the request. Detect it before search.
    sample = rows[0]
    neutral = {k: sample[k] for k in ("upper", "finish")}
    reference = render_stock(None, [sample, neutral], "upper")
    changed = int(np.any(reference[0] != reference[1], axis=2).sum())
    if not changed:
        raise RuntimeError("Native renderer ignored the textured appearance")
    results = []
    stocks = {}
    individual_matches = 0
    simulations = 0
    for start in range(0, len(rows), 2):
        a, b = rows[start:start+2]
        assert a["group"] == b["group"]
        settings = {k: a[k] for k in ("upper", "finish", "appearance")}
        assert all(value == b[k] for k, value in settings.items())
        key = json.dumps(settings, sort_keys=True)
        if key not in stocks:
            stocks[key] = render_stock(None, [settings], "upper")[0].astype(np.float32)
        goals = render(None, [a, b], "upper")

        # The renderer receives only calibration and the optimizer's own proposed states.
        def proposals(states):
            return render(None, [dict(settings, state=list(p)) for p in states], "upper")

        paths, count = solve_observations(goals, stocks[key], a["group"], proposals)
        simulations += count
        if start == 0:
            for i in range(2):
                individual, _ = solve_observations(goals[i:i+1], stocks[key], a["group"], proposals)
                for branch in BRANCHES:
                    assert individual[0, branch] == paths[i, branch]
                    individual_matches += 1
        for (i, branch), path in paths.items():
            actual = rows[start + i]["state"]
            results.append(dict(group=a["group"], index=i, arm=branch, target=actual, path=path,
                                through_call=BRANCHES[branch],
                                **metrics(np.asarray(path[-1]), np.asarray(actual))))
        if (start + 2) % 16 == 0:
            print(f"Solved {start + 2}/{len(rows)} textured plates", flush=True)
    save(out / "branches.json", results)
    print("Saved all counterfactual paths", flush=True)
    checks = dict(native_states=audit(results), intersections=check_intersections(results, native),
                  independent_paths_replayed=individual_matches, proposals_per_part_per_policy=192,
                  calibration_check_changed_pixels=changed,
                  distinct_upper_candidates_rendered=simulations, stock_references=len(stocks))
    save(out / "checks.json", checks)


def strict_budget(out, native):
    source = json.loads((out / "branches.json").read_text())
    lookup = {(r["group"], r["index"], r["arm"]): r for r in source}
    parts = get_panel("reconstruction")
    final = []
    matches = 0
    render_count = 0
    for i in range(0, len(parts), 2):
        pair = parts[i:i+2]
        group = pair[0]["group"]
        calibrated = {k: pair[0][k] for k in ("upper", "finish", "appearance")}
        assert all(v == pair[1][k] for k,v in calibrated.items())
        goals = render(None, pair, "upper")
        stock = render_stock(None, [calibrated], "upper")[0].astype(np.float32)
        target_features = signature(goals, stock)
        rng = np.random.default_rng(93018 + group)
        # Recreate all draws (including last round) so every sampled offset stays identical.
        offsets = rng.uniform(-1, 1, size=(len(SCALES), 24, 4))[-1]
        offsets[0] = 0
        offsets[1:9] = np.r_[np.eye(4), -np.eye(4)]
        proposals = {}
        for j in range(2):
            for branch in BRANCHES:
                penultimate = lookup[group, j, branch]["path"][-2]
                states = candidates(np.asarray(penultimate), offsets, SCALES[-1])
                proposals[j, branch] = states if i == 0 else states[:21]
        unique = list(dict.fromkeys(tuple(p) for states in proposals.values() for p in states))
        images = render(None, [dict(calibrated, state=list(p)) for p in unique], "upper")
        render_count += len(images)
        indices = {p: n for n, p in enumerate(unique)}
        features = signature(images, stock)
        for j, goal in enumerate(goals):
            residual = np.abs(images.astype(np.float32) - goal).mean((1, 2, 3)) / 255
            loss = residual + .025 * np.abs(features - target_features[j]).sum(1)
            for branch, call in BRANCHES.items():
                base = lookup[group, j, branch]
                states = proposals[j, branch]
                values = loss[[indices[tuple(p)] for p in states]]
                if i == 0:
                    assert choose(states, values, call).tolist() == base["path"][-1]
                    matches += 1
                chosen = choose(states[:21], values[:21], call)
                path = base["path"][:-1] + [chosen.tolist()]
                final.append(dict(base, path=path, **metrics(chosen, np.asarray(base["target"]))))
    dest = out / "strict_192"
    dest.mkdir(exist_ok=True)
    save(dest / "branches.json", final)
    checks = dict(native_states=audit(final), intersections=check_intersections(final, native),
                  direct_full_final_round_matches=matches, proposals_per_part_per_policy=7*24+21,
                  observations_per_part=2, stock_per_part=1, total_images_per_part=192,
                  last_round_unique_replay_renders=render_count)
    save(dest / "checks.json", checks)


def evaluate(out, calls):
    parts = get_panel("reconstruction")
    predictions = json.loads(calls.read_text())
    scores, rows = score_calls(parts, predictions, json.loads((out / "branches.json").read_text()))
    scores["matched_patch_decisions"] = sum(r["trained_patch"] == r["random_patch"] for r in predictions)
    textures = {r["group"]: r["appearance"]["texture"] for r in parts}
    by_material = {}
    for code, texture in enumerate(TEXTURES):
        section = [r for r in rows if textures[r["group"]] == code]
        by_material[texture] = {}
        for arm in (*HEADS, "upper_free"):
            selected = [r for r in section if r["arm"] == arm]
            by_material[texture][arm] = dict(
                parts=len(selected), bore_iou=float(np.mean([r["bore_iou"] for r in selected])),
                correct_topology=sum(r["correct_topology"] for r in selected),
            )
    scores["by_surface"] = by_material
    (out / "summary.json").write_text(json.dumps(scores, indent=2) + "\n")
    save(out / "per_part.json", rows)
    return scores


def write_strict_report(out, scores, main):
    checks = json.loads((out / "checks.json").read_text())
    lines = ["# Reconstruction at 192 total charged images", "",
             "Charge two target views, one matched stock reference and 189 proposal images per "
             "part. The first seven rounds evaluate 24 edits each. The last round uses the first "
             "21 of the original 24 proposals. All methods follow their original seven-edit "
             "prefix exactly and retain identical camera, illumination, texture and finish. "
             "Each method is charged both target views, including the unconstrained control. "
             "Classifier decisions come from the same primary run.", "",
             "| Decision source | Bore IoU, strict | Bore IoU, original | Correct, strict | Correct, original |",
             "|---|---:|---:|---:|---:|"]
    for arm, label in (("trained_patch", "Trained patches"), ("random_patch", "Seed-99 random patches"),
                       ("upper_free", "Unconstrained")):
        a,b = scores["arms"][arm],main["arms"][arm]
        lines.append(f"| {label} | {a['bore_iou']:.4f} | {b['bore_iou']:.4f} | "
                     f"{a['topology_count']}/128 | {b['topology_count']}/128 |")
    lines += ["", "| Trained patch minus comparator | Mean change in bore IoU [95% group interval] |",
              "|---|---:|"]
    for key,label in (("random_patch","Seed-99 random patches"), ("upper_free","Unconstrained")):
        d = scores["differences"]["trained_patch minus "+key]["bore_iou"]
        lines.append(f"| {label} | {d[0]:+.4f} [{d[1]:+.4f}, {d[2]:+.4f}] |")
    d = scores["differences"]["trained_patch minus random_patch"]["bore_iou"]
    dm = main["differences"]["trained_patch minus random_patch"]["bore_iou"]
    directions = [1 if v[1] > 0 else -1 if v[2] < 0 else 0 for v in (d,dm)]
    conclusion = ("The two budgets give the same conclusion about trained and random patch weights."
                  if directions[0] == directions[1] else
                  "The paired interval changes the conclusion about trained and random patch weights.")
    lines += ["", conclusion, "",
              f"Independent checks on the first two individuals reproduced "
              f"{checks['direct_full_final_round_matches']} original final choices when all 24 "
              "candidates were restored. Native volume and genus checks passed, and native Boolean "
              f"bore IoU agreed within {checks['intersections']['max_bore_iou_difference']:.2g}.", "",
              "[Full intervals](summary.json) · [Native checks](checks.json) · "
              "[Selected paths](per_part.json) · [Primary comparison](../REPORT.md)"]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")


def write_report(out, scores):
    checks = json.loads((out / "checks.json").read_text())
    arms = scores["arms"]
    labels = dict(trained_patch="Trained patch tokens", random_patch="Random patch tokens",
                  trained_cls="Trained CLS", random_cls="Random CLS", upper_free="Unconstrained")
    key_diff = scores["differences"]["trained_patch minus random_patch"]["bore_iou"]
    lines = [
        "# Inverse CAD from textured bore images", "",
        f"On 128 fresh plates, the trained patch readout produced mean bore IoU "
        f"**{arms['trained_patch']['bore_iou']:.3f}**. The seed-99 random patch readout reached "
        f"**{arms['random_patch']['bore_iou']:.3f}**. The paired difference was {key_diff[0]:+.4f}, "
        f"with a 95% interval of {key_diff[1]:+.4f} to {key_diff[2]:+.4f}. The trained and random "
        f"patch readouts selected the same topology and identical edit paths on "
        f"{scores['matched_patch_decisions']}/128 individual parts.", "",
        "| Topology decision | Bore IoU | Correct topology | Blind correct | Through correct | "
        "Solid IoU | Center error | Radius error | Depth error |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in (*HEADS, "upper_free"):
        v = arms[arm]
        c = v["class_counts"]
        lines.append(f"| {labels[arm]} | {v['bore_iou']:.3f} | {v['topology_count']}/128 | "
                     f"{c['blind']['correct']}/64 | {c['through']['correct']}/64 | "
                     f"{v['solid_iou']:.3f} | {v['center_error']:.3f} | {v['radius_error']:.3f} | "
                     f"{v['depth_error']:.3f} |")
    lines += ["", "Bore IoU measures the intersection over union of removed 3D volumes. Solid IoU "
              "includes the surrounding stock. The plate measures 2.60 × 2.00 × 0.64 model units. "
              "Depth error measures effective depth inside the stock.", "",
              "| Trained patch minus comparator | Bore IoU difference [95% interval] | "
              "Topology difference in percentage points [95% interval] |", "|---|---:|---:|"]
    for other in ("random_patch", "trained_cls", "upper_free"):
        diff = scores["differences"]["trained_patch minus " + other]
        dv = diff["bore_iou"]
        dt = np.asarray(diff["correct_topology"]) * 100
        lines.append(f"| {labels[other]} | {dv[0]:+.4f} [{dv[1]:+.4f}, {dv[2]:+.4f}] | "
                     f"{dt[0]:+.1f} [{dt[1]:+.1f}, {dt[2]:+.1f}] |")
    lines += ["", "The 95% intervals resample complete geometry pairs 10,000 times. Each pair contains "
              "a blind and a through bore with identical center, radius and appearance. Scope is "
              "the sampled rigs, textures, finishes and lighting. The CAD template, camera and "
              "per-group appearance are known to the proposer and its stock renderer. The four "
              "classifier arms receive the same two goal images.", "",
              f"Retrospectively supplying the correct topology for every part yields "
              f"{scores['correct_branch_posthoc_mean_iou']:.3f} bore IoU. The residual error in "
              "that diagnostic is geometric fitting error.", "",
              "## Search and verification", "",
              "We froze the previous search before scoring the panel. Each policy ranks 24 reachable "
              "upper-camera proposals per round for eight rounds, matching the earlier 192-proposal "
              "budget. All policies have the same random draws, edit limits, stock reference and "
              "objective. Each search produced one path for each possible topology call and one "
              "unconstrained path before any classifier decisions were loaded. Each decision selects "
              "the corresponding individual path.", "",
              f"The solver reused identical proposed states across counterfactuals and siblings, "
              f"rendering {checks['distinct_upper_candidates_rendered']:,} distinct candidates summed "
              f"over group and round, plus {checks['stock_references']} upper stock references. "
              f"All {checks['independent_paths_replayed']} single-part paths checked on the first pair "
              "matched those from batched search. Classifier inference and the two target views are "
              "separate from the proposal count.", "",
              f"Native Forma checked the watertightness, topology and volume of "
              f"{checks['native_states']['unique_states']} distinct target and reconstructed solids. "
              f"The maximum absolute solid-volume discrepancy was "
              f"{checks['native_states']['max_solid_volume_difference']:.2g}. Direct native Boolean "
              f"intersection of {checks['intersections']['unique_comparisons']} distinct target/estimate "
              f"bore pairs agreed with analytic bore IoU within "
              f"{checks['intersections']['max_bore_iou_difference']:.2g}.", "",
              "To reproduce, call the following from the worktree root with the experiment Python environment.", "",
              "```sh", "src=experiments/cleanjepa/colab_scale_exp4/textured_bore_reconstruct.py",
              'python "$src" precompute --forma /path/to/forma',
              'python "$src" strict-budget --forma /path/to/forma', 'python "$src" evaluate', "```", "",
              "[192-total-image sensitivity](strict_192/REPORT.md) · [Protocol](PROTOCOL.md) · [All paths](branches.json) · [Selected paths](per_part.json) · "
              "[Intervals](summary.json) · [Native checks](checks.json) · "
              "[Classifier](../exp4_textured_bores/REPORT.md)"]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("precompute", "strict-budget", "evaluate"))
    p.add_argument("--calls", type=Path, default=CALLS)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--forma", type=Path, help="Built native Forma CLI used for the intersection audit")
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.stage in ("precompute", "strict-budget"):
        if args.forma is None:
            p.error("precompute requires --forma")
        operation = precompute if args.stage == "precompute" else strict_budget
        operation(args.out, args.forma.resolve())
    else:
        primary = evaluate(args.out, args.calls)
        write_report(args.out, primary)
        strict = args.out / "strict_192"
        if (strict / "checks.json").is_file():
            write_strict_report(strict, evaluate(strict, args.calls), primary)


if __name__ == "__main__":
    main()
