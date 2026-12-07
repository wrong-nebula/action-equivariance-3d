"""Strict-budget inverse CAD with policy-selected cameras and matched render calibration."""
import argparse
import json
from pathlib import Path

import numpy as np
from active_bore_panel import camera, get_panel, render
from bore_patch_reconstruct import (
    BRANCHES, HERE, audit, check_intersections, metrics, save, solve_observations, summarize,
)
from two_view_panel import render as render_states
from two_view_panel import render_stock

OUT = HERE / "results/exp3_active_bores"
CALLS = HERE / "results/exp4_active_bores/reconstruction_calls.json"
POLICIES = ("trained", "random", "fixed", "uniform")
SECONDARY = ("task_trained", "task_random")
HEADS = ("trained", "random")
CONSTANTS = ("upper_free", "blind", "through")


def precompute(out, which, native):
    parts = get_panel("reconstruction")
    view = "first" if which == "first" else int(which)
    results = []
    shared = 0
    checks = 0
    for start in range(0, len(parts), 2):
        a, b = parts[start:start + 2]
        pose = list(camera(a, view))
        setup = {"upper": pose, "appearance": a["appearance"], "finish": a["finish"]}
        assert list(camera(b, view)) == pose
        assert all(a[k] == b[k] for k in ("group", "appearance", "finish"))
        goals = render(None, [a, b], view)
        stock = render_stock(None, [setup], "upper")[0].astype(np.float32)
        assert goals.shape == (2, 128, 128, 3)

        def propose(states):
            # Shape state comes exclusively from the optimizer.
            records = [dict(setup, state=list(p)) for p in states]
            return render_states(None, records, "upper")

        if start == 0:
            # Known physical target control validates our ordinary proposal renderer against
            # the panel renderer's own selected-angle path. This check is outside search.
            assert np.array_equal(propose([a["state"], b["state"]]), goals)
        paths, actual_renders = solve_observations(goals, stock, a["group"], propose, final_candidates=21)
        shared += actual_renders
        if start == 0:
            for j in range(2):
                one, _ = solve_observations(goals[j:j+1], stock, a["group"], propose, final_candidates=21)
                for branch in BRANCHES:
                    assert one[0, branch] == paths[j, branch]
                    checks += 1
        for (j, branch), path in paths.items():
            target = parts[start + j]["state"]
            assert len(path) == 9
            results.append(dict(group=a["group"], index=j, arm=branch, target=target, path=path,
                                through_call=BRANCHES[branch], camera=pose, camera_index=view,
                                estimated_genus=int(path[-1][3] >= .64), target_genus=int(target[3] >= .64),
                                **metrics(np.asarray(path[-1]), np.asarray(target))))
        if (start+2) % 32 == 0:
            print(f"Camera {which}: {start+2}/{len(parts)}", flush=True)
    save(out / f"branches_{which}.json", results)
    save(out / f"checks_{which}.json", dict(
        native_meshes=audit(results), native_intersections=check_intersections(results, native),
        individually_verified_paths=checks, shared_native_proposal_renders=shared,
        target_images=2, calibration_images=1, candidate_images=189, total_charged_images=192,
    ))


def key(scorer, policy, arm):
    if scorer == "first" and arm in CONSTANTS:
        return arm
    return f"{scorer}.{policy}.{arm}"


def comparisons(complete, policies, first_only):
    pairs = []
    scorers = ("first", "second") if complete else ("first",)
    for scorer in scorers:
        primary = key(scorer, "trained", "trained")
        pairs.append((key(scorer, "random", "random"), primary))
        # Compare policies with a common decoder, and compare the two decoders at each policy.
        for head in HEADS:
            for policy in ("random", "fixed", "uniform"):
                pairs.append((key(scorer, policy, head), key(scorer, "trained", head)))
        for policy in policies:
            pairs.append((key(scorer, policy, "random"), key(scorer, policy, "trained")))
            for control in CONSTANTS:
                pairs.append((key(scorer, policy, control), key(scorer, policy, "trained")))
            if complete and scorer == "second":
                for head in (*HEADS, *CONSTANTS):
                    pairs.append((key("first", policy, head), key("second", policy, head)))
        if "task_trained" in policies and "task_random" in policies:
            for secondary, original in zip(SECONDARY, ("trained", "random"), strict=True):
                for head in HEADS:
                    pairs.append((key(scorer, original, head), key(scorer, secondary, head)))
                    pairs.append((key(scorer, "fixed", head), key(scorer, secondary, head)))
            pairs.append((key(scorer, "task_random", "random"), key(scorer, "task_trained", "trained")))
            if scorer == "second":
                pairs.append((key(scorer, "fixed", "upper_free"), key(scorer, "task_trained", "upper_free")))
        if scorer == "second":
            # Isolate camera selection's direct effect when no image-derived topology is imposed.
            for policy in ("random", "fixed", "uniform"):
                pairs.append((key(scorer, policy, "upper_free"), key(scorer, "trained", "upper_free")))
    if first_only:
        for head in HEADS:
            control = key("first", "repeated_first", head)
            pairs += [(control, key("first", "trained", head)),
                      (control, key("first", "fixed", head)), ("upper_free", control)]
    return list(dict.fromkeys(pairs))


def score(out, calls, complete):
    parts = get_panel("reconstruction")
    predictions = json.loads(calls.read_text())
    policies = (*POLICIES, *(p for p in SECONDARY if p in predictions[0]["choices"]))
    first_only = "first_only" in predictions[0]
    angles = ["first", "0", "1", "2", "3"] if complete else ["first"]
    paths = {}
    for angle in angles:
        for item in json.loads((out / f"branches_{angle}.json").read_text()):
            paths[angle, item["group"], item["index"], item["arm"]] = item
    selected = []
    for i, (part, pred) in enumerate(zip(parts, predictions, strict=True)):
        assert pred["state"] == part["state"] and pred["group"] == part["group"]
        group = part["group"]
        for scorer in (("first", "second") if complete else ("first",)):
            for policy in policies:
                action = pred["choices"][policy]
                assert type(action) is int and action in range(4)
                angle = "first" if scorer == "first" else str(action)
                for arm in (*HEADS, *CONSTANTS):
                    if scorer == "first" and arm in CONSTANTS and policy != "trained":
                        continue  # Common first-view control, independent of acquisition.
                    if arm in HEADS:
                        decision = pred["calls"][policy][arm]
                        assert isinstance(decision, bool)
                        branch = "through" if decision else "blind"
                    else:
                        branch = arm
                    row = paths[angle, group, i % 2, branch]
                    assert row["target"] == part["state"]
                    assert row["camera"] == list(camera(part, "first" if angle == "first" else action))
                    chosen = key(scorer, policy, arm)
                    selected.append(dict(row, arm=chosen, branch=branch, scoring=scorer,
                                         acquisition=(None if scorer=="first" and arm in CONSTANTS else policy),
                                         acquired_action=(None if scorer=="first" and arm in CONSTANTS else action)))
        if first_only:
            for head in HEADS:
                call = pred["first_only"][head]
                assert isinstance(call, bool)
                branch = "through" if call else "blind"
                base = paths["first", group, i%2, branch]
                selected.append(dict(base, arm=key("first", "repeated_first", head), branch=branch,
                                     scoring="first", acquisition="repeated_first", acquired_action=None))
    names = list(dict.fromkeys(r["arm"] for r in selected))
    scores = summarize(selected, names, comparisons(complete, policies, first_only))
    for arm, v in scores["arms"].items():
        sub = [r for r in selected if r["arm"] == arm]
        assert len(sub) == len(parts)
        for code, label in enumerate(("blind", "through")):
            v[label + "_count"] = sum(r["estimated_genus"] == r["target_genus"] == code for r in sub)
    scores["with_repeated_first"] = first_only
    scores["actions"] = {p: np.bincount([r["choices"][p] for r in predictions], minlength=4).tolist()
                         for p in policies}
    if complete:
        # Offline only: a fully informed oracle may inspect exact IoUs at unacquired angles.
        cube = np.array([[[paths[str(a), group, index, "upper_free"]["bore_iou"]
                           for a in range(4)] for index in range(2)]
                         for group in sorted({r["group"] for r in parts})])
        shared_best = cube.mean(axis=1).max(axis=1)
        scores["geometry_headroom"] = {
            "mean_free_iou_by_action": cube.mean(axis=(0, 1)).tolist(),
            "best_per_individual": float(cube.max(axis=2).mean()),
            "best_shared_angle_per_pair": float(shared_best.mean()),
        }
    scores["only_chosen_view_charged"] = True
    return selected, scores


def write_report(out, scores):
    arms = scores["arms"]
    policies = list(scores["actions"])
    labels = {"trained": "Trained", "random": "Random weights", "fixed": "Fixed",
              "uniform": "Uniform", "task_trained": "Task objective, trained",
              "task_random": "Task objective, random"}
    first = arms[key("first", "trained", "trained")]
    second = arms[key("second", "trained", "trained")]
    lines = ["# Active camera selection for bore reconstruction", "",
             f"The matched trained camera selector and topology detector scored "
             f"**{first['bore_iou']:.3f} bore IoU** with first-camera edit scoring, and "
             f"**{second['bore_iou']:.3f}** when the edits were scored at its acquired camera. "
             f"The final models had the correct blind/through topology on "
             f"**{second['topology_count']}/128** parts. The evaluation budget in both "
             "cases is 192 native images per part.", "",
             "Each camera policy chooses one of four possible follow-ups from the same initial "
             "observation. All four follow-ups have the same elevation within a rig and differ in "
             "azimuth. Their common elevation is higher than the first camera's. "
             "Both topology heads were evaluated at the same policy choices. The historical "
             "solver uses the second image to choose blind or through, then scores edits on the "
             "first image. The acquired-camera solver uses the same topology call but scores all "
             "edits against that policy's actual second camera, with matching stock calibration.", "",
             "| Acquisition policy | Trained head, first / acquired IoU | Trained topology | "
             "Random head, first / acquired IoU | Random topology |", "|---|---:|---:|---:|---:|"]
    for policy in policies:
        cells = []
        for head in HEADS:
            f, a = (arms[key(scorer, policy, head)] for scorer in ("first", "second"))
            assert f["topology_count"] == a["topology_count"]
            cells.extend([f"{f['bore_iou']:.3f} / {a['bore_iou']:.3f}",
                          f"{a['topology_count']}/128 ({a['blind_count']} blind, {a['through_count']} through)"])
        lines.append("| " + labels[policy] + " | " + " | ".join(cells) + " |")
    lines += ["", "Trained and random-weight selectors use the primary camera objective. "
              "Fixed uses one validation-selected action. Uniform is seeded independently of "
              "the CAD target. Rows marked task objective use the separately specified "
              "validation-calibrated acquisition score.", "",
              "## What changed the 3D fit", "",
              "| Paired comparison | Bore IoU change [95% interval] | "
              "Correct topology change, percentage points [95% interval] |",
              "|---|---:|---:|"]

    def comparison(label, before, after):
        d = scores["differences"][f"{after} minus {before}"]
        v = d["bore_iou"]
        t = np.array(d["correct_topology"]) * 100
        lines.append(f"| {label} | {v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}] | "
                     f"{t[0]:+.1f} [{t[1]:+.1f}, {t[2]:+.1f}] |")

    for scorer, name in (("first", "First-camera scoring"), ("second", "Acquired-camera scoring")):
        primary = key(scorer, "trained", "trained")
        comparison(name + ", matched trained minus matched random",
                   key(scorer, "random", "random"), primary)
        for control in ("fixed", "uniform", "random"):
            comparison(name + ", trained minus " + labels[control].lower() + " selector, same trained head",
                       key(scorer, control, "trained"), primary)
        comparison(name + ", trained minus random head, same trained selector",
                   key(scorer, "trained", "random"), primary)
    if scores["with_repeated_first"]:
        comparison("First-camera scoring, matched trained minus repeated-first trained decoder",
                   key("first", "repeated_first", "trained"), key("first", "trained", "trained"))
        comparison("First-camera scoring, fixed trained decoder minus repeated-first trained decoder",
                   key("first", "repeated_first", "trained"), key("first", "fixed", "trained"))
    comparison("Acquired minus first scoring, matched trained",
               key("first", "trained", "trained"), key("second", "trained", "trained"))
    comparison("Acquired minus first scoring, fixed selector and trained head",
               key("first", "fixed", "trained"), key("second", "fixed", "trained"))
    comparison("Acquired minus first scoring, trained selector and free topology",
               "upper_free", key("second", "trained", "upper_free"))
    comparison("Acquired scoring, matched trained minus free topology, same trained selector",
               key("second", "trained", "upper_free"), key("second", "trained", "trained"))
    comparison("Acquired scoring, trained minus random selector, free topology",
               key("second", "random", "upper_free"), key("second", "trained", "upper_free"))
    comparison("Acquired scoring, trained minus fixed selector, free topology",
               key("second", "fixed", "upper_free"), key("second", "trained", "upper_free"))
    if all(p in policies for p in SECONDARY):
        comparison("Acquired scoring, task-trained minus task-random, matched heads",
                   key("second", "task_random", "random"), key("second", "task_trained", "trained"))
        comparison("Acquired scoring, task-trained minus fixed acquisition, same trained head",
                   key("second", "fixed", "trained"), key("second", "task_trained", "trained"))
    lines += ["", "Intervals use 10,000 paired bootstrap draws of whole geometry pairs. The "
              "64 pairs comprise 128 individual decisions, one blind and one through per pair. "
              "In constrained arms a second versus first scoring comparison holds the topology decision fixed, so "
              "its bore-IoU change measures refitting the continuous bore shape. Comparing two "
              "second-view policies under the same head controls for the common elevation change. "
              "Estimates apply to the tested panel and selected validation settings.", "",
              "## Constant and unconstrained controls", "",
              "| Scoring camera | Free topology IoU / correct | Always blind IoU / correct | "
              "Always through IoU / correct |", "|---|---:|---:|---:|"]
    for scorer, policy in [("first", "trained"), *(("second", p) for p in policies)]:
        label = "First" if scorer == "first" else "Acquired by " + labels[policy].lower()
        cells = []
        for arm in CONSTANTS:
            v = arms[key(scorer, policy, arm)]
            cells.append(f"{v['bore_iou']:.3f} / {v['topology_count']}/128")
        lines.append("| " + label + " | " + " | ".join(cells) + " |")
    bounds = scores["geometry_headroom"]
    lines += ["", "For an offline diagnostic, we scored unconstrained reconstructions at each "
              "possible second angle against the true CAD geometry. The four single-action means "
              "in menu order were " + ", ".join(f"{x:.3f}" for x in bounds["mean_free_iou_by_action"]) +
              f". Choosing the best angle retrospectively for each matched pair reached "
              f"{bounds['best_shared_angle_per_pair']:.3f}. Choosing separately with access to "
              f"each individual's true IoU reached {bounds['best_per_individual']:.3f}. "
              "These use all four angles and ground truth solely to measure selection headroom."]
    audits = [json.loads((out/f"checks_{v}.json").read_text()) for v in ("first","0","1","2","3")]
    lines += ["", "Each deployed arm uses two target images, one registered stock image at its "
              "scoring camera and 189 single-view candidate images. The first seven rounds score 24 "
              "proposals and the eighth scores 21. The family, camera poses, uniform finish, texture "
              "and illumination are known to the reconstruction renderer. All branches share the "
              "same bounded CAD edits and proposal randomness. Native render resolution is 128 × 128. "
              "Bore IoU measures overlap of the removed 3D volume. Solid IoU includes the surrounding "
              "2.60 × 2.00 × 0.64 stock.", "",
              "The benchmark rendered all five possible scoring angles offline so the matched "
              "comparisons could reuse identical trajectories. At deployment each arm charges and "
              "uses exactly one selected scoring camera for its stock and candidate renders. "
              "No target state enters the optimizer or camera decision. When deriving these results "
              "the targets were used to produce the goal images and for final grading.", "",
              f"All {sum(a['individually_verified_paths'] for a in audits)} single-part replayed "
              "paths reproduced the batched trajectories. At each camera our proposal renderer also "
              "reproduced the panel renderer's goal pixels exactly on the first pair. Independent "
              f"mesh-volume checks had maximum absolute error "
              f"{max(a['native_meshes']['max_solid_volume_difference'] for a in audits):.2g}. "
              "Native mesh invariants confirmed watertightness and genus for every target/final "
              "state. Independent native Boolean intersections reproduced the removed-bore IoUs "
              f"within {max(a['native_intersections']['max_bore_iou_difference'] for a in audits):.2g}.", "",
              "Full paired effects, per-topology strata and continuous errors are in the numerical "
              "summary. Each selected endpoint references its camera and branch in the five full "
              "trajectory files.", "",
              "```sh", "src=experiments/cleanjepa/colab_scale_exp4/active_bore_reconstruct.py",
              "for v in first 0 1 2 3; do", '  python "$src" precompute --view "$v" --forma /path/to/forma',
              "done", 'python "$src" evaluate', "```", "",
              "[Frozen protocol](PROTOCOL.md) · [Numerical results](summary.json) · "
              "[Selected endpoints](selected.json) · [Individual camera and detector study](../exp4_active_bores/REPORT.md)"]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("precompute", "evaluate"))
    p.add_argument("--view", choices=("first","0","1","2","3"), default="first")
    p.add_argument("--first-only", action="store_true")
    p.add_argument("--forma", type=Path)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--calls", type=Path, default=CALLS)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "precompute":
        if not args.forma:
            p.error("precompute requires --forma pointing to the native CLI")
        precompute(args.out, args.view, args.forma.resolve())
    else:
        rows, scores = score(args.out, args.calls, not args.first_only)
        suffix = "_first" if args.first_only else ""
        # Keep a path reference and endpoint. The full trace is shared across identical branches.
        for record in rows:
            record["estimate"] = record.pop("path")[-1]
        save(args.out / f"selected{suffix}.json", rows)
        (args.out / f"summary{suffix}.json").write_text(json.dumps(scores,indent=2)+"\n")
        if not args.first_only:
            write_report(args.out, scores)


if __name__ == "__main__":
    main()
