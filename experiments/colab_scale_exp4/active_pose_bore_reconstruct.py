"""Pose-calibrated inverse CAD using only the policy's acquired camera for proposal scoring."""
import argparse
import json
from pathlib import Path

import numpy as np
import active_pose_bore_panel as panel
from active_bore_reconstruct import CONSTANTS, HEADS, POLICIES
from bore_patch_reconstruct import (
    BRANCHES, HERE, audit, check_intersections, metrics, save, solve_observations, summarize,
)

OUT = HERE / "results/exp3_active_pose_bores"
CALLS = HERE / "results/exp4_active_pose_bores/reconstruction_calls.json"


def precompute(out, angle, native):
    parts = panel.get_panel("reconstruction")
    results = []
    actual_renders = 0
    replay_count = 0
    for i in range(0, len(parts), 2):
        pair = parts[i:i + 2]
        group = pair[0]["group"]
        # Keep nuisance metadata opaque to the optimizer. It goes only to the renderer.
        setup = {k: v for k, v in pair[0].items() if k != "state"}
        assert json.dumps(setup, sort_keys=True) == json.dumps(
            {k: v for k, v in pair[1].items() if k != "state"}, sort_keys=True)
        frame = panel.render(None, pair, angle)
        neutral = dict(setup, state=[0, 0, .24, .30])
        stock = panel.render_stock(None, [neutral], angle)[0].astype(np.float32)
        assert frame.shape == (2, 128, 128, 3) and stock.shape == (128, 128, 3)

        def propose(states):
            return panel.render(None, [dict(setup, state=list(p)) for p in states], angle)

        if i == 0:
            assert np.array_equal(propose([r["state"] for r in pair]), frame)
            c = propose([[0.65, 0.40, .40, .75], [-0.65, -0.40, .20, .20]])
            assert not np.array_equal(c[0], c[1])
        paths, simulated = solve_observations(frame, stock, group, propose, final_candidates=21)
        actual_renders += simulated
        if i == 0:
            for j in range(2):
                single, _ = solve_observations(frame[j:j+1], stock, group, propose, final_candidates=21)
                for branch in BRANCHES:
                    assert single[0, branch] == paths[j, branch]
                    replay_count += 1
        for (j, branch), history in paths.items():
            target = pair[j]["state"]
            results.append(dict(group=group, index=j, arm=branch, target=target, path=history,
                                action=angle, through_call=BRANCHES[branch],
                                target_genus=int(target[3] >= .64), estimated_genus=int(history[-1][3] >= .64),
                                **metrics(np.asarray(history[-1]), np.asarray(target))))
        if (i + 2) % 16 == 0:
            print(f"Pose action {angle}: {i+2}/{len(parts)}", flush=True)
    save(out / f"branches_{angle}.json", results)
    save(out / f"checks_{angle}.json", dict(
        native_meshes=audit(results), native_intersections=check_intersections(results, native),
        matched_individual_replays=replay_count, actual_shared_proposal_renders=actual_renders,
        target_images=2, calibration_images=1, candidate_images=189, total_images=192,
    ))


def score(out, calls):
    parts = panel.get_panel("reconstruction")
    predictions = json.loads(calls.read_text())
    paths = {}
    for a in range(4):
        for r in json.loads((out / f"branches_{a}.json").read_text()):
            paths[a, r["group"], r["index"], r["arm"]] = r
    selected = []
    for i, (part, pred) in enumerate(zip(parts, predictions, strict=True)):
        assert part["state"] == pred["state"] and part["group"] == pred["group"]
        for policy in POLICIES:
            a = pred["choices"][policy]
            assert type(a) is int and a in range(4)
            for arm in (*HEADS, *CONSTANTS):
                if arm in HEADS:
                    decision = pred["calls"][policy][arm]
                    assert isinstance(decision, bool)
                    branch = "through" if decision else "blind"
                else:
                    branch = arm
                row = paths[a, part["group"], i % 2, branch]
                assert row["target"] == part["state"]
                selected.append(dict(row, arm=f"{policy}.{arm}", branch=branch, acquisition=policy))
    pairs = [("random.random", "trained.trained")]
    for arm in (*HEADS, *CONSTANTS):
        for policy in ("random", "fixed", "uniform"):
            pairs.append((f"{policy}.{arm}", f"trained.{arm}"))
    for policy in POLICIES:
        pairs.append((f"{policy}.random", f"{policy}.trained"))
        for control in CONSTANTS:
            pairs.append((f"{policy}.{control}", f"{policy}.trained"))
    scores = summarize(selected, list(dict.fromkeys(r["arm"] for r in selected)), list(dict.fromkeys(pairs)))
    for arm, v in scores["arms"].items():
        obs = [r for r in selected if r["arm"] == arm]
        for code, label in enumerate(("blind", "through")):
            v[label + "_count"] = sum(r["estimated_genus"] == r["target_genus"] == code for r in obs)
    cube = np.array([[[paths[a, g, j, "upper_free"]["bore_iou"] for a in range(4)] for j in range(2)]
                     for g in sorted({r["group"] for r in parts})])
    scores["choice_agreement_trained_random"] = sum(r["choices"]["trained"] == r["choices"]["random"]
                                                   for r in predictions)
    scores["fixed_action_means"] = cube.mean((0, 1)).tolist()
    blind_parts = sorted(parts[::2], key=lambda r: r["group"])
    areas = panel.floor_areas(blind_parts)
    assert areas.shape == (len(blind_parts), 4)
    per_group_area = {r["group"]: a for r, a in zip(blind_parts, areas, strict=True)}
    scores["visible_blind_floor_trials"] = {
        policy: sum(float(per_group_area[r["group"]][r["choices"][policy]]) > 1e-10 for r in predictions)
        for policy in POLICIES
    }
    area_oracle = areas.argmax(axis=1)
    pair_free_iou = cube.mean(axis=1)
    scores["floor_area_oracle_free_iou"] = float(pair_free_iou[np.arange(len(blind_parts)), area_oracle].mean())
    scores["shared_pair_oracle_free_iou"] = float(cube.mean(1).max(1).mean())
    scores["individual_oracle_free_iou"] = float(cube.max(2).mean())
    scores["actions"] = {p: np.bincount([r["choices"][p] for r in predictions], minlength=4).tolist()
                         for p in POLICIES}
    scores["parts"] = len(parts)
    for r in selected:
        r["estimate"] = r.pop("path")[-1]
    save(out / "selected.json", selected)
    (out / "summary.json").write_text(json.dumps(scores, indent=2) + "\n")
    return scores


def report(out, scores):
    n = scores["parts"]
    arms = scores["arms"]
    trained, random = (arms[a] for a in ("trained.trained", "random.random"))
    lines = ["# Reconstructing tilted plates at the acquired view", "",
             f"Across {n} fresh plates, the matched trained camera selector and topology head "
             f"scored **{trained['bore_iou']:.3f} bore IoU** and **{trained['topology_count']}/{n} "
             f"correct topologies**. The matched random-weight selector and head scored "
             f"**{random['bore_iou']:.3f}** and **{random['topology_count']}/{n}** at the same "
             f"192-image budget. The trained pipeline recovered {trained['blind_count']}/{n//2} blind "
             f"and {trained['through_count']}/{n//2} through bores. The random-weight pipeline "
             f"recovered {random['blind_count']}/{n//2} and {random['through_count']}/{n//2}, respectively.", "",
             "| Camera policy | Trained head IoU / correct | Random head IoU / correct | "
             "Free IoU / correct | Always blind IoU | Always through IoU |",
             "|---|---:|---:|---:|---:|---:|"]
    for p in POLICIES:
        cells = []
        for arm in (*HEADS, *CONSTANTS):
            v = arms[f"{p}.{arm}"]
            cells.append(f"{v['bore_iou']:.3f}" +
                         (f" / {v['topology_count']}/{n}" if arm in (*HEADS, "upper_free") else ""))
        lines.append("| " + p.capitalize() + " | " + " | ".join(cells) + " |")
    visibility = scores["visible_blind_floor_trials"]
    lines += ["", f"The chosen view would expose some of the blind floor on "
              f"{visibility['trained']}/{n} trained, {visibility['random']}/{n} random, "
              f"{visibility['fixed']}/{n} fixed and {visibility['uniform']}/{n} uniform trials. "
              f"The trained and random selectors chose the same azimuth in "
              f"{scores['choice_agreement_trained_random']}/{n} trials. This post hoc visibility "
              "check uses the blind member's matching geometry for both individual trials.", "",
              "The constants are each correct on half of the balanced panel. Free topology "
              "ranks candidates by their match to the acquired image. "
              "The paired comparisons below use 10,000 bootstrap samples of complete geometry pairs.", "",
              "| Comparison | Change in bore IoU [95% interval] | Correct topology change, "
              "percentage points [95% interval] |", "|---|---:|---:|"]
    comparison_names = [
        ("trained.trained", "random.random", "Matched trained minus matched random"),
        ("trained.trained", "fixed.trained", "Trained minus fixed selector, trained head"),
        ("trained.trained", "uniform.trained", "Trained minus uniform selector, trained head"),
        ("trained.trained", "random.trained", "Trained minus random selector, trained head"),
        ("trained.trained", "trained.random", "Trained minus random head, trained selector"),
        ("trained.trained", "trained.upper_free", "Trained minus free topology, same trained selector"),
        ("trained.upper_free", "fixed.upper_free", "Trained minus fixed selector, free topology"),
        ("trained.upper_free", "uniform.upper_free", "Trained minus uniform selector, free topology"),
    ]
    for a, b, label in comparison_names:
        d = scores["differences"][f"{a} minus {b}"]
        v = d["bore_iou"]
        t = np.asarray(d["correct_topology"]) * 100
        lines.append(f"| {label} | {v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}] | "
                     f"{t[0]:+.1f} [{t[1]:+.1f}, {t[2]:+.1f}] |")
    audits = [json.loads((out / f"checks_{a}.json").read_text()) for a in range(4)]
    lines += ["", "The four unconditionally fixed azimuth choices gave unconstrained bore IoUs "
              "of " + ", ".join(f"{x:.3f}" for x in scores["fixed_action_means"]) +
              f". Using the true blind CAD to choose the largest visible floor area per pair "
              f"gave {scores['floor_area_oracle_free_iou']:.3f} unconstrained IoU. "
              "Choosing retrospectively using ground-truth geometric overlap for each pair "
              f"achieved {scores['shared_pair_oracle_free_iou']:.3f}. Allowing a separate oracle "
              f"angle per individual achieved {scores['individual_oracle_free_iou']:.3f}. "
              "These hindsight diagnostics use all four angles.", "",
              "## Inputs, budget and checks", "",
              "A policy sees the first RGB image and chooses one of four world-camera follow-ups. "
              "The evaluation charges two target observations, one registered stock render at "
              "the chosen angle and 189 candidate renders at exactly that angle. The first seven "
              "rounds score 24 proposals each and the final round scores 21. Precomputation of "
              "the offline alternatives gives identical proposals and bounded actions to every "
              "arm. The selector receives only the first RGB image and the world-camera menu. "
              "The classifier shares the already charged stock image with the inverse scorer and "
              "uses it to center its acquired-view crop. Numeric pose, material and lighting "
              "calibrations are withheld from the learned components. The simulation for edit "
              "scoring receives the calibrated world light, pose, camera, texture, finish and stock. "
              "Target states are used to produce observations and for final grading.", "",
              "Bore IoU measures overlap of the removed 3D volume. The calibrated placement is "
              "the same rigid transform for target and reconstruction, so its application "
              "preserves this overlap and the stock volume. The renderer reproduced the native "
              "panel observations of the first pair at every action, and grossly different "
              "proposals gave different images. All 24 individually replayed edit histories "
              "agreed with batched search. Native watertightness, genus, solid volume and CSG "
              "checks covered all targets and final edits. Maximum absolute volume discrepancy "
              f"was {max(a['native_meshes']['max_solid_volume_difference'] for a in audits):.2g}. "
               "The maximum absolute bore-IoU discrepancy was "
              f"{max(a['native_intersections']['max_bore_iou_difference'] for a in audits):.2g}.", "",
              "```sh", "src=experiments/cleanjepa/colab_scale_exp4/active_pose_bore_reconstruct.py",
              "for v in 0 1 2 3; do", '  python "$src" precompute --view "$v" --forma /path/to/forma',
              "done", 'python "$src" evaluate', "```", "",
              "[Protocol](PROTOCOL.md) · [Numerical results](summary.json) · "
              "[Selected endpoints](selected.json) · [Camera selection study](../exp4_active_pose_bores/REPORT.md)"]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("precompute","evaluate"))
    p.add_argument("--view", type=int, choices=range(4), default=0)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--calls", type=Path, default=CALLS)
    p.add_argument("--forma", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    if a.stage == "precompute":
        if a.forma is None:
            p.error("precompute requires --forma")
        precompute(a.out, a.view, a.forma.resolve())
    else:
        report(a.out, score(a.out, a.calls))


if __name__ == "__main__":
    main()
