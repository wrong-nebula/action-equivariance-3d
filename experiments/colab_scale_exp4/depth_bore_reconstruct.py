"""Compare predicted continuous depth, hard topology calls and RGB-only inverse CAD."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import depth_bore_panel as panel
from bore_patch_reconstruct import HERE, audit, check_intersections, metrics, save, solve_observations, summarize
from inverse_feature_fit import LO, START, STEP, removed, signature
from two_view_reconstruct import SCALES, candidates, choose

OUT = HERE / "results/exp3_depth_bores"
FROZEN = HERE / "results/exp4_depth_bores/reconstruction_calls.json"
TUNED = HERE / "results/exp4_depth_tuned/reconstruction_calls.json"
BASE = {"upper_free": (None, None), "blind": (False, None), "through": (True, None),
        "fixed_blind": (False, .40), "fixed_through": (True, .64)}


def depth_candidates(current, offsets, scale, count, decision, physical_depth):
    states = candidates(current, offsets, scale)[:count]
    if physical_depth is None:
        return states
    raw_goal = .68 if decision else np.clip(physical_depth, LO[3], np.nextafter(.64, 0.))
    reachable = current[3] + np.clip(raw_goal - current[3], -STEP[3], STEP[3])
    states[-2, :3] = current[:3]
    states[-2:, 3] = reachable
    return states


def solve(goals, stock, group, propose, constraints):
    """Use only observed RGB, proposed CAD states and per-individual model predictions."""
    rng = np.random.default_rng(93018 + group)
    paths = {key: [START.tolist()] for key in constraints}
    picked = {key: [] for key in constraints}
    target_features = signature(goals, stock)
    billed = dict.fromkeys(paths, 0)
    simulated = 0
    for step, scale in enumerate(SCALES):
        offsets = rng.uniform(-1, 1, size=(24, 4))
        offsets[0] = 0
        offsets[1:9] = np.r_[np.eye(4), -np.eye(4)]
        count = 21 if step == 7 else 24
        options = {key: depth_candidates(np.array(paths[key][-1]), offsets, scale, count, *params)
                   for key, params in constraints.items()}
        unique = list(dict.fromkeys(tuple(p) for states in options.values() for p in states))
        frames = propose(unique)
        simulated += len(frames)
        index = {p: k for k, p in enumerate(unique)}
        features = signature(frames, stock)
        for j, goal in enumerate(goals):
            residual = np.abs(frames.astype(np.float32) - goal).mean((1, 2, 3)) / 255
            losses = residual + (.09 if step < 4 else .025) * np.abs(features - target_features[j]).sum(1)
            for key, (decision, depth) in constraints.items():
                if key[0] != j:
                    continue
                states = options[key]
                values = losses[[index[tuple(p)] for p in states]]
                end = choose(states, values, decision)
                chosen_index = np.flatnonzero(np.all(states == end, axis=1))[0]
                picked[key].append(bool(depth is not None and chosen_index >= count - 2))
                assert np.all(np.abs(end - paths[key][-1]) <= STEP + 1e-10)
                billed[key] += len(values)
                paths[key].append(end.tolist())
    assert all(n == 189 for n in billed.values())
    return paths, picked, simulated


def run(out, native, by_part=None, arm_digests=None):
    parts = panel.get_panel("reconstruction")
    baseline = by_part is None
    keys = list(BASE) if baseline else list(arm_digests)
    results = {k: [] for k in keys}
    actual = 0
    replays = 0
    for i in range(0, len(parts), 2):
        a, b = parts[i:i+2]
        setup = {k: a[k] for k in ("first", "second", "finish", "appearance")}
        assert a["group"] == b["group"] and all(a[k] == b[k] for k in setup)
        goal = panel.render(None, [a,b], "second")
        stock = panel.render_stock(None, [dict(setup,state=START.tolist())], "second")[0].astype(np.float32)
        assert goal.shape == (2,128,128,3) and stock.shape == (128,128,3)

        def propose(states):
            return panel.render(None, [dict(setup,state=list(p)) for p in states], "second")

        if baseline:
            conditions = {(j,k): BASE[k] for j in range(2) for k in keys}
        else:
            conditions = {(j,k): (by_part[i+j][k]["through"], by_part[i+j][k]["depth"])
                          for j in range(2) for k in keys}
        paths, used, renders = solve(goal, stock, a["group"], propose, conditions)
        actual += renders
        if i == 0 and baseline:
            reference,_ = solve_observations(goal,stock,a["group"],propose,final_candidates=21)
            for key,path in reference.items():
                assert path == paths[key]
                replays += 1
        for (j,k), path in paths.items():
            target = parts[i+j]["state"]
            results[k].append(dict(group=a["group"], index=j, target=target, path=path, arm=k,
                                   through_call=conditions[j,k][0], guiding_depth=conditions[j,k][1],
                                   guided_candidate_taken=used[j,k], estimated_genus=int(path[-1][3] >= .64),
                                   target_genus=int(target[3] >= .64),
                                   **metrics(np.asarray(path[-1]), np.asarray(target))))
        if (i+2) % 32 == 0:
            print(f"{','.join(keys)}: {i+2}/{len(parts)}", flush=True)
    for k, rows in results.items():
        save(out / f"paths_{k}.json", rows)
    rows = [r for batch in results.values() for r in batch]
    checks = dict(meshes=audit(rows), intersections=check_intersections(rows,native),
                  shared_renders=actual, original_replays=replays, budget=[2,1,189],
                  arms=keys)
    for k in keys:
        save(out / f"checks_{k}.json",dict(checks,prediction_digest=None if baseline else arm_digests[k]))


def load_calls(files):
    parts = panel.get_panel("reconstruction")
    predictions = [{} for _ in parts]
    for file in files:
        rows = json.loads(file.read_text())
        for i, (r,p) in enumerate(zip(rows, parts, strict=True)):
            assert r["state"] == p["state"] and r["group"] == p["group"]
            for name, pred in r["arms"].items():
                assert isinstance(pred["through"], bool) and np.isfinite(pred["depth"])
                assert 0 <= pred["depth"] <= .64 + 1e-8
                if name in predictions[i] and predictions[i][name] != pred:
                    raise ValueError(f"Conflicting prediction for {name} on part {i}")
                predictions[i][name] = pred
    if not predictions[0] or any(set(r)!=set(predictions[0]) for r in predictions):
        raise ValueError("All individual records must contain every selected head")
    return predictions


def verify_guided(out, predictions, native):
    parts = panel.get_panel("reconstruction")
    packed = []
    missing = []
    hashes = digests(predictions)
    for name, fingerprint in hashes.items():
        saved = out / f"checks_{name}.json"
        if saved.exists() and json.loads(saved.read_text())["prediction_digest"] == fingerprint:
            continue
        rows = json.loads((out / f"paths_{name}.json").read_text())
        for i, (r, pred, part) in enumerate(zip(rows, predictions, parts, strict=True)):
            assert r["target"] == part["state"] and r["group"] == part["group"] and r["index"] == i%2
            assert r["through_call"] == pred[name]["through"] and r["guiding_depth"] == pred[name]["depth"]
            path = np.asarray(r["path"])
            assert path.shape == (9,4) and np.array_equal(path[0], START)
            assert np.all(np.abs(np.diff(path,axis=0)) <= STEP+1e-10)
            observables = metrics(path[-1], np.asarray(part["state"]))
            assert observables == {k: r[k] for k in observables}
        packed.extend(rows)
        missing.append(name)
    if missing:
        check = dict(meshes=audit(packed),intersections=check_intersections(packed,native),
                     budget=[2,1,189],arms=missing,verified_from_saved_trajectories=True)
        for name in missing:
            save(out/f"checks_{name}.json",dict(check,prediction_digest=hashes[name]))


def digests(predictions):
    return {k:hashlib.sha256(json.dumps([p[k] for p in predictions], sort_keys=True).encode()).hexdigest()
            for k in predictions[0]}


def evaluate(out, predictions):
    parts = panel.get_panel("reconstruction")
    heads = list(predictions[0])
    named = list(BASE) + heads
    by_arm = {k: json.loads((out / f"paths_{k}.json").read_text()) for k in named}
    for name, expected in digests(predictions).items():
        if json.loads((out / f"checks_{name}.json").read_text())["prediction_digest"] != expected:
            raise ValueError(f"Update the guided trajectories for {name} before evaluation")
    rows = []
    raw = {}
    calls_used = {}
    for h in heads:
        pred_depth = np.asarray([p[h]["depth"] for p in predictions])
        reference = np.asarray([removed(p["state"])[1] for p in parts])
        errors = np.abs(pred_depth - reference)
        raw[h] = {"effective_depth_mae": float(errors.mean()),
                  "blind_mae": float(errors[::2].mean()), "through_mae": float(errors[1::2].mean())}
        taken = np.array([r["guided_candidate_taken"] for r in by_arm[h]])
        calls_used[h] = {"parts_with_guided_choice": int(taken.any(1).sum()),
                         "guided_choices": int(taken.sum()), "total_choices": int(taken.size)}
    for i, part in enumerate(parts):
        rows.append(dict(by_arm["upper_free"][i], arm="upper_free"))
        for head in heads:
            through = predictions[i][head]["through"]
            topology = "through" if through else "blind"
            neutral = "fixed_" + topology
            if through:
                # Commands beyond the stock can tie in RGB while producing the same physical bore.
                for a, b in zip(by_arm[head][i]["path"], by_arm[neutral][i]["path"], strict=True):
                    assert a[:3] == b[:3] and removed(a)[1] == removed(b)[1]
            for mode, src in (("gate", topology), ("fixed", neutral), ("guided", head)):
                v = by_arm[src][i]
                assert v["target"] == part["state"] and v["group"] == part["group"]
                assert v["through_call"] == through
                rows.append(dict(v, arm=f"{head}.{mode}", source=src))
    arms = list(dict.fromkeys(r["arm"] for r in rows))
    comparisons = []
    for h in heads:
        comparisons += [(f"{h}.gate", f"{h}.guided"), (f"{h}.fixed", f"{h}.guided"),
                        ("upper_free", f"{h}.guided"), ("upper_free", f"{h}.gate")]
    for before, after in (("random_depth","trained_depth"), ("random_topology","trained_topology"),
                          ("trained_topology","trained_depth"), ("random_topology","random_depth"),
                          ("tuned_random","tuned_trained"), ("trained_depth","tuned_trained"),
                          ("random_depth","tuned_random"), ("tuned_random_topology","tuned_trained_topology"),
                          ("tuned_trained_topology","tuned_trained"), ("tuned_random_topology","tuned_random")):
        if before in heads and after in heads:
            comparisons += [(f"{before}.{mode}", f"{after}.{mode}") for mode in ("gate","fixed","guided")]
    scores = summarize(rows, arms, comparisons)
    count = len(parts)//2
    draws = np.random.default_rng(93017).integers(0, count, (10000,count))
    blind = {arm: np.array([[r["bore_iou"], r["depth_error"]] for r in rows
                            if r["arm"] == arm and r["target_genus"] == 0]) for arm in arms}
    for first,second in comparisons:
        delta = blind[second] - blind[first]
        ci = np.percentile(delta[draws].mean(1), (2.5,97.5), axis=0)
        scores["differences"][f"{second} minus {first}"]["blind_only"] = {
            k: [float(delta[:,j].mean()), *ci[:,j].tolist()]
            for j,k in enumerate(("bore_iou", "depth_error"))}
    true_depth = np.asarray([removed(p["state"])[1] for p in parts])
    raw_deltas = {}
    for first, second in comparisons:
        if not first.endswith(".guided") or not second.endswith(".guided"):
            continue
        a, b = first.split(".")[0], second.split(".")[0]
        before = np.abs(np.asarray([p[a]["depth"] for p in predictions]) - true_depth)
        after = np.abs(np.asarray([p[b]["depth"] for p in predictions]) - true_depth)
        delta = (after - before).reshape(-1, 2)
        raw_deltas[b + " minus " + a] = {}
        for label, v in (("all", delta.mean(1)), ("blind", delta[:,0])):
            lo, hi = np.percentile(v[draws].mean(1), [2.5,97.5])
            raw_deltas[b+" minus "+a][label] = [float(v.mean()), float(lo), float(hi)]
    scores["raw_depth_differences"] = raw_deltas
    scores["raw_depth"] = raw
    scores["guided_proposal_use"] = calls_used
    scores["n_parts"] = len(parts)
    exact_gate = [r for branch in ("blind","through") for r in by_arm[branch] if r["correct_topology"]]
    assert len(exact_gate) == len(parts)
    scores["posthoc_true_topology_gate_mean_iou"] = float(np.mean([r["bore_iou"] for r in exact_gate]))
    for arm,v in scores["arms"].items():
        sub = [r for r in rows if r["arm"] == arm]
        for code,label in enumerate(("blind","through")):
            v[label+"_correct"] = sum(r["estimated_genus"] == r["target_genus"] == code for r in sub)
    for r in rows:
        r["estimate"] = r.pop("path")[-1]
    save(out/"selected.json",rows)
    (out/"summary.json").write_text(json.dumps(scores,indent=2)+"\n")
    primary = {}
    for first, second in (("random_depth","trained_depth"), ("tuned_random","tuned_trained")):
        if first in heads and second in heads:
            pair = f"{second} minus {first}"
            primary[pair] = {
                "raw_predicted_depth_mae_difference": raw_deltas[pair],
                "guided_reconstruction": scores["differences"][f"{second}.guided minus {first}.guided"],
                "gate_only_reconstruction": scores["differences"][f"{second}.gate minus {first}.gate"],
            }
    (out / "depth_comparisons.json").write_text(json.dumps(primary, indent=2)+"\n")
    write_report(out,scores)


def write_report(out, s):
    heads = list(s["raw_depth"])
    labels = {"trained_depth":"Trained encoder, physical-depth head",
              "random_depth":"Random encoder, physical-depth head",
              "trained_topology":"Trained encoder, topology head",
              "random_topology":"Random encoder, topology head",
              "tuned_trained":"Depth-tuned trained encoder",
              "tuned_random":"Depth-tuned random encoder",
              "tuned_trained_topology":"Topology-tuned trained encoder",
              "tuned_random_topology":"Topology-tuned random encoder"}
    n = s["n_parts"]
    free = s["arms"]["upper_free"]
    lines = ["# Can predicted physical depth improve inverse CAD?", "",
             f"All {n} parts used the same prescribed second camera for their matched pair. "
             "Every estimator received two target views and a single matched second-view stock "
             "reference shared with the classifier, and rendered 189 candidate edits at that "
             "camera. Unconstrained inverse rendering achieved "
             f"**{free['bore_iou']:.3f} bore IoU** and {free['topology_count']}/{n} correct topologies.", "",
             "| Prediction source | Raw depth MAE / blind MAE | Correct topology, blind + through | "
             "Bore IoU, gate / fixed guide / predicted guide | Predicted-guide fit depth MAE / blind MAE | "
             "Parts choosing an injected candidate |", "|---|---:|---:|---:|---:|---:|"]
    specific = [s["differences"][f"{h}.guided minus {h}.fixed"]["bore_iou"] for h in heads]
    if all(d[1] <= 0 <= d[2] for d in specific):
        first_table = lines.index(next(line for line in lines if line.startswith("| Prediction source")))
        best = max(heads, key=lambda h: s["arms"][h+".guided"]["bore_iou"])
        result = (f"The paired 95% interval for the individualized guide versus the fixed-depth "
                  f"guide included zero for all {len(heads)} heads. The highest guided mean was "
                  f"{s['arms'][best+'.guided']['bore_iou']:.3f} for {labels.get(best,best).lower()}.")
        lines[first_table:first_table] = [result, ""]
    for name in heads:
        gate,fixed,guided = (s["arms"][name+"."+m] for m in ("gate","fixed","guided"))
        raw = s["raw_depth"][name]
        used = s["guided_proposal_use"][name]
        assert gate["topology_count"] == fixed["topology_count"] == guided["topology_count"]
        lines.append(f"| {labels.get(name,name)} | {raw['effective_depth_mae']:.3f} / {raw['blind_mae']:.3f} | "
                     f"{gate['blind_correct']} + {gate['through_correct']} = {gate['topology_count']}/{n} | "
                     f"{gate['bore_iou']:.3f} / {fixed['bore_iou']:.3f} / {guided['bore_iou']:.3f} | "
                     f"{guided['depth_error']:.3f} / {guided['by_topology']['blind']['depth_error']:.3f} | "
                     f"{used['parts_with_guided_choice']}/{n} |")
    lines += ["", "The gate runs the original search under the model's blind/through decision. "
              "The fixed guide spends two existing slots per round on a generic depth target "
              "(0.40 for a blind call and stock thickness 0.64 for through). The predicted guide "
              "uses the model's own continuous depth for blind calls with the identical slot "
              "substitution. Through calls share the same physical trajectories. Raw commands beyond the plate can differ when they produce the same cut. "
              "The hard decision stays fixed between the three conditions. Raw depth error uses "
              "the numerical value sent by the upstream head, including on through calls. "
              "Retrospectively choosing the correctly gated ordinary path for every target gives "
              f"{s['posthoc_true_topology_gate_mean_iou']:.3f} bore IoU.", "",
              "| Paired comparison | Change in bore IoU [95% interval] | "
              "Change in fitted effective-depth MAE [95% interval] | "
              "Change in blind-only fitted depth MAE [95% interval] |", "|---|---:|---:|---:|"]
    def add(label, first, second):
        d = s["differences"][second+" minus "+first]
        values = (d["bore_iou"], d["depth_error"], d["blind_only"]["depth_error"])
        parts = [f"{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]" for v in values]
        lines.append("| " + label + " | " + " | ".join(parts) + " |")
    for name in heads:
        for mode in ("gate","fixed"):
            add(labels.get(name,name) + ", predicted guide minus " +
                ("gate only" if mode == "gate" else "fixed guide"), name+"."+mode, name+".guided")
    for b,a in (("random_depth","trained_depth"), ("random_topology","trained_topology"),
                ("trained_topology","trained_depth"), ("tuned_random","tuned_trained"),
                ("trained_depth","tuned_trained"), ("tuned_trained_topology","tuned_trained"),
                ("tuned_random_topology","tuned_random"), ("tuned_random_topology","tuned_trained_topology")):
        if b in heads and a in heads:
            add(labels[a] + " minus " + labels[b] + ", both with guide", b+".guided", a+".guided")
    lines += ["", "Intervals use 10,000 matched-pair bootstrap draws over 64 geometry groups. "
              "The blind-only analysis uses the single blind member of each group. Lower depth "
              "error is better. Depth is the length removed inside the 0.64-thick stock. Depths "
              "beyond the exit have the same effective value. Bore IoU measures overlap of the "
              "removed 3D volume. Solid IoU and continuous center/radius errors are in the "
              "numerical results.", "",
              "## Reconstruction and verification", "",
              "Each pair shares its bore center, radius, cameras, finish, texture and light. All "
              "image heads see the same observations. The inverse renderer knows the stock/camera "
              "and appearance calibration. No individual target depth enters an edit proposal or "
              "decision. Starting from the same state, all algorithms execute eight reachable "
              "CAD edits. The first seven rounds receive 24 slots each and the eighth receives 21.", "",
              "In the guided search, the penultimate slot retains the incumbent center and radius. "
              "The last slot retains its sampled center and radius. Both move in depth toward "
              "the predicted target by at most 0.22 model units. A raw through target of 0.68 clears "
              "the stock. The unchanged RGB/moment score chooses the edit. Counts of selected "
              "guided proposals use the first matching candidate in a tie, so duplicates of an "
              "original proposal do not count.", ""]
    verified = [json.loads((out/f"checks_{k}.json").read_text()) for k in [*BASE,*heads]]
    lines += [f"Six gated/free trajectories on the first pair exactly reproduced the frozen solver. "
              f"Native invariants verified all target/final meshes' watertightness, genus and "
              f"volume. Maximum absolute volume discrepancy was "
              f"{max(v['meshes']['max_solid_volume_difference'] for v in verified):.2g}. "
              f"Independent native Boolean overlaps agreed with calculated bore IoU within "
              f"{max(v['intersections']['max_bore_iou_difference'] for v in verified):.2g}.", "",
              "```sh","src=experiments/cleanjepa/colab_scale_exp4/depth_bore_reconstruct.py",
              "results=experiments/cleanjepa/results",'f="$results/exp4_depth_bores/reconstruction_calls.json"',
              't="$results/exp4_depth_tuned/reconstruction_calls.json"',
              'python "$src" precompute --forma /path/to/forma',
              'python "$src" guided --forma /path/to/forma --calls "$f" "$t"',
              'python "$src" evaluate --calls "$f" "$t"',"```","",
              "[Protocol](PROTOCOL.md) · [Matched depth comparisons](depth_comparisons.json) · [All paired differences](summary.json) · "
              "[Selected endpoints](selected.json) · [Frozen-head classifier study](../exp4_depth_bores/REPORT.md)"]
    (out/"REPORT.md").write_text("\n".join(lines)+"\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("precompute","guided","verify-guided","evaluate"))
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--forma",type=Path)
    p.add_argument("--calls",type=Path,nargs="+",default=[FROZEN])
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.stage in ("precompute","guided","verify-guided") and args.forma is None:
        p.error("geometry solves require --forma")
    if args.stage=="precompute":
        run(args.out,args.forma.resolve())
    elif args.stage=="verify-guided":
        verify_guided(args.out,load_calls(args.calls),args.forma.resolve())
    elif args.stage=="guided":
        predictions=load_calls(args.calls)
        pending={}
        for name, hash_ in digests(predictions).items():
            path=args.out/f"checks_{name}.json"
            if not (path.is_file() and (args.out/f"paths_{name}.json").is_file()
                    and json.loads(path.read_text())["prediction_digest"]==hash_):
                pending[name]=hash_
        if pending:
            run(args.out,args.forma.resolve(),predictions,pending)
    else:
        evaluate(args.out,load_calls(args.calls))


if __name__=="__main__":
    main()
