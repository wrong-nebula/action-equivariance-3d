"""Eight bounded CAD edits to reconstruct matched blind and through bores from RGB."""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from inverse_feature_fit import HI, LO, START, STEP, metrics, removed, signature
from shape_transfer import BIN
from two_view_panel import panel, render, render_stock

HERE = Path(__file__).resolve().parent.parent
OUT = HERE / "results/exp3_two_view"
CALLS = HERE / "results/exp4_two_view/reconstruction_calls.json"
SCALES = (1, 1, 1, 0.75, 0.50, 0.32, 0.19, 0.10)
UPPER = ("upper",)
BOTH = ("upper", "lower")
ARMS = {
    "upper_free": (UPPER, None, 24),
    "upper_call": (UPPER, "upper", 24),
    "paired_call": (UPPER, "both", 24),
    "paired_search": (BOTH, "both", 24),
    "paired_half": (BOTH, "both", 12),
}


def candidates(current, offsets, scale):
    states = np.clip(current + STEP * offsets * scale, LO, HI)
    states[9:11] = current
    states[9:11, 3] = np.clip(current[3] + np.array([-1, 1]) * STEP[3], LO[3], HI[3])
    return states


def choose(states, loss, through):
    if through is not None:
        depths = states[:, 3]
        valid = (depths >= 0.64) == through
        if not valid.any():
            valid = depths == (depths.max() if through else depths.min())
        loss = np.where(valid, loss, np.inf)
    return states[np.argmin(loss)]


def fit_group(rows, calls, background, arms):
    goals = {v: render(None, rows, v) for v in BOTH}
    goal_signature = {v: signature(goals[v], background[v]) for v in BOTH}
    group = rows[0]["group"]
    rng = np.random.default_rng(93018 + group)
    histories = {(i, arm): [START.tolist()] for i in range(len(rows)) for arm in arms}
    for step, scale in enumerate(SCALES):
        offsets = rng.uniform(-1, 1, (24, 4))
        offsets[0] = 0
        offsets[1:9] = np.r_[np.eye(4), -np.eye(4)]
        proposals = {}
        for (i, arm), path in histories.items():
            ps = candidates(np.asarray(path[-1]), offsets, scale)
            proposals[i, arm] = ps[:arms[arm][2]]

        # Simulate each unique proposal only once per camera in this pair/step.
        losses = {}
        for view in BOTH:
            unique = dict.fromkeys(tuple(p) for (i, arm), ps in proposals.items()
                                   if view in arms[arm][0] for p in ps)
            states = list(unique)
            frames = render(None, [dict(rows[0], state=list(p)) for p in states], view)
            signatures = signature(frames, background[view])
            for i in range(len(rows)):
                residual = np.abs(frames.astype(np.float32) - goals[view][i]).mean((1, 2, 3)) / 255
                moments = np.abs(signatures - goal_signature[view][i]).sum(1)
                value = residual + (0.09 if step < 4 else 0.025) * moments
                losses[i, view] = dict(zip(states, value, strict=True))
        for (i, arm), ps in proposals.items():
            views, readout, _ = arms[arm]
            loss = np.mean([[losses[i, v][tuple(p)] for p in ps] for v in views], axis=0)
            decision = None if readout is None else calls[i][readout]
            chosen = choose(ps, loss, decision)
            path = histories[i, arm]
            assert np.all(np.abs(chosen - path[-1]) <= STEP + 1e-10)
            path.append(chosen.tolist())
    result = []
    for (i, arm), path in histories.items():
        row = rows[i]
        end, target = np.array(path[-1]), np.array(row["state"])
        result.append(dict(group=group, index=i, arm=arm, target=row["state"], path=path,
                           through_call=None if arms[arm][1] is None else calls[i][arms[arm][1]],
                           **metrics(end, target)))
    return result


def audit(rows):
    states = list(dict.fromkeys(tuple(p) for row in rows for p in (row["target"], row["path"][-1])))
    actual = {}
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        req = work / "audit.json"
        # Native audit needs only geometry labels; discard the optional RGB frame output.
        (work / "rgb.bin").symlink_to("/dev/null")
        for i in range(0, len(states), 32):
            batch = states[i:i + 32]
            req.write_text(json.dumps([dict(state=p, camera=None, bare=True, double_bore=False)
                                       for p in batch]))
            subprocess.run([BIN, "vision-panel", req, work], check=True, stdout=subprocess.DEVNULL)
            for p, label in zip(batch, json.loads((work / "labels.json").read_text()), strict=True):
                actual[p] = (label[2], int(label[4]))
    max_error = 0.0
    for p, (volume, genus) in actual.items():
        ring, d = removed(np.array(p))
        error = abs(volume - (2.6 * 2.0 * 0.64 - ring.area * d))
        max_error = max(max_error, error)
        assert error < 1e-6 and genus == int(d == 0.64), (p, volume, error, genus)
    return dict(unique_states=len(states), max_solid_volume_difference=max_error)


def summarize(rows, arms, comparisons):
    measures = ("bore_iou", "correct_topology", "solid_iou", "center_error", "radius_error", "depth_error")
    summary = {}
    paired = {}
    group_means = {}
    for arm in arms:
        part = sorted([r for r in rows if r["arm"] == arm], key=lambda r: (r["group"], r["index"]))
        values = np.array([[r[k] for k in measures] for r in part])
        summary[arm] = dict(zip(measures, values.mean(0), strict=True))
        summary[arm]["topology_count"] = int(values[:, 1].sum())
        summary[arm]["by_topology"] = {t: dict(zip(measures, values[k::2].mean(0), strict=True))
                                       for k, t in enumerate(("blind", "through"))}
        group_means[arm] = values.reshape(len(part) // 2, 2, -1).mean(1)
    ng = next(iter(group_means.values())).shape[0]
    draws = np.random.default_rng(93017).integers(0, ng, (10000, ng))
    for first, second in comparisons:
        diff = group_means[second] - group_means[first]
        ci = np.percentile(diff[draws].mean(1), (2.5, 97.5), axis=0)
        paired[f"{second} minus {first}"] = {
            k: [float(diff[:, j].mean()), *ci[:, j].tolist()] for j, k in enumerate(measures)
        }
    return dict(arms=summary, differences=paired)


def check_intersections(rows, forma_cli):
    # Intersect real 24-facet solids. Make the second cylinder taller to avoid
    # coplanar caps; the first covers exactly the shared effective depth.
    unique = {(tuple(r["target"]), tuple(r["path"][-1])): r["bore_iou"] for r in rows}
    max_error = 0.0
    for (target, estimate), expected in unique.items():
        _, dt = removed(target)
        _, de = removed(estimate)
        code = (
            f"bore = cyl({target[2]},{min(dt,de)},segs=24,at=({target[0]},{target[1]},0)) "
            f"| intersect(cyl({estimate[2]},2,segs=24,at=({estimate[0]},{estimate[1]},0)))"
        )
        result = subprocess.run([forma_cli, "eval", "--json"], input=code, text=True,
                                capture_output=True)
        observation = json.loads(result.stdout)
        if result.returncode and "empty result: no geometry" in observation.get("error", ""):
            intersection = 0.
        else:
            result.check_returncode()
            intersection = observation["parts"]["bore"]["volume"]
        # Areas of regular n-gons have an independent closed form.
        sum_volumes = 12 * np.sin(np.pi / 12) * (target[2]**2 * dt + estimate[2]**2 * de)
        native_iou = intersection / (sum_volumes - intersection)
        max_error = max(max_error, abs(native_iou - expected))
    assert max_error < 1e-6, max_error
    return dict(unique_comparisons=len(unique), max_bore_iou_difference=max_error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--calls", type=Path, default=CALLS)
    parser.add_argument("--free-pair", action="store_true",
                        help="Compare upper and paired search without a topology call")
    parser.add_argument("--verify-intersections", type=Path,
                        help="Audit saved results with the path to the Forma CLI")
    args = parser.parse_args()
    if args.verify_intersections:
        rows = json.loads((args.out / "per_part.json").read_text())
        checks = check_intersections(rows, args.verify_intersections)
        (args.out / "intersection_audit.json").write_text(json.dumps(checks, indent=2) + "\n")
        return
    args.out.mkdir(parents=True, exist_ok=True)
    rows = panel("reconstruction")
    calls = [{} for _ in rows]
    if not args.free_pair:
        calls = json.loads(args.calls.read_text())
        for target, prediction in zip(rows, calls, strict=True):
            assert target["group"] == prediction["group"] and target["state"] == prediction["state"]
            assert all(isinstance(prediction[k], bool) for k in ("upper", "both"))
    arms = ARMS
    comparisons = [("upper_free", "upper_call"), ("upper_call", "paired_call"),
                   ("paired_call", "paired_search"), ("upper_call", "paired_search"),
                   ("upper_call", "paired_half"), ("paired_call", "paired_half")]
    if args.free_pair:
        arms = {"upper_free": (UPPER, None, 24), "both_free": (BOTH, None, 24)}
        comparisons = [("upper_free", "both_free")]
    backgrounds = {}
    results = []
    for i in range(0, len(rows), 2):
        pair = rows[i:i + 2]
        row = pair[0]
        assert all(row[k] == pair[1][k] for k in ("upper", "lower", "finish", "group"))
        key = tuple(tuple(row[k]) for k in ("upper", "lower", "finish"))
        if key not in backgrounds:
            backgrounds[key] = {v: render_stock(None, [row], v)[0].astype(np.float32) for v in BOTH}
        results.extend(fit_group(pair, calls[i:i + 2], backgrounds[key], arms))
        if i % 16 == 14:
            print(f"Completed {(i + 2) // 2}/{len(rows) // 2} pairs", flush=True)
    (args.out / "per_part.json").write_text(json.dumps(results, separators=(",", ":")) + "\n")
    summary = summarize(results, arms, comparisons)
    summary["mesh_audit"] = audit(results)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
