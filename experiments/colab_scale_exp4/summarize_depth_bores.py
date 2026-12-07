"""Recount the matched depth supervision experiment from individual decisions and CAD paths."""
import json
from pathlib import Path

import numpy as np

from depth_bore_panel import get_panel

ROOT = Path(__file__).resolve().parents[1] / "results"
OUT = ROOT / "depth_bore_followup"
FROZEN = ROOT / "exp4_depth_bores"
TUNED = ROOT / "exp4_depth_tuned"
INVERSE = ROOT / "exp3_depth_bores"
SPLITS = ("test", "confirmation", "reconstruction")
MODELS = {
    "trained_depth": "Frozen CAD, depth", "random_depth": "Frozen random, depth",
    "trained_topology": "Frozen CAD, topology", "random_topology": "Frozen random, topology",
    "tuned_trained": "Tuned CAD, depth", "tuned_random": "Tuned random, depth",
    "tuned_trained_topology": "Tuned CAD, topology", "tuned_random_topology": "Tuned random, topology",
}
CONTRASTS = (
    ("trained_depth", "random_depth"), ("trained_depth", "trained_topology"),
    ("random_depth", "random_topology"), ("tuned_trained", "tuned_random"),
    ("tuned_trained", "tuned_trained_topology"), ("tuned_random", "tuned_random_topology"),
)


def load(p):
    return json.loads(p.read_text())


def uncertainty(group_values):
    values = np.asarray(group_values, dtype=float)
    boot = np.random.default_rng(6403791).choice(values, (8000, len(values))).mean(1)
    return [float(values.mean()), *np.quantile(boot, [.025, .975]).tolist()]


def encode(value):
    return json.dumps(value, indent=2) + "\n"


def summarize():
    report = {}
    selected = load(INVERSE / "selected.json")
    for split in SPLITS:
        parts = get_panel(split)
        actual = np.minimum(np.array([p["state"][3] for p in parts]), .64)
        truth = actual >= .64
        assert (truth[1::2]).all() and not truth[::2].any()
        data = {"parts": len(parts), "median_constant_blind_mae": float(abs(actual[::2]-.35).mean()),
                "arms": {}, "contrasts": {}}
        group_values = {}
        for directory in (FROZEN, TUNED):
            archived = load(directory / f"{split}_calls.json")
            for row, part in zip(archived, parts, strict=True):
                assert row["state"] == part["state"] and row["group"] == part["group"]
            for key in archived[0]["arms"]:
                arm = [p["arms"][key] for p in archived]
                decisions = np.array([p["through"] for p in arm])
                depth = np.array([p["depth"] for p in arm])
                assert np.isfinite(depth).all() and depth.min() >= 0 and depth.max() <= .640001
                valid = decisions == truth
                gv = dict(accuracy=valid.reshape(-1, 2).mean(1), blind_depth_mae=abs(depth[::2]-actual[::2]))
                stats = {"correct": int(valid.sum()), "blind_correct": int(valid[::2].sum()),
                         "through_correct": int(valid[1::2].sum()), "mae": float(abs(depth-actual).mean()),
                         "blind_mae": float(gv["blind_depth_mae"].mean())}
                if "blind_depth" in arm[0]:
                    cond = np.array([p["blind_depth"] for p in arm[::2]])
                    stats["conditional_blind_mae"] = float(abs(cond-actual[::2]).mean())
                    gv["conditional_blind_mae"] = abs(cond-actual[::2])
                if split == "reconstruction":
                    for mode in ("gate", "fixed", "guided"):
                        rows = sorted((p for p in selected if p["arm"] == key + "." + mode),
                                      key=lambda p:(p["group"], p["index"]))
                        assert [p["target"] for p in rows] == [p["state"] for p in parts]
                        np.testing.assert_array_equal([p["correct_topology"] for p in rows], valid)
                        iou = np.array([p["bore_iou"] for p in rows])
                        stats[mode + "_iou"] = float(iou.mean())
                        gv[mode + "_iou"] = iou.reshape(-1, 2).mean(1)
                    stats["predicted_minus_fixed_guide"] = uncertainty(gv["guided_iou"]-gv["fixed_iou"])
                data["arms"][key] = stats
                group_values[key] = gv
        for a,b in CONTRASTS:
            entry = {}
            for metric in group_values[a].keys() & group_values[b].keys():
                entry[metric] = uncertainty(group_values[a][metric]-group_values[b][metric])
            data["contrasts"][a+" minus "+b] = entry
        report[split] = data
    return report


def fmt(values, percent=False):
    n = 100 if percent else 1
    decimals = 1 if percent else 3
    return " ".join([f"{n*values[0]:+.{decimals}f}",
                     f"[{n*values[1]:+.{decimals}f}, {n*values[2]:+.{decimals}f}]"])


def run():
    data = summarize()
    (OUT / "summary.json").write_text(encode(data))
    t, c, r = [data[s] for s in SPLITS]
    sweep = load(OUT / "sweep.json")
    free = load(INVERSE / "summary.json")["arms"]["upper_free"]
    lines = ["# Does bore-depth training transfer to fresh holes?", "",
             f"With depth-supervised frozen heads, the CAD and random encoders classified {c['arms']['trained_depth']['correct']} and {c['arms']['random_depth']['correct']} of 384 confirmation parts correctly. They reached {r['arms']['trained_depth']['guided_iou']:.3f} and {r['arms']['random_depth']['guided_iou']:.3f} bore IoU on the separate reconstruction set. Updating the final transformer block gave {c['arms']['tuned_trained']['correct']} and {c['arms']['tuned_random']['correct']} correct and {r['arms']['tuned_trained']['guided_iou']:.3f} and {r['arms']['tuned_random']['guided_iou']:.3f} bore IoU, respectively.", "",
             "Each encoder received the same first image and the same prescribed second image. The first camera hid the blind floor and the second exposed it for every matched pair. No camera could see through the plate. On the two classification panels, 364 of 384 pairs differed by at least eight RGB levels on four or more second-view pixels. Opening position, radius, textured finish and lighting were matched across each blind/through pair. Blind depth varied continuously from 0.25 to 0.45 CAD units; every through bore removed the full 0.64 thickness.", "",
             "The trained initialization is the 4,096-step CAD encoder. Both it and the seed-99 random encoder receive the same supervised fitting and epoch/threshold selection within each comparison. The two depth heads use numeric labels; the binary control substitutes a fixed 0.35 for all blind labels. The final-block fine-tune updates actual encoder weights. Each held-out prediction uses one part. The stock reference used to center the second crop is shared with CAD search.", "",
             "| Initialization and supervision | Test correct / 384 | Confirmation correct / 384 | Reconstructed type correct / 128 | Bore IoU with predicted depth |",
             "|---|---:|---:|---:|---:|"]
    for a, label in MODELS.items():
        lines.append(f"| {label} | {t['arms'][a]['correct']} | {c['arms'][a]['correct']} | {r['arms'][a]['correct']} | {r['arms'][a]['guided_iou']:.4f} |")
    lines.append(f"| Unconstrained image-based CAD search | — | — | {free['topology_count']} | {free['bore_iou']:.4f} |")
    lines += ["", "## Paired differences", "",
              "Intervals resample whole blind/through geometry pairs 8,000 times within a held-out panel. Positive changes in accuracy and IoU favor the first method in the comparison.", "",
              "| Comparison | Test accuracy change in points [95% interval] | Confirmation accuracy change in points [95% interval] | Reconstruction IoU change [95% interval] |",
              "|---|---:|---:|---:|"]
    for a,b in CONTRASTS:
        key = a + " minus " + b
        lines.append(f"| {MODELS[a]} minus {MODELS[b]} | {fmt(t['contrasts'][key]['accuracy'],True)} | {fmt(c['contrasts'][key]['accuracy'],True)} | {fmt(r['contrasts'][key]['guided_iou'])} |")
    lines += ["", "## Did the predictions track physical depth?", "",
              f"The constant 0.35 estimate had confirmation blind-depth MAE {c['median_constant_blind_mae']:.4f} CAD units. For the fine-tune, the depth sent to search is 0.64 on a through call; the conditional blind estimate is evaluated separately on every true blind part. The frozen head directly regresses effective depth regardless of topology call.", "",
              "| Method | Depth sent to search, blind MAE | Conditional blind MAE | Same-stock endpoint order | Predicted change for a true +0.16 cut |",
              "|---|---:|---:|---:|---:|"]
    for a, label in MODELS.items():
        cr = c["arms"][a]
        diagnostic = sweep.get(a + "_conditional_blind", sweep[a])
        conditional = f"{cr['conditional_blind_mae']:.4f}" if "conditional_blind_mae" in cr else "—"
        lines.append(f"| {label} | {cr['blind_mae']:.4f} | {conditional} | {diagnostic['order_accuracy'][0]:.1%} | {diagnostic['response'][0]:+.4f} |")
    lines += ["", "For the same-stock test, the only change within each of 64 fresh confirmation geometries was the physical blind depth, set to 0.27, 0.35 and 0.43. The comparison uses the conditional blind output of the tuned head and direct regression of the frozen head. Predictions were scored on each part independently. Endpoint order gives half credit to exact ties. These counterfactuals did not enter model fitting or inverse search.", "",
              "![Estimated depth as the cut gets deeper in the same stock](depth_response.png)", "",
              "## How was the 192-render budget used?", "",
              "Each part received two views, one matched calibration image and 189 candidate renders. Search optimizes opening center, radius and depth. The predicted guide adds a candidate at the model's depth and a mixed-position candidate at that depth, replacing two existing slots per round. A fixed-guide control uses a nominal 0.40 for blind calls in those same slots. A through call always uses the stock thickness. Judging uses native CAD topology and the IoU of removed material.", "",
              "| Depth-supervised arm | Topology gate only | Nominal depth guide | Predicted depth guide | Predicted minus nominal IoU [95% interval] |",
              "|---|---:|---:|---:|---:|"]
    for a in ("trained_depth","random_depth","tuned_trained","tuned_random"):
        v = r["arms"][a]
        lines.append(f"| {MODELS[a]} | {v['gate_iou']:.4f} | {v['fixed_iou']:.4f} | {v['guided_iou']:.4f} | {fmt(v['predicted_minus_fixed_guide'])} |")
    lines += ["", "[Visibility and panel design](../exp4_depth_panel/REPORT.md) · [Frozen classifier](../exp4_depth_bores/REPORT.md) · [Fine-tuning protocol](../exp4_depth_tuned/PROTOCOL.md) · [Inverse CAD and native audits](../exp3_depth_bores/REPORT.md) · [Controlled depth sweep](sweep.json) · [Paired summaries](summary.json) · [Study protocol](PROTOCOL.md)"]
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    run()
