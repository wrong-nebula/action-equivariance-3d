"""Independently connect first-view choices, per-part classification and native CAD fits."""
import json
from pathlib import Path

import numpy as np
import active_bore_panel as level

ROOT = Path(__file__).resolve().parents[1] / "results"
OUT = ROOT / "active_bore_followup"
SPLITS = ("test", "confirmation", "reconstruction")
HEADS = ("trained", "random")


def read(path):
    return json.loads(path.read_text())


def interval(delta):
    groups = np.asarray(delta).reshape(-1, 2).mean(1)
    draw = np.random.default_rng(9401301).choice(groups, (8000, len(groups))).mean(1)
    return [float(groups.mean()), *np.quantile(draw, [0.025, 0.975]).tolist()]


def summarize(tilted):
    if tilted:
        import active_pose_bore_panel as panel
    else:
        panel = level
    kind = "active_pose" if tilted else "active"
    recdir = ROOT / f"exp3_{kind}_bores"
    classdir = ROOT / f"exp4_{kind}_bores"
    branches = {}
    for k in range(4):
        for q in read(recdir / f"branches_{k}.json"):
            branches[k, q["group"], q["index"], q["arm"]] = q
    summary = {}
    for split in SPLITS:
        parts = panel.get_panel(split)
        records = read(classdir / f"{split}_calls.json")
        locked = read(classdir / f"{split}_committed_choices.json")
        policies = list(locked)
        y = np.array([p["state"][3] >= 0.64 for p in parts])
        assert len(records) == len(parts) and y[1::2].all() and not y[::2].any()
        for i, (r, p) in enumerate(zip(records, parts, strict=True)):
            assert r["group"] == p["group"] and r["state"] == p["state"]
            assert all(r["choices"][k] == locked[k][i] for k in policies)
        if tilted:
            raw = np.array([[panel.floor_area(p, k) for k in range(4)] for p in parts[::2]])
        else:
            with np.load(ROOT / "exp4_active_panel" / f"{split}_audit.npz") as audit:
                np.testing.assert_array_equal(audit["state"], [r["state"] for r in parts])
                raw = audit["utility"].astype(float)
        util = np.repeat(raw, 2, axis=0)
        denom = np.maximum(util.max(1), np.finfo(float).eps)
        masks = util > 1e-12
        curves = {}
        data = dict(parts=len(records), policies={}, methods={})
        # Match each score interval to the same pair of individual parts.
        u, clr, hit, iou = {}, {}, {}, {}
        g = np.arange(len(parts))
        for policy, chosen in locked.items():
            chosen = np.asarray(chosen)
            selected = util[g, chosen]
            u[policy] = selected / denom
            clr[policy] = masks[g, chosen]
            data["policies"][policy] = dict(
                mean_value=float(selected.mean()), mean_oracle_fraction=float(u[policy].mean()),
                positive=int(clr[policy].sum()), best=int((selected == util.max(1)).sum()),
                positive_blind=int(clr[policy][::2].sum()),
                histogram=np.bincount(chosen, minlength=4).tolist())
            for h in HEADS:
                arm = policy + "." + h
                pred = np.array([r["calls"][policy][h] for r in records])
                hit[arm] = (pred == y).astype(float)
                entry = dict(correct=int(hit[arm].sum()), blind=int(hit[arm][::2].sum()),
                             through=int(hit[arm][1::2].sum()))
                if split == "reconstruction":
                    selected_paths = [branches[a, r["group"], i % 2, "through" if c else "blind"]
                                      for i, (r, a, c) in enumerate(zip(parts, chosen, pred, strict=True))]
                    for i, path in enumerate(selected_paths):
                        assert path["target"] == parts[i]["state"] and bool(path["correct_topology"]) == bool(hit[arm][i])
                    iou[arm] = np.array([p["bore_iou"] for p in selected_paths])
                    entry["bore_iou"] = float(iou[arm].mean())
                data["methods"][arm] = entry
        for h in HEADS:
            arm = "first." + h
            hit[arm] = np.array([r["first_only"][h] == yy for r, yy in zip(records, y, strict=True)], float)
            data["methods"][arm] = {"correct": int(hit[arm].sum())}
        for policy, h, comparator, ref_h in [
                ("trained", "trained", "random", "random"), ("trained", "trained", "random", "trained"),
                ("trained", "trained", "fixed", "trained"), ("trained", "trained", "uniform", "trained"),
                ("trained", "trained", "trained", "random"), ("trained", "trained", "first", "trained")]:
            a, b = policy + "." + h, comparator + "." + ref_h
            curves[a + " minus " + b] = {"accuracy": interval(hit[a] - hit[b])}
            if split == "reconstruction" and a in iou and b in iou:
                curves[a + " minus " + b]["bore_iou"] = interval(iou[a] - iou[b])
        for a, b in (("trained", "random"), ("trained", "fixed"), ("trained", "uniform")):
            curves[a + " camera minus " + b] = {
                "oracle_fraction": interval(u[a] - u[b]),
                "floor_visible" if tilted else "positive_contrast": interval(clr[a].astype(float) - clr[b])}
        if tilted:
            visible_control = {}
            rig_keys = np.array([tuple(p["first"]) for p in parts[::2]])
            for policy in HEADS:
                acts = np.array(locked[policy]).reshape(-1, 2)
                out = np.zeros(len(parts) // 2)
                # Average all within-rig permutations, preserving the rig-specific action mix.
                for rig in np.unique(rig_keys, axis=0):
                    mask = np.all(rig_keys == rig, axis=1)
                    freq = np.bincount(acts[mask].ravel(), minlength=4) / (2 * mask.sum())
                    out[mask] = (raw[mask] > 1e-12) @ freq
                visible_control[policy] = float(out.mean())
            data["floor_visible_expected_shuffled_within_rig"] = visible_control
        data["uniform_expected_positive"] = float(masks.mean())
        data["uniform_expected_oracle_fraction"] = float((util / denom[:, None]).mean())
        data["comparisons"] = curves
        summary[split] = data
    return summary


def formatted(a, scale=1, digits=3):
    return f"{a[0]*scale:+.{digits}f} [{a[1]*scale:+.{digits}f}, {a[2]*scale:+.{digits}f}]"


def table(result):
    t, c, r = [result[s] for s in SPLITS]
    lines = [f"| Camera policy | Hole classifier | Test correct / {t['parts']} | Confirmation correct / {c['parts']} | Correct reconstructed type / {r['parts']} | Bore IoU |",
             "|---|---|---:|---:|---:|---:|"]
    methods = [("first", "trained"), ("fixed", "trained"), ("uniform", "trained"),
               ("random", "random"), ("random", "trained"), ("trained", "random"), ("trained", "trained")]
    if "task_trained" in c["policies"]:
        methods += [("task_random", "random"), ("task_trained", "trained")]
    names = dict(first="First image only", fixed="Validation-best fixed", uniform="Random angle",
                 random="Untrained encoder", trained="Trained CAD encoder",
                 task_trained="Trained, classification-margin target", task_random="Untrained, classification-margin target")
    for policy, h in methods:
        key = policy + "." + h
        io = r["methods"][key].get("bore_iou")
        lines.append(f"| {names[policy]} | {names[h]} | {t['methods'][key]['correct']} | {c['methods'][key]['correct']} | {r['methods'][key]['correct']} | {io:.4f} |" if io is not None else
                     f"| {names[policy]} | {names[h]} | {t['methods'][key]['correct']} | {c['methods'][key]['correct']} | — | — |")
    return lines


def run():
    levels = summarize(False)
    tilted = summarize(True)
    (OUT / "summary.json").write_text(json.dumps(dict(level=levels, tilted=tilted), indent=2) + "\n")
    lc, tc = levels["confirmation"], tilted["confirmation"]
    lr, tr = levels["reconstruction"], tilted["reconstruction"]
    pose_report = [
        "# Choosing a second image of a tilted plate", "",
        f"On {tc['parts']//2} fresh blind plates, the trained selector exposed the floor on {tc['policies']['trained']['positive_blind']}. The untrained selector exposed it on {tc['policies']['random']['positive_blind']} and the validation-best fixed camera on {tc['policies']['fixed']['positive_blind']}. Camera choices were recorded from the first observation alone. The blind-versus-through classifier then used the chosen image and the matched stock reference to locate and enlarge the bore.",
        "", *table(tilted), "",
        "[Fit and evaluation protocol](PROTOCOL.md) · [Committed choices on confirmation](confirmation_committed_choices.json) · [Individual classification and calibration scores](scores.json) · [Crossed analysis and confidence intervals](../active_bore_followup/REPORT.md) · [Code](../../colab_scale_exp4/active_pose_bore_classifier.py)",
    ]
    (ROOT / "exp4_active_pose_bores/REPORT.md").write_text("\n".join(pose_report) + "\n")
    lines = ["# Choosing the second camera when the first hides the bore floor", "",
             f"With a single initial image, the trained camera selector chose an angle that exposed the blind floor on **{tc['policies']['trained']['positive_blind']}/{tc['parts']//2} blind tilted plates** on independent confirmation. The untrained encoder exposed it on {tc['policies']['random']['positive_blind']}/{tc['parts']//2}, and the fixed camera on {tc['policies']['fixed']['positive_blind']}/{tc['parts']//2}.",
             "",
             f"On level plates, the complete trained and untrained systems classified {lc['methods']['trained.trained']['correct']} and {lc['methods']['random.random']['correct']} of {lc['parts']} correctly on confirmation, with reconstruction IoUs of {lr['methods']['trained.trained']['bore_iou']:.3f} and {lr['methods']['random.random']['bore_iou']:.3f}. On tilted plates the counts were {tc['methods']['trained.trained']['correct']} and {tc['methods']['random.random']['correct']} of {tc['parts']}, with IoUs of {tr['methods']['trained.trained']['bore_iou']:.3f} and {tr['methods']['random.random']['bore_iou']:.3f}.",
             "",
             "Each camera decision was recorded from one image of one part and its world-frame camera menu. On both panels the through exit was hidden from every camera. Fit, validation, test, confirmation and reconstruction used disjoint synthetic geometry. Blind and through siblings shared the same opening, finish, illumination and pose.", ""]
    for label, s in (("Level plates", levels), ("Tilted plates", tilted)):
        c, r = s["confirmation"], s["reconstruction"]
        metric = "positive" if label.startswith("Tilted") else "mean_oracle_fraction"
        is_pose = metric == "positive"
        lines.extend(["## " + label, ""])
        if is_pose:
            lines += ["Some second cameras still hide the floor. The trained and untrained camera policies were separately fitted to predict visible blind-floor area from the first image. Both policies chose among the same candidate world angles. The downstream classifier locates the bore using the already budgeted stock reference at the acquired second angle and magnifies a fixed crop.", "",
                      "| Camera policy | Floor visible on test | Floor visible on confirmation |",
                      "|---|---:|---:|"]
            for key in ("fixed","uniform","random","trained"):
                lines += [f"| {key} | {s['test']['policies'][key][metric]}/{s['test']['parts']} | {c['policies'][key][metric]}/{c['parts']} |"]
            lines += ["", f"Within each confirmation camera rig, randomly reassigning the trained selector's actions across parts would expose the floor on {c['floor_visible_expected_shuffled_within_rig']['trained']:.1%}. The actual learned policy exposed it on {c['policies']['trained']['positive']/c['parts']:.1%}. Floor visibility is scored for the blind geometry associated with each individual, including its matched through sibling.", ""]
        else:
            lines += ["Every candidate can see some of the blind floor. The four world azimuths differ in how strongly the blind and through images separate under the matched texture and directional lighting. The visual contrast score adds each pixel's largest channel difference above a two-level noise allowance. The table gives the mean fraction of the best obtainable contrast for that pair.", "",
                      "| Camera policy | Test contrast / best | Confirmation contrast / best |",
                      "|---|---:|---:|"]
            for key in ("fixed","uniform","random","trained","task_random","task_trained"):
                lines += [f"| {key} | {s['test']['policies'][key][metric]:.1%} | {c['policies'][key][metric]:.1%} |"]
            lines += [""]
        lines += table(s)
        lines += ["", "Paired differences use 8,000 resamples of whole sibling pairs. The CAD results below use the acquired camera for scoring all candidate edits.", "",
                  "| Comparison | Confirmation accuracy difference in points [95% interval] | Reconstruction bore IoU difference [95% interval] |",
                  "|---|---:|---:|"]
        for k, desc in (("trained.trained minus random.random","Trained versus untrained end to end"),
                        ("trained.trained minus random.trained","Camera selector alone, same trained classifier"),
                        ("trained.trained minus fixed.trained","Active versus fixed camera, same trained classifier"),
                        ("trained.trained minus trained.random","Hole classifier alone, same trained camera policy")):
            lines += [f"| {desc} | {formatted(c['comparisons'][k]['accuracy'],100,1)} | {formatted(r['comparisons'][k]['bore_iou'])} |"]
        lines += [""]
        picture = "../exp4_active_pose_panel/tilted_plate_views.png" if is_pose else "../exp4_active_panel/camera_menu.png"
        lines += [f"![Initial and candidate camera images on {label.lower()}]({picture})", ""]
    lines += ["Both inverse studies charged two observations, one matched stock reference and 189 candidate renders per policy and part. Offline evaluation ran counterfactual trajectories for the alternative policies and used only the trajectory corresponding to the previously recorded choice. The simulator supplied calibrated optics, stock placement, finish and lighting for rendering proposals. Native geometry audits checked actual final topology and removed-bore volume overlap. The tilted first-image versus two-image comparison includes the effect of reference-assisted crop localization. Its fixed camera was selected on validation classification accuracy; the panel auditor also reports a distinct fixed-angle baseline selected by floor area on fit.", "",
              "[Level camera and visibility audit](../exp4_active_panel/REPORT.md) · [Level classification](../exp4_active_bores/REPORT.md) · [Level reconstruction, including first-view scoring](../exp3_active_bores/REPORT.md) · [Tilted visibility audit](../exp4_active_pose_panel/REPORT.md) · [Tilted reconstruction](../exp3_active_pose_bores/REPORT.md) · [Tilted classification protocol](../exp4_active_pose_bores/PROTOCOL.md) · [Methods](PROTOCOL.md) · [Individual comparisons and intervals](summary.json)"]
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    run()
