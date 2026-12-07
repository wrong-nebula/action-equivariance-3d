"""Recount individual decisions and compare equal-budget reconstructions."""

import json
from pathlib import Path

import numpy as np
from textured_bore_panel import get_panel

ROOT = Path(__file__).resolve().parents[1] / "results"
OUT = ROOT / "textured_bore_followup"
MAIN = ROOT / "exp4_textured_bores"
GRAY = ROOT / "exp4_textured_grayscale"
RECON = ROOT / "exp3_textured_bores"


def read(p):
    return json.loads(p.read_text())


def paired(diff):
    groups = np.asarray(diff, dtype=float).reshape(-1, 2).mean(1)
    sample = np.random.default_rng(1904127).choice(groups, (6000, len(groups))).mean(1)
    return [float(groups.mean()), *np.quantile(sample, [0.025, 0.975]).tolist()]


def classifier_calls(directory, key, split):
    rows = get_panel(split)
    if directory == OUT:
        with np.load(OUT / f"{split}_rule.npz") as d:
            np.testing.assert_array_equal(d["state"], [r["state"] for r in rows])
            return d["textured_relit"]
    if split == "reconstruction" or directory == GRAY:
        rec = read(directory / f"{split}_calls.json")
        assert [r["state"] for r in rec] == [r["state"] for r in rows]
        assert [r["group"] for r in rec] == [r["group"] for r in rows]
        return np.asarray([r[key] for r in rec], dtype=bool)
    with np.load(directory / f"{split}_scores.npz") as d:
        np.testing.assert_array_equal(d["state"], [r["state"] for r in rows])
        h = read(directory / "scores.json")["panels"][split]["readouts"][key + "_both"]
        classifications = d[key + "_both"] >= h["threshold"]
        assert (classifications == (d["state"][:, 3] >= 0.64)).sum() == h["correct"]
        return classifications


def run():
    branches = {
        (r["group"], r["index"], r["arm"]): r for r in read(RECON / "branches.json")
    }
    targets = get_panel("reconstruction")
    methods = (
        ("Trained CAD, localized patches", MAIN, "trained_patch"),
        ("Untrained seed 99, localized patches", MAIN, "random_patch"),
        ("Untrained seed 7, localized patches", MAIN / "seed_7", "random_patch"),
        ("Trained CAD, whole-image token", MAIN, "trained_cls"),
        ("Untrained seed 99, whole-image token", MAIN, "random_cls"),
        ("Trained CAD, grayscale all-patch head", GRAY, "trained"),
        ("Untrained seed 99, grayscale all-patch head", GRAY, "random"),
        ("Original underside opening rule", OUT, "rule"),
    )
    summary = {}
    accuracies = {}
    estimates = {}
    for label, directory, key in methods:
        truth = {
            s: np.asarray([r["state"][3] >= 0.64 for r in get_panel(s)])
            for s in ("test", "confirmation")
        }
        hit = {
            s: (classifier_calls(directory, key, s) == truth[s]).astype(int)
            for s in truth
        }
        pred = classifier_calls(directory, key, "reconstruction")
        selected = []
        for i, r in enumerate(targets):
            b = branches[i // 2, i % 2, "through" if pred[i] else "blind"]
            assert r["state"] == b["target"] and len(b["path"]) == 9
            selected.append(b)
        ious = np.asarray([b["bore_iou"] for b in selected])
        top = sum(b["correct_topology"] for b in selected)
        summary[label] = {
            "correct": {s: int(a.sum()) for s, a in hit.items()},
            "bore_iou": float(ious.mean()),
            "correct_topology": int(top),
        }
        accuracies[label] = hit
        estimates[label] = ious
    for ours, other in ((0, 1), (0, 2), (0, 3), (5, 6)):
        label, comp = methods[ours][0], methods[other][0]
        d = {
            s: paired(accuracies[label][s] - accuracies[comp][s])
            for s in ("test", "confirmation")
        }
        d["bore_iou"] = paired(estimates[label] - estimates[comp])
        summary[label].setdefault("minus", {})[comp] = d
    free = [r for r in branches.values() if r["arm"] == "upper_free"]
    summary["Unconstrained search"] = {
        "bore_iou": float(np.mean([r["bore_iou"] for r in free])),
        "correct_topology": sum(r["correct_topology"] for r in free),
    }
    controls = read(OUT / "opening_rule.json")
    panels = read(MAIN / "scores.json")["panels"]
    selector_only = [
        panels[s]["readouts"]["weights_both"]["correct"] for s in ("test", "confirmation")
    ]
    sight = read(OUT / "sightlines.json")["confirmation"]
    blocked, clear = sight["no_open_ray"], sight["open_ray"]
    strict_raw = read(RECON / "strict_192/branches.json")
    strict = {(r["group"], r["index"], r["arm"]): r for r in strict_raw}
    strict_estimates = {}
    for label, directory, key in methods:
        preds = classifier_calls(directory, key, "reconstruction")
        ends = [
            strict[i // 2, i % 2, "through" if q else "blind"]
            for i, q in enumerate(preds)
        ]
        strict_estimates[label] = np.asarray([r["bore_iou"] for r in ends])
        summary[label]["strict_192_iou"] = float(strict_estimates[label].mean())
        summary[label]["strict_192_correct"] = int(
            sum(r["correct_topology"] for r in ends)
        )
    free_strict = [r for r in strict_raw if r["arm"] == "upper_free"]
    summary["Unconstrained search"]["strict_192_iou"] = float(
        np.mean([r["bore_iou"] for r in free_strict])
    )
    summary["Unconstrained search"]["strict_192_correct"] = int(
        sum(r["correct_topology"] for r in free_strict)
    )
    primary = summary[methods[0][0]]
    matched = summary[methods[1][0]]
    gray_name, gray_random_name = methods[5][0], methods[6][0]
    gray = summary[gray_name]
    gray_random = summary[gray_random_name]
    for name, row in summary.items():
        for comp, delta in row.get("minus", {}).items():
            delta["strict_192_iou"] = paired(strict_estimates[name] - strict_estimates[comp])
    gray_diff, gray_lo, gray_hi = gray["minus"][gray_random_name]["strict_192_iou"]
    finding = (
        f"With texture and varied lighting, the trained and untrained patch readouts scored "
        f"**{primary['correct']['confirmation']}/512 and {matched['correct']['confirmation']}/512** on confirmation. "
        f"Their individual topology decisions agreed on all 128 reconstruction parts. Both reached "
        f"**{primary['strict_192_iou']:.4f} bore IoU** at a strict budget of 192 images."
    )
    assert np.array_equal(
        classifier_calls(MAIN, "trained_patch", "reconstruction"),
        classifier_calls(MAIN, "random_patch", "reconstruction"),
    )
    report = [
        "# Textured bores under varied lighting",
        "",
        finding,
        "",
        f"In the secondary grayscale test, the readout learned from all patches without a bore locator. The trained encoder classified {gray['correct']['confirmation']}/512 confirmation parts correctly against {gray_random['correct']['confirmation']}/512 for its matched untrained baseline. At 192 total images, training improved mean bore IoU by {gray_diff:.4f} (paired 95% interval {gray_lo:.4f} to {gray_hi:.4f}) and recovered the correct hole type on {gray['strict_192_correct'] - gray_random['strict_192_correct']} additional parts.",
        "",
        "Each plate carried a deterministic pattern in 3D coordinates. Each camera saw the same surface under the same world-space directional light and ambient term. Blind and through parts within a geometry pair shared the bore center, radius, cameras, finish, pattern seed and lighting. Both the classifier and inverse solver were tested on fresh geometry. All classifiers were scored per individual part.",
        "",
        "![The same matched pair under different rendering conditions](textured_pair.png)",
        "",
        "## Experiment 4 · Does texture make the old opening rule fail?",
        "",
        "| Fixed underside rule | Test correct / 512 | Confirmation correct / 512 |",
        "|---|---:|---:|",
    ]
    for key, desc in (
        ("legacy_uniform", "Original uniform renderer"),
        ("flat_fixed", "New renderer, no texture, fixed light"),
        ("flat_relit", "No texture, varied light"),
        ("textured_fixed", "Texture, fixed light"),
        ("textured_relit", "Texture, varied light"),
    ):
        report.append(
            f"| {desc} | {controls['test'][key]['correct']} | {controls['confirmation'][key]['correct']} |"
        )
    report += [
        "",
        "## Trained versus untrained encoders",
        "",
        "Fit and validation used 400 and 128 disjoint geometry pairs with four and two randomized appearances per pair, respectively. Classification test and confirmation each used 256 new geometry pairs across four held-out camera rigs, four colors and four texture families. Seed 99 was the primary matched untrained encoder. The grayscale all-patch control smooths and normalizes the same input captures and fits a small supervised head over the patch grid independently of the opening detector.",
        "",
        "| Method | Test correct / 512 | Confirmation correct / 512 | Reconstruction bore IoU | Correct final topology / 128 |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, row in summary.items():
        test = row.get("correct", {}).get("test", "—")
        confirm = row.get("correct", {}).get("confirmation", "—")
        report.append(
            f"| {label} | {test} | {confirm} | {row['bore_iou']:.4f} | {row['correct_topology']} |"
        )
    report += [
        "",
        "The primary trained and untrained readouts received identical RGB inputs, region selection, patch sizes, validation data and hyperparameter choices. Both encoders were frozen. Intervals resample geometry pairs and describe these held-out panels for the fitted checkpoints.",
        "",
        f"A classifier that received only the two maps of likely bore locations scored {selector_only[0]}/512 on test and {selector_only[1]}/512 on confirmation. The location maps themselves carry enough information to match the localized encoder readouts on these panels.",
        "",
        "| Paired difference | Test accuracy change in points [95% interval] | Confirmation accuracy change in points [95% interval] | Change in bore IoU [95% interval] |",
        "|---|---:|---:|---:|",
    ]
    for label, v in summary.items():
        for comp, d in v.get("minus", {}).items():
            fmt = []
            for k in ("test", "confirmation", "bore_iou"):
                factor = 1 if k == "bore_iou" else 100
                delta, lo, hi = [x * factor for x in d[k]]
                fmt.append(
                    f"{delta:+.4f} [{lo:+.4f}, {hi:+.4f}]"
                    if factor == 1
                    else f"{delta:+.1f} [{lo:+.1f}, {hi:+.1f}]"
                )
            report.append(f"| {label} minus {comp} | " + " | ".join(fmt) + " |")
    report += [
        "",
        "## Experiment 3 · Search budget and calibration",
        "",
        "The inverse CAD search received two target images per part. It scored 24 candidate geometries from the upper camera in each of eight rounds, for exactly 192 candidate images per method and part. The camera, procedural material, lighting and stock reference were known to the inverse renderer. Classifiers received RGB only. Each individual call selected a constrained trajectory. Identical candidate renders across trajectories were cached. Ground truth was used afterwards to verify the removed 3D volumes, fit and topology. These tests use a synthetic single-bore plate family. They do not measure transfer to photographed or otherwise uncalibrated parts.",
        "",
        "[Locked protocol](PROTOCOL.md) · [Rendering controls and cross-view registration](../exp4_textured_renderer/REPORT.md) · [Opening-rule scores](opening_rule.json) · [Classification details](../exp4_textured_bores/REPORT.md) · [Grayscale control protocol](../exp4_textured_grayscale/PROTOCOL.md) · [Reconstruction and native audits](../exp3_textured_bores/REPORT.md) · [Combined scores and intervals](summary.json)",
    ]
    report += [
        "",
        "### Strict budget including both captures and the stock reference",
        "",
        "The eight-round search retains 24 candidate slots in each of its first seven rounds and 21 in its last. Two observations and one stock calibration plus 189 candidate images total 192 images per part.",
        "",
        "| Method | Bore IoU at 192 images total | Correct topology / 128 |",
        "|---|---:|---:|",
    ]
    for name, row in summary.items():
        report.append(
            f"| {name} | {row['strict_192_iou']:.4f} | {row['strict_192_correct']} |"
        )
    report += [
        "",
        "[Strict search and native checks](../exp3_textured_bores/strict_192/REPORT.md)",
        "",
        "### Visibility of the bore exit",
        "",
        f"On confirmation, the trained patch head got {clear['correct']['trained_patch']}/{clear['n']} right when a straight ray could cross the bore from at least one camera. Both encoders got {blocked['correct']['trained_patch']}/{blocked['n']} when neither camera could see straight through. Within all {blocked['n'] // 2} matched pairs in the latter group, at least four image pixels differed by eight or more intensity levels in one view. The two cameras still supplied visual differences beyond direct background visibility.",
        "",
        "This diagnostic intersects the near and far 24-sided rims along each camera direction, using geometry after predictions are locked. A matched blind/through pair is classified by whether a fully through cut of its radius could expose the background. [Sightline diagnostics](sightlines.json)",
    ]
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (OUT / "REPORT.md").write_text("\n".join(report) + "\n")


if __name__ == "__main__":
    run()
