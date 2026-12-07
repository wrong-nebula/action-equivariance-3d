"""Validate archived decisions, compare random seeds, and report the bore experiment."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from bore_patch_localizer import _region, patch_weights
from patch_bore_panel import SPLITS, get_panel
from two_view_panel import panel, render

RESULTS = Path(__file__).resolve().parents[1] / "results"
OUT = RESULTS / "bore_patch_followup"


def read(path):
    return json.loads(path.read_text())


def interval(diff):
    # All test and reconstruction panels have exactly two siblings per group.
    pairs = np.asarray(diff, dtype=float).reshape(-1, 2).mean(1)
    indices = np.random.default_rng(512628).integers(
        len(pairs), size=(8000, len(pairs))
    )
    low, high = np.quantile(pairs[indices].mean(1), [0.025, 0.975])
    return [float(pairs.mean()), float(low), float(high)]


def render_example():
    rows = get_panel("test")[:2]
    fig, axes = plt.subplots(2, 4, figsize=(9.6, 4.6), layout="constrained")
    for j, view in enumerate(("upper", "lower")):
        imgs = render(None, rows, view)
        weights = patch_weights(imgs)
        for i, (im, w) in enumerate(zip(imgs, weights, strict=True)):
            for k in range(2):
                ax = axes[i, 2 * j + k]
                ax.imshow(im)
                if k:
                    alpha = np.repeat(np.repeat(np.sqrt(w), 16, axis=0), 16, axis=1)
                    rgba = np.zeros((128, 128, 4))
                    rgba[:, :, :3] = [1, 0.36, 0.04]
                    rgba[:, :, 3] = alpha * 0.94
                    ax.imshow(rgba)
                ax.set(xticks=[], yticks=[])
                for spine in ax.spines.values():
                    spine.set_visible(False)
                if i == 0:
                    ax.set_title(
                        (view.capitalize() + " RGB") if k == 0 else "Patch weights"
                    )
                if 2 * j + k == 0:
                    ax.set_ylabel(["Blind", "Through"][i])
    fig.savefig(OUT / "bore_patch_example.png", dpi=145)
    plt.close(fig)


def selections(path, key, split):
    data = np.load(path / f"{split}_scores.npz")
    truth = data["state"][:, 3] >= 0.64
    info = read(path / "scores.json")["panels"][split]["readouts"][key]
    pred = data[key] >= info["threshold"]
    assert np.count_nonzero(pred == truth) == info["correct"]
    np.testing.assert_array_equal(data["state"], [r["state"] for r in get_panel(split)])
    return (pred == truth).astype(int)


def recon_values(path, key, branches, targets):
    data = read(path / "reconstruction_calls.json")
    assert len(data) == len(targets) == 128
    selected = []
    for i, (r, t) in enumerate(zip(data, targets, strict=True)):
        assert r["state"] == t["state"] and r["group"] == t["group"]
        branch = branches[i // 2, i % 2, "through" if r[key] else "blind"]
        assert branch["target"] == r["state"] and len(branch["path"]) == 9
        selected.append(branch)
    return np.asarray([r["bore_iou"] for r in selected]), np.asarray(
        [r["correct_topology"] for r in selected]
    )


def check_splits():
    old = {
        tuple(r["state"][:3])
        for s in ("fit", "validation", "test", "reconstruction")
        for r in panel(s)
    }
    for s, (n, _, repeats) in SPLITS.items():
        rows = get_panel(s)
        g = {tuple(r["state"][:3]) for r in rows}
        assert len(g) == n and len(rows) == 2 * n * repeats and g.isdisjoint(old)
        old |= g
        for left, right in zip(rows[::2], rows[1::2], strict=True):
            assert all(
                left[k] == right[k] for k in ("group", "upper", "lower", "finish")
            )
            assert (
                left["state"][:3] == right["state"][:3]
                and left["state"][3] < 0.64 < right["state"][3]
            )


def summarize():
    primary = RESULTS / "exp4_bore_patches"
    rec = RESULTS / "exp3_bore_patches"
    mil = RESULTS / "exp4_bore_mil"
    branches = {
        (r["group"], r["index"], r["arm"]): r for r in read(rec / "branches.json")
    }
    targets = get_panel("reconstruction")
    summary = {}
    methods = [
        ("Trained, localized patches", primary, "trained_patch"),
        ("Untrained seed 99, localized patches", primary, "random_patch"),
        ("Untrained seed 7, localized patches", primary / "random_7", "random_patch"),
        (
            "Untrained seed 202, localized patches",
            primary / "random_202",
            "random_patch",
        ),
        ("Trained, whole-image token", primary, "trained_cls"),
        ("Untrained seed 99, whole-image token", primary, "random_cls"),
        ("Trained, all-patch learned head", mil, "trained"),
        ("Untrained seed 99, all-patch learned head", mil, "random"),
    ]
    records = {}
    for name, folder, key in methods:
        acc = {}
        for s in ("test", "confirmation"):
            if folder == mil:
                calls = read(mil / f"{s}_calls.json")
                trial = get_panel(s)
                assert [r["state"] for r in calls] == [r["state"] for r in trial]
                acc[s] = np.array(
                    [r[key] == (r["state"][3] >= 0.64) for r in calls], int
                )
            else:
                acc[s] = selections(folder, key + "_both", s)
        iou, topology = recon_values(folder, key, branches, targets)
        records[name] = (acc, iou, topology)
        summary[name] = {
            "correct": {s: int(a.sum()) for s, a in acc.items()},
            "reconstruction_iou": float(iou.mean()),
            "reconstruction_topology": int(topology.sum()),
        }
    # The lower-face region test is the direct RGB control specified in the localization report.
    direct = {}
    for split in ("test", "confirmation", "reconstruction"):
        parts = get_panel(split)
        predictions = [
            found
            for start in range(0, len(parts), 24)
            for frame in render(None, parts[start : start + 24], "lower")
            for _, found in [_region(frame)]
        ]
        direct[split] = np.asarray(predictions, bool)
    training_free = {
        s: (direct[s] == [p["state"][3] >= 0.64 for p in get_panel(s)]).astype(int)
        for s in ("test", "confirmation")
    }
    simple = [
        branches[i // 2, i % 2, "through" if q else "blind"]
        for i, q in enumerate(direct["reconstruction"])
    ]
    simple_iou = np.array([x["bore_iou"] for x in simple])
    simple_topology = np.array([x["correct_topology"] for x in simple])
    name = "Underside enclosure rule, RGB only"
    records[name] = (training_free, simple_iou, simple_topology)
    summary[name] = {
        "correct": {s: int(a.sum()) for s, a in training_free.items()},
        "reconstruction_iou": float(simple_iou.mean()),
        "reconstruction_topology": int(simple_topology.sum()),
    }
    base_acc, base_iou, _ = records[methods[0][0]]
    for name, (acc, iou, _) in records.items():
        summary[name]["trained_localized_minus_method"] = {
            s: interval(base_acc[s] - acc[s]) for s in acc
        }
        summary[name]["trained_localized_minus_method"]["bore_iou"] = interval(
            base_iou - iou
        )
    allpatch_name = "Trained, all-patch learned head"
    ap_acc, ap_iou, _ = records[allpatch_name]
    random_acc, random_iou, _ = records["Untrained seed 99, all-patch learned head"]
    ap_delta = {s: interval(ap_acc[s] - random_acc[s]) for s in ap_acc}
    ap_delta["bore_iou"] = interval(ap_iou - random_iou)
    summary[allpatch_name]["trained_minus_untrained_same_head"] = ap_delta
    tr = summary["Trained, localized patches"]
    un = summary["Untrained seed 99, localized patches"]
    cls = summary["Trained, whole-image token"]
    primary_finding = (
        f"The trained patch classifier got {tr['correct']['test']}/512 on the first panel and "
        f"{tr['correct']['confirmation']}/512 on confirmation. The matched untrained encoder scored "
        f"{un['correct']['test']}/512 and {un['correct']['confirmation']}/512. "
        f"At 192 candidate renderings per plate, localizing tokens raised trained-encoder bore IoU "
        f"from {cls['reconstruction_iou']:.3f} to {tr['reconstruction_iou']:.3f}. "
        f"With untrained localized tokens, IoU was {un['reconstruction_iou']:.3f}."
    )
    report = [
        "# Bore patches in classification and inverse CAD",
        "",
        primary_finding,
        "",
        "Each classifier saw the same upper and underside RGB captures of each part. Trained and random encoders used the same ViT architecture, preprocessing, localization mask, readout choices and validation rule. The classifier received no CAD labels or simulator queries at inference. The two held-out panels each comprise 256 geometry pairs under four unseen camera rigs and four unseen uniform colors. The independent reconstruction panel contains 64 new geometry pairs.",
        "",
        "![RGB and patch weights on the first matched test pair](bore_patch_example.png)",
        "",
        "Orange shows the native 16-pixel token weights. A flat underside with no resolved opening produces diffuse weights. A visible opening generally concentrates weights around its rim. This behavior lets the location rule itself carry information about topology.",
        "",
        "| Encoder and readout | Test correct / 512 | Confirmation correct / 512 | Bore IoU | Correct reconstruction topology / 128 |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, stats in summary.items():
        report.append(
            f"| {name} | {stats['correct']['test']} | {stats['correct']['confirmation']} | {stats['reconstruction_iou']:.4f} | {stats['reconstruction_topology']} |"
        )
    report += [
        "",
        "The primary comparison used the trained checkpoint and untrained seed 99. Seeds 7 and 202 repeated the same random-encoder procedure. The all-patch head was a separate control with no RGB location rule. It used whole-part labels to fit a per-patch transformation, then combined mean and maximum evidence from each view. The same head specification was applied to both encoders. The two additional random seeds and the all-patch control used the saved 192-render search branches on the same reconstruction targets.",
        "",
        "For the reconstruction, each readout selected a blind or through branch. Both branches allowed eight rounds with 24 candidate renders per round, scored against the upper image. Ground truth entered only in retrospective evaluation. Bore IoU is the intersection over union of the removed 3D material. The native geometry audit verified the candidate solids and bore intersection volumes. Data here cover single-bore synthetic plates under uniform finishes and controlled lighting. The reconstruction search knows the camera and finish.",
        "",
        "[Classification methods and paired intervals](../exp4_bore_patches/REPORT.md) · [RGB localization and mask controls](../exp4_bore_patch_localizer/REPORT.md) · [Reconstruction results and geometry audit](../exp3_bore_patches/REPORT.md) · [All-patch head protocol](../exp4_bore_mil/PROTOCOL.md) · [Readout comparisons and paired intervals](comparisons.json)",
    ]
    report += [
        "",
        "### All-patch control with no RGB detector",
        "",
        "Trained minus seed-99 untrained on this secondary readout, using paired 95% bootstrap intervals:",
        "",
        "| Outcome | Difference | Paired 95% interval |",
        "|---|---:|---:|",
    ]
    for split, label, factor in (
        ("test", "Test accuracy (percentage points)", 100),
        ("confirmation", "Confirmation accuracy (percentage points)", 100),
        ("bore_iou", "Reconstruction bore IoU", 1),
    ):
        d, lo, hi = [x * factor for x in ap_delta[split]]
        report.append(f"| {label} | {d:+.3f} | [{lo:+.3f}, {hi:+.3f}] |")
    (OUT / "comparisons.json").write_text(json.dumps(summary, indent=2) + "\n")
    (OUT / "REPORT.md").write_text("\n".join(report) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--figure-only", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    check_splits()
    render_example()
    if not args.figure_only:
        summarize()
