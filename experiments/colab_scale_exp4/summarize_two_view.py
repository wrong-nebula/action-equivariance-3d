"""Combine the single-part classification and downstream bore reconstruction tests."""

import json
from pathlib import Path

import numpy as np
from two_view_panel import panel

RESULTS = Path(__file__).resolve().parents[1] / "results"
METHODS = (
    ("Frozen encoder, fixed rigs", "exp4_two_view", ""),
    (
        "Frozen encoder, randomized training views",
        "exp4_two_view_augmented",
        "augmented",
    ),
    ("Enclosed surface boundary", "exp4_two_view_boundaries", "boundaries"),
    ("Registered uncut stock", "exp4_two_view_metrology", "metrology"),
)


def read(folder, filename):
    return json.loads((folder / filename).read_text())


def classifier_rows(root):
    fixed = read(root / "exp4_two_view", "scores.json")["models"]["extended"]
    augmented = read(root / "exp4_two_view_augmented", "scores.json")["panels"]
    bound = read(root / "exp4_two_view_boundaries", "scores.json")["scores"]
    stock = read(root / "exp4_two_view_metrology", "scores.json")["metrics"]
    rows = []
    for split in ("test", "confirmation"):
        enc = augmented[split]["stats"]
        classifiers = [
            enc["fixed"]["extended"],
            enc["augmented"]["extended"],
            bound[split],
            stock if split == "test" else None,
        ]
        if split == "test":
            for view in ("upper", "lower", "both"):
                assert (
                    abs(
                        enc["fixed"]["extended"][view]["accuracy"]
                        - fixed[view]["accuracy"]
                    )
                    < 1e-10
                )
        for (name, _, _), scores in zip(METHODS, classifiers, strict=True):
            if scores is None:
                continue
            counts = [
                s["correct"] if "correct" in s else round(512 * s["accuracy"])
                for s in (scores[k] for k in ("upper", "lower", "both"))
            ]
            rows.append(
                f"| {split.capitalize()} | {name} | {counts[0]}/512 | {counts[1]}/512 | {counts[2]}/512 |"
            )
        for model, name in (("random", "Untrained encoder"), ("pixels", "Pooled RGB")):
            scores = enc["augmented"][model]
            counts = [
                round(512 * scores[v]["accuracy"]) for v in ("upper", "lower", "both")
            ]
            rows.append(
                f"| {split.capitalize()} | {name}, randomized training views | {counts[0]}/512 | {counts[1]}/512 | {counts[2]}/512 |"
            )
    return rows


def checked_reconstruction(root, classifier_folder, search_folder):
    targets = panel("reconstruction")
    calls = read(root / classifier_folder, "reconstruction_calls.json")
    search = root / "exp3_two_view" / search_folder
    raw = read(search, "per_part.json")
    summary = read(search, "summary.json")
    audit = read(search, "intersection_audit.json")
    assert audit["max_bore_iou_difference"] < 1e-6
    assert len(raw) == len(targets) * len(summary["arms"])
    for arm, estimates in summary["arms"].items():
        rows = sorted(
            (r for r in raw if r["arm"] == arm), key=lambda r: (r["group"], r["index"])
        )
        assert len(rows) == 128 and np.isclose(
            np.mean([r["bore_iou"] for r in rows]), estimates["bore_iou"]
        )
        for i, (t, forecast, r) in enumerate(zip(targets, calls, rows, strict=True)):
            assert r["target"] == t["state"] == forecast["state"]
            assert i == 2 * r["group"] + r["index"]
            if arm != "upper_free":
                assert (
                    r["through_call"]
                    == forecast["upper" if arm == "upper_call" else "both"]
                )
    return summary


def write():
    location = RESULTS / "two_view_bores/REPORT.md"
    lines = [
        "# What a second view reveals about a bore",
        "",
        "The same unbacked plate was rendered from above and below. Either the drill stopped inside it or it exited the opposite face. All classes had equal representation. Geometry, camera and surface color were matched within each blind/through pair. Both views of an individual part were available together, and each part received its own classification.",
        "",
        "![Blind and through bores in the upper and underside views](camera_pair.png)",
        "",
        "## Experiment 4 · Single-part classification",
        "",
        "The first held-out panel contains four unseen camera rigs and four unseen uniform colors. The confirmation panel contains four additional rigs and colors, on another 512 individual parts. Encoder weights were frozen. Readouts used separate fitting and validation geometries. The augmented head used 12 random rigs and colors per fit pair, while the fixed-rig head saw one. A boundary classifier reads enclosed regions of uniform color directly from RGB. The registered-stock control has access to an additional render of an uncut plate with the exact camera and finish.",
        "",
        "| Panel | Method | Upper correct | Underside correct | Both correct |",
        "|---|---|---:|---:|---:|",
        *classifier_rows(RESULTS),
        "",
        "## Experiment 3 · Reconstructing the volume removed by the drill",
        "",
        "The independent reconstruction set contains 128 parts, in 64 matched geometry pairs. The search received RGB targets and a known renderer, stock, camera and finish. Each readout produced a blind/through decision for each part, which constrained the CAD edits. The primary cost-matched test used eight rounds of 24 proposals and the upper camera to score all proposals. Only the camera evidence supplied to the classifier changed. The two-camera scoring arm simulated each candidate twice. The final column halves the proposal count to keep the number of simulated images at 192.",
        "",
        "| Classifier | Upper call + upper search | Two-view call + upper search | Paired change in bore IoU [95% interval] | Two-view call + two-view search | Two-view search, half the candidates |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, classifier, search in METHODS:
        s = checked_reconstruction(RESULTS, classifier, search)
        arms = s["arms"]
        delta, low, high = s["differences"]["paired_call minus upper_call"]["bore_iou"]
        lines.append(
            f"| {name} | {arms['upper_call']['bore_iou']:.3f} | {arms['paired_call']['bore_iou']:.3f} | {delta:+.3f} [{low:+.3f}, {high:+.3f}] | {arms['paired_search']['bore_iou']:.3f} | {arms['paired_half']['bore_iou']:.3f} |"
        )
    free = read(RESULTS / "exp3_two_view/free_pair", "summary.json")
    a, b = free["arms"]["upper_free"], free["arms"]["both_free"]
    de, lo, hi = free["differences"]["both_free minus upper_free"]["bore_iou"]
    lines += [
        "",
        f"Without a classification constraint, adding the underside to candidate scoring raised bore IoU from **{a['bore_iou']:.3f} to {b['bore_iou']:.3f}** (paired change {de:+.3f}, 95% interval {lo:+.3f} to {hi:+.3f}). Correct final topologies rose from {a['topology_count']} to {b['topology_count']} of 128. This comparison used the same 192 candidate states per part, with 192 and 384 candidate images respectively.",
        "",
        "Bore IoU measures overlap of the removed 3D material. Whole-plate IoU gives much more weight to unchanged stock. All intervals resample complete geometry pairs. The results concern one synthetic plate family under flat shading and known rigid camera poses. Color was varied under fixed lighting. The boundary and registered-stock methods depend on the rendering conditions. The inverse search uses camera and finish calibration even when the classifier itself sees only images.",
        "",
        "[Panel protocol](PROTOCOL.md) · [Independent CAD checks](panel_checks.json) · [Fixed encoder](../exp4_two_view/REPORT.md) · [Augmented encoder](../exp4_two_view_augmented/REPORT.md) · [RGB boundary method](../exp4_two_view_boundaries/REPORT.md) · [Stock calibration](../exp4_two_view_metrology/REPORT.md) · [Reconstruction protocol and raw results](../exp3_two_view/REPORT.md) · [Augmented-encoder reconstructions](../exp3_two_view/augmented/summary.json) · [Boundary-guided reconstructions](../exp3_two_view/boundaries/summary.json)",
    ]
    location.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    write()
