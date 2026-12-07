"""Join the locked individual calls, pairwise visibility audit and verified CAD trajectories."""

import json
from pathlib import Path

import numpy as np
from indirect_bore_panel import get_panel

ROOT = Path(__file__).resolve().parents[1] / "results"
OUT = ROOT / "indirect_bore_followup"
PRIMARY = ROOT / "exp4_indirect_bores"
AUDIT = ROOT / "exp4_indirect_panel"
INVERSE = ROOT / "exp3_indirect_bores"
NAMES = {"trained": "Trained CAD encoder", "random": "Untrained seed 99",
         "random_7": "Untrained seed 7", "rank_trained": "Trained, pair-ranking loss",
         "rank_random": "Untrained seed 99, pair-ranking loss",
         "zoom_trained": "Trained CAD, calibrated bore crop", "zoom_random": "Untrained seed 99, calibrated bore crop"}


def read(path):
    return json.loads(path.read_text())


def interval(values):
    values = np.asarray(values)
    assert values.ndim == 1 and len(values)
    rng = np.random.default_rng(27011883)
    draws = rng.choice(values, size=(8000, len(values))).mean(1)
    return [float(values.mean()), *np.quantile(draws, [0.025, 0.975]).tolist()]


def load_scores(key, split, states, main):
    if key.startswith("zoom_"):
        encoder = key.removeprefix("zoom_")
        with np.load(ROOT / "exp4_indirect_zoom" / f"{split}_scores.npz") as data:
            np.testing.assert_array_equal(data["state"], states)
            return data[encoder], float(data[f"{encoder}_threshold"])
    if key.startswith("rank_"):
        with np.load(OUT / f"{key}_{split}.npz") as data:
            np.testing.assert_array_equal(data["state"], states)
            return data["logits"], float(data["threshold"])
    if split == "reconstruction":
        scores = np.load(PRIMARY / f"reconstruction_{key}_logits.npy")
    else:
        with np.load(PRIMARY / f"{split}_logits.npz") as data:
            np.testing.assert_array_equal(data["state"], states)
            scores = data[key]
    return scores, main["heads"][key]["threshold"]


def analyze():
    main = read(PRIMARY / "scores.json")
    lookup = {(r["group"], r["index"], r["arm"]): r for r in read(INVERSE / "branches.json")}
    result = {}
    for split in ("test", "confirmation", "reconstruction"):
        parts = get_panel(split)
        states = [r["state"] for r in parts]
        truth = np.array(states)[:, 3] >= 0.64
        assert not truth[::2].any() and truth[1::2].all()
        groups = np.array([r["group"] for r in parts[::2]])
        with np.load(AUDIT / f"{split}_audit.npz") as audit:
            np.testing.assert_array_equal(audit["state"], states)
            np.testing.assert_array_equal(audit["group"], groups)
            gaps = audit["conservative_and_exact_gap_floor_area"]
            assert gaps[:, :, 0].min() > 0 and gaps[:, :, 1].min() > 0
            floor = gaps[:, :, 2].max(1) > 1e-12
            differences = audit["changed_pixels_delta8_count_peak_delta"]
            same = differences[:, :, 0].max(1) == 0
            clear = differences[:, :, 1].max(1) >= 4
        masks = {"all": np.ones(len(groups), bool), "floor_visible": floor, "floor_hidden": ~floor,
                 "identical_images": same, "distinct_images": ~same, "clear_image_difference": clear}
        stats = {g: {"pairs": int(mask.sum())} for g, mask in masks.items()}
        hits, overlaps = {}, {}
        for name in NAMES:
            scores, threshold = load_scores(name, split, states, main)
            calls = scores >= threshold
            hits[name] = (calls == truth).reshape(-1, 2)
            by_pair = np.diff(scores.reshape(-1, 2), axis=1).flatten()
            if name in ("trained", "random", "random_7"):
                count = main["reconstruction_correct"][name] if split == "reconstruction" else main["panels"][split]["models"][name]["correct"]
                assert int(hits[name].sum()) == count
            if split == "reconstruction":
                chosen = [lookup[r["group"], i % 2, "through" if calls[i] else "blind"] for i, r in enumerate(parts)]
                for i, path in enumerate(chosen):
                    assert path["target"] == states[i] and path["correct_topology"] == bool(hits[name].flat[i])
                overlaps[name] = np.array([r["bore_iou"] for r in chosen]).reshape(-1, 2)
            for g, mask in masks.items():
                h = hits[name][mask]
                stats[g][name] = dict(correct=int(h.sum()), blind_correct=int(h[:, 0].sum()),
                                      through_correct=int(h[:, 1].sum()),
                                      pair_order_accuracy=float(((by_pair[mask] > 0) + 0.5 * (by_pair[mask] == 0)).mean()))
                if split == "reconstruction":
                    stats[g][name]["bore_iou"] = float(overlaps[name][mask].mean())
        for g, mask in masks.items():
            for trained, baseline in (("trained", "random"), ("rank_trained", "rank_random"), ("zoom_trained", "zoom_random")):
                diff = (hits[trained][mask].mean(1) - hits[baseline][mask].mean(1))
                key = f"{trained}_minus_{baseline}"
                stats[g][key] = {"accuracy": interval(diff)}
                if split == "reconstruction":
                    stats[g][key]["bore_iou"] = interval((overlaps[trained][mask] - overlaps[baseline][mask]).mean(1))
        result[split] = stats
    return result


def report():
    result = analyze()
    (OUT / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    t, c, r = (result[s]["all"] for s in ("test", "confirmation", "reconstruction"))
    dclass = c["trained_minus_random"]["accuracy"]
    diou = r["trained_minus_random"]["bore_iou"]
    branches = read(INVERSE / "branches.json")
    free = [p for p in branches if p["arm"] == "upper_free"]
    through = [p for p in branches if p["arm"] == "through"]
    assert len(free) == 128
    zc = c["zoom_trained_minus_zoom_random"]["accuracy"]
    zr = r["zoom_trained_minus_zoom_random"]["bore_iou"]
    ranked = r["rank_trained_minus_rank_random"]["bore_iou"]
    lines = [
        "# Can two oblique views distinguish a blind bore from a through bore?",
        "",
        f"On independent confirmation, the trained CAD encoder classified **{c['trained']['correct']}/512** holes correctly and the matched untrained encoder classified **{c['random']['correct']}/512**. The paired difference was {100*dclass[0]:+.1f} percentage points (95% interval {100*dclass[1]:+.1f} to {100*dclass[2]:+.1f}). In reconstruction the paired difference in bore IoU was **{diou[0]:+.4f}** ({diou[1]:+.4f} to {diou[2]:+.4f}).",
        "",
        "Both cameras viewed the drilled face of a synthetic single-bore plate. The projected entrance and exit rims were disjoint for every through hole in both views. Each matched pair shared its entrance position and diameter, camera rig, finish, texture and lighting. The classifiers received two RGB images of one individual. Test and confirmation each used 256 fresh pairs, with 64 more pairs, new cameras and new finishes reserved for reconstruction.",
        "",
        "| Frozen encoder and head | Test correct / 512 | Confirmation correct / 512 | Correct final hole type / 128 | Mean reconstructed bore IoU |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, label in NAMES.items():
        lines.append(f"| {label} | {t[name]['correct']} | {c[name]['correct']} | {r[name]['correct']} | {r[name]['bore_iou']:.4f} |")
    lines += [
        f"| Unconstrained CAD search | — | — | {sum(p['correct_topology'] for p in free)} | {np.mean([p['bore_iou'] for p in free]):.4f} |",
        f"| Always choose through | 256 | 256 | {sum(p['correct_topology'] for p in through)} | {np.mean([p['bore_iou'] for p in through]):.4f} |",
        "",
        "The primary head pools grayscale patches over both views; its weights and threshold were fitted separately for each fixed encoder using identical choices. The secondary loss also ranks siblings during training. Every held-out decision, including for this secondary head, was made on an individual part.",
        "",
        f"Adding the pair-ranking loss gave the trained encoder a small numerical lead on both classification panels. It correctly reconstructed {r['rank_trained']['correct'] - r['rank_random']['correct']} more hole types. The bore IoU difference was {ranked[0]:+.4f} (95% interval {ranked[1]:+.4f} to {ranked[2]:+.4f}). The intervals in this report resample matched geometry pairs 8,000 times using the archived individual predictions.",
        "",
        f"A second test used calibrated camera poses and the fixed stock plane to locate the bore via differences between registered views. It magnified that region in both original images. For these crops the trained-minus-untrained difference on confirmation was {100*zc[0]:+.1f} percentage points (95% interval {100*zc[1]:+.1f} to {100*zc[2]:+.1f}). The corresponding bore IoU difference was {zr[0]:+.4f} ({zr[1]:+.4f} to {zr[2]:+.4f}). [Calibrated localization and crop experiment](../exp4_indirect_zoom/REPORT.md)",
        "",
        "Each reconstruction used two observations, one matched stock calibration and 189 candidate renders, totaling 192. Search used the first view to score CAD proposals and the two-view classifier to choose the blind or through search. The simulator supplied calibrated cameras, lighting and material. Native geometry checks verified topology and intersection over union of reconstructed and true bore volumes.",
        "",
        "## How much information reached the camera?",
        "",
        "The floor-visibility test projects the blind floor into the entrance aperture for each camera. Both individuals in a sibling pair are assigned the visibility of its blind member. Identical RGB measurements compare all three channels of every pixel in both native 128 × 128 images.",
        "",
        "| Confirmation subset | Parts | Trained correct | Untrained correct | Trained, calibrated crop | Untrained, calibrated crop |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, label in (("floor_visible", "A camera can see the blind floor"), ("floor_hidden", "Blind floor hidden in both views"), ("identical_images", "Both RGB captures identical across siblings"), ("distinct_images", "At least one pixel differs across siblings"), ("clear_image_difference", "At least four pixels differ by eight channel levels in one view")):
        v = result["confirmation"][key]
        lines.append(f"| {label} | {2*v['pairs']} | {v['trained']['correct']} | {v['random']['correct']} | {v['zoom_trained']['correct']} | {v['zoom_random']['correct']} |")
    idn = result["confirmation"]["identical_images"]["pairs"]
    a = read(OUT / "attribution.json")
    lines += [
        "",
        f"On confirmation, {idn} of the 256 sibling pairs supplied exactly the same two images. Any deterministic individual RGB classifier must miss at least one part in each such pair. This puts the accuracy ceiling for this panel at {(512-idn)/512:.1%}, even if every visually distinct part is classified correctly.",
        "",
        f"In a diagnostic intervention we exchanged only the pixels inside the bore mouth and its two-pixel rim between siblings. Among the {a['trained']['individuals_with_disagreeing_sibling_calls']} individuals whose original trained predictions differed from their sibling's, {a['trained']['hybrid_follows_donor_among_disagreeing']} hybrid predictions followed the donor. Across {a['pairs']} pairs, {a['both_exteriors_identical_pairs']} had identical exterior pixels in both views. This intervention uses known geometry only for attribution.",
        "",
        "![Matched blind and through bores and their pixel differences](../exp4_indirect_panel/pair_visibility.png)",
        "",
        "The first row shows a shallow pair whose blind floor leaves a measurable signal. The second shows a deep pair whose two images agree in both views.",
        "",
        "[Classification and uncertainty](../exp4_indirect_bores/REPORT.md) · [Geometry and visibility audit](../exp4_indirect_panel/REPORT.md) · [Reconstruction and native verification](../exp3_indirect_bores/REPORT.md) · [Locked follow-up protocol](PROTOCOL.md) · [All subgroup scores and paired intervals](summary.json) · [Pixel exchange results](attribution.json)",
    ]
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    report()
