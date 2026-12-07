"""Classify bore topology from enclosed RGB regions without stock or camera calibration."""

import argparse
import json
from pathlib import Path

import numpy as np
from two_view_panel import SPLITS, generate_panel, panel, render

CONFIRM_RIGS = (
    ((9, 26), (161, -28)),
    ((96, 47), (213, -52)),
    ((184, 59), (305, -64)),
    ((279, 74), (30, -76)),
)
CONFIRM_COLORS = (
    (0.43, 0.37, 0.52),
    (0.71, 0.58, 0.39),
    (0.44, 0.71, 0.57),
    (0.66, 0.69, 0.78),
)
CONFIRM_SEED = 61208239


def measurements(image):
    from scipy.ndimage import binary_fill_holes

    # Pack RGB to find uniform connected surfaces independently of their hue.
    a = image.astype(np.uint32)
    colors = (a[:, :, 0] << 16) | (a[:, :, 1] << 8) | a[:, :, 2]
    border = np.unique(np.r_[colors[:, 0], colors[:, -1], colors[0], colors[-1]])
    values, counts = np.unique(colors, return_counts=True)
    interior = ~np.isin(values, border)
    values = values[interior][np.argsort(-counts[interior], kind="stable")[:3]]
    background = (colors == colors[:, :1]) | (colors == colors[:, -1:])
    areas, clear = [], []
    for color in values:
        mask = colors == color
        missing = binary_fill_holes(mask) & ~mask
        areas.append(missing.sum())
        clear.append(np.count_nonzero(missing & background))
    return [max(areas, default=0), max(clear, default=0)]


def extract(rows):
    views = {}
    for view in ("upper", "lower"):
        features = []
        for i in range(0, len(rows), 24):
            features.extend(
                measurements(im) for im in render(None, rows[i : i + 24], view)
            )
        views[view] = np.asarray(features)
    views["both"] = np.column_stack([views["upper"], views["lower"]])
    return views


def labels(rows):
    return np.asarray([r["state"][3] >= 0.64 for r in rows])


def run(out):
    from sklearn.tree import DecisionTreeClassifier, export_text

    rows = {s: panel(s) for s in SPLITS}
    rows["confirmation"] = generate_panel(
        256, CONFIRM_SEED, CONFIRM_RIGS, CONFIRM_COLORS
    )
    seen = set()
    for trial in rows.values():
        geometry = {tuple(r["state"][:3]) for r in trial}
        assert len(geometry) == len(trial) // 2 and seen.isdisjoint(geometry)
        seen.update(geometry)
    feats = {s: extract(v) for s, v in rows.items()}
    calls = {s: [] for s in rows}
    scores, rules = {}, {}
    for view in ("upper", "lower", "both"):
        best, best_count = None, -1
        for depth in (1, 2, 3, 4):
            clf = DecisionTreeClassifier(
                max_depth=depth, min_samples_leaf=4, random_state=10
            )
            clf.fit(feats["fit"][view], labels(rows["fit"]))
            count = (
                clf.predict(feats["validation"][view]) == labels(rows["validation"])
            ).sum()
            if count > best_count:
                best, best_count = clf, count
        rules[view] = export_text(best)
        for s, split_rows in rows.items():
            pred = best.predict(feats[s][view])
            if not calls[s]:
                calls[s] = [
                    {"state": r["state"], "group": r["group"]} for r in split_rows
                ]
            for record, q in zip(calls[s], pred, strict=True):
                record[view] = bool(q)
            gt = labels(split_rows)
            scores.setdefault(s, {})[view] = {
                "n": len(gt),
                "correct": int((pred == gt).sum()),
                "blind_correct": int((~pred & ~gt).sum()),
                "through_correct": int((pred & gt).sum()),
            }
    for s in ("test", "confirmation", "reconstruction"):
        gt = labels(rows[s])
        pairs = (
            np.array(
                [
                    int(r["both"] == y) - int(r["upper"] == y)
                    for r, y in zip(calls[s], gt, strict=True)
                ]
            )
            .reshape(-1, 2)
            .mean(1)
        )
        boot = np.random.default_rng(981).choice(pairs, (3000, len(pairs))).mean(1)
        scores[s]["both_minus_upper"] = {
            "delta": float(pairs.mean()),
            "ci95": np.quantile(boot, [0.025, 0.975]).tolist(),
        }
        (out / f"{s}_calls.json").write_text(
            json.dumps(calls[s], separators=(",", ":")) + "\n"
        )
    (out / "scores.json").write_text(
        json.dumps({"scores": scores, "rules": rules}, indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    run(p.parse_args().out)
