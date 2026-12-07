"""Classify a single drilled plate using its RGB change from registered, uncut stock."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
from two_view_panel import panel, render, render_stock

SPLITS = ("fit", "validation", "test")
VIEWS = ("upper", "lower")
MEASURES = (
    "exposed_background_pixels",
    "changed_pixels",
    "exposed_background_fraction",
)


def measure(rgb, stock):
    """The stock's outer image column samples the same studio gradient at each row."""
    part = np.asarray(rgb).astype(np.int16)
    template = np.asarray(stock).astype(np.int16)
    if part.shape != template.shape or part.shape[1:] != (128, 128, 3):
        raise ValueError(
            f"Incompatible part and stock images {part.shape}, {template.shape}"
        )
    backdrop = template[:, :, :1]
    if not np.array_equal(backdrop, template[:, :, -1:]):
        raise ValueError(
            "Stock fills an image edge, so its background cannot be estimated"
        )
    changed = np.abs(part - template).max(-1) >= 8
    backdrop_match = np.abs(part - backdrop).max(-1) <= 3
    area = changed.sum((1, 2))
    exposed = (changed & backdrop_match).sum((1, 2))
    return np.column_stack((exposed, area, exposed / np.maximum(area, 1)))


def extract(work, split):
    rows = panel(split)
    groups = np.array([r["group"] for r in rows])
    y = np.array([r["state"][3] >= 0.64 for r in rows])
    gids, idx, cnt = np.unique(groups, return_inverse=True, return_counts=True)
    if not np.all(cnt == 2) or not np.all(np.bincount(idx, weights=y) == 1):
        raise ValueError(f"Unpaired geometry groups in {split}")
    measurements = {}
    for view in VIEWS:
        blocks = []
        for start in range(0, len(rows), 24):
            chunk = rows[start : start + 24]
            part = render(work, chunk, view)
            stock = render_stock(work, chunk, view)
            blocks.append(measure(part, stock))
        measurements[view] = np.concatenate(blocks)
    print(
        f"{split}: measured {len(rows)} images per view on {len(gids)} groups",
        flush=True,
    )
    return groups, y, measurements


def fit_threshold(values, y):
    # Only data values at which the classification can change are evaluated.
    levels = np.unique(values)
    thresholds = np.r_[
        np.nextafter(levels[0], -np.inf),
        levels[:-1] + np.diff(levels) / 2,
        np.nextafter(levels[-1], np.inf),
    ]
    accuracy = np.mean((values[:, None] >= thresholds[None, :]) == y[:, None], axis=0)
    return float(thresholds[np.argmax(accuracy)])


def decision(x, rule):
    return x[:, MEASURES.index(rule["measure"])] >= rule["threshold"]


def choose_rules(data):
    _, y, train = data["fit"]
    _, vy, validation = data["validation"]
    rules = {}
    decisions = []
    for view in VIEWS:
        candidates = [
            {"measure": m, "threshold": fit_threshold(train[view][:, i], y)}
            for i, m in enumerate(MEASURES)
        ]
        acc = [np.mean(decision(validation[view], c) == vy) for c in candidates]
        winner = candidates[np.argmax(acc)]
        decisions.append(decision(validation[view], winner))
        rules[view] = {**winner, "validation_accuracy": max(acc)}
    # Prefer corroboration when OR and AND tie on the validation set.
    upper, lower = decisions
    fusion = {"and": upper & lower, "or": upper | lower}
    chosen = max(fusion, key=lambda k: np.mean(fusion[k] == vy))
    rules["both"] = {
        "fusion": chosen,
        "validation_accuracy": np.mean(fusion[chosen] == vy),
    }
    return rules


def metrics(y, p, group, draws):
    masks = {"accuracy": np.ones_like(y), "through_recall": y, "blind_recall": ~y}
    out = {}
    for key, mask in masks.items():
        correct = np.bincount(group[mask], weights=(y[mask] == p[mask]))
        count = np.bincount(group[mask])
        proportions = correct[draws].sum(1) / count[draws].sum(1)
        out[key] = float(correct.sum() / count.sum())
        out[key + "_ci95"] = np.quantile(proportions, [0.025, 0.975]).tolist()
    out["through_detected"] = int((p & y).sum())
    out["blind_correct"] = int((~p & ~y).sum())
    return out


def classify(x, rules):
    pred = {view: decision(x[view], rules[view]) for view in VIEWS}
    pred["both"] = (
        pred["upper"] & pred["lower"]
        if rules["both"]["fusion"] == "and"
        else pred["upper"] | pred["lower"]
    )
    return pred


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        data = {s: extract(work, s) for s in SPLITS[:2]}
        rules = choose_rules(data)
        # Fix the calibration and fusion before rendering any test cases.
        groups, y, x = extract(work, "test")
        _, _, reconstruction = extract(work, "reconstruction")
        calls = classify(reconstruction, rules)
        # CAD state and group are join keys for the downstream evaluator only.
        reconstruction_rows = [
            {
                "state": row["state"],
                "group": row["group"],
                **{view: bool(calls[view][i]) for view in (*VIEWS, "both")},
            }
            for i, row in enumerate(panel("reconstruction"))
        ]
        (out / "reconstruction_calls.json").write_text(
            json.dumps(reconstruction_rows, separators=(",", ":")) + "\n"
        )
    ids, group = np.unique(groups, return_inverse=True)
    draws = np.random.default_rng(85174).integers(len(ids), size=(3000, len(ids)))
    pred = classify(x, rules)
    scores = {v: metrics(y, p, group, draws) for v, p in pred.items()}
    summary = {
        "fit_pairs": int(len(data["fit"][1]) // 2),
        "validation_pairs": int(len(data["validation"][1]) // 2),
        "test_pairs": len(ids),
        "test_individual_parts": len(y),
        "measures": list(MEASURES),
        "rules": rules,
        "metrics": scores,
    }
    (out / "scores.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    np.savez_compressed(
        out / "test_decisions.npz",
        group=groups,
        labels=y,
        **{v + "_measures": a for v, a in x.items()},
        **{v + "_decision": a for v, a in pred.items()},
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    run(parser.parse_args().out)
