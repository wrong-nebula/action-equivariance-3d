"""Independent geometry, radiometry and counterfactual utility audit of a fixed camera menu."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from active_bore_panel import ACTION_OFFSETS, SPLITS, camera, get_panel, render
from shapely.geometry import Polygon

VIEWS = ("first", *range(len(ACTION_OFFSETS)))
ANGLE = np.arange(24) * 2 * np.pi / 24
RING = np.stack((np.cos(ANGLE), np.sin(ANGLE)), axis=1)
OUT = Path(__file__).resolve().parents[1] / "results/exp4_active_panel"


def project(row, view):
    az, el = np.radians(camera(row, view))
    radius, depth = row["state"][2:]
    ring = radius * RING
    lip = Polygon(ring)
    delta = np.array([np.cos(az), np.sin(az)]) / np.tan(el)
    far = Polygon(ring + 0.64 * delta)
    floor = Polygon(ring + depth * delta)
    floor_area = lip.intersection(floor).area
    far_area = lip.intersection(far).area
    assert far_area == 0
    floor_clear = lip.distance(floor)
    exit_clear = lip.distance(far)
    if view == "first":
        assert floor_clear > 0 and floor_area == 0
    else:
        assert floor_clear == 0 and floor_area > 0
    return floor_clear, exit_clear, floor_area, far_area


def audit(split, seen, out):
    rows = get_panel(split)
    n = len(rows) // 2
    shapes = set()
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        assert (
            a["state"][:3] == b["state"][:3] and a["state"][3] < 0.64 <= b["state"][3]
        )
        assert all(a[k] == b[k] for k in a if k != "state")
        assert len({float(e) for _, e in a["actions"]}) == 1
        assert all(
            np.isclose((camera(a, j)[0] - a["first"][0]) % 360, offset)
            for j, offset in enumerate(ACTION_OFFSETS)
        )
        shapes.add(tuple(a["state"][:3]))
    assert len(shapes) == SPLITS[split][0] and seen.isdisjoint(shapes)
    seen.update(shapes)
    geometry = np.array([[project(r, v) for v in VIEWS] for r in rows[::2]])
    counts = np.zeros((n, len(VIEWS), 4), dtype=np.int32)
    for j, v in enumerate(VIEWS):
        for start in range(0, len(rows), 24):
            chunk = rows[start : start + 24]
            rgb = render(None, chunk, v)
            assert rgb.shape == (len(chunk), 128, 128, 3) and rgb.dtype == np.uint8
            d = np.abs(rgb[1::2].astype(np.int16) - rgb[::2]).max(-1)
            counts[start // 2 : (start + len(chunk)) // 2, j] = np.column_stack(
                (
                    (d > 0).sum((1, 2)),
                    (d >= 8).sum((1, 2)),
                    d.max((1, 2)),
                    (d - 2).clip(0).sum((1, 2)),
                )
            )
    utility = counts[:, 1:, 3]
    common = {
        "group": np.array([r["group"] for r in rows[::2]]),
        "state": np.array([r["state"] for r in rows]),
        "utility": utility,
    }
    np.savez_compressed(
        out / f"{split}_audit.npz", **common, geometry=geometry, observability=counts
    )
    if split in ("fit", "validation"):
        np.savez_compressed(out / f"{split}_utilities.npz", **common)
    strong = counts[:, :, 1] >= 4
    ties = counts[:, :, 0] == 0
    with np.errstate(divide="ignore", invalid="ignore"):
        best = utility.max(1, keepdims=True)
        ranks = (utility == best) / np.sum(utility == best, axis=1, keepdims=True)
        relative = utility[best[:, 0] > 0] / best[best[:, 0] > 0]
    return {
        "unique_groups": len(shapes),
        "pair_appearances": n,
        "native_size": [128, 128, 3],
        "min_first_floor_gap": geometry[:, 0, 0].min(),
        "min_first_exit_gap": geometry[:, 0, 1].min(),
        "min_second_exit_gap": geometry[:, 1:, 1].min(),
        "min_second_visible_floor_area_xy": geometry[:, 1:, 2].min(),
        "first_identical": int(ties[:, 0].sum()),
        "first_strong": int(strong[:, 0].sum()),
        "first_max_changed_pixels": int(counts[:, 0, 0].max()),
        "first_max_channel_delta": int(counts[:, 0, 2].max()),
        "second_identical_by_action": ties[:, 1:].sum(0).tolist(),
        "second_strong_by_action": strong[:, 1:].sum(0).tolist(),
        "any_strong_second": int(strong[:, 1:].any(1).sum()),
        "all_strong_second": int(strong[:, 1:].all(1).sum()),
        "mean_utility_by_action": utility.mean(0).tolist(),
        "expected_random_utility": utility.mean(),
        "mean_oracle_utility": best.mean(),
        "ties_for_best": int(((utility == best).sum(1) > 1).sum()),
        "oracle_action_share_ties_split": ranks.mean(0).tolist(),
        "average_random_fraction_of_oracle": relative.mean(),
        "nonzero_oracles": len(relative),
        "row_sha256": hashlib.sha256(
            json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
    }


def numerical_controls(out):
    # Presentation order is not an input. The two overtravel depths have the
    # same effective solid, so any remaining RGB difference is a raster residual.
    rows = get_panel("confirmation")[:48]
    take = rows[1::2]
    rng = np.random.default_rng(15973)
    result = {}
    for v in VIEWS:
        perm = rng.permutation(24)
        batch = rows[:24]
        original = render(None, batch, v)
        reordered = render(None, [batch[i] for i in perm], v)
        assert np.array_equal(original, reordered[np.argsort(perm)])
        a, b = [
            render(None, [{**r, "state": [*r["state"][:3], d]} for r in take], v)
            for d in (0.71, 0.85)
        ]
        delta = np.abs(a.astype(np.int16) - b).max(-1)
        weak = (delta > 0).sum((1, 2))
        result[str(v)] = {
            "shuffled_batch_byte_identical": True,
            "through_depth_cases": len(take),
            "identical_at_both_overtravel_depths": int((weak == 0).sum()),
            "max_changed_pixels": int(weak.max()),
            "max_channel_delta": int(delta.max()),
            "strong_cases": int(((delta >= 8).sum((1, 2)) >= 4).sum()),
        }
    (out / "numerical_controls.json").write_text(json.dumps(result, indent=2) + "\n")


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    seen = set()
    results = {}
    for split in SPLITS:
        results[split] = audit(split, seen, out)
        print(
            split,
            results[split]["pair_appearances"],
            results[split]["expected_random_utility"],
            results[split]["mean_oracle_utility"],
            "complete",
            flush=True,
        )
    fixed = int(np.argmax(results["fit"]["mean_utility_by_action"]))
    for split, m in results.items():
        values = np.load(out / f"{split}_audit.npz")["utility"]
        maxima = values.max(1)
        m["fit_selected_fixed_action"] = fixed
        m["fixed_utility"] = values[:, fixed].mean()
        m["fixed_exactly_oracle"] = int((values[:, fixed] == maxima).sum())
        m["oracle_lower_than_1_25_times_fixed"] = int(
            (maxima < 1.25 * values[:, fixed]).sum()
        )
    numerical_controls(out)
    (out / "audit.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    run(p.parse_args().out)
