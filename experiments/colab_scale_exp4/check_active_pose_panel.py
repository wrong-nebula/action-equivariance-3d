"""Validate world-frame rendering, geometric action choice, and RGB observability for tilted parts."""

import json
from itertools import product
from pathlib import Path

import numpy as np
from active_pose_bore_panel import (
    NATIVE_HALF,
    SPLITS,
    WORLD_HALF,
    _direction,
    _rotation,
    _scale,
    _screen,
    camera,
    floor_areas,
    geometry,
    get_panel,
    render,
    render_stock,
)
from matplotlib.path import Path as PolyPath
from scipy.spatial import ConvexHull

OUT = Path(__file__).resolve().parents[1] / "results/exp4_active_pose_panel"
VIEWS = ("first", 0, 1, 2, 3)
Y, X = np.indices((128, 128))
PIXELS = np.stack((X, Y), axis=-1).reshape(-1, 2)
PLATE = np.array(list(product((-1.3, 1.3), (-1.0, 1.0), (-0.32, 0.32))))


def transforms(out):
    # Independent physical reference: rotate each of the eight stock vertices in
    # world space, project their convex hull, and compare with RGB occupancy.
    rows = get_panel("confirmation")[::16]
    ious = []
    error = []
    background = []
    light_errors = []
    fixation = []
    for view in VIEWS:
        stock = render_stock(None, rows, view)
        identical = render_stock(
            None, [{**r, "state": [0, 0, 0.24, 0.3]} for r in rows], view
        )
        assert np.array_equal(stock, identical)
        for row, frame in zip(rows, stock, strict=True):
            rot = _rotation(row["_pose"])
            assert np.allclose(rot.T @ rot, np.eye(3)) and np.isclose(
                np.linalg.det(rot), 1.0
            )
            dw = _direction(camera(row, view))
            dl = rot.T @ dw
            bw, bl = _screen(dw), _screen(dl)
            sw, sl = _scale(bw, WORLD_HALF), _scale(bl, NATIVE_HALF)
            world = PLATE @ rot.T
            coords = 63.5 + sw * (world @ bw.T)
            native = 63.5 + sl * (PLATE @ bl.T)
            mapping = sl / sw * (bl @ rot.T @ bw.T)
            error.append(abs((coords - 63.5) @ mapping.T + 63.5 - native).max())
            fixation.append(abs((np.array([63.5, 63.5]) - 63.5) @ mapping.T).max())
            hull = ConvexHull(coords)
            mask = (
                PolyPath(coords[hull.vertices])
                .contains_points(PIXELS)
                .reshape(128, 128)
            )
            fg = np.max(abs(frame.astype(np.int16) - frame[:, :1]), axis=2) > 15
            ious.append((fg & mask).sum() / (fg | mask).sum())
            sky = frame[:, :1]
            background.append(np.array_equal(frame[:, -1:], sky))
            # Independently check that transforming the light does not rotate its
            # world direction relative to the physical, rotated stock normal.
            light = np.array(row["appearance"]["light"])
            for normal in np.eye(3):
                light_errors.append(
                    abs((rot @ normal) @ light - normal @ (rot.T @ light))
                )
    assert (
        min(ious) > 0.94
        and max(error) < 1e-10
        and all(background)
        and max(light_errors) < 1e-12
    )
    result = {
        "stocks": len(ious),
        "min_silhouette_iou": min(ious),
        "mean_silhouette_iou": np.mean(ious),
        "max_world_to_native_vertex_discrepancy_px": max(error),
        "max_fixation_error_px": max(fixation),
        "max_world_light_dot_error": max(light_errors),
        "unchanged_left_right_background": all(background),
        "stock_invariant_to_state": True,
    }
    (out / "transform_checks.json").write_text(json.dumps(result, indent=2) + "\n")


def collect(split, out, seen):
    rows = get_panel(split)
    blind = rows[::2]
    n = len(blind)
    shapes = set()
    for a, b in zip(blind, rows[1::2], strict=True):
        assert (
            a["state"][:3] == b["state"][:3] and a["state"][3] < 0.64 <= b["state"][3]
        )
        assert all(a[k] == b[k] for k in a if k != "state")
        assert len({el for _, el in a["actions"]}) == 1
        shapes.add(tuple(a["state"][:3]))
    assert seen.isdisjoint(shapes) and len(shapes) == SPLITS[split][0]
    seen.update(shapes)
    area = floor_areas(blind)
    assert (area.max(1) > 0).all() and (area.min(1) == 0).all()
    world_pose = np.array([r["_pose"] for r in blind])
    obs = np.empty((n, 5, 4), np.int32)
    gm = np.empty((n, 5, 5))
    for j, view in enumerate(VIEWS):
        for i, r in enumerate(blind):
            m = geometry(r, view)
            gm[i, j] = [
                m[k]
                for k in (
                    "floor_area",
                    "floor_gap",
                    "exit_area",
                    "exit_gap",
                    "local_elevation",
                )
            ]
        for start in range(0, len(rows), 24):
            chunk = rows[start : start + 24]
            img = render(None, chunk, view)
            assert img.shape == (len(chunk), 128, 128, 3)
            diff = abs(img[::2].astype(np.int16) - img[1::2]).max(-1)
            obs[start // 2 : (start + len(chunk)) // 2, j] = np.column_stack(
                (
                    (diff > 0).sum((1, 2)),
                    (diff >= 8).sum((1, 2)),
                    diff.max((1, 2)),
                    (diff - 2).clip(0).sum((1, 2)),
                )
            )
    assert (
        (gm[:, 0, 0] == 0).all()
        and (gm[:, :, 2] == 0).all()
        and (gm[:, :, 3] > 0).all()
    )
    np.testing.assert_array_equal(area, gm[:, 1:, 0])
    outarrays = {
        "group": np.array([r["group"] for r in blind]),
        "state": np.array([r["state"] for r in rows]),
        "floor_area": area,
        "geometry": gm,
        "observability": obs,
        "utility": obs[:, 1:, 3],
        "pose_evaluator_only": world_pose,
    }
    np.savez_compressed(out / f"{split}_audit.npz", **outarrays)
    if split in ("fit", "validation"):
        np.savez_compressed(
            out / f"{split}_teachers.npz",
            group=outarrays["group"],
            state=outarrays["state"],
            floor_area=area,
            utility=obs[:, 1:, 3],
        )
    visible = area > 0
    strong = obs[:, :, 1] >= 4
    utility = obs[:, 1:, 3]
    best_area = area.argmax(1)
    best_rgb = utility.argmax(1)
    index = np.arange(n)
    results = {
        "independent_pairs": len(shapes),
        "pair_appearances": n,
        "min_first_floor_gap": gm[:, 0, 1].min(),
        "min_exit_gap_all_cameras": gm[:, :, 3].min(),
        "first_exact_rgb_ties": int((obs[:, 0, 0] == 0).sum()),
        "first_strong_changes": int(strong[:, 0].sum()),
        "first_highest_channel_delta": int(obs[:, 0, 2].max()),
        "geometric_best_counts": np.bincount(best_area, minlength=4).tolist(),
        "visible_counts_per_action": visible.sum(0).tolist(),
        "visible_action_count_histogram": np.bincount(
            visible.sum(1), minlength=5
        ).tolist(),
        "mean_area_per_action": area.mean(0).tolist(),
        "mean_random_area": area.mean(),
        "mean_oracle_area": area.max(1).mean(),
        "mean_random_exposure": visible.mean(),
        "any_visible": int(visible.any(1).sum()),
        "any_strong_second": int(strong[:, 1:].any(1).sum()),
        "strong_changes_among_geometrically_hidden_seconds": int(
            (strong[:, 1:] & ~visible).sum()
        ),
        "geometrically_hidden_seconds": int((~visible).sum()),
        "strong_changes_at_max_area": int(strong[index, 1 + best_area].sum()),
        "mean_random_utility": utility.mean(),
        "mean_rgb_oracle_utility": utility.max(1).mean(),
        "mean_utility_at_max_area": utility[index, best_area].mean(),
        "rgb_and_geometric_best_match": int((best_area == best_rgb).sum()),
    }
    return results


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    seen = set()
    summ = {}
    for split in SPLITS:
        summ[split] = collect(split, out, seen)
        print(
            split,
            summ[split]["visible_action_count_histogram"],
            summ[split]["first_strong_changes"],
            summ[split]["geometric_best_counts"],
            flush=True,
        )
    best = int(np.argmax(summ["fit"]["mean_area_per_action"]))
    for split, row in summ.items():
        with np.load(out / f"{split}_audit.npz") as data:
            area = data["floor_area"]
            row.update(
                {
                    "fit_selected_fixed_action": best,
                    "visible_fit_fixed": int((area[:, best] > 0).sum()),
                    "exactly_best_fit_fixed": int((area.argmax(1) == best).sum()),
                }
            )
    (out / "audit.json").write_text(json.dumps(summ, indent=2, allow_nan=False) + "\n")
    transforms(out)


if __name__ == "__main__":
    run(OUT)
