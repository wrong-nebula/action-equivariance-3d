"""Audit prescribed first/second bore views, continuous floor footprint and RGB signal."""

import json
from pathlib import Path

import numpy as np
from depth_bore_panel import SPLITS, VIEWS, get_panel, render
from matplotlib.path import Path as Path2D
from scipy.ndimage import binary_dilation
from shapely.geometry import Polygon

ROOT = Path(__file__).resolve().parents[1] / "results/exp4_depth_panel"
ANGLE = np.arange(24) * np.pi / 12
RING = np.column_stack((np.cos(ANGLE), np.sin(ANGLE)))
HALF_BOUNDS = np.array([1.65, 1.35, 0.55])
GY, GX = np.indices((128, 128))


def inspect(row, view):
    state = row["state"]
    x, y, r, d = state
    az, el = np.radians(row[view])
    shift = np.array([np.cos(az), np.sin(az)]) / np.tan(el)
    ring = r * RING
    lip = Polygon(ring)
    floor = Polygon(ring + shift * d)
    exit_rim = Polygon(ring + 0.64 * shift)
    xy_area = lip.intersection(floor).area
    exit_area = lip.intersection(exit_rim).area
    assert exit_area == 0 and (xy_area > 0) == (view == "second")
    right = np.array([np.sin(az), -np.cos(az), 0.0])
    fwd = np.array([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), -np.sin(el)])
    screen = np.stack((right, -np.cross(right, fwd)))
    scale = 0.92 * 128 / (2 * (abs(screen) @ HALF_BOUNDS).max())
    points = np.column_stack((ring + [x, y], np.full(24, 0.32)))
    near = 63.5 + scale * (points @ screen.T)
    points[:, 2] -= d
    bottom = 63.5 + scale * (points @ screen.T)
    overlap = Polygon(near).intersection(Polygon(bottom))
    # Independent projection of actual native cutter edges reproduces the
    # ray/rim intersection scaled to screen area at this camera elevation.
    assert np.isclose(overlap.area, xy_area * np.sin(el) * scale**2, atol=1e-7)
    mask = np.zeros((128, 128), bool)
    if overlap.area > 0:
        x0, y0, x1, y1 = overlap.bounds
        ys = slice(max(0, int(np.floor(y0))), min(128, int(np.ceil(y1)) + 1))
        xs = slice(max(0, int(np.floor(x0))), min(128, int(np.ceil(x1)) + 1))
        pp = np.stack((GX[ys, xs], GY[ys, xs]), axis=-1)
        mask[ys, xs] = (
            Path2D(np.asarray(overlap.exterior.coords))
            .contains_points(pp.reshape(-1, 2))
            .reshape(pp.shape[:2])
        )
    return [
        xy_area,
        overlap.area,
        mask.sum(),
        lip.distance(floor),
        lip.distance(exit_rim),
    ], mask


def audit(split, seen, out):
    rows = get_panel(split)
    blind = rows[::2]
    n = len(blind)
    seen_groups = set()
    for l, r in zip(blind, rows[1::2], strict=True):
        assert (
            l["state"][:3] == r["state"][:3] and l["state"][3] < 0.64 <= r["state"][3]
        )
        assert all(l[k] == r[k] for k in l if k != "state")
        seen_groups.add(tuple(l["state"][:3]))
    assert seen.isdisjoint(seen_groups) and len(seen_groups) == SPLITS[split][0]
    seen.update(seen_groups)
    geometric = np.empty((n, 2, 5))
    changes = np.empty((n, 2, 6), np.int32)
    for j, view in enumerate(VIEWS):
        for i in range(0, len(rows), 24):
            batch = rows[i : i + 24]
            frames = render(None, batch, view)
            assert (
                frames.shape == (len(batch), 128, 128, 3) and frames.dtype == np.uint8
            )
            delta = abs(frames[::2].astype(np.int16) - frames[1::2]).max(-1)
            for k, (bb, diff) in enumerate(zip(batch[::2], delta, strict=True)):
                measures, mask = inspect(bb, view)
                pos = i // 2 + k
                geometric[pos, j] = measures
                strong = diff >= 8
                changes[pos, j] = [
                    (diff > 0).sum(),
                    strong.sum(),
                    diff.max(),
                    (mask & strong).sum(),
                    (
                        binary_dilation(mask, structure=np.ones((3, 3), bool)) & strong
                    ).sum(),
                    diff.sum(),
                ]
    states = np.array([r["state"] for r in rows])
    depth = states[::2, 3]
    radius = states[::2, 2]
    groups = np.array([r["group"] for r in blind])
    np.savez_compressed(
        out / f"{split}_audit.npz",
        state=states,
        group=groups,
        physical_depth=np.minimum(states[:, 3], 0.64),
        camera=np.array([[r[k] for k in VIEWS] for r in blind]),
        geometry=geometric,
        observability=changes,
    )
    area = geometric[:, 1, 1]
    strata = {
        "all": np.ones(n, bool),
        "under_16_px2": area < 16,
        "16_to_64_px2": (area >= 16) & (area < 64),
        "at_least_64_px2": area >= 64,
    }
    for q in range(4):
        lo = 0.25 + q * 0.05
        strata[f"depth_quartile_{q + 1}"] = (depth >= lo) & (depth < lo + 0.05)
    outstrata = {}
    for name, sel in strata.items():
        nn = int(sel.sum())
        s = changes[sel, 1]
        outstrata[name] = {
            "pairs": nn,
            "second_identical": int((s[:, 0] == 0).sum()),
            "second_strong": int((s[:, 1] >= 4).sum()),
            "median_projected_floor_area": float(np.median(area[sel])) if nn else None,
            "median_changed_pixels_delta8": float(np.median(s[:, 1])) if nn else None,
            "total_changed_pixels_delta8": int(s[:, 1].sum()),
            "strong_pixels_on_floor": int(s[:, 3].sum()),
            "strong_pixels_within_one_pixel_of_floor": int(s[:, 4].sum()),
        }
    # Crossed continuous design check. One appearance per group suffices here.
    _, unique = np.unique(groups, return_index=True)
    bands = np.column_stack(
        (
            np.floor((radius[unique] - 0.295) / 0.015),
            np.floor((depth[unique] - 0.25) / 0.05),
        )
    ).astype(int)
    cells = np.bincount(4 * bands[:, 0] + bands[:, 1], minlength=16)
    assert np.all(cells == len(unique) // 16)
    angles = {}
    for j, view in enumerate(VIEWS):
        angles[view] = {
            "exact_ties": int((changes[:, j, 0] == 0).sum()),
            "strong": int((changes[:, j, 1] >= 4).sum()),
            "max_channel_delta": int(changes[:, j, 2].max()),
            "exit_gap_min": float(geometric[:, j, 4].min()),
        }
    r = {
        "unique_groups": len(seen_groups),
        "paired_camera_draws": n,
        "radius_depth_pearson": float(np.corrcoef(radius[unique], depth[unique])[0, 1]),
        "group_count_each_radius_by_depth_cell": int(cells[0]),
        "first_floor_gap_min": float(geometric[:, 0, 3].min()),
        "second_floor_visible_everywhere": bool((area > 0).all()),
        "floor_area_px2_min_median_max": np.quantile(area, [0, 0.5, 1]).tolist(),
        "sampled_floor_pixels_min_median_max": np.quantile(
            geometric[:, 1, 2], [0, 0.5, 1]
        ).tolist(),
        "under_8_projected_px2": int((area < 8).sum()),
        "both_exact_ties": int((changes[:, :, 0] == 0).all(1).sum()),
        "per_view": angles,
        "strata": outstrata,
    }
    print(split, angles, "area", r["floor_area_px2_min_median_max"], flush=True)
    return r


def run():
    ROOT.mkdir(parents=True, exist_ok=True)
    seen = set()
    data = {s: audit(s, seen, ROOT) for s in SPLITS}
    (ROOT / "audit.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    run()
