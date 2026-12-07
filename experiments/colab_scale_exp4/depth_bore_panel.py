"""Prescribed two-camera views of continuous, independently varied blind depths and radii."""

import numpy as np
from two_view_panel import render as native_render
from two_view_panel import render_stock as native_stock

SPLITS = {
    "fit": (384, 6403301, 2),
    "validation": (128, 6403319, 1),
    "test": (192, 6403337, 1),
    "confirmation": (192, 6403351, 1),
    "reconstruction": (64, 6403369, 1),
}
VIEWS = ("first", "second")
# The two poses are fixed by rig assignment before observing a part.
RIGS = {
    "test": (
        ((32, 13.5), (161, 38.3)),
        ((128, 16.5), (245, 39.2)),
        ((218, 15), (329, 40.6)),
        ((305, 17), (82, 38.8)),
    ),
    "confirmation": (
        ((49, 16), (177, 39.4)),
        ((142, 13), (269, 40.5)),
        ((231, 17), (348, 38.5)),
        ((324, 14.5), (92, 39.9)),
    ),
    "reconstruction": (
        ((62, 14), (186, 38.9)),
        ((155, 16.5), (273, 40.6)),
        ((241, 13.5), (356, 39.5)),
        ((335, 16), (102, 38.4)),
    ),
}
COLORS = {
    "test": (
        (0.41, 0.48, 0.66),
        (0.74, 0.54, 0.43),
        (0.47, 0.68, 0.58),
        (0.68, 0.61, 0.68),
    ),
    "confirmation": (
        (0.44, 0.45, 0.56),
        (0.68, 0.58, 0.44),
        (0.42, 0.64, 0.67),
        (0.65, 0.64, 0.54),
    ),
    "reconstruction": (
        (0.45, 0.47, 0.61),
        (0.69, 0.55, 0.42),
        (0.46, 0.65, 0.58),
        (0.67, 0.60, 0.66),
    ),
}


def _observations(rows, view):
    if view not in VIEWS:
        raise ValueError(f"Use one of {VIEWS}, got {view!r}")
    return [{**r, "upper": r[view]} for r in rows]


def render(work, rows, view):
    return native_render(work, _observations(rows, view), "upper")


def render_stock(work, rows, view):
    return native_stock(work, _observations(rows, view), "upper")


def get_panel(split):
    count, seed, repeats = SPLITS[split]
    rng = np.random.default_rng(seed)
    # Balance all radius × blind-depth cells, independently of rig/color/pattern.
    design = rng.permutation(np.arange(count) % 16)
    nuisance = rng.permutation(np.arange(count) % 64)
    groups = []
    for cell, setting in zip(design, nuisance, strict=True):
        radius_band, depth_band = divmod(int(cell), 4)
        radius = 0.295 + 0.015 * (radius_band + rng.random())
        blind = 0.25 + 0.05 * (depth_band + rng.random())
        x, y = rng.uniform([-0.70, -0.43], [0.70, 0.43])
        rig, rem = divmod(int(setting), 16)
        color, pattern = divmod(rem, 4)
        groups.append(
            (rig, color, pattern, [x, y, radius], blind, rng.uniform(0.70, 0.86))
        )
    rows = []
    for repeat in range(repeats):
        for i, (rig, color, pattern, common, blind, through) in enumerate(groups):
            if split in ("fit", "validation"):
                az = rng.uniform(0, 360)
                first = [az, rng.uniform(12.5, 17.5)]
                second = [(az + rng.uniform(85, 155)) % 360, rng.uniform(38.0, 41.0)]
                finish = rng.uniform(0.32, 0.81, 3).tolist()
            else:
                first, second = RIGS[split][rig]
                finish = list(COLORS[split][color])
            light_az = rng.uniform(0, 2 * np.pi)
            z = rng.uniform(-0.8, 0.8)
            xy = np.sqrt(1 - z * z)
            appearance = {
                "texture": (pattern + repeat) % 4,
                "seed": 740000000
                + list(SPLITS).index(split) * 100000
                + repeat * 1000
                + i,
                "scale": rng.uniform(0.65, 1.6),
                "strength": rng.uniform(0.16, 0.48),
                "light": [xy * np.cos(light_az), xy * np.sin(light_az), z],
                "ambient": rng.uniform(0.28, 0.65),
            }
            for depth in (blind, through):
                rows.append(
                    {
                        "state": [*common, depth],
                        "group": i,
                        "first": list(first),
                        "second": list(second),
                        "finish": finish,
                        "appearance": appearance,
                    }
                )
    return rows
