"""Matched bore parts with a floor-hidden first camera and four same-elevation second cameras."""

import numpy as np
from two_view_panel import render as native_render
from two_view_panel import render_stock as native_stock

SPLITS = {
    "fit": (256, 4601003, 2),
    "validation": (96, 4601017, 1),
    "test": (192, 4601039, 1),
    "confirmation": (192, 4601057, 1),
    "reconstruction": (64, 4601069, 1),
}
ACTION_OFFSETS = (45, 135, 225, 315)
# Per rig: initial azimuth, initial elevation, common second-camera elevation.
RIGS = {
    "test": ((29, 15, 37), (118, 17, 39), (211, 18, 38), (304, 16, 36.5)),
    "confirmation": ((46, 16, 38.5), (139, 18, 37.5), (229, 15, 36.5), (322, 17, 39)),
    "reconstruction": (
        (57, 17, 37),
        (149, 14.5, 38.5),
        (235, 18.5, 39),
        (329, 16.5, 36.5),
    ),
}
COLORS = {
    "test": (
        (0.38, 0.51, 0.64),
        (0.70, 0.53, 0.43),
        (0.47, 0.67, 0.58),
        (0.68, 0.60, 0.68),
    ),
    "confirmation": (
        (0.44, 0.42, 0.58),
        (0.72, 0.59, 0.46),
        (0.42, 0.65, 0.69),
        (0.61, 0.67, 0.51),
    ),
    "reconstruction": (
        (0.46, 0.51, 0.62),
        (0.69, 0.49, 0.43),
        (0.50, 0.66, 0.57),
        (0.65, 0.57, 0.70),
    ),
}


def camera(row, view):
    if view == "first":
        return row["first"]
    if isinstance(view, (int, np.integer)) and 0 <= view < len(ACTION_OFFSETS):
        return row["actions"][view]
    raise ValueError(f"Use 'first' or action 0 through 3, got {view!r}")


def _native_rows(rows, view):
    return [{**r, "upper": camera(r, view)} for r in rows]


def render(work, rows, view):
    return native_render(work, _native_rows(rows, view), "upper")


def render_stock(work, rows, view):
    return native_stock(work, _native_rows(rows, view), "upper")


def get_panel(split):
    count, seed, repeats = SPLITS[split]
    rng = np.random.default_rng(seed)
    train = split in ("fit", "validation")
    codes = np.arange(count)
    rng.shuffle(codes)
    geometries = []
    for code in codes:
        block, cell = divmod(int(code), 64)
        rig, rest = divmod(cell, 16)
        color, pattern = divmod(rest, 4)
        deep = (rig + color + pattern + block) % 2
        x, y, r = rng.uniform([-0.7, -0.43, 0.24], [0.7, 0.43, 0.36])
        k = rng.uniform(0.72, 0.87) if deep else rng.uniform(0.55, 0.69)
        d = 2 * r * k * np.tan(np.radians(37.5))
        geometries.append((rig, color, pattern, [x, y, r], d, rng.uniform(0.70, 0.86)))
    rows = []
    for repeat in range(repeats):
        for group, (rig, color, pattern, center, blind, through) in enumerate(
            geometries
        ):
            if train:
                az, el, later = rng.uniform([0, 14, 36], [360, 19, 39])
                finish = rng.uniform(0.32, 0.81, 3).tolist()
            else:
                az, el, later = RIGS[split][rig]
                finish = list(COLORS[split][color])
            # Azimuth-dependent directional contrast is shared by both captures/parts.
            light_az = rng.uniform(0, 2 * np.pi)
            z = rng.uniform(-0.55, 0.55)
            xy = np.sqrt(1 - z * z)
            appearance = {
                "texture": (pattern + repeat) % 4,
                "seed": 650000000
                + list(SPLITS).index(split) * 100000
                + 1000 * repeat
                + group,
                "scale": rng.uniform(0.65, 1.6),
                "strength": rng.uniform(0.16, 0.48),
                "light": [xy * np.cos(light_az), xy * np.sin(light_az), z],
                "ambient": rng.uniform(0.28, 0.65),
            }
            angles = [[(az + a) % 360, later] for a in ACTION_OFFSETS]
            for d in (blind, through):
                rows.append(
                    {
                        "state": [*center, d],
                        "group": group,
                        "first": [az, el],
                        "actions": angles,
                        "finish": finish,
                        "appearance": appearance,
                    }
                )
    return rows
