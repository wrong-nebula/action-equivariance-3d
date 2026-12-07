"""Individually matched parts with world-space patterns and a movable directional light."""

import numpy as np
from two_view_panel import generate_panel, render, render_stock

__all__ = ["SPLITS", "TEXTURES", "get_panel", "render", "render_stock"]

TEXTURES = ("brushed", "mottled", "banded", "crosshatched")
RIGS = (
    ((23, 33), (159, -41)),
    ((113, 48), (252, -59)),
    ((214, 66), (340, -71)),
    ((294, 77), (67, -47)),
)
CONFIRM_RIGS = (
    ((38, 23), (169, -32)),
    ((151, 52), (282, -54)),
    ((235, 63), (15, -73)),
    ((328, 80), (93, -51)),
)
COLORS = (
    (0.39, 0.49, 0.51),
    (0.72, 0.49, 0.43),
    (0.47, 0.65, 0.70),
    (0.70, 0.72, 0.60),
)
CONFIRM_COLORS = (
    (0.41, 0.38, 0.50),
    (0.72, 0.59, 0.45),
    (0.50, 0.69, 0.60),
    (0.62, 0.65, 0.75),
)
SPLITS = {
    "fit": (400, 1904001, 4),
    "validation": (128, 1904029, 2),
    "test": (256, 1904047, 1),
    "confirmation": (256, 1904063, 1),
    "reconstruction": (64, 1904077, 1),
}


def get_panel(split):
    count, seed, repeats = SPLITS[split]
    rigs, colors = (
        (CONFIRM_RIGS, CONFIRM_COLORS) if split == "confirmation" else (RIGS, COLORS)
    )
    base = generate_panel(count, seed, rigs, colors)
    fit = split in {"fit", "validation"}
    rng = np.random.default_rng(seed + 120043)
    rows = []
    for repeat in range(repeats):
        if fit:
            textures = rng.permutation(np.arange(count) % 4)
        else:
            # Independently counterbalance the four finishes inside every rig/color cell.
            textures = np.empty(count, dtype=int)
            for upper, _ in rigs:
                for color in colors:
                    ix = [
                        i
                        for i, r in enumerate(base[::2])
                        if tuple(r["upper"]) == upper and tuple(r["finish"]) == color
                    ]
                    textures[ix] = rng.permutation(np.arange(len(ix)) % 4)
        for i, (a, b) in enumerate(zip(base[::2], base[1::2], strict=True)):
            upper, lower, finish = a["upper"], a["lower"], a["finish"]
            if fit:
                upper = [rng.uniform(0, 360), rng.uniform(20, 82)]
                lower = [rng.uniform(0, 360), rng.uniform(-82, -24)]
                finish = rng.uniform(0.30, 0.82, 3).tolist()
            az, z = rng.uniform(0, 2 * np.pi), rng.uniform(-0.93, 0.93)
            xy = np.sqrt(1 - z * z)
            appearance = {
                "texture": int(textures[i]),
                "seed": seed * 512 + repeat * count + i,
                "scale": rng.uniform(0.65, 1.6),
                "strength": rng.uniform(0.16, 0.48),
                "light": [float(xy * np.cos(az)), float(xy * np.sin(az)), float(z)],
                "ambient": rng.uniform(0.28, 0.65),
            }
            for r in (a, b):
                rows.append(
                    {
                        **r,
                        "upper": upper,
                        "lower": lower,
                        "finish": finish,
                        "appearance": appearance,
                    }
                )
    return rows
