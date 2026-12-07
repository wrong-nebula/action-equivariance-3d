"""Paired blind/through cuts viewed from two obliques on the drilled side of a plate."""

import numpy as np
from two_view_panel import render, render_stock

__all__ = ["SPLITS", "get_panel", "render", "render_stock"]
SPLITS = {
    "fit": (400, 27011003, 4),
    "validation": (128, 27011017, 2),
    "test": (256, 27011039, 1),
    "confirmation": (256, 27011057, 1),
    "reconstruction": (64, 27011069, 1),
}
# Historical view keys identify two cameras. Both are above the drilled face.
TEST_RIGS = (
    ((31, 19), (138, 34)),
    ((112, 26), (233, 36)),
    ((207, 23), (314, 32)),
    ((298, 30), (63, 21)),
)
CONFIRM_RIGS = (
    ((44, 22), (167, 35)),
    ((141, 29), (252, 33)),
    ((224, 18), (349, 36)),
    ((327, 31), (91, 24)),
)
RECON_RIGS = (
    ((54, 20), (172, 33)),
    ((135, 25), (262, 36)),
    ((219, 24), (343, 31)),
    ((310, 32), (74, 22)),
)
PALETTES = {
    "test": (
        (0.43, 0.55, 0.67),
        (0.70, 0.48, 0.40),
        (0.46, 0.68, 0.55),
        (0.69, 0.69, 0.56),
    ),
    "confirmation": (
        (0.39, 0.45, 0.56),
        (0.76, 0.61, 0.43),
        (0.47, 0.64, 0.69),
        (0.64, 0.52, 0.70),
    ),
    "reconstruction": (
        (0.48, 0.46, 0.63),
        (0.74, 0.54, 0.44),
        (0.45, 0.66, 0.64),
        (0.64, 0.69, 0.55),
    ),
}


def get_panel(split):
    count, seed, repeats = SPLITS[split]
    rng = np.random.default_rng(seed)
    split_index = list(SPLITS).index(split)
    training = split in ("fit", "validation")
    # Balance the 4×4×4 rig, finish and pattern cells. Depth strata alternate
    # within cells on large panels and across cells on the reconstruction panel.
    order = np.arange(count)
    rng.shuffle(order)
    groups = []
    for code in order:
        block, cell = divmod(int(code), 64)
        rig, rem = divmod(cell, 16)
        color, texture = divmod(rem, 4)
        deep = (rig + color + texture + block) % 2
        x, y, r = rng.uniform([-0.70, -0.43, 0.20], [0.70, 0.43, 0.39])
        blind = rng.uniform(0.42, 0.60) if deep else rng.uniform(0.18, 0.34)
        through = rng.uniform(0.70, 0.86)
        groups.append((rig, color, texture, [x, y, r], blind, through))

    held_rigs = {
        "test": TEST_RIGS,
        "confirmation": CONFIRM_RIGS,
        "reconstruction": RECON_RIGS,
    }
    rows = []
    for repeat in range(repeats):
        for group, (rig, color, texture, common, blind, through) in enumerate(groups):
            if training:
                az = rng.uniform(0, 360)
                a = [az, rng.uniform(17, 36.5)]
                b = [(az + rng.uniform(70, 155)) % 360, rng.uniform(17, 36.5)]
                finish = rng.uniform(0.32, 0.81, 3).tolist()
                tex = (texture + repeat) % 4
            else:
                a, b = held_rigs[split][rig]
                finish = list(PALETTES[split][color])
                tex = texture
            az_light, z = rng.uniform(0, 2 * np.pi), rng.uniform(-0.88, 0.88)
            xy = np.sqrt(1 - z * z)
            ap = {
                "texture": tex,
                "seed": 550000000 + split_index * 100000 + repeat * 1000 + group,
                "scale": rng.uniform(0.65, 1.6),
                "strength": rng.uniform(0.16, 0.48),
                "light": [xy * np.cos(az_light), xy * np.sin(az_light), z],
                "ambient": rng.uniform(0.28, 0.65),
            }
            for depth in (blind, through):
                rows.append(
                    {
                        "state": [*common, depth],
                        "group": group,
                        "upper": list(a),
                        "lower": list(b),
                        "finish": finish,
                        "appearance": ap,
                    }
                )
    return rows
