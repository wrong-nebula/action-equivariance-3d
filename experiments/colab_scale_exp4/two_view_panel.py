"""Matched single-bore parts under disjoint camera rigs and uniform surface colors."""

import json
import subprocess

import numpy as np
from shape_transfer import BIN

# A rig specifies the upper camera and a second camera below the stock.
FIT_RIGS = (
    ((18, 32), (145, -44)),
    ((108, 45), (235, -62)),
    ((199, 57), (321, -36)),
    ((284, 68), (47, -68)),
)
TEST_RIGS = (
    ((52, 24), (177, -35)),
    ((133, 40), (263, -55)),
    ((226, 61), (358, -72)),
    ((317, 78), (83, -48)),
)
FIT_COLORS = (
    (0.54, 0.54, 0.54),
    (0.70, 0.64, 0.52),
    (0.45, 0.57, 0.68),
    (0.57, 0.66, 0.55),
)
TEST_COLORS = (
    (0.35, 0.40, 0.46),
    (0.77, 0.51, 0.42),
    (0.48, 0.68, 0.71),
    (0.74, 0.73, 0.67),
)
SPLITS = {
    "fit": (400, 61208131),
    "validation": (128, 61208143),
    "test": (256, 61208159),
    "reconstruction": (64, 61208173),
}


def panel(split):
    count, seed = SPLITS[split]
    held_out = split in ("test", "reconstruction")
    rigs = TEST_RIGS if held_out else FIT_RIGS
    colors = TEST_COLORS if held_out else FIT_COLORS
    return generate_panel(count, seed, rigs, colors)


def generate_panel(count, seed, rigs, colors):
    rng = np.random.default_rng(seed)
    # Equal numbers of independent groups per rig × color combination in each split.
    combinations = np.arange(count) % (len(rigs) * len(colors))
    rng.shuffle(combinations)
    rows = []
    for group, combination in enumerate(combinations):
        rig, color = divmod(int(combination), len(colors))
        upper, lower = rigs[rig]
        x, y, r = rng.uniform([-0.71, -0.44, 0.18], [0.71, 0.44, 0.48])
        for d in (rng.uniform(0.18, 0.61), rng.uniform(0.70, 0.86)):
            rows.append(
                {
                    "state": [x, y, r, d],
                    "group": group,
                    "upper": list(upper),
                    "lower": list(lower),
                    "finish": list(colors[color]),
                }
            )
    return rows


def _stream(rows, view, stock):
    if view not in ("upper", "lower"):
        raise ValueError(f"Unknown view {view}")
    requests = [
        {
            "state": [0, 0, 0.24, 0.30] if stock else row["state"],
            "camera": row[view],
            "finish": row["finish"],
            **({"appearance": row["appearance"]} if "appearance" in row else {}),
        }
        for row in rows
    ]
    args = [str(BIN), "vision-rgb"]
    if stock:
        args.append("--stock")
    raw = subprocess.run(
        args, input=json.dumps(requests).encode(), stdout=subprocess.PIPE, check=True
    )
    return np.frombuffer(raw.stdout, np.uint8).reshape(len(rows), 128, 128, 3).copy()


def render(work, rows, view):
    """Return an RGB array for a single view of each part without disk scratch."""
    return _stream(rows, view, False)


def render_stock(work, rows, view):
    """Render uncut stock using only the known camera and color."""
    return _stream(rows, view, True)
