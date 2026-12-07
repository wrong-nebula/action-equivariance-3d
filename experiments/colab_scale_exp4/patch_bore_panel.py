"""Fresh matched single-bore parts for localized patch readout and reconstruction."""

import numpy as np
from two_view_panel import generate_panel

# Each test panel has four new fixed rigs and four previously unused colors.
TEST_RIGS = (
    ((27, 30), (156, -40)),
    ((119, 49), (248, -58)),
    ((208, 65), (337, -69)),
    ((299, 76), (61, -46)),
)
CONFIRM_RIGS = (
    ((42, 22), (171, -31)),
    ((154, 51), (286, -53)),
    ((239, 62), (19, -74)),
    ((332, 79), (97, -50)),
)
TEST_COLORS = (
    (0.42, 0.46, 0.50),
    (0.76, 0.53, 0.45),
    (0.43, 0.65, 0.73),
    (0.68, 0.73, 0.60),
)
CONFIRM_COLORS = (
    (0.41, 0.34, 0.48),
    (0.74, 0.61, 0.42),
    (0.52, 0.72, 0.59),
    (0.63, 0.66, 0.79),
)
SPLITS = {
    "fit": (400, 903001, 4),
    "validation": (128, 903017, 2),
    "test": (256, 903031, 1),
    "confirmation": (256, 903043, 1),
    "reconstruction": (64, 903061, 1),
}


def get_panel(split):
    count, seed, repeats = SPLITS[split]
    rigs, colors = (
        (CONFIRM_RIGS, CONFIRM_COLORS)
        if split == "confirmation"
        else (TEST_RIGS, TEST_COLORS)
    )
    base = generate_panel(count, seed, rigs, colors)
    if split not in {"fit", "validation"}:
        return base
    rng = np.random.default_rng(seed + 11004)
    rows = []
    for _ in range(repeats):
        for a, b in zip(base[::2], base[1::2], strict=True):
            upper = [rng.uniform(0, 360), rng.uniform(20, 82)]
            lower = [rng.uniform(0, 360), rng.uniform(-82, -24)]
            finish = rng.uniform(0.30, 0.82, 3).tolist()
            rows.extend(
                [
                    {**r, "upper": upper, "lower": lower, "finish": finish}
                    for r in (a, b)
                ]
            )
    return rows
