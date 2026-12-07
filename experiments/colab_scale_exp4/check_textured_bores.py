"""Compare the unchanged RGB opening rule on controlled renderings of identical shapes."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from bore_patch_localizer import _region
from patch_bore_panel import SPLITS as OLD
from patch_bore_panel import get_panel as old_panel
from textured_bore_panel import SPLITS, TEXTURES, get_panel, render, render_stock

BASE = Path(__file__).resolve().parents[1] / "results/textured_bore_followup"
CONDITIONS = (
    "legacy_uniform",
    "flat_fixed",
    "flat_relit",
    "textured_fixed",
    "textured_relit",
)
LIGHT = np.asarray([-0.45, -0.70, 0.50])
LIGHT = (LIGHT / np.linalg.norm(LIGHT)).tolist()


def condition(rows, name):
    if name not in CONDITIONS:
        raise ValueError(name)
    if name == "legacy_uniform":
        return [{k: v for k, v in r.items() if k != "appearance"} for r in rows]
    out = []
    for r in rows:
        a = r["appearance"].copy()
        if name.startswith("flat"):
            a["strength"] = 0.0
        if name.endswith("fixed"):
            a.update(light=LIGHT, ambient=0.46)
        out.append({**r, "appearance": a})
    return out


def verify_panels():
    seen = {tuple(r["state"][:3]) for s in OLD for r in old_panel(s)}
    seeds = set()
    for split, (n, _, reps) in SPLITS.items():
        rows = get_panel(split)
        geom = {tuple(x["state"][:3]) for x in rows}
        assert (
            len(rows) == 2 * n * reps and len(geom) == n and not seen.intersection(geom)
        )
        seen |= geom
        cells = {}
        for a, b in zip(rows[::2], rows[1::2], strict=True):
            assert (
                a["state"][:3] == b["state"][:3]
                and a["state"][3] < 0.64 < b["state"][3]
            )
            assert all(
                a[k] == b[k]
                for k in ("group", "appearance", "upper", "lower", "finish")
            )
            app = a["appearance"]
            assert app["seed"] not in seeds and np.isclose(
                np.linalg.norm(app["light"]), 1
            )
            seeds.add(app["seed"])
            key = tuple(a["upper"]), tuple(a["finish"]), app["texture"]
            cells[key] = cells.get(key, 0) + 1
        if split not in ("fit", "validation"):
            assert len(cells) == 64 and set(cells.values()) == {n // 64}
    return True


def figure():
    # The first confirmation pair is fixed in advance for illustration.
    rows = get_panel("confirmation")[:2]
    fig, axes = plt.subplots(2, 4, figsize=(9.5, 4.6), layout="constrained")
    setting = [
        ("legacy_uniform", "lower", "Original underside"),
        ("textured_fixed", "lower", "Textured, fixed light"),
        ("textured_relit", "lower", "Textured, new light"),
        ("textured_relit", "upper", "Matching upper view"),
    ]
    for j, (cond, view, title) in enumerate(setting):
        for i, image in enumerate(render(None, condition(rows, cond), view)):
            ax = axes[i, j]
            ax.imshow(image)
            ax.set(xticks=[], yticks=[])
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0:
                ax.set_title(title, fontsize=10)
            if j == 0:
                ax.set_ylabel(("Blind", "Through")[i])
    fig.savefig(BASE / "textured_pair.png", dpi=150)
    plt.close(fig)


def check_depth_invariance():
    # Drilling past the far face by different amounts should yield the same physical cut.
    rows = get_panel("confirmation")[1:128:2]
    stats = {}
    for view in ("upper", "lower"):
        changed, strength = [], []
        for i in range(0, len(rows), 16):
            batch = rows[i : i + 16]
            cuts = [
                render(
                    None,
                    [{**r, "state": [*r["state"][:3], depth]} for r in batch],
                    view,
                )
                for depth in (0.71, 0.84)
            ]
            difference = np.abs(cuts[0].astype(np.int16) - cuts[1])
            changed.extend(difference.any(3).mean((1, 2)))
            strength.extend(difference.mean((1, 2, 3)))
            stock = render_stock(None, batch, view)
            assert np.array_equal(
                stock,
                render_stock(
                    None, [{**r, "state": [0, 0, 0.2, 0.2]} for r in batch], view
                ),
            )
        stats[view] = {
            "n": len(rows),
            "identical_effective_through_cuts": int((np.asarray(changed) == 0).sum()),
            "max_fraction_changed": float(max(changed)),
            "mean_absolute_RGB_difference_0_to_255": float(np.mean(strength)),
        }
    (BASE / "depth_invariance.json").write_text(json.dumps(stats, indent=2) + "\n")


def run():
    verify_panels()
    check_depth_invariance()
    figure()
    summaries = {}
    for split in ("test", "confirmation", "reconstruction"):
        rows = get_panel(split)
        labels = np.asarray([x["state"][3] >= 0.64 for x in rows])
        archive = {
            "state": np.asarray([x["state"] for x in rows]),
            "group": np.asarray([x["group"] for x in rows]),
        }
        table = {}
        for name in CONDITIONS:
            pred = []
            for i in range(0, len(rows), 24):
                images = render(None, condition(rows[i : i + 24], name), "lower")
                pred.extend(_region(img)[1] for img in images)
            pred = np.asarray(pred, bool)
            archive[name] = pred
            acc = pred == labels
            table[name] = {
                "correct": int(acc.sum()),
                "n": len(rows),
                "blind_correct": int(acc[~labels].sum()),
                "through_correct": int(acc[labels].sum()),
                "by_texture": {
                    texture: int(
                        acc[[r["appearance"]["texture"] == k for r in rows]].sum()
                    )
                    for k, texture in enumerate(TEXTURES)
                },
            }
        assert not np.array_equal(
            render(None, condition(rows[:8], "flat_relit"), "lower"),
            render(None, rows[:8], "lower"),
        )
        diff = (
            (
                (archive["textured_relit"] == labels).astype(float)
                - (archive["legacy_uniform"] == labels)
            )
            .reshape(-1, 2)
            .mean(1)
        )
        draws = np.random.default_rng(9124).choice(diff, (5000, len(diff))).mean(1)
        table["combined_minus_legacy"] = [
            float(diff.mean()),
            *np.quantile(draws, [0.025, 0.975]).tolist(),
        ]
        summaries[split] = table
        np.savez_compressed(BASE / f"{split}_rule.npz", **archive)
        print(
            split,
            {k: v["correct"] for k, v in table.items() if isinstance(v, dict)},
            flush=True,
        )
    (BASE / "opening_rule.json").write_text(json.dumps(summaries, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check-splits", action="store_true")
    if p.parse_args().check_splits:
        verify_panels()
    else:
        run()
