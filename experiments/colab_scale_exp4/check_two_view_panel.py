"""Check geometry independence, native CAD labels, view routing, and output an example."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from inverse_feature_fit import removed
from shape_transfer import BIN
from shape_transfer import SPLITS as OLD_SPLITS
from shape_transfer import panel as old_panel
from two_view_panel import (
    FIT_COLORS,
    FIT_RIGS,
    SPLITS,
    TEST_COLORS,
    TEST_RIGS,
    panel,
    render,
    render_stock,
)


def check(out):
    assert set(FIT_COLORS).isdisjoint(TEST_COLORS)
    assert {pose for rig in FIT_RIGS for pose in rig}.isdisjoint(
        pose for rig in TEST_RIGS for pose in rig
    )
    known = {
        tuple(row["state"][:3])
        for split in OLD_SPLITS
        for row in old_panel(split, "reference")
    }
    summary = {}
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        for split, (n, _) in SPLITS.items():
            rows = panel(split)
            centers = {tuple(r["state"][:3]) for r in rows}
            assert (
                len(rows) == 2 * n and len(centers) == n and known.isdisjoint(centers)
            )
            known.update(centers)
            counts = {}
            for blind, through in zip(rows[::2], rows[1::2], strict=True):
                assert all(
                    blind[k] == through[k]
                    for k in ("upper", "lower", "finish", "group")
                )
                assert blind["state"][:3] == through["state"][:3]
                key = (
                    tuple(blind["upper"]),
                    tuple(blind["lower"]),
                    tuple(blind["finish"]),
                )
                counts[key] = counts.get(key, 0) + 1
            assert len(counts) == 16 and set(counts.values()) == {n // 16}
            max_error = 0.0
            for start in range(0, len(rows), 24):
                batch = rows[start : start + 24]
                requests = [
                    {
                        "state": r["state"],
                        "camera": r["upper"],
                        "bare": True,
                        "double_bore": False,
                    }
                    for r in batch
                ]
                request = work / "request.json"
                request.write_text(json.dumps(requests))
                subprocess.run([BIN, "vision-panel", request, work], check=True)
                labels = np.array(json.loads((work / "labels.json").read_text()))
                expected = np.array(
                    [
                        2.6 * 2.0 * 0.64 - poly.area * dep
                        for poly, dep in (removed(r["state"]) for r in batch)
                    ]
                )
                max_error = max(max_error, np.abs(expected - labels[:, 2]).max())
                np.testing.assert_array_equal(
                    labels[:, -1], np.tile([0, 1], len(batch) // 2)
                )
                if start == 0:
                    neutral = [dict(r, finish=[0.62] * 3) for r in batch]
                    np.testing.assert_array_equal(
                        render(work, neutral, "upper").reshape(-1),
                        np.fromfile(work / "rgb.bin", np.uint8),
                    )
            assert max_error < 1e-7
            summary[split] = {
                "groups": n,
                "parts": len(rows),
                "groups_per_combination": n // 16,
                "max_volume_error": max_error,
            }
        pair = panel("test")[:2]
        fig, axes = plt.subplots(2, 2, figsize=(5.0, 4.0), layout="constrained")
        for col, view in enumerate(("upper", "lower")):
            rgb, stock = render(work, pair, view), render_stock(work, pair, view)
            assert np.array_equal(stock[0], stock[1]) and not np.array_equal(
                rgb[0], rgb[1]
            )
            for i in range(2):
                ax = axes[i, col]
                ax.imshow(rgb[i])
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_visible(False)
                if i == 0:
                    ax.set_title(["Upper camera", "Underside camera"][col])
                if col == 0:
                    ax.set_ylabel(
                        ["Blind", "Through"][i], rotation=0, ha="right", va="center"
                    )
        fig.savefig(out / "camera_pair.png", dpi=175)
        plt.close(fig)
    (out / "panel_checks.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    check(ap.parse_args().out)
