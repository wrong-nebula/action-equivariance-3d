"""Plot the evaluated blind/through pair and the two primary transfer measures."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from shape_transfer import BIN, VIEWS, panel

LABELS = [
    "Original view",
    "New camera",
    "Uniform finish¹",
    "Camera + finish",
    "Two bores²",
]
COLORS = {"untrained": "#797e86", "original": "#305c99", "extended": "#b54e24"}


def plot(result):
    scores = json.loads((result / "scores.json").read_text())["metrics"]
    fig = plt.figure(figsize=(12.6, 7.1), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1, 1.2])
    views = top.subplots(2, 5)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        rows = [r for v in VIEWS for r in panel("test", v)[:2]]
        (work / "req.json").write_text(json.dumps(rows))
        subprocess.run([BIN, "vision-panel", work / "req.json", work], check=True)
        px = np.fromfile(work / "rgb.bin", np.uint8).reshape(5, 2, 128, 128, 3)
    for j, name in enumerate(LABELS):
        views[0, j].set_title(name, fontsize=11)
        for k in range(2):
            ax = views[k, j]
            ax.imshow(px[j, k])
            ax.set(xticks=[], yticks=[])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if j == 0:
                ax.set_ylabel(["Blind", "Through"][k], fontsize=11)
    top.suptitle(
        "One matched CAD pair under five render conditions",
        x=0.02,
        ha="left",
        fontweight="bold",
    )
    axes = bottom.subplots(1, 2)
    for ax, target, title in zip(
        axes,
        ["breakthrough", "radius"],
        ["Identifying the through-bore", "Reading the bore radius"],
    ):
        for offset, (model, color) in enumerate(COLORS.items()):
            rows = [
                next(
                    r
                    for r in scores
                    if r["model"] == model
                    and r["condition"] == v
                    and r["target"] == target
                )
                for v in VIEWS
            ]
            y = np.array([r["score"] for r in rows])
            bounds = np.array([r["ci95"] for r in rows]).T
            if target == "radius":
                y, bounds = np.sqrt(1 - y), np.sqrt(1 - bounds[::-1])
            err = np.maximum(0, np.stack([y - bounds[0], bounds[1] - y]))
            label = {
                "untrained": "Untrained",
                "original": "Original CAD",
                "extended": "Extended CAD",
            }[model]
            ax.errorbar(
                np.arange(5) + (offset - 1) * 0.10,
                y,
                yerr=err,
                fmt="o",
                ms=5,
                color=color,
                label=label,
                capsize=2,
            )
        ax.set_xticks(
            np.arange(5), ["Original", "Camera", "Finish", "Both", "Two bores"]
        )
        ax.set_title(title, fontweight="bold", loc="left")
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
        if target == "radius":
            ax.set_yscale("log")
            ax.set_ylabel("RMSE / test standard deviation · lower is better")
            ax.axhline(1, color="#7b848d", ls="--", lw=1)
        else:
            ax.set_ylabel("Matched pairs ranked correctly")
            ax.set_ylim(0, 1.03)
            ax.axhline(0.5, color="#7b848d", ls="--", lw=1)
            ax.legend(loc="lower left", frameon=False)
    bottom.supxlabel(
        "Reference-only probes · 512 held-out pairs · 95% paired-group bootstrap intervals\n"
        "¹ Uniform finish also removes the backing plate.   ² Second blind bore, with new camera and finish.",
        fontsize=9,
    )
    fig.savefig(result / "shape_transfer.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("result", type=Path)
    plot(p.parse_args().result)
