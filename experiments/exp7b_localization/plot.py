"""Visualize held-out defect regions and scores with a predeclared example rule."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from localize import TASKS, patch_targets


def plot(work, out):
    results = json.loads((out / "results.json").read_text())
    records = json.loads((work / "records.json").read_text())
    n = len(records)
    images = np.memmap(work / "rgb.bin", dtype="u1", mode="r", shape=(n, 128, 128, 3))
    masks = np.memmap(work / "labels.bin", dtype="u1", mode="r", shape=(n, 128, 128))
    ok, targets = patch_targets(masks)
    models = ("pixels_edges", "morph_patch", "dino")
    scores = {m: np.load(work / (m + "_scores.npz"))["pred"] for m in models}
    examples = []
    figure, axes = plt.subplots(2, 5, figsize=(11, 4.7), layout="constrained")
    for task, task_name in enumerate(TASKS):
        # First eligible family-heldout view with at least 8 positive and 8
        # negative tokens; fallback to other external meshes if necessary.
        for group in ("held_out_figures", "external"):
            matches = [
                i
                for i, r in enumerate(records)
                if r["name"] in results["groups"][group]
                and (targets[i, :, task] & ok[i]).sum() >= 8
                and (~targets[i, :, task] & ok[i]).sum() >= 8
            ]
            if matches:
                break
        idx = matches[0]
        rec = records[idx]
        examples.append(dict(task=task_name, index=idx, **rec))
        exact = (masks[idx] & (2, 4)[task]) != 0
        cols = [images[idx], exact]
        for model in models:
            ss = scores[model][idx, :, task]
            sorted_s = np.sort(ss[ok[idx]])
            percent = np.searchsorted(sorted_s, ss, side="right") / len(sorted_s)
            percent[~ok[idx]] = np.nan
            cols.append(percent.reshape(16, 16))
        for j, (ax, im) in enumerate(zip(axes[task], cols)):
            if j < 2:
                ax.imshow(images[idx])
                if j == 1:
                    overlay = np.zeros((128, 128, 4))
                    overlay[exact] = [0.9, 0.28, 0.05, 0.78]
                    ax.imshow(overlay)
            else:
                ax.imshow(im, cmap="magma", vmin=0, vmax=1, interpolation="nearest")
            ax.set(xticks=[], yticks=[])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if task == 0:
                ax.set_title(
                    ["RGB", "Audit faces", "RGB + edges", "Morph + patch", "DINOv2-S"][
                        j
                    ],
                    fontsize=11,
                )
        axes[task, 0].set_ylabel(("Thin wall", "Unsupported span")[task])
    figure.suptitle(
        "Defect localization on held-out meshes", x=0.02, ha="left", fontweight="bold"
    )
    figure.supxlabel(
        "Orange shows visible audited faces. Brighter map cells rank higher within the same view.",
        fontsize=10,
    )
    figure.savefig(out / "localization.png", dpi=170)
    (out / "examples.json").write_text(json.dumps(examples, indent=2) + "\n")
    plt.close(figure)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    plot(args.work, args.out)
