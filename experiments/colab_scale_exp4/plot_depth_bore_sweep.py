"""Visualize the locked depth response at a fixed opening, finish and camera rig."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "results/depth_bore_followup"


def run():
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.7), sharey=True, layout="constrained")
    levels = np.array([.27, .35, .43])
    rng = np.random.default_rng(31088)
    draws = rng.integers(0, 64, size=(6000,64))
    with np.load(OUT / "sweep_predictions.npz") as data:
        np.testing.assert_allclose(data["state"][:, 3].reshape(64,3), np.tile(levels, (64,1)))
        for ax, prefix, title in zip(axes, ("frozen", "tuned"), ("Frozen encoder\nEffective-depth estimate",
                                                                  "Last block fine-tuned\nConditional blind-depth estimate"), strict=True):
            ax.plot(levels, levels, ls="--", color="#697681", label="True depth")
            for encoder,color,label in (("trained","#1a56a1","CAD pretrained"),("random","#ad5818","Random initialization")):
                key = encoder + "_depth" if prefix == "frozen" else "tuned_" + encoder + "_conditional_blind"
                x = data[key]
                lo, hi = np.quantile(x[draws].mean(axis=1),[.025,.975],axis=0)
                ax.fill_between(levels,lo,hi,color=color,alpha=.15,linewidth=0)
                ax.plot(levels,x.mean(axis=0),color=color,marker="o",lw=2,label=label)
            ax.set_title(title,fontsize=11)
            ax.set_xlabel("True blind depth (CAD units)")
            ax.set_xticks(levels)
            ax.spines[["top","right"]].set_visible(False)
            ax.grid(axis="y", color="#ddd", linewidth=.6)
    axes[0].set_ylabel("Mean estimated depth (CAD units)")
    axes[0].legend(fontsize=8,loc="upper left",frameon=False)
    fig.suptitle("Changing only the cut depth on 64 fixed parts",fontweight="bold")
    fig.savefig(OUT / "depth_response.png",dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    run()
