"""Generate publication-grade 3D PCA rollout manifold figures, 32-step R^2 decay curves, and RESULTS.md."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(THIS_DIR.parent / ".mplconfig"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ARM_ORDER = [
    "slow_svreg_ms",
    "svreg",
    "ema",
    "sg",
    "pixel_recon",
    "sigreg_sadl",
    "sigreg",
    "vicreg",
]

ARM_SHORT = {
    "slow_svreg_ms": "Slow SVReg (-SG, Ours)",
    "svreg": "SVReg (-SG)",
    "ema": "EMA Target",
    "sg": "Stop-Grad (+SG)",
    "pixel_recon": "Pixel Recon WM",
    "sigreg_sadl": "SIGReg + SADL (-SG)",
    "sigreg": "SIGReg / LeWM (-SG)",
    "vicreg": "VICReg (-SG)",
}

ARM_COLORS = {
    "slow_svreg_ms": "#0f9d58",
    "svreg": "#1a73e8",
    "ema": "#7e57c2",
    "sg": "#5f6368",
    "pixel_recon": "#f4b400",
    "sigreg_sadl": "#00acc1",
    "sigreg": "#e65100",
    "vicreg": "#d93025",
}


def plot_3d_pca_manifolds(env_summary: dict[str, Any], env: str, out_path: Path) -> None:
    """Plot 3x3 3D PCA latent manifold + 32-step open-loop rollout trajectories (GT + 8 arms)."""
    fig = plt.figure(figsize=(16, 13.5), dpi=180)
    ref_arm = "slow_svreg_ms" if "slow_svreg_ms" in env_summary else next(iter(env_summary))
    ref_pca = env_summary[ref_arm]["rep_pca3"]

    panels: list[tuple[str, dict[str, Any], bool]] = [("Ground-Truth Trajectory (Ref)", ref_pca, True)]
    for arm in ARM_ORDER:
        if arm in env_summary:
            d = env_summary[arm]
            r2_32 = d["rollout_r2_step32_mean"]
            r2_str = "<-10 (div)" if r2_32 < -10.0 else f"{r2_32:+.3f}"
            title = f"{ARM_SHORT[arm]}\n32-step R²={r2_str} | PR={d['pr_mean']:.1f} | ρ={d['rho_all_mean']:.2f}"
            panels.append((title, d["rep_pca3"], False))

    for idx, (title, pca_d, gt_only) in enumerate(panels[:9], start=1):
        ax = fig.add_subplot(3, 3, idx, projection="3d")
        gt_trajs = np.asarray(pca_d["gt_trajs"], dtype=np.float64)
        ro_trajs = np.asarray(pca_d["rollout_trajs"], dtype=np.float64)
        c_vals = np.asarray(pca_d["color_vals"], dtype=np.float64)
        c_min, c_max = float(np.min(c_vals)), float(max(np.max(c_vals), np.min(c_vals) + 1e-6))

        gt_flat = gt_trajs.reshape(-1, 3)
        lo = np.percentile(gt_flat, 2.0, axis=0)
        hi = np.percentile(gt_flat, 98.0, axis=0)
        ctr = 0.5 * (lo + hi)
        half_span = np.maximum(0.68 * (hi - lo), 1e-3)
        box_lo = ctr - half_span
        box_hi = ctr + half_span

        for ti in range(len(gt_trajs)):
            gt = gt_trajs[ti]
            ro = ro_trajs[ti].copy()
            col_norm = (c_vals[ti] - c_min) / (c_max - c_min)
            colors = plt.cm.viridis(col_norm)
            if gt_only:
                ax.plot(gt[:, 0], gt[:, 1], gt[:, 2], color="#1f2937", lw=1.2, alpha=0.55)
                ax.scatter(gt[:, 0], gt[:, 1], gt[:, 2], c=colors, s=11, alpha=0.92)
            else:
                # Mask diverged open-loop points outside the 3D axes box so mplot3d never bleeds across panels
                oob = np.any((ro < box_lo) | (ro > box_hi), axis=-1)
                ro_masked = ro.copy()
                ro_masked[oob] = np.nan
                ax.plot(gt[:, 0], gt[:, 1], gt[:, 2], color="#9ca3af", lw=0.9, ls="--", alpha=0.45)
                ax.plot(ro_masked[:, 0], ro_masked[:, 1], ro_masked[:, 2], color="#111827", lw=1.25, alpha=0.75)
                valid_idx = np.where(~oob[2:])[0] + 2
                if len(valid_idx) > 0:
                    ax.scatter(
                        ro[valid_idx, 0],
                        ro[valid_idx, 1],
                        ro[valid_idx, 2],
                        c=colors[valid_idx],
                        s=11,
                        alpha=0.90,
                    )
            ax.scatter([gt[0, 0]], [gt[0, 1]], [gt[0, 2]], color="#dc2626", s=24, marker="o")

        ax.set_xlim(float(box_lo[0]), float(box_hi[0]))
        ax.set_ylim(float(box_lo[1]), float(box_hi[1]))
        ax.set_zlim(float(box_lo[2]), float(box_hi[2]))

        ax.set_title(title, fontsize=9.5, fontweight="bold", pad=6)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
        ve = pca_d.get("var_explained", [0, 0, 0])
        ax.set_xlabel(f"PC1 ({ve[0]*100:.0f}%)", fontsize=7.5, labelpad=-10)
        ax.set_ylabel(f"PC2 ({ve[1]*100:.0f}%)", fontsize=7.5, labelpad=-10)
        ax.set_zlabel(f"PC3 ({ve[2]*100:.0f}%)", fontsize=7.5, labelpad=-10)

    fig.suptitle(
        f"3D PCA Latent Manifolds & 32-Step Autoregressive Rollouts on Sculta `{env}` (~471k ConvWM, Colored by `{ref_pca['color_metric']}`)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_r2_curves_and_summary(matrix_a: dict[str, Any], matrix_b: dict[str, Any] | None, out_path: Path) -> None:
    """Plot 2x2 summary: 32-step R^2(k) curves on dock3d & cad3d, Inverse CAD CEM, and dock6d Pure-SSL SO(3)."""
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.2), dpi=180)
    steps_x = np.arange(1, 33)

    for col_i, env in enumerate(("dock3d", "cad3d")):
        ax = axes[0, col_i]
        env_d = matrix_a["envs"].get(env, {})
        for arm in ARM_ORDER:
            if arm not in env_d:
                continue
            curve = np.asarray(env_d[arm]["rollout_r2_curve_mean"], dtype=np.float64)
            lw = 2.6 if arm == "slow_svreg_ms" else 1.5
            ls = "--" if np.min(curve) < -10.0 else "-"
            ax.plot(
                steps_x[: len(curve)],
                np.clip(curve, -0.26, 1.0),
                label=ARM_SHORT[arm],
                color=ARM_COLORS[arm],
                lw=lw,
                ls=ls,
            )
        ax.axhline(0.90, color="#0f9d58", ls=":", lw=1.0, alpha=0.7)
        ax.axhline(0.0, color="#9ca3af", ls="--", lw=0.8)
        ax.axhline(-0.26, color="#d93025", ls=":", lw=0.9, alpha=0.55)
        txt_x = 32.0 if col_i == 0 else 16.5
        txt_ha = "right" if col_i == 0 else "center"
        ax.text(txt_x, -0.232, "Diverged (R² < -10: +SG, EMA, Pixel)", fontsize=7.3, color="#b91c1c", ha=txt_ha)
        ax.set_ylim(-0.33, 1.03)
        ax.set_xlabel("Open-Loop Autoregressive Rollout Horizon k (steps)")
        ax.set_ylabel("Frozen-Probe Physical State R²(k)")
        ax.set_title(f"`{env}` — 32-Step Open-Loop Physical R²(k) (~471k ConvWM)", fontweight="bold")
        ax.grid(alpha=0.25)
        if col_i == 0:
            ax.legend(fontsize=7.6, loc="center left", bbox_to_anchor=(0.01, 0.34), ncol=2, framealpha=0.92)

    # Panel (1, 0): cad3d Inverse CAD Visual CEM IoU + Flat-L2 Metric Spearman rho_all & rho_near
    ax_cem = axes[1, 0]
    cad_d = matrix_a["envs"].get("cad3d", {})
    arms_present = [a for a in ARM_ORDER if a in cad_d and "cem_iou_mean" in cad_d[a]]
    x_pos = np.arange(len(arms_present))
    ious = [cad_d[a]["cem_iou_mean"] for a in arms_present]
    rho_alls = [cad_d[a]["rho_all_mean"] for a in arms_present]
    rhos = [cad_d[a]["rho_near_mean"] for a in arms_present]
    w = 0.26
    ax_cem.bar(x_pos - w, ious, width=w, color="#1a73e8", label="Closed-Loop Visual CEM 3D IoU")
    ax_cem.bar(x_pos, rho_alls, width=w, color="#0f9d58", label="Global Flat-L2 Metric Spearman ρ_all")
    ax_cem.bar(x_pos + w, rhos, width=w, color="#00acc1", label="Near-Goal Flat-L2 Spearman ρ_near")
    ax_cem.set_xticks(x_pos)
    ax_cem.set_xticklabels([ARM_SHORT[a].replace(" (-SG, Ours)", "*").replace(" (-SG)", "") for a in arms_present], rotation=24, ha="right", fontsize=8)
    ax_cem.set_ylim(0.0, 1.08)
    ax_cem.set_title("`cad3d` — Visual CEM 3D IoU vs. Unprobed Flat-L2 Metric ρ", fontweight="bold")
    ax_cem.legend(fontsize=7.8, loc="upper right")
    ax_cem.grid(axis="y", alpha=0.25)

    # Panel (1, 1): Matrix B dock6d Pure-SSL (Zero DINOv2) Unseen DR-OOD SO(3) Error & Seated/Docked %
    ax_b = axes[1, 1]
    if matrix_b and "arms" in matrix_b:
        b_items = list(matrix_b["arms"].items())
        bx = np.arange(len(b_items))
        labels_b = [k.replace("pure_", "").upper() for k, _ in b_items]
        rot_od = [v["frozen_probes"]["dr_ood"]["rot_err_deg"] for _, v in b_items]
        dock_cl = [v["closed_loop_clean"]["docked_pct"] for _, v in b_items]
        dock_od = [v["closed_loop_drood"]["docked_pct"] for _, v in b_items]
        ax_b2 = ax_b.twinx()
        ax_b.bar(bx - 0.24, rot_od, width=0.24, color="#d93025", label="Unseen DR-OOD SO(3) Err (° ↓)")
        ax_b2.bar(bx, dock_cl, width=0.24, color="#0f9d58", label="Clean Closed-Loop Docked (% ↑)")
        ax_b2.bar(bx + 0.24, dock_od, width=0.24, color="#1a73e8", label="DR-OOD Closed-Loop Docked (% ↑)")
        ax_b.axhline(81.1, color="#d93025", ls="--", lw=1.0, alpha=0.65)
        ax_b.set_xticks(bx)
        ax_b.set_xticklabels(labels_b, rotation=20, ha="right", fontsize=8)
        ax_b.set_ylabel("Unseen DR-OOD SO(3) Error (deg ↓)", color="#d93025")
        ax_b2.set_ylabel("Closed-Loop 6-DoF Docked (% ↑)", color="#0f9d58")
        ax_b.set_ylim(0, 105)
        ax_b2.set_ylim(0, 105)
        ax_b.set_title("`dock6d` — Pure Scratch SSL (0 DINOv2): DR-OOD SO(3) & Control", fontweight="bold")
        h1, l1 = ax_b.get_legend_handles_labels()
        h2, l2 = ax_b2.get_legend_handles_labels()
        ax_b.legend(h1 + h2, l1 + l2, fontsize=7.8, loc="upper right")
    else:
        ax_b.text(0.5, 0.5, "Matrix B pending", ha="center", va="center")
    ax_b.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


if __name__ == "__main__":
    out_dir = THIS_DIR / "out"
    ma = json.loads((out_dir / "matrix_a_results.json").read_text())
    mb_path = out_dir / "matrix_b_results.json"
    mb = json.loads(mb_path.read_text()) if mb_path.exists() else None
    for env_name in ("dock3d", "cad3d"):
        if env_name in ma.get("envs", {}):
            plot_3d_pca_manifolds(ma["envs"][env_name], env_name, out_dir / f"pca3d_manifolds_{env_name}.png")
    plot_r2_curves_and_summary(ma, mb, out_dir / "long_horizon_showdown_summary.png")
    print(f"Rendered figures into {out_dir}", flush=True)
