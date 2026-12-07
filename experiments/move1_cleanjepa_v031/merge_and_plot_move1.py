"""Merge Mission A & Mission B results into `move1_cleanjepa_v031.json` and render
the publication-grade 4-panel figure `move1_cleanjepa_v031.png`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

MOVE1_DIR = Path(__file__).resolve().parent
EXP_ROOT = MOVE1_DIR.parent
os.environ.setdefault("MPLCONFIGDIR", str(EXP_ROOT / ".mplconfig"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

MISSION_A_JSON = MOVE1_DIR / "mission_a_results.json"
MISSION_B_JSON = MOVE1_DIR / "mission_b_results.json"
OUT_JSON = MOVE1_DIR / "move1_cleanjepa_v031.json"
OUT_PNG = MOVE1_DIR / "move1_cleanjepa_v031.png"


def main() -> None:
    ma = json.loads(MISSION_A_JSON.read_text(encoding="utf-8"))
    mb = json.loads(MISSION_B_JSON.read_text(encoding="utf-8"))

    merged = {
        "experiment": "Move 1 — CleanJepa v0.3.1 Benchmarks on Forma (INTACT, LeWAM, SplitJEPA, DSReg)",
        "cleanjepa_version": "0.3.1",
        "forma_binary": "/tmp/forma-jepa-v2-snapshot",
        "mission_a_dock3d": ma,
        "mission_b_cad_disentangle": mb,
    }
    OUT_JSON.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    print(f"[Move 1] Merged JSON -> {OUT_JSON}", flush=True)

    # -----------------------------------------------------------------------
    # Publication-Grade 4-Panel Figure
    # -----------------------------------------------------------------------
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "grid.color": "#CBD5E1",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "figure.facecolor": "white",
        "axes.facecolor": "#FAFBFC",
    })

    fig, axes = plt.subplots(2, 2, figsize=(16.5, 11.2), dpi=200)
    fig.subplots_adjust(left=0.06, right=0.975, top=0.905, bottom=0.075, wspace=0.22, hspace=0.32)

    fig.suptitle(
        "Move 1 — CleanJepa v0.3.1 on Forma: Search-Free 3D Assembly (INTACT / LeWAM) & CAD Disentanglement (SplitJEPA / DSReg)",
        fontsize=13.0,
        fontweight="bold",
        color="#0F172A",
        y=0.962,
    )
    fig.text(
        0.5,
        0.932,
        "100% Pixel-Only Closed-Loop Evaluation (Live Rust BVH, 30 Cross-Barrier Tasks)  |  1,000-Part 7-Family CAD + Zero-Shot 20 Real STLs (160 Configs)",
        ha="center",
        fontsize=9.5,
        color="#475569",
    )

    # =======================================================================
    # Panel (a): dock3d Speed-vs-Accuracy Frontier (log ms/step)
    # =======================================================================
    ax = axes[0, 0]
    cmp = ma["comparison"]
    methods_a = [
        ("vanilla_l2_cem", "Vanilla L2 CEM\n(Exp 2)", "#94A3B8", (10, 12)),
        ("hierarchical_clearance_mppi", "Track 4 Hier.\nMPPI (269 ms)", "#475569", (-78, -28)),
        ("lewam_planner", "LeWAM\n(Grad, 202 ms)", "#D97706", (-82, -16)),
        ("lewam_reactive", "LeWAM\n(Reactive, 35 ms)", "#F59E0B", (10, -26)),
        ("intact_safety_filter", "INTACT + Safety\n(18.0 ms, 15×)", "#0284C7", (10, -28)),
        ("intact_direct", "INTACT Direct\n(7.0 ms, 38.4×)", "#059669", (11, -6)),
    ]

    # Shaded target zone: fast (< 25 ms) & high accuracy (> 90%)
    ax.axvspan(4.5, 25.0, ymin=0.82, ymax=1.0, color="#DCFCE7", alpha=0.55, zorder=0)
    ax.text(5.2, 108.5, "Fast Real-Time Pareto Corner (<25 ms/step)", fontsize=8.0, color="#166534", fontweight="bold")

    for key, label, col, offset in methods_a:
        ms = cmp[key]["plan_ms_median"]
        dock = cmp[key]["dock_success_pct"]
        seated = cmp[key]["strict_seated_dock_pct"]
        # Vertical connector if dock != seated
        if abs(dock - seated) > 1.5:
            ax.plot([ms, ms], [seated, dock], color=col, lw=1.6, alpha=0.55, zorder=2)
        ax.scatter([ms], [dock], s=115, color=col, edgecolor="#0F172A", linewidth=1.0, zorder=4)
        ax.scatter([ms], [seated], s=75, marker="D", facecolor="white", edgecolor=col, linewidth=1.8, zorder=5)

    # Explicit non-overlapping text annotations
    ann_specs = [
        ("vanilla_l2_cem", "Vanilla L2 CEM\n3.3% / 0% @ 195 ms", (194.87, 3.3), (120, 16), "right"),
        ("hierarchical_clearance_mppi", "Track 4 Hier. MPPI\n100% / 96.7% @ 269 ms", (268.96, 96.7), (255, 76), "right"),
        ("lewam_planner", "LeWAM (Grad)\n100% / 40.0% @ 202 ms", (201.50, 40.0), (140, 38), "right"),
        ("lewam_reactive", "LeWAM (Reactive)\n100% / 73.3% @ 35.2 ms", (35.24, 73.3), (45, 58), "left"),
        ("intact_safety_filter", "INTACT + Safety Filter\n100% / 100% @ 18.0 ms (15.0×)", (17.97, 100.0), (20, 82), "left"),
        ("intact_direct", "INTACT Direct\n100% / 100% @ 7.01 ms (38.4×)", (7.01, 100.0), (6.0, 40), "left"),
    ]
    for key, txt, xy, xytext, ha in ann_specs:
        col = dict((k, c) for k, _, c, _ in methods_a)[key]
        ax.annotate(
            txt,
            xy=xy,
            xytext=xytext,
            ha=ha,
            va="center",
            fontsize=8.0,
            fontweight="bold" if "intact" in key else "normal",
            color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=col, lw=1.0, alpha=0.94),
            arrowprops=dict(arrowstyle="-|>", color=col, lw=1.1, shrinkA=2, shrinkB=6),
            zorder=6,
        )

    ax.set_xscale("log")
    ax.set_xlim(4.5, 420)
    ax.set_ylim(-6, 114)
    ax.set_xticks([5, 10, 20, 50, 100, 250])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("Planning Latency on CPU (ms / step, log scale — lower is faster)")
    ax.set_ylabel("Closed-Loop Task Success Rate (%)")
    ax.set_title("(a) dock3d Cross-Barrier Speed-vs-Accuracy Frontier (30 Tasks)")
    ax.grid(True, which="major", alpha=0.65)
    h1 = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#334155", markeredgecolor="#0F172A", markersize=8, label="Docking Success (d < 0.38)")
    h2 = plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="white", markeredgecolor="#334155", markeredgewidth=1.6, markersize=7, label="Strict Seated (d < 0.25, clr < 0.12)")
    ax.legend(handles=[h1, h2], loc="lower left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.0)

    # =======================================================================
    # Panel (b): dock3d Distance Reduction & Barrier Collision Rate
    # =======================================================================
    ax = axes[0, 1]
    order_b = [
        ("vanilla_l2_cem", "Vanilla L2\nCEM (Exp 2)"),
        ("hierarchical_clearance_mppi", "Track 4\nHier. MPPI"),
        ("lewam_planner", "LeWAM\n(Grad)"),
        ("lewam_reactive", "LeWAM\n(Reactive)"),
        ("intact_safety_filter", "INTACT +\nSafety Filter"),
        ("intact_direct", "INTACT\n(Direct)"),
    ]
    x = np.arange(len(order_b))
    w = 0.36
    dist_red = [cmp[k]["dist_reduction_pct"] for k, _ in order_b]
    obs_col = [cmp[k]["barrier_collision_step_pct"] for k, _ in order_b]

    b1 = ax.bar(x - w / 2, dist_red, w, color="#0EA5E9", edgecolor="#0369A1", linewidth=0.8, label="Distance Reduction % (higher better)")
    b2 = ax.bar(x + w / 2, obs_col, w, color="#EF4444", edgecolor="#991B1B", linewidth=0.8, label="Barrier Collision Step % (lower better)")

    for rect, v in zip(b1, dist_red):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#0369A1")
    for rect, v in zip(b2, obs_col):
        lbl = "0.0%" if v == 0.0 else f"{v:.1f}%"
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            max(v, 0.0) + 1.8,
            lbl,
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
            color="#15803D" if v == 0.0 else "#B91C1C",
        )

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in order_b], fontsize=8.3)
    ax.set_ylim(0, 132)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("(b) dock3d Precision vs. Barrier Collision Safety (Live Rust BVH)")
    ax.grid(True, axis="y", alpha=0.65)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.8)

    # Highlight 0.0% collisions callout cleanly in top-right open space above all bars
    ax.text(
        0.985,
        0.96,
        "0.00% barrier collisions across all 4\nCleanJepa v0.3.1 planners (0 / 2,880 steps!)",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.8,
        color="#166534",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="#F0FDF4", ec="#22C55E", lw=1.0),
    )

    # =======================================================================
    # Panel (c): SplitJEPA Invariant vs. Variant Subspace & Zero-Shot Real-STL DFM
    # =======================================================================
    ax = axes[1, 0]
    stl = mb["zero_shot_real_stl_dfm"]["representations"]
    reps_c = [
        ("raw_pmm", "Raw Model B\n(2304d)"),
        ("blockrot_z_inv", "SplitJEPA\nBlockRot z_inv\n(168d)"),
        ("blockrot_z_var", "SplitJEPA\nBlockRot z_var\n(88d)"),
        ("split_z_inv", "SplitJEPA\nProj z_inv\n(512d)"),
        ("split_z_var", "SplitJEPA\nProj z_var\n(256d)"),
        ("split_z_inv_meanpool", "SplitJEPA\nz_inv Mean\n(128d)"),
    ]
    xc = np.arange(len(reps_c))
    w = 0.35
    mean_auc = [stl[k]["ood_real_stl_mean_auroc"] for k, _ in reps_c]
    prnt_auc = [stl[k]["ood_printable_auroc"] for k, _ in reps_c]

    cols_mean = ["#64748B", "#059669", "#CBD5E1", "#0D9488", "#CBD5E1", "#10B981"]
    cols_prnt = ["#475569", "#2563EB", "#94A3B8", "#1D4ED8", "#94A3B8", "#3B82F6"]

    bars_m = ax.bar(xc - w / 2, mean_auc, w, color=cols_mean, edgecolor="#1E293B", linewidth=0.75, label="Real-STL 5-Check Mean AUROC")
    bars_p = ax.bar(xc + w / 2, prnt_auc, w, color=cols_prnt, edgecolor="#1E293B", linewidth=0.75, alpha=0.88, label="Real-STL Printable AUROC")

    for rect, v in zip(bars_m, mean_auc):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#0F172A")
    for rect, v in zip(bars_p, prnt_auc):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=7.4, color="#1E3A8A")

    ax.axhline(stl["raw_pmm"]["ood_real_stl_mean_auroc"], color="#64748B", linestyle=":", linewidth=1.1, alpha=0.8)
    ax.set_xticks(xc)
    ax.set_xticklabels([lbl for _, lbl in reps_c], fontsize=7.8)
    ax.set_ylim(0.55, 1.07)
    ax.set_ylabel("Zero-Shot Real-STL AUROC (20 Meshes / 160 Configs)")
    ax.set_title("(c) SplitJEPA Subspace Separation & Zero-Shot Real-STL DFM Transfer")
    ax.grid(True, axis="y", alpha=0.65)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.6)

    # Compact verified subspace summary box cleanly in open top-right band (y > 0.92)
    vr = mb["heldout_orbit_view_variance_ratio"]
    br64 = mb["splitjepa_block_recovery"]["posthoc_block_rot_64"]
    box_txt = (
        f"Held-Out Orbit View-Variance Ratio (↓ invariant):\n"
        f"raw: {vr['raw_pmm']:.4f} → SplitProj z_inv: {vr['split_z_inv']:.4f} (12.5×↓) vs z_var: {vr['split_z_var']:.4f}\n"
        f"BlockRot Fam: {br64['cross_table']['z_inv_to_family_acc_pct']:.1f}% (inv) vs {br64['cross_table']['z_var_to_family_acc_pct']:.1f}% (var) | purity={br64['block_recovery_cad6_el1']['block_purity']:.3f}"
    )
    ax.text(
        0.985,
        0.975,
        box_txt,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.1,
        color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.30", fc="#F8FAFC", ec="#94A3B8", lw=0.9, alpha=0.96),
    )

    # =======================================================================
    # Panel (d): DSReg & SplitJEPA Factor Disentanglement (MCC & Sparsity)
    # =======================================================================
    ax = axes[1, 1]
    dt = mb["disentanglement_table"]
    reps_d = [
        ("model_a_pmm_576", "Model A\nOrbit\n(576d)"),
        ("model_b_pmm_576", "Model B\nMorph\n(576d)"),
        ("model_b_white_16", "Model B\nPCA-W\n(16d)"),
        ("dsreg_posthoc_16", "DSReg\nfit_rot\n(16d)"),
        ("dsreg_trained_head_16", "DSReg\nHead+Refit\n(16d)"),
        ("splitjepa_blockrot_64", "SplitJEPA\nBlockRot\n(64d)"),
        ("splitjepa_projector_192", "SplitJEPA\nSplitProj\n(192d)"),
    ]
    xd = np.arange(len(reps_d))
    w = 0.26
    mcc_cad6 = [dt[k]["mcc_phys_cad6"] for k, _ in reps_d]
    mcc_p4wf = [dt[k]["mcc_within_fam_p4"] for k, _ in reps_d]
    fam_norm = [dt[k]["family_acc_pct"] / 100.0 for k, _ in reps_d]

    bm1 = ax.bar(xd - w, mcc_cad6, w, color="#6366F1", edgecolor="#312E81", linewidth=0.7, label="MCC: Physical CAD 6D")
    bm2 = ax.bar(xd, mcc_p4wf, w, color="#0D9488", edgecolor="#115E59", linewidth=0.7, label="MCC: Within-Family 4D (p0..p3)")
    bm3 = ax.bar(xd + w, fam_norm, w, color="#F59E0B", edgecolor="#92400E", linewidth=0.7, label="7-Family Linear Acc (÷100)")

    for bars, vals, col in [
        (bm1, mcc_cad6, "#312E81"),
        (bm2, mcc_p4wf, "#115E59"),
        (bm3, fam_norm, "#92400E"),
    ]:
        for rect, v in zip(bars, vals):
            ax.text(rect.get_x() + rect.get_width() / 2, v + 0.010, f"{v:.2f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=col)

    ax.set_xticks(xd)
    ax.set_xticklabels([lbl for _, lbl in reps_d], fontsize=7.6)
    ax.set_ylim(0, 0.74)
    ax.set_ylabel("Disentanglement MCC / Normalized Accuracy")
    ax.set_title("(d) DSReg vs. SplitJEPA CAD Factor Disentanglement (1,000 Parts)")
    ax.grid(True, axis="y", alpha=0.65)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.4, ncol=3)

    ds_c = mb["dsreg_criteria"]["posthoc_16d"]
    note_d = (
        f"DSReg Jacobian L1: {ds_c['criterion_before']:.4f} → {ds_c['criterion_after']:.4f} (-{ds_c['reduction_pct']:.2f}%) — "
        f"pixel-L1 sparsity did not lift CAD MCC (elevation R²=0.97 dominates pixels);\n"
        f"SplitJEPA SplitProj boosted Physical CAD6 MCC 0.190→0.252 (+32.5%) & within-family p0..p3 MCC 0.463→0.483."
    )
    ax.text(
        0.50,
        0.875,
        note_d,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=7.1,
        color="#1E293B",
        bbox=dict(boxstyle="round,pad=0.28", fc="#FFFBEB", ec="#D97706", lw=0.85, alpha=0.96),
    )

    fig.savefig(OUT_PNG, dpi=200)
    plt.close(fig)
    print(f"[Move 1] Rendered 4-panel figure -> {OUT_PNG}", flush=True)


if __name__ == "__main__":
    main()
