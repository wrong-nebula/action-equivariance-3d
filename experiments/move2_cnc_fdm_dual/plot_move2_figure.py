"""Render publication-grade 4-panel Move 2 figure (`move2_dual_cnc_fdm.png`).

Panels:
  (a) Zero-Shot CNC Machining DFM AUROC (Procedural ID & Unseen Real Meshes)
  (b) Dual-Process Routing (4-Way Accuracy/Macro-F1 + Forma-DFM-Tiny-v2 Confusion Matrix)
  (c) Example Parts Classified by Manufacturing Process (FDM-Only, CNC-Only, Both, Neither)
  (d) Rigid Assembly Typed Handoff Verification (dock3d pixel-only predicted vs Forma BVH verified clearance)
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
EXP_ROOT = SCRIPT_DIR.parent
os.environ.setdefault("MPLCONFIGDIR", str(EXP_ROOT / ".mplconfig"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

MASTER_JSON = SCRIPT_DIR / "move2_dual_cnc_fdm.json"
BRIDGE_JSON = SCRIPT_DIR / "rigid_assembly_bridge.json"
EXAMPLES_NPZ = SCRIPT_DIR / "_example_quartets.npz"
OUT_PNG = SCRIPT_DIR / "move2_dual_cnc_fdm.png"

COL_UNTRAINED = "#94a3b8"
COL_MODEL_B = "#3b82f6"
COL_TINY_V2 = "#0f766e"
COL_ACCENT = "#d97706"
COL_RED = "#dc2626"
COL_GREEN = "#15803d"
COL_SLATE = "#1e293b"


def fmt_p(p: float | None) -> str:
    if p is None:
        return "n/a"
    if p < 0.001:
        return "p<0.001"
    return f"p={p:.3f}"


def main() -> None:
    data = json.loads(MASTER_JSON.read_text(encoding="utf-8"))
    bridge = data.get("rigid_assembly_bridge")
    if bridge is None and BRIDGE_JSON.exists():
        bridge = json.loads(BRIDGE_JSON.read_text(encoding="utf-8"))
        data["rigid_assembly_bridge"] = bridge
        MASTER_JSON.write_text(json.dumps(data, indent=2), encoding="utf-8")
    assert bridge is not None, "Missing rigid_assembly_bridge results"

    ex_imgs = np.load(EXAMPLES_NPZ)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 11.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.9,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "figure.facecolor": "white",
    })

    fig = plt.figure(figsize=(17.2, 11.8), dpi=220)
    outer = gridspec.GridSpec(
        2, 2, figure=fig,
        left=0.052, right=0.982, top=0.880, bottom=0.058,
        wspace=0.22, hspace=0.33,
        height_ratios=[1.0, 1.12],
        width_ratios=[1.12, 1.0],
    )

    # Global suptitle
    fig.suptitle(
        "Move 2: forma-cad Dual-Process CNC + FDM Visual DFM Screening & Verified Rigid Assembly Bridge",
        fontsize=14.2, fontweight="bold", color="#0f172a", y=0.978,
    )
    fig.text(
        0.5, 0.948,
        "Zero-shot frozen 4-view tomo12 ViT-Tiny-p8 (3.65M) transfer to unseen 3-axis CNC machining physics + Track 4 pixel-only dock3d typed handoff",
        ha="center", va="center", fontsize=10.1, color="#475569",
    )

    models = data["models"]
    m_keys = ["untrained_vit", "exp7b_model_b", "forma_dfm_tiny_v2"]
    m_names = ["Untrained ViT-T (3.65M)", "Exp 7b Model B (3.65M)", "Forma-DFM-Tiny-v2 (3.65M)"]
    m_cols = [COL_UNTRAINED, COL_MODEL_B, COL_TINY_V2]

    # =========================================================================
    # PANEL (a): Zero-Shot CNC Machining DFM AUROC (ID & Real Unseen Meshes)
    # =========================================================================
    ax_a = fig.add_subplot(outer[0, 0])
    id_checks = [
        ("cnc_machinable", "Machinable"),
        ("bore_depth_ratio", "Bore L/D"),
        ("internal_corner_radius", "Int. Corner"),
        ("thin_wall_chatter", "Chatter\nWall"),
        ("setup_accessibility", "Multi-\nSetup"),
    ]
    real_checks = [
        ("cnc_machinable", "Machinable"),
        ("bore_depth_ratio", "Bore L/D"),
        ("internal_corner_radius", "Int. Corner"),
        ("thin_wall_chatter", "Chatter\nWall"),
    ]

    # Build x-positions with a clean gap between ID and Real sections
    x_id = np.arange(len(id_checks), dtype=float)
    x_real = np.arange(len(real_checks), dtype=float) + len(id_checks) + 0.75
    x_all = np.concatenate([x_id, x_real])
    x_labels = [lbl for _, lbl in id_checks] + [lbl for _, lbl in real_checks]

    bar_w = 0.255
    for mi, (mk, mn, mc) in enumerate(zip(m_keys, m_names, m_cols)):
        vals_id = [models[mk]["cnc_checks"][ck]["id_auroc"] or 0.5 for ck, _ in id_checks]
        vals_re = [models[mk]["cnc_checks"][ck]["real_auroc"] or 0.5 for ck, _ in real_checks]
        vals = vals_id + vals_re
        offs = x_all + (mi - 1) * bar_w
        bars = ax_a.bar(offs, vals, width=bar_w * 0.94, color=mc, edgecolor="white", linewidth=0.5, label=mn, zorder=3)
        # Annotate Tiny-v2 bars cleanly on top
        if mk == "forma_dfm_tiny_v2":
            for b, v in zip(bars, vals):
                ax_a.text(
                    b.get_x() + b.get_width() / 2.0,
                    min(v + 0.015, 1.03),
                    f"{v:.2f}",
                    ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=COL_TINY_V2,
                )

    sep_x = len(id_checks) - 0.12
    ax_a.axvline(sep_x, color="#64748b", linestyle="--", linewidth=1.1, zorder=2)
    ax_a.axhline(0.50, color="#94a3b8", linestyle=":", linewidth=0.9, zorder=1)
    ax_a.set_ylim(0.18, 1.16)
    ax_a.set_xticks(x_all)
    ax_a.set_xticklabels(x_labels, fontsize=8.3)
    ax_a.set_ylabel("Zero-Shot Linear Probe AUROC")
    ax_a.grid(axis="y", color="#e2e8f0", linewidth=0.7, zorder=0)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.set_title("(a) Zero-Shot 3-Axis CNC Machining DFM AUROC (Zero Retraining)", loc="left", pad=8)

    # Section banners inside top headroom with generous clearance from divider
    boot_id = data["bootstrap"]["cnc_mean_id"]["forma_dfm_tiny_v2_vs_untrained_vit"]
    boot_re = data["bootstrap"]["cnc_mean_real"]["forma_dfm_tiny_v2_vs_untrained_vit"]
    ax_a.text(
        float(np.mean(x_id)) - 0.08, 1.105,
        f"Procedural ID (N=200) · Mean Δ={boot_id['delta_mean']:+.3f} ({fmt_p(boot_id['p_two_sided'])})",
        ha="center", va="center", fontsize=7.8, fontweight="bold", color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#f1f5f9", edgecolor="#cbd5e1", lw=0.7),
    )
    ax_a.text(
        float(np.mean(x_real)) + 0.06, 1.105,
        f"Real Meshes (160 cfg) · Δ={boot_re['delta_mean']:+.3f} ({fmt_p(boot_re['p_two_sided'])})",
        ha="center", va="center", fontsize=7.8, fontweight="bold", color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#ecfdf5", edgecolor="#a7f3d0", lw=0.7),
    )
    # Place shared 3-model legend cleanly at top-center above Panels (a) and (b)
    handles, labels = ax_a.get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.50, 0.927),
        ncol=3, frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=8.8,
    )

    # =========================================================================
    # PANEL (b): Dual-Process Routing (Accuracy/Macro-F1 + Confusion Matrix)
    # =========================================================================
    sub_b = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0, 1], width_ratios=[1.12, 1.0], wspace=0.28)
    ax_b1 = fig.add_subplot(sub_b[0, 0])
    ax_b2 = fig.add_subplot(sub_b[0, 1])

    metrics_b = [
        ("ID Acc", lambda mk: models[mk]["routing_4way"]["id"]["accuracy"]),
        ("ID F1", lambda mk: models[mk]["routing_4way"]["id"]["macro_f1"]),
        ("Real Acc", lambda mk: models[mk]["routing_4way"]["real"]["accuracy"]),
        ("Real F1", lambda mk: models[mk]["routing_4way"]["real"]["macro_f1"]),
    ]
    xb = np.arange(len(metrics_b), dtype=float)
    bw = 0.255
    for mi, (mk, mn, mc) in enumerate(zip(m_keys, m_names, m_cols)):
        vals = [fn(mk) * 100.0 for _, fn in metrics_b]
        bars = ax_b1.bar(xb + (mi - 1) * bw, vals, width=bw * 0.93, color=mc, edgecolor="white", linewidth=0.5, label=mn, zorder=3)
        for b, v in zip(bars, vals):
            if mk == "forma_dfm_tiny_v2":
                ax_b1.text(
                    b.get_x() + b.get_width() / 2.0, v + 1.6,
                    f"{v:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=COL_TINY_V2,
                )

    ax_b1.axhline(25.0, color="#94a3b8", linestyle=":", linewidth=0.9, zorder=1)
    ax_b1.text(-0.42, 26.8, "Chance (25%)", ha="left", va="bottom", fontsize=7.3, color="#64748b",
               bbox=dict(boxstyle="round,pad=0.10", facecolor="white", alpha=0.85, edgecolor="none"))
    ax_b1.set_ylim(0, 104)
    ax_b1.set_xticks(xb)
    ax_b1.set_xticklabels([m[0] for m in metrics_b], fontsize=8.4)
    ax_b1.set_ylabel("4-Way Routing Score (%)")
    ax_b1.grid(axis="y", color="#e2e8f0", linewidth=0.7, zorder=0)
    ax_b1.spines["top"].set_visible(False)
    ax_b1.spines["right"].set_visible(False)
    r_boot_id = data["bootstrap"]["routing_id"]["forma_dfm_tiny_v2_vs_untrained_vit"]["accuracy"]
    ax_b1.set_title("(b) 4-Way Process Routing", loc="left", pad=8)
    ax_b1.text(
        0.5, 0.93,
        f"ID Acc Δ={r_boot_id['delta_mean']*100:+.1f} pp ({fmt_p(r_boot_id['p_two_sided'])})",
        transform=ax_b1.transAxes, ha="center", va="center", fontsize=7.9, fontweight="bold",
        color="#0f172a", bbox=dict(boxstyle="round,pad=0.22", facecolor="#f1f5f9", edgecolor="#cbd5e1", lw=0.7),
    )

    # Confusion Matrix (Forma-DFM-Tiny-v2 on held-out ID 200 parts)
    cm = np.array(models["forma_dfm_tiny_v2"]["routing_4way"]["id"]["confusion_matrix"], dtype=float)
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
    cm_norm = cm / row_sums
    im = ax_b2.imshow(cm_norm, cmap="Teal" if "Teal" in plt.colormaps() else "YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
    short_cls = ["Neither", "FDM\nOnly", "CNC\nOnly", "Both"]
    ax_b2.set_xticks(range(4))
    ax_b2.set_yticks(range(4))
    ax_b2.set_xticklabels(short_cls, fontsize=8.0)
    ax_b2.set_yticklabels(short_cls, fontsize=8.0)
    ax_b2.set_xlabel("Predicted Process", fontsize=8.5, labelpad=4)
    ax_b2.set_ylabel("True Oracle Process", fontsize=8.5, labelpad=2)
    ax_b2.set_title("Tiny-v2 Confusion (ID, N=200)", loc="left", fontsize=9.8, fontweight="bold", pad=8)
    for r in range(4):
        for c in range(4):
            val = int(cm[r, c])
            pct = cm_norm[r, c] * 100.0
            txt_col = "white" if cm_norm[r, c] > 0.52 else "#0f172a"
            ax_b2.text(
                c, r, f"{val}\n({pct:.0f}%)",
                ha="center", va="center", fontsize=7.6, fontweight="bold" if r == c else "normal", color=txt_col,
            )

    # =========================================================================
    # PANEL (c): Visual Quartet of Example Parts by Manufacturing Process
    # =========================================================================
    # Use a nested gridspec with a thin top title spacer so tile pills never touch panel title
    c_wrap = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[1, 0], height_ratios=[0.06, 0.94], hspace=0.10)
    ax_c_title = fig.add_subplot(c_wrap[0, 0])
    ax_c_title.set_axis_off()
    ax_c_title.text(
        0.0, 0.45,
        "(c) Example Held-Out Parts Classified by Process (Iso + tomo12 Z-Sweep & Exact Dual Oracles)",
        ha="left", va="center", fontsize=10.8, fontweight="bold", color="#0f172a",
    )
    sub_c = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=c_wrap[1, 0], wspace=0.14, hspace=0.44)

    pill_styles = {
        "FDM_Only": ("#1d4ed8", "#eff6ff", "#93c5fd"),
        "CNC_Only": ("#b45309", "#fffbeb", "#fcd34d"),
        "Both": ("#15803d", "#f0fdf4", "#86efac"),
        "Neither": ("#b91c1c", "#fef2f2", "#fca5a5"),
    }

    for idx, ex in enumerate(data["visual_examples"][:4]):
        r, c = divmod(idx, 2)
        ax_tile = fig.add_subplot(sub_c[r, c])
        lbl = ex["process_class"]
        quartet = ex_imgs[lbl]  # (4, 128, 128, 3): [iso_front_left, low_back_right, underside, tomo12]
        # Stitch View 0 (Iso Front-Left) and View 3 (tomo12 Z-Sweep) side-by-side with 4px divider
        sep = np.full((128, 4, 3), 240, dtype=np.uint8)
        pair_img = np.concatenate([quartet[0], sep, quartet[3]], axis=1)
        ax_tile.imshow(pair_img)
        ax_tile.set_xticks([])
        ax_tile.set_yticks([])

        fg, bg, border = pill_styles[lbl]
        for spine in ax_tile.spines.values():
            spine.set_edgecolor(border)
            spine.set_linewidth(1.8)

        fdm_str = "FDM: PASS" if ex["fdm_printable"] else "FDM: FAIL"
        cnc_str = f"CNC: {ex['cnc_overall'].upper()}"
        nice_lbl = lbl.replace("_", "-")
        pred_ok = "✓" if ex["v2_predicted_class"] == lbl else f"→{ex['v2_predicted_class'].replace('_', '-')}"
        ax_tile.set_title(
            f"{nice_lbl} ({pred_ok})  |  {fdm_str} · {cnc_str}",
            fontsize=8.5, fontweight="bold", color=fg, pad=4,
            bbox=dict(boxstyle="round,pad=0.18", facecolor=bg, edgecolor=border, lw=0.8),
        )
        # Compact bottom caption with family & triggered oracle flags
        flags = []
        if ex["fdm_flags"]:
            flags.append("FDM:" + ",".join(ex["fdm_flags"][:2]))
        if ex["cnc_flags"]:
            short_cnc = [
                f.replace("internal_corner_radius", "int_corner")
                 .replace("standard_drill_size", "drill_sz")
                 .replace("thin_wall_chatter", "chatter")
                 .replace("bore_depth_ratio", "bore_LD")
                 .replace("setup_accessibility", "setups")
                for f in ex["cnc_flags"][:2]
            ]
            flags.append("CNC:" + ",".join(short_cnc))
        flag_txt = " | ".join(flags) if flags else f"wall={ex['fdm_min_wall_mm']:.1f}mm, setups={ex['cnc_setup_count']}"
        ax_tile.set_xlabel(
            f"{ex['family']}  •  {flag_txt}",
            fontsize=7.2, color="#334155", labelpad=3,
        )
        # Subtle view sub-labels at top corners of image
        ax_tile.text(4, 11, "Iso", fontsize=6.8, fontweight="bold", color="white",
                     bbox=dict(boxstyle="round,pad=0.12", facecolor="#0f172a", alpha=0.65, edgecolor="none"))
        ax_tile.text(136, 11, "tomo12", fontsize=6.8, fontweight="bold", color="white",
                     bbox=dict(boxstyle="round,pad=0.12", facecolor="#0f172a", alpha=0.65, edgecolor="none"))

    # =========================================================================
    # PANEL (d): Rigid Assembly Typed Handoff Verification (Predicted vs BVH)
    # =========================================================================
    ax_d = fig.add_subplot(outer[1, 1])
    pts = bridge["scatter_points"]
    ts = np.asarray(pts["true_clr_socket"], dtype=float)
    ps = np.asarray(pts["pred_clr_socket"], dtype=float)
    to = np.asarray(pts["true_clr_obstacle"], dtype=float)
    po = np.asarray(pts["pred_clr_obstacle"], dtype=float)
    bsum = bridge["summary"]

    lim_max = max(float(ts.max()), float(ps.max()), float(to.max()), float(po.max())) * 1.06
    ax_d.plot([0, lim_max], [0, lim_max], linestyle="--", color="#64748b", linewidth=1.2, label="Exact Identity (y = x)", zorder=1)
    ax_d.scatter(
        ts, ps, s=22, alpha=0.72, color="#0f766e", edgecolors="white", linewidth=0.35,
        label=f"Socket Clr (MAE={bsum['pred_vs_verified_clr_socket_mae']:.3f}, R²={bsum['pred_vs_verified_clr_socket_r2']:.3f})",
        zorder=3,
    )
    ax_d.scatter(
        to, po, s=22, alpha=0.72, marker="^", color="#d97706", edgecolors="white", linewidth=0.35,
        label=f"Obstacle Clr (MAE={bsum['pred_vs_verified_clr_obstacle_mae']:.3f}, R²={bsum['pred_vs_verified_clr_obstacle_r2']:.3f})",
        zorder=4,
    )

    ax_d.set_xlim(-0.04, lim_max)
    ax_d.set_ylim(-0.04, lim_max)
    ax_d.set_xlabel("Exact Rust Forma BVH Verified Clearance (m)")
    ax_d.set_ylabel("Track 4 Pixel-Only Predicted Clearance (m)")
    ax_d.grid(True, color="#e2e8f0", linewidth=0.7, zorder=0)
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)
    ax_d.set_title("(d) Rigid Assembly Typed Handoff Verification (10 Cross-Barrier Episodes)", loc="left", pad=8)

    # Legend in upper-left, pass badge in lower-right (empty regions away from y=x diagonal!)
    ax_d.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8.0)

    pass_n = bsum["handoff_pass_count"]
    total_n = bsum["episodes_evaluated"]
    pass_pct = bsum["handoff_pass_rate_pct"]
    hinge_ok = "PASS" if bsum["hinge_forma_verified"] else "FAIL"
    contract_ok = "PASS" if bsum["goal_planner_contract_compliant"] else "FAIL"
    badge_bg = "#ecfdf5" if pass_n == total_n else "#fffbeb"
    badge_ec = "#10b981" if pass_n == total_n else "#f59e0b"
    badge_fg = "#065f46" if pass_n == total_n else "#92400e"

    badge_text = (
        f"Typed Handoff: {pass_n}/{total_n} ({pass_pct:.0f}%)\n"
        f"Barrier Collisions: {bsum['total_barrier_collisions']} / {bsum['frames_evaluated']} steps\n"
        f"Contact Match: Sock {bsum['contact_socket_agreement_pct']:.1f}% · Obs {bsum['contact_obstacle_agreement_pct']:.1f}%\n"
        f"hinge.forma WT: {hinge_ok} · Contract: {contract_ok}"
    )
    ax_d.text(
        0.975, 0.04, badge_text,
        transform=ax_d.transAxes, ha="right", va="bottom",
        fontsize=8.2, fontweight="bold", color=badge_fg,
        bbox=dict(boxstyle="round,pad=0.40", facecolor=badge_bg, edgecolor=badge_ec, lw=1.2),
        zorder=6,
    )

    fig.savefig(OUT_PNG, dpi=220)
    plt.close(fig)
    print(f"[Move 2 Figure] Saved 4-panel figure -> {OUT_PNG}", flush=True)


if __name__ == "__main__":
    main()
