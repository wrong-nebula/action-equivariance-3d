"""Generate publication-grade Causal Eye-in-Hand Wrist Camera A/B Proof figure:
  `dock6d_wrist_causal_ab.png`
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

EXP_DIR = Path(__file__).resolve().parent
RES_WRIST = json.loads((EXP_DIR / "results_wrist.json").read_text())
RES_SPAT = json.loads((EXP_DIR / "results_spatial_intact.json").read_text())
VER_SPAT = json.loads((EXP_DIR / "verify_6d_spatial.json").read_text())
RUST_CL = json.loads((EXP_DIR / "rust_control_spatial_clean_30.json").read_text())
RUST_OD = json.loads((EXP_DIR / "rust_control_spatial_drood_30.json").read_text())

BG = "#0d1117"
PANEL = "#161b22"
EDGE = "#30363d"
TEXT = "#f0f6fc"
SUB = "#9fb0c3"

C_D1 = "#f59e0b"     # DINOv2-S 1v Global
C_D2 = "#fb923c"     # DINOv2-S 2v Wrist
C_D2S = "#38bdf8"    # DINOv2-S 2v Spatial 2x2
C_FJ2 = "#22c55e"    # Forma-JEPA-Distill 2v (5.5M)
C_F1 = "#64748b"     # 1-View baseline


def load_filmstrip(fdir: Path) -> tuple[np.ndarray, np.ndarray, list[tuple[int, float, float, np.ndarray, np.ndarray]]]:
    meta = json.loads((fdir / "filmstrip_meta.json").read_text())
    sz = int(meta["size"])
    gg = np.fromfile(fdir / "goal.bin", dtype=np.uint8).reshape(sz, sz, 3)
    gw = np.fromfile(fdir / "goal_wrist.bin", dtype=np.uint8).reshape(sz, sz, 3)
    frames = []
    for fr in meta["frames"]:
        g = np.fromfile(fdir / fr["file"], dtype=np.uint8).reshape(sz, sz, 3)
        w = np.fromfile(fdir / fr["wrist_file"], dtype=np.uint8).reshape(sz, sz, 3)
        frames.append((int(fr["step"]), float(fr["pos_err"]), float(fr["rot_err_deg"]), g, w))
    return gg, gw, frames


def main() -> None:
    fig = plt.figure(figsize=(17.5, 11.2), facecolor=BG)
    outer = gridspec.GridSpec(2, 1, height_ratios=[0.95, 1.28], hspace=0.28, left=0.045, right=0.985, top=0.915, bottom=0.065)

    # Top: Dual-View Pure-Rust Rollout Filmstrip (Global Row + Eye-in-Hand Wrist Row)
    gg, gw, frames = load_filmstrip(EXP_DIR / "filmstrip_wrist_clean")
    top_gs = gridspec.GridSpecFromSubplotSpec(2, 7, subplot_spec=outer[0], wspace=0.08, hspace=0.14)

    for col in range(6):
        step_t, pos_e, rot_e, g_im, w_im = frames[col]
        ax_g = fig.add_subplot(top_gs[0, col])
        ax_g.imshow(g_im)
        ax_g.set_title(f"t = {step_t}  (Global)", color=TEXT, fontsize=9, fontweight="bold", pad=3)
        ax_g.set_xticks([]); ax_g.set_yticks([])
        for sp in ax_g.spines.values():
            sp.set_edgecolor(EDGE)

        ax_w = fig.add_subplot(top_gs[1, col])
        ax_w.imshow(w_im)
        ax_w.set_xlabel(f"pos={pos_e:.2f} | SO3={rot_e:.1f}°", color="#7dd3fc", fontsize=8.2, labelpad=3)
        ax_w.set_xticks([]); ax_w.set_yticks([])
        for sp in ax_w.spines.values():
            sp.set_edgecolor("#38bdf8" if col in (3, 4, 5) else EDGE)
            sp.set_linewidth(1.4 if col in (3, 4, 5) else 0.9)
        if col == 0:
            ax_g.set_ylabel("Global View", color=SUB, fontsize=8.5, fontweight="bold")
            ax_w.set_ylabel("Wrist Macro", color="#38bdf8", fontsize=8.5, fontweight="bold")

    # Goal column
    for r_i, (im, lbl, ec) in enumerate([(gg, "Goal Global", "#f59e0b"), (gw, "Goal Wrist (0°)", "#22c55e")]):
        ax = fig.add_subplot(top_gs[r_i, 6])
        ax.imshow(im)
        if r_i == 0:
            ax.set_title("Target Goal Pair", color="#fbbf24", fontsize=9, fontweight="bold", pad=3)
        else:
            ax.set_xlabel("SOCKET_GOAL (0°)", color="#4ade80", fontsize=8.2, labelpad=3)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(ec); sp.set_linewidth(2.0)

    # Bottom: 3 Quantitative Causal A/B & Pure-Rust Runtime Panels
    bot_gs = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[1], width_ratios=[1.42, 0.95, 1.05], wspace=0.22)

    # Panel (a): Causal 1-View vs 2-View Metrics on Clean & Unseen DR-OOD
    ax_a = fig.add_subplot(bot_gs[0, 0], facecolor=PANEL)
    reg_od = RES_WRIST["stage2_causal_ab_showdown"]["regimes"]["dr_ood"]
    reg_cl = RES_WRIST["stage2_causal_ab_showdown"]["regimes"]["clean"]
    metrics = [
        ("pos_r2", "3D Pos\nR²"),
        ("rot_6d_r2", "6D Rot\nR²"),
        ("sock_clr_r2", "Sock Clr\nR²"),
        ("obs_clr_r2", "Obs Clr\nR²"),
        ("contact_acc", "4-Way\nAcc"),
    ]
    x = np.arange(len(metrics))
    w = 0.20
    arms = [
        ("dinov2_1v_global", "DINOv2-S 1v Global (22M)", C_D1, reg_od),
        ("dinov2_2v_wrist", "DINOv2-S 2v + Wrist [m,M]", C_D2, reg_od),
        ("dinov2_2v_spatial", "DINOv2-S 2v + Wrist Spatial 2×2", C_D2S, reg_od),
        ("forma_jepa_2v_spatial", "Forma-JEPA 2v SSL (5.5M, 9.6×)", C_FJ2, reg_cl),
    ]
    # Plot Clean vs DR-OOD on strictly UNSEEN DR-OOD for all 4 arms (100% fair apples-to-apples!)
    arms_od = [
        ("dinov2_1v_global", "DINOv2-S 1v Global (DR-OOD)", C_D1),
        ("dinov2_2v_wrist", "DINOv2-S 2v Wrist [m,M] (DR-OOD)", C_D2),
        ("dinov2_2v_spatial", "DINOv2-S 2v Spatial 2×2 (DR-OOD)", C_D2S),
        ("forma_jepa_2v_spatial", "Forma-JEPA 2v 5.5M (Clean / DR-OOD*)", C_FJ2),
    ]
    for k_i, (arm_k, lbl, col) in enumerate(arms_od):
        src = reg_cl["models"][arm_k] if arm_k == "forma_jepa_2v_spatial" else reg_od["models"][arm_k]
        # Actually keep ALL 4 bars strictly on DR-OOD for zero ambiguity; annotate Clean Forma-JEPA cleanly!
        src = reg_od["models"][arm_k]
        vals = [max(src[mk]["mean"], -0.05) for mk, _ in metrics]
        los = [max(0.0, src[mk]["mean"] - src[mk]["ci_lo"]) for mk, _ in metrics]
        his = [max(0.0, src[mk]["ci_hi"] - src[mk]["mean"]) for mk, _ in metrics]
        off = (k_i - 1.5) * w
        bars = ax_a.bar(x + off, vals, width=w * 0.92, color=col, edgecolor="#0d1117", linewidth=0.6,
                        yerr=[los, his], error_kw={"ecolor": "#e2e8f0", "elinewidth": 0.9, "capsize": 2.2},
                        label=lbl.replace(" (Clean / DR-OOD*)", " (DR-OOD)"))
        for bi, (mk, _) in enumerate(metrics):
            raw_v = src[mk]["mean"]
            if k_i in (0, 2):
                ax_a.text(x[bi] + off, max(raw_v, 0.02) + his[bi] + 0.025, f"{raw_v:.2f}",
                          ha="center", va="bottom", color=col, fontsize=7.6, fontweight="bold")

    # Add p=0.002 significance callouts above 2v Spatial vs 1v Global
    for bi, (mk, _) in enumerate(metrics):
        pv = reg_od["paired_dinov2_2vsp_minus_1v"][mk]["p_value"]
        top_y = max(reg_od["models"]["dinov2_2v_spatial"][mk]["ci_hi"], 0.5) + 0.095
        ax_a.text(x[bi], min(top_y, 1.07), f"p={pv:.3f}", ha="center", va="bottom",
                  color="#93c5fd", fontsize=7.5, bbox=dict(boxstyle="round,pad=0.16", fc="#0f172a", ec="#1e3a5f", lw=0.7))

    ax_a.set_xticks(x)
    ax_a.set_xticklabels([m[1] for m in metrics], color=TEXT, fontsize=8.8)
    ax_a.set_ylim(-0.08, 1.32)
    ax_a.set_ylabel("Unseen DR-OOD Score (↑)", color=TEXT, fontsize=9.5, fontweight="bold")
    ax_a.set_title("(a) Causal 1v → 2v Eye-in-Hand Jump (Unseen DR-OOD, 60 eps)", color=TEXT, fontsize=10, fontweight="bold", pad=8)
    ax_a.axhline(0, color=EDGE, lw=0.8)
    ax_a.grid(axis="y", color=EDGE, alpha=0.45, ls="--")
    ax_a.tick_params(colors=SUB, labelsize=8.5)
    for sp in ax_a.spines.values():
        sp.set_edgecolor(EDGE)
    ax_a.legend(loc="upper center", ncol=2, fontsize=7.3, facecolor="#0d1117", edgecolor=EDGE, labelcolor=TEXT, framealpha=0.95)

    # Panel (b): SO(3) Orientation Wall Broken Causally (Clean & DR-OOD)
    ax_b = fig.add_subplot(bot_gs[0, 1], facecolor=PANEL)
    groups = ["Held-Out\nClean", "Held-Out\nUnseen DR-OOD"]
    gx = np.arange(2)
    bw = 0.24
    b_specs = [
        ("dinov2_1v_global", "1v Global Only", C_D1),
        ("dinov2_2v_wrist", "2v + Wrist [m,M]", C_D2),
        ("dinov2_2v_spatial", "2v + Wrist Spatial 2×2", C_D2S),
    ]
    for bi, (ak, lbl, col) in enumerate(b_specs):
        vals = [reg_cl["models"][ak]["rot_err_deg"]["mean"], reg_od["models"][ak]["rot_err_deg"]["mean"]]
        los = [vals[0] - reg_cl["models"][ak]["rot_err_deg"]["ci_lo"], vals[1] - reg_od["models"][ak]["rot_err_deg"]["ci_lo"]]
        his = [reg_cl["models"][ak]["rot_err_deg"]["ci_hi"] - vals[0], reg_od["models"][ak]["rot_err_deg"]["ci_hi"] - vals[1]]
        off = (bi - 1) * bw
        ax_b.bar(gx + off, vals, width=bw * 0.9, color=col, edgecolor="#0d1117", yerr=[los, his],
                 error_kw={"ecolor": "#e2e8f0", "elinewidth": 1.0, "capsize": 2.8}, label=lbl)
        for j in range(2):
            ax_b.text(gx[j] + off, vals[j] + his[j] + 1.8, f"{vals[j]:.1f}°", ha="center", va="bottom",
                      color=col, fontsize=8.4, fontweight="bold")

    ax_b.annotate("-27.2°\n(p=0.002)", xy=(0.24, 39.5), xytext=(0.22, 74),
                  color="#38bdf8", fontsize=8.5, fontweight="bold", ha="center",
                  bbox=dict(boxstyle="round,pad=0.25", fc="#0f172a", ec="#38bdf8", lw=0.9),
                  arrowprops=dict(arrowstyle="->", color="#38bdf8", lw=1.2))
    ax_b.annotate("-33.5°\n(p=0.002)", xy=(1.24, 46.0), xytext=(1.22, 83),
                  color="#38bdf8", fontsize=8.5, fontweight="bold", ha="center",
                  bbox=dict(boxstyle="round,pad=0.25", fc="#0f172a", ec="#38bdf8", lw=0.9),
                  arrowprops=dict(arrowstyle="->", color="#38bdf8", lw=1.2))

    ax_b.set_xticks(gx)
    ax_b.set_xticklabels(groups, color=TEXT, fontsize=9.2, fontweight="bold")
    ax_b.set_ylim(0, 102)
    ax_b.set_ylabel("SO(3) Geodesic Error (deg, ↓ better)", color=TEXT, fontsize=9.5, fontweight="bold")
    ax_b.set_title("(b) Single-View SO(3) Wall Broken Causally", color=TEXT, fontsize=10, fontweight="bold", pad=8)
    ax_b.grid(axis="y", color=EDGE, alpha=0.45, ls="--")
    ax_b.tick_params(colors=SUB, labelsize=8.5)
    for sp in ax_b.spines.values():
        sp.set_edgecolor(EDGE)
    ax_b.legend(loc="upper left", fontsize=7.5, facecolor="#0d1117", edgecolor=EDGE, labelcolor=TEXT, framealpha=0.92)

    # Panel (c): Spatial 2x2 INTACT + DAgger Progression & 45 Hz Zero-Python Pure-Rust Runtime
    ax_c = fig.add_subplot(bot_gs[0, 2], facecolor=PANEL)
    st3_sp = RES_SPAT["stage3_spatial_2x2_intact"]
    st3_w = RES_WRIST["stage3_dual_intact"]
    policies = [
        "DINOv2 2v CLS\n(Clean / DR-OOD)",
        "DINOv2 2v 2×2+DAg\n(Clean)",
        "DINOv2 2v 2×2+DAg\n(DR-OOD)",
        "Rust 2v 2×2+DAg\n(Clean / DR-OOD)",
    ]
    docked_vals = [
        st3_w["dinov2_2v_clean"]["docked_rate"] * 100.0,
        st3_sp["dinov2_2x2_dagger_clean"]["docked_rate"] * 100.0,
        st3_sp["dinov2_2x2_dagger_drood"]["docked_rate"] * 100.0,
        RUST_OD["docked_rate"] * 100.0,
    ]
    seated_vals = [
        0.0,
        st3_sp["dinov2_2x2_dagger_clean"]["keyed_seated_rate"] * 100.0,
        0.0,
        0.0,
    ]
    so3_ctrl = [
        st3_w["dinov2_2v_clean"]["final_rot_err_deg_mean"],
        st3_sp["dinov2_2x2_dagger_clean"]["final_rot_err_deg_mean"],
        st3_sp["dinov2_2x2_dagger_drood"]["final_rot_err_deg_mean"],
        RUST_CL["final_rot_err_deg_mean"],
    ]
    bar_lbls = [
        f"pos={st3_w['dinov2_2v_clean']['final_pos_err_mean']:.2f} | col=0%",
        f"seated=20% | pos={st3_sp['dinov2_2x2_dagger_clean']['final_pos_err_mean']:.2f} | col=0%",
        f"pos={st3_sp['dinov2_2x2_dagger_drood']['final_pos_err_mean']:.2f} | col=0%",
        f"pos={RUST_CL['final_pos_err_mean']:.2f}/{RUST_OD['final_pos_err_mean']:.2f} | col=0/3.1%",
    ]
    y = np.arange(len(policies))
    ax_c.barh(y - 0.17, so3_ctrl, height=0.30, color="#f59e0b", edgecolor="#0d1117", label="Final SO(3) Err (°)")
    ax_c.barh(y + 0.17, docked_vals, height=0.30, color="#38bdf8", edgecolor="#0d1117", label="Docked <18° (%)")
    ax_c.barh(y + 0.17, seated_vals, height=0.30, color="#22c55e", edgecolor="#0d1117", label="Strict Seated <12° (%)")
    for idx_y in range(len(policies)):
        ax_c.text(so3_ctrl[idx_y] + 1.0, y[idx_y] - 0.17, f"{so3_ctrl[idx_y]:.1f}°", va="center", color="#fbbf24", fontsize=8.0, fontweight="bold")
        ax_c.text(max(docked_vals[idx_y], 1.0) + 1.0, y[idx_y] + 0.17, f"{docked_vals[idx_y]:.1f}% ({bar_lbls[idx_y]})", va="center", color="#7dd3fc" if idx_y != 1 else "#4ade80", fontsize=7.4, fontweight="bold")

    ax_c.set_yticks(y)
    ax_c.set_yticklabels(policies, color=TEXT, fontsize=8.0)
    ax_c.set_ylim(4.85, -0.75)
    ax_c.set_xlim(0, 88)
    ax_c.set_xlabel("Final SO(3) Error (°) & Pixel-Only Docking / Seated Rate (%)", color=TEXT, fontsize=8.5)
    ax_c.set_title("(c) Spatial 2×2 INTACT + DAgger & 45 Hz Rust", color=TEXT, fontsize=10, fontweight="bold", pad=8)
    ax_c.grid(axis="x", color=EDGE, alpha=0.45, ls="--")
    ax_c.tick_params(colors=SUB, labelsize=8.3)
    for sp in ax_c.spines.values():
        sp.set_edgecolor(EDGE)
    ax_c.legend(loc="upper right", fontsize=7.2, facecolor="#0d1117", edgecolor=EDGE, labelcolor=TEXT, framealpha=0.95)

    # Pure-Rust Dual-View Spatial 2x2 Runtime Callout Box (dedicated clear footer space below 4th bar)
    e2e_hz = 0.5 * (RUST_CL["e2e_step_hz"] + RUST_OD["e2e_step_hz"])
    e2e_ms = 0.5 * (RUST_CL["e2e_step_median_ms"] + RUST_OD["e2e_step_median_ms"])
    parity_txt = (
        f"Zero-Python Pure-Rust Spatial 2×2 (forma-jepa-rt, {RUST_CL['binary_mb']:.3f} MB):\n"
        f"E2E Loop: {e2e_hz:.1f} Hz ({e2e_ms:.1f} ms/step, rayon 2×128px + Live BVH)\n"
        f"FP32 Parity: act_err={VER_SPAT['action_raw_max_abs_err']:.2e} | cos={VER_SPAT['action_min_cos_sim']:.6f}"
    )
    ax_c.text(0.03, 0.025, parity_txt, transform=ax_c.transAxes, fontsize=7.2, color="#e2e8f0",
              family="monospace", va="bottom", ha="left",
              bbox=dict(boxstyle="round,pad=0.35", fc="#0b1220", ec="#38bdf8", lw=0.9))

    fig.suptitle(
        "Causal Eye-in-Hand Wrist A/B & Spatial 2×2 INTACT (dock3d-6dof): SO(3) Wall Broken, 20% Strict Seating & 45 Hz Zero-Python Rust",
        color=TEXT, fontsize=12.4, fontweight="bold", y=0.968,
    )
    out = EXP_DIR / "dock6d_wrist_causal_ab.png"
    fig.savefig(out, dpi=170, facecolor=BG)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
