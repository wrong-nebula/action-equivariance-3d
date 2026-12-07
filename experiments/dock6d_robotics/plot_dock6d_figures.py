"""Generate visually verified publication figures for the flagship `dock3d-6dof` benchmark:
  1. `dock6d_dinov2_showdown.png`
  2. `dock6d_rust_closed_loop_6dof.png`
"""

from __future__ import annotations

import base64
import json
import subprocess
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

EXP_DIR = Path(__file__).resolve().parent
WORKTREE_ROOT = EXP_DIR.parents[2]
FORMA_BIN = WORKTREE_ROOT / "target" / "release" / "forma-jepa"

RESULTS_JSON = EXP_DIR / "results.json"
VERIFY_6D_JSON = EXP_DIR / "verify_6d.json"
RUST_CLEAN_JSON = EXP_DIR / "rust_control_clean_30.json"
RUST_DROOD_JSON = EXP_DIR / "rust_control_drood_30.json"
FILM_CLEAN_DIR = EXP_DIR / "filmstrip_clean"
FILM_DROOD_DIR = EXP_DIR / "filmstrip_drood"

BG = "#0d1117"
PANEL = "#161b22"
EDGE = "#30363d"
TEXT = "#f0f6fc"
SUB = "#9fb0c3"

C_UNTRAINED = "#64748b"
C_DINOV2 = "#f59e0b"
C_FORMA = "#22c55e"
C_RUST = "#38bdf8"
C_CEM = "#a855f7"
C_RAND = "#ef4444"
C_ORACLE = "#94a3b8"


def render_regime_strip() -> list[tuple[str, np.ndarray]]:
    proc = subprocess.Popen(
        [str(FORMA_BIN), "server-dock6d"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    assert proc.stdin is not None and proc.stdout is not None
    specs = [
        ("Clean (Canonical)", [-0.82, -0.22, 0.56, 0.35, -0.28, 1.15], "clean", 0),
        ("DR Train (±8°)", [0.22, 0.15, 0.92, -0.28, 0.24, -0.75], "dr", 107),
        ("DR-OOD Unseen (±12°)", [-0.74, 0.30, 0.68, 0.40, 0.30, -1.55], "dr_ood", 301),
    ]
    out = []
    for label, pose, dr, seed in specs:
        req = {"cmd": "reset", "pose": pose, "domain_rand": dr, "dr_seed": seed, "size": 192}
        proc.stdin.write(json.dumps(req) + "\n")
        proc.stdin.flush()
        resp = json.loads(proc.stdout.readline())
        rgb = np.frombuffer(base64.b64decode(resp["rgb_b64"]), dtype=np.uint8).reshape(192, 192, 3)
        out.append((label, rgb))
    proc.stdin.write('{"cmd":"quit"}\n')
    proc.stdin.flush()
    proc.wait()
    return out


def fmt_p(p: float) -> str:
    if p <= 0.002:
        return "p≤.002"
    if p < 0.01:
        return f"p={p:.3f}"
    return f"p={p:.2f}"


def plot_showdown(results: dict[str, Any]) -> None:
    sd = results["stage2_perception_showdown"]
    fig = plt.figure(figsize=(17.2, 8.0), dpi=180, facecolor=BG)
    outer = gridspec.GridSpec(1, 3, width_ratios=[1.65, 1.0, 1.15], wspace=0.22, left=0.045, right=0.985, top=0.81, bottom=0.09)

    # Panel (a): Stacked Clean (top) & Unseen DR-OOD (bottom) 6-DoF perception metrics
    gs_a = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0], hspace=0.36)
    metric_specs = [
        ("pos_r2", "3D Pos\nR²"),
        ("rot_6d_r2", "6D Rot\nR²"),
        ("sock_clr_r2", "BVH Sock\nClr R²"),
        ("obs_clr_r2", "BVH Obs\nClr R²"),
        ("contact_f1", "4-Way Key\nContact F1"),
    ]
    p_forma = sd["params_m"]["forma_jepa_dock6d"]
    p_dino = sd["params_m"]["dinov2_small"]
    size_ratio = p_dino / max(p_forma, 1e-6)
    models = [
        ("untrained_vit_tiny", f"Untrained ViT-Tiny-p8 ({sd['params_m']['untrained_vit_tiny']:.2f}M)", C_UNTRAINED),
        ("dinov2_small", f"Frozen DINOv2-Small ({p_dino:.2f}M @ 224px)", C_DINOV2),
        ("forma_jepa_dock6d", f"Forma-JEPA dock6d ({p_forma:.2f}M @ 128px)", C_FORMA),
    ]
    x = np.arange(len(metric_specs))
    w = 0.255
    legend_handles = []
    legend_labels = []

    for r_idx, (rkey, rtitle) in enumerate([
        ("clean", "(a1) Held-Out Clean Test Split (60 eps, 1,200 frames)"),
        ("dr_ood", "(a2) Held-Out Unseen DR-OOD Split (Unseen Palettes + ±12° Cam)"),
    ]):
        ax = fig.add_subplot(gs_a[r_idx])
        ax.set_facecolor(PANEL)
        reg = sd["regimes"][rkey]
        for m_idx, (mkey, mlabel, col) in enumerate(models):
            vals = [reg["models"][mkey][mk]["mean"] for mk, _ in metric_specs]
            lo = [max(0.0, reg["models"][mkey][mk]["mean"] - reg["models"][mkey][mk]["ci_lo"]) for mk, _ in metric_specs]
            hi = [max(0.0, reg["models"][mkey][mk]["ci_hi"] - reg["models"][mkey][mk]["mean"]) for mk, _ in metric_specs]
            bars = ax.bar(
                x + (m_idx - 1) * w,
                vals,
                width=w * 0.92,
                color=col,
                edgecolor="#0b0f14",
                linewidth=0.7,
                yerr=[lo, hi],
                capsize=2.5,
                error_kw={"ecolor": "#e2e8f0", "elinewidth": 0.9, "capthick": 0.9},
                label=mlabel if r_idx == 0 else None,
            )
            if r_idx == 0:
                legend_handles.append(bars[0])
                legend_labels.append(mlabel)
            for bi, bar in enumerate(bars):
                v = vals[bi]
                ypos = max(v, 0.0) + hi[bi] + 0.025
                if mkey == "forma_jepa_dock6d":
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        ypos,
                        f"{v:.2f}",
                        ha="center",
                        va="bottom",
                        fontsize=7.8,
                        fontweight="bold",
                        color="#86efac",
                    )
                elif mkey == "dinov2_small":
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        ypos,
                        f"{v:.2f}",
                        ha="center",
                        va="bottom",
                        fontsize=7.3,
                        color="#fde68a",
                    )

        # Annotate paired bootstrap p-value above each metric group
        for bi, (mk, _) in enumerate(metric_specs):
            pv = reg["paired_vs_dinov2"][mk]["p_value"]
            top_v = max(
                reg["models"]["dinov2_small"][mk]["ci_hi"],
                reg["models"]["forma_jepa_dock6d"][mk]["ci_hi"],
            )
            ax.text(
                x[bi],
                min(1.13, top_v + 0.12),
                fmt_p(pv),
                ha="center",
                va="bottom",
                fontsize=7.0,
                color="#cbd5e1",
                bbox={"boxstyle": "round,pad=0.14", "facecolor": "#1e293b", "edgecolor": "#334155", "lw": 0.5},
            )

        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in metric_specs], fontsize=8.4, color=TEXT)
        ax.set_ylim(-0.08, 1.26)
        ax.set_ylabel("Score (↑)", fontsize=8.8, color=SUB)
        ax.set_title(rtitle, fontsize=9.8, fontweight="bold", color=TEXT, pad=7)
        ax.grid(axis="y", color="#30363d", alpha=0.45, linestyle="--", linewidth=0.6)
        ax.tick_params(colors=SUB, labelsize=8)
        for sp in ax.spines.values():
            sp.set_edgecolor(EDGE)

    fig.legend(
        legend_handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.50, 0.925),
        ncol=3,
        frameon=True,
        facecolor=PANEL,
        edgecolor=EDGE,
        fontsize=9.0,
        labelcolor=TEXT,
    )

    # Panel (b): SO(3) Geodesic Rotation Error (deg, lower is better)
    ax_b = fig.add_subplot(outer[1])
    ax_b.set_facecolor(PANEL)
    xb = np.arange(2)
    wb = 0.25
    for m_idx, (mkey, _, col) in enumerate(models):
        vals = [sd["regimes"][rk]["models"][mkey]["rot_err_deg"]["mean"] for rk in ("clean", "dr_ood")]
        lo = [max(0.0, vals[i] - sd["regimes"][rk]["models"][mkey]["rot_err_deg"]["ci_lo"]) for i, rk in enumerate(("clean", "dr_ood"))]
        hi = [max(0.0, sd["regimes"][rk]["models"][mkey]["rot_err_deg"]["ci_hi"] - vals[i]) for i, rk in enumerate(("clean", "dr_ood"))]
        bars = ax_b.bar(
            xb + (m_idx - 1) * wb,
            vals,
            width=wb * 0.90,
            color=col,
            edgecolor="#0b0f14",
            linewidth=0.7,
            yerr=[lo, hi],
            capsize=3.0,
            error_kw={"ecolor": "#e2e8f0", "elinewidth": 1.0},
        )
        for bi, bar in enumerate(bars):
            ax_b.text(
                bar.get_x() + bar.get_width() / 2,
                vals[bi] + hi[bi] + 1.8,
                f"{vals[bi]:.1f}°",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold" if mkey == "forma_jepa_dock6d" else "normal",
                color=TEXT,
            )

    for bi, rk in enumerate(("clean", "dr_ood")):
        pr = sd["regimes"][rk]["paired_vs_dinov2"]["rot_err_deg"]
        top_ci = max(
            sd["regimes"][rk]["models"][mkey]["rot_err_deg"]["ci_hi"]
            for mkey, _, _ in models
        )
        ax_b.text(
            xb[bi],
            top_ci + 9.5,
            f"Δ vs DINOv2: {pr['delta']:+.1f}°\n({fmt_p(pr['p_value'])})",
            ha="center",
            va="bottom",
            fontsize=8.0,
            color="#e2e8f0",
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#1e293b", "edgecolor": "#475569", "lw": 0.7},
        )

    max_rot = max(
        sd["regimes"][rk]["models"][mkey]["rot_err_deg"]["ci_hi"]
        for rk in ("clean", "dr_ood")
        for mkey, _, _ in models
    )
    ax_b.set_ylim(0, max_rot + 29.0)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(["Held-Out\nClean", "Held-Out\nUnseen DR-OOD"], fontsize=9.2, color=TEXT)
    ax_b.set_ylabel("SO(3) Geodesic Error (deg, ↓ better)", fontsize=9.2, color=SUB)
    ax_b.set_title("(b) 3D Orientation SO(3) Error", fontsize=10.2, fontweight="bold", color=TEXT, pad=10)
    ax_b.grid(axis="y", color="#30363d", alpha=0.45, linestyle="--", linewidth=0.6)
    ax_b.tick_params(colors=SUB, labelsize=8.5)
    for sp in ax_b.spines.values():
        sp.set_edgecolor(EDGE)

    # Panel (c): Top = Clean vs DR vs DR-OOD input strip; Bottom = FP16 latency comparison
    gs_c = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[2], height_ratios=[1.15, 1.0], hspace=0.38)
    gs_strip = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_c[0], wspace=0.06)
    strip_imgs = render_regime_strip()
    for si, (slbl, srgb) in enumerate(strip_imgs):
        ax_im = fig.add_subplot(gs_strip[si])
        ax_im.imshow(srgb)
        ax_im.set_title(slbl, fontsize=8.0, fontweight="bold", color=TEXT, pad=4)
        ax_im.set_xticks([]); ax_im.set_yticks([])
        for sp in ax_im.spines.values():
            sp.set_edgecolor("#475569"); sp.set_linewidth(1.0)

    ax_lat = fig.add_subplot(gs_c[1])
    ax_lat.set_facecolor(PANEL)
    lat_dino = sd["fp16_ms_per_frame"]["dinov2_small"]
    lat_forma = sd["fp16_ms_per_frame"]["forma_jepa_dock6d"]
    speedup = lat_dino / max(lat_forma, 1e-6)
    yl = np.arange(2)
    lat_vals = [lat_dino, lat_forma]
    lat_cols = [C_DINOV2, C_FORMA]
    lat_lbls = [
        f"DINOv2-Small\n({sd['params_m']['dinov2_small']}M @ 224px)",
        f"Forma-JEPA dock6d\n({sd['params_m']['forma_jepa_dock6d']}M @ 128px)",
    ]
    bars_l = ax_lat.barh(yl, lat_vals, height=0.52, color=lat_cols, edgecolor="#0b0f14", linewidth=0.8)
    for bar, v in zip(bars_l, lat_vals):
        ax_lat.text(
            v + max(lat_vals) * 0.03,
            bar.get_y() + bar.get_height() / 2,
            f"{v:.3f} ms/frame",
            va="center",
            ha="left",
            fontsize=8.6,
            fontweight="bold",
            color=TEXT,
        )
    ax_lat.set_xlim(0, max(lat_vals) * 1.48)
    ax_lat.set_yticks(yl)
    ax_lat.set_yticklabels(lat_lbls, fontsize=8.5, color=TEXT)
    ax_lat.set_xlabel("Tesla T4 FP16 Batched Latency (ms/frame, ↓)", fontsize=8.5, color=SUB)
    ax_lat.set_title(f"(c) Visual Regimes & Speed ({speedup:.1f}× Faster, {size_ratio:.1f}× Smaller)", fontsize=9.6, fontweight="bold", color=TEXT, pad=8)
    ax_lat.grid(axis="x", color="#30363d", alpha=0.45, linestyle="--", linewidth=0.6)
    ax_lat.tick_params(colors=SUB, labelsize=8)
    for sp in ax_lat.spines.values():
        sp.set_edgecolor(EDGE)

    s1 = results["stage1_pretrain"]
    fig.suptitle(
        f"dock3d-6dof Sim-to-Real 6-DoF Perception Showdown — Forma-JEPA ({s1['fresh_frames']:,} Fresh DR Frames) vs. Frozen DINOv2-Small",
        fontsize=13.0,
        fontweight="bold",
        color=TEXT,
        y=0.968,
    )
    out_path = EXP_DIR / "dock6d_dinov2_showdown.png"
    plt.savefig(out_path, dpi=180, facecolor=BG)
    plt.close(fig)
    print("Saved:", out_path)


def load_filmstrip(fdir: Path) -> tuple[dict[str, Any], list[np.ndarray], np.ndarray]:
    meta = json.loads((fdir / "filmstrip_meta.json").read_text())
    sz = int(meta["size"])
    goal = np.fromfile(fdir / "goal.bin", dtype=np.uint8).reshape(sz, sz, 3)
    frames = [np.fromfile(fdir / f["file"], dtype=np.uint8).reshape(sz, sz, 3) for f in meta["frames"]]
    return meta, frames, goal


def plot_closed_loop(
    results: dict[str, Any],
    verify_6d: dict[str, Any],
    rust_clean: dict[str, Any],
    rust_drood: dict[str, Any],
) -> None:
    fig = plt.figure(figsize=(17.4, 10.6), dpi=180, facecolor=BG)
    outer = gridspec.GridSpec(2, 1, height_ratios=[1.15, 1.0], hspace=0.28, left=0.04, right=0.985, top=0.91, bottom=0.07)

    # TOP HALF: 2 rows x 7 cols filmstrips (Pure-Rust forma-jepa-rt Clean & Unseen DR-OOD)
    gs_top = gridspec.GridSpecFromSubplotSpec(2, 7, subplot_spec=outer[0], wspace=0.06, hspace=0.30)
    for row_i, (fdir, row_lbl, border_col) in enumerate([
        (FILM_CLEAN_DIR, "Pure-Rust Clean Rollout", C_FORMA),
        (FILM_DROOD_DIR, "Pure-Rust Unseen DR-OOD Rollout", C_RUST),
    ]):
        meta, frames, goal = load_filmstrip(fdir)
        # Show up to 6 frames + Goal
        for col_i in range(6):
            ax = fig.add_subplot(gs_top[row_i, col_i])
            fm = meta["frames"][col_i]
            ax.imshow(frames[col_i])
            t_s = fm["step"]
            ttl = f"{row_lbl} (t={t_s})" if col_i == 0 else f"t = {t_s}"
            ax.set_title(ttl, fontsize=8.4, fontweight="bold", color=TEXT, pad=4)
            is_last = col_i == 5
            seated = fm["pos_err"] < 0.25 and fm["rot_err_deg"] < 12.0 and fm["sock_contact"] != 3
            sub_txt = f"pos={fm['pos_err']:.2f} | SO3={fm['rot_err_deg']:.1f}°"
            if is_last:
                sub_txt += " ✓" if seated else ""
            ax.set_xlabel(
                sub_txt,
                fontsize=7.6,
                fontweight="bold" if (is_last and seated) else "normal",
                color="#86efac" if (is_last and seated) else SUB,
                labelpad=3,
            )
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor(border_col if (is_last and seated) else "#334155")
                sp.set_linewidth(2.0 if (is_last and seated) else 0.9)

        ax_g = fig.add_subplot(gs_top[row_i, 6])
        ax_g.imshow(goal)
        ax_g.set_title("Goal RGB Input", fontsize=8.4, fontweight="bold", color="#fde68a", pad=4)
        ax_g.set_xlabel("SOCKET_GOAL (0°)", fontsize=7.6, color="#fde68a", labelpad=3)
        ax_g.set_xticks([]); ax_g.set_yticks([])
        for sp in ax_g.spines.values():
            sp.set_edgecolor("#f59e0b"); sp.set_linewidth(1.4)

    # BOTTOM HALF: 3 metric panels
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[1], width_ratios=[1.25, 1.20, 1.05], wspace=0.24)
    pt_cl = results["stage3_intact_and_control"]["control_pytorch"]["clean"]
    pt_od = results["stage3_intact_and_control"]["control_pytorch"]["dr_ood"]

    policies = [
        ("Random\n6-DoF", pt_cl["random"], pt_od["random"], C_RAND),
        ("Vanilla L2\nCEM", pt_cl["cem_l2"], pt_od["cem_l2"], C_CEM),
        ("PyTorch\nINTACT", pt_cl["pytorch_intact"], pt_od["pytorch_intact"], C_FORMA),
        ("Pure-Rust\nINTACT", rust_clean, rust_drood, C_RUST),
        ("Oracle\n6-DoF", pt_cl["oracle"], pt_od["oracle"], C_ORACLE),
    ]
    xp = np.arange(len(policies))
    wp = 0.36

    # (a) Keyed Seated Success Rate (%) + Final 3D Pos Error annotation
    ax1 = fig.add_subplot(gs_bot[0])
    ax1.set_facecolor(PANEL)
    cl_sr = [100.0 * p[1]["keyed_seated_rate"] for p in policies]
    od_sr = [100.0 * p[2]["keyed_seated_rate"] for p in policies]
    cl_pos = [p[1]["final_pos_err_mean"] for p in policies]
    od_pos = [p[2]["final_pos_err_mean"] for p in policies]
    b1 = ax1.bar(xp - wp / 2, cl_sr, width=wp * 0.90, color="#22c55e", edgecolor="#0b0f14", label="Clean (30 tasks)")
    b2 = ax1.bar(xp + wp / 2, od_sr, width=wp * 0.90, color="#38bdf8", edgecolor="#0b0f14", hatch="//", label="Unseen DR-OOD (30 tasks)")
    for i_p, (bar_c, bar_o) in enumerate(zip(b1, b2)):
        ax1.text(
            bar_c.get_x() + bar_c.get_width() / 2 - 0.03,
            bar_c.get_height() + 2.0,
            f"{cl_sr[i_p]:.0f}%\n{cl_pos[i_p]:.2f}",
            ha="center",
            va="bottom",
            fontsize=6.5,
            fontweight="bold",
            color="#bbf7d0",
        )
        ax1.text(
            bar_o.get_x() + bar_o.get_width() / 2 + 0.03,
            bar_o.get_height() + 2.0,
            f"{od_sr[i_p]:.0f}%\n{od_pos[i_p]:.2f}",
            ha="center",
            va="bottom",
            fontsize=6.5,
            fontweight="bold",
            color="#bae6fd",
        )
    ax1.set_ylim(0, 124)
    ax1.set_xticks(xp)
    ax1.set_xticklabels([p[0] for p in policies], fontsize=8.4, color=TEXT)
    ax1.set_ylabel("Tight-Keyed Seated (%, ↑) [line 2 = pos err]", fontsize=8.4, color=SUB)
    ax1.set_title("(a) 6-DoF Keyed Insertion Success & Final 3D Pos Error", fontsize=9.8, fontweight="bold", color=TEXT, pad=8)
    ax1.grid(axis="y", color="#30363d", alpha=0.45, linestyle="--", linewidth=0.6)
    ax1.legend(loc="upper left", frameon=True, facecolor=PANEL, edgecolor=EDGE, fontsize=8.0, labelcolor=TEXT)
    ax1.tick_params(colors=SUB, labelsize=8)
    for sp in ax1.spines.values():
        sp.set_edgecolor(EDGE)

    # (b) Final SO(3) Orientation Error (deg) & Barrier Collision Step Rate (%)
    ax2 = fig.add_subplot(gs_bot[1])
    ax2.set_facecolor(PANEL)
    cl_rot = [p[1]["final_rot_err_deg_mean"] for p in policies]
    od_rot = [p[2]["final_rot_err_deg_mean"] for p in policies]
    cl_col = [100.0 * p[1]["barrier_collision_step_rate"] for p in policies]
    od_col = [100.0 * p[2]["barrier_collision_step_rate"] for p in policies]

    wp2 = 0.38
    b3 = ax2.bar(xp - wp2 / 2, cl_rot, width=wp2 * 0.86, color="#f59e0b", edgecolor="#0b0f14", label="SO(3) Error Clean (°)")
    b4 = ax2.bar(xp + wp2 / 2, od_rot, width=wp2 * 0.86, color="#fb7185", edgecolor="#0b0f14", hatch="//", label="SO(3) Error DR-OOD (°)")
    for i_p, (bar_c, bar_o) in enumerate(zip(b3, b4)):
        ax2.text(
            bar_c.get_x() + bar_c.get_width() / 2 - 0.02,
            bar_c.get_height() + 1.5,
            f"{cl_rot[i_p]:.1f}°\n{cl_col[i_p]:.0f}%c",
            ha="center",
            va="bottom",
            fontsize=6.5,
            color="#fde68a",
        )
        ax2.text(
            bar_o.get_x() + bar_o.get_width() / 2 + 0.02,
            bar_o.get_height() + 1.5,
            f"{od_rot[i_p]:.1f}°\n{od_col[i_p]:.0f}%c",
            ha="center",
            va="bottom",
            fontsize=6.5,
            color="#fecdd3",
        )
    max_r = max(max(cl_rot), max(od_rot), 30.0)
    ax2.set_ylim(0, max_r * 1.34)
    ax2.set_xticks(xp)
    ax2.set_xticklabels([p[0] for p in policies], fontsize=8.4, color=TEXT)
    ax2.set_ylabel("Final SO(3) Error (deg, ↓)  [%c = barrier col]", fontsize=8.6, color=SUB)
    ax2.set_title("(b) Final 3D Orientation Error & Barrier Collision %", fontsize=9.8, fontweight="bold", color=TEXT, pad=8)
    ax2.grid(axis="y", color="#30363d", alpha=0.45, linestyle="--", linewidth=0.6)
    ax2.legend(loc="upper right", frameon=True, facecolor=PANEL, edgecolor=EDGE, fontsize=8.0, labelcolor=TEXT)
    ax2.tick_params(colors=SUB, labelsize=8)
    for sp in ax2.spines.values():
        sp.set_edgecolor(EDGE)

    # (c) Zero-Python Pure-Rust Control Frequency + Parity Card
    ax3 = fig.add_subplot(gs_bot[2])
    ax3.set_facecolor(PANEL)
    nn_ms = 0.5 * (rust_clean["neural_median_ms"] + rust_drood["neural_median_ms"])
    e2e_ms = 0.5 * (rust_clean["e2e_step_median_ms"] + rust_drood["e2e_step_median_ms"])
    nn_hz = 1000.0 / max(nn_ms, 1e-6)
    e2e_hz = 1000.0 / max(e2e_ms, 1e-6)

    yc = np.arange(2)
    hz_vals = [nn_hz, e2e_hz]
    hz_lbls = [
        f"Pure-Rust Neural\n(ViT-p8 + INTACT)\n{nn_ms:.2f} ms/step",
        f"End-to-End Loop\n(Neural + BVH + RGB)\n{e2e_ms:.2f} ms/step",
    ]
    bars_h = ax3.barh(yc, hz_vals, height=0.48, color=[C_RUST, C_FORMA], edgecolor="#0b0f14", linewidth=0.8)
    for bar, hz in zip(bars_h, hz_vals):
        ax3.text(
            hz + max(hz_vals) * 0.03,
            bar.get_y() + bar.get_height() / 2,
            f"{hz:.1f} Hz",
            va="center",
            ha="left",
            fontsize=9.2,
            fontweight="bold",
            color=TEXT,
        )
    ax3.set_xlim(0, max(hz_vals) * 1.42)
    ax3.set_ylim(-1.15, 1.55)
    ax3.set_yticks(yc)
    ax3.set_yticklabels(hz_lbls, fontsize=8.2, color=TEXT)
    ax3.set_xlabel("Pure-Rust CPU Control Frequency (Hz, ↑)", fontsize=8.6, color=SUB)
    ax3.set_title("(c) Zero-Python Pure-Rust Runtime & Parity", fontsize=9.8, fontweight="bold", color=TEXT, pad=8)
    ax3.grid(axis="x", color="#30363d", alpha=0.45, linestyle="--", linewidth=0.6)
    ax3.tick_params(colors=SUB, labelsize=8)
    for sp in ax3.spines.values():
        sp.set_edgecolor(EDGE)

    # Parity & Binary summary card inside lower part of panel (c)
    card = (
        f"Zero-Python Parity (Rust vs PyTorch FP32, n={verify_6d['num_pairs']}):\n"
        f"  CLS max_err = {verify_6d['cls_max_abs_err']:.2e}  |  z max_err = {verify_6d['z_max_abs_err']:.2e}\n"
        f"  6-DoF Action max_err = {verify_6d['action_raw_max_abs_err']:.2e}  |  cos = {verify_6d['action_min_cos_sim']:.6f}\n"
        f"  Binary = {rust_clean['binary_mb']:.2f} MB  |  Load = {rust_clean['model_load_ms']:.1f} ms  |  Pass = {verify_6d['parity_passed']}"
    )
    ax3.text(
        0.03,
        0.04,
        card,
        transform=ax3.transAxes,
        fontsize=7.3,
        family="monospace",
        color="#e2e8f0",
        va="bottom",
        ha="left",
        bbox={"boxstyle": "round,pad=0.38", "facecolor": "#0b1220", "edgecolor": "#38bdf8", "lw": 0.9},
    )

    fig.suptitle(
        "Zero-Python Pure-Rust Closed-Loop 6-DoF Keyed Mechanical Assembly (forma-jepa-rt + CleanJepa v0.3.1 INTACT)",
        fontsize=13.5,
        fontweight="bold",
        color=TEXT,
        y=0.972,
    )
    out_path = EXP_DIR / "dock6d_rust_closed_loop_6dof.png"
    plt.savefig(out_path, dpi=180, facecolor=BG)
    plt.close(fig)
    print("Saved:", out_path)


def main() -> None:
    results = json.loads(RESULTS_JSON.read_text())
    verify_6d = json.loads(VERIFY_6D_JSON.read_text())
    rust_clean = json.loads(RUST_CLEAN_JSON.read_text())
    rust_drood = json.loads(RUST_DROOD_JSON.read_text())
    plot_showdown(results)
    plot_closed_loop(results, verify_6d, rust_clean, rust_drood)


if __name__ == "__main__":
    main()
