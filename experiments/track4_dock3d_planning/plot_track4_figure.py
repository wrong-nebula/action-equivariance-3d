"""Track 4 (Step 3): Render Publication-Quality 4-Panel + Before/After Filmstrip & Trajectory Figure.

Reads `track4_dock3d_pixel_planning.json`, renders exact 128x128 RGB filmstrip frames via
`/tmp/forma-jepa-snapshot server` for the highest-contrast cross-barrier episode, and writes:
  - `track4_dock3d_pixel_planning.png` (inside `track4_dock3d_planning/`)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

TRACK_DIR = Path(__file__).resolve().parent
EXP_ROOT = TRACK_DIR.parent
for p in (str(TRACK_DIR), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from forma_env import FormaServer, ensure_mpl_config

ensure_mpl_config()
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import matplotlib.pyplot as plt

FORMA_BIN = Path("/tmp/forma-jepa-snapshot")
IN_JSON = TRACK_DIR / "track4_dock3d_pixel_planning.json"
OUT_PNG = TRACK_DIR / "track4_dock3d_pixel_planning.png"


def pick_best_showcase_task(data: dict) -> int:
    """Pick the clearest cross-barrier episode: Vanilla CEM pinned, Hier+Clr cleanly seated w/ 0 collisions."""
    cem_eps = data["planners"]["vanilla_l2_cem"]["episodes"]
    clr_eps = data["planners"]["clearance_mppi"]["episodes"]
    hier_eps = data["planners"]["hierarchical_clearance_mppi"]["episodes"]

    best_tid = 0
    best_score = -1e9
    for tid in range(len(cem_eps)):
        ec, el, eh = cem_eps[tid], clr_eps[tid], hier_eps[tid]
        score = 0.0
        if eh["strict_seated_dock"] and eh["collision_free_dock"]:
            score += 5.0
        elif eh["dock_success"]:
            score += 2.0
        if not ec["dock_success"]:
            score += 3.0
        score += float(ec["final_dist"] - eh["final_dist"]) * 2.0
        score += float(ec["barrier_collision_rate"]) * 2.0
        # Prefer tasks where start z is low (dramatic arch over barrier) and Clearance MPPI also crossed
        start_z = float(ec["states"][0][2])
        score += (0.85 - start_z) * 1.5
        if el["states"][-1][0] > 0.2:
            score += 0.8
        if score > best_score:
            best_score = score
            best_tid = tid
    return best_tid


def main() -> None:
    data = json.loads(IN_JSON.read_text(encoding="utf-8"))
    planners = data["planners"]
    rollout = data["probes_and_rollout"]["open_loop_rollout"]["per_horizon"]
    sf = data["probes_and_rollout"]["single_frame_val"]

    tid = pick_best_showcase_task(data)
    ep_cem = planners["vanilla_l2_cem"]["episodes"][tid]
    ep_clr = planners["clearance_mppi"]["episodes"][tid]
    ep_hier = planners["hierarchical_clearance_mppi"]["episodes"][tid]
    ep_orc = planners["oracle_state"]["episodes"][tid]

    step_picks = [0, 4, 8, 12, 18, 24]
    cem_frames: list[np.ndarray] = []
    hier_frames: list[np.ndarray] = []

    with FormaServer(FORMA_BIN) as srv:
        for st_i in step_picks:
            rgb_c, _ = srv.render("dock3d", ep_cem["states"][st_i], size=128)
            rgb_h, _ = srv.render("dock3d", ep_hier["states"][st_i], size=128)
            cem_frames.append(rgb_c)
            hier_frames.append(rgb_h)

    # ------------------------------------------------------------------
    # Build crisp publication figure layout
    # ------------------------------------------------------------------
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.9,
    })

    fig = plt.figure(figsize=(19.2, 11.8), dpi=180, facecolor="white")
    outer = gridspec.GridSpec(
        2,
        1,
        figure=fig,
        height_ratios=[1.12, 1.0],
        hspace=0.30,
        left=0.045,
        right=0.980,
        top=0.885,
        bottom=0.075,
    )

    # Top: Left = 2x6 RGB filmstrips, Right = Side-view X-Z trajectory cross-section
    top_gs = gridspec.GridSpecFromSubplotSpec(
        1,
        2,
        subplot_spec=outer[0],
        width_ratios=[1.68, 1.0],
        wspace=0.14,
    )
    film_gs = gridspec.GridSpecFromSubplotSpec(
        2,
        len(step_picks),
        subplot_spec=top_gs[0],
        wspace=0.07,
        hspace=0.30,
    )

    row_specs = [
        (
            "BEFORE\nVanilla L2 CEM\n(Exp 2 Baseline)",
            cem_frames,
            ep_cem,
            "#dc2626",
            "PINNED AT WALL",
        ),
        (
            "AFTER (Pixel-Only)\nHierarchical +\nClearance MPPI",
            hier_frames,
            ep_hier,
            "#059669",
            "SEATED IN SOCKET",
        ),
    ]

    for r, (rlabel, frames, ep, border_col, status_tag) in enumerate(row_specs):
        for c, (st_i, rgb) in enumerate(zip(step_picks, frames)):
            ax = fig.add_subplot(film_gs[r, c])
            ax.imshow(rgb, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])

            d_val = ep["dists"][st_i]
            c_obs = ep["clr_obs"][st_i]
            if r == 0:
                col_title = "Start (t=0)" if st_i == 0 else ("Final (t=24)" if st_i == 24 else f"Step t={st_i}")
                ax.set_title(col_title, fontsize=9.8, fontweight="bold", color="#0f172a", pad=5)
            if c == 0:
                ax.set_ylabel(
                    rlabel,
                    fontsize=9.2,
                    fontweight="bold",
                    color=border_col,
                    labelpad=8,
                )

            cap_color = "#dc2626" if (r == 0 and c_obs < 0.08) else ("#059669" if d_val < 0.25 else "#334155")
            ax.set_xlabel(f"d={d_val:.2f} | obs={c_obs:.2f}", fontsize=8.0, color=cap_color, fontweight="bold", labelpad=3)

            if c == len(step_picks) - 1:
                for sp in ax.spines.values():
                    sp.set_edgecolor(border_col)
                    sp.set_linewidth(2.8)
                ax.text(
                    0.5,
                    0.91,
                    status_tag,
                    transform=ax.transAxes,
                    ha="center",
                    va="top",
                    fontsize=7.0,
                    fontweight="bold",
                    color="white",
                    bbox=dict(boxstyle="round,pad=0.22", facecolor=border_col, edgecolor="none", alpha=0.92),
                )
            else:
                for sp in ax.spines.values():
                    sp.set_edgecolor("#cbd5e1")
                    sp.set_linewidth(0.8)

    # Top-Right: X-Z Side-View Trajectory Cross-Section (exact dock3d metric geometry)
    ax_xz = fig.add_subplot(top_gs[1])
    ax_xz.set_facecolor("#f8fafc")

    # Workbench floor
    ax_xz.add_patch(patches.Rectangle((-1.42, -0.10), 2.84, 0.10, facecolor="#64748b", edgecolor="none", zorder=1))
    # Peg C-space exclusion zone around obstacle (x in [-0.54, 0.38], z in [0, 1.02])
    ax_xz.add_patch(
        patches.Rectangle(
            (-0.54, 0.0),
            0.92,
            1.02,
            facecolor="#fed7aa",
            edgecolor="#ea580c",
            linestyle="--",
            linewidth=1.2,
            alpha=0.35,
            zorder=2,
            label="Peg C-Space Barrier (z < 1.02)",
        )
    )
    # Physical amber barrier box (x in [-0.24, +0.08], z in [0, 0.68])
    ax_xz.add_patch(
        patches.Rectangle(
            (-0.24, 0.0),
            0.32,
            0.68,
            facecolor="#f97316",
            edgecolor="#9a3412",
            linewidth=1.4,
            alpha=0.90,
            zorder=3,
        )
    )
    ax_xz.text(-0.08, 0.34, "Barrier\n(BVH)", ha="center", va="center", fontsize=8.0, fontweight="bold", color="white", zorder=4)

    # Physical emerald socket collar walls (outer r=0.62, inner r=0.38, h=0.44 centered at x=0.82)
    ax_xz.add_patch(patches.Rectangle((0.82 - 0.62, 0.0), 0.24, 0.44, facecolor="#10b981", edgecolor="#065f46", lw=1.1, alpha=0.85, zorder=3))
    ax_xz.add_patch(patches.Rectangle((0.82 + 0.38, 0.0), 0.24, 0.44, facecolor="#10b981", edgecolor="#065f46", lw=1.1, alpha=0.85, zorder=3))
    ax_xz.add_patch(patches.Rectangle((0.82 - 0.38, 0.0), 0.76, 0.44, facecolor="#d1fae5", edgecolor="none", alpha=0.45, zorder=2))
    ax_xz.text(0.82, 0.14, "Socket", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#065f46", zorder=4)

    s_cem = np.asarray(ep_cem["states"])
    s_clr = np.asarray(ep_clr["states"])
    s_hier = np.asarray(ep_hier["states"])
    s_orc = np.asarray(ep_orc["states"])

    ax_xz.plot(s_orc[:, 0], s_orc[:, 2], ":", color="#475569", lw=1.6, zorder=5, label="Oracle (State Upper Bound)")
    ax_xz.plot(s_cem[:, 0], s_cem[:, 2], "--", color="#dc2626", lw=2.2, zorder=6, label=f"Vanilla L2 CEM (d={ep_cem['final_dist']:.2f})")
    ax_xz.plot(s_clr[:, 0], s_clr[:, 2], "-.", color="#d97706", lw=2.0, zorder=6, label=f"Clearance MPPI (d={ep_clr['final_dist']:.2f})")
    ax_xz.plot(
        s_hier[:, 0],
        s_hier[:, 2],
        "-o",
        color="#059669",
        lw=2.6,
        ms=4.2,
        markeredgecolor="white",
        markeredgewidth=0.6,
        zorder=7,
        label=f"Hier. + Clearance MPPI (d={ep_hier['final_dist']:.2f})",
    )

    # Start & Goal markers
    ax_xz.scatter([s_hier[0, 0]], [s_hier[0, 2]], s=85, color="#2563eb", edgecolor="white", linewidth=1.2, zorder=8)
    ax_xz.annotate(
        "Start",
        xy=(s_hier[0, 0], s_hier[0, 2]),
        xytext=(s_hier[0, 0] - 0.10, s_hier[0, 2] - 0.24),
        fontsize=8.2,
        fontweight="bold",
        color="#1d4ed8",
        arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=1.0),
        zorder=9,
    )
    ax_xz.scatter([0.82], [0.36], s=140, marker="*", color="#f59e0b", edgecolor="#065f46", linewidth=0.9, zorder=9)

    ax_xz.set_xlim(-1.38, 1.48)
    ax_xz.set_ylim(-0.08, 1.74)
    ax_xz.set_xlabel("X Position (world units)", fontsize=9.2, fontweight="bold")
    ax_xz.set_ylabel("Z Altitude (peg center)", fontsize=9.2, fontweight="bold")
    ax_xz.set_title(f"Side-View Cross-Barrier Trajectory (Task #{tid}, X–Z Plane)", fontsize=10.5, fontweight="bold", pad=6)
    ax_xz.legend(fontsize=7.6, loc="upper right", framealpha=0.94, edgecolor="#cbd5e1")
    ax_xz.grid(alpha=0.28, linestyle=":")

    # ------------------------------------------------------------------
    # Bottom Row: 4 Quantitative Panels
    # ------------------------------------------------------------------
    bot_gs = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=outer[1], wspace=0.27)

    keys_order = [
        "random",
        "vanilla_l2_cem",
        "clearance_mppi",
        "hierarchical_clearance_mppi",
        "oracle_state",
    ]
    short_lbls = [
        "Random\n(Pixels)",
        "Vanilla L2\nCEM (Exp 2)",
        "Clearance\nMPPI",
        "Hier. +\nClr. MPPI",
        "Oracle\n(State)",
    ]
    palette = ["#94a3b8", "#ef4444", "#f59e0b", "#059669", "#334155"]
    x = np.arange(len(keys_order))

    # Panel (a): Docking Success Rate (%) — Docked vs Collision-Free Dock
    ax_a = fig.add_subplot(bot_gs[0])
    dock_vals = [planners[k]["dock_success_pct"] for k in keys_order]
    cfree_vals = [planners[k]["collision_free_dock_pct"] for k in keys_order]
    w = 0.37
    b1 = ax_a.bar(x - w / 2 - 0.015, dock_vals, w, color=palette, edgecolor="white", linewidth=0.8, label="Docked (d < 0.38)")
    b2 = ax_a.bar(
        x + w / 2 + 0.015,
        cfree_vals,
        w,
        color=palette,
        alpha=0.45,
        edgecolor="#0f172a",
        linewidth=0.7,
        hatch="///",
        label="Zero-Collision Dock",
    )
    for rect, v in zip(b1, dock_vals):
        ax_a.text(rect.get_x() + rect.get_width() * 0.44, v + 2.2, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    for idx_b, (rect, v) in enumerate(zip(b2, cfree_vals)):
        if v > 0 or idx_b >= 2:
            y_off = 2.2 if not (idx_b == 4 and v >= 99) else 8.8
            ax_a.text(rect.get_x() + rect.get_width() * 0.56, v + y_off, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.0, color="#334155")
    ax_a.set_ylim(0, 124)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(short_lbls, fontsize=7.8)
    ax_a.set_ylabel("Success Rate (% of 30 Tasks)", fontsize=8.8, fontweight="bold")
    ax_a.set_title("(a) Cross-Barrier Docking Success", fontsize=10.2, fontweight="bold", pad=6)
    ax_a.legend(fontsize=7.4, loc="upper left", framealpha=0.92)
    ax_a.grid(axis="y", alpha=0.25)

    # Panel (b): Obstacle Barrier Collision Rate (% of Steps)
    ax_b = fig.add_subplot(bot_gs[1])
    col_vals = [planners[k]["barrier_collision_step_pct"] for k in keys_order]
    bars_b = ax_b.bar(x, col_vals, 0.56, color=palette, edgecolor="white", linewidth=0.9)
    max_col = max(col_vals) if max(col_vals) > 0 else 10.0
    for rect, v, k in zip(bars_b, col_vals, keys_order):
        pms = planners[k]["plan_ms_median"]
        lbl = f"{v:.1f}%" if pms < 1.0 else f"{v:.1f}%\n({pms:.0f}ms)"
        ax_b.text(rect.get_x() + rect.get_width() / 2, v + max_col * 0.03, lbl, ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax_b.set_ylim(0, max_col * 1.28)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(short_lbls, fontsize=7.8)
    ax_b.set_ylabel("Barrier Collision Steps (%)", fontsize=8.8, fontweight="bold")
    ax_b.set_title("(b) Barrier Collision Rate & Plan Latency", fontsize=10.2, fontweight="bold", pad=6)
    ax_b.grid(axis="y", alpha=0.25)

    # Panel (c): Closed-Loop Distance Convergence (Mean ± 1σ)
    ax_c = fig.add_subplot(bot_gs[2])
    ts = np.arange(0, data["protocol"]["closed_loop_steps"] + 1)
    curve_specs = [
        ("random", "Random", "#94a3b8", ":"),
        ("vanilla_l2_cem", "Vanilla L2 CEM", "#ef4444", "--"),
        ("clearance_mppi", "Clearance MPPI", "#f59e0b", "-."),
        ("hierarchical_clearance_mppi", "Hier. + Clr. MPPI", "#059669", "-"),
        ("oracle_state", "Oracle (State)", "#334155", ":"),
    ]
    for k, lbl, col, ls in curve_specs:
        mu = np.asarray(planners[k]["mean_dist_curve"])
        sd = np.asarray(planners[k]["std_dist_curve"])
        fd = planners[k]["final_dist_mean"]
        fclr = planners[k]["final_clr_sock_mean"]
        ax_c.plot(ts, mu, ls, color=col, lw=2.2 if k == "hierarchical_clearance_mppi" else 1.8, label=f"{lbl} (d={fd:.2f}, c={fclr:.2f})")
        if k in ("vanilla_l2_cem", "hierarchical_clearance_mppi"):
            ax_c.fill_between(ts, np.maximum(0, mu - sd), mu + sd, color=col, alpha=0.12)
    ax_c.axhline(0.38, color="#16a34a", linestyle=":", lw=1.2, alpha=0.85)
    ax_c.text(23.5, 0.42, "Dock threshold (0.38)", ha="right", fontsize=7.4, color="#15803d", fontweight="bold")
    ax_c.set_xlim(0, 24)
    ax_c.set_ylim(0, 2.75)
    ax_c.set_xlabel("Closed-Loop MPC Step", fontsize=8.8, fontweight="bold")
    ax_c.set_ylabel("Mean 3D Distance to Socket", fontsize=8.8, fontweight="bold")
    ax_c.set_title("(c) Closed-Loop Convergence (30 Tasks)", fontsize=10.2, fontweight="bold", pad=6)
    ax_c.legend(fontsize=6.9, loc="upper right", framealpha=0.93)
    ax_c.grid(alpha=0.25)

    # Panel (d): Open-Loop Imagined Rollout Geometry & Clearance Calibration (H = 1..12)
    ax_d = fig.add_subplot(bot_gs[3])
    hs = np.array([r["horizon"] for r in rollout])
    pose_r2 = np.array([r["pose_r2"] for r in rollout])
    sock_r2 = np.array([r["sock_clr_r2"] for r in rollout])
    obs_r2 = np.array([r["obs_clr_r2"] for r in rollout])
    obs_mae = np.array([r["obs_clr_mae"] for r in rollout])

    ax_d.plot(hs, pose_r2, "-o", color="#2563eb", lw=2.1, ms=4.2, label=f"3D Pose R² (1-frame={sf['pose_head_mlp']['r2']:.3f})")
    ax_d.plot(hs, sock_r2, "-s", color="#059669", lw=2.0, ms=4.0, label=f"Socket Clr R² (1-fr={sf['clr_head_mlp']['per_dim_r2'][0]:.3f})")
    ax_d.plot(hs, obs_r2, "-^", color="#ea580c", lw=2.0, ms=4.3, label=f"Obstacle Clr R² (1-fr={sf['clr_head_mlp']['per_dim_r2'][1]:.3f})")
    ax_d.set_xlim(0.6, 12.4)
    ax_d.set_ylim(0.76, 1.015)
    ax_d.set_xticks([1, 2, 4, 6, 8, 10, 12])
    ax_d.set_xlabel("Imagined Open-Loop Horizon H (steps)", fontsize=8.8, fontweight="bold")
    ax_d.set_ylabel("Frozen-Probe Rollout R²", fontsize=8.8, fontweight="bold", color="#0f172a")
    ax_d.set_title("(d) Imagined Rollout Calibration (H=1..12)", fontsize=10.2, fontweight="bold", pad=6)
    ax_d.grid(alpha=0.25)

    ax_d2 = ax_d.twinx()
    ax_d2.plot(hs, obs_mae, "--d", color="#7c3aed", lw=1.6, ms=3.8, alpha=0.88, label="Obs Clr MAE (right axis)")
    ax_d2.set_ylim(0.0, 0.16)
    ax_d2.set_ylabel("Obstacle Clearance MAE", fontsize=8.4, fontweight="bold", color="#7c3aed")
    ax_d2.tick_params(axis="y", colors="#7c3aed", labelsize=8.0)
    ax_d2.spines["right"].set_color("#7c3aed")

    h1, l1 = ax_d.get_legend_handles_labels()
    h2, l2 = ax_d2.get_legend_handles_labels()
    ax_d.legend(h1 + h2, l1 + l2, fontsize=6.9, loc="lower left", framealpha=0.94)

    # Super-title & subtitle
    hier_s = planners["hierarchical_clearance_mppi"]
    cem_s = planners["vanilla_l2_cem"]
    fig.suptitle(
        "Track 4 — Pixel-Only Contact-Aware 3D Assembly Planning (dock3d, Live Rust Forma BVH)",
        fontsize=14.5,
        fontweight="bold",
        color="#0f172a",
        y=0.972,
    )
    fig.text(
        0.5,
        0.935,
        f"Frozen LeVJEPA 1.6 World Model (128×128 RGB Only, Zero Ground-Truth State) · 30 Strictly Cross-Barrier Episodes (T=24) · "
        f"Docking: {cem_s['dock_success_pct']:.1f}% → {hier_s['dock_success_pct']:.1f}% | "
        f"Barrier Collisions: {cem_s['barrier_collision_step_pct']:.1f}% → {hier_s['barrier_collision_step_pct']:.1f}%",
        ha="center",
        va="center",
        fontsize=10.3,
        color="#334155",
    )

    plt.savefig(OUT_PNG, dpi=180, facecolor="white")
    plt.close(fig)
    print(f"[Track 4 / Step 3] Rendered figure -> {OUT_PNG} (showcase task #{tid})", flush=True)


if __name__ == "__main__":
    main()
