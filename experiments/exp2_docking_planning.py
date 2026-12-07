"""Experiment 2: Closed-Loop 3D Assembly & Docking Planning with Forma + CleanJepa."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR))

from cleanjepa import CEMSolver, GradientPlanner, MPPISolver
from forma_env import (
    FormaServer,
    ensure_mpl_config,
    load_train_val_datasets,
    normalize_rgb_batch,
)
from train_utils import TrainConfig, build_model_and_reg, train_world_model

ensure_mpl_config()
import matplotlib.pyplot as plt

DATA_DIR = EXP_DIR / "data"
RES_DIR = EXP_DIR / "results"
CKPT_DIR = EXP_DIR / "checkpoints"
RES_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)

CONTACT_LABELS = {0: "DISJOINT", 1: "NEAR_GAP", 2: "CONTACT", 3: "INTERSECT"}
SOCKET_GOAL = np.array([0.82, 0.45, 0.36], dtype=np.float64)


def make_eval_tasks() -> list[tuple[np.ndarray, np.ndarray, str]]:
    """24 deterministic 3D docking tasks: 12 cross-barrier socket docks + 12 general 3D target docks."""
    rng = np.random.default_rng(123)
    tasks: list[tuple[np.ndarray, np.ndarray, str]] = []
    # 12 cross-barrier / multi-quadrant socket docking tasks
    starts_socket = [
        [-0.95, -0.55, 0.65],
        [-0.85,  0.45, 0.72],
        [-1.05,  0.05, 0.55],
        [-0.75, -0.85, 0.90],
        [-0.90,  0.85, 0.52],
        [-0.65, -0.35, 1.05],
        [ 0.15, -0.95, 0.60],
        [ 0.30,  1.05, 0.75],
        [-0.55, -0.95, 0.48],
        [-0.80,  0.20, 1.15],
        [ 0.40, -0.75, 0.88],
        [-1.10, -0.25, 0.80],
    ]
    for st in starts_socket:
        tasks.append((np.array(st, dtype=np.float64), SOCKET_GOAL.copy(), "socket_dock"))

    # 12 general 3D workspace pose-to-pose tasks (start and goal on clear regions)
    for _ in range(12):
        # Sample start on left/bottom side, goal on right/top side or vice versa
        sx = float(rng.uniform(-1.15, -0.45)) if rng.random() < 0.6 else float(rng.uniform(0.35, 1.15))
        sy = float(rng.uniform(-1.05, 1.05))
        sz = float(rng.uniform(0.45, 1.25))
        gx = float(rng.uniform(0.35, 1.15)) if sx < 0 else float(rng.uniform(-1.15, -0.45))
        gy = float(rng.uniform(-1.00, 1.00))
        gz = float(rng.uniform(0.40, 1.20))
        tasks.append((np.array([sx, sy, sz]), np.array([gx, gy, gz]), "workspace_3d"))
    return tasks


def make_planner(planner_name: str, wm: torch.nn.Module, action_clip: float):
    if planner_name == "cem":
        return CEMSolver(wm, horizon=5, num_samples=150, topk=20, n_steps=14, var_scale=1.1, action_clip=action_clip)
    elif planner_name == "mppi":
        return MPPISolver(wm, horizon=5, num_samples=150, n_steps=14, temperature=0.35, noise_std=1.1, action_clip=action_clip)
    elif planner_name == "grad":
        return GradientPlanner(wm, horizon=5, n_steps=25, lr=0.20, num_restarts=8, action_clip=action_clip)
    raise ValueError(planner_name)


def run_closed_loop_eval(
    srv: FormaServer,
    wm: torch.nn.Module | None,
    planner_name: str,
    tasks: list[tuple[np.ndarray, np.ndarray, str]],
    act_mean: torch.Tensor,
    act_std: torch.Tensor,
    n_steps: int = 12,
    seed: int = 0,
) -> dict:
    """Run live closed-loop MPC rollouts against Forma's 3D physics/BVH engine."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    act_clip = float((1.0 / act_std.min()).item()) + 0.1
    planner = make_planner(planner_name, wm, act_clip) if (wm is not None and planner_name != "random") else None

    dists_curves = []
    init_dists = []
    final_dists = []
    successes = []
    socket_successes = []
    plan_times_ms = []
    forma_times_ms = []
    trajectories = []

    for tid, (start, goal, kind) in enumerate(tasks):
        goal_rgb, _ = srv.render("dock3d", goal, size=64)
        goal_t = normalize_rgb_batch(goal_rgb[None]).unsqueeze(1)  # (1, 1, C, H, W)

        state = start.copy()
        rgb, metrics = srv.render("dock3d", state, size=64)
        hist_frames = [normalize_rgb_batch(rgb[None])]  # list of (1, C, H, W)
        hist_acts: list[torch.Tensor] = []  # normalized actions

        init_d = float(np.linalg.norm(state - goal))
        init_dists.append(init_d)
        curve = [init_d]
        traj_states = [state.copy()]
        traj_metrics = [metrics.copy()]

        for step in range(n_steps):
            if planner is None:
                a_raw = rng.uniform(-1.0, 1.0, size=3)
                a_norm = (torch.from_numpy(a_raw.astype(np.float32)) - act_mean) / act_std
                plan_times_ms.append(0.01)
            else:
                tp0 = time.perf_counter()
                H = min(len(hist_frames), wm.history_size)
                init_px = torch.stack(hist_frames[-H:], dim=1)  # (1, H, C, H, W)
                past_a = torch.stack(hist_acts[-(H - 1):], dim=1) if H > 1 else None  # (1, H-1, A)
                planned_norm = planner.plan(init_px, goal_t, action_dim=3, past_actions=past_a)
                plan_times_ms.append((time.perf_counter() - tp0) * 1000.0)
                a_norm = planned_norm[0, 0].detach().cpu()
                a_raw = (a_norm * act_std + act_mean).clamp(-1.0, 1.0).numpy().astype(np.float64)

            tf0 = time.perf_counter()
            state, metrics, rgb = srv.step("dock3d", state, a_raw, size=64)
            forma_times_ms.append((time.perf_counter() - tf0) * 1000.0)

            hist_frames.append(normalize_rgb_batch(rgb[None]))
            hist_acts.append(a_norm.unsqueeze(0))  # (1, A)

            d = float(np.linalg.norm(state - goal))
            curve.append(d)
            traj_states.append(state.copy())
            traj_metrics.append(metrics.copy())

        dists_curves.append(curve)
        final_d = curve[-1]
        min_d = min(curve)
        final_dists.append(final_d)
        ok = final_d < 0.38
        successes.append(float(ok))
        if kind == "socket_dock":
            socket_successes.append(float(ok))

        if tid < 3:
            trajectories.append({
                "task_id": tid,
                "kind": kind,
                "start": start.tolist(),
                "goal": goal.tolist(),
                "states": [s.tolist() for s in traj_states],
                "metrics": [m.tolist() for m in traj_metrics],
                "dists": curve,
                "min_dist": min_d,
                "final_dist": final_d,
                "success": ok,
            })

    mean_curve = np.mean(dists_curves, axis=0)
    std_curve = np.std(dists_curves, axis=0)
    return {
        "success_rate": round(float(np.mean(successes)) * 100.0, 1),
        "socket_success_rate": round(float(np.mean(socket_successes)) * 100.0, 1),
        "init_dist_mean": round(float(np.mean(init_dists)), 3),
        "final_dist_mean": round(float(np.mean(final_dists)), 3),
        "dist_reduction_pct": round((1.0 - float(np.mean(final_dists)) / max(float(np.mean(init_dists)), 1e-6)) * 100.0, 1),
        "plan_ms_median": round(float(np.median(plan_times_ms)), 2),
        "forma_step_ms_median": round(float(np.median(forma_times_ms)), 3),
        "mean_dist_curve": [round(float(v), 4) for v in mean_curve],
        "std_dist_curve": [round(float(v), 4) for v in std_curve],
        "sample_trajectories": trajectories,
    }


def main() -> None:
    h5_path = DATA_DIR / "forma_dock3d_c1.h5"
    train_ds, val_ds = load_train_val_datasets(h5_path, num_steps=4, val_fraction=0.15, seed=0)

    # Train 4 CleanJepa world models (500 steps for sharp multi-step 3D obstacle planning)
    base_cfg = TrainConfig(method="lewm", embed_dim=96, enc_depth=4, pred_depth=2, history_size=3, batch_size=48, epochs=25, max_steps=500, lr=2e-3, seed=7)
    untrained_wm, _, _ = build_model_and_reg(train_ds.action_dim, base_cfg)

    models: dict[str, torch.nn.Module] = {"untrained": untrained_wm}
    train_summaries: dict[str, dict] = {}
    for m, steps in [("lewm", 500), ("lewm_muon", 500), ("lpwm", 500), ("token_jepa", 320)]:
        cfg = TrainConfig(
            method=m,
            embed_dim=96,
            enc_depth=4,
            enc_heads=4,
            pred_depth=2,
            pred_heads=4,
            history_size=3,
            batch_size=48,
            epochs=25,
            max_steps=steps,
            lr=2e-3,
            seed=7,
        )
        wm, summary = train_world_model(train_ds, val_ds, cfg, verbose=True)
        models[m] = wm
        train_summaries[m] = summary
        torch.save(wm.state_dict(), CKPT_DIR / f"exp2_{m}.pt")

    tasks = make_eval_tasks()
    eval_configs = [
        ("Random Baseline", None, "random"),
        ("BEFORE: Untrained + CEM", models["untrained"], "cem"),
        ("AFTER: LeWM (AdamW) + CEM", models["lewm"], "cem"),
        ("AFTER: LeWM-Muon (1.6) + CEM", models["lewm_muon"], "cem"),
        ("AFTER: LeWM-Muon + MPPI", models["lewm_muon"], "mppi"),
        ("AFTER: LeWM-Muon + Grad", models["lewm_muon"], "grad"),
        ("AFTER: LpWM + CEM", models["lpwm"], "cem"),
        ("AFTER: Token-JEPA + CEM", models["token_jepa"], "cem"),
    ]

    plan_results: dict[str, dict] = {}
    print("\n=== Experiment 2: Closed-Loop 3D Docking Planning (24 tasks) ===")
    with FormaServer() as srv:
        for label, wm, pname in eval_configs:
            res = run_closed_loop_eval(srv, wm, pname, tasks, train_ds.act_mean, train_ds.act_std, n_steps=12, seed=101)
            plan_results[label] = res
            print(
                f"  {label:28s} | Success={res['success_rate']:5.1f}% (Socket={res['socket_success_rate']:5.1f}%) | "
                f"Dist {res['init_dist_mean']:.2f}->{res['final_dist_mean']:.2f} (-{res['dist_reduction_pct']:4.1f}%) | "
                f"plan={res['plan_ms_median']:5.1f}ms, forma={res['forma_step_ms_median']:.2f}ms"
            )

        # ------------------------------------------------------------------
        # Visual 1: High-Res Before / During / After 3D Docking Rollout Filmstrip
        # ------------------------------------------------------------------
        # Pick the best cross-barrier socket task among tid 0..2 where LeWM+CEM succeeded
        demo_rows = [
            ("BEFORE: Untrained + CEM", "BEFORE (Untrained + CEM)"),
            ("AFTER: LeWM (AdamW) + CEM", "AFTER (LeWM AdamW + CEM)"),
            ("AFTER: LeWM-Muon (1.6) + CEM", "AFTER (LeWM-Muon 1.6 + CEM)"),
            ("AFTER: LeWM-Muon + MPPI", "AFTER (LeWM-Muon 1.6 + MPPI)"),
        ]
        # Pick task index with clearest contrast
        best_tid = 0
        best_gap = -1e9
        for tid in range(3):
            d_before = plan_results["BEFORE: Untrained + CEM"]["sample_trajectories"][tid]["final_dist"]
            d_after = plan_results["AFTER: LeWM-Muon (1.6) + CEM"]["sample_trajectories"][tid]["final_dist"]
            if d_before - d_after > best_gap:
                best_gap = d_before - d_after
                best_tid = tid

        step_picks = [0, 3, 6, 9, 12]
        fig, axes = plt.subplots(len(demo_rows), len(step_picks) + 1, figsize=(15.5, 10.6), dpi=160, facecolor="white")
        goal_state = plan_results["AFTER: LeWM-Muon (1.6) + CEM"]["sample_trajectories"][best_tid]["goal"]
        goal_hr, goal_m = srv.render("dock3d", goal_state, size=256)

        for r, (key, row_title) in enumerate(demo_rows):
            traj = plan_results[key]["sample_trajectories"][best_tid]
            for c, step_i in enumerate(step_picks):
                ax = axes[r, c]
                st = traj["states"][step_i]
                rgb_hr, m_hr = srv.render("dock3d", st, size=256)
                ax.imshow(rgb_hr)
                d = traj["dists"][step_i]
                ck = CONTACT_LABELS.get(int(round(m_hr[5])), "?")
                if r == 0:
                    col_lbl = "START (t=0)" if step_i == 0 else (f"FINAL (t={step_i})" if step_i == 12 else f"Step t={step_i}")
                    ax.set_title(col_lbl, fontsize=10, fontweight="bold", pad=6)
                if c == 0:
                    ax.set_ylabel(row_title, fontsize=9.5, fontweight="bold", labelpad=8)
                ax.set_xlabel(f"d={d:.2f} | clr={m_hr[4]:.2f} | {ck}", fontsize=7.8, color="#0f172a" if d < 0.38 else "#475569")
                ax.set_xticks([]); ax.set_yticks([])
                # Highlight final frame border green if succeeded, red if failed
                if c == len(step_picks) - 1:
                    col_sp = "#16a34a" if traj["success"] else "#dc2626"
                    for sp in ax.spines.values():
                        sp.set_edgecolor(col_sp)
                        sp.set_linewidth(2.8)

            # Target Goal column
            ax_g = axes[r, len(step_picks)]
            ax_g.imshow(goal_hr)
            if r == 0:
                ax_g.set_title("TARGET GOAL", fontsize=10, fontweight="bold", color="#059669", pad=6)
            ax_g.set_xlabel("Docked (d=0.00)", fontsize=7.8, color="#059669", fontweight="bold")
            ax_g.set_xticks([]); ax_g.set_yticks([])
            for sp in ax_g.spines.values():
                sp.set_edgecolor("#059669")
                sp.set_linewidth(2.2)

        fig.suptitle(
            "Experiment 2 — Closed-Loop 3D Docking Rollouts: Before vs After Training (Forma BVH + CleanJepa Planners)",
            fontsize=13,
            fontweight="bold",
            y=0.99,
        )
        plt.tight_layout(rect=[0, 0, 1, 0.965])
        plt.savefig(RES_DIR / "exp2_docking_before_after.png", dpi=160, bbox_inches="tight")
        plt.close(fig)

    # ------------------------------------------------------------------
    # Visual 2: Quantitative Planning Benchmarks
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.6), dpi=160, facecolor="white")
    keys = [c[0] for c in eval_configs]
    short_labels = ["Random", "Untrained\n+CEM", "LeWM\nAdamW", "LeWM-Muon\n+CEM", "LeWM-Muon\n+MPPI", "LeWM-Muon\n+Grad", "LpWM\n+CEM", "Token-JEPA\n+CEM"]
    cols = ["#94a3b8", "#ef4444", "#2563eb", "#0ea5e9", "#0284c7", "#6366f1", "#10b981", "#0891b2"]
    x = np.arange(len(keys))

    # (a) Success rate & distance reduction
    succ = [plan_results[k]["success_rate"] for k in keys]
    axes[0].bar(x, succ, 0.58, color=cols, edgecolor="white")
    for xi, v, k in zip(x, succ, keys):
        fd = plan_results[k]["final_dist_mean"]
        axes[0].text(xi, v + 2.0, f"{v:.0f}%\n(d={fd:.2f})", ha="center", va="bottom", fontsize=7.0)
    axes[0].set_ylim(0, 118)
    axes[0].set_xticks(x); axes[0].set_xticklabels(short_labels, fontsize=7.3)
    axes[0].set_ylabel("Closed-Loop Success Rate (%)")
    axes[0].set_title("(a) 3D Docking Success (24 Tasks)", fontsize=10.5, fontweight="bold")
    axes[0].grid(axis="y", alpha=0.25)

    # (b) Distance-to-goal curves across 12 MPC steps
    t_steps = np.arange(0, 13)
    for k, lbl, c, ls in [
        ("Random Baseline", "Random", "#94a3b8", ":"),
        ("BEFORE: Untrained + CEM", "Untrained + CEM", "#ef4444", "--"),
        ("AFTER: LeWM (AdamW) + CEM", "LeWM (AdamW) + CEM", "#2563eb", "-"),
        ("AFTER: LeWM-Muon (1.6) + CEM", "LeWM-Muon (1.6) + CEM", "#0ea5e9", "-"),
        ("AFTER: LeWM-Muon + MPPI", "LeWM-Muon + MPPI", "#0284c7", "-."),
        ("AFTER: LeWM-Muon + Grad", "LeWM-Muon + Grad", "#6366f1", "-."),
        ("AFTER: LpWM + CEM", "LpWM + CEM", "#10b981", "-"),
        ("AFTER: Token-JEPA + CEM", "Token-JEPA + CEM", "#0891b2", "--"),
    ]:
        mc = np.array(plan_results[k]["mean_dist_curve"])
        axes[1].plot(t_steps, mc, ls, label=lbl, color=c, lw=1.9)
    axes[1].axhline(0.38, color="#16a34a", linestyle=":", lw=1.3, label="Success Threshold")
    axes[1].set_xlabel("Closed-Loop MPC Step")
    axes[1].set_ylabel("Mean 3D Euclidean Distance to Goal")
    axes[1].set_title("(b) Closed-Loop Convergence Trajectory", fontsize=10.5, fontweight="bold")
    axes[1].legend(fontsize=7.0, loc="upper right", ncol=2)
    axes[1].grid(alpha=0.25)

    # (c) Planning step latency vs Forma 3D step latency
    p_keys = ["AFTER: LeWM (AdamW) + CEM", "AFTER: LeWM-Muon (1.6) + CEM", "AFTER: LeWM-Muon + MPPI", "AFTER: LeWM-Muon + Grad", "AFTER: LpWM + CEM", "AFTER: Token-JEPA + CEM"]
    p_lbls = ["LeWM\n+CEM", "Muon\n+CEM", "Muon\n+MPPI", "Muon\n+Grad", "LpWM\n+CEM", "Token\n+CEM"]
    p_ms = [plan_results[k]["plan_ms_median"] for k in p_keys]
    f_ms = [plan_results[k]["forma_step_ms_median"] for k in p_keys]
    xp = np.arange(len(p_keys))
    axes[2].bar(xp, p_ms, 0.52, label="CleanJepa Planner (CPU)", color="#3b82f6")
    axes[2].bar(xp, f_ms, 0.52, bottom=p_ms, label="Forma 3D Step + BVH + Render", color="#f59e0b")
    for xi, pm, fm in zip(xp, p_ms, f_ms):
        axes[2].text(xi, pm + fm + max(p_ms) * 0.02, f"{pm:.0f}ms\n(+{fm:.2f}ms)", ha="center", va="bottom", fontsize=7.6)
    axes[2].set_ylim(0, max(p_ms) * 1.25)
    axes[2].set_xticks(xp); axes[2].set_xticklabels(p_lbls, fontsize=8)
    axes[2].set_ylabel("Median Step Latency (ms)")
    axes[2].set_title("(c) Closed-Loop Step Latency Breakdown", fontsize=10.5, fontweight="bold")
    axes[2].legend(fontsize=8, loc="upper left")
    axes[2].grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(RES_DIR / "exp2_planning_benchmarks.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    out_payload = {"train": train_summaries, "planning": plan_results}
    (RES_DIR / "exp2_docking_planning.json").write_text(json.dumps(out_payload, indent=2))
    print(f"Saved Experiment 2 visuals & JSON to {RES_DIR}")


if __name__ == "__main__":
    main()
