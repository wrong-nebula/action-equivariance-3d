"""Track 4 (Step 2): Full 30-Episode Cross-Barrier Closed-Loop Benchmark on Live Rust `dock3d` BVH.

Evaluates 4 purely pixel-based planners (ZERO ground-truth state leakage!) + 1 Oracle State-Space
upper bound on the exact same 30 verified cross-barrier `dock3d` initial states (`T = 24` steps):
  1. Random Policy
  2. Vanilla L2 CEM (Exp 2 Baseline: H=6 greedy latent L2)
  3. Clearance-Potential Long-Horizon MPPI (H=10 latent L2 + clr_head + contact_head)
  4. Hierarchical Subgoal + Clearance-Potential MPPI (Pixel-Only: pose_head + imagined direct
     obstruction check + Clearance-Potential MPPI)
  5. Oracle State-Space Upper Bound (true (x, y, z) reference)

Saves complete outside-judge metrics & trajectories to `track4_dock3d_pixel_planning.json`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

TRACK_DIR = Path(__file__).resolve().parent
EXP_ROOT = TRACK_DIR.parent
SCALE_DIR = EXP_ROOT / "colab_scale_exp4"
for p in (str(TRACK_DIR), str(EXP_ROOT), str(SCALE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from forma_env import FormaServer
from planners import (
    ClearancePotentialMPPIPlanner,
    HierarchicalClearanceMPPIPlanner,
    OracleStatePlanner,
    RandomPixelPlanner,
    VanillaL2CEMPlanner,
    evaluate_planner_on_tasks,
    make_cross_barrier_tasks,
)
from scale_trainer import load_checkpoint
from train_probes import CKPT_PATH, FORMA_BIN, OUT_CKPT, OUT_METRICS, FrozenDock3DProbes

OUT_JSON = TRACK_DIR / "track4_dock3d_pixel_planning.json"


def strip_filmstrips(res: dict[str, Any]) -> dict[str, Any]:
    clean = dict(res)
    clean_eps = []
    for e in res["episodes"]:
        ec = {k: v for k, v in e.items() if k != "_filmstrip"}
        clean_eps.append(ec)
    clean["episodes"] = clean_eps
    return clean


def main() -> None:
    t_all0 = time.perf_counter()
    print(f"[Track 4 / Step 2] Loading frozen world model ({CKPT_PATH}) & probes ({OUT_CKPT})...", flush=True)
    wm, _ = load_checkpoint(CKPT_PATH, device="cpu")
    for p in wm.parameters():
        p.requires_grad_(False)
    wm.eval()

    pckpt = torch.load(OUT_CKPT, map_location="cpu", weights_only=False)
    probes = FrozenDock3DProbes(pckpt["embed_dim"], pckpt["hidden_dim"])
    probes.load_state_dict(pckpt["state_dict"])
    for p in probes.parameters():
        p.requires_grad_(False)
    probes.eval()

    probe_metrics = json.loads(OUT_METRICS.read_text(encoding="utf-8"))

    N_TASKS = 30
    HORIZON_STEPS = 24

    with FormaServer(FORMA_BIN) as srv:
        tasks = make_cross_barrier_tasks(srv, n_tasks=N_TASKS, seed=2026)
        print(
            f"[Track 4 / Step 2] Verified {len(tasks)}/30 strictly cross-barrier tasks "
            f"(mean init dist={np.mean([t['init_dist'] for t in tasks]):.3f}, "
            f"100% straight-line blocked by central barrier).",
            flush=True,
        )

        planner_specs = [
            ("random", RandomPixelPlanner(seed=100), False),
            ("vanilla_l2_cem", VanillaL2CEMPlanner(wm, horizon=6, num_samples=64, topk=10, n_iters=5, seed=101), False),
            (
                "clearance_mppi",
                ClearancePotentialMPPIPlanner(wm, probes, horizon=10, num_samples=56, n_iters=4, seed=102),
                False,
            ),
            (
                "hierarchical_clearance_mppi",
                HierarchicalClearanceMPPIPlanner(wm, probes, horizon=8, num_samples=56, n_iters=4, seed=103),
                False,
            ),
            ("oracle_state", OracleStatePlanner(), True),
        ]

        results: dict[str, Any] = {}
        print("\n=== Track 4: Closed-Loop 3D Cross-Barrier Docking (30 tasks x 24 steps, Live Rust BVH) ===", flush=True)
        for key, pl, is_orc in planner_specs:
            t0 = time.perf_counter()
            res = evaluate_planner_on_tasks(
                srv,
                pl,
                tasks,
                horizon_steps=HORIZON_STEPS,
                is_oracle=is_orc,
                record_filmstrip_ids=(),
            )
            dt = time.perf_counter() - t0
            res_clean = strip_filmstrips(res)
            res_clean["eval_wall_sec"] = round(dt, 2)
            res_clean["pixel_only"] = not is_orc
            results[key] = res_clean

            print(
                f"  {pl.name:33s} | Dock={res['dock_success_pct']:5.1f}% "
                f"(Seated={res['strict_seated_dock_pct']:5.1f}%, ColFree={res['collision_free_dock_pct']:5.1f}%) | "
                f"ObsCol={res['barrier_collision_step_pct']:5.1f}% | "
                f"Dist {res['init_dist_mean']:.2f}->{res['final_dist_mean']:.2f}±{res['final_dist_std']:.2f} "
                f"({res['dist_reduction_pct']:+5.1f}%) | "
                f"SockClr={res['final_clr_sock_mean']:.3f}±{res['final_clr_sock_std']:.3f} | "
                f"plan={res['plan_ms_median']:5.1f}ms, bvh={res['forma_step_ms_median']:.2f}ms ({dt:.1f}s)",
                flush=True,
            )

    payload = {
        "experiment": "Track 4 — Pixel-Only Contact-Aware 3D Assembly Planning (dock3d)",
        "world_model_ckpt": str(CKPT_PATH),
        "probes_ckpt": str(OUT_CKPT),
        "forma_binary": str(FORMA_BIN),
        "protocol": {
            "num_tasks": N_TASKS,
            "closed_loop_steps": HORIZON_STEPS,
            "img_size": 128,
            "zero_state_leakage_for_pixel_planners": True,
            "outside_judge": "Live Rust Forma BVH clearance() + classify_contact()",
            "dock_threshold_exp2": "final_dist < 0.38 and final_k_obs != Intersecting",
            "strict_seated_threshold": "final_dist < 0.25 and final_clr_sock < 0.12 and final_k_obs != Intersecting and final_k_sock != Intersecting",
            "collision_free_dock_threshold": "dock_success and barrier_collision_steps == 0",
        },
        "probes_and_rollout": probe_metrics,
        "tasks": tasks,
        "planners": results,
        "total_eval_sec": round(time.perf_counter() - t_all0, 2),
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[Track 4 / Step 2] Saved full benchmark metrics -> {OUT_JSON} ({payload['total_eval_sec']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
