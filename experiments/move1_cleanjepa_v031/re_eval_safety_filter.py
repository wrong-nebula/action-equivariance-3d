"""Fast re-evaluation of the fixed INTACT + 1-Step Clearance Safety Filter (and uncontended timing check)
using the already-trained checkpoints from `mission_a_dock3d_intact_lewam.py`.

Fixes the socket-ejection bug in the initial safety filter (which had thresholded `p_sock_inter > 0.30`
even though `contact_head` outputs 0.998 at the seated goal pose!). Now strictly checks obstacle
clearance (`obs_clr_next < obs_margin` or `p_obs_flush > 0.35`) via 1-step `wm.predict` + `clr_head`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

MOVE1_DIR = Path(__file__).resolve().parent
EXP_ROOT = MOVE1_DIR.parent
TRACK4_DIR = EXP_ROOT / "track4_dock3d_planning"
SCALE_DIR = EXP_ROOT / "colab_scale_exp4"
for p in (str(MOVE1_DIR), str(TRACK4_DIR), str(EXP_ROOT), str(SCALE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from cleanjepa.models.intact import IntentActionActor, goal_intent
from cleanjepa.models.lewam import LeWAM
from forma_env import FormaServer
from mission_a_dock3d_intact_lewam import (
    FORMA_BIN,
    OUT_INTACT_CKPT,
    OUT_JSON,
    OUT_LEWAM_CKPT,
    INTACTDirectPixelPlanner,
    LeWAMPixelPlanner,
)
from planners import (
    ACT_CLIP_NORM,
    WorldModelPlannerBase,
    evaluate_planner_on_tasks,
    make_cross_barrier_tasks,
    norm_to_raw_action,
    raw_to_norm_action,
)
from scale_trainer import load_checkpoint
from train_probes import CKPT_PATH, OUT_CKPT, FrozenDock3DProbes


class CleanINTACTClearanceSafetyFilter(WorldModelPlannerBase):
    """Single-pass INTACT proposal verified by 1-step `wm.predict` + frozen `clr_head`."""

    name = "INTACT + Clearance Safety Filter"

    def __init__(
        self,
        wm,
        probes: FrozenDock3DProbes,
        obs_margin: float = 0.12,
        seed: int = 104,
    ):
        super().__init__(wm, seed=seed)
        self.probes = probes
        self.obs_margin = obs_margin
        self.prev_action_norm = torch.zeros(1, 3)
        self.filter_trigger_steps = 0
        self.total_steps = 0
        self.repair_deltas_raw = torch.tensor(
            [
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.65],
                [-0.25, 0.0, 0.85],
                [-0.35, 0.0, 1.00],
                [-0.55, 0.0, 0.80],
                [0.25, 0.0, 0.65],
                [0.0, 0.45, 0.55],
                [0.0, -0.45, 0.55],
                [0.35, 0.35, 0.35],
                [0.35, -0.35, 0.35],
                [0.0, 0.0, 0.35],
                [-0.25, 0.0, 0.30],
            ],
            dtype=torch.float32,
        )

    def reset(self, goal_rgb: np.ndarray) -> None:
        super().reset(goal_rgb)
        self.prev_action_norm = torch.zeros(1, 3)

    @torch.no_grad()
    def _predict_1step(self, cand_a_norm: torch.Tensor) -> torch.Tensor:
        N = cand_a_norm.size(0)
        z_ctx, a_past = self._build_ctx(N)
        act_seq = torch.cat([a_past, cand_a_norm.unsqueeze(1)], dim=1) if a_past is not None else cand_a_norm.unsqueeze(1)
        return self.wm.predict(z_ctx, self.wm.encode_actions(act_seq))[:, -1]

    @torch.no_grad()
    def act(self, obs_rgb: np.ndarray) -> np.ndarray:
        z_now = self._push_obs(obs_rgb).squeeze(1)
        assert self.z_goal is not None
        z_g = self.z_goal.squeeze(1)

        intent = goal_intent(z_now, z_g, "goal_displacement", 1.0)
        a_prop_norm = self.wm.intent_actor(z_now, intent, self.wm.encode_actions(self.prev_action_norm))[0].clamp(
            -ACT_CLIP_NORM, ACT_CLIP_NORM
        )

        # 1-step imagined clearance check (obstacle clearance only — never ejects from socket!)
        z_next = self._predict_1step(a_prop_norm)
        obs_clr_next = float(self.probes.clr_head(z_next)[0, 1].item())
        p_obs_flush = float(F.softmax(self.probes.obs_contact_head(z_next), dim=-1)[0, 2].item())

        self.total_steps += 1
        if obs_clr_next >= self.obs_margin and p_obs_flush < 0.35:
            a_chosen_norm = a_prop_norm[0]
        else:
            self.filter_trigger_steps += 1
            a_prop_raw = norm_to_raw_action(a_prop_norm[0])
            cand_raw = (a_prop_raw.unsqueeze(0) + self.repair_deltas_raw).clamp(-1.0, 1.0)
            cand_norm = raw_to_norm_action(cand_raw)
            z_cands = self._predict_1step(cand_norm)
            obs_c = self.probes.clr_head(z_cands)[:, 1]
            obs_p = F.softmax(self.probes.obs_contact_head(z_cands), dim=-1)[:, 2]
            dev_cost = (cand_raw - a_prop_raw.unsqueeze(0)).pow(2).sum(dim=-1)
            obs_viol = F.relu(self.obs_margin + 0.04 - obs_c).pow(2)
            lat_goal = (z_cands - z_g).pow(2).mean(dim=-1)
            cost = 1.0 * dev_cost + 1.5 * lat_goal + 260.0 * obs_viol + 20.0 * obs_p
            a_chosen_norm = cand_norm[int(cost.argmin().item())].clamp(-ACT_CLIP_NORM, ACT_CLIP_NORM)

        self.prev_action_norm = a_chosen_norm.unsqueeze(0).detach().clone()
        self._push_action_norm(a_chosen_norm)
        return norm_to_raw_action(a_chosen_norm).numpy().astype(np.float64)


def main() -> None:
    wm, _ = load_checkpoint(CKPT_PATH, device="cpu")
    for p in wm.parameters():
        p.requires_grad_(False)
    wm.eval()

    ck = torch.load(OUT_INTACT_CKPT, map_location="cpu", weights_only=False)
    actor = IntentActionActor(192, 192, 3, hidden_dim=512, depth=3, dropout=0.05)
    actor.load_state_dict(ck["state_dict"])
    actor.eval()
    wm.intent_actor = actor

    pckpt = torch.load(OUT_CKPT, map_location="cpu", weights_only=False)
    probes = FrozenDock3DProbes(pckpt["embed_dim"], pckpt["hidden_dim"])
    probes.load_state_dict(pckpt["state_dict"])
    probes.eval()

    lewam = LeWAM(
        encoder=wm.encoder, action_dim=3, frameskip=1, z_dim=192, proj_hidden=384,
        d_model=192, n_heads=4, depth=3, dropout=0.05, n_flow_steps=6,
        num_actions_pred=4, num_states_pred=2, history_len=2, goal_type="sampled",
        action_head="flow", state_head="mse",
    )
    lck = torch.load(OUT_LEWAM_CKPT, map_location="cpu", weights_only=False)
    lewam.load_state_dict(lck["state_dict"], strict=False)
    lewam.eval()

    payload = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    mppi_ms = float(payload["comparison"]["hierarchical_clearance_mppi"]["plan_ms_median"])

    with FormaServer(FORMA_BIN) as srv:
        tasks = make_cross_barrier_tasks(srv, n_tasks=30, seed=2026)

        sf = CleanINTACTClearanceSafetyFilter(wm, probes, obs_margin=0.12, seed=104)
        t0 = time.perf_counter()
        res_sf = evaluate_planner_on_tasks(srv, sf, tasks, horizon_steps=24, is_oracle=False, record_filmstrip_ids=())
        res_sf["eval_wall_sec"] = round(time.perf_counter() - t0, 2)
        res_sf["pixel_only"] = True
        res_sf["safety_filter_trigger_pct"] = round(100.0 * sf.filter_trigger_steps / max(sf.total_steps, 1), 2)
        print(
            f"  {sf.name:34s} | Dock={res_sf['dock_success_pct']:5.1f}% "
            f"(Seated={res_sf['strict_seated_dock_pct']:5.1f}%, ColFree={res_sf['collision_free_dock_pct']:5.1f}%) | "
            f"ObsCol={res_sf['barrier_collision_step_pct']:5.2f}% | "
            f"Dist {res_sf['init_dist_mean']:.2f}->{res_sf['final_dist_mean']:.2f} ({res_sf['dist_reduction_pct']:+5.1f}%) | "
            f"plan={res_sf['plan_ms_median']:5.2f}ms/step | trigger={res_sf['safety_filter_trigger_pct']:.2f}%",
            flush=True,
        )

        # Also re-time lewam_reactive uncontended (fresh process, no prior grad graph)
        lr = LeWAMPixelPlanner(lewam, horizon=1, num_proposals=1, grad_steps=0, h_max=16, total_horizon=24, seed=106)
        lr.name = "CleanJepa v0.3.1 LeWAM (Reactive)"
        t0 = time.perf_counter()
        res_lr = evaluate_planner_on_tasks(srv, lr, tasks, horizon_steps=24, is_oracle=False, record_filmstrip_ids=())
        res_lr["eval_wall_sec"] = round(time.perf_counter() - t0, 2)
        res_lr["pixel_only"] = True
        print(
            f"  {lr.name:34s} | Dock={res_lr['dock_success_pct']:5.1f}% "
            f"(Seated={res_lr['strict_seated_dock_pct']:5.1f}%, ColFree={res_lr['collision_free_dock_pct']:5.1f}%) | "
            f"ObsCol={res_lr['barrier_collision_step_pct']:5.2f}% | "
            f"Dist {res_lr['init_dist_mean']:.2f}->{res_lr['final_dist_mean']:.2f} ({res_lr['dist_reduction_pct']:+5.1f}%) | "
            f"plan={res_lr['plan_ms_median']:5.2f}ms/step",
            flush=True,
        )

    payload["comparison"]["intact_safety_filter"] = {k: v for k, v in res_sf.items() if k != "episodes"}
    payload["comparison"]["lewam_reactive"] = {k: v for k, v in res_lr.items() if k != "episodes"}
    for k in ("intact_direct", "lewam_planner", "lewam_reactive", "intact_safety_filter"):
        payload["speedups_vs_track4_mppi"][k] = round(
            mppi_ms / max(float(payload["comparison"][k]["plan_ms_median"]), 0.01), 1
        )
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("Updated speedups vs Track 4 MPPI:", payload["speedups_vs_track4_mppi"], flush=True)


if __name__ == "__main__":
    main()
