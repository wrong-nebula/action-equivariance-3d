"""Track 4: Purely Pixel-Based Contact-Aware Planners & Outside-Judge Evaluator for `dock3d`.

STRICT INTEGRITY GUARANTEE:
  - Every pixel planner implements `PixelPlanner(obs_rgb: np.ndarray) -> np.ndarray` and ONLY ever
    receives 128x128 RGB frames (`goal_rgb`, `obs_rgb`). ZERO ground-truth (x, y, z) or BVH
    clearances are ever passed to any pixel planner.
  - Ground-truth Forma Rust BVH `clearance()` and `classify_contact()` from `/tmp/forma-jepa-snapshot`
    are used strictly as the outside judge to evaluate collisions and docking success.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

TRACK_DIR = Path(__file__).resolve().parent
EXP_ROOT = TRACK_DIR.parent
SCALE_DIR = EXP_ROOT / "colab_scale_exp4"
for p in (str(TRACK_DIR), str(EXP_ROOT), str(SCALE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from cleanjepa import JEPAWorldModel
from forma_env import FormaServer
from streams import DEFAULT_ACTION_STATS, normalize_clip_tensor
from train_probes import FrozenDock3DProbes

SOCKET_GOAL = np.array([0.82, 0.45, 0.36], dtype=np.float64)
DOCK3D_STEP = np.array([0.34, 0.34, 0.24], dtype=np.float64)
DOCK3D_LIM_XY = 1.32
DOCK3D_Z_MIN = 0.36
DOCK3D_Z_MAX = 1.38

ACT_MEAN = torch.tensor(DEFAULT_ACTION_STATS["dock3d"][0], dtype=torch.float32)
ACT_STD = torch.tensor(DEFAULT_ACTION_STATS["dock3d"][1], dtype=torch.float32)
ACT_CLIP_NORM = float((1.0 / ACT_STD.min()).item())


def raw_to_norm_action(a_raw: torch.Tensor) -> torch.Tensor:
    return (a_raw - ACT_MEAN) / ACT_STD


def norm_to_raw_action(a_norm: torch.Tensor) -> torch.Tensor:
    return (a_norm * ACT_STD + ACT_MEAN).clamp(-1.0, 1.0)


def encode_rgb_single(wm: JEPAWorldModel, rgb_u8: np.ndarray) -> torch.Tensor:
    """Encode single (128, 128, 3) uint8 frame -> (1, 1, D) float32 latent."""
    t = torch.from_numpy(np.ascontiguousarray(rgb_u8)).permute(2, 0, 1).float().div_(255.0)
    x = normalize_clip_tensor(t).unsqueeze(0).unsqueeze(0)  # (1, 1, 3, H, W)
    with torch.no_grad():
        return wm.encode_pixels(x).float()


def sample_correlated_noise(
    num_samples: int,
    horizon: int,
    action_dim: int,
    rho: float,
    gen: torch.Generator,
) -> torch.Tensor:
    """Temporally correlated AR(1) Gaussian noise (N, H, A) with unit marginal variance."""
    eps = torch.zeros(num_samples, horizon, action_dim)
    u = torch.randn(num_samples, horizon, action_dim, generator=gen)
    scale = float(np.sqrt(max(1.0 - rho * rho, 1e-6)))
    eps[:, 0] = u[:, 0]
    for t in range(1, horizon):
        eps[:, t] = rho * eps[:, t - 1] + scale * u[:, t]
    return eps


# ---------------------------------------------------------------------------
# 30 Challenging Cross-Barrier Initial States (Verified via Rust Forma BVH)
# ---------------------------------------------------------------------------


def make_cross_barrier_tasks(srv: FormaServer, n_tasks: int = 30, seed: int = 2026) -> list[dict[str, Any]]:
    """Generate `n_tasks` deterministic start states strictly behind the central barrier.

    Verifies via live Forma Rust BVH that:
      1. Start state is strictly obstacle-free (`kind_obs == 0`, `clr_obs >= 0.08`).
      2. A greedy straight-line trajectory toward SOCKET_GOAL genuinely collides with the barrier
         (i.e. 100% of tasks require navigating OVER or AROUND the barrier!).
    """
    rng = np.random.default_rng(seed)
    tasks: list[dict[str, Any]] = []
    attempts = 0
    while len(tasks) < n_tasks and attempts < 5000:
        attempts += 1
        x = float(rng.uniform(-1.22, -0.64))
        y = float(rng.uniform(-0.82, 0.82))
        z = float(rng.uniform(0.38, 0.84))
        start = np.array([x, y, z], dtype=np.float64)

        _, m0 = srv.render("dock3d", start, size=128)
        if int(round(m0[7])) != 0 or float(m0[6]) < 0.08:
            continue

        # Verify straight segment from start -> SOCKET_GOAL crosses the barrier (hits Intersecting)
        hits_barrier = False
        for alpha in np.linspace(0.08, 0.92, 18):
            pt = (1.0 - alpha) * start + alpha * SOCKET_GOAL
            _, mp = srv.render("dock3d", pt, size=64)
            if int(round(mp[7])) == 3:  # ContactKind::Intersecting with obstacle
                hits_barrier = True
                break
        if not hits_barrier:
            continue

        tasks.append({
            "task_id": len(tasks),
            "start": start.tolist(),
            "goal": SOCKET_GOAL.tolist(),
            "init_dist": round(float(np.linalg.norm(start - SOCKET_GOAL)), 4),
            "init_clr_obs": round(float(m0[6]), 4),
            "init_clr_sock": round(float(m0[4]), 4),
            "straight_line_blocked": True,
        })

    assert len(tasks) == n_tasks, f"Only found {len(tasks)}/{n_tasks} cross-barrier tasks"
    return tasks


# ---------------------------------------------------------------------------
# Planner Interface (Pixel-Only Planners NEVER see ground-truth state!)
# ---------------------------------------------------------------------------


class BasePixelPlanner:
    name: str = "base"

    def reset(self, goal_rgb: np.ndarray) -> None:
        raise NotImplementedError

    def act(self, obs_rgb: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class RandomPixelPlanner(BasePixelPlanner):
    name = "Random Policy"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def reset(self, goal_rgb: np.ndarray) -> None:
        pass

    def act(self, obs_rgb: np.ndarray) -> np.ndarray:
        return self.rng.uniform(-1.0, 1.0, size=3).astype(np.float64)


class WorldModelPlannerBase(BasePixelPlanner):
    """Shared latent-history buffer for pixel-only world-model planners."""

    def __init__(self, wm: JEPAWorldModel, seed: int = 0):
        self.wm = wm
        self.H_ctx = int(wm.history_size)
        self.seed = seed
        self.gen = torch.Generator().manual_seed(seed)
        self.z_goal: torch.Tensor | None = None
        self.z_hist: list[torch.Tensor] = []  # list of (1, 1, D)
        self.a_hist: list[torch.Tensor] = []  # list of (1, 1, 3) normalized

    def reset(self, goal_rgb: np.ndarray) -> None:
        self.z_goal = encode_rgb_single(self.wm, goal_rgb)  # (1, 1, D)
        self.z_hist = []
        self.a_hist = []

    def _push_obs(self, obs_rgb: np.ndarray) -> torch.Tensor:
        z_now = encode_rgb_single(self.wm, obs_rgb)  # (1, 1, D)
        self.z_hist.append(z_now)
        return z_now

    def _push_action_norm(self, a_norm: torch.Tensor) -> None:
        self.a_hist.append(a_norm.detach().reshape(1, 1, 3).clone())

    def _build_ctx(self, num_samples: int) -> tuple[torch.Tensor, torch.Tensor | None]:
        k = min(len(self.z_hist), self.H_ctx)
        z_ctx = torch.cat(self.z_hist[-k:], dim=1).expand(num_samples, k, -1).contiguous()
        if k > 1:
            a_past = torch.cat(self.a_hist[-(k - 1) :], dim=1).expand(num_samples, k - 1, -1).contiguous()
        else:
            a_past = None
        return z_ctx, a_past

    @torch.no_grad()
    def _rollout_future(self, cand_a_norm: torch.Tensor) -> torch.Tensor:
        """Roll out candidate normalized future actions (N, H, 3) -> imagined latents (N, H, D)."""
        N = cand_a_norm.size(0)
        z_ctx, a_past = self._build_ctx(N)
        k = z_ctx.size(1)
        act_seq = torch.cat([a_past, cand_a_norm], dim=1) if a_past is not None else cand_a_norm
        z_full = self.wm.rollout(z_ctx, act_seq)  # (N, k + H, D)
        return z_full[:, k:]  # (N, H, D)


# ---------------------------------------------------------------------------
# Planner 2: Vanilla L2 CEM (Exp 2 Baseline — short horizon H=6 greedy L2)
# ---------------------------------------------------------------------------


class VanillaL2CEMPlanner(WorldModelPlannerBase):
    """Exp 2 baseline: short-horizon (H=6) greedy latent L2 CEM `min ||z_H - z_goal||^2`."""

    name = "Vanilla L2 CEM (Exp 2)"

    def __init__(
        self,
        wm: JEPAWorldModel,
        horizon: int = 6,
        num_samples: int = 64,
        topk: int = 10,
        n_iters: int = 6,
        seed: int = 0,
    ):
        super().__init__(wm, seed=seed)
        self.horizon = horizon
        self.num_samples = num_samples
        self.topk = topk
        self.n_iters = n_iters

    @torch.no_grad()
    def act(self, obs_rgb: np.ndarray) -> np.ndarray:
        self._push_obs(obs_rgb)
        assert self.z_goal is not None
        z_g = self.z_goal.squeeze(1)  # (1, D)

        mu = torch.zeros(self.horizon, 3)
        std = torch.full((self.horizon, 3), 1.35)

        for _ in range(self.n_iters):
            noise = torch.randn(self.num_samples, self.horizon, 3, generator=self.gen)
            cand = (mu.unsqueeze(0) + std.unsqueeze(0) * noise).clamp(-ACT_CLIP_NORM, ACT_CLIP_NORM)
            z_fut = self._rollout_future(cand)  # (N, H, D)
            # Greedy terminal L2 latent distance (exact Exp 2 objective!)
            cost = (z_fut[:, -1] - z_g).pow(2).sum(dim=-1)
            elite_idx = torch.topk(cost, k=self.topk, largest=False).indices
            elites = cand[elite_idx]
            mu = elites.mean(dim=0)
            std = elites.std(dim=0).clamp(0.15, 2.0)

        a_norm = mu[0].clamp(-ACT_CLIP_NORM, ACT_CLIP_NORM)
        self._push_action_norm(a_norm)
        return norm_to_raw_action(a_norm).numpy().astype(np.float64)


# ---------------------------------------------------------------------------
# Planner 3: Clearance-Potential Long-Horizon MPPI (Pure Latent + clr_head)
# ---------------------------------------------------------------------------


class ClearancePotentialMPPIPlanner(WorldModelPlannerBase):
    """Long-horizon (H=10) MPPI optimizing latent goal distance + imagined clearance potential.

    Uses ONLY `wm.rollout`, `clr_head`, and `contact_head` (NO explicit pose waypoints).
    Includes temporally correlated action exploration and warm-starting so long-horizon
    imagined trajectories can discover obstacle-avoiding arcs purely in latent space.
    """

    name = "Clearance-Potential MPPI"

    def __init__(
        self,
        wm: JEPAWorldModel,
        probes: FrozenDock3DProbes,
        horizon: int = 10,
        num_samples: int = 64,
        n_iters: int = 5,
        temperature: float = 0.32,
        obs_margin: float = 0.14,
        w_goal: float = 5.5,
        w_sock: float = 0.8,
        w_obs: float = 65.0,
        w_col: float = 1.8,
        seed: int = 0,
    ):
        super().__init__(wm, seed=seed)
        self.probes = probes
        self.horizon = horizon
        self.num_samples = num_samples
        self.n_iters = n_iters
        self.temperature = temperature
        self.obs_margin = obs_margin
        self.w_goal = w_goal
        self.w_sock = w_sock
        self.w_obs = w_obs
        self.w_col = w_col
        self.prev_mu: torch.Tensor | None = None

    def reset(self, goal_rgb: np.ndarray) -> None:
        super().reset(goal_rgb)
        self.prev_mu = None

    @torch.no_grad()
    def act(self, obs_rgb: np.ndarray) -> np.ndarray:
        self._push_obs(obs_rgb)
        assert self.z_goal is not None
        z_g = self.z_goal.squeeze(1)  # (1, D)

        if self.prev_mu is None:
            mu = torch.zeros(self.horizon, 3)
        else:
            mu = torch.cat([self.prev_mu[1:], torch.zeros(1, 3)], dim=0)

        # Generic action-space exploration seeds on iter 0 (lift-over, arc-left, arc-right, high-cruise)
        # using ZERO state or barrier coordinates — lets long-horizon MPPI discover non-greedy modes.
        lift_raw = torch.tensor([[0.0, 0.0, 1.0]] * 4 + [[0.95, 0.30, 0.20]] * 4 + [[0.50, 0.15, -0.85]] * (self.horizon - 8))
        lift_fwd_raw = torch.tensor([[0.45, 0.20, 1.0]] * 3 + [[0.95, 0.25, 0.10]] * 4 + [[0.35, 0.10, -1.0]] * (self.horizon - 7))
        arc_neg_raw = torch.tensor([[-0.10, -1.0, 0.30]] * 4 + [[0.95, -0.25, 0.10]] * 3 + [[0.65, 0.95, -0.35]] * (self.horizon - 7))
        arc_pos_raw = torch.tensor([[-0.10, 1.0, 0.30]] * 4 + [[0.95, 0.25, 0.10]] * 3 + [[0.65, -0.65, -0.35]] * (self.horizon - 7))
        priors = torch.stack([
            raw_to_norm_action(lift_raw[: self.horizon]),
            raw_to_norm_action(lift_fwd_raw[: self.horizon]),
            raw_to_norm_action(arc_neg_raw[: self.horizon]),
            raw_to_norm_action(arc_pos_raw[: self.horizon]),
        ], dim=0)  # (4, H, 3)

        std_schedule = [1.45, 1.05, 0.72, 0.48, 0.32]
        for it in range(self.n_iters):
            sig = std_schedule[min(it, len(std_schedule) - 1)]
            n_corr = self.num_samples - 5
            noise = sample_correlated_noise(n_corr, self.horizon, 3, rho=0.72, gen=self.gen)
            cand_main = (mu.unsqueeze(0) + sig * noise).clamp(-ACT_CLIP_NORM, ACT_CLIP_NORM)
            if it == 0:
                extra = torch.cat([mu.unsqueeze(0), priors], dim=0).clamp(-ACT_CLIP_NORM, ACT_CLIP_NORM)
            else:
                extra = (mu.unsqueeze(0) + 0.22 * sig * torch.randn(5, self.horizon, 3, generator=self.gen)).clamp(
                    -ACT_CLIP_NORM, ACT_CLIP_NORM
                )
            cand = torch.cat([cand_main, extra], dim=0)  # (N, H, 3)

            z_fut = self._rollout_future(cand)  # (N, H, D)
            clr = self.probes.clr_head(z_fut)  # (N, H, 2) -> [sock_clr, obs_clr]
            sock_clr = clr[..., 0]
            obs_clr = clr[..., 1]
            sock_probs = F.softmax(self.probes.contact_head(z_fut), dim=-1)
            obs_probs = F.softmax(self.probes.obs_contact_head(z_fut), dim=-1)
            p_sock_inter = sock_probs[..., 3]
            p_obs_near = obs_probs[..., 1] + 2.5 * obs_probs[..., 2]

            # Per-dimension latent MSE (O(1.0) scale, properly balanced against clearance potential!)
            lat_mse = (z_fut - z_g.unsqueeze(1)).pow(2).mean(dim=-1)  # (N, H)
            goal_cost = self.w_goal * (0.70 * lat_mse[:, -1] + 0.30 * lat_mse[:, -3:].mean(dim=1))

            # Socket clearance attraction (minimum valid inside-socket clearance is ~0.077)
            sock_cost = self.w_sock * (
                F.relu(sock_clr[:, -1] - 0.075) + 0.35 * F.relu(sock_clr[:, -3:].mean(dim=1) - 0.075)
            )

            # Strong obstacle clearance potential repulsion along the entire imagined horizon
            obs_viol = F.relu(self.obs_margin - obs_clr).pow(2)
            obs_cost = self.w_obs * (0.55 * obs_viol.mean(dim=1) + 0.45 * obs_viol.max(dim=1).values)

            # Contact-classifier safety cost (penalize socket-rim intersection and obstacle near/flush contact)
            col_cost = self.w_col * (p_sock_inter.mean(dim=1) + 0.85 * p_obs_near.mean(dim=1))

            # Mild action smoothness regularization
            smooth_cost = 0.02 * (cand[:, 1:] - cand[:, :-1]).pow(2).mean(dim=(1, 2))

            total_cost = goal_cost + sock_cost + obs_cost + col_cost + smooth_cost
            c_min = total_cost.min()
            c_scale = total_cost.std().clamp_min(0.15)
            weights = F.softmax(-(total_cost - c_min) / (self.temperature * c_scale), dim=0)
            mu = torch.einsum("n,nha->ha", weights, cand).clamp(-ACT_CLIP_NORM, ACT_CLIP_NORM)

        self.prev_mu = mu.clone()
        a_norm = mu[0].clamp(-ACT_CLIP_NORM, ACT_CLIP_NORM)
        self._push_action_norm(a_norm)
        return norm_to_raw_action(a_norm).numpy().astype(np.float64)


# ---------------------------------------------------------------------------
# Planner 4: Hierarchical Subgoal + Clearance-Potential MPPI (100% Pixel-Only)
# ---------------------------------------------------------------------------


class HierarchicalClearanceMPPIPlanner(WorldModelPlannerBase):
    """100% Pixel-Only Hierarchical Subgoal + Clearance-Potential MPPI.

    Zero ground-truth state or hardcoded barrier geometry:
      1. Infers current pose `p_hat = pose_head(z_now)` and goal pose `g_hat = pose_head(z_goal)`
         strictly from encoded RGB frames.
      2. Tests a 10-step imagined straight-line rollout `wm.rollout` toward `g_hat` and inspects
         `clr_head(z_direct)[:, 1]` (imagined obstacle clearance) to detect barrier obstruction!
      3. When obstructed (or while laterally distant from the socket above the barrier), sets a
         pixel-inferred clearance subgoal (lift to safe clearance altitude -> transit to pre-dock
         alignment directly above `g_hat` -> descend vertically into socket) and runs
         Clearance-Potential MPPI over `wm.rollout` optimizing waypoint tracking + latent goal
         distance + imagined BVH clearance & contact safety!
    """

    name = "Hierarchical + Clearance MPPI"

    def __init__(
        self,
        wm: JEPAWorldModel,
        probes: FrozenDock3DProbes,
        horizon: int = 8,
        num_samples: int = 64,
        n_iters: int = 5,
        temperature: float = 0.45,
        obs_margin: float = 0.20,
        seed: int = 0,
    ):
        super().__init__(wm, seed=seed)
        self.probes = probes
        self.horizon = horizon
        self.num_samples = num_samples
        self.n_iters = n_iters
        self.temperature = temperature
        self.obs_margin = obs_margin
        self.g_hat: torch.Tensor | None = None
        self.prev_mu: torch.Tensor | None = None
        self.cleared_barrier: bool = False
        self.step_count: int = 0
        self.phase_trace: list[str] = []

    def reset(self, goal_rgb: np.ndarray) -> None:
        super().reset(goal_rgb)
        assert self.z_goal is not None
        with torch.no_grad():
            self.g_hat = self.probes.pose_head(self.z_goal.squeeze(1)).squeeze(0)  # (3,)
        self.prev_mu = None
        self.cleared_barrier = False
        self.step_count = 0
        self.phase_trace = []

    @torch.no_grad()
    def _imagine_direct_min_obs_clr(self, p_hat: torch.Tensor, g_hat: torch.Tensor, steps: int = 9) -> float:
        """Roll out a 1-sample imagined straight-line trajectory toward g_hat and return min obs_clr_hat."""
        step_vec = torch.tensor(DOCK3D_STEP, dtype=torch.float32)
        cur = p_hat.clone()
        acts_raw = []
        for _ in range(steps):
            delta = g_hat - cur
            a = (delta / step_vec).clamp(-1.0, 1.0)
            acts_raw.append(a)
            cur = cur + a * step_vec
        a_norm = raw_to_norm_action(torch.stack(acts_raw, dim=0)).unsqueeze(0)  # (1, steps, 3)
        z_fut = self._rollout_future(a_norm)  # (1, steps, D)
        obs_clr = self.probes.clr_head(z_fut)[0, :, 1]
        return float(obs_clr.min().item())

    def _select_subgoal(self, p_hat: torch.Tensor, obs_clr_now: float, direct_min_obs: float) -> tuple[torch.Tensor, str]:
        """Purely pixel-inferred 3-phase waypoint selector (uses ONLY p_hat, g_hat, clr_head)."""
        assert self.g_hat is not None
        g = self.g_hat
        d_xy = float(torch.linalg.norm(p_hat[:2] - g[:2]).item())
        z_now = float(p_hat[2].item())
        z_clear = float(min(1.30, max(float(g[2].item()) + 0.86, 1.22)))
        z_predock = float(min(1.00, float(g[2].item()) + 0.50))

        # Detect if the peg has already crossed to the goal side of the obstruction
        # Purely from imagined direct clearance: if direct path is clear AND we are close in XY or past obstacle
        if direct_min_obs >= 0.18 and d_xy < 0.72:
            self.cleared_barrier = True

        # Phase 3: Aligned above socket and obstacle-clear -> exact socket docking!
        if (self.cleared_barrier or direct_min_obs >= 0.16) and d_xy <= 0.28:
            return g.clone(), "DOCK_FINAL"

        # Phase 2b: Past the barrier in XY, approach pre-dock hover directly above socket so we don't clip rim
        if self.cleared_barrier and d_xy > 0.28:
            w = torch.tensor([float(g[0].item()), float(g[1].item()), max(z_predock, min(z_now, 0.92))], dtype=torch.float32)
            return w, "ALIGN_ABOVE_SOCKET"

        # Phase 1: Direct imagined path hits barrier (low obs_clr) -> lift cleanly above obstruction first!
        obstructed = (direct_min_obs < 0.18) or (obs_clr_now < 0.24 and d_xy > 0.55)
        if obstructed and z_now < 1.16:
            # Lift straight up (and pull slightly away if very close to wall) before advancing in X
            hold_x = float(p_hat[0].item()) - (0.10 if obs_clr_now < 0.18 else 0.0)
            hold_x = max(-1.26, min(1.26, hold_x))
            nudge_y = float(p_hat[1].item()) + 0.25 * float((g[1] - p_hat[1]).item())
            w = torch.tensor([hold_x, nudge_y, z_clear], dtype=torch.float32)
            return w, "LIFT_CLEAR"

        # Phase 2a: At safe clearance altitude -> transit cleanly over the barrier toward pre-dock above socket!
        if obstructed or d_xy > 0.28:
            target_z = z_clear if direct_min_obs < 0.18 else z_predock
            w = torch.tensor([float(g[0].item()), float(g[1].item()), target_z], dtype=torch.float32)
            return w, "TRANSIT_OVER"

        return g.clone(), "DOCK_FINAL"

    def _nominal_action_seq(self, p_hat: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute clean straight-line normalized action seed from p_hat -> target for MPPI init."""
        step_vec = torch.tensor(DOCK3D_STEP, dtype=torch.float32)
        cur = p_hat.clone()
        acts_raw = []
        for _ in range(self.horizon):
            a = ((target - cur) / step_vec).clamp(-1.0, 1.0)
            acts_raw.append(a)
            cur = cur + a * step_vec
        return raw_to_norm_action(torch.stack(acts_raw, dim=0))

    @torch.no_grad()
    def act(self, obs_rgb: np.ndarray) -> np.ndarray:
        z_now = self._push_obs(obs_rgb).squeeze(1)  # (1, D)
        assert self.z_goal is not None and self.g_hat is not None
        z_g = self.z_goal.squeeze(1)  # (1, D)

        p_hat = self.probes.pose_head(z_now).squeeze(0)  # (3,)
        obs_clr_now = float(self.probes.clr_head(z_now)[0, 1].item())
        direct_min_obs = self._imagine_direct_min_obs_clr(p_hat, self.g_hat, steps=9)
        w_hat, phase = self._select_subgoal(p_hat, obs_clr_now, direct_min_obs)
        self.phase_trace.append(phase)
        self.step_count += 1

        # Initialize MPPI mean from nominal action sequence toward pixel-inferred waypoint
        nom = self._nominal_action_seq(p_hat, w_hat)
        if self.prev_mu is not None and phase == "DOCK_FINAL":
            mu = 0.55 * nom + 0.45 * torch.cat([self.prev_mu[1:], nom[-1:]], dim=0)
        else:
            mu = nom.clone()

        std_schedule = [0.95, 0.70, 0.48, 0.32, 0.22]
        is_dock = (phase == "DOCK_FINAL")

        for it in range(self.n_iters):
            sig = std_schedule[min(it, len(std_schedule) - 1)]
            n_rand = self.num_samples - 2
            noise = sample_correlated_noise(n_rand, self.horizon, 3, rho=0.60, gen=self.gen)
            cand_rand = (mu.unsqueeze(0) + sig * noise).clamp(-ACT_CLIP_NORM, ACT_CLIP_NORM)
            cand = torch.cat([cand_rand, mu.unsqueeze(0), nom.unsqueeze(0)], dim=0).clamp(-ACT_CLIP_NORM, ACT_CLIP_NORM)

            z_fut = self._rollout_future(cand)  # (N, H, D)
            pose_fut = self.probes.pose_head(z_fut)  # (N, H, 3)
            clr_fut = self.probes.clr_head(z_fut)  # (N, H, 2)
            sock_clr = clr_fut[..., 0]
            obs_clr = clr_fut[..., 1]
            sock_probs = F.softmax(self.probes.contact_head(z_fut), dim=-1)
            obs_probs = F.softmax(self.probes.obs_contact_head(z_fut), dim=-1)
            p_sock_inter = sock_probs[..., 3]
            p_obs_flush = obs_probs[..., 2]

            # Waypoint tracking in frozen-latent pose space
            pose_err_sq = (pose_fut - w_hat.view(1, 1, 3)).pow(2)
            if phase == "LIFT_CLEAR":
                # Strongly prioritize rapid vertical lift + lateral safety
                wp_cost = (
                    18.0 * pose_err_sq[:, :4, 2].mean(dim=1)
                    + 8.0 * pose_err_sq[:, :, 2].mean(dim=1)
                    + 4.5 * pose_err_sq[:, :, :2].sum(dim=-1).mean(dim=1)
                )
            elif phase in ("TRANSIT_OVER", "ALIGN_ABOVE_SOCKET"):
                # Maintain clearance altitude while sweeping cleanly above socket
                wp_cost = (
                    10.0 * pose_err_sq[:, -1].sum(dim=-1)
                    + 6.0 * pose_err_sq[:, :, :2].sum(dim=-1).mean(dim=1)
                    + 12.0 * pose_err_sq[:, :, 2].mean(dim=1)
                )
            else:
                # DOCK_FINAL: combine exact latent goal matching + pose precision + centered socket clearance
                lat_mse = (z_fut - z_g.unsqueeze(1)).pow(2).mean(dim=-1)
                wp_cost = (
                    16.0 * pose_err_sq[:, -1].sum(dim=-1)
                    + 9.0 * pose_err_sq[:, :4].sum(dim=-1).mean(dim=1)
                    + 8.0 * lat_mse[:, -1]
                    + 3.5 * lat_mse[:, :4].mean(dim=1)
                    + 12.0 * F.relu(sock_clr[:, -1] - 0.08)
                    + 18.0 * F.relu(0.055 - sock_clr[:, -1])
                )

            # Imagined BVH obstacle clearance repulsion across the entire horizon
            margin = 0.16 if is_dock else self.obs_margin
            obs_viol = F.relu(margin - obs_clr).pow(2)
            obs_cost = (200.0 if not is_dock else 90.0) * (0.55 * obs_viol.mean(dim=1) + 0.45 * obs_viol.max(dim=1).values)

            # Avoid socket rim clipping during approach & descent
            rim_w = 22.0 if is_dock else 6.0
            col_cost = rim_w * p_sock_inter.mean(dim=1) + 14.0 * p_obs_flush.mean(dim=1)

            smooth_cost = 0.05 * (cand[:, 1:] - cand[:, :-1]).pow(2).mean(dim=(1, 2))
            total_cost = wp_cost + obs_cost + col_cost + smooth_cost

            c_min = total_cost.min()
            c_scale = total_cost.std().clamp_min(0.25)
            weights = F.softmax(-(total_cost - c_min) / (self.temperature * c_scale), dim=0)
            mu = torch.einsum("n,nha->ha", weights, cand).clamp(-ACT_CLIP_NORM, ACT_CLIP_NORM)

        self.prev_mu = mu.clone()
        a_norm = mu[0].clamp(-ACT_CLIP_NORM, ACT_CLIP_NORM)
        self._push_action_norm(a_norm)
        return norm_to_raw_action(a_norm).numpy().astype(np.float64)


# ---------------------------------------------------------------------------
# Reference 5: Oracle State-Space Upper Bound (uses true (x, y, z))
# ---------------------------------------------------------------------------


class OracleStatePlanner:
    """Upper-bound reference using true ground-truth (x, y, z) and known barrier geometry."""

    name = "Oracle State-Space (Upper Bound)"

    def reset(self, goal: np.ndarray) -> None:
        self.goal = goal.copy()

    def act_from_state(self, state: np.ndarray) -> np.ndarray:
        x, y, z = float(state[0]), float(state[1]), float(state[2])
        gx, gy, gz = float(self.goal[0]), float(self.goal[1]), float(self.goal[2])
        d_xy = float(np.hypot(x - gx, y - gy))
        # Obstacle C-space is x in [-0.54, +0.38], y in [-1.075, +1.175], z < 1.02
        in_or_left_of_barrier = (x < 0.44)
        if in_or_left_of_barrier and z < 1.12:
            target = np.array([min(x, -0.58), y + 0.2 * (gy - y), 1.24], dtype=np.float64)
        elif d_xy > 0.16:
            tz = 1.20 if x < 0.44 else 0.84
            target = np.array([gx, gy, tz], dtype=np.float64)
        else:
            target = self.goal
        return np.clip((target - state) / DOCK3D_STEP, -1.0, 1.0)


# ---------------------------------------------------------------------------
# Outside-Judge Closed-Loop Evaluation Harness (Live Rust Forma BVH)
# ---------------------------------------------------------------------------


def evaluate_planner_on_tasks(
    srv: FormaServer,
    planner: BasePixelPlanner | OracleStatePlanner,
    tasks: list[dict[str, Any]],
    horizon_steps: int = 24,
    is_oracle: bool = False,
    record_filmstrip_ids: tuple[int, ...] = (0, 1, 2),
) -> dict[str, Any]:
    """Run closed-loop episodes strictly judged by live Rust Forma BVH `clearance` & `classify_contact`."""
    episodes_out: list[dict[str, Any]] = []
    plan_ms_all: list[float] = []
    forma_ms_all: list[float] = []

    for task in tasks:
        tid = int(task["task_id"])
        start = np.asarray(task["start"], dtype=np.float64)
        goal = np.asarray(task["goal"], dtype=np.float64)

        goal_rgb, _ = srv.render("dock3d", goal, size=128)
        if is_oracle:
            assert isinstance(planner, OracleStatePlanner)
            planner.reset(goal)
        else:
            assert isinstance(planner, BasePixelPlanner)
            planner.reset(goal_rgb)

        state = start.copy()
        obs_rgb, metrics = srv.render("dock3d", state, size=128)

        traj_states = [state.copy()]
        traj_metrics = [metrics.copy()]
        traj_dists = [float(metrics[3])]
        traj_clr_sock = [float(metrics[4])]
        traj_clr_obs = [float(metrics[6])]
        traj_obs_kind = [int(round(metrics[7]))]
        traj_sock_kind = [int(round(metrics[5]))]
        barrier_collision_steps = 0
        barrier_graze_steps = 0
        socket_rim_inter_steps = 0
        filmstrip_frames: dict[int, np.ndarray] = {}
        if tid in record_filmstrip_ids:
            filmstrip_frames[0] = obs_rgb.copy()

        for step in range(1, horizon_steps + 1):
            tp0 = time.perf_counter()
            if is_oracle:
                assert isinstance(planner, OracleStatePlanner)
                a_raw = planner.act_from_state(state)
            else:
                assert isinstance(planner, BasePixelPlanner)
                # STRICT ZERO STATE LEAKAGE: only obs_rgb is passed!
                a_raw = planner.act(obs_rgb)
            plan_ms_all.append((time.perf_counter() - tp0) * 1000.0)
            a_raw = np.clip(np.asarray(a_raw, dtype=np.float64), -1.0, 1.0)

            # Outside-judge check: unconstrained candidate pose before rigid-body blocking
            cand = np.array([
                np.clip(state[0] + a_raw[0] * DOCK3D_STEP[0], -DOCK3D_LIM_XY, DOCK3D_LIM_XY),
                np.clip(state[1] + a_raw[1] * DOCK3D_STEP[1], -DOCK3D_LIM_XY, DOCK3D_LIM_XY),
                np.clip(state[2] + a_raw[2] * DOCK3D_STEP[2], DOCK3D_Z_MIN, DOCK3D_Z_MAX),
            ], dtype=np.float64)

            tf0 = time.perf_counter()
            next_state, next_metrics, next_rgb = srv.step("dock3d", state, a_raw, size=128)
            forma_ms_all.append((time.perf_counter() - tf0) * 1000.0)

            # Rust `Dock3dAssets::step` blocks XY iff `classify_contact(peg(cand), obstacle, 0.02) == Intersecting`
            xy_blocked = float(np.hypot(next_state[0] - cand[0], next_state[1] - cand[1])) > 1e-4
            k_obs = int(round(next_metrics[7]))
            k_sock = int(round(next_metrics[5]))
            c_obs = float(next_metrics[6])

            if xy_blocked or k_obs == 3:
                barrier_collision_steps += 1
            if c_obs < 0.05 or k_obs >= 2:
                barrier_graze_steps += 1
            if k_sock == 3:
                socket_rim_inter_steps += 1

            state = next_state
            obs_rgb = next_rgb
            metrics = next_metrics

            traj_states.append(state.copy())
            traj_metrics.append(metrics.copy())
            traj_dists.append(float(metrics[3]))
            traj_clr_sock.append(float(metrics[4]))
            traj_clr_obs.append(c_obs)
            traj_obs_kind.append(k_obs)
            traj_sock_kind.append(k_sock)
            if tid in record_filmstrip_ids and step in (4, 8, 12, 16, 20, horizon_steps):
                filmstrip_frames[step] = obs_rgb.copy()

        final_dist = traj_dists[-1]
        final_clr_sock = traj_clr_sock[-1]
        final_k_obs = traj_obs_kind[-1]
        final_k_sock = traj_sock_kind[-1]

        # Standard Exp 2 docking threshold (d < 0.38, no obstacle intersection)
        dock_success = (final_dist < 0.38) and (final_k_obs != 3)
        # Strict seated-in-socket docking (d < 0.25, clr_sock < 0.12, zero obstacle or socket-rim intersection)
        strict_seated_dock = (final_dist < 0.25) and (final_clr_sock < 0.12) and (final_k_obs != 3) and (final_k_sock != 3)
        # Zero-barrier-collision docking (docked AND never hit the barrier once!)
        collision_free_dock = dock_success and (barrier_collision_steps == 0)

        ep_rec: dict[str, Any] = {
            "task_id": tid,
            "init_dist": round(traj_dists[0], 4),
            "final_dist": round(final_dist, 4),
            "min_dist": round(min(traj_dists), 4),
            "init_clr_sock": round(traj_clr_sock[0], 4),
            "final_clr_sock": round(final_clr_sock, 4),
            "min_clr_obs": round(min(traj_clr_obs), 4),
            "final_k_obs": final_k_obs,
            "final_k_sock": final_k_sock,
            "dock_success": bool(dock_success),
            "strict_seated_dock": bool(strict_seated_dock),
            "collision_free_dock": bool(collision_free_dock),
            "barrier_collision_steps": int(barrier_collision_steps),
            "barrier_collision_rate": round(barrier_collision_steps / horizon_steps, 4),
            "barrier_graze_steps": int(barrier_graze_steps),
            "socket_rim_inter_steps": int(socket_rim_inter_steps),
            "states": [[round(float(v), 4) for v in s] for s in traj_states],
            "dists": [round(float(v), 4) for v in traj_dists],
            "clr_sock": [round(float(v), 4) for v in traj_clr_sock],
            "clr_obs": [round(float(v), 4) for v in traj_clr_obs],
        }
        if hasattr(planner, "phase_trace"):
            ep_rec["phase_trace"] = list(getattr(planner, "phase_trace"))
        if filmstrip_frames:
            ep_rec["_filmstrip"] = filmstrip_frames
        episodes_out.append(ep_rec)

    init_dists = np.array([e["init_dist"] for e in episodes_out])
    final_dists = np.array([e["final_dist"] for e in episodes_out])
    final_clrs = np.array([e["final_clr_sock"] for e in episodes_out])
    col_rates = np.array([e["barrier_collision_rate"] for e in episodes_out])
    graze_rates = np.array([e["barrier_graze_steps"] / horizon_steps for e in episodes_out])
    rim_rates = np.array([e["socket_rim_inter_steps"] / horizon_steps for e in episodes_out])
    dist_curves = np.array([e["dists"] for e in episodes_out])

    summary = {
        "planner": planner.name,
        "num_episodes": len(episodes_out),
        "horizon_steps": horizon_steps,
        "dock_success_pct": round(100.0 * float(np.mean([e["dock_success"] for e in episodes_out])), 1),
        "strict_seated_dock_pct": round(100.0 * float(np.mean([e["strict_seated_dock"] for e in episodes_out])), 1),
        "collision_free_dock_pct": round(100.0 * float(np.mean([e["collision_free_dock"] for e in episodes_out])), 1),
        "barrier_collision_step_pct": round(100.0 * float(np.mean(col_rates)), 2),
        "barrier_graze_step_pct": round(100.0 * float(np.mean(graze_rates)), 2),
        "socket_rim_inter_step_pct": round(100.0 * float(np.mean(rim_rates)), 2),
        "init_dist_mean": round(float(init_dists.mean()), 4),
        "final_dist_mean": round(float(final_dists.mean()), 4),
        "final_dist_std": round(float(final_dists.std()), 4),
        "dist_reduction_pct": round(100.0 * (1.0 - float(final_dists.mean()) / max(float(init_dists.mean()), 1e-6)), 1),
        "final_clr_sock_mean": round(float(final_clrs.mean()), 4),
        "final_clr_sock_std": round(float(final_clrs.std()), 4),
        "plan_ms_median": round(float(np.median(plan_ms_all)), 2),
        "plan_ms_mean": round(float(np.mean(plan_ms_all)), 2),
        "forma_step_ms_median": round(float(np.median(forma_ms_all)), 3),
        "mean_dist_curve": [round(float(v), 4) for v in dist_curves.mean(axis=0)],
        "std_dist_curve": [round(float(v), 4) for v in dist_curves.std(axis=0)],
        "episodes": episodes_out,
    }
    return summary
