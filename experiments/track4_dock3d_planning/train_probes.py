"""Track 4 (Step 1): Train Frozen Latent Geometry, Clearance & Contact Heads on `dock3d_levjepa16.pt`.

Generates fresh `dock3d` trajectories (120 train + 30 held-out test episodes x 20 steps @ 128x128)
via `/tmp/forma-jepa-snapshot`, freezes all world-model weights, fits lightweight heads on latent
`z` (D=192):
  1. `pose_head(z) -> (x, y, z)` (3D peg pose)
  2. `clr_head(z) -> (socket_clearance, obstacle_clearance)` (exact BVH clearances)
  3. `contact_head(z) -> 4-way socket contact logits` (Disjoint / NearGap / FlushContact / Intersecting)
  4. `obs_contact_head(z) -> 3-way obstacle proximity logits` (Disjoint / NearGap / FlushContact)

Also verifies open-loop multi-step imagined rollout accuracy of `pose_head(z_hat_h)`,
`clr_head(z_hat_h)`, and `contact_head(z_hat_h)` across imagined horizons h = 1..12 using
`wm.rollout(...)`.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

TRACK_DIR = Path(__file__).resolve().parent
EXP_ROOT = TRACK_DIR.parent
SCALE_DIR = EXP_ROOT / "colab_scale_exp4"
for p in (str(EXP_ROOT), str(SCALE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from cleanjepa import JEPAWorldModel
from cleanjepa.utils import eval_mode
from scale_trainer import load_checkpoint
from streams import (
    DEFAULT_ACTION_STATS,
    compute_dock3d_dfm_and_contact,
    generate_eval_dataset,
    normalize_clip_tensor,
)

FORMA_BIN = Path("/tmp/forma-jepa-snapshot")
CKPT_PATH = SCALE_DIR / "colab_t4_1m_run" / "checkpoints" / "dock3d_levjepa16.pt"
OUT_CKPT = TRACK_DIR / "frozen_probes.pt"
OUT_METRICS = TRACK_DIR / "probe_and_rollout_metrics.json"


class ResidualMLPHead(nn.Module):
    """Lightweight 2-layer MLP head with input standardization and optional residual skip."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dim: int = 128,
        dropout: float = 0.05,
        nonneg: bool = False,
    ):
        super().__init__()
        self.register_buffer("in_mean", torch.zeros(in_dim))
        self.register_buffer("in_std", torch.ones(in_dim))
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )
        self.skip = nn.Linear(in_dim, out_dim)
        self.nonneg = nonneg

    def set_input_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.in_mean.copy_(mean)
        self.in_std.copy_(std.clamp_min(1e-6))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = (z - self.in_mean) / self.in_std
        out = self.net(x) + self.skip(x)
        if self.nonneg:
            out = F.softplus(out, beta=6.0)
        return out


class FrozenDock3DProbes(nn.Module):
    """Bundle of frozen-latent heads for purely pixel-based dock3d planning."""

    def __init__(self, embed_dim: int = 192, hidden_dim: int = 128):
        super().__init__()
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.pose_head = ResidualMLPHead(embed_dim, 3, hidden_dim=hidden_dim, dropout=0.05, nonneg=False)
        self.clr_head = ResidualMLPHead(embed_dim, 2, hidden_dim=hidden_dim, dropout=0.05, nonneg=True)
        self.contact_head = ResidualMLPHead(embed_dim, 4, hidden_dim=hidden_dim, dropout=0.08, nonneg=False)
        self.obs_contact_head = ResidualMLPHead(embed_dim, 3, hidden_dim=hidden_dim, dropout=0.08, nonneg=False)

    def set_input_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.pose_head.set_input_stats(mean, std)
        self.clr_head.set_input_stats(mean, std)
        self.contact_head.set_input_stats(mean, std)
        self.obs_contact_head.set_input_stats(mean, std)


@torch.no_grad()
def encode_pixels_batch(
    wm: JEPAWorldModel,
    pixels_u8: np.ndarray,
    batch_size: int = 64,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """Encode (N, H, W, 3) uint8 images -> (N, D) float32 latents."""
    zs: list[torch.Tensor] = []
    with eval_mode(wm):
        for i in range(0, len(pixels_u8), batch_size):
            b = torch.from_numpy(np.ascontiguousarray(pixels_u8[i : i + batch_size]))
            x = normalize_clip_tensor(b.permute(0, 3, 1, 2).float().div_(255.0)).to(device)
            z = wm.encode_pixels(x.unsqueeze(1)).squeeze(1)
            zs.append(z.float().cpu())
    return torch.cat(zs, dim=0)


def r2_score_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true, axis=0, keepdims=True)) ** 2))
    return 1.0 - ss_res / max(ss_tot, 1e-12)


def ridge_baseline(X_tr: np.ndarray, Y_tr: np.ndarray, X_va: np.ndarray, Y_va: np.ndarray, lam: float = 1.0) -> dict[str, float]:
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True) + 1e-6
    Xt = (X_tr - mu) / sd
    Xv = (X_va - mu) / sd
    Xt_aug = np.concatenate([Xt, np.ones((len(Xt), 1), dtype=np.float64)], axis=1)
    Xv_aug = np.concatenate([Xv, np.ones((len(Xv), 1), dtype=np.float64)], axis=1)
    reg = lam * np.eye(Xt_aug.shape[1], dtype=np.float64)
    reg[-1, -1] = 0.0
    W = np.linalg.solve(Xt_aug.T @ Xt_aug + reg, Xt_aug.T @ Y_tr.astype(np.float64))
    pred = Xv_aug @ W
    return {
        "r2": round(r2_score_np(Y_va, pred), 4),
        "mae": round(float(np.mean(np.abs(Y_va - pred))), 4),
    }


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> float:
    f1s = []
    for c in range(num_classes):
        tp = float(((y_pred == c) & (y_true == c)).sum())
        fp = float(((y_pred == c) & (y_true != c)).sum())
        fn = float(((y_pred != c) & (y_true == c)).sum())
        if tp + fp + fn > 0:
            f1s.append(2.0 * tp / max(2.0 * tp + fp + fn, 1e-9))
    return float(np.mean(f1s)) if f1s else 0.0


def train_regression_head(
    head: nn.Module,
    Z_tr: torch.Tensor,
    Y_tr: torch.Tensor,
    Z_va: torch.Tensor,
    Y_va: torch.Tensor,
    epochs: int = 180,
    batch_size: int = 128,
    lr: float = 3e-3,
    weight_decay: float = 2e-2,
    seed: int = 0,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    n = Z_tr.size(0)
    best_loss = float("inf")
    best_state = None

    for _ in range(epochs):
        head.train()
        perm = torch.randperm(n)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            pred = head(Z_tr[idx])
            loss = F.smooth_l1_loss(pred, Y_tr[idx], beta=0.05) + 0.5 * F.mse_loss(pred, Y_tr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
        head.eval()
        with torch.no_grad():
            va_pred = head(Z_va)
            va_loss = float(F.mse_loss(va_pred, Y_va).item())
            if va_loss < best_loss:
                best_loss = va_loss
                best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}

    assert best_state is not None
    head.load_state_dict(best_state)
    head.eval()
    with torch.no_grad():
        va_pred = head(Z_va).numpy()
    y_np = Y_va.numpy()
    return {
        "r2": round(r2_score_np(y_np, va_pred), 4),
        "mae": round(float(np.mean(np.abs(y_np - va_pred))), 4),
        "rmse": round(float(np.sqrt(np.mean((y_np - va_pred) ** 2))), 4),
        "per_dim_r2": [round(r2_score_np(y_np[:, d], va_pred[:, d]), 4) for d in range(y_np.shape[1])],
        "per_dim_mae": [round(float(np.mean(np.abs(y_np[:, d] - va_pred[:, d]))), 4) for d in range(y_np.shape[1])],
    }


def train_classification_head(
    head: nn.Module,
    Z_tr: torch.Tensor,
    y_tr: torch.Tensor,
    Z_va: torch.Tensor,
    y_va: torch.Tensor,
    num_classes: int,
    epochs: int = 180,
    batch_size: int = 128,
    lr: float = 3e-3,
    weight_decay: float = 2e-2,
    seed: int = 0,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    counts = torch.bincount(y_tr, minlength=num_classes).float()
    weights = torch.where(counts > 0, (counts.sum() / (num_classes * counts.clamp_min(1.0))).clamp(0.5, 4.0), torch.ones_like(counts))

    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    n = Z_tr.size(0)
    best_acc = -1.0
    best_state = None

    for _ in range(epochs):
        head.train()
        perm = torch.randperm(n)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            logits = head(Z_tr[idx])
            loss = F.cross_entropy(logits, y_tr[idx], weight=weights)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
        head.eval()
        with torch.no_grad():
            va_logits = head(Z_va)
            va_pred = va_logits.argmax(dim=-1)
            va_acc = float((va_pred == y_va).float().mean().item())
            if va_acc >= best_acc:
                best_acc = va_acc
                best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}

    assert best_state is not None
    head.load_state_dict(best_state)
    head.eval()
    with torch.no_grad():
        va_pred_np = head(Z_va).argmax(dim=-1).numpy()
    y_va_np = y_va.numpy()
    return {
        "acc": round(float((va_pred_np == y_va_np).mean()), 4),
        "macro_f1": round(macro_f1(y_va_np, va_pred_np, num_classes), 4),
        "class_counts_val": [int((y_va_np == c).sum()) for c in range(num_classes)],
    }


@torch.no_grad()
def evaluate_open_loop_rollouts(
    wm: JEPAWorldModel,
    probes: FrozenDock3DProbes,
    val_data: dict[str, Any],
    Z_val: torch.Tensor,
    episodes: int,
    steps: int,
    max_horizon: int = 12,
) -> dict[str, Any]:
    """Evaluate open-loop imagined rollout accuracy across H = 1..max_horizon steps."""
    D = Z_val.size(-1)
    Z_ep = Z_val.reshape(episodes, steps, D)
    m_a, s_a = DEFAULT_ACTION_STATS["dock3d"]
    act_raw = val_data["actions"].reshape(episodes, steps, 3)
    act_norm = torch.from_numpy((act_raw - np.asarray(m_a, dtype=np.float32)) / np.asarray(s_a, dtype=np.float32))

    inv = compute_dock3d_dfm_and_contact(val_data["gt_states"])
    pose_ep = inv["pose_xyz"].reshape(episodes, steps, 3)
    clr_ep = np.stack([inv["clr_socket"], inv["clr_obstacle"]], axis=-1).reshape(episodes, steps, 2)
    cnt_ep = inv["contact_socket"].reshape(episodes, steps)

    # Use context length H_ctx = wm.history_size (3), roll out max_horizon = 12 steps (total 15 <= 20)
    H_ctx = int(wm.history_size)
    starts = [0, 3, 5]  # 3 windows per episode (90 total open-loop 12-step rollouts!)
    z_init_list = []
    act_seq_list = []
    z_gt_list = []
    pose_gt_list = []
    clr_gt_list = []
    cnt_gt_list = []

    for s0 in starts:
        if s0 + H_ctx + max_horizon > steps:
            continue
        z_init_list.append(Z_ep[:, s0 : s0 + H_ctx])  # (E, H_ctx, D)
        # Actions a[s0 .. s0 + H_ctx - 1 + max_horizon - 1] -> length H_ctx - 1 + max_horizon
        act_seq_list.append(act_norm[:, s0 : s0 + H_ctx - 1 + max_horizon])
        z_gt_list.append(Z_ep[:, s0 + H_ctx : s0 + H_ctx + max_horizon])
        pose_gt_list.append(pose_ep[:, s0 + H_ctx : s0 + H_ctx + max_horizon])
        clr_gt_list.append(clr_ep[:, s0 + H_ctx : s0 + H_ctx + max_horizon])
        cnt_gt_list.append(cnt_ep[:, s0 + H_ctx : s0 + H_ctx + max_horizon])

    z_init = torch.cat(z_init_list, dim=0)
    act_seq = torch.cat(act_seq_list, dim=0)
    z_gt = torch.cat(z_gt_list, dim=0)
    pose_gt = np.concatenate(pose_gt_list, axis=0)
    clr_gt = np.concatenate(clr_gt_list, axis=0)
    cnt_gt = np.concatenate(cnt_gt_list, axis=0)

    with eval_mode(wm), eval_mode(probes):
        z_roll_full = wm.rollout(z_init, act_seq)  # (N, H_ctx + max_horizon, D)
        z_hat = z_roll_full[:, H_ctx : H_ctx + max_horizon]  # (N, max_horizon, D)

        pose_hat = probes.pose_head(z_hat).numpy()
        clr_hat = probes.clr_head(z_hat).numpy()
        cnt_hat = probes.contact_head(z_hat).argmax(dim=-1).numpy()

    per_h: list[dict[str, Any]] = []
    for h in range(max_horizon):
        p_t, p_p = pose_gt[:, h], pose_hat[:, h]
        c_t, c_p = clr_gt[:, h], clr_hat[:, h]
        k_t, k_p = cnt_gt[:, h], cnt_hat[:, h]
        z_t, z_p = z_gt[:, h], z_hat[:, h]

        pose_err_3d = np.linalg.norm(p_t - p_p, axis=-1)
        latent_mse = float(F.mse_loss(z_p, z_t).item())
        latent_cos = float(F.cosine_similarity(z_p, z_t, dim=-1).mean().item())

        per_h.append({
            "horizon": h + 1,
            "latent_mse": round(latent_mse, 4),
            "latent_cos": round(latent_cos, 4),
            "pose_r2": round(r2_score_np(p_t, p_p), 4),
            "pose_mae": round(float(np.mean(np.abs(p_t - p_p))), 4),
            "pose_3d_err_mean": round(float(np.mean(pose_err_3d)), 4),
            "sock_clr_r2": round(r2_score_np(c_t[:, 0], c_p[:, 0]), 4),
            "sock_clr_mae": round(float(np.mean(np.abs(c_t[:, 0] - c_p[:, 0]))), 4),
            "obs_clr_r2": round(r2_score_np(c_t[:, 1], c_p[:, 1]), 4),
            "obs_clr_mae": round(float(np.mean(np.abs(c_t[:, 1] - c_p[:, 1]))), 4),
            "contact_4way_acc": round(float((k_t == k_p).mean()), 4),
        })

    # Also save scatter pairs at h=1, h=6, h=12 for calibration plotting
    scatter = {}
    for h_idx in (0, 5, 11):
        scatter[f"h{h_idx + 1}"] = {
            "obs_clr_true": [round(float(v), 4) for v in clr_gt[:, h_idx, 1]],
            "obs_clr_pred": [round(float(v), 4) for v in clr_hat[:, h_idx, 1]],
            "sock_clr_true": [round(float(v), 4) for v in clr_gt[:, h_idx, 0]],
            "sock_clr_pred": [round(float(v), 4) for v in clr_hat[:, h_idx, 0]],
        }

    return {
        "num_rollout_clips": int(z_init.size(0)),
        "context_frames": H_ctx,
        "max_horizon": max_horizon,
        "per_horizon": per_h,
        "calibration_scatter": scatter,
    }


def main() -> None:
    t0 = time.perf_counter()
    print(f"[Track 4 / Step 1] Loading frozen dock3d world model from {CKPT_PATH}", flush=True)
    wm, ckpt = load_checkpoint(CKPT_PATH, device="cpu")
    for p in wm.parameters():
        p.requires_grad_(False)
    wm.eval()

    print("[Track 4 / Step 1] Generating fresh dock3d probe datasets (120 train + 30 val episodes x 20 steps @ 128x128)...", flush=True)
    tr_data = generate_eval_dataset(env="dock3d", episodes=120, steps=20, img_size=128, seed=41001, bin_path=FORMA_BIN)
    va_data = generate_eval_dataset(env="dock3d", episodes=30, steps=20, img_size=128, seed=42001, bin_path=FORMA_BIN)
    print(
        f"  Generated train={len(tr_data['pixels'])} frames ({tr_data['meta']['fps']:.0f} fps), "
        f"val={len(va_data['pixels'])} frames ({va_data['meta']['fps']:.0f} fps)",
        flush=True,
    )

    t_enc0 = time.perf_counter()
    Z_tr = encode_pixels_batch(wm, tr_data["pixels"], batch_size=64)
    Z_va = encode_pixels_batch(wm, va_data["pixels"], batch_size=64)
    print(f"  Encoded {len(Z_tr) + len(Z_va)} frames in {time.perf_counter() - t_enc0:.2f}s (D={Z_tr.size(-1)})", flush=True)

    tr_inv = compute_dock3d_dfm_and_contact(tr_data["gt_states"])
    va_inv = compute_dock3d_dfm_and_contact(va_data["gt_states"])

    Y_pose_tr = torch.from_numpy(tr_inv["pose_xyz"])
    Y_pose_va = torch.from_numpy(va_inv["pose_xyz"])
    Y_clr_tr = torch.from_numpy(np.stack([tr_inv["clr_socket"], tr_inv["clr_obstacle"]], axis=-1))
    Y_clr_va = torch.from_numpy(np.stack([va_inv["clr_socket"], va_inv["clr_obstacle"]], axis=-1))
    y_cnt_tr = torch.from_numpy(tr_inv["contact_socket"])
    y_cnt_va = torch.from_numpy(va_inv["contact_socket"])
    y_obs_tr = torch.from_numpy(np.clip(tr_inv["contact_obstacle"], 0, 2))
    y_obs_va = torch.from_numpy(np.clip(va_inv["contact_obstacle"], 0, 2))

    # Linear Ridge baselines for comparison
    ridge_pose = ridge_baseline(Z_tr.numpy(), tr_inv["pose_xyz"], Z_va.numpy(), va_inv["pose_xyz"], lam=2.0)
    ridge_sock = ridge_baseline(Z_tr.numpy(), tr_inv["clr_socket"][:, None], Z_va.numpy(), va_inv["clr_socket"][:, None], lam=2.0)
    ridge_obs = ridge_baseline(Z_tr.numpy(), tr_inv["clr_obstacle"][:, None], Z_va.numpy(), va_inv["clr_obstacle"][:, None], lam=2.0)

    probes = FrozenDock3DProbes(embed_dim=int(Z_tr.size(-1)), hidden_dim=128)
    probes.set_input_stats(Z_tr.mean(dim=0), Z_tr.std(dim=0))

    print("[Track 4 / Step 1] Training lightweight frozen-latent heads (pose, clearance, contact)...", flush=True)
    m_pose = train_regression_head(probes.pose_head, Z_tr, Y_pose_tr, Z_va, Y_pose_va, epochs=220, seed=1)
    m_clr = train_regression_head(probes.clr_head, Z_tr, Y_clr_tr, Z_va, Y_clr_va, epochs=220, seed=2)
    m_cnt = train_classification_head(probes.contact_head, Z_tr, y_cnt_tr, Z_va, y_cnt_va, num_classes=4, epochs=220, seed=3)
    m_obs_cnt = train_classification_head(probes.obs_contact_head, Z_tr, y_obs_tr, Z_va, y_obs_va, num_classes=3, epochs=220, seed=4)

    # Also evaluate single-frame 3D Euclidean pose error
    probes.eval()
    with torch.no_grad():
        va_pose_pred = probes.pose_head(Z_va).numpy()
        pose_3d_err = np.linalg.norm(va_pose_pred - va_inv["pose_xyz"], axis=-1)
    m_pose["pose_3d_err_mean"] = round(float(np.mean(pose_3d_err)), 4)
    m_pose["pose_3d_err_p90"] = round(float(np.percentile(pose_3d_err, 90)), 4)

    print(
        f"  [Single-Frame Val] Pose R²={m_pose['r2']:.4f} (Ridge={ridge_pose['r2']:.4f}, 3D err={m_pose['pose_3d_err_mean']:.4f}) | "
        f"Sock Clr R²={m_clr['per_dim_r2'][0]:.4f} (Ridge={ridge_sock['r2']:.4f}, MAE={m_clr['per_dim_mae'][0]:.4f}) | "
        f"Obs Clr R²={m_clr['per_dim_r2'][1]:.4f} (Ridge={ridge_obs['r2']:.4f}, MAE={m_clr['per_dim_mae'][1]:.4f}) | "
        f"4-Way Contact Acc={m_cnt['acc']*100:.1f}% (F1={m_cnt['macro_f1']:.3f}) | "
        f"Obs Contact Acc={m_obs_cnt['acc']*100:.1f}%",
        flush=True,
    )

    print("[Track 4 / Step 1] Evaluating open-loop multi-step imagined rollouts across H = 1..12...", flush=True)
    rollout_eval = evaluate_open_loop_rollouts(wm, probes, va_data, Z_va, episodes=30, steps=20, max_horizon=12)
    for row in rollout_eval["per_horizon"]:
        if row["horizon"] in (1, 2, 4, 6, 8, 10, 12):
            print(
                f"  H={row['horizon']:2d} | pose_R²={row['pose_r2']:.3f} (3D_err={row['pose_3d_err_mean']:.3f}) | "
                f"sock_R²={row['sock_clr_r2']:.3f} | obs_R²={row['obs_clr_r2']:.3f} (MAE={row['obs_clr_mae']:.3f}) | "
                f"cnt_acc={row['contact_4way_acc']*100:.1f}% | lat_cos={row['latent_cos']:.3f}",
                flush=True,
            )

    torch.save(
        {
            "embed_dim": probes.embed_dim,
            "hidden_dim": probes.hidden_dim,
            "state_dict": probes.state_dict(),
            "world_model_ckpt": str(CKPT_PATH),
        },
        OUT_CKPT,
    )

    payload = {
        "world_model_ckpt": str(CKPT_PATH),
        "world_model_meta": ckpt.get("meta", {}),
        "dataset": {
            "train_episodes": 120,
            "val_episodes": 30,
            "steps_per_episode": 20,
            "img_size": 128,
            "train_frames": int(len(Z_tr)),
            "val_frames": int(len(Z_va)),
        },
        "single_frame_val": {
            "pose_head_mlp": m_pose,
            "pose_ridge": ridge_pose,
            "clr_head_mlp": m_clr,
            "sock_clr_ridge": ridge_sock,
            "obs_clr_ridge": ridge_obs,
            "contact_4way_mlp": m_cnt,
            "obs_contact_3way_mlp": m_obs_cnt,
        },
        "open_loop_rollout": rollout_eval,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    OUT_METRICS.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[Track 4 / Step 1] Saved probes -> {OUT_CKPT} and metrics -> {OUT_METRICS} ({payload['elapsed_sec']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
