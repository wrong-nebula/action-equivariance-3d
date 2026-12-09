"""Matrix B: Pure-SSL 6-DoF Domain-Randomization Showdown on `dock6d` (Zero DINOv2, Zero State Aux).

Tests whether `-SG` multi-step rollouts with `SlowSVReg` + `GatedResidualPatchPredictor (c_0 = 0.1)`
break the pure-SSL 6-DoF DR-OOD `SO(3)` orientation wall (`81-102 deg` across all scratch baselines
in `baselines_contemporary/RESULTS.md`) on identical `3.60M` `ViTEncoderV2` (`128x128, p=8, 2D RoPE`)
dual-view (`global + wrist`) encoders WITHOUT any `DINOv2` teacher or privileged state supervision.

Evaluates every arm on:
  1. Held-out `Clean` and strictly unseen `DR-OOD` 6-DoF physical probes (`pos R^2`, `SO(3) deg`,
     `BVH sock_clr R^2`, `4-way contact Acc & Macro-F1`).
  2. 12-step open-loop 6-DoF physical rollout `R^2(k)` (`pos`, `rot6D`, `sock_clr`).
  3. Canonical `30 Clean + 30 Unseen DR-OOD` closed-loop cross-barrier 6-DoF assembly tasks via
     `DenseCrossAttnIntact` (`K=4` action chunking) trained on identical shared expert demos.
"""

from __future__ import annotations

import copy
import json
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
EXP_ROOT = THIS_DIR.parent
V2_DIR = EXP_ROOT / "v2_upgrades"
SCALE_DIR = EXP_ROOT / "colab_scale_exp4"
for p in (str(EXP_ROOT / "CleanJepa"), str(EXP_ROOT), str(V2_DIR), str(SCALE_DIR), str(THIS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from cleanjepa import SIGReg
from cleanjepa.utils import eval_mode
from cleanjepa_primitives import SlowSVReg, SVReg, fit_ridge_probe, probed_rollout_r2
from scale_trainer import make_warmup_cosine_lambda, split_muon_adamw_params
from train_dock6d_v2_colab import (
    ACT_MEAN,
    ACT_STD,
    Dock6dV2Server,
    batch_rgb_hue_aug,
    collect_dagger_round,
    collect_demos_and_encode,
    eval_frozen_probes,
    eval_policy_on_tasks,
    gen_dock6d_chunk,
    train_dense_cross_attn_actor,
)
from train_utils import Muon
from vit_v2 import (
    PatchActionPredictorV2,
    TransformerBlockV2,
    ViTEncoderV2,
    ViTV2Config,
    build_rope_2d_tables,
    normalize_frames_u8,
)

PURE_SSL_ARMS: tuple[str, ...] = (
    "pure_sigreg",
    "pure_ema",
    "pure_svreg",
    "pure_slow_svreg",
)

PURE_SSL_LABELS: dict[str, str] = {
    "pure_sigreg": "Pure LeVJEPA 1.6 (SIGReg -SG, 0 Teacher)",
    "pure_ema": "Pure Slow EMA v2 (+SG, 0 Teacher)",
    "pure_svreg": "Pure SVReg (-SG, 0 Teacher)",
    "pure_slow_svreg": "Pure Slow SVReg + Gated Res (-SG, 0 Teacher)",
}


class GatedResidualPatchPredictorV2(nn.Module):
    """2D-RoPE dense token predictor with LayerScale-style temporal gate `c_0 = 0.1` (Slow SVReg)."""

    def __init__(
        self,
        embed_dim: int = 192,
        action_dim: int = 6,
        grid_size: int = 16,
        num_heads: int = 3,
        depth: int = 2,
        gate_init: float = 0.1,
        rope_theta: float = 10000.0,
    ) -> None:
        super().__init__()
        self.act_embed = nn.Sequential(
            nn.Linear(action_dim, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, 2 * embed_dim),
        )
        self.blocks = nn.ModuleList(
            [TransformerBlockV2(embed_dim, num_heads, mlp_ratio=2.0) for _ in range(depth)]
        )
        self.out_norm = nn.LayerNorm(embed_dim, eps=1e-5)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.gate = nn.Parameter(torch.full((1, 1, embed_dim), float(gate_init)))
        cos, sin = build_rope_2d_tables(grid_size, embed_dim // num_heads, rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, z_tokens: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """`(B, 257, D), (B, 6)` -> `(B, 257, D)` via `z_t + c * delta(z_t, a_t)`."""
        gamma_beta = self.act_embed(action).unsqueeze(1)
        gamma, beta = gamma_beta.chunk(2, dim=-1)
        h = z_tokens * (1.0 + 0.25 * torch.tanh(gamma)) + beta
        for blk in self.blocks:
            h = blk(h, self.rope_cos, self.rope_sin, n_prefix=1)
        return z_tokens + self.gate * self.out_proj(self.out_norm(h))


def _pool_cls_and_2x2_tokens(tokens: torch.Tensor) -> torch.Tensor:
    """`(B, 257, D)` -> `(B, 5, D)` (`[CLS, Q_00, Q_01, Q_10, Q_11]`)."""
    B, _, D = tokens.shape
    quads = tokens[:, 1:].reshape(B, 2, 8, 2, 8, D).mean(dim=(2, 4)).reshape(B, 4, D)
    return torch.cat([tokens[:, :1], quads], dim=1)


class AsyncDock6dLongClipStream:
    """Streams fresh `T=5`-step (`K=4` unrolled rollout) dual-view RGB/RGBD `dock6d` clips."""

    def __init__(
        self,
        forma_bin: str,
        in_chans: int = 4,
        clip_steps: int = 5,
        steps_per_ep: int = 15,
        chunk_episodes: int = 64,
        seed_base: int = 860_000,
    ) -> None:
        self.forma_bin = forma_bin
        self.in_chans = in_chans
        self.clip_steps = clip_steps
        self.steps_per_ep = steps_per_ep
        self.chunk_episodes = chunk_episodes
        self.seed_base = seed_base
        self.q: queue.Queue[tuple[np.ndarray, np.ndarray, np.ndarray, float] | BaseException] = queue.Queue(maxsize=3)
        self.stop_event = threading.Event()
        self.fps_history: list[float] = []
        self.buf_g: np.ndarray | None = None
        self.buf_w: np.ndarray | None = None
        self.buf_a: np.ndarray | None = None
        self.cursor = 0
        self.thread = threading.Thread(target=self._worker, daemon=True)

    def __enter__(self) -> AsyncDock6dLongClipStream:
        self.thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.stop_event.set()
        while not self.q.empty():
            try:
                self.q.get_nowait()
            except queue.Empty:
                break
        self.thread.join(timeout=5.0)

    def _worker(self) -> None:
        idx = 0
        rng = np.random.default_rng(self.seed_base + 31)
        try:
            while not self.stop_event.is_set():
                dr = "clean" if (idx % 5 == 0) else "dr"
                d = gen_dock6d_chunk(
                    self.forma_bin,
                    episodes=self.chunk_episodes,
                    steps=self.steps_per_ep,
                    size=128,
                    seed=self.seed_base + idx,
                    dr=dr,
                    v2_aug=(dr != "clean"),
                    rgbd=(self.in_chans == 4),
                )
                idx += 1
                if self.in_chans == 4:
                    px_g = np.concatenate([d["pixels"], d["depth"][..., None]], axis=-1)
                    px_w = np.concatenate([d["wrist_pixels"], d["wrist_depth"][..., None]], axis=-1)
                else:
                    px_g = d["pixels"]
                    px_w = d["wrist_pixels"]
                ac = (d["actions"] - ACT_MEAN) / ACT_STD
                n_sub = self.steps_per_ep // self.clip_steps
                cg = px_g[:, : n_sub * self.clip_steps].reshape(-1, self.clip_steps, 128, 128, self.in_chans)
                cw = px_w[:, : n_sub * self.clip_steps].reshape(-1, self.clip_steps, 128, 128, self.in_chans)
                ca = ac[:, : n_sub * self.clip_steps].reshape(-1, self.clip_steps, 6)
                perm = rng.permutation(len(cg))
                item = (
                    np.ascontiguousarray(cg[perm]),
                    np.ascontiguousarray(cw[perm]),
                    np.ascontiguousarray(ca[perm]),
                    float(d["meta"]["fps"]),
                )
                while not self.stop_event.is_set():
                    try:
                        self.q.put(item, timeout=0.2)
                        break
                    except queue.Full:
                        continue
        except BaseException as exc:
            self.q.put(exc)

    def next_batch(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        og, ow, oa = [], [], []
        need = batch_size
        while need > 0:
            if self.buf_g is None or self.cursor >= len(self.buf_g):
                item = self.q.get()
                if isinstance(item, BaseException):
                    raise RuntimeError(f"AsyncDock6dLongClipStream failed: {item}") from item
                self.buf_g, self.buf_w, self.buf_a, fps = item
                self.cursor = 0
                self.fps_history.append(fps)
            assert self.buf_g is not None and self.buf_w is not None and self.buf_a is not None
            take = min(need, len(self.buf_g) - self.cursor)
            og.append(self.buf_g[self.cursor : self.cursor + take])
            ow.append(self.buf_w[self.cursor : self.cursor + take])
            oa.append(self.buf_a[self.cursor : self.cursor + take])
            self.cursor += take
            need -= take
        g_t = torch.from_numpy(np.concatenate(og, axis=0)).permute(0, 1, 4, 2, 3).float().div_(255.0)
        w_t = torch.from_numpy(np.concatenate(ow, axis=0)).permute(0, 1, 4, 2, 3).float().div_(255.0)
        a_t = torch.from_numpy(np.concatenate(oa, axis=0)).float()
        return g_t, w_t, a_t


class _DualViewRolloutWrapper(nn.Module):
    """Adapter exposing `encode_pixels` and `rollout` on stacked `[global, wrist]` frames for `probed_rollout_r2`."""

    history_size = 1

    def __init__(self, enc: ViTEncoderV2, pred: nn.Module, in_chans: int) -> None:
        super().__init__()
        self.enc = enc
        self.pred = pred
        self.in_chans = in_chans

    def encode_tokens_pair(self, pair_px: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """`pair_px`: `(B, T, 2*C, 128, 128)` already normalized -> `(tok_g, tok_w)` `(B, T, 257, D)`."""
        B, T, C2, H, W = pair_px.shape
        C = C2 // 2
        xg = pair_px[:, :, :C].reshape(B * T, C, H, W)
        xw = pair_px[:, :, C:].reshape(B * T, C, H, W)
        tg = self.enc.forward_tokens(xg).reshape(B, T, 257, -1)
        tw = self.enc.forward_tokens(xw).reshape(B, T, 257, -1)
        return tg, tw

    @staticmethod
    def _pool_pair(tg: torch.Tensor, tw: torch.Tensor) -> torch.Tensor:
        pg = _pool_cls_and_2x2_tokens(tg.reshape(-1, 257, tg.size(-1))).reshape(tg.size(0), tg.size(1), -1)
        pw = _pool_cls_and_2x2_tokens(tw.reshape(-1, 257, tw.size(-1))).reshape(tw.size(0), tw.size(1), -1)
        return torch.cat([pg, pw], dim=-1)  # (B, T, 10 * D)

    def encode_pixels(self, pair_px: torch.Tensor) -> torch.Tensor:
        tg, tw = self.encode_tokens_pair(pair_px)
        return self._pool_pair(tg, tw)

    def rollout(self, init_emb_unused: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("Use eval_dock6d_12step_rollout for token-level rollout.")


@torch.no_grad()
def eval_dock6d_12step_rollout(
    forma_bin: str,
    enc: ViTEncoderV2,
    pred: nn.Module,
    in_chans: int,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate 12-step open-loop 6-DoF token predictor rollout `R^2(k)` on unseen `dr_ood` episodes."""
    tr = gen_dock6d_chunk(forma_bin, episodes=64, steps=13, size=128, seed=920_001, dr="dr", v2_aug=True, rgbd=(in_chans == 4))
    od = gen_dock6d_chunk(forma_bin, episodes=32, steps=13, size=128, seed=920_003, dr="dr_ood", v2_aug=False, rgbd=(in_chans == 4))

    def _norm_pair(d: dict[str, Any]) -> torch.Tensor:
        E, T = d["pixels"].shape[:2]
        if in_chans == 4:
            fg = np.concatenate([d["pixels"], d["depth"][..., None]], axis=-1)
            fw = np.concatenate([d["wrist_pixels"], d["wrist_depth"][..., None]], axis=-1)
        else:
            fg, fw = d["pixels"], d["wrist_pixels"]
        xg = normalize_frames_u8(
            torch.from_numpy(fg).reshape(E * T, 128, 128, in_chans).permute(0, 3, 1, 2).float().div_(255.0),
            in_chans,
        ).reshape(E, T, in_chans, 128, 128)
        xw = normalize_frames_u8(
            torch.from_numpy(fw).reshape(E * T, 128, 128, in_chans).permute(0, 3, 1, 2).float().div_(255.0),
            in_chans,
        ).reshape(E, T, in_chans, 128, 128)
        return xg, xw

    enc.eval()
    pred.eval()
    xg_tr, xw_tr = _norm_pair(tr)
    xg_od, xw_od = _norm_pair(od)

    def _enc_pooled(xg: torch.Tensor, xw: torch.Tensor) -> torch.Tensor:
        E, T = xg.shape[:2]
        rows = []
        for i in range(0, E, 8):
            bg = xg[i : i + 8].reshape(-1, in_chans, 128, 128).to(device)
            bw = xw[i : i + 8].reshape(-1, in_chans, 128, 128).to(device)
            tg = _pool_cls_and_2x2_tokens(enc.forward_tokens(bg).float())
            tw = _pool_cls_and_2x2_tokens(enc.forward_tokens(bw).float())
            rows.append(torch.cat([tg.flatten(1), tw.flatten(1)], dim=-1).cpu())
        return torch.cat(rows, dim=0).reshape(E, T, -1)

    z_tr = _enc_pooled(xg_tr, xw_tr)
    # Continuous targets: [0..3 pos, 6..12 rot6D, 12..13 sock_clr] = 10 dims
    cols = [0, 1, 2, 6, 7, 8, 9, 10, 11, 12]
    y_tr = torch.from_numpy(tr["states"][:, :, cols]).float()
    y_od = torch.from_numpy(od["states"][:, :, cols]).float()

    w_p, b_p, mu_p, sd_p = fit_ridge_probe(z_tr.reshape(-1, z_tr.size(-1)), y_tr.reshape(-1, 10), ridge=5e-2)

    # Open-loop 12-step token rollout on unseen DR-OOD from t=0!
    ac_od = torch.from_numpy((od["actions"] - ACT_MEAN) / ACT_STD).float().to(device)
    tg_cur = enc.forward_tokens(xg_od[:, 0].to(device)).float()
    tw_cur = enc.forward_tokens(xw_od[:, 0].to(device)).float()
    roll_pooled = []
    for k in range(12):
        tg_cur = pred(tg_cur, ac_od[:, k])
        tw_cur = pred(tw_cur, ac_od[:, k])
        pg = _pool_cls_and_2x2_tokens(tg_cur).flatten(1)
        pw = _pool_cls_and_2x2_tokens(tw_cur).flatten(1)
        roll_pooled.append(torch.cat([pg, pw], dim=-1).cpu())
    pr_seq = torch.stack(roll_pooled, dim=1).to(torch.float64)  # (32, 12, 1920)
    yh = ((pr_seq - mu_p.unsqueeze(0)) / sd_p.unsqueeze(0)) @ w_p + b_p  # (32, 12, 10)

    pos_curve, rot_curve, clr_curve = [], [], []
    for k in range(12):
        yt_k = y_od[:, k + 1].to(torch.float64)
        yp_k = yh[:, k]
        ss_res = (yt_k - yp_k).square().sum(dim=0)
        ss_tot = (yt_k - yt_k.mean(dim=0, keepdim=True)).square().sum(dim=0).clamp_min(1e-12)
        r2_d = (1.0 - ss_res / ss_tot).numpy()
        pos_curve.append(round(float(np.mean(r2_d[0:3])), 4))
        rot_curve.append(round(float(np.mean(r2_d[3:9])), 4))
        clr_curve.append(round(float(r2_d[9]), 4))

    return {
        "dr_ood_pos_r2_step1": pos_curve[0],
        "dr_ood_pos_r2_step12": pos_curve[-1],
        "dr_ood_rot6d_r2_step1": rot_curve[0],
        "dr_ood_rot6d_r2_step12": rot_curve[-1],
        "dr_ood_clr_r2_step1": clr_curve[0],
        "dr_ood_clr_r2_step12": clr_curve[-1],
        "pos_r2_curve": pos_curve,
        "rot6d_r2_curve": rot_curve,
        "clr_r2_curve": clr_curve,
    }


def train_pure_ssl_dock6d_arm(
    arm: str,
    forma_bin: str,
    *,
    in_chans: int = 4,
    steps: int = 800,
    batch_size: int = 24,
    device: torch.device,
    seed: int = 42,
) -> tuple[ViTEncoderV2, nn.Module, dict[str, Any]]:
    """Train a 100% pure-SSL `ViTEncoderV2` on `dock6d` (`0` DINOv2 teacher, `0` state aux heads)."""
    if arm not in PURE_SSL_ARMS:
        raise ValueError(f"Unknown pure-SSL arm={arm!r}")
    torch.manual_seed(seed)
    np.random.seed(seed)

    cfg = ViTV2Config(
        img_size=128,
        patch_size=8,
        in_chans=in_chans,
        embed_dim=192,
        depth=8,
        num_heads=3,
        mlp_ratio=4.0,
        use_cls_token=True,
        use_rope_2d=True,
        rope_theta=10000.0,
    )
    enc = ViTEncoderV2(cfg).to(device)

    ema_enc: ViTEncoderV2 | None = None
    if arm == "pure_ema":
        ema_enc = copy.deepcopy(enc).eval()
        for p in ema_enc.parameters():
            p.requires_grad_(False)

    pred: nn.Module
    if arm == "pure_slow_svreg":
        pred = GatedResidualPatchPredictorV2(
            embed_dim=192, action_dim=6, grid_size=16, num_heads=3, depth=2, gate_init=0.1
        ).to(device)
    else:
        pred = PatchActionPredictorV2(
            embed_dim=192, action_dim=6, grid_size=16, num_heads=3, depth=2
        ).to(device)

    sigreg = SIGReg(num_proj=512, token_mode="per_position").to(device) if arm == "pure_sigreg" else None
    svreg = (
        SVReg(num_proj=512, target_std=1.0, token_mode="per_position").to(device)
        if arm == "pure_svreg"
        else None
    )
    slow_svreg = (
        SlowSVReg(
            num_proj=512,
            svreg_weight=15.0,
            slow_weight=1.0,
            slow_frac=0.125,
            target_std=1.0,
            token_mode="per_position",
        ).to(device)
        if arm == "pure_slow_svreg"
        else None
    )
    # BatchNorm projector used only by SIGReg (LeVJEPA 1.6 convention)
    sig_proj = (
        nn.Sequential(nn.Linear(192, 256), nn.BatchNorm1d(256), nn.GELU(), nn.Linear(256, 192)).to(device)
        if arm == "pure_sigreg"
        else None
    )

    all_modules = nn.ModuleList([enc, pred] + ([sig_proj] if sig_proj is not None else []))
    if arm == "pure_sigreg":
        muon_p, adam_p = split_muon_adamw_params(all_modules)
        optimizers: list[torch.optim.Optimizer] = [
            Muon(muon_p, lr=5e-3, momentum=0.95, weight_decay=1e-4),
            torch.optim.AdamW(adam_p, lr=8e-4, weight_decay=1e-4),
        ]
    else:
        lr = 6e-4 if arm in ("pure_svreg", "pure_slow_svreg") else 8e-4
        optimizers = [torch.optim.AdamW(all_modules.parameters(), lr=lr, weight_decay=1e-4)]

    warmup = max(1, int(0.05 * steps))
    lr_fn = make_warmup_cosine_lambda(warmup, steps, min_factor=0.05)
    schedulers = [torch.optim.lr_scheduler.LambdaLR(o, lr_lambda=lr_fn) for o in optimizers]

    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    use_amp = device.type == "cuda" and amp_dtype == torch.bfloat16

    t0 = time.perf_counter()
    losses: list[float] = []
    clip_steps = 5

    with AsyncDock6dLongClipStream(
        forma_bin=forma_bin,
        in_chans=in_chans,
        clip_steps=clip_steps,
        steps_per_ep=15,
        chunk_episodes=64,
        seed_base=860_000 + in_chans * 5_000 + seed * 100,
    ) as stream:
        for step in range(1, steps + 1):
            # Multi-step unrolled horizon curriculum: K = 2 (first 30%) -> K = 4 (last 70%)
            k_cur = 2 if step <= int(0.30 * steps) else 4
            t_cur = 1 + k_cur

            xg, xw, xa = stream.next_batch(batch_size)
            x_all = torch.cat([xg[:, :t_cur], xw[:, :t_cur]], dim=0).to(device, non_blocking=True)
            a_all = torch.cat([xa[:, :t_cur], xa[:, :t_cur]], dim=0).to(device, non_blocking=True)
            B2, T, C, H, W = x_all.shape

            # Independent per-frame photometric hue jitter on RGB channels ONLY (leaves depth clean;
            # under -SG, unpredictable RGB jitter is actively filtered out!)
            x_aug = batch_rgb_hue_aug(x_all.reshape(B2 * T, C, H, W), prob=0.60)
            x_norm = normalize_frames_u8(x_aug, in_chans=in_chans).reshape(B2, T, C, H, W)

            for o in optimizers:
                o.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                if arm == "pure_ema":
                    assert ema_enc is not None
                    z_cur = enc.forward_tokens(x_norm[:, 0])
                    with torch.no_grad():
                        z_tgts = ema_enc.forward_tokens(x_norm[:, 1:].reshape(B2 * k_cur, C, H, W)).reshape(
                            B2, k_cur, 257, 192
                        )
                    p_losses = []
                    for k in range(k_cur):
                        z_cur = pred(z_cur, a_all[:, k])
                        p_losses.append(F.smooth_l1_loss(z_cur, z_tgts[:, k]))
                    loss = torch.stack(p_losses).mean()
                else:
                    # Full `-SG`: encode all T frames online and unroll K steps through token predictor!
                    z_all = enc.forward_tokens(x_norm.reshape(B2 * T, C, H, W)).reshape(B2, T, 257, 192)
                    z_cur = z_all[:, 0]
                    p_losses = []
                    for k in range(k_cur):
                        z_cur = pred(z_cur, a_all[:, k])
                        p_losses.append(F.mse_loss(z_cur.float(), z_all[:, k + 1].float()))
                    pred_loss = torch.stack(p_losses).mean()

                    # Pool `[CLS, 2x2_quadrants]` -> `(B2, T, 5, 192)` so anti-collapse regularizes
                    # global + 4 wrist/workspace regions without forcing static background corners to noise!
                    macro_toks = _pool_cls_and_2x2_tokens(z_all.reshape(B2 * T, 257, 192)).reshape(B2, T, 5, 192)

                    if arm == "pure_sigreg":
                        assert sigreg is not None and sig_proj is not None
                        proj_toks = sig_proj(macro_toks.reshape(-1, 192)).reshape(B2, T, 5, 192)
                        reg_loss = 0.06 * sigreg(proj_toks)
                    elif arm == "pure_svreg":
                        assert svreg is not None
                        sv_val, _ = svreg(macro_toks)
                        reg_loss = 15.0 * sv_val
                    elif arm == "pure_slow_svreg":
                        assert slow_svreg is not None
                        reg_loss, _ = slow_svreg(macro_toks)
                    else:
                        raise AssertionError(arm)

                    loss = pred_loss + reg_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(all_modules.parameters(), 2.0)
            for o in optimizers:
                o.step()
            for sc in schedulers:
                sc.step()

            if ema_enc is not None:
                m = 0.995 + 0.0045 * (step / max(steps, 1))
                with torch.no_grad():
                    for pe, po in zip(ema_enc.parameters(), enc.parameters(), strict=True):
                        pe.data.mul_(m).add_(po.data, alpha=1.0 - m)

            losses.append(float(loss.detach().item()))
            if step == 1 or step % 200 == 0 or step == steps:
                print(
                    f"  [dock6d C={in_chans} | {arm:15s} | {step:4d}/{steps} K={k_cur}] "
                    f"loss={np.mean(losses[-min(len(losses), 40):]):.4f} ({time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )

    enc.eval()
    pred.eval()
    return enc, pred, {
        "arm": arm,
        "label": PURE_SSL_LABELS[arm],
        "in_chans": in_chans,
        "enc_params": sum(p.numel() for p in enc.parameters()),
        "pred_params": sum(p.numel() for p in pred.parameters()),
        "steps": steps,
        "batch_size": batch_size,
        "train_sec": round(time.perf_counter() - t0, 2),
        "final_loss": round(float(np.mean(losses[-40:])), 5),
        "stream_fps_mean": round(float(np.mean(stream.fps_history)) if stream.fps_history else 0.0, 1),
    }


def summarize_task_reports(summary_or_list: dict[str, Any] | list[dict[str, Any]], horizon: int = 30) -> dict[str, Any]:
    if isinstance(summary_or_list, dict):
        n_tasks = int(summary_or_list["n_tasks"])
        total_bcols = int(summary_or_list["barrier_collision_steps"])
        return {
            "num_tasks": n_tasks,
            "keyed_seated_pct": round(100.0 * float(summary_or_list["keyed_seated_rate"]), 2),
            "docked_pct": round(100.0 * float(summary_or_list["docked_rate"]), 2),
            "pos_err_mean": round(float(summary_or_list["final_pos_err_mean"]), 4),
            "rot_err_deg_mean": round(float(summary_or_list["final_rot_err_deg_mean"]), 2),
            "barrier_collision_steps": total_bcols,
            "barrier_collision_pct": round(100.0 * total_bcols / max(n_tasks * horizon, 1), 2),
        }
    reports = summary_or_list
    n = max(len(reports), 1)
    total_bcols = sum(int(r["barrier_collisions"]) for r in reports)
    return {
        "num_tasks": len(reports),
        "keyed_seated_pct": round(100.0 * sum(bool(r["keyed_seated"]) for r in reports) / n, 2),
        "docked_pct": round(100.0 * sum(bool(r["docked"]) for r in reports) / n, 2),
        "pos_err_mean": round(float(np.mean([r["pos_err"] for r in reports])), 4),
        "rot_err_deg_mean": round(float(np.mean([r["rot_err_deg"] for r in reports])), 2),
        "barrier_collision_steps": total_bcols,
        "barrier_collision_pct": round(100.0 * total_bcols / max(len(reports) * horizon, 1), 2),
    }


def evaluate_pure_ssl_dock6d_arm(
    arm: str,
    forma_bin: str,
    tasks_clean: list[dict[str, Any]],
    tasks_drood: list[dict[str, Any]],
    *,
    in_chans: int = 4,
    steps: int = 800,
    batch_size: int = 24,
    demo_episodes: int = 360,
    actor_epochs: int = 40,
    dagger_episodes: int = 140,
    seed: int = 42,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """End-to-end pure-SSL `dock6d` training + frozen probes + 12-step rollout + BC & DAgger INTACT-v2."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    enc, pred, meta = train_pure_ssl_dock6d_arm(
        arm=arm,
        forma_bin=forma_bin,
        in_chans=in_chans,
        steps=steps,
        batch_size=batch_size,
        device=device,
        seed=seed,
    )
    probes = eval_frozen_probes(forma_bin, enc, in_chans=in_chans, device=device)
    roll12 = eval_dock6d_12step_rollout(forma_bin, enc, pred, in_chans=in_chans, device=device)

    srv = Dock6dV2Server(forma_bin)
    try:
        demos = collect_demos_and_encode(
            srv, enc, in_chans=in_chans, device=device, target_demos=demo_episodes, seed=7777
        )
        actor = train_dense_cross_attn_actor(
            demos, contact_dim=0, device=device, chunk_steps=4, epochs=actor_epochs, seed=seed
        )
        bc_clean = summarize_task_reports(
            eval_policy_on_tasks(srv, enc, actor, tasks_clean, in_chans=in_chans, contact_dim=0, device=device)
        )
        bc_drood = summarize_task_reports(
            eval_policy_on_tasks(srv, enc, actor, tasks_drood, in_chans=in_chans, contact_dim=0, device=device)
        )

        # 1-round on-policy DAgger (matching V2_UPGRADES_REPORT.md protocol!)
        dag = collect_dagger_round(
            srv, enc, actor, in_chans=in_chans, contact_dim=0, device=device, n_episodes=dagger_episodes, seed=9999
        )
        merged = {k: torch.cat([demos[k], dag[k]], dim=0) for k in demos}
        actor_dag = train_dense_cross_attn_actor(
            merged,
            contact_dim=0,
            device=device,
            chunk_steps=4,
            epochs=25,
            lr=4e-4,
            init_sd=copy.deepcopy(actor.state_dict()),
            seed=seed + 10,
        )
        dag_clean = summarize_task_reports(
            eval_policy_on_tasks(srv, enc, actor_dag, tasks_clean, in_chans=in_chans, contact_dim=0, device=device)
        )
        dag_drood = summarize_task_reports(
            eval_policy_on_tasks(srv, enc, actor_dag, tasks_drood, in_chans=in_chans, contact_dim=0, device=device)
        )
    finally:
        srv.close()

    return {
        "meta": meta,
        "frozen_probes": probes,
        "rollout_12step": roll12,
        "bc_clean": bc_clean,
        "bc_drood": bc_drood,
        "closed_loop_clean": dag_clean,
        "closed_loop_drood": dag_drood,
    }
