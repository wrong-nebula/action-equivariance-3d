"""Experiment 7b: Causal Proof of the Action-Equivariance Law & Zero-Shot Real-STL DFM Showdown.

Controlled 2-arm causal experiment on identical ViT-Tiny-p8 (128x128, patch_size=8 -> 16x16=256 patches,
D=192, L=8, H=6, fp32, drop=0.0, Muon + SIGReg=0.06) trained on 100% fresh online pure-Rust streams:
  - Model A (Control — Static Orbit): rigid CAD part, camera orbits (daz, del), dp0..dp3 = 0.
  - Model B (Treatment — 4D Geometry-Morph + Spatial Patch JEPA): continuous 4D CAD morphing
    [dp0, dp1, dp2, dp3, daz, del] + EMA Spatial Patch-Masked I-JEPA auxiliary objective (35% block mask).

Red-team frozen evaluation on the Tight-Cropped 4-View Pure-Geometry NDT Quartet
(Iso + Low-Angle + Underside + section_z Slice on calibrated 10mm metric grid, zero label leakage):
  1. Raw Pixel + Sobel Edge Histogram baseline
  2. Untrained ViT-Tiny-p8 baseline
  3. Model A (Static Orbit LeVJEPA 1.6)
  4. Model B (Geometry-Morph + Spatial Patch JEPA)
  5. Frozen DINOv2-Small (dinov2_vits14, 224x224 -> 16x16 patches)

All probes trained STRICTLY on procedural 7-family parts and transferred ZERO-SHOT to unseen real-world
STL/GLB/OBJ meshes audited strictly by `forma_print::audit_mesh`, with 500-resample bootstrap 95% CIs
and paired bootstrap p-values.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

EXP_DIR = Path(__file__).resolve().parent
COLAB_DIR = EXP_DIR / "colab_scale_exp4"
for p in (str(EXP_DIR), str(COLAB_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("MPLCONFIGDIR", str(EXP_DIR / ".mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cleanjepa import JEPAWorldModel, SIGReg, ViTEncoder, latent_diagnostics, rollout_mse
from cleanjepa.accel import IMAGENET_MEAN, IMAGENET_STD
from cleanjepa.models.masked_predictor import MaskedPredictor
from cleanjepa.utils import eval_mode
from eval_4_directions import binary_auroc, binary_pr_auc
from presets import ModelPreset, detect_hardware
from scale_trainer import make_warmup_cosine_lambda, split_muon_adamw_params
from train_utils import Muon, linear_cls_probe_metrics, ridge_probe_metrics


VIT_TINY_P8 = ModelPreset(
    name="vit-tiny-p8",
    img_size=128,
    patch_size=8,
    embed_dim=192,
    enc_depth=8,
    enc_heads=6,
    pred_depth=4,
    pred_heads=6,
    mlp_ratio=4.0,
)


# ---------------------------------------------------------------------------
# Normalization & Async Rust v2 Fresh Stream
# ---------------------------------------------------------------------------


def norm_u8_chw(px_u8: np.ndarray, device: torch.device) -> torch.Tensor:
    """(..., H, W, 3) uint8 -> (..., 3, H, W) ImageNet-normalized float32."""
    x = torch.from_numpy(np.ascontiguousarray(px_u8))
    if x.ndim == 4:
        x = x.permute(0, 3, 1, 2)
    elif x.ndim == 5:
        x = x.permute(0, 1, 4, 2, 3)
    x = x.float().div_(255.0).to(device, non_blocking=(device.type == "cuda"))
    mean = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(*([1] * (x.ndim - 3)), 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(*([1] * (x.ndim - 3)), 3, 1, 1)
    return (x - mean) / std


class AsyncMultiFamV2Stream:
    """Streams 100% fresh 7-family CAD clips from pure-Rust `forma-jepa generate-multifam-v2 --skip-audit`."""

    def __init__(
        self,
        bin_path: str | Path,
        mode: str,
        img_size: int = 128,
        clip_steps: int = 4,
        chunk_episodes: int = 160,
        seed_base: int = 500_000,
        prefetch: int = 3,
    ):
        self.bin_path = str(bin_path)
        self.mode = mode
        self.img_size = img_size
        self.clip_steps = clip_steps
        self.chunk_episodes = chunk_episodes
        self.seed_cur = seed_base
        self._q: queue.Queue[tuple[np.ndarray, np.ndarray] | BaseException] = queue.Queue(maxsize=prefetch)
        self._stop = threading.Event()
        self._tmpdir = Path(tempfile.mkdtemp(prefix=f"forma_v2_{mode}_"))
        self._thread: threading.Thread | None = None
        self._buf_px: np.ndarray | None = None
        self._buf_ac: np.ndarray | None = None
        self._cursor = 0
        self.total_frames = 0
        self.total_gen_sec = 0.0
        self.queue_wait_sec = 0.0

    def __enter__(self) -> AsyncMultiFamV2Stream:
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._stop.set()
        while not self._q.empty():
            try:
                self._q.get_nowait()
            except queue.Empty:
                break
        if self._thread is not None:
            self._thread.join(timeout=5)
        shutil.rmtree(self._tmpdir, ignore_errors=True)

    @property
    def rust_fps(self) -> float:
        return self.total_frames / max(self.total_gen_sec, 1e-6)

    def _loop(self) -> None:
        cid = 0
        while not self._stop.is_set():
            cid += 1
            seed = self.seed_cur + cid
            cdir = self._tmpdir / f"c_{cid}"
            try:
                t0 = time.perf_counter()
                subprocess.run(
                    [
                        self.bin_path,
                        "generate-multifam-v2",
                        "--mode", self.mode,
                        "--episodes", str(self.chunk_episodes),
                        "--steps", str(self.clip_steps),
                        "--size", str(self.img_size),
                        "--seed", str(seed),
                        "--skip-audit",
                        "--out", str(cdir),
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                dt = time.perf_counter() - t0
                px = np.fromfile(cdir / "pixels.bin", dtype=np.uint8).reshape(
                    self.chunk_episodes, self.clip_steps, self.img_size, self.img_size, 3
                )
                ac = np.fromfile(cdir / "actions.bin", dtype=np.float32).reshape(
                    self.chunk_episodes, self.clip_steps, 6
                )
                shutil.rmtree(cdir, ignore_errors=True)
                self.total_frames += self.chunk_episodes * self.clip_steps
                self.total_gen_sec += dt
                perm = np.random.default_rng(seed).permutation(self.chunk_episodes)
                item = (px[perm], ac[perm])
                while not self._stop.is_set():
                    try:
                        self._q.put(item, timeout=0.2)
                        break
                    except queue.Full:
                        continue
            except BaseException as exc:
                self._q.put(exc)
                return

    def next_batch(self, batch_size: int) -> tuple[np.ndarray, np.ndarray]:
        out_px, out_ac = [], []
        need = batch_size
        while need > 0:
            if self._buf_px is None or self._cursor >= len(self._buf_px):
                tw0 = time.perf_counter()
                item = self._q.get()
                self.queue_wait_sec += time.perf_counter() - tw0
                if isinstance(item, BaseException):
                    raise item
                self._buf_px, self._buf_ac = item
                self._cursor = 0
            assert self._buf_px is not None and self._buf_ac is not None
            take = min(need, len(self._buf_px) - self._cursor)
            out_px.append(self._buf_px[self._cursor : self._cursor + take])
            out_ac.append(self._buf_ac[self._cursor : self._cursor + take])
            self._cursor += take
            need -= take
        return np.concatenate(out_px, axis=0), np.concatenate(out_ac, axis=0)


def generate_eval_quartet_split(
    bin_path: str | Path,
    episodes: int,
    size: int,
    seed: int,
    out_dir: Path,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [
            str(bin_path),
            "generate-multifam-v2",
            "--eval-quartet",
            "--episodes", str(episodes),
            "--size", str(size),
            "--seed", str(seed),
            "--out", str(out_dir),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    meta = json.loads(proc.stdout)
    px = np.fromfile(out_dir / "pixels.bin", dtype=np.uint8).reshape(episodes, 4, size, size, 3)
    st = np.fromfile(out_dir / "states.bin", dtype=np.float32).reshape(episodes, 18)
    pr = np.fromfile(out_dir / "params.bin", dtype=np.float32).reshape(episodes, 4)
    mm = np.fromfile(out_dir / "mm_per_px.bin", dtype=np.float32).reshape(episodes)
    return {"pixels": px, "states": st, "params": pr, "mm_per_px": mm, "meta": meta}


def generate_val_clips(
    bin_path: str | Path,
    mode: str,
    episodes: int,
    size: int,
    seed: int,
    out_dir: Path,
) -> tuple[np.ndarray, np.ndarray]:
    out_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            str(bin_path),
            "generate-multifam-v2",
            "--mode", mode,
            "--episodes", str(episodes),
            "--steps", "4",
            "--size", str(size),
            "--seed", str(seed),
            "--skip-audit",
            "--out", str(out_dir),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    px = np.fromfile(out_dir / "pixels.bin", dtype=np.uint8).reshape(episodes, 4, size, size, 3)
    ac = np.fromfile(out_dir / "actions.bin", dtype=np.float32).reshape(episodes, 4, 6)
    shutil.rmtree(out_dir, ignore_errors=True)
    return px, ac


# ---------------------------------------------------------------------------
# Model Construction, Spatial Block Masking, Spectral Coherence + 2D FFT
# ---------------------------------------------------------------------------


def build_vit_tiny_p8_wm(action_dim: int = 6, seed: int = 42) -> JEPAWorldModel:
    mp = VIT_TINY_P8
    torch.manual_seed(seed)
    enc = ViTEncoder(
        img_size=mp.img_size,
        patch_size=mp.patch_size,
        embed_dim=mp.embed_dim,
        depth=mp.enc_depth,
        heads=mp.enc_heads,
        mlp_ratio=mp.mlp_ratio,
    )
    return JEPAWorldModel(
        encoder=enc,
        action_dim=action_dim,
        embed_dim=mp.embed_dim,
        history_size=3,
        representation="cls",
        pool=1,
        head_mode="direct",
        relu_out=False,
        predictor_depth=mp.pred_depth,
        predictor_heads=mp.pred_heads,
        predictor_dim_head=mp.embed_dim // mp.pred_heads,
        predictor_mlp_dim=int(mp.embed_dim * 2),
        projector_hidden_dim=int(mp.embed_dim * 2),
        dropout=0.0,
        factorized_predictor=False,
    )


def sample_contiguous_block_masks(
    batch_size: int,
    grid_size: int,
    block_h: int,
    block_w: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample a random contiguous rectangular target block (~35% of grid) per image.

    Returns:
        ctx_idx: (B, N - bh*bw) int64 indices of visible patches
        tgt_idx: (B, bh*bw) int64 indices of masked target patches
    """
    N = grid_size * grid_size
    r0 = torch.randint(0, grid_size - block_h + 1, (batch_size,), device=device)
    c0 = torch.randint(0, grid_size - block_w + 1, (batch_size,), device=device)
    dr = torch.arange(block_h, device=device)
    dc = torch.arange(block_w, device=device)
    rows = r0[:, None, None] + dr[None, :, None]
    cols = c0[:, None, None] + dc[None, None, :]
    tgt_idx = (rows * grid_size + cols).reshape(batch_size, block_h * block_w)

    mask = torch.zeros(batch_size, N, dtype=torch.bool, device=device)
    mask.scatter_(1, tgt_idx, True)
    all_idx = torch.arange(N, device=device).unsqueeze(0).expand(batch_size, -1)
    ctx_idx = all_idx[~mask].reshape(batch_size, N - block_h * block_w)
    return ctx_idx, tgt_idx


@torch.no_grad()
def update_ema(target: nn.Module, online: nn.Module, momentum: float) -> None:
    for p_t, p_o in zip(target.parameters(), online.parameters()):
        p_t.data.mul_(momentum).add_(p_o.data, alpha=1.0 - momentum)


@torch.no_grad()
def compute_spatial_diagnostics(
    wm: JEPAWorldModel,
    pixels_u8: np.ndarray,
    device: torch.device,
    batch_size: int = 32,
) -> dict[str, float]:
    """Compute Patch-Token Spatial Coherence AND Radial 2D FFT High-Freq / Low-Freq Power Ratio."""
    enc = wm.encoder
    toks_list = []
    with eval_mode(wm):
        for i in range(0, len(pixels_u8), batch_size):
            x = norm_u8_chw(pixels_u8[i : i + batch_size], device)
            tok = enc(x, return_tokens="patches", pool=1)
            toks_list.append(tok.float().cpu())
    toks = torch.cat(toks_list, dim=0)  # (N, P, D)
    N, P, D = toks.shape
    G = int(round(math.sqrt(P)))

    # 1. Spatial Coherence = neighbor cosine sim - all-pair mean cosine sim
    t_norm = F.normalize(toks, dim=-1)
    sim_all = torch.bmm(t_norm, t_norm.transpose(1, 2))
    eye = torch.eye(P, dtype=torch.bool).unsqueeze(0)
    all_pair_mean = sim_all.masked_fill(eye, 0.0).sum(dim=(1, 2)) / max(P * (P - 1), 1)
    grid_t = t_norm.reshape(N, G, G, D)
    h_sim = (grid_t[:, :, :-1] * grid_t[:, :, 1:]).sum(dim=-1).mean(dim=(1, 2))
    v_sim = (grid_t[:, :-1, :] * grid_t[:, 1:, :]).sum(dim=-1).mean(dim=(1, 2))
    nbr_mean = 0.5 * (h_sim + v_sim)
    coherence = float((nbr_mean - all_pair_mean).mean().item())

    # 2. Radial 2D FFT High-Frequency / Low-Frequency Power Ratio on (N, D, G, G)
    grid_f = toks.reshape(N, G, G, D).permute(0, 3, 1, 2).numpy().astype(np.float64)
    grid_f = grid_f - grid_f.mean(axis=(2, 3), keepdims=True)
    fft2 = np.fft.fftshift(np.fft.fft2(grid_f, axes=(2, 3)), axes=(2, 3))
    power = (fft2.real ** 2 + fft2.imag ** 2).mean(axis=(0, 1))  # (G, G)

    cy, cx = G // 2, G // 2
    yy, xx = np.ogrid[:G, :G]
    rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    lf_mask = (rr > 0.5) & (rr <= 3.0)
    hf_mask = rr > 3.0
    p_lf = float(power[lf_mask].sum())
    p_hf = float(power[hf_mask].sum())
    hf_lf_ratio = p_hf / max(p_lf, 1e-12)
    hf_frac = p_hf / max(p_lf + p_hf, 1e-12)

    # 3. Patch spatial variance (detects spatial collapse where all patches become identical!)
    patch_spatial_std = float(toks.std(dim=1).mean().item())

    return {
        "patch_coherence": round(coherence, 4),
        "fft_hf_lf_ratio": round(hf_lf_ratio, 4),
        "fft_hf_frac": round(hf_frac, 4),
        "patch_spatial_std": round(patch_spatial_std, 4),
    }


# ---------------------------------------------------------------------------
# Training Loop (Model A: Static Orbit | Model B: Geometry-Morph + Patch JEPA)
# ---------------------------------------------------------------------------


def train_arm(
    arm_name: str,
    mode: str,
    use_patch_jepa: bool,
    bin_path: str | Path,
    val_clips_px: np.ndarray,
    val_clips_ac: np.ndarray,
    probe_id_view0: np.ndarray,
    device: torch.device,
    steps: int,
    batch_size: int,
    eval_every: int,
    seed: int,
    chunk_episodes: int = 160,
    patch_weight: float = 0.5,
) -> tuple[JEPAWorldModel, list[dict[str, Any]], float]:
    wm = build_vit_tiny_p8_wm(action_dim=6, seed=seed).to(device)
    sigreg = SIGReg(num_proj=512).to(device)

    target_enc: ViTEncoder | None = None
    patch_pred: MaskedPredictor | None = None
    if use_patch_jepa:
        target_enc = copy.deepcopy(wm.encoder).to(device)
        for p in target_enc.parameters():
            p.requires_grad_(False)
        target_enc.eval()
        torch.manual_seed(seed + 101)
        patch_pred = MaskedPredictor(
            num_tokens=wm.encoder.num_patches,
            enc_dim=wm.encoder.embed_dim,
            pred_dim=wm.encoder.embed_dim,
            depth=2,
            heads=6,
        ).to(device)

    trainable_modules = [wm] + ([patch_pred] if patch_pred is not None else [])
    muon_p: list[nn.Parameter] = []
    adam_p: list[nn.Parameter] = []
    for mod in trainable_modules:
        mp_list, ap_list = split_muon_adamw_params(mod)
        muon_p.extend(mp_list)
        adam_p.extend(ap_list)

    opt_muon = Muon(muon_p, lr=1.0e-2, momentum=0.95, weight_decay=1e-4)
    opt_adam = torch.optim.AdamW(adam_p, lr=1.0e-3, weight_decay=1e-4)
    optimizers = [opt_muon, opt_adam]
    warmup = max(1, int(0.05 * steps))
    schedulers = [
        torch.optim.lr_scheduler.LambdaLR(o, lr_lambda=make_warmup_cosine_lambda(warmup, steps))
        for o in optimizers
    ]

    val_px_t = norm_u8_chw(val_clips_px, device)
    val_ac_t = torch.from_numpy(val_clips_ac).float().to(device)
    all_params = muon_p + adam_p

    # Step 0 baseline snapshot BEFORE any training updates
    with torch.no_grad(), eval_mode(wm):
        ve0 = wm.encode_pixels(val_px_t)
        d0 = {k: float(v) for k, v in latent_diagnostics(ve0).items()}
        rm0 = rollout_mse(wm, val_px_t, val_ac_t, init_steps=1)
        sp0 = compute_spatial_diagnostics(wm, probe_id_view0, device=device)

    history: list[dict[str, Any]] = [
        {
            "step": 0,
            "fresh_frames": 0,
            "loss": None,
            "pred_loss": None,
            "reg_loss": None,
            "patch_loss": None,
            "eff_rank": round(d0["eff_rank"], 2),
            "emb_std": round(d0["emb_std"], 4),
            "rollout_mse_1": round(float(rm0["rollout_mse_1"]), 4),
            **sp0,
            "ms_per_step": None,
            "rust_fps": None,
        }
    ]
    print(
        f"[{arm_name:12s} st    0/{steps}] init | rank={d0['eff_rank']:5.1f} std={d0['emb_std']:.3f} "
        f"coh={sp0['patch_coherence']:+.4f} fft_hf/lf={sp0['fft_hf_lf_ratio']:.3f} pstd={sp0['patch_spatial_std']:.3f}",
        flush=True,
    )

    t0 = time.perf_counter()
    step_ms: list[float] = []
    r_tot, r_dyn, r_reg, r_pat = [], [], [], []
    seed_base = 510_000 if mode == "orbit" else 710_000
    G = wm.encoder.grid_size  # 16

    with AsyncMultiFamV2Stream(
        bin_path,
        mode=mode,
        img_size=VIT_TINY_P8.img_size,
        clip_steps=4,
        chunk_episodes=chunk_episodes,
        seed_base=seed_base,
    ) as stream:
        for step in range(1, steps + 1):
            wm.train()
            if patch_pred is not None:
                patch_pred.train()
            ts0 = time.perf_counter()
            px_np, ac_np = stream.next_batch(batch_size)
            px = norm_u8_chw(px_np, device)
            ac = torch.from_numpy(ac_np).float().to(device, non_blocking=(device.type == "cuda"))

            for o in optimizers:
                o.zero_grad(set_to_none=True)

            # Action-conditioned temporal dynamics + SIGReg
            emb = wm.encode_pixels(px)
            act_emb = wm.encode_actions(ac)
            pred = wm.predict(emb[:, :3], act_emb[:, :3])
            dyn_loss = F.mse_loss(pred, emb[:, 1:4])
            reg_out = sigreg(emb)
            reg_loss = reg_out[0] if isinstance(reg_out, tuple) else reg_out
            loss = dyn_loss + 0.06 * reg_loss

            pat_val = 0.0
            if use_patch_jepa and target_enc is not None and patch_pred is not None:
                px0 = px[:, 0]  # (B, 3, 128, 128)
                # Alternate 9x10 and 10x9 contiguous blocks (90/256 = 35.2% masked)
                bh, bw = (9, 10) if (step % 2 == 0) else (10, 9)
                ctx_idx, tgt_idx = sample_contiguous_block_masks(px0.size(0), G, bh, bw, device)
                ctx_tok = wm.encoder(px0, mask_indices=ctx_idx, return_tokens="patches", pool=1)
                pred_tgt = patch_pred(ctx_tok, ctx_idx, tgt_idx)
                with torch.no_grad():
                    tgt_all = target_enc(px0, return_tokens="patches", pool=1)
                    tgt_all = F.layer_norm(tgt_all, (tgt_all.size(-1),))
                    tgt_tok = torch.gather(
                        tgt_all,
                        1,
                        tgt_idx.unsqueeze(-1).expand(-1, -1, tgt_all.size(-1)),
                    )
                pred_tgt_n = F.layer_norm(pred_tgt, (pred_tgt.size(-1),))
                pat_loss = F.smooth_l1_loss(pred_tgt_n, tgt_tok)
                loss = loss + patch_weight * pat_loss
                pat_val = float(pat_loss.detach())

            loss.backward()
            torch.nn.utils.clip_grad_norm_(all_params, 2.0)
            for o, sc in zip(optimizers, schedulers):
                o.step()
                sc.step()

            if use_patch_jepa and target_enc is not None:
                ema_m = 0.996 + (0.999 - 0.996) * (step / max(steps, 1))
                update_ema(target_enc, wm.encoder, ema_m)

            if device.type == "cuda":
                torch.cuda.synchronize()
            step_ms.append((time.perf_counter() - ts0) * 1000.0)
            r_tot.append(float(loss.detach()))
            r_dyn.append(float(dyn_loss.detach()))
            r_reg.append(float(reg_loss.detach()))
            r_pat.append(pat_val)

            if step % eval_every == 0 or step == steps:
                with torch.no_grad(), eval_mode(wm):
                    ve = wm.encode_pixels(val_px_t)
                    diag = {k: float(v) for k, v in latent_diagnostics(ve).items()}
                    rm = rollout_mse(wm, val_px_t, val_ac_t, init_steps=1)
                    sp = compute_spatial_diagnostics(wm, probe_id_view0, device=device)
                row = {
                    "step": step,
                    "fresh_frames": step * batch_size * 4,
                    "loss": round(float(np.mean(r_tot)), 4),
                    "pred_loss": round(float(np.mean(r_dyn)), 4),
                    "reg_loss": round(float(np.mean(r_reg)), 4),
                    "patch_loss": round(float(np.mean(r_pat)), 4) if use_patch_jepa else None,
                    "eff_rank": round(diag["eff_rank"], 2),
                    "emb_std": round(diag["emb_std"], 4),
                    "rollout_mse_1": round(float(rm["rollout_mse_1"]), 4),
                    **sp,
                    "ms_per_step": round(float(np.median(step_ms[-eval_every:])), 1),
                    "rust_fps": round(stream.rust_fps, 1),
                }
                history.append(row)
                pat_str = f" pat={row['patch_loss']:.3f}" if use_patch_jepa else ""
                print(
                    f"[{arm_name:12s} st {step:4d}/{steps}] loss={row['loss']:.4f} (dyn={row['pred_loss']:.4f}{pat_str}) | "
                    f"rank={row['eff_rank']:5.1f} std={row['emb_std']:.3f} rMSE1={row['rollout_mse_1']:.3f} "
                    f"coh={row['patch_coherence']:+.4f} fft={row['fft_hf_lf_ratio']:.3f} | "
                    f"{row['ms_per_step']:.1f}ms/st rust={row['rust_fps']:.0f}fps",
                    flush=True,
                )
                r_tot.clear(); r_dyn.clear(); r_reg.clear(); r_pat.clear()

    return wm, history, time.perf_counter() - t0


# ---------------------------------------------------------------------------
# Feature Extraction: ViT (global_only + patch_mean_max), DINOv2-S, Raw Pixel/Edge
# ---------------------------------------------------------------------------


@torch.no_grad()
def extract_vit_quartet_features(
    wm: JEPAWorldModel,
    pixels_u8: np.ndarray,
    device: torch.device,
    batch_size: int = 128,
) -> dict[str, np.ndarray]:
    """Extract per-view features for (N, 4, H, W, 3) keeping all 4 NDT views distinct!"""
    N, V, H, W, C = pixels_u8.shape
    flat = pixels_u8.reshape(N * V, H, W, C)
    g_list, pmm_list = [], []
    with eval_mode(wm):
        for i in range(0, len(flat), batch_size):
            x = norm_u8_chw(flat[i : i + batch_size], device)
            all_tok = wm.encoder(x, return_tokens="all", pool=1)  # (B, 1+P, D)
            cls_tok = all_tok[:, 0]
            patches = all_tok[:, 1:]
            z_proj = wm.projector(cls_tok)
            p_mean = patches.mean(dim=1)
            p_max = patches.max(dim=1).values
            pmm = torch.cat([cls_tok, p_mean, p_max], dim=-1)
            g_list.append(z_proj.float().cpu().numpy())
            pmm_list.append(pmm.float().cpu().numpy())

    g_views = np.concatenate(g_list, axis=0).reshape(N, V, -1)
    pmm_views = np.concatenate(pmm_list, axis=0).reshape(N, V, -1)
    return {
        "global_only": g_views.reshape(N, -1),              # (N, 4*D)
        "patch_mean_max": pmm_views.reshape(N, -1),         # (N, 4*3*D)
        "3view_3d_pmm": pmm_views[:, :3, :].reshape(N, -1), # (N, 3*3*D) ablation without section_z
    }


def load_dinov2_small(device: torch.device) -> tuple[nn.Module, str]:
    """Load frozen DINOv2-Small (dinov2_vits14) via torch.hub with timm fallback."""
    try:
        from cleanjepa.models.dinov2 import DINOV2_REVISION
        backbone = torch.hub.load(f"facebookresearch/dinov2:{DINOV2_REVISION}", "dinov2_vits14")
        backbone.eval().to(device)
        for p in backbone.parameters():
            p.requires_grad_(False)
        return backbone, "torchhub:dinov2_vits14"
    except Exception as exc_hub:
        print(f"[warn] torch.hub DINOv2 load failed ({exc_hub}); trying timm fallback...", flush=True)
        import timm
        backbone = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0)
        backbone.eval().to(device)
        for p in backbone.parameters():
            p.requires_grad_(False)
        return backbone, "timm:vit_small_patch14_dinov2"


@torch.no_grad()
def extract_dinov2_quartet_features(
    backbone: nn.Module,
    pixels_u8: np.ndarray,
    device: torch.device,
    img_size: int = 224,
    batch_size: int = 64,
) -> dict[str, np.ndarray]:
    N, V, H, W, C = pixels_u8.shape
    flat = pixels_u8.reshape(N * V, H, W, C)
    g_list, pmm_list = [], []
    backbone.eval()
    for i in range(0, len(flat), batch_size):
        x = norm_u8_chw(flat[i : i + batch_size], device)
        if x.shape[-1] != img_size:
            x = F.interpolate(x, size=(img_size, img_size), mode="bicubic", align_corners=False)
        feats = backbone.forward_features(x)
        if isinstance(feats, dict):
            cls_tok = feats["x_norm_clstoken"]
            patches = feats["x_norm_patchtokens"]
        else:
            cls_tok = feats[:, 0]
            patches = feats[:, 1:]
        p_mean = patches.mean(dim=1)
        p_max = patches.max(dim=1).values
        pmm = torch.cat([cls_tok, p_mean, p_max], dim=-1)
        g_list.append(cls_tok.float().cpu().numpy())
        pmm_list.append(pmm.float().cpu().numpy())
    g_views = np.concatenate(g_list, axis=0).reshape(N, V, -1)
    pmm_views = np.concatenate(pmm_list, axis=0).reshape(N, V, -1)
    return {
        "global_only": g_views.reshape(N, -1),
        "patch_mean_max": pmm_views.reshape(N, -1),
        "3view_3d_pmm": pmm_views[:, :3, :].reshape(N, -1),
    }


def extract_raw_pixel_edge_features(pixels_u8: np.ndarray) -> np.ndarray:
    """Fast handcrafted intensity + Sobel edge spatial grid + histogram baseline per view."""
    N, V, H, W, C = pixels_u8.shape
    x = torch.from_numpy(np.ascontiguousarray(pixels_u8)).reshape(N * V, H, W, C).permute(0, 3, 1, 2).float().div_(255.0)
    # Downsampled RGB grid (10x10x3 = 300)
    rgb_ds = F.adaptive_avg_pool2d(x, (10, 10)).flatten(1)
    # Grayscale + Sobel edges
    gray = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3)
    ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]).view(1, 1, 3, 3)
    gx = F.conv2d(gray, kx, padding=1)
    gy = F.conv2d(gray, ky, padding=1)
    mag = torch.sqrt(gx * gx + gy * gy + 1e-8)
    edge_mean = F.adaptive_avg_pool2d(mag, (10, 10)).flatten(1)
    edge_max = F.adaptive_max_pool2d(mag, (10, 10)).flatten(1)
    # Global color/edge moments
    stats = torch.cat(
        [
            x.mean(dim=(2, 3)),
            x.std(dim=(2, 3)),
            mag.mean(dim=(2, 3)),
            mag.std(dim=(2, 3)),
            (mag > 0.25).float().mean(dim=(2, 3)),
        ],
        dim=1,
    )
    feats = torch.cat([rgb_ds, edge_mean, edge_max, stats], dim=1).numpy()  # (N*V, 509)
    return feats.reshape(N, V * feats.shape[1])


# ---------------------------------------------------------------------------
# Probes, Bootstrap 95% CIs, Paired Bootstrap P-Values, Orientation Picker
# ---------------------------------------------------------------------------


def compute_binary_metrics(y_true: np.ndarray, p_score: np.ndarray) -> dict[str, float]:
    yt = (y_true > 0.5).astype(np.int64)
    yp = (p_score >= 0.5).astype(np.int64)
    acc = float((yp == yt).mean())
    f1s = []
    for cls in (0, 1):
        tp = float(((yp == cls) & (yt == cls)).sum())
        fp = float(((yp == cls) & (yt != cls)).sum())
        fn = float(((yp != cls) & (yt == cls)).sum())
        f1s.append((2.0 * tp) / max(2.0 * tp + fp + fn, 1.0))
    return {
        "acc": acc,
        "macro_f1": float(np.mean(f1s)),
        "auroc": binary_auroc(yt, p_score),
        "pr_auc": binary_pr_auc(yt, p_score),
    }


def fit_and_eval_binary_head(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_id: np.ndarray,
    y_id: np.ndarray,
    X_ood: np.ndarray,
    y_ood: np.ndarray,
    use_mlp: bool = False,
    device: torch.device | None = None,
) -> dict[str, Any]:
    if len(np.unique(y_tr)) < 2:
        zero = {"acc": 0.5, "macro_f1": 0.0, "auroc": 0.5, "pr_auc": 0.5}
        return {
            "id": zero,
            "ood_real_stl": zero,
            "p_id": np.full(len(y_id), 0.5, dtype=np.float32),
            "p_ood": np.full(len(y_ood), 0.5, dtype=np.float32),
        }

    dev = device if device is not None else torch.device("cpu")
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True) + 1e-6
    Xt = torch.from_numpy(((X_tr - mu) / sd).astype(np.float32)).to(dev)
    Xid = torch.from_numpy(((X_id - mu) / sd).astype(np.float32)).to(dev)
    Xoo = torch.from_numpy(((X_ood - mu) / sd).astype(np.float32)).to(dev)
    yt = torch.from_numpy(y_tr.astype(np.float32)).to(dev)

    pos = float(y_tr.sum())
    neg = float(len(y_tr) - pos)
    pos_weight = torch.tensor([min(neg / max(pos, 1.0), 8.0)], dtype=torch.float32, device=dev)

    torch.manual_seed(0)
    D = Xt.size(1)
    if use_mlp:
        head: nn.Module = nn.Sequential(nn.Linear(D, 128), nn.GELU(), nn.Dropout(0.25), nn.Linear(128, 1)).to(dev)
        opt = torch.optim.AdamW(head.parameters(), lr=2.0e-3, weight_decay=5.0e-2)
        n_steps = 240
    else:
        head = nn.Linear(D, 1).to(dev)
        opt = torch.optim.AdamW(head.parameters(), lr=1.5e-2, weight_decay=1.0e-1)
        n_steps = 220

    head.train()
    for _ in range(n_steps):
        logits = head(Xt).squeeze(-1)
        loss = F.binary_cross_entropy_with_logits(logits, yt, pos_weight=pos_weight)
        opt.zero_grad()
        loss.backward()
        opt.step()

    head.eval()
    with torch.no_grad():
        p_id = torch.sigmoid(head(Xid).squeeze(-1)).cpu().numpy()
        p_oo = torch.sigmoid(head(Xoo).squeeze(-1)).cpu().numpy()

    m_id = compute_binary_metrics(y_id, p_id) if len(np.unique(y_id)) >= 2 else {"acc": float(((p_id >= 0.5) == y_id).mean()), "macro_f1": 0.0, "auroc": 0.5, "pr_auc": 0.5}
    m_oo = compute_binary_metrics(y_ood, p_oo) if len(np.unique(y_ood)) >= 2 else {"acc": float(((p_oo >= 0.5) == y_ood).mean()), "macro_f1": 0.0, "auroc": 0.5, "pr_auc": 0.5}
    return {"id": m_id, "ood_real_stl": m_oo, "p_id": p_id, "p_ood": p_oo}


def eval_orientation_picker(
    p_print: np.ndarray,
    real_st: np.ndarray,
    entries: list[dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate Best-Orientation Selection AND Mean Overhang Area Saved (mm^2) across (filename, scale_mm) groups."""
    groups: dict[tuple[str, float], list[int]] = {}
    for e in entries:
        groups.setdefault((e["filename"], float(e["scale_mm"])), []).append(int(e["index"]))

    elig_groups: list[list[int]] = []
    hits_list: list[float] = []
    rand_list: list[float] = []
    oh_saved_list: list[float] = []

    for g_idxs in groups.values():
        gt_p = [bool(real_st[i, 1] > 0.5) for i in g_idxs]
        if any(gt_p) and not all(gt_p):
            elig_groups.append(g_idxs)
            pick = max(g_idxs, key=lambda i: float(p_print[i]))
            hits_list.append(1.0 if real_st[pick, 1] > 0.5 else 0.0)
            rand_list.append(sum(gt_p) / len(gt_p))
            # Overhang area saved vs random orientation in same group (mm^2)
            mean_oh_rand = float(np.mean([real_st[i, 8] for i in g_idxs]))
            oh_saved_list.append(mean_oh_rand - float(real_st[pick, 8]))

    # Also compute overhang saved across ALL multi-orientation groups where overhang varies
    oh_all_saved: list[float] = []
    for g_idxs in groups.values():
        ohs = [float(real_st[i, 8]) for i in g_idxs]
        if max(ohs) - min(ohs) > 1.0:
            pick = max(g_idxs, key=lambda i: float(p_print[i]))
            oh_all_saved.append(float(np.mean(ohs)) - float(real_st[pick, 8]))

    n_elig = len(elig_groups)
    return {
        "eligible_groups": n_elig,
        "hits": int(sum(hits_list)),
        "acc_pct": round(100.0 * float(np.mean(hits_list)), 1) if n_elig > 0 else 0.0,
        "random_baseline_pct": round(100.0 * float(np.mean(rand_list)), 1) if n_elig > 0 else 0.0,
        "overhang_saved_mm2_elig": round(float(np.mean(oh_saved_list)), 2) if oh_saved_list else 0.0,
        "overhang_saved_mm2_all": round(float(np.mean(oh_all_saved)), 2) if oh_all_saved else 0.0,
        "per_group_hits": hits_list,
    }


def bootstrap_ood_stats(
    preds_by_model: dict[str, dict[str, np.ndarray]],
    y_by_check: dict[str, np.ndarray],
    active_checks: list[str],
    real_st: np.ndarray,
    entries: list[dict[str, Any]],
    n_boot: int = 500,
    seed: int = 2026,
) -> dict[str, Any]:
    """500-resample bootstrap 95% CIs + paired bootstrap p-values for Real-STL Mean AUROC & Orientation Picker."""
    rng = np.random.default_rng(seed)
    N = len(real_st)
    model_names = list(preds_by_model.keys())

    # Pre-sample identical bootstrap indices so all models are strictly PAIRED on every resample!
    boot_indices = [rng.integers(0, N, size=N) for _ in range(n_boot)]

    boot_mean_auroc: dict[str, np.ndarray] = {m: np.zeros(n_boot, dtype=np.float64) for m in model_names}
    boot_chk_auroc: dict[str, dict[str, np.ndarray]] = {
        m: {k: np.zeros(n_boot, dtype=np.float64) for k in active_checks} for m in model_names
    }

    for b, idx in enumerate(boot_indices):
        for m in model_names:
            vals = []
            for k in active_checks:
                yb = y_by_check[k][idx]
                pb = preds_by_model[m][k][idx]
                auc = binary_auroc(yb, pb) if len(np.unique(yb)) >= 2 else 0.5
                boot_chk_auroc[m][k][b] = auc
                vals.append(auc)
            boot_mean_auroc[m][b] = float(np.mean(vals)) if vals else 0.5

    # Orientation picker group-level bootstrap
    groups: dict[tuple[str, float], list[int]] = {}
    for e in entries:
        groups.setdefault((e["filename"], float(e["scale_mm"])), []).append(int(e["index"]))
    elig_keys = [
        gk for gk, idxs in groups.items()
        if any(real_st[i, 1] > 0.5 for i in idxs) and not all(real_st[i, 1] > 0.5 for i in idxs)
    ]
    G_n = len(elig_keys)
    per_m_hits: dict[str, np.ndarray] = {}
    for m in model_names:
        p_pr = preds_by_model[m]["printable"]
        hits = []
        for gk in elig_keys:
            idxs = groups[gk]
            pick = max(idxs, key=lambda i: float(p_pr[i]))
            hits.append(1.0 if real_st[pick, 1] > 0.5 else 0.0)
        per_m_hits[m] = np.array(hits, dtype=np.float64)

    boot_orient: dict[str, np.ndarray] = {m: np.zeros(n_boot, dtype=np.float64) for m in model_names}
    if G_n > 0:
        g_boots = [rng.integers(0, G_n, size=G_n) for _ in range(n_boot)]
        for b, gi in enumerate(g_boots):
            for m in model_names:
                boot_orient[m][b] = 100.0 * float(per_m_hits[m][gi].mean())

    def ci95(arr: np.ndarray) -> list[float]:
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return [round(float(lo), 4), round(float(hi), 4)]

    def paired_p(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
        diff = a - b
        # Two-sided paired bootstrap p-value
        p_le = float((diff <= 0.0).mean())
        p_ge = float((diff >= 0.0).mean())
        p_two = min(1.0, 2.0 * min(p_le, p_ge))
        return {
            "delta_mean": round(float(diff.mean()), 4),
            "ci95_lo": round(float(np.percentile(diff, 2.5)), 4),
            "ci95_hi": round(float(np.percentile(diff, 97.5)), 4),
            "p_one_sided_gt": round(max(p_le, 1.0 / (len(diff) + 1)), 5),
            "p_two_sided": round(max(p_two, 1.0 / (len(diff) + 1)), 5),
        }

    out: dict[str, Any] = {
        "n_boot": n_boot,
        "mean_auroc_ci95": {m: ci95(boot_mean_auroc[m]) for m in model_names},
        "per_check_ci95": {
            m: {k: ci95(boot_chk_auroc[m][k]) for k in active_checks} for m in model_names
        },
        "orient_picker_ci95_pct": {
            m: [round(float(np.percentile(boot_orient[m], 2.5)), 1), round(float(np.percentile(boot_orient[m], 97.5)), 1)]
            for m in model_names
        },
        "paired_tests_mean_auroc": {},
        "paired_tests_orient_picker": {},
    }
    if "model_b_morph_patch" in preds_by_model:
        ref = "model_b_morph_patch"
        for other in model_names:
            if other == ref:
                continue
            out["paired_tests_mean_auroc"][f"{ref}_vs_{other}"] = paired_p(boot_mean_auroc[ref], boot_mean_auroc[other])
            out["paired_tests_orient_picker"][f"{ref}_vs_{other}"] = paired_p(boot_orient[ref], boot_orient[other])
    return out


# ---------------------------------------------------------------------------
# Latency Benchmarking
# ---------------------------------------------------------------------------


@torch.no_grad()
def benchmark_vit_4view_ms(wm: JEPAWorldModel, sample_px: np.ndarray, device: torch.device, batch_parts: int = 16) -> float:
    n = min(batch_parts, len(sample_px))
    x = norm_u8_chw(sample_px[:n].reshape(n * 4, sample_px.shape[2], sample_px.shape[3], 3), device)
    with eval_mode(wm):
        for _ in range(5):
            _ = wm.encoder(x, return_tokens="all", pool=1)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times = []
        for _ in range(20):
            t0 = time.perf_counter()
            all_tok = wm.encoder(x, return_tokens="all", pool=1)
            _ = torch.cat([all_tok[:, 0], all_tok[:, 1:].mean(1), all_tok[:, 1:].max(1).values], dim=-1)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0 / n)
    return round(float(np.median(times)), 3)


@torch.no_grad()
def benchmark_dinov2_4view_ms(backbone: nn.Module, sample_px: np.ndarray, device: torch.device, img_size: int = 224, batch_parts: int = 16) -> float:
    n = min(batch_parts, len(sample_px))
    x0 = norm_u8_chw(sample_px[:n].reshape(n * 4, sample_px.shape[2], sample_px.shape[3], 3), device)
    x = F.interpolate(x0, size=(img_size, img_size), mode="bicubic", align_corners=False)
    backbone.eval()
    for _ in range(3):
        _ = backbone.forward_features(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    times = []
    for _ in range(15):
        t0 = time.perf_counter()
        feats = backbone.forward_features(x)
        if isinstance(feats, dict):
            cls_tok, patches = feats["x_norm_clstoken"], feats["x_norm_patchtokens"]
        else:
            cls_tok, patches = feats[:, 0], feats[:, 1:]
        _ = torch.cat([cls_tok, patches.mean(1), patches.max(1).values], dim=-1)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0 / n)
    return round(float(np.median(times)), 3)


# ---------------------------------------------------------------------------
# Publication-Grade Figures (3 figures)
# ---------------------------------------------------------------------------


def render_ndt_quartet_preview(
    probe_id: dict[str, Any],
    real_px: np.ndarray,
    real_manifest: dict[str, Any],
    out_png: Path,
) -> None:
    fams = ["Flange", "L-Bracket", "Enclosure", "Arch/Pipe", "Spur Gear", "Revolve", "Multi-Part"]
    ps = probe_id["states"]
    pq = probe_id["pixels"]

    proc_picks: list[int] = []
    for target_f in (2, 1, 5):
        for i in range(len(ps)):
            if int(round(ps[i, 0])) == target_f:
                proc_picks.append(i)
                break
    while len(proc_picks) < 3 and len(proc_picks) < len(ps):
        proc_picks.append(len(proc_picks))

    real_picks: list[int] = []
    pref_keys = ("01_steel_flange", "04_terracotta_mug", "06_beveled_enclosure", "pipe_tee", "chess_pawn")
    for k in pref_keys:
        for e in real_manifest["entries"]:
            if e["scale_mm"] > 50 and e["orientation"] == "upright_0" and k in e["filename"]:
                real_picks.append(int(e["index"]))
                break
        if len(real_picks) >= 3:
            break
    if len(real_picks) < 3:
        for e in real_manifest["entries"]:
            if int(e["index"]) not in real_picks:
                real_picks.append(int(e["index"]))
            if len(real_picks) >= 3:
                break

    rows = [("PROC", i) for i in proc_picks[:3]] + [("REAL", i) for i in real_picks[:3]]
    fig, axes = plt.subplots(len(rows), 4, figsize=(11.8, 15.8), dpi=150, facecolor="white")
    col_titles = [
        "View 0: Front-Left Iso\n(+35°, +30°, 10mm Grid)",
        "View 1: Back-Right Low\n(-145°, +12°, Overhangs)",
        "View 2: Underside\n(+40°, -35°, Plate Hidden)",
        "View 3: Pure-Geometry Slice\n(section_z: 3% / 25% / 65% H)",
    ]
    for r, (kind, idx) in enumerate(rows):
        if kind == "PROC":
            imgs = pq[idx]
            f = fams[int(round(ps[idx, 0])) % 7]
            pr = "PASS" if ps[idx, 1] > 0.5 else "FAIL"
            lbl = f"Proc: {f}\n({pr}, w={ps[idx,7]:.1f}mm)"
        else:
            imgs = real_px[idx]
            e = real_manifest["entries"][idx]
            pr = "PASS" if e["printable"] else "FAIL"
            fn = e["filename"].replace(".glb", "").replace(".stl", "")[:18]
            lbl = f"Real: {fn}\n({pr}, {e['scale_mm']:.0f}mm)"
        for c in range(4):
            ax = axes[r, c]
            ax.imshow(imgs[c])
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#cbd5e1")
                sp.set_linewidth(0.8)
            if r == 0:
                ax.set_title(col_titles[c], fontsize=9.8, fontweight="bold", pad=7)
            if c == 0:
                ax.set_ylabel(lbl, fontsize=8.8, fontweight="bold", labelpad=8)

    fig.suptitle(
        "Experiment 7b — Tight-Cropped 4-View Pure-Geometry NDT Quartet (10 mm Calibrated Grid, Zero Label Leakage)",
        fontsize=12.4,
        fontweight="bold",
        y=0.992,
    )
    plt.tight_layout(rect=[0.01, 0.0, 1.0, 0.980])
    fig.savefig(out_png, dpi=155)
    plt.close(fig)


def render_causal_equivariance_figure(results: dict[str, Any], out_png: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15.6, 10.2), dpi=165, facecolor="white")

    # (a) Patch-Token Spatial Coherence & Radial 2D FFT High-Freq/Low-Freq Ratio
    ax = axes[0, 0]
    ha = results["history"]["model_a_orbit"]
    hb = results["history"]["model_b_morph_patch"]
    xa = [h["step"] for h in ha]
    xb = [h["step"] for h in hb]
    ax.plot(xa, [h["patch_coherence"] for h in ha], "-s", color="#f97316", lw=2.2, ms=5.5, label="Model A (Static Orbit) — Coherence")
    ax.plot(xb, [h["patch_coherence"] for h in hb], "-o", color="#2563eb", lw=2.4, ms=6.0, label="Model B (Morph + Patch) — Coherence")
    ax.set_xlabel("Fresh Online Gradient Steps (0% repeat)", fontsize=9.5)
    ax.set_ylabel("Patch-Token Spatial Coherence (↑)", color="#1e3a8a", fontsize=9.5)
    ax.grid(alpha=0.25)

    ax2 = ax.twinx()
    ax2.plot(xa, [h["fft_hf_lf_ratio"] for h in ha], "--^", color="#fb923c", lw=1.7, ms=4.8, alpha=0.88, label="Model A — FFT High/Low Ratio")
    ax2.plot(xb, [h["fft_hf_lf_ratio"] for h in hb], "--d", color="#0ea5e9", lw=1.9, ms=5.0, alpha=0.92, label="Model B — FFT High/Low Ratio")
    ax2.set_ylabel("2D FFT High-Freq / Low-Freq Power Ratio", color="#0369a1", fontsize=9.5)
    # Add vertical headroom so legend never overlaps curves
    c_vals = [h["patch_coherence"] for h in ha] + [h["patch_coherence"] for h in hb]
    c_lo, c_hi = min(c_vals), max(c_vals)
    c_span = max(c_hi - c_lo, 0.05)
    ax.set_ylim(c_lo - 0.12 * c_span, c_hi + 0.36 * c_span)
    f_vals = [h["fft_hf_lf_ratio"] for h in ha] + [h["fft_hf_lf_ratio"] for h in hb]
    f_lo, f_hi = min(f_vals), max(f_vals)
    f_span = max(f_hi - f_lo, 0.05)
    ax2.set_ylim(f_lo - 0.12 * f_span, f_hi + 0.36 * f_span)
    ax.set_title("(a) Action-Equivariance Law: Spatial Token Coherence & Frequency Retention", fontsize=10.5, fontweight="bold", pad=8)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="upper center", ncol=2, framealpha=0.94)

    # Ordering of 5 models for panels (b), (c), (d)
    order = [
        ("raw_pixel_edge", "Raw Pixel\n+ Sobel", "#94a3b8"),
        ("untrained_vit", "Untrained\nViT-p8", "#64748b"),
        ("model_a_orbit", "Model A\nStatic Orbit", "#f97316"),
        ("model_b_morph_patch", "Model B\nMorph+Patch", "#2563eb"),
        ("dinov2_small", "Frozen\nDINOv2-S", "#059669"),
    ]
    present = [(k, lbl, col) for k, lbl, col in order if k in results["models"]]

    # (b) In-Distribution 7-Family DFM Mean AUROC & Metric R^2
    ax = axes[0, 1]
    xs = np.arange(len(present))
    w = 0.34
    id_auc = [results["models"][k]["primary"]["id_mean_auroc"] for k, _, _ in present]
    id_r2 = [max(0.0, results["models"][k]["primary"]["id_mean_cont_r2"]) for k, _, _ in present]
    b1 = ax.bar(xs - w / 2, id_auc, w, color=[c for _, _, c in present], alpha=0.92, label="ID 6-Check Mean AUROC")
    b2 = ax.bar(xs + w / 2, id_r2, w, color=[c for _, _, c in present], alpha=0.45, hatch="//", edgecolor="#1e293b", lw=0.7, label="ID 5-Metric Mean R²")
    for rect, v in zip(b1, id_auc):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    for rect, v in zip(b2, id_r2):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_ylim(0, 1.22)
    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for _, lbl, _ in present], fontsize=8.5)
    ax.set_ylabel("Score (Held-Out 500 Procedural Parts)", fontsize=9.5)
    ax.set_title("(b) In-Distribution 7-Family DFM AUROC & Metric R² (4-View NDT Quartet)", fontsize=10.5, fontweight="bold", pad=8)
    ax.legend(fontsize=8.2, loc="upper center", ncol=2, framealpha=0.94)
    ax.grid(axis="y", alpha=0.25)

    # (c) ZERO-SHOT UNSEEN REAL-STL DFM MEAN AUROC + 95% Bootstrap CIs & Paired P-Values
    ax = axes[1, 0]
    boot = results["bootstrap"]
    ood_auc = [results["models"][k]["primary"]["ood_mean_auroc"] for k, _, _ in present]
    err_lo = [max(0.0, ood_auc[i] - boot["mean_auroc_ci95"][k][0]) for i, (k, _, _) in enumerate(present)]
    err_hi = [max(0.0, boot["mean_auroc_ci95"][k][1] - ood_auc[i]) for i, (k, _, _) in enumerate(present)]
    bars = ax.bar(xs, ood_auc, 0.56, color=[c for _, _, c in present], alpha=0.92, yerr=[err_lo, err_hi], capsize=4.5, error_kw={"lw": 1.4, "ecolor": "#0f172a"})
    for rect, v, eh in zip(bars, ood_auc, err_hi):
        ax.text(rect.get_x() + rect.get_width() / 2, v + eh + 0.016, f"{v:.3f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
    ax.axhline(0.5, color="#64748b", ls=":", lw=1.0)

    # Annotate paired p-values cleanly in an upper-left summary box
    pt = boot.get("paired_tests_mean_auroc", {})
    p_lines = []
    for key, tag in [
        ("model_b_morph_patch_vs_model_a_orbit", "Model B vs Model A"),
        ("model_b_morph_patch_vs_untrained_vit", "Model B vs Untrained"),
        ("model_b_morph_patch_vs_dinov2_small", "Model B vs DINOv2-S"),
    ]:
        if key in pt:
            d = pt[key]["delta_mean"]
            pv = pt[key]["p_two_sided"]
            p_str = "p<0.002" if pv <= 0.0021 else f"p={pv:.3f}"
            p_lines.append(f"{tag}: Δ={d:+.3f} ({p_str})")
    if p_lines:
        ax.text(
            0.02, 0.96, "\n".join(p_lines),
            transform=ax.transAxes, va="top", ha="left", fontsize=7.8,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1", "alpha": 0.95},
        )
    ax.set_ylim(0.35, 1.08)
    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for _, lbl, _ in present], fontsize=8.5)
    ax.set_ylabel("Zero-Shot Mean AUROC (±95% Bootstrap CI)", fontsize=9.5)
    n_u = results["num_unique_real_meshes"]
    n_c = results["num_real_stl_configs"]
    ax.set_title(f"(c) Zero-Shot Unseen Real-STL DFM AUROC ({n_u} Meshes / {n_c} Print Configs)", fontsize=10.5, fontweight="bold", pad=8)
    ax.grid(axis="y", alpha=0.25)

    # (d) Real-STL Best-Orientation Picker Accuracy + Latency Comparison
    ax = axes[1, 1]
    or_acc = [results["models"][k]["primary"]["real_stl_orient_picker"]["acc_pct"] for k, _, _ in present]
    or_lo = [max(0.0, or_acc[i] - boot["orient_picker_ci95_pct"][k][0]) for i, (k, _, _) in enumerate(present)]
    or_hi = [max(0.0, boot["orient_picker_ci95_pct"][k][1] - or_acc[i]) for i, (k, _, _) in enumerate(present)]
    rand_pct = results["models"][present[0][0]]["primary"]["real_stl_orient_picker"]["random_baseline_pct"]
    bars = ax.bar(xs, or_acc, 0.54, color=[c for _, _, c in present], alpha=0.90, yerr=[or_lo, or_hi], capsize=4.0, error_kw={"lw": 1.3, "ecolor": "#0f172a"})
    ax.axhline(rand_pct, color="#dc2626", ls="--", lw=1.4, label=f"Random Orientation ({rand_pct:.1f}%)")
    for rect, v, eh, (k, _, _) in zip(bars, or_acc, or_hi, present):
        saved = results["models"][k]["primary"]["real_stl_orient_picker"]["overhang_saved_mm2_elig"]
        ax.text(rect.get_x() + rect.get_width() / 2, v + eh + 1.8, f"{v:.1f}%\n({saved:+.0f}mm²)", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_ylim(0, 118)
    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for _, lbl, _ in present], fontsize=8.5)
    ax.set_ylabel("Best-Orientation Picker Accuracy (%)", fontsize=9.5)
    lat = results["latency_ms_per_part"]
    lat_str = f"Model B: {lat['model_b_4view_gpu_ms']:.2f} ms/part"
    if lat.get("dinov2_s_4view_gpu_ms") is not None:
        lat_str += f" | DINOv2-S: {lat['dinov2_s_4view_gpu_ms']:.2f} ms"
    lat_str += f" | Rust audit_mesh CPU: {lat['forma_print_audit_cpu_ms']:.2f} ms"
    ax.set_title(f"(d) Real-STL Best-Orientation Picker & Speed\n[{lat_str}]", fontsize=9.8, fontweight="bold", pad=8)
    ax.legend(fontsize=8.2, loc="upper left", framealpha=0.92)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        f"Experiment 7b — Causal Proof of the Action-Equivariance Law & Zero-Shot Real-STL DFM Showdown ({results['hardware']['gpu_name']})",
        fontsize=13.0,
        fontweight="bold",
        y=0.992,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.968])
    fig.savefig(out_png, dpi=165)
    plt.close(fig)


def render_real_stl_showdown_gallery(
    real_px: np.ndarray,
    real_st: np.ndarray,
    real_manifest: dict[str, Any],
    hm_dir: Path,
    preds_by_model: dict[str, dict[str, np.ndarray]],
    out_png: Path,
) -> None:
    # Select 6 diverse real STLs that have heatmaps (mix of printable PASS and FAIL across meshes)
    cands = [e for e in real_manifest["entries"] if e.get("heatmap_png") and (hm_dir / e["heatmap_png"]).exists()]
    picks: list[dict[str, Any]] = []
    seen_files: set[str] = set()
    # First pick 3 PASS and 3 FAIL from distinct filenames
    for want_pass in (True, False):
        cnt = 0
        for e in cands:
            if bool(e["printable"]) == want_pass and e["filename"] not in seen_files:
                picks.append(e)
                seen_files.add(e["filename"])
                cnt += 1
                if cnt >= 3:
                    break
    for e in cands:
        if len(picks) >= 6:
            break
        if e["index"] not in {p["index"] for p in picks}:
            picks.append(e)
    picks = picks[:6]
    if not picks:
        return

    fig, axes = plt.subplots(
        len(picks), 5,
        figsize=(16.2, 2.85 * len(picks) + 1.1),
        dpi=150,
        facecolor="white",
        gridspec_kw={"width_ratios": [1, 1, 1, 1, 1.95]},
    )
    if len(picks) == 1:
        axes = axes[None, :]
    col_titles = [
        "View 0: Iso (+35°, +30°)",
        "View 2: Underside (-35°)",
        "View 3: section_z Slice",
        "True forma-print Heatmap",
        "Zero-Shot P(Printable)",
    ]
    for r, e in enumerate(picks):
        idx = int(e["index"])
        axes[r, 0].imshow(real_px[idx, 0])
        axes[r, 1].imshow(real_px[idx, 2])
        axes[r, 2].imshow(real_px[idx, 3])
        hm_img = np.array(Image.open(hm_dir / e["heatmap_png"]))
        axes[r, 3].imshow(hm_img)
        for c in range(4):
            axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
            if r == 0:
                axes[r, c].set_title(col_titles[c], fontsize=9.4, fontweight="bold", pad=6)

        # Panel 4: horizontal bar chart comparing Model A vs Model B vs DINOv2-S P(Printable) + true status
        ax = axes[r, 4]
        if r == 0:
            ax.set_title(col_titles[4], fontsize=9.4, fontweight="bold", pad=6)
        m_items = [
            ("model_a_orbit", "Model A (Orbit)", "#f97316"),
            ("model_b_morph_patch", "Model B (Morph+Patch)", "#2563eb"),
            ("dinov2_small", "DINOv2-Small", "#059669"),
        ]
        m_items = [it for it in m_items if it[0] in preds_by_model]
        ys = np.arange(len(m_items))
        probs = [float(preds_by_model[k]["printable"][idx]) for k, _, _ in m_items]
        ax.barh(ys, probs, height=0.55, color=[c for _, _, c in m_items], alpha=0.90)
        ax.axvline(0.5, color="#334155", ls="--", lw=1.0)
        for yi, pv in zip(ys, probs):
            ax.text(min(pv + 0.03, 0.84), yi, f"{pv:.2f}", va="center", ha="left", fontsize=8.2, fontweight="bold")
        ax.set_xlim(0, 1.08)
        ax.set_yticks(ys)
        ax.set_yticklabels([lbl for _, lbl, _ in m_items], fontsize=8.0)
        ax.invert_yaxis()
        gt_str = "TRUE: PASS" if e["printable"] else "TRUE: FAIL"
        gt_col = "#059669" if e["printable"] else "#dc2626"
        defects = []
        if e["overhang_flag"]: defects.append("OH")
        if e["bridge_flag"]: defects.append("BR")
        if e["thin_wall_flag"]: defects.append("TW")
        if e["bed_adhesion_flag"]: defects.append("BED")
        if e["floating_flag"]: defects.append("FLT")
        d_txt = ",".join(defects) if defects else "None"
        fn = e["filename"].replace(".glb", "").replace(".stl", "").replace(".obj", "")[:22]
        ax.set_xlabel(f"{fn} ({e['orientation']})\n{gt_str} | Defects: [{d_txt}]", fontsize=7.8, fontweight="bold", color=gt_col)
        ax.grid(axis="x", alpha=0.25)

    fig.suptitle(
        "Experiment 7b — Zero-Shot Unseen Real-STL DFM Showdown Gallery (NDT Quartet vs. Ground-Truth forma-print Oracle)",
        fontsize=12.4,
        fontweight="bold",
        y=0.992,
    )
    plt.tight_layout(rect=[0.01, 0.01, 0.985, 0.970])
    fig.savefig(out_png, dpi=155)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--forma-jepa-bin", type=str, required=True)
    p.add_argument("--real-mesh-dir", type=str, required=True)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=48)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--probe-tr-eps", type=int, default=2000)
    p.add_argument("--probe-id-eps", type=int, default=500)
    p.add_argument("--chunk-episodes", type=int, default=160)
    p.add_argument("--n-boot", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-dinov2", action="store_true")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)

    hw = detect_hardware()
    device = torch.device("cuda" if hw["device"] == "cuda" else "cpu")
    mp = VIT_TINY_P8
    tmp_wm = build_vit_tiny_p8_wm(action_dim=6, seed=args.seed)
    n_params_wm = sum(pp.numel() for pp in tmp_wm.parameters())
    n_params_enc = sum(pp.numel() for pp in tmp_wm.encoder.parameters())
    del tmp_wm

    print(
        f"[exp7b] Hardware: {hw['gpu_name']} ({hw['vram_gb']} GB) | Device: {device} | "
        f"ViT-Tiny-p8 (128px, p=8 -> 16x16=256 patches, D=192, L=8, H=6) | "
        f"Enc={n_params_enc/1e6:.2f}M, WM={n_params_wm/1e6:.2f}M",
        flush=True,
    )

    # 1. Generate fixed procedural NDT Quartet probe-train & held-out ID split + audit REAL unseen meshes!
    t_prep = time.perf_counter()
    print(f"[exp7b] Generating 4-View NDT Quartet splits: probe-train ({args.probe_tr_eps}) & ID-eval ({args.probe_id_eps})...", flush=True)
    probe_tr = generate_eval_quartet_split(args.forma_jepa_bin, args.probe_tr_eps, mp.img_size, seed=910_000, out_dir=out_dir / "tmp_probe_tr")
    probe_id = generate_eval_quartet_split(args.forma_jepa_bin, args.probe_id_eps, mp.img_size, seed=920_000, out_dir=out_dir / "tmp_probe_id")
    shutil.rmtree(out_dir / "tmp_probe_tr", ignore_errors=True)
    shutil.rmtree(out_dir / "tmp_probe_id", ignore_errors=True)

    # Small fixed validation clips for tracking rollout_mse & latent health during training
    val_n = min(48, max(8, args.probe_id_eps))
    val_orbit_px, val_orbit_ac = generate_val_clips(args.forma_jepa_bin, "orbit", val_n, mp.img_size, seed=930_000, out_dir=out_dir / "tmp_val_o")
    val_morph_px, val_morph_ac = generate_val_clips(args.forma_jepa_bin, "morph", val_n, mp.img_size, seed=940_000, out_dir=out_dir / "tmp_val_m")

    print(f"[exp7b] Auditing REAL unseen meshes in {args.real_mesh_dir} with audit-meshes-v2 (4-View NDT Quartet)...", flush=True)
    real_audit_dir = out_dir / "real_stl_audit_v2"
    subprocess.run(
        [
            args.forma_jepa_bin,
            "audit-meshes-v2",
            "--mesh-dir", args.real_mesh_dir,
            "--size", str(mp.img_size),
            "--out", str(real_audit_dir),
            "--save-heatmaps",
        ],
        check=True,
    )
    real_manifest = json.loads((real_audit_dir / "manifest.json").read_text())
    n_real = int(real_manifest["num_configs"])
    n_unique_meshes = int(real_manifest["num_unique_meshes"])
    real_px = np.fromfile(real_audit_dir / "pixels.bin", dtype=np.uint8).reshape(n_real, 4, mp.img_size, mp.img_size, 3)
    real_st = np.fromfile(real_audit_dir / "states.bin", dtype=np.float32).reshape(n_real, 18)
    print(
        f"[exp7b] Data ready in {time.perf_counter()-t_prep:.1f}s | ID printable={probe_id['meta']['printable_rate']*100:.1f}% "
        f"(mm/px={probe_id['meta']['mm_per_px_median']:.3f}) | "
        f"Real STLs={n_unique_meshes} unique meshes -> {n_real} configs (printable={(real_st[:,1]>0.5).mean()*100:.1f}%, "
        f"mm/px={real_manifest['mm_per_px_median']:.3f}, audit_mesh={real_manifest['audit_mesh_ms_median']:.2f}ms/part)",
        flush=True,
    )

    # Save NDT Quartet preview right away
    render_ndt_quartet_preview(probe_id, real_px, real_manifest, out_dir / "exp7b_ndt_quartet_preview.png")

    # 2. Controlled 2-Arm Training: Model A (Static Orbit) vs Model B (4D Geometry-Morph + Spatial Patch JEPA)
    probe_id_v0 = probe_id["pixels"][: min(64, len(probe_id["pixels"])), 0]

    print(f"\n[exp7b] === ARM A (Control): Static Orbit LeVJEPA 1.6 ({args.steps} steps, B={args.batch_size}, {args.steps*args.batch_size*4:,} fresh frames) ===", flush=True)
    model_a, hist_a, sec_a = train_arm(
        arm_name="ModelA-Orbit",
        mode="orbit",
        use_patch_jepa=False,
        bin_path=args.forma_jepa_bin,
        val_clips_px=val_orbit_px,
        val_clips_ac=val_orbit_ac,
        probe_id_view0=probe_id_v0,
        device=device,
        steps=args.steps,
        batch_size=args.batch_size,
        eval_every=args.eval_every,
        seed=args.seed,
        chunk_episodes=args.chunk_episodes,
    )
    torch.save({"state_dict": model_a.state_dict(), "preset": mp.__dict__, "history": hist_a}, ckpt_dir / "model_a_static_orbit.pt")

    print(f"\n[exp7b] === ARM B (Treatment): 4D Geometry-Morph + Spatial Patch JEPA ({args.steps} steps, B={args.batch_size}, {args.steps*args.batch_size*4:,} fresh frames) ===", flush=True)
    model_b, hist_b, sec_b = train_arm(
        arm_name="ModelB-Morph",
        mode="morph",
        use_patch_jepa=True,
        bin_path=args.forma_jepa_bin,
        val_clips_px=val_morph_px,
        val_clips_ac=val_morph_ac,
        probe_id_view0=probe_id_v0,
        device=device,
        steps=args.steps,
        batch_size=args.batch_size,
        eval_every=args.eval_every,
        seed=args.seed,
        chunk_episodes=args.chunk_episodes,
    )
    torch.save({"state_dict": model_b.state_dict(), "preset": mp.__dict__, "history": hist_b}, ckpt_dir / "model_b_morph_patch.pt")

    # 3. Extract Frozen Representations for All 5 Models & Benchmark Latency
    print("\n[exp7b] Extracting frozen 4-View NDT Quartet features across all 5 showdown models...", flush=True)
    untrained_wm = build_vit_tiny_p8_wm(action_dim=6, seed=args.seed).to(device)

    lat_model_b = benchmark_vit_4view_ms(model_b, real_px, device)
    lat_dinov2: float | None = None
    dinov2_src: str | None = None

    # Dict of model_key -> {pool_mode -> (X_tr, X_id, X_oo)}
    feature_bank: dict[str, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}

    # Baseline 0: Raw Pixel + Sobel Edge
    feature_bank["raw_pixel_edge"] = {
        "primary": (
            extract_raw_pixel_edge_features(probe_tr["pixels"]),
            extract_raw_pixel_edge_features(probe_id["pixels"]),
            extract_raw_pixel_edge_features(real_px),
        )
    }

    # ViT models: Untrained, Model A, Model B
    for mkey, wm_m in [
        ("untrained_vit", untrained_wm),
        ("model_a_orbit", model_a),
        ("model_b_morph_patch", model_b),
    ]:
        f_tr = extract_vit_quartet_features(wm_m, probe_tr["pixels"], device)
        f_id = extract_vit_quartet_features(wm_m, probe_id["pixels"], device)
        f_oo = extract_vit_quartet_features(wm_m, real_px, device)
        feature_bank[mkey] = {
            "global_only": (f_tr["global_only"], f_id["global_only"], f_oo["global_only"]),
            "patch_mean_max": (f_tr["patch_mean_max"], f_id["patch_mean_max"], f_oo["patch_mean_max"]),
            "3view_3d_pmm": (f_tr["3view_3d_pmm"], f_id["3view_3d_pmm"], f_oo["3view_3d_pmm"]),
        }

    # External Baseline: Frozen DINOv2-Small
    if not args.skip_dinov2:
        try:
            dino_bb, dinov2_src = load_dinov2_small(device)
            lat_dinov2 = benchmark_dinov2_4view_ms(dino_bb, real_px, device, img_size=224)
            f_tr = extract_dinov2_quartet_features(dino_bb, probe_tr["pixels"], device, img_size=224)
            f_id = extract_dinov2_quartet_features(dino_bb, probe_id["pixels"], device, img_size=224)
            f_oo = extract_dinov2_quartet_features(dino_bb, real_px, device, img_size=224)
            feature_bank["dinov2_small"] = {
                "global_only": (f_tr["global_only"], f_id["global_only"], f_oo["global_only"]),
                "patch_mean_max": (f_tr["patch_mean_max"], f_id["patch_mean_max"], f_oo["patch_mean_max"]),
                "3view_3d_pmm": (f_tr["3view_3d_pmm"], f_id["3view_3d_pmm"], f_oo["3view_3d_pmm"]),
            }
            print(f"[exp7b] Loaded DINOv2-Small ({dinov2_src}) | 4-view GPU latency: {lat_dinov2:.3f} ms/part", flush=True)
            del dino_bb
            if device.type == "cuda":
                torch.cuda.empty_cache()
        except Exception as exc:
            print(f"[warn] DINOv2-Small evaluation skipped due to load error: {exc}", flush=True)

    print(
        f"[exp7b] Latency: Model B 4-view GPU={lat_model_b:.3f} ms/part | "
        f"DINOv2-S={lat_dinov2} ms/part | Rust forma_print::audit_mesh CPU={real_manifest['audit_mesh_ms_median']:.2f} ms/part",
        flush=True,
    )

    # 4. Train Probes STRICTLY on Procedural 7-Family Train Split -> Eval ID & ZERO-SHOT Real STLs
    dfm_checks = [
        ("printable", 1),
        ("overhangs", 2),
        ("bridges", 3),
        ("thin_wall", 4),
        ("bed_adhesion", 5),
        ("floating_islands", 6),
    ]
    cont_targets = [
        ("min_wall_mm", 7),
        ("overhang_area_mm2", 8),
        ("bed_contact_mm2", 10),
        ("volume_cm3", 13),
        ("print_time_min", 15),
    ]
    ood_active = [k for k, col in dfm_checks if len(np.unique((real_st[:, col] > 0.5).astype(int))) >= 2]
    y_ood_by_check = {k: (real_st[:, col] > 0.5).astype(np.int64) for k, col in dfm_checks}

    results: dict[str, Any] = {
        "hardware": hw,
        "model_preset": mp.__dict__,
        "n_params_enc": n_params_enc,
        "n_params_wm": n_params_wm,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "fresh_frames_per_arm": args.steps * args.batch_size * 4,
        "train_sec": {"model_a_orbit": round(sec_a, 1), "model_b_morph_patch": round(sec_b, 1)},
        "dinov2_source": dinov2_src,
        "num_unique_real_meshes": n_unique_meshes,
        "num_real_stl_configs": n_real,
        "ood_active_checks": ood_active,
        "latency_ms_per_part": {
            "model_b_4view_gpu_ms": lat_model_b,
            "dinov2_s_4view_gpu_ms": lat_dinov2,
            "forma_print_audit_cpu_ms": real_manifest["audit_mesh_ms_median"],
            "speedup_vs_audit_cpu": round(real_manifest["audit_mesh_ms_median"] / max(lat_model_b, 1e-4), 1),
        },
        "history": {"model_a_orbit": hist_a, "model_b_morph_patch": hist_b},
        "models": {},
    }

    primary_preds_ood: dict[str, dict[str, np.ndarray]] = {}

    for mkey, pools in feature_bank.items():
        m_out: dict[str, Any] = {}
        primary_pool_name = "patch_mean_max" if "patch_mean_max" in pools else "primary"

        for pname, (X_tr, X_id, X_oo) in pools.items():
            bin_res: dict[str, Any] = {}
            p_ood_map: dict[str, np.ndarray] = {}
            for cname, col in dfm_checks:
                y_tr = (probe_tr["states"][:, col] > 0.5).astype(np.int64)
                y_id = (probe_id["states"][:, col] > 0.5).astype(np.int64)
                y_oo = y_ood_by_check[cname]
                lin = fit_and_eval_binary_head(X_tr, y_tr, X_id, y_id, X_oo, y_oo, use_mlp=False, device=device)
                mlp = fit_and_eval_binary_head(X_tr, y_tr, X_id, y_id, X_oo, y_oo, use_mlp=True, device=device)
                # Use MLP head as primary score (and also log linear!)
                p_ood_map[cname] = mlp["p_ood"]
                bin_res[cname] = {
                    "id_lin_auroc": round(lin["id"]["auroc"], 4),
                    "id_mlp_auroc": round(mlp["id"]["auroc"], 4),
                    "id_mlp_f1": round(mlp["id"]["macro_f1"], 4),
                    "ood_lin_auroc": round(lin["ood_real_stl"]["auroc"], 4),
                    "ood_mlp_auroc": round(mlp["ood_real_stl"]["auroc"], 4),
                    "ood_mlp_f1": round(mlp["ood_real_stl"]["macro_f1"], 4),
                }

            cont_res: dict[str, Any] = {}
            for cname, col in cont_targets:
                r_id = ridge_probe_metrics(X_tr, probe_tr["states"][:, col], X_id, probe_id["states"][:, col])
                r_oo = ridge_probe_metrics(X_tr, probe_tr["states"][:, col], X_oo, real_st[:, col])
                cont_res[cname] = {
                    "id_r2": round(r_id["r2"], 4),
                    "id_mae": round(r_id["mae"], 4),
                    "ood_r2": round(r_oo["r2"], 4),
                    "ood_mae": round(r_oo["mae"], 4),
                }

            # Probe continuous 4D CAD morph parameters p0..p3 on ID split
            p4_r2 = []
            for pk in range(4):
                rp = ridge_probe_metrics(X_tr, probe_tr["params"][:, pk], X_id, probe_id["params"][:, pk])
                p4_r2.append(round(rp["r2"], 4))

            fam_clf = linear_cls_probe_metrics(
                X_tr,
                np.rint(probe_tr["states"][:, 0]).astype(np.int64),
                X_id,
                np.rint(probe_id["states"][:, 0]).astype(np.int64),
                num_classes=7,
            )

            orient_res = eval_orientation_picker(p_ood_map["printable"], real_st, real_manifest["entries"])
            orient_res_clean = {k: v for k, v in orient_res.items() if k != "per_group_hits"}

            id_mean_auroc = float(np.mean([bin_res[k]["id_mlp_auroc"] for k, _ in dfm_checks]))
            id_mean_lin = float(np.mean([bin_res[k]["id_lin_auroc"] for k, _ in dfm_checks]))
            ood_mean_auroc = float(np.mean([bin_res[k]["ood_mlp_auroc"] for k in ood_active])) if ood_active else 0.5
            ood_mean_lin = float(np.mean([bin_res[k]["ood_lin_auroc"] for k in ood_active])) if ood_active else 0.5
            id_mean_r2 = float(np.mean([cont_res[k]["id_r2"] for k, _ in cont_targets]))

            pool_summary = {
                "feat_dim": int(X_tr.shape[1]),
                "binary_dfm": bin_res,
                "continuous_stats": cont_res,
                "param_4d_r2": {"p0_scale": p4_r2[0], "p1_wall": p4_r2[1], "p2_defect": p4_r2[2], "p3_height": p4_r2[3], "mean": round(float(np.mean(p4_r2)), 4)},
                "family_7way_acc": round(fam_clf["acc"] * 100.0, 1),
                "id_mean_auroc": round(id_mean_auroc, 4),
                "id_mean_lin_auroc": round(id_mean_lin, 4),
                "id_mean_cont_r2": round(id_mean_r2, 4),
                "ood_mean_auroc": round(ood_mean_auroc, 4),
                "ood_mean_lin_auroc": round(ood_mean_lin, 4),
                "real_stl_orient_picker": orient_res_clean,
            }
            m_out[pname] = pool_summary
            if pname == primary_pool_name:
                m_out["primary"] = pool_summary
                primary_preds_ood[mkey] = p_ood_map

            print(
                f"  [{mkey:19s} | {pname:14s}] ID AUC={id_mean_auroc:.3f} (lin={id_mean_lin:.3f}, R2={id_mean_r2:.3f}, 4D-p={np.mean(p4_r2):.3f}) | "
                f"REAL-STL AUC={ood_mean_auroc:.3f} (lin={ood_mean_lin:.3f} | Pr={bin_res['printable']['ood_mlp_auroc']:.3f} "
                f"OH={bin_res['overhangs']['ood_mlp_auroc']:.3f} Br={bin_res['bridges']['ood_mlp_auroc']:.3f} "
                f"TW={bin_res['thin_wall']['ood_mlp_auroc']:.3f} Bed={bin_res['bed_adhesion']['ood_mlp_auroc']:.3f}) | "
                f"Orient={orient_res_clean['acc_pct']:5.1f}% ({orient_res_clean['overhang_saved_mm2_elig']:+.1f}mm²)",
                flush=True,
            )
        results["models"][mkey] = m_out

    # 5. Paired Bootstrap 95% CIs + P-Values on Zero-Shot Real-STL Benchmark
    print(f"\n[exp7b] Computing {args.n_boot}-resample paired bootstrap 95% CIs and p-values...", flush=True)
    boot_res = bootstrap_ood_stats(
        primary_preds_ood,
        y_ood_by_check,
        ood_active,
        real_st,
        real_manifest["entries"],
        n_boot=args.n_boot,
        seed=2026,
    )
    results["bootstrap"] = boot_res
    for comp, stats in boot_res["paired_tests_mean_auroc"].items():
        print(f"  [Paired Bootstrap AUROC] {comp}: delta={stats['delta_mean']:+.4f} CI=[{stats['ci95_lo']:+.4f}, {stats['ci95_hi']:+.4f}] p={stats['p_two_sided']:.5f}", flush=True)
    for comp, stats in boot_res["paired_tests_orient_picker"].items():
        print(f"  [Paired Bootstrap Orient] {comp}: delta={stats['delta_mean']:+.2f}% CI=[{stats['ci95_lo']:+.1f}, {stats['ci95_hi']:+.1f}] p={stats['p_two_sided']:.5f}", flush=True)

    # Save complete JSON report
    (out_dir / "exp7b_equivariance_showdown.json").write_text(json.dumps(results, indent=2))

    # 6. Render Publication-Grade Figures
    render_causal_equivariance_figure(results, out_dir / "exp7b_causal_equivariance_law.png")
    render_real_stl_showdown_gallery(
        real_px,
        real_st,
        real_manifest,
        real_audit_dir / "heatmaps",
        primary_preds_ood,
        out_dir / "exp7b_real_stl_showdown_gallery.png",
    )
    print(f"\n[exp7b] Finished! Saved JSON + 3 figures to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
