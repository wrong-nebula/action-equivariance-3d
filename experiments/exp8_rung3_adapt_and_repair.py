"""Experiment 8 (Rung 3): Forma-Adapted DINOv2-JEPA + Distilled Student
+ Autonomous 12-Pose Real-STL Print-Orientation & Closed-Loop CAD Auto-Repair.

Stages:
  1. Model C (DINOv2-Forma-JEPA): Self-supervised CAD action-equivariance adaptation
     of pretrained dinov2_vits14 (freeze lower 8 blocks, unfreeze top 4 blocks + norm)
     with 6D action-conditioned JEPA dynamics + SIGReg + anchor loss (ZERO DFM labels).
  2. Model D (Forma-DFM-Tiny): Self-supervised CLS + 16x16 spatial patch
     distillation from DINOv2-Forma-JEPA into ViT-Tiny-p8 (224px, initialized
     from Exp 7b Model B) on fresh 4-View NDT Quartet streams (ZERO DFM labels).
  3. Zero-Shot Real-STL Red-Team Showdown at 224px (~0.33 mm/px) using CV-tuned
     L2-regularized Logistic/Ridge linear probes trained strictly on procedural parts,
     comparing Exp 7b Model B, Frozen DINOv2-S, DINOv2-Forma-JEPA, and Forma-DFM-Tiny
     with 500-resample paired bootstrap 95% CIs & p-values + fp32/fp16 latency benchmarks.
  4. Rung 3A — Autonomous 12-Pose Real-STL Print-Orientation Optimizer (outside judge:
     forma_print::audit_mesh) on ~88 unseen real STLs x 12 poses = ~1,056 poses.
  5. Rung 3B — Closed-Loop Autonomous Visual-Critic CAD Auto-Repair (FAIL -> PASS)
     on 35 held-out failing procedural CAD parts across all 7 families (zero oracle
     inside the 5x12 CEM/coordinate loop; exact forma_print outside judge).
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
for _p in (str(EXP_DIR), str(COLAB_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("MPLCONFIGDIR", str(EXP_DIR / ".mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from cleanjepa import JEPAWorldModel, SIGReg, ViTEncoder
from cleanjepa.accel import IMAGENET_MEAN, IMAGENET_STD
from cleanjepa.utils import eval_mode
from eval_4_directions import binary_auroc, binary_pr_auc
from exp7b_equivariance_showdown import (
    AsyncMultiFamV2Stream,
    VIT_TINY_P8,
    build_vit_tiny_p8_wm,
    compute_binary_metrics,
    eval_orientation_picker,
    generate_eval_quartet_split,
    generate_val_clips,
    load_dinov2_small,
    norm_u8_chw,
)
from presets import detect_hardware
from scale_trainer import make_warmup_cosine_lambda, split_muon_adamw_params
from train_utils import Muon, ridge_probe_metrics


DFM_CHECKS = [
    ("printable", 1),
    ("overhangs", 2),
    ("bridges", 3),
    ("thin_wall", 4),
    ("bed_adhesion", 5),
    ("floating_islands", 6),
]

CONT_TARGETS = [
    ("min_wall_mm", 7),
    ("overhang_area_mm2", 8),
    ("bed_contact_mm2", 10),
    ("volume_cm3", 13),
    ("print_time_min", 15),
]

FAMILY_NAMES = [
    "Flange",
    "L-Bracket",
    "Enclosure",
    "Arch/Pipe",
    "Spur Gear",
    "Revolve",
    "Multi-Part",
]


# ---------------------------------------------------------------------------
# DINOv2 Helpers (supports both torch.hub dinov2 and timm + tiny smoke stub)
# ---------------------------------------------------------------------------


class TinySmokeDino(nn.Module):
    """Lightweight DINOv2-compatible 12-block ViT stub used ONLY in --smoke-test mode."""

    def __init__(self, embed_dim: int = 384, depth: int = 12, heads: int = 6):
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_embed = nn.Conv2d(3, embed_dim, kernel_size=14, stride=14)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.randn(1, 257, embed_dim) * 0.02)
        self.blocks = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=embed_dim,
                    nhead=heads,
                    dim_feedforward=embed_dim * 2,
                    dropout=0.0,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim)

    def prepare_tokens_with_masks(self, x: torch.Tensor, masks: Any = None) -> torch.Tensor:
        b = x.size(0)
        tok = self.patch_embed(x).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(b, -1, -1)
        return torch.cat([cls, tok], dim=1) + self.pos_embed

    def forward_features(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.prepare_tokens_with_masks(x)
        for blk in self.blocks:
            h = blk(h)
        h = self.norm(h)
        return {"x_norm_clstoken": h[:, 0], "x_norm_patchtokens": h[:, 1:]}


def dino_forward_cls_patches(backbone: nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Run DINOv2 backbone and return (cls_tok [B, D], patch_toks [B, P, D])."""
    feats = backbone.forward_features(x)
    if isinstance(feats, dict):
        return feats["x_norm_clstoken"], feats["x_norm_patchtokens"]
    # timm fallback: token 0 is CLS, remaining tokens are spatial patches (skip any prefix regs if present)
    n_prefix = getattr(backbone, "num_prefix_tokens", 1)
    return feats[:, 0], feats[:, n_prefix:]


def dino_forward_lower_blocks(backbone: nn.Module, x: torch.Tensor, split_idx: int = 8) -> torch.Tensor | None:
    """Compute intermediate tokens after blocks[0..split_idx-1]. Returns None if layout unsupported."""
    if hasattr(backbone, "prepare_tokens_with_masks") and hasattr(backbone, "blocks"):
        h = backbone.prepare_tokens_with_masks(x, None)
        for blk in backbone.blocks[:split_idx]:
            h = blk(h)
        return h
    if hasattr(backbone, "patch_embed") and hasattr(backbone, "_pos_embed") and hasattr(backbone, "blocks"):
        h = backbone.patch_embed(x)
        h = backbone._pos_embed(h)
        if hasattr(backbone, "patch_drop"):
            h = backbone.patch_drop(h)
        if hasattr(backbone, "norm_pre"):
            h = backbone.norm_pre(h)
        for blk in backbone.blocks[:split_idx]:
            h = blk(h)
        return h
    return None


def dino_forward_upper_blocks(backbone: nn.Module, h: torch.Tensor, split_idx: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
    """Run blocks[split_idx..] + norm and split into (cls_tok, patch_toks)."""
    for blk in backbone.blocks[split_idx:]:
        h = blk(h)
    h = backbone.norm(h)
    n_prefix = getattr(backbone, "num_prefix_tokens", 1)
    return h[:, 0], h[:, n_prefix:]


def verify_dino_split_parity(backbone: nn.Module, device: torch.device, split_idx: int = 8) -> bool:
    """Verify split lower/upper block execution matches forward_features exactly."""
    try:
        backbone.eval()
        with torch.no_grad():
            dummy = torch.randn(2, 3, 224, 224, device=device)
            c_full, p_full = dino_forward_cls_patches(backbone, dummy)
            h_mid = dino_forward_lower_blocks(backbone, dummy, split_idx=split_idx)
            if h_mid is None:
                return False
            c_sp, p_sp = dino_forward_upper_blocks(backbone, h_mid, split_idx=split_idx)
            ok_c = torch.allclose(c_full.float(), c_sp.float(), atol=1e-4, rtol=1e-3)
            ok_p = torch.allclose(p_full.float(), p_sp.float(), atol=1e-4, rtol=1e-3)
            return bool(ok_c and ok_p)
    except Exception:
        return False


def resize_bchw(x: torch.Tensor, size: int) -> torch.Tensor:
    if x.shape[-1] == size and x.shape[-2] == size:
        return x
    return F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)


# ---------------------------------------------------------------------------
# Stage 1: Model C — DINOv2-Forma-JEPA (Self-Supervised CAD Action-Equivariance)
# ---------------------------------------------------------------------------


class DinoActionJEPAPredictor(nn.Module):
    """Lightweight 6D action-conditioned JEPA dynamics predictor for DINOv2 CLS + patches."""

    def __init__(self, embed_dim: int = 384, action_dim: int = 6, depth: int = 2, heads: int = 6, history: int = 3):
        super().__init__()
        self.embed_dim = embed_dim
        self.action_dim = action_dim
        self.act_enc = nn.Sequential(
            nn.Linear(action_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.time_pos = nn.Parameter(torch.randn(1, history, embed_dim) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=heads,
            dim_feedforward=embed_dim * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.cls_pred = nn.TransformerEncoder(layer, num_layers=depth)
        self.cls_head = nn.Sequential(nn.LayerNorm(embed_dim), nn.Linear(embed_dim, embed_dim))

        # Lightweight FiLM-modulated patch dynamics head (makes spatial patches action-equivariant!)
        self.patch_film = nn.Sequential(
            nn.Linear(action_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim * 2),
        )
        self.patch_mlp = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def predict_cls(self, z_cls: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """z_cls: (B, T_in, D), actions: (B, T_in, 6) -> predicted next CLS (B, T_in, D)."""
        t_len = z_cls.size(1)
        h = z_cls + self.act_enc(actions) + self.time_pos[:, :t_len]
        causal_mask = torch.triu(
            torch.ones(t_len, t_len, device=z_cls.device, dtype=torch.bool),
            diagonal=1,
        )
        out = self.cls_pred(h, mask=causal_mask)
        return z_cls + self.cls_head(out)

    def predict_patches(self, z_pat: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """z_pat: (B, T_in, P, D), actions: (B, T_in, 6) -> predicted next patches (B, T_in, P, D)."""
        gamma_beta = self.patch_film(actions)  # (B, T_in, 2*D)
        gamma, beta = gamma_beta.chunk(2, dim=-1)
        h = z_pat * (1.0 + 0.1 * gamma.unsqueeze(2)) + 0.1 * beta.unsqueeze(2)
        return z_pat + self.patch_mlp(h)


@torch.no_grad()
def compute_patch_coherence_from_tokens(toks: torch.Tensor) -> dict[str, float]:
    """toks: (N, P, D) float32 CPU tensor."""
    N, P, D = toks.shape
    G = int(round(math.sqrt(P)))
    t_norm = F.normalize(toks, dim=-1)
    sim_all = torch.bmm(t_norm, t_norm.transpose(1, 2))
    eye = torch.eye(P, dtype=torch.bool).unsqueeze(0)
    all_pair_mean = sim_all.masked_fill(eye, 0.0).sum(dim=(1, 2)) / max(P * (P - 1), 1)
    grid_t = t_norm.reshape(N, G, G, D)
    h_sim = (grid_t[:, :, :-1] * grid_t[:, :, 1:]).sum(dim=-1).mean(dim=(1, 2))
    v_sim = (grid_t[:, :-1, :] * grid_t[:, 1:, :]).sum(dim=-1).mean(dim=(1, 2))
    coherence = float((0.5 * (h_sim + v_sim) - all_pair_mean).mean().item())
    patch_std = float(toks.std(dim=1).mean().item())
    return {"patch_coherence": round(coherence, 4), "patch_spatial_std": round(patch_std, 4)}


@torch.no_grad()
def eval_dino_adapt_val(
    dino_adapt: nn.Module,
    dino_ref: nn.Module,
    predictor: DinoActionJEPAPredictor,
    val_px_u8: np.ndarray,
    val_ac_np: np.ndarray,
    device: torch.device,
    use_split: bool,
) -> dict[str, float]:
    dino_adapt.eval()
    dino_ref.eval()
    predictor.eval()
    B, T, H, W, C = val_px_u8.shape
    x = norm_u8_chw(val_px_u8.reshape(B * T, H, W, C), device)
    x224 = resize_bchw(x, 224)
    ac = torch.from_numpy(val_ac_np).float().to(device)
    use_amp = device.type == "cuda"

    cls_a_list, pat_a_list, pat_r_list = [], [], []
    bs = 32
    for i in range(0, len(x224), bs):
        xb = x224[i : i + bs]
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            if use_split:
                h8 = dino_forward_lower_blocks(dino_ref, xb, split_idx=8)
                assert h8 is not None
                _, pr = dino_forward_upper_blocks(dino_ref, h8, split_idx=8)
                ca, pa = dino_forward_upper_blocks(dino_adapt, h8, split_idx=8)
            else:
                _, pr = dino_forward_cls_patches(dino_ref, xb)
                ca, pa = dino_forward_cls_patches(dino_adapt, xb)
        cls_a_list.append(ca.float())
        pat_a_list.append(pa.float())
        pat_r_list.append(pr.float())

    cls_a = torch.cat(cls_a_list, dim=0).reshape(B, T, -1)
    pat_a = torch.cat(pat_a_list, dim=0).reshape(B, T, -1, cls_a.size(-1))
    pat_r = torch.cat(pat_r_list, dim=0).reshape(B, T, -1, cls_a.size(-1))

    # 1-step rollout MSE in normalized CLS space
    cls_n = F.layer_norm(cls_a, (cls_a.size(-1),))
    pred_cls = predictor.predict_cls(cls_n[:, :3], ac[:, :3])
    rmse1 = float(F.mse_loss(pred_cls[:, 0], cls_n[:, 1]).item())
    rmse_all = float(F.mse_loss(pred_cls, cls_n[:, 1:4]).item())
    anchor_cos = float(F.cosine_similarity(pat_a, pat_r, dim=-1).mean().item())
    sp = compute_patch_coherence_from_tokens(pat_a[:, 0].cpu())
    emb_std = float(cls_a.std(dim=(0, 1)).mean().item())
    return {
        "rollout_mse_1": round(rmse1, 4),
        "rollout_mse_all": round(rmse_all, 4),
        "anchor_cos": round(anchor_cos, 4),
        "emb_std": round(emb_std, 4),
        **sp,
    }


def train_model_c_dinov2_forma_jepa(
    dino_ref: nn.Module,
    bin_path: str | Path,
    val_morph_px: np.ndarray,
    val_morph_ac: np.ndarray,
    device: torch.device,
    steps: int = 450,
    batch_size: int = 32,
    render_size: int = 168,
    eval_every: int = 75,
    chunk_episodes: int = 128,
    seed: int = 42,
) -> tuple[nn.Module, DinoActionJEPAPredictor, list[dict[str, Any]], float]:
    """Train Model C (DINOv2-Forma-JEPA) 100% self-supervised on 4D Geometry-Morph streams."""
    torch.manual_seed(seed)
    dino_adapt = copy.deepcopy(dino_ref).to(device)
    for p in dino_adapt.parameters():
        p.requires_grad_(False)

    # Unfreeze ONLY top 4 blocks (blocks.8..11) + norm
    unfrozen_params: list[nn.Parameter] = []
    for blk in dino_adapt.blocks[8:]:
        for p in blk.parameters():
            p.requires_grad_(True)
            unfrozen_params.append(p)
    for p in dino_adapt.norm.parameters():
        p.requires_grad_(True)
        unfrozen_params.append(p)

    n_total = sum(p.numel() for p in dino_adapt.parameters())
    n_unfrozen = sum(p.numel() for p in unfrozen_params)
    embed_dim = int(dino_adapt.norm.normalized_shape[0])

    use_split = verify_dino_split_parity(dino_ref, device, split_idx=8)
    print(
        f"[ModelC-DINOv2-Forma-JEPA] Total={n_total/1e6:.2f}M, Unfrozen(blocks.8..11+norm)={n_unfrozen/1e6:.2f}M "
        f"({100.0*n_unfrozen/n_total:.1f}%), shared_lower8_opt={use_split}",
        flush=True,
    )

    predictor = DinoActionJEPAPredictor(embed_dim=embed_dim, action_dim=6, depth=2, heads=6, history=3).to(device)
    sigreg = SIGReg(num_proj=512).to(device)

    optimizer = torch.optim.AdamW(
        [
            {"params": unfrozen_params, "lr": 2.0e-4, "weight_decay": 1.0e-2},
            {"params": list(predictor.parameters()), "lr": 1.0e-3, "weight_decay": 1.0e-4},
        ]
    )
    warmup = max(1, int(0.08 * steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=make_warmup_cosine_lambda(warmup, steps))
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    v0 = eval_dino_adapt_val(dino_adapt, dino_ref, predictor, val_morph_px, val_morph_ac, device, use_split)
    history: list[dict[str, Any]] = [
        {
            "step": 0,
            "fresh_frames": 0,
            "loss": None,
            "dyn_loss": None,
            "reg_loss": None,
            "anchor_loss": None,
            **v0,
            "ms_per_step": None,
            "rust_fps": None,
        }
    ]
    print(
        f"[ModelC st    0/{steps}] init | rMSE1={v0['rollout_mse_1']:.4f} coh={v0['patch_coherence']:+.4f} "
        f"anchor_cos={v0['anchor_cos']:.4f} std={v0['emb_std']:.3f}",
        flush=True,
    )

    t0 = time.perf_counter()
    step_ms: list[float] = []
    r_tot, r_dyn, r_reg, r_anc = [], [], [], []
    all_trainable = unfrozen_params + list(predictor.parameters())

    with AsyncMultiFamV2Stream(
        bin_path,
        mode="morph",
        img_size=render_size,
        clip_steps=4,
        chunk_episodes=chunk_episodes,
        seed_base=810_000,
    ) as stream:
        for step in range(1, steps + 1):
            dino_adapt.eval()
            for blk in dino_adapt.blocks[8:]:
                blk.train()
            dino_adapt.norm.train()
            predictor.train()

            ts0 = time.perf_counter()
            px_np, ac_np = stream.next_batch(batch_size)
            B, T, H, W, C = px_np.shape
            x = norm_u8_chw(px_np.reshape(B * T, H, W, C), device)
            x224 = resize_bchw(x, 224)
            ac = torch.from_numpy(ac_np).float().to(device, non_blocking=(device.type == "cuda"))

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                if use_split:
                    with torch.no_grad():
                        h8 = dino_forward_lower_blocks(dino_ref, x224, split_idx=8)
                        assert h8 is not None
                        ref_cls, ref_pat = dino_forward_upper_blocks(dino_ref, h8, split_idx=8)
                    ad_cls, ad_pat = dino_forward_upper_blocks(dino_adapt, h8.detach(), split_idx=8)
                else:
                    with torch.no_grad():
                        ref_cls, ref_pat = dino_forward_cls_patches(dino_ref, x224)
                    ad_cls, ad_pat = dino_forward_cls_patches(dino_adapt, x224)

            # All dynamics, SIGReg, and anchor losses strictly in fp32
            cls_seq = ad_cls.float().reshape(B, T, embed_dim)
            pat_seq = ad_pat.float().reshape(B, T, -1, embed_dim)
            ref_cls_seq = ref_cls.float().detach().reshape(B, T, embed_dim)
            ref_pat_seq = ref_pat.float().detach().reshape(B, T, -1, embed_dim)

            cls_n = F.layer_norm(cls_seq, (embed_dim,))
            pat_n = F.layer_norm(pat_seq, (embed_dim,))

            pred_cls = predictor.predict_cls(cls_n[:, :3], ac[:, :3])
            dyn_cls = F.mse_loss(pred_cls, cls_n[:, 1:4])

            pred_pat = predictor.predict_patches(pat_n[:, :3], ac[:, :3])
            dyn_pat = F.mse_loss(pred_pat, pat_n[:, 1:4])
            dyn_loss = dyn_cls + 0.5 * dyn_pat

            reg_out = sigreg(cls_n)
            reg_loss = reg_out[0] if isinstance(reg_out, tuple) else reg_out

            anc_pat = (1.0 - F.cosine_similarity(pat_seq, ref_pat_seq, dim=-1)).mean()
            anc_cls = (1.0 - F.cosine_similarity(cls_seq, ref_cls_seq, dim=-1)).mean()
            anchor_loss = 0.85 * anc_pat + 0.15 * anc_cls

            loss = dyn_loss + 0.06 * reg_loss + 0.25 * anchor_loss

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(all_trainable, 1.5)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            if device.type == "cuda":
                torch.cuda.synchronize()
            step_ms.append((time.perf_counter() - ts0) * 1000.0)
            r_tot.append(float(loss.detach()))
            r_dyn.append(float(dyn_loss.detach()))
            r_reg.append(float(reg_loss.detach()))
            r_anc.append(float(anchor_loss.detach()))

            if step % eval_every == 0 or step == steps:
                vm = eval_dino_adapt_val(dino_adapt, dino_ref, predictor, val_morph_px, val_morph_ac, device, use_split)
                row = {
                    "step": step,
                    "fresh_frames": step * batch_size * 4,
                    "loss": round(float(np.mean(r_tot)), 4),
                    "dyn_loss": round(float(np.mean(r_dyn)), 4),
                    "reg_loss": round(float(np.mean(r_reg)), 4),
                    "anchor_loss": round(float(np.mean(r_anc)), 4),
                    **vm,
                    "ms_per_step": round(float(np.median(step_ms[-eval_every:])), 1),
                    "rust_fps": round(stream.rust_fps, 1),
                }
                history.append(row)
                print(
                    f"[ModelC st {step:4d}/{steps}] loss={row['loss']:.4f} (dyn={row['dyn_loss']:.4f} anc={row['anchor_loss']:.4f}) | "
                    f"rMSE1={row['rollout_mse_1']:.4f} coh={row['patch_coherence']:+.4f} anchor_cos={row['anchor_cos']:.4f} | "
                    f"{row['ms_per_step']:.1f}ms/st rust={row['rust_fps']:.0f}fps",
                    flush=True,
                )
                r_tot.clear(); r_dyn.clear(); r_reg.clear(); r_anc.clear()

    dino_adapt.eval()
    for p in dino_adapt.parameters():
        p.requires_grad_(False)
    return dino_adapt, predictor, history, time.perf_counter() - t0


# ---------------------------------------------------------------------------
# Stage 2: Model D — Distilled Forma-DFM-Tiny (ViT-Tiny-p8, 3.65M, 224px)
# ---------------------------------------------------------------------------


class AsyncNDTQuartetStream:
    """Streams 100% fresh 7-family 4-View NDT Quartet frames via `--eval-quartet --skip-audit` (ZERO DFM labels)."""

    def __init__(
        self,
        bin_path: str | Path,
        img_size: int = 224,
        chunk_episodes: int = 80,
        seed_base: int = 850_000,
        prefetch: int = 3,
    ):
        self.bin_path = str(bin_path)
        self.img_size = img_size
        self.chunk_episodes = chunk_episodes
        self.seed_cur = seed_base
        self._q: queue.Queue[np.ndarray | BaseException] = queue.Queue(maxsize=prefetch)
        self._stop = threading.Event()
        self._tmpdir = Path(tempfile.mkdtemp(prefix="forma_ndt_distill_"))
        self._thread: threading.Thread | None = None
        self._buf: np.ndarray | None = None
        self._cursor = 0
        self.total_frames = 0
        self.total_gen_sec = 0.0

    def __enter__(self) -> AsyncNDTQuartetStream:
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
            cdir = self._tmpdir / f"q_{cid}"
            try:
                t0 = time.perf_counter()
                subprocess.run(
                    [
                        self.bin_path,
                        "generate-multifam-v2",
                        "--eval-quartet",
                        "--skip-audit",
                        "--episodes", str(self.chunk_episodes),
                        "--size", str(self.img_size),
                        "--seed", str(seed),
                        "--out", str(cdir),
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                dt = time.perf_counter() - t0
                # Flatten (E, 4, H, W, 3) -> (E*4, H, W, 3) and shuffle across parts+views
                px = np.fromfile(cdir / "pixels.bin", dtype=np.uint8).reshape(
                    self.chunk_episodes * 4, self.img_size, self.img_size, 3
                )
                shutil.rmtree(cdir, ignore_errors=True)
                self.total_frames += len(px)
                self.total_gen_sec += dt
                perm = np.random.default_rng(seed).permutation(len(px))
                item = px[perm]
                while not self._stop.is_set():
                    try:
                        self._q.put(item, timeout=0.2)
                        break
                    except queue.Full:
                        continue
            except BaseException as exc:
                self._q.put(exc)
                return

    def next_batch(self, batch_size: int) -> np.ndarray:
        out = []
        need = batch_size
        while need > 0:
            if self._buf is None or self._cursor >= len(self._buf):
                item = self._q.get()
                if isinstance(item, BaseException):
                    raise item
                self._buf = item
                self._cursor = 0
            assert self._buf is not None
            take = min(need, len(self._buf) - self._cursor)
            out.append(self._buf[self._cursor : self._cursor + take])
            self._cursor += take
            need -= take
        return np.concatenate(out, axis=0)


def configure_tiny_224(student: JEPAWorldModel) -> None:
    """Embed native 8-pixel patches, then pool features onto the teacher's grid."""
    enc = student.encoder
    enc.patch_embed = nn.Sequential(enc.patch_embed, nn.AdaptiveAvgPool2d((16, 16)))
    enc.img_size = 224


def train_model_d_distill_tiny(
    teacher_dino: nn.Module,
    model_b_init: JEPAWorldModel,
    bin_path: str | Path,
    val_quartet_px: np.ndarray,
    device: torch.device,
    steps: int = 600,
    batch_size: int = 48,
    eval_every: int = 100,
    chunk_episodes: int = 80,
    seed: int = 42,
) -> tuple[JEPAWorldModel, nn.Module, list[dict[str, Any]], float]:
    """100% self-supervised CLS + 16x16 spatial patch distillation from DINOv2-Forma-JEPA -> ViT-Tiny-p8."""
    torch.manual_seed(seed)
    student = copy.deepcopy(model_b_init).to(device)
    configure_tiny_224(student)
    # CRITICAL: model_b_init was frozen for eval, so explicitly unfreeze student.encoder!
    for name, p in student.named_parameters():
        p.requires_grad_(name.startswith("encoder."))
    teacher_dino.eval()
    for p in teacher_dino.parameters():
        p.requires_grad_(False)

    s_dim = student.encoder.embed_dim  # 192
    t_dim = int(teacher_dino.norm.normalized_shape[0])  # 384
    proj = nn.ModuleDict(
        {
            "cls": nn.Linear(s_dim, t_dim),
            "pat": nn.Linear(s_dim, t_dim),
        }
    ).to(device)

    muon_p: list[nn.Parameter] = []
    adam_p: list[nn.Parameter] = []
    for mod in (student.encoder, proj):
        mp_list, ap_list = split_muon_adamw_params(mod)
        muon_p.extend(mp_list)
        adam_p.extend(ap_list)
    n_enc_train = sum(p.numel() for p in student.encoder.parameters() if p.requires_grad)
    assert n_enc_train > 1_000_000 and len(muon_p) >= 16, f"student.encoder must be unfrozen (got {n_enc_train} params, {len(muon_p)} muon)"
    print(f"[ModelD-Distill] Unfrozen student.encoder={n_enc_train/1e6:.2f}M params ({len(muon_p)} Muon, {len(adam_p)} AdamW tensors)", flush=True)

    opt_muon = Muon(muon_p, lr=6.0e-3, momentum=0.95, weight_decay=1.0e-4)
    opt_adam = torch.optim.AdamW(adam_p, lr=8.0e-4, weight_decay=1.0e-4)
    optimizers = [opt_muon, opt_adam]
    warmup = max(1, int(0.06 * steps))
    schedulers = [
        torch.optim.lr_scheduler.LambdaLR(o, lr_lambda=make_warmup_cosine_lambda(warmup, steps))
        for o in optimizers
    ]
    all_params = muon_p + adam_p
    use_amp_teacher = device.type == "cuda"

    # Precompute fixed val quartet teacher targets (up to 64 frames across all 4 NDT view types)
    val_flat = val_quartet_px[: min(16, len(val_quartet_px))].reshape(-1, *val_quartet_px.shape[2:])
    with torch.no_grad():
        vx224 = resize_bchw(norm_u8_chw(val_flat, device), 224)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp_teacher):
            vt_cls, vt_pat = dino_forward_cls_patches(teacher_dino, vx224)
        vt_cls = vt_cls.float()
        vt_pat = vt_pat.float()

    @torch.no_grad()
    def eval_val() -> dict[str, float]:
        student.eval(); proj.eval()
        s_all = student.encoder(vx224, return_tokens="all", pool=1)
        p_cls = proj["cls"](s_all[:, 0])
        p_pat = proj["pat"](s_all[:, 1:])
        cos_cls = float(F.cosine_similarity(p_cls, vt_cls, dim=-1).mean().item())
        cos_pat = float(F.cosine_similarity(p_pat, vt_pat, dim=-1).mean().item())
        sp = compute_patch_coherence_from_tokens(s_all[:, 1:].float().cpu())
        return {
            "val_cls_cos": round(cos_cls, 4),
            "val_patch_cos": round(cos_pat, 4),
            **sp,
        }

    v0 = eval_val()
    history: list[dict[str, Any]] = [
        {"step": 0, "fresh_frames": 0, "loss": None, "cls_loss": None, "pat_loss": None, **v0, "ms_per_step": None, "rust_fps": None}
    ]
    print(
        f"[ModelD-Distill st    0/{steps}] init | val_cls_cos={v0['val_cls_cos']:.4f} "
        f"val_pat_cos={v0['val_patch_cos']:.4f} coh={v0['patch_coherence']:+.4f}",
        flush=True,
    )

    t0 = time.perf_counter()
    step_ms: list[float] = []
    r_tot, r_cls, r_pat = [], [], []

    with AsyncNDTQuartetStream(
        bin_path,
        img_size=224,
        chunk_episodes=chunk_episodes,
        seed_base=850_000,
    ) as stream:
        for step in range(1, steps + 1):
            student.encoder.train()
            proj.train()
            ts0 = time.perf_counter()
            px_np = stream.next_batch(batch_size)
            x224 = norm_u8_chw(px_np, device)

            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp_teacher):
                t_cls, t_pat = dino_forward_cls_patches(teacher_dino, x224)
            t_cls = t_cls.float()
            t_pat = t_pat.float()

            for o in optimizers:
                o.zero_grad(set_to_none=True)

            # Student runs strictly in fp32 during distillation training
            s_all = student.encoder(x224, return_tokens="all", pool=1)
            p_cls = proj["cls"](s_all[:, 0])
            p_pat = proj["pat"](s_all[:, 1:])

            loss_cls = (1.0 - F.cosine_similarity(p_cls, t_cls, dim=-1)).mean() + 0.5 * F.smooth_l1_loss(
                F.layer_norm(p_cls, (t_dim,)),
                F.layer_norm(t_cls, (t_dim,)),
            )
            loss_pat = (1.0 - F.cosine_similarity(p_pat, t_pat, dim=-1)).mean() + 0.5 * F.smooth_l1_loss(
                F.layer_norm(p_pat, (t_dim,)),
                F.layer_norm(t_pat, (t_dim,)),
            )
            loss = loss_cls + loss_pat

            loss.backward()
            torch.nn.utils.clip_grad_norm_(all_params, 2.0)
            for o, sc in zip(optimizers, schedulers):
                o.step()
                sc.step()

            if device.type == "cuda":
                torch.cuda.synchronize()
            step_ms.append((time.perf_counter() - ts0) * 1000.0)
            r_tot.append(float(loss.detach()))
            r_cls.append(float(loss_cls.detach()))
            r_pat.append(float(loss_pat.detach()))

            if step % eval_every == 0 or step == steps:
                vm = eval_val()
                row = {
                    "step": step,
                    "fresh_frames": step * batch_size,
                    "loss": round(float(np.mean(r_tot)), 4),
                    "cls_loss": round(float(np.mean(r_cls)), 4),
                    "pat_loss": round(float(np.mean(r_pat)), 4),
                    **vm,
                    "ms_per_step": round(float(np.median(step_ms[-eval_every:])), 1),
                    "rust_fps": round(stream.rust_fps, 1),
                }
                history.append(row)
                print(
                    f"[ModelD-Distill st {step:4d}/{steps}] loss={row['loss']:.4f} (cls={row['cls_loss']:.4f} pat={row['pat_loss']:.4f}) | "
                    f"val_cls_cos={row['val_cls_cos']:.4f} val_pat_cos={row['val_patch_cos']:.4f} coh={row['patch_coherence']:+.4f} | "
                    f"{row['ms_per_step']:.1f}ms/st rust={row['rust_fps']:.0f}fps",
                    flush=True,
                )
                r_tot.clear(); r_cls.clear(); r_pat.clear()

    student.eval()
    proj.eval()
    return student, proj, history, time.perf_counter() - t0


# ---------------------------------------------------------------------------
# Feature Extraction & fp32/fp16 Latency Benchmarks
# ---------------------------------------------------------------------------


@torch.no_grad()
def extract_vit_pmm_from_224(
    wm: JEPAWorldModel,
    pixels_u8: np.ndarray,
    device: torch.device,
    batch_size: int = 128,
    use_fp16: bool = False,
) -> np.ndarray:
    """Extract concatenated 4-View [CLS, mean(patches), max(patches)] for ViT-Tiny-p8."""
    N, V, H, W, C = pixels_u8.shape
    flat = pixels_u8.reshape(N * V, H, W, C)
    out = []
    use_amp = use_fp16 and device.type == "cuda"
    with eval_mode(wm):
        for i in range(0, len(flat), batch_size):
            x = norm_u8_chw(flat[i : i + batch_size], device)
            view = resize_bchw(x, wm.encoder.img_size)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                all_tok = wm.encoder(view, return_tokens="all", pool=1)
                cls_tok = all_tok[:, 0]
                patches = all_tok[:, 1:]
                pmm = torch.cat([cls_tok, patches.mean(dim=1), patches.max(dim=1).values], dim=-1)
            out.append(pmm.float().cpu().numpy())
    return np.concatenate(out, axis=0).reshape(N, -1)


@torch.no_grad()
def extract_dino_pmm_from_224(
    backbone: nn.Module,
    pixels_u8: np.ndarray,
    device: torch.device,
    batch_size: int = 64,
    use_fp16: bool = True,
) -> np.ndarray:
    """Extract concatenated 4-View [CLS, mean(patches), max(patches)] for DINOv2 (at 224px)."""
    N, V, H, W, C = pixels_u8.shape
    flat = pixels_u8.reshape(N * V, H, W, C)
    out = []
    backbone.eval()
    use_amp = use_fp16 and device.type == "cuda"
    for i in range(0, len(flat), batch_size):
        x = norm_u8_chw(flat[i : i + batch_size], device)
        x224 = resize_bchw(x, 224)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            cls_tok, patches = dino_forward_cls_patches(backbone, x224)
            pmm = torch.cat([cls_tok, patches.mean(dim=1), patches.max(dim=1).values], dim=-1)
        out.append(pmm.float().cpu().numpy())
    return np.concatenate(out, axis=0).reshape(N, -1)


@torch.no_grad()
def benchmark_model_4view_ms(
    model_kind: str,
    model: nn.Module,
    sample_px: np.ndarray,
    device: torch.device,
    use_fp16: bool,
    batch_parts: int = 16,
) -> float:
    """Measure exact batched GPU ms/part for all 4 NDT views (warmed up, synchronized)."""
    is_cpu = device.type != "cuda"
    if is_cpu:
        batch_parts = min(batch_parts, 2)
    n = min(batch_parts, len(sample_px))
    target_sz = model.encoder.img_size if model_kind == "vit" else 224
    x = norm_u8_chw(sample_px[:n].reshape(n * 4, sample_px.shape[2], sample_px.shape[3], 3), device)
    x = resize_bchw(x, target_sz)
    use_amp = use_fp16 and device.type == "cuda"
    if use_amp:
        x = x.half()

    model.eval()
    n_warm = 1 if is_cpu else (8 if model_kind == "vit" else 5)
    n_rep = 2 if is_cpu else (30 if model_kind == "vit" else 20)
    if model_kind == "vit":
        enc = model.encoder  # type: ignore[attr-defined]
        enc_run = copy.deepcopy(enc).half() if use_amp else enc
        enc_run.eval()
        for _ in range(n_warm):
            _ = enc_run(x, return_tokens="all", pool=1)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times = []
        for _ in range(n_rep):
            t0 = time.perf_counter()
            all_tok = enc_run(x, return_tokens="all", pool=1)
            _ = torch.cat([all_tok[:, 0], all_tok[:, 1:].mean(1), all_tok[:, 1:].max(1).values], dim=-1)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0 / n)
        if use_amp:
            del enc_run
    else:
        bb_run = copy.deepcopy(model).half() if use_amp else model
        bb_run.eval()
        for _ in range(n_warm):
            _ = dino_forward_cls_patches(bb_run, x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times = []
        for _ in range(n_rep):
            t0 = time.perf_counter()
            cls_tok, patches = dino_forward_cls_patches(bb_run, x)
            _ = torch.cat([cls_tok, patches.mean(1), patches.max(1).values], dim=-1)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0 / n)
        if use_amp:
            del bb_run

    return round(float(np.median(times)), 3)


# ---------------------------------------------------------------------------
# Stage 3: CV-Tuned L2-Regularized Linear Logistic Probes (Zero OOD Leakage!)
# ---------------------------------------------------------------------------


class LinearProbeBank:
    """Stores standardized L2-regularized linear logistic probes for all 6 DFM checks."""

    def __init__(self, mu: np.ndarray, sd: np.ndarray):
        self.mu = mu.astype(np.float32)
        self.sd = sd.astype(np.float32)
        self.weights: dict[str, tuple[np.ndarray, float]] = {}
        self.best_c: dict[str, float] = {}

    def save(self, path: Path) -> None:
        np.savez(path, mean=self.mu, std=self.sd,
                 **{f"{k}_weight": w for k, (w, _) in self.weights.items()},
                 **{f"{k}_bias": b for k, (_, b) in self.weights.items()})

    @classmethod
    def load(cls, path: Path):
        with np.load(path, allow_pickle=False) as data:
            bank = cls(data["mean"], data["std"])
            bank.weights = {name: (data[f"{name}_weight"], float(data[f"{name}_bias"]))
                            for name, _ in DFM_CHECKS}
        return bank

    def predict_proba(self, X: np.ndarray, check: str) -> np.ndarray:
        w, b = self.weights[check]
        Xn = (X.astype(np.float32) - self.mu) / self.sd
        logits = np.clip(Xn @ w + b, -30.0, 30.0)
        return (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)

    def predict_all(self, X: np.ndarray) -> dict[str, np.ndarray]:
        Xn = (X.astype(np.float32) - self.mu) / self.sd
        out = {}
        for k, (w, b) in self.weights.items():
            logits = np.clip(Xn @ w + b, -30.0, 30.0)
            out[k] = (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)
        return out


def _fit_l2_logistic_torch(
    Xn: torch.Tensor,
    yt: torch.Tensor,
    c_val: float,
    pos_weight: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact convex L2-regularized weighted logistic regression solved with L-BFGS."""
    N, D = Xn.shape
    w = nn.Parameter(torch.zeros(D, device=Xn.device, dtype=torch.float32))
    b = nn.Parameter(torch.zeros(1, device=Xn.device, dtype=torch.float32))
    pw = torch.tensor(pos_weight, device=Xn.device, dtype=torch.float32)
    l2_coef = 1.0 / (2.0 * max(c_val, 1e-8) * max(N, 1))

    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=60, tolerance_grad=1e-5, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        opt.zero_grad()
        logits = Xn @ w + b
        bce = F.binary_cross_entropy_with_logits(logits, yt, pos_weight=pw, reduction="mean")
        loss = bce + l2_coef * (w * w).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach(), b.detach()


def fast_ridge_probe(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    alphas: tuple[float, ...] = (100.0,),
) -> dict[str, float]:
    """Exact closed-form Ridge probe using dual Woodbury form when D > N (~12x faster on 4608-d)."""
    mu = X_train.mean(axis=0, keepdims=True)
    sd = X_train.std(axis=0, keepdims=True) + 1e-6
    Xt = ((X_train - mu) / sd).astype(np.float64)
    Xv = ((X_val - mu) / sd).astype(np.float64)
    y_mu = float(y_train.mean())
    yt = y_train.astype(np.float64) - y_mu
    yv = y_val.astype(np.float64)

    N, D = Xt.shape
    best_r2 = -1e9
    best_mae = 1e9
    ss_tot = float(np.sum((yv - yv.mean()) ** 2)) + 1e-12

    if D > N:
        K = Xt @ Xt.T  # (N, N)
        Kv = Xv @ Xt.T  # (Nv, N)
        eye = np.eye(N, dtype=np.float64)
        for alpha in alphas:
            dual_w = np.linalg.solve(K + alpha * eye, yt)
            pred = Kv @ dual_w + y_mu
            r2 = float(1.0 - np.sum((yv - pred) ** 2) / ss_tot)
            mae = float(np.mean(np.abs(yv - pred)))
            if r2 > best_r2:
                best_r2 = r2
                best_mae = mae
    else:
        xtx = Xt.T @ Xt
        xty = Xt.T @ yt
        eye = np.eye(D, dtype=np.float64)
        for alpha in alphas:
            w = np.linalg.solve(xtx + alpha * eye, xty)
            pred = Xv @ w + y_mu
            r2 = float(1.0 - np.sum((yv - pred) ** 2) / ss_tot)
            mae = float(np.mean(np.abs(yv - pred)))
            if r2 > best_r2:
                best_r2 = r2
                best_mae = mae
    return {"r2": best_r2, "mae": best_mae}


def fit_cv_linear_probe_bank(
    X_tr: np.ndarray,
    st_tr: np.ndarray,
    device: torch.device,
    c_grid: tuple[float, ...] = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0),
    n_folds: int = 5,
    seed: int = 42,
) -> tuple[LinearProbeBank, dict[str, float]]:
    """Tune L2 weight decay C strictly via K-fold CV inside procedural X_tr (ZERO ID/OOD leakage)."""
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True) + 1e-6
    bank = LinearProbeBank(mu, sd)

    Xn_np = ((X_tr - mu) / sd).astype(np.float32)
    Xn_all = torch.from_numpy(Xn_np).to(device)
    N = len(X_tr)
    perm = np.random.default_rng(seed).permutation(N)
    folds = np.array_split(perm, n_folds)

    cv_scores: dict[str, float] = {}
    for cname, col in DFM_CHECKS:
        y_np = (st_tr[:, col] > 0.5).astype(np.int64)
        if len(np.unique(y_np)) < 2:
            bank.weights[cname] = (np.zeros(X_tr.shape[1], dtype=np.float32), 0.0)
            bank.best_c[cname] = 1e-2
            cv_scores[cname] = 0.5
            continue

        yt_all = torch.from_numpy(y_np.astype(np.float32)).to(device)
        best_c = c_grid[0]
        best_auc = -1.0

        for c_val in c_grid:
            oof_p = np.zeros(N, dtype=np.float32)
            for fi in range(n_folds):
                val_idx = folds[fi]
                tr_idx = np.concatenate([folds[j] for j in range(n_folds) if j != fi])
                y_f = y_np[tr_idx]
                pos = float(y_f.sum())
                neg = float(len(y_f) - pos)
                pw = min(neg / max(pos, 1.0), 8.0)
                w, b = _fit_l2_logistic_torch(Xn_all[tr_idx], yt_all[tr_idx], c_val=c_val, pos_weight=pw)
                with torch.no_grad():
                    oof_p[val_idx] = torch.sigmoid(Xn_all[val_idx] @ w + b).cpu().numpy()
            auc = binary_auroc(y_np, oof_p)
            # Require tiny improvement (> 5e-4) to choose weaker regularization (larger C)
            if auc > best_auc + 5e-4:
                best_auc = auc
                best_c = c_val

        pos = float(y_np.sum())
        neg = float(N - pos)
        pw = min(neg / max(pos, 1.0), 8.0)
        w_full, b_full = _fit_l2_logistic_torch(Xn_all, yt_all, c_val=best_c, pos_weight=pw)
        bank.weights[cname] = (w_full.cpu().numpy().astype(np.float32), float(b_full.item()))
        bank.best_c[cname] = float(best_c)
        cv_scores[cname] = round(float(best_auc), 4)

    return bank, cv_scores


def bootstrap_exp8_ood(
    preds_by_model: dict[str, dict[str, np.ndarray]],
    y_by_check: dict[str, np.ndarray],
    active_checks: list[str],
    real_st: np.ndarray,
    entries: list[dict[str, Any]],
    n_boot: int = 500,
    seed: int = 2026,
) -> dict[str, Any]:
    """500-resample paired bootstrap 95% CIs & two-sided p-values across all 4 Exp 8 models."""
    rng = np.random.default_rng(seed)
    model_names = list(preds_by_model.keys())
    groups = {}
    for i, entry in enumerate(entries):
        groups.setdefault(entry["filename"], []).append(i)
    mesh_rows = list(groups.values())
    boot_indices = [np.concatenate([mesh_rows[i] for i in rng.integers(len(mesh_rows), size=len(mesh_rows))])
                    for _ in range(n_boot)]

    boot_mean: dict[str, np.ndarray] = {m: np.zeros(n_boot, dtype=np.float64) for m in model_names}
    boot_chk: dict[str, dict[str, np.ndarray]] = {
        m: {k: np.zeros(n_boot, dtype=np.float64) for k in active_checks} for m in model_names
    }
    for b, idx in enumerate(boot_indices):
        for m in model_names:
            vals = []
            for k in active_checks:
                yb = y_by_check[k][idx]
                pb = preds_by_model[m][k][idx]
                auc = binary_auroc(yb, pb) if len(np.unique(yb)) >= 2 else 0.5
                boot_chk[m][k][b] = auc
                vals.append(auc)
            boot_mean[m][b] = float(np.mean(vals)) if vals else 0.5

    def ci95(arr: np.ndarray) -> list[float]:
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return [round(float(lo), 4), round(float(hi), 4)]

    def paired_test(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
        diff = a - b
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

    pairs_to_test = [
        ("dinov2_forma_jepa", "dinov2_small"),
        ("dinov2_forma_jepa", "exp7b_model_b"),
        ("forma_dfm_tiny", "exp7b_model_b"),
        ("forma_dfm_tiny", "dinov2_small"),
        ("forma_dfm_tiny", "dinov2_forma_jepa"),
    ]
    paired_mean = {}
    paired_bridges = {}
    paired_thin_wall = {}
    for a, b in pairs_to_test:
        if a in boot_mean and b in boot_mean:
            paired_mean[f"{a}_vs_{b}"] = paired_test(boot_mean[a], boot_mean[b])
            if "bridges" in active_checks:
                paired_bridges[f"{a}_vs_{b}"] = paired_test(boot_chk[a]["bridges"], boot_chk[b]["bridges"])
            if "thin_wall" in active_checks:
                paired_thin_wall[f"{a}_vs_{b}"] = paired_test(boot_chk[a]["thin_wall"], boot_chk[b]["thin_wall"])

    return {
        "n_boot": n_boot,
        "mean_auroc_ci95": {m: ci95(boot_mean[m]) for m in model_names},
        "per_check_ci95": {m: {k: ci95(boot_chk[m][k]) for k in active_checks} for m in model_names},
        "paired_mean_auroc": paired_mean,
        "paired_bridges_auroc": paired_bridges,
        "paired_thin_wall_auroc": paired_thin_wall,
    }


# ---------------------------------------------------------------------------
# Stage 4: Rung 3A — Autonomous 12-Pose Real-STL Print-Orientation Optimizer
# ---------------------------------------------------------------------------


def run_rung3a_12pose_orient(
    manifest_12: dict[str, Any],
    states_12: np.ndarray,
    preds_by_model: dict[str, dict[str, np.ndarray]],
    lat_ms_per_pose: dict[str, float],
) -> dict[str, Any]:
    """Evaluate 12-pose autonomous real-STL print-orientation optimization with exact forma-print judge."""
    entries = manifest_12["entries"]
    by_mesh: dict[str, list[dict[str, Any]]] = {}
    for e in entries:
        by_mesh.setdefault(e["filename"], []).append(e)

    mesh_names = sorted(by_mesh.keys())
    n_meshes = len(mesh_names)

    for filename, poses in by_mesh.items():
        if len(poses) != 12 or len({e["orientation"] for e in poses}) != 12:
            raise ValueError(f"Incomplete pose set for {filename}")

    def summarize_picks(pick_map: dict[str, int], upright_mean_oh: float | None = None) -> dict[str, Any]:
        idxs = [pick_map[fn] for fn in mesh_names]
        pass_rate = 100.0 * float(np.mean([states_12[i, 1] > 0.5 for i in idxs]))
        mean_oh = float(np.mean([states_12[i, 8] for i in idxs]))
        mean_bed = float(np.mean([states_12[i, 10] for i in idxs]))
        oh_red_pct = (
            100.0 * (upright_mean_oh - mean_oh) / max(upright_mean_oh, 1e-6)
            if upright_mean_oh is not None
            else 0.0
        )
        return {
            "pass_rate_pct": round(pass_rate, 2),
            "n_pass": int(sum(1 for i in idxs if states_12[i, 1] > 0.5)),
            "n_meshes": n_meshes,
            "mean_overhang_mm2": round(mean_oh, 2),
            "overhang_reduction_pct": round(oh_red_pct, 2),
            "mean_bed_contact_mm2": round(mean_bed, 2),
        }

    # 1. As-Imported (upright_0)
    upright_picks: dict[str, int] = {}
    for fn in mesh_names:
        es = by_mesh[fn]
        up = next((e for e in es if e["orientation"] == "upright_0"), es[0])
        upright_picks[fn] = int(up["index"])
    upright_stats = summarize_picks(upright_picks)
    base_oh = upright_stats["mean_overhang_mm2"]

    # 2. Random Orientation (exact analytical expectation across all 12 orientations per mesh)
    rand_pass = 100.0 * float(np.mean([np.mean([states_12[int(e["index"]), 1] > 0.5 for e in by_mesh[fn]]) for fn in mesh_names]))
    rand_oh = float(np.mean([np.mean([states_12[int(e["index"]), 8] for e in by_mesh[fn]]) for fn in mesh_names]))
    rand_bed = float(np.mean([np.mean([states_12[int(e["index"]), 10] for e in by_mesh[fn]]) for fn in mesh_names]))
    rand_stats = {
        "pass_rate_pct": round(rand_pass, 2),
        "n_pass": round(rand_pass * n_meshes / 100.0, 1),
        "n_meshes": n_meshes,
        "mean_overhang_mm2": round(rand_oh, 2),
        "overhang_reduction_pct": round(100.0 * (base_oh - rand_oh) / max(base_oh, 1e-6), 2),
        "mean_bed_contact_mm2": round(rand_bed, 2),
    }

    # 3. Omniscient forma-print Oracle (upper bound: prefers printable=True with min overhang, else min overhang)
    oracle_picks: dict[str, int] = {}
    for fn in mesh_names:
        es = by_mesh[fn]
        best_e = max(
            es,
            key=lambda e: (1.0 if states_12[int(e["index"]), 1] > 0.5 else 0.0, -float(states_12[int(e["index"]), 8])),
        )
        oracle_picks[fn] = int(best_e["index"])
    oracle_stats = summarize_picks(oracle_picks, upright_mean_oh=base_oh)
    oracle_stats["total_12pose_ms_per_mesh"] = round(12.0 * float(manifest_12["audit_mesh_ms_median"]), 2)

    # 4. Visual Models (ZERO forma-print calls at selection time: uses P(printable) & P(overhang_free))
    methods: dict[str, Any] = {
        "as_imported_upright": {**upright_stats, "total_12pose_ms_per_mesh": 0.0},
        "random_orientation": {**rand_stats, "total_12pose_ms_per_mesh": 0.0},
    }
    picked_indices: dict[str, dict[str, int]] = {"as_imported_upright": upright_picks, "oracle": oracle_picks}

    for mkey in ("dinov2_small", "dinov2_forma_jepa", "forma_dfm_tiny"):
        if mkey not in preds_by_model:
            continue
        p_pr = preds_by_model[mkey]["printable"]
        p_oh = preds_by_model[mkey]["overhangs"]
        scores = p_pr + 0.35 * (1.0 - p_oh)
        picks: dict[str, int] = {}
        for fn in mesh_names:
            es = by_mesh[fn]
            best_e = max(es, key=lambda e: float(scores[int(e["index"])]))
            picks[fn] = int(best_e["index"])
        st = summarize_picks(picks, upright_mean_oh=base_oh)
        st["total_12pose_ms_per_mesh"] = round(12.0 * float(lat_ms_per_pose.get(mkey, 0.0)), 2)
        st["speedup_vs_12x_audit_cpu"] = round(
            oracle_stats["total_12pose_ms_per_mesh"] / max(st["total_12pose_ms_per_mesh"], 1e-4), 1
        )
        methods[mkey] = st
        picked_indices[mkey] = picks

    methods["omniscient_oracle"] = oracle_stats

    # Select 6 diverse visual Before (upright_0 FAIL) -> After (Autonomous Pick PASS or big OH drop) showcase meshes
    showcase_model = "forma_dfm_tiny" if "forma_dfm_tiny" in picked_indices else "dinov2_forma_jepa"
    showcase_rows: list[dict[str, Any]] = []
    # Tier 1: upright FAIL -> picked PASS with different orientation and heatmaps present
    for tier in (1, 2):
        for fn in mesh_names:
            if any(r["filename"] == fn for r in showcase_rows):
                continue
            i_up = upright_picks[fn]
            i_pk = picked_indices[showcase_model][fn]
            e_up = entries[i_up]
            e_pk = entries[i_pk]
            if not (e_up.get("heatmap_png") and e_pk.get("heatmap_png")):
                continue
            if i_up == i_pk:
                continue
            oh_drop = float(e_up["overhang_area_mm2"]) - float(e_pk["overhang_area_mm2"])
            if tier == 1 and (not e_up["printable"]) and e_pk["printable"]:
                showcase_rows.append(
                    {
                        "filename": fn,
                        "tier": 1,
                        "model_used": showcase_model,
                        "before": e_up,
                        "after": e_pk,
                        "overhang_drop_mm2": round(oh_drop, 1),
                    }
                )
            elif tier == 2 and (not e_up["printable"]) and oh_drop > 20.0:
                showcase_rows.append(
                    {
                        "filename": fn,
                        "tier": 2,
                        "model_used": showcase_model,
                        "before": e_up,
                        "after": e_pk,
                        "overhang_drop_mm2": round(oh_drop, 1),
                    }
                )
    showcase_rows.sort(key=lambda r: (r["tier"], -r["overhang_drop_mm2"]))
    showcase_rows = showcase_rows[:6]

    return {
        "n_unique_meshes": n_meshes,
        "n_total_poses": len(entries),
        "selected_indices": picked_indices,
        "methods": methods,
        "showcase": showcase_rows,
    }


# ---------------------------------------------------------------------------
# Stage 5: Rung 3B — Closed-Loop Autonomous Visual-Critic CAD Auto-Repair
# ---------------------------------------------------------------------------


def call_eval_morph_batch(
    bin_path: str | Path,
    reqs: list[dict[str, Any]],
    size: int,
    out_dir: Path,
    audit: bool = False,
    save_heatmaps: bool = False,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    req_path = out_dir / "req.json"
    req_path.write_text(json.dumps(reqs))
    cmd = [
        str(bin_path),
        "eval-morph-batch",
        "--req", str(req_path),
        "--size", str(size),
        "--out", str(out_dir),
    ]
    if audit:
        cmd.append("--audit")
    if save_heatmaps:
        cmd.append("--save-heatmaps")
    subprocess.run(cmd, capture_output=True, text=True, check=True)
    n = len(reqs)
    px = np.fromfile(out_dir / "pixels.bin", dtype=np.uint8).reshape(n, 4, size, size, 3)
    vols = np.fromfile(out_dir / "volumes.bin", dtype=np.float32).reshape(n)
    res: dict[str, Any] = {"pixels": px, "volumes": vols}
    if audit:
        res["states"] = np.fromfile(out_dir / "states.bin", dtype=np.float32).reshape(n, 18)
        res["meta"] = json.loads((out_dir / "meta.json").read_text())
    return res


def run_visual_cad_repair(
    method_name: str,
    init_reqs: list[dict[str, Any]],
    init_vols: np.ndarray,
    bin_path: str | Path,
    work_dir: Path,
    score_fn: Any | None,
    render_size: int = 128,
    n_iters: int = 5,
    n_cands: int = 12,
    seed: int = 123,
    constrain_candidates=None,
    materialize_requests=lambda rows: rows,
    log_candidates=None,
) -> dict[str, Any]:
    """Zero-oracle closed-loop CEM + coordinate CAD auto-repair (NO forma-print inside loop!)."""
    rng = np.random.default_rng(seed)
    n_parts = len(init_reqs)
    tmp_loop = work_dir / f"tmp_loop_{method_name}"
    tmp_loop.mkdir(parents=True, exist_ok=True)

    cur_p = np.array([r["p"] for r in init_reqs], dtype=np.float64)
    best_p = cur_p.copy()
    best_score = np.full(n_parts, -1e9, dtype=np.float64)
    cem_mean = cur_p.copy()
    cem_std = np.full((n_parts, 4), 0.32, dtype=np.float64)

    # Track per-iteration best parameters (iter 0 = initial, iter 1..n_iters)
    traj_p: list[np.ndarray] = [best_p.copy()]

    t0 = time.perf_counter()
    # Evaluate initial score (pure visual, NO audit) if we have a visual critic
    if score_fn is not None:
        init_eval = call_eval_morph_batch(bin_path, materialize_requests(init_reqs), size=render_size, out_dir=tmp_loop / "it0", audit=False)
        best_score = score_fn(init_eval["pixels"], init_eval["volumes"], init_vols).astype(np.float64)
        shutil.rmtree(tmp_loop / "it0", ignore_errors=True)
    if log_candidates is not None:
        log_candidates(method_name, 0, materialize_requests(init_reqs),
                       None if score_fn is None else best_score.copy())

    sigmas = [0.34, 0.26, 0.20, 0.14, 0.09]
    for it in range(n_iters):
        sig = sigmas[min(it, len(sigmas) - 1)]
        cand_reqs: list[dict[str, Any]] = []
        cand_p_arr = np.zeros((n_parts, n_cands, 4), dtype=np.float64)

        for i in range(n_parts):
            base = init_reqs[i]
            for c in range(n_cands):
                if c < 4:
                    # Structured single-coordinate mutation along each CAD parameter axis p0..p3
                    p_try = best_p[i].copy()
                    step = rng.choice([-1.0, 1.0]) * rng.uniform(0.12, min(0.55, sig * 1.8))
                    p_try[c] = np.clip(p_try[c] + step, 0.0, 1.0)
                elif c < 8:
                    # Global CEM exploration around current elite mean
                    p_try = np.clip(cem_mean[i] + rng.normal(0.0, np.maximum(cem_std[i], sig)), 0.0, 1.0)
                else:
                    # Local refinement + occasional broad jump around all-time best
                    p_try = np.clip(best_p[i] + rng.normal(0.0, sig), 0.0, 1.0)
                cand_p_arr[i, c] = p_try
                cand_reqs.append(
                    {
                        "family_id": base["family_id"],
                        "p": [round(float(v), 5) for v in p_try],
                        "color_idx": base["color_idx"],
                        "variant": base["variant"],
                        "allow_flip": False,
                    }
                )

        if constrain_candidates is not None:
            constrain_candidates(cand_reqs, best_p)
            cand_p_arr = np.array([r["p"] for r in cand_reqs]).reshape(n_parts, n_cands, 4)

        if score_fn is None:
            if log_candidates is not None:
                log_candidates(method_name, it + 1, materialize_requests(cand_reqs), None)
            # Random Mutation Baseline: same 5x12 query budget, blind random pick from candidates
            for i in range(n_parts):
                pick = int(rng.integers(0, n_cands))
                best_p[i] = cand_p_arr[i, pick]
            traj_p.append(best_p.copy())
            continue

        it_dir = tmp_loop / f"it{it+1}"
        # ZERO-ORACLE call (audit=False!)
        physical_reqs = materialize_requests(cand_reqs)
        ev = call_eval_morph_batch(bin_path, physical_reqs, size=render_size, out_dir=it_dir, audit=False)
        vols_rep = np.repeat(init_vols, n_cands)
        scores = score_fn(ev["pixels"], ev["volumes"], vols_rep).reshape(n_parts, n_cands)
        shutil.rmtree(it_dir, ignore_errors=True)
        if log_candidates is not None:
            log_candidates(method_name, it + 1, physical_reqs, scores.ravel())

        for i in range(n_parts):
            order = np.argsort(-scores[i])
            top_k = order[:3]
            if scores[i, order[0]] > best_score[i]:
                best_score[i] = float(scores[i, order[0]])
                best_p[i] = cand_p_arr[i, order[0]].copy()
            elites = cand_p_arr[i, top_k]
            cem_mean[i] = 0.5 * elites.mean(axis=0) + 0.5 * best_p[i]
            cem_std[i] = np.clip(elites.std(axis=0), 0.06, 0.35)
        traj_p.append(best_p.copy())

    loop_sec = time.perf_counter() - t0
    shutil.rmtree(tmp_loop, ignore_errors=True)

    # STRICT OUTSIDE JUDGE: audit every iteration checkpoint AFTER the loop finishes!
    iter_pass_rates: list[float] = []
    final_states = None
    final_entries = None
    final_vols = None
    for it_idx, p_mat in enumerate(traj_p):
        reqs_it = [
            {
                "family_id": init_reqs[i]["family_id"],
                "p": [round(float(v), 5) for v in p_mat[i]],
                "color_idx": init_reqs[i]["color_idx"],
                "variant": init_reqs[i]["variant"],
                "allow_flip": False,
            }
            for i in range(n_parts)
        ]
        is_last = it_idx == len(traj_p) - 1
        out_dir = work_dir / f"repair_after_{method_name}" if is_last else work_dir / f"tmp_judge_{method_name}_{it_idx}"
        res = call_eval_morph_batch(
            bin_path,
            materialize_requests(reqs_it),
            size=128,
            out_dir=out_dir,
            audit=True,
            save_heatmaps=is_last,
        )
        pr = 100.0 * float((res["states"][:, 1] > 0.5).mean())
        iter_pass_rates.append(round(pr, 2))
        if is_last:
            final_states = res["states"]
            final_entries = res["meta"]["entries"]
            final_vols = res["volumes"]
        else:
            shutil.rmtree(out_dir, ignore_errors=True)

    assert final_states is not None and final_entries is not None and final_vols is not None
    return {
        "method": method_name,
        "n_parts": n_parts,
        "loop_total_sec": round(loop_sec, 2),
        "sec_per_part": round(loop_sec / max(n_parts, 1), 3),
        "iter_pass_rates_pct": iter_pass_rates,
        "final_states": final_states,
        "final_entries": final_entries,
        "final_vols": final_vols,
        "final_p": best_p,
    }


def summarize_repair_outcome(
    init_states: np.ndarray,
    init_vols: np.ndarray,
    run_res: dict[str, Any],
) -> dict[str, Any]:
    fin_st = run_res["final_states"]
    fin_vol = run_res["final_vols"]
    n = len(init_states)

    pass_init = 100.0 * float((init_states[:, 1] > 0.5).mean())
    pass_final = 100.0 * float((fin_st[:, 1] > 0.5).mean())

    defect_elim: dict[str, dict[str, Any]] = {}
    for dname, col in DFM_CHECKS[1:]:
        had = init_states[:, col] > 0.5
        n_had = int(had.sum())
        if n_had > 0:
            fixed = int((had & (fin_st[:, col] < 0.5)).sum())
            rate = round(100.0 * fixed / n_had, 1)
        else:
            fixed = 0
            rate = None
        defect_elim[dname] = {"initial_count": n_had, "eliminated_count": fixed, "elimination_pct": rate}

    # Mean min-wall recovery across thin-wall parts & overall
    tw_mask = init_states[:, 4] > 0.5
    wall_rec_all = float((fin_st[:, 7] - init_states[:, 7]).mean())
    wall_rec_tw = float((fin_st[tw_mask, 7] - init_states[tw_mask, 7]).mean()) if tw_mask.any() else wall_rec_all
    oh_red = float((init_states[:, 8] - fin_st[:, 8]).mean())
    vol_overhead_pct = 100.0 * (fin_vol - init_vols) / np.maximum(init_vols, 1e-3)
    med_vol_overhead = float(np.median(vol_overhead_pct))

    return {
        "n_parts": n,
        "initial_pass_pct": round(pass_init, 1),
        "final_pass_pct": round(pass_final, 1),
        "n_repaired_pass": int((fin_st[:, 1] > 0.5).sum()),
        "iter_pass_rates_pct": run_res["iter_pass_rates_pct"],
        "defect_elimination": defect_elim,
        "mean_min_wall_recovery_mm": round(wall_rec_all, 3),
        "mean_min_wall_recovery_thin_parts_mm": round(wall_rec_tw, 3),
        "mean_overhang_reduction_mm2": round(oh_red, 2),
        "median_volume_overhead_pct": round(med_vol_overhead, 1),
        "sec_per_part": run_res["sec_per_part"],
        "loop_total_sec": run_res["loop_total_sec"],
    }


# ---------------------------------------------------------------------------
# Publication-Grade Figures (3 crisp figures, zero overlap/clipping)
# ---------------------------------------------------------------------------


def make_figure1_benchmarks(results: dict[str, Any], out_png: Path) -> None:
    """4-panel showdown: (a) OOD Mean AUROC, (b) Per-Defect AUROC, (c) Speed vs Accuracy Pareto, (d) Rung 3A 12-Pose."""
    fig, axes = plt.subplots(2, 2, figsize=(16.0, 10.6), dpi=170, facecolor="white")

    order = [
        ("exp7b_model_b", "Exp 7b Model B\n(3.65M, 128px)", "#64748b"),
        ("dinov2_small", "Frozen DINOv2-S\n(22M, 224px)", "#059669"),
        ("dinov2_forma_jepa", "DINOv2-Forma-JEPA\n(22M, 224px)", "#2563eb"),
        ("forma_dfm_tiny", "Forma-DFM-Tiny\n(224px, pooled 16×16)", "#d97706"),
    ]
    present = [(k, lbl, col) for k, lbl, col in order if k in results["showdown"]["models"]]
    boot = results["showdown"]["bootstrap"]
    xs = np.arange(len(present))

    # (a) Zero-Shot 88-Mesh Real-STL Mean AUROC + 95% CIs & Paired p-values
    ax = axes[0, 0]
    aucs = [results["showdown"]["models"][k]["ood_mean_auroc"] for k, _, _ in present]
    lo = [max(0.0, aucs[i] - boot["mean_auroc_ci95"][k][0]) for i, (k, _, _) in enumerate(present)]
    hi = [max(0.0, boot["mean_auroc_ci95"][k][1] - aucs[i]) for i, (k, _, _) in enumerate(present)]
    bars = ax.bar(xs, aucs, 0.56, color=[c for _, _, c in present], alpha=0.92, yerr=[lo, hi], capsize=4.5, error_kw={"lw": 1.4, "ecolor": "#0f172a"})
    for rect, v, eh in zip(bars, aucs, hi):
        ax.text(rect.get_x() + rect.get_width() / 2, v + eh + 0.014, f"{v:.3f}", ha="center", va="bottom", fontsize=9.0, fontweight="bold")
    ax.axhline(0.5, color="#94a3b8", ls=":", lw=1.0)

    pt = boot.get("paired_mean_auroc", {})
    p_lines = []
    for pkey, tag in [
        ("dinov2_forma_jepa_vs_dinov2_small", "DINOv2-Forma vs DINOv2-S"),
        ("forma_dfm_tiny_vs_exp7b_model_b", "Forma-Tiny vs Exp7b Model B"),
        ("forma_dfm_tiny_vs_dinov2_small", "Forma-Tiny vs DINOv2-S"),
    ]:
        if pkey in pt:
            d = pt[pkey]["delta_mean"]
            pv = pt[pkey]["p_two_sided"]
            p_str = "p<0.002" if pv <= 0.0021 else f"p={pv:.3f}"
            p_lines.append(f"{tag}: Δ={d:+.3f} ({p_str})")
    if p_lines:
        ax.text(
            0.02, 0.96, "\n".join(p_lines),
            transform=ax.transAxes, va="top", ha="left", fontsize=7.9,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1", "alpha": 0.96},
        )
    ax.set_ylim(0.55, 1.07)
    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for _, lbl, _ in present], fontsize=8.4)
    ax.set_ylabel("Zero-Shot Real-STL Mean AUROC (±95% CI)", fontsize=9.5)
    n_u = results["showdown"]["num_unique_real_meshes"]
    n_c = results["showdown"]["num_real_stl_configs"]
    ax.set_title(f"(a) Zero-Shot Real-STL DFM AUROC ({n_u} Meshes / {n_c} Configs, 224px NDT)", fontsize=10.4, fontweight="bold", pad=8)
    ax.grid(axis="y", alpha=0.25)

    # (b) Per-Defect AUROC Breakdown (highlighting bridges & 224px thin_wall gains)
    ax = axes[0, 1]
    checks = results["showdown"]["ood_active_checks"]
    chk_labels = {
        "printable": "Printable",
        "overhangs": "Overhangs",
        "bridges": "Bridges",
        "thin_wall": "Thin Wall\n(224px)",
        "bed_adhesion": "Bed\nAdhesion",
        "floating_islands": "Floating\nIslands",
    }
    cx = np.arange(len(checks))
    n_m = len(present)
    bw = 0.78 / max(n_m, 1)
    for mi, (k, lbl, col) in enumerate(present):
        vals = [results["showdown"]["models"][k]["per_check"][c]["ood_auroc"] for c in checks]
        short = lbl.split("\n")[0]
        off = (mi - (n_m - 1) / 2.0) * bw
        b = ax.bar(cx + off, vals, bw * 0.92, color=col, alpha=0.90, label=short)
        for rect, v in zip(b, vals):
            ax.text(rect.get_x() + rect.get_width() / 2, v + 0.010, f"{v:.2f}", ha="center", va="bottom", fontsize=6.6, rotation=90)
    ax.axhline(0.5, color="#94a3b8", ls=":", lw=1.0)
    ax.set_ylim(0.45, 1.15)
    ax.set_xticks(cx)
    ax.set_xticklabels([chk_labels.get(c, c) for c in checks], fontsize=8.5)
    ax.set_ylabel("Zero-Shot Real-STL AUROC", fontsize=9.5)
    ax.set_title("(b) Per-Defect Zero-Shot Real-STL AUROC Breakdown (CV Linear Probes)", fontsize=10.4, fontweight="bold", pad=8)
    ax.legend(fontsize=7.8, loc="upper center", ncol=2, framealpha=0.95)
    ax.grid(axis="y", alpha=0.25)

    # (c) Speed vs Accuracy Pareto Frontier (fp16 Tensor Cores vs fp32 vs Rust CPU audit_mesh)
    ax = axes[1, 0]
    lat = results["latency_ms_per_part"]
    audit_ms = lat["forma_print_audit_cpu_ms"]
    pts = [
        ("Exp 7b Model B (fp32)", lat["exp7b_model_b_fp32_ms"], results["showdown"]["models"]["exp7b_model_b"]["ood_mean_auroc"], "#64748b", "s", (6, -14)),
        ("Frozen DINOv2-S (fp32)", lat["dinov2_small_fp32_ms"], results["showdown"]["models"]["dinov2_small"]["ood_mean_auroc"], "#059669", "D", (-105, -15)),
        ("Frozen DINOv2-S (fp16)", lat["dinov2_small_fp16_ms"], results["showdown"]["models"]["dinov2_small"]["ood_mean_auroc"], "#10b981", "o", (8, -12)),
        ("DINOv2-Forma-JEPA (fp16)", lat["dinov2_forma_jepa_fp16_ms"], results["showdown"]["models"]["dinov2_forma_jepa"]["ood_mean_auroc"], "#2563eb", "^", (8, 5)),
        ("Forma-DFM-Tiny (fp32)", lat["forma_dfm_tiny_fp32_ms"], results["showdown"]["models"]["forma_dfm_tiny"]["ood_mean_auroc"], "#f59e0b", "p", (8, -14)),
        ("Forma-DFM-Tiny (fp16)", lat["forma_dfm_tiny_fp16_ms"], results["showdown"]["models"]["forma_dfm_tiny"]["ood_mean_auroc"], "#d97706", "*", (10, 4)),
    ]
    for name, ms, auc, col, mk, offset in pts:
        sz = 230 if mk == "*" else 95
        ax.scatter([ms], [auc], c=col, marker=mk, s=sz, edgecolors="#0f172a", linewidths=1.0, zorder=5)
        ax.annotate(
            f"{name}\n({ms:.2f} ms, {auc:.3f})",
            xy=(ms, auc),
            xytext=offset,
            textcoords="offset points",
            fontsize=7.6,
            fontweight="bold" if "Forma" in name else "normal",
            color="#0f172a",
        )
    ax.axvline(2.0, color="#d97706", ls="--", lw=1.3, alpha=0.85, label="2.0 ms Real-Time Target")
    ax.axvline(audit_ms, color="#dc2626", ls="-.", lw=1.4, alpha=0.85, label=f"Rust audit_mesh CPU ({audit_ms:.1f} ms/part)")
    ax.set_xscale("log")
    ax.set_xlim(0.7, max(audit_ms * 1.5, 35.0))
    ymin = min(p[2] for p in pts) - 0.045
    ymax = max(p[2] for p in pts) + 0.055
    ax.set_ylim(ymin, ymax)
    ax.set_xlabel("4-View NDT Inference Latency per Part (ms, log scale — lower is faster)", fontsize=9.3)
    ax.set_ylabel("Zero-Shot Real-STL Mean AUROC (higher is better)", fontsize=9.3)
    ax.set_title("(c) Speed vs. Accuracy Pareto Frontier (GPU Tensor Cores vs. Rust CPU Oracle)", fontsize=10.4, fontweight="bold", pad=8)
    ax.legend(fontsize=8.0, loc="lower left", framealpha=0.95)
    ax.grid(True, which="both", alpha=0.22)

    # (d) Rung 3A — 12-Pose Real-STL Autonomous Orientation Pass Rate & Overhang Reduction
    ax = axes[1, 1]
    r3a = results["rung3a_12pose_orient"]["methods"]
    m_ord = [
        ("as_imported_upright", "As-Imported\n(upright_0)", "#94a3b8"),
        ("random_orientation", "Random\nPose", "#64748b"),
        ("dinov2_small", "Frozen\nDINOv2-S", "#059669"),
        ("dinov2_forma_jepa", "DINOv2-\nForma-JEPA", "#2563eb"),
        ("forma_dfm_tiny", "Forma-DFM-\nTiny", "#d97706"),
        ("omniscient_oracle", "forma-print\nOracle", "#0f172a"),
    ]
    m_pres = [(k, lbl, col) for k, lbl, col in m_ord if k in r3a]
    mx = np.arange(len(m_pres))
    pr_vals = [r3a[k]["pass_rate_pct"] for k, _, _ in m_pres]
    oh_vals = [r3a[k]["mean_overhang_mm2"] for k, _, _ in m_pres]
    bw2 = 0.42
    bars_pr = ax.bar(mx - bw2 / 2, pr_vals, bw2, color=[c for _, _, c in m_pres], alpha=0.92, label="Printability Pass Rate (%) ↑")
    for rect, v in zip(bars_pr, pr_vals):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 1.4, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_ylim(0, max(max(pr_vals) + 22, 95))
    ax.set_ylabel("Real-STL Printability Pass Rate (%)", color="#1e293b", fontsize=9.3)
    ax.set_xticks(mx)
    ax.set_xticklabels([lbl for _, lbl, _ in m_pres], fontsize=8.0)

    ax2 = ax.twinx()
    bars_oh = ax2.bar(mx + bw2 / 2, oh_vals, bw2, color="#e11d48", alpha=0.32, hatch="//", edgecolor="#be123c", lw=0.8, label="Mean Overhang Area (mm²) ↓")
    for rect, v in zip(bars_oh, oh_vals):
        ax2.text(rect.get_x() + rect.get_width() / 2, v + max(oh_vals) * 0.025, f"{v:.0f}", ha="center", va="bottom", fontsize=7.2, color="#9f1239")
    ax2.set_ylim(0, max(oh_vals) * 1.32 + 10.0)
    ax2.set_ylabel("Mean Overhang Area (mm², lower is better)", color="#9f1239", fontsize=9.3)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.8, loc="upper left", framealpha=0.95)
    n3a = results["rung3a_12pose_orient"]["n_unique_meshes"]
    ax.set_title(f"(d) Rung 3A: Autonomous 12-Pose Real-STL Orientation ({n3a} Unseen Meshes)", fontsize=10.4, fontweight="bold", pad=8)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        f"Experiment 8 (Rung 3) — DINOv2-Forma-JEPA Adaptation, Patch Distillation & Autonomous 12-Pose Optimization ({results['hardware']['gpu_name']})",
        fontsize=12.6,
        fontweight="bold",
        y=0.992,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.968])
    fig.savefig(out_png, dpi=170)
    plt.close(fig)


def make_figure2_auto_orient_gallery(
    results: dict[str, Any],
    hm_dir: Path,
    out_png: Path,
) -> None:
    """Visual Before (upright_0 failing heatmap) vs After (Autonomous Visual 12-Pose Pick) across 6 real STLs."""
    rows = results["rung3a_12pose_orient"]["showcase"][:6]
    if not rows:
        return

    n = len(rows)
    ncols = 3
    nrows = int(math.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols * 2, figsize=(15.6, 3.8 * nrows + 1.3), dpi=165, facecolor="white")
    if nrows == 1:
        axes = axes[None, :]

    for idx in range(nrows * ncols):
        r = idx // ncols
        c_base = (idx % ncols) * 2
        if idx >= n:
            axes[r, c_base].axis("off")
            axes[r, c_base + 1].axis("off")
            continue
        item = rows[idx]
        bef = item["before"]
        aft = item["after"]
        img_b = np.array(Image.open(hm_dir / bef["heatmap_png"]))
        img_a = np.array(Image.open(hm_dir / aft["heatmap_png"]))

        ax_b = axes[r, c_base]
        ax_a = axes[r, c_base + 1]
        ax_b.imshow(img_b)
        ax_a.imshow(img_a)
        ax_b.set_xticks([]); ax_b.set_yticks([])
        ax_a.set_xticks([]); ax_a.set_yticks([])

        for sp in ax_b.spines.values():
            sp.set_edgecolor("#dc2626" if not bef["printable"] else "#059669")
            sp.set_linewidth(2.2)
        for sp in ax_a.spines.values():
            sp.set_edgecolor("#059669" if aft["printable"] else "#d97706")
            sp.set_linewidth(2.2)

        fn_short = item["filename"].replace(".stl", "").replace(".glb", "").replace(".obj", "")[:20]
        b_status = "PASS" if bef["printable"] else "FAIL"
        a_status = "PASS" if aft["printable"] else "IMPROVED"
        ax_b.set_title(
            f"{fn_short}\nBEFORE: upright_0 ({b_status})\nOH={bef['overhang_area_mm2']:.0f}mm², Bed={bef['bed_contact_mm2']:.0f}mm²",
            fontsize=8.2,
            fontweight="bold",
            color="#b91c1c" if not bef["printable"] else "#047857",
            pad=5,
        )
        ax_a.set_title(
            f"AFTER: {aft['orientation']} ({a_status})\nOH={aft['overhang_area_mm2']:.0f}mm², Bed={aft['bed_contact_mm2']:.0f}mm²\n(ΔOH={aft['overhang_area_mm2']-bef['overhang_area_mm2']:+.0f}mm²)",
            fontsize=8.2,
            fontweight="bold",
            color="#047857" if aft["printable"] else "#b45309",
            pad=5,
        )

    m_lbl = "Forma-DFM-Tiny" if rows[0].get("model_used") == "forma_dfm_tiny" else "DINOv2-Forma-JEPA"
    fig.suptitle(
        f"Rung 3A — Autonomous Visual 12-Pose Real-STL Orientation Optimizer ({m_lbl}, Zero Oracle Calls)\n"
        f"Before (As-Imported upright_0) vs. After (Top-1 Visual Pick) Verified by Exact forma-print Severity Heatmaps",
        fontsize=12.0,
        fontweight="bold",
        y=0.988,
    )
    plt.tight_layout(rect=[0.005, 0.01, 0.995, 0.925])
    fig.savefig(out_png, dpi=165)
    plt.close(fig)


def make_figure3_cad_repair(
    results: dict[str, Any],
    before_hm_dir: Path,
    after_hm_dir: Path,
    out_png: Path,
) -> None:
    """Visual Before (failing CAD heatmap) vs After (repaired CAD heatmap) across 6 families + convergence curve."""
    r3b = results["rung3b_cad_repair"]
    showcase = r3b["showcase"][:6]

    fig = plt.figure(figsize=(16.0, 10.6), dpi=165, facecolor="white")
    gs = fig.add_gridspec(3, 6, height_ratios=[1.0, 1.0, 1.05], hspace=0.42, wspace=0.18)

    # Top 2 rows: 6 diverse CAD family Before/After pairs (3 pairs per row x 2 panels each = 6 cols)
    for idx in range(min(6, len(showcase))):
        item = showcase[idx]
        row = idx // 3
        col = (idx % 3) * 2
        ax_b = fig.add_subplot(gs[row, col])
        ax_a = fig.add_subplot(gs[row, col + 1])

        img_b = np.array(Image.open(before_hm_dir / item["before"]["heatmap_png"]))
        img_a = np.array(Image.open(after_hm_dir / item["after"]["heatmap_png"]))
        ax_b.imshow(img_b)
        ax_a.imshow(img_a)
        ax_b.set_xticks([]); ax_b.set_yticks([])
        ax_a.set_xticks([]); ax_a.set_yticks([])
        for sp in ax_b.spines.values():
            sp.set_edgecolor("#dc2626")
            sp.set_linewidth(2.2)
        for sp in ax_a.spines.values():
            sp.set_edgecolor("#059669" if item["after"]["printable"] else "#d97706")
            sp.set_linewidth(2.2)

        fam_name = FAMILY_NAMES[int(item["family_id"]) % 7]
        b = item["before"]
        a = item["after"]
        b_def = [tag for flag, tag in [(b["thin_wall_flag"], "TW"), (b["overhang_flag"], "OH"), (b["bridge_flag"], "BR"), (b["bed_adhesion_flag"], "BED"), (b["floating_flag"], "FLT")] if flag]
        ax_b.set_title(
            f"{fam_name} — BEFORE (FAIL)\nDefects: {','.join(b_def) or 'DFM'} | w={b['min_wall_mm']:.2f}mm",
            fontsize=8.1, fontweight="bold", color="#b91c1c", pad=4,
        )
        a_lbl = "PASS" if a["printable"] else "PARTIAL"
        ax_a.set_title(
            f"AFTER ({a_lbl}) | w={a['min_wall_mm']:.2f}mm\nOH={b['overhang_area_mm2']:.0f}→{a['overhang_area_mm2']:.0f}mm², ΔV={item['vol_overhead_pct']:+.0f}%",
            fontsize=8.1, fontweight="bold", color="#047857" if a["printable"] else "#b45309", pad=4,
        )

    # Bottom row left (cols 0..2): Repair Convergence Curve across CEM iterations 0..5
    ax_c = fig.add_subplot(gs[2, 0:3])
    methods = r3b["methods"]
    curve_spec = [
        ("random_mutation", "Random Mutation (60 evals)", "#94a3b8", "--^"),
        ("forma_dfm_tiny", "Forma-DFM-Tiny (224px Visual Critic)", "#d97706", "-o"),
        ("dinov2_forma_jepa", "DINOv2-Forma-JEPA (224px Visual Critic)", "#2563eb", "-s"),
    ]
    for mk, lbl, col, fmt in curve_spec:
        if mk not in methods:
            continue
        ys = methods[mk]["iter_pass_rates_pct"]
        xs = np.arange(len(ys))
        ax_c.plot(xs, ys, fmt, color=col, lw=2.4, ms=6.5, label=f"{lbl} ({ys[-1]:.1f}%)")
        ax_c.annotate(f"{ys[-1]:.1f}%", xy=(xs[-1], ys[-1]), xytext=(5, 2), textcoords="offset points", fontsize=8.2, fontweight="bold", color=col)
    n_pts = max(len(methods[mk]["iter_pass_rates_pct"]) for mk, _, _, _ in curve_spec if mk in methods)
    cands_it = int(r3b.get("n_cands_per_iter", 12))
    ax_c.set_xlim(-0.15, n_pts - 0.45)
    ax_c.set_ylim(-3, 108)
    ax_c.set_xticks(range(n_pts))
    ax_c.set_xticklabels(
        ["Init\n(0)"] + [f"Iter {k}\n({k*cands_it})" for k in range(1, n_pts)],
        fontsize=8.5,
    )
    ax_c.set_xlabel("Closed-Loop Visual CEM Iteration (Cumulative Rust Candidates Evaluated, Zero Oracle)", fontsize=9.0)
    ax_c.set_ylabel("Outside-Judge Printability Pass Rate (%)", fontsize=9.0)
    ax_c.set_title("(a) Closed-Loop FAIL → PASS Repair Convergence (35 Held-Out Failing Parts)", fontsize=10.2, fontweight="bold", pad=6)
    ax_c.legend(fontsize=8.2, loc="upper left", framealpha=0.95)
    ax_c.grid(alpha=0.25)

    # Bottom row right (cols 3..5): Defect-by-Defect Elimination Rate
    ax_d = fig.add_subplot(gs[2, 3:6])
    d_keys = ["thin_wall", "overhangs", "bridges", "bed_adhesion", "floating_islands"]
    d_lbls = ["Thin Wall", "Overhangs", "Bridges", "Bed Adhesion", "Floating"]
    active_d = [k for k in d_keys if methods[r3b["showcase_method"]]["defect_elimination"][k]["initial_count"] > 0]
    active_lbl = [d_lbls[d_keys.index(k)] for k in active_d]
    dx = np.arange(len(active_d))
    bar_models = [
        ("random_mutation", "Random", "#94a3b8"),
        ("forma_dfm_tiny", "Forma-DFM-Tiny", "#d97706"),
        ("dinov2_forma_jepa", "DINOv2-Forma-JEPA", "#2563eb"),
    ]
    bar_models = [m for m in bar_models if m[0] in methods]
    bw = 0.76 / max(len(bar_models), 1)
    for mi, (mk, lbl, col) in enumerate(bar_models):
        vals = [methods[mk]["defect_elimination"][k]["elimination_pct"] or 0.0 for k in active_d]
        off = (mi - (len(bar_models) - 1) / 2.0) * bw
        b = ax_d.bar(dx + off, vals, bw * 0.90, color=col, alpha=0.92, label=lbl)
        for rect, v in zip(b, vals):
            ax_d.text(rect.get_x() + rect.get_width() / 2, v + 1.8, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax_d.set_ylim(0, 118)
    ax_d.set_xticks(dx)
    ax_d.set_xticklabels(active_lbl, fontsize=8.5)
    ax_d.set_ylabel("Defect Elimination Rate (%)", fontsize=9.0)
    ax_d.set_title("(b) Defect-by-Defect Elimination Rate (Verified by forma_print::audit_mesh)", fontsize=10.2, fontweight="bold", pad=6)
    ax_d.legend(fontsize=8.0, loc="upper right", framealpha=0.95)
    ax_d.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Rung 3B — Zero-Oracle Closed-Loop Autonomous Visual-Critic CAD Auto-Repair (Live Rust Forma + Visual Critic)\n"
        "Top: Before (Failing Red Heatmap) vs. After (Autonomous Parametric Repair Green Heatmap) Across 6 Mechanical Families",
        fontsize=12.0,
        fontweight="bold",
        y=0.988,
    )
    fig.subplots_adjust(left=0.045, right=0.985, top=0.905, bottom=0.065)
    fig.savefig(out_png, dpi=165)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--forma-jepa-bin", type=str, default="")
    p.add_argument("--real-mesh-dir", type=str, default="")
    p.add_argument("--model-b-ckpt", type=str, default="")
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--adapt-steps", type=int, default=450)
    p.add_argument("--adapt-batch", type=int, default=32)
    p.add_argument("--adapt-render-size", type=int, default=168)
    p.add_argument("--distill-steps", type=int, default=600)
    p.add_argument("--distill-batch", type=int, default=48)
    p.add_argument("--probe-tr-eps", type=int, default=2000)
    p.add_argument("--probe-id-eps", type=int, default=500)
    p.add_argument("--repair-parts", type=int, default=35)
    p.add_argument("--repair-iters", type=int, default=5)
    p.add_argument("--repair-cands", type=int, default=12)
    p.add_argument("--n-boot", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke-test", action="store_true", help="Fast local CPU end-to-end smoke test")
    p.add_argument("--keep-real-views", action="store_true", help="Keep native real-mesh quartets for the paired resolution check")
    p.add_argument("--plot-only", action="store_true", help="Re-render the 3 figures from existing out-dir JSON + showcase_heatmaps")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.plot_only:
        results = json.loads((out_dir / "exp8_rung3_results.json").read_text())
        sc_hm_dir = out_dir / "showcase_heatmaps"
        make_figure1_benchmarks(results, out_dir / "exp8_adapt_distill_benchmarks.png")
        make_figure2_auto_orient_gallery(results, sc_hm_dir / "orient12", out_dir / "exp8_auto_orient_real_stl.png")
        make_figure3_cad_repair(results, sc_hm_dir / "repair_before", sc_hm_dir / "repair_after", out_dir / "exp8_closed_loop_cad_repair.png")
        print(f"[exp8] Re-rendered 3 figures in {out_dir}", flush=True)
        return

    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)

    if args.smoke_test:
        args.adapt_steps = 4
        args.adapt_batch = 4
        args.adapt_render_size = 128
        args.distill_steps = 4
        args.distill_batch = 8
        args.probe_tr_eps = 48
        args.probe_id_eps = 16
        args.repair_parts = 7
        args.repair_iters = 2
        args.repair_cands = 4
        args.n_boot = 40

    t_all = time.perf_counter()
    hw = detect_hardware()
    device = torch.device("cuda" if (hw["device"] == "cuda" and not args.smoke_test) else "cpu")
    print(f"[exp8] Hardware: {hw['gpu_name']} ({hw['vram_gb']} GB) | Device: {device} | smoke={args.smoke_test}", flush=True)

    # ------------------------------------------------------------------
    # 0. Load Exp 7b Model B Checkpoint & Pretrained DINOv2-Small
    # ------------------------------------------------------------------
    model_b = build_vit_tiny_p8_wm(action_dim=6, seed=args.seed).to(device)
    ckpt_b = torch.load(args.model_b_ckpt, map_location=device, weights_only=False)
    model_b.load_state_dict(ckpt_b["state_dict"])
    model_b.eval()
    for prm in model_b.parameters():
        prm.requires_grad_(False)
    print(f"[exp8] Loaded Exp 7b Model B checkpoint from {args.model_b_ckpt}", flush=True)

    if args.smoke_test:
        torch.manual_seed(args.seed)
        dino_ref: nn.Module = TinySmokeDino(embed_dim=384, depth=12, heads=6).to(device).eval()
        for prm in dino_ref.parameters():
            prm.requires_grad_(False)
        dino_src = "smoke:TinySmokeDino"
    else:
        dino_ref, dino_src = load_dinov2_small(device)
    print(f"[exp8] Loaded frozen reference DINOv2-Small ({dino_src})", flush=True)

    # ------------------------------------------------------------------
    # 1. Stage 1: Model C — DINOv2-Forma-JEPA (Self-Supervised CAD Adaptation)
    # ------------------------------------------------------------------
    val_n = 8 if args.smoke_test else 32
    val_morph_px, val_morph_ac = generate_val_clips(
        args.forma_jepa_bin, "morph", val_n, args.adapt_render_size, seed=945_000, out_dir=out_dir / "tmp_val_m"
    )
    print(
        f"\n[exp8] === STAGE 1: Model C (DINOv2-Forma-JEPA) | {args.adapt_steps} steps x B={args.adapt_batch} x T=4 "
        f"= {args.adapt_steps * args.adapt_batch * 4:,} fresh 4D morph frames ===",
        flush=True,
    )
    dino_forma, dino_pred, hist_c, sec_c = train_model_c_dinov2_forma_jepa(
        dino_ref=dino_ref,
        bin_path=args.forma_jepa_bin,
        val_morph_px=val_morph_px,
        val_morph_ac=val_morph_ac,
        device=device,
        steps=args.adapt_steps,
        batch_size=args.adapt_batch,
        render_size=args.adapt_render_size,
        eval_every=max(1, args.adapt_steps // 6),
        chunk_episodes=16 if args.smoke_test else 128,
        seed=args.seed,
    )
    torch.save(
        {
            "backbone_state_dict": dino_forma.state_dict(),
            "predictor_state_dict": dino_pred.state_dict(),
            "dinov2_source": dino_src,
            "history": hist_c,
        },
        ckpt_dir / "dinov2_forma_jepa.pt",
    )
    del dino_pred, val_morph_px, val_morph_ac
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # 2. Stage 2: Model D — Distilled Forma-DFM-Tiny (ViT-Tiny-p8)
    # ------------------------------------------------------------------
    print(
        f"\n[exp8] === STAGE 2: Model D (Distilled Forma-DFM-Tiny) | {args.distill_steps} steps x B={args.distill_batch} "
        f"= {args.distill_steps * args.distill_batch:,} fresh 4-View NDT Quartet frames ===",
        flush=True,
    )
    val_q = generate_eval_quartet_split(
        args.forma_jepa_bin,
        episodes=8 if args.smoke_test else 24,
        size=224,
        seed=955_000,
        out_dir=out_dir / "tmp_val_q",
    )
    shutil.rmtree(out_dir / "tmp_val_q", ignore_errors=True)
    forma_tiny, distill_proj, hist_d, sec_d = train_model_d_distill_tiny(
        teacher_dino=dino_forma,
        model_b_init=model_b,
        bin_path=args.forma_jepa_bin,
        val_quartet_px=val_q["pixels"],
        device=device,
        steps=args.distill_steps,
        batch_size=args.distill_batch,
        eval_every=max(1, args.distill_steps // 6),
        chunk_episodes=8 if args.smoke_test else 80,
        seed=args.seed + 7,
    )
    torch.save(
        {
            "state_dict": forma_tiny.state_dict(),
            "distill_proj_state_dict": distill_proj.state_dict(),
            "preset": {**VIT_TINY_P8.__dict__, "img_size": 224, "pooled_patch_grid": 16},
            "history": hist_d,
        },
        ckpt_dir / "forma_dfm_tiny_distilled.pt",
    )
    del distill_proj, val_q
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # 3. Stage 3: 224px Real-STL Red-Team Showdown (CV-Tuned L2 Linear Probes)
    # ------------------------------------------------------------------
    print("\n[exp8] === STAGE 3: 224px Real-STL Red-Team Showdown & fp32/fp16 Latency Benchmarks ===", flush=True)
    t_s3 = time.perf_counter()
    probe_tr = generate_eval_quartet_split(
        args.forma_jepa_bin, args.probe_tr_eps, size=224, seed=910_000, out_dir=out_dir / "tmp_probe_tr224"
    )
    shutil.rmtree(out_dir / "tmp_probe_tr224", ignore_errors=True)
    probe_id = generate_eval_quartet_split(
        args.forma_jepa_bin, args.probe_id_eps, size=224, seed=920_000, out_dir=out_dir / "tmp_probe_id224"
    )
    shutil.rmtree(out_dir / "tmp_probe_id224", ignore_errors=True)

    real_4_dir = out_dir / "real_stl_audit_v2_224"
    subprocess.run(
        [
            args.forma_jepa_bin,
            "audit-meshes-v2",
            "--mesh-dir", args.real_mesh_dir,
            "--orient-set", "4",
            "--size", "224",
            "--out", str(real_4_dir),
        ],
        check=True,
    )
    real4_manifest = json.loads((real_4_dir / "manifest.json").read_text())
    n_real4 = int(real4_manifest["num_configs"])
    n_unique4 = int(real4_manifest["num_unique_meshes"])
    real4_px = np.fromfile(real_4_dir / "pixels.bin", dtype=np.uint8).reshape(n_real4, 4, 224, 224, 3)
    real4_st = np.fromfile(real_4_dir / "states.bin", dtype=np.float32).reshape(n_real4, 18)
    print(
        f"[exp8] 224px splits ready ({time.perf_counter()-t_s3:.1f}s) | "
        f"ID mm/px={probe_id['meta']['mm_per_px_median']:.3f} | "
        f"Real STLs={n_unique4} meshes -> {n_real4} configs (mm/px={real4_manifest['mm_per_px_median']:.3f}, "
        f"audit_mesh={real4_manifest['audit_mesh_ms_median']:.2f}ms/part)",
        flush=True,
    )

    # Exact fp32 AND fp16 latency benchmarks (ms/part for all 4 NDT views)
    lat = {
        "exp7b_model_b_fp32_ms": benchmark_model_4view_ms("vit", model_b, real4_px, device, use_fp16=False),
        "exp7b_model_b_fp16_ms": benchmark_model_4view_ms("vit", model_b, real4_px, device, use_fp16=True),
        "dinov2_small_fp32_ms": benchmark_model_4view_ms("dino", dino_ref, real4_px, device, use_fp16=False),
        "dinov2_small_fp16_ms": benchmark_model_4view_ms("dino", dino_ref, real4_px, device, use_fp16=True),
        "dinov2_forma_jepa_fp32_ms": benchmark_model_4view_ms("dino", dino_forma, real4_px, device, use_fp16=False),
        "dinov2_forma_jepa_fp16_ms": benchmark_model_4view_ms("dino", dino_forma, real4_px, device, use_fp16=True),
        "forma_dfm_tiny_fp16_single_part_ms": benchmark_model_4view_ms("vit", forma_tiny, real4_px, device, use_fp16=True, batch_parts=1),
        "forma_dfm_tiny_fp32_ms": benchmark_model_4view_ms("vit", forma_tiny, real4_px, device, use_fp16=False),
        "forma_dfm_tiny_fp16_ms": benchmark_model_4view_ms("vit", forma_tiny, real4_px, device, use_fp16=True),
        "forma_print_audit_cpu_ms": float(real4_manifest["audit_mesh_ms_median"]),
    }
    lat["forma_tiny_fp16_speedup_vs_audit_cpu"] = round(
        lat["forma_print_audit_cpu_ms"] / max(lat["forma_dfm_tiny_fp16_ms"], 1e-4), 1
    )
    lat["forma_tiny_fp16_speedup_vs_dinov2_fp32"] = round(
        lat["dinov2_small_fp32_ms"] / max(lat["forma_dfm_tiny_fp16_ms"], 1e-4), 1
    )
    print(f"[exp8] Latency (ms/part, 4 NDT views): {json.dumps(lat)}", flush=True)

    # Extract frozen features for all 4 showdown models & fit CV-tuned L2-regularized linear probes
    model_specs = [
        ("exp7b_model_b", "vit", model_b, False),
        ("dinov2_small", "dino", dino_ref, True),
        ("dinov2_forma_jepa", "dino", dino_forma, True),
        ("forma_dfm_tiny", "vit", forma_tiny, True),
    ]
    ood_active = [k for k, col in DFM_CHECKS if len(np.unique((real4_st[:, col] > 0.5).astype(int))) >= 2]
    y_ood_by_check = {k: (real4_st[:, col] > 0.5).astype(np.int64) for k, col in DFM_CHECKS}

    probe_banks: dict[str, LinearProbeBank] = {}
    showdown_models: dict[str, Any] = {}
    preds_ood_4: dict[str, dict[str, np.ndarray]] = {}

    for mkey, mkind, mobj, use_fp16 in model_specs:
        t_ex = time.perf_counter()
        if mkind == "vit":
            X_tr = extract_vit_pmm_from_224(mobj, probe_tr["pixels"], device, use_fp16=use_fp16)
            X_id = extract_vit_pmm_from_224(mobj, probe_id["pixels"], device, use_fp16=use_fp16)
            X_oo = extract_vit_pmm_from_224(mobj, real4_px, device, use_fp16=use_fp16)
        else:
            X_tr = extract_dino_pmm_from_224(mobj, probe_tr["pixels"], device, use_fp16=use_fp16)
            X_id = extract_dino_pmm_from_224(mobj, probe_id["pixels"], device, use_fp16=use_fp16)
            X_oo = extract_dino_pmm_from_224(mobj, real4_px, device, use_fp16=use_fp16)

        bank, cv_aucs = fit_cv_linear_probe_bank(
            X_tr,
            probe_tr["states"],
            device=device,
            c_grid=(1e-3, 1e-2, 1e-1) if args.smoke_test else (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0),
            n_folds=3 if args.smoke_test else 5,
        )
        probe_banks[mkey] = bank
        if mkey == "forma_dfm_tiny":
            bank.save(ckpt_dir / "forma_dfm_tiny_probes.npz")

        p_id_map = bank.predict_all(X_id)
        p_oo_map = bank.predict_all(X_oo)
        preds_ood_4[mkey] = p_oo_map

        per_chk = {}
        id_aucs, oo_aucs = [], []
        for cname, col in DFM_CHECKS:
            y_id = (probe_id["states"][:, col] > 0.5).astype(np.int64)
            y_oo = y_ood_by_check[cname]
            m_id = compute_binary_metrics(y_id, p_id_map[cname]) if len(np.unique(y_id)) >= 2 else {"auroc": 0.5, "macro_f1": 0.0, "acc": 0.5, "pr_auc": 0.5}
            m_oo = compute_binary_metrics(y_oo, p_oo_map[cname]) if len(np.unique(y_oo)) >= 2 else {"auroc": 0.5, "macro_f1": 0.0, "acc": 0.5, "pr_auc": 0.5}
            per_chk[cname] = {
                "cv_auroc": cv_aucs[cname],
                "best_C": bank.best_c[cname],
                "id_auroc": round(m_id["auroc"], 4),
                "id_f1": round(m_id["macro_f1"], 4),
                "ood_auroc": round(m_oo["auroc"], 4),
                "ood_f1": round(m_oo["macro_f1"], 4),
            }
            id_aucs.append(m_id["auroc"])
            if cname in ood_active:
                oo_aucs.append(m_oo["auroc"])

        cont_res = {}
        for cname, col in CONT_TARGETS:
            r_id = fast_ridge_probe(X_tr, probe_tr["states"][:, col], X_id, probe_id["states"][:, col])
            r_oo = fast_ridge_probe(X_tr, probe_tr["states"][:, col], X_oo, real4_st[:, col])
            cont_res[cname] = {
                "id_r2": round(r_id["r2"], 4),
                "ood_r2": round(r_oo["r2"], 4),
                "ood_mae": round(r_oo["mae"], 4),
            }

        orient4 = eval_orientation_picker(p_oo_map["printable"], real4_st, real4_manifest["entries"])
        showdown_models[mkey] = {
            "feat_dim": int(X_tr.shape[1]),
            "id_mean_auroc": round(float(np.mean(id_aucs)), 4),
            "ood_mean_auroc": round(float(np.mean(oo_aucs)), 4),
            "id_mean_cont_r2": round(float(np.mean([cont_res[c]["id_r2"] for c, _ in CONT_TARGETS])), 4),
            "per_check": per_chk,
            "continuous": cont_res,
            "orient_4pose": {k: v for k, v in orient4.items() if k != "per_group_hits"},
        }
        print(
            f"[exp8 showdown] {mkey:18s} ({time.perf_counter()-t_ex:4.1f}s) | "
            f"ID_AUC={showdown_models[mkey]['id_mean_auroc']:.4f} | "
            f"REAL_STL_AUC={showdown_models[mkey]['ood_mean_auroc']:.4f} "
            f"(pr={per_chk['printable']['ood_auroc']:.3f} oh={per_chk['overhangs']['ood_auroc']:.3f} "
            f"br={per_chk['bridges']['ood_auroc']:.3f} tw={per_chk['thin_wall']['ood_auroc']:.3f} "
            f"ba={per_chk['bed_adhesion']['ood_auroc']:.3f} fl={per_chk['floating_islands']['ood_auroc']:.3f}) | "
            f"4pose={orient4['acc_pct']:.1f}%",
            flush=True,
        )

    boot_res = bootstrap_exp8_ood(
        preds_by_model=preds_ood_4,
        y_by_check=y_ood_by_check,
        active_checks=ood_active,
        real_st=real4_st,
        entries=real4_manifest["entries"],
        n_boot=args.n_boot,
    )
    print(f"[exp8 paired bootstrap mean AUROC]: {json.dumps(boot_res['paired_mean_auroc'], indent=2)}", flush=True)

    # Free large probe pixel arrays before Rung 3A & 3B
    del probe_tr, probe_id, real4_px
    if not args.keep_real_views:
        (real_4_dir / "pixels.bin").unlink()

    # ------------------------------------------------------------------
    # 4. Stage 4: Rung 3A — Autonomous 12-Pose Real-STL Orientation Optimizer
    # ------------------------------------------------------------------
    print("\n[exp8] === STAGE 4: Rung 3A — Autonomous 12-Pose Real-STL Print-Orientation Optimizer ===", flush=True)
    real_12_dir = out_dir / "real_stl_audit_12pose"
    subprocess.run(
        [
            args.forma_jepa_bin,
            "audit-meshes-v2",
            "--mesh-dir", args.real_mesh_dir,
            "--orient-set", "12",
            "--scales", "62",
            "--size", "224",
            "--out", str(real_12_dir),
            "--save-heatmaps",
        ],
        check=True,
    )
    man12 = json.loads((real_12_dir / "manifest.json").read_text())
    n12 = int(man12["num_configs"])
    px12 = np.fromfile(real_12_dir / "pixels.bin", dtype=np.uint8).reshape(n12, 4, 224, 224, 3)
    st12 = np.fromfile(real_12_dir / "states.bin", dtype=np.float32).reshape(n12, 18)

    preds12: dict[str, dict[str, np.ndarray]] = {}
    for mkey, mkind, mobj, use_fp16 in [
        ("dinov2_small", "dino", dino_ref, True),
        ("dinov2_forma_jepa", "dino", dino_forma, True),
        ("forma_dfm_tiny", "vit", forma_tiny, True),
    ]:
        X12 = (
            extract_vit_pmm_from_224(mobj, px12, device, use_fp16=use_fp16)
            if mkind == "vit"
            else extract_dino_pmm_from_224(mobj, px12, device, use_fp16=use_fp16)
        )
        preds12[mkey] = probe_banks[mkey].predict_all(X12)

    rung3a = run_rung3a_12pose_orient(
        manifest_12=man12,
        states_12=st12,
        preds_by_model=preds12,
        lat_ms_per_pose={
            "dinov2_small": lat["dinov2_small_fp16_ms"],
            "dinov2_forma_jepa": lat["dinov2_forma_jepa_fp16_ms"],
            "forma_dfm_tiny": lat["forma_dfm_tiny_fp16_ms"],
        },
    )
    print(f"[exp8 Rung 3A 12-pose results]: {json.dumps(rung3a['methods'], indent=2)}", flush=True)
    del px12
    if (real_12_dir / "pixels.bin").exists():
        (real_12_dir / "pixels.bin").unlink()

    # ------------------------------------------------------------------
    # 5. Stage 5: Rung 3B — Closed-Loop Autonomous Visual-Critic CAD Auto-Repair
    # ------------------------------------------------------------------
    print(
        f"\n[exp8] === STAGE 5: Rung 3B — Closed-Loop Zero-Oracle CAD Auto-Repair "
        f"({args.repair_parts} failing parts x {args.repair_iters} iters x {args.repair_cands} cands) ===",
        flush=True,
    )
    repair_dir = out_dir / "rung3b_repair"
    repair_dir.mkdir(exist_ok=True)
    cohort = json.loads((EXP_DIR / "exp8_repair_cohort.json").read_text())
    if not 1 <= args.repair_parts <= len(cohort):
        raise ValueError(f"repair-parts must be between 1 and {len(cohort)}")
    init_reqs = cohort[:args.repair_parts]
    init_vols = call_eval_morph_batch(
        args.forma_jepa_bin, init_reqs, 128, repair_dir / "initial_geometry"
    )["volumes"]

    def make_visual_score_fn(mkind: str, mobj: nn.Module, bank: LinearProbeBank) -> Any:
        def _score(px: np.ndarray, v_cand: np.ndarray, v_init: np.ndarray) -> np.ndarray:
            feats = (
                extract_vit_pmm_from_224(mobj, px, device, use_fp16=True)
                if mkind == "vit"
                else extract_dino_pmm_from_224(mobj, px, device, use_fp16=True)
            )
            pr = bank.predict_all(feats)
            vol_excess = np.maximum(0.0, (v_cand - v_init) / np.maximum(v_init, 1.0) - 0.25)
            return (
                pr["printable"]
                - 0.15 * pr["overhangs"]
                - 0.15 * pr["thin_wall"]
                - 0.15 * pr["bridges"]
                - 0.15 * pr["floating_islands"]
                - 0.10 * vol_excess
            )
        return _score

    res_rand = run_visual_cad_repair(
        "random_mutation", init_reqs, init_vols, args.forma_jepa_bin, repair_dir,
        score_fn=None, render_size=128, n_iters=args.repair_iters, n_cands=args.repair_cands, seed=101,
    )
    res_tiny = run_visual_cad_repair(
        "forma_dfm_tiny", init_reqs, init_vols, args.forma_jepa_bin, repair_dir,
        score_fn=make_visual_score_fn("vit", forma_tiny, probe_banks["forma_dfm_tiny"]),
        render_size=224, n_iters=args.repair_iters, n_cands=args.repair_cands, seed=101,
    )
    res_dino = run_visual_cad_repair(
        "dinov2_forma_jepa", init_reqs, init_vols, args.forma_jepa_bin, repair_dir,
        score_fn=make_visual_score_fn("dino", dino_forma, probe_banks["dinov2_forma_jepa"]),
        render_size=224, n_iters=args.repair_iters, n_cands=args.repair_cands, seed=101,
    )

    baseline = call_eval_morph_batch(
        args.forma_jepa_bin, init_reqs, 128, repair_dir / "repair_before_audit",
        audit=True, save_heatmaps=True,
    )
    init_states = baseline["states"]
    init_entries = baseline["meta"]["entries"]
    if init_states[:, 1].any():
        raise ValueError("Fixed failure cohort no longer matches the outside judge")
    sum_rand = summarize_repair_outcome(init_states, init_vols, res_rand)
    sum_tiny = summarize_repair_outcome(init_states, init_vols, res_tiny)
    sum_dino = summarize_repair_outcome(init_states, init_vols, res_dino)

    # Pick showcase method (prefer forma_dfm_tiny if >= dinov2_forma_jepa or within 5%, else best)
    showcase_run = res_tiny if sum_tiny["final_pass_pct"] >= sum_dino["final_pass_pct"] - 5.0 else res_dino
    showcase_mname = showcase_run["method"]
    repair_showcase: list[dict[str, Any]] = []
    seen_fams: set[int] = set()
    # First pick 1 repaired PASS part per distinct family (up to 6 diverse families!)
    for tier in (1, 2):
        for i in range(len(init_reqs)):
            if len(repair_showcase) >= 6:
                break
            fam = int(init_reqs[i]["family_id"])
            ent_a = showcase_run["final_entries"][i]
            if tier == 1 and (not ent_a["printable"] or fam in seen_fams):
                continue
            if tier == 2 and any(s["part_index"] == i for s in repair_showcase):
                continue
            vol_ov = 100.0 * (float(showcase_run["final_vols"][i]) - float(init_vols[i])) / max(float(init_vols[i]), 1e-3)
            repair_showcase.append(
                {
                    "part_index": i,
                    "family_id": fam,
                    "before": init_entries[i],
                    "after": ent_a,
                    "vol_overhead_pct": round(vol_ov, 1),
                }
            )
            seen_fams.add(fam)

    rung3b_summary = {
        "n_parts": len(init_reqs),
        "n_iters": args.repair_iters,
        "n_cands_per_iter": args.repair_cands,
        "showcase_method": showcase_mname,
        "methods": {
            "random_mutation": sum_rand,
            "forma_dfm_tiny": sum_tiny,
            "dinov2_forma_jepa": sum_dino,
        },
        "showcase": repair_showcase,
    }
    print(f"[exp8 Rung 3B CAD Auto-Repair results]: {json.dumps(rung3b_summary['methods'], indent=2)}", flush=True)

    # ------------------------------------------------------------------
    # 6. Assemble Complete JSON + Copy Showcase Heatmaps + Render 3 Figures
    # ------------------------------------------------------------------
    results: dict[str, Any] = {
        "hardware": hw,
        "dinov2_source": dino_src,
        "smoke_test": args.smoke_test,
        "total_elapsed_sec": round(time.perf_counter() - t_all, 1),
        "stage1_model_c_adapt": {
            "steps": args.adapt_steps,
            "batch_size": args.adapt_batch,
            "fresh_frames": args.adapt_steps * args.adapt_batch * 4,
            "train_sec": round(sec_c, 1),
            "history": hist_c,
        },
        "stage2_model_d_distill": {
            "steps": args.distill_steps,
            "batch_size": args.distill_batch,
            "input_px": 224,
            "patch_size": 8,
            "pooled_grid": 16,
            "encoder_parameters": sum(p.numel() for p in forma_tiny.encoder.parameters()),
            "fresh_frames": args.distill_steps * args.distill_batch,
            "train_sec": round(sec_d, 1),
            "history": hist_d,
        },
        "latency_ms_per_part": lat,
        "showdown": {
            "resolution_px": 224,
            "probe_tr_eps": args.probe_tr_eps,
            "probe_id_eps": args.probe_id_eps,
            "num_unique_real_meshes": n_unique4,
            "num_real_stl_configs": n_real4,
            "mm_per_px_median": real4_manifest["mm_per_px_median"],
            "ood_active_checks": ood_active,
            "models": showdown_models,
            "bootstrap": boot_res,
        },
        "rung3a_12pose_orient": rung3a,
        "rung3b_cad_repair": rung3b_summary,
    }

    (out_dir / "exp8_rung3_results.json").write_text(json.dumps(results, indent=2))

    # Copy ONLY the selected showcase heatmaps into out_dir/showcase_heatmaps/ so tarball stays tiny & portable!
    sc_hm_dir = out_dir / "showcase_heatmaps"
    (sc_hm_dir / "orient12").mkdir(parents=True, exist_ok=True)
    (sc_hm_dir / "repair_before").mkdir(parents=True, exist_ok=True)
    (sc_hm_dir / "repair_after").mkdir(parents=True, exist_ok=True)
    for item in rung3a["showcase"]:
        for key in ("before", "after"):
            hp = item[key].get("heatmap_png")
            if hp and (real_12_dir / "heatmaps" / hp).exists():
                shutil.copy2(real_12_dir / "heatmaps" / hp, sc_hm_dir / "orient12" / hp)
    for item in repair_showcase:
        bp = item["before"].get("heatmap_png")
        ap = item["after"].get("heatmap_png")
        if bp and (repair_dir / "repair_before_audit" / "heatmaps" / bp).exists():
            shutil.copy2(repair_dir / "repair_before_audit" / "heatmaps" / bp, sc_hm_dir / "repair_before" / bp)
        if ap and (repair_dir / f"repair_after_{showcase_mname}" / "heatmaps" / ap).exists():
            shutil.copy2(repair_dir / f"repair_after_{showcase_mname}" / "heatmaps" / ap, sc_hm_dir / "repair_after" / ap)

    # Render all 3 publication-grade figures
    make_figure1_benchmarks(results, out_dir / "exp8_adapt_distill_benchmarks.png")
    make_figure2_auto_orient_gallery(results, sc_hm_dir / "orient12", out_dir / "exp8_auto_orient_real_stl.png")
    make_figure3_cad_repair(results, sc_hm_dir / "repair_before", sc_hm_dir / "repair_after", out_dir / "exp8_closed_loop_cad_repair.png")

    print(f"\n[exp8] DONE in {(time.perf_counter()-t_all)/60:.2f} min! Outputs saved to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
