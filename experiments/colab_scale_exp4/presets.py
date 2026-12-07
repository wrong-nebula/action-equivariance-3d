"""Hardware detection, ViT architecture presets, and Colab GPU budget profiles."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class ModelPreset:
    name: str
    img_size: int
    patch_size: int
    embed_dim: int
    enc_depth: int
    enc_heads: int
    pred_depth: int
    pred_heads: int
    mlp_ratio: float = 4.0

    @property
    def grid_size(self) -> int:
        return self.img_size // self.patch_size

    @property
    def num_patches(self) -> int:
        return self.grid_size * self.grid_size


MODEL_PRESETS: dict[str, ModelPreset] = {
    "vit-micro": ModelPreset(
        name="vit-micro",
        img_size=64,
        patch_size=8,
        embed_dim=96,
        enc_depth=4,
        enc_heads=4,
        pred_depth=2,
        pred_heads=4,
        mlp_ratio=2.0,
    ),
    "vit-tiny": ModelPreset(
        name="vit-tiny",
        img_size=128,
        patch_size=16,
        embed_dim=192,
        enc_depth=12,
        enc_heads=3,
        pred_depth=4,
        pred_heads=6,
        mlp_ratio=4.0,
    ),
    "vit-small-128": ModelPreset(
        name="vit-small-128",
        img_size=128,
        patch_size=16,
        embed_dim=384,
        enc_depth=12,
        enc_heads=6,
        pred_depth=6,
        pred_heads=6,
        mlp_ratio=4.0,
    ),
    "vit-small-224": ModelPreset(
        name="vit-small-224",
        img_size=224,
        patch_size=14,
        embed_dim=384,
        enc_depth=12,
        enc_heads=6,
        pred_depth=6,
        pred_heads=6,
        mlp_ratio=4.0,
    ),
    "vit-base-224": ModelPreset(
        name="vit-base-224",
        img_size=224,
        patch_size=16,
        embed_dim=768,
        enc_depth=12,
        enc_heads=12,
        pred_depth=6,
        pred_heads=8,
        mlp_ratio=4.0,
    ),
}


@dataclass(frozen=True)
class BudgetPreset:
    name: str
    model_preset: str
    batch_size: int
    total_steps: int
    drop_ratio: float
    lr: float
    muon_lr: float
    sigreg_weight: float
    sigreg_num_proj: int
    history_size: int
    clip_steps: int
    chunk_episodes: int
    eval_every: int
    eval_episodes: int
    precision: str  # auto | bf16 | fp16 | fp32
    compile_model: bool
    viewpoint_aug: bool
    est_wall_minutes: str
    target_hardware: str


BUDGET_PRESETS: dict[str, BudgetPreset] = {
    "smoke": BudgetPreset(
        name="smoke",
        model_preset="vit-micro",
        batch_size=16,
        total_steps=16,
        drop_ratio=0.50,
        lr=1.5e-3,
        muon_lr=1.2e-2,
        sigreg_weight=0.06,
        sigreg_num_proj=256,
        history_size=3,
        clip_steps=4,
        chunk_episodes=24,
        eval_every=8,
        eval_episodes=24,
        precision="fp32",
        compile_model=False,
        viewpoint_aug=True,
        est_wall_minutes="~0.5 min (CPU)",
        target_hardware="Local CPU / CI smoke test",
    ),
    "t4-15m": BudgetPreset(
        name="t4-15m",
        model_preset="vit-tiny",
        batch_size=48,
        total_steps=800,
        drop_ratio=0.0,
        lr=1.0e-3,
        muon_lr=1.0e-2,
        sigreg_weight=0.06,
        sigreg_num_proj=512,
        history_size=3,
        clip_steps=4,
        chunk_episodes=96,
        eval_every=200,
        eval_episodes=100,
        precision="fp32",
        compile_model=False,
        viewpoint_aug=False,
        est_wall_minutes="~9-10 min total (both envs + eval)",
        target_hardware="Colab T4 (16 GB VRAM, fp32)",
    ),
    "l4-45m": BudgetPreset(
        name="l4-45m",
        model_preset="vit-small-128",
        batch_size=64,
        total_steps=3500,
        drop_ratio=0.50,
        lr=8.0e-4,
        muon_lr=8.0e-3,
        sigreg_weight=0.06,
        sigreg_num_proj=1024,
        history_size=3,
        clip_steps=4,
        chunk_episodes=144,
        eval_every=350,
        eval_episodes=160,
        precision="bf16",
        compile_model=True,
        viewpoint_aug=True,
        est_wall_minutes="~35-45 min total",
        target_hardware="Colab L4 (24 GB VRAM, bf16)",
    ),
    "a100-2h": BudgetPreset(
        name="a100-2h",
        model_preset="vit-small-224",
        batch_size=64,
        total_steps=8000,
        drop_ratio=0.60,
        lr=6.0e-4,
        muon_lr=6.0e-3,
        sigreg_weight=0.06,
        sigreg_num_proj=1024,
        history_size=3,
        clip_steps=4,
        chunk_episodes=192,
        eval_every=500,
        eval_episodes=200,
        precision="bf16",
        compile_model=True,
        viewpoint_aug=True,
        est_wall_minutes="~90-120 min total",
        target_hardware="Colab A100 (40/80 GB VRAM, bf16)",
    ),
    "a100-vitb": BudgetPreset(
        name="a100-vitb",
        model_preset="vit-base-224",
        batch_size=48,
        total_steps=6000,
        drop_ratio=0.65,
        lr=5.0e-4,
        muon_lr=5.0e-3,
        sigreg_weight=0.06,
        sigreg_num_proj=1024,
        history_size=3,
        clip_steps=4,
        chunk_episodes=160,
        eval_every=500,
        eval_episodes=200,
        precision="bf16",
        compile_model=True,
        viewpoint_aug=True,
        est_wall_minutes="~110-140 min total",
        target_hardware="Colab A100 40/80 GB (ViT-Base 86M)",
    ),
}


def detect_hardware() -> dict[str, Any]:
    """Detect active accelerator, VRAM, recommended precision, and recommended preset."""
    info: dict[str, Any] = {
        "device": "cpu",
        "gpu_name": "CPU",
        "vram_gb": 0.0,
        "bf16_supported": False,
        "recommended_precision": "fp32",
        "recommended_preset": "smoke",
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        vram_gb = props.total_memory / (1024**3)
        name = props.name
        bf16_ok = bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
        info["device"] = "cuda"
        info["gpu_name"] = name
        info["vram_gb"] = round(vram_gb, 1)
        info["bf16_supported"] = bf16_ok
        info["recommended_precision"] = "bf16" if bf16_ok else "fp16"
        upper = name.upper()
        if "A100" in upper or "H100" in upper or vram_gb >= 36.0:
            info["recommended_preset"] = "a100-2h"
        elif "L4" in upper or "A10" in upper or "V100" in upper or vram_gb >= 20.0:
            info["recommended_preset"] = "l4-45m"
        else:
            info["recommended_preset"] = "t4-15m"
    elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        info["device"] = "mps"
        info["gpu_name"] = "Apple Silicon MPS"
        info["recommended_precision"] = "fp32"
        info["recommended_preset"] = "smoke"
    return info


def resolve_amp_dtype(precision: str, device: torch.device) -> tuple[torch.dtype | None, bool]:
    """Return (autocast_dtype_or_None, use_grad_scaler)."""
    if device.type != "cuda":
        return None, False
    p = precision.lower()
    if p == "auto":
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16, False
        return torch.float16, True
    if p == "bf16":
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16, False
        return torch.float16, True
    if p == "fp16":
        return torch.float16, True
    return None, False


def preset_summary_dict(preset_name: str) -> dict[str, Any]:
    bp = BUDGET_PRESETS[preset_name]
    mp = MODEL_PRESETS[bp.model_preset]
    return {
        "budget": asdict(bp),
        "model": asdict(mp),
        "total_fresh_clips": bp.total_steps * bp.batch_size,
        "total_fresh_frames": bp.total_steps * bp.batch_size * bp.clip_steps,
    }
