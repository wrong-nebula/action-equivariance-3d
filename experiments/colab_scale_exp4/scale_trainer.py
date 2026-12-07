"""Scaled LeVJEPA 1.6 (arXiv:2612.06223) GPU + Fresh-CPU Streaming Trainer for Forma Exp 4.

Implements:
  - Muon (5-step Newton-Schulz) on 2D hidden matrices + AdamW on 1D/embeddings
  - SIGReg(weight=0.06) isotropic Gaussian regularization (AMP-safe FP32)
  - Random patch token dropping (`--drop-ratio 0.0..0.75`) via native ViTEncoder `mask_indices`
  - Background CPU producer thread streaming 100% fresh online Forma trajectories (0% repeat)
  - T4 (fp16 + GradScaler), L4/A100 (bf16 + torch.compile), and local CPU fallback (`--smoke-test`)
  - Optional Google Drive mirroring and Hugging Face Hub checkpoint export
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import shutil
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

THIS_DIR = Path(__file__).resolve().parent
EXP_ROOT = THIS_DIR.parent
for p in (str(THIS_DIR), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from cleanjepa import JEPAWorldModel, SIGReg, ViTEncoder, latent_diagnostics, rollout_mse
from cleanjepa.utils import eval_mode
from presets import (
    BUDGET_PRESETS,
    MODEL_PRESETS,
    ModelPreset,
    detect_hardware,
    resolve_amp_dtype,
)
from streams import (
    ENV_ACTION_DIM,
    AsyncFreshFormaStream,
    generate_eval_dataset,
    normalize_clip_tensor,
)
from train_utils import Muon


def build_scaled_world_model(
    action_dim: int,
    mp: ModelPreset,
    history_size: int = 3,
    seed: int = 0,
) -> JEPAWorldModel:
    """Build a CleanJepa JEPAWorldModel matching a scaled ViT preset."""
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
        history_size=history_size,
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


def encode_pixels_with_patch_drop(
    wm: JEPAWorldModel,
    pixels: torch.Tensor,
    drop_ratio: float = 0.0,
) -> torch.Tensor:
    """Encode (B, T, C, H, W) -> (B, T, D), optionally dropping random patch tokens.

    Uses CleanJepa's native `ViTEncoder(..., mask_indices=...)` so dropped tokens never
    enter self-attention blocks, yielding 2-4x wall-clock speedup at 50-75% drop ratios.
    """
    if drop_ratio <= 0.0:
        return wm.encode_pixels(pixels)

    B, T = pixels.shape[:2]
    flat = pixels.reshape(B * T, *pixels.shape[2:])
    enc = wm.encoder
    num_patches = enc.grid_size * enc.grid_size
    keep = max(4, min(num_patches, int(round(num_patches * (1.0 - drop_ratio)))))

    # Sample independent random kept patch indices per frame
    rand_scores = torch.rand(B * T, num_patches, device=flat.device)
    keep_idx = torch.topk(rand_scores, k=keep, dim=1, largest=False, sorted=False).indices
    feat = enc(flat, mask_indices=keep_idx, return_tokens=wm.representation, pool=wm.pool)
    emb = wm.projector(feat)
    return emb.reshape(B, T, wm.embed_dim)


def split_muon_adamw_params(model: nn.Module) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Partition parameters per LeVJEPA 1.6 (Muon on 2D hidden weights, AdamW on 1D/embeddings)."""
    muon_params: list[nn.Parameter] = []
    adam_params: list[nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        lname = name.lower()
        if p.ndim == 2 and not any(k in lname for k in ("pos", "cls", "patch", "embed", "norm", "bias")):
            muon_params.append(p)
        else:
            adam_params.append(p)
    return muon_params, adam_params


def make_warmup_cosine_lambda(warmup_steps: int, total_steps: int, min_factor: float = 0.05):
    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(max(warmup_steps, 1))
        progress = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        progress = min(max(progress, 0.0), 1.0)
        return min_factor + 0.5 * (1.0 - min_factor) * (1.0 + math.cos(math.pi * progress))

    return lr_lambda


@torch.no_grad()
def compute_patch_pca_coherence_device(
    model: nn.Module,
    pixels_u8: np.ndarray,
    device: torch.device,
    batch_size: int = 64,
    amp_dtype: torch.dtype | None = None,
) -> tuple[np.ndarray, float]:
    """Device-aware Patch-Token PCA RGB & Spatial Coherence (arXiv:2612.06223)."""
    enc = model.encoder if isinstance(model, JEPAWorldModel) else model
    tokens_list = []
    ac_ctx = (
        torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
        if amp_dtype is not None
        else contextlib.nullcontext()
    )
    with eval_mode(model), ac_ctx:
        for i in range(0, len(pixels_u8), batch_size):
            batch_u8 = torch.from_numpy(np.ascontiguousarray(pixels_u8[i : i + batch_size]))
            x = normalize_clip_tensor(batch_u8.permute(0, 3, 1, 2).float().div_(255.0)).to(device)
            tok = enc(x, return_tokens="patches", pool=1)
            tokens_list.append(tok.float().cpu())

    toks = torch.cat(tokens_list, dim=0)  # (N, P, D)
    N, P, D = toks.shape
    G = int(round(math.sqrt(P)))

    t_norm = F.normalize(toks, dim=-1)
    sim_all = torch.bmm(t_norm, t_norm.transpose(1, 2))
    eye = torch.eye(P, dtype=torch.bool).unsqueeze(0)
    all_pair_mean = sim_all.masked_fill(eye, 0.0).sum(dim=(1, 2)) / max(P * (P - 1), 1)

    grid_t = t_norm.reshape(N, G, G, D)
    h_sim = (grid_t[:, :, :-1] * grid_t[:, :, 1:]).sum(dim=-1).mean(dim=(1, 2))
    v_sim = (grid_t[:, :-1, :] * grid_t[:, 1:, :]).sum(dim=-1).mean(dim=(1, 2))
    nbr_mean = 0.5 * (h_sim + v_sim)
    coherence = float((nbr_mean - all_pair_mean).mean().item())

    flat = toks.reshape(-1, D).numpy().astype(np.float64)
    flat_c = flat - flat.mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(flat_c, full_matrices=False)
    proj3 = (flat_c @ Vt[:3].T).reshape(N, G, G, 3)
    lo = np.percentile(proj3, 2, axis=(0, 1, 2), keepdims=True)
    hi = np.percentile(proj3, 98, axis=(0, 1, 2), keepdims=True)
    rgb_maps = np.clip((proj3 - lo) / np.maximum(hi - lo, 1e-6), 0.0, 1.0).astype(np.float32)
    return rgb_maps, coherence


@torch.no_grad()
def evaluate_validation_snapshot(
    wm: JEPAWorldModel,
    eval_data: dict[str, Any],
    device: torch.device,
    amp_dtype: torch.dtype | None = None,
    max_clips: int = 64,
    coherence_frames: int = 48,
) -> dict[str, float]:
    """Compute validation latent rank, std, rollout MSE, and Patch-Token spatial coherence."""
    clips_px_u8 = eval_data["clips_px"][:max_clips]
    clips_ac = torch.from_numpy(eval_data["clips_ac"][:max_clips]).to(device)
    px_01 = torch.from_numpy(np.ascontiguousarray(clips_px_u8)).permute(0, 1, 4, 2, 3).float().div_(255.0)
    px = normalize_clip_tensor(px_01).to(device)

    ac_ctx = (
        torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
        if amp_dtype is not None
        else contextlib.nullcontext()
    )
    with eval_mode(wm), ac_ctx:
        emb = wm.encode_pixels(px).float()
        rm = rollout_mse(wm, px, clips_ac, init_steps=1)

    diag = latent_diagnostics(emb.cpu())
    _, coh = compute_patch_pca_coherence_device(
        wm,
        eval_data["pixels"][:coherence_frames],
        device=device,
        batch_size=min(32, coherence_frames),
        amp_dtype=amp_dtype,
    )
    return {
        "eff_rank": round(float(diag["eff_rank"]), 3),
        "emb_std": round(float(diag["emb_std"]), 4),
        "rollout_mse_1": round(float(rm["rollout_mse_1"]), 4),
        "rollout_mse_mean": round(float(rm["rollout_mse_mean"]), 4),
        "patch_coherence": round(float(coh), 4),
    }


def mirror_to_drive(src_path: Path, drive_dir: Path | None) -> None:
    if drive_dir is None:
        return
    try:
        drive_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_path, drive_dir / src_path.name)
    except Exception as exc:
        print(f"[warn] Drive mirror failed for {src_path.name}: {exc}", flush=True)


def push_to_hf_hub(local_dir: Path, hf_repo: str | None) -> None:
    if not hf_repo:
        return
    try:
        from huggingface_hub import HfApi
    except ImportError:
        print("[warn] huggingface_hub not installed; skipping Hub export.", flush=True)
        return
    try:
        api = HfApi()
        api.create_repo(repo_id=hf_repo, exist_ok=True)
        api.upload_folder(folder_path=str(local_dir), repo_id=hf_repo, repo_type="model")
        print(f"[hf_hub] Uploaded artifacts from {local_dir} -> https://huggingface.co/{hf_repo}", flush=True)
    except Exception as exc:
        print(f"[warn] Hugging Face Hub upload failed: {exc}", flush=True)


def save_checkpoint(
    path: Path,
    wm: JEPAWorldModel,
    env: str,
    mp: ModelPreset,
    history_size: int,
    step: int,
    extra: dict[str, Any] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw_model = getattr(wm, "_orig_mod", wm)
    payload: dict[str, Any] = {
        "env": env,
        "step": step,
        "action_dim": ENV_ACTION_DIM[env],
        "history_size": history_size,
        "model_preset": asdict(mp),
        "state_dict": {k: v.detach().cpu() for k, v in raw_model.state_dict().items()},
    }
    if extra:
        payload["meta"] = extra
    torch.save(payload, path)


def load_checkpoint(path: Path, device: torch.device | str = "cpu") -> tuple[JEPAWorldModel, dict[str, Any]]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    mp = ModelPreset(**ckpt["model_preset"])
    wm = build_scaled_world_model(
        action_dim=int(ckpt["action_dim"]),
        mp=mp,
        history_size=int(ckpt.get("history_size", 3)),
        seed=0,
    )
    wm.load_state_dict(ckpt["state_dict"])
    wm.to(device)
    wm.eval()
    return wm, ckpt


def train_env_scaled(
    env: str,
    mp: ModelPreset,
    out_dir: Path,
    *,
    batch_size: int,
    total_steps: int,
    drop_ratio: float,
    lr: float,
    muon_lr: float,
    sigreg_weight: float = 0.06,
    sigreg_num_proj: int = 512,
    history_size: int = 3,
    clip_steps: int = 4,
    chunk_episodes: int = 96,
    eval_every: int = 200,
    eval_episodes: int = 64,
    precision: str = "auto",
    compile_model: bool = False,
    viewpoint_aug: bool = True,
    seed: int = 42,
    bin_path: str | Path | None = None,
    init_checkpoint: Path | None = None,
    resume_from_weights: bool = False,
    varied_cad_views: bool = False,
    drive_dir: Path | None = None,
) -> dict[str, Any]:
    """Train a single scaled LeVJEPA 1.6 world model with async fresh Forma streaming."""
    hw = detect_hardware()
    device = torch.device(hw["device"] if hw["device"] != "mps" else "cpu")
    amp_dtype, use_scaler = resolve_amp_dtype(precision, device)

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    torch.manual_seed(seed)
    np.random.seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    action_dim = ENV_ACTION_DIM[env]
    wm = build_scaled_world_model(action_dim=action_dim, mp=mp, history_size=history_size, seed=seed).to(device)
    start_step = 0
    if resume_from_weights and init_checkpoint is None:
        raise ValueError("A weights checkpoint is required to resume")
    if init_checkpoint is not None:
        payload = torch.load(init_checkpoint, map_location="cpu", weights_only=True)
        if payload["env"] != env or payload["model_preset"] != asdict(mp):
            raise ValueError("Initialization checkpoint does not match training environment and model")
        wm.load_state_dict(payload["state_dict"])
        if resume_from_weights:
            start_step = int(payload["step"])
            if not 0 < start_step < total_steps:
                raise ValueError("Checkpoint step must be between zero and total_steps")
    n_params = sum(p.numel() for p in wm.parameters())

    if compile_model and device.type == "cuda" and hasattr(torch, "compile"):
        try:
            wm = torch.compile(wm)  # type: ignore[assignment]
            print(f"[{env}] Enabled torch.compile on {hw['gpu_name']}", flush=True)
        except Exception as exc:
            print(f"[{env}] torch.compile skipped ({exc})", flush=True)

    sigreg = SIGReg(num_proj=sigreg_num_proj).to(device)
    muon_params, adam_params = split_muon_adamw_params(wm)
    opt_muon = Muon(muon_params, lr=muon_lr, momentum=0.95, weight_decay=1e-4)
    opt_adam = torch.optim.AdamW(adam_params, lr=lr, weight_decay=1e-4)
    optimizers = [opt_muon, opt_adam]

    warmup_steps = max(1, int(0.05 * total_steps))
    schedule = make_warmup_cosine_lambda(warmup_steps, total_steps)
    schedulers = [
        torch.optim.lr_scheduler.LambdaLR(o, lr_lambda=lambda step: schedule(start_step + step))
        for o in optimizers
    ]
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    print(
        f"\n[{env}] Starting LeVJEPA 1.6 ({mp.name}, {mp.img_size}x{mp.img_size}, p={mp.patch_size}, "
        f"{n_params / 1e6:.2f}M params) on {hw['gpu_name']} ({precision} -> {amp_dtype or 'fp32'}) | "
        f"steps={total_steps}, B={batch_size}, drop={drop_ratio:.2f}, SIGReg={sigreg_weight}",
        flush=True,
    )

    # Fixed held-out validation split (disjoint seed range 700_000+)
    eval_data = generate_eval_dataset(
        env=env,
        episodes=eval_episodes,
        steps=max(8, clip_steps * 2),
        img_size=mp.img_size,
        seed=700_000 + seed,
        bin_path=bin_path,
    )
    before_snap = evaluate_validation_snapshot(wm, eval_data, device=device, amp_dtype=amp_dtype)
    print(
        f"[{env}] BEFORE: rank={before_snap['eff_rank']:.1f} std={before_snap['emb_std']:.3f} "
        f"rMSE1={before_snap['rollout_mse_1']:.3f} coh={before_snap['patch_coherence']:+.4f}",
        flush=True,
    )

    log_path = out_dir / f"{env}_train_log.jsonl"
    log_rows: list[dict[str, Any]] = []
    step_ms_list: list[float] = []

    H = min(history_size, clip_steps - 1)
    t_train_start = time.perf_counter()

    # Skip the partly consumed chunk when restarting to avoid repeating any clips.
    skip_chunks = math.ceil(start_step * batch_size / (3 * chunk_episodes))
    with AsyncFreshFormaStream(
        env=env,
        img_size=mp.img_size,
        clip_steps=clip_steps,
        steps_per_ep=clip_steps * 3,
        chunk_episodes=chunk_episodes,
        seed_base=100_000 + seed * 10_000 + skip_chunks + (0 if env == "cad3d" else 500_000),
        prefetch_chunks=3,
        varied_cad_views=varied_cad_views,
        viewpoint_aug=viewpoint_aug,
        bin_path=bin_path,
    ) as stream:
        wm.train()
        running_pred, running_reg, running_tot = [], [], []
        for step in range(start_step + 1, total_steps + 1):
            ts0 = time.perf_counter()
            px, act = stream.next_batch(batch_size)
            px = px.to(device, non_blocking=(device.type == "cuda"))
            act = act.to(device, non_blocking=(device.type == "cuda"))

            for o in optimizers:
                o.zero_grad(set_to_none=True)

            ac_ctx = (
                torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
                if amp_dtype is not None
                else contextlib.nullcontext()
            )
            with ac_ctx:
                emb = encode_pixels_with_patch_drop(wm, px, drop_ratio=drop_ratio)
                act_emb = wm.encode_actions(act)
                pred = wm.predict(emb[:, :H], act_emb[:, :H])
                pred_loss = F.mse_loss(pred, emb[:, 1 : H + 1])
                reg_out = sigreg(emb)
                reg_loss = reg_out[0] if isinstance(reg_out, tuple) else reg_out
                loss = pred_loss + sigreg_weight * reg_loss

            if use_scaler:
                scaler.scale(loss).backward()
                for o in optimizers:
                    scaler.unscale_(o)
                torch.nn.utils.clip_grad_norm_(wm.parameters(), 2.0)
                for o in optimizers:
                    scaler.step(o)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(wm.parameters(), 2.0)
                for o in optimizers:
                    o.step()
            for sc in schedulers:
                sc.step()

            if device.type == "cuda":
                torch.cuda.synchronize()
            step_ms = (time.perf_counter() - ts0) * 1000.0
            step_ms_list.append(step_ms)
            running_pred.append(float(pred_loss.detach()))
            running_reg.append(float(reg_loss.detach()))
            running_tot.append(float(loss.detach()))

            if step % eval_every == 0 or step == total_steps:
                snap = evaluate_validation_snapshot(wm, eval_data, device=device, amp_dtype=amp_dtype)
                elapsed = time.perf_counter() - t_train_start
                gpu_mem_gb = (
                    round(torch.cuda.max_memory_allocated() / (1024**3), 2) if device.type == "cuda" else 0.0
                )
                row = {
                    "env": env,
                    "step": step,
                    "elapsed_sec": round(elapsed, 2),
                    "ms_per_step": round(float(np.median(step_ms_list[-eval_every:])), 2),
                    "clips_per_sec": round(((step - start_step) * batch_size) / max(elapsed, 1e-6), 1),
                    "fresh_frames_seen": step * batch_size * clip_steps,
                    "rust_stream_fps": round(stream.stats.rust_fps, 1),
                    "queue_wait_sec": round(stream.stats.queue_wait_sec, 3),
                    "pred_loss": round(float(np.mean(running_pred)), 4),
                    "reg_loss": round(float(np.mean(running_reg)), 4),
                    "total_loss": round(float(np.mean(running_tot)), 4),
                    "gpu_mem_gb": gpu_mem_gb,
                    **snap,
                }
                log_rows.append(row)
                with log_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row) + "\n")
                print(
                    f"[{env} st {step:4d}/{total_steps}] loss={row['total_loss']:.4f} "
                    f"(pred={row['pred_loss']:.4f} reg={row['reg_loss']:.3f}) | "
                    f"rank={row['eff_rank']:5.1f} std={row['emb_std']:.3f} rMSE1={row['rollout_mse_1']:.3f} "
                    f"coh={row['patch_coherence']:+.4f} | {row['ms_per_step']:.1f}ms/st "
                    f"stream={row['rust_stream_fps']:.0f}fps",
                    flush=True,
                )
                running_pred.clear()
                running_reg.clear()
                running_tot.clear()

                # Save periodic checkpoint
                ckpt_path = ckpt_dir / f"{env}_levjepa16.pt"
                save_checkpoint(ckpt_path, wm, env, mp, history_size, step, extra=row)
                mirror_to_drive(ckpt_path, drive_dir)
                wm.train()

        stream_summary = {
            "total_chunks": stream.stats.total_chunks,
            "total_fresh_frames_generated": stream.stats.total_fresh_frames,
            "rust_stream_fps": round(stream.stats.rust_fps, 1),
            "queue_wait_sec": round(stream.stats.queue_wait_sec, 3),
        }

    total_sec = time.perf_counter() - t_train_start
    after_snap = log_rows[-1] if log_rows else evaluate_validation_snapshot(wm, eval_data, device=device, amp_dtype=amp_dtype)
    summary = {
        "env": env,
        "hardware": hw,
        "model_preset": asdict(mp),
        "params": n_params,
        "precision": str(amp_dtype or "fp32"),
        "batch_size": batch_size,
        "total_steps": total_steps,
        "segment_start_step": start_step,
        "optimizer_restarted_at_step": start_step if resume_from_weights else None,
        "skipped_stream_chunks": skip_chunks,
        "segment_fresh_frames": (total_steps - start_step) * batch_size * clip_steps,
        "drop_ratio": drop_ratio,
        "sigreg_weight": sigreg_weight,
        "fresh_clips_trained": total_steps * batch_size,
        "fresh_frames_trained": total_steps * batch_size * clip_steps,
        "train_sec": round(total_sec, 2),
        "ms_per_step_median": round(float(np.median(step_ms_list)) if step_ms_list else 0.0, 2),
        "stream": stream_summary,
        "before": before_snap,
        "after": after_snap,
        "checkpoint": str(ckpt_dir / f"{env}_levjepa16.pt"),
        "history": log_rows,
    }
    sum_path = out_dir / f"{env}_train_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    mirror_to_drive(sum_path, drive_dir)
    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Forma + CleanJepa Scaled LeVJEPA 1.6 Trainer")
    p.add_argument("--preset", type=str, default="auto", choices=["auto", *BUDGET_PRESETS.keys()])
    p.add_argument("--smoke-test", action="store_true", help="Shortcut for --preset smoke on CPU")
    p.add_argument("--env", type=str, default="both", choices=["cad3d", "dock3d", "pose3d", "both"])
    p.add_argument("--model", type=str, default=None, choices=list(MODEL_PRESETS.keys()))
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--drop-ratio", type=float, default=None, help="Random patch token drop ratio [0.0, 0.75]")
    p.add_argument("--sigreg-weight", type=float, default=None)
    p.add_argument("--precision", type=str, default=None, choices=["auto", "bf16", "fp16", "fp32"])
    p.add_argument("--compile", action="store_true", default=None)
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--no-viewpoint-aug", action="store_true")
    p.add_argument("--eval-every", type=int, default=None)
    p.add_argument("--eval-episodes", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", type=str, default=str(THIS_DIR / "runs" / "latest"))
    p.add_argument("--forma-jepa-bin", type=str, default=None)
    p.add_argument("--drive-dir", type=str, default=None, help="Optional Google Drive backup folder")
    p.add_argument("--hf-repo", type=str, default=None, help="Optional Hugging Face Hub repo_id")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    hw = detect_hardware()
    preset_name = "smoke" if args.smoke_test else (hw["recommended_preset"] if args.preset == "auto" else args.preset)
    bp = BUDGET_PRESETS[preset_name]
    mp = MODEL_PRESETS[args.model or bp.model_preset]

    drop_ratio = bp.drop_ratio if args.drop_ratio is None else float(np.clip(args.drop_ratio, 0.0, 0.75))
    compile_flag = False if args.no_compile else (bp.compile_model if args.compile is None else bool(args.compile))
    out_dir = Path(args.out_dir)
    drive_dir = Path(args.drive_dir) if args.drive_dir else None

    envs = ["cad3d", "dock3d"] if args.env == "both" else [args.env]
    all_summaries: dict[str, Any] = {"preset": preset_name, "hardware": hw, "envs": {}}

    for env in envs:
        res = train_env_scaled(
            env=env,
            mp=mp,
            out_dir=out_dir,
            batch_size=args.batch_size or bp.batch_size,
            total_steps=args.steps or bp.total_steps,
            drop_ratio=drop_ratio,
            lr=bp.lr,
            muon_lr=bp.muon_lr,
            sigreg_weight=bp.sigreg_weight if args.sigreg_weight is None else args.sigreg_weight,
            sigreg_num_proj=bp.sigreg_num_proj,
            history_size=bp.history_size,
            clip_steps=bp.clip_steps,
            chunk_episodes=bp.chunk_episodes,
            eval_every=args.eval_every or bp.eval_every,
            eval_episodes=args.eval_episodes or bp.eval_episodes,
            precision=args.precision or bp.precision,
            compile_model=compile_flag,
            viewpoint_aug=(not args.no_viewpoint_aug) and bp.viewpoint_aug,
            seed=args.seed,
            bin_path=args.forma_jepa_bin,
            drive_dir=drive_dir,
        )
        all_summaries["envs"][env] = res

    manifest = out_dir / "train_manifest.json"
    manifest.write_text(json.dumps(all_summaries, indent=2), encoding="utf-8")
    mirror_to_drive(manifest, drive_dir)
    push_to_hf_hub(out_dir, args.hf_repo)
    print(f"\n[done] Saved scaled LeVJEPA 1.6 run manifest -> {manifest}", flush=True)


if __name__ == "__main__":
    main()
