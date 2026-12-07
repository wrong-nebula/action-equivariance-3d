"""All-4-Directions Scaled Evaluation Suite for Experiment 4 (Forma + CleanJepa LeVJEPA 1.6).

Evaluates Untrained (Before) vs Trained LeVJEPA 1.6 (After) across:
  - Direction 1: CAD-Native Vision Backbone (volume, surface_area, bore_r, min_wall,
                 section_area, Euler genus g, + arXiv:2612.06223 Patch-Token PCA & coherence)
  - Direction 2: Zero-CAD Visual QA & DFM / Printability Screening (thin-wall risk,
                 breakthrough risk, tight assembly clearance risk, composite DFM fail —
                 Linear & MLP heads with Accuracy, Macro-F1, Precision, Recall, AUROC, PR-AUC)
  - Direction 3: Contact-Aware Robotics & VLA Perception (3D pose x/y/z, BVH socket &
                 obstacle clearance R^2/MAE, 4-way classify_contact Acc & Macro-F1)
  - Direction 4: Fast (~2 ms) Geometry-Aware Visual Critic (latent distance vs exact 3D IoU
                 Pearson r / Spearman rho + latency ms) & Closed-Loop CEM/MPPI Inverse CAD
                 Refiner via live pure-Rust `FormaServer`
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr
from torch import nn

THIS_DIR = Path(__file__).resolve().parent
EXP_ROOT = THIS_DIR.parent
for p in (str(THIS_DIR), str(EXP_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from cleanjepa import CEMSolver, JEPAWorldModel, MPPISolver
from cleanjepa.utils import eval_mode
from forma_env import FormaServer, analytic_cad3d_iou, ensure_mpl_config
from presets import MODEL_PRESETS, ModelPreset, detect_hardware, resolve_amp_dtype
from scale_trainer import (
    build_scaled_world_model,
    compute_patch_pca_coherence_device,
    load_checkpoint,
)
from streams import (
    compute_cad3d_derived_invariants,
    compute_dock3d_dfm_and_contact,
    generate_eval_dataset,
    normalize_clip_tensor,
    resolve_forma_jepa_bin,
)
from train_utils import linear_cls_probe_metrics, ridge_probe_metrics

ensure_mpl_config()
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Pure-NumPy / PyTorch Metrics & Frozen Probes (zero sklearn dependency)
# ---------------------------------------------------------------------------


def binary_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact trapezoidal ROC-AUC for binary labels."""
    y = (y_true > 0.5).astype(np.int64)
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y[order]
    tps = np.cumsum(y_sorted)
    fps = np.cumsum(1 - y_sorted)
    tpr = np.concatenate([[0.0], tps / n_pos])
    fpr = np.concatenate([[0.0], fps / n_neg])
    return float(np.trapezoid(tpr, fpr))


def binary_pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Average Precision (step-wise PR-AUC) for binary labels."""
    y = (y_true > 0.5).astype(np.int64)
    n_pos = int(y.sum())
    if n_pos == 0:
        return 0.0
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y[order]
    tps = np.cumsum(y_sorted)
    prec = tps / np.arange(1, len(y_sorted) + 1)
    return float((prec * y_sorted).sum() / n_pos)


def binary_qa_probe(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    head: str = "linear",
    steps: int = 240,
) -> dict[str, float]:
    """Train a frozen-feature binary QA head (linear or 2-layer MLP) and compute QA metrics."""
    mu = X_train.mean(axis=0, keepdims=True)
    sd = X_train.std(axis=0, keepdims=True) + 1e-6
    Xt = torch.from_numpy(((X_train - mu) / sd).astype(np.float32))
    Xv = torch.from_numpy(((X_val - mu) / sd).astype(np.float32))
    yt = torch.from_numpy(y_train.astype(np.float32))
    yv = y_val.astype(np.int64)

    pos = float((yt > 0.5).sum().item())
    neg = float((yt <= 0.5).sum().item())
    if pos == 0 or neg == 0:
        return {
            "acc": float((yv == int(pos > 0)).mean()),
            "macro_f1": 0.5,
            "precision": 0.0,
            "recall": 0.0,
            "auroc": 0.5,
            "pr_auc": float(yv.mean()),
            "pos_rate": float(yv.mean()),
        }

    pos_weight = torch.tensor([min(max(neg / max(pos, 1.0), 0.25), 4.0)], dtype=torch.float32)

    torch.manual_seed(0)
    D = Xt.size(1)
    if head == "mlp":
        model: nn.Module = nn.Sequential(
            nn.Linear(D, min(128, max(32, D // 2))),
            nn.LayerNorm(min(128, max(32, D // 2))),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(min(128, max(32, D // 2)), 1),
        )
        lr = 1.5e-2
    else:
        model = nn.Linear(D, 1)
        lr = 4e-2

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    model.train()
    for _ in range(steps):
        logits = model(Xt).squeeze(-1)
        loss = F.binary_cross_entropy_with_logits(logits, yt, pos_weight=pos_weight)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(Xv).squeeze(-1)).numpy()
    preds = (probs >= 0.5).astype(np.int64)

    tp = float(((preds == 1) & (yv == 1)).sum())
    fp = float(((preds == 1) & (yv == 0)).sum())
    fn = float(((preds == 0) & (yv == 1)).sum())
    tn = float(((preds == 0) & (yv == 0)).sum())

    acc = float((preds == yv).mean())
    precision = tp / max(tp + fp, 1e-9)
    recall = tp / max(tp + fn, 1e-9)
    f1_pos = 2 * tp / max(2 * tp + fp + fn, 1e-9)
    f1_neg = 2 * tn / max(2 * tn + fp + fn, 1e-9)
    macro_f1 = 0.5 * (f1_pos + f1_neg)
    return {
        "acc": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "auroc": round(binary_auroc(yv, probs), 4),
        "pr_auc": round(binary_pr_auc(yv, probs), 4),
        "pos_rate": round(float(yv.mean()), 4),
    }


@torch.no_grad()
def encode_frames_device(
    model: nn.Module,
    pixels_u8: np.ndarray,
    device: torch.device,
    batch_size: int = 64,
    amp_dtype: torch.dtype | None = None,
) -> np.ndarray:
    """Encode (N, H, W, 3) uint8 -> (N, D) float32 on CUDA or CPU."""
    out = []
    ac_ctx = (
        torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
        if amp_dtype is not None
        else contextlib.nullcontext()
    )
    with eval_mode(model), ac_ctx:
        for i in range(0, len(pixels_u8), batch_size):
            batch_u8 = torch.from_numpy(np.ascontiguousarray(pixels_u8[i : i + batch_size]))
            x = normalize_clip_tensor(batch_u8.permute(0, 3, 1, 2).float().div_(255.0)).to(device)
            if isinstance(model, JEPAWorldModel):
                z = model.encode_pixels(x.unsqueeze(1)).squeeze(1)
                if z.ndim == 3:
                    z = z.mean(dim=1)
            else:
                z = model(x, return_tokens="cls")
            out.append(z.float().cpu().numpy())
    return np.concatenate(out, axis=0)


def split_episodes_mask(ep_idx: np.ndarray, val_fraction: float = 0.30, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    eps = np.unique(ep_idx)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(eps)
    n_val = max(2, int(round(len(eps) * val_fraction)))
    val_eps = set(perm[:n_val].tolist())
    val_mask = np.isin(ep_idx, list(val_eps))
    return ~val_mask, val_mask


# ---------------------------------------------------------------------------
# Direction 1: CAD-Native Vision Backbone + Patch-Token PCA Coherence
# ---------------------------------------------------------------------------


def eval_direction_1_cad_backbone(
    models: dict[str, JEPAWorldModel],
    cad_data: dict[str, Any],
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray]:
    tr_m, va_m = split_episodes_mask(cad_data["episode_idx"], val_fraction=0.30, seed=11)
    inv = compute_cad3d_derived_invariants(cad_data["gt_states"])
    tr_px, va_px = cad_data["pixels"][tr_m], cad_data["pixels"][va_m]

    results: dict[str, Any] = {}
    pca_maps_by_model: dict[str, np.ndarray] = {}
    val_embs_by_model: dict[str, np.ndarray] = {}

    sample_n = min(48, len(va_px))
    sample_px = va_px[:sample_n]

    for label, model in models.items():
        Z_tr = encode_frames_device(model, tr_px, device=device, amp_dtype=amp_dtype)
        Z_va = encode_frames_device(model, va_px, device=device, amp_dtype=amp_dtype)
        val_embs_by_model[label] = Z_va

        p_vol = ridge_probe_metrics(Z_tr, inv["volume"][tr_m], Z_va, inv["volume"][va_m])
        p_area = ridge_probe_metrics(Z_tr, inv["surface_area"][tr_m], Z_va, inv["surface_area"][va_m])
        p_br = ridge_probe_metrics(Z_tr, inv["bore_r"][tr_m], Z_va, inv["bore_r"][va_m])
        p_wall = ridge_probe_metrics(Z_tr, inv["min_wall"][tr_m], Z_va, inv["min_wall"][va_m])
        p_sec = ridge_probe_metrics(Z_tr, inv["section_area"][tr_m], Z_va, inv["section_area"][va_m])
        p_gen = linear_cls_probe_metrics(Z_tr, inv["genus"][tr_m], Z_va, inv["genus"][va_m], num_classes=2)

        rgb_maps, coh = compute_patch_pca_coherence_device(
            model, sample_px, device=device, batch_size=min(32, sample_n), amp_dtype=amp_dtype
        )
        pca_maps_by_model[label] = rgb_maps

        agg = float(
            np.mean([
                max(p_vol["r2"], 0.0),
                max(p_area["r2"], 0.0),
                max(p_br["r2"], 0.0),
                max(p_wall["r2"], 0.0),
                max(p_sec["r2"], 0.0),
                p_gen["acc"],
            ])
        )
        results[label] = {
            "volume_r2": round(p_vol["r2"], 4),
            "volume_mae": round(p_vol["mae"], 4),
            "surface_area_r2": round(p_area["r2"], 4),
            "bore_r_r2": round(p_br["r2"], 4),
            "min_wall_r2": round(p_wall["r2"], 4),
            "section_area_r2": round(p_sec["r2"], 4),
            "genus_acc": round(p_gen["acc"], 4),
            "genus_macro_f1": round(p_gen["macro_f1"], 4),
            "patch_spatial_coherence": round(coh, 4),
            "mean_cad_score": round(agg, 4),
        }
    return results, pca_maps_by_model, val_embs_by_model, sample_px


# ---------------------------------------------------------------------------
# Direction 2: Zero-CAD Visual QA & DFM / Printability Screening
# ---------------------------------------------------------------------------


def eval_direction_2_dfm_qa(
    cad_models: dict[str, JEPAWorldModel],
    dock_models: dict[str, JEPAWorldModel],
    cad_data: dict[str, Any],
    dock_data: dict[str, Any],
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> dict[str, Any]:
    cad_tr_m, cad_va_m = split_episodes_mask(cad_data["episode_idx"], val_fraction=0.30, seed=11)
    dock_tr_m, dock_va_m = split_episodes_mask(dock_data["episode_idx"], val_fraction=0.30, seed=13)
    cad_inv = compute_cad3d_derived_invariants(cad_data["gt_states"])
    dock_inv = compute_dock3d_dfm_and_contact(dock_data["gt_states"])

    out: dict[str, Any] = {}
    for label in cad_models:
        Zc_tr = encode_frames_device(cad_models[label], cad_data["pixels"][cad_tr_m], device=device, amp_dtype=amp_dtype)
        Zc_va = encode_frames_device(cad_models[label], cad_data["pixels"][cad_va_m], device=device, amp_dtype=amp_dtype)
        Zd_tr = encode_frames_device(dock_models[label], dock_data["pixels"][dock_tr_m], device=device, amp_dtype=amp_dtype)
        Zd_va = encode_frames_device(dock_models[label], dock_data["pixels"][dock_va_m], device=device, amp_dtype=amp_dtype)

        tasks = {
            "thin_wall_risk": (Zc_tr, cad_inv["thin_wall_risk"][cad_tr_m], Zc_va, cad_inv["thin_wall_risk"][cad_va_m]),
            "breakthrough_risk": (Zc_tr, cad_inv["breakthrough_risk"][cad_tr_m], Zc_va, cad_inv["breakthrough_risk"][cad_va_m]),
            "overall_dfm_fail": (Zc_tr, cad_inv["overall_dfm_fail"][cad_tr_m], Zc_va, cad_inv["overall_dfm_fail"][cad_va_m]),
            "tight_clearance_risk": (Zd_tr, dock_inv["tight_clearance_risk"][dock_tr_m], Zd_va, dock_inv["tight_clearance_risk"][dock_va_m]),
        }

        per_head: dict[str, dict[str, Any]] = {"linear": {}, "mlp": {}}
        for hname in ("linear", "mlp"):
            aurocs, f1s = [], []
            for tname, (Xtr, ytr, Xva, yva) in tasks.items():
                m = binary_qa_probe(Xtr, ytr, Xva, yva, head=hname)
                per_head[hname][tname] = m
                aurocs.append(m["auroc"])
                f1s.append(m["macro_f1"])
            per_head[hname]["mean_auroc"] = round(float(np.mean(aurocs)), 4)
            per_head[hname]["mean_macro_f1"] = round(float(np.mean(f1s)), 4)
        out[label] = per_head
    return out


# ---------------------------------------------------------------------------
# Direction 3: Contact-Aware Robotics & VLA Perception
# ---------------------------------------------------------------------------


def eval_direction_3_robotics_contact(
    dock_models: dict[str, JEPAWorldModel],
    dock_data: dict[str, Any],
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> dict[str, Any]:
    tr_m, va_m = split_episodes_mask(dock_data["episode_idx"], val_fraction=0.30, seed=13)
    inv = compute_dock3d_dfm_and_contact(dock_data["gt_states"])
    tr_px, va_px = dock_data["pixels"][tr_m], dock_data["pixels"][va_m]

    out: dict[str, Any] = {}
    for label, model in dock_models.items():
        Z_tr = encode_frames_device(model, tr_px, device=device, amp_dtype=amp_dtype)
        Z_va = encode_frames_device(model, va_px, device=device, amp_dtype=amp_dtype)

        p_pose = ridge_probe_metrics(Z_tr, inv["pose_xyz"][tr_m], Z_va, inv["pose_xyz"][va_m])
        p_sock_clr = ridge_probe_metrics(Z_tr, inv["clr_socket"][tr_m], Z_va, inv["clr_socket"][va_m])
        p_obs_clr = ridge_probe_metrics(Z_tr, inv["clr_obstacle"][tr_m], Z_va, inv["clr_obstacle"][va_m])
        p_cnt = linear_cls_probe_metrics(
            Z_tr, inv["contact_socket"][tr_m], Z_va, inv["contact_socket"][va_m], num_classes=4
        )
        _, coh = compute_patch_pca_coherence_device(
            model, va_px[: min(48, len(va_px))], device=device, batch_size=32, amp_dtype=amp_dtype
        )
        agg = float(
            np.mean([
                max(p_pose["r2"], 0.0),
                max(p_sock_clr["r2"], 0.0),
                max(p_obs_clr["r2"], 0.0),
                p_cnt["acc"],
            ])
        )
        out[label] = {
            "pose_xyz_r2": round(p_pose["r2"], 4),
            "pose_xyz_mae": round(p_pose["mae"], 4),
            "clr_socket_r2": round(p_sock_clr["r2"], 4),
            "clr_socket_mae": round(p_sock_clr["mae"], 4),
            "clr_obstacle_r2": round(p_obs_clr["r2"], 4),
            "clr_obstacle_mae": round(p_obs_clr["mae"], 4),
            "contact_4way_acc": round(p_cnt["acc"], 4),
            "contact_4way_macro_f1": round(p_cnt["macro_f1"], 4),
            "patch_spatial_coherence": round(coh, 4),
            "mean_robotics_score": round(agg, 4),
        }
    return out


# ---------------------------------------------------------------------------
# Direction 4: Fast (~2 ms) Geometry-Aware Visual Critic & Inverse CAD Refiner
# ---------------------------------------------------------------------------


def make_inverse_cad_targets(smoke: bool = False) -> list[tuple[np.ndarray, str]]:
    full = [
        (np.array([0.45, 0.22, 0.42, 0.82]), "through_g1"),
        (np.array([-0.48, -0.20, 0.38, 0.80]), "through_g1"),
        (np.array([0.38, -0.28, 0.44, 0.84]), "through_g1"),
        (np.array([-0.42, 0.25, 0.36, 0.78]), "through_g1"),
        (np.array([0.52, 0.00, 0.40, 0.82]), "through_g1"),
        (np.array([-0.46, 0.22, 0.42, 0.34]), "blind_g0"),
        (np.array([0.48, -0.24, 0.40, 0.42]), "blind_g0"),
        (np.array([-0.40, -0.28, 0.36, 0.28]), "blind_g0"),
        (np.array([0.44, 0.26, 0.45, 0.38]), "blind_g0"),
        (np.array([-0.52, -0.05, 0.38, 0.46]), "blind_g0"),
    ]
    return full[:4] if smoke else full


@torch.no_grad()
def benchmark_visual_critic(
    model: JEPAWorldModel,
    cad_data: dict[str, Any],
    device: torch.device,
    amp_dtype: torch.dtype | None,
    num_pairs: int = 160,
    seed: int = 7,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Benchmark latent visual critic correlation with exact 3D IoU and per-call latency."""
    _, va_m = split_episodes_mask(cad_data["episode_idx"], val_fraction=0.30, seed=11)
    va_px = cad_data["pixels"][va_m]
    va_gt = cad_data["gt_states"][va_m]
    Z = encode_frames_device(model, va_px, device=device, amp_dtype=amp_dtype)

    rng = np.random.default_rng(seed)
    N = len(va_px)
    idx_a = rng.integers(0, N, size=num_pairs)
    idx_b = rng.integers(0, N, size=num_pairs)

    ious = np.array([analytic_cad3d_iou(va_gt[a, :4], va_gt[b, :4]) for a, b in zip(idx_a, idx_b)], dtype=np.float64)
    za, zb = Z[idx_a], Z[idx_b]
    neg_l2 = -np.linalg.norm(za - zb, axis=-1)
    cos_sim = np.sum(za * zb, axis=-1) / (np.linalg.norm(za, axis=-1) * np.linalg.norm(zb, axis=-1) + 1e-8)

    r_l2 = float(pearsonr(neg_l2, ious).statistic) if np.std(neg_l2) > 1e-8 else 0.0
    rho_l2 = float(spearmanr(neg_l2, ious).statistic) if np.std(neg_l2) > 1e-8 else 0.0
    r_cos = float(pearsonr(cos_sim, ious).statistic) if np.std(cos_sim) > 1e-8 else 0.0
    rho_cos = float(spearmanr(cos_sim, ious).statistic) if np.std(cos_sim) > 1e-8 else 0.0

    # Latency micro-benchmark: single-frame encode + critic scoring, and batch-16 per-item latency
    single_u8 = torch.from_numpy(np.ascontiguousarray(va_px[:1]))
    single_x = normalize_clip_tensor(single_u8.permute(0, 3, 1, 2).float().div_(255.0)).unsqueeze(1).to(device)
    batch_u8 = torch.from_numpy(np.ascontiguousarray(va_px[: min(16, N)]))
    batch_x = normalize_clip_tensor(batch_u8.permute(0, 3, 1, 2).float().div_(255.0)).unsqueeze(1).to(device)
    ref_z = torch.from_numpy(Z[:1]).to(device)

    ac_ctx = (
        torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
        if amp_dtype is not None
        else contextlib.nullcontext()
    )
    with eval_mode(model), ac_ctx:
        # Warmup
        for _ in range(3):
            _ = model.encode_pixels(single_x)
        if device.type == "cuda":
            torch.cuda.synchronize()

        s_times = []
        for _ in range(20):
            t0 = time.perf_counter()
            z1 = model.encode_pixels(single_x).squeeze(1)
            _ = -torch.norm(z1 - ref_z, dim=-1)
            if device.type == "cuda":
                torch.cuda.synchronize()
            s_times.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        n_rep = 10
        for _ in range(n_rep):
            zb_t = model.encode_pixels(batch_x).squeeze(1)
            _ = -torch.norm(zb_t - ref_z, dim=-1)
        if device.type == "cuda":
            torch.cuda.synchronize()
        batch_per_item_ms = ((time.perf_counter() - t0) * 1000.0) / (n_rep * batch_x.size(0))

    metrics = {
        "num_pairs": num_pairs,
        "pearson_r_neg_l2": round(r_l2, 4),
        "spearman_rho_neg_l2": round(rho_l2, 4),
        "pearson_r_cosine": round(r_cos, 4),
        "spearman_rho_cosine": round(rho_cos, 4),
        "single_critic_ms_median": round(float(np.median(s_times)), 2),
        "batched_critic_ms_per_part": round(float(batch_per_item_ms), 3),
    }
    return metrics, ious, neg_l2


def run_inverse_cad_refiner(
    srv: FormaServer,
    wm: JEPAWorldModel,
    planner_name: str,
    targets: list[tuple[np.ndarray, str]],
    img_size: int,
    act_mean: torch.Tensor,
    act_std: torch.Tensor,
    device: torch.device,
    n_steps: int = 8,
    smoke: bool = False,
    seed: int = 202,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    act_clip = float((1.0 / act_std.min()).item()) + 0.1
    num_samples = 24 if smoke else 128
    opt_steps = 4 if smoke else 10
    horizon = 2 if smoke else 3

    if planner_name == "cem":
        planner = CEMSolver(
            wm,
            horizon=horizon,
            num_samples=num_samples,
            topk=max(4, num_samples // 6),
            n_steps=opt_steps,
            var_scale=1.1,
            action_clip=act_clip,
        )
    elif planner_name == "mppi":
        planner = MPPISolver(
            wm,
            horizon=horizon,
            num_samples=num_samples,
            n_steps=opt_steps,
            temperature=0.35,
            noise_std=1.1,
            action_clip=act_clip,
        )
    else:
        raise ValueError(f"Unknown planner {planner_name}")

    neutral_start = np.array([0.0, 0.0, 0.24, 0.30], dtype=np.float64)
    ranges = np.array([1.44, 0.90, 0.30, 0.72])
    iou_curves, param_maes, topo_matches = [], [], []
    plan_ms, forma_ms = [], []
    wt_ok, wt_tot = 0, 0

    for target_p, _ in targets:
        tgt_rgb, tgt_m = srv.render("cad3d", target_p, size=img_size)
        tgt_genus = int(round(tgt_m[5]))
        goal_t = (
            normalize_clip_tensor(
                torch.from_numpy(np.ascontiguousarray(tgt_rgb[None])).permute(0, 3, 1, 2).float().div_(255.0)
            )
            .unsqueeze(1)
            .to(device)
        )

        state = neutral_start.copy()
        rgb, m = srv.render("cad3d", state, size=img_size)
        hist_frames = [
            normalize_clip_tensor(
                torch.from_numpy(np.ascontiguousarray(rgb[None])).permute(0, 3, 1, 2).float().div_(255.0)
            ).to(device)
        ]
        hist_acts: list[torch.Tensor] = []
        ious = [analytic_cad3d_iou(state, target_p)]

        for _ in range(n_steps):
            tp0 = time.perf_counter()
            H = min(len(hist_frames), wm.history_size)
            init_px = torch.stack(hist_frames[-H:], dim=1)
            past_a = torch.stack(hist_acts[-(H - 1) :], dim=1) if H > 1 else None
            planned_norm = planner.plan(init_px, goal_t, action_dim=4, past_actions=past_a)
            if device.type == "cuda":
                torch.cuda.synchronize()
            plan_ms.append((time.perf_counter() - tp0) * 1000.0)

            a_norm_cpu = planned_norm[0, 0].detach().cpu()
            a_raw = (a_norm_cpu * act_std + act_mean).clamp(-1.0, 1.0).numpy().astype(np.float64)

            tf0 = time.perf_counter()
            state, m, rgb = srv.step("cad3d", state, a_raw, size=img_size)
            forma_ms.append((time.perf_counter() - tf0) * 1000.0)
            wt_tot += 1
            if m[6] > 0.5:
                wt_ok += 1

            hist_frames.append(
                normalize_clip_tensor(
                    torch.from_numpy(np.ascontiguousarray(rgb[None])).permute(0, 3, 1, 2).float().div_(255.0)
                ).to(device)
            )
            hist_acts.append(a_norm_cpu.unsqueeze(0).to(device))
            ious.append(analytic_cad3d_iou(state, target_p))

        iou_curves.append(ious)
        param_maes.append(float(np.mean(np.abs(state - target_p) / ranges)))
        topo_matches.append(float(int(round(m[5])) == tgt_genus))

    mean_curve = np.mean(iou_curves, axis=0)
    return {
        "planner": planner_name,
        "num_targets": len(targets),
        "init_iou_mean": round(float(mean_curve[0]), 4),
        "final_iou_mean": round(float(mean_curve[-1]), 4),
        "iou_gain": round(float(mean_curve[-1] - mean_curve[0]), 4),
        "param_nmae": round(float(np.mean(param_maes)), 4),
        "topo_match_pct": round(float(np.mean(topo_matches)) * 100.0, 1),
        "watertight_pct": round(100.0 * wt_ok / max(wt_tot, 1), 2),
        "plan_ms_median": round(float(np.median(plan_ms)), 2),
        "forma_csg_ms_median": round(float(np.median(forma_ms)), 2),
        "mean_iou_curve": [round(float(v), 4) for v in mean_curve],
    }


# ---------------------------------------------------------------------------
# Publication Visual Sheet Renderer
# ---------------------------------------------------------------------------


def render_publication_sheet(
    summary: dict[str, Any],
    pca_maps: dict[str, np.ndarray],
    sample_px: np.ndarray,
    critic_scatter: dict[str, tuple[np.ndarray, np.ndarray]],
    train_histories: dict[str, list[dict[str, Any]]],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(17.5, 10.2), dpi=160, facecolor="white")

    # (a) Pretraining Dynamics (Loss & Effective Rank)
    ax = axes[0, 0]
    for env, col in (("cad3d", "#2563eb"), ("dock3d", "#10b981")):
        hist = train_histories.get(env, [])
        if hist:
            xs = [r["step"] for r in hist]
            ys = [r["total_loss"] for r in hist]
            ax.plot(xs, ys, marker="o", lw=2.2, color=col, label=f"{env} total loss")
    ax.set_title("(a) LeVJEPA 1.6 Fresh-Stream Scaling (Muon + SIGReg=0.06)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Gradient Step (100% Fresh Online Clips)")
    ax.set_ylabel("Total Loss (Pred + 0.06 SIGReg)")
    ax.grid(alpha=0.28)
    ax.legend(fontsize=8.5)

    # (b) Direction 1: CAD-Native Vision Backbone
    ax = axes[0, 1]
    d1 = summary["direction_1_cad_backbone"]
    keys = ["volume_r2", "surface_area_r2", "bore_r_r2", "min_wall_r2", "section_area_r2", "genus_acc"]
    lbls = ["Vol\n(R²)", "Area\n(R²)", "Bore R\n(R²)", "MinWall\n(R²)", "SecArea\n(R²)", "Genus g\n(Acc)"]
    x = np.arange(len(keys))
    w = 0.36
    b_vals = [max(d1["untrained"][k], 0.0) for k in keys]
    a_vals = [max(d1["trained"][k], 0.0) for k in keys]
    ax.bar(x - w / 2, b_vals, w, color="#94a3b8", label="Before (Untrained)")
    ax.bar(x + w / 2, a_vals, w, color="#2563eb", label="After (LeVJEPA 1.6)")
    ax.set_xticks(x)
    ax.set_xticklabels(lbls, fontsize=8.3)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Held-Out Probe Score")
    ax.set_title("(b) Dir 1: CAD-Native 3D Invariant Probes", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.3)

    # (c) Direction 1B: Patch-Token PCA RGB Strip (Input | Untrained | Trained)
    ax = axes[0, 2]
    ax.axis("off")
    # Pick up to 3 visually distinct samples across episodes (at least 1 blind g=0 and 1 through g=1 if present)
    n_show = min(3, len(sample_px))
    if len(sample_px) >= 3:
        show_indices = [0, len(sample_px) // 2, len(sample_px) - 1]
    else:
        show_indices = list(range(n_show))
    h_img, w_img = sample_px.shape[1], sample_px.shape[2]
    # Upsample patch PCA maps cleanly to match input resolution via nearest-neighbor repeat
    rows = []
    for i in show_indices:
        inp = sample_px[i].astype(np.float32) / 255.0
        u_map = pca_maps["untrained"][i]
        t_map = pca_maps["trained"][i]
        g = u_map.shape[0]
        rep = max(1, h_img // g)
        u_up = np.repeat(np.repeat(u_map, rep, axis=0), rep, axis=1)[:h_img, :w_img]
        t_up = np.repeat(np.repeat(t_map, rep, axis=0), rep, axis=1)[:h_img, :w_img]
        pad = np.ones((h_img, 4, 3), dtype=np.float32)
        rows.append(np.concatenate([inp, pad, u_up, pad, t_up], axis=1))
    canvas = np.concatenate(rows, axis=0)
    ax.imshow(canvas)
    c_u = d1["untrained"]["patch_spatial_coherence"]
    c_t = d1["trained"]["patch_spatial_coherence"]
    ax.set_title(
        f"(c) Dir 1B: Patch-Token PCA RGB (Input | Untrained | Trained)\nSpatial Coherence: {c_u:+.3f} -> {c_t:+.3f}",
        fontsize=9.8,
        fontweight="bold",
    )

    # (d) Direction 2: Zero-CAD Visual QA & DFM Screening
    ax = axes[1, 0]
    d2 = summary["direction_2_visual_dfm_qa"]
    q_keys = ["thin_wall_risk", "breakthrough_risk", "overall_dfm_fail", "tight_clearance_risk"]
    q_lbls = ["Thin Wall\nRisk", "Through\nBreakthr.", "Composite\nDFM Fail", "Tight Clr.\nRisk"]
    xq = np.arange(len(q_keys))
    u_auc = [d2["untrained"]["linear"][k]["auroc"] for k in q_keys]
    t_lin = [d2["trained"]["linear"][k]["auroc"] for k in q_keys]
    t_mlp = [d2["trained"]["mlp"][k]["auroc"] for k in q_keys]
    ax.bar(xq - 0.26, u_auc, 0.25, color="#94a3b8", label="Untrained (Lin)")
    ax.bar(xq, t_lin, 0.25, color="#0ea5e9", label="LeVJEPA (Lin)")
    ax.bar(xq + 0.26, t_mlp, 0.25, color="#7c3aed", label="LeVJEPA (MLP)")
    ax.axhline(0.5, color="#64748b", ls="--", lw=1.0)
    ax.set_xticks(xq)
    ax.set_xticklabels(q_lbls, fontsize=8.3)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("AUROC (Zero-CAD RGB Only)")
    ax.set_title("(d) Dir 2: Zero-CAD Visual QA & DFM Screening", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.0, loc="lower right")

    # (e) Direction 3: Contact-Aware Robotics & VLA Perception
    ax = axes[1, 1]
    d3 = summary["direction_3_robotics_contact"]
    r_keys = ["pose_xyz_r2", "clr_socket_r2", "clr_obstacle_r2", "contact_4way_acc", "contact_4way_macro_f1"]
    r_lbls = ["3D Pose\n(R²)", "Socket Clr\n(R²)", "Obst. Clr\n(R²)", "Contact 4-w\n(Acc)", "Contact 4-w\n(Macro-F1)"]
    xr = np.arange(len(r_keys))
    ub = [max(d3["untrained"][k], 0.0) for k in r_keys]
    ab = [max(d3["trained"][k], 0.0) for k in r_keys]
    ax.bar(xr - w / 2, ub, w, color="#94a3b8", label="Before (Untrained)")
    ax.bar(xr + w / 2, ab, w, color="#10b981", label="After (LeVJEPA 1.6)")
    ax.set_xticks(xr)
    ax.set_xticklabels(r_lbls, fontsize=8.2)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Held-Out Score")
    ax.set_title("(e) Dir 3: Contact-Aware Robotics & BVH Perception", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.3)

    # (f) Direction 4: Inverse CAD Closed-Loop IoU Refinement & Critic Correlation
    ax = axes[1, 2]
    d4 = summary["direction_4_critic_and_inverse_cad"]
    ref = d4["inverse_cad_refiner"]
    styles = [
        ("untrained_cem", "Untrained + CEM", "#94a3b8", "--"),
        ("trained_cem", "LeVJEPA 1.6 + CEM", "#2563eb", "-"),
        ("trained_mppi", "LeVJEPA 1.6 + MPPI", "#f59e0b", "-"),
    ]
    for sk, slbl, scol, sls in styles:
        if sk in ref:
            curve = ref[sk]["mean_iou_curve"]
            ax.plot(np.arange(len(curve)), curve, lw=2.3, ls=sls, marker="o", ms=4, color=scol, label=slbl)
    crit_r = d4["visual_critic"]["trained"]["pearson_r_neg_l2"]
    crit_ms = d4["visual_critic"]["trained"]["batched_critic_ms_per_part"]
    ax.set_title(
        f"(f) Dir 4: Inverse CAD Refinement & Visual Critic\nCritic r={crit_r:+.2f} | {crit_ms:.2f} ms/part",
        fontsize=10.0,
        fontweight="bold",
    )
    ax.set_xlabel("Closed-Loop Forma CSG Edit Step")
    ax.set_ylabel("Exact 3D Volumetric IoU")
    ax.set_ylim(0.55, 1.02)
    ax.grid(alpha=0.28)
    ax.legend(fontsize=8.2, loc="lower right")

    fig.suptitle(
        "Forma + CleanJepa (LeVJEPA 1.6: Muon + SIGReg=0.06) — All 4 Scaled Directions Summary",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate all 4 scaled directions for Forma + CleanJepa Exp 4")
    p.add_argument("--run-dir", type=str, required=True, help="Directory produced by scale_trainer.py")
    p.add_argument("--cad-ckpt", type=str, default=None, help="Optional override path to cad3d checkpoint")
    p.add_argument("--dock-ckpt", type=str, default=None, help="Optional override path to dock3d checkpoint")
    p.add_argument("--eval-episodes", type=int, default=None, help="Episodes per env for held-out eval")
    p.add_argument("--smoke-test", action="store_true", help="Fast CPU smoke-test evaluation budget")
    p.add_argument("--forma-jepa-bin", type=str, default=None)
    p.add_argument("--precision", type=str, default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    return p.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir)
    ckpt_dir = run_dir / "checkpoints"
    cad_ckpt_path = Path(args.cad_ckpt) if args.cad_ckpt else ckpt_dir / "cad3d_levjepa16.pt"
    dock_ckpt_path = Path(args.dock_ckpt) if args.dock_ckpt else ckpt_dir / "dock3d_levjepa16.pt"

    hw = detect_hardware()
    device = torch.device(hw["device"] if hw["device"] != "mps" else "cpu")
    amp_dtype, _ = resolve_amp_dtype(args.precision, device)

    cad_trained, cad_meta = load_checkpoint(cad_ckpt_path, device=device)
    dock_trained, dock_meta = load_checkpoint(dock_ckpt_path, device=device)

    cad_mp = ModelPreset(**cad_meta["model_preset"])
    dock_mp = ModelPreset(**dock_meta["model_preset"])

    # Fresh untrained baselines with identical architecture
    cad_untrained = build_scaled_world_model(4, cad_mp, history_size=cad_trained.history_size, seed=99).to(device).eval()
    dock_untrained = build_scaled_world_model(3, dock_mp, history_size=dock_trained.history_size, seed=99).to(device).eval()

    n_eps = args.eval_episodes or (24 if args.smoke_test else 120)
    steps_per_ep = 8 if args.smoke_test else 12

    print(f"[eval] Generating fresh held-out splits ({n_eps} eps x {steps_per_ep} steps @ {cad_mp.img_size}px)...", flush=True)
    cad_data = generate_eval_dataset(
        "cad3d", episodes=n_eps, steps=steps_per_ep, img_size=cad_mp.img_size, seed=810_001, bin_path=args.forma_jepa_bin
    )
    dock_data = generate_eval_dataset(
        "dock3d", episodes=n_eps, steps=steps_per_ep, img_size=dock_mp.img_size, seed=820_001, bin_path=args.forma_jepa_bin
    )

    cad_models = {"untrained": cad_untrained, "trained": cad_trained}
    dock_models = {"untrained": dock_untrained, "trained": dock_trained}

    print("\n=== Direction 1: CAD-Native Vision Backbone + Patch-Token PCA ===", flush=True)
    d1, pca_maps, _, sample_px = eval_direction_1_cad_backbone(cad_models, cad_data, device, amp_dtype)
    for k, v in d1.items():
        print(
            f"  {k:10s} | Vol={v['volume_r2']:.3f} Area={v['surface_area_r2']:.3f} BoreR={v['bore_r_r2']:.3f} "
            f"Wall={v['min_wall_r2']:.3f} Sec={v['section_area_r2']:.3f} Genus={v['genus_acc']*100:.1f}% "
            f"Coh={v['patch_spatial_coherence']:+.4f} Mean={v['mean_cad_score']:.3f}",
            flush=True,
        )

    print("\n=== Direction 2: Zero-CAD Visual QA & DFM / Printability Screening ===", flush=True)
    d2 = eval_direction_2_dfm_qa(cad_models, dock_models, cad_data, dock_data, device, amp_dtype)
    for k in ("untrained", "trained"):
        lin, mlp = d2[k]["linear"], d2[k]["mlp"]
        print(
            f"  {k:10s} | Linear mean AUROC={lin['mean_auroc']:.3f} F1={lin['mean_macro_f1']:.3f} | "
            f"MLP mean AUROC={mlp['mean_auroc']:.3f} F1={mlp['mean_macro_f1']:.3f}",
            flush=True,
        )

    print("\n=== Direction 3: Contact-Aware Robotics & VLA Perception ===", flush=True)
    d3 = eval_direction_3_robotics_contact(dock_models, dock_data, device, amp_dtype)
    for k, v in d3.items():
        print(
            f"  {k:10s} | Pose3D={v['pose_xyz_r2']:.3f} ClrSock={v['clr_socket_r2']:.3f} "
            f"ClrObs={v['clr_obstacle_r2']:.3f} Contact4W={v['contact_4way_acc']*100:.1f}% "
            f"(F1={v['contact_4way_macro_f1']:.3f}) Coh={v['patch_spatial_coherence']:+.4f}",
            flush=True,
        )

    print("\n=== Direction 4: Visual Critic & Closed-Loop Inverse CAD Refiner ===", flush=True)
    n_pairs = 64 if args.smoke_test else 200
    c_u, iou_u, sc_u = benchmark_visual_critic(cad_untrained, cad_data, device, amp_dtype, num_pairs=n_pairs)
    c_t, iou_t, sc_t = benchmark_visual_critic(cad_trained, cad_data, device, amp_dtype, num_pairs=n_pairs)
    print(
        f"  Critic Untrained | r={c_u['pearson_r_neg_l2']:+.3f} rho={c_u['spearman_rho_neg_l2']:+.3f} "
        f"| {c_u['single_critic_ms_median']:.2f}ms single, {c_u['batched_critic_ms_per_part']:.3f}ms/part batched",
        flush=True,
    )
    print(
        f"  Critic Trained   | r={c_t['pearson_r_neg_l2']:+.3f} rho={c_t['spearman_rho_neg_l2']:+.3f} "
        f"| {c_t['single_critic_ms_median']:.2f}ms single, {c_t['batched_critic_ms_per_part']:.3f}ms/part batched",
        flush=True,
    )

    targets = make_inverse_cad_targets(smoke=args.smoke_test)
    inv_steps = 4 if args.smoke_test else 8
    forma_bin = resolve_forma_jepa_bin(args.forma_jepa_bin)
    refiner_res: dict[str, Any] = {}
    with FormaServer(forma_bin) as srv:
        for rkey, model_r, pname in (
            ("untrained_cem", cad_untrained, "cem"),
            ("trained_cem", cad_trained, "cem"),
            ("trained_mppi", cad_trained, "mppi"),
        ):
            r = run_inverse_cad_refiner(
                srv,
                model_r,
                pname,
                targets,
                img_size=cad_mp.img_size,
                act_mean=cad_data["act_mean"],
                act_std=cad_data["act_std"],
                device=device,
                n_steps=inv_steps,
                smoke=args.smoke_test,
            )
            refiner_res[rkey] = r
            print(
                f"  {rkey:14s} | 3D IoU {r['init_iou_mean']:.3f}->{r['final_iou_mean']:.3f} "
                f"({r['iou_gain']:+.3f}) | NMAE={r['param_nmae']:.3f} | Topo={r['topo_match_pct']:.1f}% | "
                f"WT={r['watertight_pct']:.1f}% | plan={r['plan_ms_median']:.1f}ms, csg={r['forma_csg_ms_median']:.2f}ms",
                flush=True,
            )

    # Load training histories if available for panel (a)
    train_histories: dict[str, list[dict[str, Any]]] = {}
    for env in ("cad3d", "dock3d"):
        sp = run_dir / f"{env}_train_summary.json"
        if sp.exists():
            train_histories[env] = json.loads(sp.read_text(encoding="utf-8")).get("history", [])

    summary = {
        "hardware": hw,
        "model_preset": cad_meta["model_preset"],
        "smoke_test": args.smoke_test,
        "direction_1_cad_backbone": d1,
        "direction_2_visual_dfm_qa": d2,
        "direction_3_robotics_contact": d3,
        "direction_4_critic_and_inverse_cad": {
            "visual_critic": {"untrained": c_u, "trained": c_t},
            "inverse_cad_refiner": refiner_res,
        },
    }

    json_out = run_dir / "exp4_scale_4directions.json"
    fig_out = run_dir / "exp4_scale_4directions_summary.png"
    json_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    render_publication_sheet(
        summary=summary,
        pca_maps=pca_maps,
        sample_px=sample_px,
        critic_scatter={"untrained": (iou_u, sc_u), "trained": (iou_t, sc_t)},
        train_histories=train_histories,
        out_path=fig_out,
    )
    print(f"\n[done] Saved 4-direction evaluation JSON -> {json_out}", flush=True)
    print(f"[done] Saved publication visual sheet  -> {fig_out}", flush=True)


if __name__ == "__main__":
    main()
