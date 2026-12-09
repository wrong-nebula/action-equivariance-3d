"""Long-horizon (32-step) physical-invariant R^2 rollout, manifold geometry, and outside-judge evaluator.

Evaluates action-conditioned world models on 34-step fresh pure-Rust Sculta (`forma-jepa`)
trajectories (`init_steps=2` context frames + `32` open-loop autoregressive rollout steps) using:
  1. Frozen linear probes fit strictly on single-frame encoder latents from disjoint training
     episodes, applied at every open-loop rollout step `k = 1 .. 32` against exact Sculta physical
     invariants (`min_wall`, `bore_r`, `bore_depth`, `volume`, `hx, hy`, `genus` on `cad3d`;
     `pose_xyz`, `clr_socket`, `clr_obstacle`, `4-way contact` on `dock3d`).
  2. Content-Geometry diagnostics (`effective_rank`, `participation_ratio`, `emb_std`,
     `emb_min_std`, `trajectory_jaggedness`, global/close-range cost-to-goal Spearman `rho_all` /
     `rho_near`, and spatial `patch_coherence`).
  3. Closed-loop 20-part Inverse CAD Visual CEM planning via live `FormaServer` (`cad3d`).
  4. Episode-clustered 500-resample paired bootstrap 95% CIs and 3D PCA rollout manifold projections.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
EXP_ROOT = THIS_DIR.parent
SCALE_DIR = EXP_ROOT / "colab_scale_exp4"
for p in (str(EXP_ROOT / "CleanJepa"), str(EXP_ROOT), str(SCALE_DIR), str(THIS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from cleanjepa import CEMSolver, latent_diagnostics, rollout_mse
from cleanjepa.accel import IMAGENET_MEAN, IMAGENET_STD
from cleanjepa.utils import eval_mode
from cleanjepa_primitives import (
    distance_rank_correlation,
    fit_ridge_probe,
    participation_ratio,
    probed_rollout_r2,
    trajectory_jaggedness,
)
from eval_4_directions import binary_auroc
from exp3_inverse_cad import NEUTRAL_START, make_inverse_cad_targets
from forma_env import FormaServer, analytic_cad3d_iou
from streams import DEFAULT_ACTION_STATS

GRAY_MEAN = 0.456
GRAY_STD = 0.225

ENV_CONT_COLS: dict[str, tuple[list[int], list[str]]] = {
    # cad3d gt_states: [0:hx, 1:hy, 2:hr, 3:hd, 4:volume, 5:genus, 6:watertight, 7:min_wall, 8:sec_loops, 9:sec_area]
    "cad3d": ([0, 1, 2, 3, 4, 7, 9], ["hx", "hy", "bore_r", "bore_depth", "volume", "min_wall", "section_area"]),
    # dock3d gt_states: [0:x, 1:y, 2:z, 3:dist_socket, 4:clr_socket, 5:contact_socket, 6:clr_obstacle, 7:contact_obstacle]
    "dock3d": ([0, 1, 2, 3, 4, 6], ["x", "y", "z", "dist_socket", "clr_socket", "clr_obstacle"]),
}


def normalize_pixels_u8(
    px_u8: np.ndarray | torch.Tensor,
    *,
    grayscale: bool = False,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Convert `(..., H, W, 3)` uint8 RGB -> `(..., C, H, W)` normalized float32 (`C=1` if grayscale else `3`)."""
    t = torch.from_numpy(np.ascontiguousarray(px_u8)) if isinstance(px_u8, np.ndarray) else px_u8
    if device is not None:
        t = t.to(device, non_blocking=(device.type == "cuda"))
    # Move channel last -> channel before H, W
    if t.ndim == 4:
        t = t.permute(0, 3, 1, 2)
    elif t.ndim == 5:
        t = t.permute(0, 1, 4, 2, 3)
    x = t.float().div_(255.0)
    if grayscale:
        # ITU-R BT.601 luminance -> (..., 1, H, W)
        lum = 0.299 * x[..., 0:1, :, :] + 0.587 * x[..., 1:2, :, :] + 0.114 * x[..., 2:3, :, :]
        return (lum - GRAY_MEAN) / GRAY_STD
    lead = [1] * (x.ndim - 3)
    mean = torch.tensor(IMAGENET_MEAN, device=x.device, dtype=torch.float32).view(*lead, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device, dtype=torch.float32).view(*lead, 3, 1, 1)
    return (x - mean) / std


def generate_forma_trajectories(
    bin_path: str | Path,
    env: str,
    episodes: int,
    steps: int,
    size: int,
    seed: int,
) -> dict[str, Any]:
    """Generate fresh `steps`-frame trajectories directly from pure-Rust `forma-jepa`."""
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"forma_lh_{env}_{seed}_"))
    try:
        proc = subprocess.run(
            [
                str(bin_path),
                "generate",
                "--env",
                env,
                "--episodes",
                str(episodes),
                "--steps",
                str(steps),
                "--size",
                str(size),
                "--seed",
                str(seed),
                "--out",
                str(tmp_dir),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        meta = json.loads(proc.stdout)
        A = int(meta["action_dim"])
        S = int(meta["metric_dim"])
        px = np.fromfile(tmp_dir / "pixels.bin", dtype=np.uint8).reshape(episodes, steps, size, size, 3)
        ac_raw = np.fromfile(tmp_dir / "actions.bin", dtype=np.float32).reshape(episodes, steps, A)
        st = np.fromfile(tmp_dir / "states.bin", dtype=np.float32).reshape(episodes, steps, S)
        m_act, s_act = DEFAULT_ACTION_STATS[env]
        ac_norm = (ac_raw - np.asarray(m_act, dtype=np.float32)) / np.asarray(s_act, dtype=np.float32)
        return {
            "pixels_u8": px,
            "actions_raw": ac_raw,
            "actions_norm": ac_norm,
            "states": st,
            "meta": meta,
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@torch.no_grad()
def encode_split_batched(
    wm: torch.nn.Module,
    pixels_u8: np.ndarray,
    *,
    grayscale: bool,
    device: torch.device,
    batch_episodes: int = 16,
) -> torch.Tensor:
    """Encode `(E, T, H, W, 3)` uint8 trajectories -> `(E, T, D)` CPU FP32 embeddings."""
    chunks: list[torch.Tensor] = []
    with eval_mode(wm):
        for i in range(0, len(pixels_u8), batch_episodes):
            px = normalize_pixels_u8(pixels_u8[i : i + batch_episodes], grayscale=grayscale, device=device)
            emb = wm.encode_pixels(px)
            if emb.ndim == 4:
                emb = emb.mean(dim=2)
            chunks.append(emb.float().cpu())
    return torch.cat(chunks, dim=0)


@torch.no_grad()
def compute_spatial_coherence(
    wm: torch.nn.Module,
    pixels_u8: np.ndarray,
    *,
    grayscale: bool,
    device: torch.device,
    max_frames: int = 64,
) -> float:
    """Compute neighbor-minus-global spatial cosine coherence on encoder grid tokens."""
    enc = getattr(wm, "encoder", wm)
    flat_u8 = pixels_u8.reshape(-1, *pixels_u8.shape[2:])[:max_frames]
    x = normalize_pixels_u8(flat_u8, grayscale=grayscale, device=device)
    with eval_mode(wm):
        toks = enc(x, return_tokens="patches", pool=1).float().cpu()  # (N, P, C)
    N, P, D = toks.shape
    G = int(round(math.sqrt(P)))
    if G * G != P or P < 4:
        return 0.0
    t_norm = F.normalize(toks, dim=-1)
    sim_all = torch.bmm(t_norm, t_norm.transpose(1, 2))
    eye = torch.eye(P, dtype=torch.bool).unsqueeze(0)
    all_pair = sim_all.masked_fill(eye, 0.0).sum(dim=(1, 2)) / max(P * (P - 1), 1)
    grid = t_norm.reshape(N, G, G, D)
    h_sim = (grid[:, :, :-1] * grid[:, :, 1:]).sum(dim=-1).mean(dim=(1, 2))
    v_sim = (grid[:, :-1, :] * grid[:, 1:, :]).sum(dim=-1).mean(dim=(1, 2))
    return float((0.5 * (h_sim + v_sim) - all_pair).mean().item())


def _fit_linear_classifier(
    z_tr: torch.Tensor,
    y_tr: np.ndarray,
    num_classes: int,
    steps: int = 250,
    lr: float = 0.05,
) -> tuple[torch.nn.Linear, torch.Tensor, torch.Tensor]:
    """Fit standardized L2-regularized linear classifier on CPU for discrete rollout probes."""
    with torch.enable_grad():
        x = z_tr.detach().float()
        mu = x.mean(dim=0, keepdim=True)
        sd = x.std(dim=0, correction=0, keepdim=True).clamp_min(1e-6)
        xn = (x - mu) / sd
        yt = torch.from_numpy(y_tr.astype(np.int64))
        torch.manual_seed(0)
        clf = torch.nn.Linear(xn.size(1), num_classes)
        opt = torch.optim.AdamW(clf.parameters(), lr=lr, weight_decay=1e-2)
        for _ in range(steps):
            loss = F.cross_entropy(clf(xn), yt)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        clf.eval()
        return clf, mu, sd


def _macro_f1_np(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 4) -> float:
    f1s = []
    for c in range(num_classes):
        tp = int(((y_true == c) & (y_pred == c)).sum())
        fp = int(((y_true != c) & (y_pred == c)).sum())
        fn = int(((y_true == c) & (y_pred != c)).sum())
        denom = 2 * tp + fp + fn
        if (y_true == c).any():
            f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s)) if f1s else 0.0


@torch.no_grad()
def evaluate_inverse_cad_cem(
    wm: torch.nn.Module,
    bin_path: str | Path,
    img_size: int,
    *,
    grayscale: bool,
    device: torch.device,
    mpc_steps: int = 10,
    horizon: int = 4,
    num_samples: int = 96,
    num_elites: int = 16,
    num_iters: int = 4,
) -> dict[str, Any]:
    """Closed-loop 20-part Inverse CAD Visual CEM benchmark via live non-differentiable Rust CSG."""
    targets = make_inverse_cad_targets()
    m_act, s_act = DEFAULT_ACTION_STATS["cad3d"]
    act_mean = np.asarray(m_act, dtype=np.float32)
    act_std = np.asarray(s_act, dtype=np.float32)
    clip_norm = float(1.0 / act_std[0])

    solver = CEMSolver(
        model=wm,  # type: ignore[arg-type]
        horizon=horizon,
        num_samples=num_samples,
        topk=num_elites,
        n_steps=num_iters,
        action_clip=clip_norm,
    )

    ious: list[float] = []
    nmaes: list[float] = []
    genus_matches: list[int] = []
    spans = np.array([1.70, 1.16, 0.42, 0.72], dtype=np.float64)

    with FormaServer(Path(bin_path)) as srv, eval_mode(wm):
        for target_params, _ in targets:
            goal_rgb, goal_metrics = srv.render("cad3d", target_params, size=img_size)
            goal_px = normalize_pixels_u8(goal_rgb[None, None], grayscale=grayscale, device=device)

            cur_state = NEUTRAL_START.copy()
            cur_rgb, cur_metrics = srv.render("cad3d", cur_state, size=img_size)
            hist_px = [normalize_pixels_u8(cur_rgb[None, None], grayscale=grayscale, device=device)]
            hist_acts: list[np.ndarray] = []

            for _ in range(mpc_steps):
                H_ctx = min(len(hist_px), getattr(wm, "history_size", 1))
                ctx_px = torch.cat(hist_px[-H_ctx:], dim=1)
                if H_ctx > 1:
                    past_a = torch.from_numpy(np.stack(hist_acts[-(H_ctx - 1) :], axis=0))[None].to(device)
                else:
                    past_a = None
                plan_norm = solver.plan(ctx_px, goal_px, action_dim=4, past_actions=past_a)[0, 0].detach().cpu().numpy()
                raw_act = np.clip(plan_norm * act_std + act_mean, -1.0, 1.0)
                cur_state, cur_metrics, cur_rgb = srv.step("cad3d", cur_state, raw_act, size=img_size)
                hist_acts.append(plan_norm.astype(np.float32))
                hist_px.append(normalize_pixels_u8(cur_rgb[None, None], grayscale=grayscale, device=device))

            ious.append(float(analytic_cad3d_iou(cur_state, target_params)))
            nmaes.append(float(np.mean(np.abs(cur_state - target_params) / spans)))
            g_pred = int(cur_metrics[5] > 0.5)
            g_true = int(goal_metrics[5] > 0.5)
            genus_matches.append(int(g_pred == g_true))

    return {
        "iou_mean": round(float(np.mean(ious)), 4),
        "param_nmae": round(float(np.mean(nmaes)), 4),
        "genus_match_acc": round(float(np.mean(genus_matches)), 4),
        "per_part_iou": [round(v, 4) for v in ious],
    }


def paired_cluster_bootstrap(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    n_boot: int = 500,
    seed: int = 2026,
) -> dict[str, float]:
    """Episode/part-clustered two-sided paired bootstrap for `delta = mean(a) - mean(b)`."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    assert len(a) == len(b) and len(a) >= 2
    n = len(a)
    obs = float(np.mean(a - b))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    diffs = np.mean(a[idx] - b[idx], axis=1)
    ci_lo, ci_hi = np.percentile(diffs, [2.5, 97.5])
    # Two-sided empirical bootstrap p-value with +1 Laplace correction.
    p_pos = (int(np.sum(diffs <= 0.0)) + 1) / (n_boot + 1)
    p_neg = (int(np.sum(diffs >= 0.0)) + 1) / (n_boot + 1)
    p_val = min(1.0, 2.0 * min(p_pos, p_neg))
    return {
        "delta": round(obs, 4),
        "ci95_lo": round(float(ci_lo), 4),
        "ci95_hi": round(float(ci_hi), 4),
        "p_value": round(float(p_val), 4),
    }


@torch.no_grad()
def evaluate_world_model_32step(
    wm: torch.nn.Module,
    env: str,
    train_split: dict[str, Any],
    test_split: dict[str, Any],
    *,
    bin_path: str | Path,
    grayscale: bool = False,
    device: torch.device,
    init_steps: int = 2,
    run_inverse_cad: bool = True,
) -> dict[str, Any]:
    """Complete 32-step open-loop physical-invariant R^2, manifold geometry, and PCA rollout judge."""
    cols, col_names = ENV_CONT_COLS[env]
    z_tr = encode_split_batched(wm, train_split["pixels_u8"], grayscale=grayscale, device=device)  # (E_tr, T, D)
    y_tr = torch.from_numpy(train_split["states"][:, :, cols]).float()

    px_te = normalize_pixels_u8(test_split["pixels_u8"], grayscale=grayscale, device=device)
    ac_te = torch.from_numpy(test_split["actions_norm"]).float().to(device)
    y_te = torch.from_numpy(test_split["states"][:, :, cols]).float()

    T = px_te.size(1)
    K = T - init_steps  # 32 open-loop steps when T=34, init_steps=2

    probe_res = probed_rollout_r2(
        wm,
        train_emb=z_tr,
        train_states=y_tr,
        test_pixels=px_te,
        test_actions=ac_te,
        test_states=y_te,
        init_steps=init_steps,
        ridge=1e-2,
    )

    with eval_mode(wm):
        gt_emb = wm.encode_pixels(px_te)
        pred_emb = wm.rollout(gt_emb[:, :init_steps], ac_te[:, : T - 1])
        rm = rollout_mse(wm, px_te, ac_te, init_steps=init_steps)

    if gt_emb.ndim == 4:
        gt_emb = gt_emb.mean(dim=2)
        pred_emb = pred_emb.mean(dim=2)
    gt_cpu = gt_emb.float().cpu()
    pr_cpu = pred_emb.float().cpu()

    diag = latent_diagnostics(gt_cpu)
    pr_val = float(participation_ratio(gt_cpu).item())
    jag_gt = float(trajectory_jaggedness(gt_cpu, window=3).item())
    jag_roll = float(trajectory_jaggedness(pr_cpu[:, init_steps:], window=3).item())
    dist_corr = distance_rank_correlation(gt_cpu, y_te, near_quantile=0.20, max_pairs=8192)
    patch_coh = compute_spatial_coherence(wm, test_split["pixels_u8"], grayscale=grayscale, device=device)

    # Per-episode final-horizon rollout prediction MSE on physical invariants (for paired bootstrap CIs!)
    weight, bias, x_mean, x_std = fit_ridge_probe(
        z_tr.reshape(-1, z_tr.size(-1)),
        y_tr.reshape(-1, y_tr.size(-1)),
        ridge=1e-2,
    )
    y_std = y_tr.reshape(-1, y_tr.size(-1)).to(torch.float64).std(dim=0, keepdim=True).clamp_min(1e-6)
    pr_fut = pr_cpu[:, init_steps:].to(torch.float64)
    y_hat = ((pr_fut - x_mean.unsqueeze(0)) / x_std.unsqueeze(0)) @ weight + bias
    # Standardized per-episode physical rollout MSE over steps 16..32 (lower = better long-horizon physics)
    ep_long_phys_err = (
        ((y_hat[:, K // 2 :] - y_te[:, init_steps + K // 2 :].to(torch.float64)) / y_std.unsqueeze(0))
        .square()
        .mean(dim=(1, 2))
        .numpy()
    )

    # Discrete physical classification along all 32 open-loop rollout steps
    discrete_curve: list[float] = []
    discrete_name = ""
    if env == "cad3d":
        discrete_name = "genus_auroc"
        y_cls_tr = (train_split["states"][:, :, 5].reshape(-1) > 0.5).astype(np.int64)
        clf, c_mu, c_sd = _fit_linear_classifier(z_tr.reshape(-1, z_tr.size(-1)), y_cls_tr, num_classes=2)
        for k in range(K):
            zk = (pr_cpu[:, init_steps + k] - c_mu) / c_sd
            probs = torch.softmax(clf(zk), dim=-1)[:, 1].numpy()
            yt_k = (test_split["states"][:, init_steps + k, 5] > 0.5).astype(np.int64)
            discrete_curve.append(round(float(binary_auroc(yt_k, probs)), 4))
    elif env == "dock3d":
        discrete_name = "contact_macro_f1"
        y_cls_tr = np.clip(np.rint(train_split["states"][:, :, 5].reshape(-1)).astype(np.int64), 0, 3)
        clf, c_mu, c_sd = _fit_linear_classifier(z_tr.reshape(-1, z_tr.size(-1)), y_cls_tr, num_classes=4)
        for k in range(K):
            zk = (pr_cpu[:, init_steps + k] - c_mu) / c_sd
            preds = clf(zk).argmax(dim=-1).numpy()
            yt_k = np.clip(np.rint(test_split["states"][:, init_steps + k, 5]).astype(np.int64), 0, 3)
            discrete_curve.append(round(_macro_f1_np(yt_k, preds, num_classes=4), 4))

    # 3D PCA projection fitted on held-out ground-truth latents, projecting both GT and 32-step rollouts
    flat_gt = gt_cpu.reshape(-1, gt_cpu.size(-1)).numpy().astype(np.float64)
    pca_mean = flat_gt.mean(axis=0, keepdims=True)
    _, svals, vt = np.linalg.svd(flat_gt - pca_mean, full_matrices=False)
    basis3 = vt[:3].T  # (D, 3)
    var_ratio3 = (svals[:3] ** 2 / np.maximum(np.sum(svals**2), 1e-12)).tolist()
    n_show = min(10, gt_cpu.size(0))
    gt_pca3 = ((gt_cpu[:n_show].numpy().astype(np.float64) - pca_mean[:, None, :]) @ basis3).round(4).tolist()
    roll_pca3 = ((pr_cpu[:n_show].numpy().astype(np.float64) - pca_mean[:, None, :]) @ basis3).round(4).tolist()
    color_idx = 7 if env == "cad3d" else 4  # min_wall or clr_socket
    color_vals = test_split["states"][:n_show, :, color_idx].round(4).tolist()

    r2_per_step = [round(float(v), 4) for v in probe_res["rollout_r2_per_step"].tolist()]
    enc_per_step = [round(float(v), 4) for v in probe_res["encoder_r2_per_step"].tolist()]
    r2_per_dim_mat = probe_res["rollout_r2_per_dim"].numpy()  # (K, S)
    per_target_curves = {
        name: [round(float(v), 4) for v in r2_per_dim_mat[:, idx].tolist()]
        for idx, name in enumerate(col_names)
    }

    primary_col = "min_wall" if env == "cad3d" else "clr_socket"
    prim_curve = per_target_curves[primary_col]

    out: dict[str, Any] = {
        "env": env,
        "rollout_horizon": K,
        "encoder_r2_mean": round(float(np.mean(enc_per_step)), 4),
        "rollout_r2_step1": r2_per_step[0],
        "rollout_r2_step8": r2_per_step[min(7, K - 1)],
        "rollout_r2_step16": r2_per_step[min(15, K - 1)],
        "rollout_r2_step32": r2_per_step[-1],
        "rollout_r2_mean_32": round(float(np.mean(r2_per_step)), 4),
        "primary_target": primary_col,
        "primary_r2_step1": prim_curve[0],
        "primary_r2_step16": prim_curve[min(15, K - 1)],
        "primary_r2_step32": prim_curve[-1],
        "primary_r2_mean_32": round(float(np.mean(prim_curve)), 4),
        "rollout_r2_curve": r2_per_step,
        "encoder_r2_curve": enc_per_step,
        "per_target_r2_curves": per_target_curves,
        "discrete_metric": discrete_name,
        "discrete_step1": discrete_curve[0] if discrete_curve else 0.0,
        "discrete_step32": discrete_curve[-1] if discrete_curve else 0.0,
        "discrete_curve": discrete_curve,
        "rollout_mse_1": round(float(rm["rollout_mse_1"].item()), 5),
        "rollout_mse_32": round(float(rm[f"rollout_mse_{K}"].item()), 5),
        "eff_rank": round(float(diag["eff_rank"].item()), 3),
        "participation_ratio": round(pr_val, 3),
        "emb_std": round(float(diag["emb_std"].item()), 4),
        "emb_min_std": round(float(diag["emb_min_std"].item()), 4),
        "jaggedness_gt": round(jag_gt, 4),
        "jaggedness_rollout": round(jag_roll, 4),
        "cost_to_goal_rho_all": round(dist_corr["rho_all"], 4),
        "cost_to_goal_rho_near": round(dist_corr["rho_near"], 4),
        "patch_coherence": round(patch_coh, 4),
        "ep_long_phys_err": [round(float(v), 5) for v in ep_long_phys_err.tolist()],
        "pca3": {
            "var_explained": [round(v, 4) for v in var_ratio3],
            "color_metric": primary_col,
            "gt_trajs": gt_pca3,
            "rollout_trajs": roll_pca3,
            "color_vals": color_vals,
        },
    }

    if env == "cad3d" and run_inverse_cad:
        img_size = int(test_split["pixels_u8"].shape[2])
        out["inverse_cad_cem"] = evaluate_inverse_cad_cem(
            wm,
            bin_path=bin_path,
            img_size=img_size,
            grayscale=grayscale,
            device=device,
        )
    return out
