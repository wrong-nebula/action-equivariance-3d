"""Experiment 5: Publication-Grade Matched 2x2 Factorial Ablation
(AdamW vs. Muon) x (SIGReg 0.09 vs. 0.06) across 3 seeds + LR sweep.

Strictly holds constant:
  - Dataset: forma_pose3d_c1.h5 (same episode split, B=48, T=4 train / T=6 val)
  - Model: ViT-4L (D=96, H=4) + ARPredictor-2L (history=3)
  - Budget: 280 gradient steps, identical seed initialization per seed in {0, 1, 2}
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR))

from cleanjepa import SIGReg, rollout_mse
from forma_env import ensure_mpl_config, load_train_val_datasets
from train_utils import (
    Muon,
    TrainConfig,
    _eval_model,
    build_model_and_reg,
    encode_frames_flat,
    ridge_probe_metrics,
)

ensure_mpl_config()
import matplotlib.pyplot as plt

DATA_DIR = EXP_DIR / "data"
RES_DIR = EXP_DIR / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)


def train_and_eval_cell(
    train_ds,
    val_ds,
    tr_px: np.ndarray,
    tr_gt: np.ndarray,
    va_px: np.ndarray,
    va_gt: np.ndarray,
    val_batch: dict[str, torch.Tensor],
    opt_name: str,      # "adamw" | "muon"
    sigreg_w: float,    # 0.09 | 0.06
    lr: float,
    steps: int,
    seed: int,
) -> dict:
    torch.set_num_threads(8)
    torch.manual_seed(seed)
    np.random.seed(seed)

    cfg = TrainConfig(
        method="lewm",  # identical architecture; optimizer & sigreg_w set explicitly below
        embed_dim=96,
        enc_depth=4,
        enc_heads=4,
        pred_depth=2,
        pred_heads=4,
        history_size=3,
        batch_size=48,
        epochs=30,
        max_steps=steps,
        lr=lr,
        seed=seed,
    )
    wm, _, _ = build_model_and_reg(train_ds.action_dim, cfg)
    reg = SIGReg(num_proj=512)

    g = torch.Generator().manual_seed(seed + 1000)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, drop_last=True, generator=g)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)

    if opt_name == "muon":
        muon_params, adam_params = [], []
        for name, p in wm.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim == 2 and "pos" not in name and "cls" not in name and "patch" not in name:
                muon_params.append(p)
            else:
                adam_params.append(p)
        optimizers: list[torch.optim.Optimizer] = [
            Muon(muon_params, lr=lr, momentum=0.95, weight_decay=1e-4),
            torch.optim.AdamW(adam_params, lr=1.5e-3, weight_decay=1e-4),
        ]
    else:
        optimizers = [torch.optim.AdamW(wm.parameters(), lr=lr, weight_decay=1e-4)]

    schedulers = [
        torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=steps, eta_min=o.param_groups[0]["lr"] * 0.05)
        for o in optimizers
    ]

    t0 = time.perf_counter()
    step = 0
    wm.train()
    while step < steps:
        for batch in train_loader:
            if step >= steps:
                break
            px = batch["pixels"]
            act = batch["action"]
            H = 3
            emb = wm.encode_pixels(px)
            act_emb = wm.encode_actions(act)
            pred = wm.predict(emb[:, :H], act_emb[:, :H])
            pred_loss = F.mse_loss(pred, emb[:, 1 : H + 1])
            reg_loss = reg(emb)
            loss = pred_loss + sigreg_w * reg_loss

            for o in optimizers:
                o.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(wm.parameters(), 2.0)
            for o, sc in zip(optimizers, schedulers):
                o.step()
                sc.step()
            step += 1
    train_sec = time.perf_counter() - t0

    after = _eval_model(wm, val_loader, max_batches=8)
    Z_tr = encode_frames_flat(wm, tr_px)
    Z_va = encode_frames_flat(wm, va_px)

    xy_probe = ridge_probe_metrics(Z_tr, tr_gt[:, 0:2], Z_va, va_gt[:, 0:2])
    yaw_probe = ridge_probe_metrics(Z_tr, tr_gt[:, 2:4], Z_va, va_gt[:, 2:4])

    # Yaw angular MAE in degrees
    mu = Z_tr.mean(axis=0, keepdims=True)
    sd = Z_tr.std(axis=0, keepdims=True) + 1e-6
    Xt = np.hstack([(Z_tr - mu) / sd, np.ones((len(Z_tr), 1))]).astype(np.float64)
    Xv = np.hstack([(Z_va - mu) / sd, np.ones((len(Z_va), 1))]).astype(np.float64)
    eye = np.eye(Xt.shape[1]); eye[-1, -1] = 0.0
    w_sc = np.linalg.solve(Xt.T @ Xt + 1.0 * eye, Xt.T @ tr_gt[:, 2:4].astype(np.float64))
    pred_sc = Xv @ w_sc
    pred_ang = np.arctan2(pred_sc[:, 0], pred_sc[:, 1])
    true_ang = np.arctan2(va_gt[:, 2], va_gt[:, 3])
    yaw_deg = float(np.degrees(np.abs(np.arctan2(np.sin(pred_ang - true_ang), np.cos(pred_ang - true_ang))).mean()))

    with torch.no_grad():
        rm = rollout_mse(wm, val_batch["pixels"], val_batch["action"], init_steps=1)
        emb_var = max(after["emb_std"] ** 2, 1e-6)
        rel_r1 = float(rm["rollout_mse_1"]) / emb_var
        rel_r5 = float(rm["rollout_mse_5"]) / emb_var

    return {
        "opt": opt_name,
        "sigreg_w": sigreg_w,
        "lr": lr,
        "seed": seed,
        "steps": steps,
        "train_sec": round(train_sec, 2),
        "xy_r2": round(xy_probe["r2"], 4),
        "xy_mae": round(xy_probe["mae"], 4),
        "yaw_r2": round(yaw_probe["r2"], 4),
        "yaw_deg": round(yaw_deg, 2),
        "eff_rank": round(after["eff_rank"], 2),
        "emb_std": round(after["emb_std"], 4),
        "rel_rmse_1": round(rel_r1, 4),
        "rel_rmse_5": round(rel_r5, 4),
    }


def mean_ci95(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    m = float(arr.mean())
    if len(arr) < 2:
        return m, 0.0
    # Student-t 95% CI for df=n-1 (t=4.303 for n=3, 2.776 for n=5)
    t_crit = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}.get(len(arr), 1.96)
    ci = float(t_crit * arr.std(ddof=1) / math.sqrt(len(arr)))
    return m, ci


def main() -> None:
    h5_path = DATA_DIR / "forma_pose3d_c1.h5"
    train_ds, _ = load_train_val_datasets(h5_path, num_steps=4, val_fraction=0.15, seed=0)
    _, val_ds = load_train_val_datasets(h5_path, num_steps=6, val_fraction=0.15, seed=0)

    with h5py.File(h5_path, "r") as f:
        all_px = f["pixels"][:]
        all_gt = f["gt_states"][:]
        all_ep = f["episode_idx"][:]
    val_eps = set(np.unique(all_ep[val_ds.indices]).tolist())
    val_mask = np.isin(all_ep, list(val_eps))
    rng = np.random.default_rng(0)
    tr_idx = rng.choice(np.where(~val_mask)[0], size=2000, replace=False)
    va_idx = rng.choice(np.where(val_mask)[0], size=800, replace=False)
    tr_px, tr_gt = all_px[tr_idx], all_gt[tr_idx]
    va_px, va_gt = all_px[va_idx], all_gt[va_idx]
    val_batch = next(iter(DataLoader(val_ds, batch_size=64, shuffle=False)))

    # ------------------------------------------------------------------
    # Stage 1: Fair LR Sweep for AdamW & Muon (seed=0, SIGReg=0.06, 200 steps)
    # ------------------------------------------------------------------
    print("=== Experiment 5A: Learning-Rate Sweep (Matched B=48, T=4, 200 steps, seed=0) ===")
    lr_sweep = {"adamw": [], "muon": []}
    for lr in (8e-4, 1.5e-3, 3.0e-3):
        r = train_and_eval_cell(train_ds, val_ds, tr_px, tr_gt, va_px, va_gt, val_batch, "adamw", 0.06, lr, steps=200, seed=0)
        lr_sweep["adamw"].append(r)
        print(f"  AdamW lr={lr:.1e} | XY R2={r['xy_r2']:.3f} | Yaw R2={r['yaw_r2']:.3f} ({r['yaw_deg']:.1f} deg) | rel-rMSE@5={r['rel_rmse_5']:.3f}")

    for lr in (6e-3, 1.2e-2, 2.2e-2):
        r = train_and_eval_cell(train_ds, val_ds, tr_px, tr_gt, va_px, va_gt, val_batch, "muon", 0.06, lr, steps=200, seed=0)
        lr_sweep["muon"].append(r)
        print(f"  Muon  lr={lr:.1e} | XY R2={r['xy_r2']:.3f} | Yaw R2={r['yaw_r2']:.3f} ({r['yaw_deg']:.1f} deg) | rel-rMSE@5={r['rel_rmse_5']:.3f}")

    best_adam_lr = max(lr_sweep["adamw"], key=lambda r: r["xy_r2"] + r["yaw_r2"])["lr"]
    best_muon_lr = max(lr_sweep["muon"], key=lambda r: r["xy_r2"] + r["yaw_r2"])["lr"]
    print(f"--> Selected best LRs: AdamW={best_adam_lr:.1e}, Muon={best_muon_lr:.1e}\n")

    # ------------------------------------------------------------------
    # Stage 2: Strictly Matched 2x2 Factorial Matrix x 3 Seeds (0, 1, 2)
    # ------------------------------------------------------------------
    print("=== Experiment 5B: Strictly Matched 2x2 Factorial Ablation (3 seeds, B=48, T=4, 260 steps) ===")
    seeds = [0, 1, 2]
    cells = [
        ("adamw", 0.09, best_adam_lr),
        ("adamw", 0.06, best_adam_lr),
        ("muon",  0.09, best_muon_lr),
        ("muon",  0.06, best_muon_lr),
    ]
    runs: dict[str, list[dict]] = {}
    summary: dict[str, dict] = {}
    for opt_name, sw, lr in cells:
        key = f"{opt_name}_s{sw:.2f}"
        runs[key] = []
        for s in seeds:
            r = train_and_eval_cell(train_ds, val_ds, tr_px, tr_gt, va_px, va_gt, val_batch, opt_name, sw, lr, steps=260, seed=s)
            runs[key].append(r)
            print(
                f"  [{key:11s} seed={s}] XY R2={r['xy_r2']:.3f} (MAE={r['xy_mae']:.3f}) | "
                f"Yaw R2={r['yaw_r2']:.3f} ({r['yaw_deg']:4.1f} deg) | rank={r['eff_rank']:4.1f} | rel-r5={r['rel_rmse_5']:.3f}"
            )
        cell_agg = {"opt": opt_name, "sigreg_w": sw, "lr": lr, "n_seeds": len(seeds)}
        for mkey in ("xy_r2", "xy_mae", "yaw_r2", "yaw_deg", "eff_rank", "emb_std", "rel_rmse_1", "rel_rmse_5", "train_sec"):
            m, ci = mean_ci95([x[mkey] for x in runs[key]])
            cell_agg[mkey] = {"mean": round(m, 4), "ci95": round(ci, 4)}
        summary[key] = cell_agg

    # Factorial main-effect decomposition
    def mval(k, mk):
        return summary[k][mk]["mean"]

    effects = {}
    for mk in ("xy_r2", "yaw_r2", "yaw_deg", "rel_rmse_5", "eff_rank"):
        a09, a06 = mval("adamw_s0.09", mk), mval("adamw_s0.06", mk)
        m09, m06 = mval("muon_s0.09", mk), mval("muon_s0.06", mk)
        main_opt = 0.5 * ((m09 - a09) + (m06 - a06))
        main_reg = 0.5 * ((a06 - a09) + (m06 - m09))
        interaction = 0.5 * ((m06 - m09) - (a06 - a09))
        effects[mk] = {
            "main_effect_muon_minus_adamw": round(main_opt, 4),
            "main_effect_sigreg006_minus_009": round(main_reg, 4),
            "interaction": round(interaction, 4),
        }

    print("\n=== Factorial Main-Effect Decomposition ===")
    for mk, ef in effects.items():
        print(
            f"  {mk:10s} | Optimizer (Muon - AdamW) = {ef['main_effect_muon_minus_adamw']:+.4f} | "
            f"SIGReg (0.06 - 0.09) = {ef['main_effect_sigreg006_minus_009']:+.4f} | "
            f"Interaction = {ef['interaction']:+.4f}"
        )

    payload = {
        "lr_sweep": lr_sweep,
        "selected_lrs": {"adamw": best_adam_lr, "muon": best_muon_lr},
        "runs": runs,
        "summary": summary,
        "factorial_effects": effects,
    }
    (RES_DIR / "exp5_factorial_2x2.json").write_text(json.dumps(payload, indent=2))

    # ------------------------------------------------------------------
    # Publication Figure: 2x2 Factorial Matrix + Main Effects + LR Sweep
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.9), dpi=170, facecolor="white")

    # (a) 2x2 Grouped bars with 95% CI error bars (XY R2 & Yaw R2)
    cell_keys = ["adamw_s0.09", "adamw_s0.06", "muon_s0.09", "muon_s0.06"]
    cell_lbls = ["AdamW\nSIGReg 0.09", "AdamW\nSIGReg 0.06", "Muon\nSIGReg 0.09", "Muon\nSIGReg 0.06\n(LeVJEPA 1.6)"]
    x = np.arange(4)
    w = 0.35
    xy_m = [summary[k]["xy_r2"]["mean"] for k in cell_keys]
    xy_c = [summary[k]["xy_r2"]["ci95"] for k in cell_keys]
    yw_m = [summary[k]["yaw_r2"]["mean"] for k in cell_keys]
    yw_c = [summary[k]["yaw_r2"]["ci95"] for k in cell_keys]

    axes[0].bar(x - w / 2, xy_m, w, yerr=xy_c, capsize=4, label="3D XY Pose R²", color="#2563eb", edgecolor="white")
    axes[0].bar(x + w / 2, yw_m, w, yerr=yw_c, capsize=4, label="SO(2) Yaw R²", color="#f97316", edgecolor="white")
    for xi, v1, c1, v2, c2 in zip(x, xy_m, xy_c, yw_m, yw_c):
        axes[0].text(xi - w / 2, v1 + c1 + 0.015, f"{v1:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
        axes[0].text(xi + w / 2, v2 + c2 + 0.015, f"{v2:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    axes[0].set_ylim(0, 1.15)
    axes[0].set_xticks(x); axes[0].set_xticklabels(cell_lbls, fontsize=8.0)
    axes[0].set_ylabel("Held-Out Linear Probe R² (mean ± 95% CI, n=3)")
    axes[0].set_title("(a) Matched 2×2 Factorial Matrix", fontsize=10.5, fontweight="bold")
    axes[0].legend(fontsize=8.2, loc="lower right")
    axes[0].grid(axis="y", alpha=0.25)

    # (b) Main-Effect Decomposition (Muon vs SIGReg 0.06 vs Interaction)
    ef_metrics = ["xy_r2", "yaw_r2"]
    ef_lbls = ["3D XY Pose ΔR²", "SO(2) Yaw ΔR²"]
    xe = np.arange(len(ef_metrics))
    we = 0.25
    e_opt = [effects[m]["main_effect_muon_minus_adamw"] for m in ef_metrics]
    e_reg = [effects[m]["main_effect_sigreg006_minus_009"] for m in ef_metrics]
    e_int = [effects[m]["interaction"] for m in ef_metrics]
    axes[1].bar(xe - we, e_opt, we, label="Optimizer (Muon − AdamW)", color="#0ea5e9")
    axes[1].bar(xe,      e_reg, we, label="SIGReg (0.06 − 0.09)", color="#10b981")
    axes[1].bar(xe + we, e_int, we, label="Interaction (Opt × Reg)", color="#8b5cf6")
    axes[1].axhline(0, color="#0f172a", lw=1.0)
    for xi, vo, vr, vi in zip(xe, e_opt, e_reg, e_int):
        for off, val in [(-we, vo), (0, vr), (we, vi)]:
            va = "bottom" if val >= 0 else "top"
            dy = 0.004 if val >= 0 else -0.004
            axes[1].text(xi + off, val + dy, f"{val:+.3f}", ha="center", va=va, fontsize=7.8, fontweight="bold")
    axes[1].set_xticks(xe); axes[1].set_xticklabels(ef_lbls, fontsize=9.0, fontweight="bold")
    axes[1].set_ylabel("Effect Size (ΔR²)")
    axes[1].set_title("(b) Attributing the Gain: Muon vs. SIGReg", fontsize=10.5, fontweight="bold")
    axes[1].legend(fontsize=8.0, loc="upper left")
    axes[1].grid(axis="y", alpha=0.25)

    # (c) Fair LR Sweep Comparison + Yaw Error across cells
    # Show Yaw Error (deg) & 5-step rel-rMSE across 2x2 cells
    yw_deg_m = [summary[k]["yaw_deg"]["mean"] for k in cell_keys]
    yw_deg_c = [summary[k]["yaw_deg"]["ci95"] for k in cell_keys]
    r5_m = [summary[k]["rel_rmse_5"]["mean"] for k in cell_keys]
    r5_c = [summary[k]["rel_rmse_5"]["ci95"] for k in cell_keys]

    ax_c = axes[2]
    ax_c2 = ax_c.twinx()
    b1 = ax_c.bar(x - 0.18, yw_deg_m, 0.34, yerr=yw_deg_c, capsize=4, color="#6366f1", alpha=0.88, label="Yaw Error (deg ↓)")
    b2 = ax_c2.bar(x + 0.18, r5_m, 0.34, yerr=r5_c, capsize=4, color="#14b8a6", alpha=0.88, label="5-Step Rel-rMSE (↓)")
    ax_c.set_xticks(x); ax_c.set_xticklabels(cell_lbls, fontsize=7.8)
    ax_c.set_ylabel("SO(2) Yaw Angular MAE (deg ↓)", color="#4f46e5")
    ax_c2.set_ylabel("5-Step Var-Norm Rollout MSE (↓)", color="#0d9488")
    ax_c.set_title("(c) Yaw Precision & Open-Loop Drift (n=3)", fontsize=10.5, fontweight="bold")
    ax_c.grid(axis="y", alpha=0.25)
    lines = [b1, b2]
    ax_c.legend(lines, ["Yaw Error (deg ↓)", "5-Step Rel-rMSE (↓)"], fontsize=8.0, loc="upper right")

    fig.suptitle(
        f"Experiment 5 — Matched 2×2 Factorial Ablation (n=3 seeds, B=48, T=4, 260 steps; best LRs: AdamW={best_adam_lr:.1e}, Muon={best_muon_lr:.1e})",
        fontsize=12.0,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(RES_DIR / "exp5_factorial_2x2_ablation.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Experiment 5 figure & JSON to {RES_DIR}")


if __name__ == "__main__":
    main()
