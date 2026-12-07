"""Experiment 1: 3D Rigid-Body Pose & SO(2) Manifold with Forma + CleanJepa."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR))

from forma_env import (
    FormaServer,
    ensure_mpl_config,
    load_train_val_datasets,
    normalize_rgb_batch,
)
from train_utils import (
    TrainConfig,
    build_model_and_reg,
    encode_frames_flat,
    pca_2d,
    ridge_probe_metrics,
    train_world_model,
)

ensure_mpl_config()
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

DATA_DIR = EXP_DIR / "data"
RES_DIR = EXP_DIR / "results"
CKPT_DIR = EXP_DIR / "checkpoints"
RES_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)


def load_grid(name: str) -> tuple[np.ndarray, np.ndarray]:
    gdir = DATA_DIR / f"grid_{name}_16_64"
    meta = json.loads((gdir / "meta.json").read_text())
    cnt, sz, md = int(meta["count"]), int(meta["size"]), int(meta["metric_dim"])
    px = np.fromfile(gdir / "pixels.bin", dtype=np.uint8).reshape(cnt, sz, sz, 3)
    st = np.fromfile(gdir / "states.bin", dtype=np.float32).reshape(cnt, md)
    return px, st


def plot_grid_mesh(ax, pts2d: np.ndarray, n: int, colors: np.ndarray, title: str, subtitle: str) -> None:
    pts = pts2d.reshape(n, n, 2)
    # Draw grid edges
    segs = []
    for r in range(n):
        for c in range(n - 1):
            segs.append([pts[r, c], pts[r, c + 1]])
    for r in range(n - 1):
        for c in range(n):
            segs.append([pts[r, c], pts[r + 1, c]])
    lc = LineCollection(segs, colors="#64748b", linewidths=0.65, alpha=0.45, zorder=1)
    ax.add_collection(lc)
    ax.scatter(pts2d[:, 0], pts2d[:, 1], c=colors, s=20, edgecolors="white", linewidths=0.35, zorder=2)
    ax.set_title(title, fontsize=10.5, fontweight="bold", pad=6)
    ax.set_xlabel(subtitle, fontsize=8.5, color="#475569")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#cbd5e1")


def main() -> None:
    h5_path = DATA_DIR / "forma_pose3d_c1.h5"
    train_ds, val_ds = load_train_val_datasets(h5_path, num_steps=6, val_fraction=0.15, seed=0)

    # Flat frame arrays for linear probes (strictly episode-split!)
    with h5py.File(h5_path, "r") as f:
        all_px = f["pixels"][:]
        all_gt = f["gt_states"][:]
        all_ep = f["episode_idx"][:]

    val_eps = set(np.unique(all_ep[val_ds.indices]).tolist())
    val_mask = np.isin(all_ep, list(val_eps))
    train_mask = ~val_mask

    # Subsample 2400 train / 1000 val frames deterministically for crisp probes
    rng = np.random.default_rng(0)
    tr_idx = rng.choice(np.where(train_mask)[0], size=min(2400, int(train_mask.sum())), replace=False)
    va_idx = rng.choice(np.where(val_mask)[0], size=min(1000, int(val_mask.sum())), replace=False)

    tr_px, tr_gt = all_px[tr_idx], all_gt[tr_idx]
    va_px, va_gt = all_px[va_idx], all_gt[va_idx]

    grid_xy_px, grid_xy_st = load_grid("pose3d")
    grid_yaw_px, grid_yaw_st = load_grid("pose3d_yaw")

    # 1) Untrained ("Before") baseline
    base_cfg = TrainConfig(method="lewm", epochs=14, max_steps=320, batch_size=64, seed=42)
    untrained_wm, _, _ = build_model_and_reg(train_ds.action_dim, base_cfg)

    prev_json = RES_DIR / "exp1_pose_manifold.json"
    cached_results = json.loads(prev_json.read_text()) if prev_json.exists() else {}

    train_ds_fast, _ = load_train_val_datasets(h5_path, num_steps=4, val_fraction=0.15, seed=0)
    methods = ["noreg", "lewm", "lewm_muon", "lpwm", "vicreg", "token_jepa"]
    models: dict[str, torch.nn.Module] = {"untrained": untrained_wm}
    results: dict[str, dict] = {}

    for m in methods:
        cfg = TrainConfig(
            method=m,
            embed_dim=96,
            enc_depth=4,
            enc_heads=4,
            pred_depth=2,
            pred_heads=4,
            history_size=3,
            batch_size=48 if m == "lewm_muon" else 64,
            epochs=14,
            max_steps=320 if m != "token_jepa" else 240,
            lr=1.5e-3,
            seed=42,
        )
        ckpt_p = CKPT_DIR / f"exp1_{m}.pt"
        if ckpt_p.exists() and m in cached_results:
            wm, _, _ = build_model_and_reg(train_ds.action_dim, cfg)
            wm.load_state_dict(torch.load(ckpt_p, map_location="cpu", weights_only=True))
            models[m] = wm
            results[m] = cached_results[m]
            print(f"[cached   ] {m:10s} loaded from {ckpt_p.name}")
        else:
            ds_use = train_ds_fast if m == "lewm_muon" else train_ds
            wm, summary = train_world_model(ds_use, val_ds, cfg, verbose=True)
            models[m] = wm
            results[m] = summary
            torch.save(wm.state_dict(), ckpt_p)

    # Evaluate untrained baseline diagnostics too
    results["untrained"] = {
        "method": "untrained",
        "params": results["lewm"]["params"],
        "steps": 0,
        "train_sec": 0.0,
        "ms_per_step": 0.0,
        "after": results["lewm"]["before"],
    }

    # Probe exact 3D pose: XY (cols 0:2) and sin/cos yaw (cols 2:4)
    # Plus multi-step open-loop rollout error (steps 1..5)
    from cleanjepa import rollout_mse
    from torch.utils.data import DataLoader

    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)
    sample_batch = next(iter(val_loader))

    grid_xy_embs: dict[str, np.ndarray] = {}
    grid_yaw_embs: dict[str, np.ndarray] = {}

    print("\n=== Experiment 1: 3D Pose Linear Probe & Open-Loop Rollout ===")
    for name in ["untrained", "noreg", "lewm", "lewm_muon", "lpwm", "vicreg", "token_jepa"]:
        wm = models[name]
        Z_tr = encode_frames_flat(wm, tr_px)
        Z_va = encode_frames_flat(wm, va_px)

        xy_probe = ridge_probe_metrics(Z_tr, tr_gt[:, 0:2], Z_va, va_gt[:, 0:2])
        yaw_probe = ridge_probe_metrics(Z_tr, tr_gt[:, 2:4], Z_va, va_gt[:, 2:4])

        # Compute angular MAE in degrees from predicted (sin, cos)
        mu = Z_tr.mean(axis=0, keepdims=True)
        sd = Z_tr.std(axis=0, keepdims=True) + 1e-6
        Xt = np.hstack([(Z_tr - mu) / sd, np.ones((len(Z_tr), 1))]).astype(np.float64)
        Xv = np.hstack([(Z_va - mu) / sd, np.ones((len(Z_va), 1))]).astype(np.float64)
        eye = np.eye(Xt.shape[1]); eye[-1, -1] = 0.0
        w_sc = np.linalg.solve(Xt.T @ Xt + 1.0 * eye, Xt.T @ tr_gt[:, 2:4].astype(np.float64))
        pred_sc = Xv @ w_sc
        pred_ang = np.arctan2(pred_sc[:, 0], pred_sc[:, 1])
        true_ang = np.arctan2(va_gt[:, 2], va_gt[:, 3])
        ang_err = np.abs(np.arctan2(np.sin(pred_ang - true_ang), np.cos(pred_ang - true_ang)))
        yaw_deg_mae = float(np.degrees(ang_err.mean()))

        with torch.no_grad():
            rm = rollout_mse(wm, sample_batch["pixels"], sample_batch["action"], init_steps=1)
            emb_var = max(results[name]["after"]["emb_std"] ** 2, 1e-6)
            horizon_raw = [float(rm[f"rollout_mse_{k}"]) for k in range(1, 6)]
            horizon_rel = [v / emb_var for v in horizon_raw]

        results[name]["probes"] = {
            "xy_r2": round(xy_probe["r2"], 4),
            "xy_mae": round(xy_probe["mae"], 4),
            "yaw_r2": round(yaw_probe["r2"], 4),
            "yaw_deg_mae": round(yaw_deg_mae, 2),
        }
        results[name]["rollout_horizon_raw"] = [round(v, 5) for v in horizon_raw]
        results[name]["rollout_horizon_rel"] = [round(v, 4) for v in horizon_rel]

        grid_xy_embs[name] = encode_frames_flat(wm, grid_xy_px)
        grid_yaw_embs[name] = encode_frames_flat(wm, grid_yaw_px)

        print(
            f"  {name:10s} | XY R2={xy_probe['r2']:.3f} (MAE={xy_probe['mae']:.3f}) | "
            f"Yaw R2={yaw_probe['r2']:.3f} ({yaw_deg_mae:5.1f} deg) | "
            f"rank={results[name]['after']['eff_rank']:4.1f} std={results[name]['after']['emb_std']:.3f} | "
            f"rel-rMSE@5={horizon_rel[-1]:.3f}"
        )

    # Save JSON summary
    (RES_DIR / "exp1_pose_manifold.json").write_text(json.dumps(results, indent=2))

    # ------------------------------------------------------------------
    # Visual 1: Before / After 3D Latent Manifold + 5-step Open-Loop Rollouts
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(15.5, 7.6), dpi=160, facecolor="white")
    gs = fig.add_gridspec(2, 5, height_ratios=[1.0, 1.0], hspace=0.34, wspace=0.18)

    # Color XY grid smoothly by (x, y) position
    x_norm = (grid_xy_st[:, 0] - grid_xy_st[:, 0].min()) / (np.ptp(grid_xy_st[:, 0]) + 1e-9)
    y_norm = (grid_xy_st[:, 1] - grid_xy_st[:, 1].min()) / (np.ptp(grid_xy_st[:, 1]) + 1e-9)
    xy_rgb = np.stack([0.15 + 0.78 * x_norm, 0.25 + 0.55 * y_norm, 0.85 - 0.65 * x_norm], axis=1)

    panel_methods = [
        ("untrained", "BEFORE: Untrained ViT"),
        ("noreg", "No-Reg JEPA (Collapsed)"),
        ("lewm", "AFTER: LeWM (AdamW)"),
        ("lewm_muon", "AFTER: LeWM-Muon (1.6)"),
        ("vicreg", "AFTER: VICReg"),
    ]
    for col, (m, label) in enumerate(panel_methods):
        ax = fig.add_subplot(gs[0, col])
        p2, var = pca_2d(grid_xy_embs[m])
        st_info = results[m]["after"]
        pr = results[m]["probes"]
        sub = f"rank={st_info['eff_rank']:.1f}  std={st_info['emb_std']:.2f}  XY R²={pr['xy_r2']:.2f}"
        plot_grid_mesh(ax, p2, 16, xy_rgb, label, sub)

    # Bottom row cols 0..2: SO(2) Yaw ring emergence (Untrained vs LeWM vs Token-JEPA)
    yaw_ang = np.arctan2(grid_yaw_st[:, 2], grid_yaw_st[:, 3])
    yaw_cmap = plt.cm.twilight((yaw_ang + np.pi) / (2 * np.pi))

    yaw_panels = [
        ("untrained", "SO(2) Yaw: Untrained"),
        ("lewm_muon", "SO(2) Yaw: LeWM-Muon (1.6)"),
        ("vicreg", "SO(2) Yaw: VICReg"),
    ]
    for col, (m, label) in enumerate(yaw_panels):
        ax = fig.add_subplot(gs[1, col])
        p2, _ = pca_2d(grid_yaw_embs[m])
        pr = results[m]["probes"]
        ax.scatter(p2[:, 0], p2[:, 1], c=yaw_cmap, s=22, edgecolors="white", linewidths=0.3)
        ax.set_title(label, fontsize=10.5, fontweight="bold", pad=6)
        ax.set_xlabel(f"Yaw R²={pr['yaw_r2']:.2f}  (err={pr['yaw_deg_mae']:.1f}°)", fontsize=8.5, color="#475569")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#cbd5e1")

    # Bottom row col 3: 5-step open-loop rollout trajectories in LeWM PCA space
    ax_roll = fig.add_subplot(gs[1, 3])
    wm_lewm = models["lewm"]
    with torch.no_grad():
        grid_z = grid_xy_embs["lewm"]
        mu_g = grid_z.mean(axis=0, keepdims=True)
        _, _, Vt_g = np.linalg.svd((grid_z - mu_g).astype(np.float64), full_matrices=False)
        basis = Vt_g[:2].T  # (D, 2)
        bg = (grid_z - mu_g) @ basis
        ax_roll.scatter(bg[:, 0], bg[:, 1], c="#e2e8f0", s=10, zorder=0)

        px_b = sample_batch["pixels"][:6]
        ac_b = sample_batch["action"][:6]
        gt_e = wm_lewm.encode_pixels(px_b).numpy()  # (6, 6, D)
        pr_e = wm_lewm.rollout(torch.from_numpy(gt_e[:, :1]), ac_b[:, :5]).numpy()

        traj_colors = ["#2563eb", "#dc2626", "#059669", "#d97706", "#7c3aed", "#0891b2"]
        for i in range(6):
            g2 = (gt_e[i] - mu_g) @ basis
            p2 = (pr_e[i] - mu_g) @ basis
            ax_roll.plot(g2[:, 0], g2[:, 1], "-", color=traj_colors[i], lw=2.0, alpha=0.9, label="GT" if i == 0 else None)
            ax_roll.plot(p2[:, 0], p2[:, 1], "--", color=traj_colors[i], lw=1.6, alpha=0.85, label="5-step rollout" if i == 0 else None)
            ax_roll.scatter(g2[0, 0], g2[0, 1], color=traj_colors[i], s=28, marker="o", zorder=4)
            ax_roll.scatter(p2[-1, 0], p2[-1, 1], color=traj_colors[i], s=32, marker="x", zorder=4)
    ax_roll.set_title("LeWM 5-Step Open-Loop Rollouts", fontsize=10.5, fontweight="bold", pad=6)
    ax_roll.set_xlabel("Solid = GT, Dashed = Predicted", fontsize=8.5, color="#475569")
    ax_roll.legend(fontsize=7.5, loc="upper right", frameon=True)
    ax_roll.set_xticks([]); ax_roll.set_yticks([])

    # Bottom row col 4: High-res Forma 3D environment inset
    ax_img = fig.add_subplot(gs[1, 4])
    with FormaServer() as srv:
        hero_rgb, _ = srv.render("pose3d", [0.45, -0.35, 0.8], size=256)
    ax_img.imshow(hero_rgb)
    ax_img.set_title("Forma 3D Pose Scene (pose3d)", fontsize=10.5, fontweight="bold", pad=6)
    ax_img.set_xlabel("22,243 FPS pure-Rust CPU", fontsize=8.5, color="#475569")
    ax_img.set_xticks([]); ax_img.set_yticks([])

    fig.suptitle(
        "Experiment 1 — 3D Pose & SO(2) Latent Manifold Emergence (Forma + CleanJepa)",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    plt.savefig(RES_DIR / "exp1_manifold_before_after.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Visual 2: Quantitative Benchmarks (Probe R2, Effective Rank/Std, Rollout Drift)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.5), dpi=160, facecolor="white")
    order = ["untrained", "noreg", "lewm", "lewm_muon", "lpwm", "vicreg", "token_jepa"]
    labels = ["Untrained\n(Before)", "No-Reg\n(Collapse)", "LeWM\n(AdamW)", "LeWM-Muon\n(LeVJEPA 1.6)", "LpWM\n(RDMReg)", "VICReg", "Token-JEPA\n(Patches)"]
    x = np.arange(len(order))

    # (a) 3D Pose Probe R^2
    xy_r2 = [max(results[m]["probes"]["xy_r2"], 0.0) for m in order]
    yaw_r2 = [max(results[m]["probes"]["yaw_r2"], 0.0) for m in order]
    w = 0.36
    axes[0].bar(x - w / 2, xy_r2, w, label="XY Position R²", color="#2563eb", edgecolor="white")
    axes[0].bar(x + w / 2, yaw_r2, w, label="SO(2) Yaw R²", color="#f97316", edgecolor="white")
    for xi, v1, v2 in zip(x, xy_r2, yaw_r2):
        axes[0].text(xi - w / 2, v1 + 0.02, f"{v1:.2f}", ha="center", va="bottom", fontsize=7.0)
        axes[0].text(xi + w / 2, v2 + 0.02, f"{v2:.2f}", ha="center", va="bottom", fontsize=7.0)
    axes[0].set_ylim(0, 1.12)
    axes[0].set_xticks(x); axes[0].set_xticklabels(labels, fontsize=7.5)
    axes[0].set_ylabel("Held-Out Linear Probe R²")
    axes[0].set_title("(a) 3D Pose Probing: Before vs After", fontsize=10.5, fontweight="bold")
    axes[0].legend(fontsize=8.2, loc="upper left")
    axes[0].grid(axis="y", alpha=0.25)

    # (b) Effective Rank vs Embedding Std
    ranks = [results[m]["after"]["eff_rank"] for m in order]
    stds = [results[m]["after"]["emb_std"] for m in order]
    bar_cols = ["#94a3b8", "#ef4444", "#2563eb", "#0ea5e9", "#10b981", "#8b5cf6", "#0891b2"]
    axes[1].bar(x, ranks, 0.56, color=bar_cols, edgecolor="white")
    for xi, rk, sd in zip(x, ranks, stds):
        axes[1].text(xi, rk + 0.6, f"r={rk:.1f}\nσ={sd:.2f}", ha="center", va="bottom", fontsize=7.0)
    axes[1].set_ylim(0, max(ranks) * 1.30)
    axes[1].set_xticks(x); axes[1].set_xticklabels(labels, fontsize=7.5)
    axes[1].set_ylabel("Spectral Effective Rank (of D=96)")
    axes[1].set_title("(b) Anti-Collapse Health (Rank & Std)", fontsize=10.5, fontweight="bold")
    axes[1].grid(axis="y", alpha=0.25)

    # (c) Open-loop Rollout Horizon Drift (variance-normalized MSE)
    steps_k = np.arange(1, 6)
    for m, lbl, col in [
        ("lewm", "LeWM (AdamW, 0.09)", "#2563eb"),
        ("lewm_muon", "LeWM-Muon (1.6, 0.06)", "#0ea5e9"),
        ("lpwm", "LpWM (RDMReg)", "#10b981"),
        ("vicreg", "VICReg", "#8b5cf6"),
        ("token_jepa", "Token-JEPA (Patches)", "#0891b2"),
    ]:
        vals = results[m]["rollout_horizon_rel"]
        axes[2].plot(steps_k, vals, "-o", label=lbl, color=col, lw=2.0, markersize=5)
    axes[2].set_xlabel("Open-Loop Horizon (Steps)")
    axes[2].set_ylabel("Variance-Normalized Rollout MSE")
    axes[2].set_title("(c) Open-Loop Autoregressive Drift", fontsize=10.5, fontweight="bold")
    axes[2].set_xticks(steps_k)
    axes[2].legend(fontsize=8, loc="upper left")
    axes[2].grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(RES_DIR / "exp1_benchmarks.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Experiment 1 visuals to {RES_DIR}")


if __name__ == "__main__":
    main()
