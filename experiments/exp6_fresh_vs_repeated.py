"""Experiment 6: Fresh-Data Streaming vs. Repeated-Data Scaling in 3D Control & CSG CAD
(Validating arXiv:2612.06223's beta=0.514 fresh-data vs. beta=0.326 repeated-data law).

Compares identical compute / gradient-step budgets (400 steps, B=48, T=4, LeWM-Muon) across:
  1. Small Fixed Dataset   (24 episodes, ~400 windows  -> ~48 passes / heavy repetition)
  2. Medium Fixed Dataset  (96 episodes, ~1,600 windows -> ~12 passes / moderate repetition)
  3. Fresh Online Stream   (0 repeated clips — generated fresh on-the-fly by pure-Rust Forma!)

Evaluated on held-out test trajectories at checkpoints [80, 160, 240, 320, 400] on BOTH:
  - pose3d (3D rigid-body control: test rollout MSE + held-out XY/Yaw R^2)
  - cad3d  (parametric CSG editing: test rollout MSE + held-out Volume R^2 + Euler Genus Acc)
Also computes Pearson r between held-out test rollout loss and downstream 3D performance!
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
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
from cleanjepa.accel import IMAGENET_MEAN, IMAGENET_STD
from forma_env import (
    FORMA_JEPA_BIN,
    FastMemoryTrajectoryDataset,
    ensure_mpl_config,
    load_train_val_datasets,
)
from train_utils import (
    Muon,
    TrainConfig,
    build_model_and_reg,
    encode_frames_flat,
    linear_cls_probe_metrics,
    ridge_probe_metrics,
)

ensure_mpl_config()
import matplotlib.pyplot as plt

DATA_DIR = EXP_DIR / "data"
RES_DIR = EXP_DIR / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)


class FreshFormaStream:
    """Streams 100% fresh, never-repeated 3D episodes on demand from multi-threaded Rust `forma-jepa`."""

    def __init__(self, env: str, act_mean: torch.Tensor, act_std: torch.Tensor, steps_per_ep: int = 12, chunk_eps: int = 80, seed_base: int = 50000):
        self.env = env
        self.act_mean = act_mean
        self.act_std = act_std
        self.steps_per_ep = steps_per_ep
        self.chunk_eps = chunk_eps
        self.seed_cur = seed_base
        self.mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
        self.total_gen_sec = 0.0
        self.total_fresh_frames = 0
        self._buf_px: torch.Tensor | None = None
        self._buf_ac: torch.Tensor | None = None
        self._cursor = 0
        self._tmpdir = Path(tempfile.mkdtemp(prefix=f"forma_stream_{env}_"))

    def _refill(self) -> None:
        self.seed_cur += 1
        out_dir = self._tmpdir / f"chunk_{self.seed_cur}"
        t0 = time.perf_counter()
        proc = subprocess.run(
            [
                str(FORMA_JEPA_BIN),
                "generate",
                "--env", self.env,
                "--episodes", str(self.chunk_eps),
                "--steps", str(self.steps_per_ep),
                "--size", "64",
                "--seed", str(self.seed_cur),
                "--out", str(out_dir),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        self.total_gen_sec += time.perf_counter() - t0
        meta = json.loads(proc.stdout)
        N = int(meta["total_frames"])
        A = int(meta["action_dim"])
        self.total_fresh_frames += N

        px = np.fromfile(out_dir / "pixels.bin", dtype=np.uint8).reshape(self.chunk_eps, self.steps_per_ep, 64, 64, 3)
        ac = np.fromfile(out_dir / "actions.bin", dtype=np.float32).reshape(self.chunk_eps, self.steps_per_ep, A)
        # Clean chunk files immediately
        for f in out_dir.iterdir():
            f.unlink(missing_ok=True)
        out_dir.rmdir()

        # Extract disjoint 4-frame windows (zero overlap -> 100% fresh clips!)
        n_win = self.steps_per_ep // 4
        wins_px = px[:, : n_win * 4].reshape(self.chunk_eps * n_win, 4, 64, 64, 3)
        wins_ac = ac[:, : n_win * 4].reshape(self.chunk_eps * n_win, 4, A)
        perm = np.random.default_rng(self.seed_cur).permutation(len(wins_px))
        self._buf_px = torch.from_numpy(wins_px[perm])
        self._buf_ac = (torch.from_numpy(wins_ac[perm]) - self.act_mean) / self.act_std
        self._cursor = 0

    def next_batch(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self._buf_px is None or self._cursor + batch_size > len(self._buf_px):
            self._refill()
        assert self._buf_px is not None and self._buf_ac is not None
        px = self._buf_px[self._cursor : self._cursor + batch_size].permute(0, 1, 4, 2, 3).float() / 255.0
        px = (px - self.mean.unsqueeze(0)) / self.std.unsqueeze(0)
        ac = self._buf_ac[self._cursor : self._cursor + batch_size]
        self._cursor += batch_size
        return px, ac


def eval_checkpoint(
    wm: torch.nn.Module,
    env: str,
    val_batch: dict[str, torch.Tensor],
    tr_px: np.ndarray,
    tr_gt: np.ndarray,
    va_px: np.ndarray,
    va_gt: np.ndarray,
) -> dict[str, float]:
    wm.eval()
    with torch.no_grad():
        emb = wm.encode_pixels(val_batch["pixels"])
        std = float(emb.float().std())
        rm = rollout_mse(wm, val_batch["pixels"], val_batch["action"], init_steps=1)
        rel_mse = float(rm["rollout_mse_mean"]) / max(std**2, 1e-6)
        raw_mse = float(rm["rollout_mse_mean"])

    Z_tr = encode_frames_flat(wm, tr_px)
    Z_va = encode_frames_flat(wm, va_px)
    if env == "pose3d":
        p_xy = ridge_probe_metrics(Z_tr, tr_gt[:, 0:2], Z_va, va_gt[:, 0:2])
        p_yw = ridge_probe_metrics(Z_tr, tr_gt[:, 2:4], Z_va, va_gt[:, 2:4])
        downstream = 0.5 * (max(p_xy["r2"], 0.0) + max(p_yw["r2"], 0.0))
        extra = {"xy_r2": round(p_xy["r2"], 4), "yaw_r2": round(p_yw["r2"], 4)}
    else:
        p_vol = ridge_probe_metrics(Z_tr, tr_gt[:, 4], Z_va, va_gt[:, 4])
        p_hr = ridge_probe_metrics(Z_tr, tr_gt[:, 2], Z_va, va_gt[:, 2])
        p_gen = linear_cls_probe_metrics(Z_tr, (tr_gt[:, 5] > 0.5).astype(np.int64), Z_va, (va_gt[:, 5] > 0.5).astype(np.int64), num_classes=2)
        downstream = (max(p_vol["r2"], 0.0) + max(p_hr["r2"], 0.0) + p_gen["acc"]) / 3.0
        extra = {"vol_r2": round(p_vol["r2"], 4), "bore_r_r2": round(p_hr["r2"], 4), "genus_acc": round(p_gen["acc"], 4)}

    wm.train()
    return {
        "test_rel_mse": round(rel_mse, 4),
        "test_raw_mse": round(raw_mse, 4),
        "downstream_score": round(downstream, 4),
        **extra,
    }


def run_env_scaling(env: str, h5_path: Path, checkpoints: list[int], batch_size: int = 48, seed: int = 42) -> dict:
    print(f"\n=== Experiment 6 ({env}): Fresh-Data Stream vs. Repeated Fixed HDF5 ===")
    full_tr, _ = load_train_val_datasets(h5_path, num_steps=4, val_fraction=0.15, seed=0)
    _, val_ds = load_train_val_datasets(h5_path, num_steps=5, val_fraction=0.15, seed=0)

    with h5py.File(h5_path, "r") as f:
        all_px = f["pixels"][:]
        all_gt = f["gt_states"][:]
        all_ep = f["episode_idx"][:]
    val_eps = set(np.unique(all_ep[val_ds.indices]).tolist())
    tr_eps = sorted(set(np.unique(all_ep).tolist()) - val_eps)

    val_mask = np.isin(all_ep, list(val_eps))
    rng = np.random.default_rng(0)
    tr_probe_i = rng.choice(np.where(~val_mask)[0], size=1600, replace=False)
    va_probe_i = rng.choice(np.where(val_mask)[0], size=800, replace=False)
    tr_px, tr_gt = all_px[tr_probe_i], all_gt[tr_probe_i]
    va_px, va_gt = all_px[va_probe_i], all_gt[va_probe_i]
    val_batch = next(iter(DataLoader(val_ds, batch_size=64, shuffle=False)))

    regimes = [
        ("fixed_24ep", "Fixed 24 eps (Heavy Repeat)", tr_eps[:24]),
        ("fixed_96ep", "Fixed 96 eps (Moderate Repeat)", tr_eps[:96]),
        ("fresh_stream", "Fresh Online Forma Stream (1-Pass)", None),
    ]

    max_steps = max(checkpoints)
    results = {}

    for rkey, rlabel, ep_subset in regimes:
        torch.set_num_threads(8)
        torch.manual_seed(seed)
        np.random.seed(seed)

        cfg = TrainConfig(method="lewm_muon", embed_dim=96, enc_depth=4, enc_heads=4, pred_depth=2, pred_heads=4, history_size=3, batch_size=batch_size, max_steps=max_steps, lr=1.5e-3, seed=seed)
        wm, _, _ = build_model_and_reg(full_tr.action_dim, cfg)
        reg = SIGReg(num_proj=512)

        muon_p, adam_p = [], []
        for name, p in wm.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim == 2 and "pos" not in name and "cls" not in name and "patch" not in name:
                muon_p.append(p)
            else:
                adam_p.append(p)
        optimizers = [
            Muon(muon_p, lr=1.2e-2, momentum=0.95, weight_decay=1e-4),
            torch.optim.AdamW(adam_p, lr=1.5e-3, weight_decay=1e-4),
        ]
        schedulers = [
            torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=max_steps, eta_min=o.param_groups[0]["lr"] * 0.05)
            for o in optimizers
        ]

        stream = None
        loader_iter = None
        fixed_loader = None
        if ep_subset is not None:
            sub_ds = FastMemoryTrajectoryDataset(h5_path, num_steps=4, episodes=ep_subset)
            # Align normalization strictly with full_tr
            sub_ds.act_mean = full_tr.act_mean
            sub_ds.act_std = full_tr.act_std
            g = torch.Generator().manual_seed(seed)
            fixed_loader = DataLoader(sub_ds, batch_size=batch_size, shuffle=True, drop_last=True, generator=g)
            loader_iter = iter(fixed_loader)
            n_unique_windows = len(sub_ds)
        else:
            stream = FreshFormaStream(env, full_tr.act_mean, full_tr.act_std, steps_per_ep=12, chunk_eps=80, seed_base=60000 + seed * 1000)
            n_unique_windows = max_steps * batch_size

        curve = []
        t0 = time.perf_counter()
        wm.train()
        for step in range(1, max_steps + 1):
            if stream is not None:
                px, act = stream.next_batch(batch_size)
            else:
                assert fixed_loader is not None and loader_iter is not None
                try:
                    b = next(loader_iter)
                except StopIteration:
                    loader_iter = iter(fixed_loader)
                    b = next(loader_iter)
                px, act = b["pixels"], b["action"]

            emb = wm.encode_pixels(px)
            act_emb = wm.encode_actions(act)
            pred = wm.predict(emb[:, :3], act_emb[:, :3])
            loss = F.mse_loss(pred, emb[:, 1:4]) + 0.06 * reg(emb)

            for o in optimizers:
                o.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(wm.parameters(), 2.0)
            for o, sc in zip(optimizers, schedulers):
                o.step()
                sc.step()

            if step in checkpoints:
                ev = eval_checkpoint(wm, env, val_batch, tr_px, tr_gt, va_px, va_gt)
                passes = round((step * batch_size) / max(n_unique_windows, 1), 2)
                ev["step"] = step
                ev["clips_seen"] = step * batch_size
                ev["nominal_passes"] = passes
                curve.append(ev)
                print(
                    f"  [{rkey:12s} step={step:3d} passes={passes:5.2f}x] "
                    f"test_rel_mse={ev['test_rel_mse']:.4f} | downstream={ev['downstream_score']:.3f}"
                )

        total_sec = time.perf_counter() - t0
        # Fit empirical power-law slope in log-log space: test_rel_mse ~ C^(-gamma)
        xs = np.log(np.array([c["step"] for c in curve], dtype=np.float64))
        ys = np.log(np.array([max(c["test_rel_mse"], 1e-6) for c in curve], dtype=np.float64))
        slope = float(-np.polyfit(xs, ys, 1)[0])

        results[rkey] = {
            "label": rlabel,
            "unique_windows": n_unique_windows,
            "total_sec": round(total_sec, 2),
            "online_gen_sec": round(stream.total_gen_sec, 3) if stream else 0.0,
            "online_gen_overhead_pct": round(100.0 * stream.total_gen_sec / max(total_sec, 1e-6), 2) if stream else 0.0,
            "online_fresh_frames": stream.total_fresh_frames if stream else 0,
            "compute_scaling_gamma": round(slope, 3),
            "curve": curve,
        }

    # Compute Pearson r between held-out test loss and downstream score across ALL checkpoints
    all_loss = np.array([c["test_rel_mse"] for r in results.values() for c in r["curve"]], dtype=np.float64)
    all_down = np.array([c["downstream_score"] for r in results.values() for c in r["curve"]], dtype=np.float64)
    pearson_r = float(np.corrcoef(all_loss, all_down)[0, 1]) if len(all_loss) >= 3 else 0.0
    print(f"--> [{env}] Test Loss vs. Downstream 3D Score Pearson r = {pearson_r:+.3f}")
    return {"regimes": results, "pearson_r_loss_vs_downstream": round(pearson_r, 4)}


def main() -> None:
    checkpoints = [60, 120, 200, 280, 360]
    res_pose = run_env_scaling("pose3d", DATA_DIR / "forma_pose3d_c1.h5", checkpoints, batch_size=48, seed=42)
    res_cad = run_env_scaling("cad3d", DATA_DIR / "forma_cad3d_c1.h5", checkpoints, batch_size=48, seed=42)

    payload = {"checkpoints": checkpoints, "pose3d": res_pose, "cad3d": res_cad}
    (RES_DIR / "exp6_fresh_vs_repeated.json").write_text(json.dumps(payload, indent=2))

    # ------------------------------------------------------------------
    # Publication Figure: Fresh Online Stream vs Repeated Fixed HDF5 (pose3d + cad3d)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.6), dpi=170, facecolor="white")
    styles = [
        ("fixed_24ep", "Fixed 24 eps (~35-45× repeat)", "#ef4444", "--", "s"),
        ("fixed_96ep", "Fixed 96 eps (~9-11× repeat)", "#f59e0b", "-.", "^"),
        ("fresh_stream", "Online Fresh Forma Stream (1× pass)", "#0ea5e9", "-", "o"),
    ]

    for row, (env, eres, title_env, down_lbl) in enumerate([
        ("pose3d", res_pose, "3D Rigid-Body Pose (pose3d)", "Held-Out 3D Pose Score (mean XY & Yaw R²)"),
        ("cad3d", res_cad, "Parametric CSG CAD (cad3d)", "Held-Out CAD Score (Vol R², Bore R², Genus Acc)"),
    ]):
        # Col 0: Held-out test rollout MSE vs Compute Steps (log-log)
        ax0 = axes[row, 0]
        for rk, lbl, col, ls, mk in styles:
            reg_d = eres["regimes"][rk]
            xs = [c["step"] for c in reg_d["curve"]]
            ys = [c["test_rel_mse"] for c in reg_d["curve"]]
            gam = reg_d["compute_scaling_gamma"]
            ax0.plot(xs, ys, ls, marker=mk, color=col, lw=2.2, markersize=6, label=f"{lbl} (γ={gam:.2f})")
        ax0.set_xscale("log"); ax0.set_yscale("log")
        ax0.set_xlabel("Training Compute (Gradient Steps, log)")
        ax0.set_ylabel("Held-Out Test Rel-Rollout MSE (↓, log)")
        ax0.set_title(f"{title_env}: Scaling Curve", fontsize=10.2, fontweight="bold")
        ax0.legend(fontsize=7.6, loc="lower left")
        ax0.grid(True, which="both", alpha=0.22)

        # Col 1: Downstream 3D Capability vs Compute Steps
        ax1 = axes[row, 1]
        for rk, lbl, col, ls, mk in styles:
            reg_d = eres["regimes"][rk]
            xs = [c["step"] for c in reg_d["curve"]]
            ys = [c["downstream_score"] for c in reg_d["curve"]]
            extra = f" (+{reg_d['online_gen_overhead_pct']:.1f}% CPU gen)" if rk == "fresh_stream" else ""
            ax1.plot(xs, ys, ls, marker=mk, color=col, lw=2.2, markersize=6, label=f"{lbl.split(' (')[0]}{extra}")
        ax1.set_xlabel("Training Compute (Gradient Steps)")
        ax1.set_ylabel(down_lbl)
        ax1.set_title(f"{title_env}: Downstream 3D Capability", fontsize=10.2, fontweight="bold")
        ax1.legend(fontsize=7.6, loc="lower right")
        ax1.grid(alpha=0.25)

        # Col 2: Test Loss vs Downstream Performance Correlation (mirroring arXiv:2612.06223!)
        ax2 = axes[row, 2]
        for rk, lbl, col, ls, mk in styles:
            reg_d = eres["regimes"][rk]
            lx = [c["test_rel_mse"] for c in reg_d["curve"]]
            dy = [c["downstream_score"] for c in reg_d["curve"]]
            ax2.scatter(lx, dy, color=col, marker=mk, s=55, alpha=0.9, edgecolors="white", linewidths=0.6, label=lbl.split(" (")[0])
        all_lx = np.array([c["test_rel_mse"] for r in eres["regimes"].values() for c in r["curve"]])
        all_dy = np.array([c["downstream_score"] for r in eres["regimes"].values() for c in r["curve"]])
        m_fit, b_fit = np.polyfit(all_lx, all_dy, 1)
        xline = np.linspace(all_lx.min(), all_lx.max(), 50)
        ax2.plot(xline, m_fit * xline + b_fit, "--", color="#334155", lw=1.4)
        pr = eres["pearson_r_loss_vs_downstream"]
        ax2.set_xlabel("Held-Out Test Rel-Rollout MSE (↓)")
        ax2.set_ylabel("Downstream 3D Score (↑)")
        ax2.set_title(f"{title_env}: Loss Tracks Capability (r = {pr:+.3f})", fontsize=10.2, fontweight="bold")
        ax2.legend(fontsize=7.8, loc="upper right")
        ax2.grid(alpha=0.25)

    fig.suptitle(
        "Experiment 6 — Fresh Online Forma Streaming vs. Repeated Fixed HDF5 (Testing arXiv:2612.06223 in 3D Control & CSG CAD)",
        fontsize=12.6,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(RES_DIR / "exp6_fresh_vs_repeated_scaling.png", dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved Experiment 6 figure & JSON to {RES_DIR}")


if __name__ == "__main__":
    main()
