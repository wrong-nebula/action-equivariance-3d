"""Experiment 7: Multi-Family 3D CAD LeVJEPA 1.6 Pretraining + Zero-Shot Real-STL `forma-print` DFM Screening.

Trains a 12-layer ViT-Tiny (7.91M, 128x128, D=192) self-supervised on 100% fresh online
7-family mechanical CAD camera-orbit clips (Muon + SIGReg=0.06, fp32, drop=0.0), then
evaluates frozen representations on:
  1. In-distribution held-out multi-family `forma-print` DFM screening (6 binary checks + 5 continuous stats + 7-way family).
  2. Zero-shot transfer to unseen real-world `.stl`/`.glb`/`.obj` meshes at 2 scales x 4 orientations,
     including best-print-orientation selection purely from RGB renders.
"""

from __future__ import annotations

import argparse
import json
import math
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

from cleanjepa import JEPAWorldModel, SIGReg, latent_diagnostics, rollout_mse
from cleanjepa.accel import IMAGENET_MEAN, IMAGENET_STD
from cleanjepa.utils import eval_mode
from eval_4_directions import binary_auroc, binary_pr_auc
from presets import MODEL_PRESETS, detect_hardware
from scale_trainer import (
    build_scaled_world_model,
    compute_patch_pca_coherence_device,
    make_warmup_cosine_lambda,
    split_muon_adamw_params,
)
from train_utils import Muon, linear_cls_probe_metrics, ridge_probe_metrics

import os
os.environ.setdefault("MPLCONFIGDIR", str(EXP_DIR / ".mplconfig"))
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Async multi-family fresh Rust camera-orbit stream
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


class AsyncMultiFamStream:
    """Streams 100% fresh 7-family CAD camera-orbit clips from pure-Rust `forma-jepa generate-multifam`."""

    def __init__(
        self,
        bin_path: str | Path,
        img_size: int = 128,
        clip_steps: int = 4,
        chunk_episodes: int = 160,
        seed_base: int = 200_000,
        prefetch: int = 3,
    ):
        self.bin_path = str(bin_path)
        self.img_size = img_size
        self.clip_steps = clip_steps
        self.chunk_episodes = chunk_episodes
        self.seed_cur = seed_base
        self._q: queue.Queue[tuple[np.ndarray, np.ndarray] | BaseException] = queue.Queue(maxsize=prefetch)
        self._stop = threading.Event()
        self._tmpdir = Path(tempfile.mkdtemp(prefix="forma_multifam_"))
        self._thread: threading.Thread | None = None
        self._buf_px: np.ndarray | None = None
        self._buf_ac: np.ndarray | None = None
        self._cursor = 0
        self.total_frames = 0
        self.total_gen_sec = 0.0
        self.queue_wait_sec = 0.0

    def __enter__(self) -> AsyncMultiFamStream:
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
                        "generate-multifam",
                        "--episodes", str(self.chunk_episodes),
                        "--steps", str(self.clip_steps),
                        "--size", str(self.img_size),
                        "--seed", str(seed),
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
                    self.chunk_episodes, self.clip_steps, 2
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


def generate_multifam_split(bin_path: str | Path, episodes: int, steps: int, size: int, seed: int, out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [
            str(bin_path),
            "generate-multifam",
            "--episodes", str(episodes),
            "--steps", str(steps),
            "--size", str(size),
            "--seed", str(seed),
            "--out", str(out_dir),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    meta = json.loads(proc.stdout)
    px = np.fromfile(out_dir / "pixels.bin", dtype=np.uint8).reshape(episodes, steps, size, size, 3)
    ac = np.fromfile(out_dir / "actions.bin", dtype=np.float32).reshape(episodes, steps, 2)
    st = np.fromfile(out_dir / "states.bin", dtype=np.float32).reshape(episodes, steps, 18)
    return {"pixels": px, "actions": ac, "states": st, "meta": meta}


@torch.no_grad()
def encode_views(wm: JEPAWorldModel, pixels_u8: np.ndarray, device: torch.device, batch_size: int = 128) -> np.ndarray:
    """Encode (N, V, H, W, 3) -> (N, V, D) embeddings."""
    N, V, H, W, C = pixels_u8.shape
    flat = pixels_u8.reshape(N * V, H, W, C)
    zs = []
    with eval_mode(wm):
        for i in range(0, len(flat), batch_size):
            x = norm_u8_chw(flat[i : i + batch_size], device).unsqueeze(1)
            z = wm.encode_pixels(x).squeeze(1)
            zs.append(z.float().cpu().numpy())
    return np.concatenate(zs, axis=0).reshape(N, V, -1)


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
) -> dict[str, dict[str, float]]:
    """Train binary probe strictly on procedural X_tr; evaluate on BOTH held-out procedural X_id AND zero-shot real STL X_ood."""
    # Guard degenerate single-class ground truth
    if len(np.unique(y_tr)) < 2:
        zero = {"acc": 0.5, "macro_f1": 0.0, "auroc": 0.5, "pr_auc": 0.5}
        return {"id": zero, "ood_real_stl": zero, "p_ood": np.full(len(y_ood), 0.5, dtype=np.float32)}

    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True) + 1e-6
    Xt = torch.from_numpy(((X_tr - mu) / sd).astype(np.float32))
    Xid = torch.from_numpy(((X_id - mu) / sd).astype(np.float32))
    Xoo = torch.from_numpy(((X_ood - mu) / sd).astype(np.float32))
    yt = torch.from_numpy(y_tr.astype(np.float32))

    pos = float(y_tr.sum())
    neg = float(len(y_tr) - pos)
    pos_weight = torch.tensor([min(neg / max(pos, 1.0), 8.0)], dtype=torch.float32)

    torch.manual_seed(0)
    D = Xt.size(1)
    if use_mlp:
        head: nn.Module = nn.Sequential(nn.Linear(D, 128), nn.GELU(), nn.Dropout(0.15), nn.Linear(128, 1))
        opt = torch.optim.AdamW(head.parameters(), lr=3e-3, weight_decay=2e-2)
        n_steps = 260
    else:
        head = nn.Linear(D, 1)
        opt = torch.optim.AdamW(head.parameters(), lr=2.5e-2, weight_decay=2e-2)
        n_steps = 240

    head.train()
    for _ in range(n_steps):
        logits = head(Xt).squeeze(-1)
        loss = F.binary_cross_entropy_with_logits(logits, yt, pos_weight=pos_weight)
        opt.zero_grad()
        loss.backward()
        opt.step()

    head.eval()
    with torch.no_grad():
        p_id = torch.sigmoid(head(Xid).squeeze(-1)).numpy()
        p_oo = torch.sigmoid(head(Xoo).squeeze(-1)).numpy()

    m_id = compute_binary_metrics(y_id, p_id) if len(np.unique(y_id)) >= 2 else {"acc": float(((p_id >= 0.5) == y_id).mean()), "macro_f1": 0.0, "auroc": 0.5, "pr_auc": 0.5}
    m_oo = compute_binary_metrics(y_ood, p_oo) if len(np.unique(y_ood)) >= 2 else {"acc": float(((p_oo >= 0.5) == y_ood).mean()), "macro_f1": 0.0, "auroc": 0.5, "pr_auc": 0.5}
    return {"id": m_id, "ood_real_stl": m_oo, "p_ood": p_oo}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--forma-jepa-bin", type=str, required=True)
    p.add_argument("--real-mesh-dir", type=str, required=True)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--steps", type=int, default=1400)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--model", type=str, default="vit-tiny")
    p.add_argument("--probe-tr-eps", type=int, default=1600)
    p.add_argument("--probe-id-eps", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "checkpoints").mkdir(exist_ok=True)

    hw = detect_hardware()
    device = torch.device(hw["device"] if hw["device"] != "mps" else "cpu")
    mp = MODEL_PRESETS[args.model]
    print(f"[exp7] Hardware: {hw['gpu_name']} ({hw['vram_gb']} GB) | Model: {mp.name} ({mp.img_size}px, D={mp.embed_dim}, L={mp.enc_depth})", flush=True)

    # 1. Generate fixed procedural probe-train + held-out ID test + audit REAL unseen meshes!
    t_prep = time.perf_counter()
    print(f"[exp7] Generating multi-family probe-train ({args.probe_tr_eps} parts x 4 views) & held-out ID eval ({args.probe_id_eps} parts x 4 views)...", flush=True)
    probe_tr = generate_multifam_split(args.forma_jepa_bin, episodes=args.probe_tr_eps, steps=4, size=mp.img_size, seed=810_000, out_dir=out_dir / "tmp_probe_tr")
    probe_id = generate_multifam_split(args.forma_jepa_bin, episodes=args.probe_id_eps, steps=4, size=mp.img_size, seed=820_000, out_dir=out_dir / "tmp_probe_id")

    print(f"[exp7] Auditing REAL unseen meshes in {args.real_mesh_dir} with real forma-print::audit_mesh...", flush=True)
    real_audit_dir = out_dir / "real_stl_audit"
    subprocess.run(
        [
            args.forma_jepa_bin,
            "audit-meshes",
            "--mesh-dir", args.real_mesh_dir,
            "--size", str(mp.img_size),
            "--out", str(real_audit_dir),
            "--save-heatmaps",
        ],
        check=True,
    )
    real_manifest = json.loads((real_audit_dir / "manifest.json").read_text())
    n_real = int(real_manifest["num_configs"])
    v_real = int(real_manifest["views_per_config"])
    real_px = np.fromfile(real_audit_dir / "pixels.bin", dtype=np.uint8).reshape(n_real, v_real, mp.img_size, mp.img_size, 3)
    real_st = np.fromfile(real_audit_dir / "states.bin", dtype=np.float32).reshape(n_real, 18)
    print(
        f"[exp7] Data ready in {time.perf_counter()-t_prep:.1f}s | ID printable={probe_id['meta']['printable_rate']*100:.1f}% | "
        f"Real STL configs={n_real} (printable={(real_st[:,1]>0.5).mean()*100:.1f}%)",
        flush=True,
    )

    # Clean huge raw .bin copies of tmp splits after loading to RAM
    shutil.rmtree(out_dir / "tmp_probe_tr", ignore_errors=True)
    shutil.rmtree(out_dir / "tmp_probe_id", ignore_errors=True)

    # 2. Build Untrained baseline + Trained LeVJEPA 1.6 (Muon + SIGReg=0.06, fp32, drop=0.0)
    untrained_wm = build_scaled_world_model(action_dim=2, mp=mp, history_size=3, seed=args.seed).to(device)
    wm = build_scaled_world_model(action_dim=2, mp=mp, history_size=3, seed=args.seed).to(device)
    sigreg = SIGReg(num_proj=512).to(device)

    muon_p, adam_p = split_muon_adamw_params(wm)
    opt_muon = Muon(muon_p, lr=1.0e-2, momentum=0.95, weight_decay=1e-4)
    opt_adam = torch.optim.AdamW(adam_p, lr=1.0e-3, weight_decay=1e-4)
    optimizers = [opt_muon, opt_adam]
    warmup = max(1, int(0.05 * args.steps))
    schedulers = [
        torch.optim.lr_scheduler.LambdaLR(o, lr_lambda=make_warmup_cosine_lambda(warmup, args.steps))
        for o in optimizers
    ]

    # Fixed validation clip batch for tracking rollout_mse & latent health
    val_n = min(64, len(probe_id["pixels"]))
    val_px_t = norm_u8_chw(probe_id["pixels"][:val_n], device)
    val_ac_t = torch.from_numpy(probe_id["actions"][:val_n]).float().to(device)

    history = []
    t_train = time.perf_counter()
    step_ms_list = []

    print(f"\n[exp7] Pretraining LeVJEPA 1.6 (Muon + SIGReg=0.06, fp32, drop=0.0) on 100% fresh 7-family CAD orbits ({args.steps} steps, B={args.batch_size})...", flush=True)
    with AsyncMultiFamStream(args.forma_jepa_bin, img_size=mp.img_size, clip_steps=4, chunk_episodes=160, seed_base=300_000) as stream:
        wm.train()
        r_pred, r_reg, r_tot = [], [], []
        for step in range(1, args.steps + 1):
            ts0 = time.perf_counter()
            px_np, ac_np = stream.next_batch(args.batch_size)
            px = norm_u8_chw(px_np, device)
            ac = torch.from_numpy(ac_np).float().to(device, non_blocking=(device.type == "cuda"))

            for o in optimizers:
                o.zero_grad(set_to_none=True)

            emb = wm.encode_pixels(px)
            act_emb = wm.encode_actions(ac)
            pred = wm.predict(emb[:, :3], act_emb[:, :3])
            pred_loss = F.mse_loss(pred, emb[:, 1:4])
            reg_out = sigreg(emb)
            reg_loss = reg_out[0] if isinstance(reg_out, tuple) else reg_out
            loss = pred_loss + 0.06 * reg_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(wm.parameters(), 2.0)
            for o, sc in zip(optimizers, schedulers):
                o.step()
                sc.step()

            if device.type == "cuda":
                torch.cuda.synchronize()
            step_ms_list.append((time.perf_counter() - ts0) * 1000.0)
            r_pred.append(float(pred_loss.detach()))
            r_reg.append(float(reg_loss.detach()))
            r_tot.append(float(loss.detach()))

            if step % args.eval_every == 0 or step == args.steps:
                with torch.no_grad(), eval_mode(wm):
                    ve = wm.encode_pixels(val_px_t)
                    diag = {k: float(v) for k, v in latent_diagnostics(ve).items()}
                    rm = rollout_mse(wm, val_px_t, val_ac_t, init_steps=1)
                    _, coh = compute_patch_pca_coherence_device(wm, probe_id["pixels"][:48, 0], device=device)
                row = {
                    "step": step,
                    "fresh_frames": step * args.batch_size * 4,
                    "loss": round(float(np.mean(r_tot)), 4),
                    "pred_loss": round(float(np.mean(r_pred)), 4),
                    "reg_loss": round(float(np.mean(r_reg)), 4),
                    "eff_rank": round(diag["eff_rank"], 2),
                    "emb_std": round(diag["emb_std"], 4),
                    "rollout_mse_1": round(float(rm["rollout_mse_1"]), 4),
                    "patch_coherence": round(coh, 4),
                    "ms_per_step": round(float(np.median(step_ms_list[-args.eval_every:])), 1),
                    "rust_fps": round(stream.rust_fps, 1),
                }
                history.append(row)
                print(
                    f"[multifam st {step:4d}/{args.steps}] loss={row['loss']:.4f} (pred={row['pred_loss']:.4f}) | "
                    f"rank={row['eff_rank']:5.1f} std={row['emb_std']:.3f} rMSE1={row['rollout_mse_1']:.3f} "
                    f"coh={row['patch_coherence']:+.4f} | {row['ms_per_step']:.1f}ms/st stream={row['rust_fps']:.0f}fps",
                    flush=True,
                )
                r_pred.clear(); r_reg.clear(); r_tot.clear()

    train_sec = time.perf_counter() - t_train
    torch.save({"state_dict": wm.state_dict(), "model_preset": mp.__dict__, "history": history}, out_dir / "checkpoints" / "multifam_dfm_levjepa16.pt")

    # 3. Extract embeddings & benchmark inference latency
    print("\n[exp7] Evaluating Frozen Multi-Family DFM Screening (In-Distribution + ZERO-SHOT Real STL/GLB)...", flush=True)
    results: dict[str, Any] = {
        "hardware": hw,
        "steps": args.steps,
        "fresh_frames_seen": args.steps * args.batch_size * 4,
        "train_sec": round(train_sec, 1),
        "history": history,
        "num_real_stl_configs": n_real,
        "models": {},
    }

    # Measure 4-view real-STL screening latency on GPU
    t_lat = []
    with torch.no_grad(), eval_mode(wm):
        x4 = norm_u8_chw(real_px[:16].reshape(64, mp.img_size, mp.img_size, 3), device).unsqueeze(1)
        for _ in range(15):
            if device.type == "cuda":
                torch.cuda.synchronize()
            tl0 = time.perf_counter()
            _ = wm.encode_pixels(x4)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_lat.append((time.perf_counter() - tl0) * 1000.0 / 16.0)
    results["ms_per_part_4view_batched"] = round(float(np.median(t_lat)), 3)
    print(f"[exp7] 4-view visual DFM screening latency: {results['ms_per_part_4view_batched']:.3f} ms/part", flush=True)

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

    best_real_preds: dict[str, np.ndarray] = {}

    for mname, model in [("untrained", untrained_wm), ("levjepa16", wm)]:
        Z_tr_4 = encode_views(model, probe_tr["pixels"], device)  # (1600, 4, D)
        Z_id_4 = encode_views(model, probe_id["pixels"], device)  # (500, 4, D)
        Z_oo_4 = encode_views(model, real_px, device)             # (n_real, 4, D)

        model_res: dict[str, Any] = {}
        for view_mode, X_tr, X_id, X_oo in [
            ("1view", Z_tr_4[:, 0], Z_id_4[:, 0], Z_oo_4[:, 0]),
            ("4view_mean", Z_tr_4.mean(axis=1), Z_id_4.mean(axis=1), Z_oo_4.mean(axis=1)),
        ]:
            # Binary DFM checks (Linear + MLP)
            bin_res = {}
            bin_p_ood: dict[str, np.ndarray] = {}
            for cname, col in dfm_checks:
                y_tr = (probe_tr["states"][:, 0, col] > 0.5).astype(np.int64)
                y_id = (probe_id["states"][:, 0, col] > 0.5).astype(np.int64)
                y_oo = (real_st[:, col] > 0.5).astype(np.int64)
                lin = fit_and_eval_binary_head(X_tr, y_tr, X_id, y_id, X_oo, y_oo, use_mlp=False)
                mlp = fit_and_eval_binary_head(X_tr, y_tr, X_id, y_id, X_oo, y_oo, use_mlp=True)
                bin_p_ood[cname] = mlp["p_ood"]
                bin_res[cname] = {
                    "id_lin_auroc": round(lin["id"]["auroc"], 4),
                    "id_mlp_auroc": round(mlp["id"]["auroc"], 4),
                    "id_mlp_f1": round(mlp["id"]["macro_f1"], 4),
                    "ood_lin_auroc": round(lin["ood_real_stl"]["auroc"], 4),
                    "ood_mlp_auroc": round(mlp["ood_real_stl"]["auroc"], 4),
                    "ood_mlp_f1": round(mlp["ood_real_stl"]["macro_f1"], 4),
                }
                if mname == "levjepa16" and view_mode == "4view_mean":
                    best_real_preds[cname] = mlp["p_ood"]

            # Continuous forma-print measurements (Ridge)
            cont_res = {}
            for cname, col in cont_targets:
                r_id = ridge_probe_metrics(X_tr, probe_tr["states"][:, 0, col], X_id, probe_id["states"][:, 0, col])
                r_oo = ridge_probe_metrics(X_tr, probe_tr["states"][:, 0, col], X_oo, real_st[:, col])
                cont_res[cname] = {
                    "id_r2": round(r_id["r2"], 4),
                    "id_mae": round(r_id["mae"], 4),
                    "ood_r2": round(r_oo["r2"], 4),
                    "ood_mae": round(r_oo["mae"], 4),
                }

            # 7-way CAD family classification (ID)
            fam_clf = linear_cls_probe_metrics(
                X_tr,
                np.rint(probe_tr["states"][:, 0, 0]).astype(np.int64),
                X_id,
                np.rint(probe_id["states"][:, 0, 0]).astype(np.int64),
                num_classes=7,
            )

            # Best-Orientation Selection on Real STLs: group entries by (filename, scale_mm), check if highest P(printable) picks a truly printable orientation
            orient_acc = None
            if view_mode == "4view_mean":
                p_print = bin_p_ood["printable"]
                groups: dict[tuple[str, float], list[int]] = {}
                for e in real_manifest["entries"]:
                    groups.setdefault((e["filename"], float(e["scale_mm"])), []).append(int(e["index"]))
                n_elig, n_hit, rand_sum = 0, 0, 0.0
                for g_idxs in groups.values():
                    gt_p = [real_st[i, 1] > 0.5 for i in g_idxs]
                    if any(gt_p) and not all(gt_p):
                        n_elig += 1
                        rand_sum += sum(gt_p) / len(gt_p)
                        pick = max(g_idxs, key=lambda i: float(p_print[i]))
                        if real_st[pick, 1] > 0.5:
                            n_hit += 1
                orient_acc = {
                    "eligible_groups": n_elig,
                    "hits": n_hit,
                    "acc_pct": round(100.0 * n_hit / max(n_elig, 1), 1),
                    "random_baseline_pct": round(100.0 * rand_sum / max(n_elig, 1), 1),
                }

            # Summarize mean AUROC across active checks (excluding floating_islands on OOD if 0 real meshes have floating islands)
            id_mean_auroc = float(np.mean([bin_res[k]["id_mlp_auroc"] for k, _ in dfm_checks]))
            ood_active = [k for k, col in dfm_checks if len(np.unique((real_st[:, col] > 0.5).astype(int))) >= 2]
            ood_mean_auroc = float(np.mean([bin_res[k]["ood_mlp_auroc"] for k in ood_active])) if ood_active else 0.5

            model_res[view_mode] = {
                "binary_dfm": bin_res,
                "continuous_stats": cont_res,
                "family_7way_acc": round(fam_clf["acc"] * 100.0, 1),
                "id_mean_auroc": round(id_mean_auroc, 4),
                "ood_active_checks": ood_active,
                "ood_mean_auroc": round(ood_mean_auroc, 4),
                "real_stl_orient_picker": orient_acc,
            }
            print(
                f"  [{mname:9s} | {view_mode:10s}] ID Mean AUROC={id_mean_auroc:.3f} (7-fam={fam_clf['acc']*100:4.1f}%) | "
                f"ZERO-SHOT Real-STL Mean AUROC={ood_mean_auroc:.3f} "
                f"(Print={bin_res['printable']['ood_mlp_auroc']:.3f}, OH={bin_res['overhangs']['ood_mlp_auroc']:.3f}, "
                f"Br={bin_res['bridges']['ood_mlp_auroc']:.3f}, TW={bin_res['thin_wall']['ood_mlp_auroc']:.3f}, "
                f"Bed={bin_res['bed_adhesion']['ood_mlp_auroc']:.3f})",
                flush=True,
            )
            if orient_acc:
                print(f"    --> Zero-Shot Real-STL Best-Orientation Picker: {orient_acc['hits']}/{orient_acc['eligible_groups']} ({orient_acc['acc_pct']:.1f}%)", flush=True)

        results["models"][mname] = model_res

    (out_dir / "exp7_multifam_dfm.json").write_text(json.dumps(results, indent=2))

    # ------------------------------------------------------------------
    # Figure 1: 4-Panel Multi-Family & Zero-Shot Real-STL Benchmark Sheet
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(15.2, 9.4), dpi=165, facecolor="white")

    # (a) Pretraining Loss & Effective Rank
    ax = axes[0, 0]
    steps_x = [h["step"] for h in history]
    ax.plot(steps_x, [h["loss"] for h in history], "-o", color="#2563eb", lw=2.2, label="Total Loss (↓)")
    ax.plot(steps_x, [h["pred_loss"] for h in history], "--s", color="#0ea5e9", lw=1.8, label="Pred Loss (↓)")
    ax2 = ax.twinx()
    ax2.plot(steps_x, [h["eff_rank"] for h in history], "-^", color="#10b981", lw=2.0, label="Eff. Rank (↑)")
    ax.set_xlabel("Fresh Online Gradient Steps (0% repeat)")
    ax.set_ylabel("Loss", color="#1d4ed8")
    ax2.set_ylabel("Spectral Effective Rank", color="#059669")
    ax.set_title(f"(a) 7-Family CAD Pretraining ({args.steps*args.batch_size*4:,} Fresh 128px Frames)", fontsize=10.5, fontweight="bold")
    ax.grid(alpha=0.25)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8.2, loc="center right")

    # (b) In-Distribution Multi-Family Real forma-print DFM AUROC
    ax = axes[0, 1]
    chk_keys = [k for k, _ in dfm_checks]
    chk_lbls = ["Printable", "Overhangs\n(>45°)", "Bridges /\nCeilings", "Thin\nWalls", "Bed\nAdhesion", "Floating\nIslands"]
    x = np.arange(len(chk_keys))
    w = 0.26
    u4 = [results["models"]["untrained"]["4view_mean"]["binary_dfm"][k]["id_mlp_auroc"] for k in chk_keys]
    t1 = [results["models"]["levjepa16"]["1view"]["binary_dfm"][k]["id_mlp_auroc"] for k in chk_keys]
    t4 = [results["models"]["levjepa16"]["4view_mean"]["binary_dfm"][k]["id_mlp_auroc"] for k in chk_keys]
    ax.bar(x - w, u4, w, label="Untrained (4-view)", color="#94a3b8")
    ax.bar(x,     t1, w, label="LeVJEPA 1.6 (1-view)", color="#0ea5e9")
    ax.bar(x + w, t4, w, label="LeVJEPA 1.6 (4-view)", color="#2563eb")
    for xi, v in zip(x, t4):
        ax.text(xi + w, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.axhline(0.5, color="#64748b", ls=":", lw=1.0)
    ax.set_ylim(0, 1.12)
    ax.set_xticks(x); ax.set_xticklabels(chk_lbls, fontsize=8.2)
    ax.set_ylabel("AUROC (Held-Out 500 Procedural Parts)")
    ax.set_title(f"(b) In-Distribution 7-Family DFM Screening (Mean {results['models']['levjepa16']['4view_mean']['id_mean_auroc']:.3f})", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.0, loc="lower right")
    ax.grid(axis="y", alpha=0.25)

    # (c) ZERO-SHOT REAL-STL / GLB DFM TRANSFER AUROC
    ax = axes[1, 0]
    ood_keys = results["models"]["levjepa16"]["4view_mean"]["ood_active_checks"]
    lbl_map = {"printable": "Printable", "overhangs": "Overhangs\n(>45°)", "bridges": "Bridges /\nCeilings", "thin_wall": "Thin\nWalls", "bed_adhesion": "Bed\nAdhesion", "floating_islands": "Floating\nIslands"}
    xo = np.arange(len(ood_keys))
    ou4 = [results["models"]["untrained"]["4view_mean"]["binary_dfm"][k]["ood_mlp_auroc"] for k in ood_keys]
    ot1 = [results["models"]["levjepa16"]["1view"]["binary_dfm"][k]["ood_mlp_auroc"] for k in ood_keys]
    ot4 = [results["models"]["levjepa16"]["4view_mean"]["binary_dfm"][k]["ood_mlp_auroc"] for k in ood_keys]
    ax.bar(xo - w, ou4, w, label="Untrained (4-view)", color="#94a3b8")
    ax.bar(xo,     ot1, w, label="LeVJEPA 1.6 (1-view)", color="#14b8a6")
    ax.bar(xo + w, ot4, w, label="LeVJEPA 1.6 (4-view)", color="#059669")
    for xi, v in zip(xo, ot4):
        ax.text(xi + w, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.axhline(0.5, color="#64748b", ls=":", lw=1.0)
    ax.set_ylim(0, 1.12)
    ax.set_xticks(xo); ax.set_xticklabels([lbl_map[k] for k in ood_keys], fontsize=8.4)
    ax.set_ylabel(f"Zero-Shot AUROC ({n_real} Real STL/GLB Configs)")
    ax.set_title(f"(c) ZERO-SHOT Transfer to Real Unseen STLs (Mean {results['models']['levjepa16']['4view_mean']['ood_mean_auroc']:.3f} @ {results['ms_per_part_4view_batched']:.2f}ms/part)", fontsize=10.2, fontweight="bold")
    ax.legend(fontsize=8.0, loc="lower right")
    ax.grid(axis="y", alpha=0.25)

    # (d) Continuous Physical Measurements (ID + Real STL) & 7-Way Family Acc
    ax = axes[1, 1]
    c_lbls = ["Min Wall\n(mm)", "Overhang\nArea", "Bed\nContact", "Volume\n(cm³)", "Print\nTime", "7-Way CAD\nFamily"]
    xc = np.arange(len(c_lbls))
    cu = [max(results["models"]["untrained"]["4view_mean"]["continuous_stats"][k]["id_r2"], 0.0) for k, _ in cont_targets] + [results["models"]["untrained"]["4view_mean"]["family_7way_acc"] / 100.0]
    ct = [max(results["models"]["levjepa16"]["4view_mean"]["continuous_stats"][k]["id_r2"], 0.0) for k, _ in cont_targets] + [results["models"]["levjepa16"]["4view_mean"]["family_7way_acc"] / 100.0]
    ax.bar(xc - 0.18, cu, 0.34, label="Untrained (4-view)", color="#94a3b8")
    ax.bar(xc + 0.18, ct, 0.34, label="LeVJEPA 1.6 (4-view)", color="#6366f1")
    for xi, v in zip(xc, ct):
        ax.text(xi + 0.18, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_ylim(0, 1.12)
    ax.set_xticks(xc); ax.set_xticklabels(c_lbls, fontsize=8.2)
    ax.set_ylabel("Held-Out R² / Accuracy")
    ax.set_title("(d) Emergent Metric 3D Geometry & Unsupervised Shape Recognition", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.2, loc="lower right")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Experiment 7 — Multi-Family CAD LeVJEPA 1.6 Pretraining & Zero-Shot Real-STL `forma-print` DFM Screening",
        fontsize=13.0,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(out_dir / "exp7_multifam_dfm_benchmarks.png", dpi=165, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: Zero-Shot Real-STL Visual Showcase (RGB Render vs True Forma Heatmap vs JEPA Prediction)
    # ------------------------------------------------------------------
    hm_entries = [e for e in real_manifest["entries"] if e.get("heatmap_png")]
    # Pick 6 diverse real meshes (unique filenames, 3 printable + 3 failing)
    seen_fn: set[str] = set()
    pass_e, fail_e = [], []
    for e in hm_entries:
        if e["filename"] in seen_fn:
            continue
        if e["printable"] and len(pass_e) < 3:
            pass_e.append(e)
            seen_fn.add(e["filename"])
        elif (not e["printable"]) and len(fail_e) < 3:
            fail_e.append(e)
            seen_fn.add(e["filename"])
    picked = (pass_e[:3] + fail_e[:3])[:6]
    if len(picked) < 6:
        for e in hm_entries:
            if e not in picked and len(picked) < 6:
                picked.append(e)

    if picked:
        fig, axes = plt.subplots(2, len(picked), figsize=(15.6, 6.4), dpi=160, facecolor="white")
        p_print = best_real_preds["printable"]
        p_oh = best_real_preds["overhangs"]
        p_tw = best_real_preds["thin_wall"]
        for c, ent in enumerate(picked):
            idx = int(ent["index"])
            # Top row: raw RGB input render seen by JEPA
            ax_top = axes[0, c]
            ax_top.imshow(real_px[idx, 0])
            short_fn = ent["filename"].replace(".glb", "").replace(".stl", "")[:16]
            ax_top.set_title(f"{short_fn}\n({ent['orientation']})", fontsize=8.8, fontweight="bold")
            pred_ok = p_print[idx] >= 0.5
            gt_ok = bool(ent["printable"])
            match_sym = "✓" if (pred_ok == gt_ok) else "✗"
            ax_top.set_xlabel(
                f"JEPA: {'PASS' if pred_ok else 'FAIL'} ({p_print[idx]*100:.0f}%) {match_sym}\nOH={p_oh[idx]*100:.0f}% TW={p_tw[idx]*100:.0f}%",
                fontsize=7.6,
                color="#16a34a" if (pred_ok == gt_ok) else "#dc2626",
                fontweight="bold",
            )
            ax_top.set_xticks([]); ax_top.set_yticks([])
            if c == 0:
                ax_top.set_ylabel("Input RGB Render\n(Zero-Shot to JEPA)", fontsize=9.0, fontweight="bold")

            # Bottom row: ground-truth `forma-print` DFM Heatmap
            ax_bot = axes[1, c]
            hm_img = np.array(Image.open(real_audit_dir / "heatmaps" / ent["heatmap_png"]))
            ax_bot.imshow(hm_img)
            ax_bot.set_xlabel(
                f"GT: {'PASS' if gt_ok else 'FAIL'} | w={ent['min_wall_mm']:.1f}mm\nOH={ent['overhang_area_mm2']:.0f}mm²",
                fontsize=7.6,
                color="#059669" if gt_ok else "#b91c1c",
                fontweight="bold",
            )
            ax_bot.set_xticks([]); ax_bot.set_yticks([])
            if c == 0:
                ax_bot.set_ylabel("True `forma-print`\nDFM Heatmap (GT)", fontsize=9.0, fontweight="bold")

        fig.suptitle(
            "Experiment 7 — Zero-Shot Real-STL/GLB DFM Screening: RGB-Only LeVJEPA 1.6 Prediction vs. Exact `forma-print` Audit",
            fontsize=12.4,
            fontweight="bold",
            y=0.99,
        )
        plt.tight_layout(rect=[0, 0, 1, 0.94], h_pad=2.2)
        plt.savefig(out_dir / "exp7_real_stl_gallery.png", dpi=160, bbox_inches="tight")
        plt.close(fig)

    print(f"\n[exp7] Done! Saved JSON + figures to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
