"""Causal Eye-in-Hand Wrist Camera A/B Proof (`dock3d-6dof` 1-View vs. 2-View Global+Wrist):
  - Stage 1: 100% Self-Supervised Frozen-DINOv2-Small CLS+Patch Distillation into `5.5M` `12L ViT-Tiny`
             + `LeVJEPA 1.6` Dual-View 6-DoF Dynamics (`SIGReg=0.06`, zero ground-truth state labels!).
  - Stage 2: Controlled 1-View vs. 2-View Causal A/B Showdown on `60` Clean + `60` Unseen DR-OOD episodes
             (500-resample episode-clustered paired bootstrap):
             Untrained 2v | Frozen DINOv2-S (1v Global) | Frozen DINOv2-S (2v Global+Wrist) | Forma-JEPA-Distill (2v, 5.5M).
  - Stage 3: CleanJepa v0.3.1 Dual-View `INTACT` 6-DoF Actor (`embed_dim=384, num_views=2`) evaluated on
             30 Clean + 30 Unseen DR-OOD cross-barrier keyed assembly tasks against live Rust BVH.
  - Stage 4: Export `#98` `safetensors` bundle + 8 dual-view FP32 reference pairs for Zero-Python Pure-Rust `forma-jepa-rt`.

Run via:
  /Library/Frameworks/Python.framework/Versions/3.13/bin/modal run \
    experiments/cleanjepa/dock6d_robotics/train_dock6d_wrist_modal.py
"""

from __future__ import annotations

import base64
import copy
import json
import math
import os
import queue
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import modal

EXP_DIR = Path(__file__).resolve().parent
WORKTREE_ROOT = Path(__file__).resolve().parents[3] if len(Path(__file__).resolve().parents) > 3 else Path("/workspace")
CLEANJEPA_DIR = WORKTREE_ROOT / "experiments" / "cleanjepa" / "CleanJepa"
TRAIN_UTILS_PY = WORKTREE_ROOT / "experiments" / "cleanjepa" / "train_utils.py"
SCALE_DIR = WORKTREE_ROOT / "experiments" / "cleanjepa" / "colab_scale_exp4"

APP_NAME = "forma-dock6d-wrist-ab"
app = modal.App(APP_NAME)
vol = modal.Volume.from_name("forma-dock6d-outputs", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("curl", "build-essential", "pkg-config", "ca-certificates", "git")
    .run_commands(
        "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal",
    )
    .env({"PATH": "/root/.cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"})
    .pip_install(
        "torch==2.5.1",
        "torchvision==0.20.1",
        "numpy>=1.26,<2.2",
        "scipy>=1.11",
        "scikit-learn>=1.4",
        "safetensors>=0.4.5",
        "timm>=1.0.9",
    )
    .add_local_file(str(WORKTREE_ROOT / "Cargo.toml"), "/workspace/Cargo.toml", copy=True)
    .add_local_file(str(WORKTREE_ROOT / "Cargo.lock"), "/workspace/Cargo.lock", copy=True)
    .add_local_dir(str(WORKTREE_ROOT / "grammar"), "/workspace/grammar", copy=True)
    .add_local_dir(str(WORKTREE_ROOT / "crates"), "/workspace/crates", copy=True)
    .run_commands(
        "cd /workspace && cargo build --release -p forma-jepa && /workspace/target/release/forma-jepa check-dock6d"
    )
    .add_local_dir(str(CLEANJEPA_DIR), "/workspace/CleanJepa", copy=True)
    .add_local_file(str(TRAIN_UTILS_PY), "/workspace/train_utils.py", copy=True)
    .add_local_file(str(SCALE_DIR / "presets.py"), "/workspace/experiments/cleanjepa/colab_scale_exp4/presets.py", copy=True)
    .add_local_file(str(SCALE_DIR / "scale_trainer.py"), "/workspace/experiments/cleanjepa/colab_scale_exp4/scale_trainer.py", copy=True)
    .add_local_file(str(SCALE_DIR / "streams.py"), "/workspace/experiments/cleanjepa/colab_scale_exp4/streams.py", copy=True)
)


@app.function(
    image=image,
    gpu="T4",
    cpu=8,
    memory=32768,
    timeout=3600,
    volumes={"/vol": vol},
)
def run_dock6d_wrist_pipeline() -> dict[str, Any]:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from safetensors.torch import save_file
    from scipy.spatial.transform import Rotation
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.metrics import accuracy_score, f1_score, r2_score
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler

    for p in ("/workspace/CleanJepa", "/workspace", "/workspace/experiments/cleanjepa/colab_scale_exp4"):
        if p not in sys.path:
            sys.path.insert(0, p)

    from cleanjepa import JEPAWorldModel, SIGReg, ViTEncoder, latent_diagnostics
    from cleanjepa.accel import IMAGENET_MEAN, IMAGENET_STD
    from cleanjepa.checkpoint import CHECKPOINT_FORMAT, export_world_model_safetensors
    from cleanjepa.models.intact import IntentActionActor, goal_intent, intent_action_loss
    from cleanjepa.utils import eval_mode
    from presets import MODEL_PRESETS
    from scale_trainer import (
        build_scaled_world_model,
        compute_patch_pca_coherence_device,
        make_warmup_cosine_lambda,
    )
    from streams import normalize_clip_tensor
    from train_utils import Muon

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"=== dock3d-6dof Dual-View Wrist A/B Pipeline on {gpu_name} (cpus={os.cpu_count()}) ===", flush=True)

    FORMA_BIN = "/workspace/target/release/forma-jepa"
    SOCKET_GOAL = np.array([0.84, 0.36, 0.30, 0.0, 0.0, 0.0], dtype=np.float64)
    ACTION_SCALE = np.array([0.24, 0.24, 0.22, 0.26, 0.26, 0.36], dtype=np.float64)
    ACT_MEAN = np.zeros(6, dtype=np.float32)
    ACT_STD = np.full(6, 0.45, dtype=np.float32)

    def wrap_angle(a: float) -> float:
        return float((a + math.pi) % (2.0 * math.pi) - math.pi)

    def so3_error_deg_batch(gt_sc: np.ndarray, pred_sc: np.ndarray) -> np.ndarray:
        r_gt = np.arctan2(gt_sc[:, 0], gt_sc[:, 1])
        p_gt = np.arctan2(gt_sc[:, 2], gt_sc[:, 3])
        y_gt = np.arctan2(gt_sc[:, 4], gt_sc[:, 5])
        r_pr = np.arctan2(pred_sc[:, 0], pred_sc[:, 1])
        p_pr = np.arctan2(pred_sc[:, 2], pred_sc[:, 3])
        y_pr = np.arctan2(pred_sc[:, 4], pred_sc[:, 5])
        rot_gt = Rotation.from_euler("xyz", np.stack([r_gt, p_gt, y_gt], axis=1), degrees=False).as_matrix()
        rot_pr = Rotation.from_euler("xyz", np.stack([r_pr, p_pr, y_pr], axis=1), degrees=False).as_matrix()
        rel = np.einsum("nji,njk->nik", rot_pr, rot_gt)
        tr = rel[:, 0, 0] + rel[:, 1, 1] + rel[:, 2, 2]
        cos_t = np.clip((tr - 1.0) * 0.5, -1.0, 1.0)
        return np.degrees(np.arccos(cos_t))

    def gen_dock6d_dual(episodes: int, steps: int, size: int, seed: int, dr: str) -> dict[str, Any]:
        tmp_dir = Path(tempfile.mkdtemp(prefix=f"dock6d_2v_{dr}_{seed}_"))
        try:
            subprocess.run(
                [
                    FORMA_BIN,
                    "generate-dock6d",
                    "--episodes", str(episodes),
                    "--steps", str(steps),
                    "--size", str(size),
                    "--seed", str(seed),
                    "--domain-rand", dr,
                    "--wrist",
                    "--out", str(tmp_dir),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            meta = json.loads((tmp_dir / "meta.json").read_text())
            px_g = np.fromfile(tmp_dir / "pixels.bin", dtype=np.uint8).reshape(episodes, steps, size, size, 3)
            px_w = np.fromfile(tmp_dir / "wrist_pixels.bin", dtype=np.uint8).reshape(episodes, steps, size, size, 3)
            ac = np.fromfile(tmp_dir / "actions.bin", dtype=np.float32).reshape(episodes, steps, 6)
            st = np.fromfile(tmp_dir / "states.bin", dtype=np.float32).reshape(episodes, steps, 18)
            return {"pixels": px_g, "wrist_pixels": px_w, "actions": ac, "states": st, "meta": meta}
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    class AsyncFreshDualDock6dStream:
        def __init__(
            self,
            img_size: int = 128,
            clip_steps: int = 4,
            steps_per_ep: int = 12,
            chunk_episodes: int = 96,
            seed_base: int = 300_000,
            domain_rand: str = "dr",
            prefetch_chunks: int = 3,
        ):
            self.img_size = img_size
            self.clip_steps = clip_steps
            self.steps_per_ep = steps_per_ep
            self.chunk_episodes = chunk_episodes
            self.seed_base = seed_base
            self.domain_rand = domain_rand
            self.q: queue.Queue[tuple[np.ndarray, np.ndarray, np.ndarray, float]] = queue.Queue(maxsize=prefetch_chunks)
            self.stop_event = threading.Event()
            self.error: BaseException | None = None
            self.fps_history: list[float] = []
            self.buf_g: np.ndarray | None = None
            self.buf_w: np.ndarray | None = None
            self.buf_ac: np.ndarray | None = None
            self.cursor = 0
            self.thread = threading.Thread(target=self._worker, daemon=True)

        def __enter__(self) -> "AsyncFreshDualDock6dStream":
            self.thread.start()
            return self

        def __exit__(self, *exc) -> None:
            self.stop_event.set()
            while not self.q.empty():
                try:
                    self.q.get_nowait()
                except queue.Empty:
                    break
            self.thread.join(timeout=5.0)

        def _worker(self) -> None:
            chunk_idx = 0
            rng = np.random.default_rng(self.seed_base + 999)
            try:
                while not self.stop_event.is_set():
                    d = gen_dock6d_dual(
                        episodes=self.chunk_episodes,
                        steps=self.steps_per_ep,
                        size=self.img_size,
                        seed=self.seed_base + chunk_idx,
                        dr=self.domain_rand,
                    )
                    chunk_idx += 1
                    n_sub = self.steps_per_ep // self.clip_steps
                    cg = d["pixels"][:, : n_sub * self.clip_steps].reshape(-1, self.clip_steps, self.img_size, self.img_size, 3)
                    cw = d["wrist_pixels"][:, : n_sub * self.clip_steps].reshape(-1, self.clip_steps, self.img_size, self.img_size, 3)
                    ca = ((d["actions"] - ACT_MEAN) / ACT_STD)[:, : n_sub * self.clip_steps].reshape(-1, self.clip_steps, 6)
                    perm = rng.permutation(len(cg))
                    fps = float(d["meta"].get("fps", 0.0))
                    self.q.put((np.ascontiguousarray(cg[perm]), np.ascontiguousarray(cw[perm]), np.ascontiguousarray(ca[perm]), fps))
            except BaseException as exc:
                self.error = exc

        def _refill(self) -> None:
            if self.error is not None:
                raise self.error
            cg, cw, ca, fps = self.q.get(timeout=180.0)
            if fps > 0:
                self.fps_history.append(fps)
            self.buf_g = cg
            self.buf_w = cw
            self.buf_ac = ca
            self.cursor = 0

        def next_batch(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            gs, ws, acs = [], [], []
            rem = batch_size
            while rem > 0:
                if self.buf_g is None or self.cursor >= len(self.buf_g):
                    self._refill()
                assert self.buf_g is not None and self.buf_w is not None and self.buf_ac is not None
                take = min(rem, len(self.buf_g) - self.cursor)
                gs.append(self.buf_g[self.cursor : self.cursor + take])
                ws.append(self.buf_w[self.cursor : self.cursor + take])
                acs.append(self.buf_ac[self.cursor : self.cursor + take])
                self.cursor += take
                rem -= take
            xg = torch.from_numpy(np.concatenate(gs, axis=0)).permute(0, 1, 4, 2, 3).float().div_(255.0)
            xw = torch.from_numpy(np.concatenate(ws, axis=0)).permute(0, 1, 4, 2, 3).float().div_(255.0)
            xa = torch.from_numpy(np.concatenate(acs, axis=0)).float()
            return xg, xw, xa

    class Dock6dDualServer:
        def __init__(self):
            self.proc = subprocess.Popen(
                [FORMA_BIN, "server-dock6d"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
                bufsize=1,
            )

        def reset(self, pose: list[float] | np.ndarray, domain_rand: str = "clean", dr_seed: int = 0, size: int = 128):
            req = {
                "cmd": "reset",
                "pose": [float(v) for v in pose],
                "domain_rand": domain_rand,
                "dr_seed": int(dr_seed),
                "size": int(size),
                "wrist": True,
            }
            assert self.proc.stdin is not None and self.proc.stdout is not None
            self.proc.stdin.write(json.dumps(req) + "\n")
            self.proc.stdin.flush()
            resp = json.loads(self.proc.stdout.readline())
            g = np.frombuffer(base64.b64decode(resp["rgb_b64"]), dtype=np.uint8).reshape(size, size, 3).copy()
            w = np.frombuffer(base64.b64decode(resp["wrist_rgb_b64"]), dtype=np.uint8).reshape(size, size, 3).copy()
            gg = np.frombuffer(base64.b64decode(resp["goal_rgb_b64"]), dtype=np.uint8).reshape(size, size, 3).copy()
            gw = np.frombuffer(base64.b64decode(resp["goal_wrist_rgb_b64"]), dtype=np.uint8).reshape(size, size, 3).copy()
            return np.array(resp["state"], dtype=np.float64), g, w, gg, gw

        def step(self, action: list[float] | np.ndarray, size: int = 128):
            req = {"cmd": "step", "action": [float(v) for v in action]}
            assert self.proc.stdin is not None and self.proc.stdout is not None
            self.proc.stdin.write(json.dumps(req) + "\n")
            self.proc.stdin.flush()
            resp = json.loads(self.proc.stdout.readline())
            g = np.frombuffer(base64.b64decode(resp["rgb_b64"]), dtype=np.uint8).reshape(size, size, 3).copy()
            w = np.frombuffer(base64.b64decode(resp["wrist_rgb_b64"]), dtype=np.uint8).reshape(size, size, 3).copy()
            return np.array(resp["state"], dtype=np.float64), bool(resp["barrier_collision"]), g, w

        def close(self):
            try:
                if self.proc.stdin is not None:
                    self.proc.stdin.write('{"cmd":"quit"}\n')
                    self.proc.stdin.flush()
                self.proc.wait(timeout=3.0)
            except Exception:
                self.proc.kill()

    t_all = time.perf_counter()

    # Load Frozen DINOv2-Small (22.06M @ 224px) ONCE for both Stage 1 SSL distillation & Stage 2 showdown!
    dinov2 = torch.hub.load(
        "facebookresearch/dinov2:7764ea0f912e53c92e82eb78a2a1631e92725fc8",
        "dinov2_vits14",
        verbose=False,
    ).to(device).eval()
    for p in dinov2.parameters():
        p.requires_grad_(False)
    dinov2_params = sum(p.numel() for p in dinov2.parameters())
    print(f"Loaded Frozen DINOv2-Small: {dinov2_params/1e6:.2f}M params", flush=True)

    @torch.no_grad()
    def dinov2_cls_and_patch8(px_01_bchw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return frozen DINOv2-Small (cls (B, 384), patch_8x8 (B, 64, 384)) in FP32."""
        x = F.interpolate(px_01_bchw, size=(224, 224), mode="bilinear", align_corners=False)
        x = normalize_clip_tensor(x)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = dinov2.forward_features(x)
            cls_t = out["x_norm_clstoken"].float()
            pat = out["x_norm_patchtokens"].float()  # (B, 256, 384) = 16x16
        B, _, D_t = pat.shape
        pat_8 = F.adaptive_avg_pool2d(pat.transpose(1, 2).reshape(B, D_t, 16, 16), (8, 8)).flatten(2).transpose(1, 2)
        return cls_t, pat_8

    # =======================================================================
    # STAGE 1: 100% Self-Supervised Frozen-DINOv2 Distillation + LeVJEPA 1.6 Dynamics
    #          into 5.5M 12L ViT-Tiny (ZERO ground-truth state labels!)
    # =======================================================================
    print("\n=== STAGE 1: 100% SSL Frozen-DINOv2 Distillation + LeVJEPA 1.6 Dual-View Dynamics ===", flush=True)
    mp = MODEL_PRESETS["vit-tiny"]  # 12L ViT-Tiny, 128x128, p=16 -> 64 patches, D=192
    seed = 42
    total_steps = 900
    batch_size = 32  # 32 clips * 4 steps * 2 views = 256 frames/step -> 230,400 fresh DR frames!
    clip_steps = 4
    history_size = 3
    sigreg_weight = 0.08
    eval_every = 225

    def batch_hue_aug_gpu(px_01: torch.Tensor, prob: float = 0.65) -> torch.Tensor:
        """Continuous RGB hue rotation (±45°) + gain/bias aug so student generalizes to unseen DR-OOD palettes."""
        N, C, H, W = px_01.shape
        out = px_01.clone()
        mask = torch.rand(N, device=px_01.device) < prob
        n_m = int(mask.sum().item())
        if n_m > 0:
            theta = (torch.rand(n_m, device=px_01.device) * 2.0 - 1.0) * math.radians(45.0)
            c_t, s_t = torch.cos(theta), torch.sin(theta)
            k, sq = 1.0 / 3.0, 1.0 / math.sqrt(3.0)
            r00 = c_t + k * (1.0 - c_t)
            r01 = k * (1.0 - c_t) - sq * s_t
            r02 = k * (1.0 - c_t) + sq * s_t
            rot = torch.stack([
                torch.stack([r00, r01, r02], dim=-1),
                torch.stack([r02, r00, r01], dim=-1),
                torch.stack([r01, r02, r00], dim=-1),
            ], dim=-2)
            gain = 0.80 + 0.40 * torch.rand(n_m, 3, 1, device=px_01.device)
            bias = -0.10 + 0.20 * torch.rand(n_m, 3, 1, device=px_01.device)
            sub = out[mask].reshape(n_m, 3, H * W)
            out[mask] = (torch.bmm(rot, sub) * gain + bias).clamp_(0.0, 1.0).reshape(n_m, 3, H, W)
        return out

    torch.manual_seed(seed)
    np.random.seed(seed)

    wm = build_scaled_world_model(action_dim=6, mp=mp, history_size=history_size, seed=seed).to(device)
    untrained_enc = copy.deepcopy(wm.encoder).eval()
    for p in untrained_enc.parameters():
        p.requires_grad_(False)
    enc_params = sum(p.numel() for p in wm.encoder.parameters())
    wm_params = sum(p.numel() for p in wm.parameters())
    print(f"Student: 12L ViT-Tiny (p=16, 128px) | Enc={enc_params/1e6:.2f}M | WM={wm_params/1e6:.2f}M", flush=True)

    # Training-only linear adapters (192 -> 384) for CLS, spatial patches, AND projected z -> DINOv2 CLS
    # (Preserves 100% of DINOv2's 3D pose + SO(3) wrist orientation inside wm.projector's 192-d z!)
    D_s, D_t = mp.embed_dim, 384
    cls_proj = torch.nn.Linear(D_s, D_t).to(device)
    pat_proj = torch.nn.Linear(D_s, D_t).to(device)
    z_to_dino = torch.nn.Linear(D_s, D_t).to(device)
    sigreg = SIGReg(num_proj=512).to(device)

    muon_params, adam_params = [], []
    for name, p in wm.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("predictor.") and p.ndim == 2 and "norm" not in name and "pos" not in name:
            muon_params.append(p)
        else:
            adam_params.append(p)
    adam_params += list(cls_proj.parameters()) + list(pat_proj.parameters()) + list(z_to_dino.parameters())
    opt_muon = Muon(muon_params, lr=6.0e-3, momentum=0.95, weight_decay=1e-4)
    opt_adam = torch.optim.AdamW(adam_params, lr=1.0e-3, weight_decay=1e-4)
    optimizers = [opt_muon, opt_adam]
    lr_fn = make_warmup_cosine_lambda(50, total_steps)
    schedulers = [torch.optim.lr_scheduler.LambdaLR(o, lr_lambda=lr_fn) for o in optimizers]

    # Small held-out validation chunk for tracking distillation cosine + eff_rank
    val_d = gen_dock6d_dual(episodes=24, steps=4, size=128, seed=710_042, dr="dr")
    val_g_01 = torch.from_numpy(val_d["pixels"].reshape(-1, 128, 128, 3)).permute(0, 3, 1, 2).float().div_(255.0).to(device)
    val_w_01 = torch.from_numpy(val_d["wrist_pixels"].reshape(-1, 128, 128, 3)).permute(0, 3, 1, 2).float().div_(255.0).to(device)
    with torch.no_grad():
        val_t_cls_g, val_t_pat_g = dinov2_cls_and_patch8(val_g_01)
        val_t_cls_w, val_t_pat_w = dinov2_cls_and_patch8(val_w_01)

    @torch.no_grad()
    def eval_distill_snap() -> dict[str, float]:
        with eval_mode(wm):
            cls_proj.eval(); pat_proj.eval(); z_to_dino.eval()
            xg = normalize_clip_tensor(val_g_01)
            xw = normalize_clip_tensor(val_w_01)
            tg = wm.encoder(xg, return_tokens="all", pool=1)
            tw = wm.encoder(xw, return_tokens="all", pool=1)
            cg, pg = cls_proj(tg[:, 0]), pat_proj(tg[:, 1:])
            cw, pw = cls_proj(tw[:, 0]), pat_proj(tw[:, 1:])
            zg = wm.projector(tg[:, 0])
            zw = wm.projector(tw[:, 0])
            cls_cos = 0.5 * (
                F.cosine_similarity(cg, val_t_cls_g, dim=-1).mean().item()
                + F.cosine_similarity(cw, val_t_cls_w, dim=-1).mean().item()
            )
            pat_cos = 0.5 * (
                F.cosine_similarity(pg, val_t_pat_g, dim=-1).mean().item()
                + F.cosine_similarity(pw, val_t_pat_w, dim=-1).mean().item()
            )
            z_cos = 0.5 * (
                F.cosine_similarity(z_to_dino(zg), val_t_cls_g, dim=-1).mean().item()
                + F.cosine_similarity(z_to_dino(zw), val_t_cls_w, dim=-1).mean().item()
            )
            diag_g = latent_diagnostics(zg.cpu())
            diag_w = latent_diagnostics(zw.cpu())
            _, coh = compute_patch_pca_coherence_device(
                wm, val_d["wrist_pixels"].reshape(-1, 128, 128, 3)[:48], device=device, batch_size=32, amp_dtype=None
            )
        return {
            "val_cls_cos": round(cls_cos, 4),
            "val_pat_cos": round(pat_cos, 4),
            "val_z_cos": round(z_cos, 4),
            "eff_rank_g": round(float(diag_g["eff_rank"]), 2),
            "eff_rank_w": round(float(diag_w["eff_rank"]), 2),
            "emb_std_w": round(float(diag_w["emb_std"]), 3),
            "wrist_patch_coh": round(float(coh), 4),
        }

    t_s1 = time.perf_counter()
    stage1_curve = [{"step": 0, "fresh_frames": 0, **eval_distill_snap()}]
    print(f"[Step    0] {stage1_curve[0]}", flush=True)

    H = history_size
    fps_samples: list[float] = []
    with AsyncFreshDualDock6dStream(
        img_size=128, clip_steps=clip_steps, steps_per_ep=12, chunk_episodes=96, seed_base=300_000, domain_rand="dr"
    ) as stream:
        wm.train(); cls_proj.train(); pat_proj.train(); z_to_dino.train()
        for step in range(1, total_steps + 1):
            xg_01, xw_01, act = stream.next_batch(batch_size)
            xg_01 = xg_01.to(device, non_blocking=True)  # (B, T, 3, 128, 128)
            xw_01 = xw_01.to(device, non_blocking=True)
            act = act.to(device, non_blocking=True)
            B, T = xg_01.shape[:2]

            # Teacher features (frozen DINOv2-Small on continuous-hue-augmented DR views, zero labels!)
            both_01 = batch_hue_aug_gpu(
                torch.cat([xg_01.reshape(B * T, 3, 128, 128), xw_01.reshape(B * T, 3, 128, 128)], dim=0),
                prob=0.65,
            )
            with torch.no_grad():
                t_cls_all, t_pat_all = dinov2_cls_and_patch8(both_01)
                t_cls_n = F.normalize(t_cls_all, dim=-1)
                t_pat_n = F.normalize(t_pat_all, dim=-1)

            both_norm = normalize_clip_tensor(both_01)
            for o in optimizers:
                o.zero_grad(set_to_none=True)

            toks = wm.encoder(both_norm, return_tokens="all", pool=1)
            s_cls = toks[:, 0]
            s_pat = toks[:, 1:]

            # 1. Self-supervised CLS + Patch cosine + Smooth-L1 distillation
            p_cls = cls_proj(s_cls)
            p_pat = pat_proj(s_pat)
            l_cls = (1.0 - F.cosine_similarity(p_cls, t_cls_all, dim=-1)).mean() + 0.5 * F.smooth_l1_loss(F.normalize(p_cls, dim=-1), t_cls_n)
            l_pat = (1.0 - F.cosine_similarity(p_pat, t_pat_all, dim=-1)).mean() + 0.5 * F.smooth_l1_loss(F.normalize(p_pat, dim=-1), t_pat_n)

            # 2. Projector preserves full DINOv2 CLS geometry + SIGReg isotropy + 6-DoF LeVJEPA dynamics
            z_all = wm.projector(s_cls)
            l_z_dino = (1.0 - F.cosine_similarity(z_to_dino(z_all), t_cls_all, dim=-1)).mean()

            z_g = z_all[: B * T].reshape(B, T, D_s)
            z_w = z_all[B * T :].reshape(B, T, D_s)
            act_emb = wm.encode_actions(act)
            pred_g = wm.predict(z_g[:, :H], act_emb[:, :H])
            pred_w = wm.predict(z_w[:, :H], act_emb[:, :H])
            l_pred = 0.5 * (
                F.mse_loss(pred_g, z_g[:, 1 : H + 1].detach()) + F.mse_loss(pred_w, z_w[:, 1 : H + 1].detach())
            )
            r_g = sigreg(z_g)
            r_w = sigreg(z_w)
            l_reg = 0.5 * ((r_g[0] if isinstance(r_g, tuple) else r_g) + (r_w[0] if isinstance(r_w, tuple) else r_w))

            loss = l_cls + l_pat + 0.8 * l_z_dino + 0.25 * l_pred + sigreg_weight * l_reg
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(wm.parameters()) + list(cls_proj.parameters()) + list(pat_proj.parameters()) + list(z_to_dino.parameters()),
                2.0,
            )
            for o in optimizers:
                o.step()
            for sc in schedulers:
                sc.step()

            if step % eval_every == 0 or step == total_steps:
                snap = eval_distill_snap()
                row = {
                    "step": step,
                    "fresh_frames": step * batch_size * clip_steps * 2,
                    "loss": round(float(loss.detach()), 4),
                    "l_pred": round(float(l_pred.detach()), 4),
                    "elapsed_sec": round(time.perf_counter() - t_s1, 1),
                    **snap,
                }
                stage1_curve.append(row)
                print(
                    f"[Step {step:4d}/{total_steps}] frames={row['fresh_frames']:,} loss={row['loss']:.4f} "
                    f"cls_cos={row['val_cls_cos']:.4f} pat_cos={row['val_pat_cos']:.4f} z_cos={row['val_z_cos']:.4f} "
                    f"rank(g={row['eff_rank_g']:.1f},w={row['eff_rank_w']:.1f}) coh={row['wrist_patch_coh']:+.3f} [{row['elapsed_sec']:.0f}s]",
                    flush=True,
                )
                wm.train(); cls_proj.train(); pat_proj.train(); z_to_dino.train()
        fps_samples.extend(stream.fps_history)

    del cls_proj, pat_proj, z_to_dino
    stage1_sec = round(time.perf_counter() - t_s1, 1)
    stream_fps_mean = float(np.mean(fps_samples)) if fps_samples else 0.0
    wm.eval()
    print(f"Stage 1 finished in {stage1_sec:.1f}s | Dual-View Rust stream avg={stream_fps_mean:.0f} FPS", flush=True)

    # =======================================================================
    # STAGE 2: Causal 1-View vs. 2-View (Global+Wrist) A/B Showdown
    # =======================================================================
    print("\n=== STAGE 2: Causal 1-View vs. 2-View Eye-in-Hand A/B Showdown ===", flush=True)
    t_s2 = time.perf_counter()

    tr_split = gen_dock6d_dual(episodes=160, steps=20, size=128, seed=810_000, dr="dr")
    te_clean = gen_dock6d_dual(episodes=60, steps=20, size=128, seed=820_000, dr="clean")
    te_drood = gen_dock6d_dual(episodes=60, steps=20, size=128, seed=830_000, dr="dr_ood")

    @torch.no_grad()
    def extract_vit_single(enc: ViTEncoder, px_u8: np.ndarray, bs: int = 128, spatial_grid: int = 0) -> np.ndarray:
        flat = px_u8.reshape(-1, 128, 128, 3)
        feats = []
        enc.eval()
        for i in range(0, len(flat), bs):
            x = normalize_clip_tensor(
                torch.from_numpy(np.ascontiguousarray(flat[i : i + bs])).permute(0, 3, 1, 2).float().div_(255.0)
            ).to(device)
            toks = enc(x, return_tokens="all", pool=1)
            cls_t, pat = toks[:, 0], toks[:, 1:]
            if spatial_grid > 0:
                B_i, _, D_i = pat.shape
                sp = F.adaptive_avg_pool2d(pat.transpose(1, 2).reshape(B_i, D_i, 8, 8), (spatial_grid, spatial_grid)).flatten(1)
                feat = torch.cat([cls_t, sp], dim=-1)
            else:
                feat = torch.cat([cls_t, pat.mean(dim=1), pat.max(dim=1).values], dim=-1)
            feats.append(feat.cpu().numpy())
        return np.concatenate(feats, axis=0).astype(np.float32)

    @torch.no_grad()
    def extract_dinov2_single(px_u8: np.ndarray, bs: int = 64, spatial_grid: int = 0) -> np.ndarray:
        flat = px_u8.reshape(-1, 128, 128, 3)
        feats = []
        for i in range(0, len(flat), bs):
            x = torch.from_numpy(np.ascontiguousarray(flat[i : i + bs])).permute(0, 3, 1, 2).float().div_(255.0).to(device)
            x = normalize_clip_tensor(F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False))
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = dinov2.forward_features(x)
                cls_t, pat = out["x_norm_clstoken"], out["x_norm_patchtokens"]
                if spatial_grid > 0:
                    B_i, _, D_i = pat.shape
                    sp = F.adaptive_avg_pool2d(pat.transpose(1, 2).reshape(B_i, D_i, 16, 16), (spatial_grid, spatial_grid)).flatten(1)
                    feat = torch.cat([cls_t, sp], dim=-1)
                else:
                    feat = torch.cat([cls_t, pat.mean(dim=1), pat.max(dim=1).values], dim=-1)
            feats.append(feat.float().cpu().numpy())
        return np.concatenate(feats, axis=0).astype(np.float32)

    @torch.no_grad()
    def bench_fp16_ms(kind: str, model: torch.nn.Module, views: int = 1) -> float:
        bs = 64
        x = torch.randn(bs, 3, 224 if kind == "dinov2" else 128, 224 if kind == "dinov2" else 128, device=device, dtype=torch.float16)
        model.eval()
        with torch.amp.autocast("cuda", dtype=torch.float16):
            for _ in range(25):
                _ = model.forward_features(x) if kind == "dinov2" else model(x, return_tokens="all", pool=1)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        iters = 100
        with torch.amp.autocast("cuda", dtype=torch.float16):
            for _ in range(iters):
                _ = model.forward_features(x) if kind == "dinov2" else model(x, return_tokens="all", pool=1)
        torch.cuda.synchronize()
        return round(((time.perf_counter() - t0) * 1000.0 / (iters * bs)) * views, 4)

    latencies = {
        "dinov2_1v_global": bench_fp16_ms("dinov2", dinov2, views=1),
        "dinov2_2v_wrist": bench_fp16_ms("dinov2", dinov2, views=2),
        "forma_jepa_2v_wrist": bench_fp16_ms("vit", wm.encoder, views=2),
    }
    print(f"FP16 batched latency (ms/step on {gpu_name}): {latencies}", flush=True)

    # Extract Global + Wrist features (both standard [CLS, mean, max] AND spatial 2x2 grid preserving wrist quadrants!)
    d2_g = {k: extract_dinov2_single(sp["pixels"]) for k, sp in [("train", tr_split), ("clean", te_clean), ("dr_ood", te_drood)]}
    d2_w = {k: extract_dinov2_single(sp["wrist_pixels"]) for k, sp in [("train", tr_split), ("clean", te_clean), ("dr_ood", te_drood)]}
    d2_ws = {k: extract_dinov2_single(sp["wrist_pixels"], spatial_grid=2) for k, sp in [("train", tr_split), ("clean", te_clean), ("dr_ood", te_drood)]}
    fj_g = {k: extract_vit_single(wm.encoder, sp["pixels"]) for k, sp in [("train", tr_split), ("clean", te_clean), ("dr_ood", te_drood)]}
    fj_w = {k: extract_vit_single(wm.encoder, sp["wrist_pixels"]) for k, sp in [("train", tr_split), ("clean", te_clean), ("dr_ood", te_drood)]}
    fj_ws = {k: extract_vit_single(wm.encoder, sp["wrist_pixels"], spatial_grid=2) for k, sp in [("train", tr_split), ("clean", te_clean), ("dr_ood", te_drood)]}
    un_g = {k: extract_vit_single(untrained_enc, sp["pixels"]) for k, sp in [("train", tr_split), ("clean", te_clean), ("dr_ood", te_drood)]}
    un_w = {k: extract_vit_single(untrained_enc, sp["wrist_pixels"]) for k, sp in [("train", tr_split), ("clean", te_clean), ("dr_ood", te_drood)]}

    feats_by_arm = {
        "untrained_2v": {k: np.concatenate([un_g[k], un_w[k]], axis=-1) for k in ("train", "clean", "dr_ood")},
        "dinov2_1v_global": d2_g,
        "dinov2_2v_wrist": {k: np.concatenate([d2_g[k], d2_w[k]], axis=-1) for k in ("train", "clean", "dr_ood")},
        "dinov2_2v_spatial": {k: np.concatenate([d2_g[k], d2_ws[k]], axis=-1) for k in ("train", "clean", "dr_ood")},
        "forma_jepa_1v_global": fj_g,
        "forma_jepa_2v_wrist": {k: np.concatenate([fj_g[k], fj_w[k]], axis=-1) for k in ("train", "clean", "dr_ood")},
        "forma_jepa_2v_spatial": {k: np.concatenate([fj_g[k], fj_ws[k]], axis=-1) for k in ("train", "clean", "dr_ood")},
    }

    def flatten_targets(split: dict[str, Any]) -> dict[str, np.ndarray]:
        st = split["states"].reshape(-1, 18)
        E, S = split["states"].shape[:2]
        return {
            "xyz": st[:, 0:3],
            "sc6": st[:, 6:12],
            "sock_clr": st[:, 12],
            "obs_clr": st[:, 13],
            "sock_contact": np.clip(np.rint(st[:, 14]).astype(np.int64), 0, 3),
            "ep_ids": np.repeat(np.arange(E), S),
        }

    y_tr = flatten_targets(tr_split)
    y_cl = flatten_targets(te_clean)
    y_od = flatten_targets(te_drood)

    def fit_cv_ridge(X_tr: np.ndarray, y: np.ndarray, groups: np.ndarray, alphas=(1.0, 10.0, 100.0, 1000.0)):
        gkf = GroupKFold(n_splits=5)
        best_a, best_s = alphas[0], -1e9
        for a in alphas:
            sc = [r2_score(y[vi], Ridge(alpha=a).fit(X_tr[ti], y[ti]).predict(X_tr[vi]), multioutput="uniform_average") for ti, vi in gkf.split(X_tr, y, groups)]
            if float(np.mean(sc)) > best_s:
                best_s, best_a = float(np.mean(sc)), a
        return Ridge(alpha=best_a).fit(X_tr, y)

    def fit_cv_logreg(X_tr: np.ndarray, y: np.ndarray, groups: np.ndarray, cs=(0.03, 0.1, 0.3, 1.0)):
        gkf = GroupKFold(n_splits=5)
        best_c, best_s = cs[0], -1e9
        for c in cs:
            sc = [f1_score(y[vi], LogisticRegression(C=c, max_iter=500, class_weight="balanced").fit(X_tr[ti], y[ti]).predict(X_tr[vi]), average="macro", zero_division=0) for ti, vi in gkf.split(X_tr, y, groups)]
            if float(np.mean(sc)) > best_s:
                best_s, best_c = float(np.mean(sc)), c
        return LogisticRegression(C=best_c, max_iter=800, class_weight="balanced").fit(X_tr, y)

    arm_names = list(feats_by_arm.keys())
    preds_by_arm: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for arm in arm_names:
        scaler = StandardScaler().fit(feats_by_arm[arm]["train"])
        X_tr = scaler.transform(feats_by_arm[arm]["train"])
        X_cl = scaler.transform(feats_by_arm[arm]["clean"])
        X_od = scaler.transform(feats_by_arm[arm]["dr_ood"])
        r_xyz = fit_cv_ridge(X_tr, y_tr["xyz"], y_tr["ep_ids"])
        r_sc6 = fit_cv_ridge(X_tr, y_tr["sc6"], y_tr["ep_ids"])
        r_sclr = fit_cv_ridge(X_tr, y_tr["sock_clr"], y_tr["ep_ids"])
        r_oclr = fit_cv_ridge(X_tr, y_tr["obs_clr"], y_tr["ep_ids"])
        c_cnt = fit_cv_logreg(X_tr, y_tr["sock_contact"], y_tr["ep_ids"])
        preds_by_arm[arm] = {}
        for sname, X_ev in (("clean", X_cl), ("dr_ood", X_od)):
            preds_by_arm[arm][sname] = {
                "xyz": r_xyz.predict(X_ev),
                "sc6": r_sc6.predict(X_ev),
                "sock_clr": r_sclr.predict(X_ev),
                "obs_clr": r_oclr.predict(X_ev),
                "sock_contact": c_cnt.predict(X_ev),
            }

    def eval_metrics_subset(gt: dict[str, np.ndarray], pr: dict[str, np.ndarray], idx: np.ndarray) -> dict[str, float]:
        return {
            "pos_r2": float(r2_score(gt["xyz"][idx], pr["xyz"][idx], multioutput="uniform_average")),
            "pos_err": float(np.linalg.norm(gt["xyz"][idx] - pr["xyz"][idx], axis=1).mean()),
            "rot_6d_r2": float(r2_score(gt["sc6"][idx], pr["sc6"][idx], multioutput="uniform_average")),
            "rot_err_deg": float(so3_error_deg_batch(gt["sc6"][idx], pr["sc6"][idx]).mean()),
            "sock_clr_r2": float(r2_score(gt["sock_clr"][idx], pr["sock_clr"][idx])),
            "obs_clr_r2": float(r2_score(gt["obs_clr"][idx], pr["obs_clr"][idx])),
            "contact_acc": float(accuracy_score(gt["sock_contact"][idx], pr["sock_contact"][idx])),
            "contact_f1": float(f1_score(gt["sock_contact"][idx], pr["sock_contact"][idx], average="macro", zero_division=0)),
        }

    metric_keys = ["pos_r2", "pos_err", "rot_6d_r2", "rot_err_deg", "sock_clr_r2", "obs_clr_r2", "contact_acc", "contact_f1"]
    n_boot = 500
    rng_boot = np.random.default_rng(2026)

    showdown: dict[str, Any] = {
        "params_m": {"dinov2_small": round(dinov2_params / 1e6, 2), "forma_jepa_distill": round(enc_params / 1e6, 2)},
        "fp16_ms_per_step": latencies,
        "regimes": {},
    }
    for sname, y_ev in (("clean", y_cl), ("dr_ood", y_od)):
        E = int(y_ev["ep_ids"].max()) + 1
        S = len(y_ev["ep_ids"]) // E
        ep_rows = [np.arange(e * S, (e + 1) * S) for e in range(E)]
        all_idx = np.arange(len(y_ev["ep_ids"]))
        point = {a: eval_metrics_subset(y_ev, preds_by_arm[a][sname], all_idx) for a in arm_names}
        boots = {a: {k: np.empty(n_boot, dtype=np.float64) for k in metric_keys} for a in arm_names}
        for b in range(n_boot):
            sampled = rng_boot.integers(0, E, size=E)
            idx = np.concatenate([ep_rows[e] for e in sampled])
            for a in arm_names:
                m = eval_metrics_subset(y_ev, preds_by_arm[a][sname], idx)
                for k in metric_keys:
                    boots[a][k][b] = m[k]

        def paired_cmp(a_hi: str, a_lo: str) -> dict[str, Any]:
            out = {}
            for k in metric_keys:
                diff = boots[a_hi][k] - boots[a_lo][k]
                p_val = max(float(min(1.0, 2.0 * min(np.mean(diff >= 0.0), np.mean(diff <= 0.0)))), 1.0 / (n_boot + 1))
                out[k] = {
                    "delta": round(point[a_hi][k] - point[a_lo][k], 4),
                    "ci_lo": round(float(np.percentile(diff, 2.5)), 4),
                    "ci_hi": round(float(np.percentile(diff, 97.5)), 4),
                    "p_value": round(p_val, 4),
                }
            return out

        reg_out = {
            "models": {
                a: {
                    k: {
                        "mean": round(point[a][k], 4),
                        "ci_lo": round(float(np.percentile(boots[a][k], 2.5)), 4),
                        "ci_hi": round(float(np.percentile(boots[a][k], 97.5)), 4),
                    }
                    for k in metric_keys
                }
                for a in arm_names
            },
            "paired_dinov2_2v_minus_1v": paired_cmp("dinov2_2v_wrist", "dinov2_1v_global"),
            "paired_dinov2_2vsp_minus_1v": paired_cmp("dinov2_2v_spatial", "dinov2_1v_global"),
            "paired_forma_2v_minus_1v": paired_cmp("forma_jepa_2v_wrist", "forma_jepa_1v_global"),
            "paired_forma_2vsp_minus_1v": paired_cmp("forma_jepa_2v_spatial", "forma_jepa_1v_global"),
            "paired_forma2v_minus_dinov2_1v": paired_cmp("forma_jepa_2v_wrist", "dinov2_1v_global"),
            "paired_forma2v_minus_dinov2_2v": paired_cmp("forma_jepa_2v_wrist", "dinov2_2v_wrist"),
        }
        showdown["regimes"][sname] = reg_out
        print(f"\n  [Causal 1v vs 2v Showdown: {sname.upper()}]", flush=True)
        for a in arm_names:
            md = reg_out["models"][a]
            print(
                f"    {a:22s} | pos_R2={md['pos_r2']['mean']:.3f} | rot6D_R2={md['rot_6d_r2']['mean']:.3f} "
                f"SO3={md['rot_err_deg']['mean']:5.1f}° | sock_clr={md['sock_clr_r2']['mean']:.3f} | "
                f"4way_F1={md['contact_f1']['mean']:.3f} Acc={md['contact_acc']['mean']:.3f}",
                flush=True,
            )

    stage2_sec = round(time.perf_counter() - t_s2, 1)
    print(f"Stage 2 finished in {stage2_sec:.1f}s", flush=True)

    # =======================================================================
    # STAGE 3: Train CleanJepa v0.3.1 Dual-View INTACT 6-DoF Actor (num_views=2)
    # =======================================================================
    print("\n=== STAGE 3: Training Dual-View CleanJepa v0.3.1 INTACT 6-DoF Actor ===", flush=True)
    t_s3 = time.perf_counter()

    def expert_6dof_action(pose: np.ndarray, clear_z: float = 1.24, approach_z: float = 0.80) -> np.ndarray:
        x, y, z, r, p, yw = [float(v) for v in pose[:6]]
        gx, gy, _ = float(SOCKET_GOAL[0]), float(SOCKET_GOAL[1]), float(SOCKET_GOAL[2])
        d_xy = math.hypot(x - gx, y - gy)
        rot_max = max(abs(r), abs(p), abs(wrap_angle(yw)))
        if x < 0.44 and z < clear_z - 0.12:
            hold_x = min(x, -0.56) if x < -0.45 else x
            targ = np.array([hold_x, y + 0.28 * (gy - y), clear_z, 0.0, 0.0, 0.0], dtype=np.float64)
        elif d_xy > 0.06 or rot_max > math.radians(4.0):
            tz = clear_z if x < 0.46 else approach_z
            targ = np.array([gx, gy, tz, 0.0, 0.0, 0.0], dtype=np.float64)
        else:
            targ = SOCKET_GOAL.copy()
        diff = targ - pose[:6]
        diff[5] = wrap_angle(diff[5])
        return np.clip(diff / ACTION_SCALE, -1.0, 1.0)

    @torch.no_grad()
    def encode_dual_z(g_list: list[np.ndarray], w_list: list[np.ndarray], bs: int = 128) -> torch.Tensor:
        ag = np.stack(g_list, axis=0)
        aw = np.stack(w_list, axis=0)
        zs = []
        with eval_mode(wm):
            for i in range(0, len(ag), bs):
                xg = normalize_clip_tensor(torch.from_numpy(np.ascontiguousarray(ag[i : i + bs])).permute(0, 3, 1, 2).float().div_(255.0)).to(device)
                xw = normalize_clip_tensor(torch.from_numpy(np.ascontiguousarray(aw[i : i + bs])).permute(0, 3, 1, 2).float().div_(255.0)).to(device)
                zg = wm.projector(wm.encoder(xg, return_tokens="cls", pool=1))
                zw = wm.projector(wm.encoder(xw, return_tokens="cls", pool=1))
                zs.append(torch.cat([zg, zw], dim=-1).float().cpu())
        return torch.cat(zs, dim=0)

    @torch.no_grad()
    def encode_dual_dinov2_z(g_list: list[np.ndarray], w_list: list[np.ndarray], bs: int = 64) -> torch.Tensor:
        """Encode (global, wrist) via Frozen DINOv2-Small -> [CLS_g (384), CLS_w (384)] = 768-d."""
        ag = np.stack(g_list, axis=0)
        aw = np.stack(w_list, axis=0)
        zs = []
        for i in range(0, len(ag), bs):
            xg = normalize_clip_tensor(F.interpolate(torch.from_numpy(np.ascontiguousarray(ag[i : i + bs])).permute(0, 3, 1, 2).float().div_(255.0).to(device), size=(224, 224), mode="bilinear", align_corners=False))
            xw = normalize_clip_tensor(F.interpolate(torch.from_numpy(np.ascontiguousarray(aw[i : i + bs])).permute(0, 3, 1, 2).float().div_(255.0).to(device), size=(224, 224), mode="bilinear", align_corners=False))
            with torch.amp.autocast("cuda", dtype=torch.float16):
                zg = dinov2.forward_features(xg)["x_norm_clstoken"]
                zw = dinov2.forward_features(xw)["x_norm_clstoken"]
            zs.append(torch.cat([zg, zw], dim=-1).float().cpu())
        return torch.cat(zs, dim=0)

    srv = Dock6dDualServer()
    rng_demo = np.random.default_rng(7777)
    demo_horizon = 28
    target_demos = 480
    z_eps, z_goal_eps, a_norm_eps = [], [], []
    d2_z_eps, d2_zg_eps = [], []
    g_buf, w_buf, gg_buf, gw_buf = [], [], [], []
    demo_final_pos, demo_final_rot = [], []
    attempts = 0
    t_demo = time.perf_counter()

    while len(a_norm_eps) < target_demos and attempts < target_demos * 8:
        attempts += 1
        ep_i = len(a_norm_eps)
        if ep_i < int(0.75 * target_demos):
            pose0 = np.array([
                rng_demo.uniform(-1.12, -0.50),
                rng_demo.uniform(-0.78, 0.78),
                rng_demo.uniform(0.32, 0.80),
                rng_demo.uniform(-math.radians(36.0), math.radians(36.0)),
                rng_demo.uniform(-math.radians(36.0), math.radians(36.0)),
                rng_demo.uniform(-math.radians(95.0), math.radians(95.0)),
            ], dtype=np.float64)
        else:
            pose0 = np.array([
                rng_demo.uniform(-0.60, 1.12),
                rng_demo.uniform(-0.75, 0.80),
                rng_demo.uniform(0.45, 1.28),
                rng_demo.uniform(-math.radians(40.0), math.radians(40.0)),
                rng_demo.uniform(-math.radians(40.0), math.radians(40.0)),
                rng_demo.uniform(-math.radians(110.0), math.radians(110.0)),
            ], dtype=np.float64)

        dr_mode = "clean" if (ep_i % 8 == 0) else "dr"
        dr_seed = int(500_000 + attempts * 13)
        st, g0, w0, gg, gw = srv.reset(pose0, domain_rand=dr_mode, dr_seed=dr_seed, size=128)
        if int(round(st[15])) == 3 or float(st[13]) < 0.05:
            continue

        clear_z = float(rng_demo.uniform(1.18, 1.32))
        approach_z = float(rng_demo.uniform(0.74, 0.86))
        jitter_sd = float(rng_demo.uniform(0.02, 0.06)) if rng_demo.random() < 0.40 else 0.0
        ep_g, ep_w, ep_acts = [g0], [w0], []
        ep_bcol = 0
        for t in range(demo_horizon):
            a_exp = expert_6dof_action(st[:6], clear_z=clear_z, approach_z=approach_z)
            a_exec = np.clip(a_exp + rng_demo.normal(0.0, jitter_sd, size=6), -1.0, 1.0) if (jitter_sd > 0 and t < demo_horizon - 7 and float(st[13]) > 0.16) else a_exp
            st, bcol, ng, nw = srv.step(a_exec, size=128)
            ep_bcol += int(bcol)
            ep_acts.append(a_exec.astype(np.float32))
            ep_g.append(ng)
            ep_w.append(nw)

        if ep_bcol > 0 or float(st[16]) > 0.08 or float(st[17]) > 4.0 or int(round(st[14])) == 3:
            continue

        g_buf.extend(ep_g); w_buf.extend(ep_w)
        gg_buf.append(gg); gw_buf.append(gw)
        a_norm_eps.append(torch.from_numpy(((np.stack(ep_acts, axis=0) - ACT_MEAN) / ACT_STD).astype(np.float32)))
        demo_final_pos.append(float(st[16]))
        demo_final_rot.append(float(st[17]))

        if len(gg_buf) >= 32:
            z_eps.append(encode_dual_z(g_buf, w_buf).reshape(-1, demo_horizon + 1, 2 * D_s))
            z_goal_eps.append(encode_dual_z(gg_buf, gw_buf))
            d2_z_eps.append(encode_dual_dinov2_z(g_buf, w_buf).reshape(-1, demo_horizon + 1, 768))
            d2_zg_eps.append(encode_dual_dinov2_z(gg_buf, gw_buf))
            g_buf.clear(); w_buf.clear(); gg_buf.clear(); gw_buf.clear()

    if gg_buf:
        z_eps.append(encode_dual_z(g_buf, w_buf).reshape(-1, demo_horizon + 1, 2 * D_s))
        z_goal_eps.append(encode_dual_z(gg_buf, gw_buf))
        d2_z_eps.append(encode_dual_dinov2_z(g_buf, w_buf).reshape(-1, demo_horizon + 1, 768))
        d2_zg_eps.append(encode_dual_dinov2_z(gg_buf, gw_buf))

    z_all = torch.cat(z_eps, dim=0)
    z_goal_all = torch.cat(z_goal_eps, dim=0)
    a_norm_all = torch.stack(a_norm_eps, dim=0)
    N_demo = z_all.size(0)
    print(f"Collected & encoded {N_demo} dual-view 6-DoF DR demos ({N_demo * demo_horizon:,} transitions) in {time.perf_counter()-t_demo:.1f}s", flush=True)

    torch.manual_seed(42)
    actor = IntentActionActor(
        embed_dim=2 * D_s,      # 384 = [z_global (192), z_wrist (192)]
        action_emb_dim=D_s,     # 192 = wm.action_encoder output dim
        action_dim=6,
        hidden_dim=512,
        depth=3,
        dropout=0.05,
    ).to(device)
    for p in wm.parameters():
        p.requires_grad_(False)
    wm.eval()

    prev_all = torch.cat([torch.zeros(N_demo, 1, 6), a_norm_all[:, :-1]], dim=1)
    n_val = 32
    z_tr_d, z_va_d = z_all[:-n_val].to(device), z_all[-n_val:].to(device)
    zg_tr_d, zg_va_d = z_goal_all[:-n_val].to(device), z_goal_all[-n_val:].to(device)
    a_tr_d, a_va_d = a_norm_all[:-n_val].to(device), a_norm_all[-n_val:].to(device)
    p_tr_d, p_va_d = prev_all[:-n_val].to(device), prev_all[-n_val:].to(device)

    intact_epochs = 240
    intact_bs = 64
    opt_act = torch.optim.AdamW(actor.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched_act = torch.optim.lr_scheduler.CosineAnnealingLR(opt_act, T_max=intact_epochs, eta_min=1e-5)
    best_val_mae = float("inf")
    best_actor_sd = copy.deepcopy(actor.state_dict())
    t_act = time.perf_counter()

    for ep in range(1, intact_epochs + 1):
        actor.train()
        perm = torch.randperm(z_tr_d.size(0), device=device)
        for i in range(0, z_tr_d.size(0), intact_bs):
            idx = perm[i : i + intact_bs]
            zb = z_tr_d[idx] + 0.02 * torch.randn_like(z_tr_d[idx])
            zgb = zg_tr_d[idx] + 0.02 * torch.randn_like(zg_tr_d[idx])
            ab, pb = a_tr_d[idx], p_tr_d[idx]
            zb_in = torch.cat([zb[:, :-1], zgb.unsqueeze(1)], dim=1) if ((i // intact_bs) % 2 == 0) else zb
            l_full, _ = intent_action_loss(actor, wm.encode_actions, zb_in, pb, ab, local_weight=0.15, goal_weight=0.85, mode="goal_displacement")
            w_len = int(torch.randint(4, demo_horizon + 1, (1,)).item())
            start = int(torch.randint(0, demo_horizon - w_len + 1, (1,)).item())
            l_sub, _ = intent_action_loss(actor, wm.encode_actions, zb[:, start : start + w_len + 1], pb[:, start : start + w_len], ab[:, start : start + w_len], local_weight=0.45, goal_weight=0.55, mode="goal_displacement")
            loss = l_full + 0.30 * l_sub
            opt_act.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 5.0)
            opt_act.step()
        sched_act.step()

        if ep % 40 == 0 or ep == intact_epochs:
            actor.eval()
            with torch.no_grad():
                zb_vg = torch.cat([z_va_d[:, :-1], zg_va_d.unsqueeze(1)], dim=1)
                _, st_v = intent_action_loss(actor, wm.encode_actions, zb_vg, p_va_d, a_va_d, local_weight=0.15, goal_weight=0.85, mode="goal_displacement")
            v_mae = float(st_v["intact_goal_mae"].item())
            if v_mae < best_val_mae:
                best_val_mae = v_mae
                best_actor_sd = copy.deepcopy(actor.state_dict())
            print(f"  [Dual-View INTACT ep {ep:3d}/{intact_epochs}] val_goal_mae={v_mae:.4f}", flush=True)

    actor.load_state_dict(best_actor_sd)
    actor.eval()
    intact_train_sec = round(time.perf_counter() - t_act, 1)
    intact_params = sum(p.numel() for p in actor.parameters())
    print(f"Dual-View INTACT trained in {intact_train_sec:.1f}s | params={intact_params/1e6:.2f}M | best_val_mae={best_val_mae:.4f}", flush=True)

    # Exact same 30 Clean + 30 Unseen DR-OOD cross-barrier 6-DoF tasks!
    def make_eval_tasks(dr_mode: str, seed_t: int, n_tasks: int = 30) -> list[dict[str, Any]]:
        rng_t = np.random.default_rng(seed_t)
        tasks = []
        while len(tasks) < n_tasks:
            pose = [
                float(rng_t.uniform(-1.08, -0.54)),
                float(rng_t.uniform(-0.68, 0.68)),
                float(rng_t.uniform(0.34, 0.72)),
                float(rng_t.uniform(-math.radians(32.0), math.radians(32.0))),
                float(rng_t.uniform(-math.radians(32.0), math.radians(32.0))),
                float(rng_t.uniform(-math.radians(85.0), math.radians(85.0))),
            ]
            dr_seed = 0 if dr_mode == "clean" else int(900_000 + len(tasks) * 37 + 11)
            st, _, _, _, _ = srv.reset(pose, domain_rand=dr_mode, dr_seed=dr_seed, size=128)
            if int(round(st[15])) == 3 or float(st[13]) < 0.08:
                continue
            tasks.append({"id": f"{dr_mode}_{len(tasks):02d}", "pose": [round(v, 5) for v in pose], "domain_rand": dr_mode, "dr_seed": dr_seed, "horizon": 30, "size": 128})
        return tasks

    tasks_clean = make_eval_tasks("clean", seed_t=202601, n_tasks=30)
    tasks_drood = make_eval_tasks("dr_ood", seed_t=202602, n_tasks=30)

    @torch.no_grad()
    def eval_dual_intact(tasks: list[dict[str, Any]]) -> dict[str, Any]:
        task_rows = []
        step_ms = []
        t0 = time.perf_counter()
        for t in tasks:
            st, g, w, gg, gw = srv.reset(t["pose"], domain_rand=t["domain_rand"], dr_seed=t["dr_seed"], size=128)
            zg = encode_dual_z([gg], [gw]).to(device)
            prev_norm = torch.zeros(1, 6, device=device)
            bcols = 0
            for _ in range(t["horizon"]):
                ts = time.perf_counter()
                zo = encode_dual_z([g], [w]).to(device)
                pe = wm.encode_actions(prev_norm)
                mean_norm, _ = actor(zo, goal_intent(zo, zg, "goal_displacement", 1.0), pe)
                act_raw = np.clip(mean_norm[0].cpu().numpy() * ACT_STD + ACT_MEAN, -1.0, 1.0)
                step_ms.append((time.perf_counter() - ts) * 1000.0)
                prev_norm = torch.from_numpy(((act_raw - ACT_MEAN) / ACT_STD).astype(np.float32)).unsqueeze(0).to(device)
                st, bc, g, w = srv.step(act_raw, size=128)
                bcols += int(bc)
            pos_e, rot_e, sclr, scnt = float(st[16]), float(st[17]), float(st[12]), int(round(st[14]))
            task_rows.append({
                "id": t["id"],
                "final_pos_err": round(pos_e, 4),
                "final_rot_err_deg": round(rot_e, 2),
                "final_sock_clr": round(sclr, 4),
                "final_sock_contact": scnt,
                "barrier_collisions": bcols,
                "keyed_seated": bool(pos_e < 0.25 and rot_e < 12.0 and scnt != 3),
                "docked": bool(pos_e < 0.35 and rot_e < 18.0),
            })
        return {
            "policy": "pytorch_intact_2v_wrist",
            "n_tasks": len(tasks),
            "keyed_seated_rate": round(float(np.mean([r["keyed_seated"] for r in task_rows])), 4),
            "docked_rate": round(float(np.mean([r["docked"] for r in task_rows])), 4),
            "final_pos_err_mean": round(float(np.mean([r["final_pos_err"] for r in task_rows])), 4),
            "final_rot_err_deg_mean": round(float(np.mean([r["final_rot_err_deg"] for r in task_rows])), 2),
            "barrier_collision_step_rate": round(float(sum(r["barrier_collisions"] for r in task_rows) / (len(tasks) * 30)), 4),
            "any_barrier_collision_task_rate": round(float(np.mean([r["barrier_collisions"] > 0 for r in task_rows])), 4),
            "policy_ms_per_step": round(float(np.median(step_ms)), 3),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "tasks": task_rows,
        }

    ctrl_clean = eval_dual_intact(tasks_clean)
    ctrl_drood = eval_dual_intact(tasks_drood)
    print(f"  [Dual-View Forma-JEPA INTACT CLEAN ] keyed_seated={ctrl_clean['keyed_seated_rate']*100:5.1f}% | docked={ctrl_clean['docked_rate']*100:5.1f}% | pos={ctrl_clean['final_pos_err_mean']:.3f} | SO3={ctrl_clean['final_rot_err_deg_mean']:5.1f}° | bar_col={ctrl_clean['barrier_collision_step_rate']*100:4.1f}%", flush=True)
    print(f"  [Dual-View Forma-JEPA INTACT DR-OOD] keyed_seated={ctrl_drood['keyed_seated_rate']*100:5.1f}% | docked={ctrl_drood['docked_rate']*100:5.1f}% | pos={ctrl_drood['final_pos_err_mean']:.3f} | SO3={ctrl_drood['final_rot_err_deg_mean']:5.1f}° | bar_col={ctrl_drood['barrier_collision_step_rate']*100:4.1f}%", flush=True)

    # Also train & evaluate Dual-View INTACT on Frozen DINOv2-Small (768-d) for direct 2-view upper-bound control comparison!
    d2_z_all = torch.cat(d2_z_eps, dim=0)
    d2_zg_all = torch.cat(d2_zg_eps, dim=0)
    torch.manual_seed(42)
    actor_d2 = IntentActionActor(embed_dim=768, action_emb_dim=D_s, action_dim=6, hidden_dim=512, depth=3, dropout=0.05).to(device)
    d2_z_tr, d2_z_va = d2_z_all[:-n_val].to(device), d2_z_all[-n_val:].to(device)
    d2_zg_tr, d2_zg_va = d2_zg_all[:-n_val].to(device), d2_zg_all[-n_val:].to(device)
    opt_d2 = torch.optim.AdamW(actor_d2.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sch_d2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d2, T_max=intact_epochs, eta_min=1e-5)
    best_d2_mae, best_d2_sd = float("inf"), copy.deepcopy(actor_d2.state_dict())
    for ep in range(1, intact_epochs + 1):
        actor_d2.train()
        perm = torch.randperm(d2_z_tr.size(0), device=device)
        for i in range(0, d2_z_tr.size(0), intact_bs):
            idx = perm[i : i + intact_bs]
            zb = d2_z_tr[idx] + 0.02 * torch.randn_like(d2_z_tr[idx])
            zgb = d2_zg_tr[idx] + 0.02 * torch.randn_like(d2_zg_tr[idx])
            ab, pb = a_tr_d[idx], p_tr_d[idx]
            zb_in = torch.cat([zb[:, :-1], zgb.unsqueeze(1)], dim=1) if ((i // intact_bs) % 2 == 0) else zb
            l_f, _ = intent_action_loss(actor_d2, wm.encode_actions, zb_in, pb, ab, local_weight=0.15, goal_weight=0.85, mode="goal_displacement")
            w_len = int(torch.randint(4, demo_horizon + 1, (1,)).item())
            start = int(torch.randint(0, demo_horizon - w_len + 1, (1,)).item())
            l_s, _ = intent_action_loss(actor_d2, wm.encode_actions, zb[:, start : start + w_len + 1], pb[:, start : start + w_len], ab[:, start : start + w_len], local_weight=0.45, goal_weight=0.55, mode="goal_displacement")
            opt_d2.zero_grad(set_to_none=True); (l_f + 0.30 * l_s).backward()
            torch.nn.utils.clip_grad_norm_(actor_d2.parameters(), 5.0); opt_d2.step()
        sch_d2.step()
        if ep % 40 == 0 or ep == intact_epochs:
            actor_d2.eval()
            with torch.no_grad():
                _, st_v = intent_action_loss(actor_d2, wm.encode_actions, torch.cat([d2_z_va[:, :-1], d2_zg_va.unsqueeze(1)], dim=1), p_va_d, a_va_d, local_weight=0.15, goal_weight=0.85, mode="goal_displacement")
            vm = float(st_v["intact_goal_mae"].item())
            if vm < best_d2_mae:
                best_d2_mae, best_d2_sd = vm, copy.deepcopy(actor_d2.state_dict())
    actor_d2.load_state_dict(best_d2_sd); actor_d2.eval()

    @torch.no_grad()
    def eval_dual_dinov2_intact(tasks: list[dict[str, Any]]) -> dict[str, Any]:
        task_rows, step_ms = [], []
        t0 = time.perf_counter()
        for t in tasks:
            st, g, w, gg, gw = srv.reset(t["pose"], domain_rand=t["domain_rand"], dr_seed=t["dr_seed"], size=128)
            zg = encode_dual_dinov2_z([gg], [gw]).to(device)
            prev_norm = torch.zeros(1, 6, device=device)
            bcols = 0
            for _ in range(t["horizon"]):
                ts = time.perf_counter()
                zo = encode_dual_dinov2_z([g], [w]).to(device)
                mean_norm, _ = actor_d2(zo, goal_intent(zo, zg, "goal_displacement", 1.0), wm.encode_actions(prev_norm))
                act_raw = np.clip(mean_norm[0].cpu().numpy() * ACT_STD + ACT_MEAN, -1.0, 1.0)
                step_ms.append((time.perf_counter() - ts) * 1000.0)
                prev_norm = torch.from_numpy(((act_raw - ACT_MEAN) / ACT_STD).astype(np.float32)).unsqueeze(0).to(device)
                st, bc, g, w = srv.step(act_raw, size=128)
                bcols += int(bc)
            pos_e, rot_e, sclr, scnt = float(st[16]), float(st[17]), float(st[12]), int(round(st[14]))
            task_rows.append({"id": t["id"], "final_pos_err": round(pos_e, 4), "final_rot_err_deg": round(rot_e, 2), "final_sock_clr": round(sclr, 4), "final_sock_contact": scnt, "barrier_collisions": bcols, "keyed_seated": bool(pos_e < 0.25 and rot_e < 12.0 and scnt != 3), "docked": bool(pos_e < 0.35 and rot_e < 18.0)})
        return {
            "policy": "dinov2_2v_wrist_intact",
            "n_tasks": len(tasks),
            "keyed_seated_rate": round(float(np.mean([r["keyed_seated"] for r in task_rows])), 4),
            "docked_rate": round(float(np.mean([r["docked"] for r in task_rows])), 4),
            "final_pos_err_mean": round(float(np.mean([r["final_pos_err"] for r in task_rows])), 4),
            "final_rot_err_deg_mean": round(float(np.mean([r["final_rot_err_deg"] for r in task_rows])), 2),
            "barrier_collision_step_rate": round(float(sum(r["barrier_collisions"] for r in task_rows) / (len(tasks) * 30)), 4),
            "any_barrier_collision_task_rate": round(float(np.mean([r["barrier_collisions"] > 0 for r in task_rows])), 4),
            "policy_ms_per_step": round(float(np.median(step_ms)), 3),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "tasks": task_rows,
        }

    ctrl_d2_clean = eval_dual_dinov2_intact(tasks_clean)
    ctrl_d2_drood = eval_dual_dinov2_intact(tasks_drood)
    print(f"  [Dual-View DINOv2-S INTACT CLEAN   ] keyed_seated={ctrl_d2_clean['keyed_seated_rate']*100:5.1f}% | docked={ctrl_d2_clean['docked_rate']*100:5.1f}% | pos={ctrl_d2_clean['final_pos_err_mean']:.3f} | SO3={ctrl_d2_clean['final_rot_err_deg_mean']:5.1f}° | bar_col={ctrl_d2_clean['barrier_collision_step_rate']*100:4.1f}%", flush=True)
    print(f"  [Dual-View DINOv2-S INTACT DR-OOD  ] keyed_seated={ctrl_d2_drood['keyed_seated_rate']*100:5.1f}% | docked={ctrl_d2_drood['docked_rate']*100:5.1f}% | pos={ctrl_d2_drood['final_pos_err_mean']:.3f} | SO3={ctrl_d2_drood['final_rot_err_deg_mean']:5.1f}° | bar_col={ctrl_d2_drood['barrier_collision_step_rate']*100:4.1f}%", flush=True)
    del dinov2, actor_d2
    torch.cuda.empty_cache()

    # =======================================================================
    # STAGE 4: Export Dual-View Safetensors Bundle + 8 Exact FP32 Reference Pairs
    # =======================================================================
    print("\n=== STAGE 4: Exporting Dual-View Safetensors Bundle ===", flush=True)
    export_dir = Path("/tmp/dock6d_wrist_export")
    if export_dir.exists():
        shutil.rmtree(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)

    wm_cpu = copy.deepcopy(wm).cpu().eval()
    actor_cpu = copy.deepcopy(actor).cpu().eval()
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tf:
        tmp_pt = Path(tf.name)
    try:
        payload = {
            "format": CHECKPOINT_FORMAT,
            "model": {k: v.detach().cpu().contiguous() for k, v in wm_cpu.state_dict().items()},
            "args": {
                "arch": "jepa",
                "encoder": "vit",
                "env": "dock6d",
                "img_size": mp.img_size,
                "patch_size": mp.patch_size,
                "embed_dim": mp.embed_dim,
                "enc_depth": mp.enc_depth,
                "enc_heads": mp.enc_heads,
                "mlp_ratio": mp.mlp_ratio,
                "pred_depth": mp.pred_depth,
                "pred_heads": mp.pred_heads,
                "history_size": history_size,
                "action_dim": 6,
                "rep": "cls",
                "head": "direct",
            },
            "action_stats": {"mean": ACT_MEAN.tolist(), "std": ACT_STD.tolist()},
            "args_resolved": True,
            "pixel_norm": "imagenet",
        }
        torch.save(payload, tmp_pt)
        export_world_model_safetensors(tmp_pt, export_dir)
    finally:
        tmp_pt.unlink(missing_ok=True)

    cfg_path = export_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg.update({
        "model_name": "dock6d_wrist_2v_intact",
        "img_size": mp.img_size,
        "patch_size": mp.patch_size,
        "in_chans": 3,
        "embed_dim": mp.embed_dim,
        "depth": mp.enc_depth,
        "num_heads": mp.enc_heads,
        "mlp_ratio": mp.mlp_ratio,
        "use_cls_token": True,
        "num_views": 2,
        "has_probes": False,
        "action_dim": 6,
        "projector_hidden_dim": int(mp.embed_dim * 2),
        "projector_act": "gelu",
        "projector_bn_eps": 1e-5,
        "layernorm_eps": 1e-5,
        "gelu_approximate": "none",
        "imagenet_mean": list(IMAGENET_MEAN),
        "imagenet_std": list(IMAGENET_STD),
    })
    cfg_path.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    save_file({k: v.detach().contiguous().float() for k, v in actor_cpu.state_dict().items()}, str(export_dir / "intact_actor.safetensors"))
    layer_spec = []
    for idx_l, mod in enumerate(actor_cpu.net):
        if isinstance(mod, torch.nn.Linear):
            layer_spec.append({"type": "linear", "in_features": int(mod.in_features), "out_features": int(mod.out_features), "weight": f"net.{idx_l}.weight", "bias": f"net.{idx_l}.bias"})
        elif isinstance(mod, torch.nn.LayerNorm):
            layer_spec.append({"type": "layernorm", "dim": int(mod.normalized_shape[0]), "eps": float(mod.eps), "weight": f"net.{idx_l}.weight", "bias": f"net.{idx_l}.bias"})
        elif isinstance(mod, torch.nn.GELU):
            layer_spec.append({"type": "gelu", "approximate": str(mod.approximate)})
        elif isinstance(mod, torch.nn.SiLU):
            layer_spec.append({"type": "silu"})
        elif isinstance(mod, torch.nn.Tanh):
            layer_spec.append({"type": "tanh"})
        elif isinstance(mod, torch.nn.Dropout):
            continue

    intact_cfg = {
        "format": "cleanjepa.intact_actor/v1",
        "embed_dim": int(2 * D_s),
        "num_views": 2,
        "action_emb_dim": int(D_s),
        "action_dim": 6,
        "intent_mode": "goal_displacement",
        "act_mean": ACT_MEAN.tolist(),
        "act_std": ACT_STD.tolist(),
        "action_clip": [-1.0, 1.0],
        "projector_bn_eps": float(wm_cpu.projector.net[1].eps),
        "projector_act": "gelu",
        "action_encoder_act": "silu",
        "layers": layer_spec,
    }
    (export_dir / "intact_config.json").write_text(json.dumps(intact_cfg, indent=2) + "\n", encoding="utf-8")

    # 8 exact FP32 CPU reference pairs (4 frames per pair: [obs_g, obs_w, goal_g, goal_w])
    ref_frames = []
    ref_samples = []
    rng_ref = np.random.default_rng(12345)
    with torch.no_grad():
        for k_i, t in enumerate(tasks_clean[:4] + tasks_drood[:4]):
            _, g, w, gg, gw = srv.reset(t["pose"], domain_rand=t["domain_rand"], dr_seed=t["dr_seed"], size=128)
            ref_frames.extend([g, w, gg, gw])
            prev_raw = np.zeros(6, dtype=np.float32) if (k_i % 2 == 0) else rng_ref.uniform(-0.8, 0.8, size=6).astype(np.float32)
            prev_t = torch.from_numpy((prev_raw - ACT_MEAN) / ACT_STD).unsqueeze(0)

            def enc1(im):
                x = normalize_clip_tensor(torch.from_numpy(im).permute(2, 0, 1).float().div_(255.0)).unsqueeze(0)
                c = wm_cpu.encoder(x, return_tokens="cls", pool=1)
                return c, wm_cpu.projector(c)

            cg_o, zg_o = enc1(g); cw_o, zw_o = enc1(w)
            cg_g, zg_g = enc1(gg); cw_g, zw_g = enc1(gw)
            cls_o = torch.cat([cg_o, cw_o], dim=-1)
            cls_g = torch.cat([cg_g, cw_g], dim=-1)
            z_o = torch.cat([zg_o, zw_o], dim=-1)
            z_g = torch.cat([zg_g, zw_g], dim=-1)
            mean_norm, _ = actor_cpu(z_o, goal_intent(z_o, z_g, "goal_displacement", 1.0), wm_cpu.encode_actions(prev_t))
            act_raw = np.clip(mean_norm[0].numpy() * ACT_STD + ACT_MEAN, -1.0, 1.0)
            ref_samples.append({
                "id": t["id"],
                "domain_rand": t["domain_rand"],
                "prev_action_raw": [float(v) for v in prev_raw],
                "cls_obs": [float(v) for v in cls_o[0].numpy()],
                "cls_goal": [float(v) for v in cls_g[0].numpy()],
                "z_obs": [float(v) for v in z_o[0].numpy()],
                "z_goal": [float(v) for v in z_g[0].numpy()],
                "action_mean_norm": [float(v) for v in mean_norm[0].numpy()],
                "action_raw": [float(v) for v in act_raw],
            })
    srv.close()

    np.stack(ref_frames, axis=0).astype(np.uint8).tofile(export_dir / "reference_6dof.bin")
    (export_dir / "reference_6dof.json").write_text(json.dumps({"model_name": "dock6d_wrist_2v_intact", "img_size": 128, "num_pairs": len(ref_samples), "samples": ref_samples}, indent=2) + "\n")
    (export_dir / "tasks_clean_30.json").write_text(json.dumps(tasks_clean, indent=2) + "\n")
    (export_dir / "tasks_drood_30.json").write_text(json.dumps(tasks_drood, indent=2) + "\n")

    results = {
        "hardware": {"gpu_name": gpu_name, "cpus": os.cpu_count()},
        "stage1_distill": {
            "model": "12L ViT-Tiny (p=16, 128px, 5.50M enc / 7.91M WM) — 100% SSL Frozen-DINOv2 CLS+Patch Distill + LeVJEPA 1.6 Dual-View",
            "steps": total_steps,
            "fresh_frames": total_steps * batch_size * clip_steps * 2,
            "rust_stream_avg_fps": round(stream_fps_mean, 1),
            "elapsed_sec": stage1_sec,
            "curve": stage1_curve,
        },
        "stage2_causal_ab_showdown": showdown,
        "stage3_dual_intact": {
            "demo_episodes": N_demo,
            "intact_params": intact_params,
            "intact_best_val_goal_mae": round(best_val_mae, 4),
            "intact_train_sec": intact_train_sec,
            "clean": ctrl_clean,
            "dr_ood": ctrl_drood,
            "dinov2_2v_clean": ctrl_d2_clean,
            "dinov2_2v_drood": ctrl_d2_drood,
            "dinov2_2v_best_val_mae": round(best_d2_mae, 4),
        },
        "total_pipeline_sec": round(time.perf_counter() - t_all, 1),
    }
    (Path("/vol") / "results_wrist.json").write_text(json.dumps(results, indent=2) + "\n")
    tar_path = Path("/vol") / "dock6d_wrist_export.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tar:
        tar.add(export_dir, arcname="dock6d_wrist_export")
    vol.commit()
    return {
        "total_pipeline_sec": results["total_pipeline_sec"],
        "stage1_final": stage1_curve[-1],
        "clean_forma_2v": {k: v for k, v in ctrl_clean.items() if k != "tasks"},
        "drood_forma_2v": {k: v for k, v in ctrl_drood.items() if k != "tasks"},
        "clean_dinov2_2v": {k: v for k, v in ctrl_d2_clean.items() if k != "tasks"},
        "drood_dinov2_2v": {k: v for k, v in ctrl_d2_drood.items() if k != "tasks"},
    }


@app.local_entrypoint()
def main():
    summary = run_dock6d_wrist_pipeline.remote()
    print("\nModal Wrist A/B Summary:", json.dumps(summary, indent=2), flush=True)
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    (EXP_DIR / "results_wrist.json").write_bytes(b"".join(vol.read_file("results_wrist.json")))
    tar_local = EXP_DIR / "dock6d_wrist_export.tar.gz"
    with open(tar_local, "wb") as f:
        for chunk in vol.read_file("dock6d_wrist_export.tar.gz"):
            f.write(chunk)
    export_local = EXP_DIR / "dock6d_wrist_export"
    if export_local.exists():
        shutil.rmtree(export_local)
    with tarfile.open(tar_local, "r:gz") as tar:
        tar.extractall(EXP_DIR)
    tar_local.unlink(missing_ok=True)
    print(f"Downloaded results_wrist.json + {export_local} cleanly!", flush=True)
