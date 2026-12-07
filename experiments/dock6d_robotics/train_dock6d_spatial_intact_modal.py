"""Spatial 2x2 Wrist-Token INTACT 6-DoF Control & Pure-SSL Spatial-Contrast Distillation:
  - Stage 1: Warm-start 5.5M 12L ViT-Tiny from `dock6d_wrist_export/model.safetensors` and run
             500 steps (128,000 fresh dual-view DR frames) of 100% pure-SSL Spatial-Contrast +
             2x2 Quadrant Distillation from Frozen DINOv2-Small (zero ground-truth state labels!).
  - Stage 2: Verify Spatial 2x2 probe lift on the exact same 60 Clean + 60 Unseen DR-OOD episodes
             (500-resample episode-clustered paired bootstrap).
  - Stage 3: Controlled A/B of Spatial 2x2 `INTACT` (`[CLS_g, Q_g(2x2), CLS_w, Q_w(2x2)] = 10*D`)
             vs. prior CLS-only `INTACT`, both BC-only (720 demos incl. near-socket alignment) and
             +1-Round On-Policy DAgger (240 rollouts on disjoint training seeds), evaluated strictly
             pixel-only on the exact same 30 Clean + 30 Unseen DR-OOD cross-barrier 6-DoF tasks
             for BOTH `Frozen DINOv2-Small (22.1M)` AND `Forma-JEPA 5.5M (12L ViT-Tiny)`.
  - Stage 4: Export `#98` `safetensors` bundle (`dock6d_spatial_export/`, `feature_mode="spatial_2x2"`)
             + 8 exact FP32 CPU reference pairs for Zero-Python Pure-Rust `forma-jepa-rt`.

Run via:
  /Library/Frameworks/Python.framework/Versions/3.13/bin/modal run \
    experiments/cleanjepa/dock6d_robotics/train_dock6d_spatial_intact_modal.py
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

APP_NAME = "forma-dock6d-spatial-intact"
app = modal.App(APP_NAME)
vol = modal.Volume.from_name("forma-dock6d-outputs", create_if_missing=True)

# Reuse exact same image definition as train_dock6d_wrist_modal.py for 100% cache hit!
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
def run_spatial_intact_pipeline() -> dict[str, Any]:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from safetensors.torch import load_file, save_file
    from scipy.spatial.transform import Rotation
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.metrics import accuracy_score, f1_score, r2_score
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler

    for p in ("/workspace/CleanJepa", "/workspace", "/workspace/experiments/cleanjepa/colab_scale_exp4"):
        if p not in sys.path:
            sys.path.insert(0, p)

    from cleanjepa import SIGReg, ViTEncoder, latent_diagnostics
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
    print(f"=== dock3d-6dof Spatial 2x2 Wrist-Token INTACT Pipeline on {gpu_name} ===", flush=True)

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

    def pool_spatial_2x2(cls_t: torch.Tensor, pat: torch.Tensor, grid: int) -> torch.Tensor:
        """Canonical zero-param spatial 2x2 pooling: [CLS, Q00, Q01, Q10, Q11] -> (B, 5*D).
        Matches pure-Rust `FormaJepaModel::encode_spatial_2x2` identically to ~1e-6 FP32.
        """
        B, _, D = pat.shape
        blk = grid // 2
        q = pat.reshape(B, 2, blk, 2, blk, D).mean(dim=(2, 4)).reshape(B, 4 * D)
        return torch.cat([cls_t, q], dim=-1)

    def gen_dock6d_dual(episodes: int, steps: int, size: int, seed: int, dr: str) -> dict[str, Any]:
        tmp_dir = Path(tempfile.mkdtemp(prefix=f"dock6d_sp_{dr}_{seed}_"))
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
            seed_base: int = 410_000,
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
            rng = np.random.default_rng(self.seed_base + 777)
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

    def batch_hue_aug_gpu(px_01: torch.Tensor, prob: float = 0.65) -> torch.Tensor:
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

    t_all = time.perf_counter()

    # Load Frozen DINOv2-Small (22.06M @ 224px)
    dinov2 = torch.hub.load(
        "facebookresearch/dinov2:7764ea0f912e53c92e82eb78a2a1631e92725fc8",
        "dinov2_vits14",
        verbose=False,
    ).to(device).eval()
    for p in dinov2.parameters():
        p.requires_grad_(False)

    @torch.no_grad()
    def dinov2_cls_patch8_quad(px_01_bchw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = F.interpolate(px_01_bchw, size=(224, 224), mode="bilinear", align_corners=False)
        x = normalize_clip_tensor(x)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = dinov2.forward_features(x)
            cls_t = out["x_norm_clstoken"].float()
            pat16 = out["x_norm_patchtokens"].float()  # (B, 256, 384)
        B, _, D_t = pat16.shape
        pat8 = pat16.reshape(B, 8, 2, 8, 2, D_t).mean(dim=(2, 4)).reshape(B, 64, D_t)
        quad2 = pat16.reshape(B, 2, 8, 2, 8, D_t).mean(dim=(2, 4)).reshape(B, 4, D_t)
        return cls_t, pat8, quad2

    # =======================================================================
    # STAGE 1: Warm-Start 5.5M 12L ViT-Tiny + Spatial-Contrast & 2x2 Quadrant SSL Distillation
    # =======================================================================
    print("\n=== STAGE 1: Spatial-Contrast + 2x2 Quadrant SSL Distillation (Warm-Start) ===", flush=True)
    mp = MODEL_PRESETS["vit-tiny"]  # 12L ViT-Tiny, 128px, p=16 -> 8x8 patches, D=192
    D_s, D_t = mp.embed_dim, 384
    history_size = 3
    seed = 42
    torch.manual_seed(seed)
    np.random.seed(seed)

    wm = build_scaled_world_model(action_dim=6, mp=mp, history_size=history_size, seed=seed).to(device)
    prior_tar = Path("/vol/dock6d_wrist_export.tar.gz")
    warm_started = False
    if prior_tar.exists():
        tmp_ext = Path(tempfile.mkdtemp(prefix="warm_start_"))
        try:
            with tarfile.open(prior_tar, "r:gz") as tar:
                tar.extractall(tmp_ext)
            st_path = tmp_ext / "dock6d_wrist_export" / "model.safetensors"
            if st_path.exists():
                sd = load_file(str(st_path))
                missing, unexpected = wm.load_state_dict(sd, strict=False)
                warm_started = True
                print(f"Warm-started wm from {prior_tar} (missing={len(missing)}, unexpected={len(unexpected)})", flush=True)
        finally:
            shutil.rmtree(tmp_ext, ignore_errors=True)

    cls_proj = torch.nn.Linear(D_s, D_t).to(device)
    pat_proj = torch.nn.Linear(D_s, D_t).to(device)
    quad_proj = torch.nn.Linear(D_s, D_t).to(device)
    sigreg = SIGReg(num_proj=512).to(device)

    total_steps = 500
    batch_size = 32
    clip_steps = 4
    eval_every = 125

    muon_params, adam_params = [], []
    for name, p in wm.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("predictor.") and p.ndim == 2 and "norm" not in name and "pos" not in name:
            muon_params.append(p)
        else:
            adam_params.append(p)
    adam_params += list(cls_proj.parameters()) + list(pat_proj.parameters()) + list(quad_proj.parameters())
    opt_muon = Muon(muon_params, lr=4.0e-3, momentum=0.95, weight_decay=1e-4)
    opt_adam = torch.optim.AdamW(adam_params, lr=6.0e-4, weight_decay=1e-4)
    optimizers = [opt_muon, opt_adam]
    lr_fn = make_warmup_cosine_lambda(30, total_steps)
    schedulers = [torch.optim.lr_scheduler.LambdaLR(o, lr_lambda=lr_fn) for o in optimizers]

    val_d = gen_dock6d_dual(episodes=24, steps=4, size=128, seed=710_042, dr="dr")
    val_g_01 = torch.from_numpy(val_d["pixels"].reshape(-1, 128, 128, 3)).permute(0, 3, 1, 2).float().div_(255.0).to(device)
    val_w_01 = torch.from_numpy(val_d["wrist_pixels"].reshape(-1, 128, 128, 3)).permute(0, 3, 1, 2).float().div_(255.0).to(device)
    with torch.no_grad():
        vt_cg, vt_pg, vt_qg = dinov2_cls_patch8_quad(val_g_01)
        vt_cw, vt_pw, vt_qw = dinov2_cls_patch8_quad(val_w_01)
        vt_pg_c = vt_pg - vt_pg.mean(dim=1, keepdim=True)
        vt_pw_c = vt_pw - vt_pw.mean(dim=1, keepdim=True)

    @torch.no_grad()
    def eval_s1_snap() -> dict[str, float]:
        with eval_mode(wm):
            cls_proj.eval(); pat_proj.eval(); quad_proj.eval()
            tg = wm.encoder(normalize_clip_tensor(val_g_01), return_tokens="all", pool=1)
            tw = wm.encoder(normalize_clip_tensor(val_w_01), return_tokens="all", pool=1)
            pg, pw = pat_proj(tg[:, 1:]), pat_proj(tw[:, 1:])
            pg_c = pg - pg.mean(dim=1, keepdim=True)
            pw_c = pw - pw.mean(dim=1, keepdim=True)
            qg = quad_proj(tg[:, 1:].reshape(-1, 2, 4, 2, 4, D_s).mean(dim=(2, 4)).reshape(-1, 4, D_s))
            qw = quad_proj(tw[:, 1:].reshape(-1, 2, 4, 2, 4, D_s).mean(dim=(2, 4)).reshape(-1, 4, D_s))
            cls_cos = 0.5 * (
                F.cosine_similarity(cls_proj(tg[:, 0]), vt_cg, dim=-1).mean().item()
                + F.cosine_similarity(cls_proj(tw[:, 0]), vt_cw, dim=-1).mean().item()
            )
            pat_cent_cos = 0.5 * (
                F.cosine_similarity(pg_c, vt_pg_c, dim=-1).mean().item()
                + F.cosine_similarity(pw_c, vt_pw_c, dim=-1).mean().item()
            )
            quad_w_cos = F.cosine_similarity(qw, vt_qw, dim=-1).mean().item()
            _, coh = compute_patch_pca_coherence_device(
                wm, val_d["wrist_pixels"].reshape(-1, 128, 128, 3)[:48], device=device, batch_size=32, amp_dtype=None
            )
        return {
            "val_cls_cos": round(cls_cos, 4),
            "val_pat_centered_cos": round(pat_cent_cos, 4),
            "val_wrist_quad_cos": round(quad_w_cos, 4),
            "wrist_patch_coh": round(float(coh), 4),
        }

    t_s1 = time.perf_counter()
    stage1_curve = [{"step": 0, **eval_s1_snap()}]
    print(f"[Step   0] {stage1_curve[0]}", flush=True)

    with AsyncFreshDualDock6dStream(
        img_size=128, clip_steps=clip_steps, steps_per_ep=12, chunk_episodes=96, seed_base=410_000, domain_rand="dr"
    ) as stream:
        wm.train(); cls_proj.train(); pat_proj.train(); quad_proj.train()
        for step in range(1, total_steps + 1):
            xg_01, xw_01, act = stream.next_batch(batch_size)
            xg_01 = xg_01.to(device, non_blocking=True)
            xw_01 = xw_01.to(device, non_blocking=True)
            act = act.to(device, non_blocking=True)
            B, T = xg_01.shape[:2]
            N_v = B * T

            both_01 = batch_hue_aug_gpu(
                torch.cat([xg_01.reshape(N_v, 3, 128, 128), xw_01.reshape(N_v, 3, 128, 128)], dim=0),
                prob=0.65,
            )
            with torch.no_grad():
                t_cls, t_pat, t_quad = dinov2_cls_patch8_quad(both_01)
                t_pat_c = t_pat - t_pat.mean(dim=1, keepdim=True)
                t_quad_c = t_quad - t_quad.mean(dim=1, keepdim=True)

            both_norm = normalize_clip_tensor(both_01)
            for o in optimizers:
                o.zero_grad(set_to_none=True)

            toks = wm.encoder(both_norm, return_tokens="all", pool=1)
            s_cls = toks[:, 0]
            s_pat = toks[:, 1:]
            s_quad = s_pat.reshape(2 * N_v, 2, 4, 2, 4, D_s).mean(dim=(2, 4)).reshape(2 * N_v, 4, D_s)

            p_cls = cls_proj(s_cls)
            p_pat = pat_proj(s_pat)
            p_quad = quad_proj(s_quad)
            p_pat_c = p_pat - p_pat.mean(dim=1, keepdim=True)
            p_quad_c = p_quad - p_quad.mean(dim=1, keepdim=True)

            # Weight wrist view 1.5x so wrist SO(3) spatial geometry gets priority!
            vw = torch.cat([torch.ones(N_v, device=device), torch.full((N_v,), 1.5, device=device)], dim=0)

            l_cls = ((1.0 - F.cosine_similarity(p_cls, t_cls, dim=-1)) * vw).mean()
            l_pat_raw = ((1.0 - F.cosine_similarity(p_pat, t_pat, dim=-1)).mean(dim=1) * vw).mean()
            l_pat_cent = (
                ((1.0 - F.cosine_similarity(p_pat_c, t_pat_c, dim=-1)).mean(dim=1) * vw).mean()
                + 0.5 * F.smooth_l1_loss(F.normalize(p_pat_c, dim=-1), F.normalize(t_pat_c, dim=-1))
            )
            l_quad = (
                ((1.0 - F.cosine_similarity(p_quad, t_quad, dim=-1)).mean(dim=1) * vw).mean()
                + ((1.0 - F.cosine_similarity(p_quad_c, t_quad_c, dim=-1)).mean(dim=1) * vw).mean()
                + 0.5 * F.smooth_l1_loss(F.normalize(p_quad_c, dim=-1), F.normalize(t_quad_c, dim=-1))
            )

            z_all = wm.projector(s_cls)
            z_g = z_all[:N_v].reshape(B, T, D_s)
            z_w = z_all[N_v:].reshape(B, T, D_s)
            act_emb = wm.encode_actions(act)
            l_pred = 0.5 * (
                F.mse_loss(wm.predict(z_g[:, :history_size], act_emb[:, :history_size]), z_g[:, 1 : history_size + 1].detach())
                + F.mse_loss(wm.predict(z_w[:, :history_size], act_emb[:, :history_size]), z_w[:, 1 : history_size + 1].detach())
            )
            r_g, r_w = sigreg(z_g), sigreg(z_w)
            l_reg = 0.5 * ((r_g[0] if isinstance(r_g, tuple) else r_g) + (r_w[0] if isinstance(r_w, tuple) else r_w))

            loss = 0.8 * l_cls + 0.6 * l_pat_raw + 1.5 * l_pat_cent + 1.5 * l_quad + 0.2 * l_pred + 0.06 * l_reg
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(wm.parameters()) + list(cls_proj.parameters()) + list(pat_proj.parameters()) + list(quad_proj.parameters()),
                2.0,
            )
            for o in optimizers:
                o.step()
            for sc in schedulers:
                sc.step()

            if step % eval_every == 0 or step == total_steps:
                snap = eval_s1_snap()
                row = {"step": step, "loss": round(float(loss.detach()), 4), "elapsed_sec": round(time.perf_counter() - t_s1, 1), **snap}
                stage1_curve.append(row)
                print(
                    f"[Step {step:3d}/{total_steps}] loss={row['loss']:.4f} cls={row['val_cls_cos']:.4f} "
                    f"pat_cent={row['val_pat_centered_cos']:.4f} quad_w={row['val_wrist_quad_cos']:.4f} coh={row['wrist_patch_coh']:+.3f} [{row['elapsed_sec']:.0f}s]",
                    flush=True,
                )
                wm.train(); cls_proj.train(); pat_proj.train(); quad_proj.train()

    del cls_proj, pat_proj, quad_proj
    stage1_sec = round(time.perf_counter() - t_s1, 1)
    wm.eval()
    print(f"Stage 1 spatial-contrast distillation done in {stage1_sec:.1f}s", flush=True)

    # =======================================================================
    # STAGE 2: Verify Spatial 2x2 Probe Improvement on Same 60 Clean + 60 DR-OOD Episodes
    # =======================================================================
    print("\n=== STAGE 2: Spatial-Contrast Distilled 5.5M Probe Verification ===", flush=True)
    tr_split = gen_dock6d_dual(episodes=160, steps=20, size=128, seed=810_000, dr="dr")
    te_clean = gen_dock6d_dual(episodes=60, steps=20, size=128, seed=820_000, dr="clean")
    te_drood = gen_dock6d_dual(episodes=60, steps=20, size=128, seed=830_000, dr="dr_ood")

    @torch.no_grad()
    def extract_vit_spatial_dual(enc: ViTEncoder, sp: dict[str, Any], bs: int = 128) -> np.ndarray:
        fg = sp["pixels"].reshape(-1, 128, 128, 3)
        fw = sp["wrist_pixels"].reshape(-1, 128, 128, 3)
        outs = []
        enc.eval()
        for i in range(0, len(fg), bs):
            xg = normalize_clip_tensor(torch.from_numpy(np.ascontiguousarray(fg[i : i + bs])).permute(0, 3, 1, 2).float().div_(255.0)).to(device)
            xw = normalize_clip_tensor(torch.from_numpy(np.ascontiguousarray(fw[i : i + bs])).permute(0, 3, 1, 2).float().div_(255.0)).to(device)
            tg = enc(xg, return_tokens="all", pool=1)
            tw = enc(xw, return_tokens="all", pool=1)
            sg = pool_spatial_2x2(tg[:, 0], tg[:, 1:], grid=8)
            sw = pool_spatial_2x2(tw[:, 0], tw[:, 1:], grid=8)
            outs.append(torch.cat([sg, sw], dim=-1).cpu().numpy())
        return np.concatenate(outs, axis=0).astype(np.float32)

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

    def fit_cv_ridge(X_tr: np.ndarray, y: np.ndarray, groups: np.ndarray, alphas=(10.0, 100.0, 1000.0)):
        gkf = GroupKFold(n_splits=5)
        best_a, best_s = alphas[0], -1e9
        for a in alphas:
            sc = [r2_score(y[vi], Ridge(alpha=a).fit(X_tr[ti], y[ti]).predict(X_tr[vi]), multioutput="uniform_average") for ti, vi in gkf.split(X_tr, y, groups)]
            if float(np.mean(sc)) > best_s:
                best_s, best_a = float(np.mean(sc)), a
        return Ridge(alpha=best_a).fit(X_tr, y)

    def fit_cv_logreg(X_tr: np.ndarray, y: np.ndarray, groups: np.ndarray, cs=(0.03, 0.1, 0.3)):
        gkf = GroupKFold(n_splits=5)
        best_c, best_s = cs[0], -1e9
        for c in cs:
            sc = [f1_score(y[vi], LogisticRegression(C=c, max_iter=500, class_weight="balanced").fit(X_tr[ti], y[ti]).predict(X_tr[vi]), average="macro", zero_division=0) for ti, vi in gkf.split(X_tr, y, groups)]
            if float(np.mean(sc)) > best_s:
                best_s, best_c = float(np.mean(sc)), c
        return LogisticRegression(C=best_c, max_iter=800, class_weight="balanced").fit(X_tr, y)

    y_tr, y_cl, y_od = flatten_targets(tr_split), flatten_targets(te_clean), flatten_targets(te_drood)
    X_tr_raw = extract_vit_spatial_dual(wm.encoder, tr_split)
    X_cl_raw = extract_vit_spatial_dual(wm.encoder, te_clean)
    X_od_raw = extract_vit_spatial_dual(wm.encoder, te_drood)
    sc = StandardScaler().fit(X_tr_raw)
    X_tr_s, X_cl_s, X_od_s = sc.transform(X_tr_raw), sc.transform(X_cl_raw), sc.transform(X_od_raw)

    r_xyz = fit_cv_ridge(X_tr_s, y_tr["xyz"], y_tr["ep_ids"])
    r_sc6 = fit_cv_ridge(X_tr_s, y_tr["sc6"], y_tr["ep_ids"])
    r_sclr = fit_cv_ridge(X_tr_s, y_tr["sock_clr"], y_tr["ep_ids"])
    r_oclr = fit_cv_ridge(X_tr_s, y_tr["obs_clr"], y_tr["ep_ids"])
    c_cnt = fit_cv_logreg(X_tr_s, y_tr["sock_contact"], y_tr["ep_ids"])

    probe_summary: dict[str, Any] = {}
    for sname, X_ev, y_ev in (("clean", X_cl_s, y_cl), ("dr_ood", X_od_s, y_od)):
        p_xyz, p_sc6, p_sclr, p_oclr, p_cnt = r_xyz.predict(X_ev), r_sc6.predict(X_ev), r_sclr.predict(X_ev), r_oclr.predict(X_ev), c_cnt.predict(X_ev)
        probe_summary[sname] = {
            "pos_r2": round(float(r2_score(y_ev["xyz"], p_xyz, multioutput="uniform_average")), 4),
            "pos_err": round(float(np.linalg.norm(y_ev["xyz"] - p_xyz, axis=1).mean()), 4),
            "rot_6d_r2": round(float(r2_score(y_ev["sc6"], p_sc6, multioutput="uniform_average")), 4),
            "rot_err_deg": round(float(so3_error_deg_batch(y_ev["sc6"], p_sc6).mean()), 2),
            "sock_clr_r2": round(float(r2_score(y_ev["sock_clr"], p_sclr)), 4),
            "obs_clr_r2": round(float(r2_score(y_ev["obs_clr"], p_oclr)), 4),
            "contact_acc": round(float(accuracy_score(y_ev["sock_contact"], p_cnt)), 4),
            "contact_f1": round(float(f1_score(y_ev["sock_contact"], p_cnt, average="macro", zero_division=0)), 4),
        }
        print(f"  [Forma-JEPA 5.5M Spatial-Contrast 2x2 | {sname.upper()}] {probe_summary[sname]}", flush=True)

    del tr_split, te_clean, te_drood, X_tr_raw, X_cl_raw, X_od_raw, X_tr_s, X_cl_s, X_od_s

    # =======================================================================
    # STAGE 3: Spatial 2x2 Wrist-Token INTACT + 1-Round On-Policy DAgger
    #          (BOTH Frozen DINOv2-Small AND Forma-JEPA 5.5M, exact same 60 tasks!)
    # =======================================================================
    print("\n=== STAGE 3: Spatial 2x2 Wrist-Token INTACT (BC -> +1-Round DAgger) ===", flush=True)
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
    def encode_forma_spatial_2x2(g_list: list[np.ndarray], w_list: list[np.ndarray], bs: int = 128) -> torch.Tensor:
        """[CLS_g, Q_g(2x2), CLS_w, Q_w(2x2)] -> (N, 10 * 192 = 1920) in FP32."""
        ag = np.stack(g_list, axis=0)
        aw = np.stack(w_list, axis=0)
        zs = []
        with eval_mode(wm):
            for i in range(0, len(ag), bs):
                xg = normalize_clip_tensor(torch.from_numpy(np.ascontiguousarray(ag[i : i + bs])).permute(0, 3, 1, 2).float().div_(255.0)).to(device)
                xw = normalize_clip_tensor(torch.from_numpy(np.ascontiguousarray(aw[i : i + bs])).permute(0, 3, 1, 2).float().div_(255.0)).to(device)
                tg = wm.encoder(xg, return_tokens="all", pool=1)
                tw = wm.encoder(xw, return_tokens="all", pool=1)
                sg = pool_spatial_2x2(tg[:, 0], tg[:, 1:], grid=8)
                sw = pool_spatial_2x2(tw[:, 0], tw[:, 1:], grid=8)
                zs.append(torch.cat([sg, sw], dim=-1).float().cpu())
        return torch.cat(zs, dim=0)

    @torch.no_grad()
    def encode_dinov2_spatial_2x2(g_list: list[np.ndarray], w_list: list[np.ndarray], bs: int = 64) -> torch.Tensor:
        """[CLS_g, Q_g(2x2), CLS_w, Q_w(2x2)] -> (N, 10 * 384 = 3840) in FP32."""
        ag = np.stack(g_list, axis=0)
        aw = np.stack(w_list, axis=0)
        zs = []
        for i in range(0, len(ag), bs):
            xg = normalize_clip_tensor(F.interpolate(torch.from_numpy(np.ascontiguousarray(ag[i : i + bs])).permute(0, 3, 1, 2).float().div_(255.0).to(device), size=(224, 224), mode="bilinear", align_corners=False))
            xw = normalize_clip_tensor(F.interpolate(torch.from_numpy(np.ascontiguousarray(aw[i : i + bs])).permute(0, 3, 1, 2).float().div_(255.0).to(device), size=(224, 224), mode="bilinear", align_corners=False))
            with torch.amp.autocast("cuda", dtype=torch.float16):
                og = dinov2.forward_features(xg)
                ow = dinov2.forward_features(xw)
                sg = pool_spatial_2x2(og["x_norm_clstoken"].float(), og["x_norm_patchtokens"].float(), grid=16)
                sw = pool_spatial_2x2(ow["x_norm_clstoken"].float(), ow["x_norm_patchtokens"].float(), grid=16)
            zs.append(torch.cat([sg, sw], dim=-1).float().cpu())
        return torch.cat(zs, dim=0)

    srv = Dock6dDualServer()

    # Exact same 30 Clean + 30 Unseen DR-OOD cross-barrier 6-DoF test tasks (seed=202601/202602)!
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

    # Collect 720 BC demos: 480 cross-barrier + 240 randomized near-socket 6-DoF keyhole alignment starts!
    rng_demo = np.random.default_rng(7777)
    demo_horizon = 28
    target_demos = 720
    fj_z_eps, fj_zg_eps = [], []
    d2_z_eps, d2_zg_eps = [], []
    a_norm_eps = []
    g_buf, w_buf, gg_buf, gw_buf = [], [], [], []
    attempts = 0
    t_demo = time.perf_counter()

    while len(a_norm_eps) < target_demos and attempts < target_demos * 8:
        attempts += 1
        ep_i = len(a_norm_eps)
        if ep_i < 480:
            # Cross-barrier starts (identical distribution to prior run)
            pose0 = np.array([
                rng_demo.uniform(-1.12, -0.50),
                rng_demo.uniform(-0.78, 0.78),
                rng_demo.uniform(0.32, 0.80),
                rng_demo.uniform(-math.radians(36.0), math.radians(36.0)),
                rng_demo.uniform(-math.radians(36.0), math.radians(36.0)),
                rng_demo.uniform(-math.radians(95.0), math.radians(95.0)),
            ], dtype=np.float64)
        else:
            # Near-socket & above-socket 6-DoF keyhole alignment starts!
            pose0 = np.array([
                rng_demo.uniform(0.25, 1.25),
                rng_demo.uniform(-0.40, 1.00),
                rng_demo.uniform(0.50, 1.32),
                rng_demo.uniform(-math.radians(40.0), math.radians(40.0)),
                rng_demo.uniform(-math.radians(40.0), math.radians(40.0)),
                rng_demo.uniform(-math.radians(110.0), math.radians(110.0)),
            ], dtype=np.float64)

        dr_mode = "clean" if (ep_i % 6 == 0) else "dr"
        dr_seed = int(500_000 + attempts * 13)
        st, g0, w0, gg, gw = srv.reset(pose0, domain_rand=dr_mode, dr_seed=dr_seed, size=128)
        if int(round(st[15])) == 3 or float(st[13]) < 0.05:
            continue

        clear_z = float(rng_demo.uniform(1.18, 1.32))
        approach_z = float(rng_demo.uniform(0.74, 0.86))
        jitter_sd = float(rng_demo.uniform(0.02, 0.07)) if rng_demo.random() < 0.45 else 0.0
        ep_g, ep_w, ep_acts = [g0], [w0], []
        ep_bcol = 0
        for t in range(demo_horizon):
            a_exp = expert_6dof_action(st[:6], clear_z=clear_z, approach_z=approach_z)
            a_exec = np.clip(a_exp + rng_demo.normal(0.0, jitter_sd, size=6), -1.0, 1.0) if (jitter_sd > 0 and t < demo_horizon - 8 and float(st[13]) > 0.16) else a_exp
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

        if len(gg_buf) >= 32:
            fj_z_eps.append(encode_forma_spatial_2x2(g_buf, w_buf).reshape(-1, demo_horizon + 1, 10 * D_s))
            fj_zg_eps.append(encode_forma_spatial_2x2(gg_buf, gw_buf))
            d2_z_eps.append(encode_dinov2_spatial_2x2(g_buf, w_buf).reshape(-1, demo_horizon + 1, 10 * D_t))
            d2_zg_eps.append(encode_dinov2_spatial_2x2(gg_buf, gw_buf))
            g_buf.clear(); w_buf.clear(); gg_buf.clear(); gw_buf.clear()

    if gg_buf:
        fj_z_eps.append(encode_forma_spatial_2x2(g_buf, w_buf).reshape(-1, demo_horizon + 1, 10 * D_s))
        fj_zg_eps.append(encode_forma_spatial_2x2(gg_buf, gw_buf))
        d2_z_eps.append(encode_dinov2_spatial_2x2(g_buf, w_buf).reshape(-1, demo_horizon + 1, 10 * D_t))
        d2_zg_eps.append(encode_dinov2_spatial_2x2(gg_buf, gw_buf))
        g_buf.clear(); w_buf.clear(); gg_buf.clear(); gw_buf.clear()

    fj_z_bc = torch.cat(fj_z_eps, dim=0)
    fj_zg_bc = torch.cat(fj_zg_eps, dim=0)
    d2_z_bc = torch.cat(d2_z_eps, dim=0)
    d2_zg_bc = torch.cat(d2_zg_eps, dim=0)
    a_norm_bc = torch.stack(a_norm_eps, dim=0)
    print(f"Collected & encoded {len(a_norm_bc)} Spatial 2x2 BC demos ({len(a_norm_bc)*demo_horizon:,} transitions) in {time.perf_counter()-t_demo:.1f}s", flush=True)

    for p in wm.parameters():
        p.requires_grad_(False)
    wm.eval()

    def train_spatial_actor(
        z_all: torch.Tensor,
        zg_all: torch.Tensor,
        a_all: torch.Tensor,
        embed_dim: int,
        epochs: int = 220,
        bs: int = 64,
        init_sd: dict[str, torch.Tensor] | None = None,
        lr: float = 1.2e-3,
        tag: str = "actor",
    ) -> tuple[IntentActionActor, float]:
        torch.manual_seed(42)
        act_net = IntentActionActor(
            embed_dim=embed_dim,
            action_emb_dim=D_s,
            action_dim=6,
            hidden_dim=512,
            depth=3,
            dropout=0.05,
        ).to(device)
        if init_sd is not None:
            act_net.load_state_dict(init_sd)
        prev_all = torch.cat([torch.zeros(z_all.size(0), 1, 6), a_all[:, :-1]], dim=1)
        n_val = 40
        z_tr, z_va = z_all[:-n_val].to(device), z_all[-n_val:].to(device)
        zg_tr, zg_va = zg_all[:-n_val].to(device), zg_all[-n_val:].to(device)
        a_tr, a_va = a_all[:-n_val].to(device), a_all[-n_val:].to(device)
        p_tr, p_va = prev_all[:-n_val].to(device), prev_all[-n_val:].to(device)

        opt = torch.optim.AdamW(act_net.parameters(), lr=lr, weight_decay=2e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
        best_mae = float("inf")
        best_sd = copy.deepcopy(act_net.state_dict())

        for ep in range(1, epochs + 1):
            act_net.train()
            perm = torch.randperm(z_tr.size(0), device=device)
            for i in range(0, z_tr.size(0), bs):
                idx = perm[i : i + bs]
                zb = z_tr[idx] + 0.015 * torch.randn_like(z_tr[idx])
                zgb = zg_tr[idx] + 0.015 * torch.randn_like(zg_tr[idx])
                ab, pb = a_tr[idx], p_tr[idx]
                zb_in = torch.cat([zb[:, :-1], zgb.unsqueeze(1)], dim=1) if ((i // bs) % 2 == 0) else zb
                l_f, _ = intent_action_loss(act_net, wm.encode_actions, zb_in, pb, ab, local_weight=0.10, goal_weight=0.90, mode="goal_displacement")
                w_len = int(torch.randint(4, demo_horizon + 1, (1,)).item())
                start = int(torch.randint(0, demo_horizon - w_len + 1, (1,)).item())
                l_s, _ = intent_action_loss(act_net, wm.encode_actions, zb[:, start : start + w_len + 1], pb[:, start : start + w_len], ab[:, start : start + w_len], local_weight=0.35, goal_weight=0.65, mode="goal_displacement")
                loss = l_f + 0.25 * l_s
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(act_net.parameters(), 5.0)
                opt.step()
            sch.step()
            if ep % 55 == 0 or ep == epochs:
                act_net.eval()
                with torch.no_grad():
                    zb_vg = torch.cat([z_va[:, :-1], zg_va.unsqueeze(1)], dim=1)
                    _, st_v = intent_action_loss(act_net, wm.encode_actions, zb_vg, p_va, a_va, local_weight=0.10, goal_weight=0.90, mode="goal_displacement")
                vm = float(st_v["intact_goal_mae"].item())
                if vm < best_mae:
                    best_mae = vm
                    best_sd = copy.deepcopy(act_net.state_dict())
                print(f"  [{tag} ep {ep:3d}/{epochs}] val_goal_mae={vm:.4f}", flush=True)
        act_net.load_state_dict(best_sd)
        act_net.eval()
        return act_net, round(best_mae, 4)

    @torch.no_grad()
    def eval_spatial_actor(act_net: IntentActionActor, encode_fn, tasks: list[dict[str, Any]], label: str) -> dict[str, Any]:
        task_rows, step_ms = [], []
        t0 = time.perf_counter()
        for t in tasks:
            st, g, w, gg, gw = srv.reset(t["pose"], domain_rand=t["domain_rand"], dr_seed=t["dr_seed"], size=128)
            zg = encode_fn([gg], [gw]).to(device)
            prev_norm = torch.zeros(1, 6, device=device)
            bcols = 0
            for _ in range(t["horizon"]):
                ts = time.perf_counter()
                zo = encode_fn([g], [w]).to(device)
                mean_norm, _ = act_net(zo, goal_intent(zo, zg, "goal_displacement", 1.0), wm.encode_actions(prev_norm))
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
        out = {
            "policy": label,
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
        print(
            f"  [{label:34s}] seated={out['keyed_seated_rate']*100:5.1f}% | docked={out['docked_rate']*100:5.1f}% | "
            f"pos={out['final_pos_err_mean']:.3f} | SO3={out['final_rot_err_deg_mean']:5.1f}° | bar_col={out['barrier_collision_step_rate']*100:4.1f}%",
            flush=True,
        )
        return out

    @torch.no_grad()
    def collect_dagger_rollouts(act_net: IntentActionActor, encode_fn, embed_dim: int, n_rollouts: int = 240, seed_dag: int = 610_000) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """On-policy DAgger strictly on disjoint training dr/clean seeds (zero test-set leakage!)."""
        rng_d = np.random.default_rng(seed_dag)
        z_eps_d, zg_eps_d, a_eps_d = [], [], []
        gb, wb, ggb, gwb = [], [], [], []
        attempts_d = 0
        while len(a_eps_d) < n_rollouts and attempts_d < n_rollouts * 4:
            attempts_d += 1
            ep_i = len(a_eps_d)
            pose0 = np.array([
                rng_d.uniform(-1.10, -0.50),
                rng_d.uniform(-0.74, 0.74),
                rng_d.uniform(0.32, 0.78),
                rng_d.uniform(-math.radians(35.0), math.radians(35.0)),
                rng_d.uniform(-math.radians(35.0), math.radians(35.0)),
                rng_d.uniform(-math.radians(95.0), math.radians(95.0)),
            ], dtype=np.float64)
            dr_mode = "clean" if (ep_i % 6 == 0) else "dr"
            dr_seed = int(seed_dag + attempts_d * 19)
            st, g, w, gg, gw = srv.reset(pose0, domain_rand=dr_mode, dr_seed=dr_seed, size=128)
            if int(round(st[15])) == 3 or float(st[13]) < 0.06:
                continue
            zg = encode_fn([gg], [gw]).to(device)
            prev_norm = torch.zeros(1, 6, device=device)
            ep_g, ep_w, ep_exp_acts = [g], [w], []
            # Beta-mix: execute policy with prob 0.75 (safe from barrier), label EVERY state with expert_6dof_action!
            for _ in range(demo_horizon):
                a_exp = expert_6dof_action(st[:6], clear_z=1.24, approach_z=0.80)
                ep_exp_acts.append(a_exp.astype(np.float32))
                zo = encode_fn([g], [w]).to(device)
                mean_norm, _ = act_net(zo, goal_intent(zo, zg, "goal_displacement", 1.0), wm.encode_actions(prev_norm))
                a_pol = np.clip(mean_norm[0].cpu().numpy() * ACT_STD + ACT_MEAN, -1.0, 1.0)
                use_pol = (rng_d.random() < 0.75) and (float(st[13]) > 0.14)
                a_exec = a_pol if use_pol else a_exp
                prev_norm = torch.from_numpy(((a_exec - ACT_MEAN) / ACT_STD).astype(np.float32)).unsqueeze(0).to(device)
                st, _, g, w = srv.step(a_exec, size=128)
                ep_g.append(g)
                ep_w.append(w)
            gb.extend(ep_g); wb.extend(ep_w)
            ggb.append(gg); gwb.append(gw)
            a_eps_d.append(torch.from_numpy(((np.stack(ep_exp_acts, axis=0) - ACT_MEAN) / ACT_STD).astype(np.float32)))
            if len(ggb) >= 32:
                z_eps_d.append(encode_fn(gb, wb).reshape(-1, demo_horizon + 1, embed_dim))
                zg_eps_d.append(encode_fn(ggb, gwb))
                gb.clear(); wb.clear(); ggb.clear(); gwb.clear()
        if ggb:
            z_eps_d.append(encode_fn(gb, wb).reshape(-1, demo_horizon + 1, embed_dim))
            zg_eps_d.append(encode_fn(ggb, gwb))
        return torch.cat(z_eps_d, dim=0), torch.cat(zg_eps_d, dim=0), torch.stack(a_eps_d, dim=0)

    # --- A. Frozen DINOv2-Small Spatial 2x2 INTACT (BC -> +1-Round DAgger) ---
    actor_d2_bc, d2_bc_mae = train_spatial_actor(d2_z_bc, d2_zg_bc, a_norm_bc, embed_dim=10 * D_t, epochs=220, tag="DINOv2-2x2-BC")
    d2_bc_clean = eval_spatial_actor(actor_d2_bc, encode_dinov2_spatial_2x2, tasks_clean, "dinov2_spatial_2x2_bc_clean")
    d2_bc_drood = eval_spatial_actor(actor_d2_bc, encode_dinov2_spatial_2x2, tasks_drood, "dinov2_spatial_2x2_bc_drood")

    print("  Collecting 240 on-policy DAgger rollouts for DINOv2-Small Spatial 2x2...", flush=True)
    d2_z_dag, d2_zg_dag, d2_a_dag = collect_dagger_rollouts(actor_d2_bc, encode_dinov2_spatial_2x2, embed_dim=10 * D_t, n_rollouts=240, seed_dag=610_000)
    actor_d2_dag, d2_dag_mae = train_spatial_actor(
        torch.cat([d2_z_bc, d2_z_dag], dim=0),
        torch.cat([d2_zg_bc, d2_zg_dag], dim=0),
        torch.cat([a_norm_bc, d2_a_dag], dim=0),
        embed_dim=10 * D_t,
        epochs=165,
        init_sd=actor_d2_bc.state_dict(),
        lr=6.0e-4,
        tag="DINOv2-2x2-DAgger",
    )
    d2_dag_clean = eval_spatial_actor(actor_d2_dag, encode_dinov2_spatial_2x2, tasks_clean, "dinov2_spatial_2x2_dagger_clean")
    d2_dag_drood = eval_spatial_actor(actor_d2_dag, encode_dinov2_spatial_2x2, tasks_drood, "dinov2_spatial_2x2_dagger_drood")
    del d2_z_bc, d2_zg_bc, d2_z_dag, d2_zg_dag, d2_a_dag, actor_d2_bc, actor_d2_dag, dinov2
    torch.cuda.empty_cache()

    # --- B. Forma-JEPA 5.5M Spatial 2x2 INTACT (BC -> +1-Round DAgger -> Pure-Rust Export!) ---
    actor_fj_bc, fj_bc_mae = train_spatial_actor(fj_z_bc, fj_zg_bc, a_norm_bc, embed_dim=10 * D_s, epochs=220, tag="Forma-2x2-BC")
    fj_bc_clean = eval_spatial_actor(actor_fj_bc, encode_forma_spatial_2x2, tasks_clean, "forma_spatial_2x2_bc_clean")
    fj_bc_drood = eval_spatial_actor(actor_fj_bc, encode_forma_spatial_2x2, tasks_drood, "forma_spatial_2x2_bc_drood")

    print("  Collecting 240 on-policy DAgger rollouts for Forma-JEPA 5.5M Spatial 2x2...", flush=True)
    fj_z_dag, fj_zg_dag, fj_a_dag = collect_dagger_rollouts(actor_fj_bc, encode_forma_spatial_2x2, embed_dim=10 * D_s, n_rollouts=240, seed_dag=620_000)
    actor_fj_dag, fj_dag_mae = train_spatial_actor(
        torch.cat([fj_z_bc, fj_z_dag], dim=0),
        torch.cat([fj_zg_bc, fj_zg_dag], dim=0),
        torch.cat([a_norm_bc, fj_a_dag], dim=0),
        embed_dim=10 * D_s,
        epochs=165,
        init_sd=actor_fj_bc.state_dict(),
        lr=6.0e-4,
        tag="Forma-2x2-DAgger",
    )
    fj_dag_clean = eval_spatial_actor(actor_fj_dag, encode_forma_spatial_2x2, tasks_clean, "forma_spatial_2x2_dagger_clean")
    fj_dag_drood = eval_spatial_actor(actor_fj_dag, encode_forma_spatial_2x2, tasks_drood, "forma_spatial_2x2_dagger_drood")

    # Export whichever Forma-JEPA 5.5M actor scores highest on combined Clean+DR-OOD seated/docked/pos!
    score_bc = fj_bc_clean["keyed_seated_rate"] + fj_bc_drood["keyed_seated_rate"] + 0.5 * (fj_bc_clean["docked_rate"] + fj_bc_drood["docked_rate"]) - 0.1 * (fj_bc_clean["final_pos_err_mean"] + fj_bc_drood["final_pos_err_mean"])
    score_dag = fj_dag_clean["keyed_seated_rate"] + fj_dag_drood["keyed_seated_rate"] + 0.5 * (fj_dag_clean["docked_rate"] + fj_dag_drood["docked_rate"]) - 0.1 * (fj_dag_clean["final_pos_err_mean"] + fj_dag_drood["final_pos_err_mean"])
    export_actor = actor_fj_dag if score_dag >= score_bc else actor_fj_bc
    export_tag = "forma_spatial_2x2_dagger" if score_dag >= score_bc else "forma_spatial_2x2_bc"
    print(f"Selected {export_tag} for Pure-Rust #98 safetensors export (score_bc={score_bc:.3f}, score_dag={score_dag:.3f})", flush=True)

    # =======================================================================
    # STAGE 4: Export Spatial 2x2 Safetensors Bundle + 8 Exact FP32 Reference Pairs
    # =======================================================================
    print("\n=== STAGE 4: Exporting Spatial 2x2 Safetensors Bundle for Pure-Rust ===", flush=True)
    export_dir = Path("/tmp/dock6d_spatial_export")
    if export_dir.exists():
        shutil.rmtree(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)

    wm_cpu = copy.deepcopy(wm).cpu().eval()
    actor_cpu = copy.deepcopy(export_actor).cpu().eval()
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
        "model_name": "dock6d_spatial_2x2_intact",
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
        "embed_dim": int(10 * D_s),
        "num_views": 2,
        "feature_mode": "spatial_2x2",
        "spatial_grid": 2,
        "use_projector": False,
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

    # 8 exact FP32 CPU reference pairs (4 frames/pair: [obs_g, obs_w, goal_g, goal_w])
    ref_frames = []
    ref_samples = []
    rng_ref = np.random.default_rng(12345)
    with torch.no_grad():
        for k_i, t in enumerate(tasks_clean[:4] + tasks_drood[:4]):
            _, g, w, gg, gw = srv.reset(t["pose"], domain_rand=t["domain_rand"], dr_seed=t["dr_seed"], size=128)
            ref_frames.extend([g, w, gg, gw])
            prev_raw = np.zeros(6, dtype=np.float32) if (k_i % 2 == 0) else rng_ref.uniform(-0.8, 0.8, size=6).astype(np.float32)
            prev_t = torch.from_numpy((prev_raw - ACT_MEAN) / ACT_STD).unsqueeze(0)

            def enc_sp1(im):
                x = normalize_clip_tensor(torch.from_numpy(im).permute(2, 0, 1).float().div_(255.0)).unsqueeze(0)
                tok = wm_cpu.encoder(x, return_tokens="all", pool=1)
                return tok[:, 0], pool_spatial_2x2(tok[:, 0], tok[:, 1:], grid=8)

            cg_o, sg_o = enc_sp1(g); cw_o, sw_o = enc_sp1(w)
            cg_g, sg_g = enc_sp1(gg); cw_g, sw_g = enc_sp1(gw)
            cls_o = torch.cat([cg_o, cw_o], dim=-1)
            cls_g = torch.cat([cg_g, cw_g], dim=-1)
            z_o = torch.cat([sg_o, sw_o], dim=-1)
            z_g = torch.cat([sg_g, sw_g], dim=-1)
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
    (export_dir / "reference_6dof.json").write_text(json.dumps({"model_name": "dock6d_spatial_2x2_intact", "img_size": 128, "num_pairs": len(ref_samples), "samples": ref_samples}, indent=2) + "\n")
    (export_dir / "tasks_clean_30.json").write_text(json.dumps(tasks_clean, indent=2) + "\n")
    (export_dir / "tasks_drood_30.json").write_text(json.dumps(tasks_drood, indent=2) + "\n")

    results = {
        "hardware": {"gpu_name": gpu_name, "cpus": os.cpu_count()},
        "stage1_spatial_contrast_distill": {
            "warm_started": warm_started,
            "steps": total_steps,
            "fresh_frames": total_steps * batch_size * clip_steps * 2,
            "elapsed_sec": stage1_sec,
            "curve": stage1_curve,
        },
        "stage2_forma_spatial_probes": probe_summary,
        "stage3_spatial_2x2_intact": {
            "bc_demos": len(a_norm_bc),
            "dagger_rollouts": 240,
            "export_selected": export_tag,
            "dinov2_2x2_bc_val_mae": d2_bc_mae,
            "dinov2_2x2_dagger_val_mae": d2_dag_mae,
            "forma_2x2_bc_val_mae": fj_bc_mae,
            "forma_2x2_dagger_val_mae": fj_dag_mae,
            "dinov2_2x2_bc_clean": d2_bc_clean,
            "dinov2_2x2_bc_drood": d2_bc_drood,
            "dinov2_2x2_dagger_clean": d2_dag_clean,
            "dinov2_2x2_dagger_drood": d2_dag_drood,
            "forma_2x2_bc_clean": fj_bc_clean,
            "forma_2x2_bc_drood": fj_bc_drood,
            "forma_2x2_dagger_clean": fj_dag_clean,
            "forma_2x2_dagger_drood": fj_dag_drood,
        },
        "total_pipeline_sec": round(time.perf_counter() - t_all, 1),
    }
    (Path("/vol") / "results_spatial_intact.json").write_text(json.dumps(results, indent=2) + "\n")
    tar_path = Path("/vol") / "dock6d_spatial_export.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tar:
        tar.add(export_dir, arcname="dock6d_spatial_export")
    vol.commit()
    return {
        "total_pipeline_sec": results["total_pipeline_sec"],
        "stage2_forma_probes": probe_summary,
        "export_selected": export_tag,
        "dinov2_bc_clean": {k: v for k, v in d2_bc_clean.items() if k != "tasks"},
        "dinov2_bc_drood": {k: v for k, v in d2_bc_drood.items() if k != "tasks"},
        "dinov2_dag_clean": {k: v for k, v in d2_dag_clean.items() if k != "tasks"},
        "dinov2_dag_drood": {k: v for k, v in d2_dag_drood.items() if k != "tasks"},
        "forma_bc_clean": {k: v for k, v in fj_bc_clean.items() if k != "tasks"},
        "forma_bc_drood": {k: v for k, v in fj_bc_drood.items() if k != "tasks"},
        "forma_dag_clean": {k: v for k, v in fj_dag_clean.items() if k != "tasks"},
        "forma_dag_drood": {k: v for k, v in fj_dag_drood.items() if k != "tasks"},
    }


@app.local_entrypoint()
def main():
    summary = run_spatial_intact_pipeline.remote()
    print("\nModal Spatial 2x2 INTACT Summary:", json.dumps(summary, indent=2), flush=True)
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    (EXP_DIR / "results_spatial_intact.json").write_bytes(b"".join(vol.read_file("results_spatial_intact.json")))
    tar_local = EXP_DIR / "dock6d_spatial_export.tar.gz"
    with open(tar_local, "wb") as f:
        for chunk in vol.read_file("dock6d_spatial_export.tar.gz"):
            f.write(chunk)
    export_local = EXP_DIR / "dock6d_spatial_export"
    if export_local.exists():
        shutil.rmtree(export_local)
    with tarfile.open(tar_local, "r:gz") as tar:
        tar.extractall(EXP_DIR)
    tar_local.unlink(missing_ok=True)
    print(f"Downloaded results_spatial_intact.json + {export_local} cleanly!", flush=True)
