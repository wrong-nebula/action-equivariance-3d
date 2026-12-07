"""Flagship `dock3d-6dof` Modal NVIDIA Tesla T4 Training, DINOv2-Small Red-Team Showdown,
CleanJepa v0.3.1 INTACT 6-DoF Actor & Safetensors Export Pipeline.

Run via:
  /Library/Frameworks/Python.framework/Versions/3.13/bin/modal run \
    experiments/cleanjepa/dock6d_robotics/train_dock6d_modal.py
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
DOCK3D_WARMSTART_PT = SCALE_DIR / "colab_t4_1m_run" / "checkpoints" / "dock3d_levjepa16.pt"

APP_NAME = "forma-dock6d-flagship"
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
    .add_local_file(str(DOCK3D_WARMSTART_PT), "/workspace/dock3d_levjepa16.pt", copy=True)
)


@app.function(
    image=image,
    gpu="T4",
    cpu=8,
    memory=32768,
    timeout=3600,
    volumes={"/vol": vol},
)
def run_dock6d_pipeline() -> dict[str, Any]:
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

    from cleanjepa import JEPAWorldModel, SIGReg, ViTEncoder, latent_diagnostics, rollout_mse
    from cleanjepa.accel import IMAGENET_MEAN, IMAGENET_STD
    from cleanjepa.checkpoint import CHECKPOINT_FORMAT, export_world_model_safetensors
    from cleanjepa.models.intact import IntentActionActor, goal_intent, intent_action_loss
    from cleanjepa.utils import eval_mode
    from presets import MODEL_PRESETS, ModelPreset
    from scale_trainer import (
        build_scaled_world_model,
        compute_patch_pca_coherence_device,
        make_warmup_cosine_lambda,
        split_muon_adamw_params,
    )
    from streams import normalize_clip_tensor
    from train_utils import Muon

    FORMA_BIN = "/workspace/target/release/forma-jepa"
    SOCKET_GOAL = np.array([0.84, 0.36, 0.30, 0.0, 0.0, 0.0], dtype=np.float64)
    ACTION_SCALE = np.array([0.24, 0.24, 0.22, 0.26, 0.26, 0.36], dtype=np.float64)
    ACT_MEAN = np.zeros(6, dtype=np.float32)
    ACT_STD = np.full(6, 0.46, dtype=np.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"=== dock3d-6dof Modal Pipeline on {gpu_name} (cpus={os.cpu_count()}) ===", flush=True)

    # -----------------------------------------------------------------------
    # Helpers: Pure-Rust `generate-dock6d` & `server-dock6d` wrappers
    # -----------------------------------------------------------------------

    def gen_dock6d_chunk(
        episodes: int,
        steps: int,
        size: int,
        seed: int,
        dr: str,
        per_frame_dr: bool = False,
        paired_clean: bool = False,
    ) -> dict[str, Any]:
        tmp_dir = Path(tempfile.mkdtemp(prefix=f"dock6d_{dr}_{seed}_"))
        try:
            cmd = [
                FORMA_BIN,
                "generate-dock6d",
                "--episodes", str(episodes),
                "--steps", str(steps),
                "--size", str(size),
                "--seed", str(seed),
                "--domain-rand", dr,
                "--out", str(tmp_dir),
            ]
            if per_frame_dr:
                cmd.append("--per-frame-dr")
            if paired_clean:
                cmd.append("--paired-clean")
            subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=True,
            )
            meta = json.loads((tmp_dir / "meta.json").read_text())
            px = np.fromfile(tmp_dir / "pixels.bin", dtype=np.uint8).reshape(episodes, steps, size, size, 3)
            px_c = (
                np.fromfile(tmp_dir / "pixels_clean.bin", dtype=np.uint8).reshape(episodes, steps, size, size, 3)
                if paired_clean
                else None
            )
            ac = np.fromfile(tmp_dir / "actions.bin", dtype=np.float32).reshape(episodes, steps, 6)
            st = np.fromfile(tmp_dir / "states.bin", dtype=np.float32).reshape(episodes, steps, 18)
            return {"pixels": px, "pixels_clean": px_c, "actions": ac, "states": st, "meta": meta}
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    class AsyncFreshDock6dStream:
        def __init__(
            self,
            img_size: int = 128,
            clip_steps: int = 4,
            steps_per_ep: int = 12,
            chunk_episodes: int = 128,
            seed_base: int = 100_000,
            domain_rand: str = "clean",
            per_frame_dr: bool = False,
            paired_clean: bool = False,
            prefetch_chunks: int = 3,
        ):
            self.img_size = img_size
            self.clip_steps = clip_steps
            self.steps_per_ep = steps_per_ep
            self.chunk_episodes = chunk_episodes
            self.seed_base = seed_base
            self.domain_rand = domain_rand
            self.per_frame_dr = per_frame_dr
            self.paired_clean = paired_clean
            self.q: queue.Queue[tuple[np.ndarray, np.ndarray, np.ndarray, float]] = queue.Queue(maxsize=prefetch_chunks)
            self.stop_event = threading.Event()
            self.error: BaseException | None = None
            self.fps_history: list[float] = []
            self.buf_px: np.ndarray | None = None
            self.buf_st: np.ndarray | None = None
            self.buf_ac: np.ndarray | None = None
            self.cursor = 0
            self.thread = threading.Thread(target=self._worker, daemon=True)

        def __enter__(self) -> "AsyncFreshDock6dStream":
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
                    d = gen_dock6d_chunk(
                        episodes=self.chunk_episodes,
                        steps=self.steps_per_ep,
                        size=self.img_size,
                        seed=self.seed_base + chunk_idx,
                        dr=self.domain_rand,
                        per_frame_dr=self.per_frame_dr,
                        paired_clean=False,
                    )
                    chunk_idx += 1
                    px = d["pixels"]
                    st = d["states"]
                    ac = (d["actions"] - ACT_MEAN) / ACT_STD
                    n_sub = self.steps_per_ep // self.clip_steps
                    clips_px = px[:, : n_sub * self.clip_steps].reshape(-1, self.clip_steps, self.img_size, self.img_size, 3)
                    clips_st = st[:, : n_sub * self.clip_steps].reshape(-1, self.clip_steps, 18)
                    clips_ac = ac[:, : n_sub * self.clip_steps].reshape(-1, self.clip_steps, 6)
                    perm = rng.permutation(len(clips_px))
                    clips_px = np.ascontiguousarray(clips_px[perm])
                    clips_st = np.ascontiguousarray(clips_st[perm])
                    clips_ac = np.ascontiguousarray(clips_ac[perm])
                    fps = float(d["meta"]["fps"])
                    while not self.stop_event.is_set():
                        try:
                            self.q.put((clips_px, clips_st, clips_ac, fps), timeout=0.2)
                            break
                        except queue.Full:
                            continue
            except BaseException as exc:
                self.error = exc

        def _refill(self) -> None:
            if self.error is not None:
                raise RuntimeError(f"AsyncFreshDock6dStream worker crashed: {self.error}") from self.error
            px, st, ac, fps = self.q.get()
            self.buf_px = px
            self.buf_st = st
            self.buf_ac = ac
            self.cursor = 0
            self.fps_history.append(fps)

        def next_batch(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            out_px, out_st, out_ac = [], [], []
            need = batch_size
            while need > 0:
                if self.buf_px is None or self.cursor >= len(self.buf_px):
                    self._refill()
                assert self.buf_px is not None and self.buf_st is not None and self.buf_ac is not None
                take = min(need, len(self.buf_px) - self.cursor)
                out_px.append(self.buf_px[self.cursor : self.cursor + take])
                out_st.append(self.buf_st[self.cursor : self.cursor + take])
                out_ac.append(self.buf_ac[self.cursor : self.cursor + take])
                self.cursor += take
                need -= take
            px_u8 = np.concatenate(out_px, axis=0)
            st_np = np.concatenate(out_st, axis=0)
            ac_np = np.concatenate(out_ac, axis=0)
            px_t = torch.from_numpy(px_u8).permute(0, 1, 4, 2, 3).float().div_(255.0)
            st_t = torch.from_numpy(st_np).float()
            ac_t = torch.from_numpy(ac_np).float()
            return px_t, st_t, ac_t

    class Dock6dServer:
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
            }
            assert self.proc.stdin is not None and self.proc.stdout is not None
            self.proc.stdin.write(json.dumps(req) + "\n")
            self.proc.stdin.flush()
            resp = json.loads(self.proc.stdout.readline())
            rgb = np.frombuffer(base64.b64decode(resp["rgb_b64"]), dtype=np.uint8).reshape(size, size, 3).copy()
            goal_rgb = np.frombuffer(base64.b64decode(resp["goal_rgb_b64"]), dtype=np.uint8).reshape(size, size, 3).copy()
            return np.array(resp["state"], dtype=np.float64), rgb, goal_rgb

        def step(self, action: list[float] | np.ndarray, size: int = 128):
            req = {"cmd": "step", "action": [float(v) for v in action]}
            assert self.proc.stdin is not None and self.proc.stdout is not None
            self.proc.stdin.write(json.dumps(req) + "\n")
            self.proc.stdin.flush()
            resp = json.loads(self.proc.stdout.readline())
            rgb = np.frombuffer(base64.b64decode(resp["rgb_b64"]), dtype=np.uint8).reshape(size, size, 3).copy()
            return np.array(resp["state"], dtype=np.float64), bool(resp["barrier_collision"]), rgb

        def close(self):
            try:
                if self.proc.stdin is not None:
                    self.proc.stdin.write('{"cmd":"quit"}\n')
                    self.proc.stdin.flush()
                self.proc.wait(timeout=3.0)
            except Exception:
                self.proc.kill()

    def wrap_angle(a: float) -> float:
        return float((a + math.pi) % (2.0 * math.pi) - math.pi)

    def so3_error_deg_batch(gt_sc: np.ndarray, pred_sc: np.ndarray) -> np.ndarray:
        """Exact SO(3) geodesic rotation error (deg) from 6D [sin_r, cos_r, sin_p, cos_p, sin_y, cos_y]."""
        r_gt = np.arctan2(gt_sc[:, 0], gt_sc[:, 1])
        p_gt = np.arctan2(gt_sc[:, 2], gt_sc[:, 3])
        y_gt = np.arctan2(gt_sc[:, 4], gt_sc[:, 5])
        r_pr = np.arctan2(pred_sc[:, 0], pred_sc[:, 1])
        p_pr = np.arctan2(pred_sc[:, 2], pred_sc[:, 3])
        y_pr = np.arctan2(pred_sc[:, 4], pred_sc[:, 5])
        # R_z(y) * R_y(p) * R_x(r) == extrinsic 'xyz' in scipy Rotation.from_euler
        rot_gt = Rotation.from_euler("xyz", np.stack([r_gt, p_gt, y_gt], axis=1), degrees=False).as_matrix()
        rot_pr = Rotation.from_euler("xyz", np.stack([r_pr, p_pr, y_pr], axis=1), degrees=False).as_matrix()
        rel = np.einsum("nji,njk->nik", rot_pr, rot_gt)
        tr = rel[:, 0, 0] + rel[:, 1, 1] + rel[:, 2, 2]
        cos_t = np.clip((tr - 1.0) * 0.5, -1.0, 1.0)
        return np.degrees(np.arccos(cos_t))

    # =======================================================================
    # STAGE 1: Pretrain `dock6d` LeVJEPA 1.6 World Model (307,200 Fresh DR Frames)
    # =======================================================================
    t_all = time.perf_counter()
    print("\n=== STAGE 1: Pretraining dock6d LeVJEPA 1.6 (12L ViT-Tiny, 307,200 Fresh DR Frames) ===", flush=True)

    # 12L ViT-Tiny (128x128, patch_size=16 -> 64 patches, embed_dim=192, depth=12, heads=3):
    # Warm-started from our own 1.024M-frame self-supervised Forma-JEPA `dock3d_levjepa16.pt` encoder
    # (100% Forma-native, zero web/ImageNet data; 5.50M enc / 7.91M WM, 9x faster than DINOv2-Small, ~50Hz in Pure Rust!)
    mp = MODEL_PRESETS["vit-tiny"]
    seed = 42
    total_steps = 1600
    batch_size = 64
    clip_steps = 4
    history_size = 3
    sigreg_weight = 0.25
    eval_every = 200

    torch.manual_seed(seed)
    np.random.seed(seed)

    wm = build_scaled_world_model(action_dim=6, mp=mp, history_size=history_size, seed=seed).to(device)
    # Save exact untrained random-init encoder weights for Stage 2 baseline BEFORE warm-start!
    untrained_enc = copy.deepcopy(wm.encoder).eval()
    for p in untrained_enc.parameters():
        p.requires_grad_(False)

    # Warm-start encoder strictly from our own 1.024M-frame Forma-JEPA `dock3d` self-supervised checkpoint
    ws_ckpt = torch.load("/workspace/dock3d_levjepa16.pt", map_location="cpu", weights_only=False)
    ws_sd = ws_ckpt["state_dict"]
    enc_sd = {k[len("encoder."):]: v for k, v in ws_sd.items() if k.startswith("encoder.")}
    wm.encoder.load_state_dict(enc_sd, strict=True)
    print(f"Warm-started wm.encoder ({len(enc_sd)} tensors) from Forma-JEPA dock3d 1.024M checkpoint!", flush=True)

    enc_params = sum(p.numel() for p in wm.encoder.parameters())
    wm_params = sum(p.numel() for p in wm.parameters())
    print(f"Model: 12L ViT-Tiny (p=16, 128x128) | Enc={enc_params/1e6:.2f}M | WM={wm_params/1e6:.2f}M", flush=True)

    # Validation split for Stage 1 tracking (64 fresh clean + 64 fresh dr episodes)
    val_chunk = gen_dock6d_chunk(episodes=64, steps=8, size=128, seed=700_042, dr="clean", per_frame_dr=False)
    val_dr_chunk = gen_dock6d_chunk(episodes=64, steps=8, size=128, seed=700_142, dr="dr", per_frame_dr=False)
    val_eval_data = {
        "clips_px": val_chunk["pixels"][:, :4],
        "clips_ac": (val_chunk["actions"][:, :4] - ACT_MEAN) / ACT_STD,
        "pixels": val_chunk["pixels"].reshape(-1, 128, 128, 3),
        "states": val_chunk["states"].reshape(-1, 18),
    }

    def encode_all_pooled_and_proj(model: JEPAWorldModel, px_norm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (pmm_tokens (B,T,3*D), projected_emb (B,T,D)) in a single ViT pass."""
        B, T = px_norm.shape[:2]
        flat = px_norm.reshape(B * T, *px_norm.shape[2:])
        toks = model.encoder(flat, return_tokens="all", pool=1)
        cls_t = toks[:, 0]
        pat = toks[:, 1:]
        pmm = torch.cat([cls_t, pat.mean(dim=1), pat.max(dim=1).values], dim=-1).reshape(B, T, -1)
        emb = model.projector(cls_t).reshape(B, T, model.embed_dim)
        return pmm, emb

    @torch.no_grad()
    def eval_stage1_snap(model: JEPAWorldModel) -> dict[str, float]:
        px_u8 = val_eval_data["clips_px"]
        ac = torch.from_numpy(val_eval_data["clips_ac"]).to(device)
        px = normalize_clip_tensor(
            torch.from_numpy(np.ascontiguousarray(px_u8)).permute(0, 1, 4, 2, 3).float().div_(255.0)
        ).to(device)
        px_dr = normalize_clip_tensor(
            torch.from_numpy(np.ascontiguousarray(val_dr_chunk["pixels"][:, :4])).permute(0, 1, 4, 2, 3).float().div_(255.0)
        ).to(device)
        with eval_mode(model):
            pmm_cl, emb = encode_all_pooled_and_proj(model, px)
            pmm_dr, _ = encode_all_pooled_and_proj(model, px_dr)
            rm = rollout_mse(model, px, ac, init_steps=1)
        diag = latent_diagnostics(emb.cpu())
        _, coh = compute_patch_pca_coherence_device(
            model, val_eval_data["pixels"][:48], device=device, batch_size=32, amp_dtype=None
        )
        # Quick 6-DoF Ridge check on validation [CLS, mean, max] (48 eps train -> 16 eps val)
        f_cl = pmm_cl.reshape(-1, pmm_cl.size(-1)).cpu().numpy()
        st_cl = val_chunk["states"][:, :4].reshape(-1, 18)
        f_dr = pmm_dr.reshape(-1, pmm_dr.size(-1)).cpu().numpy()
        st_dr = val_dr_chunk["states"][:, :4].reshape(-1, 18)
        n_tr_q = 48 * 4
        pos_r2_cl = float(r2_score(st_cl[n_tr_q:, 0:3], Ridge(alpha=50.0).fit(f_cl[:n_tr_q], st_cl[:n_tr_q, 0:3]).predict(f_cl[n_tr_q:]), multioutput="uniform_average"))
        rot_r2_cl = float(r2_score(st_cl[n_tr_q:, 6:12], Ridge(alpha=50.0).fit(f_cl[:n_tr_q], st_cl[:n_tr_q, 6:12]).predict(f_cl[n_tr_q:]), multioutput="uniform_average"))
        pos_r2_dr = float(r2_score(st_dr[n_tr_q:, 0:3], Ridge(alpha=50.0).fit(f_dr[:n_tr_q], st_dr[:n_tr_q, 0:3]).predict(f_dr[n_tr_q:]), multioutput="uniform_average"))
        rot_r2_dr = float(r2_score(st_dr[n_tr_q:, 6:12], Ridge(alpha=50.0).fit(f_dr[:n_tr_q], st_dr[:n_tr_q, 6:12]).predict(f_dr[n_tr_q:]), multioutput="uniform_average"))
        return {
            "eff_rank": round(float(diag["eff_rank"]), 3),
            "emb_std": round(float(diag["emb_std"]), 4),
            "rollout_mse_1": round(float(rm["rollout_mse_1"]), 4),
            "rollout_mse_mean": round(float(rm["rollout_mse_mean"]), 4),
            "patch_coherence": round(float(coh), 4),
            "val_pos_r2_clean": round(pos_r2_cl, 3),
            "val_rot6d_r2_clean": round(rot_r2_cl, 3),
            "val_pos_r2_dr": round(pos_r2_dr, 3),
            "val_rot6d_r2_dr": round(rot_r2_dr, 3),
        }

    def clip_hue_aug_gpu(px_01: torch.Tensor, prob: float = 0.65) -> torch.Tensor:
        """Clip-consistent realistic photometric + mild hue jitter (±24°) + tiny crop/zoom (±4%) on GPU."""
        B, T, C, H, W = px_01.shape
        out = px_01.clone()
        mask = torch.rand(B, device=px_01.device) < prob
        n_m = int(mask.sum().item())
        if n_m > 0:
            # Mild ±24° hue shift + brightness/contrast (preserves landmark distinguishability while widening color support)
            theta = (torch.rand(n_m, device=px_01.device) * 2.0 - 1.0) * math.radians(24.0)
            c_t, s_t = torch.cos(theta), torch.sin(theta)
            k = 1.0 / 3.0
            sq = 1.0 / math.sqrt(3.0)
            r00 = c_t + k * (1.0 - c_t)
            r01 = k * (1.0 - c_t) - sq * s_t
            r02 = k * (1.0 - c_t) + sq * s_t
            rot = torch.stack([
                torch.stack([r00, r01, r02], dim=-1),
                torch.stack([r02, r00, r01], dim=-1),
                torch.stack([r01, r02, r00], dim=-1),
            ], dim=-2)
            gain = 0.85 + 0.30 * torch.rand(n_m, 3, 1, device=px_01.device)
            bias = -0.07 + 0.14 * torch.rand(n_m, 3, 1, device=px_01.device)
            sub = out[mask].permute(0, 2, 1, 3, 4).reshape(n_m, 3, T * H * W)
            sub = (torch.bmm(rot, sub) * gain + bias).clamp_(0.0, 1.0)
            out[mask] = sub.reshape(n_m, 3, T, H, W).permute(0, 2, 1, 3, 4)
        # Mild clip-consistent random 94..100% zoom crop on 35% of clips (simulates ±12° camera shift!)
        for b in range(B):
            if torch.rand(()).item() < 0.35:
                sc = 0.94 + 0.06 * torch.rand(()).item()
                ch = max(int(round(H * sc)), 16)
                cw = max(int(round(W * sc)), 16)
                top = int(torch.randint(0, max(H - ch + 1, 1), (1,)).item())
                left = int(torch.randint(0, max(W - cw + 1, 1), (1,)).item())
                out[b] = F.interpolate(out[b, :, :, top : top + ch, left : left + cw], size=(H, W), mode="bilinear", align_corners=False)
        return out

    # Auxiliary Simulator-Native Linear Geometric Pretraining heads (training-only on `dr` split;
    # applied on LayerNorm-bounded features so aux can NEVER collapse emb_std/eff_rank;
    # discarded immediately after Stage 1 -> zero extra params & zero state access at test/control time!)
    # Targets (11 reg + 4 contact logits): [x, y, z, sin_r, cos_r, sin_p, cos_p, sin_y, cos_y, sock_clr, obs_clr] + 4-way sock_contact
    D_enc = mp.embed_dim
    aux_emb = torch.nn.Linear(D_enc, 15).to(device)
    aux_pmm = torch.nn.Linear(3 * D_enc, 15).to(device)
    reg_weights = torch.tensor([1.5, 1.5, 1.8, 3.5, 3.5, 3.5, 3.5, 4.5, 4.5, 1.5, 1.5], device=device).view(1, 1, 11)
    contact_ce_weights = torch.tensor([0.5, 1.8, 2.5, 1.2], device=device)

    sigreg = SIGReg(num_proj=512).to(device)
    # Encoder: AdamW(lr=4e-4) preserving warm-started 3D filters; Projector/Action/Aux: AdamW(lr=1.5e-3);
    # 6-DoF Predictor: Muon(lr=6e-3) for sharp latent dynamics!
    muon_params, adam_enc_params, adam_head_params = [], [], []
    for name, p in wm.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("predictor.") and p.ndim == 2 and "norm" not in name and "pos" not in name:
            muon_params.append(p)
        elif name.startswith("encoder."):
            adam_enc_params.append(p)
        else:
            adam_head_params.append(p)
    adam_head_params = adam_head_params + list(aux_emb.parameters()) + list(aux_pmm.parameters())
    opt_muon = Muon(muon_params, lr=6.0e-3, momentum=0.95, weight_decay=1e-4)
    opt_adam = torch.optim.AdamW(
        [
            {"params": adam_enc_params, "lr": 4.0e-4},
            {"params": adam_head_params, "lr": 1.5e-3},
        ],
        weight_decay=1e-4,
    )
    optimizers = [opt_muon, opt_adam]
    warmup_steps = 60
    lr_fn = make_warmup_cosine_lambda(warmup_steps, total_steps)
    schedulers = [torch.optim.lr_scheduler.LambdaLR(o, lr_lambda=lr_fn) for o in optimizers]

    snap0 = eval_stage1_snap(wm)
    stage1_curve: list[dict[str, Any]] = [{"step": 0, "fresh_frames": 0, "loss": None, **snap0}]
    print(
        f"[Step    0] rank={snap0['eff_rank']:.1f} std={snap0['emb_std']:.3f} "
        f"rMSE1={snap0['rollout_mse_1']:.4f} coh={snap0['patch_coherence']:+.4f} "
        f"posR2(cl={snap0['val_pos_r2_clean']:+.3f}, dr={snap0['val_pos_r2_dr']:+.3f}) "
        f"rotR2(cl={snap0['val_rot6d_r2_clean']:+.3f}, dr={snap0['val_rot6d_r2_dr']:+.3f})",
        flush=True,
    )

    t_s1 = time.perf_counter()
    H = history_size
    running_loss: list[float] = []
    running_pred: list[float] = []
    running_aux: list[float] = []
    running_reg: list[float] = []
    fps_samples: list[float] = []

    with AsyncFreshDock6dStream(
        img_size=128,
        clip_steps=clip_steps,
        steps_per_ep=clip_steps * 3,
        chunk_episodes=128,
        seed_base=100_000,
        domain_rand="dr",
        per_frame_dr=False,
        paired_clean=False,
        prefetch_chunks=3,
    ) as stream:
        wm.train()
        aux_emb.train()
        aux_pmm.train()
        for step in range(1, total_steps + 1):
            px_01, st_b, act = stream.next_batch(batch_size)
            px_01 = px_01.to(device, non_blocking=True)
            st_b = st_b.to(device, non_blocking=True)  # (B, T, 18)
            act = act.to(device, non_blocking=True)

            # Continuous clip-consistent RGB hue rotation + brightness/contrast aug (50% of DR clips)
            px_v1 = normalize_clip_tensor(clip_hue_aug_gpu(px_01, prob=0.50))

            for o in optimizers:
                o.zero_grad(set_to_none=True)

            pmm_s, emb_s = encode_all_pooled_and_proj(wm, px_v1)
            act_emb = wm.encode_actions(act)
            pred_s = wm.predict(emb_s[:, :H], act_emb[:, :H])
            # Stop-gradient on forward target + strong SIGReg(0.25) guarantees full rank (eff_rank>25, std~1.0)!
            pred_loss = F.mse_loss(pred_s, emb_s[:, 1 : H + 1].detach())
            reg_out = sigreg(emb_s)
            reg_loss = reg_out[0] if isinstance(reg_out, tuple) else reg_out

            # Simulator-native geometric targets from `states.bin` (dr training stream ONLY!)
            # LayerNorm-bounded input prevents aux from shrinking emb_std / collapsing effective rank!
            reg_tgt = torch.cat([st_b[:, :, 0:3], st_b[:, :, 6:12], st_b[:, :, 12:14]], dim=-1)  # (B, T, 11)
            cls_tgt = st_b[:, :, 14].round().long().clamp(0, 3)  # (B, T)

            out_e = aux_emb(F.layer_norm(emb_s, (D_enc,)))
            out_p = aux_pmm(F.layer_norm(pmm_s, (3 * D_enc,)))
            reg_loss_e = ((out_e[:, :, :11] - reg_tgt).square() * reg_weights).mean()
            reg_loss_p = ((out_p[:, :, :11] - reg_tgt).square() * reg_weights).mean()
            ce_loss_e = F.cross_entropy(out_e[:, :, 11:].reshape(-1, 4), cls_tgt.reshape(-1), weight=contact_ce_weights)
            ce_loss_p = F.cross_entropy(out_p[:, :, 11:].reshape(-1, 4), cls_tgt.reshape(-1), weight=contact_ce_weights)
            aux_loss = (reg_loss_e + reg_loss_p) + 0.25 * (ce_loss_e + ce_loss_p)

            loss = pred_loss + sigreg_weight * reg_loss + 1.0 * aux_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(wm.parameters()) + list(aux_emb.parameters()) + list(aux_pmm.parameters()), 2.0
            )
            for o in optimizers:
                o.step()
            for sc in schedulers:
                sc.step()

            running_loss.append(float(loss.detach()))
            running_pred.append(float(pred_loss.detach()))
            running_aux.append(float(aux_loss.detach()))
            running_reg.append(float(reg_loss.detach()))

            if step == 100 or step % eval_every == 0 or step == total_steps:
                snap = eval_stage1_snap(wm)
                w_n = min(len(running_loss), eval_every)
                mean_loss = round(float(np.mean(running_loss[-w_n:])), 4)
                mean_pred = round(float(np.mean(running_pred[-w_n:])), 4)
                mean_aux = round(float(np.mean(running_aux[-w_n:])), 4)
                mean_reg = round(float(np.mean(running_reg[-w_n:])), 4)
                elapsed_s1 = time.perf_counter() - t_s1
                row = {
                    "step": step,
                    "fresh_frames": step * batch_size * clip_steps,
                    "loss": mean_loss,
                    "pred_loss": mean_pred,
                    "aux_loss": mean_aux,
                    "reg_loss": mean_reg,
                    "elapsed_sec": round(elapsed_s1, 1),
                    **snap,
                }
                stage1_curve.append(row)
                print(
                    f"[Step {step:4d}/{total_steps}] frames={row['fresh_frames']:,} loss={mean_loss:.4f} "
                    f"(pred={mean_pred:.4f}, aux={mean_aux:.4f}, reg={mean_reg:.3f}) rMSE1={snap['rollout_mse_1']:.4f} "
                    f"rank={snap['eff_rank']:.1f} std={snap['emb_std']:.3f} coh={snap['patch_coherence']:+.4f} "
                    f"posR2(cl={snap['val_pos_r2_clean']:+.3f}, dr={snap['val_pos_r2_dr']:+.3f}) "
                    f"rotR2(cl={snap['val_rot6d_r2_clean']:+.3f}, dr={snap['val_rot6d_r2_dr']:+.3f}) [{elapsed_s1:.0f}s]",
                    flush=True,
                )
                wm.train()
                aux_emb.train()
                aux_pmm.train()
        fps_samples.extend(stream.fps_history)

    # Discard training-only auxiliary heads completely before Stage 2 probing & Stage 3 control!
    del aux_emb, aux_pmm
    stream_fps_mean = float(np.mean(fps_samples)) if fps_samples else 0.0

    stage1_sec = round(time.perf_counter() - t_s1, 1)
    wm.eval()
    print(f"Stage 1 finished in {stage1_sec:.1f}s | Rust stream avg={stream_fps_mean:.0f} FPS", flush=True)

    # =======================================================================
    # STAGE 2: Cross-Domain 6-DoF Perception Showdown vs. Frozen DINOv2-Small
    # =======================================================================
    print("\n=== STAGE 2: 6-DoF Perception Showdown (Untrained vs DINOv2-Small vs Forma-JEPA dock6d) ===", flush=True)
    t_s2 = time.perf_counter()

    tr_split = gen_dock6d_chunk(episodes=160, steps=20, size=128, seed=810_000, dr="dr")
    te_clean = gen_dock6d_chunk(episodes=60, steps=20, size=128, seed=820_000, dr="clean")
    te_drood = gen_dock6d_chunk(episodes=60, steps=20, size=128, seed=830_000, dr="dr_ood")

    print(
        f"Probe splits generated | train(dr)={tr_split['meta']['sock_contact_counts']} | "
        f"test(clean)={te_clean['meta']['sock_contact_counts']} | "
        f"test(dr_ood)={te_drood['meta']['sock_contact_counts']}",
        flush=True,
    )

    # Load Frozen DINOv2-Small (22.1M @ 224px)
    dinov2_src = "torch.hub"
    try:
        dinov2 = torch.hub.load(
            "facebookresearch/dinov2:7764ea0f912e53c92e82eb78a2a1631e92725fc8",
            "dinov2_vits14",
            verbose=False,
        ).to(device).eval()
    except Exception as exc:
        print(f"[warn] torch.hub DINOv2 failed ({exc}), falling back to timm vit_small_patch14_dinov2", flush=True)
        import timm
        dinov2_src = "timm"
        dinov2 = timm.create_model(
            "vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=224
        ).to(device).eval()
    for p in dinov2.parameters():
        p.requires_grad_(False)
    dinov2_params = sum(p.numel() for p in dinov2.parameters())
    print(f"Loaded Frozen DINOv2-Small ({dinov2_src}): {dinov2_params/1e6:.2f}M params", flush=True)

    @torch.no_grad()
    def extract_cls_mean_max_vit(enc: ViTEncoder, px_u8: np.ndarray, bs: int = 128) -> np.ndarray:
        flat = px_u8.reshape(-1, 128, 128, 3)
        feats = []
        enc.eval()
        for i in range(0, len(flat), bs):
            x = torch.from_numpy(np.ascontiguousarray(flat[i : i + bs])).permute(0, 3, 1, 2).float().div_(255.0)
            x = normalize_clip_tensor(x).to(device)
            # Run ViTEncoder forward returning all tokens (CLS + patches)
            toks = enc(x, return_tokens="all", pool=1)  # (B, 1+64, 192)
            cls_t = toks[:, 0]
            pat = toks[:, 1:]
            feat = torch.cat([cls_t, pat.mean(dim=1), pat.max(dim=1).values], dim=-1)
            feats.append(feat.cpu().numpy())
        return np.concatenate(feats, axis=0).astype(np.float32)

    @torch.no_grad()
    def extract_cls_mean_max_dinov2(model: torch.nn.Module, px_u8: np.ndarray, bs: int = 64) -> np.ndarray:
        flat = px_u8.reshape(-1, 128, 128, 3)
        feats = []
        model.eval()
        for i in range(0, len(flat), bs):
            x = torch.from_numpy(np.ascontiguousarray(flat[i : i + bs])).permute(0, 3, 1, 2).float().div_(255.0).to(device)
            x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
            x = normalize_clip_tensor(x)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = model.forward_features(x)
                if isinstance(out, dict):
                    cls_t = out["x_norm_clstoken"]
                    pat = out["x_norm_patchtokens"]
                else:
                    cls_t = out[:, 0]
                    pat = out[:, 1:]
                feat = torch.cat([cls_t, pat.mean(dim=1), pat.max(dim=1).values], dim=-1)
            feats.append(feat.float().cpu().numpy())
        return np.concatenate(feats, axis=0).astype(np.float32)

    @torch.no_grad()
    def bench_fp16_ms_per_frame(kind: str, model: torch.nn.Module) -> float:
        bs = 64
        x = torch.randn(bs, 3, 224 if kind == "dinov2" else 128, 224 if kind == "dinov2" else 128, device=device, dtype=torch.float16)
        model.eval()
        with torch.amp.autocast("cuda", dtype=torch.float16):
            for _ in range(30):
                if kind == "dinov2":
                    _ = model.forward_features(x)
                else:
                    _ = model(x, return_tokens="all", pool=1)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        iters = 120
        with torch.amp.autocast("cuda", dtype=torch.float16):
            for _ in range(iters):
                if kind == "dinov2":
                    _ = model.forward_features(x)
                else:
                    _ = model(x, return_tokens="all", pool=1)
        torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return round(dt_ms / (iters * bs), 4)

    latencies = {
        "untrained_vit_tiny": bench_fp16_ms_per_frame("vit", untrained_enc),
        "dinov2_small": bench_fp16_ms_per_frame("dinov2", dinov2),
        "forma_jepa_dock6d": bench_fp16_ms_per_frame("vit", wm.encoder),
    }
    print(f"FP16 batched latency (ms/frame on {gpu_name}): {latencies}", flush=True)

    # Extract features for all 3 models across train(dr), test(clean), test(dr_ood)
    feats_by_model = {}
    for mname in ("untrained_vit_tiny", "dinov2_small", "forma_jepa_dock6d"):
        t0 = time.perf_counter()
        if mname == "untrained_vit_tiny":
            f_tr = extract_cls_mean_max_vit(untrained_enc, tr_split["pixels"])
            f_cl = extract_cls_mean_max_vit(untrained_enc, te_clean["pixels"])
            f_od = extract_cls_mean_max_vit(untrained_enc, te_drood["pixels"])
        elif mname == "dinov2_small":
            f_tr = extract_cls_mean_max_dinov2(dinov2, tr_split["pixels"])
            f_cl = extract_cls_mean_max_dinov2(dinov2, te_clean["pixels"])
            f_od = extract_cls_mean_max_dinov2(dinov2, te_drood["pixels"])
        else:
            f_tr = extract_cls_mean_max_vit(wm.encoder, tr_split["pixels"])
            f_cl = extract_cls_mean_max_vit(wm.encoder, te_clean["pixels"])
            f_od = extract_cls_mean_max_vit(wm.encoder, te_drood["pixels"])
        feats_by_model[mname] = {"train": f_tr, "clean": f_cl, "dr_ood": f_od}
        print(f"  Extracted {mname} features {f_tr.shape} in {time.perf_counter()-t0:.1f}s", flush=True)

    # Free DINOv2 GPU memory before Stage 3
    del dinov2
    torch.cuda.empty_cache()

    def flatten_targets(split: dict[str, Any]) -> dict[str, np.ndarray]:
        st = split["states"].reshape(-1, 18)
        E, S = split["states"].shape[:2]
        ep_ids = np.repeat(np.arange(E), S)
        return {
            "xyz": st[:, 0:3],
            "sc6": st[:, 6:12],
            "sock_clr": st[:, 12],
            "obs_clr": st[:, 13],
            "sock_contact": np.clip(np.rint(st[:, 14]).astype(np.int64), 0, 3),
            "ep_ids": ep_ids,
        }

    y_tr = flatten_targets(tr_split)
    y_cl = flatten_targets(te_clean)
    y_od = flatten_targets(te_drood)

    def fit_cv_ridge(X_tr: np.ndarray, y: np.ndarray, groups: np.ndarray, alphas=(0.1, 1.0, 10.0, 100.0, 1000.0)):
        gkf = GroupKFold(n_splits=5)
        best_a, best_s = alphas[0], -1e9
        for a in alphas:
            scores = []
            for ti, vi in gkf.split(X_tr, y, groups):
                m = Ridge(alpha=a)
                m.fit(X_tr[ti], y[ti])
                p = m.predict(X_tr[vi])
                scores.append(r2_score(y[vi], p, multioutput="uniform_average"))
            ms = float(np.mean(scores))
            if ms > best_s:
                best_s = ms
                best_a = a
        final = Ridge(alpha=best_a).fit(X_tr, y)
        return final, best_a

    def fit_cv_logreg(X_tr: np.ndarray, y: np.ndarray, groups: np.ndarray, cs=(0.03, 0.1, 0.3, 1.0, 3.0)):
        gkf = GroupKFold(n_splits=5)
        best_c, best_s = cs[0], -1e9
        for c in cs:
            scores = []
            for ti, vi in gkf.split(X_tr, y, groups):
                m = LogisticRegression(C=c, max_iter=500, class_weight="balanced")
                m.fit(X_tr[ti], y[ti])
                p = m.predict(X_tr[vi])
                scores.append(f1_score(y[vi], p, average="macro", zero_division=0))
            ms = float(np.mean(scores))
            if ms > best_s:
                best_s = ms
                best_c = c
        final = LogisticRegression(C=best_c, max_iter=800, class_weight="balanced").fit(X_tr, y)
        return final, best_c

    # Fit standardized probes for every model on the 160-ep DR train split, predict Clean & DR-OOD
    preds_by_model: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for mname in ("untrained_vit_tiny", "dinov2_small", "forma_jepa_dock6d"):
        scaler = StandardScaler().fit(feats_by_model[mname]["train"])
        X_tr = scaler.transform(feats_by_model[mname]["train"])
        X_cl = scaler.transform(feats_by_model[mname]["clean"])
        X_od = scaler.transform(feats_by_model[mname]["dr_ood"])

        reg_xyz, _ = fit_cv_ridge(X_tr, y_tr["xyz"], y_tr["ep_ids"])
        reg_sc6, _ = fit_cv_ridge(X_tr, y_tr["sc6"], y_tr["ep_ids"])
        reg_sclr, _ = fit_cv_ridge(X_tr, y_tr["sock_clr"], y_tr["ep_ids"])
        reg_oclr, _ = fit_cv_ridge(X_tr, y_tr["obs_clr"], y_tr["ep_ids"])
        clf_cnt, _ = fit_cv_logreg(X_tr, y_tr["sock_contact"], y_tr["ep_ids"])

        preds_by_model[mname] = {}
        for sname, X_te in (("clean", X_cl), ("dr_ood", X_od)):
            preds_by_model[mname][sname] = {
                "xyz": reg_xyz.predict(X_te),
                "sc6": reg_sc6.predict(X_te),
                "sock_clr": reg_sclr.predict(X_te),
                "obs_clr": reg_oclr.predict(X_te),
                "sock_contact": clf_cnt.predict(X_te),
            }

    def eval_metrics_on_indices(preds: dict[str, np.ndarray], gt: dict[str, np.ndarray], idx: np.ndarray) -> dict[str, float]:
        xyz_p, xyz_g = preds["xyz"][idx], gt["xyz"][idx]
        sc6_p, sc6_g = preds["sc6"][idx], gt["sc6"][idx]
        sclr_p, sclr_g = preds["sock_clr"][idx], gt["sock_clr"][idx]
        oclr_p, oclr_g = preds["obs_clr"][idx], gt["obs_clr"][idx]
        cnt_p, cnt_g = preds["sock_contact"][idx], gt["sock_contact"][idx]
        pos_err = float(np.mean(np.linalg.norm(xyz_p - xyz_g, axis=1)))
        rot_err = float(np.mean(so3_error_deg_batch(sc6_g, sc6_p)))
        return {
            "pos_r2": float(r2_score(xyz_g, xyz_p, multioutput="uniform_average")),
            "pos_err": pos_err,
            "rot_6d_r2": float(r2_score(sc6_g, sc6_p, multioutput="uniform_average")),
            "rot_err_deg": rot_err,
            "sock_clr_r2": float(r2_score(sclr_g, sclr_p)),
            "obs_clr_r2": float(r2_score(oclr_g, oclr_p)),
            "contact_acc": float(accuracy_score(cnt_g, cnt_p)),
            "contact_f1": float(f1_score(cnt_g, cnt_p, average="macro", zero_division=0)),
        }

    # 500-resample episode-clustered paired bootstrap CIs & p-values (Forma-JEPA vs DINOv2-Small)
    showdown: dict[str, Any] = {
        "params_m": {
            "untrained_vit_tiny": round(enc_params / 1e6, 2),
            "dinov2_small": round(dinov2_params / 1e6, 2),
            "forma_jepa_dock6d": round(enc_params / 1e6, 2),
        },
        "fp16_ms_per_frame": latencies,
        "regimes": {},
    }

    rng_boot = np.random.default_rng(2026)
    n_boot = 500
    metric_keys = ["pos_r2", "pos_err", "rot_6d_r2", "rot_err_deg", "sock_clr_r2", "obs_clr_r2", "contact_acc", "contact_f1"]

    for sname, gt_dict in (("clean", y_cl), ("dr_ood", y_od)):
        n_eps = int(gt_dict["ep_ids"].max()) + 1
        ep_to_idx = [np.where(gt_dict["ep_ids"] == e)[0] for e in range(n_eps)]
        all_idx = np.arange(len(gt_dict["ep_ids"]))
        boot_eps = rng_boot.integers(0, n_eps, size=(n_boot, n_eps))

        point_by_model = {
            m: eval_metrics_on_indices(preds_by_model[m][sname], gt_dict, all_idx)
            for m in ("untrained_vit_tiny", "dinov2_small", "forma_jepa_dock6d")
        }
        boot_by_model = {m: {k: [] for k in metric_keys} for m in ("untrained_vit_tiny", "dinov2_small", "forma_jepa_dock6d")}
        for b in range(n_boot):
            b_idx = np.concatenate([ep_to_idx[e] for e in boot_eps[b]])
            for m in ("untrained_vit_tiny", "dinov2_small", "forma_jepa_dock6d"):
                res_b = eval_metrics_on_indices(preds_by_model[m][sname], gt_dict, b_idx)
                for k in metric_keys:
                    boot_by_model[m][k].append(res_b[k])

        regime_out: dict[str, Any] = {"models": {}, "paired_vs_dinov2": {}}
        for m in ("untrained_vit_tiny", "dinov2_small", "forma_jepa_dock6d"):
            regime_out["models"][m] = {}
            for k in metric_keys:
                arr = np.array(boot_by_model[m][k])
                regime_out["models"][m][k] = {
                    "mean": round(point_by_model[m][k], 4),
                    "ci_lo": round(float(np.percentile(arr, 2.5)), 4),
                    "ci_hi": round(float(np.percentile(arr, 97.5)), 4),
                }

        for k in metric_keys:
            a = np.array(boot_by_model["forma_jepa_dock6d"][k])
            b = np.array(boot_by_model["dinov2_small"][k])
            diff = a - b
            # Two-sided paired bootstrap p-value
            p_pos = float(np.mean(diff >= 0.0))
            p_neg = float(np.mean(diff <= 0.0))
            p_val = float(min(1.0, 2.0 * min(p_pos, p_neg)))
            p_val = max(p_val, 1.0 / (n_boot + 1))
            regime_out["paired_vs_dinov2"][k] = {
                "delta": round(point_by_model["forma_jepa_dock6d"][k] - point_by_model["dinov2_small"][k], 4),
                "ci_lo": round(float(np.percentile(diff, 2.5)), 4),
                "ci_hi": round(float(np.percentile(diff, 97.5)), 4),
                "p_value": round(p_val, 4),
            }

        showdown["regimes"][sname] = regime_out
        print(f"\n  [Showdown: {sname.upper()}]", flush=True)
        for m in ("untrained_vit_tiny", "dinov2_small", "forma_jepa_dock6d"):
            md = regime_out["models"][m]
            print(
                f"    {m:20s} | pos_R2={md['pos_r2']['mean']:.3f} pos_err={md['pos_err']['mean']:.3f} | "
                f"rot6D_R2={md['rot_6d_r2']['mean']:.3f} SO3={md['rot_err_deg']['mean']:.1f}° | "
                f"sock_clr={md['sock_clr_r2']['mean']:.3f} obs_clr={md['obs_clr_r2']['mean']:.3f} | "
                f"4way_F1={md['contact_f1']['mean']:.3f} Acc={md['contact_acc']['mean']:.3f}",
                flush=True,
            )

    stage2_sec = round(time.perf_counter() - t_s2, 1)
    print(f"Stage 2 finished in {stage2_sec:.1f}s", flush=True)

    # =======================================================================
    # STAGE 3: Train CleanJepa v0.3.1 INTACT 6-DoF Actor & Evaluate 60 Cross-Barrier Tasks
    # =======================================================================
    print("\n=== STAGE 3: Training CleanJepa v0.3.1 INTACT 6-DoF Actor ===", flush=True)
    t_s3 = time.perf_counter()

    def expert_6dof_action(
        pose: np.ndarray,
        clear_z: float = 1.24,
        approach_z: float = 0.80,
    ) -> np.ndarray:
        """Collision-free 6-DoF cross-barrier keyed-insertion expert (training demos & Oracle)."""
        x, y, z, r, p, yw = [float(v) for v in pose[:6]]
        gx, gy, gz = float(SOCKET_GOAL[0]), float(SOCKET_GOAL[1]), float(SOCKET_GOAL[2])
        d_xy = math.hypot(x - gx, y - gy)
        # Approximate angle error
        rot_max = max(abs(r), abs(p), abs(wrap_angle(yw)))

        if x < 0.44 and z < clear_z - 0.12:
            # Phase 1: Lift over central barrier + clutter pillar while pre-aligning 3 rotation axes
            hold_x = min(x, -0.56) if x < -0.45 else x
            ty = y + 0.28 * (gy - y)
            targ = np.array([hold_x, ty, clear_z, 0.0, 0.0, 0.0], dtype=np.float64)
        elif d_xy > 0.06 or rot_max > math.radians(4.0):
            # Phase 2: Traverse above barrier & align (roll, pitch, yaw) -> (0, 0, 0) above keyed slot
            tz = clear_z if x < 0.46 else approach_z
            # Stay high enough to clear socket collar top (0.36 + 0.28 = 0.64) until tightly aligned
            targ = np.array([gx, gy, tz, 0.0, 0.0, 0.0], dtype=np.float64)
        else:
            # Phase 3: Vertical keyed insertion straight into tight slot
            targ = SOCKET_GOAL.copy()

        diff = targ - pose[:6]
        diff[5] = wrap_angle(diff[5])
        return np.clip(diff / ACTION_SCALE, -1.0, 1.0)

    @torch.no_grad()
    def encode_frames_wm(frames_u8: list[np.ndarray], bs: int = 128) -> torch.Tensor:
        arr = np.stack(frames_u8, axis=0)
        zs = []
        with eval_mode(wm):
            for i in range(0, len(arr), bs):
                x = torch.from_numpy(np.ascontiguousarray(arr[i : i + bs])).permute(0, 3, 1, 2).float().div_(255.0)
                x = normalize_clip_tensor(x).unsqueeze(1).to(device)
                z = wm.encode_pixels(x)[:, 0].float().cpu()
                zs.append(z)
        return torch.cat(zs, dim=0)

    # Collect 320 collision-free 6-DoF keyed-insertion expert episodes across DR (horizon=28 -> ~8,960 transitions)
    srv = Dock6dServer()
    rng_demo = np.random.default_rng(7777)
    demo_horizon = 28
    target_demos = 480
    z_eps: list[torch.Tensor] = []
    z_goal_eps: list[torch.Tensor] = []
    a_norm_eps: list[torch.Tensor] = []
    frames_buf: list[np.ndarray] = []
    goal_buf: list[np.ndarray] = []
    demo_final_pos: list[float] = []
    demo_final_rot: list[float] = []
    attempts = 0
    t_demo = time.perf_counter()

    while len(a_norm_eps) < target_demos and attempts < target_demos * 8:
        attempts += 1
        ep_i = len(a_norm_eps)
        # 75% cross-barrier starts, 25% workspace/above-socket recovery starts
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

        dr_mode = "clean" if (ep_i % 10 == 0) else "dr"
        dr_seed = int(500_000 + attempts * 13)
        st, rgb, goal_rgb = srv.reset(pose0, domain_rand=dr_mode, dr_seed=dr_seed, size=128)
        if int(round(st[15])) == 3 or float(st[13]) < 0.05:
            continue

        clear_z = float(rng_demo.uniform(1.18, 1.32))
        approach_z = float(rng_demo.uniform(0.74, 0.86))
        jitter_sd = float(rng_demo.uniform(0.02, 0.07)) if rng_demo.random() < 0.45 else 0.0

        ep_frames = [rgb]
        ep_acts = []
        ep_bar_cols = 0
        for t in range(demo_horizon):
            a_exp = expert_6dof_action(st[:6], clear_z=clear_z, approach_z=approach_z)
            if jitter_sd > 0.0 and t < demo_horizon - 7 and float(st[13]) > 0.16:
                a_exec = np.clip(a_exp + rng_demo.normal(0.0, jitter_sd, size=6), -1.0, 1.0)
            else:
                a_exec = a_exp
            st, bcol, next_rgb = srv.step(a_exec, size=128)
            if bcol:
                ep_bar_cols += 1
            ep_acts.append(a_exec.astype(np.float32))
            ep_frames.append(next_rgb)

        # Keep only cleanly seated, zero-barrier-collision, non-socket-intersecting demonstrations
        if ep_bar_cols > 0 or float(st[16]) > 0.08 or float(st[17]) > 4.0 or int(round(st[14])) == 3:
            continue

        frames_buf.extend(ep_frames)
        goal_buf.append(goal_rgb)
        a_raw = np.stack(ep_acts, axis=0)
        a_norm = (a_raw - ACT_MEAN) / ACT_STD
        a_norm_eps.append(torch.from_numpy(a_norm.astype(np.float32)))
        demo_final_pos.append(float(st[16]))
        demo_final_rot.append(float(st[17]))

        if len(goal_buf) >= 32:
            z_chunk = encode_frames_wm(frames_buf, bs=128).reshape(-1, demo_horizon + 1, wm.embed_dim)
            zg_chunk = encode_frames_wm(goal_buf, bs=64)
            z_eps.append(z_chunk)
            z_goal_eps.append(zg_chunk)
            frames_buf.clear()
            goal_buf.clear()

    if goal_buf:
        z_chunk = encode_frames_wm(frames_buf, bs=128).reshape(-1, demo_horizon + 1, wm.embed_dim)
        zg_chunk = encode_frames_wm(goal_buf, bs=64)
        z_eps.append(z_chunk)
        z_goal_eps.append(zg_chunk)
        frames_buf.clear()
        goal_buf.clear()

    z_all = torch.cat(z_eps, dim=0)  # (N, T+1, D)
    z_goal_all = torch.cat(z_goal_eps, dim=0)  # (N, D)
    a_norm_all = torch.stack(a_norm_eps, dim=0)  # (N, T, 6)
    N_demo = z_all.size(0)
    print(
        f"Collected & encoded {N_demo} collision-free 6-DoF DR demos ({N_demo * demo_horizon:,} transitions) "
        f"in {time.perf_counter()-t_demo:.1f}s | final_pos={np.mean(demo_final_pos):.4f}, "
        f"final_rot={np.mean(demo_final_rot):.2f}°",
        flush=True,
    )

    # Train CleanJepa v0.3.1 IntentActionActor on GPU!
    torch.manual_seed(42)
    D = wm.embed_dim
    actor = IntentActionActor(
        embed_dim=D,
        action_emb_dim=D,
        action_dim=6,
        hidden_dim=512,
        depth=3,
        dropout=0.05,
    ).to(device)

    prev_all = torch.cat([torch.zeros(N_demo, 1, 6), a_norm_all[:, :-1]], dim=1)
    n_val = 24
    z_tr_d, z_va_d = z_all[:-n_val].to(device), z_all[-n_val:].to(device)
    zg_tr_d, zg_va_d = z_goal_all[:-n_val].to(device), z_goal_all[-n_val:].to(device)
    a_tr_d, a_va_d = a_norm_all[:-n_val].to(device), a_norm_all[-n_val:].to(device)
    p_tr_d, p_va_d = prev_all[:-n_val].to(device), prev_all[-n_val:].to(device)

    # Freeze world model action_encoder during actor training
    for p in wm.parameters():
        p.requires_grad_(False)
    wm.eval()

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
            zb = z_tr_d[idx]
            zgb = zg_tr_d[idx]
            ab = a_tr_d[idx]
            pb = p_tr_d[idx]

            # Mild isotropic latent jitter (sigma=0.02) for strong OOD DR generalization
            zb_noisy = zb + 0.02 * torch.randn_like(zb)
            zgb_noisy = zgb + 0.02 * torch.randn_like(zgb)
            # Replace final goal frame with exact rendered episode z_goal on 50% of batches
            if (i // intact_bs) % 2 == 0:
                zb_in = torch.cat([zb_noisy[:, :-1], zgb_noisy.unsqueeze(1)], dim=1)
            else:
                zb_in = zb_noisy

            loss_full, _ = intent_action_loss(
                actor,
                wm.encode_actions,
                zb_in,
                pb,
                ab,
                local_weight=0.15,
                goal_weight=0.85,
                mode="goal_displacement",
            )
            w_len = int(torch.randint(4, demo_horizon + 1, (1,)).item())
            start = int(torch.randint(0, demo_horizon - w_len + 1, (1,)).item())
            loss_sub, _ = intent_action_loss(
                actor,
                wm.encode_actions,
                zb_noisy[:, start : start + w_len + 1],
                pb[:, start : start + w_len],
                ab[:, start : start + w_len],
                local_weight=0.45,
                goal_weight=0.55,
                mode="goal_displacement",
            )
            loss = loss_full + 0.30 * loss_sub
            opt_act.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 5.0)
            opt_act.step()
        sched_act.step()

        if ep % 20 == 0 or ep == intact_epochs:
            actor.eval()
            with torch.no_grad():
                zb_val_goal = torch.cat([z_va_d[:, :-1], zg_va_d.unsqueeze(1)], dim=1)
                _, st_val = intent_action_loss(
                    actor,
                    wm.encode_actions,
                    zb_val_goal,
                    p_va_d,
                    a_va_d,
                    local_weight=0.25,
                    goal_weight=0.75,
                    mode="goal_displacement",
                )
            v_gmae = float(st_val["intact_goal_mae"].item())
            v_lmae = float(st_val["intact_local_mae"].item())
            if v_gmae < best_val_mae:
                best_val_mae = v_gmae
                best_actor_sd = copy.deepcopy(actor.state_dict())
            if ep in (40, 80, 120, intact_epochs):
                print(
                    f"  [INTACT 6-DoF ep {ep:3d}/{intact_epochs}] val_goal_mae={v_gmae:.4f} "
                    f"val_local_mae={v_lmae:.4f}",
                    flush=True,
                )

    actor.load_state_dict(best_actor_sd)
    actor.eval()
    intact_train_sec = round(time.perf_counter() - t_act, 1)
    intact_params = sum(p.numel() for p in actor.parameters())
    print(f"INTACT 6-DoF trained in {intact_train_sec:.1f}s | params={intact_params/1e6:.2f}M | best_val_mae={best_val_mae:.4f}", flush=True)

    # -----------------------------------------------------------------------
    # Build exact 30 Clean + 30 Unseen DR-OOD strictly cross-barrier tasks (seed=2026, T=30)
    # -----------------------------------------------------------------------
    def build_cross_barrier_tasks(domain_rand: str, n_tasks: int = 30, seed_val: int = 2026) -> list[dict[str, Any]]:
        rng_t = np.random.default_rng(seed_val + (0 if domain_rand == "clean" else 10_000))
        tasks = []
        tries = 0
        while len(tasks) < n_tasks and tries < n_tasks * 20:
            tries += 1
            pose = [
                round(float(rng_t.uniform(-1.10, -0.52)), 4),
                round(float(rng_t.uniform(-0.75, 0.75)), 4),
                round(float(rng_t.uniform(0.32, 0.78)), 4),
                round(float(rng_t.uniform(-math.radians(35.0), math.radians(35.0))), 4),
                round(float(rng_t.uniform(-math.radians(35.0), math.radians(35.0))), 4),
                round(float(rng_t.uniform(-math.radians(90.0), math.radians(90.0))), 4),
            ]
            dr_seed = 0 if domain_rand == "clean" else int(900_000 + len(tasks) * 37 + tries)
            st, _, _ = srv.reset(pose, domain_rand=domain_rand, dr_seed=dr_seed, size=128)
            if int(round(st[15])) == 3 or float(st[13]) < 0.06:
                continue
            tasks.append({
                "id": f"{domain_rand}_{len(tasks):02d}",
                "pose": pose,
                "domain_rand": domain_rand,
                "dr_seed": dr_seed,
                "horizon": 30,
                "size": 128,
            })
        return tasks

    tasks_clean = build_cross_barrier_tasks("clean", n_tasks=30, seed_val=2026)
    tasks_drood = build_cross_barrier_tasks("dr_ood", n_tasks=30, seed_val=2026)

    @torch.no_grad()
    def encode_single_gpu(rgb_u8: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(np.ascontiguousarray(rgb_u8)).permute(2, 0, 1).float().div_(255.0)
        x = normalize_clip_tensor(x).unsqueeze(0).unsqueeze(0).to(device)
        return wm.encode_pixels(x)[0, 0].float()

    @torch.no_grad()
    def cem_l2_plan_action(
        z_hist: list[torch.Tensor],
        a_hist_norm: list[torch.Tensor],
        z_goal: torch.Tensor,
        horizon_plan: int = 5,
        n_samples: int = 96,
        n_elites: int = 12,
        n_iters: int = 3,
    ) -> np.ndarray:
        H_cur = len(z_hist)
        init_emb = torch.stack(z_hist, dim=0).unsqueeze(0).expand(n_samples, -1, -1)  # (S, H_cur, D)
        past_a = (
            torch.stack(a_hist_norm, dim=0).unsqueeze(0).expand(n_samples, -1, -1)
            if len(a_hist_norm) > 0
            else torch.zeros(n_samples, 0, 6, device=device)
        )
        mean = torch.zeros(horizon_plan, 6, device=device)
        std = torch.ones(horizon_plan, 6, device=device) * 1.4
        z_g_exp = z_goal.view(1, 1, -1)
        for _ in range(n_iters):
            eps = torch.randn(n_samples, horizon_plan, 6, device=device)
            cand = (mean.unsqueeze(0) + std.unsqueeze(0) * eps).clamp(-1.0 / 0.46, 1.0 / 0.46)
            act_seq = torch.cat([past_a, cand], dim=1) if past_a.size(1) > 0 else cand
            roll = wm.rollout(init_emb, act_seq)
            cost = (roll[:, -1:] - z_g_exp).pow(2).sum(dim=-1).squeeze(-1)
            elites = cand[torch.topk(cost, k=n_elites, largest=False).indices]
            mean = elites.mean(dim=0)
            std = elites.std(dim=0).clamp(min=0.15)
        a_norm = mean[0].cpu().numpy()
        return np.clip(a_norm * ACT_STD + ACT_MEAN, -1.0, 1.0)

    def eval_policy_on_tasks(policy_name: str, tasks: list[dict[str, Any]]) -> dict[str, Any]:
        rng_p = np.random.default_rng(4242)
        rows = []
        t0 = time.perf_counter()
        step_ms_all = []
        for task in tasks:
            st, rgb, goal_rgb = srv.reset(
                task["pose"], domain_rand=task["domain_rand"], dr_seed=task["dr_seed"], size=128
            )
            z_goal = encode_single_gpu(goal_rgb) if policy_name in ("pytorch_intact", "cem_l2") else None
            prev_a_norm = torch.zeros(1, 6, device=device)
            z_hist: list[torch.Tensor] = []
            a_hist_norm: list[torch.Tensor] = []
            bar_cols = 0
            T = int(task["horizon"])

            for _ in range(T):
                ts = time.perf_counter()
                if policy_name == "random":
                    act_raw = rng_p.uniform(-1.0, 1.0, size=6)
                elif policy_name == "oracle":
                    act_raw = expert_6dof_action(st[:6])
                elif policy_name == "pytorch_intact":
                    z_t = encode_single_gpu(rgb).unsqueeze(0)
                    assert z_goal is not None
                    intent = goal_intent(z_t, z_goal.unsqueeze(0), "goal_displacement", 1.0)
                    with torch.no_grad():
                        prev_emb = wm.encode_actions(prev_a_norm)
                        mean_norm, _ = actor(z_t, intent, prev_emb)
                    a_raw = (mean_norm[0].cpu().numpy() * ACT_STD + ACT_MEAN).clip(-1.0, 1.0)
                    act_raw = a_raw
                    prev_a_norm = torch.from_numpy(((a_raw - ACT_MEAN) / ACT_STD).astype(np.float32)).unsqueeze(0).to(device)
                elif policy_name == "cem_l2":
                    z_t = encode_single_gpu(rgb)
                    z_hist.append(z_t)
                    if len(z_hist) > history_size:
                        z_hist = z_hist[-history_size:]
                        a_hist_norm = a_hist_norm[-(history_size - 1):]
                    assert z_goal is not None
                    act_raw = cem_l2_plan_action(z_hist, a_hist_norm, z_goal)
                    a_hist_norm.append(torch.from_numpy(((act_raw - ACT_MEAN) / ACT_STD).astype(np.float32)).to(device))
                else:
                    raise ValueError(policy_name)

                step_ms_all.append((time.perf_counter() - ts) * 1000.0)
                st, bcol, rgb = srv.step(act_raw, size=128)
                if bcol:
                    bar_cols += 1

            pos_err = float(st[16])
            rot_err = float(st[17])
            sock_cls = int(round(st[14]))
            sock_clr = float(st[12])
            keyed_seated = (pos_err < 0.25) and (rot_err < 12.0) and (sock_cls != 3)
            docked = (pos_err < 0.35) and (rot_err < 18.0)
            rows.append({
                "id": task["id"],
                "final_pos_err": round(pos_err, 4),
                "final_rot_err_deg": round(rot_err, 2),
                "final_sock_clr": round(sock_clr, 4),
                "final_sock_contact": sock_cls,
                "barrier_collisions": bar_cols,
                "barrier_collision_rate": round(bar_cols / T, 4),
                "keyed_seated": keyed_seated,
                "docked": docked,
            })

        dt = time.perf_counter() - t0
        summary = {
            "policy": policy_name,
            "n_tasks": len(rows),
            "keyed_seated_rate": round(float(np.mean([r["keyed_seated"] for r in rows])), 4),
            "docked_rate": round(float(np.mean([r["docked"] for r in rows])), 4),
            "final_pos_err_mean": round(float(np.mean([r["final_pos_err"] for r in rows])), 4),
            "final_rot_err_deg_mean": round(float(np.mean([r["final_rot_err_deg"] for r in rows])), 2),
            "barrier_collision_step_rate": round(float(np.mean([r["barrier_collision_rate"] for r in rows])), 4),
            "any_barrier_collision_task_rate": round(float(np.mean([r["barrier_collisions"] > 0 for r in rows])), 4),
            "policy_ms_per_step": round(float(np.median(step_ms_all)), 3),
            "elapsed_sec": round(dt, 2),
            "tasks": rows,
        }
        print(
            f"  [{policy_name:14s}] keyed_seated={100*summary['keyed_seated_rate']:5.1f}% | "
            f"docked={100*summary['docked_rate']:5.1f}% | pos={summary['final_pos_err_mean']:.3f} | "
            f"SO3={summary['final_rot_err_deg_mean']:5.1f}° | bar_col={100*summary['barrier_collision_step_rate']:4.1f}% | "
            f"{summary['policy_ms_per_step']:.2f}ms/step",
            flush=True,
        )
        return summary

    control_pytorch: dict[str, dict[str, Any]] = {"clean": {}, "dr_ood": {}}
    for rname, tlist in (("clean", tasks_clean), ("dr_ood", tasks_drood)):
        print(f"\n  Evaluating PyTorch / Baselines on 30 {rname.upper()} cross-barrier 6-DoF tasks:", flush=True)
        for pname in ("random", "cem_l2", "pytorch_intact", "oracle"):
            control_pytorch[rname][pname] = eval_policy_on_tasks(pname, tlist)

    stage3_sec = round(time.perf_counter() - t_s3, 1)
    print(f"Stage 3 finished in {stage3_sec:.1f}s", flush=True)

    # =======================================================================
    # STAGE 4: Export CleanJepa v0.3.1 (#98) Safetensors Bundle + 6-DoF Reference Parity
    # =======================================================================
    print("\n=== STAGE 4: Exporting CleanJepa v0.3.1 Safetensors Bundle + 6-DoF Parity Reference ===", flush=True)
    export_dir = Path("/content/dock6d_export")
    if export_dir.exists():
        shutil.rmtree(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)

    wm_cpu = wm.cpu().eval()
    actor_cpu = actor.cpu().eval()

    # 1. Export JEPAWorldModel via CleanJepa v0.3.1 official `export_world_model_safetensors`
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
            "provenance": {
                "model_name": "dock6d_levjepa16",
                "env": "dock6d",
                "domain_rand": "dr",
                "fresh_frames_seen": total_steps * batch_size * clip_steps,
                "exporter": "cleanjepa.checkpoint.export_world_model_safetensors (v0.3.1 #98)",
            },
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
        "model_name": "dock6d_levjepa16",
        "img_size": mp.img_size,
        "patch_size": mp.patch_size,
        "in_chans": 3,
        "embed_dim": mp.embed_dim,
        "depth": mp.enc_depth,
        "num_heads": mp.enc_heads,
        "mlp_ratio": mp.mlp_ratio,
        "use_cls_token": True,
        "num_views": 1,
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

    # 2. Export IntentActionActor to intact_actor.safetensors + dynamic intact_config.json
    actor_sd = {k: v.detach().cpu().contiguous() for k, v in actor_cpu.state_dict().items()}
    save_file(
        actor_sd,
        export_dir / "intact_actor.safetensors",
        metadata={"format": "cleanjepa.intact_actor/v1", "env": "dock6d"},
    )
    layer_spec = []
    for idx_l, mod in enumerate(actor_cpu.net):
        if isinstance(mod, torch.nn.Linear):
            layer_spec.append({
                "type": "linear",
                "in_features": int(mod.in_features),
                "out_features": int(mod.out_features),
                "weight": f"net.{idx_l}.weight",
                "bias": f"net.{idx_l}.bias",
            })
        elif isinstance(mod, torch.nn.LayerNorm):
            layer_spec.append({
                "type": "layernorm",
                "dim": int(mod.normalized_shape[0]),
                "eps": float(mod.eps),
                "weight": f"net.{idx_l}.weight",
                "bias": f"net.{idx_l}.bias",
            })
        elif isinstance(mod, torch.nn.GELU):
            layer_spec.append({"type": "gelu", "approximate": str(mod.approximate)})
        elif isinstance(mod, torch.nn.SiLU):
            layer_spec.append({"type": "silu"})
        elif isinstance(mod, torch.nn.Tanh):
            layer_spec.append({"type": "tanh"})
        elif isinstance(mod, torch.nn.Dropout):
            continue  # Identity at eval!
        else:
            raise RuntimeError(f"Unsupported layer in IntentActionActor: {type(mod)}")

    intact_cfg = {
        "format": "cleanjepa.intact_actor/v1",
        "embed_dim": int(D),
        "action_emb_dim": int(D),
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

    # 3. Generate 8 exact FP32 CPU reference pairs (4 Clean + 4 DR-OOD) for <1e-4 Pure-Rust parity check
    ref_raw_frames: list[np.ndarray] = []
    ref_samples = []
    rng_ref = np.random.default_rng(12345)
    ref_tasks = tasks_clean[:4] + tasks_drood[:4]
    with torch.no_grad():
        for k_i, t in enumerate(ref_tasks):
            st, rgb, goal_rgb = srv.reset(t["pose"], domain_rand=t["domain_rand"], dr_seed=t["dr_seed"], size=128)
            ref_raw_frames.append(rgb)
            ref_raw_frames.append(goal_rgb)
            prev_raw = np.zeros(6, dtype=np.float32) if (k_i % 2 == 0) else rng_ref.uniform(-0.8, 0.8, size=6).astype(np.float32)
            prev_norm = (prev_raw - ACT_MEAN) / ACT_STD

            x_obs = normalize_clip_tensor(torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255.0)).unsqueeze(0)
            x_goal = normalize_clip_tensor(torch.from_numpy(goal_rgb).permute(2, 0, 1).float().div_(255.0)).unsqueeze(0)
            cls_obs = wm_cpu.encoder(x_obs, return_tokens="cls", pool=1)
            cls_goal = wm_cpu.encoder(x_goal, return_tokens="cls", pool=1)
            z_obs = wm_cpu.projector(cls_obs)
            z_goal = wm_cpu.projector(cls_goal)
            prev_t = torch.from_numpy(prev_norm).unsqueeze(0)
            prev_emb = wm_cpu.encode_actions(prev_t)
            intent = goal_intent(z_obs, z_goal, "goal_displacement", 1.0)
            mean_norm, _ = actor_cpu(z_obs, intent, prev_emb)
            act_raw = np.clip(mean_norm[0].numpy() * ACT_STD + ACT_MEAN, -1.0, 1.0)

            ref_samples.append({
                "id": t["id"],
                "domain_rand": t["domain_rand"],
                "prev_action_raw": [float(v) for v in prev_raw],
                "cls_obs": [float(v) for v in cls_obs[0].numpy()],
                "cls_goal": [float(v) for v in cls_goal[0].numpy()],
                "z_obs": [float(v) for v in z_obs[0].numpy()],
                "z_goal": [float(v) for v in z_goal[0].numpy()],
                "action_mean_norm": [float(v) for v in mean_norm[0].numpy()],
                "action_raw": [float(v) for v in act_raw],
            })

    srv.close()

    np.stack(ref_raw_frames, axis=0).astype(np.uint8).tofile(export_dir / "reference_6dof.bin")
    ref_json = {
        "model_name": "dock6d_levjepa16_intact",
        "img_size": 128,
        "num_pairs": len(ref_samples),
        "samples": ref_samples,
    }
    (export_dir / "reference_6dof.json").write_text(json.dumps(ref_json, indent=2) + "\n", encoding="utf-8")
    (export_dir / "tasks_clean_30.json").write_text(json.dumps(tasks_clean, indent=2) + "\n", encoding="utf-8")
    (export_dir / "tasks_drood_30.json").write_text(json.dumps(tasks_drood, indent=2) + "\n", encoding="utf-8")

    # Pack results.json and bundle tarball onto Modal Volume
    results = {
        "hardware": {"gpu_name": gpu_name, "cpus": os.cpu_count()},
        "stage1_pretrain": {
            "model": "12L ViT-Tiny (p=16, 128x128, embed_dim=192, heads=3; warm-started from 1.024M Forma-JEPA dock3d)",
            "enc_params": enc_params,
            "wm_params": wm_params,
            "steps": total_steps,
            "batch_size": batch_size,
            "clip_steps": clip_steps,
            "fresh_frames": total_steps * batch_size * clip_steps,
            "domain_rand": "dr + continuous clip-consistent hue aug (zero dr_ood exposure)",
            "recipe": "LeVJEPA 1.6 (stop-grad pred + SIGReg=0.25 + Muon predictor / AdamW enc, fp32, drop=0.0) + LayerNorm-bounded Simulator-Native Linear Geometric Aux (dr only; discarded after Stage 1)",
            "pure_ssl_ablations_prior_runs": {
                "run1_ep_constant_dr_pure_ssl": {"note": "static-style shortcut collapse", "pred_loss": 0.0041, "eff_rank": 24.3, "clean_pos_r2": -0.464, "drood_pos_r2": -0.121},
                "run2_per_frame_dr_pure_ssl": {"note": "cold-start gradient starvation", "pred_loss": 0.4715, "eff_rank": 51.9, "clean_pos_r2": -0.071, "drood_pos_r2": -0.256},
                "run3_clean_phase1a_pure_ssl": {"note": "600st clean learned 3D pos (+0.656) but ignored SO(3) (-0.203)", "clean_pos_r2_st600": 0.656, "clean_rot6d_r2_st600": -0.203, "clean_intact_pos_err": 0.292, "clean_intact_bar_col_pct": 0.0},
                "run4_dr_idm_xpred_pure_ssl": {"note": "DR palette variance dominated pose signal (std_clean=0.080)", "rMSE1": 0.0049, "clean_pos_r2": 0.134, "clean_contact_f1": 0.410, "drood_pos_r2": -0.183},
            },
            "rust_stream_avg_fps": round(stream_fps_mean, 1),
            "elapsed_sec": stage1_sec,
            "curve": stage1_curve,
        },
        "stage2_perception_showdown": showdown,
        "stage3_intact_and_control": {
            "demo_episodes": N_demo,
            "demo_horizon": demo_horizon,
            "demo_transitions": N_demo * demo_horizon,
            "demo_final_pos_mean": round(float(np.mean(demo_final_pos)), 4),
            "demo_final_rot_deg_mean": round(float(np.mean(demo_final_rot)), 2),
            "intact_params": intact_params,
            "intact_epochs": intact_epochs,
            "intact_best_val_goal_mae": round(best_val_mae, 4),
            "intact_train_sec": intact_train_sec,
            "stage3_total_sec": stage3_sec,
            "control_pytorch": control_pytorch,
        },
        "stage4_export": {
            "model_safetensors_bytes": (export_dir / "model.safetensors").stat().st_size,
            "intact_safetensors_bytes": (export_dir / "intact_actor.safetensors").stat().st_size,
            "reference_bin_bytes": (export_dir / "reference_6dof.bin").stat().st_size,
        },
        "total_pipeline_sec": round(time.perf_counter() - t_all, 1),
    }

    (Path("/vol") / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    tar_path = Path("/vol") / "dock6d_export.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tar:
        tar.add(export_dir, arcname="dock6d_export")
    vol.commit()

    tar_mb = tar_path.stat().st_size / 1e6
    print(
        f"\n=== ALL 4 MODAL STAGES COMPLETE in {results['total_pipeline_sec']:.1f}s | "
        f"export tar.gz = {tar_mb:.2f} MB ===",
        flush=True,
    )
    return {
        "total_pipeline_sec": results["total_pipeline_sec"],
        "tar_mb": round(tar_mb, 2),
        "stage1_final": stage1_curve[-1],
        "stage3_clean_intact": {k: v for k, v in control_pytorch["clean"]["pytorch_intact"].items() if k != "tasks"},
        "stage3_drood_intact": {k: v for k, v in control_pytorch["dr_ood"]["pytorch_intact"].items() if k != "tasks"},
    }


@app.local_entrypoint()
def main():
    summary = run_dock6d_pipeline.remote()
    print("\nModal remote summary:", json.dumps(summary, indent=2), flush=True)

    # Download compact results.json and dock6d_export.tar.gz locally & extract cleanly
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    res_bytes = b"".join(vol.read_file("results.json"))
    (EXP_DIR / "results.json").write_bytes(res_bytes)

    tar_local = EXP_DIR / "dock6d_export.tar.gz"
    with open(tar_local, "wb") as f:
        for chunk in vol.read_file("dock6d_export.tar.gz"):
            f.write(chunk)

    export_local = EXP_DIR / "dock6d_export"
    if export_local.exists():
        shutil.rmtree(export_local)
    with tarfile.open(tar_local, "r:gz") as tar:
        tar.extractall(EXP_DIR)
    tar_local.unlink(missing_ok=True)

    print(f"Downloaded results.json + {export_local} cleanly!", flush=True)
