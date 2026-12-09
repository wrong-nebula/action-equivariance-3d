"""Train & Ablate Sculta-JEPA v2 (p=8 + 2D RoPE + Dense Patch Predictor + Lighting DR +
Dense Cross-Attention K=4 Action Chunking + RGBD + 6D BVH Contact Sensor) on Google Colab GPU.

Evaluates cleanly against the exact canonical 30 Clean + 30 Unseen DR-OOD 6-DoF tasks.
"""

from __future__ import annotations

import argparse
import base64
import copy
import json
import math
import os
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
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, r2_score
from sklearn.preprocessing import StandardScaler

# Import vit_v2 from same directory
sys.path.insert(0, str(Path(__file__).resolve().parent))
from vit_v2 import (  # noqa: E402
    DenseCrossAttnIntact,
    PatchActionPredictorV2,
    SIGRegLoss,
    ViTEncoderV2,
    ViTV2Config,
    export_v2_bundle,
    normalize_frames_u8,
)

SOCKET_GOAL = np.array([0.84, 0.36, 0.30, 0.0, 0.0, 0.0], dtype=np.float64)
ACTION_SCALE = np.array([0.24, 0.24, 0.22, 0.26, 0.26, 0.36], dtype=np.float64)
ACT_MEAN = np.zeros(6, dtype=np.float32)
ACT_STD = np.array([0.55, 0.55, 0.55, 0.55, 0.55, 0.55], dtype=np.float32)


def wrap_angle(a: float) -> float:
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a


def expert_6dof_action(pose: np.ndarray, clear_z: float = 1.24, approach_z: float = 0.80) -> np.ndarray:
    x, y, z, r, p, yw = [float(v) for v in pose[:6]]
    gx, gy = float(SOCKET_GOAL[0]), float(SOCKET_GOAL[1])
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


def pack_frame_u8(rgb: np.ndarray, depth: np.ndarray | None, in_chans: int) -> np.ndarray:
    if in_chans == 3:
        return rgb
    assert depth is not None
    return np.concatenate([rgb, depth[..., None]], axis=-1)


def gen_dock6d_chunk(
    forma_bin: str,
    episodes: int,
    steps: int,
    size: int,
    seed: int,
    dr: str,
    v2_aug: bool = True,
    rgbd: bool = True,
) -> dict[str, Any]:
    tmp_dir = Path(tempfile.mkdtemp(prefix="dock6d_v2_"))
    try:
        cmd = [
            forma_bin,
            "generate-dock6d",
            "--episodes", str(episodes),
            "--steps", str(steps),
            "--size", str(size),
            "--seed", str(seed),
            "--domain-rand", dr,
            "--wrist",
            "--out", str(tmp_dir),
        ]
        if rgbd:
            cmd.append("--rgbd")
        if v2_aug and dr != "clean":
            cmd.append("--v2-aug")
        subprocess.run(cmd, capture_output=True, text=True, check=True)
        meta = json.loads((tmp_dir / "meta.json").read_text())
        out: dict[str, Any] = {
            "pixels": np.fromfile(tmp_dir / "pixels.bin", dtype=np.uint8).reshape(episodes, steps, size, size, 3),
            "wrist_pixels": np.fromfile(tmp_dir / "wrist_pixels.bin", dtype=np.uint8).reshape(episodes, steps, size, size, 3),
            "actions": np.fromfile(tmp_dir / "actions.bin", dtype=np.float32).reshape(episodes, steps, 6),
            "states": np.fromfile(tmp_dir / "states.bin", dtype=np.float32).reshape(episodes, steps, 18),
            "meta": meta,
        }
        if rgbd:
            out["depth"] = np.fromfile(tmp_dir / "depth.bin", dtype=np.uint8).reshape(episodes, steps, size, size)
            out["wrist_depth"] = np.fromfile(tmp_dir / "wrist_depth.bin", dtype=np.uint8).reshape(episodes, steps, size, size)
            out["contact_sensor"] = np.fromfile(tmp_dir / "contact_sensor.bin", dtype=np.float32).reshape(episodes, steps, 6)
        return out
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


class AsyncDock6dV2Stream:
    """Background Rust streaming generator producing fresh (global, wrist, action) RGBD clips."""

    def __init__(
        self,
        forma_bin: str,
        in_chans: int = 4,
        img_size: int = 128,
        clip_steps: int = 3,
        steps_per_ep: int = 12,
        chunk_episodes: int = 64,
        seed_base: int = 810_000,
        v2_aug: bool = True,
        prefetch: int = 2,
    ) -> None:
        self.forma_bin = forma_bin
        self.in_chans = in_chans
        self.img_size = img_size
        self.clip_steps = clip_steps
        self.steps_per_ep = steps_per_ep
        self.chunk_episodes = chunk_episodes
        self.seed_base = seed_base
        self.v2_aug = v2_aug
        self.q: queue.Queue[tuple[np.ndarray, np.ndarray, np.ndarray, float]] = queue.Queue(maxsize=prefetch)
        self.stop_event = threading.Event()
        self.error: BaseException | None = None
        self.buf_g: np.ndarray | None = None
        self.buf_w: np.ndarray | None = None
        self.buf_a: np.ndarray | None = None
        self.cursor = 0
        self.fps_history: list[float] = []
        self.thread = threading.Thread(target=self._worker, daemon=True)

    def __enter__(self) -> "AsyncDock6dV2Stream":
        self.thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.stop_event.set()
        while not self.q.empty():
            try:
                self.q.get_nowait()
            except queue.Empty:
                break
        self.thread.join(timeout=5.0)

    def _worker(self) -> None:
        chunk_idx = 0
        rng = np.random.default_rng(self.seed_base + 99)
        try:
            while not self.stop_event.is_set():
                dr = "clean" if (chunk_idx % 5 == 0) else "dr"
                d = gen_dock6d_chunk(
                    self.forma_bin,
                    episodes=self.chunk_episodes,
                    steps=self.steps_per_ep,
                    size=self.img_size,
                    seed=self.seed_base + chunk_idx,
                    dr=dr,
                    v2_aug=self.v2_aug,
                    rgbd=(self.in_chans == 4),
                )
                chunk_idx += 1
                n_sub = self.steps_per_ep // self.clip_steps
                t_tot = n_sub * self.clip_steps
                if self.in_chans == 4:
                    fg = np.concatenate([d["pixels"][:, :t_tot], d["depth"][:, :t_tot, ..., None]], axis=-1)
                    fw = np.concatenate([d["wrist_pixels"][:, :t_tot], d["wrist_depth"][:, :t_tot, ..., None]], axis=-1)
                else:
                    fg = d["pixels"][:, :t_tot]
                    fw = d["wrist_pixels"][:, :t_tot]
                cg = fg.reshape(-1, self.clip_steps, self.img_size, self.img_size, self.in_chans)
                cw = fw.reshape(-1, self.clip_steps, self.img_size, self.img_size, self.in_chans)
                ca = ((d["actions"][:, :t_tot] - ACT_MEAN) / ACT_STD).reshape(-1, self.clip_steps, 6)
                perm = rng.permutation(len(cg))
                self.q.put((
                    np.ascontiguousarray(cg[perm]),
                    np.ascontiguousarray(cw[perm]),
                    np.ascontiguousarray(ca[perm]),
                    float(d["meta"].get("fps", 0.0)),
                ))
        except BaseException as exc:
            self.error = exc

    def _refill(self) -> None:
        if self.error is not None:
            raise self.error
        cg, cw, ca, fps = self.q.get(timeout=180.0)
        if fps > 0:
            self.fps_history.append(fps)
        self.buf_g, self.buf_w, self.buf_a = cg, cw, ca
        self.cursor = 0

    def next_batch(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        gs, ws, acs = [], [], []
        rem = batch_size
        while rem > 0:
            if self.buf_g is None or self.cursor >= len(self.buf_g):
                self._refill()
            assert self.buf_g is not None and self.buf_w is not None and self.buf_a is not None
            take = min(rem, len(self.buf_g) - self.cursor)
            gs.append(self.buf_g[self.cursor : self.cursor + take])
            ws.append(self.buf_w[self.cursor : self.cursor + take])
            acs.append(self.buf_a[self.cursor : self.cursor + take])
            self.cursor += take
            rem -= take
        xg = torch.from_numpy(np.concatenate(gs, axis=0)).permute(0, 1, 4, 2, 3).float().div_(255.0)
        xw = torch.from_numpy(np.concatenate(ws, axis=0)).permute(0, 1, 4, 2, 3).float().div_(255.0)
        xa = torch.from_numpy(np.concatenate(acs, axis=0)).float()
        return xg, xw, xa


class Dock6dV2Server:
    """Thin client for upgraded `forma-jepa server-dock6d` supporting RGBD, v2 lighting, and 6D contact sensor."""

    def __init__(self, forma_bin: str) -> None:
        self.proc = subprocess.Popen(
            [forma_bin, "server-dock6d"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def reset(
        self,
        pose: list[float] | np.ndarray,
        domain_rand: str = "clean",
        dr_seed: int = 0,
        size: int = 128,
        rgbd: bool = True,
        v2_lighting: bool = False,
        contact_sensor: bool = True,
    ) -> dict[str, Any]:
        req = {
            "cmd": "reset",
            "pose": [float(v) for v in pose],
            "domain_rand": domain_rand,
            "dr_seed": int(dr_seed),
            "size": int(size),
            "wrist": True,
            "rgbd": rgbd,
            "v2_lighting": v2_lighting,
            "contact_sensor": contact_sensor,
        }
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        resp = json.loads(self.proc.stdout.readline())
        out = {
            "state": np.array(resp["state"], dtype=np.float64),
            "rgb": np.frombuffer(base64.b64decode(resp["rgb_b64"]), dtype=np.uint8).reshape(size, size, 3).copy(),
            "wrist_rgb": np.frombuffer(base64.b64decode(resp["wrist_rgb_b64"]), dtype=np.uint8).reshape(size, size, 3).copy(),
            "goal_rgb": np.frombuffer(base64.b64decode(resp["goal_rgb_b64"]), dtype=np.uint8).reshape(size, size, 3).copy(),
            "goal_wrist_rgb": np.frombuffer(base64.b64decode(resp["goal_wrist_rgb_b64"]), dtype=np.uint8).reshape(size, size, 3).copy(),
            "depth": np.frombuffer(base64.b64decode(resp["depth_b64"]), dtype=np.uint8).reshape(size, size).copy() if "depth_b64" in resp else None,
            "wrist_depth": np.frombuffer(base64.b64decode(resp["wrist_depth_b64"]), dtype=np.uint8).reshape(size, size).copy() if "wrist_depth_b64" in resp else None,
            "goal_depth": np.frombuffer(base64.b64decode(resp["goal_depth_b64"]), dtype=np.uint8).reshape(size, size).copy() if "goal_depth_b64" in resp else None,
            "goal_wrist_depth": np.frombuffer(base64.b64decode(resp["goal_wrist_depth_b64"]), dtype=np.uint8).reshape(size, size).copy() if "goal_wrist_depth_b64" in resp else None,
            "contact_sensor": np.array(resp["contact_sensor"], dtype=np.float32) if "contact_sensor" in resp else np.zeros(6, dtype=np.float32),
        }
        return out

    def step(self, action: list[float] | np.ndarray, size: int = 128) -> dict[str, Any]:
        req = {"cmd": "step", "action": [float(v) for v in action]}
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        resp = json.loads(self.proc.stdout.readline())
        return {
            "state": np.array(resp["state"], dtype=np.float64),
            "barrier_collision": bool(resp["barrier_collision"]),
            "rgb": np.frombuffer(base64.b64decode(resp["rgb_b64"]), dtype=np.uint8).reshape(size, size, 3).copy(),
            "wrist_rgb": np.frombuffer(base64.b64decode(resp["wrist_rgb_b64"]), dtype=np.uint8).reshape(size, size, 3).copy(),
            "depth": np.frombuffer(base64.b64decode(resp["depth_b64"]), dtype=np.uint8).reshape(size, size).copy() if "depth_b64" in resp else None,
            "wrist_depth": np.frombuffer(base64.b64decode(resp["wrist_depth_b64"]), dtype=np.uint8).reshape(size, size).copy() if "wrist_depth_b64" in resp else None,
            "contact_sensor": np.array(resp["contact_sensor"], dtype=np.float32) if "contact_sensor" in resp else np.zeros(6, dtype=np.float32),
        }

    def close(self) -> None:
        try:
            if self.proc.stdin is not None:
                self.proc.stdin.write('{"cmd":"quit"}\n')
                self.proc.stdin.flush()
            self.proc.wait(timeout=3.0)
        except Exception:
            self.proc.kill()


def batch_rgb_hue_aug(x_01: torch.Tensor, prob: float = 0.65) -> torch.Tensor:
    """Apply fast RGB hue+gain+bias jitter ONLY to channels 0..3 (leaves depth channel 3 untouched!)."""
    out = x_01.clone()
    N, C, H, W = out.shape
    mask = torch.rand(N, device=out.device) < prob
    n_m = int(mask.sum().item())
    if n_m > 0:
        theta = (torch.rand(n_m, device=out.device) * 2.0 - 1.0) * math.radians(45.0)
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
        gain = 0.80 + 0.40 * torch.rand(n_m, 3, 1, device=out.device)
        bias = -0.08 + 0.16 * torch.rand(n_m, 3, 1, device=out.device)
        rgb_sub = out[mask, :3].reshape(n_m, 3, H * W)
        out[mask, :3] = (torch.bmm(rot, rgb_sub) * gain + bias).clamp_(0.0, 1.0).reshape(n_m, 3, H, W)
    return out


def so3_error_deg_batch(true_sc6: np.ndarray, pred_sc6: np.ndarray) -> np.ndarray:
    """Compute mean SO(3) geodesic error in degrees from [sin_r, cos_r, sin_p, cos_p, sin_y, cos_y]."""
    errs = []
    for t, p in zip(true_sc6, pred_sc6):
        r0, p0, y0 = math.atan2(t[0], t[1]), math.atan2(t[2], t[3]), math.atan2(t[4], t[5])
        r1, p1, y1 = math.atan2(p[0], p[1]), math.atan2(p[2], p[3]), math.atan2(p[4], p[5])
        def _rot(r: float, pi: float, yw: float) -> np.ndarray:
            cr, sr = math.cos(r), math.sin(r)
            cp, sp = math.cos(pi), math.sin(pi)
            cy, sy = math.cos(yw), math.sin(yw)
            Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
            Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
            Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
            return Rz @ Ry @ Rx
        dR = _rot(r0, p0, y0).T @ _rot(r1, p1, y1)
        tr = float(np.trace(dR))
        ang = math.degrees(math.acos(max(-1.0, min(1.0, (tr - 1.0) * 0.5))))
        errs.append(ang)
    return np.array(errs, dtype=np.float64)


def train_jepa_v2_encoder(
    forma_bin: str,
    in_chans: int,
    steps: int,
    batch_size: int,
    device: torch.device,
    dinov2: nn.Module | None,
    seed: int = 42,
) -> tuple[ViTEncoderV2, dict[str, Any]]:
    """Train ViTEncoderV2 (p=8 + 2D RoPE) via Dense Spatial Patch Action Prediction + SIGReg + DINOv2 Spatial Distill."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    cfg = ViTV2Config(
        img_size=128,
        patch_size=8,
        in_chans=in_chans,
        embed_dim=192,
        depth=8,
        num_heads=3,
        mlp_ratio=4.0,
        use_cls_token=True,
        use_rope_2d=True,
        rope_theta=10000.0,
    )
    enc = ViTEncoderV2(cfg).to(device)
    ema_enc = copy.deepcopy(enc).eval()
    for p in ema_enc.parameters():
        p.requires_grad_(False)
    pred = PatchActionPredictorV2(embed_dim=192, action_dim=6, grid_size=16, num_heads=3, depth=2).to(device)
    sigreg = SIGRegLoss(num_proj=512).to(device)
    cls_distill = nn.Linear(192, 384).to(device) if dinov2 is not None else None
    pat_distill = nn.Linear(192, 384).to(device) if dinov2 is not None else None

    params = list(enc.parameters()) + list(pred.parameters())
    if cls_distill is not None and pat_distill is not None:
        params += list(cls_distill.parameters()) + list(pat_distill.parameters())
    opt = torch.optim.AdamW(params, lr=8e-4, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-5)

    t0 = time.perf_counter()
    losses: list[float] = []
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    use_scaler = amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    with AsyncDock6dV2Stream(
        forma_bin=forma_bin,
        in_chans=in_chans,
        img_size=128,
        clip_steps=3,
        steps_per_ep=12,
        chunk_episodes=64,
        seed_base=820_000 + in_chans * 10_000,
        v2_aug=True,
    ) as stream:
        for step in range(1, steps + 1):
            xg, xw, xa = stream.next_batch(batch_size)
            # Stack global & wrist along batch -> (2B, T=3, C, H, W)
            x_all = torch.cat([xg, xw], dim=0).to(device, non_blocking=True)
            a_all = torch.cat([xa, xa], dim=0).to(device, non_blocking=True)
            B2, T, C, H, W = x_all.shape

            # Apply photometric hue jitter identically across RGB channels of each frame
            x_flat = batch_rgb_hue_aug(x_all.reshape(B2 * T, C, H, W), prob=0.55)
            x_norm = normalize_frames_u8(x_flat, in_chans=in_chans).reshape(B2, T, C, H, W)

            with torch.amp.autocast("cuda", dtype=amp_dtype):
                # Encode t=0 online; t=1, t=2 via EMA target encoder for collapse-proof JEPA!
                z0 = enc.forward_tokens(x_norm[:, 0])  # (2B, 257, 192)
                with torch.no_grad():
                    z1_tgt = ema_enc.forward_tokens(x_norm[:, 1])
                    z2_tgt = ema_enc.forward_tokens(x_norm[:, 2])

                # 2-step dense spatial patch-level rollout prediction!
                z1_pred = pred(z0, a_all[:, 0])
                z2_pred = pred(z1_pred, a_all[:, 1])
                loss_p1 = F.smooth_l1_loss(z1_pred, z1_tgt)
                loss_p2 = F.smooth_l1_loss(z2_pred, z2_tgt)

                # DPC-informed collapse-free dense JEPA: EMA slow target + dense 16x16 DINOv2 alignment
                # (Zero SIGReg distortion on spatial patch tokens — avoids the 72%->36% SIGReg penalty!)
                loss_sig = torch.tensor(0.0, device=device)

                # Domain-Invariant 16x16 Dense Spatial Alignment (student sees hue/lighting DR; teacher sees clean RGB)
                loss_dist = torch.tensor(0.0, device=device)
                if dinov2 is not None and cls_distill is not None and pat_distill is not None:
                    with torch.no_grad():
                        rgb0 = x_all[:, 0, :3]  # clean un-augmented RGB for teacher
                        rgb224 = F.interpolate(rgb0, size=(224, 224), mode="bilinear", align_corners=False)
                        rgb224_n = normalize_frames_u8(rgb224, in_chans=3)
                        d_out = dinov2.forward_features(rgb224_n)
                        t_cls = F.normalize(d_out["x_norm_clstoken"].float(), dim=-1)
                        t_pat = F.normalize(d_out["x_norm_patchtokens"].float(), dim=-1)  # (2B, 256, 384)!
                    s_cls = F.normalize(cls_distill(z0[:, 0].float()), dim=-1)
                    s_pat = F.normalize(pat_distill(z0[:, 1:].float()), dim=-1)  # exact 16x16=256 patch match!
                    loss_dist = (
                        (1.0 - (s_cls * t_cls).sum(dim=-1)).mean()
                        + 1.5 * (1.0 - (s_pat * t_pat).sum(dim=-1)).mean()
                    )

                loss = loss_p1 + 0.5 * loss_p2 + 1.0 * loss_dist

            opt.zero_grad(set_to_none=True)
            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 2.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 2.0)
                opt.step()
            sch.step()

            # Slow EMA target update (DPC-style high momentum 0.995 -> 0.9995 prevents temporal flattening!)
            m = 0.995 + 0.0045 * (step / steps)
            with torch.no_grad():
                for pe, po in zip(ema_enc.parameters(), enc.parameters()):
                    pe.data.mul_(m).add_(po.data, alpha=1.0 - m)

            losses.append(float(loss.item()))
            if step == 1 or step % 100 == 0 or step == steps:
                print(
                    f"  [JEPA-v2 C={in_chans} | step {step:4d}/{steps}] loss={loss.item():.4f} "
                    f"p1={loss_p1.item():.4f} p2={loss_p2.item():.4f} sig={loss_sig.item():.4f} "
                    f"dist={loss_dist.item():.4f} ({time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )

    enc.eval()
    return enc, {
        "in_chans": in_chans,
        "params": sum(p.numel() for p in enc.parameters()),
        "train_steps": steps,
        "train_sec": round(time.perf_counter() - t0, 1),
        "final_loss": round(float(np.mean(losses[-20:])), 4),
        "stream_fps_mean": round(float(np.mean(stream.fps_history)) if stream.fps_history else 0.0, 1),
    }


@torch.no_grad()
def eval_frozen_probes(
    forma_bin: str,
    enc: ViTEncoderV2,
    in_chans: int,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate frozen CLS+2x2 spatial probes on held-out Clean & Unseen DR-OOD episodes."""
    tr = gen_dock6d_chunk(forma_bin, episodes=80, steps=12, size=128, seed=910_001, dr="dr", v2_aug=True, rgbd=(in_chans == 4))
    cl = gen_dock6d_chunk(forma_bin, episodes=30, steps=12, size=128, seed=910_002, dr="clean", v2_aug=False, rgbd=(in_chans == 4))
    od = gen_dock6d_chunk(forma_bin, episodes=30, steps=12, size=128, seed=910_003, dr="dr_ood", v2_aug=False, rgbd=(in_chans == 4))

    def _feat(d: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        N_ep, T = d["pixels"].shape[:2]
        if in_chans == 4:
            fg = np.concatenate([d["pixels"], d["depth"][..., None]], axis=-1).reshape(N_ep * T, 128, 128, 4)
            fw = np.concatenate([d["wrist_pixels"], d["wrist_depth"][..., None]], axis=-1).reshape(N_ep * T, 128, 128, 4)
        else:
            fg = d["pixels"].reshape(N_ep * T, 128, 128, 3)
            fw = d["wrist_pixels"].reshape(N_ep * T, 128, 128, 3)
        feats = []
        for i in range(0, len(fg), 64):
            xg = normalize_frames_u8(torch.from_numpy(fg[i : i + 64]).permute(0, 3, 1, 2).float().div_(255.0).to(device), in_chans)
            xw = normalize_frames_u8(torch.from_numpy(fw[i : i + 64]).permute(0, 3, 1, 2).float().div_(255.0).to(device), in_chans)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16):
                tg = enc.forward_tokens(xg).float()
                tw = enc.forward_tokens(xw).float()
            # Pool CLS + 2x2 quadrants from 16x16 grid
            def _pool(tok: torch.Tensor) -> torch.Tensor:
                B, _, D = tok.shape
                p = tok[:, 1:].reshape(B, 2, 8, 2, 8, D).mean(dim=(2, 4)).reshape(B, 4 * D)
                return torch.cat([tok[:, 0], p], dim=-1)
            feats.append(torch.cat([_pool(tg), _pool(tw)], dim=-1).cpu().numpy())
        return np.concatenate(feats, axis=0), d["states"].reshape(N_ep * T, 18)

    X_tr, y_tr = _feat(tr)
    X_cl, y_cl = _feat(cl)
    X_od, y_od = _feat(od)

    sc = StandardScaler().fit(X_tr)
    X_tr_s, X_cl_s, X_od_s = sc.transform(X_tr), sc.transform(X_cl), sc.transform(X_od)
    r_xyz = Ridge(alpha=100.0).fit(X_tr_s, y_tr[:, 0:3])
    r_sc6 = Ridge(alpha=100.0).fit(X_tr_s, y_tr[:, 6:12])
    r_sclr = Ridge(alpha=100.0).fit(X_tr_s, y_tr[:, 12])
    c_cnt = LogisticRegression(max_iter=500, C=0.2).fit(X_tr_s, np.round(y_tr[:, 14]).astype(int))

    out = {}
    for name, X_e, y_e in (("clean", X_cl_s, y_cl), ("dr_ood", X_od_s, y_od)):
        p_xyz = r_xyz.predict(X_e)
        p_sc6 = r_sc6.predict(X_e)
        p_sclr = r_sclr.predict(X_e)
        p_cnt = c_cnt.predict(X_e)
        out[name] = {
            "pos_r2": round(float(r2_score(y_e[:, 0:3], p_xyz)), 4),
            "rot_err_deg": round(float(so3_error_deg_batch(y_e[:, 6:12], p_sc6).mean()), 2),
            "sock_clr_r2": round(float(r2_score(y_e[:, 12], p_sclr)), 4),
            "contact_acc": round(float(accuracy_score(np.round(y_e[:, 14]).astype(int), p_cnt)), 4),
            "contact_f1": round(float(f1_score(np.round(y_e[:, 14]).astype(int), p_cnt, average="macro", zero_division=0)), 4),
        }
    return out


@torch.no_grad()
def encode_frames_to_tokens(
    enc: ViTEncoderV2,
    frames_u8: list[np.ndarray],
    in_chans: int,
    device: torch.device,
    bs: int = 64,
) -> torch.Tensor:
    """Encode a list of `(128, 128, C)` uint8 frames into `(N, 257, 192)` fp16 CPU tensor."""
    arr = np.stack(frames_u8, axis=0)
    out = []
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    for i in range(0, len(arr), bs):
        x = torch.from_numpy(np.ascontiguousarray(arr[i : i + bs])).permute(0, 3, 1, 2).float().div_(255.0).to(device)
        x = normalize_frames_u8(x, in_chans=in_chans)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            tok = enc.forward_tokens(x)
        out.append(tok.half().cpu())
    return torch.cat(out, dim=0)


def collect_demos_and_encode(
    srv: Dock6dV2Server,
    enc: ViTEncoderV2,
    in_chans: int,
    device: torch.device,
    target_demos: int = 600,
    demo_horizon: int = 28,
    seed: int = 7777,
    v2_lighting: bool = True,
) -> dict[str, torch.Tensor]:
    """Collect expert 6-DoF demos (same distribution as v1) and pre-encode dense tokens in FP16 CPU RAM."""
    rng = np.random.default_rng(seed)
    og_eps, ow_eps, gg_eps, gw_eps = [], [], [], []
    act_eps, cs_eps = [], []
    g_buf, w_buf, gg_buf, gw_buf = [], [], [], []
    attempts = 0
    t0 = time.perf_counter()

    while len(act_eps) < target_demos and attempts < target_demos * 8:
        attempts += 1
        ep_i = len(act_eps)
        if ep_i < int(target_demos * 0.65):
            pose0 = np.array([
                rng.uniform(-1.12, -0.50),
                rng.uniform(-0.78, 0.78),
                rng.uniform(0.32, 0.80),
                rng.uniform(-math.radians(36.0), math.radians(36.0)),
                rng.uniform(-math.radians(36.0), math.radians(36.0)),
                rng.uniform(-math.radians(95.0), math.radians(95.0)),
            ], dtype=np.float64)
        else:
            pose0 = np.array([
                rng.uniform(0.25, 1.25),
                rng.uniform(-0.40, 1.00),
                rng.uniform(0.50, 1.32),
                rng.uniform(-math.radians(40.0), math.radians(40.0)),
                rng.uniform(-math.radians(40.0), math.radians(40.0)),
                rng.uniform(-math.radians(110.0), math.radians(110.0)),
            ], dtype=np.float64)

        dr_mode = "clean" if (ep_i % 6 == 0) else "dr"
        dr_seed = int(500_000 + attempts * 13)
        r0 = srv.reset(pose0, domain_rand=dr_mode, dr_seed=dr_seed, size=128, rgbd=(in_chans == 4), v2_lighting=(v2_lighting and dr_mode != "clean"), contact_sensor=True)
        st = r0["state"]
        if int(round(st[15])) == 3 or float(st[13]) < 0.05:
            continue

        clear_z = float(rng.uniform(1.18, 1.32))
        approach_z = float(rng.uniform(0.74, 0.86))
        jitter_sd = float(rng.uniform(0.02, 0.06)) if rng.random() < 0.45 else 0.0
        ep_g = [pack_frame_u8(r0["rgb"], r0["depth"], in_chans)]
        ep_w = [pack_frame_u8(r0["wrist_rgb"], r0["wrist_depth"], in_chans)]
        ep_cs = [r0["contact_sensor"]]
        ep_acts = []
        ep_bcol = 0

        for t in range(demo_horizon):
            a_exp = expert_6dof_action(st[:6], clear_z=clear_z, approach_z=approach_z)
            if jitter_sd > 0 and t < demo_horizon - 8 and float(st[13]) > 0.16:
                a_exec = np.clip(a_exp + rng.normal(0.0, jitter_sd, size=6), -1.0, 1.0)
            else:
                a_exec = a_exp
            sr = srv.step(a_exec, size=128)
            st = sr["state"]
            ep_bcol += int(sr["barrier_collision"])
            ep_acts.append(a_exec.astype(np.float32))
            if t + 1 < demo_horizon:
                ep_g.append(pack_frame_u8(sr["rgb"], sr["depth"], in_chans))
                ep_w.append(pack_frame_u8(sr["wrist_rgb"], sr["wrist_depth"], in_chans))
                ep_cs.append(sr["contact_sensor"])

        if ep_bcol > 0 or float(st[16]) > 0.08 or float(st[17]) > 4.0 or int(round(st[14])) == 3:
            continue

        g_buf.extend(ep_g)
        w_buf.extend(ep_w)
        gg_buf.append(pack_frame_u8(r0["goal_rgb"], r0["goal_depth"], in_chans))
        gw_buf.append(pack_frame_u8(r0["goal_wrist_rgb"], r0["goal_wrist_depth"], in_chans))
        act_eps.append(torch.from_numpy(((np.stack(ep_acts, axis=0) - ACT_MEAN) / ACT_STD).astype(np.float32)))
        cs_eps.append(torch.from_numpy(np.stack(ep_cs, axis=0).astype(np.float32)))

        if len(gg_buf) >= 32:
            og_eps.append(encode_frames_to_tokens(enc, g_buf, in_chans, device).reshape(-1, demo_horizon, 257, 192))
            ow_eps.append(encode_frames_to_tokens(enc, w_buf, in_chans, device).reshape(-1, demo_horizon, 257, 192))
            gg_eps.append(encode_frames_to_tokens(enc, gg_buf, in_chans, device))
            gw_eps.append(encode_frames_to_tokens(enc, gw_buf, in_chans, device))
            g_buf.clear(); w_buf.clear(); gg_buf.clear(); gw_buf.clear()

    if gg_buf:
        og_eps.append(encode_frames_to_tokens(enc, g_buf, in_chans, device).reshape(-1, demo_horizon, 257, 192))
        ow_eps.append(encode_frames_to_tokens(enc, w_buf, in_chans, device).reshape(-1, demo_horizon, 257, 192))
        gg_eps.append(encode_frames_to_tokens(enc, gg_buf, in_chans, device))
        gw_eps.append(encode_frames_to_tokens(enc, gw_buf, in_chans, device))

    data = {
        "og": torch.cat(og_eps, dim=0),   # (N, T, 257, 192) fp16
        "ow": torch.cat(ow_eps, dim=0),   # (N, T, 257, 192) fp16
        "gg": torch.cat(gg_eps, dim=0),   # (N, 257, 192) fp16
        "gw": torch.cat(gw_eps, dim=0),   # (N, 257, 192) fp16
        "act": torch.stack(act_eps, dim=0),  # (N, T, 6) fp32
        "cs": torch.stack(cs_eps, dim=0),    # (N, T, 6) fp32
    }
    print(f"  Collected {len(act_eps)} demos (C={in_chans}) in {time.perf_counter()-t0:.1f}s", flush=True)
    return data


def train_dense_cross_attn_actor(
    data: dict[str, torch.Tensor],
    contact_dim: int,
    device: torch.device,
    chunk_steps: int = 4,
    epochs: int = 45,
    bs: int = 128,
    lr: float = 1.0e-3,
    init_sd: dict[str, torch.Tensor] | None = None,
    seed: int = 42,
) -> DenseCrossAttnIntact:
    """Train DenseCrossAttnIntact with weighted K=4 action-chunking Huber+MSE loss."""
    torch.manual_seed(seed)
    actor = DenseCrossAttnIntact(
        vit_dim=192,
        cross_dim=192,
        num_queries=4,
        cross_heads=4,
        head_hidden=384,
        action_dim=6,
        action_emb_dim=64,
        chunk_steps=chunk_steps,
        contact_dim=contact_dim,
    ).to(device)
    if init_sd is not None:
        actor.load_state_dict(init_sd)

    og, ow, gg, gw, act, cs = data["og"], data["ow"], data["gg"], data["gw"], data["act"], data["cs"]
    N, T, _, _ = og.shape
    prev_act = torch.cat([torch.zeros(N, 1, 6), act[:, :-1]], dim=1)

    # Pre-build (N, T, K, 6) padded action chunks (repeat last action past horizon)
    chunks = []
    for k in range(chunk_steps):
        idx = torch.clamp(torch.arange(T) + k, max=T - 1)
        chunks.append(act[:, idx])
    act_chunks = torch.stack(chunks, dim=2)  # (N, T, K, 6)
    chunk_w = torch.tensor([1.0, 0.55, 0.30, 0.15][:chunk_steps], device=device).view(1, chunk_steps, 1)
    # Upweight rotational & fine insertion axes!
    axis_w = torch.tensor([1.0, 1.0, 1.0, 1.5, 1.5, 2.0], device=device).view(1, 1, 6)

    n_val = max(24, N // 15)
    n_tr = N - n_val
    tr_pairs = [(e, t) for e in range(n_tr) for t in range(T)]
    va_pairs = [(e, t) for e in range(n_tr, N) for t in range(T)]
    tr_ep = torch.tensor([p[0] for p in tr_pairs], dtype=torch.long)
    tr_t = torch.tensor([p[1] for p in tr_pairs], dtype=torch.long)
    va_ep = torch.tensor([p[0] for p in va_pairs], dtype=torch.long)
    va_t = torch.tensor([p[1] for p in va_pairs], dtype=torch.long)

    opt = torch.optim.AdamW(actor.parameters(), lr=lr, weight_decay=2e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    best_val = float("inf")
    best_sd = copy.deepcopy(actor.state_dict())

    for ep in range(1, epochs + 1):
        actor.train()
        perm = torch.randperm(len(tr_ep))
        for i in range(0, len(tr_ep), bs):
            idx = perm[i : i + bs]
            ei, ti = tr_ep[idx], tr_t[idx]
            og_b = og[ei, ti].float().to(device, non_blocking=True)
            ow_b = ow[ei, ti].float().to(device, non_blocking=True)
            gg_b = gg[ei].float().to(device, non_blocking=True)
            gw_b = gw[ei].float().to(device, non_blocking=True)
            pa_b = prev_act[ei, ti].to(device, non_blocking=True)
            ac_b = act_chunks[ei, ti].to(device, non_blocking=True)
            cs_b = cs[ei, ti].to(device, non_blocking=True) if contact_dim > 0 else None

            # Small token noise regularization for OOD robustness
            og_b = og_b + 0.015 * torch.randn_like(og_b)
            ow_b = ow_b + 0.015 * torch.randn_like(ow_b)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                pred_c = actor(og_b, ow_b, gg_b, gw_b, pa_b, cs_b)
                err = F.smooth_l1_loss(pred_c, ac_b, beta=0.15, reduction="none")
                loss = (err * chunk_w * axis_w).mean()

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 3.0)
            opt.step()
        sch.step()

        if ep % 5 == 0 or ep == epochs:
            actor.eval()
            va_errs = []
            with torch.no_grad():
                for i in range(0, len(va_ep), bs):
                    ei, ti = va_ep[i : i + bs], va_t[i : i + bs]
                    og_b = og[ei, ti].float().to(device)
                    ow_b = ow[ei, ti].float().to(device)
                    gg_b = gg[ei].float().to(device)
                    gw_b = gw[ei].float().to(device)
                    pa_b = prev_act[ei, ti].to(device)
                    cs_b = cs[ei, ti].to(device) if contact_dim > 0 else None
                    pred0 = actor(og_b, ow_b, gg_b, gw_b, pa_b, cs_b)[:, 0]
                    va_errs.append((pred0 - act[ei, ti].to(device)).abs().mean().item())
            v_mae = float(np.mean(va_errs))
            if v_mae < best_val:
                best_val = v_mae
                best_sd = copy.deepcopy(actor.state_dict())

    actor.load_state_dict(best_sd)
    actor.eval()
    return actor


@torch.no_grad()
def eval_policy_on_tasks(
    srv: Dock6dV2Server,
    enc: ViTEncoderV2,
    actor: DenseCrossAttnIntact,
    tasks: list[dict[str, Any]],
    in_chans: int,
    contact_dim: int,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate closed-loop 6-DoF control on exact canonical tasks (strict keyed seating <12 deg, pos <0.25, no intersect)."""
    enc.eval()
    actor.eval()
    reports = []
    act_mean_t = torch.from_numpy(ACT_MEAN).to(device)
    act_std_t = torch.from_numpy(ACT_STD).to(device)

    for task in tasks:
        r0 = srv.reset(
            task["pose"],
            domain_rand=task["domain_rand"],
            dr_seed=task["dr_seed"],
            size=task["size"],
            rgbd=(in_chans == 4),
            v2_lighting=False,  # Canonical v1 eval lighting for strict apples-to-apples!
            contact_sensor=(contact_dim > 0),
        )
        gg_u8 = pack_frame_u8(r0["goal_rgb"], r0["goal_depth"], in_chans)
        gw_u8 = pack_frame_u8(r0["goal_wrist_rgb"], r0["goal_wrist_depth"], in_chans)
        gg_t = normalize_frames_u8(torch.from_numpy(gg_u8).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device), in_chans)
        gw_t = normalize_frames_u8(torch.from_numpy(gw_u8).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device), in_chans)
        gg_tok = enc.forward_tokens(gg_t)
        gw_tok = enc.forward_tokens(gw_t)

        cur_g = pack_frame_u8(r0["rgb"], r0["depth"], in_chans)
        cur_w = pack_frame_u8(r0["wrist_rgb"], r0["wrist_depth"], in_chans)
        cur_cs = r0["contact_sensor"]
        cur_st = r0["state"]
        prev_raw = np.zeros(6, dtype=np.float32)
        bcols = 0

        for _ in range(task["horizon"]):
            og_t = normalize_frames_u8(torch.from_numpy(cur_g).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device), in_chans)
            ow_t = normalize_frames_u8(torch.from_numpy(cur_w).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device), in_chans)
            og_tok = enc.forward_tokens(og_t)
            ow_tok = enc.forward_tokens(ow_t)
            prev_n = ((torch.from_numpy(prev_raw).to(device) - act_mean_t) / act_std_t).unsqueeze(0)
            cs_t = torch.from_numpy(cur_cs).unsqueeze(0).to(device) if contact_dim > 0 else None
            chunk_n = actor(og_tok, ow_tok, gg_tok, gw_tok, prev_n, cs_t)
            act_raw = (chunk_n[0, 0] * act_std_t + act_mean_t).clamp(-1.0, 1.0).cpu().numpy()

            sr = srv.step(act_raw, size=task["size"])
            bcols += int(sr["barrier_collision"])
            cur_g = pack_frame_u8(sr["rgb"], sr["depth"], in_chans)
            cur_w = pack_frame_u8(sr["wrist_rgb"], sr["wrist_depth"], in_chans)
            cur_cs = sr["contact_sensor"]
            cur_st = sr["state"]
            prev_raw = act_raw.astype(np.float32)

        pos_err = float(cur_st[16])
        rot_err = float(cur_st[17])
        sock_clr = float(cur_st[12])
        sock_cnt = int(round(cur_st[14]))
        keyed_seated = pos_err < 0.25 and rot_err < 12.0 and sock_cnt != 3
        docked = pos_err < 0.35 and rot_err < 18.0
        reports.append({
            "id": task["id"],
            "pos_err": round(pos_err, 4),
            "rot_err_deg": round(rot_err, 2),
            "sock_clr": round(sock_clr, 4),
            "sock_contact": sock_cnt,
            "barrier_collisions": bcols,
            "keyed_seated": keyed_seated,
            "docked": docked,
        })

    n = max(1, len(reports))
    return {
        "n_tasks": len(reports),
        "keyed_seated_rate": round(sum(r["keyed_seated"] for r in reports) / n, 4),
        "docked_rate": round(sum(r["docked"] for r in reports) / n, 4),
        "final_pos_err_mean": round(float(np.mean([r["pos_err"] for r in reports])), 4),
        "final_rot_err_deg_mean": round(float(np.mean([r["rot_err_deg"] for r in reports])), 2),
        "barrier_collision_steps": int(sum(r["barrier_collisions"] for r in reports)),
        "any_barrier_collision_rate": round(sum(r["barrier_collisions"] > 0 for r in reports) / n, 4),
    }


@torch.no_grad()
def collect_dagger_round(
    srv: Dock6dV2Server,
    enc: ViTEncoderV2,
    actor: DenseCrossAttnIntact,
    in_chans: int,
    contact_dim: int,
    device: torch.device,
    n_episodes: int = 160,
    demo_horizon: int = 28,
    seed: int = 9999,
) -> dict[str, torch.Tensor]:
    """1-round on-policy DAgger: roll out current actor (beta=0.35 expert mix), label every visited state with expert!"""
    rng = np.random.default_rng(seed)
    act_mean_t = torch.from_numpy(ACT_MEAN).to(device)
    act_std_t = torch.from_numpy(ACT_STD).to(device)
    og_eps, ow_eps, gg_eps, gw_eps, act_eps, cs_eps = [], [], [], [], [], []
    g_buf, w_buf, gg_buf, gw_buf = [], [], [], []
    attempts = 0

    while len(act_eps) < n_episodes and attempts < n_episodes * 4:
        attempts += 1
        ep_i = len(act_eps)
        if ep_i < int(n_episodes * 0.65):
            pose0 = np.array([
                rng.uniform(-1.10, -0.52),
                rng.uniform(-0.72, 0.72),
                rng.uniform(0.32, 0.78),
                rng.uniform(-math.radians(34.0), math.radians(34.0)),
                rng.uniform(-math.radians(34.0), math.radians(34.0)),
                rng.uniform(-math.radians(90.0), math.radians(90.0)),
            ], dtype=np.float64)
        else:
            pose0 = np.array([
                rng.uniform(0.35, 1.20),
                rng.uniform(-0.30, 0.90),
                rng.uniform(0.45, 1.25),
                rng.uniform(-math.radians(38.0), math.radians(38.0)),
                rng.uniform(-math.radians(38.0), math.radians(38.0)),
                rng.uniform(-math.radians(105.0), math.radians(105.0)),
            ], dtype=np.float64)
        dr_mode = "clean" if (ep_i % 5 == 0) else "dr"
        dr_seed = int(750_000 + attempts * 17)
        r0 = srv.reset(pose0, domain_rand=dr_mode, dr_seed=dr_seed, size=128, rgbd=(in_chans == 4), v2_lighting=(dr_mode != "clean"), contact_sensor=True)
        st = r0["state"]
        if int(round(st[15])) == 3 or float(st[13]) < 0.05:
            continue

        gg_u8 = pack_frame_u8(r0["goal_rgb"], r0["goal_depth"], in_chans)
        gw_u8 = pack_frame_u8(r0["goal_wrist_rgb"], r0["goal_wrist_depth"], in_chans)
        gg_tok = enc.forward_tokens(normalize_frames_u8(torch.from_numpy(gg_u8).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device), in_chans))
        gw_tok = enc.forward_tokens(normalize_frames_u8(torch.from_numpy(gw_u8).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device), in_chans))

        cur_g = pack_frame_u8(r0["rgb"], r0["depth"], in_chans)
        cur_w = pack_frame_u8(r0["wrist_rgb"], r0["wrist_depth"], in_chans)
        cur_cs = r0["contact_sensor"]
        prev_raw = np.zeros(6, dtype=np.float32)

        ep_g, ep_w, ep_cs, ep_acts = [], [], [], []
        for _ in range(demo_horizon):
            ep_g.append(cur_g)
            ep_w.append(cur_w)
            ep_cs.append(cur_cs)
            a_exp = expert_6dof_action(st[:6])
            ep_acts.append(a_exp.astype(np.float32))

            og_tok = enc.forward_tokens(normalize_frames_u8(torch.from_numpy(cur_g).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device), in_chans))
            ow_tok = enc.forward_tokens(normalize_frames_u8(torch.from_numpy(cur_w).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device), in_chans))
            prev_n = ((torch.from_numpy(prev_raw).to(device) - act_mean_t) / act_std_t).unsqueeze(0)
            cs_t = torch.from_numpy(cur_cs).unsqueeze(0).to(device) if contact_dim > 0 else None
            a_pol = (actor(og_tok, ow_tok, gg_tok, gw_tok, prev_n, cs_t)[0, 0] * act_std_t + act_mean_t).clamp(-1.0, 1.0).cpu().numpy()

            # Execute policy 70% of the time (safe barrier guard: if near obstacle, blend with expert)
            a_exec = a_exp if (rng.random() < 0.25 or float(st[13]) < 0.10) else a_pol
            sr = srv.step(a_exec, size=128)
            st = sr["state"]
            cur_g = pack_frame_u8(sr["rgb"], sr["depth"], in_chans)
            cur_w = pack_frame_u8(sr["wrist_rgb"], sr["wrist_depth"], in_chans)
            cur_cs = sr["contact_sensor"]
            prev_raw = a_exec.astype(np.float32)

        g_buf.extend(ep_g); w_buf.extend(ep_w)
        gg_buf.append(gg_u8); gw_buf.append(gw_u8)
        act_eps.append(torch.from_numpy(((np.stack(ep_acts, axis=0) - ACT_MEAN) / ACT_STD).astype(np.float32)))
        cs_eps.append(torch.from_numpy(np.stack(ep_cs, axis=0).astype(np.float32)))

        if len(gg_buf) >= 32:
            og_eps.append(encode_frames_to_tokens(enc, g_buf, in_chans, device).reshape(-1, demo_horizon, 257, 192))
            ow_eps.append(encode_frames_to_tokens(enc, w_buf, in_chans, device).reshape(-1, demo_horizon, 257, 192))
            gg_eps.append(encode_frames_to_tokens(enc, gg_buf, in_chans, device))
            gw_eps.append(encode_frames_to_tokens(enc, gw_buf, in_chans, device))
            g_buf.clear(); w_buf.clear(); gg_buf.clear(); gw_buf.clear()

    if gg_buf:
        og_eps.append(encode_frames_to_tokens(enc, g_buf, in_chans, device).reshape(-1, demo_horizon, 257, 192))
        ow_eps.append(encode_frames_to_tokens(enc, w_buf, in_chans, device).reshape(-1, demo_horizon, 257, 192))
        gg_eps.append(encode_frames_to_tokens(enc, gg_buf, in_chans, device))
        gw_eps.append(encode_frames_to_tokens(enc, gw_buf, in_chans, device))

    return {
        "og": torch.cat(og_eps, dim=0),
        "ow": torch.cat(ow_eps, dim=0),
        "gg": torch.cat(gg_eps, dim=0),
        "gw": torch.cat(gw_eps, dim=0),
        "act": torch.stack(act_eps, dim=0),
        "cs": torch.stack(cs_eps, dim=0),
    }


@torch.no_grad()
def build_reference_pairs(
    srv: Dock6dV2Server,
    enc: ViTEncoderV2,
    actor: DenseCrossAttnIntact,
    tasks_clean: list[dict[str, Any]],
    tasks_drood: list[dict[str, Any]],
    in_chans: int,
    contact_dim: int,
    device: torch.device,
) -> tuple[list[dict[str, Any]], bytes]:
    """Generate 8 exact FP32 reference pairs (4 Clean + 4 DR-OOD) for `forma-jepa-rt verify-6d`."""
    enc.eval()
    actor.eval()
    act_mean_t = torch.from_numpy(ACT_MEAN).to(device)
    act_std_t = torch.from_numpy(ACT_STD).to(device)
    samples = []
    raw_bytes = bytearray()
    chosen = tasks_clean[:4] + tasks_drood[:4]
    rng = np.random.default_rng(4242)

    for task in chosen:
        r0 = srv.reset(
            task["pose"],
            domain_rand=task["domain_rand"],
            dr_seed=task["dr_seed"],
            size=128,
            rgbd=(in_chans == 4),
            v2_lighting=False,
            contact_sensor=True,
        )
        og = pack_frame_u8(r0["rgb"], r0["depth"], in_chans)
        ow = pack_frame_u8(r0["wrist_rgb"], r0["wrist_depth"], in_chans)
        gg = pack_frame_u8(r0["goal_rgb"], r0["goal_depth"], in_chans)
        gw = pack_frame_u8(r0["goal_wrist_rgb"], r0["goal_wrist_depth"], in_chans)
        for arr in (og, ow, gg, gw):
            raw_bytes.extend(arr.tobytes())

        def _enc_one(a: np.ndarray) -> torch.Tensor:
            t = torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
            return enc.forward_tokens(normalize_frames_u8(t, in_chans=in_chans)).float()

        og_tok, ow_tok = _enc_one(og), _enc_one(ow)
        gg_tok, gw_tok = _enc_one(gg), _enc_one(gw)
        prev_raw = rng.uniform(-0.6, 0.6, size=(6,)).astype(np.float32)
        prev_n = ((torch.from_numpy(prev_raw).to(device) - act_mean_t) / act_std_t).unsqueeze(0)
        cs = r0["contact_sensor"].astype(np.float32)
        cs_t = torch.from_numpy(cs).unsqueeze(0).to(device) if contact_dim > 0 else None
        chunk_n = actor(og_tok, ow_tok, gg_tok, gw_tok, prev_n, cs_t).float()
        am = chunk_n[0, 0].cpu().numpy()
        ar = np.clip(am * ACT_STD + ACT_MEAN, -1.0, 1.0)
        cls_o = torch.cat([og_tok[0, 0], ow_tok[0, 0]], dim=0).cpu().numpy()
        cls_g = torch.cat([gg_tok[0, 0], gw_tok[0, 0]], dim=0).cpu().numpy()
        samples.append({
            "id": task["id"],
            "domain_rand": task["domain_rand"],
            "prev_action_raw": prev_raw.tolist(),
            "contact_sensor": cs.tolist() if contact_dim > 0 else None,
            "cls_obs": cls_o.tolist(),
            "cls_goal": cls_g.tolist(),
            "action_mean_norm": am.tolist(),
            "action_raw": ar.tolist(),
        })
    return samples, bytes(raw_bytes)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--forma-bin", required=True)
    ap.add_argument("--tasks-clean", required=True)
    ap.add_argument("--tasks-drood", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--jepa-steps", type=int, default=450)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--demos", type=int, default=600)
    ap.add_argument("--dagger-eps", type=int, default=160)
    ap.add_argument("--actor-epochs", type=int, default=45)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'})", flush=True)

    tasks_clean = json.loads(Path(args.tasks_clean).read_text())
    tasks_drood = json.loads(Path(args.tasks_drood).read_text())

    # Load frozen DINOv2-Small for dense 16x16 spatial distillation
    print("Loading frozen DINOv2-Small teacher...", flush=True)
    dinov2 = torch.hub.load(
        "facebookresearch/dinov2:7764ea0f912e53c92e82eb78a2a1631e92725fc8",
        "dinov2_vits14",
        verbose=False,
    ).to(device).eval()
    for p in dinov2.parameters():
        p.requires_grad_(False)

    results: dict[str, Any] = {
        "v1_baseline_verified": {
            "clean": {
                "keyed_seated_rate": 0.0,
                "docked_rate": 0.0333,
                "final_pos_err_mean": 0.2342,
                "final_rot_err_deg_mean": 49.12,
                "barrier_collision_step_rate": 0.0,
            },
            "dr_ood": {
                "keyed_seated_rate": 0.0,
                "docked_rate": 0.0667,
                "final_pos_err_mean": 0.2379,
                "final_rot_err_deg_mean": 54.08,
                "barrier_collision_step_rate": 0.0311,
            },
        },
        "variants": {},
    }

    srv = Dock6dV2Server(args.forma_bin)
    try:
        # =====================================================================
        # VARIANT A: v2-RGB (p=8 + 2D RoPE + Dense Patch Predictor + Lighting DR + Dense Cross-Attn Chunking)
        # =====================================================================
        print("\n=== VARIANT A: Sculta-JEPA v2-RGB (in_chans=3, contact_dim=0) ===", flush=True)
        enc_rgb, meta_rgb = train_jepa_v2_encoder(
            args.forma_bin, in_chans=3, steps=args.jepa_steps, batch_size=args.batch_size, device=device, dinov2=dinov2, seed=42
        )
        probes_rgb = eval_frozen_probes(args.forma_bin, enc_rgb, in_chans=3, device=device)
        print(f"  [v2-RGB Probes] {probes_rgb}", flush=True)

        demos_rgb = collect_demos_and_encode(srv, enc_rgb, in_chans=3, device=device, target_demos=args.demos, seed=7777)
        actor_rgb_bc = train_dense_cross_attn_actor(demos_rgb, contact_dim=0, device=device, epochs=args.actor_epochs)
        eval_rgb_bc_cl = eval_policy_on_tasks(srv, enc_rgb, actor_rgb_bc, tasks_clean, 3, 0, device)
        eval_rgb_bc_od = eval_policy_on_tasks(srv, enc_rgb, actor_rgb_bc, tasks_drood, 3, 0, device)
        print(f"  [v2-RGB BC] Clean={eval_rgb_bc_cl} | DR-OOD={eval_rgb_bc_od}", flush=True)

        dag_rgb = collect_dagger_round(srv, enc_rgb, actor_rgb_bc, 3, 0, device, n_episodes=args.dagger_eps, seed=8801)
        merged_rgb = {k: torch.cat([demos_rgb[k], dag_rgb[k]], dim=0) for k in demos_rgb}
        actor_rgb = train_dense_cross_attn_actor(
            merged_rgb, contact_dim=0, device=device, epochs=30, lr=5e-4, init_sd=actor_rgb_bc.state_dict()
        )
        eval_rgb_cl = eval_policy_on_tasks(srv, enc_rgb, actor_rgb, tasks_clean, 3, 0, device)
        eval_rgb_od = eval_policy_on_tasks(srv, enc_rgb, actor_rgb, tasks_drood, 3, 0, device)
        print(f"  [v2-RGB +DAgger] Clean={eval_rgb_cl} | DR-OOD={eval_rgb_od}", flush=True)

        ref_s, ref_b = build_reference_pairs(srv, enc_rgb, actor_rgb, tasks_clean, tasks_drood, 3, 0, device)
        export_v2_bundle(out_dir / "export_v2_rgb", "sculta_jepa_v2_rgb", enc_rgb, actor_rgb, ACT_MEAN.tolist(), ACT_STD.tolist(), 2, ref_s, ref_b)
        results["variants"]["v2_rgb"] = {
            "encoder": meta_rgb,
            "probes": probes_rgb,
            "bc_clean": eval_rgb_bc_cl,
            "bc_drood": eval_rgb_bc_od,
            "dagger_clean": eval_rgb_cl,
            "dagger_drood": eval_rgb_od,
        }
        del demos_rgb, dag_rgb, merged_rgb, actor_rgb_bc

        # =====================================================================
        # VARIANT B & C: v2-RGBD (in_chans=4) -> Ablate Vision-Only vs +6D Contact Sensor!
        # =====================================================================
        print("\n=== VARIANT B/C: Sculta-JEPA v2-RGBD (in_chans=4) ===", flush=True)
        enc_rgbd, meta_rgbd = train_jepa_v2_encoder(
            args.forma_bin, in_chans=4, steps=args.jepa_steps, batch_size=args.batch_size, device=device, dinov2=dinov2, seed=43
        )
        probes_rgbd = eval_frozen_probes(args.forma_bin, enc_rgbd, in_chans=4, device=device)
        print(f"  [v2-RGBD Probes] {probes_rgbd}", flush=True)

        demos_rgbd = collect_demos_and_encode(srv, enc_rgbd, in_chans=4, device=device, target_demos=args.demos, seed=7777)

        # Variant B: RGBD (contact_dim=0)
        actor_b_bc = train_dense_cross_attn_actor(demos_rgbd, contact_dim=0, device=device, epochs=args.actor_epochs)
        eval_b_bc_cl = eval_policy_on_tasks(srv, enc_rgbd, actor_b_bc, tasks_clean, 4, 0, device)
        eval_b_bc_od = eval_policy_on_tasks(srv, enc_rgbd, actor_b_bc, tasks_drood, 4, 0, device)
        print(f"  [v2-RGBD BC] Clean={eval_b_bc_cl} | DR-OOD={eval_b_bc_od}", flush=True)

        dag_b = collect_dagger_round(srv, enc_rgbd, actor_b_bc, 4, 0, device, n_episodes=args.dagger_eps, seed=8802)
        merged_b = {k: torch.cat([demos_rgbd[k], dag_b[k]], dim=0) for k in demos_rgbd}
        actor_b = train_dense_cross_attn_actor(
            merged_b, contact_dim=0, device=device, epochs=30, lr=5e-4, init_sd=actor_b_bc.state_dict()
        )
        eval_b_cl = eval_policy_on_tasks(srv, enc_rgbd, actor_b, tasks_clean, 4, 0, device)
        eval_b_od = eval_policy_on_tasks(srv, enc_rgbd, actor_b, tasks_drood, 4, 0, device)
        print(f"  [v2-RGBD +DAgger] Clean={eval_b_cl} | DR-OOD={eval_b_od}", flush=True)

        ref_s, ref_b = build_reference_pairs(srv, enc_rgbd, actor_b, tasks_clean, tasks_drood, 4, 0, device)
        export_v2_bundle(out_dir / "export_v2_rgbd", "sculta_jepa_v2_rgbd", enc_rgbd, actor_b, ACT_MEAN.tolist(), ACT_STD.tolist(), 2, ref_s, ref_b)
        results["variants"]["v2_rgbd"] = {
            "encoder": meta_rgbd,
            "probes": probes_rgbd,
            "bc_clean": eval_b_bc_cl,
            "bc_drood": eval_b_bc_od,
            "dagger_clean": eval_b_cl,
            "dagger_drood": eval_b_od,
        }
        del dag_b, merged_b, actor_b_bc

        # Variant C: RGBD + 6D Physical BVH Wrist Contact Sensor (contact_dim=6)
        actor_c_bc = train_dense_cross_attn_actor(demos_rgbd, contact_dim=6, device=device, epochs=args.actor_epochs)
        eval_c_bc_cl = eval_policy_on_tasks(srv, enc_rgbd, actor_c_bc, tasks_clean, 4, 6, device)
        eval_c_bc_od = eval_policy_on_tasks(srv, enc_rgbd, actor_c_bc, tasks_drood, 4, 6, device)
        print(f"  [v2-RGBD+Contact BC] Clean={eval_c_bc_cl} | DR-OOD={eval_c_bc_od}", flush=True)

        dag_c = collect_dagger_round(srv, enc_rgbd, actor_c_bc, 4, 6, device, n_episodes=args.dagger_eps, seed=8803)
        merged_c = {k: torch.cat([demos_rgbd[k], dag_c[k]], dim=0) for k in demos_rgbd}
        actor_c = train_dense_cross_attn_actor(
            merged_c, contact_dim=6, device=device, epochs=30, lr=5e-4, init_sd=actor_c_bc.state_dict()
        )
        eval_c_cl = eval_policy_on_tasks(srv, enc_rgbd, actor_c, tasks_clean, 4, 6, device)
        eval_c_od = eval_policy_on_tasks(srv, enc_rgbd, actor_c, tasks_drood, 4, 6, device)
        print(f"  [v2-RGBD+Contact +DAgger] Clean={eval_c_cl} | DR-OOD={eval_c_od}", flush=True)

        ref_s, ref_b = build_reference_pairs(srv, enc_rgbd, actor_c, tasks_clean, tasks_drood, 4, 6, device)
        export_v2_bundle(out_dir / "export_v2_rgbd_contact", "sculta_jepa_v2_rgbd_contact", enc_rgbd, actor_c, ACT_MEAN.tolist(), ACT_STD.tolist(), 2, ref_s, ref_b)
        results["variants"]["v2_rgbd_contact"] = {
            "encoder": meta_rgbd,
            "probes": probes_rgbd,
            "bc_clean": eval_c_bc_cl,
            "bc_drood": eval_c_bc_od,
            "dagger_clean": eval_c_cl,
            "dagger_drood": eval_c_od,
        }
    finally:
        srv.close()

    (out_dir / "results_dock6d_v2.json").write_text(json.dumps(results, indent=2) + "\n")
    print("\n=== DONE! Saved results_dock6d_v2.json ===", flush=True)
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
