"""Unified 8-Arm Long-Horizon Anti-Collapse Trainer & Safetensors Exporter (`~471k` Attention-Free ConvWM).

Trains all 8 anti-collapse arms under strictly identical fresh pure-Rust `forma-jepa` streams,
identical attention-free `ConvEncoder + MLPPredictor` backbone, and identical multi-step unrolled
rollout horizon curriculum (`K: 2 -> 4 -> 8` from `init_steps=2` over `clip_steps=10` clips):

  1. `sg`            : Stop-Gradient (`+SG` detached online targets, direct head)
  2. `ema`           : Slow EMA Target (`tau: 0.995 -> 0.9995`, direct head)
  3. `pixel_recon`   : Multi-step Pixel Reconstruction Decoder + latent rollout consistency
  4. `vicreg`        : VICReg (`-SG`, variance + covariance on unprojected latents)
  5. `sigreg`        : LeVJEPA 1.6 (`-SG`, Muon + AdamW + `SIGReg=0.06` after BatchNorm MLP projector)
  6. `sigreg_sadl`   : LeVJEPA 1.6 + `SADL` pre-projector capacity bridge (`-SG`)
  7. `svreg`         : Sliced Variance Regularization (`-SG`, unprojected latents, direct head)
  8. `slow_svreg_ms` : Slow SVReg (`-SG`, `SVReg` + trailing 1/8 slow channels + `c_0=0.1` Gated Residual)
"""

from __future__ import annotations

import json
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
from safetensors.torch import save_file
from torch import nn

THIS_DIR = Path(__file__).resolve().parent
EXP_ROOT = THIS_DIR.parent
SCALE_DIR = EXP_ROOT / "colab_scale_exp4"
for p in (str(EXP_ROOT / "CleanJepa"), str(EXP_ROOT), str(SCALE_DIR), str(THIS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from cleanjepa import SADL, EMAEncoder, JEPAWorldModel, SIGReg, VICReg
from cleanjepa.models.jepa import autoregressive_rollout
from cleanjepa.utils import eval_mode
from cleanjepa_primitives import (
    ConvEncoder,
    SlowSVReg,
    SVReg,
    make_conv_jepa_world_model,
    multistep_rollout_loss,
)
from eval_long_horizon import normalize_pixels_u8
from scale_trainer import make_warmup_cosine_lambda, split_muon_adamw_params
from streams import DEFAULT_ACTION_STATS, ENV_ACTION_DIM
from train_utils import Muon

ARM_LABELS: dict[str, str] = {
    "sg": "Stop-Gradient (+SG)",
    "ema": "EMA Target (0.995->0.9995)",
    "pixel_recon": "Pixel Reconstruction WM",
    "vicreg": "VICReg (-SG)",
    "sigreg": "SIGReg / LeVJEPA 1.6 (-SG)",
    "sigreg_sadl": "SIGReg + SADL Bridge (-SG)",
    "svreg": "SVReg (-SG)",
    "slow_svreg_ms": "Slow SVReg + Gated Res (-SG)",
}

ALL_ARMS: tuple[str, ...] = (
    "sg",
    "ema",
    "pixel_recon",
    "vicreg",
    "sigreg",
    "sigreg_sadl",
    "svreg",
    "slow_svreg_ms",
)


class TinyPixelDecoder(nn.Module):
    """Lightweight transposed-conv pixel decoder used ONLY by the `pixel_recon` baseline arm."""

    def __init__(self, embed_dim: int = 128, img_size: int = 64, out_chans: int = 3):
        super().__init__()
        grid = img_size // 16
        self.grid = grid
        self.fc = nn.Linear(embed_dim, 48 * grid * grid)
        self.net = nn.Sequential(
            nn.ConvTranspose2d(48, 48, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.ConvTranspose2d(48, 32, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.ConvTranspose2d(32, 24, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.ConvTranspose2d(24, out_chans, kernel_size=4, stride=2, padding=1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """`(B, K, D)` -> `(B, K, C, H, W)`."""
        B, K, D = z.shape
        h = F.gelu(self.fc(z.reshape(B * K, D))).reshape(B * K, 48, self.grid, self.grid)
        out = self.net(h)
        return out.reshape(B, K, *out.shape[1:])


class AsyncLongClipStream:
    """Async multi-threaded pure-Rust `forma-jepa` producer streaming fresh 10-frame training clips."""

    def __init__(
        self,
        bin_path: str | Path,
        env: str,
        img_size: int = 64,
        clip_steps: int = 10,
        steps_per_ep: int = 20,
        chunk_episodes: int = 96,
        seed_base: int = 200_000,
        prefetch: int = 3,
    ):
        self.bin_path = str(bin_path)
        self.env = env
        self.img_size = img_size
        self.clip_steps = clip_steps
        self.steps_per_ep = max(steps_per_ep, clip_steps)
        self.chunk_episodes = chunk_episodes
        self.seed_cur = seed_base
        m_act, s_act = DEFAULT_ACTION_STATS[env]
        self.act_mean = np.asarray(m_act, dtype=np.float32)
        self.act_std = np.asarray(s_act, dtype=np.float32)
        self._q: queue.Queue[tuple[np.ndarray, np.ndarray, float] | BaseException] = queue.Queue(maxsize=prefetch)
        self._stop = threading.Event()
        self._tmpdir = Path(tempfile.mkdtemp(prefix=f"lh_stream_{env}_"))
        self._buf_px: np.ndarray | None = None
        self._buf_ac: np.ndarray | None = None
        self._cursor = 0
        self.total_frames = 0
        self.total_gen_sec = 0.0
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def __enter__(self) -> AsyncLongClipStream:
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._stop.set()
        while not self._q.empty():
            try:
                self._q.get_nowait()
            except queue.Empty:
                break
        self._thread.join(timeout=5.0)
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
                proc = subprocess.run(
                    [
                        self.bin_path,
                        "generate",
                        "--env",
                        self.env,
                        "--episodes",
                        str(self.chunk_episodes),
                        "--steps",
                        str(self.steps_per_ep),
                        "--size",
                        str(self.img_size),
                        "--seed",
                        str(seed),
                        "--out",
                        str(cdir),
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                dt = time.perf_counter() - t0
                meta = json.loads(proc.stdout)
                A = int(meta["action_dim"])
                px = np.fromfile(cdir / "pixels.bin", dtype=np.uint8).reshape(
                    self.chunk_episodes, self.steps_per_ep, self.img_size, self.img_size, 3
                )
                ac = np.fromfile(cdir / "actions.bin", dtype=np.float32).reshape(
                    self.chunk_episodes, self.steps_per_ep, A
                )
                shutil.rmtree(cdir, ignore_errors=True)
                n_win = self.steps_per_ep // self.clip_steps
                w_px = px[:, : n_win * self.clip_steps].reshape(
                    self.chunk_episodes * n_win, self.clip_steps, self.img_size, self.img_size, 3
                )
                w_ac = ac[:, : n_win * self.clip_steps].reshape(self.chunk_episodes * n_win, self.clip_steps, A)
                w_ac = (w_ac - self.act_mean) / self.act_std
                perm = np.random.default_rng(seed).permutation(len(w_px))
                item = (np.ascontiguousarray(w_px[perm]), np.ascontiguousarray(w_ac[perm]), dt)
                while not self._stop.is_set():
                    try:
                        self._q.put(item, timeout=0.2)
                        break
                    except queue.Full:
                        continue
            except BaseException as exc:
                self._q.put(exc)
                return

    def next_batch(self, batch_size: int, *, grayscale: bool, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        px_list, ac_list = [], []
        need = batch_size
        while need > 0:
            if self._buf_px is None or self._cursor >= len(self._buf_px):
                item = self._q.get()
                if isinstance(item, BaseException):
                    raise RuntimeError(f"AsyncLongClipStream failed: {item}") from item
                self._buf_px, self._buf_ac, dt = item
                self._cursor = 0
                self.total_frames += int(self._buf_px.shape[0] * self._buf_px.shape[1])
                self.total_gen_sec += dt
            assert self._buf_px is not None and self._buf_ac is not None
            take = min(need, len(self._buf_px) - self._cursor)
            px_list.append(self._buf_px[self._cursor : self._cursor + take])
            ac_list.append(self._buf_ac[self._cursor : self._cursor + take])
            self._cursor += take
            need -= take
        px_u8 = np.concatenate(px_list, axis=0)
        ac_np = np.concatenate(ac_list, axis=0)
        px_t = normalize_pixels_u8(px_u8, grayscale=grayscale, device=device)
        ac_t = torch.from_numpy(ac_np).float().to(device, non_blocking=(device.type == "cuda"))
        return px_t, ac_t


def build_conv_world_model_for_arm(
    arm: str,
    env: str,
    *,
    img_size: int = 64,
    grayscale: bool = False,
    embed_dim: int = 128,
    history_size: int = 2,
    seed: int = 42,
) -> JEPAWorldModel:
    """Build the `~471k` attention-free `ConvEncoder + MLPPredictor` world model for `arm`."""
    if arm not in ALL_ARMS:
        raise ValueError(f"Unknown arm={arm!r}; expected one of {ALL_ARMS}")
    torch.manual_seed(seed)
    in_chans = 1 if grayscale else 3
    enc = ConvEncoder(
        img_size=img_size,
        in_chans=in_chans,
        embed_dim=embed_dim,
        channels=(32, 44, 56, 48),
        blocks_per_stage=(1, 1, 1, 0),
    )
    use_proj = arm in ("sigreg", "sigreg_sadl")
    head_mode = "gated_residual" if arm == "slow_svreg_ms" else "direct"
    return make_conv_jepa_world_model(
        encoder=enc,
        action_dim=ENV_ACTION_DIM[env],
        embed_dim=embed_dim,
        history_size=history_size,
        head_mode=head_mode,
        gate_init=0.1,
        predictor_depth=2,
        predictor_mlp_dim=192,
        projector_hidden_dim=256,
        use_projector=use_proj,
        dropout=0.0,
    )


def _rollout_horizon_for_step(step: int, total_steps: int, max_k: int = 8) -> int:
    """Smooth curriculum `K: 2 -> 4 -> max_k` so `-SG` multi-step rollouts stabilize fast early on."""
    frac = step / max(total_steps, 1)
    if frac <= 0.20:
        return min(2, max_k)
    if frac <= 0.50:
        return min(4, max_k)
    return max_k


def train_conv_arm(
    arm: str,
    env: str,
    *,
    bin_path: str | Path,
    steps: int = 3000,
    batch_size: int = 48,
    img_size: int = 64,
    grayscale: bool = False,
    init_steps: int = 2,
    max_rollout_k: int = 8,
    seed: int = 42,
    device: torch.device | None = None,
    log_every: int = 500,
) -> tuple[JEPAWorldModel, dict[str, Any]]:
    """Train one anti-collapse arm on 100% fresh pure-Rust trajectories and return `(wm, train_meta)`."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    torch.manual_seed(seed)
    np.random.seed(seed)

    wm = build_conv_world_model_for_arm(
        arm=arm,
        env=env,
        img_size=img_size,
        grayscale=grayscale,
        embed_dim=128,
        history_size=init_steps,
        seed=seed,
    ).to(device)

    ema_wrap: EMAEncoder | None = None
    pix_dec: TinyPixelDecoder | None = None
    sigreg: SIGReg | None = None
    sadl: SADL | None = None
    vicreg: VICReg | None = None
    svreg: SVReg | None = None
    slow_svreg: SlowSVReg | None = None

    extra_params: list[nn.Parameter] = []
    if arm == "ema":
        ema_wrap = EMAEncoder(wm)
    elif arm == "pixel_recon":
        pix_dec = TinyPixelDecoder(embed_dim=128, img_size=img_size, out_chans=(1 if grayscale else 3)).to(device)
        extra_params = list(pix_dec.parameters())
    elif arm == "vicreg":
        vicreg = VICReg(std_weight=25.0, cov_weight=1.0).to(device)
    elif arm in ("sigreg", "sigreg_sadl"):
        sigreg = SIGReg(num_proj=512).to(device)
        if arm == "sigreg_sadl":
            sadl = SADL(sigreg).to(device)
    elif arm == "svreg":
        svreg = SVReg(num_proj=512, target_std=1.0).to(device)
    elif arm == "slow_svreg_ms":
        slow_svreg = SlowSVReg(
            num_proj=512,
            svreg_weight=15.0,
            slow_weight=1.0,
            slow_frac=0.125,
            target_std=1.0,
        ).to(device)

    if arm in ("sigreg", "sigreg_sadl"):
        muon_p, adam_p = split_muon_adamw_params(wm)
        optimizers: list[torch.optim.Optimizer] = [
            Muon(muon_p, lr=6e-3, momentum=0.95, weight_decay=1e-4),
            torch.optim.AdamW(adam_p, lr=1e-3, weight_decay=1e-4),
        ]
    else:
        lr = 8e-4 if arm in ("svreg", "slow_svreg_ms") else 1e-3
        optimizers = [torch.optim.AdamW(list(wm.parameters()) + extra_params, lr=lr, weight_decay=1e-4)]

    warmup = max(1, int(0.05 * steps))
    lr_fn = make_warmup_cosine_lambda(warmup, steps, min_factor=0.05)
    schedulers = [torch.optim.lr_scheduler.LambdaLR(o, lr_lambda=lr_fn) for o in optimizers]

    clip_steps = init_steps + max_rollout_k
    enc_params = sum(p.numel() for p in wm.encoder.parameters())
    wm_params = sum(p.numel() for p in wm.parameters())

    t0 = time.perf_counter()
    pred_hist: list[float] = []
    reg_hist: list[float] = []

    seed_base = 300_000 + seed * 20_000 + (0 if env == "dock3d" else 500_000)
    with AsyncLongClipStream(
        bin_path=bin_path,
        env=env,
        img_size=img_size,
        clip_steps=clip_steps,
        steps_per_ep=max(20, clip_steps * 2),
        chunk_episodes=96,
        seed_base=seed_base,
    ) as stream:
        wm.train()
        for step in range(1, steps + 1):
            k_cur = _rollout_horizon_for_step(step, steps, max_k=max_rollout_k)
            t_cur = init_steps + k_cur
            px, act = stream.next_batch(batch_size, grayscale=grayscale, device=device)
            px_sub = px[:, :t_cur]
            act_sub = act[:, :t_cur]

            for o in optimizers:
                o.zero_grad(set_to_none=True)

            feat, emb = wm.encode_features(px_sub)
            reg_loss = torch.tensor(0.0, device=device)

            if arm == "sg":
                pred_loss, _ = multistep_rollout_loss(
                    wm, emb, act_sub, init_steps=init_steps, stop_grad_target=True
                )
                loss = pred_loss
            elif arm == "ema":
                assert ema_wrap is not None
                with torch.no_grad():
                    tgt_emb = ema_wrap.target.encode_pixels(px_sub)
                pred_loss, _ = multistep_rollout_loss(
                    wm, emb, act_sub, init_steps=init_steps, target_emb=tgt_emb, stop_grad_target=True
                )
                loss = pred_loss
            elif arm == "pixel_recon":
                assert pix_dec is not None
                pred_full = autoregressive_rollout(wm, emb[:, :init_steps], act_sub[:, : t_cur - 1])
                pred_fut = pred_full[:, init_steps:]
                px_hat = pix_dec(pred_fut)
                pix_mse = F.mse_loss(px_hat, px_sub[:, init_steps:])
                lat_cons = F.mse_loss(pred_fut, emb[:, init_steps:].detach())
                pred_loss = pix_mse
                reg_loss = lat_cons
                loss = pix_mse + 0.10 * lat_cons
            elif arm == "vicreg":
                assert vicreg is not None
                pred_loss, _ = multistep_rollout_loss(
                    wm, emb, act_sub, init_steps=init_steps, stop_grad_target=False
                )
                v_loss, _ = vicreg(emb)
                reg_loss = 0.04 * v_loss
                loss = pred_loss + reg_loss
            elif arm in ("sigreg", "sigreg_sadl"):
                assert sigreg is not None
                pred_loss, _ = multistep_rollout_loss(
                    wm, emb, act_sub, init_steps=init_steps, stop_grad_target=False
                )
                s_raw = sigreg(emb)
                reg_loss = 0.06 * s_raw
                if sadl is not None:
                    bridge, _ = sadl(feat, emb, s_raw)
                    reg_loss = reg_loss + 0.10 * bridge
                loss = pred_loss + reg_loss
            elif arm == "svreg":
                assert svreg is not None
                pred_loss, _ = multistep_rollout_loss(
                    wm, emb, act_sub, init_steps=init_steps, stop_grad_target=False
                )
                sv_raw, _ = svreg(emb)
                reg_loss = 15.0 * sv_raw
                loss = pred_loss + reg_loss
            elif arm == "slow_svreg_ms":
                assert slow_svreg is not None
                pred_loss, _ = multistep_rollout_loss(
                    wm, emb, act_sub, init_steps=init_steps, stop_grad_target=False
                )
                reg_loss, _ = slow_svreg(emb)
                loss = pred_loss + reg_loss
            else:
                raise AssertionError(arm)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(wm.parameters()) + extra_params, 2.0)
            for o in optimizers:
                o.step()
            for sc in schedulers:
                sc.step()

            if ema_wrap is not None:
                tau = 0.995 + 0.0045 * (step / max(steps, 1))
                ema_wrap.update(wm, momentum=tau)

            pred_hist.append(float(pred_loss.detach().item()))
            reg_hist.append(float(reg_loss.detach().item()))

            if log_every > 0 and (step == 1 or step % log_every == 0 or step == steps):
                print(
                    f"  [{env} | {arm:14s} | s={seed} | {step:4d}/{steps} K={k_cur}] "
                    f"pred={np.mean(pred_hist[-min(len(pred_hist), 50):]):.4f} "
                    f"reg={np.mean(reg_hist[-min(len(reg_hist), 50):]):.4f} "
                    f"({time.perf_counter() - t0:.1f}s, {stream.rust_fps:.0f} rust fps)",
                    flush=True,
                )

        rust_fps = round(stream.rust_fps, 1)
        fresh_frames = int(steps * batch_size * clip_steps)

    wm.eval()
    meta = {
        "arm": arm,
        "label": ARM_LABELS[arm],
        "env": env,
        "seed": seed,
        "img_size": img_size,
        "grayscale": grayscale,
        "enc_params": enc_params,
        "wm_params": wm_params,
        "steps": steps,
        "batch_size": batch_size,
        "init_steps": init_steps,
        "max_rollout_k": max_rollout_k,
        "fresh_frames_budget": fresh_frames,
        "train_sec": round(time.perf_counter() - t0, 2),
        "rust_stream_fps": rust_fps,
        "final_pred_loss": round(float(np.mean(pred_hist[-50:])), 5),
        "final_reg_loss": round(float(np.mean(reg_hist[-50:])), 5),
    }
    return wm, meta


@torch.no_grad()
def export_conv_wm_bundle(
    wm: JEPAWorldModel,
    env: str,
    test_split: dict[str, Any],
    out_dir: Path,
    *,
    grayscale: bool = False,
    num_ref_trajs: int = 8,
) -> dict[str, Any]:
    """Export `ConvEncoder + MLPPredictor + GatedResidualHead` to `safetensors` + 32-step reference."""
    out_dir.mkdir(parents=True, exist_ok=True)
    enc: ConvEncoder = wm.encoder  # type: ignore[assignment]
    tensors = {k: v.detach().cpu().contiguous().float() for k, v in wm.state_dict().items()}
    st_path = out_dir / "model.safetensors"
    save_file(tensors, str(st_path))

    m_act, s_act = DEFAULT_ACTION_STATS[env]
    cfg = {
        "arch": "conv_mlp_wm_v1",
        "env": env,
        "img_size": enc.img_size,
        "in_chans": enc.in_chans,
        "grayscale": grayscale,
        "embed_dim": wm.embed_dim,
        "history_size": wm.history_size,
        "channels": list(enc.channels),
        "blocks_per_stage": list(enc.blocks_per_stage),
        "action_dim": ENV_ACTION_DIM[env],
        "action_mean": list(m_act),
        "action_std": list(s_act),
        "predictor_depth": len(wm.predictor.blocks),  # type: ignore[attr-defined]
        "predictor_mlp_dim": int(wm.predictor.blocks[0].fc1.out_features),  # type: ignore[index]
        "head_mode": "gated_residual" if hasattr(wm.pred_head, "gate") else wm.head_mode,
        "use_projector": not isinstance(wm.projector, nn.Identity),
        "wm_params": int(sum(p.numel() for p in wm.parameters())),
    }
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    # Build deterministic 32-step PyTorch CPU FP32 rollout reference for Rust `forma-jepa-rt` parity!
    wm_cpu = wm.cpu().eval()
    init_steps = wm_cpu.history_size
    px_u8 = np.ascontiguousarray(test_split["pixels_u8"][:num_ref_trajs])  # (N, 34, H, W, 3)
    ac_norm = np.ascontiguousarray(test_split["actions_norm"][:num_ref_trajs, : px_u8.shape[1] - 1])  # (N, 33, A)

    # Save raw uint8 initial context frames (N, init_steps, H, W, 3) and float32 normalized actions (N, 33, A)
    init_u8 = np.ascontiguousarray(px_u8[:, :init_steps])
    init_u8.tofile(out_dir / "ref_init_pixels.bin")
    ac_norm.astype(np.float32).tofile(out_dir / "ref_actions_norm.bin")

    px_norm = normalize_pixels_u8(init_u8, grayscale=grayscale)
    t_runs: list[float] = []
    for _ in range(15):
        t_s = time.perf_counter()
        init_emb = wm_cpu.encode_pixels(px_norm)
        full_roll = wm_cpu.rollout(init_emb, torch.from_numpy(ac_norm))
        t_runs.append((time.perf_counter() - t_s) * 1000.0)

    ref_payload = {
        "env": env,
        "num_trajs": int(num_ref_trajs),
        "init_steps": int(init_steps),
        "rollout_steps": int(px_u8.shape[1] - init_steps),
        "img_size": int(enc.img_size),
        "grayscale": grayscale,
        "action_dim": ENV_ACTION_DIM[env],
        "embed_dim": int(wm_cpu.embed_dim),
        "pytorch_cpu_batch_median_ms": round(float(np.median(t_runs[3:])), 4),
        "init_embeddings": init_emb.numpy().tolist(),
        "rollout_embeddings": full_roll[:, init_steps:].numpy().tolist(),
    }
    (out_dir / "rollout_reference.json").write_text(json.dumps(ref_payload, indent=2))
    return {
        "safetensors_bytes": st_path.stat().st_size,
        "config": cfg,
        "pytorch_cpu_batch_median_ms": ref_payload["pytorch_cpu_batch_median_ms"],
    }
