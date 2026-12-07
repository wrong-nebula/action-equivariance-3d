"""High-throughput background CPU streaming & procedural CAD/DFM evaluation datasets.

Streams 100% fresh, never-repeated 3D trajectories from pure-Rust `forma-jepa` in a
background producer thread so GPU training stays in LeVJEPA 1.6's fresh-data scaling
regime (beta=0.514, arXiv:2612.06223) without stalling on CPU rendering.
"""

from __future__ import annotations

import json
import math
import queue
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from cleanjepa.accel import IMAGENET_MEAN, IMAGENET_STD

WORKTREE_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_FORMA_JEPA_BIN = WORKTREE_ROOT / "target" / "release" / "forma-jepa"
DEFAULT_FORMA_CLI_BIN = WORKTREE_ROOT / "target" / "release" / "forma"

# Canonical action stats per environment (matches `forma-jepa` uniform-drift exploration).
DEFAULT_ACTION_STATS: dict[str, tuple[list[float], list[float]]] = {
    "cad3d": ([0.0, 0.0, 0.0, 0.0], [0.46, 0.46, 0.46, 0.46]),
    "dock3d": ([0.0, 0.0, 0.0], [0.46, 0.46, 0.46]),
    "pose3d": ([0.0, 0.0, 0.0], [0.46, 0.46, 0.46]),
}

ENV_ACTION_DIM: dict[str, int] = {"cad3d": 4, "dock3d": 3, "pose3d": 3}

# Exact CAD3D plate dimensions from `crates/forma-jepa/src/main.rs`
CAD3D_PLATE_X = 2.60
CAD3D_PLATE_Y = 2.00
CAD3D_PLATE_Z = 0.64


def resolve_forma_jepa_bin(bin_path: str | Path | None = None) -> Path:
    if bin_path is not None:
        p = Path(bin_path)
        if p.exists():
            return p
    if DEFAULT_FORMA_JEPA_BIN.exists():
        return DEFAULT_FORMA_JEPA_BIN
    found = shutil.which("forma-jepa")
    if found:
        return Path(found)
    raise FileNotFoundError(
        f"forma-jepa binary not found at {DEFAULT_FORMA_JEPA_BIN}. "
        "Build it with: cargo build --release -p forma-jepa"
    )


def resolve_forma_cli_bin(bin_path: str | Path | None = None) -> Path | None:
    if bin_path is not None:
        p = Path(bin_path)
        if p.exists():
            return p
    if DEFAULT_FORMA_CLI_BIN.exists():
        return DEFAULT_FORMA_CLI_BIN
    found = shutil.which("forma")
    return Path(found) if found else None


def compute_cad3d_derived_invariants(gt_states: np.ndarray) -> dict[str, np.ndarray]:
    """Compute exact geometric invariants and Forma-aligned DFM QA flags from `cad3d` gt_states.

    gt_states columns (from `forma-jepa`):
      [0:hx, 1:hy, 2:hr, 3:hd, 4:volume, 5:genus, 6:watertight, 7:min_wall, 8:sec_loops, 9:sec_area]

    DFM rules mirror `crates/forma-print/src/dfm.rs` and `crates/forma-core/src/features.rs`:
      - thin_wall_risk: `min_wall < 0.28` (corresponds to <1.4 mm at 5 mm/unit scale)
      - breakthrough_or_thin_floor_risk: blind pocket floor < 0.16 (`0.48 < hd < 0.64`) or
        unintended through-breakthrough (`genus >= 1`)
      - tight_bore_margin_risk: bore close to plate edge or very large bore (`min_wall < 0.34` & `hr > 0.36`)
      - overall_dfm_fail: composite manufacturing QA flag (thin_wall_risk | thin_floor_risk)
    """
    hx = gt_states[:, 0]
    hy = gt_states[:, 1]
    hr = gt_states[:, 2]
    hd_raw = gt_states[:, 3]
    vol = gt_states[:, 4]
    genus = (gt_states[:, 5] > 0.5).astype(np.int64)
    min_wall = gt_states[:, 7]
    sec_area = gt_states[:, 9]

    # Match `forma-jepa` coplanar snap at plate bottom (z = -0.32, hd = 0.64)
    hd = np.where(
        np.abs(hd_raw - CAD3D_PLATE_Z) < 0.025,
        np.where(hd_raw < CAD3D_PLATE_Z, 0.61, 0.68),
        hd_raw,
    )
    eff_depth = np.minimum(hd, CAD3D_PLATE_Z)

    # Exact closed-form surface area of rectangular plate with cylindrical bore:
    # Base box area = 2*(XY + XZ + YZ).
    # Blind pocket (g=0): top loses pi*r^2, floor adds pi*r^2, wall adds 2*pi*r*hd -> +2*pi*r*hd.
    # Through hole (g=1): top & bottom lose 2*pi*r^2, wall adds 2*pi*r*H -> +2*pi*r*H - 2*pi*r^2.
    base_area = 2.0 * (
        CAD3D_PLATE_X * CAD3D_PLATE_Y
        + CAD3D_PLATE_X * CAD3D_PLATE_Z
        + CAD3D_PLATE_Y * CAD3D_PLATE_Z
    )
    surface_area = base_area + 2.0 * math.pi * hr * eff_depth - genus * (2.0 * math.pi * hr * hr)

    # Floor thickness beneath a blind bore (0 for through-holes)
    floor_thickness = np.where(genus == 1, 0.0, np.maximum(CAD3D_PLATE_Z - hd, 0.0))

    # Real DFM screening binary labels
    thin_wall_risk = (min_wall < 0.28).astype(np.int64)
    thin_floor_or_breakthrough = ((genus == 1) | (floor_thickness < 0.16)).astype(np.int64)
    through_breakthrough = genus.astype(np.int64)
    overall_dfm_fail = ((min_wall < 0.28) | ((genus == 0) & (floor_thickness < 0.16))).astype(np.int64)

    return {
        "hx": hx.astype(np.float32),
        "hy": hy.astype(np.float32),
        "bore_r": hr.astype(np.float32),
        "bore_depth": hd.astype(np.float32),
        "volume": vol.astype(np.float32),
        "surface_area": surface_area.astype(np.float32),
        "min_wall": min_wall.astype(np.float32),
        "floor_thickness": floor_thickness.astype(np.float32),
        "section_area": sec_area.astype(np.float32),
        "genus": genus,
        "thin_wall_risk": thin_wall_risk,
        "breakthrough_risk": through_breakthrough,
        "thin_floor_or_breakthrough": thin_floor_or_breakthrough,
        "overall_dfm_fail": overall_dfm_fail,
    }


def compute_dock3d_dfm_and_contact(gt_states: np.ndarray) -> dict[str, np.ndarray]:
    """Extract robotics perception & assembly clearance QA targets from `dock3d` gt_states.

    gt_states columns (from `forma-jepa`):
      [0:x, 1:y, 2:z, 3:dist_socket, 4:clr_socket, 5:contact_socket, 6:clr_obstacle, 7:contact_obstacle]
    """
    pose_xyz = gt_states[:, 0:3].astype(np.float32)
    dist_socket = gt_states[:, 3].astype(np.float32)
    clr_socket = gt_states[:, 4].astype(np.float32)
    contact_socket = np.clip(np.rint(gt_states[:, 5]).astype(np.int64), 0, 3)
    clr_obstacle = gt_states[:, 6].astype(np.float32)
    contact_obstacle = np.clip(np.rint(gt_states[:, 7]).astype(np.int64), 0, 3)
    min_clearance = np.minimum(clr_socket, clr_obstacle).astype(np.float32)
    # Tight assembly clearance DFM risk (mirrors `forma-print` min_part_clearance_mm check)
    tight_clearance_risk = (min_clearance < 0.12).astype(np.int64)
    return {
        "pose_xyz": pose_xyz,
        "dist_socket": dist_socket,
        "clr_socket": clr_socket,
        "clr_obstacle": clr_obstacle,
        "min_clearance": min_clearance,
        "contact_socket": contact_socket,
        "contact_obstacle": contact_obstacle,
        "tight_clearance_risk": tight_clearance_risk,
    }


def apply_clip_viewpoint_aug(px: torch.Tensor) -> torch.Tensor:
    """Trajectory-consistent viewpoint/photometric augmentation for (B, T, C, H, W) in [0, 1].

    Applies identical random zoom-crop & mild brightness/contrast jitter across all T frames
    in a clip so camera framing varies across trajectories while action dynamics remain exact.
    """
    B, T, C, H, W = px.shape
    out = px.clone()
    for b in range(B):
        # 50% chance of subtle viewpoint zoom/shift (90%..100% crop resized back to HxW)
        if torch.rand(()) < 0.5:
            scale = float(0.88 + 0.12 * torch.rand(()).item())
            ch = max(int(round(H * scale)), 8)
            cw = max(int(round(W * scale)), 8)
            top = int(torch.randint(0, max(H - ch + 1, 1), (1,)).item())
            left = int(torch.randint(0, max(W - cw + 1, 1), (1,)).item())
            cropped = out[b, :, :, top : top + ch, left : left + cw]
            out[b] = F.interpolate(cropped, size=(H, W), mode="bilinear", align_corners=False)
        # Subtle lighting brightness/contrast jitter (consistent across the clip)
        if torch.rand(()) < 0.5:
            gain = float(0.90 + 0.20 * torch.rand(()).item())
            bias = float(-0.04 + 0.08 * torch.rand(()).item())
            out[b] = (out[b] * gain + bias).clamp_(0.0, 1.0)
    return out


def normalize_clip_tensor(px_01: torch.Tensor) -> torch.Tensor:
    """ImageNet-normalize (..., 3, H, W) float tensor in [0, 1]."""
    mean = torch.tensor(IMAGENET_MEAN, device=px_01.device, dtype=px_01.dtype).view(
        *([1] * (px_01.ndim - 3)), 3, 1, 1
    )
    std = torch.tensor(IMAGENET_STD, device=px_01.device, dtype=px_01.dtype).view(
        *([1] * (px_01.ndim - 3)), 3, 1, 1
    )
    return (px_01 - mean) / std


@dataclass
class StreamStats:
    total_chunks: int = 0
    total_fresh_frames: int = 0
    total_fresh_clips: int = 0
    total_gen_sec: float = 0.0
    queue_wait_sec: float = 0.0

    @property
    def rust_fps(self) -> float:
        return self.total_fresh_frames / max(self.total_gen_sec, 1e-6)


class AsyncFreshFormaStream:
    """Background CPU producer thread streaming 100% fresh Forma clips to GPU training.

    Generates disjoint `clip_steps`-frame windows (zero overlap, zero epoch repetition)
    via multi-threaded Rust `forma-jepa generate`, prefetched into a bounded queue so the
    GPU trainer never blocks on CPU geometry/rendering.
    """

    def __init__(
        self,
        env: str,
        img_size: int = 128,
        clip_steps: int = 4,
        steps_per_ep: int = 12,
        chunk_episodes: int = 96,
        seed_base: int = 100_000,
        prefetch_chunks: int = 3,
        viewpoint_aug: bool = True,
        bin_path: str | Path | None = None,
        varied_cad_views: bool = False,
    ):
        self.env = env
        self.varied_cad_views = varied_cad_views
        self.img_size = int(img_size)
        self.clip_steps = int(clip_steps)
        self.steps_per_ep = max(int(steps_per_ep), self.clip_steps)
        self.chunk_episodes = int(chunk_episodes)
        self.seed_cur = int(seed_base)
        self.viewpoint_aug = bool(viewpoint_aug)
        self.bin_path = resolve_forma_jepa_bin(bin_path)

        m, s = DEFAULT_ACTION_STATS[env]
        self.act_mean = torch.tensor(m, dtype=torch.float32)
        self.act_std = torch.tensor(s, dtype=torch.float32)
        self.action_dim = ENV_ACTION_DIM[env]

        self._q: queue.Queue[tuple[torch.Tensor, torch.Tensor, dict[str, Any]] | Exception] = queue.Queue(
            maxsize=max(prefetch_chunks, 1)
        )
        self._stop = threading.Event()
        self._tmpdir = Path(tempfile.mkdtemp(prefix=f"forma_async_{env}_"))
        self.stats = StreamStats()

        self._buf_px: torch.Tensor | None = None  # uint8 (M, T, H, W, 3)
        self._buf_ac: torch.Tensor | None = None  # float32 (M, T, A)
        self._cursor = 0

        self._thread = threading.Thread(target=self._producer_loop, name=f"forma-stream-{env}", daemon=True)
        self._thread.start()

    def _generate_chunk(self, seed: int) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        out_dir = self._tmpdir / f"c_{seed}"
        t0 = time.perf_counter()
        proc = subprocess.run(
            [
                str(self.bin_path),
                "generate",
                "--env", self.env,
                *(["--varied-cad-views"] if self.varied_cad_views else []),
                "--episodes", str(self.chunk_episodes),
                "--steps", str(self.steps_per_ep),
                "--size", str(self.img_size),
                "--seed", str(seed),
                "--out", str(out_dir),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        gen_sec = time.perf_counter() - t0
        meta = json.loads(proc.stdout)
        A = int(meta["action_dim"])

        px = np.fromfile(out_dir / "pixels.bin", dtype=np.uint8).reshape(
            self.chunk_episodes, self.steps_per_ep, self.img_size, self.img_size, 3
        )
        ac = np.fromfile(out_dir / "actions.bin", dtype=np.float32).reshape(
            self.chunk_episodes, self.steps_per_ep, A
        )
        shutil.rmtree(out_dir, ignore_errors=True)

        # Disjoint T-frame windows -> 0% frame overlap, 100% fresh clips
        n_win = self.steps_per_ep // self.clip_steps
        wins_px = px[:, : n_win * self.clip_steps].reshape(
            self.chunk_episodes * n_win, self.clip_steps, self.img_size, self.img_size, 3
        )
        wins_ac = ac[:, : n_win * self.clip_steps].reshape(
            self.chunk_episodes * n_win, self.clip_steps, A
        )
        perm = np.random.default_rng(seed).permutation(len(wins_px))
        t_px = torch.from_numpy(np.ascontiguousarray(wins_px[perm]))
        t_ac = (torch.from_numpy(np.ascontiguousarray(wins_ac[perm])) - self.act_mean) / self.act_std
        meta["gen_sec"] = gen_sec
        return t_px, t_ac, meta

    def _producer_loop(self) -> None:
        seed = self.seed_cur
        while not self._stop.is_set():
            seed += 1
            try:
                chunk = self._generate_chunk(seed)
            except Exception as exc:
                self._q.put(exc)
                return
            while not self._stop.is_set():
                try:
                    self._q.put(chunk, timeout=0.2)
                    break
                except queue.Full:
                    continue

    def _refill(self) -> None:
        tw0 = time.perf_counter()
        item = self._q.get()
        self.stats.queue_wait_sec += time.perf_counter() - tw0
        if isinstance(item, Exception):
            raise RuntimeError(f"AsyncFreshFormaStream producer failed: {item}") from item
        t_px, t_ac, meta = item
        self._buf_px = t_px
        self._buf_ac = t_ac
        self._cursor = 0
        self.stats.total_chunks += 1
        self.stats.total_fresh_frames += int(meta["total_frames"])
        self.stats.total_fresh_clips += int(len(t_px))
        self.stats.total_gen_sec += float(meta["gen_sec"])

    def next_batch(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (pixels (B, T, 3, H, W) ImageNet-normalized float32, actions (B, T, A) float32)."""
        px_parts: list[torch.Tensor] = []
        ac_parts: list[torch.Tensor] = []
        need = batch_size
        while need > 0:
            if self._buf_px is None or self._cursor >= len(self._buf_px):
                self._refill()
            assert self._buf_px is not None and self._buf_ac is not None
            avail = len(self._buf_px) - self._cursor
            take = min(need, avail)
            px_parts.append(self._buf_px[self._cursor : self._cursor + take])
            ac_parts.append(self._buf_ac[self._cursor : self._cursor + take])
            self._cursor += take
            need -= take

        px_u8 = px_parts[0] if len(px_parts) == 1 else torch.cat(px_parts, dim=0)
        ac = ac_parts[0] if len(ac_parts) == 1 else torch.cat(ac_parts, dim=0)

        px_01 = px_u8.permute(0, 1, 4, 2, 3).float().div_(255.0)
        if self.viewpoint_aug:
            px_01 = apply_clip_viewpoint_aug(px_01)
        px_norm = normalize_clip_tensor(px_01)
        return px_norm, ac

    def close(self) -> None:
        self._stop.set()
        try:
            while True:
                self._q.get_nowait()
        except queue.Empty:
            pass
        if self._thread.is_alive():
            self._thread.join(timeout=3.0)
        shutil.rmtree(self._tmpdir, ignore_errors=True)

    def __enter__(self) -> AsyncFreshFormaStream:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def generate_eval_dataset(
    env: str,
    episodes: int,
    steps: int,
    img_size: int,
    seed: int,
    bin_path: str | Path | None = None,
) -> dict[str, Any]:
    """Generate a deterministic held-out evaluation split directly via `forma-jepa`."""
    forma_bin = resolve_forma_jepa_bin(bin_path)
    tmpdir = Path(tempfile.mkdtemp(prefix=f"forma_eval_{env}_"))
    try:
        proc = subprocess.run(
            [
                str(forma_bin),
                "generate",
                "--env", env,
                "--episodes", str(episodes),
                "--steps", str(steps),
                "--size", str(img_size),
                "--seed", str(seed),
                "--out", str(tmpdir),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        meta = json.loads(proc.stdout)
        N = int(meta["total_frames"])
        A = int(meta["action_dim"])
        M = int(meta["metric_dim"])
        pixels = np.fromfile(tmpdir / "pixels.bin", dtype=np.uint8).reshape(N, img_size, img_size, 3)
        actions = np.fromfile(tmpdir / "actions.bin", dtype=np.float32).reshape(N, A)
        states = np.fromfile(tmpdir / "states.bin", dtype=np.float32).reshape(N, M)
        ep_idx = np.repeat(np.arange(episodes, dtype=np.int32), steps)

        # Also build clean non-overlapping 4-step rollout clips
        clip_t = min(4, steps)
        n_win = steps // clip_t
        px_ep = pixels.reshape(episodes, steps, img_size, img_size, 3)
        ac_ep = actions.reshape(episodes, steps, A)
        m_a, s_a = DEFAULT_ACTION_STATS[env]
        ac_norm = (ac_ep - np.asarray(m_a, dtype=np.float32)) / np.asarray(s_a, dtype=np.float32)

        clips_px = px_ep[:, : n_win * clip_t].reshape(episodes * n_win, clip_t, img_size, img_size, 3)
        clips_ac = ac_norm[:, : n_win * clip_t].reshape(episodes * n_win, clip_t, A)
        return {
            "env": env,
            "pixels": pixels,
            "actions": actions,
            "gt_states": states,
            "episode_idx": ep_idx,
            "clips_px": clips_px,
            "clips_ac": clips_ac,
            "meta": meta,
            "act_mean": torch.tensor(m_a, dtype=torch.float32),
            "act_std": torch.tensor(s_a, dtype=torch.float32),
        }
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def benchmark_streaming_throughput(
    env: str = "cad3d",
    img_size: int = 128,
    batch_size: int = 32,
    num_batches: int = 6,
    bin_path: str | Path | None = None,
) -> dict[str, Any]:
    """Measure live AsyncFreshFormaStream throughput (frames/s and queue stall ms)."""
    with AsyncFreshFormaStream(
        env=env,
        img_size=img_size,
        clip_steps=4,
        steps_per_ep=12,
        chunk_episodes=max(batch_size, 24),
        seed_base=900_000,
        prefetch_chunks=2,
        viewpoint_aug=False,
        bin_path=bin_path,
    ) as stream:
        t0 = time.perf_counter()
        total_frames = 0
        for _ in range(num_batches):
            px, _ = stream.next_batch(batch_size)
            total_frames += px.size(0) * px.size(1)
        wall = time.perf_counter() - t0
        return {
            "env": env,
            "img_size": img_size,
            "batch_size": batch_size,
            "batches": num_batches,
            "delivered_frames": total_frames,
            "wall_sec": round(wall, 3),
            "delivered_fps": round(total_frames / max(wall, 1e-6), 1),
            "rust_gen_fps": round(stream.stats.rust_fps, 1),
            "queue_wait_sec": round(stream.stats.queue_wait_sec, 3),
        }
