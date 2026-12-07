"""Python bridge between Forma (`forma-jepa` Rust binary) and CleanJepa."""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import torch
from torch.utils.data import Dataset

from cleanjepa import HDF5TrajectoryDataset, split_episodes
from cleanjepa.accel import IMAGENET_MEAN, IMAGENET_STD

WORKTREE_ROOT = Path(__file__).resolve().parents[2]
FORMA_JEPA_BIN = WORKTREE_ROOT / "target" / "release" / "forma-jepa"
EXP_ROOT = Path(__file__).resolve().parent


def ensure_mpl_config() -> None:
    cfg = EXP_ROOT / ".mplconfig"
    cfg.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cfg))


class FormaServer:
    """Persistent stdio client for `forma-jepa server` (~0.3-1.5 ms/step)."""

    def __init__(self, bin_path: Path = FORMA_JEPA_BIN):
        self.bin_path = Path(bin_path)
        self.proc: subprocess.Popen[bytes] | None = None

    def __enter__(self) -> FormaServer:
        self.proc = subprocess.Popen(
            [str(self.bin_path), "server"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            bufsize=0,
        )
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def close(self) -> None:
        if self.proc is not None:
            try:
                assert self.proc.stdin is not None
                self.proc.stdin.write(b'{"cmd":"quit"}\n')
                self.proc.stdin.flush()
            except Exception:
                pass
            try:
                self.proc.wait(timeout=3)
            except Exception:
                self.proc.kill()
            self.proc = None

    def _call(self, payload: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None
        line = (json.dumps(payload) + "\n").encode("utf-8")
        self.proc.stdin.write(line)
        self.proc.stdin.flush()

        hdr_bytes = self.proc.stdout.readline()
        if not hdr_bytes:
            raise RuntimeError("forma-jepa server closed unexpectedly")
        hdr = json.loads(hdr_bytes.decode("utf-8"))
        nbytes = int(hdr["rgb_bytes"])
        buf = bytearray(nbytes)
        mv = memoryview(buf)
        got = 0
        while got < nbytes:
            chunk = self.proc.stdout.read(nbytes - got)
            if not chunk:
                raise RuntimeError("forma-jepa server truncated rgb stream")
            mv[got : got + len(chunk)] = chunk
            got += len(chunk)

        size = int(payload.get("size", 64))
        rgb = np.frombuffer(buf, dtype=np.uint8).reshape(size, size, 3).copy()
        next_state = np.asarray(hdr["next_state"], dtype=np.float64)
        metrics = np.asarray(hdr["metrics"], dtype=np.float64)
        return next_state, metrics, rgb

    def render(self, env: str, state: list[float] | np.ndarray, size: int = 64) -> tuple[np.ndarray, np.ndarray]:
        _, metrics, rgb = self._call({
            "cmd": "render",
            "env": env,
            "state": [float(x) for x in state],
            "size": int(size),
        })
        return rgb, metrics

    def step(
        self,
        env: str,
        state: list[float] | np.ndarray,
        action: list[float] | np.ndarray,
        size: int = 64,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self._call({
            "cmd": "step",
            "env": env,
            "state": [float(x) for x in state],
            "action": [float(x) for x in action],
            "size": int(size),
        })


def generate_and_pack_h5(
    env: str,
    episodes: int,
    steps: int,
    size: int,
    seed: int,
    out_dir: Path,
) -> tuple[Path, dict[str, Any]]:
    """Run multi-threaded Rust generator and pack into CleanJepa-native `*_c1.h5`."""
    raw_dir = out_dir / f"{env}_raw"
    h5_path = out_dir / f"forma_{env}_c1.h5"
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(FORMA_JEPA_BIN),
        "generate",
        "--env", env,
        "--episodes", str(episodes),
        "--steps", str(steps),
        "--size", str(size),
        "--seed", str(seed),
        "--out", str(raw_dir),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    meta = json.loads(proc.stdout)

    N = int(meta["total_frames"])
    A = int(meta["action_dim"])
    M = int(meta["metric_dim"])

    pixels = np.fromfile(raw_dir / "pixels.bin", dtype=np.uint8).reshape(N, size, size, 3)
    actions = np.fromfile(raw_dir / "actions.bin", dtype=np.float32).reshape(N, A)
    states = np.fromfile(raw_dir / "states.bin", dtype=np.float32).reshape(N, M)
    ep_idx = np.repeat(np.arange(episodes, dtype=np.int32), steps)
    step_idx = np.tile(np.arange(steps, dtype=np.int32), episodes)

    t0 = time.perf_counter()
    with h5py.File(h5_path, "w") as f:
        f.create_dataset("pixels", data=pixels, chunks=(min(steps, N), size, size, 3), compression="gzip", compression_opts=1)
        f.create_dataset("action", data=actions)
        f.create_dataset("episode_idx", data=ep_idx)
        f.create_dataset("step_idx", data=step_idx)
        f.create_dataset("gt_states", data=states)
        f.attrs["env"] = env
        f.attrs["metric_names"] = json.dumps(meta["metric_names"])
        f.attrs["forma_fps"] = float(meta["fps"])
    pack_sec = time.perf_counter() - t0
    meta["h5_pack_sec"] = round(pack_sec, 3)
    meta["h5_size_mb"] = round(h5_path.stat().st_size / (1024 * 1024), 2)

    # Verify drop-in compatibility with CleanJepa's native HDF5TrajectoryDataset
    ds_check = HDF5TrajectoryDataset(str(h5_path), num_steps=4, frameskip=1, img_size=size)
    sample = ds_check[0]
    assert sample["pixels"].shape == (4, 3, size, size), f"unexpected pixel shape {sample['pixels'].shape}"
    assert sample["action"].shape == (4, A), f"unexpected action shape {sample['action'].shape}"
    meta["cleanjepa_h5_verified"] = True
    meta["cleanjepa_windows"] = len(ds_check)

    # Clean raw temp binaries to save disk space
    for fname in ("pixels.bin", "actions.bin", "states.bin"):
        (raw_dir / fname).unlink(missing_ok=True)

    return h5_path, meta


def generate_grid_arrays(env: str, n: int, size: int, out_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Generate a regular N x N grid of states for latent manifold visualizations."""
    gdir = out_dir / f"grid_{env}_{n}_{size}"
    subprocess.run(
        [str(FORMA_JEPA_BIN), "grid", "--env", env, "--n", str(n), "--size", str(size), "--out", str(gdir)],
        capture_output=True,
        text=True,
        check=True,
    )
    meta = json.loads((gdir / "meta.json").read_text())
    cnt = int(meta["count"])
    mdim = int(meta["metric_dim"])
    pixels = np.fromfile(gdir / "pixels.bin", dtype=np.uint8).reshape(cnt, size, size, 3)
    states = np.fromfile(gdir / "states.bin", dtype=np.float32).reshape(cnt, mdim)
    return pixels, states


def normalize_rgb_batch(rgb_uint8: np.ndarray) -> torch.Tensor:
    """(N, H, W, 3) uint8 -> (N, 3, H, W) ImageNet-normalized float32."""
    x = torch.from_numpy(np.ascontiguousarray(rgb_uint8)).permute(0, 3, 1, 2).float() / 255.0
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (x - mean) / std


class FastMemoryTrajectoryDataset(Dataset):
    """RAM-cached window dataset matching CleanJepa's HDF5TrajectoryDataset bit-for-bit."""

    def __init__(
        self,
        h5_path: str | Path,
        num_steps: int = 4,
        episodes: list[int] | None = None,
    ):
        with h5py.File(h5_path, "r") as f:
            self.pixels_u8 = torch.from_numpy(f["pixels"][:])  # (N, H, W, 3)
            ep = f["episode_idx"][:]
            step = f["step_idx"][:]
            actions = f["action"][:].astype(np.float32)
            self.gt_states = torch.from_numpy(f["gt_states"][:].astype(np.float32))
            self.metric_names = json.loads(f.attrs["metric_names"])

        self.all_episodes = np.unique(ep)
        self.num_steps = num_steps
        self.action_dim = int(actions.shape[-1])
        self.act_mean = torch.from_numpy(actions.mean(axis=0))
        self.act_std = torch.from_numpy(actions.std(axis=0) + 1e-6)
        self.actions_norm = (torch.from_numpy(actions) - self.act_mean) / self.act_std

        span = num_steps - 1
        idx = np.arange(max(0, len(ep) - span))
        ok = (ep[idx + span] == ep[idx]) & (step[idx + span] == step[idx] + span)
        if episodes is not None:
            ok &= np.isin(ep[idx], np.asarray(episodes))
        self.indices = idx[ok]
        self.mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        s = int(self.indices[i])
        T = self.num_steps
        px = self.pixels_u8[s : s + T].permute(0, 3, 1, 2).float() / 255.0
        px = (px - self.mean) / self.std
        act = self.actions_norm[s : s + T]
        gt = self.gt_states[s : s + T]
        return {"pixels": px, "action": act, "gt": gt}


def load_train_val_datasets(
    h5_path: str | Path,
    num_steps: int = 4,
    val_fraction: float = 0.15,
    seed: int = 0,
) -> tuple[FastMemoryTrajectoryDataset, FastMemoryTrajectoryDataset]:
    with h5py.File(h5_path, "r") as f:
        eps = np.unique(f["episode_idx"][:])
    train_eps, val_eps = split_episodes(eps, val_fraction=val_fraction, seed=seed)
    return (
        FastMemoryTrajectoryDataset(h5_path, num_steps=num_steps, episodes=train_eps),
        FastMemoryTrajectoryDataset(h5_path, num_steps=num_steps, episodes=val_eps),
    )


def analytic_cad3d_iou(p_pred: np.ndarray, p_target: np.ndarray) -> float:
    """Exact 3D volumetric IoU between two `cad3d` machined plates (grid-integrated at 48x36x24)."""
    xs = np.linspace(-1.30, 1.30, 48, dtype=np.float32)
    ys = np.linspace(-1.00, 1.00, 36, dtype=np.float32)
    zs = np.linspace(-0.32, 0.32, 24, dtype=np.float32)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")

    def solid_mask(p: np.ndarray) -> np.ndarray:
        hx, hy, hr, hd = float(p[0]), float(p[1]), float(p[2]), float(p[3])
        if abs(hd - 0.64) < 0.025:
            hd = 0.61 if hd < 0.64 else 0.68
        in_hole = ((X - hx) ** 2 + (Y - hy) ** 2 <= hr**2) & (Z >= 0.32 - hd)
        return ~in_hole

    m1 = solid_mask(p_pred)
    m2 = solid_mask(p_target)
    inter = float(np.logical_and(m1, m2).sum())
    union = float(np.logical_or(m1, m2).sum())
    return inter / max(union, 1.0)
