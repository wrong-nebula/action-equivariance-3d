"""Track 1 (Tomographic 12-Height Z-Sweep + Direct Frozen-DINOv2-Small <2 ms Distillation
+ Hybrid 24-Pose Neural->Exact Cascade) AND Track 3 Cross-Domain Validation
(dock3d 1.024M Forma-JEPA vs. Frozen DINOv2-Small vs. Untrained ViT).

Stages:
  1. A/B Proof: 3-Height Slice (`3height`) vs. 12-Height Tomographic Z-Sweep (`tomo12`)
     on 88 unseen real STLs (704 configs, 224px) using Frozen DINOv2-Small (22M) with
     5-fold CV-regularized L2 linear probes (trained strictly on 2,000 procedural parts)
     and 500-resample mesh-clustered paired bootstrap 95% CIs & p-values.
  2. Direct Frozen-DINOv2-Small Distillation (`Forma-DFM-Tiny-v2`, ViT-Tiny-p8, 3.65M,
     128x128 native -> 16x16=256 patches, 1-to-1 grid match with dinov2_vits14 at 224px)
     initialized from Exp 7b `model_b_morph_patch.pt` (encoder explicitly unfrozen),
     distilled for 800 steps x B=48 = 38,400 fresh `tomo12` 4-View NDT Quartet frames
     (ZERO DFM labels!) matching CLS + all 256 patch tokens (cosine + smooth-L1,
     Muon + AdamW, fp32 student, fp16 frozen teacher). Evaluated vs Frozen DINOv2-S and
     Exp 7b Model B on the exact same `tomo12` 88-mesh/704-config benchmark + exact
     batched & single-part CUDA Graph fp16 latency benchmarks.
  3. Hybrid 24-Pose Neural->Exact Cascade (88 unseen real STLs x 24 poses = 2,112 configs
     at 62 mm, `tomo12`): score all 24 poses in 1 GPU batch, verify ONLY Top-K (K=1,2,3)
     with exact `forma_print::audit_mesh` (guaranteed 0% false-pass rate!). Reports
     Pass Rate, Oracle Capture %, Overhang Area reduction, and exact wall-clock speedup.
  4. Track 3 Cross-Domain Validation (`dock3d` Robotics/BVH Contact): fresh held-out
     120 train + 60 test episodes x 20 steps at 128px comparing Untrained 12L ViT-Tiny,
     Frozen DINOv2-Small (22M, 224px), and 1.024M-frame `dock3d_levjepa16.pt` (7.91M,
     128px) via episode-CV Ridge / L2-Logistic probes + 500-resample episode-clustered
     paired bootstrap 95% CIs & p-values + fp16 single-frame & batched latency.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import queue
import shutil
import statistics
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
from torch import nn

EXP_DIR = Path(__file__).resolve().parent
COLAB_DIR = EXP_DIR / "colab_scale_exp4"
for _p in (str(EXP_DIR), str(COLAB_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("MPLCONFIGDIR", str(EXP_DIR / ".mplconfig"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cleanjepa import JEPAWorldModel
from cleanjepa.utils import eval_mode
from eval_4_directions import binary_auroc
from exp7b_equivariance_showdown import (
    build_vit_tiny_p8_wm,
    compute_binary_metrics,
    eval_orientation_picker,
    load_dinov2_small,
    norm_u8_chw,
)
from exp8_rung3_adapt_and_repair import (
    DFM_CHECKS,
    LinearProbeBank,
    TinySmokeDino,
    compute_patch_coherence_from_tokens,
    dino_forward_cls_patches,
    fit_cv_linear_probe_bank,
)
from presets import MODEL_PRESETS, detect_hardware
from scale_trainer import (
    build_scaled_world_model,
    load_checkpoint,
    make_warmup_cosine_lambda,
    split_muon_adamw_params,
)
from train_utils import Muon


# ---------------------------------------------------------------------------
# Pure-Rust Data Generation & Audit Helpers (with --slice-mode & --orient-set)
# ---------------------------------------------------------------------------


def resize_bchw(x: torch.Tensor, size: int, mode: str = "bilinear") -> torch.Tensor:
    if x.shape[-1] == size and x.shape[-2] == size:
        return x
    if mode == "area":
        return F.interpolate(x, size=(size, size), mode="area")
    return F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)


def generate_quartet_split_mode(
    bin_path: str | Path,
    episodes: int,
    size: int,
    seed: int,
    slice_mode: str,
    out_dir: Path,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [
            str(bin_path),
            "generate-multifam-v2",
            "--eval-quartet",
            "--episodes", str(episodes),
            "--size", str(size),
            "--seed", str(seed),
            "--slice-mode", slice_mode,
            "--out", str(out_dir),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    meta = json.loads(proc.stdout)
    px = np.fromfile(out_dir / "pixels.bin", dtype=np.uint8).reshape(episodes, 4, size, size, 3)
    st = np.fromfile(out_dir / "states.bin", dtype=np.float32).reshape(episodes, 18)
    mm = np.fromfile(out_dir / "mm_per_px.bin", dtype=np.float32).reshape(episodes)
    px_file = out_dir / "pixels.bin"
    if px_file.exists():
        px_file.unlink()
    return {"pixels": px, "states": st, "mm_per_px": mm, "meta": meta}


def audit_real_meshes_mode(
    bin_path: str | Path,
    mesh_dir: Path,
    size: int,
    orient_set: int,
    slice_mode: str,
    out_dir: Path,
    scales: list[float] | None = None,
    use_memmap: bool = False,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(bin_path),
        "audit-meshes-v2",
        "--mesh-dir", str(mesh_dir),
        "--size", str(size),
        "--orient-set", str(orient_set),
        "--slice-mode", slice_mode,
        "--out", str(out_dir),
    ]
    if scales is not None:
        cmd.extend(["--scales", ",".join(str(s) for s in scales)])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    summary = json.loads(proc.stdout)
    manifest = json.loads((out_dir / "manifest.json").read_text())
    n_cfg = int(manifest["num_configs"])
    if use_memmap:
        px = np.memmap(out_dir / "pixels.bin", mode="r", dtype=np.uint8, shape=(n_cfg, 4, size, size, 3))
    else:
        px = np.fromfile(out_dir / "pixels.bin", dtype=np.uint8).reshape(n_cfg, 4, size, size, 3)
    st = np.fromfile(out_dir / "states.bin", dtype=np.float32).reshape(n_cfg, 18)
    mm = np.fromfile(out_dir / "mm_per_px.bin", dtype=np.float32).reshape(n_cfg)
    if not use_memmap:
        px_file = out_dir / "pixels.bin"
        if px_file.exists():
            px_file.unlink()
    return {"pixels": px, "states": st, "mm_per_px": mm, "manifest": manifest, "summary": summary}


def generate_dock3d_split(
    bin_path: str | Path,
    episodes: int,
    steps: int,
    size: int,
    seed: int,
    out_dir: Path,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [
            str(bin_path),
            "generate",
            "--env", "dock3d",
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
    n = episodes * steps
    px = np.fromfile(out_dir / "pixels.bin", dtype=np.uint8).reshape(n, size, size, 3)
    st = np.fromfile(out_dir / "states.bin", dtype=np.float32).reshape(n, int(meta["metric_dim"]))
    ep_idx = np.repeat(np.arange(episodes, dtype=np.int64), steps)
    return {"pixels": px, "states": st, "episode_idx": ep_idx, "meta": meta}


class AsyncTomo12QuartetStream:
    """Streams 100% fresh 7-family 4-View NDT Quartet frames with `--slice-mode tomo12` (ZERO DFM labels)."""

    def __init__(
        self,
        bin_path: str | Path,
        img_size: int = 224,
        slice_mode: str = "tomo12",
        chunk_episodes: int = 80,
        seed_base: int = 940_000,
        prefetch: int = 3,
    ):
        self.bin_path = str(bin_path)
        self.img_size = img_size
        self.slice_mode = slice_mode
        self.chunk_episodes = chunk_episodes
        self.seed_cur = seed_base
        self._q: queue.Queue[np.ndarray | BaseException] = queue.Queue(maxsize=prefetch)
        self._stop = threading.Event()
        self._tmpdir = Path(tempfile.mkdtemp(prefix="forma_tomo12_distill_"))
        self._thread: threading.Thread | None = None
        self._buf: np.ndarray | None = None
        self._cursor = 0
        self.total_frames = 0
        self.total_gen_sec = 0.0

    def __enter__(self) -> AsyncTomo12QuartetStream:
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
            cdir = self._tmpdir / f"q_{cid}"
            try:
                t0 = time.perf_counter()
                subprocess.run(
                    [
                        self.bin_path,
                        "generate-multifam-v2",
                        "--eval-quartet",
                        "--skip-audit",
                        "--slice-mode", self.slice_mode,
                        "--episodes", str(self.chunk_episodes),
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
                    self.chunk_episodes * 4, self.img_size, self.img_size, 3
                )
                shutil.rmtree(cdir, ignore_errors=True)
                self.total_frames += len(px)
                self.total_gen_sec += dt
                perm = np.random.default_rng(seed).permutation(len(px))
                item = px[perm]
                while not self._stop.is_set():
                    try:
                        self._q.put(item, timeout=0.2)
                        break
                    except queue.Full:
                        continue
            except BaseException as exc:
                self._q.put(exc)
                return

    def next_batch(self, batch_size: int) -> np.ndarray:
        out = []
        need = batch_size
        while need > 0:
            if self._buf is None or self._cursor >= len(self._buf):
                item = self._q.get()
                if isinstance(item, BaseException):
                    raise item
                self._buf = item
                self._cursor = 0
            assert self._buf is not None
            take = min(need, len(self._buf) - self._cursor)
            out.append(self._buf[self._cursor : self._cursor + take])
            self._cursor += take
            need -= take
        return np.concatenate(out, axis=0)


# ---------------------------------------------------------------------------
# Feature Extraction & Latency Benchmarks (4-View Quartet & 1-View Dock3D)
# ---------------------------------------------------------------------------


@torch.no_grad()
def extract_dino_4view_pmm(
    backbone: nn.Module,
    pixels_u8: np.ndarray,
    device: torch.device,
    batch_parts: int = 16,
    use_fp16: bool = True,
) -> np.ndarray:
    """Streaming 4-view [CLS, mean(patches), max(patches)] extraction for DINOv2-Small (224px)."""
    N, V, H, W, C = pixels_u8.shape
    out = []
    backbone.eval()
    use_amp = use_fp16 and device.type == "cuda"
    for i in range(0, N, batch_parts):
        chunk = np.ascontiguousarray(pixels_u8[i : i + batch_parts]).reshape(-1, H, W, C)
        x = norm_u8_chw(chunk, device)
        x224 = resize_bchw(x, 224, mode="bilinear")
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            cls_tok, patches = dino_forward_cls_patches(backbone, x224)
            pmm = torch.cat([cls_tok, patches.mean(dim=1), patches.max(dim=1).values], dim=-1)
        out.append(pmm.float().cpu().numpy().reshape(-1, V * pmm.shape[-1]))
    return np.concatenate(out, axis=0)


@torch.no_grad()
def extract_vit_4view_pmm(
    wm: JEPAWorldModel,
    pixels_u8: np.ndarray,
    device: torch.device,
    batch_parts: int = 32,
    use_fp16: bool = True,
) -> np.ndarray:
    """Streaming 4-view [CLS, mean(patches), max(patches)] extraction for native 128px ViT-Tiny-p8."""
    N, V, H, W, C = pixels_u8.shape
    target_sz = int(wm.encoder.img_size)
    out = []
    use_amp = use_fp16 and device.type == "cuda"
    with eval_mode(wm):
        for i in range(0, N, batch_parts):
            chunk = np.ascontiguousarray(pixels_u8[i : i + batch_parts]).reshape(-1, H, W, C)
            x = norm_u8_chw(chunk, device)
            view = resize_bchw(x, target_sz, mode="area")
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                all_tok = wm.encoder(view, return_tokens="all", pool=1)
                cls_tok = all_tok[:, 0]
                patches = all_tok[:, 1:]
                pmm = torch.cat([cls_tok, patches.mean(dim=1), patches.max(dim=1).values], dim=-1)
            out.append(pmm.float().cpu().numpy().reshape(-1, V * pmm.shape[-1]))
    return np.concatenate(out, axis=0)


@torch.no_grad()
def benchmark_4view_batched_ms(
    model_kind: str,
    model: nn.Module,
    sample_px: np.ndarray,
    device: torch.device,
    use_fp16: bool,
    batch_parts: int = 16,
) -> float:
    """Measure exact batched GPU ms/part for all 4 NDT views (warmed up, synchronized)."""
    is_cpu = device.type != "cuda"
    n = min(batch_parts, len(sample_px))
    if is_cpu:
        n = min(n, 2)
    target_sz = int(model.encoder.img_size) if model_kind == "vit" else 224  # type: ignore[attr-defined]
    x = norm_u8_chw(np.ascontiguousarray(sample_px[:n]).reshape(n * 4, sample_px.shape[2], sample_px.shape[3], 3), device)
    x = resize_bchw(x, target_sz, mode="area" if model_kind == "vit" else "bilinear")
    use_amp = use_fp16 and device.type == "cuda"
    if use_amp:
        x = x.half()

    model.eval()
    n_warm = 1 if is_cpu else 10
    n_rep = 2 if is_cpu else 30
    if model_kind == "vit":
        enc_run = copy.deepcopy(model.encoder).half() if use_amp else model.encoder  # type: ignore[attr-defined]
        enc_run.eval()
        for _ in range(n_warm):
            _ = enc_run(x, return_tokens="all", pool=1)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times = []
        for _ in range(n_rep):
            t0 = time.perf_counter()
            all_tok = enc_run(x, return_tokens="all", pool=1)
            _ = torch.cat([all_tok[:, 0], all_tok[:, 1:].mean(1), all_tok[:, 1:].max(1).values], dim=-1)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0 / n)
        if use_amp:
            del enc_run
    else:
        bb_run = copy.deepcopy(model).half() if use_amp else model
        bb_run.eval()
        for _ in range(n_warm):
            _ = dino_forward_cls_patches(bb_run, x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times = []
        for _ in range(n_rep):
            t0 = time.perf_counter()
            cls_tok, patches = dino_forward_cls_patches(bb_run, x)
            _ = torch.cat([cls_tok, patches.mean(1), patches.max(1).values], dim=-1)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0 / n)
        if use_amp:
            del bb_run

    return round(float(np.median(times)), 3)


@torch.inference_mode()
def benchmark_single_part_cuda_graph(
    wm: JEPAWorldModel,
    bank: LinearProbeBank,
    sample_px: np.ndarray,
    device: torch.device,
) -> dict[str, Any]:
    """Exact single-part (1 part = 4 views, 128px native) fp16 eager + CUDA Graph replay timing."""
    target_sz = int(wm.encoder.img_size)
    n_views = min(2, len(sample_px))
    views_list = []
    for k in range(n_views):
        x = norm_u8_chw(np.ascontiguousarray(sample_px[k]), device)
        x = resize_bchw(x, target_sz, mode="area")
        views_list.append(x.half() if device.type == "cuda" else x)

    names = [name for name, _ in DFM_CHECKS]
    mean = torch.from_numpy(bank.mu).to(device)
    std = torch.from_numpy(bank.sd).to(device)
    weight = torch.from_numpy(np.stack([bank.weights[n][0] for n in names])).to(device)
    bias = torch.tensor([bank.weights[n][1] for n in names], device=device, dtype=torch.float32)

    if device.type != "cuda":
        enc = copy.deepcopy(wm.encoder).eval().to(device)
        batch = views_list[0].clone()
        t0 = time.perf_counter()
        toks = enc(batch, return_tokens="all", pool=1)
        pat = toks[:, 1:]
        pooled = torch.cat((toks[:, 0], pat.mean(1), pat.max(1).values), dim=1)
        x_in = (pooled.float().reshape(1, -1) - mean) / std
        _ = torch.sigmoid(F.linear(x_in, weight, bias))
        dt = (time.perf_counter() - t0) * 1000.0
        return {
            "gpu": "CPU",
            "precision": "fp32",
            "parts_per_call": 1,
            "views_per_part": 4,
            "size_px": target_sz,
            "eager": {"median_ms": round(dt, 3), "p95_ms": round(dt, 3)},
            "cuda_graph": None,
        }

    enc = copy.deepcopy(wm.encoder).eval().cuda().half()
    batch = views_list[0].clone()

    def predict() -> torch.Tensor:
        toks = enc(batch, return_tokens="all", pool=1)
        pat = toks[:, 1:]
        pooled = torch.cat((toks[:, 0], pat.mean(1), pat.max(1).values), dim=1)
        x_in = (pooled.float().reshape(1, -1) - mean) / std
        return torch.sigmoid(F.linear(x_in, weight, bias))

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(20):
            predict()
    torch.cuda.current_stream().wait_stream(stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = predict()

    for v in views_list:
        batch.copy_(v)
        graph.replay()
        torch.testing.assert_close(captured, predict(), atol=2e-3, rtol=2e-3)

    def _time(fn: Any) -> dict[str, float]:
        samples = []
        for i in range(110):
            torch.cuda.synchronize()
            t0 = time.perf_counter_ns()
            batch.copy_(views_list[i % len(views_list)])
            fn()
            torch.cuda.synchronize()
            if i >= 10:
                samples.append((time.perf_counter_ns() - t0) / 1e6)
        return {
            "median_ms": round(float(statistics.median(samples)), 3),
            "p95_ms": round(float(np.percentile(samples, 95)), 3),
        }

    res = {
        "gpu": torch.cuda.get_device_name(),
        "precision": "fp16",
        "parts_per_call": 1,
        "views_per_part": 4,
        "size_px": target_sz,
        "timed_calls": 100,
        "scope": "Device-resident normalized quartet copy, encoder, CLS/mean/max pooling, six standardized DFM probes, host sync",
        "eager": _time(predict),
        "cuda_graph": _time(graph.replay),
    }
    del enc, graph, captured
    return res


# ---------------------------------------------------------------------------
# Paired Bootstrap Helpers (Mesh-Clustered for Real STLs, Episode-Clustered for Dock3D)
# ---------------------------------------------------------------------------


def paired_test_stats(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    diff = a - b
    p_le = float((diff <= 0.0).mean())
    p_ge = float((diff >= 0.0).mean())
    p_two = min(1.0, 2.0 * min(p_le, p_ge))
    floor_p = 1.0 / (len(diff) + 1)
    return {
        "delta_mean": round(float(diff.mean()), 4),
        "ci95_lo": round(float(np.percentile(diff, 2.5)), 4),
        "ci95_hi": round(float(np.percentile(diff, 97.5)), 4),
        "p_one_sided_gt": round(max(p_le, floor_p), 5),
        "p_two_sided": round(max(p_two, floor_p), 5),
    }


def ci95_pair(arr: np.ndarray) -> list[float]:
    lo, hi = np.percentile(arr, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def bootstrap_real_stl_models(
    preds_by_model: dict[str, dict[str, np.ndarray]],
    y_by_check: dict[str, np.ndarray],
    active_checks: list[str],
    real_st: np.ndarray,
    entries: list[dict[str, Any]],
    pairs: list[tuple[str, str]],
    n_boot: int = 500,
    seed: int = 2026,
) -> dict[str, Any]:
    """500-resample mesh-clustered paired bootstrap 95% CIs & p-values (AUROC + 4-Pose Picker)."""
    rng = np.random.default_rng(seed)
    model_names = list(preds_by_model.keys())

    # Cluster by unique mesh filename
    mesh_to_rows: dict[str, list[int]] = {}
    for i, e in enumerate(entries):
        mesh_to_rows.setdefault(e["filename"], []).append(i)
    mesh_list = sorted(mesh_to_rows.keys())
    n_meshes = len(mesh_list)

    # Precompute eligible 4-pose orientation picker groups per mesh
    mesh_orient_groups: dict[str, list[list[int]]] = {fn: [] for fn in mesh_list}
    by_fn_scale: dict[tuple[str, float], list[int]] = {}
    for e in entries:
        by_fn_scale.setdefault((e["filename"], float(e["scale_mm"])), []).append(int(e["index"]))
    for (fn, _sc), idxs in by_fn_scale.items():
        gt_p = [bool(real_st[i, 1] > 0.5) for i in idxs]
        if any(gt_p) and not all(gt_p):
            mesh_orient_groups[fn].append(idxs)

    boot_mean = {m: np.zeros(n_boot, dtype=np.float64) for m in model_names}
    boot_chk = {m: {k: np.zeros(n_boot, dtype=np.float64) for k in active_checks} for m in model_names}
    boot_picker = {m: np.zeros(n_boot, dtype=np.float64) for m in model_names}

    for b in range(n_boot):
        sampled_mesh_ids = rng.integers(n_meshes, size=n_meshes)
        idx = np.concatenate([mesh_to_rows[mesh_list[mi]] for mi in sampled_mesh_ids])
        for m in model_names:
            vals = []
            for k in active_checks:
                yb = y_by_check[k][idx]
                pb = preds_by_model[m][k][idx]
                auc = binary_auroc(yb, pb) if len(np.unique(yb)) >= 2 else 0.5
                boot_chk[m][k][b] = auc
                vals.append(auc)
            boot_mean[m][b] = float(np.mean(vals)) if vals else 0.5

            # 4-pose picker accuracy on the same resampled meshes
            hits = 0
            tot = 0
            p_pr = preds_by_model[m]["printable"]
            for mi in sampled_mesh_ids:
                for g_idxs in mesh_orient_groups[mesh_list[mi]]:
                    pick = max(g_idxs, key=lambda r: float(p_pr[r]))
                    hits += 1 if real_st[pick, 1] > 0.5 else 0
                    tot += 1
            boot_picker[m][b] = (100.0 * hits / tot) if tot > 0 else 0.0

    paired_mean = {}
    paired_per_check: dict[str, dict[str, Any]] = {k: {} for k in active_checks}
    paired_picker = {}
    for a, b_m in pairs:
        if a in boot_mean and b_m in boot_mean:
            key = f"{a}_vs_{b_m}"
            paired_mean[key] = paired_test_stats(boot_mean[a], boot_mean[b_m])
            paired_picker[key] = paired_test_stats(boot_picker[a], boot_picker[b_m])
            for k in active_checks:
                paired_per_check[k][key] = paired_test_stats(boot_chk[a][k], boot_chk[b_m][k])

    return {
        "n_boot": n_boot,
        "n_meshes": n_meshes,
        "mean_auroc_ci95": {m: ci95_pair(boot_mean[m]) for m in model_names},
        "per_check_ci95": {m: {k: ci95_pair(boot_chk[m][k]) for k in active_checks} for m in model_names},
        "picker_acc_pct_ci95": {m: [round(float(np.percentile(boot_picker[m], 2.5)), 2), round(float(np.percentile(boot_picker[m], 97.5)), 2)] for m in model_names},
        "paired_mean_auroc": paired_mean,
        "paired_per_check_auroc": paired_per_check,
        "paired_picker_acc_pct": paired_picker,
    }


def eval_probes_on_splits(
    X_tr: np.ndarray,
    st_tr: np.ndarray,
    X_id: np.ndarray,
    st_id: np.ndarray,
    X_real: np.ndarray,
    st_real: np.ndarray,
    real_entries: list[dict[str, Any]],
    device: torch.device,
    seed: int = 42,
) -> tuple[LinearProbeBank, dict[str, Any], dict[str, np.ndarray]]:
    """Train CV-tuned linear probes strictly on procedural X_tr; evaluate on ID and Real STLs."""
    bank, cv_scores = fit_cv_linear_probe_bank(X_tr, st_tr, device=device, seed=seed)
    p_id = bank.predict_all(X_id)
    p_real = bank.predict_all(X_real)

    per_check: dict[str, Any] = {}
    id_aucs, ood_aucs = [], []
    for cname, col in DFM_CHECKS:
        y_id = (st_id[:, col] > 0.5).astype(np.int64)
        y_re = (st_real[:, col] > 0.5).astype(np.int64)
        m_id = compute_binary_metrics(y_id, p_id[cname])
        m_re = compute_binary_metrics(y_re, p_real[cname])
        per_check[cname] = {
            "cv_auroc": cv_scores[cname],
            "best_c": bank.best_c[cname],
            "id_auroc": m_id["auroc"],
            "id_f1": m_id["macro_f1"],
            "ood_auroc": m_re["auroc"],
            "ood_f1": m_re["macro_f1"],
            "ood_pos_rate": round(float(y_re.mean()), 4),
        }
        if len(np.unique(y_id)) >= 2:
            id_aucs.append(m_id["auroc"])
        if len(np.unique(y_re)) >= 2:
            ood_aucs.append(m_re["auroc"])

    picker = eval_orientation_picker(p_real["printable"], st_real, real_entries)
    picker_clean = {k: v for k, v in picker.items() if k != "per_group_hits"}

    summary = {
        "mean_id_auroc": round(float(np.mean(id_aucs)), 4) if id_aucs else 0.5,
        "mean_ood_auroc": round(float(np.mean(ood_aucs)), 4) if ood_aucs else 0.5,
        "per_check": per_check,
        "orientation_picker_4pose": picker_clean,
    }
    return bank, summary, p_real


# ---------------------------------------------------------------------------
# Stage 2: Direct Frozen-DINOv2-Small Distillation (Forma-DFM-Tiny-v2, 128px)
# ---------------------------------------------------------------------------


def train_forma_dfm_tiny_v2_direct_frozen_dino(
    frozen_dino: nn.Module,
    model_b_init: JEPAWorldModel,
    bin_path: str | Path,
    val_quartet_px: np.ndarray,
    device: torch.device,
    steps: int = 800,
    batch_size: int = 48,
    eval_every: int = 100,
    chunk_episodes: int = 80,
    seed: int = 42,
) -> tuple[JEPAWorldModel, nn.Module, list[dict[str, Any]], float]:
    """Direct 100% self-supervised CLS + 16x16 (256-patch) distillation from FROZEN DINOv2-Small
    (224px) into native 128px ViT-Tiny-p8 (3.65M, p=8 -> 16x16=256 patches, exact 1-to-1 grid!).
    ZERO DFM labels used during distillation!
    """
    torch.manual_seed(seed)
    student = copy.deepcopy(model_b_init).to(device)
    assert int(student.encoder.img_size) == 128, f"Expected native 128px ViT-Tiny-p8, got {student.encoder.img_size}"
    # CRITICAL: model_b_init was frozen for eval, so explicitly unfreeze student.encoder!
    for name, p in student.named_parameters():
        p.requires_grad_(name.startswith("encoder."))

    frozen_dino.eval()
    for p in frozen_dino.parameters():
        p.requires_grad_(False)

    s_dim = int(student.encoder.embed_dim)  # 192
    t_dim = int(frozen_dino.norm.normalized_shape[0])  # 384
    proj = nn.ModuleDict(
        {
            "cls": nn.Linear(s_dim, t_dim),
            "pat": nn.Linear(s_dim, t_dim),
        }
    ).to(device)

    muon_p: list[nn.Parameter] = []
    adam_p: list[nn.Parameter] = []
    for mod in (student.encoder, proj):
        mp_list, ap_list = split_muon_adamw_params(mod)
        muon_p.extend(mp_list)
        adam_p.extend(ap_list)
    n_enc_train = sum(p.numel() for p in student.encoder.parameters() if p.requires_grad)
    assert n_enc_train > 1_000_000 and len(muon_p) >= 16, (
        f"student.encoder must be unfrozen (got {n_enc_train} params, {len(muon_p)} muon)"
    )
    print(
        f"[Tiny-v2 Direct Frozen-DINOv2 Distill] Unfrozen student.encoder={n_enc_train/1e6:.2f}M "
        f"({len(muon_p)} Muon, {len(adam_p)} AdamW tensors), native 128px (16x16=256 patches), "
        f"steps={steps} x B={batch_size} = {steps * batch_size:,} fresh tomo12 frames",
        flush=True,
    )

    opt_muon = Muon(muon_p, lr=6.0e-3, momentum=0.95, weight_decay=1.0e-4)
    opt_adam = torch.optim.AdamW(adam_p, lr=8.0e-4, weight_decay=1.0e-4)
    optimizers = [opt_muon, opt_adam]
    warmup = max(1, int(0.06 * steps))
    schedulers = [
        torch.optim.lr_scheduler.LambdaLR(o, lr_lambda=make_warmup_cosine_lambda(warmup, steps))
        for o in optimizers
    ]
    all_params = muon_p + adam_p
    use_amp_teacher = device.type == "cuda"

    # Fixed validation quartet targets (up to 64 frames across all 4 NDT views)
    val_flat = np.ascontiguousarray(val_quartet_px[: min(16, len(val_quartet_px))]).reshape(
        -1, *val_quartet_px.shape[2:]
    )
    with torch.no_grad():
        vx_raw = norm_u8_chw(val_flat, device)
        vx224 = resize_bchw(vx_raw, 224, mode="bilinear")
        vx128 = resize_bchw(vx_raw, 128, mode="area")
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp_teacher):
            vt_cls, vt_pat = dino_forward_cls_patches(frozen_dino, vx224)
        vt_cls = vt_cls.float()
        vt_pat = vt_pat.float()

    @torch.no_grad()
    def eval_val() -> dict[str, float]:
        student.eval()
        proj.eval()
        s_all = student.encoder(vx128, return_tokens="all", pool=1)
        p_cls = proj["cls"](s_all[:, 0])
        p_pat = proj["pat"](s_all[:, 1:])
        cos_cls = float(F.cosine_similarity(p_cls, vt_cls, dim=-1).mean().item())
        cos_pat = float(F.cosine_similarity(p_pat, vt_pat, dim=-1).mean().item())
        sp = compute_patch_coherence_from_tokens(s_all[:, 1:].float().cpu())
        return {
            "val_cls_cos": round(cos_cls, 4),
            "val_patch_cos": round(cos_pat, 4),
            **sp,
        }

    v0 = eval_val()
    history: list[dict[str, Any]] = [
        {
            "step": 0,
            "fresh_frames": 0,
            "loss": None,
            "cls_loss": None,
            "pat_loss": None,
            **v0,
            "ms_per_step": None,
            "rust_fps": None,
        }
    ]
    print(
        f"[Tiny-v2 st    0/{steps}] init | val_cls_cos={v0['val_cls_cos']:.4f} "
        f"val_pat_cos={v0['val_patch_cos']:.4f} coh={v0['patch_coherence']:+.4f}",
        flush=True,
    )

    t0 = time.perf_counter()
    step_ms: list[float] = []
    r_tot, r_cls, r_pat = [], [], []

    with AsyncTomo12QuartetStream(
        bin_path,
        img_size=224,
        slice_mode="tomo12",
        chunk_episodes=chunk_episodes,
        seed_base=940_000,
    ) as stream:
        for step in range(1, steps + 1):
            student.encoder.train()
            proj.train()
            ts0 = time.perf_counter()
            px_np = stream.next_batch(batch_size)
            x224 = norm_u8_chw(px_np, device)
            x128 = resize_bchw(x224, 128, mode="area")

            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp_teacher):
                t_cls, t_pat = dino_forward_cls_patches(frozen_dino, x224)
            t_cls = t_cls.float()
            t_pat = t_pat.float()

            for o in optimizers:
                o.zero_grad(set_to_none=True)

            # Student runs strictly in fp32 during distillation training
            s_all = student.encoder(x128, return_tokens="all", pool=1)
            p_cls = proj["cls"](s_all[:, 0])
            p_pat = proj["pat"](s_all[:, 1:])

            loss_cls = (1.0 - F.cosine_similarity(p_cls, t_cls, dim=-1)).mean() + 0.5 * F.smooth_l1_loss(
                F.layer_norm(p_cls, (t_dim,)),
                F.layer_norm(t_cls, (t_dim,)),
            )
            loss_pat = (1.0 - F.cosine_similarity(p_pat, t_pat, dim=-1)).mean() + 0.5 * F.smooth_l1_loss(
                F.layer_norm(p_pat, (t_dim,)),
                F.layer_norm(t_pat, (t_dim,)),
            )
            loss = loss_cls + loss_pat

            loss.backward()
            torch.nn.utils.clip_grad_norm_(all_params, 2.0)
            for o, sc in zip(optimizers, schedulers):
                o.step()
                sc.step()

            if device.type == "cuda":
                torch.cuda.synchronize()
            step_ms.append((time.perf_counter() - ts0) * 1000.0)
            r_tot.append(float(loss.detach()))
            r_cls.append(float(loss_cls.detach()))
            r_pat.append(float(loss_pat.detach()))

            if step % eval_every == 0 or step == steps:
                vm = eval_val()
                row = {
                    "step": step,
                    "fresh_frames": step * batch_size,
                    "loss": round(float(np.mean(r_tot)), 4),
                    "cls_loss": round(float(np.mean(r_cls)), 4),
                    "pat_loss": round(float(np.mean(r_pat)), 4),
                    **vm,
                    "ms_per_step": round(float(np.median(step_ms[-eval_every:])), 1),
                    "rust_fps": round(stream.rust_fps, 1),
                }
                history.append(row)
                print(
                    f"[Tiny-v2 st {step:4d}/{steps}] loss={row['loss']:.4f} (cls={row['cls_loss']:.4f} pat={row['pat_loss']:.4f}) | "
                    f"val_cls_cos={row['val_cls_cos']:.4f} val_pat_cos={row['val_patch_cos']:.4f} coh={row['patch_coherence']:+.4f} | "
                    f"{row['ms_per_step']:.1f}ms/st rust={row['rust_fps']:.0f}fps",
                    flush=True,
                )
                r_tot.clear()
                r_cls.clear()
                r_pat.clear()

    student.eval()
    proj.eval()
    return student, proj, history, time.perf_counter() - t0


# ---------------------------------------------------------------------------
# Stage 3: Hybrid 24-Pose Neural->Exact Cascade (88 Real STLs x 24 = 2,112)
# ---------------------------------------------------------------------------


def eval_hybrid_24pose_cascade(
    manifest_24: dict[str, Any],
    states_24: np.ndarray,
    preds_by_model: dict[str, dict[str, np.ndarray]],
    gpu_batch24_ms: dict[str, float],
    n_boot: int = 500,
    seed: int = 2026,
) -> dict[str, Any]:
    """Evaluate 24-Pose Hybrid Neural->Exact Cascade (K=1,2,3) with guaranteed 0% false-pass rate."""
    entries = manifest_24["entries"]
    by_mesh: dict[str, list[dict[str, Any]]] = {}
    for e in entries:
        by_mesh.setdefault(e["filename"], []).append(e)

    mesh_names = sorted(by_mesh.keys())
    n_meshes = len(mesh_names)
    for fn, poses in by_mesh.items():
        if len(poses) != 24 or len({e["orientation"] for e in poses}) != 24:
            raise ValueError(f"Incomplete 24-pose set for {fn}: got {len(poses)}")

    # Exact per-mesh CPU audit times (sum of all 24 poses)
    brute24_mesh_ms = np.array(
        [sum(float(e["audit_ms"]) for e in by_mesh[fn]) for fn in mesh_names], dtype=np.float64
    )
    brute24_median_ms = round(float(np.median(brute24_mesh_ms)), 2)
    brute24_mean_ms = round(float(np.mean(brute24_mesh_ms)), 2)
    single_audit_median_ms = float(manifest_24["audit_mesh_ms_median"])
    single_audit_mean_ms = float(manifest_24["audit_mesh_ms_mean"])

    # Baselines: As-Imported (upright_0), Random, Omniscient 24-Pose Oracle
    upright_idx = [
        int(next((e for e in by_mesh[fn] if e["orientation"] == "upright_0"), by_mesh[fn][0])["index"])
        for fn in mesh_names
    ]
    base_oh = float(np.mean([states_24[i, 8] for i in upright_idx]))

    def summarize_picks(
        idxs: list[int],
        *,
        verified_by_oracle: bool,
        pred_printable_flags: list[bool] | None = None,
        total_ms_per_mesh_mean: float = 0.0,
        total_ms_per_mesh_median: float = 0.0,
    ) -> dict[str, Any]:
        pass_arr = np.array([1.0 if states_24[i, 1] > 0.5 else 0.0 for i in idxs], dtype=np.float64)
        oh_arr = np.array([float(states_24[i, 8]) for i in idxs], dtype=np.float64)
        bed_arr = np.array([float(states_24[i, 10]) for i in idxs], dtype=np.float64)
        pass_rate = 100.0 * float(pass_arr.mean())
        mean_oh = float(oh_arr.mean())
        oh_red = 100.0 * (base_oh - mean_oh) / max(base_oh, 1e-6)
        if verified_by_oracle:
            false_pass_pct = 0.0
        elif pred_printable_flags is not None:
            # Fraction of all meshes where unverified model predicted printable (>=0.5) on a failing pose
            fp = sum(1 for flag, ok in zip(pred_printable_flags, pass_arr) if flag and ok < 0.5)
            false_pass_pct = round(100.0 * fp / max(n_meshes, 1), 2)
        else:
            false_pass_pct = None
        return {
            "pass_rate_pct": round(pass_rate, 2),
            "n_pass": int(pass_arr.sum()),
            "n_meshes": n_meshes,
            "mean_overhang_mm2": round(mean_oh, 2),
            "overhang_reduction_pct": round(oh_red, 2),
            "mean_bed_contact_mm2": round(float(bed_arr.mean()), 2),
            "false_pass_rate_pct": false_pass_pct,
            "ms_per_mesh_mean": round(total_ms_per_mesh_mean, 2),
            "ms_per_mesh_median": round(total_ms_per_mesh_median, 2),
            "speedup_vs_24x_cpu_mean": round(brute24_mean_ms / max(total_ms_per_mesh_mean, 1e-4), 2)
            if total_ms_per_mesh_mean > 0
            else None,
            "speedup_vs_24x_cpu_median": round(brute24_median_ms / max(total_ms_per_mesh_median, 1e-4), 2)
            if total_ms_per_mesh_median > 0
            else None,
            "_pass_arr": pass_arr,
            "_oh_arr": oh_arr,
        }

    upright_s = summarize_picks(upright_idx, verified_by_oracle=False)

    # Analytical random baseline across 24 poses
    rand_pass_arr = np.array(
        [np.mean([1.0 if states_24[int(e["index"]), 1] > 0.5 else 0.0 for e in by_mesh[fn]]) for fn in mesh_names],
        dtype=np.float64,
    )
    rand_oh_arr = np.array(
        [np.mean([float(states_24[int(e["index"]), 8]) for e in by_mesh[fn]]) for fn in mesh_names],
        dtype=np.float64,
    )
    rand_s = {
        "pass_rate_pct": round(100.0 * float(rand_pass_arr.mean()), 2),
        "n_pass": round(float(rand_pass_arr.sum()), 1),
        "n_meshes": n_meshes,
        "mean_overhang_mm2": round(float(rand_oh_arr.mean()), 2),
        "overhang_reduction_pct": round(100.0 * (base_oh - float(rand_oh_arr.mean())) / max(base_oh, 1e-6), 2),
        "mean_bed_contact_mm2": round(
            float(np.mean([np.mean([float(states_24[int(e["index"]), 10]) for e in by_mesh[fn]]) for fn in mesh_names])),
            2,
        ),
        "false_pass_rate_pct": None,
        "ms_per_mesh_mean": 0.0,
        "ms_per_mesh_median": 0.0,
        "speedup_vs_24x_cpu_mean": None,
        "speedup_vs_24x_cpu_median": None,
    }

    oracle_idx = [
        int(
            max(
                by_mesh[fn],
                key=lambda e: (1.0 if states_24[int(e["index"]), 1] > 0.5 else 0.0, -float(states_24[int(e["index"]), 8])),
            )["index"]
        )
        for fn in mesh_names
    ]
    oracle_s = summarize_picks(
        oracle_idx,
        verified_by_oracle=True,
        total_ms_per_mesh_mean=brute24_mean_ms,
        total_ms_per_mesh_median=brute24_median_ms,
    )
    oracle_pass = max(oracle_s["pass_rate_pct"], 1e-6)
    oracle_s["oracle_capture_pct"] = 100.0

    models_out: dict[str, Any] = {}
    rng = np.random.default_rng(seed)
    boot_draws = [rng.integers(n_meshes, size=n_meshes) for _ in range(n_boot)]

    def boot_ci_pass_and_oh(pass_arr: np.ndarray, oh_arr: np.ndarray, up_oh_arr: np.ndarray) -> dict[str, list[float]]:
        bp = np.array([100.0 * pass_arr[d].mean() for d in boot_draws])
        bo = np.array([100.0 * (up_oh_arr[d].mean() - oh_arr[d].mean()) / max(up_oh_arr[d].mean(), 1e-6) for d in boot_draws])
        return {
            "pass_rate_pct_ci95": [round(float(np.percentile(bp, 2.5)), 2), round(float(np.percentile(bp, 97.5)), 2)],
            "overhang_reduction_pct_ci95": [round(float(np.percentile(bo, 2.5)), 2), round(float(np.percentile(bo, 97.5)), 2)],
        }

    up_oh_arr = upright_s["_oh_arr"]

    for mkey, p_dict in preds_by_model.items():
        p_pr = p_dict["printable"]
        p_oh = p_dict["overhangs"]
        scores = p_pr + 0.35 * (1.0 - p_oh)
        gpu_ms = float(gpu_batch24_ms.get(mkey, 0.0))

        # Pure Visual Top-1 (0 exact audits)
        vis1_idx = []
        vis1_pred_pass = []
        ranked_by_mesh: dict[str, list[dict[str, Any]]] = {}
        for fn in mesh_names:
            ranked = sorted(by_mesh[fn], key=lambda e: float(scores[int(e["index"])]), reverse=True)
            ranked_by_mesh[fn] = ranked
            top1 = ranked[0]
            vis1_idx.append(int(top1["index"]))
            vis1_pred_pass.append(bool(p_pr[int(top1["index"])] >= 0.5))

        vis1_s = summarize_picks(
            vis1_idx,
            verified_by_oracle=False,
            pred_printable_flags=vis1_pred_pass,
            total_ms_per_mesh_mean=gpu_ms,
            total_ms_per_mesh_median=gpu_ms,
        )
        vis1_s["oracle_capture_pct"] = round(100.0 * vis1_s["pass_rate_pct"] / oracle_pass, 1)
        vis1_s.update(boot_ci_pass_and_oh(vis1_s["_pass_arr"], vis1_s["_oh_arr"], up_oh_arr))
        del vis1_s["_pass_arr"], vis1_s["_oh_arr"]

        cascades: dict[str, Any] = {"pure_visual_top1": vis1_s}
        for k in (1, 2, 3):
            k_idx = []
            k_audit_ms_list = []
            for fn in mesh_names:
                topk = ranked_by_mesh[fn][:k]
                k_audit_ms_list.append(sum(float(e["audit_ms"]) for e in topk))
                best_e = max(
                    topk,
                    key=lambda e: (
                        1.0 if states_24[int(e["index"]), 1] > 0.5 else 0.0,
                        -float(states_24[int(e["index"]), 8]),
                    ),
                )
                k_idx.append(int(best_e["index"]))
            mean_total = gpu_ms + float(np.mean(k_audit_ms_list))
            med_total = gpu_ms + float(np.median(k_audit_ms_list))
            ks = summarize_picks(
                k_idx,
                verified_by_oracle=True,
                total_ms_per_mesh_mean=mean_total,
                total_ms_per_mesh_median=med_total,
            )
            ks["oracle_capture_pct"] = round(100.0 * ks["pass_rate_pct"] / oracle_pass, 1)
            ks["gpu_24pose_ms"] = round(gpu_ms, 2)
            ks["k_exact_audits"] = k
            ks.update(boot_ci_pass_and_oh(ks["_pass_arr"], ks["_oh_arr"], up_oh_arr))
            del ks["_pass_arr"], ks["_oh_arr"]
            cascades[f"hybrid_top{k}"] = ks

        models_out[mkey] = cascades

    upright_s["oracle_capture_pct"] = round(100.0 * upright_s["pass_rate_pct"] / oracle_pass, 1)
    upright_s.update(boot_ci_pass_and_oh(upright_s["_pass_arr"], upright_s["_oh_arr"], up_oh_arr))
    del upright_s["_pass_arr"], upright_s["_oh_arr"]
    rand_s["oracle_capture_pct"] = round(100.0 * rand_s["pass_rate_pct"] / oracle_pass, 1)
    oracle_s.update(boot_ci_pass_and_oh(oracle_s["_pass_arr"], oracle_s["_oh_arr"], up_oh_arr))
    del oracle_s["_pass_arr"], oracle_s["_oh_arr"]

    return {
        "n_meshes": n_meshes,
        "n_poses_per_mesh": 24,
        "total_configs": len(entries),
        "single_audit_ms_median": round(single_audit_median_ms, 2),
        "single_audit_ms_mean": round(single_audit_mean_ms, 2),
        "brute24_cpu_ms_median": brute24_median_ms,
        "brute24_cpu_ms_mean": brute24_mean_ms,
        "baselines": {
            "as_imported_upright": upright_s,
            "random_24pose": rand_s,
            "omniscient_24pose_oracle": oracle_s,
        },
        "models": models_out,
    }


# ---------------------------------------------------------------------------
# Stage 4: Track 3 Cross-Domain dock3d Robotics/BVH Validation
# ---------------------------------------------------------------------------


@torch.no_grad()
def extract_single_view_features(
    model_kind: str,
    model: nn.Module,
    pixels_u8: np.ndarray,
    device: torch.device,
    batch_size: int = 64,
    use_fp16: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Return BOTH (pmm=[CLS, mean(patches), max(patches)], cls_only) for fair single-view eval."""
    N, H, W, C = pixels_u8.shape
    pmm_list, cls_list = [], []
    use_amp = use_fp16 and device.type == "cuda"
    model.eval()
    target_sz = int(model.encoder.img_size) if model_kind == "vit" else 224  # type: ignore[attr-defined]
    for i in range(0, N, batch_size):
        x = norm_u8_chw(np.ascontiguousarray(pixels_u8[i : i + batch_size]), device)
        x = resize_bchw(x, target_sz, mode="bilinear")
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            if model_kind == "vit":
                all_tok = model.encoder(x, return_tokens="all", pool=1)  # type: ignore[attr-defined]
                cls_tok, patches = all_tok[:, 0], all_tok[:, 1:]
            else:
                cls_tok, patches = dino_forward_cls_patches(model, x)
            pmm = torch.cat([cls_tok, patches.mean(dim=1), patches.max(dim=1).values], dim=-1)
        pmm_list.append(pmm.float().cpu().numpy())
        cls_list.append(cls_tok.float().cpu().numpy())
    return np.concatenate(pmm_list, axis=0), np.concatenate(cls_list, axis=0)


@torch.no_grad()
def benchmark_single_view_ms(
    model_kind: str,
    model: nn.Module,
    sample_px: np.ndarray,
    device: torch.device,
    use_fp16: bool = True,
) -> dict[str, float]:
    """Measure exact single-frame (B=1) and batched (B=32) fp16 ms/frame on GPU/CPU."""
    is_cpu = device.type != "cuda"
    use_amp = use_fp16 and device.type == "cuda"
    target_sz = int(model.encoder.img_size) if model_kind == "vit" else 224  # type: ignore[attr-defined]
    mod_run = (
        (copy.deepcopy(model.encoder).half() if use_amp else model.encoder)  # type: ignore[attr-defined]
        if model_kind == "vit"
        else (copy.deepcopy(model).half() if use_amp else model)
    )
    mod_run.eval()

    out = {}
    for b_label, bs in [("single_frame_ms", 1), ("batched32_ms_per_frame", 32)]:
        n = min(bs, len(sample_px))
        if is_cpu:
            n = min(n, 4)
        x = norm_u8_chw(np.ascontiguousarray(sample_px[:n]), device)
        x = resize_bchw(x, target_sz, mode="bilinear")
        if use_amp:
            x = x.half()
        n_warm = 1 if is_cpu else 10
        n_rep = 2 if is_cpu else 40
        for _ in range(n_warm):
            if model_kind == "vit":
                _ = mod_run(x, return_tokens="all", pool=1)
            else:
                _ = dino_forward_cls_patches(mod_run, x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times = []
        for _ in range(n_rep):
            t0 = time.perf_counter()
            if model_kind == "vit":
                all_tok = mod_run(x, return_tokens="all", pool=1)
                _ = torch.cat([all_tok[:, 0], all_tok[:, 1:].mean(1), all_tok[:, 1:].max(1).values], dim=-1)
            else:
                c, p = dino_forward_cls_patches(mod_run, x)
                _ = torch.cat([c, p.mean(1), p.max(1).values], dim=-1)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0 / n)
        out[b_label] = round(float(np.median(times)), 3)

    if use_amp:
        del mod_run
    return out


def cv_ridge_predict(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    ep_tr: np.ndarray,
    X_te: np.ndarray,
    alphas: tuple[float, ...] = (1e-1, 1.0, 10.0, 100.0, 1000.0, 1e4),
    n_folds: int = 5,
    seed: int = 42,
) -> tuple[np.ndarray, float]:
    """Episode-grouped K-fold CV Ridge regression (ZERO test leakage; handles 1D or multi-output Y)."""
    y_1d = Y_tr.ndim == 1
    Yt = Y_tr[:, None].astype(np.float64) if y_1d else Y_tr.astype(np.float64)
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True) + 1e-6
    Xt = ((X_tr - mu) / sd).astype(np.float64)
    Xe = ((X_te - mu) / sd).astype(np.float64)

    eps = np.unique(ep_tr)
    perm_eps = np.random.default_rng(seed).permutation(eps)
    ep_folds = np.array_split(perm_eps, n_folds)

    def _fit_pred(X_a: np.ndarray, Y_a: np.ndarray, X_b: np.ndarray, alpha: float) -> np.ndarray:
        ymu = Y_a.mean(axis=0, keepdims=True)
        Yc = Y_a - ymu
        N, D = X_a.shape
        if D > N:
            K = X_a @ X_a.T
            dual = np.linalg.solve(K + alpha * np.eye(N, dtype=np.float64), Yc)
            return (X_b @ X_a.T) @ dual + ymu
        w = np.linalg.solve(X_a.T @ X_a + alpha * np.eye(D, dtype=np.float64), X_a.T @ Yc)
        return X_b @ w + ymu

    best_alpha = alphas[0]
    best_mse = float("inf")
    for alpha in alphas:
        oof = np.zeros_like(Yt)
        for fi in range(n_folds):
            va_m = np.isin(ep_tr, ep_folds[fi])
            oof[va_m] = _fit_pred(Xt[~va_m], Yt[~va_m], Xt[va_m], alpha)
        mse = float(np.mean((Yt - oof) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_alpha = alpha

    pred = _fit_pred(Xt, Yt, Xe, best_alpha)
    return (pred[:, 0] if y_1d else pred), float(best_alpha)


def cv_multiclass_logistic_predict(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    ep_tr: np.ndarray,
    X_te: np.ndarray,
    num_classes: int,
    device: torch.device,
    c_grid: tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0, 10.0),
    n_folds: int = 5,
    seed: int = 42,
) -> tuple[np.ndarray, float]:
    """Episode-grouped K-fold CV L2-regularized multinomial logistic probe solved with L-BFGS."""
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True) + 1e-6
    Xt_t = torch.from_numpy(((X_tr - mu) / sd).astype(np.float32)).to(device)
    Xe_t = torch.from_numpy(((X_te - mu) / sd).astype(np.float32)).to(device)
    yt_np = y_tr.astype(np.int64)
    yt_t = torch.from_numpy(yt_np).to(device)

    eps = np.unique(ep_tr)
    perm_eps = np.random.default_rng(seed).permutation(eps)
    ep_folds = np.array_split(perm_eps, n_folds)

    def _fit_mc(Xn: torch.Tensor, y: torch.Tensor, c_val: float) -> tuple[torch.Tensor, torch.Tensor]:
        N, D = Xn.shape
        W = nn.Parameter(torch.zeros(D, num_classes, device=Xn.device, dtype=torch.float32))
        b = nn.Parameter(torch.zeros(num_classes, device=Xn.device, dtype=torch.float32))
        l2 = 1.0 / (2.0 * max(c_val, 1e-8) * max(N, 1))
        opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=60, tolerance_grad=1e-5, line_search_fn="strong_wolfe")

        def closure() -> torch.Tensor:
            opt.zero_grad()
            loss = F.cross_entropy(Xn @ W + b, y) + l2 * (W * W).sum()
            loss.backward()
            return loss

        opt.step(closure)
        return W.detach(), b.detach()

    best_c = c_grid[0]
    best_f1 = -1.0
    for c_val in c_grid:
        oof_pred = np.zeros(len(yt_np), dtype=np.int64)
        for fi in range(n_folds):
            va_m = np.isin(ep_tr, ep_folds[fi])
            tr_idx = torch.from_numpy(np.where(~va_m)[0]).to(device)
            va_idx = torch.from_numpy(np.where(va_m)[0]).to(device)
            W, b = _fit_mc(Xt_t[tr_idx], yt_t[tr_idx], c_val)
            with torch.no_grad():
                oof_pred[va_m] = (Xt_t[va_idx] @ W + b).argmax(dim=-1).cpu().numpy()
        f1 = compute_macro_f1(yt_np, oof_pred, num_classes)
        if f1 > best_f1 + 5e-4:
            best_f1 = f1
            best_c = c_val

    W_full, b_full = _fit_mc(Xt_t, yt_t, best_c)
    with torch.no_grad():
        preds = (Xe_t @ W_full + b_full).argmax(dim=-1).cpu().numpy()
    return preds.astype(np.int64), float(best_c)


def compute_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if y_true.ndim == 2:
        return float(np.mean([compute_r2(y_true[:, j], y_pred[:, j]) for j in range(y_true.shape[1])]))
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2)) + 1e-12
    return float(1.0 - ss_res / ss_tot)


def compute_macro_f1(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> float:
    f1s = []
    for c in range(num_classes):
        tp = float(((y_pred == c) & (y_true == c)).sum())
        fp = float(((y_pred == c) & (y_true != c)).sum())
        fn = float(((y_pred != c) & (y_true == c)).sum())
        if tp + fn == 0 and tp + fp == 0:
            continue
        f1s.append(2.0 * tp / max(2.0 * tp + fp + fn, 1e-9))
    return float(np.mean(f1s)) if f1s else 0.0


def run_stage4_dock3d_cross_domain(
    bin_path: str | Path,
    dock3d_ckpt: Path,
    frozen_dino: nn.Module,
    device: torch.device,
    out_dir: Path,
    train_eps: int = 120,
    test_eps: int = 60,
    steps: int = 20,
    n_boot: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Track 3 Cross-Domain Validation: 1.024M dock3d_levjepa16.pt vs Frozen DINOv2-S vs Untrained ViT."""
    print(f"\n=== Stage 4 (Track 3): dock3d Cross-Domain Validation ({train_eps} tr + {test_eps} te eps x {steps} steps) ===", flush=True)
    d_dir = out_dir / "dock3d_eval_data"
    tr = generate_dock3d_split(bin_path, train_eps, steps, 128, seed=9101, out_dir=d_dir / "train")
    te = generate_dock3d_split(bin_path, test_eps, steps, 128, seed=9201, out_dir=d_dir / "test")

    # Load 1.024M dock3d_levjepa16.pt + matching Untrained 12L ViT-Tiny
    dock_jepa, ckpt_meta = load_checkpoint(dock3d_ckpt, device=device)
    mp_vit_tiny = MODEL_PRESETS["vit-tiny"]
    untrained_vit = build_scaled_world_model(action_dim=3, mp=mp_vit_tiny, history_size=3, seed=seed).to(device)
    untrained_vit.eval()

    model_specs: list[tuple[str, str, nn.Module, float]] = [
        ("untrained_vit_tiny", "vit", untrained_vit, sum(p.numel() for p in untrained_vit.encoder.parameters()) / 1e6),
        ("frozen_dinov2_small", "dino", frozen_dino, sum(p.numel() for p in frozen_dino.parameters()) / 1e6),
        ("forma_jepa_dock3d_1m", "vit", dock_jepa, sum(p.numel() for p in dock_jepa.encoder.parameters()) / 1e6),
    ]

    # Ground-truth targets
    y_tr_pose = tr["states"][:, 0:3]
    y_te_pose = te["states"][:, 0:3]
    y_tr_sock = tr["states"][:, 4]
    y_te_sock = te["states"][:, 4]
    y_tr_obs = tr["states"][:, 6]
    y_te_obs = te["states"][:, 6]
    y_tr_cnt = np.rint(tr["states"][:, 5]).astype(np.int64)
    y_te_cnt = np.rint(te["states"][:, 5]).astype(np.int64)

    class_counts_te = {int(c): int((y_te_cnt == c).sum()) for c in range(4)}
    print(f"[dock3d] Test 4-way contact class counts: {class_counts_te}", flush=True)

    results_models: dict[str, Any] = {}
    preds_pmm: dict[str, dict[str, np.ndarray]] = {}

    for mname, mkind, mod, params_m in model_specs:
        Z_tr_pmm, Z_tr_cls = extract_single_view_features(mkind, mod, tr["pixels"], device=device, use_fp16=True)
        Z_te_pmm, Z_te_cls = extract_single_view_features(mkind, mod, te["pixels"], device=device, use_fp16=True)
        lat = benchmark_single_view_ms(mkind, mod, te["pixels"], device=device, use_fp16=True)

        # Primary (fair PMM pooling for ALL 3 models)
        pr_pose, a_pose = cv_ridge_predict(Z_tr_pmm, y_tr_pose, tr["episode_idx"], Z_te_pmm, seed=seed)
        pr_sock, a_sock = cv_ridge_predict(Z_tr_pmm, y_tr_sock, tr["episode_idx"], Z_te_pmm, seed=seed)
        pr_obs, a_obs = cv_ridge_predict(Z_tr_pmm, y_tr_obs, tr["episode_idx"], Z_te_pmm, seed=seed)
        pr_cnt, c_cnt = cv_multiclass_logistic_predict(Z_tr_pmm, y_tr_cnt, tr["episode_idx"], Z_te_pmm, 4, device, seed=seed)

        preds_pmm[mname] = {"pose": pr_pose, "sock": pr_sock, "obs": pr_obs, "cnt": pr_cnt}

        # Sensitivity check: CLS-only pooling
        pr_pose_c, _ = cv_ridge_predict(Z_tr_cls, y_tr_pose, tr["episode_idx"], Z_te_cls, seed=seed)
        pr_sock_c, _ = cv_ridge_predict(Z_tr_cls, y_tr_sock, tr["episode_idx"], Z_te_cls, seed=seed)
        pr_obs_c, _ = cv_ridge_predict(Z_tr_cls, y_tr_obs, tr["episode_idx"], Z_te_cls, seed=seed)
        pr_cnt_c, _ = cv_multiclass_logistic_predict(Z_tr_cls, y_tr_cnt, tr["episode_idx"], Z_te_cls, 4, device, seed=seed)

        m_row = {
            "params_m": round(params_m, 2),
            "img_size": 128 if mkind == "vit" else 224,
            "feat_dim_pmm": int(Z_tr_pmm.shape[1]),
            "pose_xyz_r2": round(compute_r2(y_te_pose, pr_pose), 4),
            "pose_per_axis_r2": {
                ax: round(compute_r2(y_te_pose[:, j], pr_pose[:, j]), 4)
                for j, ax in enumerate(("x", "y", "z"))
            },
            "pose_xyz_mae": round(float(np.mean(np.abs(y_te_pose - pr_pose))), 4),
            "clr_socket_r2": round(compute_r2(y_te_sock, pr_sock), 4),
            "clr_socket_mae": round(float(np.mean(np.abs(y_te_sock - pr_sock))), 4),
            "clr_obstacle_r2": round(compute_r2(y_te_obs, pr_obs), 4),
            "clr_obstacle_mae": round(float(np.mean(np.abs(y_te_obs - pr_obs))), 4),
            "contact_4way_acc": round(float((pr_cnt == y_te_cnt).mean()), 4),
            "contact_4way_macro_f1": round(compute_macro_f1(y_te_cnt, pr_cnt, 4), 4),
            "cls_only_sensitivity": {
                "pose_xyz_r2": round(compute_r2(y_te_pose, pr_pose_c), 4),
                "clr_socket_r2": round(compute_r2(y_te_sock, pr_sock_c), 4),
                "clr_obstacle_r2": round(compute_r2(y_te_obs, pr_obs_c), 4),
                "contact_4way_acc": round(float((pr_cnt_c == y_te_cnt).mean()), 4),
                "contact_4way_macro_f1": round(compute_macro_f1(y_te_cnt, pr_cnt_c, 4), 4),
            },
            "cv_reg": {"pose_alpha": a_pose, "sock_alpha": a_sock, "obs_alpha": a_obs, "contact_c": c_cnt},
            "latency_fp16": lat,
        }
        results_models[mname] = m_row
        print(
            f"[dock3d] {mname:22s} | Pose R2={m_row['pose_xyz_r2']:.4f} | SockClr R2={m_row['clr_socket_r2']:.4f} | "
            f"ObsClr R2={m_row['clr_obstacle_r2']:.4f} | 4Way Acc={m_row['contact_4way_acc']:.4f} F1={m_row['contact_4way_macro_f1']:.4f} | "
            f"1-fr={lat['single_frame_ms']:.2f}ms (B32={lat['batched32_ms_per_frame']:.3f}ms)",
            flush=True,
        )

    # 500-resample episode-clustered paired bootstrap on the 60 test episodes
    rng = np.random.default_rng(seed + 77)
    te_eps = np.unique(te["episode_idx"])
    ep_rows = [np.where(te["episode_idx"] == ep)[0] for ep in te_eps]
    n_te_eps = len(te_eps)
    metric_keys = ("pose_xyz_r2", "clr_socket_r2", "clr_obstacle_r2", "contact_4way_acc", "contact_4way_macro_f1")
    boot = {m: {k: np.zeros(n_boot, dtype=np.float64) for k in metric_keys} for m in preds_pmm}

    for b in range(n_boot):
        draw = rng.integers(n_te_eps, size=n_te_eps)
        idx = np.concatenate([ep_rows[d] for d in draw])
        for m, pm in preds_pmm.items():
            boot[m]["pose_xyz_r2"][b] = compute_r2(y_te_pose[idx], pm["pose"][idx])
            boot[m]["clr_socket_r2"][b] = compute_r2(y_te_sock[idx], pm["sock"][idx])
            boot[m]["clr_obstacle_r2"][b] = compute_r2(y_te_obs[idx], pm["obs"][idx])
            boot[m]["contact_4way_acc"][b] = float((pm["cnt"][idx] == y_te_cnt[idx]).mean())
            boot[m]["contact_4way_macro_f1"][b] = compute_macro_f1(y_te_cnt[idx], pm["cnt"][idx], 4)

    boot_summary = {
        "n_boot": n_boot,
        "n_test_episodes": n_te_eps,
        "ci95": {m: {k: ci95_pair(boot[m][k]) for k in metric_keys} for m in preds_pmm},
        "paired_jepa_vs_dinov2": {
            k: paired_test_stats(boot["forma_jepa_dock3d_1m"][k], boot["frozen_dinov2_small"][k])
            for k in metric_keys
        },
        "paired_jepa_vs_untrained": {
            k: paired_test_stats(boot["forma_jepa_dock3d_1m"][k], boot["untrained_vit_tiny"][k])
            for k in metric_keys
        },
    }

    shutil.rmtree(d_dir, ignore_errors=True)
    del dock_jepa, untrained_vit
    return {
        "train_episodes": train_eps,
        "test_episodes": test_eps,
        "steps_per_episode": steps,
        "test_contact_class_counts": class_counts_te,
        "ckpt_meta": ckpt_meta.get("meta", {}),
        "models": results_models,
        "bootstrap": boot_summary,
    }


# ---------------------------------------------------------------------------
# Publication-Quality Figures (3 Crisp Figures, Zero Overlap)
# ---------------------------------------------------------------------------


def make_tomo12_preview_figure(
    real_3h: dict[str, Any],
    real_t12: dict[str, Any],
    out_png: Path,
) -> None:
    """Figure 1: 3-Height Slice vs. 12-Height Tomographic Z-Sweep (tomo12) on 6 diverse real STLs."""
    entries = real_t12["manifest"]["entries"]
    px3 = real_3h["pixels"]
    px12 = real_t12["pixels"]

    thin = [e for e in entries if e["orientation"] == "upright_0" and e["thin_wall_flag"]]
    thick = [e for e in entries if e["orientation"] == "upright_0" and not e["thin_wall_flag"] and "cube" not in e["filename"].lower()]
    if len(thick) < 3:
        thick = [e for e in entries if e["orientation"] == "upright_0" and not e["thin_wall_flag"]]

    seen: set[str] = set()
    picks: list[dict[str, Any]] = []
    # Pick 3 thin-walled (varied scales/shapes) + 3 thick-walled (varied shapes with overhangs/holes)
    for lst, want, is_thin in [(thin, 3, True), (thick, 3, False)]:
        if is_thin:
            lst_s = sorted(lst, key=lambda x: (x["min_wall_mm"], -x["scale_mm"]))
        else:
            lst_s = sorted(lst, key=lambda x: (-x["scale_mm"], -x["overhang_area_mm2"], -x["min_wall_mm"]))
        c = 0
        for e in lst_s:
            if e["filename"] in seen:
                continue
            seen.add(e["filename"])
            picks.append(e)
            c += 1
            if c >= want:
                break

    if not picks:
        return
    n_cols = len(picks)
    fig, axes = plt.subplots(3, n_cols, figsize=(2.6 * n_cols, 8.2), dpi=160)
    if n_cols == 1:
        axes = axes[:, None]

    row_titles = [
        "View 0: Iso 3D\n(10 mm Metric Plate)",
        "View 3 (Old): 3-Height\nSlice (3%, 25%, 65% H)",
        "View 3 (New): tomo12\n12-Height Z-Sweep",
    ]
    for col_i, e in enumerate(picks):
        idx = int(e["index"])
        tag = "THIN WALL" if e["thin_wall_flag"] else "THICK SOLID"
        tcol = "#c62828" if e["thin_wall_flag"] else "#1565c0"
        short = e["filename"].rsplit(".", 1)[0]
        if len(short) > 18:
            short = short[:17] + "…"
        axes[0, col_i].imshow(px12[idx, 0])
        axes[0, col_i].set_title(
            f"{short}\n{tag} ({e['min_wall_mm']:.2f} mm, {int(e['scale_mm'])}mm)",
            fontsize=8.5,
            fontweight="bold",
            color=tcol,
            pad=6,
        )
        axes[1, col_i].imshow(px3[idx, 3])
        axes[2, col_i].imshow(px12[idx, 3])
        for r in range(3):
            axes[r, col_i].set_xticks([])
            axes[r, col_i].set_yticks([])
            for sp in axes[r, col_i].spines.values():
                sp.set_edgecolor(tcol if r == 2 else "#555555")
                sp.set_linewidth(1.8 if r == 2 else 0.8)

    for r, rt in enumerate(row_titles):
        axes[r, 0].set_ylabel(rt, fontsize=9.5, fontweight="bold", labelpad=8)

    fig.suptitle(
        "Pure-Geometry 12-Height Tomographic Z-Sweep (tomo12) vs. 3-Height Slice on Real Unseen STLs\n"
        "R = Min Local 2D Thickness (Red-Orange < 1 mm)  |  G = 12-Height Z-Density  |  B = Bed vs. Overhang Shadow",
        fontsize=10.5,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def make_track1_main_figure(results: dict[str, Any], out_png: Path) -> None:
    """Figure 2 (4-panel): (a) 3height vs tomo12 per-defect AUROC, (b) Direct Distillation vs DINOv2-S
    & Exp7b Model B with 95% CIs & latency, (c) Hybrid 24-Pose Cascade Pass Rate & Oracle Capture vs Speedup,
    (d) Overhang Reduction across 88 unseen real STLs.
    """
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.2), dpi=160)
    plt.rcParams.update({"font.size": 9.5})

    # --- Panel (a): Stage 1 A/B 3height vs tomo12 per-defect Real-STL AUROC ---
    ax = axes[0, 0]
    s1 = results["stage1_ab_tomo12"]
    s1_boot = s1["bootstrap"]
    chk_order = ["thin_wall", "printable", "overhangs", "bridges", "bed_adhesion", "floating_islands"]
    chk_labels = ["Thin Wall\n(Target!)", "Printable", "Overhangs", "Bridges", "Bed\nAdhesion", "Floating\nIslands"]
    v3 = [s1["models"]["dinov2_3height"]["per_check"][k]["ood_auroc"] for k in chk_order]
    v12 = [s1["models"]["dinov2_tomo12"]["per_check"][k]["ood_auroc"] for k in chk_order]
    e3_lo = [v3[i] - s1_boot["per_check_ci95"]["dinov2_3height"][k][0] for i, k in enumerate(chk_order)]
    e3_hi = [s1_boot["per_check_ci95"]["dinov2_3height"][k][1] - v3[i] for i, k in enumerate(chk_order)]
    e12_lo = [v12[i] - s1_boot["per_check_ci95"]["dinov2_tomo12"][k][0] for i, k in enumerate(chk_order)]
    e12_hi = [s1_boot["per_check_ci95"]["dinov2_tomo12"][k][1] - v12[i] for i, k in enumerate(chk_order)]

    x = np.arange(len(chk_order))
    w = 0.36
    b1 = ax.bar(x - w / 2, v3, w, label=f"3-Height Slice (Mean={s1['models']['dinov2_3height']['mean_ood_auroc']:.3f})",
                color="#90a4ae", edgecolor="#37474f", linewidth=0.8)
    b2 = ax.bar(x + w / 2, v12, w, label=f"tomo12 Z-Sweep (Mean={s1['models']['dinov2_tomo12']['mean_ood_auroc']:.3f})",
                color="#e53935", edgecolor="#8e0000", linewidth=0.8)
    ax.errorbar(x - w / 2, v3, yerr=[np.maximum(e3_lo, 0), np.maximum(e3_hi, 0)], fmt="none", ecolor="#263238", capsize=3, lw=1.0)
    ax.errorbar(x + w / 2, v12, yerr=[np.maximum(e12_lo, 0), np.maximum(e12_hi, 0)], fmt="none", ecolor="#263238", capsize=3, lw=1.0)

    tw_delta = s1_boot["paired_per_check_auroc"]["thin_wall"]["dinov2_tomo12_vs_dinov2_3height"]
    for i in range(len(chk_order)):
        ax.text(x[i] - w / 2, v3[i] + max(e3_hi[i], 0) + 0.015, f"{v3[i]:.2f}", ha="center", va="bottom", fontsize=7.5, color="#455a64")
        ax.text(x[i] + w / 2, v12[i] + max(e12_hi[i], 0) + 0.015, f"{v12[i]:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#b71c1c")

    ax.axhline(0.5, color="#9e9e9e", ls="--", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(chk_labels, fontsize=8.5)
    ax.set_ylim(0.42, 1.09)
    ax.set_ylabel("Real-STL Zero-Shot AUROC (88 STLs / 704 Configs)", fontsize=9)
    ax.set_title(
        f"(a) Stage 1 A/B: 3-Height vs. tomo12 (Frozen DINOv2-S)\n"
        f"Thin-Wall Δ={tw_delta['delta_mean']:+.3f} (p={tw_delta['p_two_sided']:.4g})",
        fontsize=10,
        fontweight="bold",
        pad=8,
    )
    ax.legend(loc="lower right", fontsize=8.2, framealpha=0.92)
    ax.grid(axis="y", alpha=0.25)

    # --- Panel (b): Stage 2 Direct Frozen-DINOv2 Distillation Showdown + Latency ---
    ax = axes[0, 1]
    s2 = results["stage2_direct_distill"]
    s2_boot = s2["bootstrap"]
    m_order = ["exp7b_model_b", "forma_dfm_tiny_v2", "dinov2_small"]
    m_labels = [
        f"Exp 7b Model B\n(3.65M, 128px)\n{s2['latency']['exp7b_model_b']['batched16_fp16_ms']:.2f} ms",
        f"Forma-DFM-Tiny-v2\n(3.65M, 128px, Direct)\n{s2['latency']['forma_dfm_tiny_v2']['batched16_fp16_ms']:.2f} ms (1-part CG: {s2['latency']['forma_dfm_tiny_v2'].get('single_cuda_graph_ms') or s2['latency']['forma_dfm_tiny_v2']['batched16_fp16_ms']:.2f} ms)",
        f"Frozen DINOv2-S\n(22M, 224px Teacher)\n{s2['latency']['dinov2_small']['batched16_fp16_ms']:.2f} ms",
    ]
    m_colors = ["#78909c", "#1e88e5", "#43a047"]
    xm = np.arange(len(m_order))
    mean_vals = [s2["models"][m]["mean_ood_auroc"] for m in m_order]
    tw_vals = [s2["models"][m]["per_check"]["thin_wall"]["ood_auroc"] for m in m_order]
    m_lo = [mean_vals[i] - s2_boot["mean_auroc_ci95"][m][0] for i, m in enumerate(m_order)]
    m_hi = [s2_boot["mean_auroc_ci95"][m][1] - mean_vals[i] for i, m in enumerate(m_order)]
    t_lo = [tw_vals[i] - s2_boot["per_check_ci95"][m]["thin_wall"][0] for i, m in enumerate(m_order)]
    t_hi = [s2_boot["per_check_ci95"][m]["thin_wall"][1] - tw_vals[i] for i, m in enumerate(m_order)]

    w2 = 0.34
    ax.bar(xm - w2 / 2, mean_vals, w2, color=m_colors, edgecolor="#1b1b1b", linewidth=0.9, label="Mean 6-Check Real-STL AUROC")
    ax.bar(xm + w2 / 2, tw_vals, w2, color=m_colors, alpha=0.55, hatch="//", edgecolor="#1b1b1b", linewidth=0.9, label="Thin-Wall Real-STL AUROC")
    ax.errorbar(xm - w2 / 2, mean_vals, yerr=[np.maximum(m_lo, 0), np.maximum(m_hi, 0)], fmt="none", ecolor="#111", capsize=3.5, lw=1.1)
    ax.errorbar(xm + w2 / 2, tw_vals, yerr=[np.maximum(t_lo, 0), np.maximum(t_hi, 0)], fmt="none", ecolor="#111", capsize=3.5, lw=1.1)

    for i in range(len(m_order)):
        ax.text(xm[i] - w2 / 2, mean_vals[i] + max(m_hi[i], 0) + 0.014, f"{mean_vals[i]:.3f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
        ax.text(xm[i] + w2 / 2, tw_vals[i] + max(t_hi[i], 0) + 0.014, f"{tw_vals[i]:.3f}", ha="center", va="bottom", fontsize=8.0)

    d_v2_b = s2_boot["paired_mean_auroc"]["forma_dfm_tiny_v2_vs_exp7b_model_b"]
    ax.set_xticks(xm)
    ax.set_xticklabels(m_labels, fontsize=7.8)
    ax.set_ylim(0.45, 1.05)
    ax.set_ylabel("Real-STL Zero-Shot AUROC (tomo12)", fontsize=9)
    ax.set_title(
        f"(b) Stage 2: Direct Frozen-DINOv2 Distillation (tomo12)\n"
        f"Tiny-v2 vs Model B Δ={d_v2_b['delta_mean']:+.3f} (p={d_v2_b['p_two_sided']:.4g})",
        fontsize=10,
        fontweight="bold",
        pad=8,
    )
    ax.legend(loc="lower right", fontsize=8.2, framealpha=0.92)
    ax.grid(axis="y", alpha=0.25)

    # --- Panel (c): Stage 3 Hybrid 24-Pose Cascade Pass Rate & Oracle Capture ---
    ax = axes[1, 0]
    s3 = results["stage3_hybrid_24pose_cascade"]
    tiny_c = s3["models"]["forma_dfm_tiny_v2"]
    dino_c = s3["models"]["dinov2_small"]
    c_labels = [
        "As-Imported\n(0 ms)",
        "Random\n24-Pose",
        f"Tiny-v2\nVis Top-1\n({tiny_c['pure_visual_top1']['ms_per_mesh_median']:.0f}ms)",
        f"Tiny-v2\nHyb Top-2\n({tiny_c['hybrid_top2']['speedup_vs_24x_cpu_median']:.1f}x)",
        f"Tiny-v2\nHyb Top-3\n({tiny_c['hybrid_top3']['speedup_vs_24x_cpu_median']:.1f}x)",
        f"DINOv2-S\nHyb Top-3\n({dino_c['hybrid_top3']['speedup_vs_24x_cpu_median']:.1f}x)",
        f"24-Pose\nOracle\n({s3['brute24_cpu_ms_median']:.0f}ms)",
    ]
    c_vals = [
        s3["baselines"]["as_imported_upright"]["pass_rate_pct"],
        s3["baselines"]["random_24pose"]["pass_rate_pct"],
        tiny_c["pure_visual_top1"]["pass_rate_pct"],
        tiny_c["hybrid_top2"]["pass_rate_pct"],
        tiny_c["hybrid_top3"]["pass_rate_pct"],
        dino_c["hybrid_top3"]["pass_rate_pct"],
        s3["baselines"]["omniscient_24pose_oracle"]["pass_rate_pct"],
    ]
    c_caps = [
        s3["baselines"]["as_imported_upright"]["oracle_capture_pct"],
        s3["baselines"]["random_24pose"]["oracle_capture_pct"],
        tiny_c["pure_visual_top1"]["oracle_capture_pct"],
        tiny_c["hybrid_top2"]["oracle_capture_pct"],
        tiny_c["hybrid_top3"]["oracle_capture_pct"],
        dino_c["hybrid_top3"]["oracle_capture_pct"],
        100.0,
    ]
    c_cols = ["#90a4ae", "#b0bec5", "#64b5f6", "#1e88e5", "#0d47a1", "#2e7d32", "#424242"]
    xc = np.arange(len(c_labels))
    ax.bar(xc, c_vals, 0.62, color=c_cols, edgecolor="#1b1b1b", linewidth=0.8)
    for i, (v, cap) in enumerate(zip(c_vals, c_caps)):
        ax.text(xc[i], v + 1.4, f"{v:.1f}%\n({cap:.0f}%)", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels(c_labels, fontsize=7.6)
    ax.set_ylim(0, max(c_vals) * 1.28 + 5)
    ax.set_ylabel("24-Pose Printability Pass Rate (% of Real STLs)", fontsize=9)
    ax.set_title(
        f"(c) Stage 3: Hybrid 24-Pose Neural→Exact Cascade ({s3['n_meshes']} STLs × 24 = {s3['total_configs']} Poses)\n"
        f"Guaranteed 0.0% False-Pass Rate (Bars show Pass Rate & % of Oracle Captured)",
        fontsize=9.6,
        fontweight="bold",
        pad=8,
    )
    ax.grid(axis="y", alpha=0.25)

    # --- Panel (d): Stage 3 Mean Overhang Area Reduction across 88 Real STLs ---
    ax = axes[1, 1]
    oh_labels = [
        "As-Imported",
        "Random\n24-Pose",
        "Tiny-v2\nVis Top-1",
        "Tiny-v2\nHyb Top-2",
        "Tiny-v2\nHyb Top-3",
        "DINOv2-S\nHyb Top-3",
        "24-Pose\nOracle",
    ]
    oh_vals = [
        s3["baselines"]["as_imported_upright"]["mean_overhang_mm2"],
        s3["baselines"]["random_24pose"]["mean_overhang_mm2"],
        tiny_c["pure_visual_top1"]["mean_overhang_mm2"],
        tiny_c["hybrid_top2"]["mean_overhang_mm2"],
        tiny_c["hybrid_top3"]["mean_overhang_mm2"],
        dino_c["hybrid_top3"]["mean_overhang_mm2"],
        s3["baselines"]["omniscient_24pose_oracle"]["mean_overhang_mm2"],
    ]
    oh_reds = [
        0.0,
        s3["baselines"]["random_24pose"]["overhang_reduction_pct"],
        tiny_c["pure_visual_top1"]["overhang_reduction_pct"],
        tiny_c["hybrid_top2"]["overhang_reduction_pct"],
        tiny_c["hybrid_top3"]["overhang_reduction_pct"],
        dino_c["hybrid_top3"]["overhang_reduction_pct"],
        s3["baselines"]["omniscient_24pose_oracle"]["overhang_reduction_pct"],
    ]
    ax.bar(xc, oh_vals, 0.62, color=c_cols, edgecolor="#1b1b1b", linewidth=0.8)
    for i, (ov, red) in enumerate(zip(oh_vals, oh_reds)):
        lbl = f"{ov:.0f} mm²" if i == 0 else f"{ov:.0f}\n({-red:+.1f}%)"
        ax.text(xc[i], ov + max(oh_vals) * 0.025, lbl, ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels(oh_labels, fontsize=7.8)
    ax.set_ylim(0, max(oh_vals) * 1.24 + 20)
    ax.set_ylabel("Mean Overhang Area (mm², Lower is Better)", fontsize=9)
    ax.set_title(
        f"(d) Stage 3: Mean Overhang Area Reduction across {s3['n_meshes']} Unseen Real STLs\n"
        f"Lower Overhang = Less Support Material & Faster Clean Prints",
        fontsize=9.6,
        fontweight="bold",
        pad=8,
    )
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Track 1: Tomographic Z-Sweep (tomo12) + Direct Frozen-DINOv2 Distillation (< 2 ms) + Hybrid 24-Pose Cascade",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def make_track3_dock3d_figure(dock_res: dict[str, Any], out_png: Path) -> None:
    """Figure 3: Track 3 Cross-Domain Robotics/BVH Showdown (1.024M Forma-JEPA vs Frozen DINOv2-S vs Untrained ViT)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), dpi=160, gridspec_kw={"width_ratios": [2.2, 1.0]})

    models = ["untrained_vit_tiny", "frozen_dinov2_small", "forma_jepa_dock3d_1m"]
    labels = [
        f"Untrained 12L ViT-Tiny ({dock_res['models']['untrained_vit_tiny']['params_m']:.1f}M, 128px)",
        f"Frozen DINOv2-Small ({dock_res['models']['frozen_dinov2_small']['params_m']:.1f}M, 224px)",
        f"Forma-JEPA dock3d 1.024M ({dock_res['models']['forma_jepa_dock3d_1m']['params_m']:.1f}M, 128px)",
    ]
    colors = ["#90a4ae", "#43a047", "#1e88e5"]
    metrics = [
        ("pose_xyz_r2", "3D Peg Pose\n(x, y, z R²)"),
        ("clr_socket_r2", "BVH Socket\nClearance (R²)"),
        ("clr_obstacle_r2", "BVH Obstacle\nClearance (R²)"),
        ("contact_4way_acc", "4-Way BVH\nContact Acc"),
        ("contact_4way_macro_f1", "4-Way BVH\nMacro-F1"),
    ]

    x = np.arange(len(metrics))
    w = 0.25
    ci = dock_res["bootstrap"]["ci95"]
    paired = dock_res["bootstrap"]["paired_jepa_vs_dinov2"]

    for mi, (mkey, mlabel, col) in enumerate(zip(models, labels, colors)):
        vals = [dock_res["models"][mkey][mk] for mk, _ in metrics]
        lo = [max(vals[i] - ci[mkey][mk][0], 0.0) for i, (mk, _) in enumerate(metrics)]
        hi = [max(ci[mkey][mk][1] - vals[i], 0.0) for i, (mk, _) in enumerate(metrics)]
        offset = (mi - 1) * w
        ax1.bar(x + offset, vals, w, label=mlabel, color=col, edgecolor="#1b1b1b", linewidth=0.8)
        ax1.errorbar(x + offset, vals, yerr=[lo, hi], fmt="none", ecolor="#111111", capsize=2.8, lw=1.0)
        for i, v in enumerate(vals):
            ax1.text(
                x[i] + offset,
                max(v, 0.0) + hi[i] + 0.018,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold" if mi == 2 else "normal",
                color="#0d47a1" if mi == 2 else "#263238",
            )

    # Annotate significance delta vs Frozen DINOv2-Small on top
    for i, (mk, _) in enumerate(metrics):
        st = paired[mk]
        p_txt = "p<0.002" if st["p_two_sided"] <= 0.0021 else f"p={st['p_two_sided']:.3f}"
        top_y = max(ci[m][mk][1] for m in models) + 0.085
        d_col = "#0d47a1" if st["delta_mean"] > 0 else "#b71c1c"
        ax1.text(x[i], min(top_y, 1.11), f"Δ={st['delta_mean']:+.3f}\n({p_txt})", ha="center", va="bottom", fontsize=7.0, color=d_col, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels([ml for _, ml in metrics], fontsize=8.8)
    ax1.set_ylim(0.0, 1.22)
    ax1.set_ylabel("Held-Out Test Score (60 Disjoint Episodes, 95% CI)", fontsize=9.2)
    ax1.set_title("(a) Metric 3D Pose, Exact BVH Clearance & 4-Way Contact", fontsize=10.2, fontweight="bold", pad=8)
    ax1.legend(loc="lower right", fontsize=8.0, framealpha=0.93)
    ax1.grid(axis="y", alpha=0.25)

    # Panel (b): fp16 Latency comparison (1-frame & Batched-32)
    lat_labels = ["Untrained\n12L ViT-Tiny\n(128px)", "Frozen\nDINOv2-S\n(224px)", "Forma-JEPA\ndock3d 1M\n(128px)"]
    lat_1 = [dock_res["models"][m]["latency_fp16"]["single_frame_ms"] for m in models]
    lat_b = [dock_res["models"][m]["latency_fp16"]["batched32_ms_per_frame"] for m in models]
    xl = np.arange(len(models))
    wb = 0.34
    ax2.bar(xl - wb / 2, lat_1, wb, color=colors, edgecolor="#1b1b1b", lw=0.8, label="Single-Frame (B=1)")
    ax2.bar(xl + wb / 2, lat_b, wb, color=colors, alpha=0.52, hatch="//", edgecolor="#1b1b1b", lw=0.8, label="Batched (B=32, ms/fr)")
    for i in range(len(models)):
        ax2.text(xl[i] - wb / 2, lat_1[i] + max(lat_1) * 0.025, f"{lat_1[i]:.2f}ms", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
        ax2.text(xl[i] + wb / 2, lat_b[i] + max(lat_1) * 0.025, f"{lat_b[i]:.2f}ms", ha="center", va="bottom", fontsize=7.5)

    sp_b = lat_b[1] / max(lat_b[2], 1e-4)
    ax2.set_xticks(xl)
    ax2.set_xticklabels(lat_labels, fontsize=8.3)
    ax2.set_ylim(0, max(lat_1) * 1.28 + 0.5)
    ax2.set_ylabel("FP16 Inference Latency (ms / frame)", fontsize=9.2)
    ax2.set_title(f"(b) FP16 Speed ({sp_b:.1f}× Faster Batched)", fontsize=10.2, fontweight="bold", pad=8)
    ax2.legend(loc="upper right", fontsize=8.0, framealpha=0.93)
    ax2.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Track 3 Cross-Domain Validation (dock3d): 1.024M Forma-JEPA vs. Frozen DINOv2-Small on Metric BVH Contact Physics",
        fontsize=11.8,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Driver
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--forma-jepa-bin", type=Path, required=True)
    p.add_argument("--real-mesh-dir", type=Path, required=True)
    p.add_argument("--model-b-ckpt", type=Path, required=True)
    p.add_argument("--dock3d-ckpt", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--distill-steps", type=int, default=800)
    p.add_argument("--distill-batch", type=int, default=48)
    p.add_argument("--probe-tr-eps", type=int, default=2000)
    p.add_argument("--probe-id-eps", type=int, default=500)
    p.add_argument("--dock-tr-eps", type=int, default=120)
    p.add_argument("--dock-te-eps", type=int, default=60)
    p.add_argument("--dock-steps", type=int, default=20)
    p.add_argument("--n-boot", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke-test", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t_all = time.perf_counter()
    out_dir = args.out_dir
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    if args.smoke_test:
        args.distill_steps = 4
        args.distill_batch = 8
        args.probe_tr_eps = 24
        args.probe_id_eps = 12
        args.dock_tr_eps = 12
        args.dock_te_eps = 8
        args.dock_steps = 8
        args.n_boot = 25

    hw = detect_hardware()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.smoke_test else "cpu")
    print(f"[Track1+3] device={device} hw={hw} smoke={args.smoke_test}", flush=True)

    # Load Frozen DINOv2-Small (or lightweight stub strictly in --smoke-test mode)
    if args.smoke_test:
        frozen_dino: nn.Module = TinySmokeDino(embed_dim=384, depth=12, heads=6).to(device).eval()
        dino_src = "TinySmokeDino (CPU smoke stub)"
    else:
        frozen_dino, dino_src = load_dinov2_small(device)
    for p in frozen_dino.parameters():
        p.requires_grad_(False)
    print(f"[Track1+3] Loaded Frozen DINOv2-Small ({dino_src}, {sum(p.numel() for p in frozen_dino.parameters())/1e6:.2f}M)", flush=True)

    # Load Exp 7b Model B checkpoint (native 128px ViT-Tiny-p8)
    model_b = build_vit_tiny_p8_wm(action_dim=6, seed=args.seed)
    mb_ckpt = torch.load(args.model_b_ckpt, map_location="cpu", weights_only=False)
    model_b.load_state_dict(mb_ckpt["state_dict"])
    model_b.to(device).eval()
    for p in model_b.parameters():
        p.requires_grad_(False)
    print(f"[Track1+3] Loaded Exp 7b Model B from {args.model_b_ckpt} ({sum(p.numel() for p in model_b.encoder.parameters())/1e6:.2f}M encoder)", flush=True)

    results: dict[str, Any] = {
        "hardware": hw,
        "device": str(device),
        "smoke_test": bool(args.smoke_test),
        "dino_source": dino_src,
        "config": {
            "distill_steps": args.distill_steps,
            "distill_batch": args.distill_batch,
            "distill_fresh_frames": args.distill_steps * args.distill_batch,
            "probe_tr_eps": args.probe_tr_eps,
            "probe_id_eps": args.probe_id_eps,
            "dock_tr_eps": args.dock_tr_eps,
            "dock_te_eps": args.dock_te_eps,
            "dock_steps": args.dock_steps,
            "n_boot": args.n_boot,
            "seed": args.seed,
        },
    }

    def save_progress() -> None:
        (out_dir / "track1_results.json").write_text(json.dumps(results, indent=2))

    # =========================================================================
    # STAGE 1: A/B Proof — 3height vs tomo12 on 88 Unseen Real STLs (704 Configs)
    # =========================================================================
    print("\n=== Stage 1: A/B Proof — 3-Height Slice vs. tomo12 Z-Sweep (Frozen DINOv2-Small) ===", flush=True)
    t_s1 = time.perf_counter()
    data_tmp = out_dir / "_tmp_data"
    data_tmp.mkdir(parents=True, exist_ok=True)

    # Generate 3height splits & extract Frozen DINOv2-S features
    tr_3h = generate_quartet_split_mode(args.forma_jepa_bin, args.probe_tr_eps, 224, 7101, "3height", data_tmp / "tr_3h")
    id_3h = generate_quartet_split_mode(args.forma_jepa_bin, args.probe_id_eps, 224, 7201, "3height", data_tmp / "id_3h")
    real_3h = audit_real_meshes_mode(args.forma_jepa_bin, args.real_mesh_dir, 224, 4, "3height", out_dir / "real_audit_3height")
    print(f"[Stage1] 3height real audit: {real_3h['summary']}", flush=True)

    X_dino_3h_tr = extract_dino_4view_pmm(frozen_dino, tr_3h["pixels"], device)
    X_dino_3h_id = extract_dino_4view_pmm(frozen_dino, id_3h["pixels"], device)
    X_dino_3h_re = extract_dino_4view_pmm(frozen_dino, real_3h["pixels"], device)

    # Free heavy 3height procedural pixels right away (keep real_3h briefly for preview figure)
    st_tr_3h, st_id_3h = tr_3h["states"], id_3h["states"]
    del tr_3h, id_3h
    shutil.rmtree(data_tmp / "tr_3h", ignore_errors=True)
    shutil.rmtree(data_tmp / "id_3h", ignore_errors=True)
    gc.collect()

    # Generate tomo12 splits (EXACT SAME SEEDS & MESHES!)
    tr_t12 = generate_quartet_split_mode(args.forma_jepa_bin, args.probe_tr_eps, 224, 7101, "tomo12", data_tmp / "tr_t12")
    id_t12 = generate_quartet_split_mode(args.forma_jepa_bin, args.probe_id_eps, 224, 7201, "tomo12", data_tmp / "id_t12")
    real_t12 = audit_real_meshes_mode(args.forma_jepa_bin, args.real_mesh_dir, 224, 4, "tomo12", out_dir / "real_audit_tomo12")
    print(f"[Stage1] tomo12 real audit: {real_t12['summary']}", flush=True)

    # Render Figure 1 (3height vs tomo12 preview on real STLs) and free real_3h pixels
    make_tomo12_preview_figure(real_3h, real_t12, out_dir / "track1_tomo12_preview.png")
    real_3h_entries = real_3h["manifest"]["entries"]
    real_3h_states = real_3h["states"]
    del real_3h
    gc.collect()

    X_dino_t12_tr = extract_dino_4view_pmm(frozen_dino, tr_t12["pixels"], device)
    X_dino_t12_id = extract_dino_4view_pmm(frozen_dino, id_t12["pixels"], device)
    X_dino_t12_re = extract_dino_4view_pmm(frozen_dino, real_t12["pixels"], device)

    bank_dino_3h, sum_dino_3h, pred_dino_3h = eval_probes_on_splits(
        X_dino_3h_tr, st_tr_3h, X_dino_3h_id, st_id_3h, X_dino_3h_re, real_3h_states, real_3h_entries, device, seed=args.seed
    )
    bank_dino_t12, sum_dino_t12, pred_dino_t12 = eval_probes_on_splits(
        X_dino_t12_tr, tr_t12["states"], X_dino_t12_id, id_t12["states"], X_dino_t12_re, real_t12["states"], real_t12["manifest"]["entries"], device, seed=args.seed
    )
    bank_dino_t12.save(ckpt_dir / "dinov2_tomo12_probes.npz")

    real_st = real_t12["states"]
    real_entries = real_t12["manifest"]["entries"]
    y_by_check = {cname: (real_st[:, col] > 0.5).astype(np.int64) for cname, col in DFM_CHECKS}
    active_checks = [cname for cname, _ in DFM_CHECKS if len(np.unique(y_by_check[cname])) >= 2]

    s1_boot = bootstrap_real_stl_models(
        {"dinov2_3height": pred_dino_3h, "dinov2_tomo12": pred_dino_t12},
        y_by_check,
        active_checks,
        real_st,
        real_entries,
        pairs=[("dinov2_tomo12", "dinov2_3height")],
        n_boot=args.n_boot,
        seed=args.seed + 101,
    )

    results["stage1_ab_tomo12"] = {
        "elapsed_sec": round(time.perf_counter() - t_s1, 1),
        "n_unique_meshes": int(real_t12["manifest"]["num_unique_meshes"]),
        "n_configs": int(real_t12["manifest"]["num_configs"]),
        "models": {
            "dinov2_3height": sum_dino_3h,
            "dinov2_tomo12": sum_dino_t12,
        },
        "bootstrap": s1_boot,
    }
    print(
        f"[Stage1 RESULT] DINOv2-S 3height Mean={sum_dino_3h['mean_ood_auroc']:.4f} (thin_wall={sum_dino_3h['per_check']['thin_wall']['ood_auroc']:.4f}, 4-pose={sum_dino_3h['orientation_picker_4pose']['acc_pct']:.1f}%) "
        f"-> tomo12 Mean={sum_dino_t12['mean_ood_auroc']:.4f} (thin_wall={sum_dino_t12['per_check']['thin_wall']['ood_auroc']:.4f}, 4-pose={sum_dino_t12['orientation_picker_4pose']['acc_pct']:.1f}%) | "
        f"thin_wall Δ={s1_boot['paired_per_check_auroc']['thin_wall']['dinov2_tomo12_vs_dinov2_3height']['delta_mean']:+.4f} "
        f"(p={s1_boot['paired_per_check_auroc']['thin_wall']['dinov2_tomo12_vs_dinov2_3height']['p_two_sided']:.5f})",
        flush=True,
    )
    save_progress()

    # =========================================================================
    # STAGE 2: Direct Frozen-DINOv2-Small Distillation (Forma-DFM-Tiny-v2)
    # =========================================================================
    print("\n=== Stage 2: Direct Frozen-DINOv2-Small Distillation -> Forma-DFM-Tiny-v2 (3.65M, 128px) ===", flush=True)
    t_s2 = time.perf_counter()
    tiny_v2, proj_v2, distill_hist, distill_sec = train_forma_dfm_tiny_v2_direct_frozen_dino(
        frozen_dino=frozen_dino,
        model_b_init=model_b,
        bin_path=args.forma_jepa_bin,
        val_quartet_px=id_t12["pixels"],
        device=device,
        steps=args.distill_steps,
        batch_size=args.distill_batch,
        eval_every=max(1, args.distill_steps // 8),
        chunk_episodes=12 if args.smoke_test else 80,
        seed=args.seed,
    )

    # Save Forma-DFM-Tiny-v2 checkpoint
    torch.save(
        {
            "state_dict": {k: v.cpu() for k, v in tiny_v2.state_dict().items()},
            "proj_state_dict": {k: v.cpu() for k, v in proj_v2.state_dict().items()},
            "img_size": 128,
            "patch_size": 8,
            "slice_mode": "tomo12",
            "teacher": "frozen_dinov2_vits14",
            "distill_steps": args.distill_steps,
            "distill_batch": args.distill_batch,
            "history": distill_hist,
        },
        ckpt_dir / "forma_dfm_tiny_v2_frozen_dino.pt",
    )

    # Evaluate Exp 7b Model B and Forma-DFM-Tiny-v2 on exact same tomo12 splits
    X_mb_tr = extract_vit_4view_pmm(model_b, tr_t12["pixels"], device)
    X_mb_id = extract_vit_4view_pmm(model_b, id_t12["pixels"], device)
    X_mb_re = extract_vit_4view_pmm(model_b, real_t12["pixels"], device)

    X_v2_tr = extract_vit_4view_pmm(tiny_v2, tr_t12["pixels"], device)
    X_v2_id = extract_vit_4view_pmm(tiny_v2, id_t12["pixels"], device)
    X_v2_re = extract_vit_4view_pmm(tiny_v2, real_t12["pixels"], device)

    _, sum_mb, pred_mb = eval_probes_on_splits(
        X_mb_tr, tr_t12["states"], X_mb_id, id_t12["states"], X_mb_re, real_st, real_entries, device, seed=args.seed
    )
    bank_v2, sum_v2, pred_v2 = eval_probes_on_splits(
        X_v2_tr, tr_t12["states"], X_v2_id, id_t12["states"], X_v2_re, real_st, real_entries, device, seed=args.seed
    )
    bank_v2.save(ckpt_dir / "forma_dfm_tiny_v2_probes.npz")

    # Latency benchmarks (batched B=16, batched B=24, and single-part CUDA Graph fp16!)
    sample_px = real_t12["pixels"][: min(32, len(real_t12["pixels"]))]
    lat_mb_16 = benchmark_4view_batched_ms("vit", model_b, sample_px, device, use_fp16=True, batch_parts=16)
    lat_v2_16 = benchmark_4view_batched_ms("vit", tiny_v2, sample_px, device, use_fp16=True, batch_parts=16)
    lat_v2_24 = benchmark_4view_batched_ms("vit", tiny_v2, sample_px, device, use_fp16=True, batch_parts=24)
    lat_v2_fp32 = benchmark_4view_batched_ms("vit", tiny_v2, sample_px, device, use_fp16=False, batch_parts=16)
    lat_dino_16 = benchmark_4view_batched_ms("dino", frozen_dino, sample_px, device, use_fp16=True, batch_parts=16)
    lat_dino_24 = benchmark_4view_batched_ms("dino", frozen_dino, sample_px, device, use_fp16=True, batch_parts=24)
    cg_v2 = benchmark_single_part_cuda_graph(tiny_v2, bank_v2, sample_px, device)

    s2_boot = bootstrap_real_stl_models(
        {
            "exp7b_model_b": pred_mb,
            "forma_dfm_tiny_v2": pred_v2,
            "dinov2_small": pred_dino_t12,
        },
        y_by_check,
        active_checks,
        real_st,
        real_entries,
        pairs=[
            ("forma_dfm_tiny_v2", "exp7b_model_b"),
            ("forma_dfm_tiny_v2", "dinov2_small"),
            ("dinov2_small", "exp7b_model_b"),
        ],
        n_boot=args.n_boot,
        seed=args.seed + 202,
    )

    results["stage2_direct_distill"] = {
        "elapsed_sec": round(time.perf_counter() - t_s2, 1),
        "distill_sec": round(distill_sec, 1),
        "distill_history": distill_hist,
        "models": {
            "exp7b_model_b": sum_mb,
            "forma_dfm_tiny_v2": sum_v2,
            "dinov2_small": sum_dino_t12,
        },
        "latency": {
            "exp7b_model_b": {"batched16_fp16_ms": lat_mb_16},
            "forma_dfm_tiny_v2": {
                "batched16_fp16_ms": lat_v2_16,
                "batched24_fp16_ms": lat_v2_24,
                "batched16_fp32_ms": lat_v2_fp32,
                "single_eager_ms": cg_v2["eager"]["median_ms"],
                "single_cuda_graph_ms": cg_v2["cuda_graph"]["median_ms"] if cg_v2["cuda_graph"] else None,
                "single_part_detail": cg_v2,
            },
            "dinov2_small": {
                "batched16_fp16_ms": lat_dino_16,
                "batched24_fp16_ms": lat_dino_24,
            },
        },
        "bootstrap": s2_boot,
    }
    print(
        f"[Stage2 RESULT] Model B={sum_mb['mean_ood_auroc']:.4f} (tw={sum_mb['per_check']['thin_wall']['ood_auroc']:.4f}) | "
        f"Forma-DFM-Tiny-v2={sum_v2['mean_ood_auroc']:.4f} (tw={sum_v2['per_check']['thin_wall']['ood_auroc']:.4f}, "
        f"B16={lat_v2_16:.2f}ms, 1-part CG={results['stage2_direct_distill']['latency']['forma_dfm_tiny_v2']['single_cuda_graph_ms']}ms) | "
        f"Frozen DINOv2-S={sum_dino_t12['mean_ood_auroc']:.4f} (tw={sum_dino_t12['per_check']['thin_wall']['ood_auroc']:.4f}, B16={lat_dino_16:.2f}ms)",
        flush=True,
    )
    save_progress()

    # Free Stage 1/2 heavy pixel arrays before Stage 3
    del tr_t12, id_t12, real_t12, model_b, X_dino_3h_tr, X_dino_3h_id, X_dino_3h_re
    del X_dino_t12_tr, X_dino_t12_id, X_dino_t12_re, X_mb_tr, X_mb_id, X_mb_re, X_v2_tr, X_v2_id, X_v2_re
    shutil.rmtree(data_tmp, ignore_errors=True)
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # =========================================================================
    # Stage 3: Hybrid 24-Pose Neural->Exact Cascade (88 STLs x 24 = 2,112)
    # =========================================================================
    print("\n=== Stage 3: Hybrid 24-Pose Neural->Exact Cascade (62 mm, tomo12, 24 Poses/Mesh) ===", flush=True)
    t_s3 = time.perf_counter()
    audit_24_dir = out_dir / "real_audit_24pose_tomo12"
    stage3_mesh_dir = args.real_mesh_dir
    smoke_mesh_tmp: Path | None = None
    if args.smoke_test:
        # Use 5 real meshes in --smoke-test mode so local disk usage stays < 40 MB
        smoke_mesh_tmp = out_dir / "_smoke_meshes_24"
        smoke_mesh_tmp.mkdir(parents=True, exist_ok=True)
        mesh_files = sorted(
            p for p in args.real_mesh_dir.iterdir()
            if p.is_file() and p.suffix.lower() in (".stl", ".glb", ".obj")
        )[:5]
        for mf in mesh_files:
            shutil.copy2(mf, smoke_mesh_tmp / mf.name)
        stage3_mesh_dir = smoke_mesh_tmp
    real_24 = audit_real_meshes_mode(
        args.forma_jepa_bin,
        stage3_mesh_dir,
        224,
        24,
        "tomo12",
        audit_24_dir,
        scales=[62.0],
        use_memmap=True,
    )
    if smoke_mesh_tmp is not None:
        shutil.rmtree(smoke_mesh_tmp, ignore_errors=True)
    print(f"[Stage3] 24-pose real audit: {real_24['summary']}", flush=True)

    X24_v2 = extract_vit_4view_pmm(tiny_v2, real_24["pixels"], device, batch_parts=24)
    X24_dino = extract_dino_4view_pmm(frozen_dino, real_24["pixels"], device, batch_parts=16)

    preds_24 = {
        "forma_dfm_tiny_v2": bank_v2.predict_all(X24_v2),
        "dinov2_small": bank_dino_t12.predict_all(X24_dino),
    }
    gpu_24_total_ms = {
        "forma_dfm_tiny_v2": round(24.0 * lat_v2_24, 2),
        "dinov2_small": round(24.0 * lat_dino_24, 2),
    }
    cascade_res = eval_hybrid_24pose_cascade(
        real_24["manifest"],
        real_24["states"],
        preds_24,
        gpu_batch24_ms=gpu_24_total_ms,
        n_boot=args.n_boot,
        seed=args.seed + 303,
    )
    cascade_res["elapsed_sec"] = round(time.perf_counter() - t_s3, 1)
    results["stage3_hybrid_24pose_cascade"] = cascade_res

    tc = cascade_res["models"]["forma_dfm_tiny_v2"]
    dc = cascade_res["models"]["dinov2_small"]
    bl = cascade_res["baselines"]
    print(
        f"[Stage3 RESULT] As-Imported={bl['as_imported_upright']['pass_rate_pct']:.1f}% | "
        f"Random={bl['random_24pose']['pass_rate_pct']:.1f}% | "
        f"Tiny-v2 Vis1={tc['pure_visual_top1']['pass_rate_pct']:.1f}% (FP={tc['pure_visual_top1']['false_pass_rate_pct']:.1f}%) | "
        f"Tiny-v2 Hyb2={tc['hybrid_top2']['pass_rate_pct']:.1f}% ({tc['hybrid_top2']['oracle_capture_pct']:.1f}% oracle, {tc['hybrid_top2']['speedup_vs_24x_cpu_median']:.1f}x) | "
        f"Tiny-v2 Hyb3={tc['hybrid_top3']['pass_rate_pct']:.1f}% ({tc['hybrid_top3']['oracle_capture_pct']:.1f}% oracle, {tc['hybrid_top3']['speedup_vs_24x_cpu_median']:.1f}x) | "
        f"DINOv2 Hyb3={dc['hybrid_top3']['pass_rate_pct']:.1f}% ({dc['hybrid_top3']['oracle_capture_pct']:.1f}% oracle, {dc['hybrid_top3']['speedup_vs_24x_cpu_median']:.1f}x) | "
        f"Oracle={bl['omniscient_24pose_oracle']['pass_rate_pct']:.1f}%",
        flush=True,
    )
    save_progress()

    # Delete huge 24-pose pixels.bin after feature extraction (keep manifest.json + states.bin!)
    del real_24, X24_v2, X24_dino, tiny_v2, proj_v2
    for pdir in (out_dir / "real_audit_3height", out_dir / "real_audit_tomo12", audit_24_dir):
        px_file = pdir / "pixels.bin"
        if px_file.exists():
            px_file.unlink()
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # =========================================================================
    # STAGE 4: Track 3 Cross-Domain Validation — dock3d 1.024M vs Frozen DINOv2-S
    # =========================================================================
    t_s4 = time.perf_counter()
    dock_res = run_stage4_dock3d_cross_domain(
        bin_path=args.forma_jepa_bin,
        dock3d_ckpt=args.dock3d_ckpt,
        frozen_dino=frozen_dino,
        device=device,
        out_dir=out_dir,
        train_eps=args.dock_tr_eps,
        test_eps=args.dock_te_eps,
        steps=args.dock_steps,
        n_boot=args.n_boot,
        seed=args.seed,
    )
    dock_res["elapsed_sec"] = round(time.perf_counter() - t_s4, 1)
    results["stage4_track3_dock3d"] = dock_res
    results["total_elapsed_sec"] = round(time.perf_counter() - t_all, 1)
    save_progress()

    # Generate Figure 2 & Figure 3
    make_track1_main_figure(results, out_dir / "track1_tomo_distill_cascade.png")
    make_track3_dock3d_figure(dock_res, out_dir / "track3_dock3d_vs_dinov2.png")
    print(f"\n[Track1+3] ALL 4 STAGES + 3 FIGURES COMPLETED in {results['total_elapsed_sec']:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
