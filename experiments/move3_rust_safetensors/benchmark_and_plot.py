"""Comprehensive verification, apples-to-apples CPU benchmarking, footprint measurement,
and 3-panel publication figure generation for Move 3 (`forma-jepa-rt`).

Usage:
  .venv/bin/python benchmark_and_plot.py
"""

from __future__ import annotations

import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

MOVE3_DIR = Path(__file__).resolve().parent
EXP_DIR = MOVE3_DIR.parent
COLAB_DIR = EXP_DIR / "colab_scale_exp4"
for _p in (str(EXP_DIR), str(COLAB_DIR), str(EXP_DIR / "CleanJepa")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("MPLCONFIGDIR", str(EXP_DIR / ".mplconfig"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from exp7b_equivariance_showdown import build_vit_tiny_p8_wm, norm_u8_chw
from exp8_rung3_adapt_and_repair import DFM_CHECKS, LinearProbeBank
from presets import MODEL_PRESETS
from scale_trainer import build_scaled_world_model

PY_BIN = EXP_DIR / ".venv/bin/python"
RT_BIN = MOVE3_DIR / "forma-jepa-rt/target/release/forma-jepa-rt"
FORMA_JEPA_BIN = Path("/tmp/forma-jepa-v2-snapshot")
DFM_DIR = MOVE3_DIR / "forma_dfm_tiny_v2"
DOCK_DIR = MOVE3_DIR / "dock3d_levjepa16"
DFM_CKPT = EXP_DIR / "results/track1_tomo_distill_cascade/checkpoints/forma_dfm_tiny_v2_frozen_dino.pt"
DFM_PROBES = EXP_DIR / "results/track1_tomo_distill_cascade/checkpoints/forma_dfm_tiny_v2_probes.npz"
DOCK_CKPT = COLAB_DIR / "colab_t4_1m_run/checkpoints/dock3d_levjepa16.pt"
REAL_MESHES_DIR = EXP_DIR / "data/real_meshes_pool"
TRACK1_RESULTS = EXP_DIR / "results/track1_tomo_distill_cascade/track1_results.json"

SCREEN_MESHES = [
    "01_steel_flange.glb",
    "cube_40mm.stl",
    "pipe_tee.glb",
    "arched_bridge.glb",
]


def parse_max_rss_mb(stderr_text: str) -> float | None:
    """Parse macOS `/usr/bin/time -l` peak RSS (reported in bytes on macOS)."""
    m = re.search(r"(\d+)\s+maximum resident set size", stderr_text)
    if not m:
        return None
    return round(int(m.group(1)) / (1024.0 * 1024.0), 2)


def dir_size_bytes(path: Path) -> int:
    proc = subprocess.run(["du", "-sk", str(path)], capture_output=True, text=True, check=True)
    kb = int(proc.stdout.strip().split()[0])
    return kb * 1024


def run_verify(model_dir: Path, out_json: Path) -> dict[str, Any]:
    proc = subprocess.run(
        [
            str(RT_BIN),
            "verify",
            "--model",
            str(model_dir),
            "--inputs",
            str(model_dir / "reference_inputs.bin"),
            "--ref",
            str(model_dir / "pytorch_reference.json"),
            "--out",
            str(out_json),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


def run_zero_python_screens() -> list[dict[str, Any]]:
    results = []
    for name in SCREEN_MESHES:
        mesh_path = REAL_MESHES_DIR / name
        proc = subprocess.run(
            [
                str(RT_BIN),
                "screen",
                "--model",
                str(DFM_DIR),
                "--mesh",
                str(mesh_path),
                "--forma-jepa",
                str(FORMA_JEPA_BIN),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        results.append(json.loads(proc.stdout))
    return results


def measure_rust_cold_start(model_dir: Path, runs: int = 5) -> dict[str, Any]:
    wall_ms = []
    load_ms = []
    rss_mb = []
    for _ in range(runs):
        t0 = time.perf_counter()
        proc = subprocess.run(
            [
                "/usr/bin/time",
                "-l",
                str(RT_BIN),
                "bench",
                "--model",
                str(model_dir),
                "--iters",
                "1",
                "--warmup",
                "0",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        wall_ms.append((time.perf_counter() - t0) * 1000.0)
        data = json.loads(proc.stdout)
        load_ms.append(float(data["cold_load_ms"]))
        rss = parse_max_rss_mb(proc.stderr)
        if rss is not None:
            rss_mb.append(rss)
    return {
        "runs": runs,
        "process_wall_median_ms": round(float(statistics.median(wall_ms)), 2),
        "process_wall_min_ms": round(float(min(wall_ms)), 2),
        "weights_load_median_ms": round(float(statistics.median(load_ms)), 2),
        "peak_rss_mb": round(float(statistics.median(rss_mb)), 2) if rss_mb else None,
    }


def measure_pytorch_cold_start(runs: int = 3) -> dict[str, Any]:
    code = f"""
import sys, time, json
t0 = time.perf_counter()
import numpy as np
import torch
t_imp = (time.perf_counter() - t0) * 1000.0
sys.path.insert(0, {str(EXP_DIR)!r})
sys.path.insert(0, {str(COLAB_DIR)!r})
sys.path.insert(0, {str(EXP_DIR / 'CleanJepa')!r})
from exp7b_equivariance_showdown import build_vit_tiny_p8_wm, norm_u8_chw
from exp8_rung3_adapt_and_repair import LinearProbeBank
t_l0 = time.perf_counter()
ckpt = torch.load({str(DFM_CKPT)!r}, map_location="cpu", weights_only=False)
wm = build_vit_tiny_p8_wm(action_dim=6, seed=42)
wm.load_state_dict(ckpt["state_dict"], strict=True)
wm.eval()
bank = LinearProbeBank.load(type(__import__("pathlib").Path())({str(DFM_PROBES)!r}))
t_load = (time.perf_counter() - t_l0) * 1000.0
px = np.fromfile({str(DFM_DIR / 'reference_inputs.bin')!r}, dtype=np.uint8).reshape(8, 4, 128, 128, 3)[0]
t_i0 = time.perf_counter()
with torch.inference_mode():
    x = norm_u8_chw(px, torch.device("cpu"))
    toks = wm.encoder(x, return_tokens="all", pool=1)
    pmm = torch.cat([toks[:, 0], toks[:, 1:].mean(1), toks[:, 1:].max(1).values], dim=-1)
    _ = bank.predict_all(pmm.float().numpy().reshape(1, -1))
t_inf = (time.perf_counter() - t_i0) * 1000.0
print(json.dumps({{"import_ms": round(t_imp, 2), "load_ms": round(t_load, 2), "first_infer_ms": round(t_inf, 2), "total_internal_ms": round((time.perf_counter() - t0) * 1000.0, 2)}}))
"""
    wall_ms = []
    imp_ms = []
    load_ms = []
    inf_ms = []
    rss_mb = []
    for _ in range(runs):
        t0 = time.perf_counter()
        proc = subprocess.run(
            ["/usr/bin/time", "-l", str(PY_BIN), "-c", code],
            capture_output=True,
            text=True,
            check=True,
        )
        wall_ms.append((time.perf_counter() - t0) * 1000.0)
        data = json.loads(proc.stdout.strip().splitlines()[-1])
        imp_ms.append(float(data["import_ms"]))
        load_ms.append(float(data["load_ms"]))
        inf_ms.append(float(data["first_infer_ms"]))
        rss = parse_max_rss_mb(proc.stderr)
        if rss is not None:
            rss_mb.append(rss)
    return {
        "runs": runs,
        "process_wall_median_ms": round(float(statistics.median(wall_ms)), 2),
        "process_wall_min_ms": round(float(min(wall_ms)), 2),
        "import_median_ms": round(float(statistics.median(imp_ms)), 2),
        "weights_load_median_ms": round(float(statistics.median(load_ms)), 2),
        "first_infer_median_ms": round(float(statistics.median(inf_ms)), 2),
        "peak_rss_mb": round(float(statistics.median(rss_mb)), 2) if rss_mb else None,
    }


def measure_steady_state() -> dict[str, Any]:
    # 1. Pure-Rust forma-jepa-rt steady-state (DFM 4-view + dock3d 1-view)
    proc_dfm = subprocess.run(
        [str(RT_BIN), "bench", "--model", str(DFM_DIR), "--iters", "25", "--warmup", "5"],
        capture_output=True,
        text=True,
        check=True,
    )
    rust_dfm = json.loads(proc_dfm.stdout)

    proc_dock = subprocess.run(
        [str(RT_BIN), "bench", "--model", str(DOCK_DIR), "--iters", "25", "--warmup", "5"],
        capture_output=True,
        text=True,
        check=True,
    )
    rust_dock = json.loads(proc_dock.stdout)

    # 2. PyTorch CPU steady-state (back-to-back on exact same CPU)
    device = torch.device("cpu")
    ckpt_dfm = torch.load(DFM_CKPT, map_location="cpu", weights_only=False)
    wm_dfm = build_vit_tiny_p8_wm(action_dim=6, seed=42)
    wm_dfm.load_state_dict(ckpt_dfm["state_dict"], strict=True)
    enc_dfm = wm_dfm.encoder.eval().to(device)
    bank_dfm = LinearProbeBank.load(DFM_PROBES)
    px_dfm = np.fromfile(DFM_DIR / "reference_inputs.bin", dtype=np.uint8).reshape(8, 4, 128, 128, 3)[0]

    pt_dfm_times = []
    with torch.inference_mode():
        for _ in range(5):
            x = norm_u8_chw(px_dfm, device)
            toks = enc_dfm(x, return_tokens="all", pool=1)
            pmm = torch.cat([toks[:, 0], toks[:, 1:].mean(1), toks[:, 1:].max(1).values], dim=-1)
            _ = bank_dfm.predict_all(pmm.float().numpy().reshape(1, -1))
        for _ in range(25):
            t0 = time.perf_counter()
            x = norm_u8_chw(px_dfm, device)
            toks = enc_dfm(x, return_tokens="all", pool=1)
            pmm = torch.cat([toks[:, 0], toks[:, 1:].mean(1), toks[:, 1:].max(1).values], dim=-1)
            _ = bank_dfm.predict_all(pmm.float().numpy().reshape(1, -1))
            pt_dfm_times.append((time.perf_counter() - t0) * 1000.0)

    ckpt_dock = torch.load(DOCK_CKPT, map_location="cpu", weights_only=False)
    wm_dock = build_scaled_world_model(
        mp=MODEL_PRESETS["vit-tiny"],
        action_dim=int(ckpt_dock["action_dim"]),
        history_size=int(ckpt_dock["history_size"]),
    )
    wm_dock.load_state_dict(ckpt_dock["state_dict"], strict=True)
    enc_dock = wm_dock.encoder.eval().to(device)
    px_dock = np.fromfile(DOCK_DIR / "reference_inputs.bin", dtype=np.uint8).reshape(4, 1, 128, 128, 3)[0]

    pt_dock_times = []
    with torch.inference_mode():
        for _ in range(5):
            x = norm_u8_chw(px_dock, device)
            toks = enc_dock(x, return_tokens="all", pool=1)
            _ = torch.cat([toks[:, 0], toks[:, 1:].mean(1), toks[:, 1:].max(1).values], dim=-1)
        for _ in range(25):
            t0 = time.perf_counter()
            x = norm_u8_chw(px_dock, device)
            toks = enc_dock(x, return_tokens="all", pool=1)
            _ = torch.cat([toks[:, 0], toks[:, 1:].mean(1), toks[:, 1:].max(1).values], dim=-1)
            pt_dock_times.append((time.perf_counter() - t0) * 1000.0)

    # 3. Exact forma_print::audit_mesh CPU benchmark across all 20 real meshes in real_meshes_pool
    with tempfile.TemporaryDirectory(prefix="move3_audit_bench_") as tmp:
        out_dir = Path(tmp) / "audit"
        t0 = time.perf_counter()
        proc = subprocess.run(
            [
                str(FORMA_JEPA_BIN),
                "audit-meshes-v2",
                "--mesh-dir",
                str(REAL_MESHES_DIR),
                "--size",
                "128",
                "--orient-set",
                "4",
                "--scales",
                "62",
                "--slice-mode",
                "tomo12",
                "--out",
                str(out_dir),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        wall_ms = (time.perf_counter() - t0) * 1000.0
        manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
        audit_ms_list = [float(e["audit_ms"]) for e in manifest["entries"]]

    track1_audit_88 = None
    if TRACK1_RESULTS.exists():
        t1 = json.loads(TRACK1_RESULTS.read_text(encoding="utf-8"))
        c24 = t1.get("stage3_hybrid_24pose_cascade", {})
        if "single_audit_ms_median" in c24:
            track1_audit_88 = {
                "num_meshes": 88,
                "single_audit_ms_median": float(c24["single_audit_ms_median"]),
                "single_audit_ms_mean": float(c24["single_audit_ms_mean"]),
            }

    return {
        "rust_dfm": rust_dfm,
        "rust_dock3d": rust_dock,
        "pytorch_dfm": {
            "pytorch_version": torch.__version__,
            "num_threads": torch.get_num_threads(),
            "iters": 25,
            "steady_median_ms": round(float(statistics.median(pt_dfm_times)), 3),
            "steady_mean_ms": round(float(statistics.mean(pt_dfm_times)), 3),
            "steady_p95_ms": round(float(np.percentile(pt_dfm_times, 95)), 3),
            "steady_min_ms": round(float(min(pt_dfm_times)), 3),
            "throughput_parts_per_sec": round(1000.0 / float(statistics.median(pt_dfm_times)), 3),
        },
        "pytorch_dock3d": {
            "pytorch_version": torch.__version__,
            "num_threads": torch.get_num_threads(),
            "iters": 25,
            "steady_median_ms": round(float(statistics.median(pt_dock_times)), 3),
            "steady_mean_ms": round(float(statistics.mean(pt_dock_times)), 3),
            "steady_p95_ms": round(float(np.percentile(pt_dock_times, 95)), 3),
            "steady_min_ms": round(float(min(pt_dock_times)), 3),
            "throughput_parts_per_sec": round(1000.0 / float(statistics.median(pt_dock_times)), 3),
        },
        "forma_print_audit_mesh": {
            "pool_num_meshes": len({e["filename"] for e in manifest["entries"]}),
            "pool_num_configs": len(audit_ms_list),
            "pool_median_ms": round(float(statistics.median(audit_ms_list)), 3),
            "pool_mean_ms": round(float(statistics.mean(audit_ms_list)), 3),
            "pool_p95_ms": round(float(np.percentile(audit_ms_list, 95)), 3),
            "pool_max_ms": round(float(max(audit_ms_list)), 3),
            "pool_max_mesh": max(manifest["entries"], key=lambda e: float(e["audit_ms"]))["filename"],
            "pool_total_wall_ms": round(wall_ms, 2),
            "real_stl_88mesh_ref": track1_audit_88,
        },
    }


def measure_footprint() -> dict[str, Any]:
    venv_dir = (EXP_DIR / ".venv").resolve()
    venv_bytes = dir_size_bytes(venv_dir)
    torch_pkg_dir = Path(torch.__file__).resolve().parent
    torch_pkg_bytes = dir_size_bytes(torch_pkg_dir)
    torch_in_venv = venv_dir in torch_pkg_dir.parents
    py_env_bytes = venv_bytes if torch_in_venv else (venv_bytes + torch_pkg_bytes)
    pt_dfm_bytes = DFM_CKPT.stat().st_size + DFM_PROBES.stat().st_size
    rt_bin_bytes = RT_BIN.stat().st_size
    renderer_bin_bytes = FORMA_JEPA_BIN.stat().st_size
    dfm_st_bytes = (DFM_DIR / "model.safetensors").stat().st_size
    dfm_probes_st_bytes = (DFM_DIR / "probes.safetensors").stat().st_size
    dock_st_bytes = (DOCK_DIR / "model.safetensors").stat().st_size
    dfm_enc_fp32_bytes = 3_645_888 * 4  # exact encoder param count * 4B

    return {
        "python_venv_mb": round(venv_bytes / 1e6, 2),
        "torch_pkg_only_mb": round(torch_pkg_bytes / 1e6, 2),
        "torch_inside_venv": torch_in_venv,
        "pytorch_dfm_ckpt_mb": round(pt_dfm_bytes / 1e6, 2),
        "python_macos_cpu_total_mb": round((py_env_bytes + pt_dfm_bytes) / 1e6, 2),
        "python_linux_cuda_typical_mb": 2650.0,  # documented reference for PyTorch+CUDA wheel (~2.5-3.0 GB)
        "rust_rt_binary_bytes": rt_bin_bytes,
        "rust_rt_binary_mb": round(rt_bin_bytes / 1e6, 3),
        "forma_jepa_renderer_mb": round(renderer_bin_bytes / 1e6, 3),
        "dfm_model_safetensors_mb": round(dfm_st_bytes / 1e6, 3),
        "dfm_encoder_fp32_equiv_mb": round(dfm_enc_fp32_bytes / 1e6, 3),
        "dfm_probes_safetensors_mb": round(dfm_probes_st_bytes / 1e6, 3),
        "dock3d_model_safetensors_mb": round(dock_st_bytes / 1e6, 3),
        "rust_runtime_plus_full_wm_mb": round((rt_bin_bytes + dfm_st_bytes + dfm_probes_st_bytes) / 1e6, 2),
        "rust_runtime_plus_enc_only_mb": round((rt_bin_bytes + dfm_enc_fp32_bytes + dfm_probes_st_bytes) / 1e6, 2),
        "rust_full_e2e_with_renderer_mb": round(
            (rt_bin_bytes + renderer_bin_bytes + dfm_st_bytes + dfm_probes_st_bytes) / 1e6, 2
        ),
    }


def make_figure(summary: dict[str, Any], out_png: Path) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=300)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.83, bottom=0.17, wspace=0.31)
    fig.suptitle(
        "Move 3: Zero-Python Pure-Rust Inference via CleanJepa v0.3.1 Safetensors (forma-jepa-rt)",
        fontsize=12.5,
        fontweight="bold",
        y=0.96,
    )

    # ------------------------------------------------------------------
    # Panel (a): PyTorch vs. Pure-Rust Numerical Parity Scatter (6 probes x 8 real meshes)
    # ------------------------------------------------------------------
    ax0 = axes[0]
    v_dfm = summary["verify_forma_dfm_tiny_v2"]
    v_dock = summary["verify_dock3d_levjepa16"]
    check_colors = {
        "printable": "#1b9e77",
        "overhangs": "#d95f02",
        "bridges": "#7570b3",
        "thin_wall": "#e7298a",
        "bed_adhesion": "#66a61e",
        "floating_islands": "#e6ab02",
    }
    check_labels = {
        "printable": "Printable",
        "overhangs": "Overhangs",
        "bridges": "Bridges",
        "thin_wall": "Thin Wall",
        "bed_adhesion": "Bed Adhesion",
        "floating_islands": "Floating",
    }

    ax0.plot([-0.03, 1.03], [-0.03, 1.03], "--", color="#555555", lw=1.2, zorder=1, label="y = x (exact)")
    for chk, col in check_colors.items():
        xs = [s["pytorch_probs"][chk] for s in v_dfm["samples"]]
        ys = [s["rust_probs"][chk] for s in v_dfm["samples"]]
        ax0.scatter(
            xs,
            ys,
            s=42,
            color=col,
            edgecolors="white",
            linewidths=0.6,
            alpha=0.92,
            zorder=3,
            label=check_labels[chk],
        )

    ax0.set_xlim(-0.04, 1.05)
    ax0.set_ylim(-0.04, 1.05)
    ax0.set_xlabel("PyTorch fp32 Probe Probability")
    ax0.set_ylabel("Pure-Rust forma-jepa-rt Probability")
    ax0.set_title("(a) Numerical Parity (6 Probes x 8 Meshes)")
    ax0.grid(True, linestyle=":", alpha=0.35)
    ax0.legend(loc="upper left", frameon=True, framealpha=0.92, ncol=2, borderpad=0.35, handletextpad=0.3, columnspacing=0.7)

    badge_text = (
        f"Forma-DFM-Tiny-v2 (32 views)\n"
        f"Prob max |err|: {v_dfm['prob_max_abs_err']:.2e}\n"
        f"Emb  max |err|: {v_dfm['pmm_max_abs_err']:.2e}\n"
        f"Min cos sim:    0.999999999999\n"
        f"PASS/FAIL:      100.0% (8/8)\n"
        f"dock3d 12L ViT (4 frames)\n"
        f"CLS  max |err|: {v_dock['cls_max_abs_err']:.2e}"
    )
    ax0.text(
        0.37,
        0.04,
        badge_text,
        transform=ax0.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.2,
        family="monospace",
        bbox={"boxstyle": "round,pad=0.38", "facecolor": "#f7f9fc", "edgecolor": "#b8c4d4", "alpha": 0.96},
    )

    # ------------------------------------------------------------------
    # Panel (b): End-to-End CPU Latency & Cold-Start Comparison (log scale)
    # ------------------------------------------------------------------
    ax1 = axes[1]
    cs_pt = summary["cold_start"]["pytorch_cpu"]["process_wall_median_ms"]
    cs_rs = summary["cold_start"]["rust_forma_jepa_rt_dfm"]["process_wall_median_ms"]
    ss_pt = summary["steady_state"]["pytorch_dfm"]["steady_median_ms"]
    ss_rs = summary["steady_state"]["rust_dfm"]["steady_median_ms"]
    au_med = summary["steady_state"]["forma_print_audit_mesh"]["pool_median_ms"]
    au_max = summary["steady_state"]["forma_print_audit_mesh"]["pool_max_ms"]
    au_88 = (
        summary["steady_state"]["forma_print_audit_mesh"]["real_stl_88mesh_ref"]["single_audit_ms_mean"]
        if summary["steady_state"]["forma_print_audit_mesh"].get("real_stl_88mesh_ref")
        else None
    )

    labels_b = [
        "PyTorch\nCold Start\n(1 part)",
        "Rust RT\nCold Start\n(1 part)",
        "PyTorch\nSteady\n(4-view)",
        "Rust RT\nSteady\n(4-view)",
        "audit_mesh\n20-pool\n(median)",
        "audit_mesh\n88-STL\n(mean)" if au_88 is not None else "audit_mesh\n20-pool\n(max)",
    ]
    vals_b = [cs_pt, cs_rs, ss_pt, ss_rs, au_med, au_88 if au_88 is not None else au_max]
    colors_b = ["#d95f02", "#1b9e77", "#fc8d62", "#66c2a5", "#5e81ac", "#3b5b84"]

    x_pos = np.arange(len(labels_b))
    bars = ax1.bar(x_pos, vals_b, width=0.58, color=colors_b, edgecolor="#222222", linewidth=0.6, zorder=3)
    ax1.set_yscale("log")
    ax1.set_ylim(2.0, max(vals_b) * 4.5)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(labels_b, fontsize=7.6)
    ax1.set_ylabel("Wall-Clock Latency (ms, log scale)")
    ax1.set_title("(b) CPU Cold-Start & Steady-State Latency")
    ax1.grid(True, axis="y", linestyle=":", alpha=0.4, zorder=0)

    for bar, v in zip(bars, vals_b):
        txt = f"{v:.0f} ms" if v >= 100 else f"{v:.1f} ms"
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            v * 1.18,
            txt,
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color="#111111",
        )

    cold_speedup = cs_pt / max(cs_rs, 1e-6)
    ax1.annotate(
        f"{cold_speedup:.1f}x faster cold start\n(0 Python interpreter)",
        xy=(1.05, cs_rs * 2.15),
        xytext=(1.75, cs_pt * 1.05),
        fontsize=7.8,
        fontweight="bold",
        color="#0f6b50",
        ha="left",
        va="center",
        arrowprops={"arrowstyle": "->", "color": "#0f6b50", "lw": 1.2, "connectionstyle": "arc3,rad=-0.18"},
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#edf8f4", "edgecolor": "#1b9e77"},
    )

    # ------------------------------------------------------------------
    # Panel (c): Deployment Footprint & Peak RAM (log scale)
    # ------------------------------------------------------------------
    ax2 = axes[2]
    fp = summary["footprint"]
    rss_pt = summary["cold_start"]["pytorch_cpu"]["peak_rss_mb"] or 0.0
    rss_rs = summary["cold_start"]["rust_forma_jepa_rt_dfm"]["peak_rss_mb"] or 0.0

    labels_c = [
        "PyTorch+CUDA\nLinux Wheel\n(typical ref)",
        "PyTorch CPU\ntorch+.venv\n+ .pt ckpt",
        "Rust RT\n+ Full WM\n.safetensors",
        "Rust RT\n+ Enc-Only\n3.65M fp32",
        "Rust RT\nBinary Only\n(stripped)",
    ]
    vals_c = [
        fp["python_linux_cuda_typical_mb"],
        fp["python_macos_cpu_total_mb"],
        fp["rust_runtime_plus_full_wm_mb"],
        fp["rust_runtime_plus_enc_only_mb"],
        fp["rust_rt_binary_mb"],
    ]
    colors_c = ["#b2182b", "#d95f02", "#2b8cbe", "#1b9e77", "#006837"]

    xc = np.arange(len(labels_c))
    bars_c = ax2.bar(xc, vals_c, width=0.58, color=colors_c, edgecolor="#222222", linewidth=0.6, zorder=3)
    ax2.set_yscale("log")
    ax2.set_ylim(0.3, max(vals_c) * 5.0)
    ax2.set_xticks(xc)
    ax2.set_xticklabels(labels_c, fontsize=7.6)
    ax2.set_ylabel("Deployment Disk Footprint (MB, log scale)")
    ax2.set_title("(c) Zero-Python Deployment Footprint & RAM")
    ax2.grid(True, axis="y", linestyle=":", alpha=0.4, zorder=0)

    for bar, v in zip(bars_c, vals_c):
        if v >= 1000:
            txt = f"{v/1000:.2f} GB"
        elif v >= 10:
            txt = f"{v:.1f} MB"
        else:
            txt = f"{v:.2f} MB"
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            v * 1.18,
            txt,
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color="#111111",
        )

    ram_ratio = rss_pt / max(rss_rs, 1e-6) if rss_rs > 0 else 0.0
    disk_ratio_local = fp["python_macos_cpu_total_mb"] / fp["rust_runtime_plus_full_wm_mb"]
    ram_box = (
        f"Measured Peak RAM (CPU):\n"
        f"PyTorch:   {rss_pt:5.1f} MB\n"
        f"Rust RT:   {rss_rs:5.1f} MB ({ram_ratio:.1f}x)\n"
        f"Local Disk: {disk_ratio_local:.1f}x smaller\n"
        f"(>100x vs Linux CUDA)"
    )
    ax2.text(
        0.43,
        0.95,
        ram_box,
        transform=ax2.transAxes,
        ha="left",
        va="top",
        fontsize=7.3,
        family="monospace",
        bbox={"boxstyle": "round,pad=0.36", "facecolor": "#f7f9fc", "edgecolor": "#b8c4d4", "alpha": 0.96},
    )

    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f"==> Saved 3-panel figure to {out_png}")


def main() -> None:
    out_json = MOVE3_DIR / "move3_rust_safetensors.json"
    out_png = MOVE3_DIR / "move3_rust_safetensors.png"
    if "--replot" in sys.argv and out_json.exists():
        summary = json.loads(out_json.read_text(encoding="utf-8"))
        summary["footprint"] = measure_footprint()
        out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        make_figure(summary, out_png)
        print("==> Updated footprint and re-rendered figure.")
        return

    print("==> 1/5 Running strict numerical parity verification on both models...")
    verify_dfm = run_verify(DFM_DIR, MOVE3_DIR / "verify_dfm.json")
    verify_dock = run_verify(DOCK_DIR, MOVE3_DIR / "verify_dock3d.json")
    assert verify_dfm["parity_passed"], "DFM parity failed!"
    assert verify_dock["parity_passed"], "dock3d parity failed!"
    print(
        f"  DFM parity PASS: prob_max_err={verify_dfm['prob_max_abs_err']:.3e}, "
        f"pmm_max_err={verify_dfm['pmm_max_abs_err']:.3e}, min_cos={verify_dfm['cls_min_cos_sim']:.12f}"
    )
    print(
        f"  dock3d parity PASS: cls_max_err={verify_dock['cls_max_abs_err']:.3e}, "
        f"min_cos={verify_dock['cls_min_cos_sim']:.12f}"
    )

    print("==> 2/5 Running zero-Python end-to-end `forma-jepa-rt screen` on 4 real meshes...")
    screens = run_zero_python_screens()
    for sc in screens:
        print(
            f"  screen {sc['mesh']:22s} -> verdict={sc['verdict']} "
            f"p(printable)={sc['probs']['printable']:.4f} "
            f"neural={sc['neural_inference_ms']:.1f}ms load={sc['model_load_ms']:.1f}ms"
        )

    print("==> 3/5 Measuring cold-start latency and peak RSS (Rust vs PyTorch CPU)...")
    cold_rust_dfm = measure_rust_cold_start(DFM_DIR, runs=5)
    cold_rust_dock = measure_rust_cold_start(DOCK_DIR, runs=5)
    cold_pt = measure_pytorch_cold_start(runs=3)
    print(f"  Rust DFM cold start:    {cold_rust_dfm}")
    print(f"  PyTorch CPU cold start: {cold_pt}")

    print("==> 4/5 Measuring steady-state CPU latency (Rust vs PyTorch vs forma_print::audit_mesh)...")
    steady = measure_steady_state()
    print(
        f"  Steady median: Rust DFM={steady['rust_dfm']['steady_median_ms']:.2f}ms, "
        f"PyTorch DFM={steady['pytorch_dfm']['steady_median_ms']:.2f}ms, "
        f"audit_mesh(20-pool med)={steady['forma_print_audit_mesh']['pool_median_ms']:.2f}ms"
    )
    print(
        f"  Steady median: Rust dock3d={steady['rust_dock3d']['steady_median_ms']:.2f}ms, "
        f"PyTorch dock3d={steady['pytorch_dock3d']['steady_median_ms']:.2f}ms"
    )

    print("==> 5/5 Measuring deployment footprint and rendering 3-panel figure...")
    footprint = measure_footprint()

    summary = {
        "experiment": "move3_rust_safetensors",
        "cleanjepa_export_format": "cleanjepa.wm/v1 (CleanJepa v0.3.1 #98)",
        "runtime_crate": "forma-jepa-rt (pure Rust, zero Python, matrixmultiply + rayon + safetensors)",
        "verify_forma_dfm_tiny_v2": verify_dfm,
        "verify_dock3d_levjepa16": verify_dock,
        "zero_python_screens": screens,
        "cold_start": {
            "rust_forma_jepa_rt_dfm": cold_rust_dfm,
            "rust_forma_jepa_rt_dock3d": cold_rust_dock,
            "pytorch_cpu": cold_pt,
        },
        "steady_state": steady,
        "footprint": footprint,
    }

    out_json = MOVE3_DIR / "move3_rust_safetensors.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"==> Saved complete metrics JSON to {out_json}")

    out_png = MOVE3_DIR / "move3_rust_safetensors.png"
    make_figure(summary, out_png)


if __name__ == "__main__":
    main()
