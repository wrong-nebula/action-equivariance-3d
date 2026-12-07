"""Export Forma-DFM-Tiny-v2 and dock3d_levjepa16 to CleanJepa v0.3.1 (#98) safetensors format,
plus generate reference inputs and exact fp32 PyTorch reference outputs for pure-Rust verification.

Usage:
  .venv/bin/python export_models.py
"""

from __future__ import annotations

import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import save_file

MOVE3_DIR = Path(__file__).resolve().parent
EXP_DIR = MOVE3_DIR.parent
COLAB_DIR = EXP_DIR / "colab_scale_exp4"
for _p in (str(EXP_DIR), str(COLAB_DIR), str(EXP_DIR / "CleanJepa")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cleanjepa.accel import IMAGENET_MEAN, IMAGENET_STD
from cleanjepa.checkpoint import CHECKPOINT_FORMAT, export_world_model_safetensors
from cleanjepa.models import ViTEncoder
from exp7b_equivariance_showdown import build_vit_tiny_p8_wm, norm_u8_chw
from exp8_rung3_adapt_and_repair import DFM_CHECKS, LinearProbeBank
from presets import MODEL_PRESETS
from scale_trainer import build_scaled_world_model

FORMA_JEPA_BIN = Path("/tmp/forma-jepa-v2-snapshot")
DFM_CKPT = (
    EXP_DIR
    / "results/track1_tomo_distill_cascade/checkpoints/forma_dfm_tiny_v2_frozen_dino.pt"
)
DFM_PROBES = (
    EXP_DIR
    / "results/track1_tomo_distill_cascade/checkpoints/forma_dfm_tiny_v2_probes.npz"
)
DOCK3D_CKPT = COLAB_DIR / "colab_t4_1m_run/checkpoints/dock3d_levjepa16.pt"
REAL_MESHES_DIR = EXP_DIR / "data/real_meshes_pool"

# 8 diverse real unseen meshes from real_meshes_pool/ (mix of GLB and STL, printable and non-printable)
REF_MESH_NAMES = [
    "01_steel_flange.glb",
    "02_titanium_bolt.glb",
    "03_copper_loft_duct.glb",
    "04_terracotta_mug.glb",
    "arched_bridge.glb",
    "cube_40mm.stl",
    "l_bracket.glb",
    "pipe_tee.glb",
]


def _export_via_cleanjepa_v031(
    state_dict: dict[str, torch.Tensor],
    args: dict[str, Any],
    provenance: dict[str, Any],
    arch_meta: dict[str, Any],
    out_dir: Path,
) -> dict[str, Any]:
    """Use CleanJepa v0.3.1's `export_world_model_safetensors` directly, then enrich config.json
    with flat top-level architecture metadata for zero-Python Rust/C++/WASM loaders."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tf:
        tmp_pt = Path(tf.name)
    try:
        payload = {
            "format": CHECKPOINT_FORMAT,
            "model": {k: v.detach().cpu().contiguous() for k, v in state_dict.items()},
            "args": args,
            "action_stats": None,
            "provenance": provenance,
            "args_resolved": True,
            "pixel_norm": "imagenet",
        }
        torch.save(payload, tmp_pt)
        # Call CleanJepa v0.3.1 #98 official exporter!
        export_world_model_safetensors(tmp_pt, out_dir)
    finally:
        tmp_pt.unlink(missing_ok=True)

    # Read CleanJepa's config.json and merge flat top-level architecture fields
    cfg_path = out_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg.update(arch_meta)
    cfg["imagenet_mean"] = list(IMAGENET_MEAN)
    cfg["imagenet_std"] = list(IMAGENET_STD)
    cfg["layernorm_eps"] = 1e-5
    cfg["gelu_approximate"] = "none"
    cfg_path.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return cfg


def export_forma_dfm_tiny_v2() -> tuple[torch.nn.Module, LinearProbeBank, Path]:
    print("==> Exporting Forma-DFM-Tiny-v2 to CleanJepa v0.3.1 safetensors...")
    ckpt = torch.load(DFM_CKPT, map_location="cpu", weights_only=False)
    state_dict = ckpt["state_dict"]

    # Sanity-check loading into CleanJepa ViT-Tiny-p8 world model
    wm = build_vit_tiny_p8_wm(action_dim=6, seed=42)
    wm.load_state_dict(state_dict, strict=True)
    wm.eval()

    args = {
        "arch": "jepa",
        "encoder": "vit",
        "img_size": int(ckpt.get("img_size", 128)),
        "patch_size": int(ckpt.get("patch_size", 8)),
        "embed_dim": 192,
        "enc_depth": 8,
        "enc_heads": 6,
        "mlp_ratio": 4.0,
        "pred_depth": 4,
        "pred_heads": 6,
        "history_size": 3,
        "rep": "cls",
        "head": "direct",
        "slice_mode": str(ckpt.get("slice_mode", "tomo12")),
    }
    provenance = {
        "model_name": "Forma-DFM-Tiny-v2",
        "source_checkpoint": str(DFM_CKPT.name),
        "teacher": str(ckpt.get("teacher", "frozen_dinov2_vits14")),
        "distill_steps": int(ckpt.get("distill_steps", 800)),
        "distill_batch": int(ckpt.get("distill_batch", 48)),
        "slice_mode": str(ckpt.get("slice_mode", "tomo12")),
        "exporter": "cleanjepa.checkpoint.export_world_model_safetensors (v0.3.1 #98)",
    }
    arch_meta = {
        "model_name": "Forma-DFM-Tiny-v2",
        "img_size": 128,
        "patch_size": 8,
        "in_chans": 3,
        "embed_dim": 192,
        "depth": 8,
        "num_heads": 6,
        "mlp_ratio": 4.0,
        "use_cls_token": True,
        "num_views": 4,
        "pooling": "cls_mean_max",
        "has_probes": True,
    }

    out_dir = MOVE3_DIR / "forma_dfm_tiny_v2"
    cfg = _export_via_cleanjepa_v031(state_dict, args, provenance, arch_meta, out_dir)

    # Export standardized linear probes as probes.safetensors + probes_meta.json
    bank = LinearProbeBank.load(DFM_PROBES)
    check_names = [name for name, _ in DFM_CHECKS]
    w_mat = np.stack([bank.weights[name][0].astype(np.float32) for name in check_names], axis=0)  # (6, 2304)
    b_vec = np.array([bank.weights[name][1] for name in check_names], dtype=np.float32)  # (6,)
    mu_vec = bank.mu.reshape(-1).astype(np.float32)  # (2304,)
    sd_vec = bank.sd.reshape(-1).astype(np.float32)  # (2304,)

    probe_tensors = {
        "mu": torch.from_numpy(mu_vec).contiguous(),
        "sd": torch.from_numpy(sd_vec).contiguous(),
        "weight": torch.from_numpy(w_mat).contiguous(),
        "bias": torch.from_numpy(b_vec).contiguous(),
    }
    save_file(
        probe_tensors,
        out_dir / "probes.safetensors",
        metadata={"format": "forma.dfm_probes/v1", "model": "Forma-DFM-Tiny-v2"},
    )
    probes_meta = {
        "format": "forma.dfm_probes/v1",
        "source_file": str(DFM_PROBES.name),
        "feature_dim": int(mu_vec.shape[0]),
        "num_views": 4,
        "per_view_dim": 576,
        "pooling": "cls_mean_max",
        "logit_clip": [-30.0, 30.0],
        "pass_threshold": 0.5,
        "primary_check": "printable",
        "checks": check_names,
    }
    (out_dir / "probes_meta.json").write_text(
        json.dumps(probes_meta, indent=2) + "\n", encoding="utf-8"
    )

    st_bytes = (out_dir / "model.safetensors").stat().st_size
    pr_bytes = (out_dir / "probes.safetensors").stat().st_size
    print(
        f"  OK: {out_dir}/model.safetensors ({st_bytes / 1e6:.2f} MB, {len(cfg['tensors'])} tensors)"
        f" + probes.safetensors ({pr_bytes / 1e3:.1f} KB)"
    )
    return wm, bank, out_dir


def export_dock3d_levjepa16() -> tuple[torch.nn.Module, Path]:
    print("==> Exporting dock3d_levjepa16 to CleanJepa v0.3.1 safetensors...")
    ckpt = torch.load(DOCK3D_CKPT, map_location="cpu", weights_only=False)
    state_dict = ckpt["state_dict"]
    mp_dict = ckpt["model_preset"]

    mp = MODEL_PRESETS["vit-tiny"]
    wm = build_scaled_world_model(
        mp=mp,
        action_dim=int(ckpt["action_dim"]),
        history_size=int(ckpt["history_size"]),
    )
    wm.load_state_dict(state_dict, strict=True)
    wm.eval()

    args = {
        "arch": "jepa",
        "encoder": "vit",
        "env": str(ckpt.get("env", "dock3d")),
        "img_size": int(mp_dict["img_size"]),
        "patch_size": int(mp_dict["patch_size"]),
        "embed_dim": int(mp_dict["embed_dim"]),
        "enc_depth": int(mp_dict["enc_depth"]),
        "enc_heads": int(mp_dict["enc_heads"]),
        "mlp_ratio": float(mp_dict.get("mlp_ratio", 4.0)),
        "pred_depth": int(mp_dict["pred_depth"]),
        "pred_heads": int(mp_dict["pred_heads"]),
        "history_size": int(ckpt["history_size"]),
        "action_dim": int(ckpt["action_dim"]),
        "rep": "cls",
        "head": "direct",
    }
    meta = ckpt.get("meta", {})
    provenance = {
        "model_name": "dock3d_levjepa16",
        "source_checkpoint": str(DOCK3D_CKPT.name),
        "env": str(ckpt.get("env", "dock3d")),
        "step": int(ckpt.get("step", 2000)),
        "fresh_frames_seen": int(meta.get("fresh_frames_seen", 0)),
        "exporter": "cleanjepa.checkpoint.export_world_model_safetensors (v0.3.1 #98)",
    }
    arch_meta = {
        "model_name": "dock3d_levjepa16",
        "img_size": int(mp_dict["img_size"]),
        "patch_size": int(mp_dict["patch_size"]),
        "in_chans": 3,
        "embed_dim": int(mp_dict["embed_dim"]),
        "depth": int(mp_dict["enc_depth"]),
        "num_heads": int(mp_dict["enc_heads"]),
        "mlp_ratio": float(mp_dict.get("mlp_ratio", 4.0)),
        "use_cls_token": True,
        "num_views": 1,
        "pooling": "cls_mean_max",
        "has_probes": False,
    }

    out_dir = MOVE3_DIR / "dock3d_levjepa16"
    cfg = _export_via_cleanjepa_v031(state_dict, args, provenance, arch_meta, out_dir)
    st_bytes = (out_dir / "model.safetensors").stat().st_size
    print(
        f"  OK: {out_dir}/model.safetensors ({st_bytes / 1e6:.2f} MB, {len(cfg['tensors'])} tensors)"
    )
    return wm, out_dir


def generate_dfm_reference(
    wm: torch.nn.Module,
    bank: LinearProbeBank,
    out_dir: Path,
) -> dict[str, Any]:
    print("==> Rendering 8 real unseen meshes (4-View tomo12 NDT Quartets, 128px) via forma-jepa...")
    with tempfile.TemporaryDirectory(prefix="move3_dfm_ref_") as tmp:
        tmp_path = Path(tmp)
        mesh_stage = tmp_path / "meshes"
        mesh_stage.mkdir()
        for name in REF_MESH_NAMES:
            src = REAL_MESHES_DIR / name
            if not src.exists():
                raise FileNotFoundError(f"Missing real mesh: {src}")
            os.symlink(src, mesh_stage / name)

        audit_out = tmp_path / "audit_out"
        proc = subprocess.run(
            [
                str(FORMA_JEPA_BIN),
                "audit-meshes-v2",
                "--mesh-dir",
                str(mesh_stage),
                "--size",
                "128",
                "--orient-set",
                "4",
                "--scales",
                "62",
                "--slice-mode",
                "tomo12",
                "--out",
                str(audit_out),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        manifest = json.loads((audit_out / "manifest.json").read_text(encoding="utf-8"))
        entries = manifest["entries"]
        n_cfg = int(manifest["num_configs"])
        px_all = np.fromfile(audit_out / "pixels.bin", dtype=np.uint8).reshape(
            n_cfg, 4, 128, 128, 3
        )

        # Pick the upright_0 orientation for each of the 8 meshes (8 meshes x 4 views = 32 frames)
        sel_indices = []
        sel_entries = []
        for idx, entry in enumerate(entries):
            if entry["orientation"] == "upright_0":
                sel_indices.append(idx)
                sel_entries.append(entry)
        assert len(sel_indices) == len(REF_MESH_NAMES), f"Expected 8 upright_0 entries, got {len(sel_indices)}"

        px_sel = np.ascontiguousarray(px_all[sel_indices])  # (8, 4, 128, 128, 3) uint8
        inputs_path = out_dir / "reference_inputs.bin"
        px_sel.tofile(inputs_path)

    # Exact fp32 PyTorch CPU inference + CPU latency benchmark
    device = torch.device("cpu")
    enc = wm.encoder.eval().to(device)
    check_names = [name for name, _ in DFM_CHECKS]

    sample_results = []
    latencies_ms = []

    with torch.inference_mode():
        # Warmup 3 iterations
        x_warm = norm_u8_chw(px_sel[0], device)
        for _ in range(3):
            _ = enc(x_warm, return_tokens="all", pool=1)

        for i, entry in enumerate(sel_entries):
            t0 = time.perf_counter()
            x = norm_u8_chw(px_sel[i], device)  # (4, 3, 128, 128)
            all_tok = enc(x, return_tokens="all", pool=1)  # (4, 257, 192)
            cls_tok = all_tok[:, 0]  # (4, 192)
            patches = all_tok[:, 1:]  # (4, 256, 192)
            pmm = torch.cat(
                [cls_tok, patches.mean(dim=1), patches.max(dim=1).values], dim=-1
            )  # (4, 576)
            feat = pmm.float().cpu().numpy().reshape(1, -1)  # (1, 2304)
            probs_dict = bank.predict_all(feat)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(dt_ms)

            probs = {k: float(probs_dict[k][0]) for k in check_names}
            verdict = "PASS" if probs["printable"] >= 0.5 else "FAIL"
            sample_results.append(
                {
                    "id": entry["filename"],
                    "orientation": entry["orientation"],
                    "scale_mm": float(entry["scale_mm"]),
                    "exact_printable": bool(entry["printable"]),
                    "exact_audit_ms": float(entry["audit_ms"]),
                    "pytorch_cpu_ms": round(dt_ms, 3),
                    "cls_tokens": cls_tok.float().cpu().numpy().tolist(),  # (4, 192)
                    "pooled_pmm": feat[0].tolist(),  # (2304,)
                    "probs": probs,
                    "verdict": verdict,
                }
            )

    # Extra 20-iter steady-state PyTorch CPU latency benchmark on mesh 0
    steady_times = []
    with torch.inference_mode():
        for _ in range(20):
            t0 = time.perf_counter()
            x = norm_u8_chw(px_sel[0], device)
            all_tok = enc(x, return_tokens="all", pool=1)
            cls_tok = all_tok[:, 0]
            patches = all_tok[:, 1:]
            pmm = torch.cat([cls_tok, patches.mean(dim=1), patches.max(dim=1).values], dim=-1)
            feat = pmm.float().cpu().numpy().reshape(1, -1)
            _ = bank.predict_all(feat)
            steady_times.append((time.perf_counter() - t0) * 1000.0)

    ref_payload = {
        "model_name": "Forma-DFM-Tiny-v2",
        "num_samples": len(sample_results),
        "views_per_sample": 4,
        "img_size": 128,
        "channels": 3,
        "input_dtype": "uint8",
        "input_layout": "N,V,H,W,C",
        "checks": check_names,
        "pytorch_version": torch.__version__,
        "pytorch_num_threads": torch.get_num_threads(),
        "pytorch_cpu_steady_median_ms": round(float(statistics.median(steady_times)), 3),
        "pytorch_cpu_steady_mean_ms": round(float(statistics.mean(steady_times)), 3),
        "pytorch_cpu_steady_p95_ms": round(float(np.percentile(steady_times, 95)), 3),
        "samples": sample_results,
    }
    ref_path = out_dir / "pytorch_reference.json"
    ref_path.write_text(json.dumps(ref_payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"  OK: 8 real meshes (32 views) saved to {inputs_path.name} + {ref_path.name} "
        f"(PyTorch CPU steady median: {ref_payload['pytorch_cpu_steady_median_ms']:.2f} ms/part)"
    )
    return ref_payload


def generate_dock3d_reference(wm: torch.nn.Module, out_dir: Path) -> dict[str, Any]:
    print("==> Rendering 4 dock3d frames (128px) via forma-jepa...")
    with tempfile.TemporaryDirectory(prefix="move3_dock3d_ref_") as tmp:
        tmp_path = Path(tmp)
        proc = subprocess.run(
            [
                str(FORMA_JEPA_BIN),
                "generate",
                "--env",
                "dock3d",
                "--episodes",
                "2",
                "--steps",
                "2",
                "--size",
                "128",
                "--seed",
                "20260405",
                "--out",
                str(tmp_path),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        _ = json.loads(proc.stdout)
        px = np.fromfile(tmp_path / "pixels.bin", dtype=np.uint8).reshape(4, 1, 128, 128, 3)
        inputs_path = out_dir / "reference_inputs.bin"
        np.ascontiguousarray(px).tofile(inputs_path)

    device = torch.device("cpu")
    enc = wm.encoder.eval().to(device)

    sample_results = []
    with torch.inference_mode():
        x_warm = norm_u8_chw(px[0], device)
        for _ in range(3):
            _ = enc(x_warm, return_tokens="all", pool=1)

        for i in range(4):
            t0 = time.perf_counter()
            x = norm_u8_chw(px[i], device)  # (1, 3, 128, 128)
            all_tok = enc(x, return_tokens="all", pool=1)  # (1, 65, 192)
            cls_tok = all_tok[:, 0]  # (1, 192)
            patches = all_tok[:, 1:]  # (1, 64, 192)
            pmm = torch.cat(
                [cls_tok, patches.mean(dim=1), patches.max(dim=1).values], dim=-1
            )  # (1, 576)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            sample_results.append(
                {
                    "id": f"dock3d_frame_{i}",
                    "pytorch_cpu_ms": round(dt_ms, 3),
                    "cls_tokens": cls_tok.float().cpu().numpy().tolist(),  # (1, 192)
                    "pooled_pmm": pmm.float().cpu().numpy().reshape(-1).tolist(),  # (576,)
                }
            )

    steady_times = []
    with torch.inference_mode():
        for _ in range(20):
            t0 = time.perf_counter()
            x = norm_u8_chw(px[0], device)
            all_tok = enc(x, return_tokens="all", pool=1)
            cls_tok = all_tok[:, 0]
            patches = all_tok[:, 1:]
            _ = torch.cat([cls_tok, patches.mean(dim=1), patches.max(dim=1).values], dim=-1)
            steady_times.append((time.perf_counter() - t0) * 1000.0)

    ref_payload = {
        "model_name": "dock3d_levjepa16",
        "num_samples": 4,
        "views_per_sample": 1,
        "img_size": 128,
        "channels": 3,
        "input_dtype": "uint8",
        "input_layout": "N,V,H,W,C",
        "pytorch_version": torch.__version__,
        "pytorch_num_threads": torch.get_num_threads(),
        "pytorch_cpu_steady_median_ms": round(float(statistics.median(steady_times)), 3),
        "pytorch_cpu_steady_mean_ms": round(float(statistics.mean(steady_times)), 3),
        "pytorch_cpu_steady_p95_ms": round(float(np.percentile(steady_times, 95)), 3),
        "samples": sample_results,
    }
    ref_path = out_dir / "pytorch_reference.json"
    ref_path.write_text(json.dumps(ref_payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"  OK: 4 dock3d frames saved to {inputs_path.name} + {ref_path.name} "
        f"(PyTorch CPU steady median: {ref_payload['pytorch_cpu_steady_median_ms']:.2f} ms/frame)"
    )
    return ref_payload


def main() -> None:
    wm_dfm, bank_dfm, dfm_dir = export_forma_dfm_tiny_v2()
    wm_dock, dock_dir = export_dock3d_levjepa16()
    generate_dfm_reference(wm_dfm, bank_dfm, dfm_dir)
    generate_dock3d_reference(wm_dock, dock_dir)
    print("==> All CleanJepa v0.3.1 safetensors exports & PyTorch references completed.")


if __name__ == "__main__":
    main()
