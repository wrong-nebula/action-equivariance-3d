"""Experiment 7 Colab GPU Runner: Multi-Family 3D CAD LeVJEPA 1.6 + Zero-Shot Real-STL `forma-print` DFM Screening."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

t0 = time.perf_counter()
out_dir = Path("/content/exp7_t4_run")
out_dir.mkdir(parents=True, exist_ok=True)
bin_path = "/content/forma/target/release/forma-jepa"
exp_dir = Path("/content/forma/experiments/cleanjepa")
bundled_meshes = exp_dir / "data" / "real_meshes_pool"
real_pool = Path("/content/real_meshes_pool")
if real_pool.exists():
    shutil.rmtree(real_pool)
shutil.copytree(bundled_meshes, real_pool)


def run(args: list[str]) -> None:
    print("\n$", " ".join(args), flush=True)
    p = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert p.stdout is not None
    for line in p.stdout:
        print(line, end="", flush=True)
    rc = p.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed ({rc}): {' '.join(args)}")


def fetch_extra_public_stls(dest_dir: Path, max_files: int = 12) -> int:
    """Best-effort fetch of small real-world public .stl meshes from mikedh/trimesh for an even broader OOD test set."""
    added = 0
    try:
        req = urllib.request.Request(
            "https://api.github.com/repos/mikedh/trimesh/contents/models",
            headers={"User-Agent": "forma-jepa-exp7"},
        )
        with urllib.request.urlopen(req, timeout=8) as resp:
            items = json.loads(resp.read().decode("utf-8"))
        # Prefer mechanical/solid .stl files between 1 KB and 600 KB
        candidates = [
            it for it in items
            if it.get("type") == "file"
            and it.get("name", "").lower().endswith(".stl")
            and 1_000 <= int(it.get("size", 0)) <= 600_000
            and it.get("download_url")
        ]
        # Skip known deliberately broken/empty test meshes
        skip_sub = ("empty", "bad", "corrupt", "open", "soup", "2d", "flat")
        for it in candidates:
            if added >= max_files:
                break
            name = it["name"]
            if any(s in name.lower() for s in skip_sub):
                continue
            target = dest_dir / f"trimesh_{name.lower()}"
            try:
                dl_req = urllib.request.Request(it["download_url"], headers={"User-Agent": "forma-jepa-exp7"})
                with urllib.request.urlopen(dl_req, timeout=8) as r:
                    data = r.read()
                if len(data) >= 500:
                    target.write_bytes(data)
                    added += 1
            except Exception as exc:
                print(f"[exp7] Skipped {name}: {exc}", flush=True)
    except Exception as exc:
        print(f"[exp7] Extra public STL fetch skipped (using bundled 20 real meshes): {exc}", flush=True)
    return added


run(["nvidia-smi", "--query-gpu=name,memory.total,utilization.gpu", "--format=csv,noheader"])
n_bundled = len(list(real_pool.iterdir()))
n_extra = fetch_extra_public_stls(real_pool, max_files=12)
print(f"[exp7] Real unseen mesh pool ready: {n_bundled} bundled Forma/launch meshes + {n_extra} public trimesh STLs = {n_bundled + n_extra} real meshes!", flush=True)

# 1,600 steps x B=64 x T=4 = 409,600 fresh 128x128 7-family CAD orbit frames (~10-12 min on T4)
run([
    sys.executable, "-u", str(exp_dir / "exp7_multifam_dfm.py"),
    "--forma-jepa-bin", bin_path,
    "--real-mesh-dir", str(real_pool),
    "--out-dir", str(out_dir),
    "--steps", "1600",
    "--batch-size", "64",
    "--eval-every", "200",
    "--model", "vit-tiny",
    "--probe-tr-eps", "2000",
    "--probe-id-eps", "500",
    "--seed", "42",
])

# Pack JSON + PNGs + real_stl manifest
run([
    "tar", "-czf", "/content/exp7_t4_results.tar.gz",
    "-C", str(out_dir),
    "exp7_multifam_dfm.json",
    "exp7_multifam_dfm_benchmarks.png",
    "exp7_real_stl_gallery.png",
    "real_stl_audit/manifest.json",
])

# Pack trained 7-family DFM LeVJEPA 1.6 checkpoint (~30 MB)
run([
    "tar", "-czf", "/content/exp7_t4_ckpt.tar.gz",
    "-C", str(out_dir),
    "checkpoints/multifam_dfm_levjepa16.pt",
])

print(f"\n[remote_run_exp7] Completed Experiment 7 in {(time.perf_counter()-t0)/60:.1f} min!", flush=True)
