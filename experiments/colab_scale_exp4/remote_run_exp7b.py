"""Experiment 7b Colab T4 GPU Runner:
Action-Equivariance Law Causal Proof & Zero-Shot Real-STL DFM Showdown.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

t0 = time.perf_counter()
out_dir = Path("/content/exp7b_t4_run")
out_dir.mkdir(parents=True, exist_ok=True)
bin_path = "/content/forma/target/release/forma-jepa"
exp_dir = Path("/content/forma/experiments/cleanjepa")
bundled_meshes = exp_dir / "data" / "real_meshes_pool"
real_pool = Path("/content/real_meshes_pool_v2")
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


def fetch_github_dir_meshes(
    repo: str,
    subpath: str,
    prefix: str,
    dest_dir: Path,
    exts: tuple[str, ...] = (".stl", ".obj", ".glb"),
    max_files: int = 30,
    min_bytes: int = 1_000,
    max_bytes: int = 600_000,
) -> list[str]:
    """Fault-tolerant GitHub contents fetcher (1 API call per repo dir; raw downloads are unthrottled)."""
    skip_sub = (
        "empty", "bad", "corrupt", "open", "soup", "2d", "flat", "invalid",
        "broken", "nonmanifold", "degenerate", "plane", "quad", "line", "point",
        "bed", "platform", "buildplate", "extruder", "nozzle",
    )
    added: list[str] = []
    url = f"https://api.github.com/repos/{repo}/contents/{subpath}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "forma-jepa-exp7b"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            items = json.loads(resp.read().decode("utf-8"))
        if not isinstance(items, list):
            return added
        candidates = [
            it for it in items
            if it.get("type") == "file"
            and any(it.get("name", "").lower().endswith(e) for e in exts)
            and min_bytes <= int(it.get("size", 0)) <= max_bytes
            and it.get("download_url")
        ]
        # Deterministic order by filename
        candidates.sort(key=lambda x: x.get("name", "").lower())
        for it in candidates:
            if len(added) >= max_files:
                break
            name = it["name"]
            lname = name.lower()
            if any(s in lname for s in skip_sub):
                continue
            safe_name = f"{prefix}_{lname}".replace(" ", "_")
            target = dest_dir / safe_name
            if target.exists():
                continue
            try:
                dl_req = urllib.request.Request(it["download_url"], headers={"User-Agent": "forma-jepa-exp7b"})
                with urllib.request.urlopen(dl_req, timeout=10) as r:
                    data = r.read()
                if len(data) >= 500:
                    target.write_bytes(data)
                    added.append(safe_name)
            except Exception as exc:
                print(f"[exp7b] Skipped {repo}/{name}: {exc}", flush=True)
    except Exception as exc:
        print(f"[exp7b] Repo listing failed for {repo}/{subpath}: {exc}", flush=True)
    return added


run(["nvidia-smi", "--query-gpu=name,memory.total,utilization.gpu", "--format=csv,noheader"])

# Expand unseen real-world STL/OBJ/GLB corpus (target >= 60-100 unique valid real meshes)
sources_summary: dict[str, int] = {"bundled_forma_launch": len(list(real_pool.iterdir()))}
fetch_plan = [
    ("mikedh/trimesh", "models", "trimesh", (".stl", ".obj", ".glb"), 35),
    ("prusa3d/PrusaSlicer", "resources/shapes", "prusa_shape", (".stl",), 25),
    ("prusa3d/PrusaSlicer", "tests/data", "prusa_test", (".stl", ".obj"), 20),
    ("Ultimaker/Cura", "resources/meshes", "cura", (".stl", ".obj"), 12),
    ("alecjacobson/common-3d-test-models", "data", "common3d", (".obj", ".stl"), 25),
    ("openscad/openscad", "testdata/scad/misc", "openscad", (".stl",), 10),
]

for repo, subpath, prefix, exts, cap in fetch_plan:
    got = fetch_github_dir_meshes(repo, subpath, prefix, real_pool, exts=exts, max_files=cap)
    sources_summary[f"{repo}:{subpath}"] = len(got)
    print(f"[exp7b] Fetched {len(got):2d} meshes from {repo}/{subpath}", flush=True)

total_files = len([p for p in real_pool.iterdir() if p.is_file()])
sources_summary["total_files_downloaded"] = total_files
(out_dir / "mesh_sources.json").write_text(json.dumps(sources_summary, indent=2))
print(f"[exp7b] Total real unseen mesh pool ready: {total_files} files ({sources_summary})", flush=True)

# Ensure timm is available as backup for DINOv2 if needed (torch.hub works natively with torch)
try:
    import timm  # noqa: F401
except ImportError:
    run([sys.executable, "-m", "pip", "install", "-q", "timm"])

# Execute full controlled causal showdown:
#   - Model A (Static Orbit): 1,000 steps x B=48 x T=4 = 192,000 fresh 128x128 frames
#   - Model B (4D Morph + Spatial Patch JEPA): 1,000 steps x B=48 x T=4 = 192,000 fresh 128x128 frames
#   - Untrained ViT-p8 + Frozen DINOv2-Small + Raw Pixel/Edge on 4-View NDT Quartet
#   - 2,000 procedural train / 500 ID test / all real unseen meshes x 2 scales x 4 orientations
run([
    sys.executable, "-u", str(exp_dir / "exp7b_equivariance_showdown.py"),
    "--forma-jepa-bin", bin_path,
    "--real-mesh-dir", str(real_pool),
    "--out-dir", str(out_dir),
    "--steps", "1000",
    "--batch-size", "48",
    "--eval-every", "200",
    "--probe-tr-eps", "2000",
    "--probe-id-eps", "500",
    "--chunk-episodes", "160",
    "--n-boot", "500",
    "--seed", "42",
])

# Pack results (JSON + 3 PNGs + real_stl manifest + mesh_sources)
run([
    "tar", "-czf", "/content/exp7b_t4_results.tar.gz",
    "-C", str(out_dir),
    "exp7b_equivariance_showdown.json",
    "exp7b_ndt_quartet_preview.png",
    "exp7b_causal_equivariance_law.png",
    "exp7b_real_stl_showdown_gallery.png",
    "real_stl_audit_v2/manifest.json",
    "mesh_sources.json",
])

# Pack trained Model A & Model B checkpoints
run([
    "tar", "-czf", "/content/exp7b_t4_ckpts.tar.gz",
    "-C", str(out_dir),
    "checkpoints/model_a_static_orbit.pt",
    "checkpoints/model_b_morph_patch.pt",
])

print(f"\n[remote_run_exp7b] Completed Experiment 7b in {(time.perf_counter()-t0)/60:.1f} min!", flush=True)
