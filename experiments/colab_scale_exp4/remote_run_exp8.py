"""Experiment 8 (Rung 3) Colab T4 GPU Runner:
Forma-Adapted DINOv2-JEPA + <2 ms Distilled Forma-DFM-Tiny +
Autonomous 12-Pose Real-STL Orientation & Closed-Loop CAD Auto-Repair.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

t0 = time.perf_counter()
out_dir = Path("/content/exp8_t4_run")
out_dir.mkdir(parents=True, exist_ok=True)
bin_path = "/content/forma/target/release/forma-jepa"
exp_dir = Path("/content/forma/experiments/cleanjepa")
model_b_ckpt = Path("/content/model_b_morph_patch.pt")
bundled_meshes = exp_dir / "data" / "real_meshes_pool"
real_pool = Path("/content/real_meshes_pool_v2")
if real_pool.exists():
    shutil.rmtree(real_pool)
shutil.copytree(bundled_meshes, real_pool, ignore=shutil.ignore_patterns(".*"))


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
    """Exact same 5-source real-STL fetcher used in Experiment 7b for apples-to-apples parity."""
    skip_sub = (
        "empty", "bad", "corrupt", "open", "soup", "2d", "flat", "invalid",
        "broken", "nonmanifold", "degenerate", "plane", "quad", "line", "point",
        "bed", "platform", "buildplate", "extruder", "nozzle",
    )
    added: list[str] = []
    url = f"https://api.github.com/repos/{repo}/contents/{subpath}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "forma-jepa-exp8"})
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
            if safe_name not in expected_names or target.exists():
                continue
            try:
                dl_req = urllib.request.Request(it["download_url"], headers={"User-Agent": "forma-jepa-exp8"})
                with urllib.request.urlopen(dl_req, timeout=10) as r:
                    data = r.read()
                if len(data) >= 500:
                    target.write_bytes(data)
                    added.append(safe_name)
            except Exception as exc:
                print(f"[exp8] Skipped {repo}/{name}: {exc}", flush=True)
    except Exception as exc:
        print(f"[exp8] Repo listing failed for {repo}/{subpath}: {exc}", flush=True)
    return added


if not model_b_ckpt.exists():
    raise FileNotFoundError(f"Missing uploaded Exp 7b checkpoint: {model_b_ckpt}")

run(["nvidia-smi", "--query-gpu=name,memory.total,utilization.gpu", "--format=csv,noheader"])

# Exact same 5-source real-STL pool as Experiment 7b (~88 unique real meshes)
reference_path = exp_dir / "results/exp7b_equivariance_showdown/real_stl_audit_v2/manifest.json"
expected_names = {e["filename"] for e in json.loads(reference_path.read_text())["entries"]}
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
    print(f"[exp8] Fetched {len(got):2d} meshes from {repo}/{subpath}", flush=True)

actual_names = {p.name for p in real_pool.iterdir() if p.is_file()}
if actual_names != expected_names:
    raise RuntimeError(f"Mesh cohort mismatch: missing={expected_names-actual_names}, extra={actual_names-expected_names}")
sources_summary["sha256"] = {name: hashlib.sha256((real_pool / name).read_bytes()).hexdigest() for name in sorted(actual_names)}
total_files = len(actual_names)
sources_summary["total_files_downloaded"] = total_files
(out_dir / "mesh_sources.json").write_text(json.dumps(sources_summary, indent=2))
print(f"[exp8] Total real unseen mesh pool ready: {total_files} files", flush=True)

try:
    import timm  # noqa: F401
except ImportError:
    run([sys.executable, "-m", "pip", "install", "-q", "timm"])

run([
    sys.executable, "-u", str(exp_dir / "exp8_rung3_adapt_and_repair.py"),
    "--forma-jepa-bin", bin_path,
    "--real-mesh-dir", str(real_pool),
    "--model-b-ckpt", str(model_b_ckpt),
    "--out-dir", str(out_dir),
    "--keep-real-views",
    "--adapt-steps", "450",
    "--adapt-batch", "32",
    "--adapt-render-size", "168",
    "--distill-steps", "600",
    "--distill-batch", "48",
    "--probe-tr-eps", "2000",
    "--probe-id-eps", "500",
    "--repair-parts", "35",
    "--repair-iters", "5",
    "--repair-cands", "12",
    "--n-boot", "500",
    "--seed", "42",
])

runner_dir = exp_dir / "colab_scale_exp4"
run([sys.executable, str(runner_dir / "bench_exp8_single_part.py"), "--run-dir", str(out_dir)])
run([sys.executable, str(runner_dir / "eval_exp8_wall_resolution.py"), "--run-dir", str(out_dir),
     "--pixels", str(out_dir / "real_stl_audit_v2_224/pixels.bin")])

# Pack results (JSON + 3 PNGs + showcase heatmaps + manifests + mesh_sources)
run([
    "tar", "-czf", "/content/exp8_t4_results.tar.gz",
    "-C", str(out_dir),
    "exp8_rung3_results.json",
    "exp8_adapt_distill_benchmarks.png",
    "exp8_auto_orient_real_stl.png",
    "exp8_closed_loop_cad_repair.png",
    "single_part_latency.json",
    "thin_wall_resolution.json",
    "showcase_heatmaps",
    "real_stl_audit_v2_224/manifest.json",
    "real_stl_audit_12pose/manifest.json",
    "real_stl_audit_v2_224/states.bin",
    "real_stl_audit_12pose/states.bin",
    "mesh_sources.json",
    "rung3b_repair/repair_before_audit/heatmaps",
    "rung3b_repair/repair_after_forma_dfm_tiny/heatmaps",
    "rung3b_repair/repair_after_dinov2_forma_jepa/heatmaps",
    "rung3b_repair/repair_after_random_mutation/heatmaps",
    "rung3b_repair/repair_before_audit/meta.json",
    "rung3b_repair/repair_after_forma_dfm_tiny/meta.json",
    "rung3b_repair/repair_after_dinov2_forma_jepa/meta.json",
    "rung3b_repair/repair_after_random_mutation/meta.json",
])

# Pack trained Model C & Model D checkpoints
run([
    "tar", "-czf", "/content/exp8_t4_ckpts.tar.gz",
    "-C", str(out_dir),
    "checkpoints/forma_dfm_tiny_probes.npz",
    "checkpoints/dinov2_forma_jepa.pt",
    "checkpoints/forma_dfm_tiny_distilled.pt",
])

print(f"\n[remote_run_exp8] Completed Experiment 8 in {(time.perf_counter()-t0)/60:.1f} min!", flush=True)
