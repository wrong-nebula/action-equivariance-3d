"""Colab T4 High-RAM Runner for Track 1 (tomo12 + Direct Frozen-DINOv2 Distillation
+ Hybrid 24-Pose Cascade) AND Track 3 (dock3d 1.024M Forma-JEPA vs Frozen DINOv2-Small).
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
out_dir = Path("/content/track1_t4_run")
out_dir.mkdir(parents=True, exist_ok=True)
bin_path = "/content/forma/target/release/forma-jepa"
exp_dir = Path("/content/forma/experiments/cleanjepa")
model_b_ckpt = Path("/content/model_b_morph_patch.pt")
dock3d_ckpt = Path("/content/dock3d_levjepa16.pt")
bundled_meshes = exp_dir / "data" / "real_meshes_pool"
real_pool = Path("/content/real_meshes_pool_track1")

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
    expected_names: set[str] | None,
    exts: tuple[str, ...] = (".stl", ".obj", ".glb"),
    max_files: int = 35,
    min_bytes: int = 1_000,
    max_bytes: int = 600_000,
) -> list[str]:
    """Exact same 5-source real-STL fetcher used in Exp 7b / Exp 8 for apples-to-apples parity."""
    skip_sub = (
        "empty", "bad", "corrupt", "open", "soup", "2d", "flat", "invalid",
        "broken", "nonmanifold", "degenerate", "plane", "quad", "line", "point",
        "bed", "platform", "buildplate", "extruder", "nozzle",
    )
    added: list[str] = []
    url = f"https://api.github.com/repos/{repo}/contents/{subpath}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "forma-jepa-track1"})
        with urllib.request.urlopen(req, timeout=12) as resp:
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
            if expected_names is not None and safe_name not in expected_names:
                continue
            if target.exists():
                continue
            try:
                dl_req = urllib.request.Request(it["download_url"], headers={"User-Agent": "forma-jepa-track1"})
                with urllib.request.urlopen(dl_req, timeout=12) as r:
                    data = r.read()
                if len(data) >= 500:
                    target.write_bytes(data)
                    added.append(safe_name)
            except Exception as exc:
                print(f"[track1] Skipped {repo}/{name}: {exc}", flush=True)
    except Exception as exc:
        print(f"[track1] Repo listing failed for {repo}/{subpath}: {exc}", flush=True)
    return added


for ck in (model_b_ckpt, dock3d_ckpt):
    if not ck.exists():
        raise FileNotFoundError(f"Missing uploaded checkpoint: {ck}")

run(["nvidia-smi", "--query-gpu=name,memory.total,utilization.gpu", "--format=csv,noheader"])

# Match exact 88-mesh cohort from Exp 7b/8 if reference manifest is bundled
reference_path = exp_dir / "results/exp7b_equivariance_showdown/real_stl_audit_v2/manifest.json"
expected_names: set[str] | None = None
if reference_path.exists():
    expected_names = {e["filename"] for e in json.loads(reference_path.read_text())["entries"]}
    print(f"[track1] Locked expected cohort of {len(expected_names)} real unseen meshes from Exp 7b manifest", flush=True)

sources_summary: dict[str, object] = {"bundled_forma_launch": len(list(real_pool.iterdir()))}
fetch_plan = [
    ("mikedh/trimesh", "models", "trimesh", (".stl", ".obj", ".glb"), 35),
    ("prusa3d/PrusaSlicer", "resources/shapes", "prusa_shape", (".stl",), 25),
    ("prusa3d/PrusaSlicer", "tests/data", "prusa_test", (".stl", ".obj"), 20),
    ("Ultimaker/Cura", "resources/meshes", "cura", (".stl", ".obj"), 12),
    ("alecjacobson/common-3d-test-models", "data", "common3d", (".obj", ".stl"), 25),
    ("openscad/openscad", "testdata/scad/misc", "openscad", (".stl",), 10),
]
for repo, subpath, prefix, exts, cap in fetch_plan:
    got = fetch_github_dir_meshes(repo, subpath, prefix, real_pool, expected_names, exts=exts, max_files=cap)
    sources_summary[f"{repo}:{subpath}"] = len(got)
    print(f"[track1] Fetched {len(got):2d} meshes from {repo}/{subpath}", flush=True)

actual_names = {p.name for p in real_pool.iterdir() if p.is_file()}
if expected_names is not None and actual_names != expected_names:
    print(
        f"[track1] WARNING cohort diff: missing={len(expected_names - actual_names)}, extra={len(actual_names - expected_names)}",
        flush=True,
    )
sources_summary["sha256"] = {name: hashlib.sha256((real_pool / name).read_bytes()).hexdigest() for name in sorted(actual_names)}
sources_summary["total_files_downloaded"] = len(actual_names)
(out_dir / "mesh_sources.json").write_text(json.dumps(sources_summary, indent=2))
print(f"[track1] Total real unseen mesh pool ready: {len(actual_names)} files", flush=True)

try:
    import timm  # noqa: F401
except ImportError:
    run([sys.executable, "-m", "pip", "install", "-q", "timm"])

run([
    sys.executable, "-u", str(exp_dir / "track1_tomo_distill_cascade.py"),
    "--forma-jepa-bin", bin_path,
    "--real-mesh-dir", str(real_pool),
    "--model-b-ckpt", str(model_b_ckpt),
    "--dock3d-ckpt", str(dock3d_ckpt),
    "--out-dir", str(out_dir),
    "--distill-steps", "800",
    "--distill-batch", "48",
    "--probe-tr-eps", "2000",
    "--probe-id-eps", "500",
    "--dock-tr-eps", "120",
    "--dock-te-eps", "60",
    "--dock-steps", "20",
    "--n-boot", "500",
    "--seed", "42",
])

# Pack results (JSON + 3 PNGs + manifests + states + mesh_sources)
run([
    "tar", "-czf", "/content/track1_t4_results.tar.gz",
    "-C", str(out_dir),
    "track1_results.json",
    "track1_tomo12_preview.png",
    "track1_tomo_distill_cascade.png",
    "track3_dock3d_vs_dinov2.png",
    "mesh_sources.json",
    "real_audit_3height/manifest.json",
    "real_audit_3height/states.bin",
    "real_audit_tomo12/manifest.json",
    "real_audit_tomo12/states.bin",
    "real_audit_24pose_tomo12/manifest.json",
    "real_audit_24pose_tomo12/states.bin",
])

# Pack trained Forma-DFM-Tiny-v2 checkpoint + probe banks
run([
    "tar", "-czf", "/content/track1_t4_ckpts.tar.gz",
    "-C", str(out_dir),
    "checkpoints/forma_dfm_tiny_v2_frozen_dino.pt",
    "checkpoints/forma_dfm_tiny_v2_probes.npz",
    "checkpoints/dinov2_tomo12_probes.npz",
])

print(f"\n[remote_run_track1] Completed Track 1 + Track 3 in {(time.perf_counter() - t0) / 60:.1f} min!", flush=True)
