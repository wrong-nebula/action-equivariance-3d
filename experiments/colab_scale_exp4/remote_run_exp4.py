"""Training + 4-direction evaluation runner executed inside Colab GPU VM via `colab exec -f`."""
import subprocess
import sys
import time
from pathlib import Path

t0 = time.perf_counter()
out_dir = Path("/content/exp4_t4_run_v2")
out_dir.mkdir(parents=True, exist_ok=True)
bin_path = "/content/forma/target/release/forma-jepa"
pkg_dir = "/content/forma/experiments/cleanjepa/colab_scale_exp4"


def run(args: list[str]) -> None:
    print("\n$", " ".join(args), flush=True)
    p = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert p.stdout is not None
    for line in p.stdout:
        print(line, end="", flush=True)
    rc = p.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed ({rc}): {' '.join(args)}")


run(["nvidia-smi", "--query-gpu=name,memory.total,utilization.gpu", "--format=csv,noheader"])

# Scaled LeVJEPA 1.6 on T4 GPU:
# - ViT-Tiny 12-layer (7.91M params, 128x128, p=16 -> 64 patches, D=192)
# - drop_ratio=0.0 (preserves small 3D bores/pegs & avoids BatchNorm train/eval mismatch)
# - precision=fp32 (avoids fp16 GradScaler underflow with SIGReg + Muon on T4)
# - 800 steps x B=48 x T=4 = 153,600 fresh 128x128 3D frames per env (307,200 total, 0% repeat!)
run([
    sys.executable, "-u", f"{pkg_dir}/scale_trainer.py",
    "--preset", "t4-15m",
    "--env", "both",
    "--steps", "800",
    "--drop-ratio", "0.0",
    "--precision", "fp32",
    "--no-viewpoint-aug",
    "--eval-every", "200",
    "--eval-episodes", "100",
    "--out-dir", str(out_dir),
    "--forma-jepa-bin", bin_path,
])

# Evaluate all 4 directions on fresh held-out 128x128 episodes
run([
    sys.executable, "-u", f"{pkg_dir}/eval_4_directions.py",
    "--run-dir", str(out_dir),
    "--forma-jepa-bin", bin_path,
    "--precision", "fp32",
    "--eval-episodes", "140",
])

# Pack all JSONs, logs, and publication figures for fast colab download
run([
    "tar", "-czf", "/content/exp4_t4_results.tar.gz",
    "-C", str(out_dir),
    "train_manifest.json",
    "cad3d_train_summary.json",
    "dock3d_train_summary.json",
    "cad3d_train_log.jsonl",
    "dock3d_train_log.jsonl",
    "exp4_scale_4directions.json",
    "exp4_scale_4directions_summary.png",
])
print(f"\n[remote_run_exp4] Completed full GPU training + 4-direction eval in {(time.perf_counter()-t0)/60:.1f} min!", flush=True)
