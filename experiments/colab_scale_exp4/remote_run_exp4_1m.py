"""Extended 1.02M-fresh-frame GPU training + 4-direction evaluation on Colab T4."""
import subprocess
import sys
import time
from pathlib import Path

t0 = time.perf_counter()
out_dir = Path("/content/exp4_t4_1m_run")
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

# Extended 1.024M-fresh-frame LeVJEPA 1.6 run on T4:
# 2,000 steps x B=64 x T=4 = 512,000 fresh 128x128 3D frames per env (1,024,000 total, 0% repeat!)
run([
    sys.executable, "-u", f"{pkg_dir}/scale_trainer.py",
    "--preset", "t4-15m",
    "--env", "both",
    "--batch-size", "64",
    "--steps", "2000",
    "--drop-ratio", "0.0",
    "--precision", "fp32",
    "--no-viewpoint-aug",
    "--eval-every", "250",
    "--eval-episodes", "120",
    "--out-dir", str(out_dir),
    "--forma-jepa-bin", bin_path,
])

# Evaluate all 4 directions on fresh held-out 128x128 splits (160 episodes)
run([
    sys.executable, "-u", f"{pkg_dir}/eval_4_directions.py",
    "--run-dir", str(out_dir),
    "--forma-jepa-bin", bin_path,
    "--precision", "fp32",
    "--eval-episodes", "160",
])

# Pack results + figures + logs
run([
    "tar", "-czf", "/content/exp4_t4_1m_results.tar.gz",
    "-C", str(out_dir),
    "train_manifest.json",
    "cad3d_train_summary.json",
    "dock3d_train_summary.json",
    "cad3d_train_log.jsonl",
    "dock3d_train_log.jsonl",
    "exp4_scale_4directions.json",
    "exp4_scale_4directions_summary.png",
])

# Also pack trained 1M-frame checkpoints cleanly (~60 MB)
run([
    "tar", "-czf", "/content/exp4_t4_1m_ckpts.tar.gz",
    "-C", str(out_dir),
    "checkpoints/cad3d_levjepa16.pt",
    "checkpoints/dock3d_levjepa16.pt",
])
print(f"\n[remote_run_exp4_1m] Completed 1.024M-frame GPU training + 4-direction eval in {(time.perf_counter()-t0)/60:.1f} min!", flush=True)
