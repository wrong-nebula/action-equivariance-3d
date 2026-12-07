"""Setup script executed inside Colab GPU VM via `colab exec -f`."""
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


def run(cmd: str, check: bool = True) -> None:
    print(f"\n$ {cmd}", flush=True)
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert p.stdout is not None
    for line in p.stdout:
        print(line, end="", flush=True)
    rc = p.wait()
    if check and rc != 0:
        raise RuntimeError(f"Command failed ({rc}): {cmd}")


t0 = time.perf_counter()
run("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader")
run("nproc && free -h")

work = Path("/content/forma")
if work.exists():
    shutil.rmtree(work)
work.mkdir(parents=True, exist_ok=True)
run("tar -xzf /content/forma_jepa_colab_bundle.tar.gz -C /content/forma")

cargo_bin = Path.home() / ".cargo" / "bin"
os.environ["PATH"] = f"{cargo_bin}:{os.environ['PATH']}"
if shutil.which("cargo") is None:
    run("curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable")
run("rustc --version && cargo --version")

# Build pure-Rust forma-jepa release binary
run("cargo build --release --manifest-path /content/forma/Cargo.toml -p forma-jepa")

# Install CleanJepa + HDF5 deps
cleanjepa_dir = Path("/content/CleanJepa")
if not cleanjepa_dir.exists():
    run("git clone --depth 1 https://github.com/HappyFox001/CleanJepa.git /content/CleanJepa")
run(f"{sys.executable} -m pip install -q --no-build-isolation --no-deps -e /content/CleanJepa")
run(f"{sys.executable} -m pip install -q h5py hdf5plugin")

# Quick Rust throughput check on Colab VM CPUs
run("/content/forma/target/release/forma-jepa bench")
print(f"\n[setup] Done in {time.perf_counter() - t0:.1f}s", flush=True)
