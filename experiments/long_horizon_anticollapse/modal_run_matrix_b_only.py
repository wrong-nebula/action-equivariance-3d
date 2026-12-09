"""Standalone parallel Modal L4 GPU runner for Matrix B (5 Pure-SSL `dock6d` runs, 0 DINOv2).

Defines its `modal.Image` inline (matching cached layers) with zero sibling module imports so
`/root/modal_run_matrix_b_only.py` boots cleanly inside every remote container.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import modal

_HERE = Path(__file__).resolve()
THIS_DIR = _HERE.parent
EXP_ROOT = THIS_DIR.parent if (THIS_DIR.parent / "train_utils.py").exists() else Path("/workspace/experiments/cleanjepa")
WORKTREE_ROOT = next(
    (p for p in _HERE.parents if (p / "Cargo.toml").exists() and (p / "crates").is_dir()),
    Path("/workspace"),
)

app = modal.App("sculta-matrix-b-pure-ssl")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("curl", "build-essential", "pkg-config", "ca-certificates")
    .run_commands(
        "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal",
    )
    .env({"PATH": "/root/.cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"})
    .pip_install(
        "torch==2.5.1",
        "torchvision==0.20.1",
        "numpy>=1.26,<2.2",
        "scipy>=1.11",
        "scikit-learn>=1.4",
        "safetensors>=0.4.5",
        "h5py>=3.10",
        "hdf5plugin>=4.4",
        "matplotlib>=3.8",
    )
    .add_local_file(str(WORKTREE_ROOT / "Cargo.toml"), "/workspace/Cargo.toml", copy=True)
    .add_local_file(str(WORKTREE_ROOT / "Cargo.lock"), "/workspace/Cargo.lock", copy=True)
    .add_local_dir(str(WORKTREE_ROOT / "grammar"), "/workspace/grammar", copy=True)
    .add_local_dir(str(WORKTREE_ROOT / "crates"), "/workspace/crates", copy=True)
    .run_commands(
        "cd /workspace && cargo build --release -p forma-jepa && /workspace/target/release/forma-jepa check-dock6d"
    )
    .add_local_dir(
        str(EXP_ROOT / "CleanJepa" / "cleanjepa"),
        "/workspace/experiments/cleanjepa/CleanJepa/cleanjepa",
        copy=True,
    )
    .add_local_file(str(EXP_ROOT / "train_utils.py"), "/workspace/experiments/cleanjepa/train_utils.py", copy=True)
    .add_local_file(str(EXP_ROOT / "forma_env.py"), "/workspace/experiments/cleanjepa/forma_env.py", copy=True)
    .add_local_file(
        str(EXP_ROOT / "exp3_inverse_cad.py"),
        "/workspace/experiments/cleanjepa/exp3_inverse_cad.py",
        copy=True,
    )
    .add_local_file(
        str(EXP_ROOT / "colab_scale_exp4" / "presets.py"),
        "/workspace/experiments/cleanjepa/colab_scale_exp4/presets.py",
        copy=True,
    )
    .add_local_file(
        str(EXP_ROOT / "colab_scale_exp4" / "scale_trainer.py"),
        "/workspace/experiments/cleanjepa/colab_scale_exp4/scale_trainer.py",
        copy=True,
    )
    .add_local_file(
        str(EXP_ROOT / "colab_scale_exp4" / "streams.py"),
        "/workspace/experiments/cleanjepa/colab_scale_exp4/streams.py",
        copy=True,
    )
    .add_local_file(
        str(EXP_ROOT / "colab_scale_exp4" / "eval_4_directions.py"),
        "/workspace/experiments/cleanjepa/colab_scale_exp4/eval_4_directions.py",
        copy=True,
    )
    .add_local_file(
        str(EXP_ROOT / "v2_upgrades" / "vit_v2.py"),
        "/workspace/experiments/cleanjepa/v2_upgrades/vit_v2.py",
        copy=True,
    )
    .add_local_file(
        str(EXP_ROOT / "v2_upgrades" / "train_dock6d_v2_colab.py"),
        "/workspace/experiments/cleanjepa/v2_upgrades/train_dock6d_v2_colab.py",
        copy=True,
    )
    .add_local_file(
        str(EXP_ROOT / "dock6d_robotics" / "dock6d_export" / "tasks_clean_30.json"),
        "/workspace/tasks_clean_30.json",
        copy=True,
    )
    .add_local_file(
        str(EXP_ROOT / "dock6d_robotics" / "dock6d_export" / "tasks_drood_30.json"),
        "/workspace/tasks_drood_30.json",
        copy=True,
    )
    .add_local_file(
        str(THIS_DIR / "cleanjepa_primitives.py"),
        "/workspace/experiments/cleanjepa/long_horizon_anticollapse/cleanjepa_primitives.py",
        copy=True,
    )
    .add_local_file(
        str(THIS_DIR / "eval_long_horizon.py"),
        "/workspace/experiments/cleanjepa/long_horizon_anticollapse/eval_long_horizon.py",
        copy=True,
    )
    .add_local_file(
        str(THIS_DIR / "anticollapse_trainer.py"),
        "/workspace/experiments/cleanjepa/long_horizon_anticollapse/anticollapse_trainer.py",
        copy=True,
    )
    .add_local_file(
        str(THIS_DIR / "dock6d_pure_ssl.py"),
        "/workspace/experiments/cleanjepa/long_horizon_anticollapse/dock6d_pure_ssl.py",
        copy=True,
    )
)


@app.function(image=image, gpu="L4", cpu=8, memory=24576, timeout=3600)
def run_b(arm: str, in_chans: int, steps: int, seed: int) -> dict:
    import torch

    exp_root = Path("/workspace/experiments/cleanjepa")
    for p in (
        str(exp_root / "CleanJepa"),
        str(exp_root),
        str(exp_root / "v2_upgrades"),
        str(exp_root / "colab_scale_exp4"),
        str(exp_root / "long_horizon_anticollapse"),
    ):
        if p not in sys.path:
            sys.path.insert(0, p)

    from dock6d_pure_ssl import evaluate_pure_ssl_dock6d_arm

    forma_bin = "/workspace/target/release/forma-jepa"
    raw_c = json.loads(Path("/workspace/tasks_clean_30.json").read_text())
    raw_o = json.loads(Path("/workspace/tasks_drood_30.json").read_text())
    tasks_clean = raw_c if isinstance(raw_c, list) else raw_c["tasks"]
    tasks_drood = raw_o if isinstance(raw_o, list) else raw_o["tasks"]

    res = evaluate_pure_ssl_dock6d_arm(
        arm=arm,
        forma_bin=forma_bin,
        tasks_clean=tasks_clean,
        tasks_drood=tasks_drood,
        in_chans=in_chans,
        steps=steps,
        batch_size=24,
        demo_episodes=400,
        actor_epochs=45,
        dagger_episodes=140,
        seed=seed,
        device=torch.device("cuda"),
    )
    mode_tag = "rgbd" if in_chans == 4 else "rgb"
    return {"key": f"{arm}_{mode_tag}", "result": res}


@app.local_entrypoint()
def main(steps_b: int = 900) -> None:
    t0 = time.perf_counter()
    out_dir = THIS_DIR / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs_b = [
        ("pure_sigreg", 4, steps_b, 42),
        ("pure_ema", 4, steps_b, 42),
        ("pure_svreg", 4, steps_b, 42),
        ("pure_slow_svreg", 4, steps_b, 42),
        ("pure_slow_svreg", 3, steps_b, 42),
    ]
    print(f"=== Launching {len(jobs_b)} Matrix B Pure-SSL L4 GPU jobs in parallel ===", flush=True)
    b_results = list(run_b.starmap(jobs_b))
    matrix_b_summary = {"arms": {item["key"]: item["result"] for item in b_results}}
    (out_dir / "matrix_b_results.json").write_text(json.dumps(matrix_b_summary, indent=2))
    print(f"[local] Saved matrix_b_results.json in {(time.perf_counter()-t0)/60:.2f} min!", flush=True)
    if (out_dir / "matrix_a_results.json").exists():
        venv_py = EXP_ROOT / ".venv" / "bin" / "python"
        py_exe = str(venv_py) if venv_py.exists() else sys.executable
        subprocess.run([py_exe, str(THIS_DIR / "plot_and_report.py")], check=True)
