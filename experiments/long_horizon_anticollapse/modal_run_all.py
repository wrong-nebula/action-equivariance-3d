"""Parallel Modal L4 GPU Orchestrator for Matrix A (8-Arm 32-Step Anti-Collapse) & Matrix B (6-DoF Pure-SSL DR).

Invoke via:
    modal run experiments/long_horizon_anticollapse/modal_run_all.py
"""

from __future__ import annotations

import base64
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import modal
import numpy as np

ALL_ARMS_LOCAL: tuple[str, ...] = (
    "sg",
    "ema",
    "pixel_recon",
    "vicreg",
    "sigreg",
    "sigreg_sadl",
    "svreg",
    "slow_svreg_ms",
)

ARM_LABELS_LOCAL: dict[str, str] = {
    "sg": "Stop-Gradient (+SG)",
    "ema": "EMA Target (0.995->0.9995)",
    "pixel_recon": "Pixel Reconstruction WM",
    "vicreg": "VICReg (-SG)",
    "sigreg": "SIGReg / LeVJEPA 1.6 (-SG)",
    "sigreg_sadl": "SIGReg + SADL Bridge (-SG)",
    "svreg": "SVReg (-SG)",
    "slow_svreg_ms": "Slow SVReg + Gated Res (-SG)",
}


def _paired_bootstrap_local(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    n_boot: int = 500,
    seed: int = 2026,
) -> dict[str, float]:
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    n = len(a)
    obs = float(np.mean(a - b))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    diffs = np.mean(a[idx] - b[idx], axis=1)
    ci_lo, ci_hi = np.percentile(diffs, [2.5, 97.5])
    p_pos = (int(np.sum(diffs <= 0.0)) + 1) / (n_boot + 1)
    p_neg = (int(np.sum(diffs >= 0.0)) + 1) / (n_boot + 1)
    p_val = min(1.0, 2.0 * min(p_pos, p_neg))
    return {
        "delta": round(obs, 4),
        "ci95_lo": round(float(ci_lo), 4),
        "ci95_hi": round(float(ci_hi), 4),
        "p_value": round(float(p_val), 4),
    }

_HERE = Path(__file__).resolve()
THIS_DIR = _HERE.parent
EXP_ROOT = THIS_DIR.parent if (THIS_DIR.parent / "train_utils.py").exists() else Path("/workspace/experiments/cleanjepa")
WORKTREE_ROOT = next(
    (p for p in _HERE.parents if (p / "Cargo.toml").exists() and (p / "crates").is_dir()),
    Path("/workspace"),
)

APP_NAME = "sculta-long-horizon-anticollapse"
app = modal.App(APP_NAME)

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


@app.function(image=image, gpu="L4", cpu=6, memory=16384, timeout=2400)
def run_matrix_a_cell(
    env: str,
    arm: str,
    seed: int,
    steps: int,
    batch_size: int,
    img_size: int,
    grayscale: bool,
    export_bundle: bool,
) -> dict[str, Any]:
    import torch

    exp_root = Path("/workspace/experiments/cleanjepa")
    for p in (
        str(exp_root / "CleanJepa"),
        str(exp_root),
        str(exp_root / "colab_scale_exp4"),
        str(exp_root / "long_horizon_anticollapse"),
    ):
        if p not in sys.path:
            sys.path.insert(0, p)

    from anticollapse_trainer import export_conv_wm_bundle, train_conv_arm
    from eval_long_horizon import evaluate_world_model_32step, generate_forma_trajectories

    forma_bin = "/workspace/target/release/forma-jepa"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Deterministic, strictly disjoint probe-train (160x16) and 32-step rollout-test (80x34) splits
    tr_split = generate_forma_trajectories(forma_bin, env, episodes=160, steps=16, size=img_size, seed=910_000)
    te_split = generate_forma_trajectories(forma_bin, env, episodes=80, steps=34, size=img_size, seed=920_000)

    wm, meta = train_conv_arm(
        arm=arm,
        env=env,
        bin_path=forma_bin,
        steps=steps,
        batch_size=batch_size,
        img_size=img_size,
        grayscale=grayscale,
        init_steps=2,
        max_rollout_k=8,
        seed=seed,
        device=device,
        log_every=750,
    )

    ev = evaluate_world_model_32step(
        wm,
        env=env,
        train_split=tr_split,
        test_split=te_split,
        bin_path=forma_bin,
        grayscale=grayscale,
        device=device,
        init_steps=2,
        run_inverse_cad=(env == "cad3d"),
    )

    bundle_b64: dict[str, str] | None = None
    bundle_meta: dict[str, Any] | None = None
    if export_bundle:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            bundle_meta = export_conv_wm_bundle(wm, env, te_split, td_p, grayscale=grayscale, num_ref_trajs=8)
            bundle_b64 = {
                fn: base64.b64encode((td_p / fn).read_bytes()).decode("ascii")
                for fn in (
                    "model.safetensors",
                    "config.json",
                    "ref_init_pixels.bin",
                    "ref_actions_norm.bin",
                    "rollout_reference.json",
                )
            }

    return {
        "key": f"{env}__{arm}__{img_size}{'g' if grayscale else 'rgb'}__s{seed}",
        "meta": meta,
        "eval": ev,
        "bundle_meta": bundle_meta,
        "bundle_b64": bundle_b64,
    }


@app.function(image=image, gpu="L4", cpu=8, memory=24576, timeout=3600)
def run_matrix_b_cell(
    arm: str,
    in_chans: int,
    steps: int,
    seed: int,
) -> dict[str, Any]:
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
    raw_clean = json.loads(Path("/workspace/tasks_clean_30.json").read_text())
    raw_drood = json.loads(Path("/workspace/tasks_drood_30.json").read_text())
    tasks_clean = raw_clean if isinstance(raw_clean, list) else raw_clean["tasks"]
    tasks_drood = raw_drood if isinstance(raw_drood, list) else raw_drood["tasks"]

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
        seed=seed,
        device=torch.device("cuda"),
    )
    mode_tag = "rgbd" if in_chans == 4 else "rgb"
    return {"key": f"{arm}_{mode_tag}", "result": res}


def _aggregate_matrix_a(raw_cells: list[dict[str, Any]]) -> dict[str, Any]:
    ALL_ARMS = ALL_ARMS_LOCAL
    ARM_LABELS = ARM_LABELS_LOCAL
    paired_cluster_bootstrap = _paired_bootstrap_local

    grouped: dict[str, dict[str, list[dict[str, Any]]]] = {"dock3d": {}, "cad3d": {}}
    gray48: dict[str, list[dict[str, Any]]] = {"dock3d": [], "cad3d": []}

    for c in raw_cells:
        m = c["meta"]
        env = m["env"]
        if m["grayscale"] and m["img_size"] == 48:
            gray48[env].append(c)
        else:
            grouped[env].setdefault(m["arm"], []).append(c)

    envs_out: dict[str, dict[str, Any]] = {}
    stats_out: dict[str, dict[str, Any]] = {}

    for env in ("dock3d", "cad3d"):
        envs_out[env] = {}
        for arm in ALL_ARMS:
            runs = sorted(grouped[env].get(arm, []), key=lambda r: r["meta"]["seed"])
            if not runs:
                continue
            evs = [r["eval"] for r in runs]
            curves = np.asarray([e["rollout_r2_curve"] for e in evs], dtype=np.float64)
            prim_curves = np.asarray(
                [e["per_target_r2_curves"][e["primary_target"]] for e in evs], dtype=np.float64
            )
            entry: dict[str, Any] = {
                "label": ARM_LABELS[arm],
                "num_seeds": len(runs),
                "wm_params": runs[0]["meta"]["wm_params"],
                "enc_params": runs[0]["meta"]["enc_params"],
                "train_sec_mean": round(float(np.mean([r["meta"]["train_sec"] for r in runs])), 2),
                "encoder_r2_mean": round(float(np.mean([e["encoder_r2_mean"] for e in evs])), 4),
                "rollout_r2_step1_mean": round(float(np.mean([e["rollout_r2_step1"] for e in evs])), 4),
                "rollout_r2_step1_sd": round(float(np.std([e["rollout_r2_step1"] for e in evs])), 4),
                "rollout_r2_step16_mean": round(float(np.mean([e["rollout_r2_step16"] for e in evs])), 4),
                "rollout_r2_step32_mean": round(float(np.mean([e["rollout_r2_step32"] for e in evs])), 4),
                "rollout_r2_step32_sd": round(float(np.std([e["rollout_r2_step32"] for e in evs])), 4),
                "rollout_r2_mean32": round(float(np.mean([e["rollout_r2_mean_32"] for e in evs])), 4),
                "primary_target": evs[0]["primary_target"],
                "primary_r2_step1_mean": round(float(np.mean([e["primary_r2_step1"] for e in evs])), 4),
                "primary_r2_step32_mean": round(float(np.mean([e["primary_r2_step32"] for e in evs])), 4),
                "primary_r2_curve_mean": [round(float(v), 4) for v in prim_curves.mean(axis=0).tolist()],
                "discrete_metric": evs[0]["discrete_metric"],
                "discrete_step1_mean": round(float(np.mean([e["discrete_step1"] for e in evs])), 4),
                "discrete_step32_mean": round(float(np.mean([e["discrete_step32"] for e in evs])), 4),
                "eff_rank_mean": round(float(np.mean([e["eff_rank"] for e in evs])), 2),
                "pr_mean": round(float(np.mean([e["participation_ratio"] for e in evs])), 2),
                "jaggedness_mean": round(float(np.mean([e["jaggedness_rollout"] for e in evs])), 4),
                "rho_all_mean": round(float(np.mean([e["cost_to_goal_rho_all"] for e in evs])), 4),
                "rho_near_mean": round(float(np.mean([e["cost_to_goal_rho_near"] for e in evs])), 4),
                "patch_coherence_mean": round(float(np.mean([e["patch_coherence"] for e in evs])), 4),
                "rollout_r2_curve_mean": [round(float(v), 4) for v in curves.mean(axis=0).tolist()],
                "rollout_r2_curve_sd": [round(float(v), 4) for v in curves.std(axis=0).tolist()],
                "ep_long_phys_err_seedavg": np.mean(
                    [np.asarray(e["ep_long_phys_err"], dtype=np.float64) for e in evs], axis=0
                ).tolist(),
                "rep_pca3": evs[0]["pca3"],
            }
            if env == "cad3d" and "inverse_cad_cem" in evs[0]:
                entry["cem_iou_mean"] = round(
                    float(np.mean([e["inverse_cad_cem"]["iou_mean"] for e in evs])), 4
                )
                entry["cem_iou_sd"] = round(
                    float(np.std([e["inverse_cad_cem"]["iou_mean"] for e in evs])), 4
                )
                entry["cem_nmae_mean"] = round(
                    float(np.mean([e["inverse_cad_cem"]["param_nmae"] for e in evs])), 4
                )
                entry["cem_genus_mean"] = round(
                    float(np.mean([e["inverse_cad_cem"]["genus_match_acc"] for e in evs])), 4
                )
                entry["cem_per_part_iou_seedavg"] = np.mean(
                    [np.asarray(e["inverse_cad_cem"]["per_part_iou"], dtype=np.float64) for e in evs], axis=0
                ).tolist()
            envs_out[env][arm] = entry

        # Paired 500-resample episode-clustered bootstrap comparisons against slow_svreg_ms
        stats_out[env] = {}
        if "slow_svreg_ms" in envs_out[env]:
            ref_err = np.asarray(envs_out[env]["slow_svreg_ms"]["ep_long_phys_err_seedavg"])
            for other in ALL_ARMS:
                if other == "slow_svreg_ms" or other not in envs_out[env]:
                    continue
                oth_err = np.asarray(envs_out[env][other]["ep_long_phys_err_seedavg"])
                # Positive delta_err_reduction = how much Slow SVReg cuts step 16..32 physical MSE vs `other`
                boot = paired_cluster_bootstrap(oth_err, ref_err, n_boot=500, seed=2026)
                comp: dict[str, Any] = {"long_horizon_phys_mse_reduction": boot}
                if env == "cad3d" and "cem_per_part_iou_seedavg" in envs_out[env][other]:
                    comp["cem_iou_gain"] = paired_cluster_bootstrap(
                        np.asarray(envs_out[env]["slow_svreg_ms"]["cem_per_part_iou_seedavg"]),
                        np.asarray(envs_out[env][other]["cem_per_part_iou_seedavg"]),
                        n_boot=500,
                        seed=2027,
                    )
                stats_out[env][f"slow_svreg_ms_vs_{other}"] = comp

    gray_summary = {}
    for env, runs in gray48.items():
        if runs:
            evs = [r["eval"] for r in runs]
            gray_summary[env] = {
                "wm_params": runs[0]["meta"]["wm_params"],
                "num_seeds": len(runs),
                "rollout_r2_step1_mean": round(float(np.mean([e["rollout_r2_step1"] for e in evs])), 4),
                "rollout_r2_step32_mean": round(float(np.mean([e["rollout_r2_step32"] for e in evs])), 4),
                "primary_r2_step1_mean": round(float(np.mean([e["primary_r2_step1"] for e in evs])), 4),
                "primary_r2_step32_mean": round(float(np.mean([e["primary_r2_step32"] for e in evs])), 4),
                "cem_iou_mean": (
                    round(float(np.mean([e["inverse_cad_cem"]["iou_mean"] for e in evs])), 4)
                    if env == "cad3d"
                    else None
                ),
            }

    return {"envs": envs_out, "paired_bootstrap": stats_out, "gray48_ablation": gray_summary}


@app.local_entrypoint()
def main(steps_a: int = 3000, steps_b: int = 900) -> None:
    t0 = time.perf_counter()
    out_dir = THIS_DIR / "out"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Build Matrix A job list: 2 envs x 8 arms x 3 seeds (64x64 RGB) + 2 envs x 2 seeds (48x48 gray Slow SVReg)
    jobs_a: list[tuple[str, str, int, int, int, int, bool, bool]] = []
    for env in ("dock3d", "cad3d"):
        for arm in ALL_ARMS_LOCAL:
            for seed in (42, 43, 44):
                export_b = arm == "slow_svreg_ms" and seed == 42
                jobs_a.append((env, arm, seed, steps_a, 64, 64, False, export_b))
        for seed in (42, 43):
            jobs_a.append((env, "slow_svreg_ms", seed, steps_a, 64, 48, True, False))

    # Build Matrix B job list: 5 pure-SSL dock6d runs (0 DINOv2, 0 state aux)
    jobs_b: list[tuple[str, int, int, int]] = [
        ("pure_sigreg", 4, steps_b, 42),
        ("pure_ema", 4, steps_b, 42),
        ("pure_svreg", 4, steps_b, 42),
        ("pure_slow_svreg", 4, steps_b, 42),
        ("pure_slow_svreg", 3, steps_b, 42),
    ]

    print(
        f"=== Launching {len(jobs_a)} Matrix A L4 GPU jobs + {len(jobs_b)} Matrix B L4 GPU jobs in parallel ===",
        flush=True,
    )

    # Spawn Matrix B asynchronously first so both matrices run concurrently on Modal!
    b_handles = [run_matrix_b_cell.spawn(*jb) for jb in jobs_b]
    a_results = list(run_matrix_a_cell.starmap(jobs_a))

    # Unpack exported ~471k safetensors bundles & persist Matrix A immediately!
    for cell in a_results:
        if cell.get("bundle_b64"):
            env = cell["meta"]["env"]
            b_dir = out_dir / f"export_conv_wm_{env}"
            b_dir.mkdir(parents=True, exist_ok=True)
            for fn, b64_s in cell["bundle_b64"].items():
                (b_dir / fn).write_bytes(base64.b64decode(b64_s))
            cell["bundle_b64"] = None  # keep JSON compact

    matrix_a_summary = _aggregate_matrix_a(a_results)
    (out_dir / "matrix_a_results.json").write_text(json.dumps(matrix_a_summary, indent=2))
    print("[local] Saved matrix_a_results.json & safetensors bundles!", flush=True)

    b_results = [h.get() for h in b_handles]
    matrix_b_summary = {
        "arms": {item["key"]: item["result"] for item in b_results},
    }
    (out_dir / "matrix_b_results.json").write_text(json.dumps(matrix_b_summary, indent=2))
    print("[local] Saved matrix_b_results.json!", flush=True)

    venv_py = EXP_ROOT / ".venv" / "bin" / "python"
    py_exe = str(venv_py) if venv_py.exists() else sys.executable
    subprocess.run([py_exe, str(THIS_DIR / "plot_and_report.py")], check=True)

    dt = time.perf_counter() - t0
    print(f"\n=== ALL {len(jobs_a) + len(jobs_b)} MODAL GPU RUNS COMPLETE IN {dt/60:.2f} MIN ===", flush=True)
    print(f"Artifacts saved to: {out_dir}", flush=True)
