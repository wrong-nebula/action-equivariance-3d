"""Move 2 (Part 3): Verified Rigid Assembly Goal-Planner Bridge (`examples/rigid-stack` + Track 4).

Connects our Track 4 pixel-only `dock3d` planner (`dock3d_levjepa16.pt` + `frozen_probes.pt` +
Hierarchical Clearance MPPI) to Forma `origin/main`'s typed rigid-assembly verification contract:
  1. Verifies `examples/rigid-stack/hinge.forma` compiles strictly watertight with the synced
     `target/release/forma` binary, inspects its `.glb` via `rigid_glb.read_glb()`, and validates
     a typed `goal-planner` producer contract (`product_plan.validate`, `kind`/`requires` type
     enforcement, `file_result` SHA-256 digest).
  2. Runs Track 4 pixel-only `HierarchicalClearanceMPPIPlanner` across 10 strictly cross-barrier
     `dock3d` episodes (ZERO ground-truth state leakage!), emits a typed rigid-assembly handoff
     artifact per episode (predicted vs. Rust-verified `clearance`, `classify_contact`, and rigid
     placement transforms), compiles each placed 4-part rigid assembly in `forma eval --strict --scene`,
     and verifies every handoff against `origin/main`'s typed contract + live Rust BVH!
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
EXP_ROOT = SCRIPT_DIR.parent
WORKTREE_ROOT = EXP_ROOT.parent.parent
TRACK4_DIR = EXP_ROOT / "track4_dock3d_planning"
SCALE_DIR = EXP_ROOT / "colab_scale_exp4"
RIGID_STACK_DIR = WORKTREE_ROOT / "examples" / "rigid-stack"
GOAL_PLANNER_DIR = WORKTREE_ROOT / "examples" / "goal-planner"

for _p in (str(TRACK4_DIR), str(EXP_ROOT), str(SCALE_DIR), str(RIGID_STACK_DIR), str(GOAL_PLANNER_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import product_plan
import rigid_glb
from forma_env import FormaServer
from planners import (
    SOCKET_GOAL,
    HierarchicalClearanceMPPIPlanner,
    encode_rgb_single,
    make_cross_barrier_tasks,
)
from scale_trainer import load_checkpoint
from train_probes import CKPT_PATH, OUT_CKPT, FrozenDock3DProbes

FORMA_BIN = WORKTREE_ROOT / "target" / "release" / "forma"
FORMA_JEPA_BIN = WORKTREE_ROOT / "target" / "release" / "forma-jepa"
HINGE_FORMA = RIGID_STACK_DIR / "hinge.forma"

OUT_BRIDGE_JSON = SCRIPT_DIR / "rigid_assembly_bridge.json"
OUT_MAIN_JSON = SCRIPT_DIR / "move2_dual_cnc_fdm.json"

CONTACT_LABELS = ["Disjoint", "NearGap", "FlushContact", "Intersecting"]


def dock3d_assembly_forma_script(peg_xyz: tuple[float, float, float]) -> str:
    """Emit exact Forma-Pipe multi-part rigid scene matching `dock3d` geometry at `peg_xyz`."""
    x, y, z = peg_xyz
    return (
        'base = box(4.2, 4.2, 0.18, at=(0, 0, -0.09))\n'
        '  | mat("steel_base", color=(0.30, 0.34, 0.40), metallic=0.4, roughness=0.45)\n'
        'socket = pipe(0.62, 0.38, 0.44, segs=24, at=(0.82, 0.45, 0.22))\n'
        '  | mat("socket_emerald", color=(0.14, 0.74, 0.46), metallic=0.25, roughness=0.40)\n'
        'obstacle = box(0.32, 1.65, 0.68, at=(-0.08, 0.05, 0.34))\n'
        '  | mat("obstacle_amber", color=(0.92, 0.48, 0.18), metallic=0.25, roughness=0.40)\n'
        f'peg = cyl(0.30, 0.68, segs=18, at=({x:.5f}, {y:.5f}, {z:.5f}))\n'
        f'  | add(cyl(0.33, 0.10, segs=18, at=({x:.5f}, {y:.5f}, {z + 0.36:.5f})))\n'
        '  | mat("peg_cobalt", color=(0.18, 0.48, 0.92), metallic=0.35, roughness=0.35)\n'
    )


def verify_rigid_transform_contract(
    translations: list[list[float]],
    rotations: list[list[float]],
    timestamps: list[float],
) -> tuple[bool, list[str]]:
    """Enforce `examples/rigid-stack/verification.py` pose/timestamp/quaternion invariants."""
    errors: list[str] = []
    if not timestamps or any(b <= a for a, b in zip(timestamps, timestamps[1:])):
        errors.append("pose timestamps must strictly increase")
    if len(translations) != len(timestamps) or len(rotations) != len(timestamps):
        errors.append("translation/rotation sample count mismatch")
    for t_vec in translations:
        if len(t_vec) != 3 or not all(math.isfinite(v) for v in t_vec):
            errors.append("non-finite rigid translation")
            break
    for q in rotations:
        if len(q) != 4 or not all(math.isfinite(v) for v in q):
            errors.append("non-finite quaternion")
            break
        if abs(sum(v * v for v in q) - 1.0) > 1e-5:
            errors.append(f"non-unit quaternion norm: {q}")
            break
    return len(errors) == 0, errors


def verify_forma_cad_glb(
    script_text: str,
    expected_parts: list[str],
    work_dir: Path,
    stem: str,
) -> dict[str, Any]:
    """Compile Forma-Pipe scene via `forma eval --strict --scene`, inspect via `rigid_glb` + `product_plan`."""
    glb_path = work_dir / f"{stem}.glb"
    producer_spec = {
        "engine": "forma",
        "kind": "cad",
        "code": script_text,
        "output": glb_path.name,
    }
    # Validate producer spec against `origin/main` goal-planner schema
    product_plan.validate(producer_spec)

    t0 = time.perf_counter()
    proc = subprocess.run(
        [str(FORMA_BIN), "eval", "--strict", "--scene", "--out", str(glb_path)],
        input=script_text,
        capture_output=True,
        text=True,
        check=True,
    )
    compile_ms = (time.perf_counter() - t0) * 1000.0
    stdout = proc.stdout.strip()

    # Verify GLB structure using `examples/rigid-stack/rigid_glb.py` + `product_plan.file_result()`
    receipt = product_plan.file_result({"file": glb_path})
    doc, _binary = rigid_glb.read_glb(glb_path)
    nodes = doc.get("nodes", [])
    root_indices = doc["scenes"][doc.get("scene", 0)]["nodes"]
    root_names = sorted(nodes[i]["name"] for i in root_indices)

    watertight_all = ("WT=ok" in stdout) and ("NM=0" in stdout) and ("B=0" in stdout) and ("WT=FAIL" not in stdout)
    parts_match = all(p in root_names for p in expected_parts)
    sha_match = receipt["sha256"]["file"] == hashlib.sha256(glb_path.read_bytes()).hexdigest()
    glb_bytes = glb_path.stat().st_size

    # Disk hygiene: remove temp GLB immediately after verification!
    glb_path.unlink(missing_ok=True)

    return {
        "compiled_ok": proc.returncode == 0,
        "watertight_strict": watertight_all,
        "root_nodes": root_names,
        "expected_parts_present": parts_match,
        "sha256": receipt["sha256"]["file"],
        "sha256_verified": sha_match,
        "glb_bytes": glb_bytes,
        "compile_ms": round(compile_ms, 2),
        "kind": "cad",
        "forma_log": stdout,
    }


def verify_goal_planner_typed_handoff_contract() -> dict[str, Any]:
    """Verify `origin/main` goal-planner `kind`/`requires` type checks accept valid & reject mismatched handoffs."""
    valid_cad = {
        "engine": "forma",
        "kind": "cad",
        "code": HINGE_FORMA.read_text(encoding="utf-8"),
        "output": "hinge.glb",
    }
    valid_consumer = {
        "engine": "forma",
        "kind": "cad",
        "requires": {"cad": "cad"},
        "code": 'load_scene("${cad}")',
        "output": "verified.glb",
    }
    product_plan.validate(valid_cad)
    product_plan.validate(valid_consumer)

    # Check that invalid undeclared-dependency `requires` is rejected by `product_plan.validate`
    rejected_invalid = False
    try:
        product_plan.validate({
            "engine": "forma",
            "kind": "cad",
            "requires": {"nonexistent": "cad"},
            "code": "part = box(1,1,1)",
            "output": "bad.glb",
        })
    except ValueError:
        rejected_invalid = True

    return {
        "producer_spec_valid": True,
        "consumer_typed_requires_valid": True,
        "invalid_requires_rejected": rejected_invalid,
        "contract_module": str(GOAL_PLANNER_DIR / "product_plan.py"),
    }


def main() -> None:
    t_all0 = time.perf_counter()
    print("[Move 2 / Part 3] Running Verified Rigid Assembly Goal-Planner Bridge...", flush=True)

    with tempfile.TemporaryDirectory(prefix="move2_rigid_") as td:
        tmp_dir = Path(td)

        # 1. Verify `examples/rigid-stack/hinge.forma` compiles cleanly & passes typed GLB contract
        hinge_src = HINGE_FORMA.read_text(encoding="utf-8")
        hinge_check = verify_forma_cad_glb(hinge_src, ["arm", "base"], tmp_dir, "hinge_cad")
        contract_check = verify_goal_planner_typed_handoff_contract()
        print(
            f"  [Hinge Verification] compiled={hinge_check['compiled_ok']}, WT={hinge_check['watertight_strict']}, "
            f"nodes={hinge_check['root_nodes']}, bytes={hinge_check['glb_bytes']}, "
            f"{hinge_check['compile_ms']:.2f}ms, sha256={hinge_check['sha256'][:12]}...",
            flush=True,
        )

        # 2. Load Track 4 frozen world model + frozen probes (ZERO state leakage!)
        wm, _ = load_checkpoint(CKPT_PATH, device="cpu")
        for p in wm.parameters():
            p.requires_grad_(False)
        wm.eval()

        pckpt = torch.load(OUT_CKPT, map_location="cpu", weights_only=False)
        probes = FrozenDock3DProbes(pckpt["embed_dim"], pckpt["hidden_dim"])
        probes.load_state_dict(pckpt["state_dict"])
        for p in probes.parameters():
            p.requires_grad_(False)
        probes.eval()

        n_episodes = 10
        horizon_steps = 24
        planner = HierarchicalClearanceMPPIPlanner(wm, probes, horizon=8, num_samples=56, n_iters=4, seed=103)

        episodes_out: list[dict[str, Any]] = []
        all_pred_clr_sock: list[float] = []
        all_true_clr_sock: list[float] = []
        all_pred_clr_obs: list[float] = []
        all_true_clr_obs: list[float] = []
        all_pred_pose: list[list[float]] = []
        all_true_pose: list[list[float]] = []
        sock_contact_matches = 0
        obs_contact_matches = 0
        total_frames = 0

        with FormaServer(FORMA_JEPA_BIN) as srv:
            tasks = make_cross_barrier_tasks(srv, n_tasks=n_episodes, seed=2026)
            goal_rgb, _ = srv.render("dock3d", SOCKET_GOAL, size=128)

            for task in tasks:
                tid = int(task["task_id"])
                state = np.array(task["start"], dtype=np.float64)
                rgb, metrics = srv.render("dock3d", state, size=128)
                planner.reset(goal_rgb)

                translations: list[list[float]] = []
                rotations: list[list[float]] = []
                timestamps: list[float] = []
                barrier_collisions = 0
                ep_pred_sock: list[float] = []
                ep_true_sock: list[float] = []
                ep_pred_obs: list[float] = []
                ep_true_obs: list[float] = []

                def record_frame(step_idx: int, frame_rgb: np.ndarray, true_m: np.ndarray) -> dict[str, Any]:
                    nonlocal sock_contact_matches, obs_contact_matches, total_frames
                    with torch.no_grad():
                        z = encode_rgb_single(wm, frame_rgb).squeeze(1)
                        p_hat = probes.pose_head(z).squeeze(0).numpy().astype(float)
                        c_hat = probes.clr_head(z).squeeze(0).numpy().astype(float)
                        ks_hat = int(torch.argmax(probes.contact_head(z), dim=-1).item())
                        ko_hat = int(torch.argmax(probes.obs_contact_head(z), dim=-1).item())
                    true_xyz = [float(true_m[0]), float(true_m[1]), float(true_m[2])]
                    true_cs = float(true_m[4])
                    true_ks = int(round(float(true_m[5])))
                    true_co = float(true_m[6])
                    true_ko = int(round(float(true_m[7])))

                    translations.append(true_xyz)
                    rotations.append([0.0, 0.0, 0.0, 1.0])
                    timestamps.append(round(step_idx / 24.0, 6))

                    all_pred_clr_sock.append(float(c_hat[0]))
                    all_true_clr_sock.append(true_cs)
                    all_pred_clr_obs.append(float(c_hat[1]))
                    all_true_clr_obs.append(true_co)
                    all_pred_pose.append(p_hat.tolist())
                    all_true_pose.append(true_xyz)
                    ep_pred_sock.append(float(c_hat[0]))
                    ep_true_sock.append(true_cs)
                    ep_pred_obs.append(float(c_hat[1]))
                    ep_true_obs.append(true_co)
                    sock_contact_matches += int(ks_hat == true_ks)
                    obs_contact_matches += int(ko_hat == true_ko)
                    total_frames += 1

                    return {
                        "pred_pose": [round(v, 4) for v in p_hat.tolist()],
                        "verified_pose": [round(v, 4) for v in true_xyz],
                        "pred_clr_socket": round(float(c_hat[0]), 4),
                        "verified_clr_socket": round(true_cs, 4),
                        "pred_clr_obstacle": round(float(c_hat[1]), 4),
                        "verified_clr_obstacle": round(true_co, 4),
                        "pred_contact_socket": CONTACT_LABELS[ks_hat],
                        "verified_contact_socket": CONTACT_LABELS[true_ks],
                        "pred_contact_obstacle": CONTACT_LABELS[ko_hat],
                        "verified_contact_obstacle": CONTACT_LABELS[true_ko],
                    }

                _ = record_frame(0, rgb, metrics)
                last_obs = None
                for step_i in range(1, horizon_steps + 1):
                    action = planner.act(rgb)
                    state, metrics, rgb = srv.step("dock3d", state, action, size=128)
                    if int(round(float(metrics[7]))) == 3:
                        barrier_collisions += 1
                    last_obs = record_frame(step_i, rgb, metrics)

                assert last_obs is not None
                final_xyz = (float(metrics[0]), float(metrics[1]), float(metrics[2]))
                final_dist = float(metrics[3])
                final_ks = int(round(float(metrics[5])))
                final_ko = int(round(float(metrics[7])))

                # Verify rigid transform & timestamp invariants (`verification.py` rules)
                xf_ok, xf_errs = verify_rigid_transform_contract(translations, rotations, timestamps)

                # Materialize final placed 4-part rigid assembly via `forma eval --strict --scene`
                asm_script = dock3d_assembly_forma_script(final_xyz)
                cad_receipt = verify_forma_cad_glb(
                    asm_script,
                    ["base", "obstacle", "peg", "socket"],
                    tmp_dir,
                    f"dock3d_ep{tid:02d}",
                )

                # Handoff passes iff:
                #   1. Rigid assembly compiles strictly watertight with all 4 named parts & valid GLB/SHA-256
                #   2. Rigid transform / quaternion / monotonic timestamp contract passes
                #   3. Live Rust BVH confirms obstacle-free AND docked (`final_dist < 0.38` & `final_ko != Intersecting`)
                docked_ok = (final_dist < 0.38) and (final_ko != 3) and (barrier_collisions == 0)
                handoff_pass = (
                    cad_receipt["compiled_ok"]
                    and cad_receipt["watertight_strict"]
                    and cad_receipt["expected_parts_present"]
                    and cad_receipt["sha256_verified"]
                    and xf_ok
                    and docked_ok
                )

                episodes_out.append({
                    "episode_id": tid,
                    "handoff_kind": "cad",
                    "handoff_passed": handoff_pass,
                    "docked_collision_free": docked_ok,
                    "barrier_collisions": barrier_collisions,
                    "final_dist_to_socket": round(final_dist, 4),
                    "final_state_handoff": last_obs,
                    "rigid_transform_contract": {
                        "passed": xf_ok,
                        "errors": xf_errs,
                        "num_samples": len(timestamps),
                        "final_translation": [round(v, 4) for v in final_xyz],
                        "final_rotation_quat": [0.0, 0.0, 0.0, 1.0],
                    },
                    "forma_cad_receipt": {
                        k: v for k, v in cad_receipt.items() if k != "forma_log"
                    },
                    "ep_clr_socket_mae": round(float(np.mean(np.abs(np.array(ep_pred_sock) - np.array(ep_true_sock)))), 4),
                    "ep_clr_obstacle_mae": round(float(np.mean(np.abs(np.array(ep_pred_obs) - np.array(ep_true_obs)))), 4),
                })
                print(
                    f"  [Ep {tid:02d}] pass={handoff_pass} | dist={final_dist:.3f} | "
                    f"clr_sock pred={last_obs['pred_clr_socket']:.3f} vs true={last_obs['verified_clr_socket']:.3f} | "
                    f"clr_obs pred={last_obs['pred_clr_obstacle']:.3f} vs true={last_obs['verified_clr_obstacle']:.3f} | "
                    f"WT={cad_receipt['watertight_strict']} ({cad_receipt['compile_ms']:.1f}ms)",
                    flush=True,
                )

    pred_cs_arr = np.array(all_pred_clr_sock)
    true_cs_arr = np.array(all_true_clr_sock)
    pred_co_arr = np.array(all_pred_clr_obs)
    true_co_arr = np.array(all_true_clr_obs)
    pred_p_arr = np.array(all_pred_pose)
    true_p_arr = np.array(all_true_pose)

    def r2_score_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        ss_res = float(np.sum((y_true - y_pred) ** 2))
        ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
        return 1.0 - ss_res / max(ss_tot, 1e-12)

    n_passed = sum(1 for e in episodes_out if e["handoff_passed"])
    summary = {
        "episodes_evaluated": n_episodes,
        "frames_evaluated": total_frames,
        "handoff_pass_count": n_passed,
        "handoff_pass_rate_pct": round(100.0 * n_passed / n_episodes, 1),
        "collision_free_dock_rate_pct": round(100.0 * sum(1 for e in episodes_out if e["docked_collision_free"]) / n_episodes, 1),
        "total_barrier_collisions": int(sum(e["barrier_collisions"] for e in episodes_out)),
        "mean_final_dist": round(float(np.mean([e["final_dist_to_socket"] for e in episodes_out])), 4),
        "pred_vs_verified_clr_socket_mae": round(float(np.mean(np.abs(pred_cs_arr - true_cs_arr))), 4),
        "pred_vs_verified_clr_socket_r2": round(r2_score_np(true_cs_arr, pred_cs_arr), 4),
        "pred_vs_verified_clr_obstacle_mae": round(float(np.mean(np.abs(pred_co_arr - true_co_arr))), 4),
        "pred_vs_verified_clr_obstacle_r2": round(r2_score_np(true_co_arr, pred_co_arr), 4),
        "pred_vs_verified_pose_mae": round(float(np.mean(np.abs(pred_p_arr - true_p_arr))), 4),
        "contact_socket_agreement_pct": round(100.0 * sock_contact_matches / max(total_frames, 1), 1),
        "contact_obstacle_agreement_pct": round(100.0 * obs_contact_matches / max(total_frames, 1), 1),
        "hinge_forma_verified": bool(
            hinge_check["compiled_ok"]
            and hinge_check["watertight_strict"]
            and hinge_check["expected_parts_present"]
            and hinge_check["sha256_verified"]
        ),
        "goal_planner_contract_compliant": bool(
            contract_check["producer_spec_valid"]
            and contract_check["consumer_typed_requires_valid"]
            and contract_check["invalid_requires_rejected"]
        ),
    }

    bridge_payload = {
        "experiment": "Move 2 (Part 3) — Verified Rigid Assembly Goal-Planner Bridge",
        "hinge_verification": {k: v for k, v in hinge_check.items() if k != "forma_log"},
        "goal_planner_contract": contract_check,
        "summary": summary,
        "episodes": episodes_out,
        "scatter_points": {
            "true_clr_socket": [round(float(v), 4) for v in true_cs_arr],
            "pred_clr_socket": [round(float(v), 4) for v in pred_cs_arr],
            "true_clr_obstacle": [round(float(v), 4) for v in true_co_arr],
            "pred_clr_obstacle": [round(float(v), 4) for v in pred_co_arr],
        },
        "elapsed_sec": round(time.perf_counter() - t_all0, 2),
    }

    OUT_BRIDGE_JSON.write_text(json.dumps(bridge_payload, indent=2), encoding="utf-8")

    # Merge into master Move 2 JSON if it already exists
    if OUT_MAIN_JSON.exists():
        master = json.loads(OUT_MAIN_JSON.read_text(encoding="utf-8"))
        master["rigid_assembly_bridge"] = bridge_payload
        OUT_MAIN_JSON.write_text(json.dumps(master, indent=2), encoding="utf-8")

    print(
        f"\n[Move 2 / Part 3 RESULT] Handoff Pass={n_passed}/{n_episodes} ({summary['handoff_pass_rate_pct']:.1f}%) | "
        f"clr_socket MAE={summary['pred_vs_verified_clr_socket_mae']:.4f} (R2={summary['pred_vs_verified_clr_socket_r2']:.3f}) | "
        f"clr_obstacle MAE={summary['pred_vs_verified_clr_obstacle_mae']:.4f} (R2={summary['pred_vs_verified_clr_obstacle_r2']:.3f}) | "
        f"Hinge WT={summary['hinge_forma_verified']} | Contract={summary['goal_planner_contract_compliant']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
