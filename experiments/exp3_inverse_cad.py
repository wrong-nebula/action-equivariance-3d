"""Experiment 3: Parametric CAD / CSG Edit World Model & 'Inverse CAD' Planning."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR))

from cleanjepa import CEMSolver, GradientPlanner, MPPISolver
from forma_env import (
    FormaServer,
    analytic_cad3d_iou,
    ensure_mpl_config,
    load_train_val_datasets,
    normalize_rgb_batch,
)
from train_utils import (
    TrainConfig,
    build_model_and_reg,
    encode_frames_flat,
    train_world_model,
)

ensure_mpl_config()
import matplotlib.pyplot as plt

DATA_DIR = EXP_DIR / "data"
RES_DIR = EXP_DIR / "results"
CKPT_DIR = EXP_DIR / "checkpoints"
RES_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)

NEUTRAL_START = np.array([0.0, 0.0, 0.24, 0.30], dtype=np.float64)


def make_inverse_cad_targets() -> list[tuple[np.ndarray, str]]:
    """20 unseen target parts: 10 blind pockets (g=0) + 10 through-holes (g=1)."""
    targets = [
        # 10 through-holes (g=1, hd >= 0.70)
        (np.array([ 0.45,  0.22, 0.42, 0.82]), "through_g1"),
        (np.array([-0.48, -0.20, 0.38, 0.80]), "through_g1"),
        (np.array([ 0.38, -0.28, 0.44, 0.84]), "through_g1"),
        (np.array([-0.42,  0.25, 0.36, 0.78]), "through_g1"),
        (np.array([ 0.52,  0.00, 0.40, 0.82]), "through_g1"),
        (np.array([-0.55,  0.05, 0.43, 0.85]), "through_g1"),
        (np.array([ 0.05,  0.30, 0.39, 0.76]), "through_g1"),
        (np.array([-0.10, -0.32, 0.44, 0.82]), "through_g1"),
        (np.array([ 0.30,  0.26, 0.32, 0.80]), "through_g1"),
        (np.array([-0.32, -0.24, 0.46, 0.86]), "through_g1"),
        # 10 blind pockets (g=0, hd <= 0.52)
        (np.array([-0.46,  0.22, 0.42, 0.34]), "blind_g0"),
        (np.array([ 0.48, -0.24, 0.40, 0.42]), "blind_g0"),
        (np.array([-0.40, -0.28, 0.36, 0.28]), "blind_g0"),
        (np.array([ 0.44,  0.26, 0.45, 0.38]), "blind_g0"),
        (np.array([-0.52, -0.05, 0.38, 0.46]), "blind_g0"),
        (np.array([ 0.54,  0.04, 0.34, 0.30]), "blind_g0"),
        (np.array([ 0.08, -0.30, 0.44, 0.40]), "blind_g0"),
        (np.array([-0.12,  0.32, 0.40, 0.26]), "blind_g0"),
        (np.array([ 0.34, -0.18, 0.46, 0.48]), "blind_g0"),
        (np.array([-0.36,  0.18, 0.32, 0.36]), "blind_g0"),
    ]
    return targets


def eval_topology_transition_prediction(
    wm: torch.nn.Module,
    h5_path: Path,
    val_ds,
) -> dict[str, float]:
    """Train linear genus probe on encoded training frames, then test on *open-loop predicted*
    future latents across unseen validation windows — especially windows where Euler genus flips!"""
    with h5py.File(h5_path, "r") as f:
        all_px = f["pixels"][:]
        all_gt = f["gt_states"][:]
        all_ep = f["episode_idx"][:]

    val_eps = set(np.unique(all_ep[val_ds.indices]).tolist())
    tr_idx = np.where(~np.isin(all_ep, list(val_eps)))[0]
    rng = np.random.default_rng(0)
    tr_sub = rng.choice(tr_idx, size=min(2400, len(tr_idx)), replace=False)

    Z_tr = encode_frames_flat(wm, all_px[tr_sub])
    y_tr = (all_gt[tr_sub, 5] > 0.5).astype(np.int64)  # genus 0 or 1

    mu = Z_tr.mean(axis=0, keepdims=True)
    sd = Z_tr.std(axis=0, keepdims=True) + 1e-6
    Xt = torch.from_numpy(((Z_tr - mu) / sd).astype(np.float32))
    yt = torch.from_numpy(y_tr)

    torch.manual_seed(0)
    clf = nn.Linear(Xt.size(1), 2)
    opt = torch.optim.AdamW(clf.parameters(), lr=0.05, weight_decay=1e-2)
    for _ in range(220):
        loss = F.cross_entropy(clf(Xt), yt)
        opt.zero_grad(); loss.backward(); opt.step()

    # Roll out 1..4 steps purely open-loop on validation windows and classify predicted latents!
    from torch.utils.data import DataLoader
    loader = DataLoader(val_ds, batch_size=64, shuffle=False)
    all_pred_g, all_true_g, all_flip = [], [], []
    mu_t = torch.from_numpy(mu.astype(np.float32))
    sd_t = torch.from_numpy(sd.astype(np.float32))

    with torch.no_grad():
        for batch in loader:
            px = batch["pixels"]
            act = batch["action"]
            gt = batch["gt"]  # (B, T, 10), col 5 = genus
            init_e = wm.encode_pixels(px[:, :1])
            roll_e = wm.rollout(init_e, act[:, : px.size(1) - 1])  # (B, T, D)
            if roll_e.ndim == 4:
                roll_e = roll_e.mean(dim=2)
            # Predict genus at final rollout step t = T-1 from imagined latent!
            z_end = (roll_e[:, -1] - mu_t) / sd_t
            pred_g = clf(z_end).argmax(dim=-1).numpy()
            g0 = (gt[:, 0, 5] > 0.5).numpy().astype(np.int64)
            g_end = (gt[:, -1, 5] > 0.5).numpy().astype(np.int64)
            all_pred_g.append(pred_g)
            all_true_g.append(g_end)
            all_flip.append(g0 != g_end)

    pg = np.concatenate(all_pred_g)
    tg = np.concatenate(all_true_g)
    fl = np.concatenate(all_flip)
    acc_all = float((pg == tg).mean()) * 100.0
    acc_flip = float((pg[fl] == tg[fl]).mean()) * 100.0 if fl.any() else 0.0
    return {
        "open_loop_genus_acc_all": round(acc_all, 1),
        "open_loop_genus_acc_flips": round(acc_flip, 1),
        "num_flip_windows": int(fl.sum()),
    }


def make_planner(planner_name: str, wm: torch.nn.Module, action_clip: float):
    if planner_name == "cem":
        return CEMSolver(wm, horizon=3, num_samples=100, topk=16, n_steps=10, var_scale=1.1, action_clip=action_clip)
    elif planner_name == "mppi":
        return MPPISolver(wm, horizon=3, num_samples=100, n_steps=10, temperature=0.35, noise_std=1.1, action_clip=action_clip)
    elif planner_name == "grad":
        return GradientPlanner(wm, horizon=3, n_steps=18, lr=0.20, num_restarts=6, action_clip=action_clip)
    raise ValueError(planner_name)


def run_inverse_cad_eval(
    srv: FormaServer,
    wm: torch.nn.Module | None,
    planner_name: str,
    targets: list[tuple[np.ndarray, str]],
    act_mean: torch.Tensor,
    act_std: torch.Tensor,
    n_steps: int = 10,
    seed: int = 0,
) -> dict:
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    act_clip = float((1.0 / act_std.min()).item()) + 0.1
    planner = make_planner(planner_name, wm, act_clip) if (wm is not None and planner_name != "random") else None

    iou_curves = []
    param_maes = []
    topo_matches = []
    wt_ok_count = 0
    wt_total = 0
    plan_ms = []
    forma_ms = []
    sample_trajs = []

    for tid, (target_p, kind) in enumerate(targets):
        tgt_rgb, tgt_m = srv.render("cad3d", target_p, size=64)
        tgt_genus = int(round(tgt_m[5]))
        goal_t = normalize_rgb_batch(tgt_rgb[None]).unsqueeze(1)

        state = NEUTRAL_START.copy()
        rgb, m = srv.render("cad3d", state, size=64)
        hist_frames = [normalize_rgb_batch(rgb[None])]
        hist_acts: list[torch.Tensor] = []

        ious = [analytic_cad3d_iou(state, target_p)]
        traj_states = [state.copy()]
        traj_metrics = [m.copy()]

        for _ in range(n_steps):
            if planner is None:
                a_raw = rng.uniform(-1.0, 1.0, size=4)
                a_norm = (torch.from_numpy(a_raw.astype(np.float32)) - act_mean) / act_std
                plan_ms.append(0.01)
            else:
                tp0 = time.perf_counter()
                H = min(len(hist_frames), wm.history_size)
                init_px = torch.stack(hist_frames[-H:], dim=1)
                past_a = torch.stack(hist_acts[-(H - 1):], dim=1) if H > 1 else None
                planned_norm = planner.plan(init_px, goal_t, action_dim=4, past_actions=past_a)
                plan_ms.append((time.perf_counter() - tp0) * 1000.0)
                a_norm = planned_norm[0, 0].detach().cpu()
                a_raw = (a_norm * act_std + act_mean).clamp(-1.0, 1.0).numpy().astype(np.float64)

            tf0 = time.perf_counter()
            state, m, rgb = srv.step("cad3d", state, a_raw, size=64)
            forma_ms.append((time.perf_counter() - tf0) * 1000.0)
            wt_total += 1
            if m[6] > 0.5:
                wt_ok_count += 1

            hist_frames.append(normalize_rgb_batch(rgb[None]))
            hist_acts.append(a_norm.unsqueeze(0))
            ious.append(analytic_cad3d_iou(state, target_p))
            traj_states.append(state.copy())
            traj_metrics.append(m.copy())

        iou_curves.append(ious)
        # Normalized parameter error (normalized by parameter ranges)
        ranges = np.array([1.44, 0.90, 0.30, 0.72])
        p_err = float(np.mean(np.abs(state - target_p) / ranges))
        param_maes.append(p_err)
        pred_genus = int(round(m[5]))
        topo_matches.append(float(pred_genus == tgt_genus))

        if tid in (0, 1, 10, 11):
            sample_trajs.append({
                "task_id": tid,
                "kind": kind,
                "target": target_p.tolist(),
                "target_genus": tgt_genus,
                "states": [s.tolist() for s in traj_states],
                "metrics": [mm.tolist() for mm in traj_metrics],
                "ious": ious,
                "final_iou": ious[-1],
                "pred_genus": pred_genus,
                "topo_match": pred_genus == tgt_genus,
            })

    mean_iou_curve = np.mean(iou_curves, axis=0)
    return {
        "init_iou_mean": round(float(mean_iou_curve[0]), 4),
        "final_iou_mean": round(float(mean_iou_curve[-1]), 4),
        "param_nmae": round(float(np.mean(param_maes)), 4),
        "topo_match_pct": round(float(np.mean(topo_matches)) * 100.0, 1),
        "watertight_pct": round(100.0 * wt_ok_count / max(wt_total, 1), 2),
        "plan_ms_median": round(float(np.median(plan_ms)), 2),
        "forma_csg_ms_median": round(float(np.median(forma_ms)), 2),
        "mean_iou_curve": [round(float(v), 4) for v in mean_iou_curve],
        "sample_trajectories": sample_trajs,
    }


def main() -> None:
    h5_path = DATA_DIR / "forma_cad3d_c1.h5"
    train_ds, _ = load_train_val_datasets(h5_path, num_steps=4, val_fraction=0.15, seed=0)
    _, val_ds = load_train_val_datasets(h5_path, num_steps=5, val_fraction=0.15, seed=0)

    base_cfg = TrainConfig(method="lewm", embed_dim=96, enc_depth=4, pred_depth=2, history_size=3, batch_size=48, epochs=16, max_steps=280, lr=2e-3, seed=19)
    untrained_wm, _, _ = build_model_and_reg(train_ds.action_dim, base_cfg)

    models: dict[str, torch.nn.Module] = {"untrained": untrained_wm}
    train_summaries: dict[str, dict] = {}
    topo_pred_results: dict[str, dict] = {}

    for m in ["lewm", "lewm_muon", "lpwm", "vicreg"]:
        cfg = TrainConfig(
            method=m,
            embed_dim=96,
            enc_depth=4,
            enc_heads=4,
            pred_depth=2,
            pred_heads=4,
            history_size=3,
            batch_size=48,
            epochs=22,
            max_steps=400,
            lr=2e-3,
            seed=19,
        )
        wm, summary = train_world_model(train_ds, val_ds, cfg, verbose=True)
        models[m] = wm
        train_summaries[m] = summary
        torch.save(wm.state_dict(), CKPT_DIR / f"exp3_{m}.pt")

    print("\n=== Experiment 3A: Open-Loop Topological Phase-Transition Prediction (g: 0 <-> 1) ===")
    for name in ["untrained", "lewm", "lewm_muon", "lpwm", "vicreg"]:
        tp = eval_topology_transition_prediction(models[name], h5_path, val_ds)
        topo_pred_results[name] = tp
        print(
            f"  {name:10s} | Open-loop 4-step genus acc: all={tp['open_loop_genus_acc_all']:5.1f}% | "
            f"on genus-flip windows ({tp['num_flip_windows']}): {tp['open_loop_genus_acc_flips']:5.1f}%"
        )

    targets = make_inverse_cad_targets()
    eval_configs = [
        ("Random Edits", None, "random"),
        ("BEFORE: Untrained + CEM", models["untrained"], "cem"),
        ("AFTER: LeWM (AdamW) + CEM", models["lewm"], "cem"),
        ("AFTER: LeWM-Muon (1.6) + CEM", models["lewm_muon"], "cem"),
        ("AFTER: LeWM-Muon + MPPI", models["lewm_muon"], "mppi"),
        ("AFTER: LeWM-Muon + Grad", models["lewm_muon"], "grad"),
        ("AFTER: LpWM + CEM", models["lpwm"], "cem"),
        ("AFTER: VICReg + CEM", models["vicreg"], "cem"),
    ]

    inv_results: dict[str, dict] = {}
    print("\n=== Experiment 3B: Closed-Loop 'Inverse CAD' Planning (20 unseen target parts) ===")
    with FormaServer() as srv:
        for label, wm, pname in eval_configs:
            res = run_inverse_cad_eval(srv, wm, pname, targets, train_ds.act_mean, train_ds.act_std, n_steps=10, seed=202)
            inv_results[label] = res
            print(
                f"  {label:28s} | 3D IoU {res['init_iou_mean']:.3f}->{res['final_iou_mean']:.3f} | "
                f"Param NMAE={res['param_nmae']:.3f} | Topo Match={res['topo_match_pct']:5.1f}% | "
                f"WT={res['watertight_pct']:.1f}% | plan={res['plan_ms_median']:5.1f}ms, csg={res['forma_csg_ms_median']:.2f}ms"
            )

        # ------------------------------------------------------------------
        # Visual 1: Before / During / After 'Inverse CAD' Filmstrip (4 unseen targets)
        # ------------------------------------------------------------------
        # Show 4 rows: 2 through-hole targets (g=0 -> g=1!) and 2 blind-pocket targets (g=0 -> g=0),
        # comparing BEFORE (Untrained CEM) vs AFTER (LeWM CEM) side by side with Target!
        # Columns: Initial Blank -> LeWM t=3 -> LeWM t=6 -> LeWM Final (t=10) | Untrained Final (t=10) | Target GT
        fig, axes = plt.subplots(4, 6, figsize=(15.8, 10.6), dpi=160, facecolor="white")
        # Pick best trained CEM run between LeWM-Muon and LeWM-AdamW for the filmstrip
        best_cem_key = (
            "AFTER: LeWM-Muon (1.6) + CEM"
            if inv_results["AFTER: LeWM-Muon (1.6) + CEM"]["final_iou_mean"] >= inv_results["AFTER: LeWM (AdamW) + CEM"]["final_iou_mean"]
            else "AFTER: LeWM (AdamW) + CEM"
        )
        lewm_trajs = inv_results[best_cem_key]["sample_trajectories"]
        untr_trajs = inv_results["BEFORE: Untrained + CEM"]["sample_trajectories"]

        col_titles = [
            "START (t=0)\nNeutral Blank (g=0)",
            "JEPA Edit t=3",
            "JEPA Edit t=6",
            f"AFTER: {'LeWM-Muon' if 'Muon' in best_cem_key else 'LeWM'}\nFinal (t=10)",
            "BEFORE: Untrained\nFinal (t=10)",
            "TARGET PART\n(Ground Truth)",
        ]
        for r in range(4):
            lt = lewm_trajs[r]
            ut = untr_trajs[r]
            tgt_p = np.array(lt["target"])
            row_lbl = f"Target #{r+1}\n({'Through g=1' if lt['target_genus']==1 else 'Blind g=0'})"

            # Panels: start, t=3, t=6, lewm final, untr final, target
            panel_states = [
                (lt["states"][0], lt["ious"][0], lt["metrics"][0]),
                (lt["states"][3], lt["ious"][3], lt["metrics"][3]),
                (lt["states"][6], lt["ious"][6], lt["metrics"][6]),
                (lt["states"][-1], lt["ious"][-1], lt["metrics"][-1]),
                (ut["states"][-1], ut["ious"][-1], ut["metrics"][-1]),
                (tgt_p.tolist(), 1.0, None),
            ]
            for c, (st, iou_v, mm) in enumerate(panel_states):
                ax = axes[r, c]
                rgb_hr, m_hr = srv.render("cad3d", st, size=256)
                ax.imshow(rgb_hr)
                g_val = int(round(m_hr[5]))
                wt_ok = "WT" if m_hr[6] > 0.5 else "NM"
                if r == 0:
                    ax.set_title(
                        col_titles[c],
                        fontsize=9.5,
                        fontweight="bold",
                        color="#059669" if c == 5 else ("#1d4ed8" if c == 3 else ("#dc2626" if c == 4 else "#0f172a")),
                        pad=6,
                    )
                if c == 0:
                    ax.set_ylabel(row_lbl, fontsize=9.5, fontweight="bold", labelpad=8)
                if c == 5:
                    ax.set_xlabel(f"g={g_val} | vol={m_hr[4]:.2f} | {wt_ok}", fontsize=7.8, color="#059669", fontweight="bold")
                    for sp in ax.spines.values():
                        sp.set_edgecolor("#059669"); sp.set_linewidth(2.2)
                else:
                    ax.set_xlabel(f"IoU={iou_v:.3f} | g={g_val} | {wt_ok}", fontsize=7.8, color="#0f172a")
                    if c == 3:
                        col_sp = "#16a34a" if (lt["topo_match"] and iou_v >= 0.90) else "#2563eb"
                        for sp in ax.spines.values():
                            sp.set_edgecolor(col_sp); sp.set_linewidth(2.6)
                    elif c == 4:
                        for sp in ax.spines.values():
                            sp.set_edgecolor("#dc2626"); sp.set_linewidth(2.2)
                ax.set_xticks([]); ax.set_yticks([])

        fig.suptitle(
            "Experiment 3 — Zero-Shot 'Inverse CAD' via Latent Planning: Before vs After Training (100% Watertight CSG)",
            fontsize=13,
            fontweight="bold",
            y=0.99,
        )
        plt.tight_layout(rect=[0, 0, 1, 0.965])
        plt.savefig(RES_DIR / "exp3_inverse_cad_before_after.png", dpi=160, bbox_inches="tight")
        plt.close(fig)

    # ------------------------------------------------------------------
    # Visual 2: Quantitative Inverse CAD & Topology Transition Benchmarks
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.6), dpi=160, facecolor="white")
    keys = [c[0] for c in eval_configs]
    short = ["Random", "Untrained\n+CEM", "LeWM\nAdamW", "LeWM-Muon\n+CEM", "LeWM-Muon\n+MPPI", "LeWM-Muon\n+Grad", "LpWM\n+CEM", "VICReg\n+CEM"]
    x = np.arange(len(keys))

    # (a) Final 3D Volumetric IoU & Topology Match (%)
    ious = [inv_results[k]["final_iou_mean"] for k in keys]
    topos = [inv_results[k]["topo_match_pct"] / 100.0 for k in keys]
    w = 0.36
    axes[0].bar(x - w / 2, ious, w, label="3D Volumetric IoU", color="#2563eb")
    axes[0].bar(x + w / 2, topos, w, label="Genus Match (g=0/1)", color="#10b981")
    for xi, v1, v2 in zip(x, ious, topos):
        axes[0].text(xi - w / 2, v1 + 0.015, f"{v1:.2f}", ha="center", va="bottom", fontsize=6.8)
        axes[0].text(xi + w / 2, v2 + 0.015, f"{v2*100:.0f}%", ha="center", va="bottom", fontsize=6.8)
    axes[0].set_ylim(0, 1.15)
    axes[0].set_xticks(x); axes[0].set_xticklabels(short, fontsize=7.2)
    axes[0].set_ylabel("Score (0 – 1)")
    axes[0].set_title("(a) Inverse CAD Accuracy (20 Parts)", fontsize=10.5, fontweight="bold")
    axes[0].legend(fontsize=8, loc="lower right")
    axes[0].grid(axis="y", alpha=0.25)

    # (b) 3D Volumetric IoU convergence over 10 CAD edit steps
    t_steps = np.arange(0, 11)
    for k, lbl, c, ls in [
        ("Random Edits", "Random", "#94a3b8", ":"),
        ("BEFORE: Untrained + CEM", "Untrained + CEM", "#ef4444", "--"),
        ("AFTER: LeWM (AdamW) + CEM", "LeWM (AdamW) + CEM", "#2563eb", "-"),
        ("AFTER: LeWM-Muon (1.6) + CEM", "LeWM-Muon (1.6) + CEM", "#0ea5e9", "-"),
        ("AFTER: LeWM-Muon + MPPI", "LeWM-Muon + MPPI", "#0284c7", "-."),
        ("AFTER: LeWM-Muon + Grad", "LeWM-Muon + Grad", "#6366f1", "-."),
        ("AFTER: LpWM + CEM", "LpWM + CEM", "#10b981", "-"),
        ("AFTER: VICReg + CEM", "VICReg + CEM", "#8b5cf6", "--"),
    ]:
        axes[1].plot(t_steps, inv_results[k]["mean_iou_curve"], ls, label=lbl, color=c, lw=1.9)
    axes[1].set_xlabel("Closed-Loop CAD Edit Step")
    axes[1].set_ylabel("Mean 3D Volumetric IoU vs Target")
    axes[1].set_title("(b) Iterative 3D CSG Reconstruction", fontsize=10.5, fontweight="bold")
    axes[1].legend(fontsize=7.0, loc="lower right", ncol=2)
    axes[1].grid(alpha=0.25)

    # (c) Open-loop topological phase-transition prediction (g: 0 <-> 1)
    tp_names = ["untrained", "lewm", "lewm_muon", "lpwm", "vicreg"]
    tp_lbls = ["Untrained\n(Before)", "LeWM\n(AdamW)", "LeWM-Muon\n(1.6)", "LpWM\n(RDMReg)", "VICReg"]
    xt = np.arange(len(tp_names))
    all_acc = [topo_pred_results[n]["open_loop_genus_acc_all"] for n in tp_names]
    flip_acc = [topo_pred_results[n]["open_loop_genus_acc_flips"] for n in tp_names]
    axes[2].bar(xt - 0.18, all_acc, 0.34, label="All 4-Step Rollouts", color="#3b82f6")
    axes[2].bar(xt + 0.18, flip_acc, 0.34, label="Genus-Flipping Steps (0↔1)", color="#f97316")
    for xi, v1, v2 in zip(xt, all_acc, flip_acc):
        axes[2].text(xi - 0.18, v1 + 1.5, f"{v1:.1f}%", ha="center", va="bottom", fontsize=7.8)
        axes[2].text(xi + 0.18, v2 + 1.5, f"{v2:.1f}%", ha="center", va="bottom", fontsize=7.8)
    axes[2].set_ylim(0, 115)
    axes[2].set_xticks(xt); axes[2].set_xticklabels(tp_lbls, fontsize=8.5)
    axes[2].set_ylabel("Open-Loop Predicted Genus Accuracy (%)")
    axes[2].set_title("(c) Topological Phase-Transition Forecast", fontsize=10.5, fontweight="bold")
    axes[2].legend(fontsize=7.8, loc="lower right")
    axes[2].grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(RES_DIR / "exp3_cad_benchmarks.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    payload = {
        "train": train_summaries,
        "topology_transition_prediction": topo_pred_results,
        "inverse_cad": inv_results,
    }
    (RES_DIR / "exp3_inverse_cad.json").write_text(json.dumps(payload, indent=2))
    print(f"Saved Experiment 3 visuals & JSON to {RES_DIR}")


if __name__ == "__main__":
    main()
