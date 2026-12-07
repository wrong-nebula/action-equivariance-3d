"""Experiment 4: 3D Geometry & Topology Probing of Frozen CleanJepa Representations."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR))

from forma_env import ensure_mpl_config, load_train_val_datasets
from train_utils import (
    TrainConfig,
    build_model_and_reg,
    encode_frames_flat,
    linear_cls_probe_metrics,
    patch_pca_and_spatial_coherence,
    pca_2d,
    ridge_probe_metrics,
    train_ijepa_ema_encoder,
    train_world_model,
)

ensure_mpl_config()
import matplotlib.pyplot as plt

DATA_DIR = EXP_DIR / "data"
RES_DIR = EXP_DIR / "results"
CKPT_DIR = EXP_DIR / "checkpoints"
RES_DIR.mkdir(parents=True, exist_ok=True)


def load_or_train_wm(
    ckpt_name: str,
    method: str,
    train_ds,
    val_ds,
    steps: int,
    seed: int,
) -> torch.nn.Module:
    cfg = TrainConfig(
        method=method,
        embed_dim=96,
        enc_depth=4,
        enc_heads=4,
        pred_depth=2,
        pred_heads=4,
        history_size=3,
        batch_size=48,
        epochs=16,
        max_steps=steps,
        lr=2e-3,
        seed=seed,
    )
    ckpt = CKPT_DIR / ckpt_name
    if ckpt.exists():
        wm, _, _ = build_model_and_reg(train_ds.action_dim, cfg)
        wm.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        print(f"Loaded cached checkpoint {ckpt_name}")
        return wm
    wm, _ = train_world_model(train_ds, val_ds, cfg, verbose=True)
    torch.save(wm.state_dict(), ckpt)
    return wm


def split_flat_frames(h5_path: Path, val_ds, n_train: int = 2400, n_val: int = 1000):
    with h5py.File(h5_path, "r") as f:
        px = f["pixels"][:]
        gt = f["gt_states"][:]
        ep = f["episode_idx"][:]
    val_eps = set(np.unique(ep[val_ds.indices]).tolist())
    val_mask = np.isin(ep, list(val_eps))
    train_mask = ~val_mask
    rng = np.random.default_rng(42)
    tr_idx = rng.choice(np.where(train_mask)[0], size=min(n_train, int(train_mask.sum())), replace=False)
    va_idx = rng.choice(np.where(val_mask)[0], size=min(n_val, int(val_mask.sum())), replace=False)
    return px[tr_idx], gt[tr_idx], px[va_idx], gt[va_idx]


def main() -> None:
    cad_h5 = DATA_DIR / "forma_cad3d_c1.h5"
    dock_h5 = DATA_DIR / "forma_dock3d_c1.h5"

    cad_tr_ds, cad_va_ds = load_train_val_datasets(cad_h5, num_steps=4, val_fraction=0.15, seed=0)
    dock_tr_ds, dock_va_ds = load_train_val_datasets(dock_h5, num_steps=4, val_fraction=0.15, seed=0)

    cad_tr_px, cad_tr_gt, cad_va_px, cad_va_gt = split_flat_frames(cad_h5, cad_va_ds)
    dock_tr_px, dock_tr_gt, dock_va_px, dock_va_gt = split_flat_frames(dock_h5, dock_va_ds)

    # Assemble 7 models for CAD3D and DOCK3D
    base_cad_cfg = TrainConfig(method="lewm", embed_dim=96, enc_depth=4, pred_depth=2, seed=19)
    base_dock_cfg = TrainConfig(method="lewm", embed_dim=96, enc_depth=4, pred_depth=2, seed=7)

    cad_models = {
        "Untrained (Before)": build_model_and_reg(cad_tr_ds.action_dim, base_cad_cfg)[0],
        "No-Reg (Collapse)": load_or_train_wm("exp4_cad_noreg.pt", "noreg", cad_tr_ds, cad_va_ds, steps=180, seed=19),
        "I-JEPA (EMA)": train_ijepa_ema_encoder(cad_tr_px, TrainConfig(embed_dim=96, enc_depth=4, batch_size=48, max_steps=160, seed=19))[0],
        "LeWM (AdamW)": load_or_train_wm("exp3_lewm.pt", "lewm", cad_tr_ds, cad_va_ds, steps=280, seed=19),
        "LeWM-Muon (1.6)": load_or_train_wm("exp3_lewm_muon.pt", "lewm_muon", cad_tr_ds, cad_va_ds, steps=280, seed=19),
        "LpWM (RDMReg)": load_or_train_wm("exp3_lpwm.pt", "lpwm", cad_tr_ds, cad_va_ds, steps=280, seed=19),
        "VICReg": load_or_train_wm("exp3_vicreg.pt", "vicreg", cad_tr_ds, cad_va_ds, steps=280, seed=19),
        "Token-JEPA (Patches)": load_or_train_wm("exp4_cad_token_jepa.pt", "token_jepa", cad_tr_ds, cad_va_ds, steps=200, seed=19),
    }

    dock_models = {
        "Untrained (Before)": build_model_and_reg(dock_tr_ds.action_dim, base_dock_cfg)[0],
        "No-Reg (Collapse)": load_or_train_wm("exp4_dock_noreg.pt", "noreg", dock_tr_ds, dock_va_ds, steps=180, seed=7),
        "I-JEPA (EMA)": train_ijepa_ema_encoder(dock_tr_px, TrainConfig(embed_dim=96, enc_depth=4, batch_size=48, max_steps=160, seed=7))[0],
        "LeWM (AdamW)": load_or_train_wm("exp2_lewm.pt", "lewm", dock_tr_ds, dock_va_ds, steps=280, seed=7),
        "LeWM-Muon (1.6)": load_or_train_wm("exp2_lewm_muon.pt", "lewm_muon", dock_tr_ds, dock_va_ds, steps=280, seed=7),
        "LpWM (RDMReg)": load_or_train_wm("exp2_lpwm.pt", "lpwm", dock_tr_ds, dock_va_ds, steps=280, seed=7),
        "VICReg": load_or_train_wm("exp4_dock_vicreg.pt", "vicreg", dock_tr_ds, dock_va_ds, steps=240, seed=7),
        "Token-JEPA (Patches)": load_or_train_wm("exp2_token_jepa.pt", "token_jepa", dock_tr_ds, dock_va_ds, steps=220, seed=7),
    }

    # Load cad3d 16x16 (hx, hd) sweep grid for topological PCA visualization
    gdir = DATA_DIR / "grid_cad3d_16_64"
    gmeta = json.loads((gdir / "meta.json").read_text())
    grid_cad_px = np.fromfile(gdir / "pixels.bin", dtype=np.uint8).reshape(gmeta["count"], gmeta["size"], gmeta["size"], 3)
    grid_cad_st = np.fromfile(gdir / "states.bin", dtype=np.float32).reshape(gmeta["count"], gmeta["metric_dim"])

    method_names = list(cad_models.keys())
    probe_names = [
        "CAD Volume (R²)",
        "Bore Radius (R²)",
        "Min Wall Thick. (R²)",
        "Section Area (R²)",
        "Euler Genus g (Acc)",
        "3D Peg Pose (R²)",
        "BVH Clearance (R²)",
        "Contact Class (Acc)",
    ]
    scores_mat = np.zeros((len(method_names), len(probe_names)), dtype=np.float64)
    detailed: dict[str, dict] = {}
    cad_grid_embs: dict[str, np.ndarray] = {}
    dock_val_embs: dict[str, np.ndarray] = {}

    print("\n=== Experiment 4: Exact Forma 3D Geometry & Topology Linear Probes ===")
    for mi, mname in enumerate(method_names):
        # CAD3D probes: gt cols = [0:hx, 1:hy, 2:hr, 3:hd, 4:volume, 5:genus, 6:wt, 7:min_wall, 8:sec_loops, 9:sec_area]
        Zc_tr = encode_frames_flat(cad_models[mname], cad_tr_px)
        Zc_va = encode_frames_flat(cad_models[mname], cad_va_px)
        cad_grid_embs[mname] = encode_frames_flat(cad_models[mname], grid_cad_px)

        p_vol = ridge_probe_metrics(Zc_tr, cad_tr_gt[:, 4], Zc_va, cad_va_gt[:, 4])
        p_hr = ridge_probe_metrics(Zc_tr, cad_tr_gt[:, 2], Zc_va, cad_va_gt[:, 2])
        p_wall = ridge_probe_metrics(Zc_tr, cad_tr_gt[:, 7], Zc_va, cad_va_gt[:, 7])
        p_sec = ridge_probe_metrics(Zc_tr, cad_tr_gt[:, 9], Zc_va, cad_va_gt[:, 9])
        p_gen = linear_cls_probe_metrics(Zc_tr, (cad_tr_gt[:, 5] > 0.5).astype(np.int64), Zc_va, (cad_va_gt[:, 5] > 0.5).astype(np.int64), num_classes=2)

        # DOCK3D probes: gt cols = [0:x, 1:y, 2:z, 3:dist_socket, 4:clr_socket, 5:contact_socket, 6:clr_obs, 7:contact_obs]
        Zd_tr = encode_frames_flat(dock_models[mname], dock_tr_px)
        Zd_va = encode_frames_flat(dock_models[mname], dock_va_px)
        dock_val_embs[mname] = Zd_va

        p_pose = ridge_probe_metrics(Zd_tr, dock_tr_gt[:, 0:3], Zd_va, dock_va_gt[:, 0:3])
        p_clr = ridge_probe_metrics(Zd_tr, dock_tr_gt[:, 4], Zd_va, dock_va_gt[:, 4])
        p_cnt = linear_cls_probe_metrics(Zd_tr, np.rint(dock_tr_gt[:, 5]).astype(np.int64), Zd_va, np.rint(dock_va_gt[:, 5]).astype(np.int64), num_classes=4)

        row = [
            max(p_vol["r2"], 0.0),
            max(p_hr["r2"], 0.0),
            max(p_wall["r2"], 0.0),
            max(p_sec["r2"], 0.0),
            p_gen["acc"],
            max(p_pose["r2"], 0.0),
            max(p_clr["r2"], 0.0),
            p_cnt["acc"],
        ]
        scores_mat[mi] = row
        detailed[mname] = {
            "cad_volume_r2": round(p_vol["r2"], 4),
            "cad_bore_r_r2": round(p_hr["r2"], 4),
            "cad_min_wall_r2": round(p_wall["r2"], 4),
            "cad_section_area_r2": round(p_sec["r2"], 4),
            "cad_genus_acc": round(p_gen["acc"], 4),
            "cad_genus_f1": round(p_gen["macro_f1"], 4),
            "dock_pose_r2": round(p_pose["r2"], 4),
            "dock_clearance_r2": round(p_clr["r2"], 4),
            "dock_contact_acc": round(p_cnt["acc"], 4),
            "dock_contact_f1": round(p_cnt["macro_f1"], 4),
            "mean_score": round(float(np.mean(row)), 4),
        }
        print(
            f"  {mname:20s} | Vol={row[0]:.2f} BoreR={row[1]:.2f} Wall={row[2]:.2f} Sec={row[3]:.2f} "
            f"Genus={row[4]*100:4.1f}% | Pose={row[5]:.2f} Clr={row[6]:.2f} Contact={row[7]*100:4.1f}% | Mean={np.mean(row):.3f}"
        )

    (RES_DIR / "exp4_geometry_probes.json").write_text(json.dumps(detailed, indent=2))

    # ------------------------------------------------------------------
    # Visual 1: Annotated 3D Geometry & Topology Probe Heatmap + Aggregate Score
    # ------------------------------------------------------------------
    fig, (ax_hm, ax_bar) = plt.subplots(1, 2, figsize=(15.5, 5.4), dpi=160, gridspec_kw={"width_ratios": [2.2, 1.0]}, facecolor="white")
    im = ax_hm.imshow(scores_mat, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
    ax_hm.set_xticks(np.arange(len(probe_names)))
    ax_hm.set_xticklabels(probe_names, rotation=26, ha="right", fontsize=8.8)
    ax_hm.set_yticks(np.arange(len(method_names)))
    ax_hm.set_yticklabels(method_names, fontsize=9.2, fontweight="bold")
    for r in range(len(method_names)):
        for c in range(len(probe_names)):
            val = scores_mat[r, c]
            txt = f"{val*100:.0f}%" if "Acc" in probe_names[c] else f"{val:.2f}"
            ax_hm.text(c, r, txt, ha="center", va="center", fontsize=8.8, fontweight="bold", color="white" if val > 0.58 else "#0f172a")
    ax_hm.axvline(4.5, color="#f59e0b", lw=2.2, linestyle="--")
    ax_hm.set_title("(a) Frozen Linear Probes on Exact Forma 3D Ground-Truth Invariants", fontsize=11, fontweight="bold", pad=10)
    plt.colorbar(im, ax=ax_hm, fraction=0.025, pad=0.02, label="Probe Score (R² or Accuracy)")

    means = scores_mat.mean(axis=1)
    y_pos = np.arange(len(method_names))
    bar_cols = ["#94a3b8", "#ef4444", "#f59e0b", "#2563eb", "#0ea5e9", "#10b981", "#8b5cf6", "#0891b2"]
    ax_bar.barh(y_pos, means, color=bar_cols, edgecolor="white", height=0.62)
    ax_bar.invert_yaxis()
    for yi, mv in zip(y_pos, means):
        ax_bar.text(mv + 0.015, yi, f"{mv:.3f}", va="center", fontsize=9, fontweight="bold")
    ax_bar.set_xlim(0, 1.08)
    ax_bar.set_yticks(y_pos); ax_bar.set_yticklabels([""] * len(method_names))
    ax_bar.set_xlabel("Mean 3D Geometry & Topology Score")
    ax_bar.set_title("(b) Overall 3D Grounding (Before vs After)", fontsize=11, fontweight="bold", pad=10)
    ax_bar.grid(axis="x", alpha=0.25)

    plt.tight_layout()
    plt.savefig(RES_DIR / "exp4_geometry_probe_heatmap.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Visual 2: Topology & Contact Separation in Latent Space (Before vs After)
    # ------------------------------------------------------------------
    show_methods = [
        ("Untrained (Before)", "BEFORE: Untrained ViT"),
        ("No-Reg (Collapse)", "No-Reg (Collapsed)"),
        ("I-JEPA (EMA)", "I-JEPA (Masked EMA)"),
        ("LeWM (AdamW)", "AFTER: LeWM (AdamW)"),
        ("LeWM-Muon (1.6)", "AFTER: LeWM-Muon (1.6)"),
    ]
    fig, axes = plt.subplots(2, 5, figsize=(15.5, 6.6), dpi=160, facecolor="white")
    genus_lbl = (grid_cad_st[:, 5] > 0.5).astype(int)
    genus_cols = np.where(genus_lbl == 1, "#10b981", "#2563eb")

    contact_lbl = np.rint(dock_va_gt[:, 5]).astype(int)
    c_palette = np.array(["#64748b", "#f59e0b", "#10b981", "#ef4444"])
    contact_cols = c_palette[np.clip(contact_lbl, 0, 3)]

    for col, (mkey, title) in enumerate(show_methods):
        # Top: CAD3D Euler Genus g=0 vs g=1
        ax = axes[0, col]
        p2, _ = pca_2d(cad_grid_embs[mkey])
        ax.scatter(p2[:, 0], p2[:, 1], c=genus_cols, s=22, alpha=0.9, edgecolors="white", linewidths=0.35)
        ax.set_title(title, fontsize=10, fontweight="bold", pad=5)
        ax.set_xlabel(f"Genus Acc = {detailed[mkey]['cad_genus_acc']*100:.1f}%", fontsize=8.5, color="#0f172a")
        ax.set_xticks([]); ax.set_yticks([])
        if col == 0:
            ax.set_ylabel("CAD3D Topology\nBlue=g:0 | Green=g:1", fontsize=9, fontweight="bold")

        # Bottom: DOCK3D BVH Contact Class
        ax2 = axes[1, col]
        p2d, _ = pca_2d(dock_val_embs[mkey])
        ax2.scatter(p2d[:, 0], p2d[:, 1], c=contact_cols, s=11, alpha=0.72, linewidths=0)
        ax2.set_xlabel(f"Contact Acc = {detailed[mkey]['dock_contact_acc']*100:.1f}%", fontsize=8.5, color="#0f172a")
        ax2.set_xticks([]); ax2.set_yticks([])
        if col == 0:
            ax2.set_ylabel("DOCK3D Contact\nGray=Disj | Amb=Gap | Grn=Cont | Red=Int", fontsize=8, fontweight="bold")

    fig.suptitle(
        "Experiment 4 — Emergent 3D Topological (Euler Genus) & BVH Contact Structure in JEPA Latent Space",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(RES_DIR / "exp4_topology_embeddings.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Visual 3 (arXiv:2612.06223): Patch-Token PCA RGB Maps & Spatial Coherence
    # ------------------------------------------------------------------
    patch_methods = [
        ("Untrained (Before)", "BEFORE:\nUntrained ViT"),
        ("No-Reg (Collapse)", "No-Reg\n(Collapsed)"),
        ("I-JEPA (EMA)", "I-JEPA\n(EMA)"),
        ("LeWM (AdamW)", "LeWM\n(AdamW 0.09)"),
        ("LeWM-Muon (1.6)", "LeWM-Muon\n(1.6, 0.06)"),
        ("LpWM (RDMReg)", "LpWM\n(RDMReg)"),
    ]
    coherence_stats: dict[str, dict[str, float]] = {}
    cad_sample_px = cad_va_px[:64]
    dock_sample_px = dock_va_px[:64]

    # Pick 2 visually rich frames from cad3d (one g=0, one g=1) and 2 from dock3d
    idx_g0 = int(np.where(cad_va_gt[:64, 5] < 0.5)[0][0])
    idx_g1 = int(np.where(cad_va_gt[:64, 5] > 0.5)[0][0])
    idx_d0, idx_d1 = 0, 5

    fig, axes = plt.subplots(4, len(patch_methods) + 1, figsize=(15.5, 9.2), dpi=160, facecolor="white")
    row_specs = [
        ("CAD3D Blind (g=0)", cad_sample_px[idx_g0], "cad", idx_g0),
        ("CAD3D Through (g=1)", cad_sample_px[idx_g1], "cad", idx_g1),
        ("DOCK3D Frame A", dock_sample_px[idx_d0], "dock", idx_d0),
        ("DOCK3D Frame B", dock_sample_px[idx_d1], "dock", idx_d1),
    ]
    for r, (rlabel, rgb_in, _, _) in enumerate(row_specs):
        axes[r, 0].imshow(rgb_in)
        axes[r, 0].set_ylabel(rlabel, fontsize=9, fontweight="bold")
        if r == 0:
            axes[r, 0].set_title("Input 64×64\nForma Render", fontsize=9.2, fontweight="bold")
        axes[r, 0].set_xticks([]); axes[r, 0].set_yticks([])

    print("\n=== Experiment 4B (arXiv:2612.06223): Patch-Token Spatial Coherence ===")
    for col, (mkey, mtitle) in enumerate(patch_methods, start=1):
        cad_maps, cad_coh = patch_pca_and_spatial_coherence(cad_models[mkey], cad_sample_px)
        dock_maps, dock_coh = patch_pca_and_spatial_coherence(dock_models[mkey], dock_sample_px)
        coherence_stats[mkey] = {"cad3d_coherence": round(cad_coh, 4), "dock3d_coherence": round(dock_coh, 4)}
        print(f"  {mkey:20s} | CAD3D coherence={cad_coh:+.4f} | DOCK3D coherence={dock_coh:+.4f}")

        for r, (_, _, dom, idx_i) in enumerate(row_specs):
            ax = axes[r, col]
            pmap = cad_maps[idx_i] if dom == "cad" else dock_maps[idx_i]
            coh = cad_coh if dom == "cad" else dock_coh
            ax.imshow(pmap, interpolation="nearest")
            if r == 0:
                ax.set_title(mtitle, fontsize=9.2, fontweight="bold")
            if r in (1, 3):
                ax.set_xlabel(f"coh={coh:+.3f}", fontsize=8.0, color="#0f172a")
            ax.set_xticks([]); ax.set_yticks([])

    fig.suptitle(
        "Experiment 4B (arXiv:2612.06223) — Final-Layer Patch-Token PCA RGB & Spatial Coherence (Before vs After)",
        fontsize=12.8,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(RES_DIR / "exp4_patch_pca_coherence.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Append coherence to exp4 JSON
    detailed["_patch_spatial_coherence"] = coherence_stats
    (RES_DIR / "exp4_geometry_probes.json").write_text(json.dumps(detailed, indent=2))
    print(f"Saved Experiment 4 visuals & JSON to {RES_DIR}")


if __name__ == "__main__":
    main()
