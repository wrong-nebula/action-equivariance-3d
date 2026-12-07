"""Move 2 (Part 2): Zero-Shot Dual-Process CNC + FDM Visual DFM Screening & 4-Way Process Routing.

Evaluates frozen 4-view `tomo12` patch_mean_max representations from:
  1. Untrained ViT-Tiny-p8 (3.65M)
  2. Exp 7b Model B (model_b_morph_patch.pt, 3.65M)
  3. Forma-DFM-Tiny-v2 (forma_dfm_tiny_v2_frozen_dino.pt, 3.65M)

Zero retraining — pure zero-shot linear transfer of frozen 3D CAD representations
to brand-new `forma-cad` 3-axis CNC machining physics alongside `forma-print` FDM DFM.
"""

from __future__ import annotations

import gc
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
EXP_ROOT = SCRIPT_DIR.parent
WORKTREE_ROOT = EXP_ROOT.parent.parent
COLAB_DIR = EXP_ROOT / "colab_scale_exp4"
for _p in (str(EXP_ROOT), str(COLAB_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("MPLCONFIGDIR", str(EXP_ROOT / ".mplconfig"))

from cleanjepa.utils import eval_mode
from exp7b_equivariance_showdown import build_vit_tiny_p8_wm, norm_u8_chw

FORMA_JEPA_BIN = WORKTREE_ROOT / "target" / "release" / "forma-jepa"
REAL_MESH_DIR = EXP_ROOT / "data" / "real_meshes_pool"
MODEL_B_CKPT = EXP_ROOT / "results" / "exp7b_equivariance_showdown" / "checkpoints" / "model_b_morph_patch.pt"
TINY_V2_CKPT = EXP_ROOT / "results" / "track1_tomo_distill_cascade" / "checkpoints" / "forma_dfm_tiny_v2_frozen_dino.pt"

OUT_JSON = SCRIPT_DIR / "move2_dual_cnc_fdm.json"
EXAMPLES_NPZ = SCRIPT_DIR / "_example_quartets.npz"

PROCESS_LABELS = ["Neither", "FDM_Only", "CNC_Only", "Both"]

CNC_CHECKS: list[tuple[str, int]] = [
    ("cnc_machinable", 11),
    ("watertight_solid", 14),
    ("bore_depth_ratio", 15),
    ("internal_corner_radius", 16),
    ("thin_wall_chatter", 17),
    ("standard_drill_size", 18),
    ("setup_accessibility", 19),
]

FDM_CHECKS: list[tuple[str, int]] = [
    ("fdm_printable", 1),
    ("overhangs", 2),
    ("bridges", 3),
    ("thin_wall", 4),
    ("bed_adhesion", 5),
]

C_GRID = [1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0, 10.0]


def resize_bchw(x: torch.Tensor, size: int) -> torch.Tensor:
    if x.shape[-1] == size and x.shape[-2] == size:
        return x
    return F.interpolate(x, size=(size, size), mode="area")


@torch.no_grad()
def extract_vit_4view_pmm(
    wm: torch.nn.Module,
    pixels_u8: np.ndarray,
    device: torch.device,
    batch_parts: int = 32,
) -> np.ndarray:
    """Extract 4-view [CLS, mean(patches), max(patches)] embeddings -> (N, 4 * 3 * D)."""
    n_parts, n_views, h, w, c = pixels_u8.shape
    target_sz = int(wm.encoder.img_size)  # type: ignore[attr-defined]
    out: list[np.ndarray] = []
    with eval_mode(wm):
        for i in range(0, n_parts, batch_parts):
            chunk = np.ascontiguousarray(pixels_u8[i : i + batch_parts]).reshape(-1, h, w, c)
            x = norm_u8_chw(chunk, device)
            x = resize_bchw(x, target_sz)
            all_tok = wm.encoder(x, return_tokens="all", pool=1)  # type: ignore[attr-defined]
            cls_tok = all_tok[:, 0]
            patches = all_tok[:, 1:]
            pmm = torch.cat([cls_tok, patches.mean(dim=1), patches.max(dim=1).values], dim=-1)
            out.append(pmm.float().cpu().numpy().reshape(-1, n_views * pmm.shape[-1]))
    return np.concatenate(out, axis=0)


def generate_dual_procedural(
    episodes: int, size: int, seed: int, tmp_dir: Path
) -> dict[str, Any]:
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [
            str(FORMA_JEPA_BIN),
            "generate-dual-dfm",
            "--episodes", str(episodes),
            "--size", str(size),
            "--seed", str(seed),
            "--slice-mode", "tomo12",
            "--out", str(tmp_dir),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    meta = json.loads(proc.stdout)
    px_path = tmp_dir / "pixels.bin"
    st_path = tmp_dir / "dual_states.bin"
    px = np.fromfile(px_path, dtype=np.uint8).reshape(episodes, 4, size, size, 3)
    st = np.fromfile(st_path, dtype=np.float32).reshape(episodes, int(meta["metric_dim"]))
    # Strict disk hygiene: delete large pixels.bin immediately after loading into RAM!
    px_path.unlink(missing_ok=True)
    st_path.unlink(missing_ok=True)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    return {"pixels": px, "states": st, "meta": meta}


def audit_dual_real_meshes(
    mesh_dir: Path, size: int, orient_set: int, scales: list[float], tmp_dir: Path
) -> dict[str, Any]:
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [
            str(FORMA_JEPA_BIN),
            "audit-dual-dfm",
            "--mesh-dir", str(mesh_dir),
            "--size", str(size),
            "--slice-mode", "tomo12",
            "--orient-set", str(orient_set),
            "--scales", ",".join(str(s) for s in scales),
            "--out", str(tmp_dir),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    summary = json.loads(proc.stdout)
    manifest = json.loads((tmp_dir / "manifest.json").read_text(encoding="utf-8"))
    n_cfg = int(manifest["num_configs"])
    px_path = tmp_dir / "pixels.bin"
    st_path = tmp_dir / "dual_states.bin"
    px = np.fromfile(px_path, dtype=np.uint8).reshape(n_cfg, 4, size, size, 3)
    st = np.fromfile(st_path, dtype=np.float32).reshape(n_cfg, int(manifest["metric_dim"]))
    # Strict disk hygiene: delete large pixels.bin immediately after loading into RAM!
    px_path.unlink(missing_ok=True)
    st_path.unlink(missing_ok=True)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    return {"pixels": px, "states": st, "manifest": manifest, "summary": summary}


def fit_binary_l2_cv(
    X_tr: np.ndarray, y_tr: np.ndarray, seed: int = 42
) -> tuple[StandardScaler, LogisticRegression, float, float] | None:
    """Fit 5-fold Stratified CV L2 logistic probe strictly on procedural train split."""
    if len(np.unique(y_tr)) < 2:
        return None
    min_class = int(min(np.sum(y_tr == 0), np.sum(y_tr == 1)))
    if min_class < 5:
        return None

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X_tr)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    best_c = 0.1
    best_score = -1.0
    for c_val in C_GRID:
        fold_aucs = []
        for tr_i, va_i in skf.split(Xs, y_tr):
            clf = LogisticRegression(C=c_val, max_iter=1000, solver="lbfgs")
            clf.fit(Xs[tr_i], y_tr[tr_i])
            p = clf.predict_proba(Xs[va_i])[:, 1]
            fold_aucs.append(float(roc_auc_score(y_tr[va_i], p)))
        mean_auc = float(np.mean(fold_aucs))
        if mean_auc > best_score:
            best_score = mean_auc
            best_c = c_val

    final_clf = LogisticRegression(C=best_c, max_iter=1000, solver="lbfgs")
    final_clf.fit(Xs, y_tr)
    return scaler, final_clf, best_c, best_score


def fit_multiclass_l2_cv(
    X_tr: np.ndarray, y_tr: np.ndarray, seed: int = 42
) -> tuple[StandardScaler, LogisticRegression, float, float]:
    """Fit 5-fold Stratified CV L2 multinomial probe for 4-way process routing."""
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X_tr)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    best_c = 0.1
    best_f1 = -1.0
    for c_val in C_GRID:
        fold_f1s = []
        for tr_i, va_i in skf.split(Xs, y_tr):
            clf = LogisticRegression(C=c_val, max_iter=1200, solver="lbfgs")
            clf.fit(Xs[tr_i], y_tr[tr_i])
            pred = clf.predict(Xs[va_i])
            fold_f1s.append(float(f1_score(y_tr[va_i], pred, average="macro", zero_division=0)))
        mf1 = float(np.mean(fold_f1s))
        if mf1 > best_f1:
            best_f1 = mf1
            best_c = c_val

    final_clf = LogisticRegression(C=best_c, max_iter=1200, solver="lbfgs")
    final_clf.fit(Xs, y_tr)
    return scaler, final_clf, best_c, best_f1


def safe_auroc(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    if len(np.unique(y_true)) < 2:
        return None
    return float(roc_auc_score(y_true, scores))


def paired_bootstrap_binary(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    y_true: np.ndarray,
    clusters: np.ndarray | None = None,
    n_boot: int = 500,
    seed: int = 101,
) -> dict[str, Any]:
    """500-resample paired bootstrap CI & two-sided p-value for AUROC(A) - AUROC(B)."""
    rng = np.random.default_rng(seed)
    deltas = []
    if clusters is None:
        n = len(y_true)
        for _ in range(n_boot):
            idx = rng.integers(0, n, size=n)
            yb = y_true[idx]
            if len(np.unique(yb)) < 2:
                continue
            deltas.append(float(roc_auc_score(yb, scores_a[idx]) - roc_auc_score(yb, scores_b[idx])))
    else:
        uniq = np.unique(clusters)
        by_c = {c: np.where(clusters == c)[0] for c in uniq}
        for _ in range(n_boot):
            chosen = rng.choice(uniq, size=len(uniq), replace=True)
            idx = np.concatenate([by_c[c] for c in chosen])
            yb = y_true[idx]
            if len(np.unique(yb)) < 2:
                continue
            deltas.append(float(roc_auc_score(yb, scores_a[idx]) - roc_auc_score(yb, scores_b[idx])))
    arr = np.asarray(deltas, dtype=np.float64)
    if len(arr) == 0:
        return {"delta_mean": None, "ci95": [None, None], "p_two_sided": None, "n_valid": 0}
    p_lo = float(np.mean(arr <= 0.0))
    p_hi = float(np.mean(arr >= 0.0))
    p_two = float(min(1.0, 2.0 * min(p_lo, p_hi)))
    return {
        "delta_mean": round(float(arr.mean()), 4),
        "ci95": [round(float(np.percentile(arr, 2.5)), 4), round(float(np.percentile(arr, 97.5)), 4)],
        "p_two_sided": round(p_two, 5),
        "n_valid": int(len(arr)),
    }


def paired_bootstrap_mean_auroc(
    probs_a: dict[str, np.ndarray],
    probs_b: dict[str, np.ndarray],
    ys: dict[str, np.ndarray],
    active_keys: list[str],
    clusters: np.ndarray | None = None,
    n_boot: int = 500,
    seed: int = 202,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    deltas = []
    n_ref = len(ys[active_keys[0]])
    if clusters is not None:
        uniq = np.unique(clusters)
        by_c = {c: np.where(clusters == c)[0] for c in uniq}
    for _ in range(n_boot):
        if clusters is None:
            idx = rng.integers(0, n_ref, size=n_ref)
        else:
            chosen = rng.choice(uniq, size=len(uniq), replace=True)
            idx = np.concatenate([by_c[c] for c in chosen])
        aucs_a, aucs_b = [], []
        for k in active_keys:
            yb = ys[k][idx]
            if len(np.unique(yb)) < 2:
                continue
            aucs_a.append(float(roc_auc_score(yb, probs_a[k][idx])))
            aucs_b.append(float(roc_auc_score(yb, probs_b[k][idx])))
        if aucs_a:
            deltas.append(float(np.mean(aucs_a) - np.mean(aucs_b)))
    arr = np.asarray(deltas, dtype=np.float64)
    if len(arr) == 0:
        return {"delta_mean": None, "ci95": [None, None], "p_two_sided": None, "n_valid": 0}
    p_lo = float(np.mean(arr <= 0.0))
    p_hi = float(np.mean(arr >= 0.0))
    p_two = float(min(1.0, 2.0 * min(p_lo, p_hi)))
    return {
        "delta_mean": round(float(arr.mean()), 4),
        "ci95": [round(float(np.percentile(arr, 2.5)), 4), round(float(np.percentile(arr, 97.5)), 4)],
        "p_two_sided": round(p_two, 5),
        "n_valid": int(len(arr)),
    }


def paired_bootstrap_routing(
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    y_true: np.ndarray,
    clusters: np.ndarray | None = None,
    n_boot: int = 500,
    seed: int = 303,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    acc_deltas, f1_deltas = [], []
    if clusters is not None:
        uniq = np.unique(clusters)
        by_c = {c: np.where(clusters == c)[0] for c in uniq}
    n = len(y_true)
    for _ in range(n_boot):
        if clusters is None:
            idx = rng.integers(0, n, size=n)
        else:
            chosen = rng.choice(uniq, size=len(uniq), replace=True)
            idx = np.concatenate([by_c[c] for c in chosen])
        yb = y_true[idx]
        acc_deltas.append(float(np.mean(pred_a[idx] == yb) - np.mean(pred_b[idx] == yb)))
        f1_a = float(f1_score(yb, pred_a[idx], average="macro", zero_division=0))
        f1_b = float(f1_score(yb, pred_b[idx], average="macro", zero_division=0))
        f1_deltas.append(f1_a - f1_b)

    def summarize(arr_list: list[float]) -> dict[str, Any]:
        arr = np.asarray(arr_list, dtype=np.float64)
        p_lo = float(np.mean(arr <= 0.0))
        p_hi = float(np.mean(arr >= 0.0))
        return {
            "delta_mean": round(float(arr.mean()), 4),
            "ci95": [round(float(np.percentile(arr, 2.5)), 4), round(float(np.percentile(arr, 97.5)), 4)],
            "p_two_sided": round(float(min(1.0, 2.0 * min(p_lo, p_hi))), 5),
        }

    return {"accuracy": summarize(acc_deltas), "macro_f1": summarize(f1_deltas)}


def pick_representative_examples(
    px_id: np.ndarray,
    st_id: np.ndarray,
    pred_routing_v2: np.ndarray,
    meta: dict[str, Any],
) -> list[dict[str, Any]]:
    """Select one crisp held-out example from each of the 4 manufacturing process classes."""
    fam_names = meta["families"]
    # Order for panel (c): FDM_Only (1), CNC_Only (2), Both (3), Neither (0)
    desired_order = [1, 2, 3, 0]
    chosen: list[dict[str, Any]] = []
    saved_imgs: dict[str, np.ndarray] = {}

    for cls_id in desired_order:
        candidates = np.where(np.round(st_id[:, 23]).astype(int) == cls_id)[0]
        # Prefer correctly classified examples with visually rich geometry
        correct = [i for i in candidates if int(pred_routing_v2[i]) == cls_id]
        pool = correct if correct else list(candidates)
        best_idx = int(pool[0])
        if cls_id == 1:
            # Prefer a sharp-pocket or multi-axis FDM_Only part
            for i in pool:
                if st_id[i, 16] > 0.5 or st_id[i, 15] > 0.5 or st_id[i, 19] > 0.5:
                    best_idx = int(i)
                    break
        elif cls_id == 2:
            # Prefer a CNC_Only overhanging cantilever/flange/revolved part
            for i in pool:
                if st_id[i, 2] > 0.5 or st_id[i, 3] > 0.5:
                    best_idx = int(i)
                    break
        elif cls_id == 0:
            # Prefer a Neither part failing both FDM & CNC hard/warn
            for i in pool:
                if st_id[i, 13] > 0.5 or (st_id[i, 4] > 0.5 and st_id[i, 17] > 0.5):
                    best_idx = int(i)
                    break

        row = st_id[best_idx]
        fam = fam_names[int(round(row[0]))]
        cnc_flags = [
            name for name, col in CNC_CHECKS[1:] if row[col] > 0.5
        ]
        fdm_flags = [
            name for name, col in FDM_CHECKS[1:] if row[col] > 0.5
        ]
        label = PROCESS_LABELS[cls_id]
        saved_imgs[label] = px_id[best_idx]  # (4, 128, 128, 3)
        chosen.append({
            "process_class": label,
            "process_class_id": cls_id,
            "id_index": best_idx,
            "family": fam,
            "v2_predicted_class": PROCESS_LABELS[int(pred_routing_v2[best_idx])],
            "fdm_printable": bool(row[1] > 0.5),
            "cnc_machinable": bool(row[11] > 0.5),
            "cnc_overall": ["pass", "warn", "fail"][int(round(row[12]))],
            "fdm_flags": fdm_flags,
            "cnc_flags": cnc_flags,
            "fdm_min_wall_mm": round(float(row[7]), 2),
            "cnc_setup_count": int(round(row[20])),
            "cnc_max_bore_ld": round(float(row[22]), 2),
        })

    np.savez_compressed(EXAMPLES_NPZ, **saved_imgs)
    return chosen


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[Move 2 / Part 2] Device={device}, threads={torch.get_num_threads()}", flush=True)

    tmp_root = SCRIPT_DIR / "_tmp_dual"
    tmp_root.mkdir(parents=True, exist_ok=True)

    # 1. Generate 1,000 procedural dual-process parts (800 train / 200 held-out ID test)
    print("[Move 2 / Part 2] Generating 1,000 procedural dual-process parts (128px, tomo12)...", flush=True)
    proc_data = generate_dual_procedural(episodes=1000, size=128, seed=4201, tmp_dir=tmp_root / "proc")
    px_all = proc_data["pixels"]
    st_all = proc_data["states"]
    proc_meta = proc_data["meta"]
    px_tr, st_tr = px_all[:800], st_all[:800]
    px_id, st_id = px_all[800:], st_all[800:]
    print(
        f"  Procedural: 1000 parts in {proc_meta['elapsed_sec']}s ({proc_meta['parts_per_sec']} parts/s) | "
        f"FDM med={proc_meta['audit_fdm_ms']['median']}ms, CNC med={proc_meta['audit_cnc_ms']['median']}ms | "
        f"Classes={proc_meta['summary']['process_class_counts']}",
        flush=True,
    )

    # 2. Audit strictly unseen real mesh pool (20 unique meshes x 2 scales x 4 orientations = 160 configs)
    print("[Move 2 / Part 2] Auditing real unseen mesh pool (20 meshes x 2 scales x 4 poses = 160 configs)...", flush=True)
    real_data = audit_dual_real_meshes(
        mesh_dir=REAL_MESH_DIR,
        size=128,
        orient_set=4,
        scales=[32.0, 62.0],
        tmp_dir=tmp_root / "real",
    )
    px_re = real_data["pixels"]
    st_re = real_data["states"]
    real_manifest = real_data["manifest"]
    real_entries = real_manifest["entries"]
    real_clusters = np.array([e["filename"] for e in real_entries])
    print(
        f"  Real pool: {real_manifest['num_unique_meshes']} meshes, {real_manifest['num_configs']} configs | "
        f"FDM med={real_manifest['audit_fdm_ms']['median']}ms, CNC med={real_manifest['audit_cnc_ms']['median']}ms | "
        f"Classes={real_manifest['summary']['process_class_counts']}",
        flush=True,
    )
    shutil.rmtree(tmp_root, ignore_errors=True)

    # 3. Load frozen encoders (ZERO retraining!) and extract 4-view patch_mean_max features
    models_spec: list[tuple[str, str, Path | None]] = [
        ("untrained_vit", "Untrained ViT-Tiny-p8 (3.65M)", None),
        ("exp7b_model_b", "Exp 7b Model B (3.65M)", MODEL_B_CKPT),
        ("forma_dfm_tiny_v2", "Forma-DFM-Tiny-v2 (3.65M)", TINY_V2_CKPT),
    ]

    feats: dict[str, dict[str, np.ndarray]] = {}
    encoder_params: dict[str, int] = {}
    extract_sec: dict[str, float] = {}

    for mkey, mlabel, ckpt_path in models_spec:
        t_m = time.perf_counter()
        wm = build_vit_tiny_p8_wm(action_dim=6, seed=42)
        if ckpt_path is not None:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            wm.load_state_dict(ckpt["state_dict"])
        wm.to(device).eval()
        for p in wm.parameters():
            p.requires_grad_(False)
        encoder_params[mkey] = int(sum(p.numel() for p in wm.encoder.parameters()))
        print(f"[Move 2 / Part 2] Extracting frozen 4-view features for {mlabel} ({encoder_params[mkey]/1e6:.2f}M)...", flush=True)
        X_tr = extract_vit_4view_pmm(wm, px_tr, device, batch_parts=32)
        X_id = extract_vit_4view_pmm(wm, px_id, device, batch_parts=32)
        X_re = extract_vit_4view_pmm(wm, px_re, device, batch_parts=32)
        feats[mkey] = {"tr": X_tr, "id": X_id, "re": X_re}
        extract_sec[mkey] = round(time.perf_counter() - t_m, 2)
        print(f"  -> {mkey}: dim={X_tr.shape[1]}, done in {extract_sec[mkey]}s", flush=True)
        del wm
        gc.collect()

    # 4. Fit 5-fold CV L2 linear probes strictly on procedural 800 train, evaluate on ID 200 & Real 160
    all_checks = CNC_CHECKS + FDM_CHECKS
    y_tr_map = {name: (st_tr[:, col] > 0.5).astype(np.int64) for name, col in all_checks}
    y_id_map = {name: (st_id[:, col] > 0.5).astype(np.int64) for name, col in all_checks}
    y_re_map = {name: (st_re[:, col] > 0.5).astype(np.int64) for name, col in all_checks}

    y_route_tr = np.round(st_tr[:, 23]).astype(np.int64)
    y_route_id = np.round(st_id[:, 23]).astype(np.int64)
    y_route_re = np.round(st_re[:, 23]).astype(np.int64)

    model_results: dict[str, Any] = {}
    id_probs: dict[str, dict[str, np.ndarray]] = {}
    re_probs: dict[str, dict[str, np.ndarray]] = {}
    id_route_preds: dict[str, np.ndarray] = {}
    re_route_preds: dict[str, np.ndarray] = {}

    for mkey, mlabel, _ in models_spec:
        X_tr = feats[mkey]["tr"]
        X_id = feats[mkey]["id"]
        X_re = feats[mkey]["re"]

        id_probs[mkey] = {}
        re_probs[mkey] = {}
        cnc_res: dict[str, Any] = {}
        fdm_res: dict[str, Any] = {}

        for group_name, check_list, target_dict in [
            ("cnc", CNC_CHECKS, cnc_res),
            ("fdm", FDM_CHECKS, fdm_res),
        ]:
            for cname, _ in check_list:
                fitted = fit_binary_l2_cv(X_tr, y_tr_map[cname], seed=42)
                if fitted is None:
                    target_dict[cname] = {
                        "active_train": False,
                        "train_pos_rate": round(float(y_tr_map[cname].mean()), 4),
                        "id_pos_rate": round(float(y_id_map[cname].mean()), 4),
                        "real_pos_rate": round(float(y_re_map[cname].mean()), 4),
                        "cv_auroc": None,
                        "id_auroc": None,
                        "real_auroc": None,
                    }
                    continue
                scaler, clf, best_c, cv_auc = fitted
                p_id = clf.predict_proba(scaler.transform(X_id))[:, 1]
                p_re = clf.predict_proba(scaler.transform(X_re))[:, 1]
                id_probs[mkey][cname] = p_id
                re_probs[mkey][cname] = p_re

                auc_id = safe_auroc(y_id_map[cname], p_id)
                auc_re = safe_auroc(y_re_map[cname], p_re)
                target_dict[cname] = {
                    "active_train": True,
                    "best_C": best_c,
                    "train_pos_rate": round(float(y_tr_map[cname].mean()), 4),
                    "id_pos_rate": round(float(y_id_map[cname].mean()), 4),
                    "real_pos_rate": round(float(y_re_map[cname].mean()), 4),
                    "cv_auroc": round(cv_auc, 4),
                    "id_auroc": round(auc_id, 4) if auc_id is not None else None,
                    "real_auroc": round(auc_re, 4) if auc_re is not None else None,
                }

        # Mean AUROCs across active checks
        cnc_id_vals = [v["id_auroc"] for v in cnc_res.values() if v["id_auroc"] is not None]
        cnc_re_vals = [v["real_auroc"] for v in cnc_res.values() if v["real_auroc"] is not None]
        fdm_id_vals = [v["id_auroc"] for v in fdm_res.values() if v["id_auroc"] is not None]
        fdm_re_vals = [v["real_auroc"] for v in fdm_res.values() if v["real_auroc"] is not None]

        # 4-way Manufacturing Process Routing probe
        r_scaler, r_clf, r_c, r_cv_f1 = fit_multiclass_l2_cv(X_tr, y_route_tr, seed=42)
        pred_id = r_clf.predict(r_scaler.transform(X_id))
        pred_re = r_clf.predict(r_scaler.transform(X_re))
        id_route_preds[mkey] = pred_id
        re_route_preds[mkey] = pred_re

        routing_id = {
            "accuracy": round(float(np.mean(pred_id == y_route_id)), 4),
            "macro_f1": round(float(f1_score(y_route_id, pred_id, average="macro", zero_division=0)), 4),
            "balanced_accuracy": round(float(balanced_accuracy_score(y_route_id, pred_id)), 4),
            "confusion_matrix": confusion_matrix(y_route_id, pred_id, labels=[0, 1, 2, 3]).tolist(),
        }
        routing_re = {
            "accuracy": round(float(np.mean(pred_re == y_route_re)), 4),
            "macro_f1": round(float(f1_score(y_route_re, pred_re, average="macro", zero_division=0)), 4),
            "balanced_accuracy": round(float(balanced_accuracy_score(y_route_re, pred_re)), 4),
            "confusion_matrix": confusion_matrix(y_route_re, pred_re, labels=[0, 1, 2, 3]).tolist(),
        }

        model_results[mkey] = {
            "label": mlabel,
            "encoder_params": encoder_params[mkey],
            "extract_sec": extract_sec[mkey],
            "cnc_checks": cnc_res,
            "cnc_mean_id_auroc": round(float(np.mean(cnc_id_vals)), 4) if cnc_id_vals else None,
            "cnc_mean_real_auroc": round(float(np.mean(cnc_re_vals)), 4) if cnc_re_vals else None,
            "fdm_checks": fdm_res,
            "fdm_mean_id_auroc": round(float(np.mean(fdm_id_vals)), 4) if fdm_id_vals else None,
            "fdm_mean_real_auroc": round(float(np.mean(fdm_re_vals)), 4) if fdm_re_vals else None,
            "routing_4way": {
                "best_C": r_c,
                "cv_macro_f1": round(r_cv_f1, 4),
                "labels": PROCESS_LABELS,
                "id": routing_id,
                "real": routing_re,
            },
        }
        print(
            f"  [{mkey:18s}] CNC Mean AUROC: ID={model_results[mkey]['cnc_mean_id_auroc']:.4f}, "
            f"Real={model_results[mkey]['cnc_mean_real_auroc']:.4f} | "
            f"FDM Mean AUROC: ID={model_results[mkey]['fdm_mean_id_auroc']:.4f}, "
            f"Real={model_results[mkey]['fdm_mean_real_auroc']:.4f} | "
            f"4-Way Routing ID Acc={routing_id['accuracy']*100:.1f}% (F1={routing_id['macro_f1']:.3f}), "
            f"Real Acc={routing_re['accuracy']*100:.1f}% (F1={routing_re['macro_f1']:.3f})",
            flush=True,
        )

    # 5. 500-resample paired bootstrap CIs & p-values
    pairs = [
        ("forma_dfm_tiny_v2", "untrained_vit"),
        ("exp7b_model_b", "untrained_vit"),
        ("forma_dfm_tiny_v2", "exp7b_model_b"),
    ]
    active_cnc_id = [c for c, _ in CNC_CHECKS if c in id_probs["forma_dfm_tiny_v2"] and len(np.unique(y_id_map[c])) >= 2]
    active_cnc_re = [c for c, _ in CNC_CHECKS if c in re_probs["forma_dfm_tiny_v2"] and len(np.unique(y_re_map[c])) >= 2]
    active_fdm_id = [c for c, _ in FDM_CHECKS if c in id_probs["forma_dfm_tiny_v2"] and len(np.unique(y_id_map[c])) >= 2]
    active_fdm_re = [c for c, _ in FDM_CHECKS if c in re_probs["forma_dfm_tiny_v2"] and len(np.unique(y_re_map[c])) >= 2]

    bootstrap: dict[str, Any] = {
        "n_boot": 500,
        "cnc_mean_id": {},
        "cnc_mean_real": {},
        "fdm_mean_id": {},
        "fdm_mean_real": {},
        "cnc_per_check_id": {},
        "cnc_per_check_real": {},
        "routing_id": {},
        "routing_real": {},
    }
    for ma, mb in pairs:
        pkey = f"{ma}_vs_{mb}"
        bootstrap["cnc_mean_id"][pkey] = paired_bootstrap_mean_auroc(
            id_probs[ma], id_probs[mb], y_id_map, active_cnc_id, clusters=None, n_boot=500, seed=101
        )
        bootstrap["cnc_mean_real"][pkey] = paired_bootstrap_mean_auroc(
            re_probs[ma], re_probs[mb], y_re_map, active_cnc_re, clusters=real_clusters, n_boot=500, seed=102
        )
        bootstrap["fdm_mean_id"][pkey] = paired_bootstrap_mean_auroc(
            id_probs[ma], id_probs[mb], y_id_map, active_fdm_id, clusters=None, n_boot=500, seed=103
        )
        bootstrap["fdm_mean_real"][pkey] = paired_bootstrap_mean_auroc(
            re_probs[ma], re_probs[mb], y_re_map, active_fdm_re, clusters=real_clusters, n_boot=500, seed=104
        )
        bootstrap["routing_id"][pkey] = paired_bootstrap_routing(
            id_route_preds[ma], id_route_preds[mb], y_route_id, clusters=None, n_boot=500, seed=105
        )
        bootstrap["routing_real"][pkey] = paired_bootstrap_routing(
            re_route_preds[ma], re_route_preds[mb], y_route_re, clusters=real_clusters, n_boot=500, seed=106
        )

    for cname in active_cnc_id:
        bootstrap["cnc_per_check_id"][cname] = {
            f"{ma}_vs_{mb}": paired_bootstrap_binary(
                id_probs[ma][cname], id_probs[mb][cname], y_id_map[cname], clusters=None, n_boot=500, seed=201
            )
            for ma, mb in pairs
        }
    for cname in active_cnc_re:
        bootstrap["cnc_per_check_real"][cname] = {
            f"{ma}_vs_{mb}": paired_bootstrap_binary(
                re_probs[ma][cname], re_probs[mb][cname], y_re_map[cname], clusters=real_clusters, n_boot=500, seed=202
            )
            for ma, mb in pairs
        }

    # 6. Pick 4 representative held-out parts (one per process routing class) for Panel (c)
    examples = pick_representative_examples(px_id, st_id, id_route_preds["forma_dfm_tiny_v2"], proc_meta)

    payload = {
        "experiment": "Move 2 — forma-cad Dual-Process CNC + FDM Visual DFM Screening & Process Routing",
        "protocol": {
            "procedural_train": 800,
            "procedural_id_test": 200,
            "real_unique_meshes": int(real_manifest["num_unique_meshes"]),
            "real_configs": int(real_manifest["num_configs"]),
            "img_size": 128,
            "slice_mode": "tomo12",
            "views_per_part": 4,
            "zero_retraining": True,
            "cnc_profile": proc_meta["cnc_profile"],
            "fdm_oracle": "forma_print::audit_mesh",
            "cnc_oracle": "forma_cad::cnc_dfm::audit_cnc_mesh",
        },
        "procedural_dataset": {
            "elapsed_sec": proc_meta["elapsed_sec"],
            "parts_per_sec": proc_meta["parts_per_sec"],
            "audit_fdm_ms": proc_meta["audit_fdm_ms"],
            "audit_cnc_ms": proc_meta["audit_cnc_ms"],
            "summary": proc_meta["summary"],
        },
        "real_dataset": {
            "elapsed_sec": real_manifest["elapsed_sec"],
            "num_unique_meshes": real_manifest["num_unique_meshes"],
            "num_configs": real_manifest["num_configs"],
            "scales_mm": real_manifest["scales_mm"],
            "orient_set": real_manifest["orient_set"],
            "audit_fdm_ms": real_manifest["audit_fdm_ms"],
            "audit_cnc_ms": real_manifest["audit_cnc_ms"],
            "summary": real_manifest["summary"],
        },
        "active_checks": {
            "cnc_id": active_cnc_id,
            "cnc_real": active_cnc_re,
            "fdm_id": active_fdm_id,
            "fdm_real": active_fdm_re,
        },
        "models": model_results,
        "bootstrap": bootstrap,
        "visual_examples": examples,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }

    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[Move 2 / Part 2] Saved dual CNC+FDM results -> {OUT_JSON} ({payload['elapsed_sec']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
