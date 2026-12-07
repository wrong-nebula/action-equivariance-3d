"""Move 1 — Mission B: CleanJepa v0.3.1 DSReg & SplitJEPA Disentanglement on Forma 3D CAD.

Uses Exp 7b's primary spatial representation (`patch_mean_max = [cls, p_mean, p_max]`, 576-d)
from frozen `Model A (Static Orbit)` and `Model B (4D Morph+Patch)`, plus CLS-only diagnostics,
evaluated with CleanJepa v0.3.1's exact real APIs:
  - `cleanjepa.disentangle`: `whiten`, `local_jacobians`, `l1_criterion`, `fit_rotation`,
    `fit_block_rotation`, `block_recovery`, `latent_mcc`, `linear_r2`
  - `cleanjepa.regularizers.dsreg`: `DSReg`
  - `cleanjepa.models.predictor`: `SplitProjector`
  - `cleanjepa.regularizers.sigreg`: `SIGReg`

Disk Hygiene: Every `generate-multifam-v2` and `audit-meshes-v2` call runs in <=200-part chunks
(<=39.3 MB `pixels.bin`) and deletes the temporary directory IMMEDIATELY after loading/encoding
into RAM (`< 45 MB` peak disk usage).
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

MOVE1_DIR = Path(__file__).resolve().parent
EXP_ROOT = MOVE1_DIR.parent
COLAB_DIR = EXP_ROOT / "colab_scale_exp4"
for p in (str(MOVE1_DIR), str(EXP_ROOT), str(COLAB_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from cleanjepa import SIGReg
from cleanjepa.disentangle import (
    block_recovery,
    fit_block_rotation,
    fit_rotation,
    l1_criterion,
    latent_mcc,
    linear_r2,
    local_jacobians,
    whiten,
)
from cleanjepa.models.predictor import SplitProjector
from cleanjepa.regularizers.dsreg import DSReg
from cleanjepa.utils import eval_mode

from exp7b_equivariance_showdown import (
    build_vit_tiny_p8_wm,
    fit_and_eval_binary_head,
    norm_u8_chw,
)

FORMA_BIN = Path("/tmp/forma-jepa-v2-snapshot")
CKPT_DIR = EXP_ROOT / "results" / "exp7b_equivariance_showdown" / "checkpoints"
CKPT_A = CKPT_DIR / "model_a_static_orbit.pt"
CKPT_B = CKPT_DIR / "model_b_morph_patch.pt"
REAL_MESH_DIR = EXP_ROOT / "data" / "real_meshes_pool"
OUT_JSON = MOVE1_DIR / "mission_b_results.json"
OUT_SPLIT_CKPT = MOVE1_DIR / "cad_splitjepa_projector.pt"

V2_DP_STEP = 0.24
V2_ORBIT_AZ_STEP = 0.56
V2_ORBIT_EL_STEP = 0.34
V2_MORPH_AZ_STEP = 0.24
V2_MORPH_EL_STEP = 0.16
V2_EL_MIN = -0.65
V2_EL_MAX = 1.12


def wrap_angle(a: np.ndarray) -> np.ndarray:
    return ((a + np.pi) % (2.0 * np.pi)) - np.pi


def load_exp7b_model(ckpt_path: Path) -> nn.Module:
    wm = build_vit_tiny_p8_wm(action_dim=6, seed=42)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    wm.load_state_dict(ck["state_dict"], strict=True)
    for p in wm.parameters():
        p.requires_grad_(False)
    wm.eval()
    return wm


@torch.no_grad()
def encode_pmm_and_cls(
    wm: nn.Module,
    px_u8: np.ndarray,
    batch_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode (N, H, W, 3) uint8 -> (pmm: (N, 576) [cls, p_mean, p_max], z_cls: (N, 192))."""
    pmms, zcls = [], []
    dev = torch.device("cpu")
    with eval_mode(wm):
        for i in range(0, len(px_u8), batch_size):
            x = norm_u8_chw(px_u8[i : i + batch_size], dev)
            all_tok = wm.encoder(x, return_tokens="all", pool=1)  # (B, 1+256, 192)
            cls_tok = all_tok[:, 0]
            patches = all_tok[:, 1:]
            pmm = torch.cat([cls_tok, patches.mean(dim=1), patches.max(dim=1).values], dim=-1)  # (B, 576)
            zc = wm.projector(cls_tok)
            pmms.append(pmm.float())
            zcls.append(zc.float())
    return torch.cat(pmms, dim=0), torch.cat(zcls, dim=0)


def downsample_obs(px_u8: np.ndarray, obs_size: int = 12) -> torch.Tensor:
    x = torch.from_numpy(np.ascontiguousarray(px_u8)).permute(0, 3, 1, 2).float().div_(255.0)
    return F.adaptive_avg_pool2d(x, obs_size).reshape(len(px_u8), -1)


def reconstruct_clip_factors(
    params0: np.ndarray,
    states0: np.ndarray,
    actions: np.ndarray,
    mode: str,
) -> dict[str, np.ndarray]:
    """Reconstruct exact per-frame (p0..p3, az, el, sin_az, cos_az, fam_id) and t=0 physical CAD metrics."""
    E, T, _ = actions.shape
    p = np.zeros((E, T, 4), dtype=np.float32)
    az = np.zeros((E, T), dtype=np.float32)
    el = np.zeros((E, T), dtype=np.float32)
    fam = np.repeat(states0[:, 0:1].astype(np.float32), T, axis=1)

    p[:, 0, :] = params0
    az[:, 0] = states0[:, 16]
    el[:, 0] = states0[:, 17]

    az_step = V2_MORPH_AZ_STEP if mode == "morph" else V2_ORBIT_AZ_STEP
    el_step = V2_MORPH_EL_STEP if mode == "morph" else V2_ORBIT_EL_STEP

    for t in range(T - 1):
        if mode == "morph":
            p[:, t + 1, :] = np.clip(p[:, t, :] + actions[:, t, :4] * V2_DP_STEP, 0.0, 1.0)
        else:
            p[:, t + 1, :] = p[:, t, :]
        az[:, t + 1] = wrap_angle(az[:, t] + actions[:, t, 4] * az_step)
        el[:, t + 1] = np.clip(el[:, t] + actions[:, t, 5] * el_step, V2_EL_MIN, V2_EL_MAX)

    # Physical CAD metrics at t=0 (and constant across all T frames in orbit mode!):
    # [min_wall_mm(7), log1p(overhang_area)(8), log1p(bed_contact)(10), height_to_width(11),
    #  log1p(volume)(13), log1p(surface_area)(14)]
    phys0 = np.stack(
        [
            states0[:, 7],
            np.log1p(np.maximum(states0[:, 8], 0.0)),
            np.log1p(np.maximum(states0[:, 10], 0.0)),
            states0[:, 11],
            np.log1p(np.maximum(states0[:, 13], 0.0)),
            np.log1p(np.maximum(states0[:, 14], 0.0)),
        ],
        axis=-1,
    ).astype(np.float32)

    return {
        "p": p,
        "az": az,
        "el": el,
        "fam": fam,
        "phys0": phys0,  # (E, 6)
        "z_raw6": np.concatenate([p, az[..., None], el[..., None]], axis=-1),
        "z_smooth7": np.concatenate([p, np.sin(az)[..., None], np.cos(az)[..., None], el[..., None]], axis=-1),
    }


def generate_and_encode_multifam_chunks(
    model_a: nn.Module,
    model_b: nn.Module,
    mode: str,
    n_parts: int,
    steps: int,
    seed_base: int,
    chunk_size: int = 200,
    keep_obs: bool = False,
) -> dict[str, torch.Tensor]:
    """Generate `n_parts` in <=200-part chunks (<=39.3 MB temp pixels.bin), encode & unlink immediately."""
    assert n_parts % chunk_size == 0
    n_chunks = n_parts // chunk_size

    pmm_a_l, pmm_b_l, zcls_b_l = [], [], []
    obs_l = []
    z6_l, z7_l, fam_l, phys0_l, act_l = [], [], [], [], []

    for c in range(n_chunks):
        seed = seed_base + c * 1009
        tmp_dir = Path(tempfile.mkdtemp(prefix=f"mf2_{mode}_c{c}_"))
        try:
            subprocess.run(
                [
                    str(FORMA_BIN),
                    "generate-multifam-v2",
                    "--mode", mode,
                    "--episodes", str(chunk_size),
                    "--steps", str(steps),
                    "--size", "128",
                    "--seed", str(seed),
                    "--out", str(tmp_dir),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            px = np.fromfile(tmp_dir / "pixels.bin", dtype=np.uint8).reshape(chunk_size, steps, 128, 128, 3)
            ac = np.fromfile(tmp_dir / "actions.bin", dtype=np.float32).reshape(chunk_size, steps, 6)
            pr = np.fromfile(tmp_dir / "params.bin", dtype=np.float32).reshape(chunk_size, 4)
            st = np.fromfile(tmp_dir / "states.bin", dtype=np.float32).reshape(chunk_size, 18)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

        flat_px = px.reshape(chunk_size * steps, 128, 128, 3)
        pmm_a, _ = encode_pmm_and_cls(model_a, flat_px, batch_size=64)
        pmm_b, zc_b = encode_pmm_and_cls(model_b, flat_px, batch_size=64)
        pmm_a_l.append(pmm_a.reshape(chunk_size, steps, -1))
        pmm_b_l.append(pmm_b.reshape(chunk_size, steps, -1))
        zcls_b_l.append(zc_b.reshape(chunk_size, steps, -1))
        if keep_obs:
            obs_l.append(downsample_obs(flat_px, obs_size=12).reshape(chunk_size, steps, -1))
        del px, flat_px

        fac = reconstruct_clip_factors(pr, st, ac, mode=mode)
        z6_l.append(torch.from_numpy(fac["z_raw6"]))
        z7_l.append(torch.from_numpy(fac["z_smooth7"]))
        fam_l.append(torch.from_numpy(fac["fam"]))
        phys0_l.append(torch.from_numpy(fac["phys0"]))
        act_l.append(torch.from_numpy(ac))

    out = {
        "pmm_a": torch.cat(pmm_a_l, dim=0),      # (N, T, 576)
        "pmm_b": torch.cat(pmm_b_l, dim=0),      # (N, T, 576)
        "zcls_b": torch.cat(zcls_b_l, dim=0),    # (N, T, 192)
        "z_raw6": torch.cat(z6_l, dim=0),        # (N, T, 6)
        "z_smooth7": torch.cat(z7_l, dim=0),     # (N, T, 7)
        "fam": torch.cat(fam_l, dim=0),          # (N, T)
        "phys0": torch.cat(phys0_l, dim=0),      # (N, 6)
        "actions": torch.cat(act_l, dim=0),      # (N, T, 6)
    }
    if keep_obs:
        out["obs"] = torch.cat(obs_l, dim=0)     # (N, T, 432)
    return out


# ---------------------------------------------------------------------------
# Train CleanJepa v0.3.1 SplitProjector on Frozen Model B Patch-Mean-Max (576d)
# ---------------------------------------------------------------------------


def train_split_projector(
    pmm_morph_tr: torch.Tensor,
    act_morph_tr: torch.Tensor,
    pmm_orbit_tr: torch.Tensor,
    act_orbit_tr: torch.Tensor,
    d_inv: int = 128,
    d_var: int = 64,
    epochs: int = 120,
    batch_size: int = 128,
    lr: float = 1.5e-3,
    seed: int = 42,
) -> tuple[SplitProjector, dict[str, Any]]:
    """Train CleanJepa v0.3.1 `SplitProjector(576 -> d_inv=128, d_var=64)` 100% self-supervised.

    Zero CAD geometry or viewpoint labels are used during training:
      1. SplitJEPA matched-pair invariance on `z_inv` across same-part orbit views `(v_i, v_j)`:
         `||z_inv(v_i) - z_inv(v_j)||^2` (exact `splitjepa_invariance`!).
      2. Factorized world dynamics on `morph` & `orbit` clips:
         - `pred_inv(z_inv_t, dp0..3) -> z_inv_{t+1}` (geometry morph dynamics stay in `z_inv`!)
         - `pred_var(z_var_t, daz, del) -> z_var_{t+1}` (camera orbit dynamics stay in `z_var`!)
         - Inverse camera-delta head `inv_cam(z_var_t, z_var_{t+1}) -> (daz, del)` AND
           inverse morph-delta head `inv_geo(z_inv_t, z_inv_{t+1}) -> dp0..3` (self-supervised
           action-equivariant separation without leaking viewpoint into `z_inv`!).
      3. CleanJepa `SIGReg(num_proj=256)` on `[z_inv, z_var]` + cross-block decorrelation.
      4. Linear reconstruction of `pmm_b` from `[z_inv, z_var]` with moderate weight so full
         3D geometry is preserved across the combined split.
    """
    torch.manual_seed(seed)
    D_in = pmm_morph_tr.size(-1)  # 576
    D_tot = d_inv + d_var         # 192

    split_proj = SplitProjector(D_in, d_inv, d_var, hidden_dim=384, act="gelu")
    pred_inv = nn.Sequential(nn.Linear(d_inv + 4, 256), nn.GELU(), nn.Linear(256, d_inv))
    pred_var = nn.Sequential(nn.Linear(d_var + 2, 128), nn.GELU(), nn.Linear(128, d_var))
    inv_geo = nn.Sequential(nn.Linear(2 * d_inv, 128), nn.GELU(), nn.Linear(128, 4))
    inv_cam = nn.Sequential(nn.Linear(2 * d_var, 128), nn.GELU(), nn.Linear(128, 2))
    dec_pmm = nn.Linear(D_tot, D_in)
    sigreg = SIGReg(num_proj=256)

    # Standardize input pmm_b for clean optimization (stored as buffer-equivalent constants in eval)
    pmm_all = torch.cat([pmm_morph_tr.reshape(-1, D_in), pmm_orbit_tr.reshape(-1, D_in)], dim=0)
    in_mu = pmm_all.mean(0, keepdim=True)
    in_sd = pmm_all.std(0, keepdim=True).clamp_min(1e-5)

    def norm_in(x: torch.Tensor) -> torch.Tensor:
        return (x - in_mu) / in_sd

    fm_t = norm_in(pmm_morph_tr[:, :-1].reshape(-1, D_in))
    fm_tp1 = norm_in(pmm_morph_tr[:, 1:].reshape(-1, D_in))
    am_t = act_morph_tr[:, :-1].reshape(-1, 6)

    fo_t = norm_in(pmm_orbit_tr[:, :-1].reshape(-1, D_in))
    fo_tp1 = norm_in(pmm_orbit_tr[:, 1:].reshape(-1, D_in))
    ao_t = act_orbit_tr[:, :-1].reshape(-1, 6)

    # All 6 unordered view pairs per same part in orbit_tr
    pa_l, pb_l = [], []
    T_orb = pmm_orbit_tr.size(1)
    for i in range(T_orb):
        for j in range(i + 1, T_orb):
            pa_l.append(norm_in(pmm_orbit_tr[:, i]))
            pb_l.append(norm_in(pmm_orbit_tr[:, j]))
    orb_pa = torch.cat(pa_l, dim=0)
    orb_pb = torch.cat(pb_l, dim=0)

    params = (
        list(split_proj.parameters())
        + list(pred_inv.parameters())
        + list(pred_var.parameters())
        + list(inv_geo.parameters())
        + list(inv_cam.parameters())
        + list(dec_pmm.parameters())
    )
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    n_m, n_o, n_p = fm_t.size(0), fo_t.size(0), orb_pa.size(0)
    steps_per_ep = max(14, n_m // batch_size)

    t0 = time.perf_counter()
    last_logs: dict[str, float] = {}

    for ep in range(1, epochs + 1):
        split_proj.train()
        for _ in range(steps_per_ep):
            im = torch.randint(0, n_m, (batch_size,))
            io = torch.randint(0, n_o, (batch_size,))
            ip = torch.randint(0, n_p, (batch_size,))

            f_cat = torch.cat([fm_t[im], fm_tp1[im], fo_t[io], fo_tp1[io], orb_pa[ip], orb_pb[ip]], dim=0)
            z_cat = split_proj(f_cat)
            z_m0, z_m1, z_o0, z_o1, z_pa, z_pb = z_cat.chunk(6, dim=0)

            # 1. SplitJEPA exact invariance loss on z_inv across matched same-part view pairs
            l_inv = 0.5 * (
                (z_pa[:, :d_inv] - z_pb[:, :d_inv]).pow(2).mean()
                + (z_o0[:, :d_inv] - z_o1[:, :d_inv]).pow(2).mean()
            )

            # 2. Factorized forward dynamics (dp0..3 -> z_inv, daz/del -> z_var)
            p_m_inv = z_m0[:, :d_inv] + pred_inv(torch.cat([z_m0[:, :d_inv], am_t[im, :4]], dim=-1))
            p_m_var = z_m0[:, d_inv:] + pred_var(torch.cat([z_m0[:, d_inv:], am_t[im, 4:6]], dim=-1))
            p_o_var = z_o0[:, d_inv:] + pred_var(torch.cat([z_o0[:, d_inv:], ao_t[io, 4:6]], dim=-1))
            l_dyn = (
                (p_m_inv - z_m1[:, :d_inv].detach()).pow(2).mean()
                + (p_m_var - z_m1[:, d_inv:].detach()).pow(2).mean()
                + (p_o_var - z_o1[:, d_inv:].detach()).pow(2).mean()
            )

            # 3. Inverse action equivariance (morph delta from z_inv; camera delta from z_var!)
            l_idyn = (
                (inv_geo(torch.cat([z_m0[:, :d_inv], z_m1[:, :d_inv]], dim=-1)) - am_t[im, :4]).pow(2).mean()
                + (inv_cam(torch.cat([z_o0[:, d_inv:], z_o1[:, d_inv:]], dim=-1)) - ao_t[io, 4:6]).pow(2).mean()
                + 0.5 * (inv_cam(torch.cat([z_m0[:, d_inv:], z_m1[:, d_inv:]], dim=-1)) - am_t[im, 4:6]).pow(2).mean()
            )

            # 4. Full-space info preservation (linear map back to normalized pmm_b)
            l_pres = 0.5 * (
                (dec_pmm(z_m0) - fm_t[im]).pow(2).mean()
                + (dec_pmm(z_o0) - fo_t[io]).pow(2).mean()
            )

            # 5. SIGReg isotropic Gaussian + cross-block decorrelation (z_inv ⊥ z_var)
            l_sig = sigreg(z_cat.unsqueeze(1))
            zi_c = z_cat[:, :d_inv] - z_cat[:, :d_inv].mean(0, keepdim=True)
            zv_c = z_cat[:, d_inv:] - z_cat[:, d_inv:].mean(0, keepdim=True)
            l_xdec = ((zi_c.T @ zv_c) / max(z_cat.size(0) - 1, 1)).pow(2).mean()

            loss = 5.0 * l_inv + 1.0 * l_dyn + 1.5 * l_idyn + 0.6 * l_pres + 0.08 * l_sig + 3.0 * l_xdec
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
        sched.step()

        if ep in (30, 60, 120) or ep == epochs:
            last_logs = {
                "l_inv": round(float(l_inv.item()), 4),
                "l_dyn": round(float(l_dyn.item()), 4),
                "l_idyn": round(float(l_idyn.item()), 4),
                "l_pres": round(float(l_pres.item()), 4),
                "l_sig": round(float(l_sig.item()), 4),
                "l_xdec": round(float(l_xdec.item()), 4),
            }
            print(
                f"  [SplitProjector ep {ep:3d}/{epochs}] inv={l_inv.item():.4f} dyn={l_dyn.item():.4f} "
                f"idyn={l_idyn.item():.4f} pres={l_pres.item():.4f} sig={l_sig.item():.4f} xdec={l_xdec.item():.4f}",
                flush=True,
            )

    split_proj.eval()
    train_sec = round(time.perf_counter() - t0, 2)
    meta = {
        "in_dim": D_in,
        "d_inv": d_inv,
        "d_var": d_var,
        "epochs": epochs,
        "train_sec": train_sec,
        "final_losses": last_logs,
        "self_supervised_zero_labels": True,
    }
    torch.save({"state_dict": split_proj.state_dict(), "in_mu": in_mu, "in_sd": in_sd, "meta": meta}, OUT_SPLIT_CKPT)
    return split_proj, in_mu, in_sd, meta


# ---------------------------------------------------------------------------
# Helper Probes (CleanJepa `linear_r2` + Ridge R² + Per-Family p0..p3 + Fam Acc)
# ---------------------------------------------------------------------------


def ridge_r2(x_tr: torch.Tensor, y_tr: torch.Tensor, x_te: torch.Tensor, y_te: torch.Tensor, lam: float = 25.0) -> float:
    mu = x_tr.mean(0, keepdim=True)
    sd = x_tr.std(0, keepdim=True).clamp_min(1e-6)
    A = torch.cat([(x_tr - mu) / sd, torch.ones(x_tr.size(0), 1)], dim=1).to(torch.float64)
    At = torch.cat([(x_te - mu) / sd, torch.ones(x_te.size(0), 1)], dim=1).to(torch.float64)
    I = torch.eye(A.size(1), dtype=torch.float64)
    I[-1, -1] = 0.0
    W = torch.linalg.solve(A.T @ A + lam * I, A.T @ y_tr.to(torch.float64))
    pred = At @ W
    yt = y_te.to(torch.float64)
    res = (yt - pred).pow(2).sum()
    tot = (yt - yt.mean(0)).pow(2).sum().clamp_min(1e-12)
    return float((1.0 - res / tot).item())


def fam_linear_acc(x_tr: torch.Tensor, f_tr: torch.Tensor, x_te: torch.Tensor, f_te: torch.Tensor) -> float:
    mu = x_tr.mean(0, keepdim=True)
    sd = x_tr.std(0, keepdim=True).clamp_min(1e-6)
    xt, xe = (x_tr - mu) / sd, (x_te - mu) / sd
    torch.manual_seed(0)
    clf = nn.Linear(xt.size(1), 7)
    opt = torch.optim.AdamW(clf.parameters(), lr=1.5e-2, weight_decay=8e-2)
    for _ in range(200):
        loss = F.cross_entropy(clf(xt), f_tr)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return round(float((clf(xe).argmax(-1) == f_te).float().mean().item()) * 100.0, 2)


def within_family_p_metrics(
    h_tr: torch.Tensor,
    p_tr: torch.Tensor,
    f_tr: torch.Tensor,
    h_te: torch.Tensor,
    p_te: torch.Tensor,
    f_te: torch.Tensor,
    lam: float = 25.0,
) -> tuple[float, float]:
    """Mean within-family `p0..p3` Ridge R² and `latent_mcc` across all 7 CAD families.

    Because `p0..p3` have family-specific geometric semantics (e.g., gear tooth count vs. arch bridge
    span vs. bracket overhang angle), per-family evaluation is the mathematically well-defined test
    of 4D parametric CAD recovery!
    """
    r2s, mccs = [], []
    for fid in range(7):
        mtr = f_tr == fid
        mte = f_te == fid
        if int(mtr.sum()) < 24 or int(mte.sum()) < 16:
            continue
        r2s.append(ridge_r2(h_tr[mtr], p_tr[mtr], h_te[mte], p_te[mte], lam=lam))
        mccs.append(latent_mcc(p_te[mte], h_te[mte]))
    return round(float(np.mean(r2s)), 4), round(float(np.mean(mccs)), 4)


# ---------------------------------------------------------------------------
# Zero-Shot Real-STL DFM AUROC Evaluation (20 Bundled Real Meshes / 160 Configs)
# ---------------------------------------------------------------------------


@torch.no_grad()
def extract_quartet_reps(
    model_b: nn.Module,
    split_proj: SplitProjector,
    in_mu: torch.Tensor,
    in_sd: torch.Tensor,
    block_mean: torch.Tensor,
    block_W: torch.Tensor,
    block_rot: torch.Tensor,
    px_u8: np.ndarray,
) -> dict[str, np.ndarray]:
    N, V, H, W_img, C = px_u8.shape
    flat = px_u8.reshape(N * V, H, W_img, C)
    pmm_b, z_cls = encode_pmm_and_cls(model_b, flat, batch_size=64)  # (N*V, 576), (N*V, 192)
    with eval_mode(split_proj):
        z_sp = split_proj((pmm_b - in_mu) / in_sd)  # (N*V, 192) = [z_inv(128), z_var(64)]
    d_inv = split_proj.invariant_dim
    z_inv = z_sp[:, :d_inv]
    z_var = z_sp[:, d_inv:]

    # Post-hoc block-rotated pmm_b (64-d subspace: leading 42 dims invariant, trailing 22 dims variant)
    pmm_rot = ((pmm_b - block_mean) @ block_W) @ block_rot  # (N*V, 64)
    d_br_inv = 42

    return {
        "raw_z_cls": z_cls.reshape(N, V, -1).reshape(N, -1).numpy(),
        "raw_pmm": pmm_b.reshape(N, V, -1).reshape(N, -1).numpy(),
        "split_z_inv": z_inv.reshape(N, V, -1).reshape(N, -1).numpy(),
        "split_z_var": z_var.reshape(N, V, -1).reshape(N, -1).numpy(),
        "split_z_full": z_sp.reshape(N, V, -1).reshape(N, -1).numpy(),
        "split_z_inv_meanpool": z_inv.reshape(N, V, -1).mean(dim=1).numpy(),
        "blockrot_z_inv": pmm_rot[:, :d_br_inv].reshape(N, V, -1).reshape(N, -1).numpy(),
        "blockrot_z_var": pmm_rot[:, d_br_inv:].reshape(N, V, -1).reshape(N, -1).numpy(),
    }


def generate_quartet_chunked(
    model_b: nn.Module,
    split_proj: SplitProjector,
    in_mu: torch.Tensor,
    in_sd: torch.Tensor,
    block_mean: torch.Tensor,
    block_W: torch.Tensor,
    block_rot: torch.Tensor,
    n_parts: int,
    seed_base: int,
    chunk_size: int = 200,
) -> dict[str, Any]:
    assert n_parts % chunk_size == 0
    st_l = []
    reps_l: dict[str, list[np.ndarray]] = {}
    for c in range(n_parts // chunk_size):
        tmp = Path(tempfile.mkdtemp(prefix=f"mf2_q_c{c}_"))
        try:
            subprocess.run(
                [
                    str(FORMA_BIN),
                    "generate-multifam-v2",
                    "--eval-quartet",
                    "--episodes", str(chunk_size),
                    "--size", "128",
                    "--seed", str(seed_base + c * 997),
                    "--out", str(tmp),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            px = np.fromfile(tmp / "pixels.bin", dtype=np.uint8).reshape(chunk_size, 4, 128, 128, 3)
            st = np.fromfile(tmp / "states.bin", dtype=np.float32).reshape(chunk_size, 18)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        st_l.append(st)
        reps = extract_quartet_reps(model_b, split_proj, in_mu, in_sd, block_mean, block_W, block_rot, px)
        for k, v in reps.items():
            reps_l.setdefault(k, []).append(v)
        del px
    return {
        "states": np.concatenate(st_l, axis=0),
        "reps": {k: np.concatenate(v, axis=0) for k, v in reps_l.items()},
    }


def eval_real_stl_dfm(
    model_b: nn.Module,
    split_proj: SplitProjector,
    in_mu: torch.Tensor,
    in_sd: torch.Tensor,
    block_mean: torch.Tensor,
    block_W: torch.Tensor,
    block_rot: torch.Tensor,
) -> dict[str, Any]:
    print("[Mission B / STL] Generating procedural NDT Quartet probe splits (800 train / 200 ID)...", flush=True)
    tr = generate_quartet_chunked(model_b, split_proj, in_mu, in_sd, block_mean, block_W, block_rot, 800, 910_000)
    id_ev = generate_quartet_chunked(model_b, split_proj, in_mu, in_sd, block_mean, block_W, block_rot, 200, 920_000)

    print("[Mission B / STL] Auditing 20 bundled real meshes (160 configs) via audit-meshes-v2...", flush=True)
    tmp_real = Path(tempfile.mkdtemp(prefix="mf2_real_stl_"))
    try:
        subprocess.run(
            [
                str(FORMA_BIN),
                "audit-meshes-v2",
                "--mesh-dir", str(REAL_MESH_DIR),
                "--size", "128",
                "--out", str(tmp_real),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        manifest = json.loads((tmp_real / "manifest.json").read_text(encoding="utf-8"))
        n_real = int(manifest["num_configs"])
        n_unique = int(manifest["num_unique_meshes"])
        real_px = np.fromfile(tmp_real / "pixels.bin", dtype=np.uint8).reshape(n_real, 4, 128, 128, 3)
        real_st = np.fromfile(tmp_real / "states.bin", dtype=np.float32).reshape(n_real, 18)
    finally:
        shutil.rmtree(tmp_real, ignore_errors=True)

    real_reps = extract_quartet_reps(model_b, split_proj, in_mu, in_sd, block_mean, block_W, block_rot, real_px)
    del real_px

    dfm_checks = [
        ("printable", 1),
        ("overhangs", 2),
        ("bridges", 3),
        ("thin_wall", 4),
        ("bed_adhesion", 5),
        ("floating_islands", 6),
    ]
    ood_active = [k for k, col in dfm_checks if len(np.unique((real_st[:, col] > 0.5).astype(int))) >= 2]

    out_reps: dict[str, Any] = {}
    for rep_name in (
        "raw_z_cls",
        "raw_pmm",
        "split_z_inv",
        "split_z_var",
        "split_z_full",
        "split_z_inv_meanpool",
        "blockrot_z_inv",
        "blockrot_z_var",
    ):
        X_tr = tr["reps"][rep_name]
        X_id = id_ev["reps"][rep_name]
        X_oo = real_reps[rep_name]
        per_check = {}
        id_aucs, oo_aucs = [], []
        for cname, col in dfm_checks:
            y_tr = (tr["states"][:, col] > 0.5).astype(np.int64)
            y_id = (id_ev["states"][:, col] > 0.5).astype(np.int64)
            y_oo = (real_st[:, col] > 0.5).astype(np.int64)
            res = fit_and_eval_binary_head(X_tr, y_tr, X_id, y_id, X_oo, y_oo, use_mlp=False)
            per_check[cname] = {
                "id_auroc": round(float(res["id"]["auroc"]), 4),
                "ood_real_stl_auroc": round(float(res["ood_real_stl"]["auroc"]), 4),
            }
            id_aucs.append(float(res["id"]["auroc"]))
            if cname in ood_active:
                oo_aucs.append(float(res["ood_real_stl"]["auroc"]))
        out_reps[rep_name] = {
            "dim": int(X_tr.shape[1]),
            "id_mean_auroc": round(float(np.mean(id_aucs)), 4),
            "ood_real_stl_mean_auroc": round(float(np.mean(oo_aucs)), 4),
            "ood_printable_auroc": per_check["printable"]["ood_real_stl_auroc"],
            "per_check": per_check,
        }
        print(
            f"  [Real-STL DFM] {rep_name:22s} (dim={X_tr.shape[1]:4d}) | "
            f"ID Mean AUROC={out_reps[rep_name]['id_mean_auroc']:.4f} | "
            f"Zero-Shot Real-STL Mean AUROC={out_reps[rep_name]['ood_real_stl_mean_auroc']:.4f} "
            f"(Printable={out_reps[rep_name]['ood_printable_auroc']:.4f})",
            flush=True,
        )

    return {
        "num_unique_real_meshes": n_unique,
        "num_real_stl_configs": n_real,
        "ood_active_checks": ood_active,
        "representations": out_reps,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    t_all = time.perf_counter()
    print("[Mission B] Loading frozen Exp 7b Model A (Static Orbit) & Model B (4D Morph+Patch)...", flush=True)
    model_a = load_exp7b_model(CKPT_A)
    model_b = load_exp7b_model(CKPT_B)

    print("[Mission B] Generating & encoding 1,000-part morph dataset (800 train / 200 test, 4 steps)...", flush=True)
    t0 = time.perf_counter()
    morph_tr = generate_and_encode_multifam_chunks(model_a, model_b, "morph", 800, steps=4, seed_base=510_000, keep_obs=True)
    morph_te = generate_and_encode_multifam_chunks(model_a, model_b, "morph", 200, steps=4, seed_base=520_000, keep_obs=False)
    print(f"  Morph 1,000 parts (4,000 frames) encoded in {time.perf_counter()-t0:.1f}s", flush=True)

    print("[Mission B] Generating & encoding 1,000-part matched same-part orbit dataset (800 train / 200 test)...", flush=True)
    t0 = time.perf_counter()
    orbit_tr = generate_and_encode_multifam_chunks(model_a, model_b, "orbit", 800, steps=4, seed_base=610_000, keep_obs=False)
    orbit_te = generate_and_encode_multifam_chunks(model_a, model_b, "orbit", 200, steps=4, seed_base=620_000, keep_obs=False)
    print(f"  Orbit 1,000 parts (4,000 frames) encoded in {time.perf_counter()-t0:.1f}s", flush=True)

    # Flatten morph (3200 train / 800 test) AND orbit (3200 train / 800 test, where phys0 is EXACT for every frame!)
    pa_tr = morph_tr["pmm_a"].reshape(-1, 576)
    pa_te = morph_te["pmm_a"].reshape(-1, 576)
    pb_tr = morph_tr["pmm_b"].reshape(-1, 576)
    pb_te = morph_te["pmm_b"].reshape(-1, 576)
    obs_tr = morph_tr["obs"].reshape(-1, morph_tr["obs"].size(-1))

    # Orbit flattened (every frame has exact constant phys0 + fam + p0..p3, while az/el vary!)
    opa_tr = orbit_tr["pmm_a"].reshape(-1, 576)
    opa_te = orbit_te["pmm_a"].reshape(-1, 576)
    opb_tr = orbit_tr["pmm_b"].reshape(-1, 576)
    opb_te = orbit_te["pmm_b"].reshape(-1, 576)

    # True factors on orbit (exact invariant physical CAD geometry phys6 + exact variant viewpoint el, sin_az, cos_az!)
    def _std(tr_y: torch.Tensor, te_y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mu = tr_y.mean(0, keepdim=True)
        sd = tr_y.std(0, keepdim=True).clamp_min(1e-6)
        return (tr_y - mu) / sd, (te_y - mu) / sd

    # Expand phys0 (N, 6) across all 4 orbit views (exact because geometry is rigid in orbit mode!)
    phys_orb_tr = orbit_tr["phys0"].unsqueeze(1).expand(-1, 4, -1).reshape(-1, 6)
    phys_orb_te = orbit_te["phys0"].unsqueeze(1).expand(-1, 4, -1).reshape(-1, 6)
    fam_orb_tr = orbit_tr["fam"].reshape(-1).long()
    fam_orb_te = orbit_te["fam"].reshape(-1).long()
    p4_orb_tr = orbit_tr["z_smooth7"][:, :, :4].reshape(-1, 4)
    p4_orb_te = orbit_te["z_smooth7"][:, :, :4].reshape(-1, 4)
    view3_orb_tr = orbit_tr["z_smooth7"][:, :, 4:].reshape(-1, 3)  # [sin_az, cos_az, el]
    view3_orb_te = orbit_te["z_smooth7"][:, :, 4:].reshape(-1, 3)
    el_orb_tr = orbit_tr["z_raw6"][:, :, 5:6].reshape(-1, 1)
    el_orb_te = orbit_te["z_raw6"][:, :, 5:6].reshape(-1, 1)

    phys_tr_s, phys_te_s = _std(phys_orb_tr, phys_orb_te)
    view3_tr_s, view3_te_s = _std(view3_orb_tr, view3_orb_te)
    el_tr_s, el_te_s = _std(el_orb_tr, el_orb_te)
    # Combined 9D globally well-defined CAD+View factor vector: [6 physical CAD metrics | sin_az, cos_az, el]
    cad_view_tr = torch.cat([phys_tr_s, view3_tr_s], dim=-1)  # (3200, 9): first 6 = invariant CAD, last 3 = variant View
    cad_view_te = torch.cat([phys_te_s, view3_te_s], dim=-1)

    # Also keep morph 4D params + fam for per-family p0..p3 evaluation
    p4_m_tr = morph_tr["z_smooth7"][:, :, :4].reshape(-1, 4)
    p4_m_te = morph_te["z_smooth7"][:, :, :4].reshape(-1, 4)
    fam_m_tr = morph_tr["fam"].reshape(-1).long()
    fam_m_te = morph_te["fam"].reshape(-1).long()
    view3_m_tr, view3_m_te = _std(
        morph_tr["z_smooth7"][:, :, 4:].reshape(-1, 3),
        morph_te["z_smooth7"][:, :, 4:].reshape(-1, 3),
    )

    # 1. DSReg on Model B's top-16 PCA-whitened `patch_mean_max` representation (cleanest theoretical regime: k=48 > d=16)
    print("\n[Mission B / DSReg] Fitting DSReg post-hoc rotation & trained DSReg head on Model B (d=16)...", flush=True)
    D_DS = 16
    hwa_m_tr, ma16, Wa16 = whiten(pa_tr, eps=1e-5, dims=D_DS)
    hwa_m_te = (pa_te - ma16) @ Wa16
    hwa_o_tr = (opa_tr - ma16) @ Wa16
    hwa_o_te = (opa_te - ma16) @ Wa16

    hwb_m_tr, mb16, Wb16 = whiten(pb_tr, eps=1e-5, dims=D_DS)
    hwb_m_te = (pb_te - mb16) @ Wb16
    hwb_o_tr = (opb_tr - mb16) @ Wb16
    hwb_o_te = (opb_te - mb16) @ Wb16

    t0 = time.perf_counter()
    anchors = torch.linspace(0, hwb_m_tr.size(0) - 1, 512).round().long()
    jac_b = local_jacobians(hwb_m_tr, obs_tr, k=48, ridge=1e-2, chunk_size=256, anchors=anchors)
    R_dsreg_post, info_post = fit_rotation(
        jac_b, steps=900, lr=1.5e-2, restarts=6, generator=torch.Generator().manual_seed(42)
    )
    print(
        f"  [DSReg fit_rotation (d=16)] criterion {info_post['criterion_before']:.5f} -> "
        f"{info_post['criterion_after']:.5f} ({100*(info_post['criterion_after']/info_post['criterion_before']-1):+.2f}%) "
        f"in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )

    t0 = time.perf_counter()
    dsreg_head = DSReg(dim=D_DS, k=48, ridge=1e-2, anchors=128, momentum=0.95, eps=1e-5)
    dsreg_opt = torch.optim.Adam(dsreg_head.parameters(), lr=2.0e-2)
    dsreg_head.train()
    gen_ds = torch.Generator().manual_seed(7)
    for _ in range(40):
        idx = torch.randperm(hwb_m_tr.size(0), generator=gen_ds)[:256]
        loss_ds, _ = dsreg_head(hwb_m_tr[idx], obs_tr[idx])
        dsreg_opt.zero_grad(set_to_none=True)
        loss_ds.backward()
        torch.nn.utils.clip_grad_norm_(dsreg_head.parameters(), 10.0)
        dsreg_opt.step()
    dsreg_head.eval()
    refit_info = dsreg_head.refit(
        hwb_m_tr[anchors], obs_tr[anchors], steps=700, lr=1.5e-2, restarts=5, generator=torch.Generator().manual_seed(99)
    )
    with torch.no_grad():
        R_ds_head = dsreg_head.rotation().detach()
        crit_head = float(l1_criterion(jac_b, R_ds_head).item())
        h_dsh_m_tr = dsreg_head.whiten(hwb_m_tr) @ R_ds_head.T
        h_dsh_m_te = dsreg_head.whiten(hwb_m_te) @ R_ds_head.T
        h_dsh_o_tr = dsreg_head.whiten(hwb_o_tr) @ R_ds_head.T
        h_dsh_o_te = dsreg_head.whiten(hwb_o_te) @ R_ds_head.T
    print(
        f"  [DSReg trained head + refit] criterion={crit_head:.5f} "
        f"(refit {refit_info['criterion_before']:.5f}->{refit_info['criterion_after']:.5f}) in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )

    # 2. SplitJEPA: Post-hoc `fit_block_rotation` (d=64 & d=16) + Trained `SplitProjector` (576 -> 128 + 64)
    print("\n[Mission B / SplitJEPA] Fitting post-hoc block rotations & training SplitProjector...", flush=True)
    # Whiten to top-64 PCs for post-hoc fit_block_rotation (well-conditioned, captures >95% variance of 576-d!)
    _, mb64, Wb64 = whiten(pb_tr, eps=1e-4, dims=64)
    orb_pmm_tr = orbit_tr["pmm_b"]  # (800, 4, 576)
    pa_pairs = torch.cat([orb_pmm_tr[:, 0], orb_pmm_tr[:, 1], orb_pmm_tr[:, 0], orb_pmm_tr[:, 2]], dim=0)
    pb_pairs = torch.cat([orb_pmm_tr[:, 2], orb_pmm_tr[:, 3], orb_pmm_tr[:, 1], orb_pmm_tr[:, 3]], dim=0)
    R_block_64 = fit_block_rotation((pa_pairs - mb64) @ Wb64, (pb_pairs - mb64) @ Wb64)
    R_block_16 = fit_block_rotation((pa_pairs - mb16) @ Wb16, (pb_pairs - mb16) @ Wb16)

    # Train CleanJepa v0.3.1 SplitProjector (576 -> d_inv=128, d_var=64)
    split_proj, in_mu, in_sd, split_meta = train_split_projector(
        morph_tr["pmm_b"],
        morph_tr["actions"],
        orbit_tr["pmm_b"],
        orbit_tr["actions"],
        d_inv=128,
        d_var=64,
        epochs=120,
        batch_size=128,
        lr=1.5e-3,
        seed=42,
    )
    with torch.no_grad(), eval_mode(split_proj):
        zsp_m_tr = split_proj((pb_tr - in_mu) / in_sd)
        zsp_m_te = split_proj((pb_te - in_mu) / in_sd)
        zsp_o_tr = split_proj((opb_tr - in_mu) / in_sd)
        zsp_o_te = split_proj((opb_te - in_mu) / in_sd)
        zsp_orb_te_v = zsp_o_te.reshape(200, 4, 192)

    # 3. Comprehensive Disentanglement Table (`latent_mcc`, `linear_r2`, within-family `p0..p3`, `fam_acc`)
    print("\n=== Mission B1: Disentanglement Comparison (Model A vs Model B vs DSReg vs SplitJEPA) ===", flush=True)

    def score_rep(
        name: str,
        ho_tr: torch.Tensor,
        ho_te: torch.Tensor,
        hm_tr: torch.Tensor,
        hm_te: torch.Tensor,
    ) -> dict[str, Any]:
        # CleanJepa v0.3.1 exact `latent_mcc` & `linear_r2` on 9D globally consistent [phys6 + view3]
        mcc_9d = latent_mcc(cad_view_te, ho_te)
        mcc_phys6 = latent_mcc(phys_te_s, ho_te)
        mcc_view3 = latent_mcc(view3_te_s, ho_te)
        r2_all9_ols = linear_r2(ho_tr, cad_view_tr, ho_te, cad_view_te)
        r2_phys_ols = linear_r2(ho_tr, phys_tr_s, ho_te, phys_te_s)
        r2_view_ols = linear_r2(ho_tr, view3_tr_s, ho_te, view3_te_s)
        r2_el_ols = linear_r2(ho_tr, el_tr_s, ho_te, el_te_s)
        r2_phys_ridge = ridge_r2(ho_tr, phys_tr_s, ho_te, phys_te_s, lam=25.0)
        r2_view_ridge = ridge_r2(ho_tr, view3_tr_s, ho_te, view3_te_s, lam=25.0)
        wf_p_r2, wf_p_mcc = within_family_p_metrics(hm_tr, p4_m_tr, fam_m_tr, hm_te, p4_m_te, fam_m_te, lam=25.0)
        facc = fam_linear_acc(ho_tr, fam_orb_tr, ho_te, fam_orb_te)
        m = {
            "dim": int(ho_tr.size(1)),
            "mcc_cad_view_9d": round(mcc_9d, 4),
            "mcc_phys_cad6": round(mcc_phys6, 4),
            "mcc_view3": round(mcc_view3, 4),
            "mcc_within_fam_p4": wf_p_mcc,
            "linear_r2_all9": round(r2_all9_ols, 4),
            "linear_r2_phys6": round(r2_phys_ols, 4),
            "linear_r2_view3": round(r2_view_ols, 4),
            "linear_r2_el": round(r2_el_ols, 4),
            "ridge_r2_phys6": round(r2_phys_ridge, 4),
            "ridge_r2_view3": round(r2_view_ridge, 4),
            "within_fam_p4_ridge_r2": wf_p_r2,
            "family_acc_pct": facc,
        }
        print(
            f"  [Disentangle] {name:30s} (d={m['dim']:3d}) | "
            f"MCC(9d)={m['mcc_cad_view_9d']:.4f} MCC(CAD6)={m['mcc_phys_cad6']:.4f} MCC(p4_wf)={wf_p_mcc:.4f} | "
            f"R2(CAD6)={m['ridge_r2_phys6']:+.3f} R2(p4_wf)={wf_p_r2:+.3f} R2(el)={m['linear_r2_el']:+.3f} Fam={facc:5.1f}%",
            flush=True,
        )
        return m

    hbr64_o_tr = ((opb_tr - mb64) @ Wb64) @ R_block_64
    hbr64_o_te = ((opb_te - mb64) @ Wb64) @ R_block_64
    hbr64_m_tr = ((pb_tr - mb64) @ Wb64) @ R_block_64
    hbr64_m_te = ((pb_te - mb64) @ Wb64) @ R_block_64

    disentangle_table = {
        "model_a_pmm_576": score_rep("Model A Orbit (pmm 576d)", opa_tr, opa_te, pa_tr, pa_te),
        "model_b_pmm_576": score_rep("Model B Morph (pmm 576d)", opb_tr, opb_te, pb_tr, pb_te),
        "model_b_cls_192": score_rep("Model B Morph (CLS-only 192d)", orbit_tr["zcls_b"].reshape(-1, 192), orbit_te["zcls_b"].reshape(-1, 192), morph_tr["zcls_b"].reshape(-1, 192), morph_te["zcls_b"].reshape(-1, 192)),
        "model_a_white_16": score_rep("Model A Orbit (PCA-white 16d)", hwa_o_tr, hwa_o_te, hwa_m_tr, hwa_m_te),
        "model_b_white_16": score_rep("Model B Morph (PCA-white 16d)", hwb_o_tr, hwb_o_te, hwb_m_tr, hwb_m_te),
        "dsreg_posthoc_16": score_rep("DSReg fit_rotation (16d)", hwb_o_tr @ R_dsreg_post.T, hwb_o_te @ R_dsreg_post.T, hwb_m_tr @ R_dsreg_post.T, hwb_m_te @ R_dsreg_post.T),
        "dsreg_trained_head_16": score_rep("DSReg trained head+refit (16d)", h_dsh_o_tr, h_dsh_o_te, h_dsh_m_tr, h_dsh_m_te),
        "splitjepa_blockrot_16": score_rep("SplitJEPA fit_block_rot (16d)", hwb_o_tr @ R_block_16, hwb_o_te @ R_block_16, hwb_m_tr @ R_block_16, hwb_m_te @ R_block_16),
        "splitjepa_blockrot_64": score_rep("SplitJEPA fit_block_rot (64d)", hbr64_o_tr, hbr64_o_te, hbr64_m_tr, hbr64_m_te),
        "splitjepa_projector_192": score_rep("SplitJEPA SplitProjector (192d)", zsp_o_tr, zsp_o_te, zsp_m_tr, zsp_m_te),
    }

    # 4. SplitJEPA Block Separation Cross-Table + CleanJepa `block_recovery`
    print("\n=== Mission B2: SplitJEPA Block Separation Cross-Table & block_recovery ===", flush=True)

    def eval_blocks(
        name: str,
        ho_tr: torch.Tensor,
        ho_te: torch.Tensor,
        hm_tr: torch.Tensor,
        hm_te: torch.Tensor,
        d_h: int,
    ) -> dict[str, Any]:
        # CleanJepa v0.3.1 exact `block_recovery`: 6 invariant physical CAD factors vs 3 variant viewpoint factors
        br_9d = block_recovery(cad_view_tr, ho_tr, cad_view_te, ho_te, num_invariant=6, h_invariant=d_h)
        # Also 6 invariant CAD + 1 pure elevation `el` (7D)
        cad_el_tr = torch.cat([phys_tr_s, el_tr_s], dim=-1)
        cad_el_te = torch.cat([phys_te_s, el_te_s], dim=-1)
        br_cad_el = block_recovery(cad_el_tr, ho_tr, cad_el_te, ho_te, num_invariant=6, h_invariant=d_h)

        zi_o_tr, zi_o_te = ho_tr[:, :d_h], ho_te[:, :d_h]
        zv_o_tr, zv_o_te = ho_tr[:, d_h:], ho_te[:, d_h:]
        zi_m_tr, zi_m_te = hm_tr[:, :d_h], hm_te[:, :d_h]
        zv_m_tr, zv_m_te = hm_tr[:, d_h:], hm_te[:, d_h:]

        zi_p4_r2, _ = within_family_p_metrics(zi_m_tr, p4_m_tr, fam_m_tr, zi_m_te, p4_m_te, fam_m_te, lam=20.0)
        zv_p4_r2, _ = within_family_p_metrics(zv_m_tr, p4_m_tr, fam_m_tr, zv_m_te, p4_m_te, fam_m_te, lam=20.0)

        cross = {
            "z_inv_to_cad_phys6_r2": round(ridge_r2(zi_o_tr, phys_tr_s, zi_o_te, phys_te_s, lam=20.0), 4),
            "z_inv_to_cad_p4_wf_r2": zi_p4_r2,
            "z_inv_to_family_acc_pct": fam_linear_acc(zi_o_tr, fam_orb_tr, zi_o_te, fam_orb_te),
            "z_inv_to_el_r2": round(ridge_r2(zi_o_tr, el_tr_s, zi_o_te, el_te_s, lam=20.0), 4),
            "z_inv_to_view3_r2": round(ridge_r2(zi_o_tr, view3_tr_s, zi_o_te, view3_te_s, lam=20.0), 4),
            "z_var_to_el_r2": round(ridge_r2(zv_o_tr, el_tr_s, zv_o_te, el_te_s, lam=20.0), 4),
            "z_var_to_view3_r2": round(ridge_r2(zv_o_tr, view3_tr_s, zv_o_te, view3_te_s, lam=20.0), 4),
            "z_var_to_cad_phys6_r2": round(ridge_r2(zv_o_tr, phys_tr_s, zv_o_te, phys_te_s, lam=20.0), 4),
            "z_var_to_cad_p4_wf_r2": zv_p4_r2,
            "z_var_to_family_acc_pct": fam_linear_acc(zv_o_tr, fam_orb_tr, zv_o_te, fam_orb_te),
        }
        res = {
            "d_inv": d_h,
            "d_var": int(ho_tr.size(1) - d_h),
            "cross_table": cross,
            "block_recovery_cad6_view3": {k: round(float(v), 4) for k, v in br_9d.items()},
            "block_recovery_cad6_el1": {k: round(float(v), 4) for k, v in br_cad_el.items()},
        }
        print(
            f"  [SplitJEPA] {name:30s} | "
            f"z_inv: CAD6={cross['z_inv_to_cad_phys6_r2']:+.3f} p4={zi_p4_r2:+.3f} Fam={cross['z_inv_to_family_acc_pct']:4.1f}% El={cross['z_inv_to_el_r2']:+.3f} | "
            f"z_var: El={cross['z_var_to_el_r2']:+.3f} View3={cross['z_var_to_view3_r2']:+.3f} CAD6={cross['z_var_to_cad_phys6_r2']:+.3f} Fam={cross['z_var_to_family_acc_pct']:4.1f}% | "
            f"purity={br_cad_el['block_purity']:.4f}",
            flush=True,
        )
        return res

    # Compare unrotated 64-d PCs vs post-hoc fit_block_rotation(64d, 42/22) vs fit_block_rotation(16d, 10/6) vs trained SplitProjector(128/64)
    h64_o_unrot = (opb_tr - mb64) @ Wb64
    h64_o_unrot_te = (opb_te - mb64) @ Wb64
    h64_m_unrot = (pb_tr - mb64) @ Wb64
    h64_m_unrot_te = (pb_te - mb64) @ Wb64

    split_blocks = {
        "unrotated_pca_64": eval_blocks("Unrotated Model B PCA (42/22)", h64_o_unrot, h64_o_unrot_te, h64_m_unrot, h64_m_unrot_te, d_h=42),
        "posthoc_block_rot_64": eval_blocks("Post-hoc fit_block_rot (42/22)", hbr64_o_tr, hbr64_o_te, hbr64_m_tr, hbr64_m_te, d_h=42),
        "posthoc_block_rot_16": eval_blocks("Post-hoc fit_block_rot (10/6)", hwb_o_tr @ R_block_16, hwb_o_te @ R_block_16, hwb_m_tr @ R_block_16, hwb_m_te @ R_block_16, d_h=10),
        "trained_split_projector_192": eval_blocks("Trained SplitProjector (128/64)", zsp_o_tr, zsp_o_te, zsp_m_tr, zsp_m_te, d_h=128),
    }

    # Same-part multi-view invariance ratio on held-out orbit_te (200 unseen parts x 4 views)
    with torch.no_grad():
        def view_var_ratio(z_views: torch.Tensor) -> float:
            within = (z_views - z_views.mean(dim=1, keepdim=True)).pow(2).mean()
            total = (z_views - z_views.reshape(-1, z_views.size(-1)).mean(dim=0)).pow(2).mean().clamp_min(1e-8)
            return round(float((within / total).item()), 4)

        invariance_ratios = {
            "raw_pmm": view_var_ratio(orbit_te["pmm_b"]),
            "blockrot_z_inv": view_var_ratio(hbr64_o_te.reshape(200, 4, 64)[:, :, :42]),
            "blockrot_z_var": view_var_ratio(hbr64_o_te.reshape(200, 4, 64)[:, :, 42:]),
            "split_z_inv": view_var_ratio(zsp_orb_te_v[:, :, :128]),
            "split_z_var": view_var_ratio(zsp_orb_te_v[:, :, 128:]),
        }
        print(
            f"  [Held-Out Orbit View-Variance Ratio (lower=more view-invariant)] "
            f"raw_pmm={invariance_ratios['raw_pmm']:.4f} | "
            f"blockrot_inv={invariance_ratios['blockrot_z_inv']:.4f} / var={invariance_ratios['blockrot_z_var']:.4f} | "
            f"split_inv={invariance_ratios['split_z_inv']:.4f} / var={invariance_ratios['split_z_var']:.4f}",
            flush=True,
        )

    # 5. Zero-Shot Real-STL DFM AUROC on 20 bundled real meshes (160 configs)
    print("\n=== Mission B3: Zero-Shot Real-STL DFM AUROC (20 Meshes / 160 Configs) ===", flush=True)
    stl_dfm = eval_real_stl_dfm(model_b, split_proj, in_mu, in_sd, mb64, Wb64, R_block_64)

    payload = {
        "mission": "Mission B — CleanJepa v0.3.1 DSReg & SplitJEPA Disentanglement on Forma 3D CAD",
        "dataset": {
            "morph_train_parts": 800,
            "morph_test_parts": 200,
            "orbit_train_parts": 800,
            "orbit_test_parts": 200,
            "steps_per_part": 4,
            "img_size": 128,
            "peak_disk_chunk_mb": 39.3,
        },
        "dsreg_criteria": {
            "posthoc_16d": {
                "criterion_before": round(float(info_post["criterion_before"]), 6),
                "criterion_after": round(float(info_post["criterion_after"]), 6),
                "reduction_pct": round(100.0 * (1.0 - info_post["criterion_after"] / info_post["criterion_before"]), 2),
            },
            "trained_head_16d": {
                "criterion_before": round(float(info_post["criterion_before"]), 6),
                "criterion_after": round(float(crit_head), 6),
                "reduction_pct": round(100.0 * (1.0 - crit_head / info_post["criterion_before"]), 2),
                "refit_before": round(float(refit_info["criterion_before"]), 6),
                "refit_after": round(float(refit_info["criterion_after"]), 6),
            },
        },
        "disentanglement_table": disentangle_table,
        "splitjepa_training": split_meta,
        "splitjepa_block_recovery": split_blocks,
        "heldout_orbit_view_variance_ratio": invariance_ratios,
        "zero_shot_real_stl_dfm": stl_dfm,
        "total_wall_sec": round(time.perf_counter() - t_all, 2),
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[Mission B] Saved -> {OUT_JSON} ({payload['total_wall_sec']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
