"""Shared CleanJepa training, probing, and evaluation utilities for Forma experiments."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from cleanjepa import (
    EMAEncoder,
    JEPAWorldModel,
    RDMReg,
    SIGReg,
    VICReg,
    ViTEncoder,
    latent_diagnostics,
    rollout_mse,
)
from cleanjepa.utils import eval_mode


@dataclass
class TrainConfig:
    method: str = "lewm"  # lewm | lewm_muon | lpwm | vicreg | noreg | token_jepa
    img_size: int = 64
    patch_size: int = 8
    embed_dim: int = 96
    enc_depth: int = 4
    enc_heads: int = 4
    pred_depth: int = 2
    pred_heads: int = 4
    history_size: int = 3
    batch_size: int = 64
    epochs: int = 12
    max_steps: int = 320
    lr: float = 1.5e-3
    weight_decay: float = 1e-4
    seed: int = 0
    num_threads: int = 8


def _newton_schulz5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """5-step quintic Newton-Schulz orthogonalization (Jordan et al., Muon / LeVJEPA 1.6)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.float()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + eps)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


class Muon(torch.optim.Optimizer):
    """Minimal pure-PyTorch Muon optimizer for 2D weight matrices (LeVJEPA 1.6, arXiv:2612.06223)."""

    def __init__(self, params, lr: float = 0.015, momentum: float = 0.95, weight_decay: float = 1e-4, ns_steps: int = 5):
        defaults = dict(lr=lr, momentum=momentum, weight_decay=weight_decay, ns_steps=ns_steps)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            beta = group["momentum"]
            wd = group["weight_decay"]
            ns_steps = group["ns_steps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "buf" not in state:
                    state["buf"] = torch.zeros_like(g)
                buf = state["buf"]
                buf.mul_(beta).add_(g)
                # Nesterov lookahead + Newton-Schulz orthogonalization
                u = g + beta * buf
                orth = _newton_schulz5(u, steps=ns_steps)
                # Match RMS update scale across rectangular matrices (Moonlight / LeVJEPA convention)
                scale = math.sqrt(max(p.size(0), p.size(1)) / max(min(p.size(0), p.size(1)), 1))
                if wd > 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(orth, alpha=-lr * scale)
        return loss


def build_model_and_reg(
    action_dim: int,
    cfg: TrainConfig,
) -> tuple[JEPAWorldModel, nn.Module | None, float]:
    torch.manual_seed(cfg.seed)
    enc = ViTEncoder(
        img_size=cfg.img_size,
        patch_size=cfg.patch_size,
        embed_dim=cfg.embed_dim,
        depth=cfg.enc_depth,
        heads=cfg.enc_heads,
        mlp_ratio=2.0,
    )

    rep = "cls"
    head_mode = "direct"
    relu_out = False
    pool = 2
    reg: nn.Module | None = None
    reg_weight = 0.0

    if cfg.method == "lewm":
        reg = SIGReg(num_proj=512)
        reg_weight = 0.09
    elif cfg.method == "lewm_muon":
        # LeVJEPA 1.6 recipe (arXiv:2612.06223): Muon on 2D weights + SIGReg weight 0.06
        reg = SIGReg(num_proj=512)
        reg_weight = 0.06
    elif cfg.method == "lpwm":
        relu_out = True
        reg = RDMReg(num_proj=1024)
        reg_weight = 0.5
    elif cfg.method == "vicreg":
        reg = VICReg(std_weight=25.0, cov_weight=1.0)
        reg_weight = 0.05
    elif cfg.method == "noreg":
        reg = None
        reg_weight = 0.0
    elif cfg.method == "token_jepa":
        rep = "patches"
        head_mode = "residual"
        pool = 2  # 8x8 -> 4x4 = 16 spatial tokens
        reg = SIGReg(num_proj=512, token_mode="framemean")
        reg_weight = 0.09
    else:
        raise ValueError(f"Unknown method: {cfg.method}")

    wm = JEPAWorldModel(
        encoder=enc,
        action_dim=action_dim,
        embed_dim=cfg.embed_dim,
        history_size=cfg.history_size,
        representation=rep,
        pool=pool,
        head_mode=head_mode,
        relu_out=relu_out,
        predictor_depth=cfg.pred_depth,
        predictor_heads=cfg.pred_heads,
        predictor_dim_head=cfg.embed_dim // cfg.pred_heads,
        predictor_mlp_dim=cfg.embed_dim * 2,
        projector_hidden_dim=cfg.embed_dim * 2,
        dropout=0.0,
        factorized_predictor=(rep == "patches"),
    )
    return wm, reg, reg_weight


def _eval_model(
    wm: JEPAWorldModel,
    val_loader: DataLoader,
    max_batches: int = 8,
) -> dict[str, float]:
    embs = []
    rmses_1 = []
    rmses_3 = []
    rmses_mean = []
    with torch.no_grad(), eval_mode(wm):
        for bi, batch in enumerate(val_loader):
            if bi >= max_batches:
                break
            px = batch["pixels"]
            act = batch["action"]
            emb = wm.encode_pixels(px)
            embs.append(emb)
            rm = rollout_mse(wm, px, act, init_steps=1)
            rmses_1.append(float(rm["rollout_mse_1"]))
            rmses_3.append(float(rm[f"rollout_mse_{px.size(1) - 1}"]))
            rmses_mean.append(float(rm["rollout_mse_mean"]))
    all_emb = torch.cat(embs, dim=0)
    diag = latent_diagnostics(all_emb)
    out = {k: float(v) for k, v in diag.items()}
    out["rollout_mse_1"] = float(np.mean(rmses_1))
    out["rollout_mse_end"] = float(np.mean(rmses_3))
    out["rollout_mse_mean"] = float(np.mean(rmses_mean))
    return out


def train_world_model(
    train_ds: Any,
    val_ds: Any,
    cfg: TrainConfig,
    verbose: bool = True,
) -> tuple[JEPAWorldModel, dict[str, Any]]:
    torch.set_num_threads(cfg.num_threads)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    wm, reg, reg_weight = build_model_and_reg(train_ds.action_dim, cfg)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, drop_last=False)

    # Record BEFORE (untrained) metrics
    before_metrics = _eval_model(wm, val_loader)

    total_steps = min(cfg.max_steps, cfg.epochs * max(len(train_loader), 1))
    if cfg.method == "lewm_muon":
        # LeVJEPA 1.6 (arXiv:2612.06223): Muon for 2D hidden weight matrices, AdamW for 1D/embeddings
        muon_params, adam_params = [], []
        for name, p in wm.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim == 2 and "pos" not in name and "cls" not in name and "patch" not in name:
                muon_params.append(p)
            else:
                adam_params.append(p)
        optimizers: list[torch.optim.Optimizer] = [
            Muon(muon_params, lr=cfg.lr * 7.5, momentum=0.95, weight_decay=cfg.weight_decay),
            torch.optim.AdamW(adam_params, lr=cfg.lr, weight_decay=cfg.weight_decay),
        ]
    else:
        optimizers = [torch.optim.AdamW(wm.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)]
    schedulers = [
        torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=max(total_steps, 1), eta_min=o.param_groups[0]["lr"] * 0.05)
        for o in optimizers
    ]

    history: list[dict[str, float]] = []
    step = 0
    t_start = time.perf_counter()
    step_times: list[float] = []

    wm.train()
    for ep in range(cfg.epochs):
        ep_pred, ep_reg, ep_tot = [], [], []
        for batch in train_loader:
            if step >= total_steps:
                break
            ts0 = time.perf_counter()
            px = batch["pixels"]   # (B, T, C, H, W)
            act = batch["action"]  # (B, T, A)
            H = min(cfg.history_size, px.size(1) - 1)

            emb = wm.encode_pixels(px)
            act_emb = wm.encode_actions(act)
            pred = wm.predict(emb[:, :H], act_emb[:, :H])
            pred_loss = F.mse_loss(pred, emb[:, 1 : H + 1])

            if reg is not None and reg_weight > 0.0:
                reg_out = reg(emb)
                reg_loss = reg_out[0] if isinstance(reg_out, tuple) else reg_out
                loss = pred_loss + reg_weight * reg_loss
                reg_val = float(reg_loss.detach())
            else:
                loss = pred_loss
                reg_val = 0.0

            for o in optimizers:
                o.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(wm.parameters(), 2.0)
            for o, sc in zip(optimizers, schedulers):
                o.step()
                sc.step()

            step_times.append((time.perf_counter() - ts0) * 1000.0)
            ep_pred.append(float(pred_loss.detach()))
            ep_reg.append(reg_val)
            ep_tot.append(float(loss.detach()))
            step += 1

        if ep_pred:
            history.append({
                "epoch": ep + 1,
                "step": step,
                "pred_loss": float(np.mean(ep_pred)),
                "reg_loss": float(np.mean(ep_reg)),
                "total_loss": float(np.mean(ep_tot)),
            })
        if step >= total_steps:
            break

    train_sec = time.perf_counter() - t_start
    after_metrics = _eval_model(wm, val_loader)
    n_params = sum(p.numel() for p in wm.parameters())

    summary = {
        "method": cfg.method,
        "params": n_params,
        "steps": step,
        "train_sec": round(train_sec, 2),
        "ms_per_step": round(float(np.median(step_times)) if step_times else 0.0, 2),
        "before": before_metrics,
        "after": after_metrics,
        "history": history,
    }
    if verbose:
        print(
            f"[{cfg.method:10s}] steps={step:3d} ({train_sec:4.1f}s, {summary['ms_per_step']:5.1f}ms/st) | "
            f"rank {before_metrics['eff_rank']:4.1f}->{after_metrics['eff_rank']:4.1f} | "
            f"std {before_metrics['emb_std']:.3f}->{after_metrics['emb_std']:.3f} | "
            f"rMSE1 {before_metrics['rollout_mse_1']:.3f}->{after_metrics['rollout_mse_1']:.3f}"
        )
    return wm, summary


def train_ijepa_ema_encoder(
    pixels_u8: np.ndarray,
    cfg: TrainConfig,
    verbose: bool = True,
) -> tuple[ViTEncoder, dict[str, Any]]:
    """Minimal pure-CleanJepa I-JEPA (masked 2D patch prediction + EMAEncoder) for Exp 4 probing."""
    torch.set_num_threads(cfg.num_threads)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    ctx_enc = ViTEncoder(
        img_size=cfg.img_size,
        patch_size=cfg.patch_size,
        embed_dim=cfg.embed_dim,
        depth=cfg.enc_depth,
        heads=cfg.enc_heads,
        mlp_ratio=2.0,
    )
    ema = EMAEncoder(ctx_enc)
    num_patches = ctx_enc.grid_size ** 2
    mask_token = nn.Parameter(torch.randn(1, 1, cfg.embed_dim) * 0.02)
    pred_pos = nn.Parameter(torch.randn(1, num_patches, cfg.embed_dim) * 0.02)
    pred_layer = nn.TransformerEncoderLayer(
        d_model=cfg.embed_dim,
        nhead=cfg.enc_heads,
        dim_feedforward=cfg.embed_dim * 2,
        batch_first=True,
        norm_first=True,
        activation="gelu",
    )
    predictor = nn.Sequential(nn.TransformerEncoder(pred_layer, num_layers=2), nn.LayerNorm(cfg.embed_dim))
    opt = torch.optim.AdamW(
        list(ctx_enc.parameters()) + list(predictor.parameters()) + [mask_token, pred_pos],
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )

    from forma_env import normalize_rgb_batch

    N = len(pixels_u8)
    grid = ctx_enc.grid_size
    t0 = time.perf_counter()
    steps = min(cfg.max_steps, 220)
    losses = []
    for s in range(steps):
        idx = np.random.randint(0, N, size=cfg.batch_size)
        x = normalize_rgb_batch(pixels_u8[idx])

        # Sample a 3x3 or 4x4 target block mask (I-JEPA style)
        bh, bw = 4, 4
        r0 = int(np.random.randint(0, grid - bh + 1))
        c0 = int(np.random.randint(0, grid - bw + 1))
        tgt_mask = torch.zeros(grid, grid, dtype=torch.bool)
        tgt_mask[r0 : r0 + bh, c0 : c0 + bw] = True
        flat_tgt = tgt_mask.flatten()
        ctx_idx = (~flat_tgt).nonzero(as_tuple=True)[0]
        tgt_idx = flat_tgt.nonzero(as_tuple=True)[0]

        with torch.no_grad():
            tgt_all = ema.target(x, return_tokens="patches", pool=1)
            tgt_feats = F.layer_norm(tgt_all[:, tgt_idx], (cfg.embed_dim,))

        # Mask target tokens out of context input via zeroing those patches in pixel space
        x_masked = x.clone()
        ps = cfg.patch_size
        x_masked[:, :, r0 * ps : (r0 + bh) * ps, c0 * ps : (c0 + bw) * ps] = 0.0
        ctx_all = ctx_enc(x_masked, return_tokens="patches", pool=1)

        tokens = torch.zeros_like(ctx_all)
        tokens[:, ctx_idx] = ctx_all[:, ctx_idx]
        tokens[:, tgt_idx] = mask_token.expand(x.size(0), tgt_idx.numel(), -1)
        pred_all = predictor(tokens + pred_pos)
        loss = F.mse_loss(pred_all[:, tgt_idx], tgt_feats)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ctx_enc.parameters(), 2.0)
        opt.step()
        ema.update(ctx_enc, EMAEncoder.linear_momentum(s, steps, base=0.985, final=0.998))
        losses.append(float(loss.detach()))

    dt = time.perf_counter() - t0
    if verbose:
        print(f"[ijepa_ema ] steps={steps:3d} ({dt:4.1f}s) | loss {losses[0]:.3f}->{losses[-1]:.3f}")
    return ema.target, {"method": "ijepa_ema", "steps": steps, "train_sec": round(dt, 2), "final_loss": losses[-1]}


@torch.no_grad()
def encode_frames_flat(model: nn.Module, pixels_u8: np.ndarray, batch_size: int = 128) -> np.ndarray:
    """Encode (N, H, W, 3) uint8 -> (N, D) float32 embeddings (handles JEPAWorldModel or ViTEncoder)."""
    from forma_env import normalize_rgb_batch

    out = []
    with eval_mode(model):
        for i in range(0, len(pixels_u8), batch_size):
            x = normalize_rgb_batch(pixels_u8[i : i + batch_size])
            if isinstance(model, JEPAWorldModel):
                z = model.encode_pixels(x.unsqueeze(1)).squeeze(1)  # (B, D) or (B, P, D)
                if z.ndim == 3:
                    z = z.mean(dim=1)
            else:
                z = model(x, return_tokens="cls")
            out.append(z.float().cpu().numpy())
    return np.concatenate(out, axis=0)


def ridge_probe_metrics(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    alphas: tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0, 10.0),
) -> dict[str, float]:
    """Closed-form Ridge linear probe returning best R^2 and MAE on held-out validation set."""
    if y_train.ndim == 1:
        y_train = y_train[:, None]
        y_val = y_val[:, None]
    mu = X_train.mean(axis=0, keepdims=True)
    sd = X_train.std(axis=0, keepdims=True) + 1e-6
    Xt = np.hstack([(X_train - mu) / sd, np.ones((len(X_train), 1), dtype=np.float32)])
    Xv = np.hstack([(X_val - mu) / sd, np.ones((len(X_val), 1), dtype=np.float32)])

    D = Xt.shape[1]
    eye = np.eye(D, dtype=np.float64)
    eye[-1, -1] = 0.0  # don't regularize bias
    Xt64 = Xt.astype(np.float64)
    yt64 = y_train.astype(np.float64)
    Xv64 = Xv.astype(np.float64)
    yv64 = y_val.astype(np.float64)

    best_r2 = -1e9
    best_mae = 1e9
    xtx = Xt64.T @ Xt64
    xty = Xt64.T @ yt64
    for alpha in alphas:
        w = np.linalg.solve(xtx + alpha * eye, xty)
        pred = Xv64 @ w
        ss_res = np.sum((yv64 - pred) ** 2, axis=0)
        ss_tot = np.sum((yv64 - yv64.mean(axis=0, keepdims=True)) ** 2, axis=0) + 1e-12
        r2 = float(np.mean(1.0 - ss_res / ss_tot))
        mae = float(np.mean(np.abs(yv64 - pred)))
        if r2 > best_r2:
            best_r2 = r2
            best_mae = mae
    return {"r2": best_r2, "mae": best_mae}


def linear_cls_probe_metrics(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    num_classes: int,
    steps: int = 200,
) -> dict[str, float]:
    """L2-regularized multinomial logistic linear probe (accuracy + macro-F1)."""
    mu = X_train.mean(axis=0, keepdims=True)
    sd = X_train.std(axis=0, keepdims=True) + 1e-6
    Xt = torch.from_numpy(((X_train - mu) / sd).astype(np.float32))
    Xv = torch.from_numpy(((X_val - mu) / sd).astype(np.float32))
    yt = torch.from_numpy(y_train.astype(np.int64))
    yv = torch.from_numpy(y_val.astype(np.int64))

    torch.manual_seed(0)
    clf = nn.Linear(Xt.size(1), num_classes)
    opt = torch.optim.AdamW(clf.parameters(), lr=0.05, weight_decay=1e-2)
    for _ in range(steps):
        loss = F.cross_entropy(clf(Xt), yt)
        opt.zero_grad()
        loss.backward()
        opt.step()

    with torch.no_grad():
        preds = clf(Xv).argmax(dim=-1).numpy()
    truth = yv.numpy()
    acc = float((preds == truth).mean())
    f1s = []
    for c in range(num_classes):
        tp = float(((preds == c) & (truth == c)).sum())
        fp = float(((preds == c) & (truth != c)).sum())
        fn = float(((preds != c) & (truth == c)).sum())
        if tp + fp + fn > 0:
            f1s.append(2 * tp / max(2 * tp + fp + fn, 1e-9))
    return {"acc": acc, "macro_f1": float(np.mean(f1s)) if f1s else 0.0}


def pca_2d(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Centered SVD 2D PCA projection returning (proj (N,2), explained_var_ratio (2,))."""
    Xc = X.astype(np.float64) - X.mean(axis=0, keepdims=True)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    var = (S**2) / max(len(Xc) - 1, 1)
    ratio = var[:2] / max(var.sum(), 1e-12)
    return (Xc @ Vt[:2].T).astype(np.float32), ratio.astype(np.float32)


@torch.no_grad()
def patch_pca_and_spatial_coherence(
    model: nn.Module,
    pixels_u8: np.ndarray,
    batch_size: int = 64,
) -> tuple[np.ndarray, float]:
    """LeVJEPA scaling diagnostic (arXiv:2612.06223):
    1) Map final-layer ViT patch tokens' top-3 PCs -> RGB (N, G, G, 3) in [0, 1].
    2) Compute spatial coherence = mean cosine sim of 4-neighbors minus mean cosine sim over all pairs.
    """
    from forma_env import normalize_rgb_batch

    enc = model.encoder if isinstance(model, JEPAWorldModel) else model
    tokens_list = []
    with eval_mode(model):
        for i in range(0, len(pixels_u8), batch_size):
            x = normalize_rgb_batch(pixels_u8[i : i + batch_size])
            tok = enc(x, return_tokens="patches", pool=1)  # (B, G*G, D)
            tokens_list.append(tok.float().cpu())
    toks = torch.cat(tokens_list, dim=0)  # (N, P, D)
    N, P, D = toks.shape
    G = int(round(math.sqrt(P)))

    # Spatial coherence (per image, averaged across N)
    t_norm = F.normalize(toks, dim=-1)  # (N, P, D)
    sim_all = torch.bmm(t_norm, t_norm.transpose(1, 2))  # (N, P, P)
    # Exclude diagonal for all-pairs mean
    eye = torch.eye(P, dtype=torch.bool).unsqueeze(0)
    all_pair_mean = sim_all.masked_fill(eye, 0.0).sum(dim=(1, 2)) / (P * (P - 1))

    grid_t = t_norm.reshape(N, G, G, D)
    h_sim = (grid_t[:, :, :-1] * grid_t[:, :, 1:]).sum(dim=-1).mean(dim=(1, 2))
    v_sim = (grid_t[:, :-1, :] * grid_t[:, 1:, :]).sum(dim=-1).mean(dim=(1, 2))
    nbr_mean = 0.5 * (h_sim + v_sim)
    coherence = float((nbr_mean - all_pair_mean).mean().item())

    # Top-3 PCA RGB across all tokens in batch
    flat = toks.reshape(-1, D).numpy().astype(np.float64)
    flat_c = flat - flat.mean(axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(flat_c, full_matrices=False)
    proj3 = (flat_c @ Vt[:3].T).reshape(N, G, G, 3)
    # Percentile-normalize to [0, 1] for crisp visual contrast
    lo = np.percentile(proj3, 2, axis=(0, 1, 2), keepdims=True)
    hi = np.percentile(proj3, 98, axis=(0, 1, 2), keepdims=True)
    rgb_maps = np.clip((proj3 - lo) / np.maximum(hi - lo, 1e-6), 0.0, 1.0).astype(np.float32)
    return rgb_maps, coherence

