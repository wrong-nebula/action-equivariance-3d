"""Self-contained Long-Horizon Anti-Collapse & Attention-Free ConvWM primitives for CleanJepa v0.3.1+.

Provides drop-in implementations of:
  - `SVReg` & `SlowSVReg` (Ren et al., arXiv:2611.35007)
  - `ChannelLayerNorm2d`, `ConvResBlock`, `ConvEncoder`, `MLPPredictor`, `GatedResidualHead`
  - `make_conv_jepa_world_model` & `multistep_rollout_loss` (`-SG` / `+SG` / `EMA` multi-step rollouts)
  - `participation_ratio`, `trajectory_jaggedness`, `distance_rank_correlation`,
    `fit_ridge_probe`, and 32-step `probed_rollout_r2`

Compatible out of the box with unmodified upstream `CleanJepa v0.3.1` as well as patched `CleanJepa`.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import torch
import torch.nn.functional as F
from cleanjepa import JEPAWorldModel
from cleanjepa.models.jepa import autoregressive_rollout
from cleanjepa.utils import eval_mode
from torch import nn


@contextmanager
def _disable_autocast(device: torch.device) -> Iterator[None]:
    if device.type in ("cuda", "cpu"):
        with torch.amp.autocast(device.type, enabled=False):
            yield
    else:
        yield


def _flatten_samples(emb: torch.Tensor) -> torch.Tensor:
    x = emb.detach().float()
    if x.ndim == 4:
        x = x.mean(dim=2)
    if x.ndim == 3:
        x = x.reshape(-1, x.size(-1))
    if x.ndim != 2:
        raise ValueError(f"Expected 2D, 3D, or 4D embedding tensor, got {tuple(emb.shape)}")
    return x


class SVReg(nn.Module):
    """One-sided sliced standard-deviation floor along random unit directions (arXiv:2611.35007)."""

    def __init__(
        self,
        num_proj: int = 1024,
        target_std: float = 1.0,
        eps: float = 1e-4,
        std_correction: int = 1,
        token_mode: str = "framemean",
        pool_time: bool = True,
    ) -> None:
        super().__init__()
        if num_proj < 1 or target_std <= 0 or eps <= 0 or std_correction not in (0, 1):
            raise ValueError(
                f"Invalid SVReg parameters: num_proj={num_proj}, target_std={target_std}, "
                f"eps={eps}, std_correction={std_correction}"
            )
        if token_mode not in ("framemean", "per_position"):
            raise ValueError(f"Unsupported token_mode={token_mode!r}")
        self.num_proj = num_proj
        self.target_std = target_std
        self.eps = eps
        self.std_correction = std_correction
        self.token_mode = token_mode
        self.pool_time = pool_time

    def _to_groups(self, emb: torch.Tensor) -> torch.Tensor:
        if emb.ndim == 2:
            return emb.unsqueeze(0)
        if emb.ndim == 3:
            B, T, D = emb.shape
            return emb.reshape(1, B * T, D) if self.pool_time else emb.transpose(0, 1)
        if emb.ndim == 4:
            B, T, N, D = emb.shape
            if self.token_mode == "framemean":
                pooled = emb.mean(dim=2)
                return pooled.reshape(1, B * T, D) if self.pool_time else pooled.transpose(0, 1)
            if self.pool_time:
                return emb.permute(2, 0, 1, 3).reshape(N, B * T, D)
            return emb.permute(1, 2, 0, 3).reshape(T * N, B, D)
        raise ValueError(f"Expected 2D, 3D, or 4D tensor, got shape {tuple(emb.shape)}")

    def _sliced_hinge(self, groups: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        _, M, D = groups.shape
        centered = groups - groups.mean(dim=1, keepdim=True)
        dirs = torch.randn(D, self.num_proj, device=groups.device, dtype=groups.dtype)
        dirs = dirs / dirs.norm(p=2, dim=0, keepdim=True).clamp_min(1e-12)
        proj = centered @ dirs
        corr = min(self.std_correction, max(M - 1, 0))
        std = torch.sqrt(proj.var(dim=1, correction=corr) + self.eps)
        loss = F.relu(self.target_std - std).square().mean()
        stats = {
            "svreg_loss": loss.detach(),
            "svreg_min_std": std.min().detach(),
            "svreg_mean_std": std.mean().detach(),
        }
        return loss, stats

    def forward(self, emb: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        with _disable_autocast(emb.device):
            groups = self._to_groups(emb.float())
            return self._sliced_hinge(groups)


class SlowSVReg(nn.Module):
    """SVReg combined with variance-normalized slowness on trailing latent channels (Slow SVReg)."""

    def __init__(
        self,
        num_proj: int = 1024,
        svreg_weight: float = 1.0,
        slow_weight: float = 1.0,
        slow_frac: float = 0.125,
        slow_dim: int | None = None,
        target_std: float = 1.0,
        eps: float = 1e-4,
        std_correction: int = 1,
        token_mode: str = "framemean",
        pool_time: bool = True,
    ) -> None:
        super().__init__()
        if svreg_weight < 0 or slow_weight < 0:
            raise ValueError(f"Weights must be non-negative, got svreg={svreg_weight}, slow={slow_weight}")
        if slow_dim is None and not 0.0 < slow_frac <= 1.0:
            raise ValueError(f"slow_frac must lie in (0, 1], got {slow_frac}")
        if slow_dim is not None and slow_dim < 1:
            raise ValueError(f"slow_dim must be >= 1, got {slow_dim}")
        self.svreg = SVReg(
            num_proj=num_proj,
            target_std=target_std,
            eps=eps,
            std_correction=std_correction,
            token_mode=token_mode,
            pool_time=pool_time,
        )
        self.svreg_weight = svreg_weight
        self.slow_weight = slow_weight
        self.slow_frac = slow_frac
        self.slow_dim = slow_dim
        self.eps = eps
        self.std_correction = std_correction
        self.token_mode = token_mode

    def resolve_slow_dim(self, dim: int) -> int:
        if self.slow_dim is not None:
            if self.slow_dim > dim:
                raise ValueError(f"slow_dim={self.slow_dim} exceeds embedding dim={dim}")
            return self.slow_dim
        return max(1, min(dim, int(round(dim * self.slow_frac))))

    def _slow_penalty(self, emb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if emb.ndim not in (3, 4) or emb.size(1) < 2:
            raise ValueError(
                f"SlowSVReg needs temporal embeddings (B, T >= 2, D) or (B, T >= 2, N, D), got {tuple(emb.shape)}"
            )
        if emb.ndim == 4:
            seq = emb.mean(dim=2).unsqueeze(0) if self.token_mode == "framemean" else emb.permute(2, 0, 1, 3)
        else:
            seq = emb.unsqueeze(0)

        G, B, T, D = seq.shape
        k = self.resolve_slow_dim(D)
        b = seq[..., D - k :]
        diff_sq = (b[:, :, 1:, :] - b[:, :, :-1, :]).square().sum(dim=-1).mean(dim=(1, 2))
        flat = b.reshape(G, B * T, k)
        corr = min(self.std_correction, max(B * T - 1, 0))
        var_trace = flat.var(dim=1, correction=corr).sum(dim=-1)
        slow_per_group = diff_sq / (2.0 * var_trace + self.eps)
        return slow_per_group.mean(), var_trace.mean()

    def forward(self, emb: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        with _disable_autocast(emb.device):
            x = emb.float()
            slow_loss, var_trace = self._slow_penalty(x)
            sv_loss, sv_stats = self.svreg(x)
            total = self.svreg_weight * sv_loss + self.slow_weight * slow_loss
            stats = {
                **sv_stats,
                "slow_loss": slow_loss.detach(),
                "slow_var_trace": var_trace.detach(),
            }
            return total, stats


class ChannelLayerNorm2d(nn.Module):
    """Per-pixel `LayerNorm` over channel axis `C` of `(B, C, H, W)` feature maps."""

    def __init__(self, channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(channels, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class ConvResBlock(nn.Module):
    """Pre-norm `3x3` residual convolutional block with zero batch-statistic dependency."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm1 = ChannelLayerNorm2d(channels)
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)
        self.norm2 = ChannelLayerNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.gelu(self.norm1(x)))
        h = self.conv2(F.gelu(self.norm2(h)))
        return x + h


class ConvEncoder(nn.Module):
    """Attention-free strided convolutional encoder with spatial flatten-projection."""

    def __init__(
        self,
        img_size: int = 64,
        in_chans: int = 3,
        embed_dim: int = 128,
        channels: tuple[int, ...] = (32, 44, 56, 48),
        blocks_per_stage: tuple[int, ...] | int = (1, 1, 1, 0),
    ) -> None:
        super().__init__()
        if len(channels) < 1:
            raise ValueError("channels must have at least one stage")
        downsample = 2 ** len(channels)
        if img_size < downsample or img_size % downsample != 0:
            raise ValueError(f"img_size={img_size} must be a positive multiple of downsample={downsample}")
        blocks = (blocks_per_stage,) * len(channels) if isinstance(blocks_per_stage, int) else tuple(blocks_per_stage)
        if len(blocks) != len(channels) or any(b < 0 for b in blocks):
            raise ValueError(f"Invalid blocks_per_stage={blocks_per_stage} for {len(channels)} stages")

        self.img_size = img_size
        self.patch_size = downsample
        self.grid_size = img_size // downsample
        self.in_chans = in_chans
        self.embed_dim = embed_dim
        self.channels = tuple(channels)
        self.blocks_per_stage = blocks

        stages: list[nn.Module] = []
        c_prev = in_chans
        for c_out, n_blk in zip(self.channels, blocks, strict=True):
            stage_layers: list[nn.Module] = [
                nn.Conv2d(c_prev, c_out, kernel_size=3, stride=2, padding=1),
                ChannelLayerNorm2d(c_out),
                nn.GELU(),
            ]
            for _ in range(n_blk):
                stage_layers.append(ConvResBlock(c_out))
            stages.append(nn.Sequential(*stage_layers))
            c_prev = c_out
        self.stages = nn.ModuleList(stages)

        c_last = self.channels[-1]
        flat_dim = self.grid_size * self.grid_size * c_last
        self.flat_norm = nn.LayerNorm(flat_dim)
        self.head = nn.Linear(flat_dim, embed_dim)

    def forward_grid(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for stage in self.stages:
            h = stage(h)
        return h

    def forward(
        self,
        x: torch.Tensor,
        return_tokens: str = "cls",
        pool: int = 1,
        mask_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if mask_indices is not None:
            raise ValueError("ConvEncoder does not use token mask_indices")
        if return_tokens not in ("cls", "patches"):
            raise ValueError(f"Unsupported return_tokens={return_tokens!r}")
        grid = self.forward_grid(x)
        B, C_last, G, _ = grid.shape
        if return_tokens == "cls":
            return self.head(self.flat_norm(grid.reshape(B, G * G * C_last)))
        if pool > 1:
            if G % pool != 0:
                raise ValueError(f"pool={pool} must divide grid_size={G}")
            grid = F.avg_pool2d(grid, kernel_size=pool, stride=pool)
        return grid.flatten(2).transpose(1, 2)


class _ResidualMLPBlock(nn.Module):
    def __init__(self, dim: int, mlp_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, mlp_dim)
        self.fc2 = nn.Linear(mlp_dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc2(self.drop(F.gelu(self.fc1(self.norm(x)))))
        return x + self.drop(h)


class MLPPredictor(nn.Module):
    """Attention-free causal sliding-window MLP dynamics predictor `(B, T, D), (B, T, D) -> (B, T, D)`."""

    def __init__(
        self,
        num_frames: int = 2,
        embed_dim: int = 128,
        depth: int = 2,
        mlp_dim: int = 256,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if num_frames < 1 or embed_dim < 1 or depth < 1 or mlp_dim < 1:
            raise ValueError(
                f"Invalid MLPPredictor config: num_frames={num_frames}, embed_dim={embed_dim}, "
                f"depth={depth}, mlp_dim={mlp_dim}"
            )
        self.num_frames = num_frames
        self.embed_dim = embed_dim
        in_width = 2 * num_frames * embed_dim
        self.in_norm = nn.LayerNorm(in_width)
        self.in_proj = nn.Linear(in_width, embed_dim)
        self.blocks = nn.ModuleList([_ResidualMLPBlock(embed_dim, mlp_dim, dropout) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or cond.ndim != 3 or x.shape != cond.shape:
            raise ValueError(f"MLPPredictor expects matching (B, T, D) inputs, got {tuple(x.shape)} and {tuple(cond.shape)}")
        B, T, D = x.shape
        H = self.num_frames
        if H > 1:
            x_pad = torch.cat([x[:, :1].expand(B, H - 1, D), x], dim=1)
            c_pad = torch.cat([cond[:, :1].expand(B, H - 1, D), cond], dim=1)
            windows = [
                torch.cat([x_pad[:, t : t + H].reshape(B, H * D), c_pad[:, t : t + H].reshape(B, H * D)], dim=-1)
                for t in range(T)
            ]
            joined = torch.stack(windows, dim=1)
        else:
            joined = torch.cat([x, cond], dim=-1)
        h = F.gelu(self.in_proj(self.in_norm(joined)))
        for blk in self.blocks:
            h = blk(h)
        return self.norm(h)


class GatedResidualHead(nn.Module):
    """Per-channel LayerScale-style gated residual head `z_t + gate * proj(h)` (`c_0 = 0.1`)."""

    def __init__(self, embed_dim: int, gate_init: float = 0.1) -> None:
        super().__init__()
        if embed_dim < 1:
            raise ValueError(f"embed_dim must be >= 1, got {embed_dim}")
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.gate = nn.Parameter(torch.full((embed_dim,), float(gate_init)))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.proj(h) * self.gate


def make_conv_jepa_world_model(
    *,
    encoder: ConvEncoder,
    action_dim: int,
    embed_dim: int = 128,
    history_size: int = 2,
    head_mode: str = "direct",
    gate_init: float = 0.1,
    predictor_depth: int = 2,
    predictor_mlp_dim: int = 192,
    projector_hidden_dim: int = 256,
    use_projector: bool = False,
    dropout: float = 0.0,
) -> JEPAWorldModel:
    """Build an attention-free `ConvEncoder + MLPPredictor` `JEPAWorldModel` on upstream CleanJepa v0.3.1+."""
    if head_mode not in ("direct", "residual", "gated_residual"):
        raise ValueError(f"Unsupported head_mode={head_mode!r}")
    base_head_mode = "residual" if head_mode == "gated_residual" else head_mode
    wm = JEPAWorldModel(
        encoder=encoder,
        action_dim=action_dim,
        embed_dim=embed_dim,
        history_size=history_size,
        representation="cls",
        head_mode=base_head_mode,
        predictor_depth=predictor_depth,
        projector_hidden_dim=projector_hidden_dim,
        use_projector=use_projector,
        dropout=dropout,
    )
    wm.predictor = MLPPredictor(
        num_frames=history_size,
        embed_dim=embed_dim,
        depth=predictor_depth,
        mlp_dim=predictor_mlp_dim,
        dropout=dropout,
    )
    if head_mode == "gated_residual":
        wm.pred_head = GatedResidualHead(embed_dim, gate_init=gate_init)
    return wm


def multistep_rollout_loss(
    model: nn.Module,
    emb: torch.Tensor,
    actions: torch.Tensor,
    *,
    init_steps: int = 1,
    target_emb: torch.Tensor | None = None,
    stop_grad_target: bool = False,
    loss_type: str = "mse",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable `K`-step autoregressive latent rollout loss (`K = T - init_steps`)."""
    T = emb.size(1)
    if init_steps < 1 or init_steps >= T:
        raise ValueError(f"init_steps={init_steps} must lie in [1, T - 1] for T={T}")
    if actions.size(1) < T - 1:
        raise ValueError(f"Need at least {T - 1} actions for T={T}, got {actions.size(1)}")
    if loss_type not in ("mse", "smooth_l1"):
        raise ValueError(f"Unsupported loss_type={loss_type!r}")

    pred_full = autoregressive_rollout(model, emb[:, :init_steps], actions[:, : T - 1])
    pred = pred_full[:, init_steps:].float()
    tgt_src = emb if target_emb is None else target_emb
    tgt = tgt_src[:, init_steps:].float()
    if stop_grad_target:
        tgt = tgt.detach()

    sq_err = (pred - tgt).square()
    reduce_dims = (0,) + tuple(range(2, sq_err.ndim))
    per_step_mse = sq_err.mean(dim=reduce_dims).detach()
    loss = sq_err.mean() if loss_type == "mse" else F.smooth_l1_loss(pred, tgt)
    return loss, per_step_mse


@torch.no_grad()
def participation_ratio(emb: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Participation ratio `(sum mu_i)^2 / sum(mu_i^2)` of centered embeddings."""
    x = _flatten_samples(emb)
    x = x - x.mean(dim=0, keepdim=True)
    eigs = torch.linalg.svdvals(x).square()
    denom = eigs.square().sum()
    if denom <= eps:
        return torch.tensor(1.0, device=x.device, dtype=torch.float32)
    return eigs.sum().square() / denom


@torch.no_grad()
def trajectory_jaggedness(emb: torch.Tensor, window: int = 3, eps: float = 1e-12) -> torch.Tensor:
    """Ratio of raw mean step length to moving-average mean step length."""
    if window < 2:
        raise ValueError(f"window must be >= 2, got {window}")
    x = emb.detach().float()
    if x.ndim == 4:
        x = x.mean(dim=2)
    if x.ndim != 3 or x.size(1) <= window:
        raise ValueError(f"Expected (B, T > {window}, D) trajectory tensor, got {tuple(emb.shape)}")
    raw_step = (x[:, 1:] - x[:, :-1]).norm(p=2, dim=-1).mean()
    smooth = x.unfold(dimension=1, size=window, step=1).mean(dim=-1)
    smooth_step = (smooth[:, 1:] - smooth[:, :-1]).norm(p=2, dim=-1).mean()
    return raw_step / smooth_step.clamp_min(eps)


def _spearman_corr_1d(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-12) -> float:
    if a.numel() < 2:
        return 0.0

    def _ranks(v: torch.Tensor) -> torch.Tensor:
        order = torch.argsort(v)
        sorted_v = v[order]
        lo = torch.searchsorted(sorted_v, v, right=False).to(torch.float64)
        hi = torch.searchsorted(sorted_v, v, right=True).to(torch.float64) - 1.0
        return 0.5 * (lo + hi)

    ra = _ranks(a.to(torch.float64))
    rb = _ranks(b.to(torch.float64))
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    denom = (ra.norm() * rb.norm()).clamp_min(eps)
    return float((ra @ rb / denom).item())


@torch.no_grad()
def distance_rank_correlation(
    emb: torch.Tensor,
    states: torch.Tensor,
    *,
    near_quantile: float = 0.2,
    max_pairs: int = 8192,
    seed: int = 0,
) -> dict[str, float]:
    """Spearman correlation between pairwise latent L2 distances and true state L2 distances."""
    if not 0.0 < near_quantile <= 1.0:
        raise ValueError(f"near_quantile must lie in (0, 1], got {near_quantile}")
    z = _flatten_samples(emb).to(torch.float64)
    s = states.detach().to(torch.float64).reshape(z.size(0), -1)
    M = z.size(0)
    if M < 3:
        raise ValueError(f"Need at least 3 samples for pair rank correlation, got {M}")

    idx_i, idx_j = torch.triu_indices(M, M, offset=1)
    n_total = idx_i.numel()
    if max_pairs > 0 and n_total > max_pairs:
        gen = torch.Generator().manual_seed(seed)
        pick = torch.randperm(n_total, generator=gen)[:max_pairs]
        idx_i, idx_j = idx_i[pick], idx_j[pick]

    d_lat = (z[idx_i] - z[idx_j]).norm(p=2, dim=-1)
    d_true = (s[idx_i] - s[idx_j]).norm(p=2, dim=-1)
    rho_all = _spearman_corr_1d(d_lat, d_true)

    n_near = max(2, int(round(d_true.numel() * near_quantile)))
    near_idx = torch.topk(d_true, k=min(n_near, d_true.numel()), largest=False).indices
    rho_near = _spearman_corr_1d(d_lat[near_idx], d_true[near_idx])
    return {"rho_all": rho_all, "rho_near": rho_near}


def fit_ridge_probe(
    train_emb: torch.Tensor,
    train_targets: torch.Tensor,
    ridge: float = 1e-2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fit a standardized closed-form FP64 ridge probe `y_hat = ((z - mu) / std) @ W + b`."""
    if ridge <= 0:
        raise ValueError(f"ridge must be > 0, got {ridge}")
    x = train_emb.detach().to(torch.float64)
    y = train_targets.detach().to(torch.float64)
    if x.ndim != 2 or y.ndim != 2 or x.size(0) != y.size(0):
        raise ValueError(f"Expected aligned 2D (M, D) and (M, S), got {tuple(x.shape)} and {tuple(y.shape)}")

    x_mean = x.mean(dim=0, keepdim=True)
    x_std = x.std(dim=0, correction=0, keepdim=True).clamp_min(1e-8)
    xn = (x - x_mean) / x_std
    y_mean = y.mean(dim=0, keepdim=True)
    yc = y - y_mean

    D = xn.size(1)
    gram = (xn.T @ xn) / max(xn.size(0), 1) + ridge * torch.eye(D, dtype=torch.float64, device=xn.device)
    rhs = (xn.T @ yc) / max(xn.size(0), 1)
    weight = torch.linalg.solve(gram, rhs)
    bias = y_mean.squeeze(0)
    return weight, bias, x_mean, x_std


def _r2_per_dim(y_true: torch.Tensor, y_pred: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    yt = y_true.to(torch.float64)
    yp = y_pred.to(torch.float64)
    ss_res = (yt - yp).square().sum(dim=0)
    ss_tot = (yt - yt.mean(dim=0, keepdim=True)).square().sum(dim=0).clamp_min(eps)
    return (1.0 - ss_res / ss_tot).to(torch.float32)


@torch.no_grad()
def probed_rollout_r2(
    model: nn.Module,
    train_emb: torch.Tensor,
    train_states: torch.Tensor,
    test_pixels: torch.Tensor,
    test_actions: torch.Tensor,
    test_states: torch.Tensor,
    *,
    init_steps: int = 1,
    ridge: float = 1e-2,
) -> dict[str, torch.Tensor]:
    """Measure open-loop physical-state `R^2(k)` across `K = T - init_steps` rollout steps."""
    T = test_pixels.size(1)
    if init_steps < 1 or init_steps >= T:
        raise ValueError(f"init_steps={init_steps} must lie in [1, T - 1] for T={T}")

    z_tr = _flatten_samples(train_emb).cpu()
    y_tr = train_states.detach().cpu().reshape(z_tr.size(0), -1)
    weight, bias, x_mean, x_std = fit_ridge_probe(z_tr, y_tr, ridge=ridge)

    with eval_mode(model):
        gt_emb = model.encode_pixels(test_pixels)
        pred_emb = model.rollout(gt_emb[:, :init_steps], test_actions[:, : T - 1])

    if gt_emb.ndim == 4:
        gt_emb = gt_emb.mean(dim=2)
        pred_emb = pred_emb.mean(dim=2)

    gt_fut = gt_emb[:, init_steps:].detach().cpu().to(torch.float64)
    pr_fut = pred_emb[:, init_steps:].detach().cpu().to(torch.float64)
    y_fut = test_states[:, init_steps:].detach().cpu().to(torch.float64)

    def _decode(z: torch.Tensor) -> torch.Tensor:
        return ((z - x_mean) / x_std) @ weight + bias

    pr_y = _decode(pr_fut)
    gt_y = _decode(gt_fut)
    K = pr_fut.size(1)
    roll_per_dim = torch.stack([_r2_per_dim(y_fut[:, k], pr_y[:, k]) for k in range(K)], dim=0)
    enc_per_dim = torch.stack([_r2_per_dim(y_fut[:, k], gt_y[:, k]) for k in range(K)], dim=0)
    roll_per_step = roll_per_dim.mean(dim=-1)
    enc_per_step = enc_per_dim.mean(dim=-1)
    return {
        "rollout_r2_per_dim": roll_per_dim,
        "rollout_r2_per_step": roll_per_step,
        "encoder_r2_per_step": enc_per_step,
        "rollout_r2_mean": roll_per_step.mean(),
        "rollout_r2_final": roll_per_step[-1],
    }
