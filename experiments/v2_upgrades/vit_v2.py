"""Sculta-JEPA v2 Architecture: p=8 + 2D RoPE + RGBD + Dense Patch Predictor + Dense Cross-Attn Action Chunking.

Exact tensor-name & numerical parity with pure-Rust `forma-jepa-rt` (FP32, FP16, and NEON INT8).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DEPTH_MEAN = 0.5
DEPTH_STD = 0.5


def normalize_frames_u8(
    rgb_or_rgbd_bchw: torch.Tensor,
    in_chans: int = 3,
) -> torch.Tensor:
    """Normalize `(B, C, H, W)` float tensor in `[0, 1]` matching Rust `forma-jepa-rt`."""
    device = rgb_or_rgbd_bchw.device
    dtype = rgb_or_rgbd_bchw.dtype
    if in_chans == 3:
        mean = torch.tensor(IMAGENET_MEAN, device=device, dtype=dtype).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, device=device, dtype=dtype).view(1, 3, 1, 1)
    elif in_chans == 4:
        mean = torch.tensor((*IMAGENET_MEAN, DEPTH_MEAN), device=device, dtype=dtype).view(1, 4, 1, 1)
        std = torch.tensor((*IMAGENET_STD, DEPTH_STD), device=device, dtype=dtype).view(1, 4, 1, 1)
    else:
        raise ValueError(f"Unsupported in_chans={in_chans}")
    return (rgb_or_rgbd_bchw - mean) / std


def build_rope_2d_tables(
    grid_size: int,
    head_dim: int,
    theta: float = 10000.0,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build exact 2D RoPE `(cos, sin)` tables of shape `(grid_size*grid_size, head_dim//2)`.

    Matches Rust `Rope2dTable::new`:
    - First `head_dim//4` pairs rotate by row `py in 0..grid_size`
    - Second `head_dim//4` pairs rotate by col `px in 0..grid_size`
    """
    assert head_dim % 4 == 0, f"head_dim ({head_dim}) must be divisible by 4 for 2D RoPE"
    half = head_dim // 2
    quarter = head_dim // 4
    k = torch.arange(quarter, dtype=torch.float64)
    freqs = theta ** (-(2.0 * k) / float(half))  # (quarter,)
    ys = torch.arange(grid_size, dtype=torch.float64)
    xs = torch.arange(grid_size, dtype=torch.float64)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    ang_y = gy.reshape(-1, 1) * freqs.unsqueeze(0)  # (G*G, quarter)
    ang_x = gx.reshape(-1, 1) * freqs.unsqueeze(0)  # (G*G, quarter)
    ang = torch.cat([ang_y, ang_x], dim=-1)  # (G*G, half)
    cos = torch.cos(ang).to(dtype=torch.float32, device=device)
    sin = torch.sin(ang).to(dtype=torch.float32, device=device)
    return cos, sin


def apply_rope_2d_patches(
    qk: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    n_prefix: int = 1,
) -> torch.Tensor:
    """Apply 2D RoPE to `(B, H, seq, head_dim)` skipping `0..n_prefix` prefix tokens."""
    if n_prefix > 0:
        prefix = qk[:, :, :n_prefix, :]
        patches = qk[:, :, n_prefix:, :]
    else:
        prefix = None
        patches = qk
    # Pairwise (2k, 2k+1) matching Rust `apply_rope_2d_qkv`
    x0 = patches[..., 0::2]
    x1 = patches[..., 1::2]
    c = cos.to(dtype=patches.dtype).unsqueeze(0).unsqueeze(0)  # (1, 1, P, Dh/2)
    s = sin.to(dtype=patches.dtype).unsqueeze(0).unsqueeze(0)
    y0 = x0 * c - x1 * s
    y1 = x0 * s + x1 * c
    rot = torch.stack([y0, y1], dim=-1).flatten(-2)
    if prefix is not None:
        return torch.cat([prefix, rot], dim=2)
    return rot


class TransformerBlockV2(nn.Module):
    """Pre-LN Transformer block with optional 2D RoPE matching `forma-jepa-rt` tensor layout."""

    def __init__(self, embed_dim: int, num_heads: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        mlp_hidden = int(round(embed_dim * mlp_ratio))

        self.norm1 = nn.LayerNorm(embed_dim, eps=1e-5)
        self.qkv = nn.Linear(embed_dim, 3 * embed_dim)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim, eps=1e-5)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_hidden),
            nn.GELU(approximate="none"),
            nn.Identity(),  # keeps mlp.3 naming identical to forma-jepa-rt!
            nn.Linear(mlp_hidden, embed_dim),
        )

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor | None = None,
        rope_sin: torch.Tensor | None = None,
        n_prefix: int = 1,
    ) -> torch.Tensor:
        B, N, D = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        if rope_cos is not None and rope_sin is not None:
            q = apply_rope_2d_patches(q, rope_cos, rope_sin, n_prefix=n_prefix)
            k = apply_rope_2d_patches(k, rope_cos, rope_sin, n_prefix=n_prefix)
        attn = F.scaled_dot_product_attention(q, k, v)
        attn = attn.transpose(1, 2).reshape(B, N, D)
        x = x + self.proj(attn)
        x = x + self.mlp(self.norm2(x))
        return x


@dataclass
class ViTV2Config:
    img_size: int = 128
    patch_size: int = 8
    in_chans: int = 3
    embed_dim: int = 192
    depth: int = 8
    num_heads: int = 3
    mlp_ratio: float = 4.0
    use_cls_token: bool = True
    use_rope_2d: bool = True
    rope_theta: float = 10000.0
    use_abs_pos_embed: bool = False


class ViTEncoderV2(nn.Module):
    """Compact ViT-Tiny v2 encoder: p=8 fine spatial grid + 2D RoPE + RGB/RGBD stem."""

    def __init__(self, cfg: ViTV2Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.grid_size = cfg.img_size // cfg.patch_size
        self.num_patches = self.grid_size * self.grid_size
        self.n_prefix = 1 if cfg.use_cls_token else 0
        self.seq_len = self.n_prefix + self.num_patches

        self.patch_embed = nn.Conv2d(
            cfg.in_chans,
            cfg.embed_dim,
            kernel_size=cfg.patch_size,
            stride=cfg.patch_size,
        )
        self.cls_token = (
            nn.Parameter(torch.zeros(1, 1, cfg.embed_dim)) if cfg.use_cls_token else None
        )
        self.pos_embed = (
            nn.Parameter(torch.zeros(1, self.seq_len, cfg.embed_dim))
            if cfg.use_abs_pos_embed or not cfg.use_rope_2d
            else None
        )
        self.blocks = nn.ModuleList(
            [TransformerBlockV2(cfg.embed_dim, cfg.num_heads, cfg.mlp_ratio) for _ in range(cfg.depth)]
        )
        self.norm = nn.LayerNorm(cfg.embed_dim, eps=1e-5)

        if cfg.use_rope_2d:
            cos, sin = build_rope_2d_tables(
                self.grid_size, cfg.embed_dim // cfg.num_heads, cfg.rope_theta
            )
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)
        else:
            self.rope_cos = None
            self.rope_sin = None

        self._init_weights()

    def _init_weights(self) -> None:
        if self.cls_token is not None:
            nn.init.trunc_normal_(self.cls_token, std=0.02)
        if self.pos_embed is not None:
            nn.init.trunc_normal_(self.pos_embed, std=0.02)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv2d)):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward_tokens(self, x_norm_bchw: torch.Tensor) -> torch.Tensor:
        """Return all `(B, seq_len, D)` normalized output tokens."""
        B = x_norm_bchw.shape[0]
        p = self.patch_embed(x_norm_bchw).flatten(2).transpose(1, 2)  # (B, P, D)
        if self.cls_token is not None:
            cls = self.cls_token.expand(B, -1, -1)
            x = torch.cat([cls, p], dim=1)
        else:
            x = p
        if self.pos_embed is not None:
            x = x + self.pos_embed
        for blk in self.blocks:
            x = blk(x, self.rope_cos, self.rope_sin, n_prefix=self.n_prefix)
        return self.norm(x)

    def forward(self, x_norm_bchw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(cls_token (B, D), patch_tokens (B, P, D))`."""
        tok = self.forward_tokens(x_norm_bchw)
        if self.n_prefix == 1:
            return tok[:, 0], tok[:, 1:]
        return tok.mean(dim=1), tok


class PatchActionPredictorV2(nn.Module):
    """Dense spatial patch-level action-conditioned predictor `f(Z_tokens_t, a_t) -> Z_tokens_{t+1}`.

    Uses FiLM action modulation + 2-layer 2D-RoPE Transformer so EVERY 8x8 patch predicts its
    post-action latent state (e.g., key rib moving across wrist patches!).
    """

    def __init__(
        self,
        embed_dim: int,
        action_dim: int,
        grid_size: int,
        num_heads: int = 3,
        depth: int = 2,
        rope_theta: float = 10000.0,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.act_embed = nn.Sequential(
            nn.Linear(action_dim, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, 2 * embed_dim),
        )
        self.blocks = nn.ModuleList(
            [TransformerBlockV2(embed_dim, num_heads, mlp_ratio=2.0) for _ in range(depth)]
        )
        self.out_norm = nn.LayerNorm(embed_dim, eps=1e-5)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        cos, sin = build_rope_2d_tables(grid_size, embed_dim // num_heads, rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, z_tokens: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Predict next-step tokens `(B, seq_len, D)` with residual delta."""
        gamma_beta = self.act_embed(action).unsqueeze(1)  # (B, 1, 2*D)
        gamma, beta = gamma_beta.chunk(2, dim=-1)
        h = z_tokens * (1.0 + 0.25 * torch.tanh(gamma)) + beta
        for blk in self.blocks:
            h = blk(h, self.rope_cos, self.rope_sin, n_prefix=1)
        return z_tokens + self.out_proj(self.out_norm(h))


class SIGRegLoss(nn.Module):
    """LeJEPA / CleanJepa isotropic Gaussian Epps-Pulley SIGReg regularizer."""

    def __init__(self, num_proj: int = 512, num_knots: int = 17, t_max: float = 3.0) -> None:
        super().__init__()
        self.num_proj = num_proj
        t = torch.linspace(0.0, t_max, num_knots)
        self.register_buffer("t", t)
        self.register_buffer("phi", torch.exp(-0.5 * t * t))
        w = torch.ones_like(t)
        w[0] = 0.5
        w[-1] = 0.5
        self.register_buffer("w", w * (t_max / (num_knots - 1)))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # z: (N, D)
        z = z.float()
        N, D = z.shape
        dirs = torch.randn(D, self.num_proj, device=z.device, dtype=torch.float32)
        dirs = F.normalize(dirs, dim=0)
        proj = z @ dirs  # (N, M)
        # Characteristic function E[exp(i t u)]
        ang = proj.unsqueeze(-1) * self.t.view(1, 1, -1)  # (N, M, K)
        re = torch.cos(ang).mean(dim=0)  # (M, K)
        im = torch.sin(ang).mean(dim=0)  # (M, K)
        diff2 = (re - self.phi.unsqueeze(0)).pow(2) + im.pow(2)
        err = (diff2 * (self.phi * self.w).unsqueeze(0)).sum(dim=-1)
        return err.mean() * float(N)


class ActionEncoderV2(nn.Module):
    """2-layer action encoder matching `forma-jepa-rt` `action_encoder.net.{0,2}` tensor layout."""

    def __init__(self, action_dim: int, embed_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(action_dim, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, act_norm: torch.Tensor) -> torch.Tensor:
        return self.net(act_norm)


class DenseCrossAttnIntact(nn.Module):
    """INTACT-v2: Dense Global+Wrist Spatial Cross-Attention + Action Chunking (`K=4`) + Optional 6D Contact Sensor.

    Exact tensor names & math parity with Rust `DenseCrossAttnHead` in `forma-jepa-rt/src/intact.rs`!
    """

    def __init__(
        self,
        vit_dim: int = 192,
        cross_dim: int = 192,
        num_queries: int = 4,
        cross_heads: int = 4,
        head_hidden: int = 384,
        action_dim: int = 6,
        action_emb_dim: int = 64,
        chunk_steps: int = 4,
        contact_dim: int = 0,
    ) -> None:
        super().__init__()
        assert cross_dim % cross_heads == 0
        self.vit_dim = vit_dim
        self.cross_dim = cross_dim
        self.num_queries = num_queries
        self.cross_heads = cross_heads
        self.head_dim = cross_dim // cross_heads
        self.head_hidden = head_hidden
        self.action_dim = action_dim
        self.action_emb_dim = action_emb_dim
        self.chunk_steps = chunk_steps
        self.contact_dim = contact_dim

        self.action_encoder = ActionEncoderV2(action_dim, action_emb_dim)
        self.kv_proj = nn.Linear(2 * vit_dim, cross_dim)
        self.view_embed = nn.Parameter(torch.zeros(2, cross_dim))
        self.query_tokens = nn.Parameter(torch.randn(num_queries, cross_dim) * 0.02)
        ctx_in = 4 * vit_dim + action_emb_dim + contact_dim
        self.ctx_proj = nn.Linear(ctx_in, cross_dim)

        self.q_norm = nn.LayerNorm(cross_dim, eps=1e-5)
        self.kv_norm = nn.LayerNorm(cross_dim, eps=1e-5)
        self.q_proj = nn.Linear(cross_dim, cross_dim)
        self.k_proj = nn.Linear(cross_dim, cross_dim)
        self.v_proj = nn.Linear(cross_dim, cross_dim)
        self.out_proj = nn.Linear(cross_dim, cross_dim)

        self.ffn_norm = nn.LayerNorm(cross_dim, eps=1e-5)
        self.ffn_0 = nn.Linear(cross_dim, 2 * cross_dim)
        self.ffn_2 = nn.Linear(2 * cross_dim, cross_dim)

        flat_q = num_queries * cross_dim
        self.head_norm = nn.LayerNorm(flat_q, eps=1e-5)
        self.head_0 = nn.Linear(flat_q, head_hidden)
        self.head_2 = nn.Linear(head_hidden, chunk_steps * action_dim)

    def forward(
        self,
        obs_g_tokens: torch.Tensor,
        obs_w_tokens: torch.Tensor,
        goal_g_tokens: torch.Tensor,
        goal_w_tokens: torch.Tensor,
        prev_act_norm: torch.Tensor,
        contact_sensor: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return predicted normalized action chunk of shape `(B, chunk_steps, action_dim)`."""
        B = obs_g_tokens.shape[0]
        # Patches skip CLS at index 0
        og_p, ow_p = obs_g_tokens[:, 1:], obs_w_tokens[:, 1:]
        gg_p, gw_p = goal_g_tokens[:, 1:], goal_w_tokens[:, 1:]

        kv_g = self.kv_proj(torch.cat([og_p, gg_p - og_p], dim=-1)) + self.view_embed[0]
        kv_w = self.kv_proj(torch.cat([ow_p, gw_p - ow_p], dim=-1)) + self.view_embed[1]
        kv = torch.cat([kv_g, kv_w], dim=1)  # (B, 2*P, Dc)

        prev_emb = self.action_encoder(prev_act_norm)
        ctx_parts = [
            obs_g_tokens[:, 0],
            obs_w_tokens[:, 0],
            goal_g_tokens[:, 0] - obs_g_tokens[:, 0],
            goal_w_tokens[:, 0] - obs_w_tokens[:, 0],
            prev_emb,
        ]
        if self.contact_dim > 0:
            if contact_sensor is None:
                contact_sensor = torch.zeros(B, self.contact_dim, device=obs_g_tokens.device, dtype=obs_g_tokens.dtype)
            ctx_parts.append(contact_sensor)
        ctx_emb = self.ctx_proj(torch.cat(ctx_parts, dim=-1))  # (B, Dc)
        q_state = self.query_tokens.unsqueeze(0).expand(B, -1, -1) + ctx_emb.unsqueeze(1)

        # Cross-attention
        qn = self.q_norm(q_state)
        kvn = self.kv_norm(kv)
        Q = self.q_proj(qn).reshape(B, self.num_queries, self.cross_heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(kvn).reshape(B, kv.shape[1], self.cross_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(kvn).reshape(B, kv.shape[1], self.cross_heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(Q, K, V)
        attn = attn.transpose(1, 2).reshape(B, self.num_queries, self.cross_dim)
        q_state = q_state + self.out_proj(attn)

        # Query FFN
        ffn = self.ffn_2(F.gelu(self.ffn_0(self.ffn_norm(q_state)), approximate="none"))
        q_state = q_state + ffn

        # Action Chunk Head
        flat = self.head_norm(q_state.reshape(B, -1))
        h = F.silu(self.head_0(flat))
        chunk = self.head_2(h).reshape(B, self.chunk_steps, self.action_dim)
        return chunk


def export_v2_bundle(
    out_dir: Path,
    model_name: str,
    encoder: ViTEncoderV2,
    actor: DenseCrossAttnIntact | None,
    act_mean: list[float] | None = None,
    act_std: list[float] | None = None,
    num_views: int = 2,
    reference_pairs: list[dict[str, Any]] | None = None,
    reference_frames_u8: bytes | None = None,
) -> dict[str, Any]:
    """Export `ViTEncoderV2` (+ optional `DenseCrossAttnIntact`) to `forma-jepa-rt` safetensors format."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = encoder.cfg

    # 1. Encoder config.json
    enc_cfg = {
        "model_name": model_name,
        "format": "sculta.jepa/v2",
        "img_size": cfg.img_size,
        "patch_size": cfg.patch_size,
        "in_chans": cfg.in_chans,
        "embed_dim": cfg.embed_dim,
        "depth": cfg.depth,
        "num_heads": cfg.num_heads,
        "mlp_ratio": cfg.mlp_ratio,
        "use_cls_token": cfg.use_cls_token,
        "use_rope_2d": cfg.use_rope_2d,
        "rope_theta": cfg.rope_theta,
        "num_views": num_views,
        "layernorm_eps": 1e-5,
        "imagenet_mean": list(IMAGENET_MEAN),
        "imagenet_std": list(IMAGENET_STD),
        "depth_mean": DEPTH_MEAN,
        "depth_std": DEPTH_STD,
    }
    (out_dir / "config.json").write_text(json.dumps(enc_cfg, indent=2) + "\n")

    # 2. Encoder model.safetensors (prefix with `encoder.` matching forma-jepa-rt)
    enc_sd = {f"encoder.{k}": v.detach().cpu().float().contiguous() for k, v in encoder.state_dict().items()}
    save_file(enc_sd, str(out_dir / "model.safetensors"))

    # 3. Optional DenseCrossAttnIntact actor
    if actor is not None:
        assert act_mean is not None and act_std is not None
        actor_cfg = {
            "embed_dim": actor.vit_dim,
            "num_views": num_views,
            "feature_mode": "dense_cross_attn",
            "use_projector": False,
            "action_emb_dim": actor.action_emb_dim,
            "action_dim": actor.action_dim,
            "contact_dim": actor.contact_dim,
            "chunk_steps": actor.chunk_steps,
            "num_queries": actor.num_queries,
            "cross_dim": actor.cross_dim,
            "cross_heads": actor.cross_heads,
            "head_hidden": actor.head_hidden,
            "act_mean": [float(v) for v in act_mean],
            "act_std": [float(v) for v in act_std],
            "action_clip": [-1.0, 1.0],
            "action_encoder_act": "silu",
            "layers": [],
        }
        (out_dir / "intact_config.json").write_text(json.dumps(actor_cfg, indent=2) + "\n")
        act_sd = {k: v.detach().cpu().float().contiguous() for k, v in actor.state_dict().items()}
        save_file(act_sd, str(out_dir / "intact_actor.safetensors"))

    # 4. Optional reference_6dof.{json,bin}
    if reference_pairs is not None and reference_frames_u8 is not None:
        ref_obj = {
            "model_name": model_name,
            "img_size": cfg.img_size,
            "num_pairs": len(reference_pairs),
            "samples": reference_pairs,
        }
        (out_dir / "reference_6dof.json").write_text(json.dumps(ref_obj, indent=2) + "\n")
        (out_dir / "reference_6dof.bin").write_bytes(reference_frames_u8)

    return enc_cfg


if __name__ == "__main__":
    # Built-in self-test: export a tiny random p=8 + 2D RoPE + RGBD + DenseCrossAttn + Contact bundle
    import subprocess
    import tempfile

    torch.manual_seed(0)
    cfg = ViTV2Config(img_size=128, patch_size=8, in_chans=4, embed_dim=192, depth=4, num_heads=3, use_rope_2d=True)
    enc = ViTEncoderV2(cfg).eval()
    actor = DenseCrossAttnIntact(vit_dim=192, cross_dim=192, num_queries=4, cross_heads=4, head_hidden=256, chunk_steps=4, contact_dim=6).eval()
    act_mean = [0.0] * 6
    act_std = [0.5] * 6

    rng = np.random.default_rng(123)
    raw_frames = bytearray()
    samples = []
    with torch.no_grad():
        for i in range(2):
            og = rng.integers(0, 256, size=(128, 128, 4), dtype=np.uint8)
            ow = rng.integers(0, 256, size=(128, 128, 4), dtype=np.uint8)
            gg = rng.integers(0, 256, size=(128, 128, 4), dtype=np.uint8)
            gw = rng.integers(0, 256, size=(128, 128, 4), dtype=np.uint8)
            for arr in (og, ow, gg, gw):
                raw_frames.extend(arr.tobytes())

            def _to_t(a: np.ndarray) -> torch.Tensor:
                t = torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
                return normalize_frames_u8(t, in_chans=4)

            og_tok = enc.forward_tokens(_to_t(og))
            ow_tok = enc.forward_tokens(_to_t(ow))
            gg_tok = enc.forward_tokens(_to_t(gg))
            gw_tok = enc.forward_tokens(_to_t(gw))
            prev_raw = rng.uniform(-0.8, 0.8, size=(6,)).astype(np.float32)
            prev_norm = torch.from_numpy((prev_raw - np.array(act_mean, dtype=np.float32)) / np.array(act_std, dtype=np.float32)).unsqueeze(0)
            cs = rng.uniform(-1.0, 1.0, size=(6,)).astype(np.float32)
            chunk_norm = actor(og_tok, ow_tok, gg_tok, gw_tok, prev_norm, torch.from_numpy(cs).unsqueeze(0))
            am = chunk_norm[0, 0].numpy()
            ar = np.clip(am * np.array(act_std, dtype=np.float32) + np.array(act_mean, dtype=np.float32), -1.0, 1.0)
            cls_o = torch.cat([og_tok[0, 0], ow_tok[0, 0]], dim=0).numpy()
            cls_g = torch.cat([gg_tok[0, 0], gw_tok[0, 0]], dim=0).numpy()
            samples.append({
                "id": f"selftest_{i}",
                "domain_rand": "clean",
                "prev_action_raw": prev_raw.tolist(),
                "contact_sensor": cs.tolist(),
                "cls_obs": cls_o.tolist(),
                "cls_goal": cls_g.tolist(),
                "action_mean_norm": am.tolist(),
                "action_raw": ar.tolist(),
            })

    with tempfile.TemporaryDirectory(prefix="vit_v2_parity_") as td:
        td_p = Path(td)
        export_v2_bundle(td_p, "vit_v2_selftest", enc, actor, act_mean, act_std, 2, samples, bytes(raw_frames))
        rt_bin = Path(__file__).resolve().parents[1] / "move3_rust_safetensors" / "forma-jepa-rt" / "target" / "release" / "forma-jepa-rt"
        if rt_bin.exists():
            res = subprocess.run([str(rt_bin), "verify-6d", "--model", str(td_p)], capture_output=True, text=True, check=True)
            print(res.stdout)
        else:
            print(f"Exported to {td_p} (rt_bin not found at {rt_bin})")
