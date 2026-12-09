//! Pure-Rust CleanJepa `ViTEncoder` + standardized linear DFM probe runtime.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use rayon::prelude::*;
use safetensors::{Dtype, SafeTensors};
use serde::Deserialize;

use crate::error::{RtError, RtResult};
use crate::ops::{
    add_bias_rows, apply_rope_2d_qkv, extract_normalized_patches, extract_normalized_patches_rgbd,
    gelu_inplace, gemm_nn_strided, gemm_nt_strided, gemm_nt_weight, layer_norm,
    softmax_rows_inplace, Rope2dTable, WeightMatrix,
};

/// Raw JSON schema written by CleanJepa `v0.3.1` (`export_world_model_safetensors`) plus
/// flat architecture fields.
#[derive(Debug, Deserialize)]
struct RawConfig {
    #[serde(default)]
    model_name: Option<String>,
    #[serde(default)]
    format: Option<String>,
    #[serde(default)]
    img_size: Option<usize>,
    #[serde(default)]
    patch_size: Option<usize>,
    #[serde(default)]
    in_chans: Option<usize>,
    #[serde(default)]
    embed_dim: Option<usize>,
    #[serde(default)]
    depth: Option<usize>,
    #[serde(default)]
    num_heads: Option<usize>,
    #[serde(default)]
    mlp_ratio: Option<f32>,
    #[serde(default)]
    use_cls_token: Option<bool>,
    #[serde(default)]
    num_views: Option<usize>,
    #[serde(default)]
    layernorm_eps: Option<f32>,
    #[serde(default)]
    imagenet_mean: Option<[f32; 3]>,
    #[serde(default)]
    imagenet_std: Option<[f32; 3]>,
    #[serde(default)]
    depth_mean: Option<f32>,
    #[serde(default)]
    depth_std: Option<f32>,
    #[serde(default)]
    use_rope_2d: Option<bool>,
    #[serde(default)]
    rope_theta: Option<f32>,
    #[serde(default)]
    args: Option<RawArgs>,
}

#[derive(Debug, Deserialize)]
struct RawArgs {
    #[serde(default)]
    img_size: Option<usize>,
    #[serde(default)]
    patch_size: Option<usize>,
    #[serde(default)]
    embed_dim: Option<usize>,
    #[serde(default)]
    enc_depth: Option<usize>,
    #[serde(default)]
    enc_heads: Option<usize>,
    #[serde(default)]
    mlp_ratio: Option<f32>,
}

/// Validated ViT architecture configuration resolved from `config.json`.
#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub model_name: String,
    pub format: String,
    pub img_size: usize,
    pub patch_size: usize,
    pub in_chans: usize,
    pub embed_dim: usize,
    pub depth: usize,
    pub num_heads: usize,
    pub mlp_hidden: usize,
    pub use_cls_token: bool,
    pub num_views: usize,
    pub layernorm_eps: f32,
    pub imagenet_mean: [f32; 3],
    pub imagenet_std: [f32; 3],
    pub depth_mean: f32,
    pub depth_std: f32,
    pub use_rope_2d: bool,
    pub rope_theta: f32,
}

impl ModelConfig {
    /// Load and validate `config.json` from an exported CleanJepa bundle directory.
    pub fn load(path: &Path) -> RtResult<Self> {
        let text = fs::read_to_string(path)?;
        let raw: RawConfig = serde_json::from_str(&text)?;
        let args = raw.args.as_ref();

        let img_size = raw
            .img_size
            .or_else(|| args.and_then(|a| a.img_size))
            .ok_or_else(|| RtError::invalid("config.json missing img_size"))?;
        let patch_size = raw
            .patch_size
            .or_else(|| args.and_then(|a| a.patch_size))
            .ok_or_else(|| RtError::invalid("config.json missing patch_size"))?;
        let embed_dim = raw
            .embed_dim
            .or_else(|| args.and_then(|a| a.embed_dim))
            .ok_or_else(|| RtError::invalid("config.json missing embed_dim"))?;
        let depth = raw
            .depth
            .or_else(|| args.and_then(|a| a.enc_depth))
            .ok_or_else(|| RtError::invalid("config.json missing depth / enc_depth"))?;
        let num_heads = raw
            .num_heads
            .or_else(|| args.and_then(|a| a.enc_heads))
            .ok_or_else(|| RtError::invalid("config.json missing num_heads / enc_heads"))?;
        let mlp_ratio = raw
            .mlp_ratio
            .or_else(|| args.and_then(|a| a.mlp_ratio))
            .unwrap_or(4.0);
        let in_chans = raw.in_chans.unwrap_or(3);
        let use_cls_token = raw.use_cls_token.unwrap_or(true);
        let num_views = raw.num_views.unwrap_or(1);
        let layernorm_eps = raw.layernorm_eps.unwrap_or(1e-5);
        let imagenet_mean = raw.imagenet_mean.unwrap_or([0.485, 0.456, 0.406]);
        let imagenet_std = raw.imagenet_std.unwrap_or([0.229, 0.224, 0.225]);
        let depth_mean = raw.depth_mean.unwrap_or(0.5);
        let depth_std = raw.depth_std.unwrap_or(0.5);
        let use_rope_2d = raw.use_rope_2d.unwrap_or(false);
        let rope_theta = raw.rope_theta.unwrap_or(10_000.0);

        if in_chans != 3 && in_chans != 4 {
            return Err(RtError::invalid(format!(
                "unsupported in_chans={in_chans}; expected 3 (RGB) or 4 (RGBD)"
            )));
        }
        if img_size == 0 || patch_size == 0 || img_size % patch_size != 0 {
            return Err(RtError::invalid(format!(
                "img_size ({img_size}) must be divisible by patch_size ({patch_size})"
            )));
        }
        if embed_dim == 0 || num_heads == 0 || embed_dim % num_heads != 0 {
            return Err(RtError::invalid(format!(
                "embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})"
            )));
        }
        if use_rope_2d && !(embed_dim / num_heads).is_multiple_of(4) {
            return Err(RtError::invalid(format!(
                "use_rope_2d requires head_dim ({}) divisible by 4",
                embed_dim / num_heads
            )));
        }

        let mlp_hidden = ((embed_dim as f32) * mlp_ratio).round() as usize;
        Ok(Self {
            model_name: raw.model_name.unwrap_or_else(|| "cleanjepa_vit".to_owned()),
            format: raw.format.unwrap_or_else(|| "cleanjepa.wm/v1".to_owned()),
            img_size,
            patch_size,
            in_chans,
            embed_dim,
            depth,
            num_heads,
            mlp_hidden,
            use_cls_token,
            num_views,
            layernorm_eps,
            imagenet_mean,
            imagenet_std,
            depth_mean,
            depth_std,
            use_rope_2d,
            rope_theta,
        })
    }

    #[must_use]
    pub fn grid_size(&self) -> usize {
        self.img_size / self.patch_size
    }

    #[must_use]
    pub fn num_patches(&self) -> usize {
        let g = self.grid_size();
        g * g
    }

    #[must_use]
    pub fn num_prefix(&self) -> usize {
        usize::from(self.use_cls_token)
    }

    #[must_use]
    pub fn seq_len(&self) -> usize {
        self.num_prefix() + self.num_patches()
    }

    #[must_use]
    pub fn frame_bytes(&self) -> usize {
        self.img_size * self.img_size * self.in_chans
    }
}

#[derive(Debug)]
struct LayerNormWeights {
    weight: Box<[f32]>,
    bias: Box<[f32]>,
}

#[derive(Debug)]
struct TransformerBlockWeights {
    norm1: LayerNormWeights,
    qkv_weight: WeightMatrix,  // (3 * D, D)
    qkv_bias: Box<[f32]>,      // (3 * D,)
    proj_weight: WeightMatrix, // (D, D)
    proj_bias: Box<[f32]>,     // (D,)
    norm2: LayerNormWeights,
    mlp0_weight: WeightMatrix, // (H, D)
    mlp0_bias: Box<[f32]>,     // (H,)
    mlp3_weight: WeightMatrix, // (D, H)
    mlp3_bias: Box<[f32]>,     // (D,)
}

/// Metadata for standardized linear DFM probes stored in `probes_meta.json`.
#[derive(Debug, Clone, Deserialize)]
pub struct ProbesMeta {
    pub feature_dim: usize,
    pub num_views: usize,
    pub logit_clip: [f32; 2],
    pub pass_threshold: f32,
    pub primary_check: String,
    pub checks: Vec<String>,
}

/// Loaded standardized L2 linear probe bank (`mu, sd, weight, bias`).
#[derive(Debug)]
pub struct LinearProbeBank {
    pub meta: ProbesMeta,
    mu: Box<[f32]>,     // (F,)
    sd: Box<[f32]>,     // (F,)
    weight: Box<[f32]>, // (C, F)
    bias: Box<[f32]>,   // (C,)
}

/// Multi-view pooled output for a single part/frame sample.
#[derive(Debug, Clone)]
pub struct SampleEmbedding {
    pub cls_per_view: Vec<Vec<f32>>,
    pub pooled_pmm: Vec<f32>,
}

/// Predicted probabilities for all 6 DFM checks plus PASS/FAIL verdict.
#[derive(Debug, Clone)]
pub struct DfmPrediction {
    pub probs: BTreeMap<String, f32>,
    pub verdict: &'static str,
}

/// Complete pure-Rust CleanJepa ViT encoder + optional DFM probe runtime.
#[derive(Debug)]
pub struct FormaJepaModel {
    pub config: ModelConfig,
    patch_weight: WeightMatrix, // (D, C * P * P)
    patch_bias: Box<[f32]>,     // (D,)
    cls_token: Option<Box<[f32]>>,
    pos_embed: Option<Box<[f32]>>, // (seq_len, D)
    rope_2d: Option<Rope2dTable>,
    blocks: Vec<TransformerBlockWeights>,
    norm: LayerNormWeights,
    pub probes: Option<LinearProbeBank>,
    pub model_file_bytes: u64,
    pub probes_file_bytes: u64,
    pub encoder_param_count: usize,
    pub is_int8_quantized: bool,
}

/// Read a 2D/4D linear weight matrix as `WeightMatrix::F32` (from F32/F16) or `WeightMatrix::I8`
/// (from I8 + sibling `{name}.scale` F32 vector of length `expected_shape[0]`).
pub(crate) fn read_weight_matrix(
    st: &SafeTensors<'_>,
    name: &str,
    expected_shape: &[usize],
) -> RtResult<WeightMatrix> {
    let view = st
        .tensor(name)
        .map_err(|e| RtError::invalid(format!("missing tensor '{name}': {e}")))?;
    if view.shape() != expected_shape {
        return Err(RtError::invalid(format!(
            "tensor '{name}' shape mismatch: got {:?}, expected {:?}",
            view.shape(),
            expected_shape
        )));
    }
    if view.dtype() == Dtype::I8 {
        let out_rows = expected_shape[0];
        let scale_name = format!("{name}.scale");
        let scales = read_f32_tensor(st, &scale_name, &[out_rows])?;
        let data: Vec<i8> = view.data().iter().map(|&b| b as i8).collect();
        return Ok(WeightMatrix::I8 {
            data: data.into_boxed_slice(),
            scales,
        });
    }
    Ok(WeightMatrix::F32(read_f32_tensor(
        st,
        name,
        expected_shape,
    )?))
}

pub(crate) fn read_f32_tensor(
    st: &SafeTensors<'_>,
    name: &str,
    expected_shape: &[usize],
) -> RtResult<Box<[f32]>> {
    let view = st
        .tensor(name)
        .map_err(|e| RtError::invalid(format!("missing tensor '{name}': {e}")))?;
    if view.shape() != expected_shape {
        return Err(RtError::invalid(format!(
            "tensor '{name}' shape mismatch: got {:?}, expected {:?}",
            view.shape(),
            expected_shape
        )));
    }
    let raw = view.data();
    match view.dtype() {
        Dtype::F32 => {
            if raw.len() % 4 != 0 {
                return Err(RtError::invalid(format!(
                    "tensor '{name}' byte len {} not divisible by 4",
                    raw.len()
                )));
            }
            let mut out = Vec::with_capacity(raw.len() / 4);
            for chunk in raw.as_chunks::<4>().0 {
                out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            Ok(out.into_boxed_slice())
        }
        Dtype::F16 => {
            if raw.len() % 2 != 0 {
                return Err(RtError::invalid(format!(
                    "tensor '{name}' byte len {} not divisible by 2",
                    raw.len()
                )));
            }
            let mut out = Vec::with_capacity(raw.len() / 2);
            for chunk in raw.as_chunks::<2>().0 {
                let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                out.push(f16_to_f32(bits));
            }
            Ok(out.into_boxed_slice())
        }
        other => Err(RtError::invalid(format!(
            "tensor '{name}' has unsupported dtype {other:?} (expected F32 or F16)"
        ))),
    }
}

/// IEEE 754 binary16 -> binary32 conversion with zero external dependencies.
#[inline]
fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1) << 31;
    let exp = u32::from((bits >> 10) & 0x1f);
    let mant = u32::from(bits & 0x03ff);
    let f_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut e = 127_u32 - 14;
            let mut m = mant;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | (0xff << 23) | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(f_bits)
}

impl FormaJepaModel {
    /// Load a CleanJepa `v0.3.1` exported bundle directory (`config.json`, `model.safetensors`,
    /// and optional `probes.safetensors` + `probes_meta.json`).
    pub fn load_dir(dir: &Path) -> RtResult<Self> {
        let config = ModelConfig::load(&dir.join("config.json"))?;
        let model_path = dir.join("model.safetensors");
        let model_bytes = fs::read(&model_path)?;
        let model_file_bytes = model_bytes.len() as u64;
        let st = SafeTensors::deserialize(&model_bytes)?;

        let d = config.embed_dim;
        let h = config.mlp_hidden;
        let p = config.patch_size;
        let c = config.in_chans;
        let seq = config.seq_len();

        let patch_weight = read_weight_matrix(&st, "encoder.patch_embed.weight", &[d, c, p, p])?;
        let patch_bias = read_f32_tensor(&st, "encoder.patch_embed.bias", &[d])?;
        let cls_token = if config.use_cls_token {
            Some(read_f32_tensor(&st, "encoder.cls_token", &[1, 1, d])?)
        } else {
            None
        };
        let pos_embed = if st.tensor("encoder.pos_embed").is_ok() {
            Some(read_f32_tensor(&st, "encoder.pos_embed", &[1, seq, d])?)
        } else if config.use_rope_2d {
            None
        } else {
            return Err(RtError::invalid(
                "missing encoder.pos_embed (required when use_rope_2d=false)",
            ));
        };
        let rope_2d = if config.use_rope_2d {
            Some(Rope2dTable::new(
                config.grid_size(),
                d / config.num_heads,
                config.rope_theta,
            ))
        } else {
            None
        };

        let mut is_int8_quantized = patch_weight.is_quantized();
        let mut encoder_param_count = patch_weight.len()
            + patch_bias.len()
            + pos_embed.as_ref().map_or(0, |pe| pe.len())
            + cls_token.as_ref().map_or(0, |ct| ct.len());

        let mut blocks = Vec::with_capacity(config.depth);
        for i in 0..config.depth {
            let pfx = format!("encoder.blocks.{i}");
            let norm1 = LayerNormWeights {
                weight: read_f32_tensor(&st, &format!("{pfx}.norm1.weight"), &[d])?,
                bias: read_f32_tensor(&st, &format!("{pfx}.norm1.bias"), &[d])?,
            };
            let qkv_weight = read_weight_matrix(&st, &format!("{pfx}.qkv.weight"), &[3 * d, d])?;
            let qkv_bias = read_f32_tensor(&st, &format!("{pfx}.qkv.bias"), &[3 * d])?;
            let proj_weight = read_weight_matrix(&st, &format!("{pfx}.proj.weight"), &[d, d])?;
            let proj_bias = read_f32_tensor(&st, &format!("{pfx}.proj.bias"), &[d])?;
            let norm2 = LayerNormWeights {
                weight: read_f32_tensor(&st, &format!("{pfx}.norm2.weight"), &[d])?,
                bias: read_f32_tensor(&st, &format!("{pfx}.norm2.bias"), &[d])?,
            };
            let mlp0_weight = read_weight_matrix(&st, &format!("{pfx}.mlp.0.weight"), &[h, d])?;
            let mlp0_bias = read_f32_tensor(&st, &format!("{pfx}.mlp.0.bias"), &[h])?;
            let mlp3_weight = read_weight_matrix(&st, &format!("{pfx}.mlp.3.weight"), &[d, h])?;
            let mlp3_bias = read_f32_tensor(&st, &format!("{pfx}.mlp.3.bias"), &[d])?;
            is_int8_quantized |= qkv_weight.is_quantized()
                || proj_weight.is_quantized()
                || mlp0_weight.is_quantized()
                || mlp3_weight.is_quantized();

            encoder_param_count += norm1.weight.len()
                + norm1.bias.len()
                + qkv_weight.len()
                + qkv_bias.len()
                + proj_weight.len()
                + proj_bias.len()
                + norm2.weight.len()
                + norm2.bias.len()
                + mlp0_weight.len()
                + mlp0_bias.len()
                + mlp3_weight.len()
                + mlp3_bias.len();

            blocks.push(TransformerBlockWeights {
                norm1,
                qkv_weight,
                qkv_bias,
                proj_weight,
                proj_bias,
                norm2,
                mlp0_weight,
                mlp0_bias,
                mlp3_weight,
                mlp3_bias,
            });
        }

        let norm = LayerNormWeights {
            weight: read_f32_tensor(&st, "encoder.norm.weight", &[d])?,
            bias: read_f32_tensor(&st, "encoder.norm.bias", &[d])?,
        };
        encoder_param_count += norm.weight.len() + norm.bias.len();

        let probes_path = dir.join("probes.safetensors");
        let probes_meta_path = dir.join("probes_meta.json");
        let (probes, probes_file_bytes) = if probes_path.exists() && probes_meta_path.exists() {
            let meta: ProbesMeta = serde_json::from_str(&fs::read_to_string(&probes_meta_path)?)?;
            if meta.num_views != config.num_views {
                return Err(RtError::invalid(format!(
                    "probes_meta num_views ({}) != config num_views ({})",
                    meta.num_views, config.num_views
                )));
            }
            let pbytes = fs::read(&probes_path)?;
            let plen = pbytes.len() as u64;
            let pst = SafeTensors::deserialize(&pbytes)?;
            let fdim = meta.feature_dim;
            let nchk = meta.checks.len();
            let bank = LinearProbeBank {
                mu: read_f32_tensor(&pst, "mu", &[fdim])?,
                sd: read_f32_tensor(&pst, "sd", &[fdim])?,
                weight: read_f32_tensor(&pst, "weight", &[nchk, fdim])?,
                bias: read_f32_tensor(&pst, "bias", &[nchk])?,
                meta,
            };
            (Some(bank), plen)
        } else {
            (None, 0)
        };

        Ok(Self {
            config,
            patch_weight,
            patch_bias,
            cls_token,
            pos_embed,
            rope_2d,
            blocks,
            norm,
            probes,
            model_file_bytes,
            probes_file_bytes,
            encoder_param_count,
            is_int8_quantized,
        })
    }

    /// Encode a single `(H, W, C)` `u8` frame (`C = 3` RGB or `C = 4` RGBD) into `(seq_len, D)` tokens.
    pub fn encode_view_tokens(&self, frame_hwc_u8: &[u8]) -> RtResult<Vec<f32>> {
        let cfg = &self.config;
        let expected_bytes = cfg.frame_bytes();
        if frame_hwc_u8.len() != expected_bytes {
            return Err(RtError::invalid(format!(
                "frame byte len {} != expected {} ({}x{}x{})",
                frame_hwc_u8.len(),
                expected_bytes,
                cfg.img_size,
                cfg.img_size,
                cfg.in_chans
            )));
        }

        let d = cfg.embed_dim;
        let h = cfg.mlp_hidden;
        let n_patches = cfg.num_patches();
        let n_prefix = cfg.num_prefix();
        let seq = cfg.seq_len();
        let heads = cfg.num_heads;
        let dim_head = d / heads;
        let patch_dim = cfg.in_chans * cfg.patch_size * cfg.patch_size;
        let attn_scale = 1.0_f32 / (dim_head as f32).sqrt();

        // 1. Normalization + patch extraction -> (num_patches, C*P*P)
        let mut patch_in = vec![0.0_f32; n_patches * patch_dim];
        if cfg.in_chans == 4 {
            extract_normalized_patches_rgbd(
                frame_hwc_u8,
                cfg.img_size,
                cfg.patch_size,
                [
                    cfg.imagenet_mean[0],
                    cfg.imagenet_mean[1],
                    cfg.imagenet_mean[2],
                    cfg.depth_mean,
                ],
                [
                    cfg.imagenet_std[0],
                    cfg.imagenet_std[1],
                    cfg.imagenet_std[2],
                    cfg.depth_std,
                ],
                &mut patch_in,
            );
        } else {
            extract_normalized_patches(
                frame_hwc_u8,
                cfg.img_size,
                cfg.patch_size,
                cfg.imagenet_mean,
                cfg.imagenet_std,
                &mut patch_in,
            );
        }

        // 2. Patch embedding linear projection + CLS token + optional pos_embed -> x: (seq, D)
        let mut x = vec![0.0_f32; seq * d];
        gemm_nt_weight(
            n_patches,
            d,
            patch_dim,
            &patch_in,
            &self.patch_weight,
            &mut x[n_prefix * d..],
        );
        add_bias_rows(&mut x[n_prefix * d..], &self.patch_bias, d);

        if let Some(cls) = &self.cls_token {
            x[0..d].copy_from_slice(cls);
        }
        if let Some(pe) = &self.pos_embed {
            for (xv, &pv) in x.iter_mut().zip(pe.iter()) {
                *xv += pv;
            }
        }

        // Reusable scratch buffers across all Transformer blocks (zero per-block allocation).
        let mut norm_buf = vec![0.0_f32; seq * d];
        let mut qkv_buf = vec![0.0_f32; seq * 3 * d];
        let mut attn_scores = vec![0.0_f32; seq * seq];
        let mut attn_out = vec![0.0_f32; seq * d];
        let mut proj_out = vec![0.0_f32; seq * d];
        let mut mlp_hid = vec![0.0_f32; seq * h];

        for blk in &self.blocks {
            // Pre-norm 1
            layer_norm(
                &x,
                &mut norm_buf,
                &blk.norm1.weight,
                &blk.norm1.bias,
                d,
                cfg.layernorm_eps,
            );

            // QKV projection: (seq, D) -> (seq, 3*D) where each row is [Q(D), K(D), V(D)]
            gemm_nt_weight(seq, 3 * d, d, &norm_buf, &blk.qkv_weight, &mut qkv_buf);
            add_bias_rows(&mut qkv_buf, &blk.qkv_bias, 3 * d);

            // Optional 2D RoPE on patch Q & K (CLS token untouched)
            if let Some(rope) = &self.rope_2d {
                apply_rope_2d_qkv(&mut qkv_buf, seq, n_prefix, heads, dim_head, rope);
            }

            // Multi-head scaled dot-product attention
            let qkv_stride = 3 * d;
            for hd in 0..heads {
                let q_off = hd * dim_head;
                let k_off = d + hd * dim_head;
                let v_off = 2 * d + hd * dim_head;
                let out_off = hd * dim_head;

                gemm_nt_strided(
                    seq,
                    seq,
                    dim_head,
                    attn_scale,
                    &qkv_buf[q_off..],
                    qkv_stride,
                    &qkv_buf[k_off..],
                    qkv_stride,
                    &mut attn_scores,
                );
                softmax_rows_inplace(&mut attn_scores, seq);
                gemm_nn_strided(
                    seq,
                    dim_head,
                    seq,
                    &attn_scores,
                    &qkv_buf[v_off..],
                    qkv_stride,
                    &mut attn_out[out_off..],
                    d,
                );
            }

            // Output projection + residual
            gemm_nt_weight(seq, d, d, &attn_out, &blk.proj_weight, &mut proj_out);
            add_bias_rows(&mut proj_out, &blk.proj_bias, d);
            for (xv, &pv) in x.iter_mut().zip(proj_out.iter()) {
                *xv += pv;
            }

            // Pre-norm 2 + MLP (fc1 -> exact GELU -> fc2) + residual
            layer_norm(
                &x,
                &mut norm_buf,
                &blk.norm2.weight,
                &blk.norm2.bias,
                d,
                cfg.layernorm_eps,
            );
            gemm_nt_weight(seq, h, d, &norm_buf, &blk.mlp0_weight, &mut mlp_hid);
            add_bias_rows(&mut mlp_hid, &blk.mlp0_bias, h);
            gelu_inplace(&mut mlp_hid);
            gemm_nt_weight(seq, d, h, &mlp_hid, &blk.mlp3_weight, &mut proj_out);
            add_bias_rows(&mut proj_out, &blk.mlp3_bias, d);
            for (xv, &mv) in x.iter_mut().zip(proj_out.iter()) {
                *xv += mv;
            }
        }

        // Final LayerNorm
        layer_norm(
            &x,
            &mut norm_buf,
            &self.norm.weight,
            &self.norm.bias,
            d,
            cfg.layernorm_eps,
        );
        Ok(norm_buf)
    }

    /// Encode a dual-view `(global, wrist)` pair in parallel via `rayon::join` into full `(seq, D)` tokens.
    pub fn encode_dual_tokens(
        &self,
        frame_g: &[u8],
        frame_w: &[u8],
    ) -> RtResult<(Vec<f32>, Vec<f32>)> {
        let (rg, rw) = rayon::join(
            || self.encode_view_tokens(frame_g),
            || self.encode_view_tokens(frame_w),
        );
        Ok((rg?, rw?))
    }

    /// Encode a single `(H, W, 3)` `u8` RGB frame into its `(D,)` CLS token vector.
    pub fn encode_cls(&self, rgb_hwc_u8: &[u8]) -> RtResult<Vec<f32>> {
        if !self.config.use_cls_token {
            return Err(RtError::invalid("encode_cls requires use_cls_token=true"));
        }
        let tokens = self.encode_view_tokens(rgb_hwc_u8)?;
        Ok(tokens[0..self.config.embed_dim].to_vec())
    }

    /// Encode a dual-view `(global, wrist)` pair in parallel via `rayon::join` into `(cls_g, cls_w)`.
    pub fn encode_dual_cls(&self, rgb_g: &[u8], rgb_w: &[u8]) -> RtResult<(Vec<f32>, Vec<f32>)> {
        let (rg, rw) = rayon::join(|| self.encode_cls(rgb_g), || self.encode_cls(rgb_w));
        Ok((rg?, rw?))
    }

    /// Encode a single `(H, W, 3)` `u8` RGB frame into `(cls, [CLS, Q_00, ..., Q_{g-1,g-1}])`
    /// using exact spatial `spatial_grid × spatial_grid` average pooling over the patch grid.
    pub fn encode_spatial_grid(
        &self,
        rgb_hwc_u8: &[u8],
        spatial_grid: usize,
    ) -> RtResult<(Vec<f32>, Vec<f32>)> {
        if !self.config.use_cls_token {
            return Err(RtError::invalid(
                "encode_spatial_grid requires use_cls_token=true",
            ));
        }
        let g = self.config.grid_size();
        if spatial_grid == 0 || !g.is_multiple_of(spatial_grid) {
            return Err(RtError::invalid(format!(
                "grid_size ({g}) is not divisible by spatial_grid ({spatial_grid})"
            )));
        }
        let d = self.config.embed_dim;
        let n_prefix = self.config.num_prefix();
        let tokens = self.encode_view_tokens(rgb_hwc_u8)?;
        let cls = tokens[0..d].to_vec();
        let blk = g / spatial_grid;
        let inv = 1.0_f32 / ((blk * blk) as f32);
        let mut feat = Vec::with_capacity((1 + spatial_grid * spatial_grid) * d);
        feat.extend_from_slice(&cls);
        for qy in 0..spatial_grid {
            for qx in 0..spatial_grid {
                let mut acc = vec![0.0_f32; d];
                for dy in 0..blk {
                    for dx in 0..blk {
                        let py = qy * blk + dy;
                        let px = qx * blk + dx;
                        let off = (n_prefix + py * g + px) * d;
                        let row = &tokens[off..off + d];
                        for j in 0..d {
                            acc[j] += row[j];
                        }
                    }
                }
                for v in &mut acc {
                    *v *= inv;
                }
                feat.extend_from_slice(&acc);
            }
        }
        Ok((cls, feat))
    }

    /// Encode a dual-view `(global, wrist)` pair in parallel via `rayon::join`, returning
    /// `(concat_cls [CLS_g, CLS_w], concat_spatial [CLS_g, Q_g, CLS_w, Q_w])`.
    pub fn encode_dual_spatial_grid(
        &self,
        rgb_g: &[u8],
        rgb_w: &[u8],
        spatial_grid: usize,
    ) -> RtResult<(Vec<f32>, Vec<f32>)> {
        let (rg, rw) = rayon::join(
            || self.encode_spatial_grid(rgb_g, spatial_grid),
            || self.encode_spatial_grid(rgb_w, spatial_grid),
        );
        let (mut cg, mut fg) = rg?;
        let (cw, fw) = rw?;
        cg.extend(cw);
        fg.extend(fw);
        Ok((cg, fg))
    }

    /// Encode `num_views` packed `(V, H, W, 3)` `u8` views (one single outer `rayon` fork
    /// across views for minimal synchronization overhead) and concatenate per-view
    /// `[CLS, mean(patches), max(patches)]` embeddings.
    pub fn encode_multiview_pmm(
        &self,
        views_u8: &[u8],
        num_views: usize,
    ) -> RtResult<SampleEmbedding> {
        let fb = self.config.frame_bytes();
        if views_u8.len() != num_views * fb {
            return Err(RtError::invalid(format!(
                "views buffer len {} != num_views({num_views}) * frame_bytes({fb})",
                views_u8.len()
            )));
        }
        let d = self.config.embed_dim;
        let n_patches = self.config.num_patches();
        let n_prefix = self.config.num_prefix();
        if n_prefix == 0 {
            return Err(RtError::invalid("CLS pooling requires use_cls_token=true"));
        }
        let inv_n = 1.0_f32 / (n_patches as f32);

        let pool_one = |view_bytes: &[u8]| -> RtResult<(Vec<f32>, Vec<f32>)> {
            let tokens = self.encode_view_tokens(view_bytes)?;
            let cls = tokens[0..d].to_vec();
            let mut mean = vec![0.0_f32; d];
            let mut maxv = vec![f32::NEG_INFINITY; d];
            for i in 0..n_patches {
                let off = (n_prefix + i) * d;
                let row = &tokens[off..off + d];
                for j in 0..d {
                    let val = row[j];
                    mean[j] += val;
                    if val > maxv[j] {
                        maxv[j] = val;
                    }
                }
            }
            for val in &mut mean {
                *val *= inv_n;
            }
            let mut pmm = Vec::with_capacity(3 * d);
            pmm.extend_from_slice(&cls);
            pmm.extend_from_slice(&mean);
            pmm.extend_from_slice(&maxv);
            Ok((cls, pmm))
        };

        let per_view: Vec<(Vec<f32>, Vec<f32>)> = if num_views > 1 {
            (0..num_views)
                .into_par_iter()
                .map(|v| pool_one(&views_u8[v * fb..(v + 1) * fb]))
                .collect::<RtResult<Vec<_>>>()?
        } else {
            vec![pool_one(&views_u8[0..fb])?]
        };

        let mut cls_per_view = Vec::with_capacity(num_views);
        let mut pooled_pmm = Vec::with_capacity(num_views * 3 * d);
        for (cls, pmm) in per_view {
            cls_per_view.push(cls);
            pooled_pmm.extend_from_slice(&pmm);
        }

        Ok(SampleEmbedding {
            cls_per_view,
            pooled_pmm,
        })
    }

    /// Run all 6 standardized L2 linear DFM probes on a concatenated `pooled_pmm` vector.
    pub fn predict_dfm_probes(&self, pooled_pmm: &[f32]) -> RtResult<DfmPrediction> {
        let bank = self
            .probes
            .as_ref()
            .ok_or_else(|| RtError::invalid("model bundle does not contain probes.safetensors"))?;
        let fdim = bank.meta.feature_dim;
        if pooled_pmm.len() != fdim {
            return Err(RtError::invalid(format!(
                "pooled feature len {} != probe feature_dim {fdim}",
                pooled_pmm.len()
            )));
        }

        let mut xn = vec![0.0_f32; fdim];
        for i in 0..fdim {
            xn[i] = (pooled_pmm[i] - bank.mu[i]) / bank.sd[i];
        }

        let lo = bank.meta.logit_clip[0];
        let hi = bank.meta.logit_clip[1];
        let mut probs = BTreeMap::new();
        for (c_idx, name) in bank.meta.checks.iter().enumerate() {
            let w_row = &bank.weight[c_idx * fdim..(c_idx + 1) * fdim];
            let mut dot = 0.0_f64;
            for i in 0..fdim {
                dot += f64::from(xn[i]) * f64::from(w_row[i]);
            }
            let logit = ((dot as f32) + bank.bias[c_idx]).clamp(lo, hi);
            let p = 1.0_f32 / (1.0_f32 + (-logit).exp());
            probs.insert(name.clone(), p);
        }

        let p_primary = probs
            .get(&bank.meta.primary_check)
            .copied()
            .ok_or_else(|| {
                RtError::invalid(format!(
                    "missing primary check '{}' in probe bank",
                    bank.meta.primary_check
                ))
            })?;
        let verdict = if p_primary >= bank.meta.pass_threshold {
            "PASS"
        } else {
            "FAIL"
        };

        Ok(DfmPrediction { probs, verdict })
    }
}
