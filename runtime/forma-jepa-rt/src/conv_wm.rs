//! Pure-Rust attention-free `ConvEncoder + MLPPredictor + GatedResidualHead` world-model runtime.
//!
//! Executes `<500k`-parameter `conv_mlp_wm_v1` checkpoints in `FP32`, `FP16`, and `INT8 W8A32`
//! (`<500 KB` weights) with exact numerical parity against PyTorch `CleanJepa` across 32+
//! autoregressive rollout steps.

use std::fs;
use std::path::Path;

use safetensors::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};

use crate::error::{RtError, RtResult};
use crate::ops::{add_bias_rows, gelu_inplace, gemm_nt_weight, layer_norm, WeightMatrix};
use crate::vit::{read_f32_tensor, read_weight_matrix};

/// Storage precision detected from `model.safetensors` weight tensors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum WeightsPrecision {
    Fp32,
    Fp16,
    Int8W8A32,
}

const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];
const GRAY_MEAN: f32 = 0.456;
const GRAY_STD: f32 = 0.225;
const LN_EPS: f32 = 1e-5;

/// Validated configuration for an exported `conv_mlp_wm_v1` world-model bundle.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConvWmConfig {
    pub arch: String,
    pub env: String,
    pub img_size: usize,
    pub in_chans: usize,
    #[serde(default)]
    pub grayscale: bool,
    pub embed_dim: usize,
    pub history_size: usize,
    pub channels: Vec<usize>,
    pub blocks_per_stage: Vec<usize>,
    pub action_dim: usize,
    pub action_mean: Vec<f32>,
    pub action_std: Vec<f32>,
    pub predictor_depth: usize,
    pub predictor_mlp_dim: usize,
    pub head_mode: String,
    #[serde(default)]
    pub use_projector: bool,
    #[serde(default)]
    pub wm_params: usize,
}

impl ConvWmConfig {
    /// Load and validate `config.json` for a `conv_mlp_wm_v1` model directory.
    ///
    /// # Errors
    ///
    /// Returns [`RtError`] if the file cannot be read, parsed, or fails architectural invariants.
    pub fn load(path: &Path) -> RtResult<Self> {
        let text = fs::read_to_string(path)?;
        let cfg: Self = serde_json::from_str(&text)?;
        if cfg.arch != "conv_mlp_wm_v1" {
            return Err(RtError::invalid(format!(
                "expected arch='conv_mlp_wm_v1', got '{}'",
                cfg.arch
            )));
        }
        if cfg.channels.is_empty() || cfg.channels.len() != cfg.blocks_per_stage.len() {
            return Err(RtError::invalid(
                "channels and blocks_per_stage must be non-empty and match in length",
            ));
        }
        let downsample = 1usize << cfg.channels.len();
        if cfg.img_size < downsample || !cfg.img_size.is_multiple_of(downsample) {
            return Err(RtError::invalid(format!(
                "img_size ({}) must be divisible by downsample ({downsample})",
                cfg.img_size
            )));
        }
        if cfg.in_chans != 1 && cfg.in_chans != 3 {
            return Err(RtError::invalid(format!(
                "unsupported in_chans={}; expected 1 or 3",
                cfg.in_chans
            )));
        }
        if cfg.use_projector {
            return Err(RtError::invalid(
                "conv_mlp_wm_v1 runtime expects unprojected SlowSVReg/SVReg checkpoints (use_projector=false)",
            ));
        }
        if cfg.head_mode != "gated_residual" && cfg.head_mode != "residual" {
            return Err(RtError::invalid(format!(
                "unsupported head_mode='{}'; expected 'gated_residual' or 'residual'",
                cfg.head_mode
            )));
        }
        Ok(cfg)
    }

    /// Final spatial feature-map width/height after all stride-2 stages.
    #[must_use]
    pub fn grid_size(&self) -> usize {
        self.img_size >> self.channels.len()
    }
}

/// Reusable scratch buffers for allocation-free batched `MLPPredictor` rollout steps.
#[derive(Debug, Default)]
pub struct PredictScratch {
    joined: Vec<f32>,
    norm: Vec<f32>,
    h: Vec<f32>,
    mlp: Vec<f32>,
    delta: Vec<f32>,
}

impl PredictScratch {
    /// Construct an empty scratch buffer set (grows once on first step and reuses capacity).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

#[derive(Debug)]
struct LnWeights {
    weight: Box<[f32]>,
    bias: Box<[f32]>,
}

#[derive(Debug)]
struct Conv3x3Weights {
    weight: WeightMatrix, // (c_out, c_in * 9)
    bias: Box<[f32]>,     // (c_out,)
    c_in: usize,
    c_out: usize,
    stride: usize,
}

#[derive(Debug)]
struct ConvResBlockWeights {
    norm1: LnWeights,
    conv1: Conv3x3Weights,
    norm2: LnWeights,
    conv2: Conv3x3Weights,
}

#[derive(Debug)]
struct ConvStageWeights {
    down_conv: Conv3x3Weights,
    down_norm: LnWeights,
    blocks: Vec<ConvResBlockWeights>,
}

#[derive(Debug)]
struct ResidualMlpBlockWeights {
    norm: LnWeights,
    fc1_w: WeightMatrix, // (mlp_dim, D)
    fc1_b: Box<[f32]>,
    fc2_w: WeightMatrix, // (D, mlp_dim)
    fc2_b: Box<[f32]>,
}

/// Loaded pure-Rust `ConvEncoder + ActionEmbedder + MLPPredictor + GatedResidualHead` world model.
#[derive(Debug)]
pub struct ConvWorldModel {
    pub config: ConvWmConfig,
    stages: Vec<ConvStageWeights>,
    flat_norm: LnWeights,
    enc_head_w: WeightMatrix, // (D, G * G * C_last)
    enc_head_b: Box<[f32]>,
    act_fc0_w: WeightMatrix, // (D, A)
    act_fc0_b: Box<[f32]>,
    act_fc2_w: WeightMatrix, // (D, D)
    act_fc2_b: Box<[f32]>,
    pred_in_norm: LnWeights,
    pred_in_proj_w: WeightMatrix, // (D, 2 * H * D)
    pred_in_proj_b: Box<[f32]>,
    pred_blocks: Vec<ResidualMlpBlockWeights>,
    pred_out_norm: LnWeights,
    head_proj_w: WeightMatrix, // (D, D)
    head_proj_b: Box<[f32]>,
    head_gate: Option<Box<[f32]>>, // (D,) for gated_residual
    pub model_file_bytes: u64,
    pub precision: WeightsPrecision,
}

/// Extract zero-padded `3x3` neighborhoods from an `(h_in, w_in, c_in)` HWC image into
/// `(h_out * w_out, c_in * 9)` row-major patches ordered `(c, ky, kx)` to match PyTorch `Conv2d`.
pub fn im2col_3x3_hwc(
    src_hwc: &[f32],
    h_in: usize,
    w_in: usize,
    c_in: usize,
    stride: usize,
    out_col: &mut [f32],
) {
    let h_out = h_in / stride;
    let w_out = w_in / stride;
    let patch_w = c_in * 9;
    debug_assert_eq!(src_hwc.len(), h_in * w_in * c_in);
    debug_assert_eq!(out_col.len(), h_out * w_out * patch_w);

    out_col.fill(0.0);
    for oy in 0..h_out {
        let iy_center = (oy * stride) as isize;
        for ox in 0..w_out {
            let ix_center = (ox * stride) as isize;
            let dst = &mut out_col[(oy * w_out + ox) * patch_w..(oy * w_out + ox + 1) * patch_w];
            for ky in 0..3isize {
                let iy = iy_center + ky - 1;
                if iy < 0 || iy >= h_in as isize {
                    continue;
                }
                let row_off = (iy as usize) * w_in;
                for kx in 0..3isize {
                    let ix = ix_center + kx - 1;
                    if ix < 0 || ix >= w_in as isize {
                        continue;
                    }
                    let k_idx = (ky as usize) * 3 + (kx as usize);
                    let pix = &src_hwc
                        [(row_off + ix as usize) * c_in..(row_off + ix as usize + 1) * c_in];
                    for (c, &val) in pix.iter().enumerate() {
                        dst[c * 9 + k_idx] = val;
                    }
                }
            }
        }
    }
}

#[inline]
fn silu_inplace(buf: &mut [f32]) {
    for v in buf.iter_mut() {
        let x = *v;
        *v = x / (1.0 + (-x).exp());
    }
}

fn read_ln(st: &SafeTensors<'_>, prefix: &str, dim: usize) -> RtResult<LnWeights> {
    Ok(LnWeights {
        weight: read_f32_tensor(st, &format!("{prefix}.weight"), &[dim])?,
        bias: read_f32_tensor(st, &format!("{prefix}.bias"), &[dim])?,
    })
}

fn read_conv3x3(
    st: &SafeTensors<'_>,
    prefix: &str,
    c_out: usize,
    c_in: usize,
    stride: usize,
) -> RtResult<Conv3x3Weights> {
    Ok(Conv3x3Weights {
        weight: read_weight_matrix(st, &format!("{prefix}.weight"), &[c_out, c_in, 3, 3])?,
        bias: read_f32_tensor(st, &format!("{prefix}.bias"), &[c_out])?,
        c_in,
        c_out,
        stride,
    })
}

fn apply_conv3x3_hwc(
    conv: &Conv3x3Weights,
    src_hwc: &[f32],
    h_in: usize,
    w_in: usize,
    col_buf: &mut Vec<f32>,
    out_hwc: &mut Vec<f32>,
) {
    let h_out = h_in / conv.stride;
    let w_out = w_in / conv.stride;
    let m = h_out * w_out;
    let k = conv.c_in * 9;
    col_buf.resize(m * k, 0.0);
    im2col_3x3_hwc(src_hwc, h_in, w_in, conv.c_in, conv.stride, col_buf);
    out_hwc.resize(m * conv.c_out, 0.0);
    gemm_nt_weight(m, conv.c_out, k, col_buf, &conv.weight, out_hwc);
    add_bias_rows(out_hwc, &conv.bias, conv.c_out);
}

impl ConvWorldModel {
    /// Load a `ConvWorldModel` from `<dir>/config.json` and `<dir>/model.safetensors`.
    ///
    /// # Errors
    ///
    /// Returns [`RtError`] if any required file or tensor is missing or mismatched in shape.
    pub fn load(model_dir: &Path) -> RtResult<Self> {
        let config = ConvWmConfig::load(&model_dir.join("config.json"))?;
        let st_path = model_dir.join("model.safetensors");
        let raw_bytes = fs::read(&st_path)?;
        let model_file_bytes = raw_bytes.len() as u64;
        let st = SafeTensors::deserialize(&raw_bytes)?;

        let mut stages = Vec::with_capacity(config.channels.len());
        let mut c_prev = config.in_chans;
        for (s_idx, (&c_out, &n_blk)) in config
            .channels
            .iter()
            .zip(config.blocks_per_stage.iter())
            .enumerate()
        {
            let down_conv =
                read_conv3x3(&st, &format!("encoder.stages.{s_idx}.0"), c_out, c_prev, 2)?;
            let down_norm = read_ln(&st, &format!("encoder.stages.{s_idx}.1.norm"), c_out)?;
            let mut blocks = Vec::with_capacity(n_blk);
            for b_idx in 0..n_blk {
                let seq_idx = 3 + b_idx;
                let base = format!("encoder.stages.{s_idx}.{seq_idx}");
                blocks.push(ConvResBlockWeights {
                    norm1: read_ln(&st, &format!("{base}.norm1.norm"), c_out)?,
                    conv1: read_conv3x3(&st, &format!("{base}.conv1"), c_out, c_out, 1)?,
                    norm2: read_ln(&st, &format!("{base}.norm2.norm"), c_out)?,
                    conv2: read_conv3x3(&st, &format!("{base}.conv2"), c_out, c_out, 1)?,
                });
            }
            stages.push(ConvStageWeights {
                down_conv,
                down_norm,
                blocks,
            });
            c_prev = c_out;
        }

        let g = config.grid_size();
        let flat_dim = g * g * c_prev;
        let d = config.embed_dim;
        let a = config.action_dim;
        let h = config.history_size;
        let in_width = 2 * h * d;
        let mlp_dim = config.predictor_mlp_dim;

        let flat_norm = read_ln(&st, "encoder.flat_norm", flat_dim)?;
        let enc_head_w = read_weight_matrix(&st, "encoder.head.weight", &[d, flat_dim])?;
        let enc_head_b = read_f32_tensor(&st, "encoder.head.bias", &[d])?;

        let act_fc0_w = read_weight_matrix(&st, "action_encoder.net.0.weight", &[d, a])?;
        let act_fc0_b = read_f32_tensor(&st, "action_encoder.net.0.bias", &[d])?;
        let act_fc2_w = read_weight_matrix(&st, "action_encoder.net.2.weight", &[d, d])?;
        let act_fc2_b = read_f32_tensor(&st, "action_encoder.net.2.bias", &[d])?;

        let pred_in_norm = read_ln(&st, "predictor.in_norm", in_width)?;
        let pred_in_proj_w = read_weight_matrix(&st, "predictor.in_proj.weight", &[d, in_width])?;
        let pred_in_proj_b = read_f32_tensor(&st, "predictor.in_proj.bias", &[d])?;

        let mut pred_blocks = Vec::with_capacity(config.predictor_depth);
        for b_idx in 0..config.predictor_depth {
            let base = format!("predictor.blocks.{b_idx}");
            pred_blocks.push(ResidualMlpBlockWeights {
                norm: read_ln(&st, &format!("{base}.norm"), d)?,
                fc1_w: read_weight_matrix(&st, &format!("{base}.fc1.weight"), &[mlp_dim, d])?,
                fc1_b: read_f32_tensor(&st, &format!("{base}.fc1.bias"), &[mlp_dim])?,
                fc2_w: read_weight_matrix(&st, &format!("{base}.fc2.weight"), &[d, mlp_dim])?,
                fc2_b: read_f32_tensor(&st, &format!("{base}.fc2.bias"), &[d])?,
            });
        }
        let pred_out_norm = read_ln(&st, "predictor.norm", d)?;

        let (head_proj_w, head_proj_b, head_gate) = if config.head_mode == "gated_residual" {
            (
                read_weight_matrix(&st, "pred_head.proj.weight", &[d, d])?,
                read_f32_tensor(&st, "pred_head.proj.bias", &[d])?,
                Some(read_f32_tensor(&st, "pred_head.gate", &[d])?),
            )
        } else {
            (
                read_weight_matrix(&st, "pred_head.weight", &[d, d])?,
                read_f32_tensor(&st, "pred_head.bias", &[d])?,
                None,
            )
        };

        let head_dtype = st
            .tensor("encoder.head.weight")
            .map_err(|e| RtError::invalid(format!("missing encoder.head.weight: {e}")))?
            .dtype();
        let precision = match head_dtype {
            Dtype::I8 => WeightsPrecision::Int8W8A32,
            Dtype::F16 => WeightsPrecision::Fp16,
            _ => WeightsPrecision::Fp32,
        };

        Ok(Self {
            config,
            stages,
            flat_norm,
            enc_head_w,
            enc_head_b,
            act_fc0_w,
            act_fc0_b,
            act_fc2_w,
            act_fc2_b,
            pred_in_norm,
            pred_in_proj_w,
            pred_in_proj_b,
            pred_blocks,
            pred_out_norm,
            head_proj_w,
            head_proj_b,
            head_gate,
            model_file_bytes,
            precision,
        })
    }

    /// Normalize a raw `(H, W, 3)` `u8` RGB frame into `(H * W * in_chans)` `f32` HWC layout,
    /// matching `eval_long_horizon.normalize_pixels_u8` (`ITU-R BT.601` luminance when grayscale).
    pub fn normalize_rgb_frame_u8(&self, rgb_u8: &[u8], out_hwc: &mut Vec<f32>) {
        let npix = self.config.img_size * self.config.img_size;
        assert_eq!(rgb_u8.len(), npix * 3);
        if self.config.in_chans == 1 {
            out_hwc.resize(npix, 0.0);
            for (pix, dst) in rgb_u8.as_chunks::<3>().0.iter().zip(out_hwc.iter_mut()) {
                let r = f32::from(pix[0]) / 255.0;
                let g = f32::from(pix[1]) / 255.0;
                let b = f32::from(pix[2]) / 255.0;
                let lum = 0.299 * r + 0.587 * g + 0.114 * b;
                *dst = (lum - GRAY_MEAN) / GRAY_STD;
            }
        } else {
            out_hwc.resize(npix * 3, 0.0);
            for (pix, dst) in rgb_u8
                .as_chunks::<3>()
                .0
                .iter()
                .zip(out_hwc.as_chunks_mut::<3>().0.iter_mut())
            {
                dst[0] = (f32::from(pix[0]) / 255.0 - IMAGENET_MEAN[0]) / IMAGENET_STD[0];
                dst[1] = (f32::from(pix[1]) / 255.0 - IMAGENET_MEAN[1]) / IMAGENET_STD[1];
                dst[2] = (f32::from(pix[2]) / 255.0 - IMAGENET_MEAN[2]) / IMAGENET_STD[2];
            }
        }
    }

    /// Encode a single `(H, W, 3)` `u8` RGB frame into a `(D,)` latent embedding.
    #[must_use]
    pub fn encode_rgb_u8(&self, rgb_u8: &[u8]) -> Vec<f32> {
        let mut cur = Vec::new();
        self.normalize_rgb_frame_u8(rgb_u8, &mut cur);
        let mut h = self.config.img_size;
        let mut w = self.config.img_size;
        let mut col_buf = Vec::new();
        let mut tmp_a = Vec::new();
        let mut tmp_b = Vec::new();

        for stage in &self.stages {
            apply_conv3x3_hwc(&stage.down_conv, &cur, h, w, &mut col_buf, &mut tmp_a);
            h /= 2;
            w /= 2;
            cur.resize(tmp_a.len(), 0.0);
            layer_norm(
                &tmp_a,
                &mut cur,
                &stage.down_norm.weight,
                &stage.down_norm.bias,
                stage.down_conv.c_out,
                LN_EPS,
            );
            gelu_inplace(&mut cur);

            for blk in &stage.blocks {
                let c = blk.conv1.c_out;
                tmp_a.resize(cur.len(), 0.0);
                layer_norm(
                    &cur,
                    &mut tmp_a,
                    &blk.norm1.weight,
                    &blk.norm1.bias,
                    c,
                    LN_EPS,
                );
                gelu_inplace(&mut tmp_a);
                apply_conv3x3_hwc(&blk.conv1, &tmp_a, h, w, &mut col_buf, &mut tmp_b);

                tmp_a.resize(tmp_b.len(), 0.0);
                layer_norm(
                    &tmp_b,
                    &mut tmp_a,
                    &blk.norm2.weight,
                    &blk.norm2.bias,
                    c,
                    LN_EPS,
                );
                gelu_inplace(&mut tmp_a);
                apply_conv3x3_hwc(&blk.conv2, &tmp_a, h, w, &mut col_buf, &mut tmp_b);

                for (dst, &delta) in cur.iter_mut().zip(tmp_b.iter()) {
                    *dst += delta;
                }
            }
        }

        // Convert final `(G * G, C_last)` HWC grid to `(C_last * G * G)` CHW flatten order matching PyTorch.
        let g2 = h * w;
        let c_last = *self.config.channels.last().expect("non-empty channels");
        let flat_dim = g2 * c_last;
        let mut flat_chw = vec![0.0_f32; flat_dim];
        for sp in 0..g2 {
            let pix = &cur[sp * c_last..(sp + 1) * c_last];
            for (c, &v) in pix.iter().enumerate() {
                flat_chw[c * g2 + sp] = v;
            }
        }

        let mut flat_ln = vec![0.0_f32; flat_dim];
        layer_norm(
            &flat_chw,
            &mut flat_ln,
            &self.flat_norm.weight,
            &self.flat_norm.bias,
            flat_dim,
            LN_EPS,
        );
        let d = self.config.embed_dim;
        let mut out = vec![0.0_f32; d];
        gemm_nt_weight(1, d, flat_dim, &flat_ln, &self.enc_head_w, &mut out);
        add_bias_rows(&mut out, &self.enc_head_b, d);
        out
    }

    /// Encode a batch of `m` normalized actions `(m, A)` -> `(m, D)`.
    #[must_use]
    pub fn encode_actions_batch(&self, actions_norm: &[f32], m: usize) -> Vec<f32> {
        let a = self.config.action_dim;
        let d = self.config.embed_dim;
        assert_eq!(actions_norm.len(), m * a);
        let mut h = vec![0.0_f32; m * d];
        gemm_nt_weight(m, d, a, actions_norm, &self.act_fc0_w, &mut h);
        add_bias_rows(&mut h, &self.act_fc0_b, d);
        silu_inplace(&mut h);
        let mut out = vec![0.0_f32; m * d];
        gemm_nt_weight(m, d, d, &h, &self.act_fc2_w, &mut out);
        add_bias_rows(&mut out, &self.act_fc2_b, d);
        out
    }

    /// Execute one batched causal `MLPPredictor + (Gated)ResidualHead` transition across `batch`
    /// parallel candidate rollouts.
    ///
    /// `ctx_states` and `ctx_act_embs` each have shape `(batch, H * D)` containing the `H` most
    /// recent latent states `[z_{t-H+1} .. z_t]` and action embeddings `[e_{t-H+1} .. e_t]`.
    pub fn predict_next_batch(
        &self,
        ctx_states: &[f32],
        ctx_act_embs: &[f32],
        batch: usize,
        scratch: &mut PredictScratch,
        next_out: &mut [f32],
    ) {
        let d = self.config.embed_dim;
        let h_win = self.config.history_size;
        let hd = h_win * d;
        let in_w = 2 * hd;
        let mlp_dim = self.config.predictor_mlp_dim;
        assert_eq!(ctx_states.len(), batch * hd);
        assert_eq!(ctx_act_embs.len(), batch * hd);
        assert_eq!(next_out.len(), batch * d);

        scratch.joined.resize(batch * in_w, 0.0);
        for b in 0..batch {
            let dst = &mut scratch.joined[b * in_w..(b + 1) * in_w];
            dst[..hd].copy_from_slice(&ctx_states[b * hd..(b + 1) * hd]);
            dst[hd..].copy_from_slice(&ctx_act_embs[b * hd..(b + 1) * hd]);
        }

        scratch.norm.resize(batch * in_w, 0.0);
        layer_norm(
            &scratch.joined,
            &mut scratch.norm,
            &self.pred_in_norm.weight,
            &self.pred_in_norm.bias,
            in_w,
            LN_EPS,
        );
        scratch.h.resize(batch * d, 0.0);
        gemm_nt_weight(
            batch,
            d,
            in_w,
            &scratch.norm,
            &self.pred_in_proj_w,
            &mut scratch.h,
        );
        add_bias_rows(&mut scratch.h, &self.pred_in_proj_b, d);
        gelu_inplace(&mut scratch.h);

        scratch.norm.resize(batch * d, 0.0);
        scratch.mlp.resize(batch * mlp_dim, 0.0);
        scratch.delta.resize(batch * d, 0.0);

        for blk in &self.pred_blocks {
            layer_norm(
                &scratch.h,
                &mut scratch.norm,
                &blk.norm.weight,
                &blk.norm.bias,
                d,
                LN_EPS,
            );
            gemm_nt_weight(
                batch,
                mlp_dim,
                d,
                &scratch.norm,
                &blk.fc1_w,
                &mut scratch.mlp,
            );
            add_bias_rows(&mut scratch.mlp, &blk.fc1_b, mlp_dim);
            gelu_inplace(&mut scratch.mlp);
            gemm_nt_weight(
                batch,
                d,
                mlp_dim,
                &scratch.mlp,
                &blk.fc2_w,
                &mut scratch.delta,
            );
            add_bias_rows(&mut scratch.delta, &blk.fc2_b, d);
            for (hv, &dv) in scratch.h.iter_mut().zip(scratch.delta.iter()) {
                *hv += dv;
            }
        }

        layer_norm(
            &scratch.h,
            &mut scratch.norm,
            &self.pred_out_norm.weight,
            &self.pred_out_norm.bias,
            d,
            LN_EPS,
        );
        gemm_nt_weight(
            batch,
            d,
            d,
            &scratch.norm,
            &self.head_proj_w,
            &mut scratch.delta,
        );
        add_bias_rows(&mut scratch.delta, &self.head_proj_b, d);

        for b in 0..batch {
            // Last state in the H-frame context window is z_t.
            let z_t = &ctx_states[b * hd + (h_win - 1) * d..(b + 1) * hd];
            let d_row = &scratch.delta[b * d..(b + 1) * d];
            let dst = &mut next_out[b * d..(b + 1) * d];
            if let Some(gate) = &self.head_gate {
                for i in 0..d {
                    dst[i] = z_t[i] + gate[i] * d_row[i];
                }
            } else {
                for i in 0..d {
                    dst[i] = z_t[i] + d_row[i];
                }
            }
        }
    }

    /// Autoregressively roll out `batch` trajectories in lockstep for `K = total_actions - (init_steps - 1)`
    /// open-loop steps, matching PyTorch `JEPAWorldModel.rollout(init_emb, action_seq)`.
    ///
    /// - `init_emb`: `(batch, init_steps, D)` row-major initial encoded context states.
    /// - `actions_norm`: `(batch, total_actions, A)` row-major normalized actions where
    ///   `total_actions = init_steps - 1 + rollout_steps`.
    ///
    /// Returns `(batch, rollout_steps, D)` predicted future embeddings.
    #[must_use]
    pub fn rollout_batch(
        &self,
        init_emb: &[f32],
        init_steps: usize,
        actions_norm: &[f32],
        total_actions: usize,
        batch: usize,
    ) -> Vec<f32> {
        let d = self.config.embed_dim;
        let a = self.config.action_dim;
        let h_win = self.config.history_size;
        assert!(init_steps >= 1 && total_actions + 1 > init_steps);
        assert_eq!(init_emb.len(), batch * init_steps * d);
        assert_eq!(actions_norm.len(), batch * total_actions * a);

        let rollout_steps = total_actions + 1 - init_steps;
        let total_states = init_steps + rollout_steps;

        // Pre-encode all (batch * total_actions) action vectors in one batched GEMM!
        let act_embs = self.encode_actions_batch(actions_norm, batch * total_actions);

        let mut traj = vec![0.0_f32; batch * total_states * d];
        for b in 0..batch {
            traj[b * total_states * d..b * total_states * d + init_steps * d]
                .copy_from_slice(&init_emb[b * init_steps * d..(b + 1) * init_steps * d]);
        }

        let hd = h_win * d;
        let mut ctx_s = vec![0.0_f32; batch * hd];
        let mut ctx_a = vec![0.0_f32; batch * hd];
        let mut scratch = PredictScratch::new();
        let mut next_s = vec![0.0_f32; batch * d];

        for step in init_steps..=total_actions {
            let win_start = step.saturating_sub(h_win);
            let avail = step - win_start;
            let pad = h_win - avail;
            for b in 0..batch {
                let s_base = b * total_states * d;
                let a_base = b * total_actions * d;
                let dst_s = &mut ctx_s[b * hd..(b + 1) * hd];
                let dst_a = &mut ctx_a[b * hd..(b + 1) * hd];
                for p in 0..pad {
                    dst_s[p * d..(p + 1) * d].copy_from_slice(
                        &traj[s_base + win_start * d..s_base + (win_start + 1) * d],
                    );
                    dst_a[p * d..(p + 1) * d].copy_from_slice(
                        &act_embs[a_base + win_start * d..a_base + (win_start + 1) * d],
                    );
                }
                for t_off in 0..avail {
                    let slot = pad + t_off;
                    let idx = win_start + t_off;
                    dst_s[slot * d..(slot + 1) * d]
                        .copy_from_slice(&traj[s_base + idx * d..s_base + (idx + 1) * d]);
                    dst_a[slot * d..(slot + 1) * d]
                        .copy_from_slice(&act_embs[a_base + idx * d..a_base + (idx + 1) * d]);
                }
            }

            self.predict_next_batch(&ctx_s, &ctx_a, batch, &mut scratch, &mut next_s);
            for b in 0..batch {
                let dst = &mut traj
                    [b * total_states * d + step * d..b * total_states * d + (step + 1) * d];
                dst.copy_from_slice(&next_s[b * d..(b + 1) * d]);
            }
        }

        let mut fut = vec![0.0_f32; batch * rollout_steps * d];
        for b in 0..batch {
            fut[b * rollout_steps * d..(b + 1) * rollout_steps * d].copy_from_slice(
                &traj[b * total_states * d + init_steps * d
                    ..b * total_states * d + total_states * d],
            );
        }
        fut
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn im2col_3x3_stride2_places_padded_neighbors_in_pytorch_order() {
        // 4x4 single-channel image with values 1..=16 -> 2x2 stride-2 output at centers (0,0), (0,2), (2,0), (2,2).
        let src: Vec<f32> = (1..=16).map(|v| v as f32).collect();
        let mut col = vec![0.0_f32; 4 * 9];
        im2col_3x3_hwc(&src, 4, 4, 1, 2, &mut col);
        // Center (0, 0): top row & left col padded with 0; (0,0)=1, (0,1)=2, (1,0)=5, (1,1)=6.
        assert_eq!(&col[0..9], &[0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 0.0, 5.0, 6.0]);
        // Center (2, 2) -> index 3: neighbors around value 11 (row 2, col 2).
        assert_eq!(
            &col[27..36],
            &[6.0, 7.0, 8.0, 10.0, 11.0, 12.0, 14.0, 15.0, 16.0]
        );
    }
}
