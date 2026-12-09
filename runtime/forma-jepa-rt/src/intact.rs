//! Pure-Rust CleanJepa `v0.3.1` `INTACT` 6-DoF Direct Controller (`MLPProjector` +
//! `ActionEmbedder` + dynamic `IntentActionActor`) and zero-dependency Base64 decoder.

use std::fs;
use std::path::Path;

use safetensors::SafeTensors;
use serde::Deserialize;

use crate::error::{RtError, RtResult};
use crate::ops::{
    add_bias_rows, gelu_inplace, gemm_nn_strided, gemm_nt_strided, gemm_nt_weight, layer_norm,
    softmax_rows_inplace, WeightMatrix,
};
use crate::vit::{read_f32_tensor, read_weight_matrix};

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
enum RawActorLayer {
    Linear {
        in_features: usize,
        out_features: usize,
        weight: String,
        bias: String,
    },
    LayerNorm {
        dim: usize,
        eps: f32,
        weight: String,
        bias: String,
    },
    Gelu {},
    Silu {},
    Tanh {},
}

#[derive(Debug, Deserialize)]
pub struct IntactConfig {
    pub embed_dim: usize,
    #[serde(default = "default_num_views")]
    pub num_views: usize,
    #[serde(default = "default_feature_mode")]
    pub feature_mode: String,
    #[serde(default)]
    pub spatial_grid: usize,
    #[serde(default = "default_true")]
    pub use_projector: bool,
    pub action_emb_dim: usize,
    pub action_dim: usize,
    #[serde(default)]
    pub _intent_mode: String,
    pub act_mean: Vec<f32>,
    pub act_std: Vec<f32>,
    pub action_clip: [f32; 2],
    #[serde(default = "default_bn_eps")]
    pub projector_bn_eps: f32,
    #[serde(default = "default_gelu")]
    pub projector_act: String,
    #[serde(default = "default_silu")]
    pub action_encoder_act: String,
    #[serde(default)]
    pub contact_dim: usize,
    #[serde(default = "default_one")]
    pub chunk_steps: usize,
    #[serde(default)]
    pub num_queries: usize,
    #[serde(default)]
    pub cross_dim: usize,
    #[serde(default)]
    pub cross_heads: usize,
    #[serde(default)]
    pub head_hidden: usize,
    #[serde(default)]
    layers: Vec<RawActorLayer>,
}

fn default_one() -> usize {
    1
}

fn default_num_views() -> usize {
    1
}
fn default_feature_mode() -> String {
    "cls_projector".to_owned()
}
fn default_true() -> bool {
    true
}
fn default_bn_eps() -> f32 {
    1e-5
}
fn default_gelu() -> String {
    "gelu".to_owned()
}
fn default_silu() -> String {
    "silu".to_owned()
}

#[derive(Debug)]
enum ActorLayer {
    Linear {
        in_features: usize,
        out_features: usize,
        weight: WeightMatrix,
        bias: Box<[f32]>,
    },
    LayerNorm {
        dim: usize,
        eps: f32,
        weight: Box<[f32]>,
        bias: Box<[f32]>,
    },
    Gelu,
    Silu,
    Tanh,
}

#[derive(Debug)]
struct DenseCrossAttnHead {
    vit_dim: usize,
    cross_dim: usize,
    num_queries: usize,
    num_heads: usize,
    ffn_dim: usize,
    head_hidden: usize,
    chunk_steps: usize,
    action_dim: usize,
    contact_dim: usize,
    eps: f32,
    kv_proj_w: WeightMatrix,
    kv_proj_b: Box<[f32]>,
    view_embed: Box<[f32]>,
    query_tokens: Box<[f32]>,
    ctx_proj_w: WeightMatrix,
    ctx_proj_b: Box<[f32]>,
    q_norm_w: Box<[f32]>,
    q_norm_b: Box<[f32]>,
    kv_norm_w: Box<[f32]>,
    kv_norm_b: Box<[f32]>,
    q_proj_w: WeightMatrix,
    q_proj_b: Box<[f32]>,
    k_proj_w: WeightMatrix,
    k_proj_b: Box<[f32]>,
    v_proj_w: WeightMatrix,
    v_proj_b: Box<[f32]>,
    out_proj_w: WeightMatrix,
    out_proj_b: Box<[f32]>,
    ffn_norm_w: Box<[f32]>,
    ffn_norm_b: Box<[f32]>,
    ffn0_w: WeightMatrix,
    ffn0_b: Box<[f32]>,
    ffn2_w: WeightMatrix,
    ffn2_b: Box<[f32]>,
    head_norm_w: Box<[f32]>,
    head_norm_b: Box<[f32]>,
    head0_w: WeightMatrix,
    head0_b: Box<[f32]>,
    head2_w: WeightMatrix,
    head2_b: Box<[f32]>,
}

impl DenseCrossAttnHead {
    fn load(st: &SafeTensors<'_>, cfg: &IntactConfig) -> RtResult<Self> {
        let d = cfg.embed_dim;
        let dc = cfg.cross_dim;
        let q = cfg.num_queries;
        let h = cfg.cross_heads;
        let hh = cfg.head_hidden;
        let k_steps = cfg.chunk_steps.max(1);
        let a = cfg.action_dim;
        let cdim = cfg.contact_dim;
        if dc == 0 || q == 0 || h == 0 || !dc.is_multiple_of(h) {
            return Err(RtError::invalid(format!(
                "invalid dense_cross_attn config: cross_dim={dc} num_queries={q} cross_heads={h}"
            )));
        }
        let ffn_dim = 2 * dc;
        let ctx_in = 4 * d + cfg.action_emb_dim + cdim;
        let flat_q = q * dc;
        Ok(Self {
            vit_dim: d,
            cross_dim: dc,
            num_queries: q,
            num_heads: h,
            ffn_dim,
            head_hidden: hh,
            chunk_steps: k_steps,
            action_dim: a,
            contact_dim: cdim,
            eps: 1e-5,
            kv_proj_w: read_weight_matrix(st, "kv_proj.weight", &[dc, 2 * d])?,
            kv_proj_b: read_f32_tensor(st, "kv_proj.bias", &[dc])?,
            view_embed: read_f32_tensor(st, "view_embed", &[2, dc])?,
            query_tokens: read_f32_tensor(st, "query_tokens", &[q, dc])?,
            ctx_proj_w: read_weight_matrix(st, "ctx_proj.weight", &[dc, ctx_in])?,
            ctx_proj_b: read_f32_tensor(st, "ctx_proj.bias", &[dc])?,
            q_norm_w: read_f32_tensor(st, "q_norm.weight", &[dc])?,
            q_norm_b: read_f32_tensor(st, "q_norm.bias", &[dc])?,
            kv_norm_w: read_f32_tensor(st, "kv_norm.weight", &[dc])?,
            kv_norm_b: read_f32_tensor(st, "kv_norm.bias", &[dc])?,
            q_proj_w: read_weight_matrix(st, "q_proj.weight", &[dc, dc])?,
            q_proj_b: read_f32_tensor(st, "q_proj.bias", &[dc])?,
            k_proj_w: read_weight_matrix(st, "k_proj.weight", &[dc, dc])?,
            k_proj_b: read_f32_tensor(st, "k_proj.bias", &[dc])?,
            v_proj_w: read_weight_matrix(st, "v_proj.weight", &[dc, dc])?,
            v_proj_b: read_f32_tensor(st, "v_proj.bias", &[dc])?,
            out_proj_w: read_weight_matrix(st, "out_proj.weight", &[dc, dc])?,
            out_proj_b: read_f32_tensor(st, "out_proj.bias", &[dc])?,
            ffn_norm_w: read_f32_tensor(st, "ffn_norm.weight", &[dc])?,
            ffn_norm_b: read_f32_tensor(st, "ffn_norm.bias", &[dc])?,
            ffn0_w: read_weight_matrix(st, "ffn_0.weight", &[ffn_dim, dc])?,
            ffn0_b: read_f32_tensor(st, "ffn_0.bias", &[ffn_dim])?,
            ffn2_w: read_weight_matrix(st, "ffn_2.weight", &[dc, ffn_dim])?,
            ffn2_b: read_f32_tensor(st, "ffn_2.bias", &[dc])?,
            head_norm_w: read_f32_tensor(st, "head_norm.weight", &[flat_q])?,
            head_norm_b: read_f32_tensor(st, "head_norm.bias", &[flat_q])?,
            head0_w: read_weight_matrix(st, "head_0.weight", &[hh, flat_q])?,
            head0_b: read_f32_tensor(st, "head_0.bias", &[hh])?,
            head2_w: read_weight_matrix(st, "head_2.weight", &[k_steps * a, hh])?,
            head2_b: read_f32_tensor(st, "head_2.bias", &[k_steps * a])?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        obs_g_tokens: &[f32],
        obs_w_tokens: &[f32],
        goal_g_tokens: &[f32],
        goal_w_tokens: &[f32],
        n_prefix: usize,
        prev_emb: &[f32],
        contact_sensor: Option<&[f32]>,
    ) -> RtResult<Vec<f32>> {
        let d = self.vit_dim;
        let dc = self.cross_dim;
        let seq = obs_g_tokens.len() / d;
        if obs_w_tokens.len() != seq * d
            || goal_g_tokens.len() != seq * d
            || goal_w_tokens.len() != seq * d
            || seq <= n_prefix
        {
            return Err(RtError::invalid("dense_cross_attn token length mismatch"));
        }
        let n_patches = seq - n_prefix;
        let n_kv = 2 * n_patches;

        // 1. Build paired [obs_patch, goal_patch - obs_patch] -> (2*P, 2*D)
        let mut kv_in = vec![0.0_f32; n_kv * 2 * d];
        for (v_idx, (o_tok, g_tok)) in
            [(obs_g_tokens, goal_g_tokens), (obs_w_tokens, goal_w_tokens)]
                .iter()
                .enumerate()
        {
            for p in 0..n_patches {
                let src = (n_prefix + p) * d;
                let dst = (v_idx * n_patches + p) * (2 * d);
                for j in 0..d {
                    let ov = o_tok[src + j];
                    kv_in[dst + j] = ov;
                    kv_in[dst + d + j] = g_tok[src + j] - ov;
                }
            }
        }
        let mut kv = vec![0.0_f32; n_kv * dc];
        gemm_nt_weight(n_kv, dc, 2 * d, &kv_in, &self.kv_proj_w, &mut kv);
        add_bias_rows(&mut kv, &self.kv_proj_b, dc);
        for p in 0..n_patches {
            let r_g = p * dc;
            let r_w = (n_patches + p) * dc;
            for j in 0..dc {
                kv[r_g + j] += self.view_embed[j];
                kv[r_w + j] += self.view_embed[dc + j];
            }
        }

        // 2. Context-conditioned queries Q: (num_queries, dc)
        let mut ctx_in = Vec::with_capacity(4 * d + prev_emb.len() + self.contact_dim);
        ctx_in.extend_from_slice(&obs_g_tokens[0..d]);
        ctx_in.extend_from_slice(&obs_w_tokens[0..d]);
        for j in 0..d {
            ctx_in.push(goal_g_tokens[j] - obs_g_tokens[j]);
        }
        for j in 0..d {
            ctx_in.push(goal_w_tokens[j] - obs_w_tokens[j]);
        }
        ctx_in.extend_from_slice(prev_emb);
        if self.contact_dim > 0 {
            if let Some(cs) = contact_sensor {
                if cs.len() != self.contact_dim {
                    return Err(RtError::invalid(format!(
                        "contact_sensor len {} != expected {}",
                        cs.len(),
                        self.contact_dim
                    )));
                }
                ctx_in.extend_from_slice(cs);
            } else {
                ctx_in.extend(std::iter::repeat_n(0.0_f32, self.contact_dim));
            }
        }
        let mut ctx_emb = vec![0.0_f32; dc];
        gemm_nt_weight(1, dc, ctx_in.len(), &ctx_in, &self.ctx_proj_w, &mut ctx_emb);
        for (v, &b) in ctx_emb.iter_mut().zip(self.ctx_proj_b.iter()) {
            *v += b;
        }
        let mut q_state = self.query_tokens.to_vec();
        add_bias_rows(&mut q_state, &ctx_emb, dc);

        // 3. Multi-head Cross-Attention (Pre-LN)
        let nq = self.num_queries;
        let mut q_normed = vec![0.0_f32; nq * dc];
        let mut kv_normed = vec![0.0_f32; n_kv * dc];
        layer_norm(
            &q_state,
            &mut q_normed,
            &self.q_norm_w,
            &self.q_norm_b,
            dc,
            self.eps,
        );
        layer_norm(
            &kv,
            &mut kv_normed,
            &self.kv_norm_w,
            &self.kv_norm_b,
            dc,
            self.eps,
        );

        let mut q_mat = vec![0.0_f32; nq * dc];
        let mut k_mat = vec![0.0_f32; n_kv * dc];
        let mut v_mat = vec![0.0_f32; n_kv * dc];
        gemm_nt_weight(nq, dc, dc, &q_normed, &self.q_proj_w, &mut q_mat);
        add_bias_rows(&mut q_mat, &self.q_proj_b, dc);
        gemm_nt_weight(n_kv, dc, dc, &kv_normed, &self.k_proj_w, &mut k_mat);
        add_bias_rows(&mut k_mat, &self.k_proj_b, dc);
        gemm_nt_weight(n_kv, dc, dc, &kv_normed, &self.v_proj_w, &mut v_mat);
        add_bias_rows(&mut v_mat, &self.v_proj_b, dc);

        let dim_head = dc / self.num_heads;
        let scale = 1.0_f32 / (dim_head as f32).sqrt();
        let mut scores = vec![0.0_f32; nq * n_kv];
        let mut attn_out = vec![0.0_f32; nq * dc];
        for hd in 0..self.num_heads {
            let off = hd * dim_head;
            gemm_nt_strided(
                nq,
                n_kv,
                dim_head,
                scale,
                &q_mat[off..],
                dc,
                &k_mat[off..],
                dc,
                &mut scores,
            );
            softmax_rows_inplace(&mut scores, n_kv);
            gemm_nn_strided(
                nq,
                dim_head,
                n_kv,
                &scores,
                &v_mat[off..],
                dc,
                &mut attn_out[off..],
                dc,
            );
        }

        let mut proj = vec![0.0_f32; nq * dc];
        gemm_nt_weight(nq, dc, dc, &attn_out, &self.out_proj_w, &mut proj);
        add_bias_rows(&mut proj, &self.out_proj_b, dc);
        for (qv, &pv) in q_state.iter_mut().zip(proj.iter()) {
            *qv += pv;
        }

        // 4. Query FFN (Pre-LN + GELU + residual)
        layer_norm(
            &q_state,
            &mut q_normed,
            &self.ffn_norm_w,
            &self.ffn_norm_b,
            dc,
            self.eps,
        );
        let mut ffn_hid = vec![0.0_f32; nq * self.ffn_dim];
        gemm_nt_weight(nq, self.ffn_dim, dc, &q_normed, &self.ffn0_w, &mut ffn_hid);
        add_bias_rows(&mut ffn_hid, &self.ffn0_b, self.ffn_dim);
        gelu_inplace(&mut ffn_hid);
        gemm_nt_weight(nq, dc, self.ffn_dim, &ffn_hid, &self.ffn2_w, &mut proj);
        add_bias_rows(&mut proj, &self.ffn2_b, dc);
        for (qv, &pv) in q_state.iter_mut().zip(proj.iter()) {
            *qv += pv;
        }

        // 5. Action Chunk Head: Flatten(Q, dc) -> LN -> Linear -> SiLU -> Linear(K * A)
        let flat_q = nq * dc;
        let mut flat_norm = vec![0.0_f32; flat_q];
        layer_norm(
            &q_state,
            &mut flat_norm,
            &self.head_norm_w,
            &self.head_norm_b,
            flat_q,
            self.eps,
        );
        let mut h_out = vec![0.0_f32; self.head_hidden];
        gemm_nt_weight(
            1,
            self.head_hidden,
            flat_q,
            &flat_norm,
            &self.head0_w,
            &mut h_out,
        );
        for (v, &b) in h_out.iter_mut().zip(self.head0_b.iter()) {
            *v += b;
        }
        silu_inplace(&mut h_out);

        let out_dim = self.chunk_steps * self.action_dim;
        let mut chunk_norm = vec![0.0_f32; out_dim];
        gemm_nt_weight(
            1,
            out_dim,
            self.head_hidden,
            &h_out,
            &self.head2_w,
            &mut chunk_norm,
        );
        for (v, &b) in chunk_norm.iter_mut().zip(self.head2_b.iter()) {
            *v += b;
        }
        Ok(chunk_norm)
    }
}

#[derive(Debug)]
struct MlpProjector {
    in_dim: usize,
    hidden_dim: usize,
    out_dim: usize,
    fc1_w: WeightMatrix,
    fc1_b: Box<[f32]>,
    bn_w: Box<[f32]>,
    bn_b: Box<[f32]>,
    bn_mean: Box<[f32]>,
    bn_var: Box<[f32]>,
    bn_eps: f32,
    use_silu: bool,
    fc2_w: WeightMatrix,
    fc2_b: Box<[f32]>,
}

impl MlpProjector {
    fn load(st: &SafeTensors<'_>, embed_dim: usize, bn_eps: f32, act: &str) -> RtResult<Self> {
        let fc1_view = st
            .tensor("projector.net.0.weight")
            .map_err(|e| RtError::invalid(format!("missing projector.net.0.weight: {e}")))?;
        let shape = fc1_view.shape();
        if shape.len() != 2 || shape[1] != embed_dim {
            return Err(RtError::invalid(format!(
                "projector.net.0.weight bad shape {shape:?}, expected [H, {embed_dim}]"
            )));
        }
        let hidden_dim = shape[0];
        let fc1_w = read_weight_matrix(st, "projector.net.0.weight", &[hidden_dim, embed_dim])?;
        let fc1_b = read_f32_tensor(st, "projector.net.0.bias", &[hidden_dim])?;
        let bn_w = read_f32_tensor(st, "projector.net.1.weight", &[hidden_dim])?;
        let bn_b = read_f32_tensor(st, "projector.net.1.bias", &[hidden_dim])?;
        let bn_mean = read_f32_tensor(st, "projector.net.1.running_mean", &[hidden_dim])?;
        let bn_var = read_f32_tensor(st, "projector.net.1.running_var", &[hidden_dim])?;
        let fc2_w = read_weight_matrix(st, "projector.net.3.weight", &[embed_dim, hidden_dim])?;
        let fc2_b = read_f32_tensor(st, "projector.net.3.bias", &[embed_dim])?;
        Ok(Self {
            in_dim: embed_dim,
            hidden_dim,
            out_dim: embed_dim,
            fc1_w,
            fc1_b,
            bn_w,
            bn_b,
            bn_mean,
            bn_var,
            bn_eps,
            use_silu: act == "silu",
            fc2_w,
            fc2_b,
        })
    }

    fn forward(&self, x: &[f32]) -> Vec<f32> {
        let mut h = vec![0.0_f32; self.hidden_dim];
        gemm_nt_weight(1, self.hidden_dim, self.in_dim, x, &self.fc1_w, &mut h);
        for (i, slot) in h.iter_mut().enumerate().take(self.hidden_dim) {
            let v = *slot + self.fc1_b[i];
            let norm = (f64::from(v) - f64::from(self.bn_mean[i]))
                / (f64::from(self.bn_var[i]) + f64::from(self.bn_eps)).sqrt();
            *slot = (norm * f64::from(self.bn_w[i]) + f64::from(self.bn_b[i])) as f32;
        }
        if self.use_silu {
            silu_inplace(&mut h);
        } else {
            gelu_inplace(&mut h);
        }
        let mut out = vec![0.0_f32; self.out_dim];
        gemm_nt_weight(1, self.out_dim, self.hidden_dim, &h, &self.fc2_w, &mut out);
        for (o, &b) in out.iter_mut().zip(self.fc2_b.iter()) {
            *o += b;
        }
        out
    }
}

#[derive(Debug)]
struct ActionEncoder {
    action_dim: usize,
    embed_dim: usize,
    fc1_w: WeightMatrix,
    fc1_b: Box<[f32]>,
    fc2_w: WeightMatrix,
    fc2_b: Box<[f32]>,
    use_gelu: bool,
}

impl ActionEncoder {
    fn load(
        st: &SafeTensors<'_>,
        action_dim: usize,
        embed_dim: usize,
        act: &str,
    ) -> RtResult<Self> {
        let fc1_w =
            read_weight_matrix(st, "action_encoder.net.0.weight", &[embed_dim, action_dim])?;
        let fc1_b = read_f32_tensor(st, "action_encoder.net.0.bias", &[embed_dim])?;
        let fc2_w = read_weight_matrix(st, "action_encoder.net.2.weight", &[embed_dim, embed_dim])?;
        let fc2_b = read_f32_tensor(st, "action_encoder.net.2.bias", &[embed_dim])?;
        Ok(Self {
            action_dim,
            embed_dim,
            fc1_w,
            fc1_b,
            fc2_w,
            fc2_b,
            use_gelu: act == "gelu",
        })
    }

    fn forward(&self, act_norm: &[f32]) -> Vec<f32> {
        let mut h = vec![0.0_f32; self.embed_dim];
        gemm_nt_weight(
            1,
            self.embed_dim,
            self.action_dim,
            act_norm,
            &self.fc1_w,
            &mut h,
        );
        for (v, &b) in h.iter_mut().zip(self.fc1_b.iter()) {
            *v += b;
        }
        if self.use_gelu {
            gelu_inplace(&mut h);
        } else {
            silu_inplace(&mut h);
        }
        let mut out = vec![0.0_f32; self.embed_dim];
        gemm_nt_weight(1, self.embed_dim, self.embed_dim, &h, &self.fc2_w, &mut out);
        for (v, &b) in out.iter_mut().zip(self.fc2_b.iter()) {
            *v += b;
        }
        out
    }
}

/// Output of `act_dense`: `(step0_mean_norm, step0_raw_clipped, full_chunk_raw)`.
pub type DenseActionOut = (Vec<f32>, Vec<f32>, Vec<Vec<f32>>);

/// Complete Pure-Rust `INTACT` (v1 MLP or v2 Dense Cross-Attention Chunking) 6-DoF direct actor.
#[derive(Debug)]
pub struct IntactActor {
    pub config: IntactConfig,
    projector: Option<MlpProjector>,
    action_encoder: ActionEncoder,
    layers: Vec<ActorLayer>,
    cross_attn: Option<DenseCrossAttnHead>,
    pub actor_file_bytes: u64,
}

impl IntactActor {
    /// Load `projector` + `action_encoder` from `model.safetensors` / `intact_actor.safetensors`
    /// and actor weights from `intact_actor.safetensors` + `intact_config.json`.
    pub fn load_dir(dir: &Path) -> RtResult<Self> {
        let cfg_text = fs::read_to_string(dir.join("intact_config.json"))?;
        let config: IntactConfig = serde_json::from_str(&cfg_text)?;
        if config.act_mean.len() != config.action_dim || config.act_std.len() != config.action_dim {
            return Err(RtError::invalid(
                "intact_config act_mean/act_std length mismatch with action_dim",
            ));
        }

        let model_bytes = fs::read(dir.join("model.safetensors"))?;
        let model_st = SafeTensors::deserialize(&model_bytes)?;
        let actor_bytes = fs::read(dir.join("intact_actor.safetensors"))?;
        let actor_file_bytes = actor_bytes.len() as u64;
        let actor_st = SafeTensors::deserialize(&actor_bytes)?;

        let is_cross = config.feature_mode == "dense_cross_attn";
        let projector = if config.use_projector && !is_cross {
            let per_view_dim = config.embed_dim / config.num_views.max(1);
            Some(MlpProjector::load(
                &model_st,
                per_view_dim,
                config.projector_bn_eps,
                &config.projector_act,
            )?)
        } else {
            None
        };
        let action_encoder = if actor_st.tensor("action_encoder.net.0.weight").is_ok() {
            ActionEncoder::load(
                &actor_st,
                config.action_dim,
                config.action_emb_dim,
                &config.action_encoder_act,
            )?
        } else {
            ActionEncoder::load(
                &model_st,
                config.action_dim,
                config.action_emb_dim,
                &config.action_encoder_act,
            )?
        };

        let (layers, cross_attn) = if is_cross {
            (
                Vec::new(),
                Some(DenseCrossAttnHead::load(&actor_st, &config)?),
            )
        } else {
            let mut layers = Vec::with_capacity(config.layers.len());
            for raw in &config.layers {
                match raw {
                    RawActorLayer::Linear {
                        in_features,
                        out_features,
                        weight,
                        bias,
                    } => {
                        let w =
                            read_weight_matrix(&actor_st, weight, &[*out_features, *in_features])?;
                        let b = read_f32_tensor(&actor_st, bias, &[*out_features])?;
                        layers.push(ActorLayer::Linear {
                            in_features: *in_features,
                            out_features: *out_features,
                            weight: w,
                            bias: b,
                        });
                    }
                    RawActorLayer::LayerNorm {
                        dim,
                        eps,
                        weight,
                        bias,
                    } => {
                        let w = read_f32_tensor(&actor_st, weight, &[*dim])?;
                        let b = read_f32_tensor(&actor_st, bias, &[*dim])?;
                        layers.push(ActorLayer::LayerNorm {
                            dim: *dim,
                            eps: *eps,
                            weight: w,
                            bias: b,
                        });
                    }
                    RawActorLayer::Gelu {} => layers.push(ActorLayer::Gelu),
                    RawActorLayer::Silu {} => layers.push(ActorLayer::Silu),
                    RawActorLayer::Tanh {} => layers.push(ActorLayer::Tanh),
                }
            }
            (layers, None)
        };

        Ok(Self {
            config,
            projector,
            action_encoder,
            layers,
            cross_attn,
            actor_file_bytes,
        })
    }

    /// Whether this actor uses `dense_cross_attn` over full global+wrist patch sequences.
    #[must_use]
    pub fn is_dense_cross_attn(&self) -> bool {
        self.cross_attn.is_some()
    }

    /// Whether this actor expects spatial grid tokens (`[CLS, Q_00..Q_{g-1,g-1}]`) instead of projector CLS.
    #[must_use]
    pub fn is_spatial(&self) -> bool {
        self.config.spatial_grid > 0 || self.config.feature_mode.starts_with("spatial")
    }

    /// Project a raw ViT CLS embedding into the world model's latent space `z`.
    #[must_use]
    pub fn project_cls(&self, cls: &[f32]) -> Vec<f32> {
        match &self.projector {
            Some(p) => p.forward(cls),
            None => cls.to_vec(),
        }
    }

    /// Project a dual-view `(global, wrist)` CLS pair and concatenate `[z_g, z_w]`.
    #[must_use]
    pub fn project_dual(&self, cls_g: &[f32], cls_w: &[f32]) -> Vec<f32> {
        let mut z = self.project_cls(cls_g);
        z.extend(self.project_cls(cls_w));
        z
    }

    /// Compute `(action_mean_norm, action_raw_clipped)` from `(z_obs, z_goal, prev_action_raw)`.
    pub fn act(
        &self,
        z_obs: &[f32],
        z_goal: &[f32],
        prev_action_raw: &[f32],
    ) -> RtResult<(Vec<f32>, Vec<f32>)> {
        let d = self.config.embed_dim;
        let a = self.config.action_dim;
        if z_obs.len() != d || z_goal.len() != d || prev_action_raw.len() != a {
            return Err(RtError::invalid(format!(
                "intact act dim mismatch: z_obs={} z_goal={} prev_act={}",
                z_obs.len(),
                z_goal.len(),
                prev_action_raw.len()
            )));
        }

        let mut prev_norm = vec![0.0_f32; a];
        for i in 0..a {
            prev_norm[i] = (prev_action_raw[i] - self.config.act_mean[i]) / self.config.act_std[i];
        }
        let prev_emb = self.action_encoder.forward(&prev_norm);

        // Four-slot INTACT input: [z_obs, intent, z_obs * intent, A(a_{t-1})]
        let mut cur = Vec::with_capacity(3 * d + self.config.action_emb_dim);
        cur.extend_from_slice(z_obs);
        for i in 0..d {
            cur.push(z_goal[i] - z_obs[i]);
        }
        for i in 0..d {
            cur.push(z_obs[i] * (z_goal[i] - z_obs[i]));
        }
        cur.extend_from_slice(&prev_emb);

        for layer in &self.layers {
            match layer {
                ActorLayer::Linear {
                    in_features,
                    out_features,
                    weight,
                    bias,
                } => {
                    let mut next = vec![0.0_f32; *out_features];
                    gemm_nt_weight(1, *out_features, *in_features, &cur, weight, &mut next);
                    for (v, &b) in next.iter_mut().zip(bias.iter()) {
                        *v += b;
                    }
                    cur = next;
                }
                ActorLayer::LayerNorm {
                    dim,
                    eps,
                    weight,
                    bias,
                } => {
                    let mut next = vec![0.0_f32; *dim];
                    layer_norm(&cur, &mut next, weight, bias, *dim, *eps);
                    cur = next;
                }
                ActorLayer::Gelu => gelu_inplace(&mut cur),
                ActorLayer::Silu => silu_inplace(&mut cur),
                ActorLayer::Tanh => {
                    for v in &mut cur {
                        *v = v.tanh();
                    }
                }
            }
        }

        if cur.len() < 2 * a {
            return Err(RtError::invalid(format!(
                "intact output len {} < 2 * action_dim ({})",
                cur.len(),
                2 * a
            )));
        }
        let mean_norm = cur[0..a].to_vec();
        let lo = self.config.action_clip[0];
        let hi = self.config.action_clip[1];
        let mut raw = vec![0.0_f32; a];
        for i in 0..a {
            raw[i] =
                (mean_norm[i] * self.config.act_std[i] + self.config.act_mean[i]).clamp(lo, hi);
        }
        Ok((mean_norm, raw))
    }

    /// Execute `dense_cross_attn` INTACT-v2 over full `(seq, D)` Global & Wrist tokens, returning
    /// `(step0_mean_norm, step0_raw_clipped, full_chunk_raw)`.
    #[allow(clippy::too_many_arguments)]
    pub fn act_dense(
        &self,
        obs_g_tokens: &[f32],
        obs_w_tokens: &[f32],
        goal_g_tokens: &[f32],
        goal_w_tokens: &[f32],
        n_prefix: usize,
        prev_action_raw: &[f32],
        contact_sensor: Option<&[f32]>,
    ) -> RtResult<DenseActionOut> {
        let head = self
            .cross_attn
            .as_ref()
            .ok_or_else(|| RtError::invalid("act_dense requires feature_mode=dense_cross_attn"))?;
        let a = self.config.action_dim;
        if prev_action_raw.len() != a {
            return Err(RtError::invalid(format!(
                "prev_action_raw len {} != action_dim {a}",
                prev_action_raw.len()
            )));
        }
        let mut prev_norm = vec![0.0_f32; a];
        for i in 0..a {
            prev_norm[i] = (prev_action_raw[i] - self.config.act_mean[i]) / self.config.act_std[i];
        }
        let prev_emb = self.action_encoder.forward(&prev_norm);

        let chunk_norm = head.forward(
            obs_g_tokens,
            obs_w_tokens,
            goal_g_tokens,
            goal_w_tokens,
            n_prefix,
            &prev_emb,
            contact_sensor,
        )?;
        let lo = self.config.action_clip[0];
        let hi = self.config.action_clip[1];
        let k_steps = head.chunk_steps;
        let mut chunk_raw = Vec::with_capacity(k_steps);
        for k in 0..k_steps {
            let mut step = vec![0.0_f32; a];
            for i in 0..a {
                step[i] = (chunk_norm[k * a + i] * self.config.act_std[i]
                    + self.config.act_mean[i])
                    .clamp(lo, hi);
            }
            chunk_raw.push(step);
        }
        let step0_norm = chunk_norm[0..a].to_vec();
        let step0_raw = chunk_raw[0].clone();
        Ok((step0_norm, step0_raw, chunk_raw))
    }
}

fn silu_inplace(buf: &mut [f32]) {
    for v in buf.iter_mut() {
        let x = f64::from(*v);
        *v = (x / (1.0 + (-x).exp())) as f32;
    }
}

/// Zero-dependency RFC 4648 Base64 decoder.
pub fn base64_decode(s: &str) -> RtResult<Vec<u8>> {
    fn val(b: u8) -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }
    let bytes: Vec<u8> = s.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if !bytes.len().is_multiple_of(4) {
        return Err(RtError::invalid("base64 length not divisible by 4"));
    }
    let mut out = Vec::with_capacity((bytes.len() / 4) * 3);
    for chunk in bytes.as_chunks::<4>().0 {
        let a = val(chunk[0]).ok_or_else(|| RtError::invalid("invalid base64 byte 0"))?;
        let b = val(chunk[1]).ok_or_else(|| RtError::invalid("invalid base64 byte 1"))?;
        out.push((a << 2) | (b >> 4));
        if chunk[2] != b'=' {
            let c = val(chunk[2]).ok_or_else(|| RtError::invalid("invalid base64 byte 2"))?;
            out.push((b << 4) | (c >> 2));
            if chunk[3] != b'=' {
                let d = val(chunk[3]).ok_or_else(|| RtError::invalid("invalid base64 byte 3"))?;
                out.push((c << 6) | d);
            }
        }
    }
    Ok(out)
}
