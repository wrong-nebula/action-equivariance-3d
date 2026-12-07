//! Pure-Rust CleanJepa `v0.3.1` `INTACT` 6-DoF Direct Controller (`MLPProjector` +
//! `ActionEmbedder` + dynamic `IntentActionActor`) and zero-dependency Base64 decoder.

use std::fs;
use std::path::Path;

use safetensors::SafeTensors;
use serde::Deserialize;

use crate::error::{RtError, RtResult};
use crate::ops::{gelu_inplace, gemm_nt, layer_norm};
use crate::vit::read_f32_tensor;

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
    layers: Vec<RawActorLayer>,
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
        weight: Box<[f32]>,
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
struct MlpProjector {
    in_dim: usize,
    hidden_dim: usize,
    out_dim: usize,
    fc1_w: Box<[f32]>,
    fc1_b: Box<[f32]>,
    bn_w: Box<[f32]>,
    bn_b: Box<[f32]>,
    bn_mean: Box<[f32]>,
    bn_var: Box<[f32]>,
    bn_eps: f32,
    use_silu: bool,
    fc2_w: Box<[f32]>,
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
        let fc1_w = read_f32_tensor(st, "projector.net.0.weight", &[hidden_dim, embed_dim])?;
        let fc1_b = read_f32_tensor(st, "projector.net.0.bias", &[hidden_dim])?;
        let bn_w = read_f32_tensor(st, "projector.net.1.weight", &[hidden_dim])?;
        let bn_b = read_f32_tensor(st, "projector.net.1.bias", &[hidden_dim])?;
        let bn_mean = read_f32_tensor(st, "projector.net.1.running_mean", &[hidden_dim])?;
        let bn_var = read_f32_tensor(st, "projector.net.1.running_var", &[hidden_dim])?;
        let fc2_w = read_f32_tensor(st, "projector.net.3.weight", &[embed_dim, hidden_dim])?;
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
        gemm_nt(1, self.hidden_dim, self.in_dim, x, &self.fc1_w, &mut h);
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
        gemm_nt(1, self.out_dim, self.hidden_dim, &h, &self.fc2_w, &mut out);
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
    fc1_w: Box<[f32]>,
    fc1_b: Box<[f32]>,
    fc2_w: Box<[f32]>,
    fc2_b: Box<[f32]>,
    use_gelu: bool,
}

impl ActionEncoder {
    fn load(st: &SafeTensors<'_>, action_dim: usize, embed_dim: usize, act: &str) -> RtResult<Self> {
        let fc1_w = read_f32_tensor(st, "action_encoder.net.0.weight", &[embed_dim, action_dim])?;
        let fc1_b = read_f32_tensor(st, "action_encoder.net.0.bias", &[embed_dim])?;
        let fc2_w = read_f32_tensor(st, "action_encoder.net.2.weight", &[embed_dim, embed_dim])?;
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
        gemm_nt(1, self.embed_dim, self.action_dim, act_norm, &self.fc1_w, &mut h);
        for (v, &b) in h.iter_mut().zip(self.fc1_b.iter()) {
            *v += b;
        }
        if self.use_gelu {
            gelu_inplace(&mut h);
        } else {
            silu_inplace(&mut h);
        }
        let mut out = vec![0.0_f32; self.embed_dim];
        gemm_nt(1, self.embed_dim, self.embed_dim, &h, &self.fc2_w, &mut out);
        for (v, &b) in out.iter_mut().zip(self.fc2_b.iter()) {
            *v += b;
        }
        out
    }
}

/// Complete Pure-Rust `INTACT` 6-DoF direct actor (projector + action_encoder + dynamic MLP).
#[derive(Debug)]
pub struct IntactActor {
    pub config: IntactConfig,
    projector: Option<MlpProjector>,
    action_encoder: ActionEncoder,
    layers: Vec<ActorLayer>,
    pub actor_file_bytes: u64,
}

impl IntactActor {
    /// Load `projector` + `action_encoder` from `model.safetensors` and dynamic actor layers
    /// from `intact_actor.safetensors` + `intact_config.json`.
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
        let projector = if config.use_projector {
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
        let action_encoder = ActionEncoder::load(
            &model_st,
            config.action_dim,
            config.action_emb_dim,
            &config.action_encoder_act,
        )?;

        let actor_bytes = fs::read(dir.join("intact_actor.safetensors"))?;
        let actor_file_bytes = actor_bytes.len() as u64;
        let actor_st = SafeTensors::deserialize(&actor_bytes)?;

        let mut layers = Vec::with_capacity(config.layers.len());
        for raw in &config.layers {
            match raw {
                RawActorLayer::Linear {
                    in_features,
                    out_features,
                    weight,
                    bias,
                } => {
                    let w = read_f32_tensor(&actor_st, weight, &[*out_features, *in_features])?;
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

        Ok(Self {
            config,
            projector,
            action_encoder,
            layers,
            actor_file_bytes,
        })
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
                    gemm_nt(1, *out_features, *in_features, &cur, weight, &mut next);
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
            raw[i] = (mean_norm[i] * self.config.act_std[i] + self.config.act_mean[i]).clamp(lo, hi);
        }
        Ok((mean_norm, raw))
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
