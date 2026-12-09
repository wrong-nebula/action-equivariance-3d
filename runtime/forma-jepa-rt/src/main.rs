//! `forma-jepa-rt` — Zero-Python Pure-Rust ViT Inference CLI for CleanJepa v0.3.1 Safetensors.
//!
//! Subcommands:
//!   - `verify --model <dir> --inputs <bin> --ref <pytorch_reference.json> [--out <json>]`
//!   - `screen --model <dir> --mesh <path.glb|stl> --forma-jepa <bin> [--scale-mm 62] [--orientation upright_0|all]`
//!   - `bench --model <dir> [--iters 20] [--warmup 5]`

mod conv_wm;
mod error;
mod intact;
mod ops;
mod vit;

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::conv_wm::{ConvWorldModel, WeightsPrecision};
use crate::error::{RtError, RtResult};
use crate::intact::{base64_decode, IntactActor};
use crate::ops::{f32_to_f16, interleave_rgbd, quantize_f32_rowwise_i8};
use crate::vit::FormaJepaModel;

/// RAII cleanup guard for temporary scratch directories.
struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn create(prefix: &str) -> RtResult<Self> {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let pid = std::process::id();
        let path = env::temp_dir().join(format!("{prefix}_{pid}_{nanos}"));
        fs::create_dir_all(&path)?;
        Ok(Self { path })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

#[derive(Debug, Deserialize)]
struct PyTorchRef {
    model_name: String,
    num_samples: usize,
    views_per_sample: usize,
    img_size: usize,
    #[serde(default)]
    pytorch_cpu_steady_median_ms: Option<f64>,
    samples: Vec<PyTorchRefSample>,
}

#[derive(Debug, Deserialize)]
struct PyTorchRefSample {
    id: String,
    #[serde(default)]
    exact_printable: Option<bool>,
    #[serde(default)]
    exact_audit_ms: Option<f64>,
    #[serde(default)]
    pytorch_cpu_ms: Option<f64>,
    cls_tokens: Vec<Vec<f32>>,
    pooled_pmm: Vec<f32>,
    #[serde(default)]
    probs: Option<BTreeMap<String, f32>>,
    #[serde(default)]
    verdict: Option<String>,
}

#[derive(Debug, Serialize)]
struct VerifySampleReport {
    id: String,
    rust_cpu_ms: f64,
    pytorch_cpu_ms: Option<f64>,
    cls_max_abs_err: f64,
    cls_cos_sim: f64,
    pmm_max_abs_err: f64,
    pmm_cos_sim: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    prob_max_abs_err: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    rust_probs: Option<BTreeMap<String, f32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pytorch_probs: Option<BTreeMap<String, f32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    rust_verdict: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pytorch_verdict: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    verdict_match: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    exact_printable: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    exact_audit_ms: Option<f64>,
}

#[derive(Debug, Serialize)]
struct VerifySummaryReport {
    model_name: String,
    num_samples: usize,
    views_per_sample: usize,
    total_frames: usize,
    model_load_ms: f64,
    cls_max_abs_err: f64,
    cls_min_cos_sim: f64,
    pmm_max_abs_err: f64,
    pmm_min_cos_sim: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    prob_max_abs_err: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    prob_mean_abs_err: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    verdict_agreement_pct: Option<f64>,
    rust_cpu_median_ms: f64,
    pytorch_cpu_steady_median_ms: Option<f64>,
    parity_passed: bool,
    samples: Vec<VerifySampleReport>,
}

#[derive(Debug, Deserialize)]
struct AuditManifest {
    num_configs: usize,
    entries: Vec<AuditManifestEntry>,
}

#[derive(Debug, Deserialize)]
struct AuditManifestEntry {
    filename: String,
    orientation: String,
    scale_mm: f64,
    printable: bool,
    audit_ms: f64,
}

#[derive(Debug, Serialize)]
struct OrientationScreenResult {
    orientation: String,
    scale_mm: f64,
    probs: BTreeMap<String, f32>,
    verdict: String,
    neural_inference_ms: f64,
    exact_printable_ref: bool,
    exact_audit_ms_ref: f64,
}

#[derive(Debug, Serialize)]
struct ScreenOutput {
    zero_python: bool,
    model_name: String,
    mesh: String,
    orientation: String,
    scale_mm: f64,
    probs: BTreeMap<String, f32>,
    verdict: String,
    model_load_ms: f64,
    render_subproc_ms: f64,
    neural_inference_ms: f64,
    total_ms: f64,
    all_orientations: Vec<OrientationScreenResult>,
}

#[derive(Debug, Serialize)]
struct BenchOutput {
    model_name: String,
    format: String,
    img_size: usize,
    patch_size: usize,
    embed_dim: usize,
    depth: usize,
    num_heads: usize,
    num_views: usize,
    has_probes: bool,
    encoder_params: usize,
    binary_bytes: u64,
    binary_mb: f64,
    model_safetensors_bytes: u64,
    model_safetensors_mb: f64,
    probes_safetensors_bytes: u64,
    encoder_fp32_equiv_mb: f64,
    cold_load_ms: f64,
    iters: usize,
    warmup: usize,
    rayon_threads: usize,
    steady_median_ms: f64,
    steady_mean_ms: f64,
    steady_p95_ms: f64,
    steady_min_ms: f64,
    throughput_parts_per_sec: f64,
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let denom = (na * nb).sqrt();
    if denom == 0.0 {
        0.0
    } else {
        dot / denom
    }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (f64::from(x) - f64::from(y)).abs())
        .fold(0.0_f64, f64::max)
}

fn median_f64(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut s = values.to_vec();
    s.sort_by(f64::total_cmp);
    let mid = s.len() / 2;
    if s.len().is_multiple_of(2) {
        0.5 * (s[mid - 1] + s[mid])
    } else {
        s[mid]
    }
}

fn percentile_f64(values: &[f64], p: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut s = values.to_vec();
    s.sort_by(f64::total_cmp);
    let idx = ((p / 100.0) * ((s.len() - 1) as f64)).round() as usize;
    s[idx.min(s.len() - 1)]
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

fn cmd_verify(args: &[String]) -> RtResult<()> {
    let mut model_dir: Option<PathBuf> = None;
    let mut inputs_path: Option<PathBuf> = None;
    let mut ref_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                i += 1;
                model_dir = args.get(i).map(PathBuf::from);
            }
            "--inputs" => {
                i += 1;
                inputs_path = args.get(i).map(PathBuf::from);
            }
            "--ref" => {
                i += 1;
                ref_path = args.get(i).map(PathBuf::from);
            }
            "--out" => {
                i += 1;
                out_path = args.get(i).map(PathBuf::from);
            }
            other => return Err(RtError::invalid(format!("unknown verify flag: {other}"))),
        }
        i += 1;
    }

    let model_dir = model_dir.ok_or_else(|| RtError::invalid("verify requires --model <dir>"))?;
    let inputs_path =
        inputs_path.ok_or_else(|| RtError::invalid("verify requires --inputs <bin>"))?;
    let ref_path = ref_path
        .ok_or_else(|| RtError::invalid("verify requires --ref <pytorch_reference.json>"))?;

    let t_load = Instant::now();
    let model = FormaJepaModel::load_dir(&model_dir)?;
    let model_load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    let pt_ref: PyTorchRef = serde_json::from_str(&fs::read_to_string(&ref_path)?)?;
    let raw_inputs = fs::read(&inputs_path)?;
    if pt_ref.img_size != model.config.img_size {
        return Err(RtError::invalid(format!(
            "reference img_size {} != model img_size {}",
            pt_ref.img_size, model.config.img_size
        )));
    }
    let sample_bytes = pt_ref.views_per_sample * model.config.frame_bytes();
    if raw_inputs.len() != pt_ref.num_samples * sample_bytes {
        return Err(RtError::invalid(format!(
            "inputs byte len {} != {} samples * {} bytes",
            raw_inputs.len(),
            pt_ref.num_samples,
            sample_bytes
        )));
    }

    // Warmup one forward pass so timing reflects steady-state CPU latency.
    let _ = model.encode_multiview_pmm(&raw_inputs[0..sample_bytes], pt_ref.views_per_sample)?;

    let mut cls_max_err = 0.0_f64;
    let mut cls_min_cos = 1.0_f64;
    let mut pmm_max_err = 0.0_f64;
    let mut pmm_min_cos = 1.0_f64;
    let mut prob_max_err = 0.0_f64;
    let mut prob_abs_sum = 0.0_f64;
    let mut prob_count = 0usize;
    let mut verdict_matches = 0usize;
    let mut verdict_total = 0usize;
    let mut rust_times = Vec::with_capacity(pt_ref.num_samples);
    let mut sample_reports = Vec::with_capacity(pt_ref.num_samples);

    for (idx, ref_s) in pt_ref.samples.iter().enumerate() {
        let slice = &raw_inputs[idx * sample_bytes..(idx + 1) * sample_bytes];
        let t0 = Instant::now();
        let emb = model.encode_multiview_pmm(slice, pt_ref.views_per_sample)?;
        let pred = if model.probes.is_some() && ref_s.probs.is_some() {
            Some(model.predict_dfm_probes(&emb.pooled_pmm)?)
        } else {
            None
        };
        let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
        rust_times.push(dt_ms);

        // Flatten CLS tokens across views for parity check.
        let mut rust_cls_flat = Vec::with_capacity(emb.cls_per_view.len() * model.config.embed_dim);
        for v in &emb.cls_per_view {
            rust_cls_flat.extend_from_slice(v);
        }
        let mut pt_cls_flat = Vec::with_capacity(rust_cls_flat.len());
        for v in &ref_s.cls_tokens {
            pt_cls_flat.extend_from_slice(v);
        }

        let s_cls_err = max_abs_diff(&rust_cls_flat, &pt_cls_flat);
        let s_cls_cos = cosine_sim(&rust_cls_flat, &pt_cls_flat);
        let s_pmm_err = max_abs_diff(&emb.pooled_pmm, &ref_s.pooled_pmm);
        let s_pmm_cos = cosine_sim(&emb.pooled_pmm, &ref_s.pooled_pmm);

        cls_max_err = cls_max_err.max(s_cls_err);
        cls_min_cos = cls_min_cos.min(s_cls_cos);
        pmm_max_err = pmm_max_err.max(s_pmm_err);
        pmm_min_cos = pmm_min_cos.min(s_pmm_cos);

        let (s_prob_err, rust_probs, rust_verdict, v_match) =
            if let (Some(pr), Some(ref_probs)) = (pred, &ref_s.probs) {
                let mut pe = 0.0_f64;
                for (k, &pt_p) in ref_probs {
                    let rs_p = pr.probs.get(k).copied().unwrap_or(f32::NAN);
                    let d = (f64::from(rs_p) - f64::from(pt_p)).abs();
                    pe = pe.max(d);
                    prob_abs_sum += d;
                    prob_count += 1;
                }
                prob_max_err = prob_max_err.max(pe);
                let vm = ref_s.verdict.as_deref().map(|pv| pv == pr.verdict);
                if let Some(m) = vm {
                    verdict_total += 1;
                    if m {
                        verdict_matches += 1;
                    }
                }
                (Some(pe), Some(pr.probs), Some(pr.verdict.to_owned()), vm)
            } else {
                (None, None, None, None)
            };

        sample_reports.push(VerifySampleReport {
            id: ref_s.id.clone(),
            rust_cpu_ms: round3(dt_ms),
            pytorch_cpu_ms: ref_s.pytorch_cpu_ms,
            cls_max_abs_err: s_cls_err,
            cls_cos_sim: s_cls_cos,
            pmm_max_abs_err: s_pmm_err,
            pmm_cos_sim: s_pmm_cos,
            prob_max_abs_err: s_prob_err,
            rust_probs,
            pytorch_probs: ref_s.probs.clone(),
            rust_verdict,
            pytorch_verdict: ref_s.verdict.clone(),
            verdict_match: v_match,
            exact_printable: ref_s.exact_printable,
            exact_audit_ms: ref_s.exact_audit_ms,
        });
    }

    let has_probs = prob_count > 0;
    let verdict_pct = if verdict_total > 0 {
        Some(100.0 * (verdict_matches as f64) / (verdict_total as f64))
    } else {
        None
    };

    let parity_passed = cls_max_err < 1e-4
        && pmm_max_err < 1e-4
        && cls_min_cos > 0.999_999
        && pmm_min_cos > 0.999_999
        && (!has_probs || prob_max_err < 1e-4)
        && verdict_pct.is_none_or(|p| (p - 100.0).abs() < 1e-9);

    let report = VerifySummaryReport {
        model_name: pt_ref.model_name,
        num_samples: pt_ref.num_samples,
        views_per_sample: pt_ref.views_per_sample,
        total_frames: pt_ref.num_samples * pt_ref.views_per_sample,
        model_load_ms: round3(model_load_ms),
        cls_max_abs_err: cls_max_err,
        cls_min_cos_sim: cls_min_cos,
        pmm_max_abs_err: pmm_max_err,
        pmm_min_cos_sim: pmm_min_cos,
        prob_max_abs_err: has_probs.then_some(prob_max_err),
        prob_mean_abs_err: has_probs.then_some(prob_abs_sum / (prob_count as f64)),
        verdict_agreement_pct: verdict_pct,
        rust_cpu_median_ms: round3(median_f64(&rust_times)),
        pytorch_cpu_steady_median_ms: pt_ref.pytorch_cpu_steady_median_ms,
        parity_passed,
        samples: sample_reports,
    };

    let json = serde_json::to_string_pretty(&report)?;
    if let Some(p) = out_path {
        fs::write(p, format!("{json}\n"))?;
    }
    println!("{json}");

    if !parity_passed {
        return Err(RtError::invalid(format!(
            "numerical parity check failed: cls_max_err={cls_max_err:.3e}, pmm_max_err={pmm_max_err:.3e}, cls_min_cos={cls_min_cos:.9}, prob_max_err={prob_max_err:.3e}"
        )));
    }
    Ok(())
}

fn cmd_screen(args: &[String]) -> RtResult<()> {
    let mut model_dir: Option<PathBuf> = None;
    let mut mesh_path: Option<PathBuf> = None;
    let mut forma_jepa_bin: Option<PathBuf> = None;
    let mut scale_mm: f64 = 62.0;
    let mut target_orientation = "upright_0".to_owned();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                i += 1;
                model_dir = args.get(i).map(PathBuf::from);
            }
            "--mesh" => {
                i += 1;
                mesh_path = args.get(i).map(PathBuf::from);
            }
            "--forma-jepa" => {
                i += 1;
                forma_jepa_bin = args.get(i).map(PathBuf::from);
            }
            "--scale-mm" => {
                i += 1;
                let s = args
                    .get(i)
                    .ok_or_else(|| RtError::invalid("--scale-mm requires a numeric value"))?;
                scale_mm = s
                    .parse::<f64>()
                    .map_err(|_| RtError::invalid(format!("invalid --scale-mm '{s}'")))?;
            }
            "--orientation" => {
                i += 1;
                target_orientation = args
                    .get(i)
                    .ok_or_else(|| RtError::invalid("--orientation requires a value"))?
                    .clone();
            }
            other => return Err(RtError::invalid(format!("unknown screen flag: {other}"))),
        }
        i += 1;
    }

    let model_dir = model_dir.ok_or_else(|| RtError::invalid("screen requires --model <dir>"))?;
    let mesh_path =
        mesh_path.ok_or_else(|| RtError::invalid("screen requires --mesh <path.glb|stl>"))?;
    let forma_jepa_bin =
        forma_jepa_bin.ok_or_else(|| RtError::invalid("screen requires --forma-jepa <bin>"))?;

    let abs_mesh = fs::canonicalize(&mesh_path)?;
    let mesh_name = abs_mesh
        .file_name()
        .ok_or_else(|| RtError::invalid("mesh path has no filename"))?
        .to_os_string();

    let t_total = Instant::now();
    let t_load = Instant::now();
    let model = FormaJepaModel::load_dir(&model_dir)?;
    let model_load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    if model.probes.is_none() {
        return Err(RtError::invalid(
            "screen requires a model bundle with probes.safetensors",
        ));
    }

    let tmp = TempDirGuard::create("forma_jepa_rt_screen")?;
    let in_dir = tmp.path().join("in");
    let out_dir = tmp.path().join("out");
    fs::create_dir_all(&in_dir)?;
    symlink(&abs_mesh, in_dir.join(&mesh_name))?;

    let t_render = Instant::now();
    let status = Command::new(&forma_jepa_bin)
        .args([
            "audit-meshes-v2",
            "--mesh-dir",
            in_dir
                .to_str()
                .ok_or_else(|| RtError::invalid("non-utf8 temp input path"))?,
            "--size",
            &model.config.img_size.to_string(),
            "--orient-set",
            "4",
            "--scales",
            &format!("{scale_mm}"),
            "--slice-mode",
            "tomo12",
            "--out",
            out_dir
                .to_str()
                .ok_or_else(|| RtError::invalid("non-utf8 temp output path"))?,
        ])
        .output()?;
    let render_subproc_ms = t_render.elapsed().as_secs_f64() * 1000.0;

    if !status.status.success() {
        let stderr = String::from_utf8_lossy(&status.stderr);
        return Err(RtError::invalid(format!(
            "forma-jepa audit-meshes-v2 failed: {stderr}"
        )));
    }

    let manifest: AuditManifest =
        serde_json::from_str(&fs::read_to_string(out_dir.join("manifest.json"))?)?;
    let pixels = fs::read(out_dir.join("pixels.bin"))?;
    let quartet_bytes = 4 * model.config.frame_bytes();
    if pixels.len() != manifest.num_configs * quartet_bytes {
        return Err(RtError::invalid(format!(
            "pixels.bin len {} != {} configs * {} bytes",
            pixels.len(),
            manifest.num_configs,
            quartet_bytes
        )));
    }

    let mut all_orientations = Vec::with_capacity(manifest.entries.len());
    for (idx, entry) in manifest.entries.iter().enumerate() {
        let q = &pixels[idx * quartet_bytes..(idx + 1) * quartet_bytes];
        let t_inf = Instant::now();
        let emb = model.encode_multiview_pmm(q, 4)?;
        let pred = model.predict_dfm_probes(&emb.pooled_pmm)?;
        let inf_ms = t_inf.elapsed().as_secs_f64() * 1000.0;
        all_orientations.push(OrientationScreenResult {
            orientation: entry.orientation.clone(),
            scale_mm: entry.scale_mm,
            probs: pred.probs,
            verdict: pred.verdict.to_owned(),
            neural_inference_ms: round3(inf_ms),
            exact_printable_ref: entry.printable,
            exact_audit_ms_ref: entry.audit_ms,
        });
    }

    let chosen = all_orientations
        .iter()
        .find(|o| o.orientation == target_orientation)
        .or_else(|| all_orientations.first())
        .ok_or_else(|| RtError::invalid("no mesh configurations rendered by forma-jepa"))?;

    let out = ScreenOutput {
        zero_python: true,
        model_name: model.config.model_name.clone(),
        mesh: manifest
            .entries
            .first()
            .map_or_else(|| mesh_path.display().to_string(), |e| e.filename.clone()),
        orientation: chosen.orientation.clone(),
        scale_mm: chosen.scale_mm,
        probs: chosen.probs.clone(),
        verdict: chosen.verdict.clone(),
        model_load_ms: round3(model_load_ms),
        render_subproc_ms: round3(render_subproc_ms),
        neural_inference_ms: chosen.neural_inference_ms,
        total_ms: round3(t_total.elapsed().as_secs_f64() * 1000.0),
        all_orientations,
    };

    println!("{}", serde_json::to_string_pretty(&out)?);
    Ok(())
}

fn cmd_bench(args: &[String]) -> RtResult<()> {
    let mut model_dir: Option<PathBuf> = None;
    let mut iters: usize = 20;
    let mut warmup: usize = 5;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                i += 1;
                model_dir = args.get(i).map(PathBuf::from);
            }
            "--iters" => {
                i += 1;
                let s = args
                    .get(i)
                    .ok_or_else(|| RtError::invalid("--iters requires an integer"))?;
                iters = s
                    .parse::<usize>()
                    .map_err(|_| RtError::invalid(format!("invalid --iters '{s}'")))?;
            }
            "--warmup" => {
                i += 1;
                let s = args
                    .get(i)
                    .ok_or_else(|| RtError::invalid("--warmup requires an integer"))?;
                warmup = s
                    .parse::<usize>()
                    .map_err(|_| RtError::invalid(format!("invalid --warmup '{s}'")))?;
            }
            other => return Err(RtError::invalid(format!("unknown bench flag: {other}"))),
        }
        i += 1;
    }

    let model_dir = model_dir.ok_or_else(|| RtError::invalid("bench requires --model <dir>"))?;
    let exe_bytes = env::current_exe()
        .ok()
        .and_then(|p| fs::metadata(p).ok())
        .map_or(0, |m| m.len());

    let t_load = Instant::now();
    let model = FormaJepaModel::load_dir(&model_dir)?;
    let cold_load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    let num_views = model.config.num_views;
    let buf_len = num_views * model.config.frame_bytes();
    let sample_input: Vec<u8> = (0..buf_len).map(|k| ((k * 37 + 13) % 256) as u8).collect();

    for _ in 0..warmup {
        let emb = model.encode_multiview_pmm(&sample_input, num_views)?;
        if model.probes.is_some() {
            let _ = model.predict_dfm_probes(&emb.pooled_pmm)?;
        }
    }

    let mut times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let emb = model.encode_multiview_pmm(&sample_input, num_views)?;
        if model.probes.is_some() {
            let _ = std::hint::black_box(model.predict_dfm_probes(&emb.pooled_pmm)?);
        } else {
            let _ = std::hint::black_box(emb);
        }
        times.push(t0.elapsed().as_secs_f64() * 1000.0);
    }

    let med = median_f64(&times);
    let mean = times.iter().sum::<f64>() / (times.len().max(1) as f64);
    let p95 = percentile_f64(&times, 95.0);
    let min_ms = times.iter().copied().fold(f64::INFINITY, f64::min);

    let out = BenchOutput {
        model_name: model.config.model_name.clone(),
        format: model.config.format.clone(),
        img_size: model.config.img_size,
        patch_size: model.config.patch_size,
        embed_dim: model.config.embed_dim,
        depth: model.config.depth,
        num_heads: model.config.num_heads,
        num_views,
        has_probes: model.probes.is_some(),
        encoder_params: model.encoder_param_count,
        binary_bytes: exe_bytes,
        binary_mb: round3((exe_bytes as f64) / 1e6),
        model_safetensors_bytes: model.model_file_bytes,
        model_safetensors_mb: round3((model.model_file_bytes as f64) / 1e6),
        probes_safetensors_bytes: model.probes_file_bytes,
        encoder_fp32_equiv_mb: round3(((model.encoder_param_count * 4) as f64) / 1e6),
        cold_load_ms: round3(cold_load_ms),
        iters,
        warmup,
        rayon_threads: rayon::current_num_threads(),
        steady_median_ms: round3(med),
        steady_mean_ms: round3(mean),
        steady_p95_ms: round3(p95),
        steady_min_ms: round3(min_ms),
        throughput_parts_per_sec: round3(1000.0 / med.max(1e-6)),
    };

    println!("{}", serde_json::to_string_pretty(&out)?);
    Ok(())
}

// ---------------------------------------------------------------------------
// 6-DoF INTACT Parity Verification (`verify-6d`) & Zero-Python Control (`control-6d`)
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
struct Ref6dFile {
    model_name: String,
    img_size: usize,
    num_pairs: usize,
    samples: Vec<Ref6dSample>,
}

#[derive(Debug, Deserialize)]
struct Ref6dSample {
    id: String,
    domain_rand: String,
    prev_action_raw: Vec<f32>,
    #[serde(default)]
    contact_sensor: Option<Vec<f32>>,
    cls_obs: Vec<f32>,
    cls_goal: Vec<f32>,
    #[serde(default)]
    z_obs: Vec<f32>,
    #[serde(default)]
    z_goal: Vec<f32>,
    action_mean_norm: Vec<f32>,
    action_raw: Vec<f32>,
}

#[derive(Debug, Serialize)]
struct Verify6dSampleReport {
    id: String,
    domain_rand: String,
    cls_max_abs_err: f64,
    z_max_abs_err: f64,
    action_mean_max_abs_err: f64,
    action_raw_max_abs_err: f64,
    action_cos_sim: f64,
    step_neural_ms: f64,
}

#[derive(Debug, Serialize)]
struct Verify6dSummary {
    model_name: String,
    num_pairs: usize,
    model_load_ms: f64,
    cls_max_abs_err: f64,
    z_max_abs_err: f64,
    action_mean_max_abs_err: f64,
    action_raw_max_abs_err: f64,
    action_min_cos_sim: f64,
    neural_median_ms: f64,
    parity_passed: bool,
    samples: Vec<Verify6dSampleReport>,
}

fn cmd_verify_6d(args: &[String]) -> RtResult<()> {
    let mut model_dir: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut tol: Option<f64> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                i += 1;
                model_dir = args.get(i).map(PathBuf::from);
            }
            "--out" => {
                i += 1;
                out_path = args.get(i).map(PathBuf::from);
            }
            "--tol" => {
                i += 1;
                tol = args
                    .get(i)
                    .map(|s| s.parse::<f64>())
                    .transpose()
                    .map_err(|e| RtError::invalid(format!("invalid --tol: {e}")))?;
            }
            other => return Err(RtError::invalid(format!("unknown verify-6d flag: {other}"))),
        }
        i += 1;
    }
    let model_dir =
        model_dir.ok_or_else(|| RtError::invalid("verify-6d requires --model <dir>"))?;

    let t_load = Instant::now();
    let vit = FormaJepaModel::load_dir(&model_dir)?;
    let actor = IntactActor::load_dir(&model_dir)?;
    let model_load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    let tol_val = tol.unwrap_or(if vit.is_int8_quantized { 0.10 } else { 1e-4 });

    let ref_json: Ref6dFile =
        serde_json::from_str(&fs::read_to_string(model_dir.join("reference_6dof.json"))?)?;
    let raw_bin = fs::read(model_dir.join("reference_6dof.bin"))?;
    let fb = vit.config.frame_bytes();
    if ref_json.img_size != vit.config.img_size {
        return Err(RtError::invalid("reference_6dof img_size mismatch"));
    }
    let dual = actor.config.num_views == 2;
    let dense_cross = actor.is_dense_cross_attn();
    let spatial = actor.is_spatial();
    let sgrid = actor.config.spatial_grid.max(2);
    let frames_per_pair = if dual { 4 } else { 2 };
    if raw_bin.len() != ref_json.num_pairs * frames_per_pair * fb {
        return Err(RtError::invalid(format!(
            "reference_6dof.bin len {} != expected {}",
            raw_bin.len(),
            ref_json.num_pairs * frames_per_pair * fb
        )));
    }

    let mut max_cls = 0.0_f64;
    let mut max_z = 0.0_f64;
    let mut max_am = 0.0_f64;
    let mut max_ar = 0.0_f64;
    let mut min_cos = 1.0_f64;
    let mut times = Vec::with_capacity(ref_json.samples.len());
    let mut sample_reports = Vec::with_capacity(ref_json.samples.len());
    let d_vit = vit.config.embed_dim;
    let n_prefix = vit.config.num_prefix();

    for (idx, s) in ref_json.samples.iter().enumerate() {
        let (cls_obs, cls_goal, z_obs, z_goal, act_mean_norm, act_raw, neural_ms) = if dual {
            let obs_g = &raw_bin[(idx * 4) * fb..(idx * 4 + 1) * fb];
            let obs_w = &raw_bin[(idx * 4 + 1) * fb..(idx * 4 + 2) * fb];
            let goal_g = &raw_bin[(idx * 4 + 2) * fb..(idx * 4 + 3) * fb];
            let goal_w = &raw_bin[(idx * 4 + 3) * fb..(idx * 4 + 4) * fb];

            if dense_cross {
                let (gg_tok, gw_tok) = vit.encode_dual_tokens(goal_g, goal_w)?;
                let mut cg = Vec::with_capacity(2 * d_vit);
                cg.extend_from_slice(&gg_tok[0..d_vit]);
                cg.extend_from_slice(&gw_tok[0..d_vit]);

                let t0 = Instant::now();
                let (og_tok, ow_tok) = vit.encode_dual_tokens(obs_g, obs_w)?;
                let (am, ar, _) = actor.act_dense(
                    &og_tok,
                    &ow_tok,
                    &gg_tok,
                    &gw_tok,
                    n_prefix,
                    &s.prev_action_raw,
                    s.contact_sensor.as_deref(),
                )?;
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                let mut co = Vec::with_capacity(2 * d_vit);
                co.extend_from_slice(&og_tok[0..d_vit]);
                co.extend_from_slice(&ow_tok[0..d_vit]);
                (co.clone(), cg.clone(), co, cg, am, ar, ms)
            } else if spatial {
                let (cg, zg) = vit.encode_dual_spatial_grid(goal_g, goal_w, sgrid)?;
                let t0 = Instant::now();
                let (co, zo) = vit.encode_dual_spatial_grid(obs_g, obs_w, sgrid)?;
                let (am, ar) = actor.act(&zo, &zg, &s.prev_action_raw)?;
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                (co, cg, zo, zg, am, ar, ms)
            } else {
                let (cg_g, cg_w) = vit.encode_dual_cls(goal_g, goal_w)?;
                let zg = actor.project_dual(&cg_g, &cg_w);
                let mut cg = cg_g;
                cg.extend(cg_w);

                let t0 = Instant::now();
                let (co_g, co_w) = vit.encode_dual_cls(obs_g, obs_w)?;
                let zo = actor.project_dual(&co_g, &co_w);
                let (am, ar) = actor.act(&zo, &zg, &s.prev_action_raw)?;
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                let mut co = co_g;
                co.extend(co_w);
                (co, cg, zo, zg, am, ar, ms)
            }
        } else {
            let obs_bytes = &raw_bin[(idx * 2) * fb..(idx * 2 + 1) * fb];
            let goal_bytes = &raw_bin[(idx * 2 + 1) * fb..(idx * 2 + 2) * fb];

            let cg = vit.encode_cls(goal_bytes)?;
            let zg = actor.project_cls(&cg);

            let t0 = Instant::now();
            let co = vit.encode_cls(obs_bytes)?;
            let zo = actor.project_cls(&co);
            let (am, ar) = actor.act(&zo, &zg, &s.prev_action_raw)?;
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            (co, cg, zo, zg, am, ar, ms)
        };
        times.push(neural_ms);

        let cls_err = max_abs_diff(&cls_obs, &s.cls_obs).max(max_abs_diff(&cls_goal, &s.cls_goal));
        let z_err = if s.z_obs.is_empty() {
            0.0
        } else {
            max_abs_diff(&z_obs, &s.z_obs).max(max_abs_diff(&z_goal, &s.z_goal))
        };
        let am_err = max_abs_diff(&act_mean_norm, &s.action_mean_norm);
        let ar_err = max_abs_diff(&act_raw, &s.action_raw);
        let acos = cosine_sim(&act_mean_norm, &s.action_mean_norm);

        max_cls = max_cls.max(cls_err);
        max_z = max_z.max(z_err);
        max_am = max_am.max(am_err);
        max_ar = max_ar.max(ar_err);
        min_cos = min_cos.min(acos);

        sample_reports.push(Verify6dSampleReport {
            id: s.id.clone(),
            domain_rand: s.domain_rand.clone(),
            cls_max_abs_err: cls_err,
            z_max_abs_err: z_err,
            action_mean_max_abs_err: am_err,
            action_raw_max_abs_err: ar_err,
            action_cos_sim: acos,
            step_neural_ms: round3(neural_ms),
        });
    }

    let parity_passed = if vit.is_int8_quantized {
        max_ar < tol_val && min_cos > 0.98
    } else {
        max_cls < tol_val && max_z < tol_val && max_am < tol_val && max_ar < tol_val
    };
    let summary = Verify6dSummary {
        model_name: ref_json.model_name,
        num_pairs: ref_json.num_pairs,
        model_load_ms: round3(model_load_ms),
        cls_max_abs_err: max_cls,
        z_max_abs_err: max_z,
        action_mean_max_abs_err: max_am,
        action_raw_max_abs_err: max_ar,
        action_min_cos_sim: min_cos,
        neural_median_ms: round3(median_f64(&times)),
        parity_passed,
        samples: sample_reports,
    };

    let text = serde_json::to_string_pretty(&summary)?;
    if let Some(p) = out_path {
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        fs::write(p, format!("{text}\n"))?;
    }
    println!("{text}");
    if !parity_passed {
        return Err(RtError::invalid(format!(
            "verify-6d parity FAILED: cls={max_cls:.2e} z={max_z:.2e} act={max_ar:.2e}"
        )));
    }
    Ok(())
}

#[derive(Debug, Deserialize)]
struct Dock6dTask {
    id: String,
    pose: Vec<f64>,
    domain_rand: String,
    dr_seed: u64,
    horizon: usize,
    size: usize,
}

#[derive(Debug, Deserialize)]
struct ServerResetResp {
    state: Vec<f64>,
    goal_rgb_b64: String,
    rgb_b64: String,
    #[serde(default)]
    goal_depth_b64: Option<String>,
    #[serde(default)]
    depth_b64: Option<String>,
    #[serde(default)]
    goal_wrist_rgb_b64: Option<String>,
    #[serde(default)]
    wrist_rgb_b64: Option<String>,
    #[serde(default)]
    goal_wrist_depth_b64: Option<String>,
    #[serde(default)]
    wrist_depth_b64: Option<String>,
    #[serde(default)]
    contact_sensor: Option<Vec<f64>>,
}

#[derive(Debug, Deserialize)]
struct ServerStepResp {
    state: Vec<f64>,
    barrier_collision: bool,
    rgb_b64: String,
    #[serde(default)]
    depth_b64: Option<String>,
    #[serde(default)]
    wrist_rgb_b64: Option<String>,
    #[serde(default)]
    wrist_depth_b64: Option<String>,
    #[serde(default)]
    contact_sensor: Option<Vec<f64>>,
}

#[derive(Debug, Serialize)]
struct Control6dTaskReport {
    id: String,
    domain_rand: String,
    final_pos_err: f64,
    final_rot_err_deg: f64,
    final_sock_clr: f64,
    final_sock_contact: i32,
    barrier_collisions: usize,
    barrier_collision_rate: f64,
    keyed_seated: bool,
    docked: bool,
}

#[derive(Debug, Serialize)]
struct Control6dSummary {
    zero_python: bool,
    model_name: String,
    n_tasks: usize,
    total_steps: usize,
    binary_bytes: u64,
    binary_mb: f64,
    model_safetensors_bytes: u64,
    actor_safetensors_bytes: u64,
    model_load_ms: f64,
    keyed_seated_rate: f64,
    docked_rate: f64,
    final_pos_err_mean: f64,
    final_rot_err_deg_mean: f64,
    final_sock_clr_mean: f64,
    barrier_collision_step_rate: f64,
    any_barrier_collision_task_rate: f64,
    neural_median_ms: f64,
    neural_mean_ms: f64,
    neural_hz: f64,
    e2e_step_median_ms: f64,
    e2e_step_hz: f64,
    total_elapsed_sec: f64,
    tasks: Vec<Control6dTaskReport>,
}

fn cmd_control_6d(args: &[String]) -> RtResult<()> {
    let mut model_dir: Option<PathBuf> = None;
    let mut server_bin: Option<PathBuf> = None;
    let mut tasks_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut filmstrip_dir: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                i += 1;
                model_dir = args.get(i).map(PathBuf::from);
            }
            "--server" => {
                i += 1;
                server_bin = args.get(i).map(PathBuf::from);
            }
            "--tasks" => {
                i += 1;
                tasks_path = args.get(i).map(PathBuf::from);
            }
            "--out" => {
                i += 1;
                out_path = args.get(i).map(PathBuf::from);
            }
            "--save-filmstrip" => {
                i += 1;
                filmstrip_dir = args.get(i).map(PathBuf::from);
            }
            other => {
                return Err(RtError::invalid(format!(
                    "unknown control-6d flag: {other}"
                )))
            }
        }
        i += 1;
    }

    let model_dir =
        model_dir.ok_or_else(|| RtError::invalid("control-6d requires --model <dir>"))?;
    let server_bin =
        server_bin.ok_or_else(|| RtError::invalid("control-6d requires --server <forma-jepa>"))?;
    let tasks_path =
        tasks_path.ok_or_else(|| RtError::invalid("control-6d requires --tasks <tasks.json>"))?;

    let exe_bytes = env::current_exe()
        .ok()
        .and_then(|p| fs::metadata(p).ok())
        .map_or(0, |m| m.len());

    let t_load = Instant::now();
    let vit = FormaJepaModel::load_dir(&model_dir)?;
    let actor = IntactActor::load_dir(&model_dir)?;
    let model_load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    let tasks: Vec<Dock6dTask> = serde_json::from_str(&fs::read_to_string(&tasks_path)?)?;

    // Spawn pure-Rust `forma-jepa server-dock6d` directly — ZERO Python anywhere!
    let mut child = Command::new(&server_bin)
        .arg("server-dock6d")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    let mut stdin = BufWriter::new(
        child
            .stdin
            .take()
            .ok_or_else(|| RtError::invalid("failed to capture server stdin"))?,
    );
    let mut stdout = BufReader::new(
        child
            .stdout
            .take()
            .ok_or_else(|| RtError::invalid("failed to capture server stdout"))?,
    );

    let t_all = Instant::now();
    let mut neural_times_ms = Vec::new();
    let mut e2e_times_ms = Vec::new();
    let mut task_reports = Vec::with_capacity(tasks.len());
    let mut total_steps = 0usize;
    type FilmstripFrame = (usize, Vec<f64>, Vec<u8>, Option<Vec<u8>>);
    type FilmstripBundle = (String, Vec<u8>, Option<Vec<u8>>, Vec<FilmstripFrame>);
    let mut best_filmstrip: Option<FilmstripBundle> = None;
    let mut best_filmstrip_score = f64::INFINITY;
    let mut line_buf = String::new();
    let dual = actor.config.num_views == 2;
    let dense_cross = actor.is_dense_cross_attn();
    let spatial = actor.is_spatial();
    let sgrid = actor.config.spatial_grid.max(2);
    let use_rgbd = vit.config.in_chans == 4;
    let use_contact = actor.config.contact_dim > 0;
    let n_prefix = vit.config.num_prefix();

    for task in &tasks {
        let req = serde_json::json!({
            "cmd": "reset",
            "pose": task.pose,
            "domain_rand": task.domain_rand,
            "dr_seed": task.dr_seed,
            "size": task.size,
            "wrist": dual,
            "rgbd": use_rgbd,
            "contact_sensor": use_contact,
        });
        writeln!(stdin, "{req}")?;
        stdin.flush()?;

        line_buf.clear();
        stdout.read_line(&mut line_buf)?;
        let reset_resp: ServerResetResp = serde_json::from_str(&line_buf)?;
        let mut cur_rgb = base64_decode(&reset_resp.rgb_b64)?;
        let goal_rgb = base64_decode(&reset_resp.goal_rgb_b64)?;
        let mut cur_depth = match &reset_resp.depth_b64 {
            Some(b64) => Some(base64_decode(b64)?),
            None => None,
        };
        let goal_depth = match &reset_resp.goal_depth_b64 {
            Some(b64) => Some(base64_decode(b64)?),
            None => None,
        };
        let mut cur_wrgb = match &reset_resp.wrist_rgb_b64 {
            Some(b64) => Some(base64_decode(b64)?),
            None => None,
        };
        let goal_wrgb = match &reset_resp.goal_wrist_rgb_b64 {
            Some(b64) => Some(base64_decode(b64)?),
            None => None,
        };
        let mut cur_wdepth = match &reset_resp.wrist_depth_b64 {
            Some(b64) => Some(base64_decode(b64)?),
            None => None,
        };
        let goal_wdepth = match &reset_resp.goal_wrist_depth_b64 {
            Some(b64) => Some(base64_decode(b64)?),
            None => None,
        };
        let mut cur_contact: Option<Vec<f32>> = reset_resp
            .contact_sensor
            .as_ref()
            .map(|v| v.iter().map(|&x| x as f32).collect());
        let mut cur_state = reset_resp.state;

        let pack_frame = |rgb: &[u8], depth: Option<&[u8]>| -> RtResult<Vec<u8>> {
            if use_rgbd {
                let d = depth.ok_or_else(|| {
                    RtError::invalid("server-dock6d missing depth_b64 for in_chans=4 model")
                })?;
                Ok(interleave_rgbd(rgb, d))
            } else {
                Ok(rgb.to_vec())
            }
        };

        let goal_g_in = pack_frame(&goal_rgb, goal_depth.as_deref())?;
        let goal_w_in = if dual {
            let gw = goal_wrgb
                .as_deref()
                .ok_or_else(|| RtError::invalid("server-dock6d missing goal_wrist_rgb_b64"))?;
            Some(pack_frame(gw, goal_wdepth.as_deref())?)
        } else {
            None
        };

        let mut goal_dense_tokens: Option<(Vec<f32>, Vec<f32>)> = None;
        let z_goal = if dense_cross {
            let gw_in = goal_w_in
                .as_deref()
                .ok_or_else(|| RtError::invalid("dense_cross_attn requires dual view"))?;
            goal_dense_tokens = Some(vit.encode_dual_tokens(&goal_g_in, gw_in)?);
            Vec::new()
        } else if dual {
            let gw_in = goal_w_in
                .as_deref()
                .ok_or_else(|| RtError::invalid("server-dock6d missing goal_wrist_rgb_b64"))?;
            if spatial {
                vit.encode_dual_spatial_grid(&goal_g_in, gw_in, sgrid)?.1
            } else {
                let (cg_g, cg_w) = vit.encode_dual_cls(&goal_g_in, gw_in)?;
                actor.project_dual(&cg_g, &cg_w)
            }
        } else {
            let cls_goal = vit.encode_cls(&goal_g_in)?;
            actor.project_cls(&cls_goal)
        };

        let mut prev_action_raw = vec![0.0_f32; actor.config.action_dim];
        let mut bar_cols = 0usize;
        let mut captured: Vec<FilmstripFrame> = Vec::new();
        if filmstrip_dir.is_some() {
            captured.push((0, cur_state.clone(), cur_rgb.clone(), cur_wrgb.clone()));
        }

        for step_idx in 0..task.horizon {
            let t_e2e = Instant::now();

            let cur_g_in = pack_frame(&cur_rgb, cur_depth.as_deref())?;
            let cur_w_in = if dual {
                let cw = cur_wrgb
                    .as_deref()
                    .ok_or_else(|| RtError::invalid("server-dock6d missing wrist_rgb_b64"))?;
                Some(pack_frame(cw, cur_wdepth.as_deref())?)
            } else {
                None
            };

            let t_nn = Instant::now();
            let act_raw = if dense_cross {
                let cw_in = cur_w_in
                    .as_deref()
                    .ok_or_else(|| RtError::invalid("dense_cross_attn requires dual view"))?;
                let (gg_tok, gw_tok) = goal_dense_tokens
                    .as_ref()
                    .ok_or_else(|| RtError::invalid("missing goal_dense_tokens"))?;
                let (og_tok, ow_tok) = vit.encode_dual_tokens(&cur_g_in, cw_in)?;
                let (_, ar, _) = actor.act_dense(
                    &og_tok,
                    &ow_tok,
                    gg_tok,
                    gw_tok,
                    n_prefix,
                    &prev_action_raw,
                    cur_contact.as_deref(),
                )?;
                ar
            } else {
                let z_obs = if dual {
                    let cw_in = cur_w_in
                        .as_deref()
                        .ok_or_else(|| RtError::invalid("server-dock6d missing wrist_rgb_b64"))?;
                    if spatial {
                        vit.encode_dual_spatial_grid(&cur_g_in, cw_in, sgrid)?.1
                    } else {
                        let (co_g, co_w) = vit.encode_dual_cls(&cur_g_in, cw_in)?;
                        actor.project_dual(&co_g, &co_w)
                    }
                } else {
                    let cls_obs = vit.encode_cls(&cur_g_in)?;
                    actor.project_cls(&cls_obs)
                };
                actor.act(&z_obs, &z_goal, &prev_action_raw)?.1
            };
            let nn_ms = t_nn.elapsed().as_secs_f64() * 1000.0;
            neural_times_ms.push(nn_ms);

            let act_f64: Vec<f64> = act_raw.iter().map(|&v| f64::from(v)).collect();
            let step_req = serde_json::json!({
                "cmd": "step",
                "action": act_f64,
            });
            writeln!(stdin, "{step_req}")?;
            stdin.flush()?;

            line_buf.clear();
            stdout.read_line(&mut line_buf)?;
            let step_resp: ServerStepResp = serde_json::from_str(&line_buf)?;
            if step_resp.barrier_collision {
                bar_cols += 1;
            }
            cur_rgb = base64_decode(&step_resp.rgb_b64)?;
            cur_depth = match &step_resp.depth_b64 {
                Some(b64) => Some(base64_decode(b64)?),
                None => None,
            };
            cur_wrgb = match &step_resp.wrist_rgb_b64 {
                Some(b64) => Some(base64_decode(b64)?),
                None => None,
            };
            cur_wdepth = match &step_resp.wrist_depth_b64 {
                Some(b64) => Some(base64_decode(b64)?),
                None => None,
            };
            cur_contact = step_resp
                .contact_sensor
                .as_ref()
                .map(|v| v.iter().map(|&x| x as f32).collect());
            cur_state = step_resp.state;
            prev_action_raw = act_raw;
            total_steps += 1;

            e2e_times_ms.push(t_e2e.elapsed().as_secs_f64() * 1000.0);

            if filmstrip_dir.is_some() && matches!(step_idx + 1, 5 | 10 | 15 | 20 | 30) {
                captured.push((
                    step_idx + 1,
                    cur_state.clone(),
                    cur_rgb.clone(),
                    cur_wrgb.clone(),
                ));
            }
        }

        let pos_err = cur_state[16];
        let rot_err = cur_state[17];
        let sock_clr = cur_state[12];
        let sock_contact = cur_state[14].round() as i32;
        let keyed_seated = pos_err < 0.25 && rot_err < 12.0 && sock_contact != 3;
        let docked = pos_err < 0.35 && rot_err < 18.0;

        if filmstrip_dir.is_some() && bar_cols == 0 {
            let score = pos_err + 0.02 * rot_err + if keyed_seated { 0.0 } else { 10.0 };
            if score < best_filmstrip_score {
                best_filmstrip_score = score;
                best_filmstrip = Some((task.id.clone(), goal_rgb, goal_wrgb, captured));
            }
        }

        task_reports.push(Control6dTaskReport {
            id: task.id.clone(),
            domain_rand: task.domain_rand.clone(),
            final_pos_err: (pos_err * 10000.0).round() / 10000.0,
            final_rot_err_deg: (rot_err * 100.0).round() / 100.0,
            final_sock_clr: (sock_clr * 10000.0).round() / 10000.0,
            final_sock_contact: sock_contact,
            barrier_collisions: bar_cols,
            barrier_collision_rate: ((bar_cols as f64 / task.horizon.max(1) as f64) * 10000.0)
                .round()
                / 10000.0,
            keyed_seated,
            docked,
        });
    }

    let _ = writeln!(stdin, "{{\"cmd\":\"quit\"}}");
    let _ = stdin.flush();
    let _ = child.wait();

    if let (Some(fdir), Some((tid, goal_rgb, goal_wrgb, frames))) = (filmstrip_dir, best_filmstrip)
    {
        fs::create_dir_all(&fdir)?;
        fs::write(fdir.join("goal.bin"), &goal_rgb)?;
        if let Some(ref gw) = goal_wrgb {
            fs::write(fdir.join("goal_wrist.bin"), gw)?;
        }
        let mut meta_frames = Vec::new();
        for (idx, (step_t, st, rgb, wrgb)) in frames.iter().enumerate() {
            let fname = format!("frame_{idx:02}_t{step_t:02}.bin");
            fs::write(fdir.join(&fname), rgb)?;
            let wname = if let Some(w) = wrgb {
                let wn = format!("wrist_{idx:02}_t{step_t:02}.bin");
                fs::write(fdir.join(&wn), w)?;
                Some(wn)
            } else {
                None
            };
            meta_frames.push(serde_json::json!({
                "file": fname,
                "wrist_file": wname,
                "step": step_t,
                "pos_err": (st[16] * 10000.0).round() / 10000.0,
                "rot_err_deg": (st[17] * 100.0).round() / 100.0,
                "sock_clr": (st[12] * 10000.0).round() / 10000.0,
                "sock_contact": st[14].round() as i32,
            }));
        }
        let fmeta = serde_json::json!({
            "task_id": tid,
            "size": vit.config.img_size,
            "frames": meta_frames,
        });
        fs::write(
            fdir.join("filmstrip_meta.json"),
            serde_json::to_string_pretty(&fmeta)?,
        )?;
    }

    let n_f = task_reports.len().max(1) as f64;
    let keyed_rate = task_reports.iter().filter(|r| r.keyed_seated).count() as f64 / n_f;
    let docked_rate = task_reports.iter().filter(|r| r.docked).count() as f64 / n_f;
    let pos_mean = task_reports.iter().map(|r| r.final_pos_err).sum::<f64>() / n_f;
    let rot_mean = task_reports
        .iter()
        .map(|r| r.final_rot_err_deg)
        .sum::<f64>()
        / n_f;
    let clr_mean = task_reports.iter().map(|r| r.final_sock_clr).sum::<f64>() / n_f;
    let bar_step_rate = task_reports
        .iter()
        .map(|r| r.barrier_collision_rate)
        .sum::<f64>()
        / n_f;
    let bar_task_rate = task_reports
        .iter()
        .filter(|r| r.barrier_collisions > 0)
        .count() as f64
        / n_f;

    let nn_med = median_f64(&neural_times_ms);
    let nn_mean = neural_times_ms.iter().sum::<f64>() / neural_times_ms.len().max(1) as f64;
    let e2e_med = median_f64(&e2e_times_ms);

    let summary = Control6dSummary {
        zero_python: true,
        model_name: vit.config.model_name.clone(),
        n_tasks: task_reports.len(),
        total_steps,
        binary_bytes: exe_bytes,
        binary_mb: round3(exe_bytes as f64 / 1e6),
        model_safetensors_bytes: vit.model_file_bytes,
        actor_safetensors_bytes: actor.actor_file_bytes,
        model_load_ms: round3(model_load_ms),
        keyed_seated_rate: (keyed_rate * 10000.0).round() / 10000.0,
        docked_rate: (docked_rate * 10000.0).round() / 10000.0,
        final_pos_err_mean: (pos_mean * 10000.0).round() / 10000.0,
        final_rot_err_deg_mean: (rot_mean * 100.0).round() / 100.0,
        final_sock_clr_mean: (clr_mean * 10000.0).round() / 10000.0,
        barrier_collision_step_rate: (bar_step_rate * 10000.0).round() / 10000.0,
        any_barrier_collision_task_rate: (bar_task_rate * 10000.0).round() / 10000.0,
        neural_median_ms: round3(nn_med),
        neural_mean_ms: round3(nn_mean),
        neural_hz: round3(1000.0 / nn_med.max(1e-6)),
        e2e_step_median_ms: round3(e2e_med),
        e2e_step_hz: round3(1000.0 / e2e_med.max(1e-6)),
        total_elapsed_sec: round3(t_all.elapsed().as_secs_f64()),
        tasks: task_reports,
    };

    let text = serde_json::to_string_pretty(&summary)?;
    if let Some(p) = out_path {
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        fs::write(p, format!("{text}\n"))?;
    }
    println!("{text}");
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum QuantDtype {
    I8,
    F16,
}

fn quantize_safetensors_file(src: &Path, dst: &Path, dtype: QuantDtype) -> RtResult<(u64, u64)> {
    let raw_bytes = fs::read(src)?;
    let in_bytes = raw_bytes.len() as u64;
    let st = safetensors::SafeTensors::deserialize(&raw_bytes)?;

    // Collect owned byte buffers first so TensorView borrows stay valid during serialization.
    let mut owned: Vec<(String, safetensors::Dtype, Vec<usize>, Vec<u8>)> = Vec::new();
    for (name, view) in st.tensors() {
        let shape = view.shape().to_vec();
        let is_linear_weight =
            name.ends_with(".weight") && (shape.len() == 2 || shape.len() == 4) && shape[0] >= 4;
        if view.dtype() == safetensors::Dtype::F32 && is_linear_weight {
            let mut vals = Vec::with_capacity(view.data().len() / 4);
            for chunk in view.data().as_chunks::<4>().0 {
                vals.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            match dtype {
                QuantDtype::I8 => {
                    let rows = shape[0];
                    let cols = vals.len() / rows;
                    let (qdata, scales) = quantize_f32_rowwise_i8(&vals, rows, cols);
                    let qbytes: Vec<u8> = qdata.iter().map(|&x| x as u8).collect();
                    let mut sbytes = Vec::with_capacity(scales.len() * 4);
                    for s in scales {
                        sbytes.extend_from_slice(&s.to_le_bytes());
                    }
                    owned.push((name.clone(), safetensors::Dtype::I8, shape, qbytes));
                    owned.push((
                        format!("{name}.scale"),
                        safetensors::Dtype::F32,
                        vec![rows],
                        sbytes,
                    ));
                }
                QuantDtype::F16 => {
                    let mut f16_bytes = Vec::with_capacity(vals.len() * 2);
                    for v in vals {
                        f16_bytes.extend_from_slice(&f32_to_f16(v).to_le_bytes());
                    }
                    owned.push((name, safetensors::Dtype::F16, shape, f16_bytes));
                }
            }
        } else {
            owned.push((name, view.dtype(), shape, view.data().to_vec()));
        }
    }

    let mut map: BTreeMap<String, safetensors::tensor::TensorView<'_>> = BTreeMap::new();
    for (name, dt, shape, buf) in &owned {
        let tv = safetensors::tensor::TensorView::new(*dt, shape.clone(), buf)
            .map_err(|e| RtError::invalid(format!("tensor view build failed for {name}: {e}")))?;
        map.insert(name.clone(), tv);
    }
    safetensors::serialize_to_file(&map, &None, dst)
        .map_err(|e| RtError::invalid(format!("serialize {}: {e}", dst.display())))?;
    let out_bytes = fs::metadata(dst)?.len();
    Ok((in_bytes, out_bytes))
}

fn cmd_quantize(args: &[String]) -> RtResult<()> {
    let mut model_dir: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut dtype = QuantDtype::I8;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                i += 1;
                model_dir = args.get(i).map(PathBuf::from);
            }
            "--out" => {
                i += 1;
                out_dir = args.get(i).map(PathBuf::from);
            }
            "--dtype" => {
                i += 1;
                let s = args
                    .get(i)
                    .ok_or_else(|| RtError::invalid("--dtype requires i8 or f16"))?;
                dtype = match s.as_str() {
                    "i8" | "int8" => QuantDtype::I8,
                    "f16" | "fp16" => QuantDtype::F16,
                    other => {
                        return Err(RtError::invalid(format!(
                            "unsupported --dtype '{other}' (expected i8 or f16)"
                        )))
                    }
                };
            }
            other => return Err(RtError::invalid(format!("unknown quantize flag: {other}"))),
        }
        i += 1;
    }
    let model_dir = model_dir.ok_or_else(|| RtError::invalid("quantize requires --model <dir>"))?;
    let out_dir = out_dir.ok_or_else(|| RtError::invalid("quantize requires --out <dir>"))?;
    fs::create_dir_all(&out_dir)?;

    let mut total_in = 0u64;
    let mut total_out = 0u64;
    let mut quantized_files = Vec::new();

    for entry in fs::read_dir(&model_dir)? {
        let entry = entry?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let fname = entry.file_name();
        let dst = out_dir.join(&fname);
        let name_str = fname.to_string_lossy();
        if name_str.ends_with(".safetensors") && name_str != "probes.safetensors" {
            let (ib, ob) = quantize_safetensors_file(&path, &dst, dtype)?;
            total_in += ib;
            total_out += ob;
            quantized_files.push(serde_json::json!({
                "file": name_str,
                "in_mb": round3(ib as f64 / 1e6),
                "out_mb": round3(ob as f64 / 1e6),
                "compression_x": round3(ib as f64 / ob.max(1) as f64),
            }));
        } else {
            fs::copy(&path, &dst)?;
        }
    }

    let report = serde_json::json!({
        "dtype": if dtype == QuantDtype::I8 { "i8" } else { "f16" },
        "in_dir": model_dir.display().to_string(),
        "out_dir": out_dir.display().to_string(),
        "total_in_mb": round3(total_in as f64 / 1e6),
        "total_out_mb": round3(total_out as f64 / 1e6),
        "compression_x": round3(total_in as f64 / total_out.max(1) as f64),
        "files": quantized_files,
    });
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

#[derive(Debug, Deserialize)]
struct RolloutRefJson {
    env: String,
    num_trajs: usize,
    init_steps: usize,
    rollout_steps: usize,
    img_size: usize,
    action_dim: usize,
    embed_dim: usize,
    pytorch_cpu_batch_median_ms: f64,
    init_embeddings: Vec<Vec<Vec<f32>>>,
    rollout_embeddings: Vec<Vec<Vec<f32>>>,
}

fn cmd_verify_rollout(args: &[String]) -> RtResult<()> {
    let mut model_dir: Option<PathBuf> = None;
    let mut ref_dir: Option<PathBuf> = None;
    let mut out_json: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                i += 1;
                model_dir = args.get(i).map(PathBuf::from);
            }
            "--ref-dir" => {
                i += 1;
                ref_dir = args.get(i).map(PathBuf::from);
            }
            "--out" => {
                i += 1;
                out_json = args.get(i).map(PathBuf::from);
            }
            other => {
                return Err(RtError::invalid(format!(
                    "unknown verify-rollout flag: {other}"
                )))
            }
        }
        i += 1;
    }
    let model_dir =
        model_dir.ok_or_else(|| RtError::invalid("verify-rollout requires --model <dir>"))?;
    let ref_dir = ref_dir.unwrap_or_else(|| model_dir.clone());

    let t_load = Instant::now();
    let wm = ConvWorldModel::load(&model_dir)?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    let ref_text = fs::read_to_string(ref_dir.join("rollout_reference.json"))?;
    let rref: RolloutRefJson = serde_json::from_str(&ref_text)?;

    let px_bytes = fs::read(ref_dir.join("ref_init_pixels.bin"))?;
    let frame_bytes = rref.img_size * rref.img_size * 3;
    let expected_px = rref.num_trajs * rref.init_steps * frame_bytes;
    if px_bytes.len() != expected_px {
        return Err(RtError::invalid(format!(
            "ref_init_pixels.bin len {} != expected {expected_px}",
            px_bytes.len()
        )));
    }

    let act_bytes = fs::read(ref_dir.join("ref_actions_norm.bin"))?;
    let total_actions = rref.init_steps - 1 + rref.rollout_steps;
    let expected_act_f32 = rref.num_trajs * total_actions * rref.action_dim;
    if act_bytes.len() != expected_act_f32 * 4 {
        return Err(RtError::invalid(format!(
            "ref_actions_norm.bin byte len {} != expected {}",
            act_bytes.len(),
            expected_act_f32 * 4
        )));
    }
    let mut actions_f32 = Vec::with_capacity(expected_act_f32);
    for chunk in act_bytes.as_chunks::<4>().0 {
        actions_f32.push(f32::from_le_bytes(*chunk));
    }

    let d = rref.embed_dim;
    let mut init_emb = vec![0.0_f32; rref.num_trajs * rref.init_steps * d];
    let mut roll_out = Vec::new();
    let mut run_ms = Vec::with_capacity(25);

    for _ in 0..25 {
        let t0 = Instant::now();
        for n in 0..rref.num_trajs {
            for s in 0..rref.init_steps {
                let f_idx = n * rref.init_steps + s;
                let rgb = &px_bytes[f_idx * frame_bytes..(f_idx + 1) * frame_bytes];
                let z = wm.encode_rgb_u8(rgb);
                init_emb[f_idx * d..(f_idx + 1) * d].copy_from_slice(&z);
            }
        }
        roll_out = wm.rollout_batch(
            &init_emb,
            rref.init_steps,
            &actions_f32,
            total_actions,
            rref.num_trajs,
        );
        run_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let rust_batch_median_ms = median_f64(&run_ms[5..]);

    let mut init_max_err = 0.0_f64;
    let mut init_min_cos = 1.0_f64;
    for (n, traj_ref) in rref.init_embeddings.iter().enumerate() {
        for (s, z_ref) in traj_ref.iter().enumerate() {
            let f_idx = n * rref.init_steps + s;
            let z_rs = &init_emb[f_idx * d..(f_idx + 1) * d];
            init_max_err = init_max_err.max(max_abs_diff(z_rs, z_ref));
            init_min_cos = init_min_cos.min(cosine_sim(z_rs, z_ref));
        }
    }

    let mut step1_max_err = 0.0_f64;
    let mut step32_max_err = 0.0_f64;
    let mut all_max_err = 0.0_f64;
    let mut step32_min_cos = 1.0_f64;
    let mut all_min_cos = 1.0_f64;
    let k_steps = rref.rollout_steps;

    for (n, traj_ref) in rref.rollout_embeddings.iter().enumerate() {
        for (k, z_ref) in traj_ref.iter().enumerate() {
            let off = (n * k_steps + k) * d;
            let z_rs = &roll_out[off..off + d];
            let err = max_abs_diff(z_rs, z_ref);
            let cos = cosine_sim(z_rs, z_ref);
            all_max_err = all_max_err.max(err);
            all_min_cos = all_min_cos.min(cos);
            if k == 0 {
                step1_max_err = step1_max_err.max(err);
            }
            if k + 1 == k_steps {
                step32_max_err = step32_max_err.max(err);
                step32_min_cos = step32_min_cos.min(cos);
            }
        }
    }

    let tol_cos = match wm.precision {
        WeightsPrecision::Fp32 => 0.999_999,
        WeightsPrecision::Fp16 => 0.999_900,
        WeightsPrecision::Int8W8A32 => 0.990_000,
    };
    let passed = all_min_cos >= tol_cos;
    let report = serde_json::json!({
        "arch": wm.config.arch,
        "env": rref.env,
        "precision": wm.precision,
        "wm_params": wm.config.wm_params,
        "model_safetensors_bytes": wm.model_file_bytes,
        "model_safetensors_kb": round3(wm.model_file_bytes as f64 / 1024.0),
        "cold_load_ms": round3(load_ms),
        "num_trajs": rref.num_trajs,
        "rollout_steps": k_steps,
        "init_max_abs_err": init_max_err,
        "init_min_cos_sim": init_min_cos,
        "rollout_step1_max_abs_err": step1_max_err,
        "rollout_step32_max_abs_err": step32_max_err,
        "rollout_all_max_abs_err": all_max_err,
        "rollout_step32_min_cos_sim": step32_min_cos,
        "rollout_all_min_cos_sim": all_min_cos,
        "rust_cpu_batch_median_ms": round3(rust_batch_median_ms),
        "rust_per_traj_e2e_ms": round3(rust_batch_median_ms / (rref.num_trajs.max(1) as f64)),
        "pytorch_cpu_batch_median_ms": rref.pytorch_cpu_batch_median_ms,
        "speedup_vs_pytorch_cpu_x": round3(rref.pytorch_cpu_batch_median_ms / rust_batch_median_ms.max(1e-6)),
        "parity_passed": passed,
    });
    let pretty = serde_json::to_string_pretty(&report)?;
    if let Some(p) = out_json {
        fs::write(p, &pretty)?;
    }
    println!("{pretty}");
    if !passed {
        return Err(RtError::invalid(format!(
            "32-step rollout parity check failed: min_cos={all_min_cos} < {tol_cos}"
        )));
    }
    Ok(())
}

fn cmd_bench_rollout(args: &[String]) -> RtResult<()> {
    let mut model_dir: Option<PathBuf> = None;
    let mut horizon = 32usize;
    let mut candidates = 64usize;
    let mut iters = 100usize;
    let mut out_json: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                i += 1;
                model_dir = args.get(i).map(PathBuf::from);
            }
            "--horizon" => {
                i += 1;
                horizon = args
                    .get(i)
                    .ok_or_else(|| RtError::invalid("--horizon needs int"))?
                    .parse()
                    .map_err(|e| RtError::invalid(format!("invalid --horizon: {e}")))?;
            }
            "--candidates" => {
                i += 1;
                candidates = args
                    .get(i)
                    .ok_or_else(|| RtError::invalid("--candidates needs int"))?
                    .parse()
                    .map_err(|e| RtError::invalid(format!("invalid --candidates: {e}")))?;
            }
            "--iters" => {
                i += 1;
                iters = args
                    .get(i)
                    .ok_or_else(|| RtError::invalid("--iters needs int"))?
                    .parse()
                    .map_err(|e| RtError::invalid(format!("invalid --iters: {e}")))?;
            }
            "--out" => {
                i += 1;
                out_json = args.get(i).map(PathBuf::from);
            }
            other => {
                return Err(RtError::invalid(format!(
                    "unknown bench-rollout flag: {other}"
                )))
            }
        }
        i += 1;
    }
    let model_dir =
        model_dir.ok_or_else(|| RtError::invalid("bench-rollout requires --model <dir>"))?;

    let t_load = Instant::now();
    let wm = ConvWorldModel::load(&model_dir)?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    let frame_bytes = wm.config.img_size * wm.config.img_size * 3;
    let dummy_rgb: Vec<u8> = (0..frame_bytes)
        .map(|idx| ((idx * 37 + 11) % 251) as u8)
        .collect();
    let init_steps = wm.config.history_size;
    let total_actions = init_steps - 1 + horizon;
    let d = wm.config.embed_dim;
    let a = wm.config.action_dim;

    // 1. Single-frame ConvEncoder latency
    let mut enc_us = Vec::with_capacity(iters);
    let mut z0 = vec![0.0_f32; d];
    for it in 0..(iters + 10) {
        let t0 = Instant::now();
        z0 = wm.encode_rgb_u8(&dummy_rgb);
        if it >= 10 {
            enc_us.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
        }
    }

    // 2. Single-trajectory 32-step open-loop dynamics rollout latency (from encoded context)
    let init_single: Vec<f32> = (0..init_steps).flat_map(|_| z0.iter().copied()).collect();
    let acts_single: Vec<f32> = (0..total_actions * a)
        .map(|k| (((k * 19 + 5) % 41) as f32 - 20.0) * 0.04)
        .collect();
    let mut roll1_us = Vec::with_capacity(iters);
    for it in 0..(iters + 10) {
        let t0 = Instant::now();
        let out = wm.rollout_batch(&init_single, init_steps, &acts_single, total_actions, 1);
        std::hint::black_box(&out);
        if it >= 10 {
            roll1_us.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
        }
    }

    // 3. Batched `candidates` x `horizon` MPC / safety-filter rollout latency
    let init_batch: Vec<f32> = (0..candidates)
        .flat_map(|_| init_single.iter().copied())
        .collect();
    let acts_batch: Vec<f32> = (0..candidates * total_actions * a)
        .map(|k| (((k * 23 + 7) % 53) as f32 - 26.0) * 0.03)
        .collect();
    let mut roll_batch_ms = Vec::with_capacity(iters);
    for it in 0..(iters + 10) {
        let t0 = Instant::now();
        let out = wm.rollout_batch(
            &init_batch,
            init_steps,
            &acts_batch,
            total_actions,
            candidates,
        );
        std::hint::black_box(&out);
        if it >= 10 {
            roll_batch_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
    }

    let bin_bytes = env::current_exe()
        .ok()
        .and_then(|p| fs::metadata(p).ok())
        .map_or(0, |m| m.len());
    let enc_med_us = median_f64(&enc_us);
    let roll1_med_us = median_f64(&roll1_us);
    let batch_med_ms = median_f64(&roll_batch_ms);

    let report = serde_json::json!({
        "arch": wm.config.arch,
        "env": wm.config.env,
        "precision": wm.precision,
        "wm_params": wm.config.wm_params,
        "binary_bytes": bin_bytes,
        "binary_mb": round3(bin_bytes as f64 / 1e6),
        "weights_bytes": wm.model_file_bytes,
        "weights_kb": round3(wm.model_file_bytes as f64 / 1024.0),
        "cold_load_ms": round3(load_ms),
        "horizon_steps": horizon,
        "mpc_candidates": candidates,
        "encode_1frame_median_us": round3(enc_med_us),
        "rollout_1x32_median_us": round3(roll1_med_us),
        "e2e_1frame_plus_32step_ms": round3((enc_med_us + roll1_med_us) / 1000.0),
        "mpc_batch_rollout_median_ms": round3(batch_med_ms),
        "imagined_steps_per_sec": ((candidates * horizon) as f64 / (batch_med_ms / 1000.0).max(1e-9)).round(),
    });
    let pretty = serde_json::to_string_pretty(&report)?;
    if let Some(p) = out_json {
        fs::write(p, &pretty)?;
    }
    println!("{pretty}");
    Ok(())
}

fn run() -> RtResult<()> {
    let args: Vec<String> = env::args().collect();
    let Some(cmd) = args.get(1).map(String::as_str) else {
        return Err(RtError::invalid(
            "usage: forma-jepa-rt <verify|screen|bench|verify-6d|control-6d|quantize|verify-rollout|bench-rollout> [options]",
        ));
    };
    match cmd {
        "verify" => cmd_verify(&args[2..]),
        "screen" => cmd_screen(&args[2..]),
        "bench" => cmd_bench(&args[2..]),
        "verify-6d" => cmd_verify_6d(&args[2..]),
        "control-6d" => cmd_control_6d(&args[2..]),
        "quantize" => cmd_quantize(&args[2..]),
        "verify-rollout" => cmd_verify_rollout(&args[2..]),
        "bench-rollout" => cmd_bench_rollout(&args[2..]),
        other => Err(RtError::invalid(format!(
            "unknown subcommand '{other}' (expected verify, screen, bench, verify-6d, control-6d, quantize, verify-rollout, or bench-rollout)"
        ))),
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("forma-jepa-rt error: {err}");
            ExitCode::FAILURE
        }
    }
}
