//! `dock6d` — 6-DoF Tight-Tolerance Keyed Contact-Rich Mechanical Assembly Environment.
//!
//! Pure Forma `PolyMesh` + exact BVH `clearance` & `classify_contact` + 3 domain-randomization
//! regimes (`clean`, `dr`, `dr_ood`).
//!
//! Subcommands wired into `forma-jepa`:
//!   - `forma-jepa generate-dock6d --episodes E --steps T --size 128 --seed S --domain-rand <clean|dr|dr_ood> --out DIR`
//!   - `forma-jepa server-dock6d`
//!   - `forma-jepa check-dock6d [--preview-out PATH]`

use forma_core::boolean::{boolean_op, BoolOp};
use forma_core::math::Vec3;
use forma_core::mesh::{Material, PolyMesh};
use forma_core::primitives::{make_box, make_cylinder};
use forma_core::render::{render_camera_rgb, render_camera_rgbd, LightConfig};
use forma_core::spatial::{classify_contact, clearance, ContactKind};
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;
use std::fs::{self, File};
use std::io::{self, BufRead, BufWriter, Write};
use std::path::PathBuf;
use std::time::Instant;

// ---------------------------------------------------------------------------
// Constants & Workspace Geometry
// ---------------------------------------------------------------------------

pub const SOCKET_GOAL: [f64; 6] = [0.84, 0.36, 0.30, 0.0, 0.0, 0.0];
pub const ACTION_DIM: usize = 6;
pub const STATE_DIM: usize = 18;
pub const CONTACT_SENSOR_DIM: usize = 6;

const WORK_X: [f64; 2] = [-1.25, 1.25];
const WORK_Y: [f64; 2] = [-1.15, 1.15];
const WORK_Z: [f64; 2] = [0.26, 1.38];
const WORK_RP: f64 = 0.75; // rad (~43 deg) for roll & pitch

const ACTION_SCALE: [f64; 6] = [0.24, 0.24, 0.22, 0.26, 0.26, 0.36];

const DOCK6D_BOUNDS: ([f64; 3], [f64; 3]) = ([-1.42, -1.32, -0.05], [1.42, 1.32, 1.48]);
const CANONICAL_CAM_DIR: Vec3 = Vec3 {
    x: -0.80,
    y: 0.90,
    z: -0.82,
};
const CANONICAL_WRIST_CAM_DIR: Vec3 = Vec3 {
    x: -0.34,
    y: 0.40,
    z: -1.00,
};

// ---------------------------------------------------------------------------
// Fast deterministic SplitMix64 PRNG
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        let u = ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        lo + (hi - lo) * u
    }

    #[inline]
    fn usize_below(&mut self, n: usize) -> usize {
        (self.next_u64() as usize) % n
    }
}

// ---------------------------------------------------------------------------
// Zero-dependency RFC 4648 Base64 encoder (for JSON-lines server)
// ---------------------------------------------------------------------------

const B64_TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn base64_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    let mut i = 0;
    while i + 3 <= bytes.len() {
        let n = ((bytes[i] as u32) << 16) | ((bytes[i + 1] as u32) << 8) | (bytes[i + 2] as u32);
        out.push(B64_TABLE[((n >> 18) & 63) as usize] as char);
        out.push(B64_TABLE[((n >> 12) & 63) as usize] as char);
        out.push(B64_TABLE[((n >> 6) & 63) as usize] as char);
        out.push(B64_TABLE[(n & 63) as usize] as char);
        i += 3;
    }
    let rem = bytes.len() - i;
    if rem == 1 {
        let n = (bytes[i] as u32) << 16;
        out.push(B64_TABLE[((n >> 18) & 63) as usize] as char);
        out.push(B64_TABLE[((n >> 12) & 63) as usize] as char);
        out.push('=');
        out.push('=');
    } else if rem == 2 {
        let n = ((bytes[i] as u32) << 16) | ((bytes[i + 1] as u32) << 8);
        out.push(B64_TABLE[((n >> 18) & 63) as usize] as char);
        out.push(B64_TABLE[((n >> 12) & 63) as usize] as char);
        out.push(B64_TABLE[((n >> 6) & 63) as usize] as char);
        out.push('=');
    }
    out
}

// ---------------------------------------------------------------------------
// Math Helpers
// ---------------------------------------------------------------------------

#[inline]
fn wrap_angle(mut a: f64) -> f64 {
    while a > PI {
        a -= 2.0 * PI;
    }
    while a < -PI {
        a += 2.0 * PI;
    }
    a
}

#[inline]
fn clamp_pose(pose: &[f64]) -> [f64; 6] {
    [
        pose[0].clamp(WORK_X[0], WORK_X[1]),
        pose[1].clamp(WORK_Y[0], WORK_Y[1]),
        pose[2].clamp(WORK_Z[0], WORK_Z[1]),
        pose[3].clamp(-WORK_RP, WORK_RP),
        pose[4].clamp(-WORK_RP, WORK_RP),
        wrap_angle(pose[5]),
    ]
}

/// Exact SO(3) geodesic angle (degrees) between `R_z(yaw)*R_y(pitch)*R_x(roll)` and identity `R_goal`.
#[inline]
pub fn so3_geodesic_deg(roll: f64, pitch: f64, yaw: f64) -> f64 {
    let m = Vec3::euler_xyz_deg_matrix(roll.to_degrees(), pitch.to_degrees(), yaw.to_degrees());
    let trace = m[0][0] + m[1][1] + m[2][2];
    let cos_theta = ((trace - 1.0) * 0.5).clamp(-1.0, 1.0);
    cos_theta.acos().to_degrees()
}

fn mat_rgb(name: &str, rgb: [f32; 3], metallic: f32, roughness: f32) -> Material {
    Material {
        name: name.into(),
        color: [rgb[0], rgb[1], rgb[2], 1.0],
        metallic,
        roughness,
        ..Default::default()
    }
}

fn jitter_rgb(base: [f32; 3], rng: &mut Rng, amp: f64) -> [f32; 3] {
    [
        (base[0] as f64 + rng.uniform(-amp, amp)).clamp(0.05, 0.98) as f32,
        (base[1] as f64 + rng.uniform(-amp, amp)).clamp(0.05, 0.98) as f32,
        (base[2] as f64 + rng.uniform(-amp, amp)).clamp(0.05, 0.98) as f32,
    ]
}

// ---------------------------------------------------------------------------
// Domain Randomization Regimes (`clean`, `dr`, `dr_ood`)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DomainRandMode {
    Clean,
    Dr,
    DrOod,
}

impl DomainRandMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "clean" => Ok(Self::Clean),
            "dr" => Ok(Self::Dr),
            "dr_ood" | "ood" => Ok(Self::DrOod),
            other => Err(format!(
                "invalid --domain-rand '{other}', expected clean|dr|dr_ood"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Clean => "clean",
            Self::Dr => "dr",
            Self::DrOod => "dr_ood",
        }
    }
}

#[derive(Clone, Copy)]
struct Palette {
    workbench: [f32; 3],
    barrier: [f32; 3],
    pillar: [f32; 3],
    socket: [f32; 3],
    socket_mark: [f32; 3],
    peg_shaft: [f32; 3],
    peg_key: [f32; 3],
    peg_cap: [f32; 3],
    peg_lug: [f32; 3],
}

const CLEAN_PALETTE: Palette = Palette {
    workbench: [0.27, 0.31, 0.37],
    barrier: [0.90, 0.46, 0.16],
    pillar: [0.64, 0.40, 0.56],
    socket: [0.14, 0.70, 0.46],
    socket_mark: [0.95, 0.84, 0.24],
    peg_shaft: [0.18, 0.46, 0.90],
    peg_key: [0.96, 0.82, 0.18],
    peg_cap: [0.94, 0.34, 0.24],
    peg_lug: [0.16, 0.84, 0.58],
};

/// 12 hue-diverse industrial training palettes (high inter-part contrast, strictly disjoint from DR_OOD).
const DR_TRAIN_PALETTES: [Palette; 12] = [
    // 0: Canonical industrial slate / cobalt / gold / coral / emerald
    CLEAN_PALETTE,
    // 1: Brushed titanium / crimson barrier / teal socket / tangerine peg
    Palette {
        workbench: [0.36, 0.38, 0.41],
        barrier: [0.80, 0.22, 0.26],
        pillar: [0.46, 0.50, 0.58],
        socket: [0.14, 0.62, 0.72],
        socket_mark: [0.96, 0.78, 0.20],
        peg_shaft: [0.90, 0.44, 0.14],
        peg_key: [0.16, 0.80, 0.90],
        peg_cap: [0.88, 0.20, 0.46],
        peg_lug: [0.22, 0.84, 0.38],
    },
    // 2: Olive drab / ochre barrier / slate-blue socket / violet peg
    Palette {
        workbench: [0.30, 0.34, 0.27],
        barrier: [0.84, 0.58, 0.16],
        pillar: [0.54, 0.44, 0.34],
        socket: [0.24, 0.48, 0.78],
        socket_mark: [0.92, 0.88, 0.28],
        peg_shaft: [0.56, 0.28, 0.82],
        peg_key: [0.96, 0.86, 0.20],
        peg_cap: [0.92, 0.34, 0.20],
        peg_lug: [0.18, 0.82, 0.64],
    },
    // 3: Deep navy / tangerine barrier / emerald socket / crimson peg
    Palette {
        workbench: [0.20, 0.25, 0.35],
        barrier: [0.94, 0.52, 0.16],
        pillar: [0.48, 0.46, 0.62],
        socket: [0.18, 0.74, 0.50],
        socket_mark: [0.96, 0.86, 0.30],
        peg_shaft: [0.84, 0.20, 0.28],
        peg_key: [0.98, 0.84, 0.22],
        peg_cap: [0.24, 0.74, 0.94],
        peg_lug: [0.32, 0.90, 0.42],
    },
    // 4: Warm concrete / rust barrier / forest socket / royal-blue peg
    Palette {
        workbench: [0.46, 0.43, 0.39],
        barrier: [0.76, 0.34, 0.18],
        pillar: [0.50, 0.46, 0.54],
        socket: [0.16, 0.58, 0.44],
        socket_mark: [0.94, 0.76, 0.18],
        peg_shaft: [0.18, 0.36, 0.84],
        peg_key: [0.96, 0.82, 0.16],
        peg_cap: [0.92, 0.26, 0.22],
        peg_lug: [0.16, 0.78, 0.56],
    },
    // 5: Graphite / magenta barrier / teal socket / lime-green peg
    Palette {
        workbench: [0.23, 0.24, 0.27],
        barrier: [0.84, 0.26, 0.58],
        pillar: [0.58, 0.46, 0.36],
        socket: [0.14, 0.70, 0.66],
        socket_mark: [0.96, 0.82, 0.24],
        peg_shaft: [0.34, 0.74, 0.22],
        peg_key: [0.98, 0.86, 0.20],
        peg_cap: [0.94, 0.34, 0.18],
        peg_lug: [0.24, 0.56, 0.96],
    },
    // 6: Sandstone / cobalt barrier / crimson socket / teal peg
    Palette {
        workbench: [0.50, 0.45, 0.36],
        barrier: [0.20, 0.40, 0.80],
        pillar: [0.48, 0.40, 0.52],
        socket: [0.78, 0.26, 0.32],
        socket_mark: [0.94, 0.84, 0.20],
        peg_shaft: [0.14, 0.64, 0.62],
        peg_key: [0.96, 0.78, 0.18],
        peg_cap: [0.92, 0.30, 0.24],
        peg_lug: [0.76, 0.86, 0.20],
    },
    // 7: Steel blue / marigold barrier / plum socket / amber-gold peg
    Palette {
        workbench: [0.28, 0.34, 0.43],
        barrier: [0.90, 0.62, 0.14],
        pillar: [0.56, 0.48, 0.42],
        socket: [0.54, 0.28, 0.68],
        socket_mark: [0.98, 0.84, 0.24],
        peg_shaft: [0.86, 0.62, 0.16],
        peg_key: [0.18, 0.82, 0.86],
        peg_cap: [0.92, 0.24, 0.34],
        peg_lug: [0.22, 0.84, 0.46],
    },
    // 8: Charcoal / cyan barrier / amber socket / cobalt peg
    Palette {
        workbench: [0.20, 0.23, 0.25],
        barrier: [0.16, 0.68, 0.78],
        pillar: [0.52, 0.38, 0.58],
        socket: [0.82, 0.56, 0.18],
        socket_mark: [0.94, 0.92, 0.30],
        peg_shaft: [0.24, 0.46, 0.92],
        peg_key: [0.96, 0.84, 0.20],
        peg_cap: [0.94, 0.30, 0.26],
        peg_lug: [0.24, 0.86, 0.56],
    },
    // 9: Warm bronze / emerald barrier / indigo socket / coral peg
    Palette {
        workbench: [0.38, 0.33, 0.29],
        barrier: [0.18, 0.66, 0.42],
        pillar: [0.46, 0.52, 0.56],
        socket: [0.28, 0.32, 0.78],
        socket_mark: [0.96, 0.80, 0.22],
        peg_shaft: [0.90, 0.36, 0.26],
        peg_key: [0.98, 0.86, 0.24],
        peg_cap: [0.20, 0.78, 0.88],
        peg_lug: [0.26, 0.84, 0.38],
    },
    // 10: Light ash / indigo barrier / teal socket / burgundy peg
    Palette {
        workbench: [0.54, 0.56, 0.58],
        barrier: [0.30, 0.28, 0.70],
        pillar: [0.54, 0.44, 0.52],
        socket: [0.16, 0.64, 0.50],
        socket_mark: [0.95, 0.86, 0.22],
        peg_shaft: [0.68, 0.18, 0.36],
        peg_key: [0.96, 0.80, 0.18],
        peg_cap: [0.18, 0.72, 0.92],
        peg_lug: [0.24, 0.82, 0.40],
    },
    // 11: Pewter / lime-olive barrier / coral socket / cyan-blue peg
    Palette {
        workbench: [0.32, 0.33, 0.37],
        barrier: [0.54, 0.72, 0.20],
        pillar: [0.60, 0.46, 0.40],
        socket: [0.84, 0.38, 0.26],
        socket_mark: [0.96, 0.88, 0.26],
        peg_shaft: [0.16, 0.58, 0.86],
        peg_key: [0.96, 0.84, 0.18],
        peg_cap: [0.94, 0.26, 0.54],
        peg_lug: [0.24, 0.86, 0.48],
    },
];

/// 6 completely disjoint unseen palettes for strict `dr_ood` held-out evaluation!
const DR_OOD_PALETTES: [Palette; 6] = [
    // 0: Arctic light-ice workbench + burgundy barrier + violet peg + cyan key
    Palette {
        workbench: [0.62, 0.66, 0.70],
        barrier: [0.58, 0.16, 0.32],
        pillar: [0.32, 0.46, 0.52],
        socket: [0.12, 0.52, 0.64],
        socket_mark: [0.98, 0.64, 0.18],
        peg_shaft: [0.46, 0.22, 0.78],
        peg_key: [0.18, 0.86, 0.90],
        peg_cap: [0.96, 0.44, 0.18],
        peg_lug: [0.76, 0.90, 0.18],
    },
    // 1: Desert terracotta floor + deep teal barrier + obsidian peg + magenta cap
    Palette {
        workbench: [0.56, 0.38, 0.28],
        barrier: [0.14, 0.46, 0.52],
        pillar: [0.36, 0.34, 0.44],
        socket: [0.76, 0.66, 0.18],
        socket_mark: [0.18, 0.78, 0.86],
        peg_shaft: [0.18, 0.22, 0.30],
        peg_key: [0.98, 0.90, 0.28],
        peg_cap: [0.90, 0.22, 0.62],
        peg_lug: [0.24, 0.88, 0.72],
    },
    // 2: Forest moss workbench + rose-coral barrier + gold socket + cyan peg
    Palette {
        workbench: [0.22, 0.36, 0.26],
        barrier: [0.86, 0.34, 0.52],
        pillar: [0.48, 0.52, 0.32],
        socket: [0.82, 0.64, 0.22],
        socket_mark: [0.94, 0.94, 0.94],
        peg_shaft: [0.14, 0.68, 0.84],
        peg_key: [0.98, 0.48, 0.16],
        peg_cap: [0.96, 0.88, 0.20],
        peg_lug: [0.84, 0.26, 0.76],
    },
    // 3: Warm cream ceramic floor + indigo barrier + copper socket + crimson peg
    Palette {
        workbench: [0.68, 0.64, 0.56],
        barrier: [0.22, 0.24, 0.58],
        pillar: [0.54, 0.32, 0.26],
        socket: [0.72, 0.40, 0.20],
        socket_mark: [0.16, 0.74, 0.62],
        peg_shaft: [0.76, 0.18, 0.24],
        peg_key: [0.20, 0.82, 0.92],
        peg_cap: [0.96, 0.82, 0.16],
        peg_lug: [0.18, 0.74, 0.36],
    },
    // 4: Deep plum workbench + chartreuse barrier + sky-blue socket + amber peg
    Palette {
        workbench: [0.28, 0.20, 0.34],
        barrier: [0.66, 0.78, 0.18],
        pillar: [0.26, 0.54, 0.62],
        socket: [0.24, 0.62, 0.92],
        socket_mark: [0.98, 0.42, 0.22],
        peg_shaft: [0.88, 0.52, 0.16],
        peg_key: [0.94, 0.94, 0.88],
        peg_cap: [0.20, 0.86, 0.56],
        peg_lug: [0.92, 0.24, 0.48],
    },
    // 5: Brushed olive-gold floor + cobalt barrier + magenta socket + teal peg
    Palette {
        workbench: [0.44, 0.46, 0.30],
        barrier: [0.18, 0.34, 0.74],
        pillar: [0.68, 0.36, 0.28],
        socket: [0.74, 0.24, 0.56],
        socket_mark: [0.96, 0.86, 0.22],
        peg_shaft: [0.14, 0.66, 0.62],
        peg_key: [0.98, 0.74, 0.18],
        peg_cap: [0.92, 0.26, 0.22],
        peg_lug: [0.88, 0.90, 0.24],
    },
];

#[derive(Clone, Copy)]
struct EpisodeStyle {
    palette: Palette,
    cam_dir: Vec3,
    wrist_cam_dir: Vec3,
    gain: f32,
    bias: f32,
    light: LightConfig,
}

fn sample_v2_light(mode: DomainRandMode, dr_seed: u64) -> LightConfig {
    if mode == DomainRandMode::Clean {
        return LightConfig::default();
    }
    let salt = match mode {
        DomainRandMode::Clean => 0,
        DomainRandMode::Dr => 0x5632_1168_7449_0001,
        DomainRandMode::DrOod => 0x5632_00D0_7449_9999,
    };
    let mut rng = Rng::new(dr_seed ^ salt);
    let az = rng.uniform(0.0, 2.0 * PI);
    let el = rng.uniform(25.0_f64.to_radians(), 78.0_f64.to_radians());
    let key_dir = Vec3::new(el.cos() * az.cos(), el.cos() * az.sin(), el.sin());
    let fill_az = az + rng.uniform(2.1, 4.1);
    let fill_el = rng.uniform(15.0_f64.to_radians(), 55.0_f64.to_radians());
    let fill_dir = Vec3::new(
        fill_el.cos() * fill_az.cos(),
        fill_el.cos() * fill_az.sin(),
        fill_el.sin(),
    );
    let ambient = rng.uniform(0.16, 0.34) as f32;
    let hemi_weight = rng.uniform(0.10, 0.24) as f32;
    let key_weight = rng.uniform(0.42, 0.68) as f32;
    let fill_weight = rng.uniform(0.10, 0.26) as f32;
    let spec_strength = if rng.uniform(0.0, 1.0) < 0.70 {
        rng.uniform(0.08, 0.42) as f32
    } else {
        0.0
    };
    let spec_shininess = rng.uniform(12.0, 48.0) as f32;
    let draw_edges = rng.uniform(0.0, 1.0) < 0.80;
    LightConfig {
        key_dir: Some(key_dir),
        fill_dir: Some(fill_dir),
        ambient,
        hemi_weight,
        key_weight,
        fill_weight,
        spec_strength,
        spec_shininess,
        draw_edges,
    }
}

fn sample_episode_style_with_lighting(
    mode: DomainRandMode,
    dr_seed: u64,
    v2_lighting: bool,
) -> EpisodeStyle {
    let mut style = sample_episode_style(mode, dr_seed);
    if v2_lighting {
        style.light = sample_v2_light(mode, dr_seed);
    }
    style
}

fn rotate_cam_dir(base: Vec3, delta_az_deg: f64, delta_el_deg: f64) -> Vec3 {
    let r = (base.x * base.x + base.y * base.y + base.z * base.z).sqrt();
    let horiz = (base.x * base.x + base.y * base.y).sqrt();
    let az = base.y.atan2(base.x) + delta_az_deg.to_radians();
    let el = base.z.atan2(horiz) + delta_el_deg.to_radians();
    let el_c = el.clamp(-1.35, -0.25);
    let h2 = r * el_c.cos();
    Vec3::new(h2 * az.cos(), h2 * az.sin(), r * el_c.sin())
}

fn sample_episode_style(mode: DomainRandMode, dr_seed: u64) -> EpisodeStyle {
    match mode {
        DomainRandMode::Clean => EpisodeStyle {
            palette: CLEAN_PALETTE,
            cam_dir: CANONICAL_CAM_DIR,
            wrist_cam_dir: CANONICAL_WRIST_CAM_DIR,
            gain: 1.0,
            bias: 0.0,
            light: LightConfig::default(),
        },
        DomainRandMode::Dr => {
            let mut rng = Rng::new(dr_seed ^ 0xD0C6_0001_5EED_CAFE);
            let base = DR_TRAIN_PALETTES[rng.usize_below(DR_TRAIN_PALETTES.len())];
            let amp = 0.03;
            let palette = Palette {
                workbench: jitter_rgb(base.workbench, &mut rng, amp),
                barrier: jitter_rgb(base.barrier, &mut rng, amp),
                pillar: jitter_rgb(base.pillar, &mut rng, amp),
                socket: jitter_rgb(base.socket, &mut rng, amp),
                socket_mark: jitter_rgb(base.socket_mark, &mut rng, amp),
                peg_shaft: jitter_rgb(base.peg_shaft, &mut rng, amp),
                peg_key: jitter_rgb(base.peg_key, &mut rng, amp),
                peg_cap: jitter_rgb(base.peg_cap, &mut rng, amp),
                peg_lug: jitter_rgb(base.peg_lug, &mut rng, amp),
            };
            let daz = rng.uniform(-8.0, 8.0);
            let del = rng.uniform(-5.0, 5.0);
            let gain = rng.uniform(0.90, 1.10) as f32;
            let bias = rng.uniform(-10.0, 10.0) as f32;
            EpisodeStyle {
                palette,
                cam_dir: rotate_cam_dir(CANONICAL_CAM_DIR, daz, del),
                wrist_cam_dir: rotate_cam_dir(CANONICAL_WRIST_CAM_DIR, daz, del),
                gain,
                bias,
                light: LightConfig::default(),
            }
        }
        DomainRandMode::DrOod => {
            let mut rng = Rng::new(dr_seed ^ 0x00D0_0D6D_BEEF_F00D);
            let base = DR_OOD_PALETTES[rng.usize_below(DR_OOD_PALETTES.len())];
            let amp = 0.04;
            let palette = Palette {
                workbench: jitter_rgb(base.workbench, &mut rng, amp),
                barrier: jitter_rgb(base.barrier, &mut rng, amp),
                pillar: jitter_rgb(base.pillar, &mut rng, amp),
                socket: jitter_rgb(base.socket, &mut rng, amp),
                socket_mark: jitter_rgb(base.socket_mark, &mut rng, amp),
                peg_shaft: jitter_rgb(base.peg_shaft, &mut rng, amp),
                peg_key: jitter_rgb(base.peg_key, &mut rng, amp),
                peg_cap: jitter_rgb(base.peg_cap, &mut rng, amp),
                peg_lug: jitter_rgb(base.peg_lug, &mut rng, amp),
            };
            let daz = rng.uniform(-12.0, 12.0);
            let del = rng.uniform(-7.0, 7.0);
            let gain = rng.uniform(0.85, 1.15) as f32;
            let bias = rng.uniform(-16.0, 16.0) as f32;
            EpisodeStyle {
                palette,
                cam_dir: rotate_cam_dir(CANONICAL_CAM_DIR, daz, del),
                wrist_cam_dir: rotate_cam_dir(CANONICAL_WRIST_CAM_DIR, daz, del),
                gain,
                bias,
                light: LightConfig::default(),
            }
        }
    }
}

fn apply_photometric(rgb: &mut [u8], gain: f32, bias: f32) {
    if (gain - 1.0).abs() < 1e-4 && bias.abs() < 1e-4 {
        return;
    }
    for px in rgb.iter_mut() {
        let v = (*px as f32) * gain + bias;
        *px = v.clamp(0.0, 255.0) as u8;
    }
}

// ---------------------------------------------------------------------------
// 6-DoF Keyed Mechanical Assembly Assets
// ---------------------------------------------------------------------------

pub struct Dock6dAssets {
    workbench_base: PolyMesh,
    barrier: PolyMesh,
    pillar: PolyMesh,
    obstacle_col: PolyMesh,
    socket_col: PolyMesh,
    socket_mark: PolyMesh,
    peg_col_template: PolyMesh,
    peg_shaft_vis: PolyMesh,
    peg_key_vis: PolyMesh,
    peg_cap_vis: PolyMesh,
    peg_lug_vis: PolyMesh,
    shadow_disc: PolyMesh,
}

impl Dock6dAssets {
    pub fn new() -> Self {
        // 1. Workbench floor (4.4 x 4.4, top surface at z = 0.0)
        let mut workbench_base = make_box(4.4, 4.4, 0.16, 1);
        workbench_base.translate(Vec3::new(0.0, 0.0, -0.08));

        // 2. Central Obstacle Barrier: centered at (-0.07, 0.04, 0.33), size (0.30, 1.64, 0.66)
        let mut barrier = make_box(0.30, 1.64, 0.66, 2);
        barrier.translate(Vec3::new(-0.07, 0.04, 0.33));

        // 3. Secondary Clutter Pillar: cylinder at (0.24, -0.60, 0.36), r = 0.14, h = 0.72
        let mut pillar = make_cylinder(0.14, 0.72, 20, 3);
        pillar.translate(Vec3::new(0.24, -0.60, 0.36));

        let mut obstacle_col = barrier.clone();
        obstacle_col.append_mesh(&pillar);

        // 4. Keyed Socket Collar seated at (0.84, 0.36, 0.0..0.36)
        // Outer cylinder r_out = 0.38, h = 0.36
        let mut outer = make_cylinder(0.38, 0.36, 32, 10);
        outer.translate(Vec3::new(0.0, 0.0, 0.18));
        // Subtract bore r_in = 0.175, h = 0.44
        let mut bore = make_cylinder(0.175, 0.44, 32, 11);
        bore.translate(Vec3::new(0.0, 0.0, 0.18));
        // Subtract +X keyway slot: 0.19 x 0.115 x 0.42 centered at x = +0.175
        let mut slot = make_box(0.19, 0.115, 0.42, 12);
        slot.translate(Vec3::new(0.175, 0.0, 0.18));

        let ring = boolean_op(&outer, &bore, BoolOp::Difference, None, 101)
            .expect("dock6d socket outer - bore CSG failed");
        let mut socket_col = boolean_op(&ring, &slot, BoolOp::Difference, None, 102)
            .expect("dock6d socket ring - keyway CSG failed");
        socket_col.translate(Vec3::new(SOCKET_GOAL[0], SOCKET_GOAL[1], 0.0));

        // Exterior visual +X keyway alignment tab on workbench (non-colliding landmark)
        let mut socket_mark = make_box(0.12, 0.10, 0.04, 13);
        socket_mark.translate(Vec3::new(SOCKET_GOAL[0] + 0.44, SOCKET_GOAL[1], 0.02));

        // 5. Asymmetric Keyed T-Peg (centered at local origin (0, 0, 0))
        // Shaft: r = 0.14, h = 0.44 (z in [-0.22, +0.22])
        let peg_shaft_vis = make_cylinder(0.14, 0.44, 24, 20);
        // Key rib: 0.14 x 0.075 x 0.36 centered at x = +0.165 (x in [0.095, 0.235], z in [-0.18, +0.18])
        let mut peg_key_vis = make_box(0.14, 0.075, 0.36, 21);
        peg_key_vis.translate(Vec3::new(0.165, 0.0, 0.0));

        // Collision mesh = exact CSG union of shaft + key rib (single watertight solid!)
        let peg_col_template = boolean_op(&peg_shaft_vis, &peg_key_vis, BoolOp::Union, None, 103)
            .expect("dock6d peg shaft U key_rib CSG failed");

        // High-contrast top alignment cap (+Z end, z in [0.20, 0.29]) + bold +X pointer bar
        let mut peg_cap_vis = make_cylinder(0.17, 0.085, 24, 22);
        peg_cap_vis.translate(Vec3::new(0.0, 0.0, 0.245));
        let mut cap_nose = make_box(0.26, 0.085, 0.085, 23);
        cap_nose.translate(Vec3::new(0.18, 0.0, 0.245));
        peg_cap_vis.append_mesh(&cap_nose);

        // Distinct +Y side marker lug (local z in [0.10, 0.22] -> world z in [0.40, 0.52] at goal, above socket top 0.36)
        let mut peg_lug_vis = make_box(0.10, 0.22, 0.12, 24);
        peg_lug_vis.translate(Vec3::new(0.0, 0.20, 0.16));

        // Ground drop-shadow disc under peg for unambiguous Z height cue
        let shadow_disc = make_cylinder(0.17, 0.015, 16, 25);

        Self {
            workbench_base,
            barrier,
            pillar,
            obstacle_col,
            socket_col,
            socket_mark,
            peg_col_template,
            peg_shaft_vis,
            peg_key_vis,
            peg_cap_vis,
            peg_lug_vis,
            shadow_disc,
        }
    }

    fn transform_mesh(template: &PolyMesh, pose: &[f64; 6]) -> PolyMesh {
        let mut m = template.clone();
        m.rotate_deg(
            pose[3].to_degrees(),
            pose[4].to_degrees(),
            pose[5].to_degrees(),
        );
        m.translate(Vec3::new(pose[0], pose[1], pose[2]));
        m
    }

    /// Compute signed BVH clearance and 4-way contact class:
    /// `0 = Disjoint (d >= 0.16)`, `1 = NearGap (0.045 <= d < 0.16)`,
    /// `2 = TightSeat/Flush (0 <= d < 0.045, non-intersecting)`, `3 = Intersecting (clr < 0)`.
    fn eval_bvh_pair(peg_col: &PolyMesh, target: &PolyMesh, is_socket: bool) -> (f64, f64, ContactKind) {
        let (kind, _) = classify_contact(peg_col, target, 0.05);
        if kind == ContactKind::Intersecting {
            // Smooth negative signed penetration proxy (guaranteed < 0)
            let pen = if is_socket {
                let bba = peg_col.aabb();
                let bbb = target.aabb();
                let ovx = (bba.max.x.min(bbb.max.x) - bba.min.x.max(bbb.min.x)).max(0.0);
                let ovy = (bba.max.y.min(bbb.max.y) - bba.min.y.max(bbb.min.y)).max(0.0);
                let ovz = (bba.max.z.min(bbb.max.z) - bba.min.z.max(bbb.min.z)).max(0.0);
                -(0.015 + 0.12 * ovx.min(ovy).min(ovz))
            } else {
                let bba = peg_col.aabb();
                let bbb = target.aabb();
                let ovx = (bba.max.x.min(bbb.max.x) - bba.min.x.max(bbb.min.x)).max(0.0);
                let ovy = (bba.max.y.min(bbb.max.y) - bba.min.y.max(bbb.min.y)).max(0.0);
                let ovz = (bba.max.z.min(bbb.max.z) - bba.min.z.max(bbb.min.z)).max(0.0);
                -(0.015 + 0.20 * ovx.min(ovy).min(ovz))
            };
            (pen, 3.0, kind)
        } else {
            let clr = clearance(peg_col, target).min_distance;
            let class_id = if kind == ContactKind::FlushContact || clr < 0.065 {
                2.0
            } else if clr < 0.22 {
                1.0
            } else {
                0.0
            };
            (clr, class_id, kind)
        }
    }

    pub fn eval_state(&self, raw_pose: &[f64]) -> ([f64; 18], ContactKind, ContactKind) {
        let p = clamp_pose(raw_pose);
        let peg_col = Self::transform_mesh(&self.peg_col_template, &p);

        let (sock_clr, sock_cls, sock_kind) = Self::eval_bvh_pair(&peg_col, &self.socket_col, true);
        let (obs_clr, obs_cls, obs_kind) = Self::eval_bvh_pair(&peg_col, &self.obstacle_col, false);

        let dx = p[0] - SOCKET_GOAL[0];
        let dy = p[1] - SOCKET_GOAL[1];
        let dz = p[2] - SOCKET_GOAL[2];
        let pos_err = (dx * dx + dy * dy + dz * dz).sqrt();
        let rot_err_deg = so3_geodesic_deg(p[3], p[4], p[5]);

        let state = [
            p[0],
            p[1],
            p[2],
            p[3],
            p[4],
            p[5],
            p[3].sin(),
            p[3].cos(),
            p[4].sin(),
            p[4].cos(),
            p[5].sin(),
            p[5].cos(),
            sock_clr,
            obs_clr,
            sock_cls,
            obs_cls,
            pos_err,
            rot_err_deg,
        ];
        (state, sock_kind, obs_kind)
    }

    /// Physical 6-axis wrist proximity & contact-compliance sensor computed from exact BVH.
    ///
    /// Returns `[sock_prox, obs_prox, sock_contact_load, compliance_fx, compliance_fy, compliance_tz_yaw]`:
    /// - `sock_prox`, `obs_prox`: short-range proximity in `[0, 1]` (strictly `0.0` beyond `0.25` units).
    /// - `sock_contact_load`: contact/jamming force magnitude in `[0, 1]`.
    /// - `compliance_fx`, `compliance_fy`, `compliance_tz_yaw`: local BVH clearance gradients in `[-1, 1]`
    ///   that activate ONLY within `0.15` units of the socket rim (zero oracle leakage across the workspace).
    pub fn eval_wrist_contact_sensor(&self, raw_pose: &[f64], state: &[f64; 18]) -> [f64; 6] {
        let p = clamp_pose(raw_pose);
        let sock_clr = state[12];
        let obs_clr = state[13];

        let sock_prox = if sock_clr <= 0.0 {
            1.0
        } else {
            (1.0 - sock_clr / 0.25).clamp(0.0, 1.0)
        };
        let obs_prox = if obs_clr <= 0.0 {
            1.0
        } else {
            (1.0 - obs_clr / 0.25).clamp(0.0, 1.0)
        };
        let sock_contact_load = if sock_clr < 0.0 {
            (-sock_clr * 18.0).clamp(0.25, 1.0)
        } else if sock_clr < 0.035 {
            (0.20 * (1.0 - sock_clr / 0.035)).clamp(0.0, 0.20)
        } else {
            0.0
        };

        let mut comp_fx = 0.0;
        let mut comp_fy = 0.0;
        let mut comp_tz = 0.0;
        if sock_clr < 0.15 {
            let eps_xy = 0.025;
            let eps_yaw = 0.09; // ~5 deg
            let eval_clr = |cand: [f64; 6]| -> f64 {
                let col = Self::transform_mesh(&self.peg_col_template, &cand);
                Self::eval_bvh_pair(&col, &self.socket_col, true).0
            };

            let mut px_p = p;
            px_p[0] += eps_xy;
            let mut px_m = p;
            px_m[0] -= eps_xy;
            comp_fx = ((eval_clr(px_p) - eval_clr(px_m)) / (2.0 * eps_xy)).clamp(-1.0, 1.0);

            let mut py_p = p;
            py_p[1] += eps_xy;
            let mut py_m = p;
            py_m[1] -= eps_xy;
            comp_fy = ((eval_clr(py_p) - eval_clr(py_m)) / (2.0 * eps_xy)).clamp(-1.0, 1.0);

            let mut pw_p = p;
            pw_p[5] = wrap_angle(pw_p[5] + eps_yaw);
            let mut pw_m = p;
            pw_m[5] = wrap_angle(pw_m[5] - eps_yaw);
            comp_tz = ((eval_clr(pw_p) - eval_clr(pw_m)) / (2.0 * eps_yaw) * 2.0).clamp(-1.0, 1.0);
        }

        [
            sock_prox,
            obs_prox,
            sock_contact_load,
            comp_fx,
            comp_fy,
            comp_tz,
        ]
    }

    fn build_scene_mesh(&self, p: &[f64; 6], pal: &Palette) -> PolyMesh {
        let mut scene = self.workbench_base.clone();
        scene.assign_material(mat_rgb("workbench", pal.workbench, 0.10, 0.58), None);

        let mut bar = self.barrier.clone();
        bar.assign_material(mat_rgb("barrier", pal.barrier, 0.18, 0.42), None);
        scene.append_mesh(&bar);

        let mut pil = self.pillar.clone();
        pil.assign_material(mat_rgb("pillar", pal.pillar, 0.25, 0.38), None);
        scene.append_mesh(&pil);

        let mut sock = self.socket_col.clone();
        sock.assign_material(mat_rgb("socket", pal.socket, 0.20, 0.36), None);
        scene.append_mesh(&sock);

        let mut smark = self.socket_mark.clone();
        smark.assign_material(mat_rgb("socket_mark", pal.socket_mark, 0.15, 0.40), None);
        scene.append_mesh(&smark);

        let mut sh = self.shadow_disc.clone();
        sh.translate(Vec3::new(p[0], p[1], 0.008));
        let sh_rgb = [
            pal.workbench[0] * 0.48,
            pal.workbench[1] * 0.48,
            pal.workbench[2] * 0.48,
        ];
        sh.assign_material(mat_rgb("shadow", sh_rgb, 0.0, 0.9), None);
        scene.append_mesh(&sh);

        let mut shaft = Self::transform_mesh(&self.peg_shaft_vis, p);
        shaft.assign_material(mat_rgb("peg_shaft", pal.peg_shaft, 0.22, 0.35), None);
        scene.append_mesh(&shaft);

        let mut key = Self::transform_mesh(&self.peg_key_vis, p);
        key.assign_material(mat_rgb("peg_key", pal.peg_key, 0.25, 0.32), None);
        scene.append_mesh(&key);

        let mut cap = Self::transform_mesh(&self.peg_cap_vis, p);
        cap.assign_material(mat_rgb("peg_cap", pal.peg_cap, 0.18, 0.36), None);
        scene.append_mesh(&cap);

        let mut lug = Self::transform_mesh(&self.peg_lug_vis, p);
        lug.assign_material(mat_rgb("peg_lug", pal.peg_lug, 0.18, 0.36), None);
        scene.append_mesh(&lug);

        scene
    }

    fn render_with_style_dual_rgbd(
        &self,
        raw_pose: &[f64],
        style: &EpisodeStyle,
        size: usize,
        include_wrist: bool,
        include_depth: bool,
    ) -> Result<RenderedFrame, String> {
        let p = clamp_pose(raw_pose);
        let (state, _, _) = self.eval_state(&p);
        let scene = self.build_scene_mesh(&p, &style.palette);

        let (mut rgb, depth) = if include_depth {
            let (r, d) = render_camera_rgbd(
                &scene,
                size,
                style.cam_dir,
                Vec3::Z,
                Some(DOCK6D_BOUNDS),
                &style.light,
            )?;
            (r, Some(d))
        } else if style.light.key_dir.is_none()
            && style.light.fill_dir.is_none()
            && style.light.spec_strength <= 1e-5
            && style.light.draw_edges
            && (style.light.ambient - 0.24).abs() < 1e-5
        {
            (
                render_camera_rgb(&scene, size, style.cam_dir, Vec3::Z, Some(DOCK6D_BOUNDS))?,
                None,
            )
        } else {
            let (r, _) = render_camera_rgbd(
                &scene,
                size,
                style.cam_dir,
                Vec3::Z,
                Some(DOCK6D_BOUNDS),
                &style.light,
            )?;
            (r, None)
        };
        apply_photometric(&mut rgb, style.gain, style.bias);

        let (wrist_rgb, wrist_depth) = if include_wrist {
            let wrist_bounds = (
                [p[0] - 0.44, p[1] - 0.44, p[2] - 0.36],
                [p[0] + 0.44, p[1] + 0.44, p[2] + 0.44],
            );
            let (mut wrgb, wd) = if include_depth {
                let (r, d) = render_camera_rgbd(
                    &scene,
                    size,
                    style.wrist_cam_dir,
                    Vec3::Z,
                    Some(wrist_bounds),
                    &style.light,
                )?;
                (r, Some(d))
            } else {
                let (r, _) = render_camera_rgbd(
                    &scene,
                    size,
                    style.wrist_cam_dir,
                    Vec3::Z,
                    Some(wrist_bounds),
                    &style.light,
                )?;
                (r, None)
            };
            apply_photometric(&mut wrgb, style.gain, style.bias);
            (Some(wrgb), wd)
        } else {
            (None, None)
        };

        Ok(RenderedFrame {
            rgb,
            depth,
            wrist_rgb,
            wrist_depth,
            state,
        })
    }

    /// Rigid-body barrier physics step: reject step if candidate pose intersects barrier/pillar.
    pub fn step(&self, pose: &[f64; 6], action: &[f64]) -> ([f64; 6], bool) {
        let mut cand = [0.0f64; 6];
        for i in 0..6 {
            let a = action.get(i).copied().unwrap_or(0.0).clamp(-1.0, 1.0);
            cand[i] = pose[i] + a * ACTION_SCALE[i];
        }
        cand = clamp_pose(&cand);
        let cand_col = Self::transform_mesh(&self.peg_col_template, &cand);
        let (kind_obs, _) = classify_contact(&cand_col, &self.obstacle_col, 0.02);
        if kind_obs == ContactKind::Intersecting {
            (*pose, true)
        } else {
            (cand, false)
        }
    }

    fn sample_init(&self, rng: &mut Rng) -> [f64; 6] {
        // 28% near-socket keyed interaction starts (populates TightSeat, NearGap & Intersecting),
        // 72% full workspace exploration (left start zone, over barrier, clutter pillar, right side).
        let near_socket = rng.uniform(0.0, 1.0) < 0.28;
        for _ in 0..64 {
            let pose = if near_socket {
                let exact_aligned = rng.uniform(0.0, 1.0) < 0.35;
                if exact_aligned {
                    [
                        SOCKET_GOAL[0] + rng.uniform(-0.08, 0.08),
                        SOCKET_GOAL[1] + rng.uniform(-0.08, 0.08),
                        rng.uniform(0.28, 0.72),
                        rng.uniform(-0.14, 0.14),
                        rng.uniform(-0.14, 0.14),
                        rng.uniform(-0.18, 0.18),
                    ]
                } else {
                    [
                        SOCKET_GOAL[0] + rng.uniform(-0.42, 0.38),
                        SOCKET_GOAL[1] + rng.uniform(-0.42, 0.42),
                        rng.uniform(0.28, 0.85),
                        rng.uniform(-WORK_RP, WORK_RP),
                        rng.uniform(-WORK_RP, WORK_RP),
                        rng.uniform(-PI, PI),
                    ]
                }
            } else {
                [
                    rng.uniform(WORK_X[0], WORK_X[1]),
                    rng.uniform(WORK_Y[0], WORK_Y[1]),
                    rng.uniform(WORK_Z[0], WORK_Z[1]),
                    rng.uniform(-WORK_RP, WORK_RP),
                    rng.uniform(-WORK_RP, WORK_RP),
                    rng.uniform(-PI, PI),
                ]
            };
            let p = clamp_pose(&pose);
            let col = Self::transform_mesh(&self.peg_col_template, &p);
            let (kind_obs, _) = classify_contact(&col, &self.obstacle_col, 0.02);
            if kind_obs != ContactKind::Intersecting {
                return p;
            }
        }
        [-0.85, 0.0, 0.80, 0.0, 0.0, 0.0]
    }
}

struct RenderedFrame {
    rgb: Vec<u8>,
    depth: Option<Vec<u8>>,
    wrist_rgb: Option<Vec<u8>>,
    wrist_depth: Option<Vec<u8>>,
    state: [f64; 18],
}

pub struct Dock6dGenOptions {
    pub episodes: usize,
    pub steps: usize,
    pub size: usize,
    pub seed: u64,
    pub domain_rand: DomainRandMode,
    pub per_frame_dr: bool,
    pub paired_clean: bool,
    pub include_wrist: bool,
    pub include_rgbd: bool,
    pub v2_lighting: bool,
    pub out_dir: PathBuf,
}

fn write_f32_le<W: Write>(w: &mut W, vals: &[f32]) -> io::Result<()> {
    for &v in vals {
        w.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Subcommand 1: `generate-dock6d`
// ---------------------------------------------------------------------------

#[derive(Serialize)]
struct Dock6dMeta {
    env: String,
    domain_rand: String,
    episodes: usize,
    steps: usize,
    total_frames: usize,
    size: usize,
    action_dim: usize,
    state_dim: usize,
    contact_sensor_dim: usize,
    rgbd: bool,
    v2_lighting: bool,
    state_names: Vec<&'static str>,
    seed: u64,
    threads: usize,
    elapsed_sec: f64,
    fps: f64,
    sock_contact_counts: [usize; 4],
    barrier_collision_steps: usize,
}

struct ChunkOut {
    tid: usize,
    pixels: Vec<u8>,
    depth: Vec<u8>,
    wrist_pixels: Vec<u8>,
    wrist_depth: Vec<u8>,
    pixels_clean: Vec<u8>,
    actions: Vec<f32>,
    states: Vec<f32>,
    contact_sensors: Vec<f32>,
    sock_counts: [usize; 4],
    bar_cols: usize,
}

pub fn generate_dock6d(opts: Dock6dGenOptions) -> Result<(), String> {
    let Dock6dGenOptions {
        episodes,
        steps,
        size,
        seed,
        domain_rand,
        per_frame_dr,
        paired_clean,
        include_wrist,
        include_rgbd,
        v2_lighting,
        out_dir,
    } = opts;
    fs::create_dir_all(&out_dir).map_err(|e| e.to_string())?;
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(episodes.max(1));

    let t0 = Instant::now();
    let per_thread = episodes.div_ceil(threads);
    let mut chunk_results: Vec<ChunkOut> = Vec::with_capacity(threads);

    std::thread::scope(|s| -> Result<(), String> {
        let mut handles = Vec::with_capacity(threads);
        for tid in 0..threads {
            let ep_start = tid * per_thread;
            let ep_end = ((tid + 1) * per_thread).min(episodes);
            if ep_start >= ep_end {
                continue;
            }
            handles.push(s.spawn(move || -> Result<ChunkOut, String> {
                let assets = Dock6dAssets::new();
                let clean_style = sample_episode_style(DomainRandMode::Clean, 0);
                let count = ep_end - ep_start;
                let mut pixels = Vec::with_capacity(count * steps * size * size * 3);
                let mut depth = if include_rgbd {
                    Vec::with_capacity(count * steps * size * size)
                } else {
                    Vec::new()
                };
                let mut wrist_pixels = if include_wrist {
                    Vec::with_capacity(count * steps * size * size * 3)
                } else {
                    Vec::new()
                };
                let mut wrist_depth = if include_wrist && include_rgbd {
                    Vec::with_capacity(count * steps * size * size)
                } else {
                    Vec::new()
                };
                let mut pixels_clean = if paired_clean {
                    Vec::with_capacity(count * steps * size * size * 3)
                } else {
                    Vec::new()
                };
                let mut actions = Vec::with_capacity(count * steps * ACTION_DIM);
                let mut states = Vec::with_capacity(count * steps * STATE_DIM);
                let mut contact_sensors = if include_rgbd {
                    Vec::with_capacity(count * steps * CONTACT_SENSOR_DIM)
                } else {
                    Vec::new()
                };
                let mut sock_counts = [0usize; 4];
                let mut bar_cols = 0usize;

                for ep in ep_start..ep_end {
                    let ep_seed = seed
                        .wrapping_mul(1_000_003)
                        .wrapping_add((ep as u64).wrapping_mul(131) + 29);
                    let mut rng = Rng::new(ep_seed);
                    let style = sample_episode_style_with_lighting(domain_rand, ep_seed, v2_lighting);
                    let mut pose = assets.sample_init(&mut rng);

                    let mut drift = [0.0f64; ACTION_DIM];
                    for d in &mut drift {
                        *d = rng.uniform(-1.0, 1.0);
                    }
                    // 20% of episodes gently bias toward the socket so insertion transitions appear organically
                    let socket_guided = rng.uniform(0.0, 1.0) < 0.20;

                    for step_idx in 0..steps {
                        let frame_style = if per_frame_dr && domain_rand != DomainRandMode::Clean {
                            let f_seed = ep_seed
                                .wrapping_mul(6364136223846793005)
                                .wrapping_add((step_idx as u64).wrapping_mul(1_000_003) + 97);
                            sample_episode_style_with_lighting(domain_rand, f_seed, v2_lighting)
                        } else {
                            style
                        };
                        let frame = assets.render_with_style_dual_rgbd(
                            &pose,
                            &frame_style,
                            size,
                            include_wrist,
                            include_rgbd,
                        )?;
                        pixels.extend_from_slice(&frame.rgb);
                        if let Some(ref d) = frame.depth {
                            depth.extend_from_slice(d);
                        }
                        if let Some(ref w) = frame.wrist_rgb {
                            wrist_pixels.extend_from_slice(w);
                        }
                        if let Some(ref wd) = frame.wrist_depth {
                            wrist_depth.extend_from_slice(wd);
                        }
                        if paired_clean {
                            let cframe = assets.render_with_style_dual_rgbd(
                                &pose,
                                &clean_style,
                                size,
                                false,
                                false,
                            )?;
                            pixels_clean.extend_from_slice(&cframe.rgb);
                        }
                        for &v in &frame.state {
                            states.push(v as f32);
                        }
                        if include_rgbd {
                            let cs = assets.eval_wrist_contact_sensor(&pose, &frame.state);
                            for &v in &cs {
                                contact_sensors.push(v as f32);
                            }
                        }
                        let cls = (frame.state[14].round() as usize).min(3);
                        sock_counts[cls] += 1;

                        let mut act = [0.0f64; ACTION_DIM];
                        if step_idx + 1 < steps {
                            if socket_guided {
                                // Smooth noisy motion toward socket + alignment
                                let target_z = if pose[0] < 0.40 { 1.15 } else { SOCKET_GOAL[2] };
                                let targ = [
                                    SOCKET_GOAL[0],
                                    SOCKET_GOAL[1],
                                    target_z,
                                    0.0,
                                    0.0,
                                    0.0,
                                ];
                                for i in 0..ACTION_DIM {
                                    let diff = if i == 5 {
                                        wrap_angle(targ[i] - pose[i])
                                    } else {
                                        targ[i] - pose[i]
                                    };
                                    let raw = diff / ACTION_SCALE[i] + rng.uniform(-0.35, 0.35);
                                    act[i] = raw.clamp(-1.0, 1.0);
                                }
                            } else {
                                if rng.uniform(0.0, 1.0) < 0.28 {
                                    for d in &mut drift {
                                        *d = rng.uniform(-1.0, 1.0);
                                    }
                                }
                                for i in 0..ACTION_DIM {
                                    act[i] = (0.55 * drift[i] + 0.45 * rng.uniform(-1.0, 1.0))
                                        .clamp(-1.0, 1.0);
                                }
                            }
                            let (next_pose, col) = assets.step(&pose, &act);
                            if col {
                                bar_cols += 1;
                            }
                            pose = next_pose;
                        }
                        for &a in &act {
                            actions.push(a as f32);
                        }
                    }
                }
                Ok(ChunkOut {
                    tid,
                    pixels,
                    depth,
                    wrist_pixels,
                    wrist_depth,
                    pixels_clean,
                    actions,
                    states,
                    contact_sensors,
                    sock_counts,
                    bar_cols,
                })
            }));
        }
        for h in handles {
            let chunk = h
                .join()
                .map_err(|_| "dock6d worker thread panicked".to_string())??;
            chunk_results.push(chunk);
        }
        Ok(())
    })?;
    chunk_results.sort_by_key(|c| c.tid);

    let mut px_f = BufWriter::new(File::create(out_dir.join("pixels.bin")).map_err(|e| e.to_string())?);
    let mut dp_f = if include_rgbd {
        Some(BufWriter::new(
            File::create(out_dir.join("depth.bin")).map_err(|e| e.to_string())?,
        ))
    } else {
        None
    };
    let mut wpx_f = if include_wrist {
        Some(BufWriter::new(
            File::create(out_dir.join("wrist_pixels.bin")).map_err(|e| e.to_string())?,
        ))
    } else {
        None
    };
    let mut wdp_f = if include_wrist && include_rgbd {
        Some(BufWriter::new(
            File::create(out_dir.join("wrist_depth.bin")).map_err(|e| e.to_string())?,
        ))
    } else {
        None
    };
    let mut px_cf = if paired_clean {
        Some(BufWriter::new(
            File::create(out_dir.join("pixels_clean.bin")).map_err(|e| e.to_string())?,
        ))
    } else {
        None
    };
    let mut cs_f = if include_rgbd {
        Some(BufWriter::new(
            File::create(out_dir.join("contact_sensor.bin")).map_err(|e| e.to_string())?,
        ))
    } else {
        None
    };
    let mut ac_f = BufWriter::new(File::create(out_dir.join("actions.bin")).map_err(|e| e.to_string())?);
    let mut st_f = BufWriter::new(File::create(out_dir.join("states.bin")).map_err(|e| e.to_string())?);

    let mut sock_counts = [0usize; 4];
    let mut bar_cols = 0usize;
    for chunk in chunk_results {
        px_f.write_all(&chunk.pixels).map_err(|e| e.to_string())?;
        if let Some(ref mut df) = dp_f {
            df.write_all(&chunk.depth).map_err(|e| e.to_string())?;
        }
        if let Some(ref mut wf) = wpx_f {
            wf.write_all(&chunk.wrist_pixels).map_err(|e| e.to_string())?;
        }
        if let Some(ref mut wdf) = wdp_f {
            wdf.write_all(&chunk.wrist_depth).map_err(|e| e.to_string())?;
        }
        if let Some(ref mut cf) = px_cf {
            cf.write_all(&chunk.pixels_clean).map_err(|e| e.to_string())?;
        }
        if let Some(ref mut csf) = cs_f {
            write_f32_le(csf, &chunk.contact_sensors).map_err(|e| e.to_string())?;
        }
        write_f32_le(&mut ac_f, &chunk.actions).map_err(|e| e.to_string())?;
        write_f32_le(&mut st_f, &chunk.states).map_err(|e| e.to_string())?;
        for k in 0..4 {
            sock_counts[k] += chunk.sock_counts[k];
        }
        bar_cols += chunk.bar_cols;
    }
    px_f.flush().map_err(|e| e.to_string())?;
    if let Some(ref mut df) = dp_f {
        df.flush().map_err(|e| e.to_string())?;
    }
    if let Some(ref mut wf) = wpx_f {
        wf.flush().map_err(|e| e.to_string())?;
    }
    if let Some(ref mut wdf) = wdp_f {
        wdf.flush().map_err(|e| e.to_string())?;
    }
    if let Some(ref mut cf) = px_cf {
        cf.flush().map_err(|e| e.to_string())?;
    }
    if let Some(ref mut csf) = cs_f {
        csf.flush().map_err(|e| e.to_string())?;
    }
    ac_f.flush().map_err(|e| e.to_string())?;
    st_f.flush().map_err(|e| e.to_string())?;

    let elapsed = t0.elapsed().as_secs_f64();
    let total_frames = episodes * steps;
    let meta = Dock6dMeta {
        env: "dock6d".to_string(),
        domain_rand: domain_rand.as_str().to_string(),
        episodes,
        steps,
        total_frames,
        size,
        action_dim: ACTION_DIM,
        state_dim: STATE_DIM,
        contact_sensor_dim: if include_rgbd { CONTACT_SENSOR_DIM } else { 0 },
        rgbd: include_rgbd,
        v2_lighting,
        state_names: vec![
            "x",
            "y",
            "z",
            "roll",
            "pitch",
            "yaw",
            "sin_r",
            "cos_r",
            "sin_p",
            "cos_p",
            "sin_y",
            "cos_y",
            "sock_clr",
            "obs_clr",
            "sock_contact",
            "obs_contact",
            "pos_err",
            "rot_err_deg",
        ],
        seed,
        threads,
        elapsed_sec: (elapsed * 1000.0).round() / 1000.0,
        fps: (total_frames as f64 / elapsed.max(1e-9)).round(),
        sock_contact_counts: sock_counts,
        barrier_collision_steps: bar_cols,
    };
    let meta_json = serde_json::to_string_pretty(&meta).map_err(|e| e.to_string())?;
    fs::write(out_dir.join("meta.json"), &meta_json).map_err(|e| e.to_string())?;
    println!("{meta_json}");
    Ok(())
}

// ---------------------------------------------------------------------------
// Subcommand 2: `server-dock6d` (JSON-lines stdio server)
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct Dock6dServerReq {
    cmd: String,
    #[serde(default)]
    pose: Vec<f64>,
    #[serde(default = "default_dr")]
    domain_rand: String,
    #[serde(default)]
    dr_seed: u64,
    #[serde(default = "default_size_128")]
    size: usize,
    #[serde(default)]
    wrist: bool,
    #[serde(default)]
    rgbd: bool,
    #[serde(default)]
    v2_lighting: bool,
    #[serde(default)]
    contact_sensor: bool,
    #[serde(default)]
    action: Vec<f64>,
}

fn default_dr() -> String {
    "clean".to_string()
}

fn default_size_128() -> usize {
    128
}

#[derive(Serialize)]
struct ResetResp {
    ok: bool,
    state: [f64; 18],
    goal_rgb_b64: String,
    rgb_b64: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    goal_depth_b64: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    depth_b64: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    goal_wrist_rgb_b64: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    wrist_rgb_b64: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    goal_wrist_depth_b64: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    wrist_depth_b64: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    contact_sensor: Option<[f64; 6]>,
}

#[derive(Serialize)]
struct StepResp {
    ok: bool,
    state: [f64; 18],
    barrier_collision: bool,
    rgb_b64: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    depth_b64: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    wrist_rgb_b64: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    wrist_depth_b64: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    contact_sensor: Option<[f64; 6]>,
}

pub fn run_server_dock6d() -> Result<(), String> {
    let assets = Dock6dAssets::new();
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());

    let mut cur_pose: [f64; 6] = [-0.85, 0.0, 0.55, 0.0, 0.0, 0.0];
    let mut cur_style = sample_episode_style(DomainRandMode::Clean, 0);
    let mut cur_size: usize = 128;
    let mut cur_wrist: bool = false;
    let mut cur_rgbd: bool = false;
    let mut cur_contact_sensor: bool = false;

    for line in stdin.lock().lines() {
        let line = line.map_err(|e| e.to_string())?;
        if line.trim().is_empty() {
            continue;
        }
        let req: Dock6dServerReq =
            serde_json::from_str(&line).map_err(|e| format!("bad dock6d json: {e}"))?;
        match req.cmd.as_str() {
            "quit" => {
                writeln!(out, "{{\"ok\":true}}").map_err(|e| e.to_string())?;
                out.flush().map_err(|e| e.to_string())?;
                break;
            }
            "reset" => {
                if req.pose.len() != 6 {
                    return Err(format!("reset requires 6-element pose, got {}", req.pose.len()));
                }
                let mode = DomainRandMode::parse(&req.domain_rand)?;
                cur_style = sample_episode_style_with_lighting(mode, req.dr_seed, req.v2_lighting);
                cur_size = req.size.clamp(32, 512);
                cur_pose = clamp_pose(&req.pose);
                cur_wrist = req.wrist;
                cur_rgbd = req.rgbd;
                cur_contact_sensor = req.contact_sensor || req.rgbd;

                let frame = assets.render_with_style_dual_rgbd(
                    &cur_pose,
                    &cur_style,
                    cur_size,
                    cur_wrist,
                    cur_rgbd,
                )?;
                let gframe = assets.render_with_style_dual_rgbd(
                    &SOCKET_GOAL,
                    &cur_style,
                    cur_size,
                    cur_wrist,
                    cur_rgbd,
                )?;
                let cs = if cur_contact_sensor {
                    Some(assets.eval_wrist_contact_sensor(&cur_pose, &frame.state))
                } else {
                    None
                };
                let resp = ResetResp {
                    ok: true,
                    state: frame.state,
                    goal_rgb_b64: base64_encode(&gframe.rgb),
                    rgb_b64: base64_encode(&frame.rgb),
                    goal_depth_b64: gframe.depth.as_deref().map(base64_encode),
                    depth_b64: frame.depth.as_deref().map(base64_encode),
                    goal_wrist_rgb_b64: gframe.wrist_rgb.as_deref().map(base64_encode),
                    wrist_rgb_b64: frame.wrist_rgb.as_deref().map(base64_encode),
                    goal_wrist_depth_b64: gframe.wrist_depth.as_deref().map(base64_encode),
                    wrist_depth_b64: frame.wrist_depth.as_deref().map(base64_encode),
                    contact_sensor: cs,
                };
                serde_json::to_writer(&mut out, &resp).map_err(|e| e.to_string())?;
                out.write_all(b"\n").map_err(|e| e.to_string())?;
                out.flush().map_err(|e| e.to_string())?;
            }
            "step" => {
                if req.action.len() != 6 {
                    return Err(format!("step requires 6-element action, got {}", req.action.len()));
                }
                let (next_pose, barrier_collision) = assets.step(&cur_pose, &req.action);
                cur_pose = next_pose;
                let frame = assets.render_with_style_dual_rgbd(
                    &cur_pose,
                    &cur_style,
                    cur_size,
                    cur_wrist,
                    cur_rgbd,
                )?;
                let cs = if cur_contact_sensor {
                    Some(assets.eval_wrist_contact_sensor(&cur_pose, &frame.state))
                } else {
                    None
                };
                let resp = StepResp {
                    ok: true,
                    state: frame.state,
                    barrier_collision,
                    rgb_b64: base64_encode(&frame.rgb),
                    depth_b64: frame.depth.as_deref().map(base64_encode),
                    wrist_rgb_b64: frame.wrist_rgb.as_deref().map(base64_encode),
                    wrist_depth_b64: frame.wrist_depth.as_deref().map(base64_encode),
                    contact_sensor: cs,
                };
                serde_json::to_writer(&mut out, &resp).map_err(|e| e.to_string())?;
                out.write_all(b"\n").map_err(|e| e.to_string())?;
                out.flush().map_err(|e| e.to_string())?;
            }
            other => return Err(format!("unknown dock6d cmd '{other}'")),
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Subcommand 3: `check-dock6d` — Geometry & Tight-Tolerance Keyed Verification
// ---------------------------------------------------------------------------

pub fn check_dock6d() -> Result<(), String> {
    let assets = Dock6dAssets::new();

    let cases: [(&str, [f64; 6]); 6] = [
        ("SOCKET_GOAL (seated)", SOCKET_GOAL),
        (
            "SOCKET_GOAL + yaw=25deg",
            [SOCKET_GOAL[0], SOCKET_GOAL[1], SOCKET_GOAL[2], 0.0, 0.0, 25.0_f64.to_radians()],
        ),
        (
            "SOCKET_GOAL + roll=20deg",
            [SOCKET_GOAL[0], SOCKET_GOAL[1], SOCKET_GOAL[2], 20.0_f64.to_radians(), 0.0, 0.0],
        ),
        (
            "SOCKET_GOAL + pitch=20deg",
            [SOCKET_GOAL[0], SOCKET_GOAL[1], SOCKET_GOAL[2], 0.0, 20.0_f64.to_radians(), 0.0],
        ),
        (
            "BARRIER_HIT (-0.07, 0.04, 0.35)",
            [-0.07, 0.04, 0.35, 0.0, 0.0, 0.0],
        ),
        (
            "LEFT_START (-0.85, 0.0, 0.50)",
            [-0.85, 0.0, 0.50, 0.3, -0.2, 1.0],
        ),
    ];

    let mut report = Vec::new();
    for (name, pose) in cases {
        let (st, sk, ok) = assets.eval_state(&pose);
        report.push(serde_json::json!({
            "case": name,
            "sock_clr": (st[12] * 10000.0).round() / 10000.0,
            "sock_kind": format!("{sk:?}"),
            "sock_class": st[14] as i32,
            "obs_clr": (st[13] * 10000.0).round() / 10000.0,
            "obs_kind": format!("{ok:?}"),
            "pos_err": (st[16] * 10000.0).round() / 10000.0,
            "rot_err_deg": (st[17] * 100.0).round() / 100.0,
        }));
    }

    // Assert tight keyed mechanical invariants!
    let (st_goal, sk_goal, _) = assets.eval_state(&SOCKET_GOAL);
    if !(st_goal[12] > 0.015 && sk_goal != ContactKind::Intersecting) {
        return Err(format!(
            "SOCKET_GOAL check failed: sock_clr={:.4}, kind={sk_goal:?}",
            st_goal[12]
        ));
    }
    let (st_yaw, sk_yaw, _) = assets.eval_state(&[
        SOCKET_GOAL[0],
        SOCKET_GOAL[1],
        SOCKET_GOAL[2],
        0.0,
        0.0,
        25.0_f64.to_radians(),
    ]);
    if !(st_yaw[12] < 0.0 && sk_yaw == ContactKind::Intersecting) {
        return Err(format!(
            "yaw=25deg check failed: sock_clr={:.4}, kind={sk_yaw:?}",
            st_yaw[12]
        ));
    }
    let (st_roll, sk_roll, _) = assets.eval_state(&[
        SOCKET_GOAL[0],
        SOCKET_GOAL[1],
        SOCKET_GOAL[2],
        20.0_f64.to_radians(),
        0.0,
        0.0,
    ]);
    if !(st_roll[12] < 0.0 && sk_roll == ContactKind::Intersecting) {
        return Err(format!(
            "roll=20deg check failed: sock_clr={:.4}, kind={sk_roll:?}",
            st_roll[12]
        ));
    }
    let (st_pitch, sk_pitch, _) = assets.eval_state(&[
        SOCKET_GOAL[0],
        SOCKET_GOAL[1],
        SOCKET_GOAL[2],
        0.0,
        20.0_f64.to_radians(),
        0.0,
    ]);
    if !(st_pitch[12] < 0.0 && sk_pitch == ContactKind::Intersecting) {
        return Err(format!(
            "pitch=20deg check failed: sock_clr={:.4}, kind={sk_pitch:?}",
            st_pitch[12]
        ));
    }

    println!("{}", serde_json::to_string_pretty(&report).unwrap());
    Ok(())
}
