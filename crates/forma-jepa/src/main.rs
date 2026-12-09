//! Fast pure-Rust 3D environment bridge between Forma and CleanJepa.
//!
//! Subcommands:
//!   forma-jepa bench [--size 64]
//!   forma-jepa generate --env <pose3d|dock3d|cad3d> --episodes <E> --steps <T> --size <S> --seed <seed> --out <dir>
//!   forma-jepa grid --env <pose3d|cad3d> --n <16> --size <S> --out <dir>
//!   forma-jepa server

mod cnc_bridge;
mod dock6d;
mod multifam;
mod shape_vision;
use shape_vision::CadView;

use forma_core::boolean::{boolean_op, BoolOp};
use forma_core::invariants::MeshInvariants;
use forma_core::math::Vec3;
use forma_core::mesh::{Material, PolyMesh};
use forma_core::primitives::{make_box, make_cylinder, make_pipe};
use forma_core::render::render_camera_rgb;
use forma_core::spatial::{classify_contact, clearance, section_z, ContactKind};
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;
use std::fs::{self, File};
use std::io::{self, BufRead, BufWriter, Write};
use std::path::PathBuf;
use std::time::Instant;

// ---------------------------------------------------------------------------
// Deterministic fast PRNG (xoshiro256**-style SplitMix64)
// ---------------------------------------------------------------------------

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
}

fn mat_rgb(name: &str, r: f32, g: f32, b: f32) -> Material {
    Material {
        name: name.into(),
        color: [r, g, b, 1.0],
        metallic: 0.15,
        roughness: 0.45,
        ..Default::default()
    }
}

fn wrap_angle(mut a: f64) -> f64 {
    while a > PI {
        a -= 2.0 * PI;
    }
    while a < -PI {
        a += 2.0 * PI;
    }
    a
}

fn contact_to_id(k: ContactKind) -> f64 {
    match k {
        ContactKind::Disjoint => 0.0,
        ContactKind::NearGap => 1.0,
        ContactKind::FlushContact => 2.0,
        ContactKind::Intersecting => 3.0,
    }
}

// ---------------------------------------------------------------------------
// Environment 1: pose3d — 3D Rigid-Body Pose Manifold (x, y, yaw)
// ---------------------------------------------------------------------------

const POSE3D_BOUNDS: ([f64; 3], [f64; 3]) = ([-2.45, -2.45, -0.20], [2.45, 2.45, 1.45]);
const POSE3D_CAM_DIR: Vec3 = Vec3 { x: -0.82, y: 0.92, z: -0.84 };
const POSE3D_STEP: [f64; 3] = [0.34, 0.34, 0.48];
const POSE3D_LIM_XY: f64 = 1.25;

struct Pose3dAssets {
    stage: PolyMesh,
    part: PolyMesh,
}

impl Pose3dAssets {
    fn new() -> Self {
        // Dark-slate workbench floor + brass corner landmark post
        let mut stage = make_box(4.4, 4.4, 0.14, 1);
        stage.translate(Vec3::new(0.0, 0.0, -0.07));
        stage.assign_material(mat_rgb("workbench", 0.24, 0.28, 0.34), None);

        let mut frame_x = make_box(4.4, 0.09, 0.04, 2);
        frame_x.translate(Vec3::new(0.0, -2.15, 0.02));
        frame_x.assign_material(mat_rgb("rail_x", 0.85, 0.38, 0.26), None);
        stage.append_mesh(&frame_x);

        let mut frame_y = make_box(0.09, 4.4, 0.04, 3);
        frame_y.translate(Vec3::new(-2.15, 0.0, 0.02));
        frame_y.assign_material(mat_rgb("rail_y", 0.22, 0.68, 0.50), None);
        stage.append_mesh(&frame_y);

        let mut post = make_cylinder(0.14, 0.62, 16, 4);
        post.translate(Vec3::new(-1.85, -1.85, 0.31));
        post.assign_material(mat_rgb("brass_post", 0.90, 0.72, 0.28), None);
        stage.append_mesh(&post);

        // Asymmetric multi-colored CAD hero part (zero rotational symmetry!)
        let mut part = make_box(1.05, 0.72, 0.44, 10);
        part.translate(Vec3::new(0.0, 0.0, 0.22));
        part.assign_material(mat_rgb("body_cobalt", 0.20, 0.48, 0.88), None);

        let mut boss = make_cylinder(0.24, 0.50, 18, 11);
        boss.translate(Vec3::new(0.32, 0.0, 0.62));
        boss.assign_material(mat_rgb("boss_coral", 0.94, 0.38, 0.25), None);
        part.append_mesh(&boss);

        let mut fin = make_box(0.32, 0.26, 0.66, 12);
        fin.translate(Vec3::new(-0.28, 0.24, 0.55));
        fin.assign_material(mat_rgb("fin_emerald", 0.16, 0.76, 0.48), None);
        part.append_mesh(&fin);

        let mut nose = make_box(0.26, 0.22, 0.24, 13);
        nose.translate(Vec3::new(0.58, -0.18, 0.12));
        nose.assign_material(mat_rgb("nose_gold", 0.96, 0.80, 0.22), None);
        part.append_mesh(&nose);

        Self { stage, part }
    }

    fn render(&self, state: &[f64], size: usize) -> Result<(Vec<u8>, Vec<f64>), String> {
        let x = state[0].clamp(-POSE3D_LIM_XY, POSE3D_LIM_XY);
        let y = state[1].clamp(-POSE3D_LIM_XY, POSE3D_LIM_XY);
        let yaw = wrap_angle(state[2]);

        let mut scene = self.stage.clone();
        let mut p = self.part.clone();
        p.rotate_deg(0.0, 0.0, yaw.to_degrees());
        p.translate(Vec3::new(x, y, 0.0));
        scene.append_mesh(&p);

        let rgb = render_camera_rgb(&scene, size, POSE3D_CAM_DIR, Vec3::Z, Some(POSE3D_BOUNDS))?;
        // Ground-truth metrics: [x, y, sin(yaw), cos(yaw), dist_origin]
        let metrics = vec![x, y, yaw.sin(), yaw.cos(), (x * x + y * y).sqrt()];
        Ok((rgb, metrics))
    }

    fn step(state: &[f64], action: &[f64]) -> Vec<f64> {
        let ax = action[0].clamp(-1.0, 1.0);
        let ay = action[1].clamp(-1.0, 1.0);
        let aw = action[2].clamp(-1.0, 1.0);
        let nx = (state[0] + ax * POSE3D_STEP[0]).clamp(-POSE3D_LIM_XY, POSE3D_LIM_XY);
        let ny = (state[1] + ay * POSE3D_STEP[1]).clamp(-POSE3D_LIM_XY, POSE3D_LIM_XY);
        let nw = wrap_angle(state[2] + aw * POSE3D_STEP[2]);
        vec![nx, ny, nw]
    }

    fn sample_init(rng: &mut Rng) -> Vec<f64> {
        vec![
            rng.uniform(-POSE3D_LIM_XY, POSE3D_LIM_XY),
            rng.uniform(-POSE3D_LIM_XY, POSE3D_LIM_XY),
            rng.uniform(-PI, PI),
        ]
    }
}

// ---------------------------------------------------------------------------
// Environment 2: dock3d — 3D Assembly & Docking with Exact Clearance/Contact
// ---------------------------------------------------------------------------

const DOCK3D_BOUNDS: ([f64; 3], [f64; 3]) = ([-2.35, -2.35, -0.25], [2.35, 2.35, 1.85]);
const DOCK3D_CAM_DIR: Vec3 = Vec3 { x: -0.78, y: 0.94, z: -0.78 };
const DOCK3D_STEP: [f64; 3] = [0.34, 0.34, 0.24];
const DOCK3D_SOCKET_XY: [f64; 2] = [0.82, 0.45];
const DOCK3D_Z_MIN: f64 = 0.36;
const DOCK3D_Z_MAX: f64 = 1.38;
const DOCK3D_LIM_XY: f64 = 1.32;

struct Dock3dAssets {
    base: PolyMesh,
    socket: PolyMesh,
    obstacle: PolyMesh,
    peg_template: PolyMesh,
    peg_collision_template: PolyMesh,
}

impl Dock3dAssets {
    fn new() -> Self {
        let mut base = make_box(4.2, 4.2, 0.18, 1);
        base.translate(Vec3::new(0.0, 0.0, -0.09));
        base.assign_material(mat_rgb("steel_base", 0.30, 0.34, 0.40), None);

        // Emerald-green target docking socket collar
        let mut socket = make_pipe(0.62, 0.38, 0.44, 24, 2).expect("pipe");
        socket.translate(Vec3::new(DOCK3D_SOCKET_XY[0], DOCK3D_SOCKET_XY[1], 0.22));
        socket.assign_material(mat_rgb("socket_emerald", 0.14, 0.74, 0.46), None);

        // Warm amber-orange central barrier obstacle rib
        let mut obstacle = make_box(0.32, 1.65, 0.68, 3);
        obstacle.translate(Vec3::new(-0.08, 0.05, 0.34));
        obstacle.assign_material(mat_rgb("obstacle_amber", 0.92, 0.48, 0.18), None);

        // Movable cobalt-blue coupler peg + bright gold cap
        let mut peg_collision_template = make_cylinder(0.30, 0.68, 18, 4);
        peg_collision_template.assign_material(mat_rgb("peg_cobalt", 0.18, 0.48, 0.92), None);

        let mut peg_template = peg_collision_template.clone();
        let mut cap = make_cylinder(0.33, 0.10, 18, 5);
        cap.translate(Vec3::new(0.0, 0.0, 0.36));
        cap.assign_material(mat_rgb("peg_gold", 0.98, 0.82, 0.20), None);
        peg_template.append_mesh(&cap);

        Self {
            base,
            socket,
            obstacle,
            peg_template,
            peg_collision_template,
        }
    }

    fn peg_at(&self, x: f64, y: f64, z: f64) -> (PolyMesh, PolyMesh) {
        let mut visual = self.peg_template.clone();
        visual.translate(Vec3::new(x, y, z));
        let mut col = self.peg_collision_template.clone();
        col.translate(Vec3::new(x, y, z));
        (visual, col)
    }

    fn render(&self, state: &[f64], size: usize) -> Result<(Vec<u8>, Vec<f64>), String> {
        let x = state[0].clamp(-DOCK3D_LIM_XY, DOCK3D_LIM_XY);
        let y = state[1].clamp(-DOCK3D_LIM_XY, DOCK3D_LIM_XY);
        let z = state[2].clamp(DOCK3D_Z_MIN, DOCK3D_Z_MAX);

        let (peg_vis, peg_col) = self.peg_at(x, y, z);

        // Exact Forma BVH spatial queries!
        let clr_sock = clearance(&peg_col, &self.socket);
        let (kind_sock, _) = classify_contact(&peg_col, &self.socket, 0.05);
        let clr_obs = clearance(&peg_col, &self.obstacle);
        let (kind_obs, _) = classify_contact(&peg_col, &self.obstacle, 0.05);

        let dx = x - DOCK3D_SOCKET_XY[0];
        let dy = y - DOCK3D_SOCKET_XY[1];
        let dz = z - DOCK3D_Z_MIN;
        let dist_goal = (dx * dx + dy * dy + dz * dz).sqrt();

        // Build scene mesh with subtle drop-shadow disc under peg so Z height is visually unambiguous!
        let mut scene = self.base.clone();
        scene.append_mesh(&self.socket);
        scene.append_mesh(&self.obstacle);
        let mut shadow = make_cylinder(0.28, 0.02, 14, 6);
        shadow.translate(Vec3::new(x, y, 0.01));
        shadow.assign_material(mat_rgb("peg_shadow", 0.13, 0.16, 0.21), None);
        scene.append_mesh(&shadow);
        scene.append_mesh(&peg_vis);

        let rgb = render_camera_rgb(&scene, size, DOCK3D_CAM_DIR, Vec3::Z, Some(DOCK3D_BOUNDS))?;
        let metrics = vec![
            x,
            y,
            z,
            dist_goal,
            clr_sock.min_distance,
            contact_to_id(kind_sock),
            clr_obs.min_distance,
            contact_to_id(kind_obs),
        ];
        Ok((rgb, metrics))
    }

    fn step(&self, state: &[f64], action: &[f64]) -> Vec<f64> {
        let ax = action[0].clamp(-1.0, 1.0);
        let ay = action[1].clamp(-1.0, 1.0);
        let az = action[2].clamp(-1.0, 1.0);
        let nx = (state[0] + ax * DOCK3D_STEP[0]).clamp(-DOCK3D_LIM_XY, DOCK3D_LIM_XY);
        let ny = (state[1] + ay * DOCK3D_STEP[1]).clamp(-DOCK3D_LIM_XY, DOCK3D_LIM_XY);
        let nz = (state[2] + az * DOCK3D_STEP[2]).clamp(DOCK3D_Z_MIN, DOCK3D_Z_MAX);

        // Rigid-body blocking against central obstacle barrier (real 3D obstacle physics)
        let (_, cand_col) = self.peg_at(nx, ny, nz);
        let (kind_obs, _) = classify_contact(&cand_col, &self.obstacle, 0.02);
        if kind_obs == ContactKind::Intersecting {
            // Allow vertical lift (z) even if xy hits obstacle, reject xy penetration
            let (_, z_only_col) = self.peg_at(state[0], state[1], nz);
            let (kind_z, _) = classify_contact(&z_only_col, &self.obstacle, 0.02);
            if kind_z != ContactKind::Intersecting {
                return vec![state[0], state[1], nz];
            }
            return vec![state[0], state[1], state[2]];
        }
        vec![nx, ny, nz]
    }

    fn sample_init(&self, rng: &mut Rng) -> Vec<f64> {
        for _ in 0..50 {
            let x = rng.uniform(-DOCK3D_LIM_XY, DOCK3D_LIM_XY);
            let y = rng.uniform(-DOCK3D_LIM_XY, DOCK3D_LIM_XY);
            let z = rng.uniform(DOCK3D_Z_MIN, DOCK3D_Z_MAX);
            let (_, col) = self.peg_at(x, y, z);
            let (ko, _) = classify_contact(&col, &self.obstacle, 0.02);
            if ko != ContactKind::Intersecting {
                return vec![x, y, z];
            }
        }
        vec![-0.9, -0.6, 0.9]
    }
}

// ---------------------------------------------------------------------------
// Environment 3: cad3d — Parametric CSG Edit World Model & "Inverse CAD"
// ---------------------------------------------------------------------------

const CAD3D_BOUNDS: ([f64; 3], [f64; 3]) = ([-1.65, -1.35, -0.55], [1.65, 1.35, 0.55]);
const CAD3D_CAM_DIR: Vec3 = Vec3 { x: -0.62, y: 0.80, z: -1.15 };
const CAD3D_PLATE_X: f64 = 2.60;
const CAD3D_PLATE_Y: f64 = 2.00;
const CAD3D_PLATE_Z: f64 = 0.64;
const CAD3D_HX_LIM: f64 = 0.72;
const CAD3D_HY_LIM: f64 = 0.45;
const CAD3D_HR_MIN: f64 = 0.18;
const CAD3D_HR_MAX: f64 = 0.48;
const CAD3D_HD_MIN: f64 = 0.16;
const CAD3D_HD_MAX: f64 = 0.88;
const CAD3D_STEP: [f64; 4] = [0.24, 0.18, 0.09, 0.22];

struct Cad3dAssets {
    plate: PolyMesh,
    backing: PolyMesh,
}

impl Cad3dAssets {
    fn new() -> Self {
        let mut plate = make_box(CAD3D_PLATE_X, CAD3D_PLATE_Y, CAD3D_PLATE_Z, 1);
        plate.assign_material(mat_rgb("titanium_plate", 0.56, 0.68, 0.82), None);

        // Vivid emerald backing plate slightly underneath so through-holes (g=1) reveal green!
        let mut backing = make_box(CAD3D_PLATE_X + 0.18, CAD3D_PLATE_Y + 0.18, 0.08, 2);
        backing.translate(Vec3::new(0.0, 0.0, -0.39));
        backing.assign_material(mat_rgb("backing_emerald", 0.14, 0.78, 0.44), None);

        Self { plate, backing }
    }

    fn clamp_state(state: &[f64]) -> [f64; 4] {
        [
            state[0].clamp(-CAD3D_HX_LIM, CAD3D_HX_LIM),
            state[1].clamp(-CAD3D_HY_LIM, CAD3D_HY_LIM),
            state[2].clamp(CAD3D_HR_MIN, CAD3D_HR_MAX),
            state[3].clamp(CAD3D_HD_MIN, CAD3D_HD_MAX),
        ]
    }

    fn build_part(&self, p: [f64; 4]) -> Result<PolyMesh, String> {
        let [hx, hy, hr, hd_raw] = p;
        // Avoid coplanar grazing right at plate bottom (z = -0.32, i.e., hd = 0.64)
        let hd = if (hd_raw - 0.64).abs() < 0.025 {
            if hd_raw < 0.64 { 0.61 } else { 0.68 }
        } else {
            hd_raw
        };
        let top_z = 0.32 + 0.12;
        let bot_z = 0.32 - hd;
        let cyl_h = top_z - bot_z;
        let mut cutter = make_cylinder(hr, cyl_h, 24, 3);
        cutter.translate(Vec3::new(hx, hy, 0.5 * (top_z + bot_z)));
        cutter.assign_material(mat_rgb("machined_bore", 0.92, 0.40, 0.24), None);

        boolean_op(&self.plate, &cutter, BoolOp::Difference, Some("bore"), 4)
    }

    fn render(&self, state: &[f64], size: usize) -> Result<(Vec<u8>, Vec<f64>), String> {
        self.render_view(state, size, CadView::ORIGINAL)
    }

    fn render_view(&self, state: &[f64], size: usize, view: CadView) -> Result<(Vec<u8>, Vec<f64>), String> {
        let p = Self::clamp_state(state);
        let [hx, hy, hr, hd] = p;
        let part = self.build_part(p)?;
        let inv = MeshInvariants::compute(&part);
        let sec = section_z(&part, 0.0);

        let min_wall_x = (0.5 * CAD3D_PLATE_X - hx.abs() - hr).max(0.0);
        let min_wall_y = (0.5 * CAD3D_PLATE_Y - hy.abs() - hr).max(0.0);
        let min_wall = min_wall_x.min(min_wall_y);

        let rgb = view.render(part, &self.backing, size)?;
        // Metrics: [hx, hy, hr, hd, volume, genus, watertight, min_wall, section_loops, section_area]
        let metrics = vec![
            hx,
            hy,
            hr,
            hd,
            inv.volume,
            inv.genus as f64,
            if inv.watertight && inv.non_manifold_edges == 0 { 1.0 } else { 0.0 },
            min_wall,
            sec.loops as f64,
            sec.area,
        ];
        Ok((rgb, metrics))
    }

    fn step(state: &[f64], action: &[f64]) -> Vec<f64> {
        let cur = Self::clamp_state(state);
        let next = [
            (cur[0] + action[0].clamp(-1.0, 1.0) * CAD3D_STEP[0]).clamp(-CAD3D_HX_LIM, CAD3D_HX_LIM),
            (cur[1] + action[1].clamp(-1.0, 1.0) * CAD3D_STEP[1]).clamp(-CAD3D_HY_LIM, CAD3D_HY_LIM),
            (cur[2] + action[2].clamp(-1.0, 1.0) * CAD3D_STEP[2]).clamp(CAD3D_HR_MIN, CAD3D_HR_MAX),
            (cur[3] + action[3].clamp(-1.0, 1.0) * CAD3D_STEP[3]).clamp(CAD3D_HD_MIN, CAD3D_HD_MAX),
        ];
        next.to_vec()
    }

    fn sample_init(rng: &mut Rng) -> Vec<f64> {
        vec![
            rng.uniform(-CAD3D_HX_LIM, CAD3D_HX_LIM),
            rng.uniform(-CAD3D_HY_LIM, CAD3D_HY_LIM),
            rng.uniform(CAD3D_HR_MIN, CAD3D_HR_MAX),
            rng.uniform(CAD3D_HD_MIN, CAD3D_HD_MAX),
        ]
    }
}

// ---------------------------------------------------------------------------
// Dataset generation (multi-threaded)
// ---------------------------------------------------------------------------

#[derive(Serialize)]
struct DatasetMeta {
    env: String,
    episodes: usize,
    steps: usize,
    total_frames: usize,
    size: usize,
    action_dim: usize,
    metric_dim: usize,
    metric_names: Vec<String>,
    seed: u64,
    threads: usize,
    elapsed_sec: f64,
    fps: f64,
    watertight_rate: Option<f64>,
}

fn generate_dataset(env: &str, episodes: usize, steps: usize, size: usize, seed: u64, out_dir: PathBuf, varied_cad_views: bool) -> Result<(), String> {
    if varied_cad_views && env != "cad3d" {
        return Err("--varied-cad-views requires cad3d".into());
    }
    fs::create_dir_all(&out_dir).map_err(|e| e.to_string())?;
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(episodes.max(1));

    let (action_dim, metric_names): (usize, Vec<String>) = match env {
        "pose3d" => (3, vec!["x", "y", "sin_yaw", "cos_yaw", "dist_origin"].into_iter().map(String::from).collect()),
        "dock3d" => (3, vec!["x", "y", "z", "dist_socket", "clr_socket", "contact_socket", "clr_obstacle", "contact_obstacle"].into_iter().map(String::from).collect()),
        "cad3d" => (4, vec!["hx", "hy", "hr", "hd", "volume", "genus", "watertight", "min_wall", "section_loops", "section_area"].into_iter().map(String::from).collect()),
        _ => return Err(format!("unknown env '{env}'")),
    };
    let metric_dim = metric_names.len();
    let frame_bytes = size * size * 3;
    let t0 = Instant::now();

    // Split episodes across threads
    let mut chunk_results: Vec<(usize, Vec<u8>, Vec<f32>, Vec<f32>, usize, usize)> = Vec::with_capacity(threads);
    std::thread::scope(|s| {
        let mut handles = Vec::new();
        for tid in 0..threads {
            let ep_start = tid * episodes / threads;
            let ep_end = (tid + 1) * episodes / threads;
            let env_s = env.to_string();
            handles.push(s.spawn(move || -> Result<(usize, Vec<u8>, Vec<f32>, Vec<f32>, usize, usize), String> {
                let n_ep = ep_end - ep_start;
                let mut pixels = Vec::with_capacity(n_ep * steps * frame_bytes);
                let mut actions = Vec::with_capacity(n_ep * steps * action_dim);
                let mut states = Vec::with_capacity(n_ep * steps * metric_dim);
                let mut wt_ok = 0usize;
                let mut wt_tot = 0usize;

                let pose_a = if env_s == "pose3d" { Some(Pose3dAssets::new()) } else { None };
                let dock_a = if env_s == "dock3d" { Some(Dock3dAssets::new()) } else { None };
                let cad_a = if env_s == "cad3d" { Some(Cad3dAssets::new()) } else { None };

                for ep in ep_start..ep_end {
                    let mut rng = Rng::new(seed.wrapping_mul(1_000_003).wrapping_add(ep as u64 * 97 + 17));
                    let view = if varied_cad_views {
                        CadView::episode(seed.rotate_left(32) ^ (ep as u64) ^ 0x93e4b7)
                    } else { CadView::ORIGINAL };
                    let mut st = match env_s.as_str() {
                        "pose3d" => Pose3dAssets::sample_init(&mut rng),
                        "dock3d" => dock_a.as_ref().unwrap().sample_init(&mut rng),
                        "cad3d" => Cad3dAssets::sample_init(&mut rng),
                        _ => unreachable!(),
                    };

                    // Use smooth correlated exploration (momentum + random switches) so trajectories cover space nicely
                    let mut drift: Vec<f64> = (0..action_dim).map(|_| rng.uniform(-1.0, 1.0)).collect();

                    for step_idx in 0..steps {
                        let (rgb, metrics) = match env_s.as_str() {
                            "pose3d" => pose_a.as_ref().unwrap().render(&st, size)?,
                            "dock3d" => dock_a.as_ref().unwrap().render(&st, size)?,
                            "cad3d" => {
                                let res = cad_a.as_ref().unwrap().render_view(&st, size, view)?;
                                wt_tot += 1;
                                if res.1[6] > 0.5 { wt_ok += 1; }
                                res
                            }
                            _ => unreachable!(),
                        };
                        pixels.extend_from_slice(&rgb);
                        for &m in &metrics {
                            states.push(m as f32);
                        }

                        // Action a_t transitions s_t -> s_{t+1}
                        let mut act = vec![0.0f64; action_dim];
                        if step_idx + 1 < steps {
                            if rng.uniform(0.0, 1.0) < 0.28 {
                                for d in &mut drift {
                                    *d = rng.uniform(-1.0, 1.0);
                                }
                            }
                            for i in 0..action_dim {
                                let a = (0.55 * drift[i] + 0.45 * rng.uniform(-1.0, 1.0)).clamp(-1.0, 1.0);
                                act[i] = a;
                            }
                            st = match env_s.as_str() {
                                "pose3d" => Pose3dAssets::step(&st, &act),
                                "dock3d" => dock_a.as_ref().unwrap().step(&st, &act),
                                "cad3d" => Cad3dAssets::step(&st, &act),
                                _ => unreachable!(),
                            };
                        }
                        for &a in &act {
                            actions.push(a as f32);
                        }
                    }
                }
                Ok((tid, pixels, actions, states, wt_ok, wt_tot))
            }));
        }
        for h in handles {
            chunk_results.push(h.join().unwrap().unwrap());
        }
    });
    chunk_results.sort_by_key(|c| c.0);

    let mut px_f = BufWriter::new(File::create(out_dir.join("pixels.bin")).map_err(|e| e.to_string())?);
    let mut ac_f = BufWriter::new(File::create(out_dir.join("actions.bin")).map_err(|e| e.to_string())?);
    let mut st_f = BufWriter::new(File::create(out_dir.join("states.bin")).map_err(|e| e.to_string())?);

    let mut wt_ok_sum = 0usize;
    let mut wt_tot_sum = 0usize;
    for (_, px, ac, st, wo, wt) in chunk_results {
        px_f.write_all(&px).map_err(|e| e.to_string())?;
        let ac_bytes: &[u8] = unsafe { std::slice::from_raw_parts(ac.as_ptr() as *const u8, ac.len() * 4) };
        let st_bytes: &[u8] = unsafe { std::slice::from_raw_parts(st.as_ptr() as *const u8, st.len() * 4) };
        ac_f.write_all(ac_bytes).map_err(|e| e.to_string())?;
        st_f.write_all(st_bytes).map_err(|e| e.to_string())?;
        wt_ok_sum += wo;
        wt_tot_sum += wt;
    }
    px_f.flush().map_err(|e| e.to_string())?;
    ac_f.flush().map_err(|e| e.to_string())?;
    st_f.flush().map_err(|e| e.to_string())?;

    let elapsed = t0.elapsed().as_secs_f64();
    let total_frames = episodes * steps;
    let meta = DatasetMeta {
        env: env.to_string(),
        episodes,
        steps,
        total_frames,
        size,
        action_dim,
        metric_dim,
        metric_names,
        seed,
        threads,
        elapsed_sec: elapsed,
        fps: total_frames as f64 / elapsed.max(1e-9),
        watertight_rate: if wt_tot_sum > 0 { Some(wt_ok_sum as f64 / wt_tot_sum as f64) } else { None },
    };
    let meta_json = serde_json::to_string_pretty(&meta).map_err(|e| e.to_string())?;
    fs::write(out_dir.join("meta.json"), &meta_json).map_err(|e| e.to_string())?;
    println!("{meta_json}");
    Ok(())
}

// ---------------------------------------------------------------------------
// Regular grid generator for PCA latent manifold visualization
// ---------------------------------------------------------------------------

fn generate_grid(env: &str, n: usize, size: usize, out_dir: PathBuf) -> Result<(), String> {
    fs::create_dir_all(&out_dir).map_err(|e| e.to_string())?;
    let mut pixels = Vec::new();
    let mut coords: Vec<f32> = Vec::new();

    match env {
        "pose3d" => {
            let a = Pose3dAssets::new();
            for iy in 0..n {
                for ix in 0..n {
                    let x = -POSE3D_LIM_XY + 2.0 * POSE3D_LIM_XY * (ix as f64 / (n - 1) as f64);
                    let y = -POSE3D_LIM_XY + 2.0 * POSE3D_LIM_XY * (iy as f64 / (n - 1) as f64);
                    let (rgb, m) = a.render(&[x, y, 0.0], size)?;
                    pixels.extend_from_slice(&rgb);
                    for &v in &m { coords.push(v as f32); }
                }
            }
        }
        "pose3d_yaw" => {
            let a = Pose3dAssets::new();
            for iy in 0..n {
                for ix in 0..n {
                    let x = -POSE3D_LIM_XY + 2.0 * POSE3D_LIM_XY * (ix as f64 / (n - 1) as f64);
                    let yaw = -PI + 2.0 * PI * (iy as f64 / n as f64);
                    let (rgb, m) = a.render(&[x, 0.0, yaw], size)?;
                    pixels.extend_from_slice(&rgb);
                    for &v in &m { coords.push(v as f32); }
                }
            }
        }
        "cad3d" => {
            let a = Cad3dAssets::new();
            for ih in 0..n {
                for ix in 0..n {
                    let hx = -CAD3D_HX_LIM + 2.0 * CAD3D_HX_LIM * (ix as f64 / (n - 1) as f64);
                    let hd = CAD3D_HD_MIN + (CAD3D_HD_MAX - CAD3D_HD_MIN) * (ih as f64 / (n - 1) as f64);
                    let (rgb, m) = a.render(&[hx, 0.0, 0.34, hd], size)?;
                    pixels.extend_from_slice(&rgb);
                    for &v in &m { coords.push(v as f32); }
                }
            }
        }
        _ => return Err(format!("unknown grid env '{env}'")),
    }

    fs::write(out_dir.join("pixels.bin"), &pixels).map_err(|e| e.to_string())?;
    let c_bytes: &[u8] = unsafe { std::slice::from_raw_parts(coords.as_ptr() as *const u8, coords.len() * 4) };
    fs::write(out_dir.join("states.bin"), c_bytes).map_err(|e| e.to_string())?;
    let info = serde_json::json!({
        "env": env,
        "n": n,
        "count": n * n,
        "size": size,
        "metric_dim": coords.len() / (n * n),
    });
    fs::write(out_dir.join("meta.json"), serde_json::to_string_pretty(&info).unwrap()).map_err(|e| e.to_string())?;
    println!("{}", info);
    Ok(())
}

// ---------------------------------------------------------------------------
// Persistent stdio server for real-time closed-loop planning & high-res visuals
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct ServerReq {
    cmd: String,
    #[serde(default)]
    env: String,
    #[serde(default)]
    state: Vec<f64>,
    #[serde(default)]
    action: Vec<f64>,
    #[serde(default = "default_size")]
    size: usize,
}

fn default_size() -> usize {
    64
}

#[derive(Serialize)]
struct ServerResp {
    next_state: Vec<f64>,
    metrics: Vec<f64>,
    rgb_bytes: usize,
}

fn run_server() -> Result<(), String> {
    let pose_a = Pose3dAssets::new();
    let dock_a = Dock3dAssets::new();
    let cad_a = Cad3dAssets::new();

    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());

    for line in stdin.lock().lines() {
        let line = line.map_err(|e| e.to_string())?;
        if line.trim().is_empty() {
            continue;
        }
        let req: ServerReq = serde_json::from_str(&line).map_err(|e| format!("bad json: {e}"))?;
        if req.cmd == "quit" {
            break;
        }
        let next_state = if req.cmd == "step" {
            match req.env.as_str() {
                "pose3d" => Pose3dAssets::step(&req.state, &req.action),
                "dock3d" => dock_a.step(&req.state, &req.action),
                "cad3d" => Cad3dAssets::step(&req.state, &req.action),
                other => return Err(format!("unknown env '{other}'")),
            }
        } else {
            req.state.clone()
        };

        let (rgb, metrics) = match req.env.as_str() {
            "pose3d" => pose_a.render(&next_state, req.size)?,
            "dock3d" => dock_a.render(&next_state, req.size)?,
            "cad3d" => cad_a.render(&next_state, req.size)?,
            other => return Err(format!("unknown env '{other}'")),
        };

        let resp = ServerResp {
            next_state,
            metrics,
            rgb_bytes: rgb.len(),
        };
        serde_json::to_writer(&mut out, &resp).map_err(|e| e.to_string())?;
        out.write_all(b"\n").map_err(|e| e.to_string())?;
        out.write_all(&rgb).map_err(|e| e.to_string())?;
        out.flush().map_err(|e| e.to_string())?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Throughput micro-benchmark across envs, resolutions, and thread counts
// ---------------------------------------------------------------------------

fn run_bench() -> Result<(), String> {
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let mut rows = Vec::new();

    for &size in &[64usize, 128, 224] {
        for &env in &["pose3d", "dock3d", "cad3d"] {
            let n_1t = if env == "cad3d" { 60 } else { 200 };
            // 1-thread
            let t0 = Instant::now();
            match env {
                "pose3d" => {
                    let a = Pose3dAssets::new();
                    let mut rng = Rng::new(42);
                    for _ in 0..n_1t {
                        let st = Pose3dAssets::sample_init(&mut rng);
                        let _ = a.render(&st, size)?;
                    }
                }
                "dock3d" => {
                    let a = Dock3dAssets::new();
                    let mut rng = Rng::new(42);
                    for _ in 0..n_1t {
                        let st = a.sample_init(&mut rng);
                        let _ = a.render(&st, size)?;
                    }
                }
                "cad3d" => {
                    let a = Cad3dAssets::new();
                    let mut rng = Rng::new(42);
                    for _ in 0..n_1t {
                        let st = Cad3dAssets::sample_init(&mut rng);
                        let _ = a.render(&st, size)?;
                    }
                }
                _ => unreachable!(),
            }
            let dt1 = t0.elapsed().as_secs_f64();
            let ms_1t = (dt1 * 1000.0) / n_1t as f64;
            let fps_1t = n_1t as f64 / dt1;

            // Multi-thread
            let per_t = if env == "cad3d" { 30 } else { 100 };
            let total_mt = per_t * threads;
            let t1 = Instant::now();
            std::thread::scope(|s| {
                for tid in 0..threads {
                    s.spawn(move || {
                        let mut rng = Rng::new(1000 + tid as u64);
                        match env {
                            "pose3d" => {
                                let a = Pose3dAssets::new();
                                for _ in 0..per_t {
                                    let st = Pose3dAssets::sample_init(&mut rng);
                                    let _ = a.render(&st, size);
                                }
                            }
                            "dock3d" => {
                                let a = Dock3dAssets::new();
                                for _ in 0..per_t {
                                    let st = a.sample_init(&mut rng);
                                    let _ = a.render(&st, size);
                                }
                            }
                            "cad3d" => {
                                let a = Cad3dAssets::new();
                                for _ in 0..per_t {
                                    let st = Cad3dAssets::sample_init(&mut rng);
                                    let _ = a.render(&st, size);
                                }
                            }
                            _ => unreachable!(),
                        }
                    });
                }
            });
            let dt_mt = t1.elapsed().as_secs_f64();
            let fps_mt = total_mt as f64 / dt_mt;

            rows.push(serde_json::json!({
                "env": env,
                "size": size,
                "ms_per_frame_1t": (ms_1t * 1000.0).round() / 1000.0,
                "fps_1t": fps_1t.round(),
                "threads": threads,
                "fps_mt": fps_mt.round(),
            }));
        }
    }

    println!("{}", serde_json::to_string_pretty(&rows).unwrap());
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: forma-jepa <bench|generate|grid|server>");
        std::process::exit(1);
    }
    let res = match args[1].as_str() {
        "bench" => run_bench(),
        "server" => run_server(),
        "vision-rgb" if args.len() == 2 => shape_vision::rgb_batch(false),
        "vision-rgb" if args.len() == 3 && args[2] == "--stock" => shape_vision::rgb_batch(true),
        "vision-panel" if args.len() == 4 => shape_vision::panel(args[2].as_ref(), args[3].as_ref()),
        "generate" => {
            let mut env = "pose3d".to_string();
            let mut varied_cad_views = false;
            let mut episodes = 200usize;
            let mut steps = 20usize;
            let mut size = 64usize;
            let mut seed = 42u64;
            let mut out = PathBuf::from("out");
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--env" => { i += 1; env = args[i].clone(); }
                    "--varied-cad-views" => { varied_cad_views = true; }
                    "--episodes" => { i += 1; episodes = args[i].parse().unwrap(); }
                    "--steps" => { i += 1; steps = args[i].parse().unwrap(); }
                    "--size" => { i += 1; size = args[i].parse().unwrap(); }
                    "--seed" => { i += 1; seed = args[i].parse().unwrap(); }
                    "--out" => { i += 1; out = PathBuf::from(&args[i]); }
                    other => { eprintln!("unknown arg {other}"); std::process::exit(1); }
                }
                i += 1;
            }
            generate_dataset(&env, episodes, steps, size, seed, out, varied_cad_views)
        }
        "grid" => {
            let mut env = "pose3d".to_string();
            let mut n = 16usize;
            let mut size = 64usize;
            let mut out = PathBuf::from("grid");
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--env" => { i += 1; env = args[i].clone(); }
                    "--n" => { i += 1; n = args[i].parse().unwrap(); }
                    "--size" => { i += 1; size = args[i].parse().unwrap(); }
                    "--out" => { i += 1; out = PathBuf::from(&args[i]); }
                    other => { eprintln!("unknown arg {other}"); std::process::exit(1); }
                }
                i += 1;
            }
            generate_grid(&env, n, size, out)
        }
        "generate-multifam" => {
            let mut episodes = 200usize;
            let mut steps = 8usize;
            let mut size = 128usize;
            let mut seed = 42u64;
            let mut out = PathBuf::from("multifam_out");
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--episodes" => { i += 1; episodes = args[i].parse().unwrap(); }
                    "--steps" => { i += 1; steps = args[i].parse().unwrap(); }
                    "--size" => { i += 1; size = args[i].parse().unwrap(); }
                    "--seed" => { i += 1; seed = args[i].parse().unwrap(); }
                    "--out" => { i += 1; out = PathBuf::from(&args[i]); }
                    other => { eprintln!("unknown arg {other}"); std::process::exit(1); }
                }
                i += 1;
            }
            multifam::generate_multifam(episodes, steps, size, seed, out)
        }
        "audit-meshes" => {
            let mut mesh_dir = PathBuf::from("bench/ref_meshes");
            let mut size = 128usize;
            let mut out = PathBuf::from("audit_out");
            let mut save_heatmaps = false;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--mesh-dir" => { i += 1; mesh_dir = PathBuf::from(&args[i]); }
                    "--size" => { i += 1; size = args[i].parse().unwrap(); }
                    "--out" => { i += 1; out = PathBuf::from(&args[i]); }
                    "--save-heatmaps" => { save_heatmaps = true; }
                    other => { eprintln!("unknown arg {other}"); std::process::exit(1); }
                }
                i += 1;
            }
            multifam::audit_real_meshes(mesh_dir, size, out, save_heatmaps)
        }
        "generate-multifam-v2" => {
            let mut mode = "morph".to_string();
            let mut episodes = 200usize;
            let mut steps = 4usize;
            let mut size = 128usize;
            let mut seed = 42u64;
            let mut out = PathBuf::from("multifam_v2_out");
            let mut skip_audit = false;
            let mut eval_quartet = false;
            let mut slice_mode = multifam::SliceMode::ThreeHeight;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--mode" => { i += 1; mode = args[i].clone(); }
                    "--episodes" => { i += 1; episodes = args[i].parse().unwrap(); }
                    "--steps" => { i += 1; steps = args[i].parse().unwrap(); }
                    "--size" => { i += 1; size = args[i].parse().unwrap(); }
                    "--seed" => { i += 1; seed = args[i].parse().unwrap(); }
                    "--out" => { i += 1; out = PathBuf::from(&args[i]); }
                    "--skip-audit" => { skip_audit = true; }
                    "--eval-quartet" => { eval_quartet = true; }
                    "--slice-mode" => { i += 1; slice_mode = multifam::SliceMode::parse(&args[i]).unwrap(); }
                    other => { eprintln!("unknown arg {other}"); std::process::exit(1); }
                }
                i += 1;
            }
            multifam::generate_multifam_v2(&mode, episodes, steps, size, seed, out, skip_audit, eval_quartet, slice_mode)
        }
        "audit-meshes-v2" => {
            let mut mesh_dir = PathBuf::from("bench/ref_meshes");
            let mut size = 128usize;
            let mut out = PathBuf::from("audit_v2_out");
            let mut save_heatmaps = false;
            let mut orient_set = 4usize;
            let mut scales_override: Option<Vec<f64>> = None;
            let mut slice_mode = multifam::SliceMode::ThreeHeight;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--mesh-dir" => { i += 1; mesh_dir = PathBuf::from(&args[i]); }
                    "--size" => { i += 1; size = args[i].parse().unwrap(); }
                    "--out" => { i += 1; out = PathBuf::from(&args[i]); }
                    "--save-heatmaps" => { save_heatmaps = true; }
                    "--orient-set" => { i += 1; orient_set = args[i].parse().unwrap(); }
                    "--slice-mode" => { i += 1; slice_mode = multifam::SliceMode::parse(&args[i]).unwrap(); }
                    "--scales" => {
                        i += 1;
                        let v: Vec<f64> = args[i]
                            .split(',')
                            .filter(|s| !s.trim().is_empty())
                            .map(|s| s.trim().parse::<f64>().unwrap())
                            .collect();
                        if !v.is_empty() {
                            scales_override = Some(v);
                        }
                    }
                    other => { eprintln!("unknown arg {other}"); std::process::exit(1); }
                }
                i += 1;
            }
            multifam::audit_real_meshes_v2(mesh_dir, size, out, save_heatmaps, orient_set, scales_override, slice_mode)
        }
        "locate-bridges" => match args.get(2) {
            Some(path) => multifam::locate_bridges(std::path::Path::new(path)),
            None => Err("locate-bridges requires a JSON request file".into()),
        },
        "check-local-fit" => match args.get(2) {
            Some(path) => multifam::check_local_fit(std::path::Path::new(path)),
            None => Err("check-local-fit requires a JSON request file".into()),
        },
        "measure-morph-bounds" => match args.get(2) {
            Some(path) => multifam::measure_morph_bounds(std::path::Path::new(path)),
            None => Err("measure-morph-bounds requires a JSON request file".into()),
        },
        "eval-morph-batch" => {
            let mut req_path = PathBuf::from("batch.json");
            let mut size = 128usize;
            let mut out = PathBuf::from("morph_batch_out");
            let mut audit = false;
            let mut save_heatmaps = false;
            let mut slice_mode = multifam::SliceMode::ThreeHeight;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--req" => { i += 1; req_path = PathBuf::from(&args[i]); }
                    "--size" => { i += 1; size = args[i].parse().unwrap(); }
                    "--out" => { i += 1; out = PathBuf::from(&args[i]); }
                    "--audit" => { audit = true; }
                    "--save-heatmaps" => { save_heatmaps = true; }
                    "--slice-mode" => { i += 1; slice_mode = multifam::SliceMode::parse(&args[i]).unwrap(); }
                    other => { eprintln!("unknown arg {other}"); std::process::exit(1); }
                }
                i += 1;
            }
            multifam::eval_morph_batch(req_path, size, out, audit, save_heatmaps, slice_mode)
        }
        "generate-dual-dfm" => {
            let mut episodes = 200usize;
            let mut size = 128usize;
            let mut seed = 42u64;
            let mut slice_mode = multifam::SliceMode::Tomo12;
            let mut out = PathBuf::from("dual_dfm_out");
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--episodes" => { i += 1; episodes = args[i].parse().unwrap(); }
                    "--size" => { i += 1; size = args[i].parse().unwrap(); }
                    "--seed" => { i += 1; seed = args[i].parse().unwrap(); }
                    "--slice-mode" => { i += 1; slice_mode = multifam::SliceMode::parse(&args[i]).unwrap(); }
                    "--out" => { i += 1; out = PathBuf::from(&args[i]); }
                    other => { eprintln!("unknown arg {other}"); std::process::exit(1); }
                }
                i += 1;
            }
            cnc_bridge::generate_dual_dfm(episodes, size, seed, slice_mode, out)
        }
        "audit-dual-dfm" => {
            let mut mesh_dir = PathBuf::from("bench/ref_meshes");
            let mut size = 128usize;
            let mut slice_mode = multifam::SliceMode::Tomo12;
            let mut orient_set = 4usize;
            let mut scales_override: Option<Vec<f64>> = None;
            let mut out = PathBuf::from("dual_audit_out");
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--mesh-dir" => { i += 1; mesh_dir = PathBuf::from(&args[i]); }
                    "--size" => { i += 1; size = args[i].parse().unwrap(); }
                    "--slice-mode" => { i += 1; slice_mode = multifam::SliceMode::parse(&args[i]).unwrap(); }
                    "--orient-set" => { i += 1; orient_set = args[i].parse().unwrap(); }
                    "--scales" => {
                        i += 1;
                        let v: Vec<f64> = args[i]
                            .split(',')
                            .filter(|s| !s.trim().is_empty())
                            .map(|s| s.trim().parse::<f64>().unwrap())
                            .collect();
                        if !v.is_empty() {
                            scales_override = Some(v);
                        }
                    }
                    "--out" => { i += 1; out = PathBuf::from(&args[i]); }
                    other => { eprintln!("unknown arg {other}"); std::process::exit(1); }
                }
                i += 1;
            }
            cnc_bridge::audit_dual_dfm(mesh_dir, size, slice_mode, orient_set, scales_override, out)
        }
        "generate-dock6d" => {
            let mut episodes = 200usize;
            let mut steps = 20usize;
            let mut size = 128usize;
            let mut seed = 42u64;
            let mut domain_rand = dock6d::DomainRandMode::Clean;
            let mut per_frame_dr = false;
            let mut paired_clean = false;
            let mut include_wrist = false;
            let mut include_rgbd = false;
            let mut v2_lighting = false;
            let mut out = PathBuf::from("dock6d_out");
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--episodes" => { i += 1; episodes = args[i].parse().unwrap(); }
                    "--steps" => { i += 1; steps = args[i].parse().unwrap(); }
                    "--size" => { i += 1; size = args[i].parse().unwrap(); }
                    "--seed" => { i += 1; seed = args[i].parse().unwrap(); }
                    "--domain-rand" => { i += 1; domain_rand = dock6d::DomainRandMode::parse(&args[i]).unwrap(); }
                    "--per-frame-dr" => { per_frame_dr = true; }
                    "--paired-clean" => { paired_clean = true; }
                    "--wrist" => { include_wrist = true; }
                    "--rgbd" => { include_rgbd = true; }
                    "--v2-lighting" | "--v2-aug" => { v2_lighting = true; }
                    "--out" => { i += 1; out = PathBuf::from(&args[i]); }
                    other => { eprintln!("unknown arg {other}"); std::process::exit(1); }
                }
                i += 1;
            }
            dock6d::generate_dock6d(dock6d::Dock6dGenOptions {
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
                out_dir: out,
            })
        }
        "server-dock6d" => dock6d::run_server_dock6d(),
        "check-dock6d" => dock6d::check_dock6d(),
        other => Err(format!("unknown subcommand '{other}'")),
    };
    if let Err(e) = res {
        eprintln!("forma-jepa error: {e}");
        std::process::exit(1);
    }
}
