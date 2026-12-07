//! Multi-family procedural 3D CAD generator + real `forma-print` DFM audit oracle
//! + zero-shot real STL/GLB/OBJ mesh evaluation harness.

#[path = "short_span.rs"]
mod short_span;

#[path = "bridge_repair.rs"]
mod bridge_repair;
use bridge_repair::BridgeEdit;

#[path = "targeted_repair.rs"]
mod targeted_repair;

use forma_core::boolean::{boolean_op, BoolOp};
use forma_core::import::import_mesh;
use forma_core::invariants::MeshInvariants;
use forma_core::math::Vec3;
use forma_core::mesh::{Face, Material, PolyMesh};
use forma_core::primitives::{make_box, make_cone, make_cylinder, make_extrude_2d, make_gear, make_pipe, make_revolve};
use forma_core::render::{render_camera_png_bytes, render_camera_rgb};
use forma_core::spatial::section_z;
use forma_print::{
    audit_mesh, build_heatmap_mesh, default_material_for_printer, list_printers, DfmCheckStatus,
    DfmOptions, DfmReport, MaterialProfile, PrinterProfile,
};
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::time::Instant;

// ---------------------------------------------------------------------------
// Deterministic PRNG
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

    #[inline]
    fn usize(&mut self, n: usize) -> usize {
        (self.next_u64() as usize) % n.max(1)
    }

    #[inline]
    fn bool_p(&mut self, p: f64) -> bool {
        self.uniform(0.0, 1.0) < p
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

pub(crate) fn mat_rgb(name: &str, r: f32, g: f32, b: f32) -> Material {
    Material {
        name: name.into(),
        color: [r, g, b, 1.0],
        metallic: 0.12,
        roughness: 0.45,
        ..Default::default()
    }
}

// Fixed physical build-plate world bounds in millimetres so metric wall thickness,
// height-to-width ratio, overhangs, and floating gaps are visually readable!
const PLATE_SIZE_MM: f64 = 92.0;
const WORLD_BOUNDS_MM: ([f64; 3], [f64; 3]) = ([-50.0, -50.0, -3.5], [50.0, 50.0, 82.0]);
const AZ_STEP: f64 = 0.52; // ~30 deg max per step
const EL_STEP: f64 = 0.24; // ~14 deg max per step
const EL_MIN: f64 = 0.24;  // ~14 deg
const EL_MAX: f64 = 1.18;  // ~68 deg

pub(crate) const PALETTE: &[[f32; 3]] = &[
    [0.52, 0.64, 0.78], // titanium blue-gray
    [0.24, 0.50, 0.86], // cobalt PLA
    [0.86, 0.42, 0.26], // terracotta / coral
    [0.20, 0.68, 0.48], // emerald PETG
    [0.86, 0.68, 0.24], // brass / ochre
    [0.64, 0.56, 0.78], // anodized lavender
    [0.74, 0.76, 0.79], // matte aluminum
    [0.36, 0.42, 0.48], // carbon slate
    [0.84, 0.54, 0.34], // copper bronze
];

pub const MULTIFAM_METRIC_NAMES: &[&str] = &[
    "family_id",
    "printable",
    "overhang_flag",
    "bridge_flag",
    "thin_wall_flag",
    "bed_adhesion_flag",
    "floating_flag",
    "min_wall_mm",
    "overhang_area_mm2",
    "bridge_ceil_count",
    "bed_contact_mm2",
    "height_to_width",
    "floating_islands",
    "volume_cm3",
    "surface_area_cm2",
    "print_time_min",
    "az_rad",
    "el_rad",
];

fn make_buildplate() -> PolyMesh {
    let mut bed = make_box(PLATE_SIZE_MM, PLATE_SIZE_MM, 2.2, 100);
    bed.translate(Vec3::new(0.0, 0.0, -1.1));
    bed.assign_material(mat_rgb("build_plate", 0.22, 0.25, 0.30), None);

    // Subtle front-edge axis stripe so camera azimuth orientation is unambiguous
    let mut stripe = make_box(PLATE_SIZE_MM, 2.0, 0.6, 101);
    stripe.translate(Vec3::new(0.0, -0.5 * PLATE_SIZE_MM + 1.0, 0.3));
    stripe.assign_material(mat_rgb("plate_front_ref", 0.85, 0.42, 0.22), None);
    bed.append_mesh(&stripe);
    bed
}

pub(crate) fn seat_on_bed_centered(mesh: &mut PolyMesh) {
    let bb = mesh.aabb();
    let cx = 0.5 * (bb.min.x + bb.max.x);
    let cy = 0.5 * (bb.min.y + bb.max.y);
    mesh.translate(Vec3::new(-cx, -cy, -bb.min.z));
}

fn cam_dir_from_az_el(az: f64, el: f64) -> Vec3 {
    // Camera positioned at (cos(el)*cos(az), cos(el)*sin(az), sin(el)), looking toward origin
    Vec3::new(-el.cos() * az.cos(), -el.cos() * az.sin(), -el.sin())
}

pub(crate) fn status_flagged(report: &DfmReport, key: &str) -> f64 {
    match report.checks.get(key).copied().unwrap_or(DfmCheckStatus::Pass) {
        DfmCheckStatus::Warn | DfmCheckStatus::Fail => 1.0,
        _ => 0.0,
    }
}

fn pack_dfm_metrics(family_id: usize, report: &DfmReport, az: f64, el: f64) -> [f32; 18] {
    let s = &report.stats;
    let min_wall = s.min_wall_measured_mm.unwrap_or(10.0).clamp(0.0, 15.0);
    let oh_flag = status_flagged(report, "overhangs");
    let br_flag = status_flagged(report, "bridges");
    let tw_flag = status_flagged(report, "wall_thickness");
    let ba_flag = status_flagged(report, "bed_adhesion");
    let fl_flag = status_flagged(report, "floating_islands");
    [
        family_id as f32,
        if report.printable { 1.0 } else { 0.0 },
        oh_flag as f32,
        br_flag as f32,
        tw_flag as f32,
        ba_flag as f32,
        fl_flag as f32,
        min_wall as f32,
        s.overhang_area_mm2.min(5000.0) as f32,
        (s.bridge_face_count + s.unsupported_ceiling_count) as f32,
        s.bed_contact_area_mm2.min(8000.0) as f32,
        s.height_to_width_ratio.min(10.0) as f32,
        s.floating_island_count as f32,
        s.volume_cm3.min(500.0) as f32,
        (s.surface_area_mm2 / 100.0).min(500.0) as f32,
        s.print_time_min.min(1000.0) as f32,
        az as f32,
        el as f32,
    ]
}

// ---------------------------------------------------------------------------
// 7 Procedural Mechanical CAD Families (all in real millimetres, seated z=0)
// ---------------------------------------------------------------------------

fn gen_family_flange(rng: &mut Rng) -> PolyMesh {
    let w = rng.uniform(30.0, 68.0);
    let d = rng.uniform(24.0, 58.0);
    // Intentionally span thin (0.5..1.1mm) AND solid (2.5..12mm) plates
    let h = if rng.bool_p(0.35) { rng.uniform(0.55, 1.05) } else { rng.uniform(3.0, 14.0) };
    let mut part = make_box(w, d, h, 1);
    let n_holes = 1 + rng.usize(3);
    for hi in 0..n_holes {
        let r = rng.uniform(3.0, (w.min(d) * 0.22).max(3.5));
        let hx = rng.uniform(-0.32 * w, 0.32 * w);
        let hy = rng.uniform(-0.32 * d, 0.32 * d);
        let mut cyl = make_cylinder(r, h + 4.0, 18, 2 + hi as u32);
        cyl.translate(Vec3::new(hx, hy, 0.0));
        if let Ok(cut) = boolean_op(&part, &cyl, BoolOp::Difference, Some("hole"), 10 + hi as u32) {
            part = cut;
        }
    }
    // Optional raised boss on top
    if rng.bool_p(0.5) {
        let br = rng.uniform(5.0, 13.0);
        let bh = rng.uniform(6.0, 22.0);
        let mut boss = make_cylinder(br, bh, 18, 20);
        boss.translate(Vec3::new(0.0, 0.0, 0.5 * (h + bh) - 0.2));
        if let Ok(u) = boolean_op(&part, &boss, BoolOp::Union, Some("boss"), 21) {
            part = u;
        }
    }
    seat_on_bed_centered(&mut part);
    part
}

fn gen_family_l_bracket(rng: &mut Rng) -> PolyMesh {
    let w = rng.uniform(24.0, 56.0);
    let d = rng.uniform(24.0, 54.0);
    let h = rng.uniform(22.0, 56.0);
    let t = if rng.bool_p(0.30) { rng.uniform(0.55, 1.05) } else { rng.uniform(3.0, 9.0) };

    let mut base = make_box(w, d, t, 1);
    base.translate(Vec3::new(0.0, 0.0, 0.5 * t));

    let mut wall = make_box(t, d, h, 2);
    wall.translate(Vec3::new(-0.5 * w + 0.5 * t, 0.0, 0.5 * h));
    let mut part = boolean_op(&base, &wall, BoolOp::Union, Some("wall"), 3).unwrap_or_else(|_| {
        base.append_mesh(&wall);
        base
    });

    // 55% chance of an upper horizontal cantilever overhang shelf (triggers overhang / ceiling checks!)
    if rng.bool_p(0.55) {
        let arm_len = rng.uniform(12.0, (w * 0.72).max(14.0));
        let arm_t = rng.uniform(2.5, 7.0);
        let mut arm = make_box(arm_len, d * 0.85, arm_t, 4);
        arm.translate(Vec3::new(-0.5 * w + 0.5 * arm_len, 0.0, h - 0.5 * arm_t));
        if let Ok(u) = boolean_op(&part, &arm, BoolOp::Union, Some("arm"), 5) {
            part = u;
        }
    }
    // Optional tip-over orientation (standing on thin edge)
    if rng.bool_p(0.20) {
        part.rotate_deg(0.0, 90.0, 0.0);
    }
    seat_on_bed_centered(&mut part);
    part
}

fn gen_family_enclosure(rng: &mut Rng) -> PolyMesh {
    let w = rng.uniform(28.0, 62.0);
    let d = rng.uniform(24.0, 54.0);
    let h = rng.uniform(16.0, 44.0);
    let wall_t = if rng.bool_p(0.42) { rng.uniform(0.50, 1.00) } else { rng.uniform(2.4, 5.5) };
    let outer = make_box(w, d, h, 1);
    let iw = (w - 2.0 * wall_t).max(4.0);
    let id = (d - 2.0 * wall_t).max(4.0);
    let mut inner = make_box(iw, id, h + 2.0, 2);
    inner.translate(Vec3::new(0.0, 0.0, wall_t + 1.0));
    let mut part = boolean_op(&outer, &inner, BoolOp::Difference, Some("cavity"), 3).unwrap_or(outer);

    // Optional side window cutout (creates real horizontal bridge over the port!)
    if rng.bool_p(0.50) {
        let pw = rng.uniform(8.0, (iw * 0.75).max(9.0));
        let ph = rng.uniform(6.0, (h * 0.45).max(7.0));
        let mut port = make_box(pw, d + 6.0, ph, 4);
        port.translate(Vec3::new(0.0, 0.0, -0.1 * h));
        if let Ok(c) = boolean_op(&part, &port, BoolOp::Difference, Some("port"), 5) {
            part = c;
        }
    }
    seat_on_bed_centered(&mut part);
    part
}

fn gen_family_arch_pipe(rng: &mut Rng) -> PolyMesh {
    if rng.bool_p(0.55) {
        // Bridge / gantry arch (two legs + overhead span -> tests bridge span & overhangs!)
        let span = rng.uniform(10.0, 42.0);
        let leg_w = rng.uniform(5.0, 11.0);
        let d = rng.uniform(14.0, 32.0);
        let h = rng.uniform(18.0, 46.0);
        let top_t = if rng.bool_p(0.30) { rng.uniform(0.65, 1.1) } else { rng.uniform(4.0, 9.0) };

        let mut leg_l = make_box(leg_w, d, h, 1);
        leg_l.translate(Vec3::new(-0.5 * (span + leg_w), 0.0, 0.5 * h));
        let mut leg_r = make_box(leg_w, d, h, 2);
        leg_r.translate(Vec3::new(0.5 * (span + leg_w), 0.0, 0.5 * h));
        let mut top = make_box(span + 2.0 * leg_w, d, top_t, 3);
        top.translate(Vec3::new(0.0, 0.0, h - 0.5 * top_t));

        let mut part = boolean_op(&top, &leg_l, BoolOp::Union, Some("leg_l"), 4).unwrap_or_else(|_| {
            top.append_mesh(&leg_l);
            top
        });
        part = boolean_op(&part, &leg_r, BoolOp::Union, Some("leg_r"), 5).unwrap_or_else(|_| {
            part.append_mesh(&leg_r);
            part
        });
        seat_on_bed_centered(&mut part);
        part
    } else {
        // Hollow pipe / sleeve (vertical or horizontal -> cylindrical thin wall / bore overhang!)
        let r_out = rng.uniform(12.0, 28.0);
        let wall = if rng.bool_p(0.40) { rng.uniform(0.55, 1.05) } else { rng.uniform(2.5, 6.5) };
        let r_in = (r_out - wall).max(3.0);
        let h = rng.uniform(18.0, 58.0);
        let mut part = make_pipe(r_out, r_in, h, 24, 1).unwrap_or_else(|_| make_cylinder(r_out, h, 24, 1));
        if rng.bool_p(0.40) {
            part.rotate_deg(90.0, 0.0, 0.0);
        }
        seat_on_bed_centered(&mut part);
        part
    }
}

fn gen_family_spur_gear(rng: &mut Rng) -> PolyMesh {
    let teeth = 10 + rng.usize(14); // 10..23
    let module = rng.uniform(1.6, 3.0);
    let h = if rng.bool_p(0.28) { rng.uniform(0.65, 1.1) } else { rng.uniform(5.0, 14.0) };
    let pitch_r = 0.5 * (teeth as f64) * module;
    let bore = rng.uniform(2.5, (pitch_r * 0.42).max(3.0));
    let mut part = make_gear(teeth, module, h, 20.0, bore, 1).unwrap_or_else(|_| make_cylinder(pitch_r, h, 24, 1));
    // Optional stepped hub boss
    if rng.bool_p(0.55) {
        let hub_r = (bore + rng.uniform(3.5, 8.0)).min(pitch_r * 0.72);
        let hub_h = rng.uniform(6.0, 20.0);
        if let Ok(mut hub) = make_pipe(hub_r, bore, hub_h, 20, 2) {
            hub.translate(Vec3::new(0.0, 0.0, 0.5 * (h + hub_h) - 0.3));
            if let Ok(u) = boolean_op(&part, &hub, BoolOp::Union, Some("hub"), 3) {
                part = u;
            }
        }
    }
    // Occasionally stand gear vertically on teeth (bad bed contact + overhang!)
    if rng.bool_p(0.22) {
        part.rotate_deg(90.0, 0.0, 0.0);
    }
    seat_on_bed_centered(&mut part);
    part
}

fn gen_family_revolve_tower(rng: &mut Rng) -> PolyMesh {
    let r_base = rng.uniform(4.5, 24.0);
    let r_mid = rng.uniform(6.0, 28.0);
    let r_top = rng.uniform(5.0, 30.0);
    let h1 = rng.uniform(10.0, 28.0);
    let h2 = h1 + rng.uniform(12.0, 38.0);
    // Inverted mushroom / flare when r_top >> r_base creates steep overhangs + tip-over instability!
    let profile = vec![
        (0.0, 0.0),
        (r_base, 0.0),
        (r_mid, h1),
        (r_top, h2),
        (0.0, h2),
    ];
    let mut part = make_revolve(&profile, 22, 1).unwrap_or_else(|_| make_cylinder(r_base, h2, 22, 1));
    seat_on_bed_centered(&mut part);
    part
}

fn gen_family_multi_part_defect(rng: &mut Rng) -> PolyMesh {
    let w = rng.uniform(28.0, 56.0);
    let d = rng.uniform(24.0, 48.0);
    let h = rng.uniform(8.0, 20.0);
    let mut part = make_box(w, d, h, 1);
    part.translate(Vec3::new(0.0, 0.0, 0.5 * h));

    let bx = rng.uniform(-0.28 * w, 0.28 * w);
    let by = rng.uniform(-0.28 * d, 0.28 * d);
    let br = rng.uniform(5.0, 12.0);
    let bh = rng.uniform(10.0, 24.0);
    let mut piece = make_cylinder(br, bh, 18, 2);

    if rng.bool_p(0.55) {
        // Deliberate floating island hovering 2..14 mm above the base!
        let gap = rng.uniform(2.5, 14.0);
        piece.translate(Vec3::new(bx, by, h + gap + 0.5 * bh));
        part.append_mesh(&piece);
    } else {
        // Cleanly joined secondary tower + optional thin fin
        piece.translate(Vec3::new(bx, by, h + 0.5 * bh - 0.5));
        part = boolean_op(&part, &piece, BoolOp::Union, Some("tower"), 3).unwrap_or_else(|_| {
            part.append_mesh(&piece);
            part
        });
    }
    seat_on_bed_centered(&mut part);
    part
}

fn sample_procedural_part(rng: &mut Rng) -> (usize, PolyMesh) {
    let fam = rng.usize(7);
    let mut mesh = match fam {
        0 => gen_family_flange(rng),
        1 => gen_family_l_bracket(rng),
        2 => gen_family_enclosure(rng),
        3 => gen_family_arch_pipe(rng),
        4 => gen_family_spur_gear(rng),
        5 => gen_family_revolve_tower(rng),
        _ => gen_family_multi_part_defect(rng),
    };
    let col = PALETTE[rng.usize(PALETTE.len())];
    mesh.assign_material(mat_rgb("part", col[0], col[1], col[2]), None);
    (fam, mesh)
}

pub(crate) fn default_fdm_profile() -> (&'static PrinterProfile, &'static MaterialProfile, DfmOptions) {
    let printers = list_printers(None);
    let printer = printers
        .iter()
        .copied()
        .find(|p| p.id.contains("p1s") || p.id.contains("x1c") || p.id.contains("mk4"))
        .unwrap_or(printers[0]);
    let material = default_material_for_printer(printer);
    let mut opts = DfmOptions::default();
    opts.plate_center_xy = false;
    opts.slice_step_mm = Some(1.6); // fast accurate slice sampling for throughput
    (printer, material, opts)
}

fn render_part_on_plate(bed: &PolyMesh, part: &PolyMesh, az: f64, el: f64, size: usize) -> Result<Vec<u8>, String> {
    let mut scene = bed.clone();
    scene.append_mesh(part);
    let dir = cam_dir_from_az_el(az, el);
    render_camera_rgb(&scene, size, dir, Vec3::Z, Some(WORLD_BOUNDS_MM))
}

// ---------------------------------------------------------------------------
// Subcommand 1: generate-multifam
// ---------------------------------------------------------------------------

#[derive(Serialize)]
struct MultiFamMeta {
    env: String,
    families: Vec<&'static str>,
    episodes: usize,
    steps: usize,
    total_frames: usize,
    size: usize,
    action_dim: usize,
    metric_dim: usize,
    metric_names: Vec<&'static str>,
    seed: u64,
    threads: usize,
    elapsed_sec: f64,
    fps: f64,
    printable_rate: f64,
    defect_rates: serde_json::Value,
}

pub fn generate_multifam(
    episodes: usize,
    steps: usize,
    size: usize,
    seed: u64,
    out_dir: PathBuf,
) -> Result<(), String> {
    fs::create_dir_all(&out_dir).map_err(|e| e.to_string())?;
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(episodes.max(1));

    let frame_bytes = size * size * 3;
    let t0 = Instant::now();

    let mut chunks: Vec<(usize, Vec<u8>, Vec<f32>, Vec<f32>, [usize; 6])> = Vec::with_capacity(threads);
    std::thread::scope(|s| {
        let mut handles = Vec::new();
        for tid in 0..threads {
            let ep_start = tid * episodes / threads;
            let ep_end = (tid + 1) * episodes / threads;
            handles.push(s.spawn(move || -> Result<(usize, Vec<u8>, Vec<f32>, Vec<f32>, [usize; 6]), String> {
                let n_ep = ep_end - ep_start;
                let mut pixels = Vec::with_capacity(n_ep * steps * frame_bytes);
                let mut actions = Vec::with_capacity(n_ep * steps * 2);
                let mut states = Vec::with_capacity(n_ep * steps * 18);
                let mut counts = [0usize; 6]; // [printable, oh, br, tw, ba, fl]

                let bed = make_buildplate();
                let (printer, material, opts) = default_fdm_profile();

                for ep in ep_start..ep_end {
                    let mut rng = Rng::new(seed.wrapping_mul(1_000_033).wrapping_add(ep as u64 * 131 + 29));
                    let (fam_id, part) = sample_procedural_part(&mut rng);
                    let report = audit_mesh(&part, printer, material, &opts);

                    if report.printable { counts[0] += 1; }
                    if status_flagged(&report, "overhangs") > 0.5 { counts[1] += 1; }
                    if status_flagged(&report, "bridges") > 0.5 { counts[2] += 1; }
                    if status_flagged(&report, "wall_thickness") > 0.5 { counts[3] += 1; }
                    if status_flagged(&report, "bed_adhesion") > 0.5 { counts[4] += 1; }
                    if status_flagged(&report, "floating_islands") > 0.5 { counts[5] += 1; }

                    let mut az = rng.uniform(-PI, PI);
                    let mut el = rng.uniform(EL_MIN, EL_MAX);
                    let mut drift_az = rng.uniform(-1.0, 1.0);
                    let mut drift_el = rng.uniform(-1.0, 1.0);

                    for step_idx in 0..steps {
                        let rgb = render_part_on_plate(&bed, &part, az, el, size)?;
                        let m = pack_dfm_metrics(fam_id, &report, az, el);
                        pixels.extend_from_slice(&rgb);
                        states.extend_from_slice(&m);

                        let (a_az, a_el) = if step_idx + 1 < steps {
                            if rng.bool_p(0.25) {
                                drift_az = rng.uniform(-1.0, 1.0);
                                drift_el = rng.uniform(-1.0, 1.0);
                            }
                            let da = (0.6 * drift_az + 0.4 * rng.uniform(-1.0, 1.0)).clamp(-1.0, 1.0);
                            let de = (0.6 * drift_el + 0.4 * rng.uniform(-1.0, 1.0)).clamp(-1.0, 1.0);
                            az = wrap_angle(az + da * AZ_STEP);
                            el = (el + de * EL_STEP).clamp(EL_MIN, EL_MAX);
                            (da as f32, de as f32)
                        } else {
                            (0.0f32, 0.0f32)
                        };
                        actions.push(a_az);
                        actions.push(a_el);
                    }
                }
                Ok((tid, pixels, actions, states, counts))
            }));
        }
        for h in handles {
            chunks.push(h.join().unwrap().unwrap());
        }
    });
    chunks.sort_by_key(|c| c.0);

    let mut px_f = BufWriter::new(File::create(out_dir.join("pixels.bin")).map_err(|e| e.to_string())?);
    let mut ac_f = BufWriter::new(File::create(out_dir.join("actions.bin")).map_err(|e| e.to_string())?);
    let mut st_f = BufWriter::new(File::create(out_dir.join("states.bin")).map_err(|e| e.to_string())?);
    let mut tot_counts = [0usize; 6];
    for (_, px, ac, st, c) in chunks {
        px_f.write_all(&px).map_err(|e| e.to_string())?;
        let ac_b: &[u8] = unsafe { std::slice::from_raw_parts(ac.as_ptr() as *const u8, ac.len() * 4) };
        let st_b: &[u8] = unsafe { std::slice::from_raw_parts(st.as_ptr() as *const u8, st.len() * 4) };
        ac_f.write_all(ac_b).map_err(|e| e.to_string())?;
        st_f.write_all(st_b).map_err(|e| e.to_string())?;
        for i in 0..6 {
            tot_counts[i] += c[i];
        }
    }
    px_f.flush().map_err(|e| e.to_string())?;
    ac_f.flush().map_err(|e| e.to_string())?;
    st_f.flush().map_err(|e| e.to_string())?;

    let elapsed = t0.elapsed().as_secs_f64();
    let total_frames = episodes * steps;
    let denom = episodes.max(1) as f64;
    let meta = MultiFamMeta {
        env: "multifam_dfm".into(),
        families: vec![
            "flange",
            "l_bracket",
            "enclosure",
            "arch_pipe",
            "spur_gear",
            "revolve_tower",
            "multi_part_defect",
        ],
        episodes,
        steps,
        total_frames,
        size,
        action_dim: 2,
        metric_dim: 18,
        metric_names: MULTIFAM_METRIC_NAMES.to_vec(),
        seed,
        threads,
        elapsed_sec: (elapsed * 1000.0).round() / 1000.0,
        fps: (total_frames as f64 / elapsed.max(1e-9)).round(),
        printable_rate: ((tot_counts[0] as f64 / denom) * 1000.0).round() / 1000.0,
        defect_rates: serde_json::json!({
            "overhangs": ((tot_counts[1] as f64 / denom) * 1000.0).round() / 1000.0,
            "bridges": ((tot_counts[2] as f64 / denom) * 1000.0).round() / 1000.0,
            "wall_thickness": ((tot_counts[3] as f64 / denom) * 1000.0).round() / 1000.0,
            "bed_adhesion": ((tot_counts[4] as f64 / denom) * 1000.0).round() / 1000.0,
            "floating_islands": ((tot_counts[5] as f64 / denom) * 1000.0).round() / 1000.0,
        }),
    };
    let s_json = serde_json::to_string_pretty(&meta).map_err(|e| e.to_string())?;
    fs::write(out_dir.join("meta.json"), &s_json).map_err(|e| e.to_string())?;
    println!("{s_json}");
    Ok(())
}

// ---------------------------------------------------------------------------
// Subcommand 2: audit-meshes (Zero-Shot Real STL / GLB / OBJ DFM Harness)
// ---------------------------------------------------------------------------

#[derive(Serialize)]
struct AuditedMeshEntry {
    index: usize,
    filename: String,
    orientation: String,
    scale_mm: f64,
    printable: bool,
    overhang_flag: bool,
    bridge_flag: bool,
    thin_wall_flag: bool,
    bed_adhesion_flag: bool,
    floating_flag: bool,
    min_wall_mm: f64,
    overhang_area_mm2: f64,
    volume_cm3: f64,
    heatmap_png: Option<String>,
}

pub(crate) fn normalize_real_mesh_to_mm(mesh: &mut PolyMesh, target_max_mm: f64) -> f64 {
    let bb = mesh.aabb();
    let max_dim = (bb.max.x - bb.min.x)
        .max(bb.max.y - bb.min.y)
        .max(bb.max.z - bb.min.z);
    if max_dim <= 1e-9 || !max_dim.is_finite() {
        return 0.0;
    }
    let scale = target_max_mm / max_dim;
    mesh.scale(Vec3::new(scale, scale, scale));
    seat_on_bed_centered(mesh);
    target_max_mm
}

pub fn audit_real_meshes(mesh_dir: PathBuf, size: usize, out_dir: PathBuf, save_heatmaps: bool) -> Result<(), String> {
    fs::create_dir_all(&out_dir).map_err(|e| e.to_string())?;
    let hm_dir = out_dir.join("heatmaps");
    if save_heatmaps {
        fs::create_dir_all(&hm_dir).map_err(|e| e.to_string())?;
    }

    let mut files: Vec<PathBuf> = Vec::new();
    for entry in fs::read_dir(&mesh_dir).map_err(|e| e.to_string())? {
        let p = entry.map_err(|e| e.to_string())?.path();
        if !p.is_file() {
            continue;
        }
        let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
        if matches!(ext.as_str(), "stl" | "glb" | "obj") {
            files.push(p);
        }
    }
    files.sort();

    let bed = make_buildplate();
    let (printer, material, opts) = default_fdm_profile();

    let orientations: &[(&str, f64, f64, f64)] = &[
        ("upright_0", 0.0, 0.0, 0.0),
        ("side_x90", 90.0, 0.0, 0.0),
        ("side_y90", 0.0, 90.0, 0.0),
        ("inverted_180", 180.0, 0.0, 0.0),
    ];
    let scales_mm: &[f64] = &[32.0, 62.0]; // small scale tests thin walls; medium scale tests overhangs/bridges!
    let orbit_views: &[(f64, f64)] = &[
        (0.62, 0.58),
        (2.19, 0.58),
        (-2.52, 0.58),
        (-0.95, 0.58),
    ];

    let mut pixels: Vec<u8> = Vec::new();
    let mut states: Vec<f32> = Vec::new();
    let mut entries: Vec<AuditedMeshEntry> = Vec::new();
    let mut idx = 0usize;

    for (fi, path) in files.iter().enumerate() {
        let fname = path.file_name().and_then(|n| n.to_str()).unwrap_or("mesh").to_string();
        let base_mesh = match import_mesh(path) {
            Ok(m) if !m.faces.is_empty() && !m.verts.is_empty() => m,
            Ok(_) => continue,
            Err(_) => continue,
        };
        let col = PALETTE[fi % PALETTE.len()];

        for &target_mm in scales_mm {
            for &(oname, rx, ry, rz) in orientations {
                let mut m = base_mesh.clone();
                m.rotate_deg(rx, ry, rz);
                let actual_mm = normalize_real_mesh_to_mm(&mut m, target_mm);
                if actual_mm <= 0.0 {
                    continue;
                }
                m.assign_material(mat_rgb("real_part", col[0], col[1], col[2]), None);

                let report = audit_mesh(&m, printer, material, &opts);
                // Render 4 orbit views per configuration
                for &(az, el) in orbit_views {
                    let rgb = render_part_on_plate(&bed, &m, az, el, size)?;
                    pixels.extend_from_slice(&rgb);
                }
                let met = pack_dfm_metrics(99, &report, orbit_views[0].0, orbit_views[0].1);
                states.extend_from_slice(&met);

                let mut hm_rel = None;
                if save_heatmaps && target_mm > 50.0 && (oname == "upright_0" || oname == "inverted_180") {
                    let hm_mesh = build_heatmap_mesh(&m, &report.face_severities);
                    let mut hm_scene = bed.clone();
                    hm_scene.append_mesh(&hm_mesh);
                    let png = render_camera_png_bytes(
                        &hm_scene,
                        256,
                        cam_dir_from_az_el(0.68, 0.58),
                        Vec3::Z,
                        Some(WORLD_BOUNDS_MM),
                    )?;
                    let hm_name = format!("{:03}_{}_{}.png", idx, fname.replace('.', "_"), oname);
                    fs::write(hm_dir.join(&hm_name), &png).map_err(|e| e.to_string())?;
                    hm_rel = Some(hm_name);
                }

                entries.push(AuditedMeshEntry {
                    index: idx,
                    filename: fname.clone(),
                    orientation: oname.into(),
                    scale_mm: actual_mm,
                    printable: report.printable,
                    overhang_flag: met[2] > 0.5,
                    bridge_flag: met[3] > 0.5,
                    thin_wall_flag: met[4] > 0.5,
                    bed_adhesion_flag: met[5] > 0.5,
                    floating_flag: met[6] > 0.5,
                    min_wall_mm: (met[7] as f64 * 100.0).round() / 100.0,
                    overhang_area_mm2: (met[8] as f64 * 10.0).round() / 10.0,
                    volume_cm3: (met[13] as f64 * 100.0).round() / 100.0,
                    heatmap_png: hm_rel,
                });
                idx += 1;
            }
        }
    }

    fs::write(out_dir.join("pixels.bin"), &pixels).map_err(|e| e.to_string())?;
    let st_b: &[u8] = unsafe { std::slice::from_raw_parts(states.as_ptr() as *const u8, states.len() * 4) };
    fs::write(out_dir.join("states.bin"), st_b).map_err(|e| e.to_string())?;

    let manifest = serde_json::json!({
        "mesh_dir": mesh_dir.to_string_lossy(),
        "num_configs": entries.len(),
        "views_per_config": orbit_views.len(),
        "size": size,
        "metric_dim": 18,
        "metric_names": MULTIFAM_METRIC_NAMES,
        "entries": entries,
    });
    let m_json = serde_json::to_string_pretty(&manifest).map_err(|e| e.to_string())?;
    fs::write(out_dir.join("manifest.json"), &m_json).map_err(|e| e.to_string())?;
    println!(
        "{{\"num_configs\": {}, \"views_per_config\": {}, \"size\": {}, \"printable\": {}}}",
        entries.len(),
        orbit_views.len(),
        size,
        entries.iter().filter(|e| e.printable).count()
    );
    Ok(())
}

// ===========================================================================
// Experiment 7b (v2): Tight-Cropped 10mm Calibrated NDT Quartet + 4D Morphing
// ===========================================================================

const V2_EL_MIN: f64 = -0.65; // ~ -37 deg (underside views!)
const V2_EL_MAX: f64 = 1.12;  // ~ +64 deg
const V2_DP_STEP: f64 = 0.24; // continuous morph step per frame in [0, 1]
const V2_ORBIT_AZ_STEP: f64 = 0.56;
const V2_ORBIT_EL_STEP: f64 = 0.34;
const V2_MORPH_AZ_STEP: f64 = 0.24;
const V2_MORPH_EL_STEP: f64 = 0.16;

/// Fast calibrated `10 mm x 10 mm` checkerboard build plate (`2*n_half` tiles per axis)
/// with subtle alternating slate tones and a thin front-edge amber orientation bar.
fn make_checkerboard_plate(n_half: i32) -> PolyMesh {
    let mut m = PolyMesh::new();
    let m_light = m.add_material(mat_rgb("tile_light", 0.31, 0.35, 0.41));
    let m_dark = m.add_material(mat_rgb("tile_dark", 0.21, 0.24, 0.30));
    let m_rim = m.add_material(mat_rgb("plate_rim", 0.15, 0.18, 0.23));
    let m_ref = m.add_material(mat_rgb("front_ref_bar", 0.88, 0.44, 0.20));

    let n = (2 * n_half) as usize;
    let pitch = 10.0;
    let half_mm = (n_half as f64) * pitch;
    let thick = 1.6;

    // Shared top grid vertices (n+1) x (n+1) at z = 0.0
    for iy in 0..=n {
        let y = -half_mm + (iy as f64) * pitch;
        for ix in 0..=n {
            let x = -half_mm + (ix as f64) * pitch;
            m.verts.push(Vec3::new(x, y, 0.0));
        }
    }
    let stride = n + 1;
    let mut lin = 1u64;
    for iy in 0..n {
        for ix in 0..n {
            let v00 = iy * stride + ix;
            let v10 = iy * stride + (ix + 1);
            let v11 = (iy + 1) * stride + (ix + 1);
            let v01 = (iy + 1) * stride + ix;
            let mut f = Face::new([v00, v10, v11, v01], lin, 200);
            f.mat_id = if (ix + iy) % 2 == 0 { m_light } else { m_dark };
            lin += 1;
            m.faces.push(f);
        }
    }

    // Bottom 4 corners + 4 outer skirt walls + bottom quad
    let b0 = m.verts.len();
    m.verts.push(Vec3::new(-half_mm, -half_mm, -thick));
    m.verts.push(Vec3::new(half_mm, -half_mm, -thick));
    m.verts.push(Vec3::new(half_mm, half_mm, -thick));
    m.verts.push(Vec3::new(-half_mm, half_mm, -thick));
    let t00 = 0;
    let t10 = n;
    let t11 = n * stride + n;
    let t01 = n * stride;

    for quad in [
        [b0, b0 + 3, b0 + 2, b0 + 1],
        [b0, b0 + 1, t10, t00],
        [b0 + 1, b0 + 2, t11, t10],
        [b0 + 2, b0 + 3, t01, t11],
        [b0 + 3, b0, t00, t01],
    ] {
        let mut f = Face::new(quad, lin, 201);
        f.mat_id = m_rim;
        lin += 1;
        m.faces.push(f);
    }

    // Crisp 1.5 mm wide front-edge reference bar along y = -half_mm
    let mut bar = make_box(2.0 * half_mm, 1.5, 0.45, 202);
    bar.translate(Vec3::new(0.0, -half_mm + 0.75, 0.225));
    bar.assign_material(mat_rgb("front_ref_bar", 0.88, 0.44, 0.20), None);
    let _ = m_ref;
    m.append_mesh(&bar);
    m.smooth_angle_deg = None;
    m
}

pub(crate) struct CheckerPlateCache {
    // Indexed by n_half - 2 for n_half in 2..=6 (plates: 40, 60, 80, 100, 120 mm)
    plates: [PolyMesh; 5],
}

impl CheckerPlateCache {
    pub(crate) fn new() -> Self {
        Self {
            plates: [
                make_checkerboard_plate(2),
                make_checkerboard_plate(3),
                make_checkerboard_plate(4),
                make_checkerboard_plate(5),
                make_checkerboard_plate(6),
            ],
        }
    }

    fn for_part(&self, part: &PolyMesh) -> &PolyMesh {
        let bb = part.aabb();
        let rx = bb.min.x.abs().max(bb.max.x.abs());
        let ry = bb.min.y.abs().max(bb.max.y.abs());
        let n_half = (((rx.max(ry) + 6.0) / 10.0).ceil() as usize).clamp(2, 6);
        &self.plates[n_half - 2]
    }
}

/// Compute tight-cropped world bounds around a seated part (`~16%` pad) and approximate `mm_per_px`.
fn tight_bounds_for_part(part: &PolyMesh, pad_frac: f64, size: usize) -> (([f64; 3], [f64; 3]), f64) {
    let bb = part.aabb();
    let dx = (bb.max.x - bb.min.x).max(4.0);
    let dy = (bb.max.y - bb.min.y).max(4.0);
    let dz = (bb.max.z - bb.min.z).max(4.0);
    let max_dim = dx.max(dy).max(dz).max(8.0);
    let pad = pad_frac * max_dim;
    let bmin = [bb.min.x - pad, bb.min.y - pad, (bb.min.z - 2.0).min(-2.0)];
    let bmax = [bb.max.x + pad, bb.max.y + pad, bb.max.z + pad];
    // Effective diagonal span in iso projection (~1.25x max_dim) over 92% of `size` pixels
    let proj_span_mm = (dx + dy).max(dz) * 0.78 + 2.0 * pad;
    let mm_per_px = proj_span_mm / (0.92 * (size.max(32) as f64));
    ((bmin, bmax), mm_per_px)
}

/// Extract raw 2D horizontal slice segments at elevation `Z = z` (same half-open convention
/// as `forma_core::spatial::section_z`, resilient to open/non-watertight imported STLs).
fn slice_segments_z(mesh: &PolyMesh, z: f64) -> Vec<((f64, f64), (f64, f64))> {
    let mut segs = Vec::new();
    for fi in 0..mesh.faces.len() {
        for [ia, ib, ic] in mesh.triangulate_face(fi) {
            let v = [mesh.verts[ia], mesh.verts[ib], mesh.verts[ic]];
            let d = [v[0].z - z, v[1].z - z, v[2].z - z];
            let above = [d[0] >= 0.0, d[1] >= 0.0, d[2] >= 0.0];
            let cnt = above.iter().filter(|&&b| b).count();
            if cnt == 0 || cnt == 3 {
                continue;
            }
            let mut pts = [(0.0f64, 0.0f64); 2];
            let mut k = 0usize;
            for i in 0..3 {
                let j = (i + 1) % 3;
                if above[i] != above[j] {
                    let denom = d[i] - d[j];
                    if denom.abs() > 1e-12 {
                        let t = d[i] / denom;
                        let p = v[i].lerp(v[j], t);
                        if k < 2 {
                            pts[k] = (p.x, p.y);
                            k += 1;
                        }
                    }
                }
            }
            if k == 2 {
                let len = (pts[1].0 - pts[0].0).hypot(pts[1].1 - pts[0].1);
                if len > 1e-7 && len.is_finite() {
                    segs.push((pts[0], pts[1]));
                }
            }
        }
    }
    segs
}

#[inline]
fn blend_px(rgb: &mut [u8], w: usize, x: i32, y: i32, col: [u8; 3], alpha: f32) {
    if x < 0 || y < 0 || x >= w as i32 || y >= w as i32 {
        return;
    }
    let idx = (y as usize * w + x as usize) * 3;
    let inv = 1.0 - alpha;
    rgb[idx] = (rgb[idx] as f32 * inv + col[0] as f32 * alpha).clamp(0.0, 255.0) as u8;
    rgb[idx + 1] = (rgb[idx + 1] as f32 * inv + col[1] as f32 * alpha).clamp(0.0, 255.0) as u8;
    rgb[idx + 2] = (rgb[idx + 2] as f32 * inv + col[2] as f32 * alpha).clamp(0.0, 255.0) as u8;
}

fn draw_thick_line(rgb: &mut [u8], w: usize, x0: f64, y0: f64, x1: f64, y1: f64, col: [u8; 3], alpha: f32, thick: bool) {
    let dx = x1 - x0;
    let dy = y1 - y0;
    let steps = dx.abs().max(dy.abs()).ceil().max(1.0) as i32;
    let steps = steps.min((w * 3) as i32);
    for s in 0..=steps {
        let t = s as f64 / steps as f64;
        let px = (x0 + dx * t).round() as i32;
        let py = (y0 + dy * t).round() as i32;
        blend_px(rgb, w, px, py, col, alpha);
        if thick {
            blend_px(rgb, w, px + 1, py, col, alpha * 0.45);
            blend_px(rgb, w, px, py + 1, col, alpha * 0.45);
        }
    }
}

/// View 3: Pure-Geometry Dual-Height + Bed-Footprint Horizontal Cross-Section Slice (`section_z`)
/// rasterized on the exact `10 mm x 10 mm` metric grid (ZERO DFM label leakage!).
fn render_section_slice_view(part: &PolyMesh, size: usize) -> Vec<u8> {
    let bb = part.aabb();
    let cx = 0.5 * (bb.min.x + bb.max.x);
    let cy = 0.5 * (bb.min.y + bb.max.y);
    let dx = (bb.max.x - bb.min.x).max(4.0);
    let dy = (bb.max.y - bb.min.y).max(4.0);
    let h = (bb.max.z - bb.min.z).max(0.5);

    // Tight framing matching Views 0-2 (~18% margin around XY extent)
    let xy_half = 0.5 * dx.max(dy).max(8.0) * 1.18;
    let s_f = size as f64;
    let world_to_px = |wx: f64, wy: f64| -> (f64, f64) {
        let px = ((wx - cx) / (2.0 * xy_half) + 0.5) * s_f;
        let py = (0.5 - (wy - cy) / (2.0 * xy_half)) * s_f;
        (px, py)
    };

    // 1. Background calibrated 10 mm x 10 mm metric checkerboard + subtle 10mm gridlines
    let mut rgb = vec![0u8; size * size * 3];
    for py in 0..size {
        let wy = cy + (0.5 - (py as f64 + 0.5) / s_f) * (2.0 * xy_half);
        let gy = (wy / 10.0).floor() as i32;
        let fy = (wy / 10.0 - wy.div_euclid(10.0) / 10.0).abs();
        let _ = fy;
        let near_y_grid = ((wy + 1000.0) % 10.0).min(10.0 - ((wy + 1000.0) % 10.0)) < (xy_half * 1.6 / s_f);
        for px in 0..size {
            let wx = cx + ((px as f64 + 0.5) / s_f - 0.5) * (2.0 * xy_half);
            let gx = (wx / 10.0).floor() as i32;
            let near_x_grid = ((wx + 1000.0) % 10.0).min(10.0 - ((wx + 1000.0) % 10.0)) < (xy_half * 1.6 / s_f);
            let tile_light = (gx + gy).rem_euclid(2) == 0;
            let mut c = if tile_light { [30u8, 36, 46] } else { [22u8, 27, 36] };
            if near_x_grid || near_y_grid {
                c = [44, 52, 66];
            }
            let idx = (py * size + px) * 3;
            rgb[idx] = c[0];
            rgb[idx + 1] = c[1];
            rgb[idx + 2] = c[2];
        }
    }

    // Front reference indicator bar along bottom 2px (consistent orientation cue with 3D views)
    for py in size.saturating_sub(2)..size {
        for px in 0..size {
            let idx = (py * size + px) * 3;
            rgb[idx] = 195;
            rgb[idx + 1] = 100;
            rgb[idx + 2] = 48;
        }
    }

    // 2. Three pure-geometry horizontal cross-sections:
    //    - Bed footprint (z = min.z + clamp(0.03*H, 0.12, 0.45)) -> Warm Gold
    //    - Lower slice   (z = min.z + 0.25*H)                    -> Bright Cyan
    //    - Upper slice   (z = min.z + 0.65*H)                    -> Crisp Coral/Magenta
    let z_bed = bb.min.z + (0.03 * h).clamp(0.12, 0.45).min(0.18 * h);
    let z_lo = bb.min.z + 0.25 * h;
    let z_hi = bb.min.z + 0.65 * h;
    // Touch forma_core::spatial::section_z on lower slice (zero cost sanity parity)
    let _ = section_z(part, z_lo);

    let layers: &[(f64, [u8; 3], [u8; 3], f32)] = &[
        (z_bed, [245, 190, 66], [215, 160, 48], 0.20),
        (z_lo, [42, 214, 244], [30, 175, 210], 0.26),
        (z_hi, [244, 96, 148], [220, 72, 128], 0.26),
    ];

    let mut xs_buf: Vec<f64> = Vec::with_capacity(64);
    for &(z, stroke_col, fill_col, fill_alpha) in layers {
        let segs = slice_segments_z(part, z);
        if segs.is_empty() {
            continue;
        }
        let px_segs: Vec<((f64, f64), (f64, f64))> = segs
            .iter()
            .map(|&(a, b)| (world_to_px(a.0, a.1), world_to_px(b.0, b.1)))
            .collect();

        // Safe even-odd scanline fill (only fills rows with even crossing count -> zero streaks on open STLs!)
        for py in 0..size {
            let yf = py as f64 + 0.5;
            xs_buf.clear();
            for &((x0, y0), (x1, y1)) in &px_segs {
                if (y0 <= yf && yf < y1) || (y1 <= yf && yf < y0) {
                    let t = (yf - y0) / (y1 - y0);
                    xs_buf.push(x0 + t * (x1 - x0));
                }
            }
            if xs_buf.len() >= 2 && xs_buf.len() % 2 == 0 {
                xs_buf.sort_unstable_by(|a, b| a.total_cmp(b));
                for pair in xs_buf.chunks_exact(2) {
                    let xa = (pair[0].floor() as i32).max(0);
                    let xb = (pair[1].ceil() as i32).min(size as i32 - 1);
                    for px in xa..=xb {
                        blend_px(&mut rgb, size, px, py as i32, fill_col, fill_alpha);
                    }
                }
            }
        }

        // Crisp 1.5px slice contour lines on top
        for &((x0, y0), (x1, y1)) in &px_segs {
            draw_thick_line(&mut rgb, size, x0, y0, x1, y1, stroke_col, 0.96, size >= 96);
        }
    }

    rgb
}

/// Render a single 3D tight-cropped view on the calibrated 10 mm plate (or plate hidden if `el < -0.04`).
fn render_part_v2_view(
    plates: &CheckerPlateCache,
    part: &PolyMesh,
    az: f64,
    el: f64,
    bounds: ([f64; 3], [f64; 3]),
    size: usize,
    hide_plate: bool,
) -> Result<Vec<u8>, String> {
    let dir = cam_dir_from_az_el(az, el);
    if hide_plate || el < -0.04 {
        render_camera_rgb(part, size, dir, Vec3::Z, Some(bounds))
    } else {
        let mut scene = plates.for_part(part).clone();
        scene.append_mesh(part);
        render_camera_rgb(&scene, size, dir, Vec3::Z, Some(bounds))
    }
}

/// View 3 slice mode for the 4-View Pure-Geometry NDT Quartet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SliceMode {
    /// Original 3-height cross-section outline (3%, 25%, 65% H).
    ThreeHeight,
    /// Pure-geometry 12-Height Tomographic Z-Sweep projection (local wall thickness, Z-density, bed/overhang).
    Tomo12,
}

impl SliceMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "3height" => Ok(Self::ThreeHeight),
            "tomo12" => Ok(Self::Tomo12),
            other => Err(format!("unknown --slice-mode '{other}' (expected '3height' or 'tomo12')")),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::ThreeHeight => "3height",
            Self::Tomo12 => "tomo12",
        }
    }
}

/// Reusable per-worker scratch buffers for fast `< 2-3 ms` `tomo12` rasterization.
pub(crate) struct TomoScratch {
    size: usize,
    occ_count: Vec<u8>,
    bed_mask: Vec<u8>,
    floor_mask: Vec<u8>,
    min_width_mm: Vec<f32>,
    cur_mask: Vec<u8>,
    dt_c34: Vec<u16>,
    dil_c34: Vec<u16>,
    local_w_mm: Vec<f32>,
    xs_buf: Vec<f64>,
    plane_segs: Vec<Vec<((f64, f64), (f64, f64))>>,
}

impl TomoScratch {
    pub(crate) fn new(size: usize) -> Self {
        let n = size * size;
        Self {
            size,
            occ_count: vec![0; n],
            bed_mask: vec![0; n],
            floor_mask: vec![0; n],
            min_width_mm: vec![f32::INFINITY; n],
            cur_mask: vec![0; n],
            dt_c34: vec![0; n],
            dil_c34: vec![0; n],
            local_w_mm: vec![0.0; n],
            xs_buf: Vec::with_capacity(64),
            plane_segs: (0..14).map(|_| Vec::with_capacity(128)).collect(),
        }
    }

    fn ensure_size(&mut self, size: usize) {
        if self.size != size {
            let n = size * size;
            self.size = size;
            self.occ_count.resize(n, 0);
            self.bed_mask.resize(n, 0);
            self.floor_mask.resize(n, 0);
            self.min_width_mm.resize(n, f32::INFINITY);
            self.cur_mask.resize(n, 0);
            self.dt_c34.resize(n, 0);
            self.dil_c34.resize(n, 0);
            self.local_w_mm.resize(n, 0.0);
        }
    }
}

const CHAMFER_INF: u16 = 30_000;

/// Fast exact 2-pass Chamfer 3-4 distance transform on an `S x S` grid (units of 1/3 px).
fn chamfer_34_inplace(grid: &mut [u16], size: usize) {
    // Forward pass (top-left -> bottom-right)
    for y in 0..size {
        let row = y * size;
        let prev = row.wrapping_sub(size);
        for x in 0..size {
            let idx = row + x;
            let mut v = grid[idx];
            if v == 0 {
                continue;
            }
            if x > 0 {
                v = v.min(grid[idx - 1].saturating_add(3));
            }
            if y > 0 {
                v = v.min(grid[prev + x].saturating_add(3));
                if x > 0 {
                    v = v.min(grid[prev + x - 1].saturating_add(4));
                }
                if x + 1 < size {
                    v = v.min(grid[prev + x + 1].saturating_add(4));
                }
            }
            grid[idx] = v;
        }
    }
    // Backward pass (bottom-right -> top-left)
    for y in (0..size).rev() {
        let row = y * size;
        let next = row + size;
        for x in (0..size).rev() {
            let idx = row + x;
            let mut v = grid[idx];
            if v == 0 {
                continue;
            }
            if x + 1 < size {
                v = v.min(grid[idx + 1].saturating_add(3));
            }
            if y + 1 < size {
                v = v.min(grid[next + x].saturating_add(3));
                if x + 1 < size {
                    v = v.min(grid[next + x + 1].saturating_add(4));
                }
                if x > 0 {
                    v = v.min(grid[next + x - 1].saturating_add(4));
                }
            }
            grid[idx] = v;
        }
    }
}

/// Extract 2D slice segments across all `z_planes` in a single pass over mesh triangles.
fn slice_segments_multi_z(
    mesh: &PolyMesh,
    z_planes: &[f64],
    out_planes: &mut [Vec<((f64, f64), (f64, f64))>],
) {
    for p in out_planes.iter_mut() {
        p.clear();
    }
    for fi in 0..mesh.faces.len() {
        for [ia, ib, ic] in mesh.triangulate_face(fi) {
            let v = [mesh.verts[ia], mesh.verts[ib], mesh.verts[ic]];
            let z_lo = v[0].z.min(v[1].z).min(v[2].z);
            let z_hi = v[0].z.max(v[1].z).max(v[2].z);
            for (pi, &z) in z_planes.iter().enumerate() {
                if z < z_lo || z > z_hi {
                    continue;
                }
                let d = [v[0].z - z, v[1].z - z, v[2].z - z];
                let above = [d[0] >= 0.0, d[1] >= 0.0, d[2] >= 0.0];
                let cnt = (above[0] as u8) + (above[1] as u8) + (above[2] as u8);
                if cnt == 0 || cnt == 3 {
                    continue;
                }
                let mut pts = [(0.0f64, 0.0f64); 2];
                let mut k = 0usize;
                for i in 0..3 {
                    let j = (i + 1) % 3;
                    if above[i] != above[j] {
                        let denom = d[i] - d[j];
                        if denom.abs() > 1e-12 {
                            let t = d[i] / denom;
                            let p = v[i].lerp(v[j], t);
                            if k < 2 {
                                pts[k] = (p.x, p.y);
                                k += 1;
                            }
                        }
                    }
                }
                if k == 2 {
                    let len = (pts[1].0 - pts[0].0).hypot(pts[1].1 - pts[0].1);
                    if len > 1e-7 && len.is_finite() {
                        out_planes[pi].push((pts[0], pts[1]));
                    }
                }
            }
        }
    }
}

/// Rasterize one horizontal slice's 2D segments into `mask` via safe even-odd scanline fill.
/// Returns `true` if at least one pixel was filled.
fn rasterize_slice_mask(
    segs: &[((f64, f64), (f64, f64))],
    cx: f64,
    cy: f64,
    xy_half: f64,
    size: usize,
    mask: &mut [u8],
    xs_buf: &mut Vec<f64>,
) -> bool {
    mask.fill(0);
    if segs.is_empty() {
        return false;
    }
    let s_f = size as f64;
    let inv_span = 1.0 / (2.0 * xy_half);
    let px_segs: Vec<((f64, f64), (f64, f64))> = segs
        .iter()
        .map(|&(a, b)| {
            let ax = ((a.0 - cx) * inv_span + 0.5) * s_f;
            let ay = (0.5 - (a.1 - cy) * inv_span) * s_f;
            let bx = ((b.0 - cx) * inv_span + 0.5) * s_f;
            let by = (0.5 - (b.1 - cy) * inv_span) * s_f;
            ((ax, ay), (bx, by))
        })
        .collect();

    let mut any_filled = false;
    let s_max = size as i32 - 1;
    for py in 0..size {
        let yf = py as f64 + 0.5;
        xs_buf.clear();
        for &((x0, y0), (x1, y1)) in &px_segs {
            if (y0 <= yf && yf < y1) || (y1 <= yf && yf < y0) {
                let t = (yf - y0) / (y1 - y0);
                xs_buf.push(x0 + t * (x1 - x0));
            }
        }
        if xs_buf.len() >= 2 && xs_buf.len() % 2 == 0 {
            xs_buf.sort_unstable_by(|a, b| a.total_cmp(b));
            let row = py * size;
            for pair in xs_buf.chunks_exact(2) {
                let x_lo = pair[0];
                let x_hi = pair[1];
                if x_hi - x_lo <= 1e-4 {
                    continue;
                }
                let xa = (x_lo.floor() as i32).clamp(0, s_max);
                let mut xb = ((x_hi - 1e-6).floor() as i32).clamp(0, s_max);
                if xb < xa {
                    xb = xa;
                }
                for px in xa..=xb {
                    mask[row + px as usize] = 1;
                }
                any_filled = true;
            }
        }
    }
    any_filled
}

/// View 3 (`tomo12`): Pure-Geometry 12-Height Tomographic Z-Sweep Projection on the calibrated
/// `10 mm x 10 mm` metric grid (ZERO `forma-print` oracle calls!).
/// - R: Minimum local 2D wall thickness across all 12 Z-heights (`1 - clamp(min_w_mm / 3.0, 0, 1)`)
///      via morphological disk opening on Chamfer 3-4 EDT (thin walls/ribs glow bright red-orange;
///      thick > 3 mm solids stay calm with zero false perimeter halo).
/// - G: Multi-height Z occupancy density (`occ_count / 12.0`).
/// - B: Bed footprint (`z_bed`) vs upper overhang projection (`occupied above z_bed && !bed`).
fn render_tomo12_slice_view(part: &PolyMesh, size: usize, scratch: &mut TomoScratch) -> Vec<u8> {
    scratch.ensure_size(size);
    let n = size * size;
    let bb = part.aabb();
    let cx = 0.5 * (bb.min.x + bb.max.x);
    let cy = 0.5 * (bb.min.y + bb.max.y);
    let dx = (bb.max.x - bb.min.x).max(4.0);
    let dy = (bb.max.y - bb.min.y).max(4.0);
    let h = (bb.max.z - bb.min.z).max(0.25);

    let xy_half = 0.5 * dx.max(dy).max(8.0) * 1.18;
    let s_f = size as f64;
    let mm_per_px = (2.0 * xy_half) / s_f;
    let mm_per_px_f32 = mm_per_px as f32;

    // 14 Z-planes: 0..12 = 12 evenly spaced tomographic heights, 12 = z_bed, 13 = z_floor (1.05 mm)
    let mut z_planes = [0.0f64; 14];
    for k in 0..12 {
        z_planes[k] = bb.min.z + (0.04 + 0.92 * (k as f64) / 11.0) * h;
    }
    let z_bed = bb.min.z + (0.03 * h).clamp(0.12, 0.45).min(0.18 * h);
    z_planes[12] = z_bed;
    z_planes[13] = bb.min.z + 1.05;

    // Parity touch with forma_core::spatial::section_z (pure geometry, zero DFM oracle)
    let _ = section_z(part, z_planes[5]);

    slice_segments_multi_z(part, &z_planes, &mut scratch.plane_segs);

    scratch.occ_count.fill(0);
    scratch.min_width_mm.fill(f32::INFINITY);

    // Rasterize z_bed (plane 12) and z_floor (plane 13)
    let has_bed = rasterize_slice_mask(
        &scratch.plane_segs[12],
        cx,
        cy,
        xy_half,
        size,
        &mut scratch.bed_mask,
        &mut scratch.xs_buf,
    );
    let has_floor = if h > 1.2 {
        rasterize_slice_mask(
            &scratch.plane_segs[13],
            cx,
            cy,
            xy_half,
            size,
            &mut scratch.floor_mask,
            &mut scratch.xs_buf,
        )
    } else {
        scratch.floor_mask.fill(0);
        false
    };

    // 6 physical local-thickness levels (mm) for morphological opening via Chamfer 3-4 EDT
    const WIDTH_LEVELS_MM: [f32; 6] = [0.65, 0.95, 1.35, 1.85, 2.40, 3.10];

    for k in 0..12 {
        let filled = rasterize_slice_mask(
            &scratch.plane_segs[k],
            cx,
            cy,
            xy_half,
            size,
            &mut scratch.cur_mask,
            &mut scratch.xs_buf,
        );
        if !filled {
            continue;
        }

        // Accumulate Z occupancy and initialize Chamfer EDT grid
        for i in 0..n {
            if scratch.cur_mask[i] != 0 {
                scratch.occ_count[i] = scratch.occ_count[i].saturating_add(1);
                scratch.dt_c34[i] = CHAMFER_INF;
            } else {
                scratch.dt_c34[i] = 0;
            }
        }
        chamfer_34_inplace(&mut scratch.dt_c34, size);

        let mut max_dt: u16 = 0;
        for i in 0..n {
            if scratch.cur_mask[i] != 0 {
                let d = scratch.dt_c34[i];
                if d > max_dt {
                    max_dt = d;
                }
                // Base local width for thin 1-px vs 2-px walls before higher openings
                let y = i / size;
                let x = i - y * size;
                let horiz_thin = (x == 0 || scratch.cur_mask[i - 1] == 0)
                    && (x + 1 == size || scratch.cur_mask[i + 1] == 0);
                let vert_thin = (y == 0 || scratch.cur_mask[i - size] == 0)
                    && (y + 1 == size || scratch.cur_mask[i + size] == 0);
                scratch.local_w_mm[i] = if horiz_thin || vert_thin {
                    mm_per_px_f32
                } else {
                    1.8 * mm_per_px_f32
                };
            } else {
                scratch.local_w_mm[i] = f32::INFINITY;
            }
        }

        // Morphological opening at increasing disk diameters -> exact local 2D thickness
        // without false red borders on thick (> 3 mm) solids!
        let mut prev_seed_thresh: u16 = 0;
        for &w_mm in &WIDTH_LEVELS_MM {
            let seed_thresh = (((0.5 * (w_mm / mm_per_px_f32) + 0.35) * 3.0).ceil() as u16).max(4);
            if seed_thresh == prev_seed_thresh {
                continue;
            }
            if max_dt < seed_thresh {
                break;
            }
            prev_seed_thresh = seed_thresh;

            for i in 0..n {
                scratch.dil_c34[i] = if scratch.dt_c34[i] >= seed_thresh { 0 } else { CHAMFER_INF };
            }
            chamfer_34_inplace(&mut scratch.dil_c34, size);

            // Any interior pixel within disk radius `seed_thresh` of a thick core has local width >= w_mm
            for i in 0..n {
                if scratch.cur_mask[i] != 0 && scratch.dil_c34[i] <= seed_thresh {
                    scratch.local_w_mm[i] = scratch.local_w_mm[i].max(w_mm);
                }
            }
        }

        // Track minimum local 2D thickness across all 12 Z-heights
        for i in 0..n {
            if scratch.cur_mask[i] != 0 {
                let lw = scratch.local_w_mm[i];
                if lw < scratch.min_width_mm[i] {
                    scratch.min_width_mm[i] = lw;
                }
            }
        }
    }

    // Pure-geometry vertical thickness bound for flat thin plates / floors:
    // (a) If entire part height H < 3.0 mm, vertical thickness is bounded by H.
    if h < 3.0 {
        let h_f32 = h as f32;
        for i in 0..n {
            if scratch.occ_count[i] > 0 || scratch.bed_mask[i] != 0 {
                scratch.min_width_mm[i] = scratch.min_width_mm[i].min(h_f32);
            }
        }
    } else if has_bed && has_floor {
        // (b) Interior of bed footprint (> 1.2 mm from bed edge) that vanishes by z = 1.05 mm
        //     is a thin horizontal floor/flange (< 1.05 mm thick), NOT a sloped outer rim.
        for i in 0..n {
            scratch.dt_c34[i] = if scratch.bed_mask[i] != 0 { CHAMFER_INF } else { 0 };
        }
        chamfer_34_inplace(&mut scratch.dt_c34, size);
        let rim_guard = ((1.2 / mm_per_px_f32) * 3.0).ceil().max(5.0) as u16;
        for i in 0..n {
            if scratch.bed_mask[i] != 0
                && scratch.floor_mask[i] == 0
                && scratch.dt_c34[i] >= rim_guard
            {
                scratch.min_width_mm[i] = scratch.min_width_mm[i].min(0.85);
            }
        }
    }

    // Compose RGB image on calibrated 10 mm x 10 mm metric checkerboard background
    let mut rgb = vec![0u8; n * 3];
    for py in 0..size {
        let wy = cy + (0.5 - (py as f64 + 0.5) / s_f) * (2.0 * xy_half);
        let gy = (wy / 10.0).floor() as i32;
        let near_y_grid =
            ((wy + 1000.0) % 10.0).min(10.0 - ((wy + 1000.0) % 10.0)) < (xy_half * 1.5 / s_f);
        let row = py * size;
        for px in 0..size {
            let i = row + px;
            let occ = scratch.occ_count[i];
            let in_bed = scratch.bed_mask[i] != 0;
            let idx = i * 3;

            if occ == 0 && !in_bed {
                let wx = cx + ((px as f64 + 0.5) / s_f - 0.5) * (2.0 * xy_half);
                let gx = (wx / 10.0).floor() as i32;
                let near_x_grid =
                    ((wx + 1000.0) % 10.0).min(10.0 - ((wx + 1000.0) % 10.0)) < (xy_half * 1.5 / s_f);
                let tile_light = (gx + gy).rem_euclid(2) == 0;
                let c = if near_x_grid || near_y_grid {
                    [40u8, 48, 60]
                } else if tile_light {
                    [26u8, 32, 42]
                } else {
                    [18u8, 22, 30]
                };
                rgb[idx] = c[0];
                rgb[idx + 1] = c[1];
                rgb[idx + 2] = c[2];
            } else {
                // R: Pure-geometry thin-feature radiograph (1 - clamp(min_local_width_mm / 3.0, 0, 1))
                let w_mm = if scratch.min_width_mm[i].is_finite() {
                    scratch.min_width_mm[i]
                } else {
                    3.1
                };
                let thin_score = (1.0 - (w_mm / 3.0).clamp(0.0, 1.0)).clamp(0.0, 1.0);
                // G: Multi-height occupancy density across 12 Z-heights
                let occ_frac = (occ as f32) / 12.0;
                // B: Bed-contact footprint vs upper overhang shadow projection
                let is_overhang_shadow = occ > 0 && !in_bed;

                // Subtle bed-edge contour highlight so exact bed footprint silhouette stays crisp
                let is_bed_edge = in_bed
                    && (px == 0
                        || px + 1 == size
                        || py == 0
                        || py + 1 == size
                        || scratch.bed_mask[i - 1] == 0
                        || scratch.bed_mask[i + 1] == 0
                        || scratch.bed_mask[i - size] == 0
                        || scratch.bed_mask[i + size] == 0);

                // High-contrast tomographic RGB mapping:
                // - Thick bed-supported solid -> calm cool teal/emerald
                // - Thick overhang shadow     -> vivid electric blue
                // - Thin wall/rib (< 1 mm)    -> blazing saturated red-orange (damps G/B smoothly so thin walls pop!)
                let thin_damp_g = 1.0 - 0.58 * thin_score * thin_score;
                let thin_damp_b = 1.0 - 0.68 * thin_score;
                let r_f = 20.0 + 235.0 * thin_score;
                let g_base = 34.0 + 188.0 * occ_frac + if is_bed_edge { 26.0 } else { 0.0 };
                let g_f = g_base * thin_damp_g + 42.0 * thin_score * (1.0 - thin_score);
                let b_base = if is_overhang_shadow {
                    220.0 + 35.0 * (1.0 - thin_score)
                } else if is_bed_edge {
                    185.0
                } else {
                    95.0 + 55.0 * occ_frac
                };
                let b_f = b_base * thin_damp_b;

                rgb[idx] = r_f.clamp(0.0, 255.0) as u8;
                rgb[idx + 1] = g_f.clamp(0.0, 255.0) as u8;
                rgb[idx + 2] = b_f.clamp(0.0, 255.0) as u8;
            }
        }
    }

    // Front reference indicator bar along bottom 2px (consistent with 3D views & 3height)
    for py in size.saturating_sub(2)..size {
        for px in 0..size {
            let idx = (py * size + px) * 3;
            rgb[idx] = 195;
            rgb[idx + 1] = 100;
            rgb[idx + 2] = 48;
        }
    }

    rgb
}

/// Render the canonical 4-View Pure-Geometry NDT Quartet for a single part:
/// - View 0: Front-Left Iso (`az=+35 deg, el=+30 deg`) on calibrated 10mm grid plate
/// - View 1: Back-Right Low-Angle (`az=-145 deg, el=+12 deg`) on calibrated 10mm grid plate
/// - View 2: Underside Inspection (`az=+40 deg, el=-35 deg`, plate hidden)
/// - View 3: Either `3height` Dual-Height `section_z` Slice or `tomo12` 12-Height Tomographic Z-Sweep
pub(crate) fn render_ndt_quartet(
    plates: &CheckerPlateCache,
    part: &PolyMesh,
    size: usize,
    slice_mode: SliceMode,
    scratch: &mut TomoScratch,
) -> Result<([Vec<u8>; 4], f64), String> {
    let (bounds, mm_per_px) = tight_bounds_for_part(part, 0.16, size);
    let v0 = render_part_v2_view(plates, part, 35.0f64.to_radians(), 30.0f64.to_radians(), bounds, size, false)?;
    let v1 = render_part_v2_view(plates, part, (-145.0f64).to_radians(), 12.0f64.to_radians(), bounds, size, false)?;
    let v2 = render_part_v2_view(plates, part, 40.0f64.to_radians(), (-35.0f64).to_radians(), bounds, size, true)?;
    let v3 = match slice_mode {
        SliceMode::ThreeHeight => render_section_slice_view(part, size),
        SliceMode::Tomo12 => render_tomo12_slice_view(part, size, scratch),
    };
    Ok(([v0, v1, v2, v3], mm_per_px))
}

// ---------------------------------------------------------------------------
// 4D Continuous Parametric 7-Family CAD Generator (p0..p3 in [0, 1]^4)
//   p0: scale / XY width
//   p1: wall / plate thickness (log-spaced across the 0.8 mm FDM threshold!)
//   p2: overhang / cantilever / bridge span / flare / floating-gap severity
//   p3: height / aspect ratio
// ---------------------------------------------------------------------------

#[inline]
fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t.clamp(0.0, 1.0)
}

#[inline]
fn wall_thickness_from_p1(p1: f64) -> f64 {
    // Log-like mapping: p1=0 -> 0.44 mm, p1=0.25 -> 0.84 mm (crosses 0.8mm!), p1=0.5 -> 1.62 mm, p1=1.0 -> 6.0 mm
    0.44 * (13.6f64).powf(p1.clamp(0.0, 1.0))
}

fn build_parametric_part(fam: usize, variant: u32, p_raw: [f64; 4], col: [f32; 3], allow_flip: bool) -> PolyMesh {
    build_part_with_local_edits(fam, variant, p_raw, col, allow_flip, [0.0; 4], false, BridgeEdit::None)
}

fn build_part_with_local_edits(fam: usize, variant: u32, p_raw: [f64; 4], col: [f32; 3],
                               allow_flip: bool, local: [f64; 4], targeted: bool, bridge: BridgeEdit) -> PolyMesh {
    let bridge = if local == [0.; 4] { BridgeEdit::None } else { bridge };
    let [u, v, q, t] = if targeted || bridge != BridgeEdit::None { [0.;4] } else { local }.map(|x| x.clamp(0.0, 1.0));
    let p0 = p_raw[0].clamp(0.0, 1.0);
    let p1 = p_raw[1].clamp(0.0, 1.0);
    let p2 = p_raw[2].clamp(0.0, 1.0);
    let p3 = p_raw[3].clamp(0.0, 1.0);
    let wall_t = wall_thickness_from_p1(p1);
    let vbit0 = variant & 1;
    let vbit1 = (variant >> 1) & 1;
    let vbit2 = (variant >> 2) & 1;

    let mut part = match fam % 7 {
        0 => {
            // Family 0: Flange / Stepped Disc-Plate with Bore & Optional Overhang Collar
            let w = lerp(26.0, 66.0, p0);
            let d = w * if vbit0 == 0 { 0.84 } else { 1.0 };
            let h_plate = wall_t.clamp(0.45, 11.0);
            let mut m = make_box(w, d, h_plate, 1);
            // Central or dual through-bore
            let r_hole = lerp(2.8, (w.min(d) * 0.25).max(3.5), p2);
            let mut hole = make_cylinder(r_hole, h_plate + 4.0, 18, 2);
            if vbit1 == 1 {
                hole.translate(Vec3::new(0.18 * w, 0.0, 0.0));
            }
            if let Ok(c) = boolean_op(&m, &hole, BoolOp::Difference, Some("bore"), 3) {
                m = c;
            }
            // Raised central boss + overhanging collar when p2 > 0.35
            let bh = lerp(5.0, 26.0, p3);
            let br = (r_hole + lerp(3.0, 8.0, p1)).min(0.42 * d);
            let mut boss = if bridge.collar() && p2 > 0.35 {
                let lip = (br + lerp(2.0, 14.0, (p2 - 0.35) / 0.65)).min(0.48*w);
                bridge_repair::crowned_boss(br,bh,lip,d,local)
            } else { make_cylinder(br,bh,18,4) };
            boss.translate(Vec3::new(0.0, 0.0, 0.5 * (h_plate + bh) - 0.15));
            if bridge.bore() {
                let offset = if vbit1 == 1 { 0.18*w } else { 0. };
                bridge_repair::vault_bore(&mut boss,r_hole,offset,br,bh,h_plate,local);
            }
            // A tapered recess starts inside the existing blind bore and ends below the
            // boss gauge land. Its footprint stays inside both the bore and the boss.
            if u > 0.0 {
                let offset = if vbit1 == 1 { 0.18 * w } else { 0.0 };
                let center = (0.5 * (offset + br - r_hole)).clamp(0.0, offset);
                let radius = 0.97 * u * (r_hole - (offset - center)).min(br - center - 0.3);
                let depth = (bh * 0.34).min(radius * (0.8 + 0.6 * v));
                if radius > 0.05 && depth > 0.03 {
                    let bottom = 0.5 * h_plate - 0.18;
                    let mut recess = make_cone(radius, 0.0, depth, 18, 40);
                    recess.translate(Vec3::new(center, 0.0, bottom + 0.5 * depth));
                    if let Ok(cut) = boolean_op(&boss, &recess, BoolOp::Difference, Some("bore_roof"), 41) {
                        boss = cut;
                    }
                }
            }
            if let Ok(u) = boolean_op(&m, &boss, BoolOp::Union, Some("boss"), 5) {
                m = u;
            }
            if p2 > 0.35 && !bridge.collar() {
                let lip_r = (br + lerp(2.0, 14.0, (p2 - 0.35) / 0.65)).min(0.48 * w);
                let lip_h = lerp(2.0, 5.0, p1).min(0.45 * bh);
                let radius = lip_r - q * (lip_r - br).max(0.0);
                let mut lip = if t > 0.0 && radius > br {
                    make_cone(radius - t * (radius - br), radius, lip_h, 18, 6)
                } else {
                    make_cylinder(radius, lip_h, 18, 6)
                };
                lip.translate(Vec3::new(0.0, 0.0, 0.5 * h_plate + bh - 0.5 * lip_h - 0.15));
                if let Ok(u) = boolean_op(&m, &lip, BoolOp::Union, Some("lip"), 7) {
                    m = u;
                }
            }
            m
        }
        1 => {
            // Family 1: L-Bracket / C-Bracket with Continuous Cantilever Overhang Arm
            let w = lerp(24.0, 56.0, p0);
            let d = lerp(20.0, 50.0, if vbit0 == 0 { p0 } else { 0.85 * p0 + 0.15 });
            let h = lerp(18.0, 56.0, p3);
            let t = wall_t.clamp(0.45, 8.5).min(0.35 * w);

            let mut base = make_box(w, d, t, 1);
            base.translate(Vec3::new(0.0, 0.0, 0.5 * t));
            let mut wall = make_box(t, d, h, 2);
            wall.translate(Vec3::new(-0.5 * w + 0.5 * t, 0.0, 0.5 * h));
            let mut m = boolean_op(&base, &wall, BoolOp::Union, Some("wall"), 3).unwrap_or_else(|_| {
                base.append_mesh(&wall);
                base
            });

            // Upper cantilever arm (horizontal bridge OR angled 50-68 deg overhang fin!) smoothly driven by p2!
            if p2 > 0.12 {
                let arm_len = lerp(t + 1.5, (w * 0.82).max(t + 4.0), (p2 - 0.12) / 0.88);
                let arm_t = wall_t.clamp(1.2, 6.5).min(0.35 * h);
                let mut arm = make_box(arm_len, d * 0.88, arm_t, 4);
                if vbit0 == 1 && p2 > 0.35 {
                    // Sloped overhang wing (52..68 deg from vertical) -> triggers real angled overhangs!
                    let tilt_deg = lerp(50.0, 68.0, (p2 - 0.35) / 0.65);
                    arm.rotate_deg(0.0, -tilt_deg, 0.0);
                    arm.translate(Vec3::new(-0.5 * w + 0.42 * arm_len, 0.0, h * 0.68));
                } else {
                    arm.translate(Vec3::new(-0.5 * w + 0.5 * arm_len, 0.0, h - 0.5 * arm_t));
                }
                if let Ok(u) = boolean_op(&m, &arm, BoolOp::Union, Some("arm"), 5) {
                    m = u;
                }
            }
            if allow_flip && vbit1 == 1 && vbit2 == 1 {
                m.rotate_deg(0.0, 90.0, 0.0);
            }
            m
        }
        2 => {
            // Family 2: Hollow Enclosure with Wall Thickness (p1) & Bridge Window (p2)
            let w = lerp(26.0, 62.0, p0);
            let d = lerp(22.0, 54.0, 0.85 * p0 + 0.15 * (vbit0 as f64));
            let h = lerp(14.0, 44.0, p3);
            let wt = wall_t.clamp(0.45, 5.5).min(0.24 * w.min(d));
            let outer = make_box(w, d, h, 1);
            let iw = (w - 2.0 * wt).max(4.0);
            let id = (d - 2.0 * wt).max(4.0);
            let mut inner = make_box(iw, id, h + 2.0, 2);
            inner.translate(Vec3::new(0.0, 0.0, wt + 1.0));
            let mut m = boolean_op(&outer, &inner, BoolOp::Difference, Some("cavity"), 3).unwrap_or(outer);

            // Side bridge window port smoothly grows with p2
            if p2 > 0.15 {
                let pw = lerp(4.0, (iw * 0.82).max(5.0), (p2 - 0.15) / 0.85);
                let ph = (h * lerp(0.28, 0.52, p3)).max(4.0).min(h - 2.2 * wt).max(2.5);
                let mut port = make_box(pw, d + 6.0, ph, 4);
                port.translate(Vec3::new(0.0, 0.0, -0.08 * h));
                if let Ok(c) = boolean_op(&m, &port, BoolOp::Difference, Some("port"), 5) {
                    m = c;
                }
            }
            // Recess behind the rectangular port's exterior gauge land. The
            // original clear rectangle and exterior lintel height are retained.
            if u > 0.02 && p2 > 0.15 {
                let pw = lerp(4.0, (iw * 0.82).max(5.0), (p2 - 0.15) / 0.85);
                let ph = (h * lerp(0.28, 0.52, p3))
                    .max(4.0)
                    .min(h - 2.2 * wt)
                    .max(2.5);
                let crown = -0.08 * h + 0.5 * ph;
                let half = pw * (0.18 + 0.29 * v);
                let rise = (0.5 * h - crown - 0.25).min(0.8 * half) * u;
                if rise > 0.02 {
                    let profile = [
                        (-half, crown - 0.05),
                        (half, crown - 0.05),
                        (0.0, crown + rise),
                    ];
                    let reach = 0.5 * d - (0.20 + 0.20 * t) * wt;
                    if let Ok(mut cutter) = make_extrude_2d(&profile, -reach, reach, 42) {
                        cutter.rotate_deg(90.0, 0.0, 0.0);
                        if let Ok(cut) =
                            boolean_op(&m, &cutter, BoolOp::Difference, Some("lintel_recess"), 43)
                        {
                            m = cut;
                        }
                    }
                }
            }
            // Small diagonal breaks on the exterior vertical corners. Even the
            // deepest cut is outside the original rectangular payload cavity.
            if q > 0.02 {
                let corner = 0.85 * wt * q;
                for (sx, sy) in [(-1., -1.), (-1., 1.), (1., -1.), (1., 1.)] {
                    let x = 0.5 * w;
                    let y = 0.5 * d;
                    let xy = [
                        (sx * (x + 0.15), sy * (y + 0.15)),
                        (sx * (x - corner - 0.15), sy * (y + 0.15)),
                        (sx * (x + 0.15), sy * (y - corner - 0.15)),
                    ];
                    if let Ok(cutter) = make_extrude_2d(&xy, 0.32 * h, 0.5 * h + 0.1, 44) {
                        if let Ok(cut) = boolean_op(&m, &cutter, BoolOp::Difference, Some("rim_break"), 45)
                        {
                            m = cut;
                        }
                    }
                }
            }
            // Inverted enclosure exposes underside cavity ceiling!
            if allow_flip && vbit1 == 1 {
                m.rotate_deg(180.0, 0.0, 0.0);
            }
            m
        }
        3 => {
            // Family 3: Gantry Bridge Arch (vbit0==0) or Hollow Pipe Sleeve (vbit0==1)
            if vbit0 == 0 {
                let span = lerp(6.0, 44.0, p2);
                let leg_w = lerp(4.5, 11.5, p0);
                let d = lerp(14.0, 34.0, p0);
                let h = lerp(16.0, 48.0, p3);
                let top_t = wall_t.clamp(0.50, 8.5).min(0.4 * h);

                let mut leg_l = make_box(leg_w, d, h, 1);
                leg_l.translate(Vec3::new(-0.5 * (span + leg_w), 0.0, 0.5 * h));
                let mut leg_r = make_box(leg_w, d, h, 2);
                leg_r.translate(Vec3::new(0.5 * (span + leg_w), 0.0, 0.5 * h));
                let mut top = make_box(span + 2.0 * leg_w, d, top_t, 3);
                top.translate(Vec3::new(0.0, 0.0, h - 0.5 * top_t));

                let mut m = boolean_op(&top, &leg_l, BoolOp::Union, Some("leg_l"), 4).unwrap_or_else(|_| {
                    top.append_mesh(&leg_l);
                    top
                });
                m = boolean_op(&m, &leg_r, BoolOp::Union, Some("leg_r"), 5).unwrap_or_else(|_| {
                    m.append_mesh(&leg_r);
                    m
                });
                // Faceted soffit relief is recessed into the crossbar. Uncut
                // front/back lands retain the original underpass height.
                if u > 0.02 {
                    let ceiling = h - top_t;
                    let half = span * (0.18 + 0.30 * v);
                    let reach = d * (0.20 + 0.27 * t);
                    let off = (q - 0.5) * (span - 2.0 * half) * 0.8;
                    let profile = [
                        (off - half, ceiling - 0.04),
                        (off + half, ceiling - 0.04),
                        (off, ceiling + top_t * 0.55 * u),
                    ];
                    if let Ok(mut cutter) = make_extrude_2d(&profile, -reach, reach, 46) {
                        cutter.rotate_deg(90., 0., 0.);
                        if let Ok(cut) = boolean_op(&m, &cutter, BoolOp::Difference, Some("soffit_relief"), 47)
                        {
                            m = cut;
                        }
                    }
                }
                m
            } else {
                let r_out = lerp(11.0, 29.0, p0);
                let wt = wall_t.clamp(0.45, 6.5).min(r_out - 3.0);
                let r_in = (r_out - wt).max(2.5);
                let h = lerp(16.0, 56.0, p3);
                let mut m = make_pipe(r_out, r_in, h, 22, 1).unwrap_or_else(|_| make_cylinder(r_out, h, 22, 1));
                if u > 0.02 || q > 0.02 {
                    let z = h * 0.5;
                    let outer_break = 0.42 * wt * u;
                    let inner_break = 0.40 * wt * q;
                    let run = (wt * (0.5 + v)).min(h * 0.09);
                    let run2 = (wt * (0.5 + t)).min(h * 0.09);
                    let profile = [
                        (r_out - outer_break, -z),
                        (r_out, -z + run),
                        (r_out, z - run),
                        (r_out - outer_break, z),
                        (r_in + inner_break, z),
                        (r_in, z - run2),
                        (r_in, -z + run2),
                        (r_in + inner_break, -z),
                        (r_out - outer_break, -z),
                    ];
                    if let Ok(sleeve) = make_revolve(&profile, 22, 48) {
                        m = sleeve;
                    }
                }
                if p2 > 0.52 || (allow_flip && vbit1 == 1) {
                    m.rotate_deg(90.0, 0.0, 0.0);
                }
                m
            }
        }
        4 => {
            // Family 4: Spur Gear with Hub Boss
            let teeth = 10 + ((variant as usize * 3) % 12);
            let module = lerp(1.5, 3.0, p0);
            let h = wall_t.clamp(0.50, 12.0);
            let pitch_r = 0.5 * (teeth as f64) * module;
            let bore = lerp(2.2, (pitch_r * 0.44).max(3.0), p2);
            let mut m = make_gear(teeth, module, h, 20.0, bore, 1).unwrap_or_else(|_| make_cylinder(pitch_r, h, 24, 1));
            let hub_h = lerp(4.0, 22.0, p3);
            let hub_r = (bore + lerp(2.5, 9.0, p1)).min(pitch_r * 0.78);
            if hub_r > bore + 0.6 {
                // Taper the hub foot and give the bore an underside lead-in.
                // The working tooth profile and upper shaft/hub lands stay fixed.
                let hub = if u > 0.02 || q > 0.02 {
                    let z = 0.5 * hub_h;
                    let stock = hub_r - bore;
                    let foot = hub_r - 0.55 * stock * u;
                    let mouth = bore + 0.32 * stock * q;
                    let rise = (0.05 + 0.40 * v) * hub_h;
                    let lead = (0.05 + 0.38 * t) * hub_h;
                    make_revolve(
                        &[
                            (foot, -z),
                            (hub_r, -z + rise),
                            (hub_r, z),
                            (bore, z),
                            (bore, -z + lead),
                            (mouth, -z),
                            (foot, -z),
                        ],
                        20,
                        2,
                    )
                } else {
                    make_pipe(hub_r, bore, hub_h, 20, 2)
                };
                if let Ok(mut hub) = hub {
                    hub.translate(Vec3::new(0.0, 0.0, 0.5 * (h + hub_h) - 0.25));
                    if let Ok(u) = boolean_op(&m, &hub, BoolOp::Union, Some("hub"), 3) {
                        m = u;
                    }
                }
            }
            if allow_flip && vbit1 == 1 && vbit2 == 1 {
                m.rotate_deg(90.0, 0.0, 0.0);
            }
            m
        }
        5 => {
            // Family 5: Revolved Vessel / Mushroom Flare Tower (p2 controls overhang flare!)
            let r_scale = lerp(0.55, 1.18, p0);
            // When p2=0: wide stable cone; when p2>0.4: steep >45 deg overhang bowl/mushroom flare!
            let r_base = lerp(22.0, 4.2, p2) * r_scale;
            let r_mid = lerp(14.0, 26.0, 0.5 * p1 + 0.5 * p2) * r_scale;
            let r_top = lerp(7.0, 34.0, p2) * r_scale;
            let h_tot = lerp(14.0, 48.0, p3);
            let h1 = h_tot * lerp(0.28, 0.58, p1);
            let profile = vec![
                (0.0, 0.0),
                (r_base, 0.0),
                (r_mid, h1),
                (r_top, h_tot),
                (0.0, h_tot),
            ];
            make_revolve(&profile, 22, 1).unwrap_or_else(|_| make_cylinder(r_base, h_tot, 22, 1))
        }
        _ => {
            // Family 6: Multi-Part Base + Secondary Tower / Continuous Floating Island Gap (p2)
            let w = lerp(24.0, 56.0, p0);
            let d = lerp(22.0, 48.0, p0);
            let h_base = wall_t.clamp(0.65, 16.0);
            let mut m = make_box(w, d, h_base, 1);
            m.translate(Vec3::new(0.0, 0.0, 0.5 * h_base));

            let ox = if vbit0 == 0 { 0.16 * w } else { -0.16 * w };
            let oy = if vbit1 == 0 { 0.12 * d } else { -0.12 * d };
            let br = lerp(4.5, 12.0, p1);
            let bh = lerp(8.0, 28.0, p3);
            let mut piece = make_cylinder(br, bh, 18, 2);

            if p2 > 0.42 {
                // Continuous floating gap from 1.2 mm up to 14 mm!
                let gap = lerp(1.2, 14.0, (p2 - 0.42) / 0.58);
                piece.translate(Vec3::new(ox, oy, h_base + gap + 0.5 * bh));
                m.append_mesh(&piece);
            } else {
                piece.translate(Vec3::new(ox, oy, h_base + 0.5 * bh - 0.4));
                m = boolean_op(&m, &piece, BoolOp::Union, Some("tower"), 3).unwrap_or_else(|_| {
                    m.append_mesh(&piece);
                    m
                });
            }
            m
        }
    };

    if matches!(bridge, BridgeEdit::ShortCrown | BridgeEdit::EdgeArch | BridgeEdit::SteepArch | BridgeEdit::StockCrossbar | BridgeEdit::RaisedCrossbar) {
        short_span::edit(&mut part, fam, variant, p_raw, local, bridge);
    }
    if matches!((fam,bridge), (2,BridgeEdit::PortLintels) | (3,BridgeEdit::Crossbar)) {
        bridge_repair::relieved_header(&mut part,bridge,p_raw,variant,local);
    }
    if targeted && local != [0.0;4] {
        targeted_repair::edit(&mut part, fam, variant, p_raw, local);
    }
    seat_on_bed_centered(&mut part);
    part.assign_material(mat_rgb("part", col[0], col[1], col[2]), None);
    part
}

// ---------------------------------------------------------------------------
// Subcommand 3: generate-multifam-v2 (Model A Orbit vs Model B Morph + NDT Quartet Eval)
// ---------------------------------------------------------------------------

#[derive(Serialize)]
struct MultiFamV2Meta {
    env: String,
    mode: String,
    slice_mode: String,
    eval_quartet: bool,
    skip_audit: bool,
    families: Vec<&'static str>,
    episodes: usize,
    steps: usize,
    total_frames: usize,
    size: usize,
    action_dim: usize,
    metric_dim: usize,
    metric_names: Vec<&'static str>,
    seed: u64,
    threads: usize,
    elapsed_sec: f64,
    fps: f64,
    mm_per_px_median: f64,
    printable_rate: Option<f64>,
    defect_rates: Option<serde_json::Value>,
}

pub fn generate_multifam_v2(
    mode: &str,
    episodes: usize,
    steps: usize,
    size: usize,
    seed: u64,
    out_dir: PathBuf,
    skip_audit: bool,
    eval_quartet: bool,
    slice_mode: SliceMode,
) -> Result<(), String> {
    if !eval_quartet && !matches!(mode, "orbit" | "morph") {
        return Err(format!("unknown mode '{mode}' (expected 'orbit' or 'morph')"));
    }
    fs::create_dir_all(&out_dir).map_err(|e| e.to_string())?;
    let eff_steps = if eval_quartet { 4 } else { steps };
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(episodes.max(1));

    let frame_bytes = size * size * 3;
    let t0 = Instant::now();
    let mode_owned = mode.to_string();

    type ChunkOut = (usize, Vec<u8>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, [usize; 6]);
    let mut chunks: Vec<ChunkOut> = Vec::with_capacity(threads);

    std::thread::scope(|s| {
        let mut handles = Vec::new();
        for tid in 0..threads {
            let ep_start = tid * episodes / threads;
            let ep_end = (tid + 1) * episodes / threads;
            let mode_s = mode_owned.clone();
            handles.push(s.spawn(move || -> Result<ChunkOut, String> {
                let n_ep = ep_end - ep_start;
                let mut pixels = Vec::with_capacity(n_ep * eff_steps * frame_bytes);
                let mut actions = Vec::with_capacity(if eval_quartet { 0 } else { n_ep * eff_steps * 6 });
                let mut states = Vec::with_capacity(if skip_audit { 0 } else { n_ep * 18 });
                let mut params = Vec::with_capacity(n_ep * 4);
                let mut mm_per_px_vec = Vec::with_capacity(n_ep);
                let mut counts = [0usize; 6];

                let plates = CheckerPlateCache::new();
                let mut tomo_scratch = TomoScratch::new(size);
                let (printer, material, opts) = default_fdm_profile();

                for ep in ep_start..ep_end {
                    let mut rng = Rng::new(seed.wrapping_mul(1_000_039).wrapping_add(ep as u64 * 137 + 31));
                    let fam = rng.usize(7);
                    let variant = (rng.next_u64() & 0xFFFF) as u32;
                    let col = PALETTE[rng.usize(PALETTE.len())];
                    let mut p = [
                        rng.uniform(0.0, 1.0),
                        rng.uniform(0.0, 1.0),
                        rng.uniform(0.0, 1.0),
                        rng.uniform(0.0, 1.0),
                    ];
                    params.extend_from_slice(&[p[0] as f32, p[1] as f32, p[2] as f32, p[3] as f32]);

                    if eval_quartet {
                        let part = build_parametric_part(fam, variant, p, col, true);
                        let (views, mm_px) = render_ndt_quartet(&plates, &part, size, slice_mode, &mut tomo_scratch)?;
                        for v in &views {
                            pixels.extend_from_slice(v);
                        }
                        mm_per_px_vec.push(mm_px as f32);

                        if !skip_audit {
                            let report = audit_mesh(&part, printer, material, &opts);
                            if report.printable { counts[0] += 1; }
                            if status_flagged(&report, "overhangs") > 0.5 { counts[1] += 1; }
                            if status_flagged(&report, "bridges") > 0.5 { counts[2] += 1; }
                            if status_flagged(&report, "wall_thickness") > 0.5 { counts[3] += 1; }
                            if status_flagged(&report, "bed_adhesion") > 0.5 { counts[4] += 1; }
                            if status_flagged(&report, "floating_islands") > 0.5 { counts[5] += 1; }
                            let met = pack_dfm_metrics(fam, &report, 35.0f64.to_radians(), 30.0f64.to_radians());
                            states.extend_from_slice(&met);
                        }
                        continue;
                    }

                    // Training clip mode: "orbit" (Model A control) vs "morph" (Model B treatment)
                    let is_morph = mode_s == "morph";
                    let mut az = rng.uniform(-PI, PI);
                    // Sample elevations covering iso, low-angle, AND ~22% underside inspection views!
                    let mut el = if rng.bool_p(0.22) {
                        rng.uniform(V2_EL_MIN, -0.15)
                    } else {
                        rng.uniform(0.14, V2_EL_MAX)
                    };
                    let mut drift_p = [
                        rng.uniform(-1.0, 1.0),
                        rng.uniform(-1.0, 1.0),
                        rng.uniform(-1.0, 1.0),
                        rng.uniform(-1.0, 1.0),
                    ];
                    let mut drift_az = rng.uniform(-1.0, 1.0);
                    let mut drift_el = rng.uniform(-1.0, 1.0);

                    let base_part = build_parametric_part(fam, variant, p, col, true);
                    // Lock clip tight-bounds around t=0 part (+22% pad) so geometry morphing visibly changes size & grid alignment!
                    let (clip_bounds, mm_px) = tight_bounds_for_part(&base_part, 0.22, size);
                    mm_per_px_vec.push(mm_px as f32);

                    if !skip_audit {
                        let report = audit_mesh(&base_part, printer, material, &opts);
                        if report.printable { counts[0] += 1; }
                        if status_flagged(&report, "overhangs") > 0.5 { counts[1] += 1; }
                        if status_flagged(&report, "bridges") > 0.5 { counts[2] += 1; }
                        if status_flagged(&report, "wall_thickness") > 0.5 { counts[3] += 1; }
                        if status_flagged(&report, "bed_adhesion") > 0.5 { counts[4] += 1; }
                        if status_flagged(&report, "floating_islands") > 0.5 { counts[5] += 1; }
                        let met = pack_dfm_metrics(fam, &report, az, el);
                        states.extend_from_slice(&met);
                    }

                    let mut cur_part = base_part;
                    for step_idx in 0..eff_steps {
                        let hide_plate = el < -0.04;
                        let rgb = render_part_v2_view(&plates, &cur_part, az, el, clip_bounds, size, hide_plate)?;
                        pixels.extend_from_slice(&rgb);

                        let mut act = [0.0f32; 6];
                        if step_idx + 1 < eff_steps {
                            if rng.bool_p(0.25) {
                                for d in &mut drift_p { *d = rng.uniform(-1.0, 1.0); }
                                drift_az = rng.uniform(-1.0, 1.0);
                                drift_el = rng.uniform(-1.0, 1.0);
                            }
                            let a_az = (0.6 * drift_az + 0.4 * rng.uniform(-1.0, 1.0)).clamp(-1.0, 1.0);
                            let a_el = (0.6 * drift_el + 0.4 * rng.uniform(-1.0, 1.0)).clamp(-1.0, 1.0);

                            if is_morph {
                                for k in 0..4 {
                                    let ap = (0.65 * drift_p[k] + 0.35 * rng.uniform(-1.0, 1.0)).clamp(-1.0, 1.0);
                                    let p_next = (p[k] + ap * V2_DP_STEP).clamp(0.0, 1.0);
                                    // Record actual achieved normalized delta so action-equivariance is exact at boundaries!
                                    act[k] = ((p_next - p[k]) / V2_DP_STEP) as f32;
                                    p[k] = p_next;
                                }
                                az = wrap_angle(az + a_az * V2_MORPH_AZ_STEP);
                                let el_next = (el + a_el * V2_MORPH_EL_STEP).clamp(V2_EL_MIN, V2_EL_MAX);
                                act[4] = a_az as f32;
                                act[5] = ((el_next - el) / V2_MORPH_EL_STEP) as f32;
                                el = el_next;
                                cur_part = build_parametric_part(fam, variant, p, col, true);
                            } else {
                                // Model A Control: rigid geometry (dp0..dp3 = 0), camera orbits!
                                az = wrap_angle(az + a_az * V2_ORBIT_AZ_STEP);
                                let el_next = (el + a_el * V2_ORBIT_EL_STEP).clamp(V2_EL_MIN, V2_EL_MAX);
                                act[4] = a_az as f32;
                                act[5] = ((el_next - el) / V2_ORBIT_EL_STEP) as f32;
                                el = el_next;
                            }
                        }
                        actions.extend_from_slice(&act);
                    }
                }
                Ok((tid, pixels, actions, states, params, mm_per_px_vec, counts))
            }));
        }
        for h in handles {
            chunks.push(h.join().unwrap().unwrap());
        }
    });
    chunks.sort_by_key(|c| c.0);

    let mut px_f = BufWriter::new(File::create(out_dir.join("pixels.bin")).map_err(|e| e.to_string())?);
    let mut ac_f = if !eval_quartet {
        Some(BufWriter::new(File::create(out_dir.join("actions.bin")).map_err(|e| e.to_string())?))
    } else {
        None
    };
    let mut st_f = if !skip_audit {
        Some(BufWriter::new(File::create(out_dir.join("states.bin")).map_err(|e| e.to_string())?))
    } else {
        None
    };
    let mut pr_f = BufWriter::new(File::create(out_dir.join("params.bin")).map_err(|e| e.to_string())?);
    let mut mm_f = BufWriter::new(File::create(out_dir.join("mm_per_px.bin")).map_err(|e| e.to_string())?);

    let mut tot_counts = [0usize; 6];
    let mut all_mm_px: Vec<f32> = Vec::with_capacity(episodes);
    for (_, px, ac, st, pr, mm, c) in chunks {
        px_f.write_all(&px).map_err(|e| e.to_string())?;
        if let Some(ref mut f) = ac_f {
            let b: &[u8] = unsafe { std::slice::from_raw_parts(ac.as_ptr() as *const u8, ac.len() * 4) };
            f.write_all(b).map_err(|e| e.to_string())?;
        }
        if let Some(ref mut f) = st_f {
            let b: &[u8] = unsafe { std::slice::from_raw_parts(st.as_ptr() as *const u8, st.len() * 4) };
            f.write_all(b).map_err(|e| e.to_string())?;
        }
        let pb: &[u8] = unsafe { std::slice::from_raw_parts(pr.as_ptr() as *const u8, pr.len() * 4) };
        pr_f.write_all(pb).map_err(|e| e.to_string())?;
        let mb: &[u8] = unsafe { std::slice::from_raw_parts(mm.as_ptr() as *const u8, mm.len() * 4) };
        mm_f.write_all(mb).map_err(|e| e.to_string())?;
        all_mm_px.extend_from_slice(&mm);
        for i in 0..6 {
            tot_counts[i] += c[i];
        }
    }
    px_f.flush().map_err(|e| e.to_string())?;
    if let Some(ref mut f) = ac_f { f.flush().map_err(|e| e.to_string())?; }
    if let Some(ref mut f) = st_f { f.flush().map_err(|e| e.to_string())?; }
    pr_f.flush().map_err(|e| e.to_string())?;
    mm_f.flush().map_err(|e| e.to_string())?;

    all_mm_px.sort_by(|a, b| a.total_cmp(b));
    let med_mm_px = if all_mm_px.is_empty() { 0.0 } else { all_mm_px[all_mm_px.len() / 2] as f64 };

    let elapsed = t0.elapsed().as_secs_f64();
    let total_frames = episodes * eff_steps;
    let denom = episodes.max(1) as f64;
    let audited = !skip_audit;
    let meta = MultiFamV2Meta {
        env: "multifam_dfm_v2".into(),
        mode: if eval_quartet { "eval_quartet".into() } else { mode.to_string() },
        slice_mode: slice_mode.as_str().into(),
        eval_quartet,
        skip_audit,
        families: vec![
            "flange",
            "l_bracket",
            "enclosure",
            "arch_pipe",
            "spur_gear",
            "revolve_tower",
            "multi_part_defect",
        ],
        episodes,
        steps: eff_steps,
        total_frames,
        size,
        action_dim: 6,
        metric_dim: 18,
        metric_names: MULTIFAM_METRIC_NAMES.to_vec(),
        seed,
        threads,
        elapsed_sec: (elapsed * 1000.0).round() / 1000.0,
        fps: (total_frames as f64 / elapsed.max(1e-9)).round(),
        mm_per_px_median: (med_mm_px * 1000.0).round() / 1000.0,
        printable_rate: if audited { Some(((tot_counts[0] as f64 / denom) * 1000.0).round() / 1000.0) } else { None },
        defect_rates: if audited {
            Some(serde_json::json!({
                "overhangs": ((tot_counts[1] as f64 / denom) * 1000.0).round() / 1000.0,
                "bridges": ((tot_counts[2] as f64 / denom) * 1000.0).round() / 1000.0,
                "wall_thickness": ((tot_counts[3] as f64 / denom) * 1000.0).round() / 1000.0,
                "bed_adhesion": ((tot_counts[4] as f64 / denom) * 1000.0).round() / 1000.0,
                "floating_islands": ((tot_counts[5] as f64 / denom) * 1000.0).round() / 1000.0,
            }))
        } else {
            None
        },
    };
    let s_json = serde_json::to_string_pretty(&meta).map_err(|e| e.to_string())?;
    fs::write(out_dir.join("meta.json"), &s_json).map_err(|e| e.to_string())?;
    println!("{s_json}");
    Ok(())
}

// ---------------------------------------------------------------------------
// Subcommand 4: audit-meshes-v2 (Parallel Real-STL Audit + Exact 4-View NDT Quartet)
// ---------------------------------------------------------------------------

#[derive(Serialize)]
struct AuditedMeshV2Entry {
    index: usize,
    filename: String,
    orientation: String,
    scale_mm: f64,
    mm_per_px: f64,
    printable: bool,
    overhang_flag: bool,
    bridge_flag: bool,
    thin_wall_flag: bool,
    bed_adhesion_flag: bool,
    floating_flag: bool,
    min_wall_mm: f64,
    overhang_area_mm2: f64,
    bed_contact_mm2: f64,
    volume_cm3: f64,
    audit_ms: f64,
    heatmap_png: Option<String>,
}

pub fn audit_real_meshes_v2(
    mesh_dir: PathBuf,
    size: usize,
    out_dir: PathBuf,
    save_heatmaps: bool,
    orient_set: usize,
    scales_override: Option<Vec<f64>>,
    slice_mode: SliceMode,
) -> Result<(), String> {
    if !matches!(orient_set, 4 | 12 | 24) {
        return Err(format!("unsupported --orient-set {orient_set} (expected 4, 12, or 24)"));
    }
    fs::create_dir_all(&out_dir).map_err(|e| e.to_string())?;
    let hm_dir = out_dir.join("heatmaps");
    if save_heatmaps {
        fs::create_dir_all(&hm_dir).map_err(|e| e.to_string())?;
    }

    let mut files: Vec<PathBuf> = Vec::new();
    for entry in fs::read_dir(&mesh_dir).map_err(|e| e.to_string())? {
        let p = entry.map_err(|e| e.to_string())?.path();
        if !p.is_file() {
            continue;
        }
        let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
        if matches!(ext.as_str(), "stl" | "glb" | "obj") {
            files.push(p);
        }
    }
    files.sort();

    let orientations_4: &[(&str, f64, f64, f64)] = &[
        ("upright_0", 0.0, 0.0, 0.0),
        ("side_x90", 90.0, 0.0, 0.0),
        ("side_y90", 0.0, 90.0, 0.0),
        ("inverted_180", 180.0, 0.0, 0.0),
    ];
    let orientations_12: &[(&str, f64, f64, f64)] = &[
        ("upright_0", 0.0, 0.0, 0.0),
        ("side_x90", 90.0, 0.0, 0.0),
        ("side_y90", 0.0, 90.0, 0.0),
        ("inverted_180", 180.0, 0.0, 0.0),
        ("side_xm90", -90.0, 0.0, 0.0),
        ("side_ym90", 0.0, -90.0, 0.0),
        ("tilt_x45", 45.0, 0.0, 0.0),
        ("tilt_y45", 0.0, 45.0, 0.0),
        ("tilt_xm45", -45.0, 0.0, 0.0),
        ("tilt_ym45", 0.0, -45.0, 0.0),
        ("tilt_xy45", 45.0, 45.0, 0.0),
        ("tilt_x135", 135.0, 0.0, 0.0),
    ];
    let orientations_24: &[(&str, f64, f64, f64)] = &[
        ("upright_0", 0.0, 0.0, 0.0),
        ("side_x90", 90.0, 0.0, 0.0),
        ("side_y90", 0.0, 90.0, 0.0),
        ("inverted_180", 180.0, 0.0, 0.0),
        ("side_xm90", -90.0, 0.0, 0.0),
        ("side_ym90", 0.0, -90.0, 0.0),
        ("tilt_x45", 45.0, 0.0, 0.0),
        ("tilt_y45", 0.0, 45.0, 0.0),
        ("tilt_xm45", -45.0, 0.0, 0.0),
        ("tilt_ym45", 0.0, -45.0, 0.0),
        ("tilt_xy45", 45.0, 45.0, 0.0),
        ("tilt_x135", 135.0, 0.0, 0.0),
        ("tilt_y135", 0.0, 135.0, 0.0),
        ("tilt_xm135", -135.0, 0.0, 0.0),
        ("tilt_ym135", 0.0, -135.0, 0.0),
        ("tilt_x45_ym45", 45.0, -45.0, 0.0),
        ("tilt_xm45_y45", -45.0, 45.0, 0.0),
        ("tilt_xm45_ym45", -45.0, -45.0, 0.0),
        ("tilt_x30", 30.0, 0.0, 0.0),
        ("tilt_xm30", -30.0, 0.0, 0.0),
        ("tilt_y30", 0.0, 30.0, 0.0),
        ("tilt_ym30", 0.0, -30.0, 0.0),
        ("tilt_x60", 60.0, 0.0, 0.0),
        ("tilt_y60", 0.0, 60.0, 0.0),
    ];
    let orientations: &[(&str, f64, f64, f64)] = match orient_set {
        24 => orientations_24,
        12 => orientations_12,
        _ => orientations_4,
    };
    let scales_vec: Vec<f64> = scales_override.unwrap_or_else(|| vec![32.0, 62.0]);
    let scales_mm: &[f64] = &scales_vec;

    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(files.len().max(1));

    struct FileResult {
        fi: usize,
        pixels: Vec<u8>,
        states: Vec<f32>,
        mm_per_px: Vec<f32>,
        entries: Vec<(AuditedMeshV2Entry, Option<(String, Vec<u8>)>)>,
    }

    let mut all_file_results: Vec<FileResult> = Vec::with_capacity(files.len());
    let files_ref = &files;

    std::thread::scope(|s| {
        let mut handles = Vec::new();
        for tid in 0..threads {
            let f_start = tid * files_ref.len() / threads;
            let f_end = (tid + 1) * files_ref.len() / threads;
            handles.push(s.spawn(move || -> Vec<FileResult> {
                let plates = CheckerPlateCache::new();
                let mut tomo_scratch = TomoScratch::new(size);
                let (printer, material, opts) = default_fdm_profile();
                let mut local_out = Vec::new();

                for fi in f_start..f_end {
                    let path = &files_ref[fi];
                    let fname = path.file_name().and_then(|n| n.to_str()).unwrap_or("mesh").to_string();
                    let base_mesh = match import_mesh(path) {
                        Ok(m) if !m.faces.is_empty() && !m.verts.is_empty() && m.faces.len() <= 200_000 => m,
                        _ => continue,
                    };
                    // Reject degenerate zero-extent or non-finite meshes
                    let bb0 = base_mesh.aabb();
                    let span0 = (bb0.max.x - bb0.min.x).max(bb0.max.y - bb0.min.y).max(bb0.max.z - bb0.min.z);
                    if !span0.is_finite() || span0 <= 1e-7 {
                        continue;
                    }
                    let col = PALETTE[fi % PALETTE.len()];

                    let mut fr = FileResult {
                        fi,
                        pixels: Vec::new(),
                        states: Vec::new(),
                        mm_per_px: Vec::new(),
                        entries: Vec::new(),
                    };

                    for &target_mm in scales_mm {
                        // Use a single physical part size for every candidate orientation.
                        let mut scaled = base_mesh.clone();
                        let actual_mm = normalize_real_mesh_to_mm(&mut scaled, target_mm);
                        if actual_mm <= 0.0 {
                            continue;
                        }
                        for &(oname, rx, ry, rz) in orientations {
                            let mut m = scaled.clone();
                            m.rotate_deg(rx, ry, rz);
                            seat_on_bed_centered(&mut m);
                            m.assign_material(mat_rgb("real_part", col[0], col[1], col[2]), None);

                            let ta = Instant::now();
                            let report = audit_mesh(&m, printer, material, &opts);
                            let audit_ms = ta.elapsed().as_secs_f64() * 1000.0;

                            let (views, mm_px) = match render_ndt_quartet(&plates, &m, size, slice_mode, &mut tomo_scratch) {
                                Ok(v) => v,
                                Err(_) => continue,
                            };
                            for v in &views {
                                fr.pixels.extend_from_slice(v);
                            }
                            let met = pack_dfm_metrics(99, &report, 35.0f64.to_radians(), 30.0f64.to_radians());
                            fr.states.extend_from_slice(&met);
                            fr.mm_per_px.push(mm_px as f32);

                            let mut hm_payload = None;
                            let mut hm_rel = None;
                            let want_hm = save_heatmaps
                                && target_mm > 50.0
                                && (orient_set >= 12 || oname == "upright_0" || oname == "inverted_180");
                            if want_hm {
                                let hm_mesh = build_heatmap_mesh(&m, &report.face_severities);
                                let (hm_bounds, _) = tight_bounds_for_part(&m, 0.16, 256);
                                let mut hm_scene = plates.for_part(&m).clone();
                                hm_scene.append_mesh(&hm_mesh);
                                if let Ok(png) = render_camera_png_bytes(
                                    &hm_scene,
                                    256,
                                    cam_dir_from_az_el(35.0f64.to_radians(), 30.0f64.to_radians()),
                                    Vec3::Z,
                                    Some(hm_bounds),
                                ) {
                                    let safe_stem = fname.replace('.', "_").replace('/', "_");
                                    let hm_name = format!("{:03}_{}_{}.png", fi, safe_stem, oname);
                                    hm_rel = Some(hm_name.clone());
                                    hm_payload = Some((hm_name, png));
                                }
                            }

                            fr.entries.push((
                                AuditedMeshV2Entry {
                                    index: 0, // filled sequentially after sorting
                                    filename: fname.clone(),
                                    orientation: oname.into(),
                                    scale_mm: actual_mm,
                                    mm_per_px: (mm_px * 1000.0).round() / 1000.0,
                                    printable: report.printable,
                                    overhang_flag: met[2] > 0.5,
                                    bridge_flag: met[3] > 0.5,
                                    thin_wall_flag: met[4] > 0.5,
                                    bed_adhesion_flag: met[5] > 0.5,
                                    floating_flag: met[6] > 0.5,
                                    min_wall_mm: (met[7] as f64 * 100.0).round() / 100.0,
                                    overhang_area_mm2: (met[8] as f64 * 10.0).round() / 10.0,
                                    bed_contact_mm2: (met[10] as f64 * 10.0).round() / 10.0,
                                    volume_cm3: (met[13] as f64 * 100.0).round() / 100.0,
                                    audit_ms: (audit_ms * 100.0).round() / 100.0,
                                    heatmap_png: hm_rel,
                                },
                                hm_payload,
                            ));
                        }
                    }
                    if !fr.entries.is_empty() {
                        local_out.push(fr);
                    }
                }
                local_out
            }));
        }
        for h in handles {
            all_file_results.extend(h.join().unwrap());
        }
    });
    all_file_results.sort_by_key(|r| r.fi);

    let mut pixels: Vec<u8> = Vec::new();
    let mut states: Vec<f32> = Vec::new();
    let mut mm_vec: Vec<f32> = Vec::new();
    let mut entries: Vec<AuditedMeshV2Entry> = Vec::new();
    let mut audit_ms_all: Vec<f64> = Vec::new();
    let n_unique_meshes = all_file_results.len();

    for fr in all_file_results {
        pixels.extend_from_slice(&fr.pixels);
        states.extend_from_slice(&fr.states);
        mm_vec.extend_from_slice(&fr.mm_per_px);
        for (mut e, hm_opt) in fr.entries {
            e.index = entries.len();
            audit_ms_all.push(e.audit_ms);
            if let Some((hm_name, png_bytes)) = hm_opt {
                fs::write(hm_dir.join(&hm_name), &png_bytes).map_err(|err| err.to_string())?;
            }
            entries.push(e);
        }
    }

    fs::write(out_dir.join("pixels.bin"), &pixels).map_err(|e| e.to_string())?;
    let st_b: &[u8] = unsafe { std::slice::from_raw_parts(states.as_ptr() as *const u8, states.len() * 4) };
    fs::write(out_dir.join("states.bin"), st_b).map_err(|e| e.to_string())?;
    let mm_b: &[u8] = unsafe { std::slice::from_raw_parts(mm_vec.as_ptr() as *const u8, mm_vec.len() * 4) };
    fs::write(out_dir.join("mm_per_px.bin"), mm_b).map_err(|e| e.to_string())?;

    audit_ms_all.sort_by(|a, b| a.total_cmp(b));
    let audit_ms_med = if audit_ms_all.is_empty() { 0.0 } else { audit_ms_all[audit_ms_all.len() / 2] };
    let audit_ms_mean = if audit_ms_all.is_empty() { 0.0 } else { audit_ms_all.iter().sum::<f64>() / audit_ms_all.len() as f64 };
    let mut mm_sorted = mm_vec.clone();
    mm_sorted.sort_by(|a, b| a.total_cmp(b));
    let med_mm_px = if mm_sorted.is_empty() { 0.0 } else { mm_sorted[mm_sorted.len() / 2] as f64 };

    let view3_name = match slice_mode {
        SliceMode::ThreeHeight => "section_z_slice",
        SliceMode::Tomo12 => "tomo12_z_sweep",
    };
    let manifest = serde_json::json!({
        "mesh_dir": mesh_dir.to_string_lossy(),
        "version": "v2_ndt_quartet",
        "slice_mode": slice_mode.as_str(),
        "orient_set": orient_set,
        "scales_mm": scales_vec,
        "num_unique_meshes": n_unique_meshes,
        "num_configs": entries.len(),
        "views_per_config": 4,
        "view_names": ["iso_front_left", "low_back_right", "underside", view3_name],
        "size": size,
        "metric_dim": 18,
        "metric_names": MULTIFAM_METRIC_NAMES,
        "mm_per_px_median": (med_mm_px * 1000.0).round() / 1000.0,
        "audit_mesh_ms_median": (audit_ms_med * 100.0).round() / 100.0,
        "audit_mesh_ms_mean": (audit_ms_mean * 100.0).round() / 100.0,
        "entries": entries,
    });
    let m_json = serde_json::to_string_pretty(&manifest).map_err(|e| e.to_string())?;
    fs::write(out_dir.join("manifest.json"), &m_json).map_err(|e| e.to_string())?;
    println!(
        "{{\"num_unique_meshes\": {}, \"num_configs\": {}, \"orient_set\": {}, \"views_per_config\": 4, \"size\": {}, \"printable\": {}, \"mm_per_px_median\": {:.3}, \"audit_mesh_ms_median\": {:.2}}}",
        n_unique_meshes,
        entries.len(),
        orient_set,
        size,
        entries.iter().filter(|e| e.printable).count(),
        med_mm_px,
        audit_ms_med,
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// Subcommand 5: eval-morph-batch (Parallel 4D CAD Batch Render + Optional Audit)
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct MorphBatchReq {
    family_id: usize,
    p: [f64; 4],
    #[serde(default)]
    targeted: bool,
    #[serde(default)]
    bridge_edit: BridgeEdit,
    #[serde(default)]
    local_edit: [f64; 4],
    #[serde(default)]
    color_idx: usize,
    #[serde(default)]
    variant: u32,
    #[serde(default)]
    allow_flip: bool,
}

// Sample the rebuilt solid's protected mating lands. Compare all boundary crossings
// on each gauge line, so a missing bore or an intrusion in a cavity fails the check.
type SectionEdge = ((f64, f64), (f64, f64));

fn gauge_crossings(edges: &[SectionEdge], y: f64) -> Vec<f64> {
    let mut xs = Vec::new();
    for &((ax, ay), (bx, by)) in edges {
        if (ay > y) != (by > y) {
            xs.push(ax + (y - ay) / (by - ay) * (bx - ax));
        }
    }
    xs.sort_by(f64::total_cmp);
    xs.dedup_by(|a, b| (*a - *b).abs() < 1e-7);
    xs
}

fn local_gauge_error(mut base: PolyMesh, mut edit: PolyMesh, r: &MorphBatchReq) -> f64 {
    let [_, b, c, d] = r.p;
    let wall = wall_thickness_from_p1(b);
    let bb = base.aabb();
    let h = bb.max.z;
    let mut planes = Vec::new();
    let mut lines = Vec::new();
    match r.family_id {
        0 => {
            let plate = wall.clamp(0.45, 11.);
            planes.extend([0.31 * plate, plate + 0.43 * lerp(5., 26., d) - 0.15]);
        }
        2 => {
            let t = wall.clamp(0.45, 5.5);
            planes.extend([0.41 * t, t + 0.013, 0.42 * h]);
            let ph = (h * lerp(0.28, 0.52, d)).max(4.).min(h - 2.2 * t).max(2.5);
            if c > 0.15 {
                for z in [0.42 * h - 0.5 * ph, 0.42 * h + 0.5 * ph] {
                    for dy in [-0.006, 0.006] {
                        // The edge arch may remove stock above the original roof.
                        // Preserve both floor probes and the opening-side roof probe.
                        if matches!(r.bridge_edit, BridgeEdit::EdgeArch | BridgeEdit::SteepArch) && z > 0.42 * h && dy > 0. {
                            continue;
                        }
                        lines.push((z + dy, bb.max.y - 0.073 * t));
                        lines.push((z + dy, bb.min.y + 0.073 * t));
                    }
                }
            }
        }
        3 if r.variant & 1 == 1 => {
            if c > 0.52 || (r.allow_flip && r.variant & 2 != 0) {
                base.rotate_deg(90., 0., 0.);
                edit.rotate_deg(90., 0., 0.);
            }
            let axis = base.aabb();
            for fraction in [0.27, 0.51, 0.73] {
                planes.push(lerp(axis.min.z, axis.max.z, fraction));
            }
        }
        3 => {
            let ceiling = h - wall.clamp(0.5, 8.5).min(0.4 * h);
            planes.extend([0.033, ceiling - 0.013]);
            for z in [ceiling - 0.006, ceiling + 0.006] {
                if matches!(r.bridge_edit, BridgeEdit::EdgeArch | BridgeEdit::StockCrossbar | BridgeEdit::RaisedCrossbar) && z > ceiling {
                    continue;
                }
                lines.extend([(z, 0.987 * bb.max.y), (z, 0.987 * bb.min.y)]);
            }
        }
        4 => {
            planes.extend([0.27 * wall.clamp(0.5, 12.), h - 0.14 * lerp(4., 22., d)]);
        }
        1 => {
            // Mounting footprint and base surface at its exposed front edge.
            planes.push(0.33 * wall.clamp(0.45,8.5));
            lines.push((h-0.01,bb.max.y*0.97));
        }
        5 => {
            // Check the rim and base face vertices themselves (envelope verifies the height).
            let face_radii = |mesh: &PolyMesh, z: f64| -> Vec<f64> {
                let mut radii: Vec<_> = mesh.verts.iter().filter(|v|(v.z-z).abs()<1e-7)
                    .map(|v|v.x.hypot(v.y)).collect();
                radii.sort_by(f64::total_cmp);
                radii
            };
            let mut error=0.0_f64;
            for z in [0.0,h] {
                let orig=face_radii(&base,z);
                let actual=face_radii(&edit,z);
                if orig.len()!=actual.len() || orig.is_empty() {return 1e6;}
                for (l,r) in orig.iter().zip(actual) {error=error.max((l-r).abs());}
            }
            return error;
        }
        6 => {
            planes.extend([0.31*wall.clamp(0.65,16.), h-0.37, h-0.1*lerp(8.,28.,d)]);
        }
        _ => return 0.0,
    }
    let axis = base.aabb();
    for z in planes {
        for i in 0..29 {
            lines.push((z, lerp(axis.min.y, axis.max.y, (i as f64 + 0.413) / 29.0)));
        }
    }
    let mut error: f64 = 0.;
    lines.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut last_z = None;
    let mut orig_edges = Vec::new();
    let mut edit_edges = Vec::new();
    for (z, y) in lines {
        if last_z != Some(z) {
            orig_edges = slice_segments_z(&base, z);
            edit_edges = slice_segments_z(&edit, z);
            last_z = Some(z);
        }
        let orig = gauge_crossings(&orig_edges, y);
        let actual = gauge_crossings(&edit_edges, y);
        if orig.len() != actual.len() {
            return 1e6;
        }
        for (x, xx) in orig.iter().zip(actual) {
            error = error.max((x - xx).abs());
        }
    }
    error
}

pub fn check_local_fit(path: &std::path::Path) -> Result<(), String> {
    let file = File::open(path).map_err(|e| e.to_string())?;
    let rows: Vec<MorphBatchReq> =
        serde_json::from_reader(std::io::BufReader::new(file)).map_err(|e| e.to_string())?;
    let mut results = Vec::with_capacity(rows.len());
    for r in rows {
        if !(matches!(r.family_id, 0 | 2 | 3 | 4) || (r.targeted && matches!(r.family_id, 1 | 5 | 6))) || r.allow_flip {
            return Err("no fixed-pose fit gauges for the requested family and edit mode".into());
        }
        if !r.p.iter().chain(&r.local_edit).all(|x| (0.0..=1.0).contains(x)) {
            return Err("local fit gauges require normalized parameters in [0, 1]".into());
        }
        let base = build_parametric_part(r.family_id, r.variant, r.p, PALETTE[0], r.allow_flip);
        let part = build_part_with_local_edits(
            r.family_id,
            r.variant,
            r.p,
            PALETTE[0],
            r.allow_flip,
            r.local_edit,
            r.targeted,
            r.bridge_edit,
        );
        let before = MeshInvariants::compute(&base);
        let after = MeshInvariants::compute(&part);
        let bounds_delta = before
            .bbox_min
            .iter()
            .chain(&before.bbox_max)
            .zip(after.bbox_min.iter().chain(&after.bbox_max))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        // Experiment 16's raised-top trial explicitly permits only the designed
        // top elevation. Keep the unadjusted measurement for the audit trail.
        let mut expected_max = before.bbox_max;
        if r.family_id == 3 && r.variant & 1 == 0 && r.bridge_edit == BridgeEdit::RaisedCrossbar {
            expected_max[2] += short_span::crossbar_top_growth(r.p, r.local_edit);
        }
        let fit_bounds_error = before.bbox_min.iter().chain(&expected_max)
            .zip(after.bbox_min.iter().chain(&after.bbox_max))
            .map(|(a,b)| (a-b).abs()).fold(0.0f64, f64::max);
        let intrusion = short_span::intrusion(&part,r.family_id,r.variant,r.p);
        let topology = after.watertight
            && after.consistent_winding
            && after.non_manifold_edges == 0
            && after.non_manifold_verts == 0
            && after.nan_verts == 0
            && (after.components == before.components ||
                (r.targeted && matches!(r.family_id,1 | 6) && after.components == 1));
        results.push(serde_json::json!({"gauge_error_mm":local_gauge_error(base,part,&r),
            "bounds_delta_mm":bounds_delta,"fit_bounds_error_mm":fit_bounds_error,"valid_topology":topology,
            "swept_opening_intrusion":intrusion,"volume_delta_mm3":after.volume-before.volume}));
    }
    println!(
        "{}",
        serde_json::to_string(&results).map_err(|e| e.to_string())?
    );
    Ok(())
}

/// Locate the face clusters reported by the independent bridge judge in bed coordinates.
pub fn locate_bridges(path: &std::path::Path) -> Result<(), String> {
    let rows: Vec<MorphBatchReq> = serde_json::from_slice(&fs::read(path).map_err(|e|e.to_string())?)
        .map_err(|e|e.to_string())?;
    let (printer, material, opts) = default_fdm_profile();
    let mut observations = Vec::new();
    for r in rows {
        let part = build_part_with_local_edits(r.family_id, r.variant, r.p, PALETTE[0], r.allow_flip, r.local_edit, r.targeted, r.bridge_edit);
        let report = audit_mesh(&part, printer, material, &opts);
        let mut regions = Vec::new();
        for issue in report.issues.iter().filter(|i| i.check == "bridges") {
            let mut lo = [f64::INFINITY; 3];
            let mut hi = [f64::NEG_INFINITY; 3];
            for &face in &issue.affected_faces {
                for &v in &part.faces[face].verts {
                    for (k,x) in part.verts[v].to_array().into_iter().enumerate() {
                        lo[k] = lo[k].min(x);
                        hi[k] = hi[k].max(x);
                    }
                }
            }
            let faces_xy: Vec<Vec<[f64; 2]>> = issue.affected_faces.iter().map(|&fi| {
                part.faces[fi].verts.iter().map(|&vi| {
                    let p = part.verts[vi];
                    [p.x, p.y]
                }).collect()
            }).collect();
            regions.push(serde_json::json!({"bounds_mm":[lo,hi], "faces_xy_mm":faces_xy, "issue":issue}));
        }
        let bb = part.aabb();
        observations.push(serde_json::json!({"regions":regions,"checks":report.checks,
            "printable":report.printable,"opening":short_span::sections(&part,r.family_id,r.variant,r.p),"part_bounds_mm":[bb.min.to_array(),bb.max.to_array()]}));
    }
    println!("{}",serde_json::to_string(&observations).map_err(|e|e.to_string())?);
    Ok(())
}

/// Measure seated CAD bounds in millimetres without generating images or DFM labels.
pub fn measure_morph_bounds(path: &std::path::Path) -> Result<(), String> {
    let file = File::open(path).map_err(|e| e.to_string())?;
    let reqs: Vec<MorphBatchReq> =
        serde_json::from_reader(std::io::BufReader::new(file)).map_err(|e| e.to_string())?;
    let bounds: Vec<_> = reqs.into_iter().map(|r| {
        let part = build_part_with_local_edits(r.family_id, r.variant, r.p, PALETTE[0], r.allow_flip, r.local_edit, r.targeted, r.bridge_edit);
        let bb = part.aabb();
        [bb.min.x, bb.min.y, bb.min.z, bb.max.x, bb.max.y, bb.max.z]
    }).collect();
    println!("{}", serde_json::to_string(&bounds).map_err(|e| e.to_string())?);
    Ok(())
}

#[derive(Serialize)]
struct MorphBatchAuditEntry {
    index: usize,
    family_id: usize,
    variant: u32,
    p: [f64; 4],
    local_edit: [f64; 4],
    targeted: bool,
    bridge_edit: BridgeEdit,
    volume_cm3: f64,
    printable: bool,
    overhang_flag: bool,
    bridge_flag: bool,
    thin_wall_flag: bool,
    bed_adhesion_flag: bool,
    floating_flag: bool,
    min_wall_mm: f64,
    overhang_area_mm2: f64,
    bed_contact_mm2: f64,
    heatmap_png: Option<String>,
}

pub fn eval_morph_batch(
    req_path: PathBuf,
    size: usize,
    out_dir: PathBuf,
    audit: bool,
    save_heatmaps: bool,
    slice_mode: SliceMode,
) -> Result<(), String> {
    let raw = fs::read_to_string(&req_path).map_err(|e| format!("failed reading {}: {e}", req_path.display()))?;
    let reqs: Vec<MorphBatchReq> =
        serde_json::from_str(&raw).map_err(|e| format!("bad morph batch json: {e}"))?;
    fs::create_dir_all(&out_dir).map_err(|e| e.to_string())?;
    let hm_dir = out_dir.join("heatmaps");
    if !audit && (save_heatmaps || hm_dir.exists() || out_dir.join("states.bin").exists()) {
        return Err("visual-only batches require an output directory without audit artifacts".into());
    }
    if audit && save_heatmaps {
        fs::create_dir_all(&hm_dir).map_err(|e| e.to_string())?;
    }

    let n = reqs.len();
    let threads = std::thread::available_parallelism()
        .map(|k| k.get())
        .unwrap_or(4)
        .min(n.max(1));
    let frame_bytes = size * size * 3;
    let t0 = Instant::now();
    let reqs_ref = &reqs;

    type BatchChunk = (
        usize,
        Vec<u8>,
        Vec<f32>,
        Vec<f32>,
        Vec<(MorphBatchAuditEntry, Option<(String, Vec<u8>)>)>,
    );
    let mut chunks: Vec<BatchChunk> = Vec::with_capacity(threads);

    std::thread::scope(|s| {
        let mut handles = Vec::new();
        for tid in 0..threads {
            let start = tid * n / threads;
            let end = (tid + 1) * n / threads;
            handles.push(s.spawn(move || -> Result<BatchChunk, String> {
                let count = end - start;
                let mut pixels = Vec::with_capacity(count * 4 * frame_bytes);
                let mut volumes = Vec::with_capacity(count);
                let mut states = Vec::with_capacity(if audit { count * 18 } else { 0 });
                let mut entries = Vec::with_capacity(if audit { count } else { 0 });

                let plates = CheckerPlateCache::new();
                let mut tomo_scratch = TomoScratch::new(size);
                let (printer, material, opts) = default_fdm_profile();

                for idx in start..end {
                    let req = &reqs_ref[idx];
                    let col = PALETTE[req.color_idx % PALETTE.len()];
                    let part = build_part_with_local_edits(req.family_id, req.variant, req.p, col, req.allow_flip, req.local_edit, req.targeted, req.bridge_edit);
                    let (views, _) = render_ndt_quartet(&plates, &part, size, slice_mode, &mut tomo_scratch)?;
                    for v in &views {
                        pixels.extend_from_slice(v);
                    }
                    // Pure geometric volume in cm^3 (mm^3 / 1000) -- ZERO DFM oracle leakage!
                    let inv = MeshInvariants::compute(&part);
                    let vol_cm3 = (inv.volume.abs() / 1000.0).min(500.0);
                    volumes.push(vol_cm3 as f32);

                    if audit {
                        let report = audit_mesh(&part, printer, material, &opts);
                        let met = pack_dfm_metrics(req.family_id % 7, &report, 35.0f64.to_radians(), 30.0f64.to_radians());
                        states.extend_from_slice(&met);

                        let mut hm_rel = None;
                        let mut hm_payload = None;
                        if save_heatmaps {
                            let hm_mesh = build_heatmap_mesh(&part, &report.face_severities);
                            let (hm_bounds, _) = tight_bounds_for_part(&part, 0.16, 256);
                            let mut hm_scene = plates.for_part(&part).clone();
                            hm_scene.append_mesh(&hm_mesh);
                            if let Ok(png) = render_camera_png_bytes(
                                &hm_scene,
                                256,
                                cam_dir_from_az_el(35.0f64.to_radians(), 30.0f64.to_radians()),
                                Vec3::Z,
                                Some(hm_bounds),
                            ) {
                                let hm_name = format!("{:04}_fam{}.png", idx, req.family_id % 7);
                                hm_rel = Some(hm_name.clone());
                                hm_payload = Some((hm_name, png));
                            }
                        }
                        entries.push((
                            MorphBatchAuditEntry {
                                index: idx,
                                family_id: req.family_id % 7,
                                variant: req.variant,
                                p: req.p,
                                local_edit: req.local_edit,
                                targeted: req.targeted,
                                bridge_edit: req.bridge_edit,
                                volume_cm3: (vol_cm3 * 1000.0).round() / 1000.0,
                                printable: report.printable,
                                overhang_flag: met[2] > 0.5,
                                bridge_flag: met[3] > 0.5,
                                thin_wall_flag: met[4] > 0.5,
                                bed_adhesion_flag: met[5] > 0.5,
                                floating_flag: met[6] > 0.5,
                                min_wall_mm: (met[7] as f64 * 100.0).round() / 100.0,
                                overhang_area_mm2: (met[8] as f64 * 10.0).round() / 10.0,
                                bed_contact_mm2: (met[10] as f64 * 10.0).round() / 10.0,
                                heatmap_png: hm_rel,
                            },
                            hm_payload,
                        ));
                    }
                }
                Ok((tid, pixels, volumes, states, entries))
            }));
        }
        for h in handles {
            chunks.push(h.join().unwrap().unwrap());
        }
    });
    chunks.sort_by_key(|c| c.0);

    let mut px_f = BufWriter::new(File::create(out_dir.join("pixels.bin")).map_err(|e| e.to_string())?);
    let mut vol_f = BufWriter::new(File::create(out_dir.join("volumes.bin")).map_err(|e| e.to_string())?);
    let mut st_f = if audit {
        Some(BufWriter::new(File::create(out_dir.join("states.bin")).map_err(|e| e.to_string())?))
    } else {
        None
    };

    let mut all_entries: Vec<MorphBatchAuditEntry> = Vec::with_capacity(if audit { n } else { 0 });
    for (_, px, vols, st, ents) in chunks {
        px_f.write_all(&px).map_err(|e| e.to_string())?;
        let vb: &[u8] = unsafe { std::slice::from_raw_parts(vols.as_ptr() as *const u8, vols.len() * 4) };
        vol_f.write_all(vb).map_err(|e| e.to_string())?;
        if let Some(ref mut f) = st_f {
            let sb: &[u8] = unsafe { std::slice::from_raw_parts(st.as_ptr() as *const u8, st.len() * 4) };
            f.write_all(sb).map_err(|e| e.to_string())?;
        }
        for (e, hm_opt) in ents {
            if let Some((hm_name, png_bytes)) = hm_opt {
                fs::write(hm_dir.join(&hm_name), &png_bytes).map_err(|err| err.to_string())?;
            }
            all_entries.push(e);
        }
    }
    px_f.flush().map_err(|e| e.to_string())?;
    vol_f.flush().map_err(|e| e.to_string())?;
    if let Some(ref mut f) = st_f {
        f.flush().map_err(|e| e.to_string())?;
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let meta = serde_json::json!({
        "count": n,
        "views_per_item": 4,
        "size": size,
        "audited": audit,
        "elapsed_ms": (elapsed_ms * 100.0).round() / 100.0,
        "entries": if audit { Some(&all_entries) } else { None },
    });
    fs::write(
        out_dir.join("meta.json"),
        serde_json::to_string_pretty(&meta).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    println!(
        "{{\"count\": {}, \"size\": {}, \"audited\": {}, \"elapsed_ms\": {:.2}}}",
        n, size, audit, elapsed_ms
    );
    Ok(())
}
