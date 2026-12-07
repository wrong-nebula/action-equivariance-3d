//! Dual-process CNC (`forma-cad`) + FDM (`forma-print`) DFM oracle bridge and
//! parametric CAD generator / real-mesh auditor emitting the 4-View `tomo12`
//! Pure-Geometry NDT Quartet (zero DFM label leakage in rendered pixels).

use crate::multifam::{
    default_fdm_profile, mat_rgb, normalize_real_mesh_to_mm, render_ndt_quartet,
    seat_on_bed_centered, status_flagged, CheckerPlateCache, SliceMode, TomoScratch, PALETTE,
};
use forma_cad::cnc_dfm::{
    audit_cnc_mesh, CncCheckStatus, CncMachine, CncMaterial, CncOptions, CncReport,
};
use forma_core::boolean::{boolean_op, BoolOp};
use forma_core::features::extract_features;
use forma_core::import::import_mesh;
use forma_core::math::Vec3;
use forma_core::mesh::PolyMesh;
use forma_core::primitives::{
    make_box, make_cylinder, make_gear, make_pipe, make_revolve,
};
use forma_print::{audit_mesh, DfmReport};
use serde::Serialize;
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::time::Instant;

/// Names of the 28 `f32` values written per part in `dual_states.bin`.
pub const DUAL_METRIC_NAMES: &[&str] = &[
    "family_id",
    "fdm_printable",
    "fdm_overhang_flag",
    "fdm_bridge_flag",
    "fdm_thin_wall_flag",
    "fdm_bed_adhesion_flag",
    "fdm_floating_flag",
    "fdm_min_wall_mm",
    "fdm_overhang_area_mm2",
    "fdm_bed_contact_mm2",
    "fdm_volume_cm3",
    "cnc_machinable",
    "cnc_overall_status",
    "cnc_hard_fail",
    "cnc_watertight_flag",
    "cnc_bore_depth_ratio_flag",
    "cnc_internal_corner_radius_flag",
    "cnc_thin_wall_chatter_flag",
    "cnc_standard_drill_size_flag",
    "cnc_setup_accessibility_flag",
    "cnc_setup_count",
    "cnc_bore_count",
    "cnc_max_bore_ld",
    "process_class",
    "size_x_mm",
    "size_y_mm",
    "size_z_mm",
    "mm_per_px",
];

const DUAL_FAMILY_NAMES: &[&str] = &[
    "cnc_pocket_block",
    "bore_manifold_block",
    "cantilever_bracket",
    "flange_boss",
    "gantry_bridge_arch",
    "housing_enclosure",
    "spur_gear_hub",
    "revolved_stepped_tower",
];

/// Standard metric drill diameters (mm) matching `forma-cad`'s 0.5 mm / 1.0 mm increments.
const STD_DRILL_DIAMS_MM: &[f64] = &[3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0];
/// Non-standard custom drill diameters (mm) that trigger `standard_drill_size` warning.
const NON_STD_DRILL_DIAMS_MM: &[f64] = &[3.23, 4.73, 5.27, 6.37, 7.29, 9.23, 11.31];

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

fn default_cnc_options() -> CncOptions {
    CncOptions {
        machine: CncMachine::ThreeAxis,
        material: CncMaterial::Alu6061,
        min_endmill_radius_mm: 1.0,
        scale_to_mm: 1.0,
    }
}

fn cnc_check_flagged(report: &CncReport, id: &str) -> bool {
    report
        .checks
        .iter()
        .find(|c| c.id == id)
        .is_some_and(|c| c.status != CncCheckStatus::Pass)
}

fn compute_max_bore_ld(mesh: &PolyMesh, bore_count: usize) -> f64 {
    if bore_count == 0 {
        return 0.0;
    }
    let feats = extract_features(mesh);
    let mut max_ld = 0.0f64;
    for c in &feats.cylinders {
        if c.kind == "bore" && c.diameter > 1e-6 {
            let ld = c.height / c.diameter;
            if ld.is_finite() && ld > max_ld {
                max_ld = ld;
            }
        }
    }
    max_ld
}

/// Process routing class: `0=Neither, 1=FDM_Only, 2=CNC_Only, 3=Both`.
fn process_class_id(fdm_ok: bool, cnc_ok: bool) -> u8 {
    match (fdm_ok, cnc_ok) {
        (false, false) => 0,
        (true, false) => 1,
        (false, true) => 2,
        (true, true) => 3,
    }
}

fn process_class_label(id: u8) -> &'static str {
    match id {
        0 => "Neither",
        1 => "FDM_Only",
        2 => "CNC_Only",
        _ => "Both",
    }
}

fn pack_dual_metrics(
    family_id: usize,
    fdm: &DfmReport,
    cnc: &CncReport,
    max_bore_ld: f64,
    mm_per_px: f64,
) -> [f32; 28] {
    let fdm_ok = fdm.printable;
    let cnc_ok = cnc.overall == CncCheckStatus::Pass;
    let cnc_status_num = match cnc.overall {
        CncCheckStatus::Pass => 0.0f32,
        CncCheckStatus::Warn => 1.0f32,
        CncCheckStatus::Fail => 2.0f32,
    };
    let pclass = process_class_id(fdm_ok, cnc_ok);

    let s = &fdm.stats;
    let min_wall = s.min_wall_measured_mm.unwrap_or(10.0).clamp(0.0, 20.0);

    [
        family_id as f32,
        if fdm_ok { 1.0 } else { 0.0 },
        status_flagged(fdm, "overhangs") as f32,
        status_flagged(fdm, "bridges") as f32,
        status_flagged(fdm, "wall_thickness") as f32,
        status_flagged(fdm, "bed_adhesion") as f32,
        status_flagged(fdm, "floating_islands") as f32,
        min_wall as f32,
        s.overhang_area_mm2.min(8000.0) as f32,
        s.bed_contact_area_mm2.min(8000.0) as f32,
        s.volume_cm3.min(500.0) as f32,
        if cnc_ok { 1.0 } else { 0.0 },
        cnc_status_num,
        if cnc.overall == CncCheckStatus::Fail { 1.0 } else { 0.0 },
        if cnc_check_flagged(cnc, "watertight_solid") { 1.0 } else { 0.0 },
        if cnc_check_flagged(cnc, "bore_depth_ratio") { 1.0 } else { 0.0 },
        if cnc_check_flagged(cnc, "internal_corner_radius") { 1.0 } else { 0.0 },
        if cnc_check_flagged(cnc, "thin_wall_chatter") { 1.0 } else { 0.0 },
        if cnc_check_flagged(cnc, "standard_drill_size") { 1.0 } else { 0.0 },
        if cnc_check_flagged(cnc, "setup_accessibility") { 1.0 } else { 0.0 },
        cnc.estimated_setups as f32,
        cnc.bore_count as f32,
        max_bore_ld.min(25.0) as f32,
        pclass as f32,
        cnc.size_mm[0] as f32,
        cnc.size_mm[1] as f32,
        cnc.size_mm[2] as f32,
        mm_per_px as f32,
    ]
}

fn pick_drill_diam(rng: &mut Rng, p_non_std: f64, max_diam: f64) -> f64 {
    let table = if rng.bool_p(p_non_std) {
        NON_STD_DRILL_DIAMS_MM
    } else {
        STD_DRILL_DIAMS_MM
    };
    let valid: Vec<f64> = table.iter().copied().filter(|&d| d <= max_diam).collect();
    if valid.is_empty() {
        table[0]
    } else {
        valid[rng.usize(valid.len())]
    }
}

/// Build a rounded-rectangle cutter with true cylindrical vertical corner fillets
/// so `forma-cad`'s analytic `min_concave_fillet_radius` reads the exact fillet radius.
fn make_filleted_pocket_cutter(pw: f64, pd: f64, h: f64, fillet_r: f64, base_op: u32) -> PolyMesh {
    let r = fillet_r.min(0.42 * pw).min(0.42 * pd).max(0.45);
    let inner_w = (pw - 2.0 * r).max(1.0);
    let inner_d = (pd - 2.0 * r).max(1.0);
    let b1 = make_box(pw, inner_d, h, base_op);
    let b2 = make_box(inner_w, pd, h, base_op + 1);
    let mut cutter = boolean_op(&b1, &b2, BoolOp::Union, Some("cross"), base_op + 2).unwrap_or(b1);

    let offsets = [
        (-0.5 * inner_w, -0.5 * inner_d),
        (0.5 * inner_w, -0.5 * inner_d),
        (0.5 * inner_w, 0.5 * inner_d),
        (-0.5 * inner_w, 0.5 * inner_d),
    ];
    for (ci, &(cx, cy)) in offsets.iter().enumerate() {
        let mut cyl = make_cylinder(r, h, 20, base_op + 10 + ci as u32);
        cyl.translate(Vec3::new(cx, cy, 0.0));
        if let Ok(u) = boolean_op(&cutter, &cyl, BoolOp::Union, Some("corner"), base_op + 20 + ci as u32) {
            cutter = u;
        }
    }
    cutter
}

// ---------------------------------------------------------------------------
// 8 Parametric Dual-Process Mechanical CAD Families (all real mm, seated z=0)
// ---------------------------------------------------------------------------

/// Family 0: Pocketed CNC block — sharp 90° vs filleted internal pocket corners,
/// rigid vs thin chatter walls, optional underside overhang step.
fn gen_cnc_pocket_block(rng: &mut Rng) -> PolyMesh {
    let w = rng.uniform(34.0, 62.0);
    let d = rng.uniform(28.0, 54.0);
    let h = rng.uniform(14.0, 32.0);
    let wall = if rng.bool_p(0.28) {
        rng.uniform(0.45, 0.74)
    } else {
        rng.uniform(2.6, 6.5)
    };
    let floor_t = if wall < 0.8 { wall } else { rng.uniform(2.6, 5.5) };
    let pw = (w - 2.0 * wall).max(10.0);
    let pd = (d - 2.0 * wall).max(10.0);
    let pocket_depth = (h - floor_t).max(6.0);

    let outer = make_box(w, d, h, 1);
    let mode = rng.usize(3);
    let mut cutter = match mode {
        // Sharp 90 deg rectangular pocket (triggers internal_corner_radius Warn -> FDM_Only if rigid)
        0 => make_box(pw, pd, pocket_depth + 4.0, 2),
        // Tight micro-fillet pocket R=0.55..0.85 mm (< 1.0 mm endmill -> Warn)
        1 => {
            let r = rng.uniform(0.55, 0.85);
            make_filleted_pocket_cutter(pw, pd, pocket_depth + 4.0, r, 10)
        }
        // Generous CNC endmill-ready filleted pocket R=2.5..5.5 mm (Pass!)
        _ => {
            let r = rng.uniform(2.5, 5.5);
            make_filleted_pocket_cutter(pw, pd, pocket_depth + 4.0, r, 10)
        }
    };
    cutter.translate(Vec3::new(0.0, 0.0, 0.5 * h - pocket_depth + 0.5 * (pocket_depth + 4.0)));
    let mut part = boolean_op(&outer, &cutter, BoolOp::Difference, Some("pocket"), 50).unwrap_or(outer);

    // Optional large external overhang flange on top (when filleted + rigid -> CNC_Only!)
    if mode == 2 && wall >= 2.0 && rng.bool_p(0.55) {
        let lip_w = w + rng.uniform(22.0, 34.0);
        let lip_d = d + rng.uniform(14.0, 24.0);
        let lip_t = rng.uniform(3.5, 6.5);
        let mut lip = make_box(lip_w, lip_d, lip_t, 60);
        lip.translate(Vec3::new(0.0, 0.0, 0.5 * h - 0.5 * lip_t));
        if let Ok(u) = boolean_op(&part, &lip, BoolOp::Union, Some("lip"), 61) {
            part = u;
        }
    }
    seat_on_bed_centered(&mut part);
    part
}

/// Family 1: Multi-axis / deep-bore manifold block — crosses L/D <= 4x, 4..8x, >8x,
/// standard vs non-standard metric drill sizes, and 1/2/3/4 fixture setups.
fn gen_bore_manifold_block(rng: &mut Rng) -> PolyMesh {
    let w = rng.uniform(26.0, 52.0);
    let d = rng.uniform(24.0, 48.0);
    let deep_mode = rng.bool_p(0.42);
    let h = if deep_mode {
        rng.uniform(28.0, 52.0)
    } else {
        rng.uniform(12.0, 24.0)
    };
    let mut part = make_box(w, d, h, 1);

    let p_non_std = 0.35;
    // Vertical Z bore
    let z_diam = if deep_mode {
        // Choose 3.0..5.0 mm through a 28..52 mm tall block -> L/D in 5.6..17x
        if rng.bool_p(p_non_std) {
            rng.uniform(3.18, 4.78)
        } else if rng.bool_p(0.5) {
            3.0
        } else {
            4.0
        }
    } else {
        pick_drill_diam(rng, p_non_std, (w.min(d) * 0.36).min(12.0))
    };
    let mut z_bore = make_cylinder(0.5 * z_diam, h + 6.0, 24, 2);
    let z_off_x = rng.uniform(-0.18 * w, 0.18 * w);
    let z_off_y = rng.uniform(-0.18 * d, 0.18 * d);
    z_bore.translate(Vec3::new(z_off_x, z_off_y, 0.0));
    if let Ok(c) = boolean_op(&part, &z_bore, BoolOp::Difference, Some("z_bore"), 3) {
        part = c;
    }

    // Decide how many distinct approach axes (1, 2, 3, or 4)
    let n_axes = match rng.usize(10) {
        0..=1 => 1,
        2..=3 => 2,
        4..=7 => 3,
        _ => 4,
    };

    if n_axes >= 2 {
        // X-axis cross-bore (use offset that avoids colliding with Z-bore so extract_features sees full cylinder)
        let x_diam = pick_drill_diam(rng, p_non_std, (h.min(d) * 0.34).min(10.0));
        let mut x_bore = make_cylinder(0.5 * x_diam, w + 6.0, 24, 4);
        x_bore.rotate_deg(0.0, 90.0, 0.0);
        let xy_shift = if z_off_y >= 0.0 { -0.28 * d } else { 0.28 * d };
        x_bore.translate(Vec3::new(0.0, xy_shift, 0.16 * h));
        if let Ok(c) = boolean_op(&part, &x_bore, BoolOp::Difference, Some("x_bore"), 5) {
            part = c;
        }
    }
    if n_axes >= 3 {
        // Y-axis cross-bore -> 3 distinct orthogonal axes -> setup_accessibility Warn!
        let y_diam = pick_drill_diam(rng, p_non_std, (h.min(w) * 0.34).min(10.0));
        let mut y_bore = make_cylinder(0.5 * y_diam, d + 6.0, 24, 6);
        y_bore.rotate_deg(90.0, 0.0, 0.0);
        let yx_shift = if z_off_x >= 0.0 { -0.28 * w } else { 0.28 * w };
        y_bore.translate(Vec3::new(yx_shift, 0.0, -0.18 * h));
        if let Ok(c) = boolean_op(&part, &y_bore, BoolOp::Difference, Some("y_bore"), 7) {
            part = c;
        }
    }
    if n_axes >= 4 {
        // 45-deg angled oil-gallery bore -> 4 distinct axes!
        let a_diam = pick_drill_diam(rng, p_non_std, 6.0);
        let mut a_bore = make_cylinder(0.5 * a_diam, w.max(h) + 8.0, 24, 8);
        a_bore.rotate_deg(0.0, 45.0, 0.0);
        a_bore.translate(Vec3::new(0.24 * w, -0.24 * d, 0.0));
        if let Ok(c) = boolean_op(&part, &a_bore, BoolOp::Difference, Some("angled_bore"), 9) {
            part = c;
        }
    }

    seat_on_bed_centered(&mut part);
    part
}

/// Family 2: Cantilevered L / T machining bracket — strongly populates `CNC_Only`
/// (thick rigid walls + standard shallow mounting bores + wide 90° overhang shelf
/// that fails FDM while passing 3-axis CNC!) as well as `Both` and `Neither`.
fn gen_cantilever_bracket(rng: &mut Rng) -> PolyMesh {
    let w = rng.uniform(28.0, 56.0);
    let d = rng.uniform(24.0, 50.0);
    let h = rng.uniform(20.0, 44.0);
    let wall = if rng.bool_p(0.24) {
        rng.uniform(0.48, 0.74)
    } else {
        rng.uniform(4.5, 9.0)
    };

    let mut base = make_box(w, d, wall, 1);
    base.translate(Vec3::new(0.0, 0.0, 0.5 * wall));

    let mut upright = make_box(wall, d, h, 2);
    upright.translate(Vec3::new(-0.5 * w + 0.5 * wall, 0.0, 0.5 * h));
    let mut part = boolean_op(&base, &upright, BoolOp::Union, Some("wall"), 3).unwrap_or(base);

    // Wide upper cantilever arm (fails FDM overhangs cleanly when present!)
    if rng.bool_p(0.72) {
        let arm_len = rng.uniform(22.0, (w * 0.92).max(24.0));
        let arm_t = if wall < 0.8 { wall } else { rng.uniform(4.5, 8.5) };
        let mut arm = make_box(arm_len, d * 0.96, arm_t, 4);
        arm.translate(Vec3::new(-0.5 * w + 0.5 * arm_len, 0.0, h - 0.5 * arm_t));
        if let Ok(u) = boolean_op(&part, &arm, BoolOp::Union, Some("arm"), 5) {
            part = u;
        }
    }

    // Add standard (or occasionally non-standard) shallow mounting bore on base
    // Note: presence of a concave cylindrical bore R >= 2.0 mm sets min_concave_fillet_radius >= 2.0
    if rng.bool_p(0.85) {
        let diam = pick_drill_diam(rng, 0.16, 10.0);
        let mut bore = make_cylinder(0.5 * diam, wall + 6.0, 24, 6);
        bore.translate(Vec3::new(0.18 * w, 0.0, 0.5 * wall));
        if let Ok(c) = boolean_op(&part, &bore, BoolOp::Difference, Some("mount_bore"), 7) {
            part = c;
        }
    }

    if rng.bool_p(0.28) {
        part.rotate_deg(0.0, 90.0, 0.0);
    }
    seat_on_bed_centered(&mut part);
    part
}

/// Family 3: Machined flange with bolt-circle bores + stepped boss (can sit inverted for CNC_Only).
fn gen_flange_boss(rng: &mut Rng) -> PolyMesh {
    let w = rng.uniform(34.0, 64.0);
    let d = rng.uniform(28.0, 56.0);
    let h = if rng.bool_p(0.25) {
        rng.uniform(0.48, 0.74)
    } else {
        rng.uniform(5.0, 14.0)
    };
    let mut part = make_box(w, d, h, 1);

    let p_non_std = 0.25;
    let diam = pick_drill_diam(rng, p_non_std, 10.0);
    let n_holes = if rng.bool_p(0.5) { 2 } else { 4 };
    let hx = 0.30 * w;
    let hy = 0.28 * d;
    let coords: &[(f64, f64)] = if n_holes == 2 {
        &[(-hx, 0.0), (hx, 0.0)]
    } else {
        &[(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)]
    };
    for (i, &(x, y)) in coords.iter().enumerate() {
        let mut hole = make_cylinder(0.5 * diam, h + 6.0, 24, 2 + i as u32);
        hole.translate(Vec3::new(x, y, 0.0));
        if let Ok(c) = boolean_op(&part, &hole, BoolOp::Difference, Some("bolt"), 10 + i as u32) {
            part = c;
        }
    }

    if rng.bool_p(0.70) {
        let br = rng.uniform(6.0, 12.0);
        let bh = rng.uniform(12.0, 24.0);
        let mut boss = make_cylinder(br, bh, 24, 20);
        boss.translate(Vec3::new(0.0, 0.0, 0.5 * (h + bh) - 0.4));
        if let Ok(u) = boolean_op(&part, &boss, BoolOp::Union, Some("boss"), 21) {
            part = u;
        }
        // Flip flange upside-down onto the narrow boss -> huge 90° FDM overhang, still CNC Pass!
        if rng.bool_p(0.58) {
            part.rotate_deg(180.0, 0.0, 0.0);
        }
    }
    seat_on_bed_centered(&mut part);
    part
}

/// Family 4: Gantry bridge arch / slotted yoke block (wide flat bridge -> CNC_Only when thick + drilled).
fn gen_gantry_bridge_arch(rng: &mut Rng) -> PolyMesh {
    let span = rng.uniform(14.0, 36.0);
    let leg_w = if rng.bool_p(0.22) {
        rng.uniform(0.50, 0.74)
    } else {
        rng.uniform(6.0, 11.0)
    };
    let d = rng.uniform(18.0, 34.0);
    let h = rng.uniform(18.0, 38.0);
    let top_t = if leg_w < 0.8 { leg_w } else { rng.uniform(5.0, 9.5) };

    let mut leg_l = make_box(leg_w, d, h, 1);
    leg_l.translate(Vec3::new(-0.5 * (span + leg_w), 0.0, 0.5 * h));
    let mut leg_r = make_box(leg_w, d, h, 2);
    leg_r.translate(Vec3::new(0.5 * (span + leg_w), 0.0, 0.5 * h));
    let mut top = make_box(span + 2.0 * leg_w, d, top_t, 3);
    top.translate(Vec3::new(0.0, 0.0, h - 0.5 * top_t));

    let mut part = boolean_op(&top, &leg_l, BoolOp::Union, Some("leg_l"), 4).unwrap_or(top);
    if let Ok(u) = boolean_op(&part, &leg_r, BoolOp::Union, Some("leg_r"), 5) {
        part = u;
    }

    // Optional central top bore (makes CNC internal_corner_radius pass when diam >= 4mm!)
    if rng.bool_p(0.70) {
        let diam = pick_drill_diam(rng, 0.20, 10.0);
        let mut bore = make_cylinder(0.5 * diam, top_t + 6.0, 24, 6);
        bore.translate(Vec3::new(0.0, 0.0, h - 0.5 * top_t));
        if let Ok(c) = boolean_op(&part, &bore, BoolOp::Difference, Some("top_bore"), 7) {
            part = c;
        }
    }
    seat_on_bed_centered(&mut part);
    part
}

/// Family 5: Housing enclosure with optional side port (thin/rigid walls, sharp/filleted cavity).
fn gen_housing_enclosure(rng: &mut Rng) -> PolyMesh {
    let w = rng.uniform(30.0, 58.0);
    let d = rng.uniform(26.0, 50.0);
    let h = rng.uniform(18.0, 38.0);
    let wall = if rng.bool_p(0.35) {
        rng.uniform(0.45, 0.75)
    } else {
        rng.uniform(2.8, 5.5)
    };
    let outer = make_box(w, d, h, 1);
    let iw = (w - 2.0 * wall).max(8.0);
    let id = (d - 2.0 * wall).max(8.0);

    let mut inner = if rng.bool_p(0.50) {
        make_filleted_pocket_cutter(iw, id, h + 2.0, rng.uniform(2.5, 4.5), 10)
    } else {
        make_box(iw, id, h + 2.0, 2)
    };
    inner.translate(Vec3::new(0.0, 0.0, wall + 1.0));
    let mut part = boolean_op(&outer, &inner, BoolOp::Difference, Some("cavity"), 40).unwrap_or(outer);

    if rng.bool_p(0.45) {
        let pw = rng.uniform(10.0, (iw * 0.72).max(11.0));
        let ph = rng.uniform(7.0, (h * 0.42).max(8.0));
        let mut port = make_box(pw, d + 6.0, ph, 41);
        port.translate(Vec3::new(0.0, 0.0, -0.08 * h));
        if let Ok(c) = boolean_op(&part, &port, BoolOp::Difference, Some("port"), 42) {
            part = c;
        }
    }
    seat_on_bed_centered(&mut part);
    part
}

/// Family 6: Spur gear with concentric hub & metric/custom bore.
fn gen_spur_gear_hub(rng: &mut Rng) -> PolyMesh {
    let teeth = 12 + rng.usize(12);
    let module = rng.uniform(1.8, 2.8);
    let h = if rng.bool_p(0.24) {
        rng.uniform(0.50, 0.74)
    } else {
        rng.uniform(6.0, 14.0)
    };
    let pitch_r = 0.5 * (teeth as f64) * module;
    let bore_d = pick_drill_diam(rng, 0.30, (pitch_r * 0.75).min(12.0));
    let bore_r = 0.5 * bore_d;
    let mut part = make_gear(teeth, module, h, 20.0, bore_r, 1)
        .unwrap_or_else(|_| make_cylinder(pitch_r, h, 24, 1));

    if rng.bool_p(0.55) {
        let hub_r = (bore_r + rng.uniform(4.0, 7.5)).min(pitch_r * 0.70);
        let hub_h = rng.uniform(7.0, 18.0);
        if let Ok(mut hub) = make_pipe(hub_r, bore_r, hub_h, 24, 2) {
            hub.translate(Vec3::new(0.0, 0.0, 0.5 * (h + hub_h) - 0.3));
            if let Ok(u) = boolean_op(&part, &hub, BoolOp::Union, Some("hub"), 3) {
                part = u;
            }
        }
    }
    if rng.bool_p(0.22) {
        part.rotate_deg(90.0, 0.0, 0.0);
    }
    seat_on_bed_centered(&mut part);
    part
}

/// Family 7: Revolved stepped tower / turned flange (upright -> Both; steep flare -> CNC_Only; thin/deep bore -> Neither/FDM_Only).
fn gen_revolved_stepped_tower(rng: &mut Rng) -> PolyMesh {
    let inverted_flare = rng.bool_p(0.55);
    let (r_base, r_mid, r_top) = if inverted_flare {
        (rng.uniform(5.5, 9.5), rng.uniform(7.0, 11.0), rng.uniform(24.0, 32.0))
    } else {
        (rng.uniform(16.0, 26.0), rng.uniform(12.0, 20.0), rng.uniform(8.0, 15.0))
    };
    let h1 = rng.uniform(10.0, 18.0);
    let h2 = h1 + rng.uniform(10.0, 20.0);
    let profile = if inverted_flare {
        // Sharp 90-deg stepped underside cap on narrow stem -> critical FDM overhang, clean CNC lathe/mill Pass!
        vec![
            (0.0, 0.0),
            (r_base, 0.0),
            (r_base, h1),
            (r_top, h1),
            (r_top, h2),
            (0.0, h2),
        ]
    } else {
        vec![
            (0.0, 0.0),
            (r_base, 0.0),
            (r_mid, h1),
            (r_top, h2),
            (0.0, h2),
        ]
    };
    let mut part = make_revolve(&profile, 24, 1).unwrap_or_else(|_| make_cylinder(r_base, h2, 24, 1));

    // Optional concentric bore (standard shallow vs deep)
    if rng.bool_p(0.65) {
        let diam = if rng.bool_p(0.30) {
            3.0 // deep bore when h2 > 14 mm -> L/D > 4.5!
        } else {
            pick_drill_diam(rng, 0.20, (r_base.min(r_top) * 1.1).min(10.0))
        };
        let mut bore = make_cylinder(0.5 * diam, h2 + 6.0, 24, 2);
        bore.translate(Vec3::new(0.0, 0.0, 0.5 * h2));
        if let Ok(c) = boolean_op(&part, &bore, BoolOp::Difference, Some("center_bore"), 3) {
            part = c;
        }
    }
    seat_on_bed_centered(&mut part);
    part
}

fn sample_dual_part(rng: &mut Rng) -> (usize, PolyMesh) {
    // Weighted slightly toward bore_manifold_block and cantilever_bracket so multi-axis setups
    // and CNC_Only overhanging rigid parts have strong representation (~15-25%).
    let fam = match rng.usize(10) {
        0 => 0,
        1 | 2 => 1,
        3 | 4 => 2,
        5 => 3,
        6 => 4,
        7 => 5,
        8 => 6,
        _ => 7,
    };
    let mut mesh = match fam {
        0 => gen_cnc_pocket_block(rng),
        1 => gen_bore_manifold_block(rng),
        2 => gen_cantilever_bracket(rng),
        3 => gen_flange_boss(rng),
        4 => gen_gantry_bridge_arch(rng),
        5 => gen_housing_enclosure(rng),
        6 => gen_spur_gear_hub(rng),
        _ => gen_revolved_stepped_tower(rng),
    };
    let col = PALETTE[rng.usize(PALETTE.len())];
    mesh.assign_material(mat_rgb("dual_part", col[0], col[1], col[2]), None);
    (fam, mesh)
}

fn write_f32_le(writer: &mut impl Write, values: &[f32]) -> Result<(), String> {
    for &v in values {
        writer
            .write_all(&v.to_le_bytes())
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn median_f64(mut vals: Vec<f64>) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    vals[vals.len() / 2]
}

fn mean_f64(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        0.0
    } else {
        vals.iter().sum::<f64>() / (vals.len() as f64)
    }
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

fn summarize_dual_states(states: &[f32], n_parts: usize) -> serde_json::Value {
    let dim = DUAL_METRIC_NAMES.len();
    let mut fdm_pass = 0usize;
    let mut cnc_pass = 0usize;
    let mut cnc_no_fail = 0usize;
    let mut class_counts = [0usize; 4];
    let mut fdm_flags = [0usize; 5];
    let mut cnc_flags = [0usize; 6];

    for i in 0..n_parts {
        let row = &states[i * dim..(i + 1) * dim];
        if row[1] > 0.5 {
            fdm_pass += 1;
        }
        if row[11] > 0.5 {
            cnc_pass += 1;
        }
        if row[13] < 0.5 {
            cnc_no_fail += 1;
        }
        let pc = (row[23].round() as usize).min(3);
        class_counts[pc] += 1;

        for k in 0..5 {
            if row[2 + k] > 0.5 {
                fdm_flags[k] += 1;
            }
        }
        for k in 0..6 {
            if row[14 + k] > 0.5 {
                cnc_flags[k] += 1;
            }
        }
    }

    let denom = n_parts.max(1) as f64;
    let mut class_map = BTreeMap::new();
    for (idx, &cnt) in class_counts.iter().enumerate() {
        class_map.insert(process_class_label(idx as u8), cnt);
    }

    let fdm_check_names = [
        "overhangs",
        "bridges",
        "wall_thickness",
        "bed_adhesion",
        "floating_islands",
    ];
    let mut fdm_rates = BTreeMap::new();
    for (k, &name) in fdm_check_names.iter().enumerate() {
        fdm_rates.insert(name, round3(fdm_flags[k] as f64 / denom));
    }

    let cnc_check_names = [
        "watertight_solid",
        "bore_depth_ratio",
        "internal_corner_radius",
        "thin_wall_chatter",
        "standard_drill_size",
        "setup_accessibility",
    ];
    let mut cnc_rates = BTreeMap::new();
    for (k, &name) in cnc_check_names.iter().enumerate() {
        cnc_rates.insert(name, round3(cnc_flags[k] as f64 / denom));
    }

    serde_json::json!({
        "fdm_pass_rate": round3(fdm_pass as f64 / denom),
        "cnc_pass_rate": round3(cnc_pass as f64 / denom),
        "cnc_no_hard_fail_rate": round3(cnc_no_fail as f64 / denom),
        "process_class_counts": class_map,
        "fdm_check_flag_rates": fdm_rates,
        "cnc_check_flag_rates": cnc_rates,
    })
}

// ---------------------------------------------------------------------------
// Subcommand 1: generate-dual-dfm
// ---------------------------------------------------------------------------

/// Generate parametric dual-process mechanical CAD parts, render the 4-View
/// `tomo12` NDT Quartet, and run both `forma-print` (FDM) and `forma-cad` (CNC) oracles.
pub fn generate_dual_dfm(
    episodes: usize,
    size: usize,
    seed: u64,
    slice_mode: SliceMode,
    out_dir: PathBuf,
) -> Result<(), String> {
    fs::create_dir_all(&out_dir).map_err(|e| e.to_string())?;
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(episodes.max(1));

    let t0 = Instant::now();
    let frame_bytes = size * size * 3;
    let metric_dim = DUAL_METRIC_NAMES.len();

    struct WorkerChunk {
        tid: usize,
        pixels: Vec<u8>,
        states: Vec<f32>,
        fdm_ms: Vec<f64>,
        cnc_ms: Vec<f64>,
    }

    let mut chunks: Vec<WorkerChunk> = Vec::with_capacity(threads);
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(threads);
        for tid in 0..threads {
            let ep_start = tid * episodes / threads;
            let ep_end = (tid + 1) * episodes / threads;
            handles.push(s.spawn(move || -> Result<WorkerChunk, String> {
                let n_ep = ep_end - ep_start;
                let mut pixels = Vec::with_capacity(n_ep * 4 * frame_bytes);
                let mut states = Vec::with_capacity(n_ep * metric_dim);
                let mut fdm_ms = Vec::with_capacity(n_ep);
                let mut cnc_ms = Vec::with_capacity(n_ep);

                let plates = CheckerPlateCache::new();
                let mut scratch = TomoScratch::new(size);
                let (printer, material, fdm_opts) = default_fdm_profile();
                let cnc_opts = default_cnc_options();

                for ep in ep_start..ep_end {
                    let mut rng = Rng::new(
                        seed.wrapping_mul(1_000_003)
                            .wrapping_add((ep as u64).wrapping_mul(131) + 29),
                    );
                    let (fam, part) = sample_dual_part(&mut rng);

                    let (views, mm_px) =
                        render_ndt_quartet(&plates, &part, size, slice_mode, &mut scratch)?;
                    for v in &views {
                        pixels.extend_from_slice(v);
                    }

                    let t_fdm = Instant::now();
                    let fdm_report = audit_mesh(&part, printer, material, &fdm_opts);
                    fdm_ms.push(t_fdm.elapsed().as_secs_f64() * 1000.0);

                    let t_cnc = Instant::now();
                    let cnc_report = audit_cnc_mesh("part", &part, cnc_opts)
                        .map_err(|e| format!("CNC DFM error on ep {ep}: {e}"))?;
                    cnc_ms.push(t_cnc.elapsed().as_secs_f64() * 1000.0);

                    let max_ld = compute_max_bore_ld(&part, cnc_report.bore_count);
                    let row = pack_dual_metrics(fam, &fdm_report, &cnc_report, max_ld, mm_px);
                    states.extend_from_slice(&row);
                }

                Ok(WorkerChunk {
                    tid,
                    pixels,
                    states,
                    fdm_ms,
                    cnc_ms,
                })
            }));
        }
        for h in handles {
            let chunk = h
                .join()
                .map_err(|_| "worker thread panicked in generate-dual-dfm".to_string())??;
            chunks.push(chunk);
        }
        Ok::<(), String>(())
    })?;

    chunks.sort_by_key(|c| c.tid);

    let mut px_f = BufWriter::new(
        File::create(out_dir.join("pixels.bin")).map_err(|e| e.to_string())?,
    );
    let mut st_f = BufWriter::new(
        File::create(out_dir.join("dual_states.bin")).map_err(|e| e.to_string())?,
    );

    let mut all_states: Vec<f32> = Vec::with_capacity(episodes * metric_dim);
    let mut all_fdm_ms: Vec<f64> = Vec::with_capacity(episodes);
    let mut all_cnc_ms: Vec<f64> = Vec::with_capacity(episodes);

    for chunk in chunks {
        px_f.write_all(&chunk.pixels).map_err(|e| e.to_string())?;
        write_f32_le(&mut st_f, &chunk.states)?;
        all_states.extend_from_slice(&chunk.states);
        all_fdm_ms.extend_from_slice(&chunk.fdm_ms);
        all_cnc_ms.extend_from_slice(&chunk.cnc_ms);
    }
    px_f.flush().map_err(|e| e.to_string())?;
    st_f.flush().map_err(|e| e.to_string())?;

    let elapsed = t0.elapsed().as_secs_f64();
    let summary = summarize_dual_states(&all_states, episodes);
    let view3_name = match slice_mode {
        SliceMode::ThreeHeight => "section_z_slice",
        SliceMode::Tomo12 => "tomo12_z_sweep",
    };

    let meta = serde_json::json!({
        "env": "dual_dfm_cnc_fdm",
        "version": "move2_dual_v1",
        "slice_mode": slice_mode.as_str(),
        "families": DUAL_FAMILY_NAMES,
        "episodes": episodes,
        "views_per_part": 4,
        "view_names": ["iso_front_left", "low_back_right", "underside", view3_name],
        "size": size,
        "seed": seed,
        "threads": threads,
        "metric_dim": metric_dim,
        "metric_names": DUAL_METRIC_NAMES,
        "cnc_profile": {
            "machine": "3axis",
            "material": "alu6061",
            "min_endmill_radius_mm": 1.0,
            "min_wall_mm": 0.8
        },
        "audit_fdm_ms": {
            "median": round3(median_f64(all_fdm_ms.clone())),
            "mean": round3(mean_f64(&all_fdm_ms))
        },
        "audit_cnc_ms": {
            "median": round3(median_f64(all_cnc_ms.clone())),
            "mean": round3(mean_f64(&all_cnc_ms))
        },
        "elapsed_sec": round3(elapsed),
        "parts_per_sec": round3(episodes as f64 / elapsed.max(1e-9)),
        "summary": summary
    });
    let meta_str = serde_json::to_string_pretty(&meta).map_err(|e| e.to_string())?;
    fs::write(out_dir.join("meta.json"), &meta_str).map_err(|e| e.to_string())?;
    println!("{meta_str}");
    Ok(())
}

// ---------------------------------------------------------------------------
// Subcommand 2: audit-dual-dfm
// ---------------------------------------------------------------------------

#[derive(Serialize)]
struct DualRealEntry {
    index: usize,
    filename: String,
    orientation: String,
    scale_mm: f64,
    mm_per_px: f64,
    fdm_printable: bool,
    cnc_machinable: bool,
    cnc_overall: String,
    process_class: String,
    process_class_id: u8,
    fdm_overhang_flag: bool,
    fdm_bridge_flag: bool,
    fdm_thin_wall_flag: bool,
    fdm_bed_adhesion_flag: bool,
    fdm_floating_flag: bool,
    cnc_watertight_flag: bool,
    cnc_bore_depth_ratio_flag: bool,
    cnc_internal_corner_radius_flag: bool,
    cnc_thin_wall_chatter_flag: bool,
    cnc_standard_drill_size_flag: bool,
    cnc_setup_accessibility_flag: bool,
    cnc_setup_count: usize,
    cnc_bore_count: usize,
    cnc_max_bore_ld: f64,
    fdm_min_wall_mm: f64,
    audit_fdm_ms: f64,
    audit_cnc_ms: f64,
}

/// Audit real `.glb`/`.stl`/`.obj` meshes with BOTH `forma-print` (FDM) and
/// `forma-cad` (CNC) alongside the 4-View `tomo12` NDT Quartet.
pub fn audit_dual_dfm(
    mesh_dir: PathBuf,
    size: usize,
    slice_mode: SliceMode,
    orient_set: usize,
    scales_override: Option<Vec<f64>>,
    out_dir: PathBuf,
) -> Result<(), String> {
    if !matches!(orient_set, 2 | 4) {
        return Err(format!(
            "unsupported --orient-set {orient_set} for audit-dual-dfm (expected 2 or 4)"
        ));
    }
    fs::create_dir_all(&out_dir).map_err(|e| e.to_string())?;

    let mut files: Vec<PathBuf> = Vec::new();
    for entry in fs::read_dir(&mesh_dir).map_err(|e| e.to_string())? {
        let p = entry.map_err(|e| e.to_string())?.path();
        if !p.is_file() {
            continue;
        }
        let ext = p
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if matches!(ext.as_str(), "stl" | "glb" | "obj") {
            files.push(p);
        }
    }
    files.sort();

    let orientations_2: &[(&str, f64, f64, f64)] = &[
        ("upright_0", 0.0, 0.0, 0.0),
        ("side_x90", 90.0, 0.0, 0.0),
    ];
    let orientations_4: &[(&str, f64, f64, f64)] = &[
        ("upright_0", 0.0, 0.0, 0.0),
        ("side_x90", 90.0, 0.0, 0.0),
        ("side_y90", 0.0, 90.0, 0.0),
        ("inverted_180", 180.0, 0.0, 0.0),
    ];
    let orientations = if orient_set == 2 {
        orientations_2
    } else {
        orientations_4
    };
    let scales_vec: Vec<f64> = scales_override.unwrap_or_else(|| vec![32.0, 62.0]);
    let scales_mm: &[f64] = &scales_vec;

    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(files.len().max(1));

    struct FileOut {
        fi: usize,
        pixels: Vec<u8>,
        states: Vec<f32>,
        entries: Vec<DualRealEntry>,
    }

    let t0 = Instant::now();
    let files_ref = &files;
    let mut results: Vec<FileOut> = Vec::with_capacity(files.len());

    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(threads);
        for tid in 0..threads {
            let f_start = tid * files_ref.len() / threads;
            let f_end = (tid + 1) * files_ref.len() / threads;
            handles.push(s.spawn(move || -> Vec<FileOut> {
                let plates = CheckerPlateCache::new();
                let mut scratch = TomoScratch::new(size);
                let (printer, material, fdm_opts) = default_fdm_profile();
                let cnc_opts = default_cnc_options();
                let mut local = Vec::new();

                for fi in f_start..f_end {
                    let path = &files_ref[fi];
                    let fname = path
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or("mesh")
                        .to_string();
                    let base_mesh = match import_mesh(path) {
                        Ok(m) if !m.faces.is_empty() && !m.verts.is_empty() && m.faces.len() <= 200_000 => m,
                        _ => continue,
                    };
                    let bb0 = base_mesh.aabb();
                    let span0 = (bb0.max.x - bb0.min.x)
                        .max(bb0.max.y - bb0.min.y)
                        .max(bb0.max.z - bb0.min.z);
                    if !span0.is_finite() || span0 <= 1e-7 {
                        continue;
                    }
                    let col = PALETTE[fi % PALETTE.len()];

                    let mut fout = FileOut {
                        fi,
                        pixels: Vec::new(),
                        states: Vec::new(),
                        entries: Vec::new(),
                    };

                    for &target_mm in scales_mm {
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

                            let (views, mm_px) =
                                match render_ndt_quartet(&plates, &m, size, slice_mode, &mut scratch) {
                                    Ok(v) => v,
                                    Err(_) => continue,
                                };

                            let t_fdm = Instant::now();
                            let fdm_report = audit_mesh(&m, printer, material, &fdm_opts);
                            let fdm_ms = t_fdm.elapsed().as_secs_f64() * 1000.0;

                            let t_cnc = Instant::now();
                            let cnc_report = match audit_cnc_mesh(&fname, &m, cnc_opts) {
                                Ok(r) => r,
                                Err(_) => continue,
                            };
                            let cnc_ms = t_cnc.elapsed().as_secs_f64() * 1000.0;

                            let max_ld = compute_max_bore_ld(&m, cnc_report.bore_count);
                            let row = pack_dual_metrics(99, &fdm_report, &cnc_report, max_ld, mm_px);

                            for v in &views {
                                fout.pixels.extend_from_slice(v);
                            }
                            fout.states.extend_from_slice(&row);

                            let fdm_ok = fdm_report.printable;
                            let cnc_ok = cnc_report.overall == CncCheckStatus::Pass;
                            let pclass = process_class_id(fdm_ok, cnc_ok);
                            let overall_str = match cnc_report.overall {
                                CncCheckStatus::Pass => "pass",
                                CncCheckStatus::Warn => "warn",
                                CncCheckStatus::Fail => "fail",
                            };

                            fout.entries.push(DualRealEntry {
                                index: 0,
                                filename: fname.clone(),
                                orientation: oname.to_string(),
                                scale_mm: actual_mm,
                                mm_per_px: round3(mm_px),
                                fdm_printable: fdm_ok,
                                cnc_machinable: cnc_ok,
                                cnc_overall: overall_str.to_string(),
                                process_class: process_class_label(pclass).to_string(),
                                process_class_id: pclass,
                                fdm_overhang_flag: row[2] > 0.5,
                                fdm_bridge_flag: row[3] > 0.5,
                                fdm_thin_wall_flag: row[4] > 0.5,
                                fdm_bed_adhesion_flag: row[5] > 0.5,
                                fdm_floating_flag: row[6] > 0.5,
                                cnc_watertight_flag: row[14] > 0.5,
                                cnc_bore_depth_ratio_flag: row[15] > 0.5,
                                cnc_internal_corner_radius_flag: row[16] > 0.5,
                                cnc_thin_wall_chatter_flag: row[17] > 0.5,
                                cnc_standard_drill_size_flag: row[18] > 0.5,
                                cnc_setup_accessibility_flag: row[19] > 0.5,
                                cnc_setup_count: cnc_report.estimated_setups,
                                cnc_bore_count: cnc_report.bore_count,
                                cnc_max_bore_ld: round3(max_ld),
                                fdm_min_wall_mm: round3(row[7] as f64),
                                audit_fdm_ms: round3(fdm_ms),
                                audit_cnc_ms: round3(cnc_ms),
                            });
                        }
                    }
                    if !fout.entries.is_empty() {
                        local.push(fout);
                    }
                }
                local
            }));
        }
        for h in handles {
            let batch = h
                .join()
                .map_err(|_| "worker thread panicked in audit-dual-dfm".to_string())?;
            results.extend(batch);
        }
        Ok::<(), String>(())
    })?;

    results.sort_by_key(|r| r.fi);
    let n_unique_meshes = results.len();

    let mut px_f = BufWriter::new(
        File::create(out_dir.join("pixels.bin")).map_err(|e| e.to_string())?,
    );
    let mut st_f = BufWriter::new(
        File::create(out_dir.join("dual_states.bin")).map_err(|e| e.to_string())?,
    );

    let mut all_states: Vec<f32> = Vec::new();
    let mut entries: Vec<DualRealEntry> = Vec::new();
    let mut fdm_ms_all: Vec<f64> = Vec::new();
    let mut cnc_ms_all: Vec<f64> = Vec::new();

    for fr in results {
        px_f.write_all(&fr.pixels).map_err(|e| e.to_string())?;
        write_f32_le(&mut st_f, &fr.states)?;
        all_states.extend_from_slice(&fr.states);
        for mut e in fr.entries {
            e.index = entries.len();
            fdm_ms_all.push(e.audit_fdm_ms);
            cnc_ms_all.push(e.audit_cnc_ms);
            entries.push(e);
        }
    }
    px_f.flush().map_err(|e| e.to_string())?;
    st_f.flush().map_err(|e| e.to_string())?;

    let elapsed = t0.elapsed().as_secs_f64();
    let summary = summarize_dual_states(&all_states, entries.len());
    let view3_name = match slice_mode {
        SliceMode::ThreeHeight => "section_z_slice",
        SliceMode::Tomo12 => "tomo12_z_sweep",
    };

    let manifest = serde_json::json!({
        "mesh_dir": mesh_dir.to_string_lossy(),
        "version": "move2_dual_real_v1",
        "slice_mode": slice_mode.as_str(),
        "orient_set": orient_set,
        "scales_mm": scales_vec,
        "num_unique_meshes": n_unique_meshes,
        "num_configs": entries.len(),
        "views_per_config": 4,
        "view_names": ["iso_front_left", "low_back_right", "underside", view3_name],
        "size": size,
        "metric_dim": DUAL_METRIC_NAMES.len(),
        "metric_names": DUAL_METRIC_NAMES,
        "audit_fdm_ms": {
            "median": round3(median_f64(fdm_ms_all.clone())),
            "mean": round3(mean_f64(&fdm_ms_all))
        },
        "audit_cnc_ms": {
            "median": round3(median_f64(cnc_ms_all.clone())),
            "mean": round3(mean_f64(&cnc_ms_all))
        },
        "elapsed_sec": round3(elapsed),
        "summary": summary,
        "entries": entries,
    });
    let m_str = serde_json::to_string_pretty(&manifest).map_err(|e| e.to_string())?;
    fs::write(out_dir.join("manifest.json"), &m_str).map_err(|e| e.to_string())?;
    println!(
        "{}",
        serde_json::json!({
            "num_unique_meshes": n_unique_meshes,
            "num_configs": entries.len(),
            "elapsed_sec": round3(elapsed),
            "audit_fdm_ms_med": round3(median_f64(fdm_ms_all)),
            "audit_cnc_ms_med": round3(median_f64(cnc_ms_all)),
            "summary": summary,
        })
    );
    Ok(())
}
