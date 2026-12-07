//! Experiment 12 edits in the original part's coordinate system, before seating.
use super::*;

fn apply(part: &mut PolyMesh, tool: &PolyMesh, op: BoolOp, feature: &str) {
    if let Ok(result) = boolean_op(part, tool, op, Some(feature), 61) {
        *part = result;
    }
}

pub(super) fn edit(
    part: &mut PolyMesh,
    family: usize,
    variant: u32,
    p: [f64; 4],
    controls: [f64; 4],
) {
    let [a, b, c, d] = p;
    let [u, v, q, t] = controls;
    let wall = wall_thickness_from_p1(b);
    let bb = part.aabb();
    match family {
        0 => {
            let w = lerp(26., 66., a);
            let depth = w * if variant & 1 == 0 { 0.84 } else { 1. };
            let hole = lerp(2.8, (w.min(depth) * 0.25).max(3.5), c);
            let boss = (hole + lerp(3., 8., b)).min(0.42 * depth);
            let height = lerp(5., 26., d);
            let plate = wall.clamp(0.45, 11.);
            let bottom = 0.5 * plate - 0.155;
            // Vault the full blind-bore roof; an intersecting cylinder preserves
            // material behind the locating surface even on offset-bore flanges.
            let rise = height * (0.15 + 0.25 * u);
            let mut vault = make_cone(hole, hole * (0.02 + 0.2 * v), rise, 18, 60);
            let off = if variant & 2 != 0 { 0.18 * w } else { 0. };
            vault.translate(Vec3::new(off, 0., bottom + 0.5 * rise));
            let mut keep = make_cylinder(boss - 0.85, rise + 0.4, 18, 60);
            keep.translate(Vec3::new(0., 0., bottom + 0.5 * rise));
            if let Ok(cut) = boolean_op(&vault, &keep, BoolOp::Intersect, Some("vault_limit"), 60) {
                apply(part, &cut, BoolOp::Difference, "vaulted_bore");
            }
            // A tapered rib stiffens thin stock behind the boss while leaving the
            // rectangular perimeter and the entire bored mounting land intact.
            if plate < 1.15 {
                let top = 0.5 * plate;
                let x0 = -0.46 * w;
                let x1 = -boss * 0.94;
                let profile = [
                    (x0, top - 0.06),
                    (x1, top - 0.06),
                    (x1, top + height * (0.09 + 0.19 * q)),
                    (x0, top + 0.1),
                ];
                let width = depth * (0.032 + 0.045 * t);
                if let Ok(mut rib) = make_extrude_2d(&profile, -width, width, 60) {
                    rib.rotate_deg(90., 0., 0.);
                    apply(part, &rib, BoolOp::Union, "backing_rib");
                }
            }
            if c > 0.35 {
                let lip = (boss + lerp(2., 14., (c - 0.35) / 0.65)).min(0.48 * w);
                let lh = lerp(2., 5., b).min(0.45 * height);
                let z1 = bb.max.z - lh + 0.08;
                let z0 = bb.max.z - height * (0.46 + 0.08 * q);
                if lip > boss && z1 > z0 + 0.1 {
                    let mut skirt =
                        make_cone(boss - 0.09, lerp(boss, lip, 0.7 + 0.3 * t), z1 - z0, 18, 60);
                    skirt.translate(Vec3::new(0., 0., (z0 + z1) * 0.5));
                    apply(part, &skirt, BoolOp::Union, "collar_skirt");
                }
            }
        }
        1 => {
            // An integral web from the base to the underside of the tilted arm.
            let w = lerp(24., 56., a);
            let h = lerp(18., 56., d);
            let depth = bb.max.y - bb.min.y;
            let thick = wall.clamp(0.45, 8.5).min(0.35 * w);
            let arm = lerp(thick + 1.5, (w * 0.82).max(thick + 4.), (c - 0.12) / 0.88);
            let angle = lerp(50., 68., (c - 0.35) / 0.65).to_radians();
            let cx = -w * 0.5 + 0.42 * arm;
            let (x0, x1) = (
                cx - arm * angle.cos() * 0.49,
                cx + arm * angle.cos() * (0.4 + 0.09 * u),
            );
            let roof = |x: f64| h * 0.68 + (x - cx) * angle.tan();
            let outline = [
                (x0, thick - 0.14),
                (x1, thick - 0.14),
                (x1, roof(x1)),
                (x0, roof(x0)),
            ];
            let reach = depth * (0.12 + 0.31 * v);
            if let Ok(mut web) = make_extrude_2d(&outline, -reach, reach, 60) {
                web.rotate_deg(90., 0., 0.);
                apply(part, &web, BoolOp::Union, "arm_web");
            }
        }
        2 => {
            // Two recessed, sloping lintels behind the exterior port gauge faces.
            let w = lerp(26., 62., a);
            let h = lerp(14., 44., d);
            let wt = wall.clamp(0.45, 5.5);
            let pw = lerp(4., ((w - 2. * wt) * 0.82).max(5.), (c - 0.15) / 0.85);
            let ph = (h * lerp(0.28, 0.52, d)).max(4.).min(h - 2.2 * wt).max(2.5);
            let z = -0.08 * h + ph * 0.5;
            let half = pw * (0.45 + 0.049 * v);
            let rise = (bb.max.z - z) * (0.20 + 0.65 * u);
            for sign in [-1., 1.] {
                let outer = bb.max.y - wt * (0.09 + 0.12 * t);
                let inner = bb.max.y - wt - 0.1;
                let profile = [
                    (sign * outer, z - 0.03),
                    (sign * inner, z - 0.03),
                    (sign * inner, z + rise),
                    (sign * outer, z + rise * (0.02 + 0.12 * q)),
                ];
                if let Ok(mut wedge) = make_extrude_2d(&profile, -half, half, 60) {
                    // (profile.y, profile.z, extrusion.x) -> model (x,y,z)
                    wedge.rotate_deg(90., 0., 0.);
                    wedge.rotate_deg(0., 0., 90.);
                    apply(part, &wedge, BoolOp::Difference, "pitched_lintel");
                }
            }
        }
        3 if variant & 1 == 0 => {
            // A ribbed crossbar keeps the original front/back beams, clear span and feet.
            let span = lerp(6., 44., c);
            let depth = lerp(14., 34., a);
            let thick = wall.clamp(0.5, 8.5);
            for side in [-1., 1.] {
                let mut slot = make_box(
                    span * (0.62 + 0.34 * u),
                    depth * (0.12 + 0.17 * v),
                    thick + 0.3,
                    60,
                );
                slot.translate(Vec3::new(
                    0.,
                    side * depth * (0.20 + 0.04 * t),
                    bb.max.z - 0.5 * thick,
                ));
                apply(part, &slot, BoolOp::Difference, "crossbar_web");
            }
        }
        3 => {
            // Upper-shell lightening windows in two non-locating end bands.
            // Keep both end rings, the central cylinder and the bed-contact strip.
            let length = bb.max.y - bb.min.y;
            let radius = lerp(11., 29., a);
            for side in [-1., 1.] {
                let mut window =
                    make_box(2.1 * radius, length * (0.08 + 0.09 * u), 2. * radius, 60);
                window.translate(Vec3::new(
                    0.,
                    side * length * (0.34 + 0.025 * t),
                    radius * (0.93 + 0.63 * v),
                ));
                apply(part, &window, BoolOp::Difference, "sleeve_window");
            }
        }
        5 => {
            // Redistribute the flare over its height, with fixed rim and base lands.
            let scale = lerp(0.55, 1.18, a);
            let base = lerp(22., 4.2, c) * scale;
            let rim = lerp(7., 34., c) * scale;
            let h = lerp(14., 48., d);
            let z0 = h * (0.015 + 0.06 * q);
            let z1 = h * (0.92 + 0.06 * t);
            let f = 0.35 + 0.3 * v;
            let mid = lerp(base, rim, (f + 0.3 * (u - 0.5)).clamp(0.05, 0.95));
            if let Ok(shape) = make_revolve(
                &[
                    (0., 0.),
                    (base, 0.),
                    (base, z0),
                    (mid, lerp(z0, z1, f)),
                    (rim, z1),
                    (rim, h),
                    (0., h),
                ],
                22,
                60,
            ) {
                *part = shape;
            }
        }
        6 => {
            // Permanent tapered pedestal connects the floating tower to its base.
            // It stays under the original tower footprint and preserves both mating lands.
            let w = lerp(24., 56., a);
            let depth = lerp(22., 48., a);
            let base = wall.clamp(0.65, 16.);
            let gap = lerp(1.2, 14., (c - 0.42) / 0.58);
            let radius = lerp(4.5, 12., b);
            let ox = if variant & 1 == 0 {
                0.16 * w
            } else {
                -0.16 * w
            };
            let oy = if variant & 2 == 0 {
                0.12 * depth
            } else {
                -0.12 * depth
            };
            let mut foot = make_cone(
                radius * (0.55 + 0.45 * u),
                radius * (0.88 + 0.12 * v),
                gap + 0.24,
                18,
                60,
            );
            foot.translate(Vec3::new(ox, oy, base + 0.5 * gap));
            apply(part, &foot, BoolOp::Union, "tower_pedestal");
        }
        _ => {}
    }
}
