//! Experiments 14–16. Form a faceted arch in an opening and measure the
//! horizontal underside sections and full-depth rectangular passage.
use super::*;

struct Opening {
    width: f64,
    floor: f64,
    roof: f64,
    stock: f64,
    depth: f64,
    wall: f64,
    enclosure: bool,
}

impl Opening {
    fn new(family: usize, variant: u32, p: [f64; 4]) -> Option<Self> {
        let [a, b, c, d] = p;
        let wall = wall_thickness_from_p1(b);
        match family {
            2 if c > 0.15 => {
                let w = lerp(26., 62., a);
                let depth = lerp(22., 54., 0.85 * a + 0.15 * ((variant & 1) as f64));
                let h = lerp(14., 44., d);
                let wall = wall.clamp(0.45, 5.5).min(0.24 * w.min(depth));
                let ph = (h * lerp(0.28, 0.52, d))
                    .max(4.)
                    .min(h - 2.2 * wall)
                    .max(2.5);
                let roof = 0.42 * h + 0.5 * ph;
                Some(Self {
                    width: lerp(4., ((w - 2. * wall) * 0.82).max(5.), (c - 0.15) / 0.85),
                    floor: roof - ph,
                    roof,
                    stock: h - roof,
                    depth,
                    wall,
                    enclosure: true,
                })
            }
            3 if variant & 1 == 0 => {
                let h = lerp(16., 48., d);
                let stock = wall.clamp(0.50, 8.5).min(0.4 * h);
                Some(Self {
                    width: lerp(6., 44., c),
                    floor: 0.,
                    roof: h - stock,
                    stock,
                    depth: lerp(14., 34., a),
                    wall: 0.,
                    enclosure: false,
                })
            }
            _ => None,
        }
    }
}

// The raised beam follows the arch on both surfaces. Thickness is measured
// vertically at the crown. The feet and jambs keep the imported dimensions.
fn raised_dimensions(controls: [f64; 4]) -> (f64, f64) {
    (7.0 + 11.0 * controls[0], 1.6 + 2.0 * controls[3])
}

pub(super) fn crossbar_top_growth(p: [f64; 4], controls: [f64; 4]) -> f64 {
    let (rise, thickness) = raised_dimensions(controls);
    rise + thickness
        - wall_thickness_from_p1(p[1])
            .clamp(0.50, 8.5)
            .min(0.4 * lerp(16., 48., p[3]))
}

fn crossbar(o: &Opening, p: [f64; 4], controls: [f64; 4], mode: BridgeEdit) -> Option<PolyMesh> {
    let [u, v, q, _] = controls;
    let half = o.width * 0.5;
    let outer = half + lerp(4.5, 11.5, p[0]);
    let cap = half * (0.22 + 0.26 * v);
    let offset = (q - 0.5) * (half - cap) * 0.22;
    let (left, right) = (offset - cap, offset + cap);
    let raised = mode == BridgeEdit::RaisedCrossbar;
    let (rise, thickness) = if raised {
        raised_dimensions(controls)
    } else {
        let rise = o.stock * (0.02 + 0.14 * u);
        (rise, o.stock - rise)
    };
    let crown = o.roof + rise;
    let top = crown + thickness;
    let mut outline = vec![
        (-outer, 0.),
        (-half, 0.),
        (-half, o.roof),
        (left, crown),
        (right, crown),
        (half, o.roof),
        (half, 0.),
        (outer, 0.),
    ];
    if raised {
        let spring_top = o.roof + thickness;
        outline.extend([
            (outer, spring_top),
            (half, spring_top),
            (right, top),
            (left, top),
            (-half, spring_top),
            (-outer, spring_top),
        ]);
    } else {
        outline.extend([(outer, top), (-outer, top)]);
    }
    let mut beam = make_extrude_2d(&outline, -0.5 * o.depth, 0.5 * o.depth, 74).ok()?;
    beam.rotate_deg(90., 0., 0.);
    Some(beam)
}

pub(super) fn edit(
    part: &mut PolyMesh,
    family: usize,
    variant: u32,
    p: [f64; 4],
    controls: [f64; 4],
    mode: BridgeEdit,
) {
    let Some(o) = Opening::new(family, variant, p) else {
        return;
    };
    if !o.enclosure && matches!(mode, BridgeEdit::StockCrossbar | BridgeEdit::RaisedCrossbar) {
        if let Some(beam) = crossbar(&o, p, controls, mode) {
            *part = beam;
        }
        return;
    }
    let [u, v, q, t] = controls;
    // The cutter is defined in unseated coordinates. Its sides stay on the
    // existing jambs. No part of the edit adds stock to the swept opening.
    let roof = part.aabb().min.z + o.roof;
    let steep = mode == BridgeEdit::SteepArch;
    let rise = if steep {
        (o.stock - 0.82).max(0.) * (0.90 + 0.10 * u)
    } else {
        o.stock
            * if o.enclosure {
                0.37 + 0.51 * u
            } else {
                0.22 + 0.33 * u
            }
    };
    let half = 0.5 * o.width;
    let cap = if steep {
        0.5 * lerp(12.0, 21.5, v).min(o.width * 0.70)
    } else {
        half * (0.19 + 0.26 * v)
    };
    let offset = (q - 0.5) * (half - cap) * 0.36;
    let left = offset - cap;
    let right = offset + cap;
    let land = if o.enclosure {
        o.wall * (0.14 + 0.22 * t)
    } else {
        o.depth * (0.045 + 0.11 * t)
    };
    let reach = if steep || mode == BridgeEdit::EdgeArch {
        // Carry the arch through both exterior faces. Overtravel avoids
        // coplanar cutter caps on the faces of the enclosure or crossbar.
        0.5 * o.depth + 0.5
    } else {
        0.5 * o.depth - land
    };
    // Two sloping stages on each abutment. At the final layer only the flat
    // crown remains to bridge.
    let lower = 0.35 + 0.20 * t;
    let outline = [
        (-half, roof - 0.03),
        (half, roof - 0.03),
        (half, roof),
        (half + (right - half) * lower, roof + rise * 0.65),
        (right, roof + rise),
        (left, roof + rise),
        (-half + (left + half) * lower, roof + rise * 0.65),
        (-half, roof),
    ];
    // A short toe at each jamb leaves a steeper straight flank within the
    // existing headroom. The original clear rectangle extends beneath it.
    let toe = (0.15 + 3.35 * t).min(0.12 * o.width);
    let steep_outline = [
        (-half + toe, roof - 0.03),
        (half - toe, roof - 0.03),
        (half - toe, roof),
        (right, roof + rise),
        (left, roof + rise),
        (-half + toe, roof),
    ];
    let profile: &[(f64, f64)] = if steep { &steep_outline } else { &outline };
    if let Ok(mut cutter) = make_extrude_2d(profile, -reach, reach, 72) {
        cutter.rotate_deg(90., 0., 0.);
        if let Ok(cut) = boolean_op(part, &cutter, BoolOp::Difference, Some("header_crown"), 73) {
            *part = cut;
        }
    }
}

// Clip each triangle against the x/z clearance rectangle. It extends through
// and beyond the entire part in y. An exterior-to-exterior slide therefore
// tests both ports (or the complete gantry underpass) without sparse y probes.
fn crosses_clearance(part: &PolyMesh, o: &Opening) -> bool {
    let tol = 0.001;
    let limits = [
        (0, -o.width * 0.5 + tol, 1.),
        (0, o.width * 0.5 - tol, -1.),
        (1, o.floor + tol, 1.),
        (1, o.roof - tol, -1.),
    ];
    for f in 0..part.faces.len() {
        for tri in part.triangulate_face(f) {
            let mut poly: Vec<_> = tri
                .iter()
                .map(|&vi| {
                    let v = part.verts[vi];
                    [v.x, v.z]
                })
                .collect();
            for (axis, edge, sign) in limits {
                if poly.is_empty() {
                    break;
                }
                let mut clipped = Vec::new();
                let mut a = poly[poly.len() - 1];
                for &b in &poly {
                    let da = (a[axis] - edge) * sign;
                    let db = (b[axis] - edge) * sign;
                    if (da >= 0.) != (db >= 0.) {
                        let f = da / (da - db);
                        clipped.push([a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])]);
                    }
                    if db >= 0. {
                        clipped.push(b);
                    }
                    a = b;
                }
                poly = clipped;
            }
            if !poly.is_empty() {
                return true;
            }
        }
    }
    false
}

pub(super) fn intrusion(part: &PolyMesh, family: usize, variant: u32, p: [f64; 4]) -> bool {
    Opening::new(family, variant, p).is_some_and(|o| crosses_clearance(part, &o))
}

// Intersect downward-facing, level roof facets with a section at fixed y.
// Join coplanar intervals so triangle boundaries cannot make a span shorter.
fn horizontal_runs(part: &PolyMesh, o: &Opening, y: f64) -> Vec<[f64; 3]> {
    let mut runs = Vec::new();
    for fi in 0..part.faces.len() {
        if part.face_normal(fi).z > -0.999999 {
            continue;
        }
        let z = part.face_centroid(fi).z;
        if z < o.roof - 0.001 {
            continue;
        }
        for tri in part.triangulate_face(fi) {
            let mut xs = Vec::new();
            for (a, b) in [(0, 1), (1, 2), (2, 0)] {
                let a = part.verts[tri[a]];
                let b = part.verts[tri[b]];
                if (a.y > y) != (b.y > y) {
                    xs.push(a.x + (b.x - a.x) * (y - a.y) / (b.y - a.y));
                }
            }
            if xs.len() == 2 {
                let x0 = xs[0].min(xs[1]).max(-o.width * 0.5);
                let x1 = xs[0].max(xs[1]).min(o.width * 0.5);
                if x1 - x0 > 1e-7 {
                    runs.push([z, x0, x1]);
                }
            }
        }
    }
    // Quantize only the sort key for a plane, not the measured endpoints.
    runs.sort_by(|a, b| {
        ((a[0] * 1e6).round() as i64)
            .cmp(&((b[0] * 1e6).round() as i64))
            .then_with(|| a[1].total_cmp(&b[1]))
    });
    let mut merged: Vec<[f64; 3]> = Vec::new();
    for run in runs {
        if let Some(last) = merged.last_mut() {
            if (last[0] - run[0]).abs() < 1e-6 && run[1] <= last[2] + 1e-6 {
                last[2] = last[2].max(run[2]);
                continue;
            }
        }
        merged.push(run);
    }
    merged
}

pub(super) fn sections(
    part: &PolyMesh,
    family: usize,
    variant: u32,
    p: [f64; 4],
) -> Option<serde_json::Value> {
    let o = Opening::new(family, variant, p)?;
    let mid = if o.enclosure {
        0.5 * (o.depth - o.wall)
    } else {
        0.
    };
    let land = 0.5 * o.depth
        - if o.enclosure {
            0.073 * o.wall
        } else {
            0.0065 * o.depth
        };
    let sections: Vec<_> = [
        ("front_land", -land),
        ("front_inner", -mid),
        ("back_inner", mid),
        ("back_land", land),
    ]
    .into_iter()
    .map(|(name, y)| {
        serde_json::json!({
            "section": name,
            "y_mm": y,
            "z_xmin_xmax_mm": horizontal_runs(part, &o, y),
        })
    })
    .collect();
    Some(
        serde_json::json!({"swept_width_mm":o.width,"swept_height_mm":o.roof-o.floor,
        "intrusion":crosses_clearance(part,&o),"sections":sections}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_a_post_between_the_gauge_sections() {
        let opening = Opening::new(3, 0, [0.5; 4]).unwrap();
        let mut post = make_box(0.4, 0.3, 2.0, 1);
        post.translate(Vec3::new(0.0, opening.depth * 0.31, opening.roof - 0.9));
        assert!(crosses_clearance(&post, &opening));
        post.translate(Vec3::new(0.0, 0.0, 2.0));
        assert!(!crosses_clearance(&post, &opening));
    }

    #[test]
    fn edge_arch_shortens_both_mouths_above_the_clear_rectangle() {
        let p = [0.5; 4];
        for family in [2, 3] {
            let opening = Opening::new(family, 0, p).unwrap();
            let part = build_part_with_local_edits(
                family,
                0,
                p,
                PALETTE[0],
                false,
                [0.5; 4],
                false,
                BridgeEdit::EdgeArch,
            );
            assert!(!crosses_clearance(&part, &opening));
            for sign in [-1., 1.] {
                let y = sign * (opening.depth * 0.5 - 1e-5);
                let runs = horizontal_runs(&part, &opening, y);
                assert_eq!(runs.len(), 1);
                let [z, left, right] = runs[0];
                assert!(z > opening.roof);
                assert!((right - left - 0.32 * opening.width).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn both_gantry_profiles_preserve_clearance_and_add_crown_stock_over_the_edge_arch() {
        let p = [0.79921, 0.07684, 0.89028, 0.88023];
        let o = Opening::new(3, 6, p).unwrap();
        for x in [[0.01; 4], [0.5; 4], [1.; 4]] {
            let mesh =
                |mode| build_part_with_local_edits(3, 6, p, PALETTE[0], false, x, false, mode);
            let crown_stock = |part: &PolyMesh| {
                let runs = horizontal_runs(part, &o, 0.);
                let crown = runs.iter().map(|r| r[0]).max_by(f64::total_cmp).unwrap();
                part.aabb().max.z - crown
            };
            let edge = mesh(BridgeEdit::EdgeArch);
            for mode in [BridgeEdit::StockCrossbar, BridgeEdit::RaisedCrossbar] {
                let beam = mesh(mode);
                assert!(!crosses_clearance(&beam, &o));
                assert!(crown_stock(&beam) > crown_stock(&edge));
                let a = edge.aabb();
                let b = beam.aabb();
                assert!((a.min - b.min).len() < 1e-6);
                assert!((a.max.x - b.max.x).abs() < 1e-6 && (a.max.y - b.max.y).abs() < 1e-6);
                let growth = if mode == BridgeEdit::RaisedCrossbar {
                    assert!(crown_stock(&beam) > o.stock);
                    crossbar_top_growth(p, x)
                } else {
                    0.
                };
                assert!((b.max.z - a.max.z - growth).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn shorter_inner_crown_retains_crossbar_clearance_and_edge_spans() {
        let p = [0.5; 4];
        let opening = Opening::new(3, 0, p).unwrap();
        let part = build_part_with_local_edits(
            3,
            0,
            p,
            PALETTE[0],
            false,
            [0.5; 4],
            false,
            BridgeEdit::ShortCrown,
        );
        assert!(!crosses_clearance(&part, &opening));
        for (y, expected) in [
            (0.0, 0.32 * opening.width),
            (0.495 * opening.depth, opening.width),
        ] {
            let sections = horizontal_runs(&part, &opening, y);
            assert_eq!(sections.len(), 1);
            assert!((sections[0][2] - sections[0][1] - expected).abs() < 1e-6);
        }
    }
}
