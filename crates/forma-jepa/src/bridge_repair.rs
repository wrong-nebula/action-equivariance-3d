//! Localized span edits for the seated, fixed-orientation Experiment 13 families.
use super::*;

#[derive(Clone, Copy, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(super) enum BridgeEdit {
    #[default]
    None,
    Collar,
    BoreRoof,
    CollarAndBore,
    PortLintels,
    Crossbar,
    ShortCrown,
    EdgeArch,
    SteepArch,
    StockCrossbar,
    RaisedCrossbar,
}

impl BridgeEdit {
    pub(super) fn collar(self) -> bool {
        matches!(self, Self::Collar | Self::CollarAndBore)
    }
    pub(super) fn bore(self) -> bool {
        matches!(self, Self::BoreRoof | Self::CollarAndBore)
    }
}

// The single revolved exterior joins boss and collar along a slope. The lower
// cylindrical locating land and a cylindrical crown at the top remain intact.
pub(super) fn crowned_boss(
    br: f64,
    bh: f64,
    lip: f64,
    plate_depth: f64,
    controls: [f64; 4],
) -> PolyMesh {
    let [u, v, q, _] = controls;
    // If the collar sets a y envelope face, keep its entire outside diameter.
    let full_y = lip * (80.0_f64.to_radians()).sin();
    let crown = if full_y > plate_depth * 0.5 {
        lip
    } else {
        lerp(br, lip, 0.16 + 0.84 * q)
    };
    let z0 = -bh / 2.;
    let z1 = bh / 2.;
    let start = z0 + bh * (0.45 + 0.12 * v);
    let end = z1 - bh * (0.06 + 0.13 * u);
    make_revolve(
        &[
            (0., z0),
            (br, z0),
            (br, start),
            (crown, end),
            (crown, z1),
            (0., z1),
        ],
        18,
        4,
    )
    .unwrap_or_else(|_| make_cylinder(br, bh, 18, 4))
}

// Pitch from both sides of the actual intersection between the bore and boss.
// Cut the boss before joining the plate so the original bore and mounting faces survive.
pub(super) fn vault_bore(
    boss: &mut PolyMesh,
    radius: f64,
    offset: f64,
    br: f64,
    bh: f64,
    plate: f64,
    controls: [f64; 4],
) {
    let [u, v, _, t] = controls;
    let base_z = 0.5 * plate - 0.15;
    let rise = bh * (0.16 + 0.23 * t);
    let pocket = |r: f64, x: f64, tip: f64| {
        let overlap = 0.04;
        let mut cone = make_cone(
            r + (r - tip) * overlap / rise + 0.006,
            tip,
            rise + overlap,
            18,
            70,
        );
        cone.translate(Vec3::new(x, 0., base_z + 0.5 * (rise - overlap)));
        cone
    };
    let bore = pocket(radius, offset, radius * (0.015 + 0.18 * u));
    let shell = pocket(br, 0., br * (0.10 + 0.20 * v));
    if let Ok(vault) = boolean_op(&bore, &shell, BoolOp::Intersect, Some("bore_vault"), 70) {
        if let Ok(cut) = boolean_op(boss, &vault, BoolOp::Difference, Some("bore_vault"), 71) {
            *boss = cut;
        }
    }
}

// Cut a complete jamb-to-jamb arch behind the original rectangular outer lands.
// Both ramp ends start at the spring line. No material intrudes into the clear opening.
pub(super) fn relieved_header(
    part: &mut PolyMesh,
    edit: BridgeEdit,
    p: [f64; 4],
    variant: u32,
    controls: [f64; 4],
) {
    let [a, b, c, d] = p;
    let [u, v, q, t] = controls;
    let wall = wall_thickness_from_p1(b);
    let (width, ceiling, rise, reach) = match edit {
        BridgeEdit::PortLintels => {
            let w = lerp(26., 62., a);
            let depth = lerp(22., 54., 0.85 * a + 0.15 * ((variant & 1) as f64));
            let h = lerp(14., 44., d);
            let wt = wall.clamp(0.45, 5.5).min(0.24 * w.min(depth));
            let ph = (h * lerp(0.28, 0.52, d)).max(4.).min(h - 2.2 * wt).max(2.5);
            let width = lerp(4., ((w - 2. * wt) * 0.82).max(5.), (c - 0.15) / 0.85);
            let roof = -0.08 * h + ph / 2.;
            (
                width,
                roof,
                (0.5 * h - roof) * (0.28 + 0.61 * u),
                0.5 * depth - (0.13 + 0.20 * t) * wt,
            )
        }
        BridgeEdit::Crossbar => {
            let h = lerp(16., 48., d);
            let thick = wall.clamp(0.5, 8.5).min(0.4 * h);
            (
                lerp(6., 44., c),
                h - thick,
                thick * (0.30 + 0.42 * u),
                lerp(14., 34., a) * (0.30 + 0.16 * t),
            )
        }
        _ => return,
    };
    // Faceted barrel vault with controlled shoulders and an offset crown.
    let x = width * 0.5;
    let shoulder = 0.40 + 0.38 * v;
    let outline = [
        (-x, ceiling - 0.04),
        (x, ceiling - 0.04),
        (x, ceiling),
        (shoulder * x, ceiling + rise * 0.61),
        ((q - 0.5) * 0.3 * x, ceiling + rise),
        (-shoulder * x, ceiling + rise * 0.61),
        (-x, ceiling),
    ];
    if let Ok(mut cutter) = make_extrude_2d(&outline, -reach, reach, 70) {
        cutter.rotate_deg(90., 0., 0.);
        if let Ok(cut) = boolean_op(part, &cutter, BoolOp::Difference, Some("span_vault"), 71) {
            *part = cut;
        }
    }
}
