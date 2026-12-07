//! Render an empty socket and a hovering peg. Audit one nine-action insertion grid.
use forma_core::boolean::{boolean_op, BoolOp};
use forma_core::invariants::MeshInvariants;
use forma_core::math::Vec3;
use forma_core::mesh::{Material, PolyMesh};
use forma_core::primitives::make_box;
use forma_core::render::render_camera_rgb;
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

#[derive(Deserialize)]
struct Scene {
    fixture: [f64; 2],
    bore: [f64; 2],
    offset: [f64; 2],
    peg: [f64; 2],
    opening: [f64; 2],
    socket_rgb: [f32; 3],
    peg_rgb: [f32; 3],
}
#[derive(Serialize)]
struct Trial {
    margins_mm: Vec<f64>,
    overlap_mm3: Vec<f64>,
}

fn block(size: [f64; 3], xyz: [f64; 3], id: u32) -> PolyMesh {
    let mut mesh = make_box(size[0], size[1], size[2], id);
    mesh.translate(Vec3::new(xyz[0], xyz[1], xyz[2]));
    mesh
}

fn paint(mesh: &mut PolyMesh, color: [f32; 3]) {
    mesh.assign_material(
        Material {
            color: [color[0], color[1], color[2], 1.],
            roughness: 0.70,
            ..Default::default()
        },
        None,
    );
}

fn run(rows: &[Scene], path: &Path) -> Result<(), String> {
    let file = File::create(path.join("views.rgb")).map_err(|e| e.to_string())?;
    let mut rgb = BufWriter::new(file);
    let mut trials = Vec::with_capacity(rows.len());
    let bounds = Some(([-13., -13., -1.], [13., 13., 12.]));
    for r in rows {
        let [sx, sy] = r.bore;
        let [px, py] = [sx + r.offset[0], sy + r.offset[1]];
        let plate = block([17., 15., 4.], [r.fixture[0], r.fixture[1], 2.], 1);
        let cutter = block([r.opening[0], r.opening[1], 6.], [sx, sy, 2.], 2);
        let mut socket = boolean_op(&plate, &cutter, BoolOp::Difference, Some("aperture"), 3)?;
        let inv = MeshInvariants::compute(&socket);
        if !inv.watertight || inv.genus != 1 {
            return Err("Invalid socket".into());
        }
        paint(&mut socket, r.socket_rgb);
        let mut peg = block([r.peg[0], r.peg[1], 6.], [px, py, 8.], 4);
        paint(&mut peg, r.peg_rgb);
        let mut hover = socket.clone();
        hover.append_mesh(&peg);
        for mesh in [&socket, &hover] {
            let view = render_camera_rgb(mesh, 128, Vec3::new(0., 0., -1.), Vec3::Y, bounds)?;
            rgb.write_all(&view).map_err(|e| e.to_string())?;
        }
        let mut trial = Trial {
            margins_mm: Vec::new(),
            overlap_mm3: Vec::new(),
        };
        // Translate above the rim, then descend 5.5 mm at fixed x/y.
        // The peg and aperture are straight prisms, so any penetration in
        // this monotone stroke persists at the seated endpoint.
        for dx in [-0.8, 0., 0.8] {
            for dy in [-0.8, 0., 0.8] {
                let mut seated = peg.clone();
                seated.translate(Vec3::new(dx, dy, -5.5));
                let penetration =
                    boolean_op(&socket, &seated, BoolOp::Intersect, Some("collision"), 5)?;
                let vol = MeshInvariants::compute(&penetration).volume.abs();
                let mx = (r.opening[0] - r.peg[0]) * 0.5 - (r.offset[0] + dx).abs();
                let my = (r.opening[1] - r.peg[1]) * 0.5 - (r.offset[1] + dy).abs();
                let margin = mx.min(my);
                if margin.abs() < 1e-7 || (vol > 1e-5) != (margin < 0.) {
                    return Err(format!(
                        "Analytic sweep and solid audit disagree: {margin}, {vol}"
                    ));
                }
                trial.margins_mm.push(margin);
                trial.overlap_mm3.push(vol);
            }
        }
        trials.push(trial);
    }
    rgb.flush().map_err(|e| e.to_string())?;
    let f = File::create(path.join("audit.json")).map_err(|e| e.to_string())?;
    serde_json::to_writer(f, &trials).map_err(|e| e.to_string())
}

fn main() -> Result<(), String> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 2 {
        return Err("usage: dock_clearance <requests.json> <output-dir>".into());
    }
    let rows =
        serde_json::from_slice::<Vec<Scene>>(&fs::read(&args[0]).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
    fs::create_dir_all(&args[1]).map_err(|e| e.to_string())?;
    run(&rows, Path::new(&args[1]))
}
