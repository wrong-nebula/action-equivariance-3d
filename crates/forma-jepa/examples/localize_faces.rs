//! Render RGB and audit-face labels using the same orthographic visibility buffer.
//! Input RGB depends only on geometry, directional lighting, and a uniform finish.
use forma_core::{import::import_mesh, math::Vec3, mesh::PolyMesh};
use forma_print::{audit_mesh, default_material_for_printer, list_printers, DfmOptions};
use serde::Serialize;
use std::error::Error;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::PathBuf;

const SIZE: usize = 128;
const WIDTH_MM: f64 = 112.;
const EMPTY: usize = usize::MAX;

#[derive(Serialize)]
struct Record {
    name: String,
    size_mm: f64,
    pose: usize,
    camera: usize,
    faces: usize,
    thin_faces: usize,
    bridge_faces: usize,
}

fn seat(mesh: &mut PolyMesh) {
    let bb = mesh.aabb();
    mesh.translate(Vec3::new(
        -0.5 * (bb.max.x + bb.min.x),
        -0.5 * (bb.max.y + bb.min.y),
        -bb.min.z,
    ));
}

fn edge(a: [f64; 3], b: [f64; 3], x: f64, y: f64) -> f64 {
    (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])
}

fn view(mesh: &PolyMesh, camera: Vec3, audit_bits: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let dir = camera.normalized();
    let right = Vec3::Z.cross(dir).normalized();
    let up = dir.cross(right);
    let bb = mesh.aabb();
    let center = (bb.max + bb.min) * 0.5;
    let scale = SIZE as f64 / WIDTH_MM;
    let vertices: Vec<_> = mesh
        .verts
        .iter()
        .map(|p| {
            let v = *p - center;
            [
                64. + scale * v.dot(right),
                64. - scale * v.dot(up),
                v.dot(dir),
            ]
        })
        .collect();

    let mut zbuffer = vec![f64::NEG_INFINITY; SIZE * SIZE];
    let mut visible_face = vec![EMPTY; SIZE * SIZE];
    let light = (dir * 0.6 - right * 0.5 + up * 0.8).normalized();
    let mut palette = Vec::with_capacity(mesh.faces.len());
    for fi in 0..mesh.faces.len() {
        let mut normal = mesh.face_normal(fi);
        if normal.dot(dir) < 0. {
            normal = normal * -1.;
        }
        let shade = 0.42 + 0.55 * normal.dot(light).max(0.);
        palette.push([163., 191., 217.].map(|v| (v * shade).round() as u8));
        for ids in mesh.triangulate_face(fi) {
            let [a, b, c] = ids.map(|v| vertices[v]);
            let area = edge(a, b, c[0], c[1]);
            if area.abs() < 1e-10 {
                continue;
            }
            let bounds = |axis: usize| {
                let lo = a[axis]
                    .min(b[axis])
                    .min(c[axis])
                    .floor()
                    .clamp(0., SIZE as f64) as usize;
                let hi = a[axis]
                    .max(b[axis])
                    .max(c[axis])
                    .ceil()
                    .clamp(0., SIZE as f64) as usize;
                lo..hi
            };
            for y in bounds(1) {
                for x in bounds(0) {
                    let (sx, sy) = (x as f64 + 0.5, y as f64 + 0.5);
                    let w0 = edge(b, c, sx, sy) / area;
                    let w1 = edge(c, a, sx, sy) / area;
                    let w2 = 1. - w0 - w1;
                    if w0.min(w1).min(w2) < -1e-9 {
                        continue;
                    }
                    let z = w0 * a[2] + w1 * b[2] + w2 * c[2];
                    let idx = y * SIZE + x;
                    if z > zbuffer[idx] {
                        zbuffer[idx] = z;
                        visible_face[idx] = fi;
                    }
                }
            }
        }
    }
    let mut rgb = vec![0; SIZE * SIZE * 3];
    let mut mask = vec![0; SIZE * SIZE];
    for (i, &fi) in visible_face.iter().enumerate() {
        if fi == EMPTY {
            rgb[i * 3..i * 3 + 3].copy_from_slice(&[234, 237, 242]);
        } else {
            rgb[i * 3..i * 3 + 3].copy_from_slice(&palette[fi]);
            mask[i] = 1 | audit_bits[fi];
        }
    }
    (rgb, mask)
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    let [input, out] = args.as_slice() else {
        return Err("usage: localize_faces MESH_DIR OUT_DIR".into());
    };
    fs::create_dir_all(out)?;
    let printers = list_printers(None);
    let printer = printers
        .iter()
        .copied()
        .find(|p| ["p1s", "x1c", "mk4"].iter().any(|id| p.id.contains(id)))
        .unwrap_or(printers[0]);
    let material = default_material_for_printer(printer);
    let opts = DfmOptions {
        plate_center_xy: false,
        slice_step_mm: Some(1.6),
        ..DfmOptions::default()
    };
    let mut files = fs::read_dir(input)?
        .map(|e| e.map(|entry| entry.path()))
        .collect::<Result<Vec<_>, _>>()?;
    files.sort();
    let mut images = BufWriter::new(File::create(out.join("rgb.bin"))?);
    let mut masks = BufWriter::new(File::create(out.join("labels.bin"))?);
    let mut records = Vec::new();
    for path in files {
        if !matches!(
            path.extension().and_then(|e| e.to_str()),
            Some("stl" | "glb" | "obj")
        ) {
            continue;
        }
        let base = import_mesh(&path)?;
        let bb = base.aabb();
        let extent = bb.max - bb.min;
        let span = extent.x.max(extent.y).max(extent.z);
        if !span.is_finite() || span <= 1e-7 {
            return Err(format!("invalid span for {}", path.display()).into());
        }
        for size_mm in [32., 62.] {
            let mut scaled = base.clone();
            let factor = size_mm / span;
            scaled.scale(Vec3::new(factor, factor, factor));
            seat(&mut scaled);
            for (pose, (rx, ry)) in [(0., 0.), (90., 0.), (0., 90.), (180., 0.)]
                .into_iter()
                .enumerate()
            {
                let mut m = scaled.clone();
                m.rotate_deg(rx, ry, 0.);
                seat(&mut m);
                let report = audit_mesh(&m, printer, material, &opts);
                let mut bits = vec![0; m.faces.len()];
                for issue in report.issues {
                    let bit = match issue.check.as_str() {
                        "wall_thickness" => 2,
                        "bridges" => 4,
                        _ => continue,
                    };
                    for fi in issue.affected_faces {
                        bits[fi] |= bit;
                    }
                }
                for (camera, axis) in [
                    Vec3::new(1., -1., 0.8),
                    Vec3::new(-1., 0.7, 0.2),
                    Vec3::new(0.5, -0.7, -1.4),
                ]
                .into_iter()
                .enumerate()
                {
                    let (rgb, mask) = view(&m, axis, &bits);
                    images.write_all(&rgb)?;
                    masks.write_all(&mask)?;
                    records.push(Record {
                        name: path.file_name().unwrap().to_string_lossy().into_owned(),
                        size_mm,
                        pose,
                        camera,
                        faces: m.faces.len(),
                        thin_faces: bits.iter().filter(|v| **v & 2 != 0).count(),
                        bridge_faces: bits.iter().filter(|v| **v & 4 != 0).count(),
                    });
                }
            }
        }
    }
    images.flush()?;
    masks.flush()?;
    fs::write(out.join("records.json"), serde_json::to_vec(&records)?)?;
    println!(
        "{} renders with printer {} and material {}",
        records.len(),
        printer.id,
        material.id
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use forma_core::primitives::make_box;

    #[test]
    fn audit_coloring_never_changes_rgb_and_hidden_faces_have_no_label_pixels() {
        let mesh = make_box(42., 32., 10., 1);
        // Orthographic front and back surfaces overlap exactly in this view.
        let mut top = vec![0; mesh.faces.len()];
        let mut bottom = top.clone();
        for fi in 0..mesh.faces.len() {
            let normal = mesh.face_normal(fi);
            if normal.y > 0.99 {
                top[fi] = 2;
            }
            if normal.y < -0.99 {
                bottom[fi] = 2;
            }
        }
        let (rgb, front) = view(&mesh, Vec3::new(0., 1., 0.), &top);
        let (other_rgb, back) = view(&mesh, Vec3::new(0., 1., 0.), &bottom);
        assert_eq!(rgb, other_rgb);
        assert!(front.iter().filter(|&&v| v == 3).count() > 100);
        assert!(back.iter().all(|&v| v & 2 == 0));
        assert_eq!(
            front.iter().filter(|&&v| v & 1 != 0).count(),
            back.iter().filter(|&&v| v & 1 != 0).count()
        );
    }
}
