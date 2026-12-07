//! Controlled views for the scaled CAD vision experiment.
use super::*;

mod textured;

#[derive(Clone, Copy)]
pub(super) struct CadView {
    pub direction: Vec3,
    pub bare_finish: Option<[f32; 3]>,
}

impl CadView {
    pub const ORIGINAL: Self = Self {
        direction: CAD3D_CAM_DIR,
        bare_finish: None,
    };

    pub fn episode(seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        if rng.uniform(0., 1.) < 0.25 {
            return Self::ORIGINAL;
        }
        let az = rng.uniform(-PI, PI);
        let el = rng.uniform(28., 70.).to_radians();
        let gray = rng.uniform(0.45, 0.85) as f32;
        Self {
            direction: Vec3::new(az.cos() * el.cos(), az.sin() * el.cos(), -el.sin()),
            bare_finish: Some([gray; 3]),
        }
    }

    pub fn render(
        self,
        mut part: PolyMesh,
        backing: &PolyMesh,
        size: usize,
    ) -> Result<Vec<u8>, String> {
        let scene = if let Some([r, g, b]) = self.bare_finish {
            part.assign_material(mat_rgb("uniform_finish", r, g, b), None);
            part
        } else {
            let mut scene = backing.clone();
            scene.append_mesh(&part);
            scene
        };
        render_camera_rgb(&scene, size, self.direction, Vec3::Z, Some(CAD3D_BOUNDS))
    }
}

fn camera_direction([azimuth, elevation]: [f64; 2]) -> Vec3 {
    let (az, el) = (azimuth.to_radians(), elevation.to_radians());
    Vec3::new(az.cos() * el.cos(), az.sin() * el.cos(), -el.sin())
}

#[derive(Deserialize)]
struct SingleBoreView {
    state: [f64; 4],
    camera: [f64; 2],
    finish: [f32; 3],
    appearance: Option<textured::Appearance>,
}

/// Stream only RGB for the two-view experiments, including uncut stock references.
pub(super) fn rgb_batch(stock: bool) -> Result<(), String> {
    let requests: Vec<SingleBoreView> =
        serde_json::from_reader(io::stdin().lock()).map_err(|e| e.to_string())?;
    let assets = Cad3dAssets::new();
    let mut out = BufWriter::new(io::stdout().lock());
    for row in requests {
        if !row.finish.iter().all(|c| (0.0..=1.0).contains(c))
            || !(-90.0..=90.0).contains(&row.camera[1])
            || Cad3dAssets::clamp_state(&row.state) != row.state
        {
            return Err("invalid bore state, finish, or camera elevation".into());
        }
        let part = if stock {
            assets.plate.clone()
        } else {
            assets.build_part(row.state)?
        };
        let view = CadView {
            direction: camera_direction(row.camera),
            bare_finish: Some(row.finish),
        };
        let rgb = match row.appearance {
            Some(appearance) => appearance.render(&part, view.direction, row.finish)?,
            None => view.render(part, &assets.backing, 128)?,
        };
        out.write_all(&rgb)
            .map_err(|e| e.to_string())?;
    }
    out.flush().map_err(|e| e.to_string())
}

#[derive(Deserialize)]
struct PanelRow {
    state: [f64; 4],
    double_bore: bool,
    #[serde(default)]
    underside_bore: bool,
    camera: Option<[f64; 2]>,
    bare: bool,
}

/// Each request renders a fixed physical part, with CAD answers written to a
/// separate file. A second blind bore tests transfer to an unseen construction.
pub(super) fn panel(requests: &std::path::Path, out: &std::path::Path) -> Result<(), String> {
    let rows: Vec<PanelRow> =
        serde_json::from_slice(&fs::read(requests).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
    fs::create_dir_all(out).map_err(|e| e.to_string())?;
    let mut images = BufWriter::new(File::create(out.join("rgb.bin")).map_err(|e| e.to_string())?);
    let mut labels = Vec::with_capacity(rows.len());
    let assets = Cad3dAssets::new();
    for row in rows {
        if Cad3dAssets::clamp_state(&row.state) != row.state {
            return Err("CAD state is outside the supported edit range".into());
        }
        let [x, y, radius, depth] = row.state;
        let mut part = assets.build_part(row.state)?;
        if row.double_bore {
            // Reflect the center so that across the panel both bores are disjoint.
            if (2. * x).hypot(2. * y) <= radius + 0.17 {
                return Err("overlapping challenge bores".into());
            }
            let top = 0.44;
            let bottom = 0.32 - 0.38;
            let mut tool = make_cylinder(0.17, top - bottom, 24, 33);
            tool.translate(Vec3::new(-x, -y, 0.5 * (top + bottom)));
            part = boolean_op(&part, &tool, BoolOp::Difference, Some("second_bore"), 34)?;
        }
        if row.underside_bore {
            part.rotate_deg(180., 0., 0.);
        }
        let inv = MeshInvariants::compute(&part);
        let through = usize::from(depth >= CAD3D_PLATE_Z);
        if !inv.watertight || inv.non_manifold_edges != 0 || inv.genus as usize != through {
            return Err(format!("invalid geometry for {:?}", row.state));
        }
        let edge = (0.5 * CAD3D_PLATE_X - x.abs()).min(0.5 * CAD3D_PLATE_Y - y.abs()) - radius;
        labels.push([
            radius,
            edge,
            inv.volume,
            section_z(&part, 0.).area,
            through as f64,
        ]);
        let direction = row.camera.map(camera_direction).unwrap_or(CAD3D_CAM_DIR);
        let view = CadView {
            direction,
            bare_finish: row.bare.then_some([0.62; 3]),
        };
        images
            .write_all(&view.render(part, &assets.backing, 128)?)
            .map_err(|e| e.to_string())?;
    }
    images.flush().map_err(|e| e.to_string())?;
    fs::write(
        out.join("labels.json"),
        serde_json::to_vec(&labels).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())
}
