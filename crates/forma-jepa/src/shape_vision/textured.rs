//! Synthetic finishes fixed in a shared world-coordinate frame for all cameras and candidate parts.
use super::{Deserialize, PolyMesh, Rng, Vec3, CAD3D_BOUNDS};
use forma_core::render::render_world_surfaces_rgb;
use std::f64::consts::TAU;

#[derive(Deserialize)]
pub(super) struct Appearance {
    texture: u8,
    seed: u32,
    scale: f64,
    strength: f64,
    light: [f64; 3],
    ambient: f64,
}

impl Appearance {
    pub(super) fn render(
        &self,
        part: &PolyMesh,
        camera: Vec3,
        finish: [f32; 3],
    ) -> Result<Vec<u8>, String> {
        let light = Vec3::new(self.light[0], self.light[1], self.light[2]);
        if self.texture > 3
            || self.seed >= (1 << 30)
            || !(0.65..=1.6).contains(&self.scale)
            || (self.strength != 0.0 && !(0.16..=0.48).contains(&self.strength))
            || !(0.28..=0.65).contains(&self.ambient)
            || (light.len() - 1.0).abs() > 1e-3
        {
            return Err(
                "invalid texture, seed, scale, strength, ambient, or unit world light direction"
                    .into(),
            );
        }
        let light = light.normalized();
        let mut rng = Rng::new(self.seed.into());
        let angle = rng.uniform(0.0, TAU);
        let (s, c) = angle.sin_cos();
        let phase = [
            rng.uniform(0.0, TAU),
            rng.uniform(0.0, TAU),
            rng.uniform(0.0, TAU),
        ];
        render_world_surfaces_rgb(part, 128, camera, CAD3D_BOUNDS, |p, n| {
            let u = (c * p.x + s * p.y + 0.33 * p.z) * self.scale;
            let v = (-s * p.x + c * p.y - 0.41 * p.z) * self.scale;
            let w = (0.23 * p.x - 0.36 * p.y + p.z) * self.scale;
            let pattern = match self.texture {
                // Anisotropic fine striations with a slowly wandering centerline.
                0 => {
                    0.7 * (32.0 * v + phase[0] + 0.6 * (3.1 * u + phase[1]).sin()).sin()
                        + 0.3 * (47.0 * v + 1.7 * u + phase[2]).sin()
                }
                // Nested, non-aligned low-frequency lobes form a mottled field.
                1 => {
                    ((6.7 * u + phase[0] + (4.9 * v + phase[1]).sin()).sin()
                        + (7.9 * v + phase[2] + (5.3 * w + phase[0]).sin()).sin()
                        + (5.1 * (w + u - v) + phase[1]).sin())
                        / 3.0
                }
                2 => (9.0 * u + 2.0 * w + phase[0] + 0.65 * (3.0 * v + phase[1]).sin()).sin(),
                3 => {
                    1.0 - 2.0
                        * (20.0 * u + phase[0])
                            .cos()
                            .powi(6)
                            .max((22.0 * v + phase[1]).cos().powi(6))
                }
                _ => unreachable!(),
            };
            let albedo = 1.0 + self.strength * pattern;
            let lambert = self.ambient + (1.0 - self.ambient) * n.dot(light).max(0.0);
            finish.map(|f| {
                (255.0 * f64::from(f) * albedo * lambert)
                    .round()
                    .clamp(0., 255.) as u8
            })
        })
    }
}
