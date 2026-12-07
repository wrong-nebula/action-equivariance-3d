# Relit, world-space materials for the bore experiments

The native `forma-jepa vision-rgb` command applies an optional appearance to the actual visible mesh surface. The same material field stays fixed to the plate when the camera moves. Bore and uncut-stock requests use the same camera, reference bounds, material and light calculation. An omitted appearance uses the original renderer. Its six bore and six stock reference images matched the SHA-256 digests captured from the executable before this change.

## Render controls

| Fixed-geometry check | Result |
|---|---|
| Same inputs, repeated native batch | Byte-identical for bored parts and stock |
| Zero texture strength, change pattern and seed | Byte-identical across all four patterns |
| Zero texture strength, reverse the directional light | 52.6 mean absolute RGB channel levels on foreground |
| Change only the material seed | 17.0–29.7 mean absolute foreground channel levels, identical silhouettes |
| Silhouette IoU, legacy vs. textured, across six bore and six stock views | 0.973–0.983 |
| Correlation at 512 corresponding world points observed from two cameras | 0.874–1.000 across the four materials |
| Same comparison, permuted point correspondence | -0.088 to 0.087 |

The correspondence check projected points on the same flat surface into two cameras and bilinearly sampled the red channel. The finest crosshatch varied most between views at 128 px. A separate native test used two opposing cameras on a solid box and verified the world location and outward normal of the closest intersecting surface.

A batch of 192 different candidate parts took 0.90–1.54 seconds in three runs on the shared machine, including process startup, boolean construction, CPU rendering and transfer of 9 MiB of RGB. Concurrent experiment jobs affect those wall-clock measurements.

## Shader

The opaque pass reuses Forma's native orthographic projection, face triangulation, backface culling, z-buffer, per-pixel coverage and depth-discontinuity shading. Each covered pixel identifies the nearest face. A ray–plane intersection recovers the world-space hit position. The material uses that position, a common base color and the surface's outward face normal. All faces use the same material law, including cut walls, cut bottoms and untreated stock. The shader receives no CAD edit parameters, face tags, topology or class labels.

A seed chooses an in-plane orientation and three phases. Coordinates combine world X, Y and Z, so patterns continue onto non-horizontal faces. Brushed and banded materials use directional periodic curves. Mottling combines non-aligned modulated waves. Crosshatching intersects two sets of narrow grooves. The albedo modulation is `1 + strength × pattern`. Irradiance is `ambient + (1 − ambient) × max(normal · light, 0)`. This is a directional diffuse/shading control with screen-space cavity shading. It models no cast shadows, specular lobe, or measured physical surface texture. The appearance branch omits the legacy renderer’s overdrawn feature-line strokes, accounting for slight silhouette differences at raster boundaries.

Per-row `appearance` fields are `texture` (0 brushed, 1 mottled, 2 banded, 3 crosshatched), `seed` (integer from zero to 2³⁰−1), `scale` (0.65–1.6), `strength` (0.16–0.48, or zero for the explicit flat control), `light` (unit world-space direction **toward** the light), and `ambient` (0.28–0.65). Upper and lower views share one appearance object and the ordinary per-row `finish` RGB color.

## Reproduce

```bash
cargo build --release --locked -p forma-jepa --bin forma-jepa
cargo test --release --locked -p forma-core --lib -p forma-jepa --bin forma-jepa
experiments/cleanjepa/.venv/bin/python experiments/cleanjepa/colab_scale_exp4/check_textured_renderer.py \
  --out experiments/cleanjepa/results/exp4_textured_renderer
```

[Appearance examples](appearance_controls.png) · [Complete control measurements and pre-change hashes](checks.json) · [Independent verification](../../colab_scale_exp4/check_textured_renderer.py) · [World-space raster pass](../../../../crates/forma-core/src/render/world_surfaces.rs) · [Bore material shader](../../../../crates/forma-jepa/src/shape_vision/textured.rs)
