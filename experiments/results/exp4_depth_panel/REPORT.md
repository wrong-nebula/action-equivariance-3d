# Measuring blind-bore depth from two prescribed views

All 384 matched blind/through pairs on test and confirmation have a geometrically occluded blind floor in the first view and an exposed blind floor in the second. Neither camera has a ray through the open bore. The second image differs between siblings for every held-out pair. For 364/384 pairs the change reaches at least eight RGB levels on at least four pixels. This audit measures the evidence available to a depth estimator. It uses matched siblings and CAD geometry only after rendering.

| Split | Unique geometries | Paired image draws | First-view identical | Second-view identical | Second view with ≥4 strong pixels | Projected floor area, min / median / max (px²) |
|---|---:|---:|---:|---:|---:|---|
| Fit | 384 | 768 | 712 | 2 | 716 | 3.2 / 45.2 / 163.0 |
| Validation | 128 | 128 | 112 | 0 | 116 | 4.2 / 44.8 / 142.3 |
| Test | 192 | 192 | 186 | 0 | 179 | 4.5 / 43.8 / 109.2 |
| Confirmation | 192 | 192 | 187 | 0 | 185 | 6.9 / 62.0 / 162.7 |
| Reconstruction | 64 | 64 | 60 | 0 | 60 | 4.1 / 56.8 / 154.6 |

Each paired draw compares two separate native 128 × 128 RGB images from the same camera, one for each sibling. A strong pixel has a maximum absolute channel difference of at least eight on the 0–255 scale. No first-view pair on any split had four strong pixels. All nonidentical first-view comparisons in test and confirmation differed by at most one level. Sparse, larger rendering differences occurred on the other splits.

## How much of the floor is visible?

| Projected floor area | Strong comparisons, test | Strong comparisons, confirmation |
|---|---:|---:|
| Below 16 px² | 15/22 | 6/7 |
| 16 to below 64 px² | 119/125 | 88/94 |
| At least 64 px² | 45/45 | 91/91 |

The threshold was met on 95/96 comparisons in the shallowest blind-depth quartile (0.25–0.30), falling to 83/96 in the deepest quartile (0.40–0.45). Only five of the 384 test and confirmation pairs had less than eight square pixels of projected floor area, limiting conclusions about that extreme. Of the 15,664 strong pixels on those splits, 15,075 (96.2%) fall inside the projected floor and all fall within one pixel of its boundary or inside it. A measurable difference between siblings establishes observability under controlled comparison. A depth estimator receives one part at a time and must still interpret that difference across unfamiliar finishes and cameras.

## Geometry and acquisition

Each level plate has thickness 0.64 in native CAD units and a single 24-sided cylindrical cut. The physical target depth is the lesser of cutter travel and plate thickness. Blind depths range continuously from 0.25 to 0.45, radii from 0.295 to 0.355, and through-cutter travel from 0.70 to 0.86. Every through part has effective depth 0.64. The removed solid provides no measurement of cutter travel beyond the plate. Each split balances 16 radius-by-depth cells with continuous random variation within the cells. Geometry identities are disjoint across splits. Blind and through siblings share center, radius, cameras, finish, texture, and light. Fit has two independent appearance and camera draws per geometry.

The first camera elevation is 12.5–17.5° and the prescribed second elevation is 38–41°, both on the drilled side. Each held-out split has its own four camera rigs and four finishes. The rig, finish and four texture patterns are balanced and assigned independently of the geometry strata. The elevation exposes part of the blind floor while blocking direct visibility through the open bore. The generator calls the existing textured Forma renderer and keeps its native camera framing.

The audit intersects the 24-sided entry polygon with the projected blind-floor or exit polygon. It verifies the projected footprint against a second calculation in the plane of the plate, accounts for camera scale and counts pixel centers inside the polygon. Across all draws the minimum projected rim separation, measured in the plane of the stock, is 0.136 CAD units between entry and blind-floor rims in the first view (rounded) and 0.035 between entry and exit rims in the second. The fit split includes a geometrically visible floor that misses every pixel center. The native RGB measurements in the table include such sampling effects.

## Reproduction

From the worktree root, run `experiments/cleanjepa/.venv/bin/python experiments/cleanjepa/colab_scale_exp4/check_depth_bore_panel.py` with the native experiment binary available to the shared renderer. The audit writes one compact archive per split. In each archive `state` and `physical_depth` follow row order, blind then through. The `group`, `camera`, `geometry` and `observability` arrays follow matched-pair order. The view axis orders first, then second. Projected floor area is `geometry[:, 1, 1]`, and the number of strong pixels is `observability[:, 1, 1]`.

[Generator](../../colab_scale_exp4/depth_bore_panel.py) · [Audit code](../../colab_scale_exp4/check_depth_bore_panel.py) · [Full measurements by split and stratum](audit.json) · [Test](test_audit.npz) · [Confirmation](confirmation_audit.npz) · [Reconstruction](reconstruction_audit.npz)
