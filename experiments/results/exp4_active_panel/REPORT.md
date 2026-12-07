# Active camera benchmark · independent geometry and observation audit

The first camera cannot see a blind floor on any part. All four second cameras have a geometric route to the blind floor, and none has a route through the full stock. The four choices have the same elevation on each part, at azimuth offsets of +45°, +135°, +225° and +315° from the initial camera. Their visible radiometric evidence varies with the material, direction of the world light, camera and bore geometry.

| Panel | Matched pairs × appearances | First views byte-identical | First views with strong pixel change | Strong second views by action (+45°, +135°, +225°, +315°) | Any strong second view |
|---|---:|---:|---:|---|---:|
| Fit | 512 | 466 | 0 | 443, 447, 456, 461 | 512 |
| Validation | 96 | 90 | 0 | 85, 87, 84, 87 | 95 |
| Test | 192 | 179 | 0 | 177, 172, 179, 170 | 192 |
| Confirmation | 192 | 179 | 0 | 169, 173, 175, 178 | 192 |
| Reconstruction | 64 | 62 | 0 | 55, 59, 60, 56 | 64 |

A strong pixel change means at least four image pixels differ between blind and through siblings by eight or more 8-bit channel levels. Exact equality and geometric visibility are checked separately. The largest single first-view difference was 40 levels across the five panels.

## Does camera choice matter?

The audit uses both sibling images at every camera. The counterfactual utility of one view is the sum over pixels of the largest absolute RGB channel difference, less two levels per pixel, floored at zero. Higher utility indicates more total visible signal. This quantity is available as training supervision. At test time it is reserved for scoring choices after the fact. The oracle selects the best view per pair and shares ties equally. Uniform random choice uses the average over the four actions. The fixed camera was selected once by mean utility in the fit split.

| Panel | Fit-selected fixed utility | Random expected utility | Oracle utility | Oracle gains over random | Oracle action share (+45°, +135°, +225°, +315°) |
|---|---:|---:|---:|---:|---|
| Fit | 758.0 | 699.0 | 1438.3 | +105.8% | 23%, 24%, 27%, 25% |
| Validation | 821.9 | 732.8 | 1524.6 | +108.1% | 26%, 15%, 31%, 28% |
| Test | 783.9 | 741.9 | 1488.9 | +100.7% | 27%, 26%, 26%, 22% |
| Confirmation | 1135.7 | 1066.1 | 2206.1 | +106.9% | 21%, 27%, 24%, 28% |
| Reconstruction | 874.7 | 829.8 | 1712.8 | +106.4% | 16%, 31%, 31%, 22% |

The fit-selected action was index 2 (+225°). It attained oracle utility on 49/192 test pairs and 47/192 confirmation pairs. Utility measures pixel differences. A utility gain does not establish a classification or repair gain.

![Camera choices and corresponding RGB changes](camera_menu.png)

## Construction and leakage checks

Each group comprises one blind cut and one through cut with exactly matching center, radius, camera poses, base color, procedural texture seed/strength/scale, light and ambient term. The plane is 0.64 CAD units thick. Construction jointly chooses radius and blind depth so the first rays miss the floor, while the steeper second rays reach it. Positive conservative separations are guaranteed by the chosen continuous sampling ranges. The independent auditor also intersects the actual native 24-sided cutter rims under the projected ray displacements in every group and view.

Minimum measured separation from the blind floor across all first cameras was 0.1606 CAD units. The smallest second-view exit-rim gap was 0.0737; the smallest visible second-view blind-floor area was 0.006041 square CAD units. Actual RGB is checked at native 128 × 128 with the existing textured renderer.

The fit split has 256 independent geometries under two randomized camera/material draws. Validation has 96 new geometries. Test and confirmation have 192 each, and reconstruction has 64. Held-out panels have distinct calibrated camera rigs and finishes. Each held-out rig, color and texture-family combination appears equally often within its panel. The auditor checks geometry separation across splits, sibling nuisance equality, second-elevation equality and every action offset.

Reordering 24 inputs reproduced exactly the same per-image RGB in all five cameras. Changing only overtravel depth on 24 already-through parts produced a strong RGB change in 0/120 comparisons. This checks numerical variation when effective geometry stays fixed.

The camera selector may use the first image, initial calibrated pose and known candidate poses. Fit/validation sibling utilities are stored separately. The files named test, confirmation, and reconstruction audit contain privileged sibling and future-camera information, and are for evaluation only.

## Reproduce

```bash
experiments/cleanjepa/.venv/bin/python experiments/cleanjepa/colab_scale_exp4/check_active_bore_panel.py
experiments/cleanjepa/.venv/bin/python experiments/cleanjepa/colab_scale_exp4/report_active_bore_panel.py
```

[Audit summaries](audit.json) · [Numerical controls](numerical_controls.json) · [Fit teacher utilities](fit_utilities.npz) · [Validation teacher utilities](validation_utilities.npz) · [Test audit](test_audit.npz) · [Confirmation audit](confirmation_audit.npz) · [Reconstruction audit](reconstruction_audit.npz) · [Generator](../../colab_scale_exp4/active_bore_panel.py) · [Auditor](../../colab_scale_exp4/check_active_bore_panel.py)
