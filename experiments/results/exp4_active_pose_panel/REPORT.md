# Physically tilted bore panel · active camera selection

The initial camera missed the blind floor in every group. Every part had at least one second camera that could see its floor and at least one that could not. Choosing the largest geometric opening per part exposed the floor on all 128 test and 128 confirmation groups; choosing the fixed angle from the fit split exposed it on 60 and 61, respectively. No camera in any split had a direct sightline through the stock.

| Panel | Matched pair appearances | First views byte-identical | Views per group that can see a floor (counts with 1 / 2 / 3) | Best angle counts (+45°, +135°, +225°, +315°) |
|---|---:|---:|---|---|
| Fit | 256 | 238 | 46 / 210 / 0 | 69, 64, 68, 55 |
| Validation | 64 | 62 | 10 / 54 / 0 | 17, 18, 11, 18 |
| Test | 128 | 120 | 15 / 113 / 0 | 32, 35, 29, 32 |
| Confirmation | 128 | 122 | 16 / 112 / 0 | 35, 39, 27, 27 |
| Reconstruction | 32 | 27 | 7 / 25 / 0 | 6, 9, 6, 11 |

| Panel | Random expected floor exposure | Fit-selected fixed exposure | Maximum exposure | Mean geometric opening, random / oracle (CAD units²) | Strong RGB signal at largest opening |
|---|---:|---:|---:|---:|---:|
| Fit | 45.5% | 117/256 | 256/256 | 0.0097 / 0.0317 | 209/256 |
| Validation | 46.1% | 29/64 | 64/64 | 0.0101 / 0.0315 | 50/64 |
| Test | 47.1% | 60/128 | 128/128 | 0.0101 / 0.0316 | 91/128 |
| Confirmation | 46.9% | 61/128 | 128/128 | 0.0100 / 0.0317 | 109/128 |
| Reconstruction | 44.5% | 13/32 | 32/32 | 0.0100 / 0.0347 | 25/32 |

The fixed comparator chose index 0 (+45°) using only the fit groups' mean geometric opening. Strong RGB evidence means four or more native-size output pixels differ by at least eight channel levels between the two siblings. The maximum-area camera is evaluated with privileged CAD after the fact.

![Tilted part and view-specific evidence](tilted_plate_views.png)

## Geometry and image formation

All four menu cameras have the same world-frame elevation on a given part. The object rotates 12–14.5° about a horizontal axis whose oriented sector is independently shuffled relative to the color, texture and rig assignments. This changes the effective local elevations of the four candidates. Rotation and all nuisance variables are identical between blind and through siblings. The first camera sees the same rigid pose needed to interpret the menu. The policy may receive its RGB and the calibrated world camera list. Object rotation, the evaluated blind floor, scene material parameters, unseen alternatives and sibling images are reserved for rendering or offline auditing.

The observation wrapper rotates the world-camera direction and light into the object frame. Forma's native 128 px renderer shades each surface with its object-attached texture; the diffuse light remains fixed in world space. The wrapper maps the resulting samples into the common world-up camera basis with bilinear interpolation and a shared 128 px orthographic field of view, calibrated using world bounds ±(1.65, 1.35, 0.78). The stock rotates about the shared world origin, which remains at the same screen center. Background samples use the original output-row gradient so frame rotation does not introduce a slanted backdrop as a pose cue. This procedure adds one image-resampling step relative to rendering the fully transformed mesh directly.

In 80 independent checks, projecting the eight physically rotated stock vertices directly into the world sensor agreed with the wrapper’s source coordinates to 2.8e-14 pixels. The uncut-stock image mask matched the independently projected convex hull with mean IoU 0.972 (minimum 0.950). All stock images were unchanged when bore state changed. The camera center had zero measured drift and the largest world-light/normal dot-product discrepancy was 1.1e-16.

The independent geometric check intersects the actual local 24-sided near, far and blind-floor rims after transforming each ray. Positive first-floor separation was at least 0.0503 CAD units. Positive far-rim separation was at least 0.0600 across the full menu. Small RGB differences can occur at occluded floors through raster precision. Across the classification panels, 0 of 256 comparisons exceeded the strong-change threshold in the first view. Among 543 physically occluded second choices, 1 exceeded that threshold.

Fit has 128 independent geometries with two pose/appearance draws. Validation, test, confirmation and reconstruction have 64, 128, 128 and 32 disjoint geometries, respectively. Test, confirmation and reconstruction use distinct world camera rigs and finishes. The floor-area teacher returns one row per supplied part and four columns in menu order; it takes each blind sibling’s geometry for fit supervision. The observation path needs only a single part, one camera, and bound scene parameters. Floor area here is expressed in local CAD units².

## Reproduce

```bash
experiments/cleanjepa/.venv/bin/python experiments/cleanjepa/colab_scale_exp4/check_active_pose_panel.py
experiments/cleanjepa/.venv/bin/python experiments/cleanjepa/colab_scale_exp4/report_active_pose_panel.py
```

[Full audit](audit.json) · [Transform checks](transform_checks.json) · [Fit teachers](fit_teachers.npz) · [Validation teachers](validation_teachers.npz) · [Test audit](test_audit.npz) · [Confirmation audit](confirmation_audit.npz) · [Reconstruction audit](reconstruction_audit.npz) · [Generator and renderer](../../colab_scale_exp4/active_pose_bore_panel.py) · [Validation code](../../colab_scale_exp4/check_active_pose_panel.py)
