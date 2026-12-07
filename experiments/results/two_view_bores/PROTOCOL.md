# Second-view bore experiment

Each part is a watertight 2.60 × 2.00 × 0.64 plate with a single 24-sided cylindrical bore cut from above. Within each geometry pair the center, radius, finish and cameras are identical. Only drilling depth changes. Each test request is an individual part. The upper-only, underside-only and two-view comparisons use exactly the same parts. The second camera sees the opposite face of the same solid. Neither view includes backing or colored bore faces.

| Split | Independent geometry pairs | Individual parts | Camera rigs × uniform finishes |
|---|---:|---:|---|
| Fit | 400 | 800 | 4 × 4 fitting combinations |
| Validation | 128 | 256 | Same rigs and finishes, fresh geometry |
| Classification test | 256 | 512 | 4 × 4 held-out combinations |
| Reconstruction test | 64 | 128 | Same held-out rigs and finishes as the classification test, independently drawn geometry |

A camera rig has a fixed upper and lower direction. Test upper elevations are 24°, 40°, 61° and 78°. Test underside elevations are −35°, −55°, −72° and −48°. Every rig and every RGB surface color in both test sets is absent from fitting and validation. Each split gives equal weight to every rig and finish combination. The finish intervention changes uniform surface color under fixed lighting and shading.

Freeze encoder weights, readout training rules and classification thresholds before test. Score individual blind/through calls, recalls for both classes, and paired changes in accuracy. The inverse CAD experiment consumes the classifier's individual predictions on the independent reconstruction panel. Score the intersection-over-union of the removed 3D bore as the primary reconstruction metric. Count blind/through recovery separately. Compare camera evidence and classifier guidance with matched search budgets. Bootstrap complete matched geometry pairs. Report the number of candidate states and rendered views.

[Panel generator and camera/color constants](../../colab_scale_exp4/two_view_panel.py)
