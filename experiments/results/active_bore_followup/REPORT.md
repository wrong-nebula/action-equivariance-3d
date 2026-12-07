# Choosing the second camera when the first hides the bore floor

With a single initial image, the trained camera selector chose an angle that exposed the blind floor on **127/128 blind tilted plates** on independent confirmation. The untrained encoder exposed it on 127/128, and the fixed camera on 62/128.

On level plates, the complete trained and untrained systems classified 221 and 208 of 384 correctly on confirmation, with reconstruction IoUs of 0.730 and 0.733. On tilted plates the counts were 147 and 143 of 256, with IoUs of 0.743 and 0.765.

Each camera decision was recorded from one image of one part and its world-frame camera menu. On both panels the through exit was hidden from every camera. Fit, validation, test, confirmation and reconstruction used disjoint synthetic geometry. Blind and through siblings shared the same opening, finish, illumination and pose.

## Level plates

Every candidate can see some of the blind floor. The four world azimuths differ in how strongly the blind and through images separate under the matched texture and directional lighting. The visual contrast score adds each pixel's largest channel difference above a two-level noise allowance. The table gives the mean fraction of the best obtainable contrast for that pair.

| Camera policy | Test contrast / best | Confirmation contrast / best |
|---|---:|---:|
| fixed | 53.0% | 47.1% |
| uniform | 51.6% | 55.8% |
| random | 79.5% | 83.8% |
| trained | 83.9% | 81.9% |
| task_random | 60.8% | 62.6% |
| task_trained | 72.9% | 69.8% |

| Camera policy | Hole classifier | Test correct / 384 | Confirmation correct / 384 | Correct reconstructed type / 128 | Bore IoU |
|---|---|---:|---:|---:|---:|
| First image only | Trained CAD encoder | 192 | 192 | — | — |
| Validation-best fixed | Trained CAD encoder | 207 | 208 | 67 | 0.6720 |
| Random angle | Trained CAD encoder | 198 | 202 | 67 | 0.6938 |
| Untrained encoder | Untrained encoder | 207 | 208 | 71 | 0.7332 |
| Untrained encoder | Trained CAD encoder | 210 | 222 | 71 | 0.7120 |
| Trained CAD encoder | Untrained encoder | 209 | 207 | 71 | 0.7413 |
| Trained CAD encoder | Trained CAD encoder | 214 | 221 | 71 | 0.7298 |
| Untrained, classification-margin target | Untrained encoder | 199 | 207 | 70 | 0.7148 |
| Trained, classification-margin target | Trained CAD encoder | 209 | 218 | 72 | 0.7360 |

Paired differences use 8,000 resamples of whole sibling pairs. The CAD results below use the acquired camera for scoring all candidate edits.

| Comparison | Confirmation accuracy difference in points [95% interval] | Reconstruction bore IoU difference [95% interval] |
|---|---:|---:|
| Trained versus untrained end to end | +3.4 [-0.5, +7.0] | -0.003 [-0.037, +0.030] |
| Camera selector alone, same trained classifier | -0.3 [-2.1, +1.3] | +0.018 [+0.004, +0.035] |
| Active versus fixed camera, same trained classifier | +3.4 [+0.8, +6.0] | +0.058 [+0.023, +0.094] |
| Hole classifier alone, same trained camera policy | +3.6 [+0.0, +7.3] | -0.012 [-0.044, +0.021] |

![Initial and candidate camera images on level plates](../exp4_active_panel/camera_menu.png)

## Tilted plates

Some second cameras still hide the floor. The trained and untrained camera policies were separately fitted to predict visible blind-floor area from the first image. Both policies chose among the same candidate world angles. The downstream classifier locates the bore using the already budgeted stock reference at the acquired second angle and magnifies a fixed crop.

| Camera policy | Floor visible on test | Floor visible on confirmation |
|---|---:|---:|
| fixed | 122/256 | 124/256 |
| uniform | 114/256 | 100/256 |
| random | 248/256 | 254/256 |
| trained | 254/256 | 254/256 |

Within each confirmation camera rig, randomly reassigning the trained selector's actions across parts would expose the floor on 48.7%. The actual learned policy exposed it on 99.2%. Floor visibility is scored for the blind geometry associated with each individual, including its matched through sibling.

| Camera policy | Hole classifier | Test correct / 256 | Confirmation correct / 256 | Correct reconstructed type / 64 | Bore IoU |
|---|---|---:|---:|---:|---:|
| First image only | Trained CAD encoder | 128 | 128 | — | — |
| Validation-best fixed | Trained CAD encoder | 137 | 132 | 33 | 0.5917 |
| Random angle | Trained CAD encoder | 134 | 136 | 33 | 0.6233 |
| Untrained encoder | Untrained encoder | 142 | 143 | 40 | 0.7652 |
| Untrained encoder | Trained CAD encoder | 150 | 147 | 37 | 0.7284 |
| Trained CAD encoder | Untrained encoder | 140 | 144 | 38 | 0.7603 |
| Trained CAD encoder | Trained CAD encoder | 148 | 147 | 37 | 0.7426 |

Paired differences use 8,000 resamples of whole sibling pairs. The CAD results below use the acquired camera for scoring all candidate edits.

| Comparison | Confirmation accuracy difference in points [95% interval] | Reconstruction bore IoU difference [95% interval] |
|---|---:|---:|
| Trained versus untrained end to end | +1.6 [-2.0, +5.1] | -0.023 [-0.051, +0.004] |
| Camera selector alone, same trained classifier | +0.0 [-1.2, +1.2] | +0.014 [-0.007, +0.044] |
| Active versus fixed camera, same trained classifier | +5.9 [+2.3, +9.4] | +0.151 [+0.086, +0.221] |
| Hole classifier alone, same trained camera policy | +1.2 [-2.3, +4.7] | -0.018 [-0.045, +0.007] |

![Initial and candidate camera images on tilted plates](../exp4_active_pose_panel/tilted_plate_views.png)

Both inverse studies charged two observations, one matched stock reference and 189 candidate renders per policy and part. Offline evaluation ran counterfactual trajectories for the alternative policies and used only the trajectory corresponding to the previously recorded choice. The simulator supplied calibrated optics, stock placement, finish and lighting for rendering proposals. Native geometry audits checked actual final topology and removed-bore volume overlap. The tilted first-image versus two-image comparison includes the effect of reference-assisted crop localization. Its fixed camera was selected on validation classification accuracy; the panel auditor also reports a distinct fixed-angle baseline selected by floor area on fit.

[Level camera and visibility audit](../exp4_active_panel/REPORT.md) · [Level classification](../exp4_active_bores/REPORT.md) · [Level reconstruction, including first-view scoring](../exp3_active_bores/REPORT.md) · [Tilted visibility audit](../exp4_active_pose_panel/REPORT.md) · [Tilted reconstruction](../exp3_active_pose_bores/REPORT.md) · [Tilted classification protocol](../exp4_active_pose_bores/PROTOCOL.md) · [Methods](PROTOCOL.md) · [Individual comparisons and intervals](summary.json)
