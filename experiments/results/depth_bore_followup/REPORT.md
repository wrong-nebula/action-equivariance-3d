# Does bore-depth training transfer to fresh holes?

With depth-supervised frozen heads, the CAD and random encoders classified 232 and 220 of 384 confirmation parts correctly. They reached 0.749 and 0.727 bore IoU on the separate reconstruction set. Updating the final transformer block gave 198 and 267 correct and 0.723 and 0.764 bore IoU, respectively.

Each encoder received the same first image and the same prescribed second image. The first camera hid the blind floor and the second exposed it for every matched pair. No camera could see through the plate. On the two classification panels, 364 of 384 pairs differed by at least eight RGB levels on four or more second-view pixels. Opening position, radius, textured finish and lighting were matched across each blind/through pair. Blind depth varied continuously from 0.25 to 0.45 CAD units; every through bore removed the full 0.64 thickness.

The trained initialization is the 4,096-step CAD encoder. Both it and the seed-99 random encoder receive the same supervised fitting and epoch/threshold selection within each comparison. The two depth heads use numeric labels; the binary control substitutes a fixed 0.35 for all blind labels. The final-block fine-tune updates actual encoder weights. Each held-out prediction uses one part. The stock reference used to center the second crop is shared with CAD search.

| Initialization and supervision | Test correct / 384 | Confirmation correct / 384 | Reconstructed type correct / 128 | Bore IoU with predicted depth |
|---|---:|---:|---:|---:|
| Frozen CAD, depth | 228 | 232 | 72 | 0.7486 |
| Frozen random, depth | 225 | 220 | 71 | 0.7266 |
| Frozen CAD, topology | 233 | 234 | 77 | 0.7425 |
| Frozen random, topology | 231 | 227 | 70 | 0.7224 |
| Tuned CAD, depth | 193 | 198 | 66 | 0.7228 |
| Tuned random, depth | 269 | 267 | 90 | 0.7635 |
| Tuned CAD, topology | 199 | 195 | 65 | 0.7177 |
| Tuned random, topology | 273 | 258 | 89 | 0.7746 |
| Unconstrained image-based CAD search | — | — | 75 | 0.7852 |

## Paired differences

Intervals resample whole blind/through geometry pairs 8,000 times within a held-out panel. Positive changes in accuracy and IoU favor the first method in the comparison.

| Comparison | Test accuracy change in points [95% interval] | Confirmation accuracy change in points [95% interval] | Reconstruction IoU change [95% interval] |
|---|---:|---:|---:|
| Frozen CAD, depth minus Frozen random, depth | +0.8 [-3.1, +4.7] | +3.1 [-0.5, +6.8] | +0.022 [-0.007, +0.053] |
| Frozen CAD, depth minus Frozen CAD, topology | -1.3 [-3.9, +1.3] | -0.5 [-2.9, +2.1] | +0.006 [-0.013, +0.027] |
| Frozen random, depth minus Frozen random, topology | -1.6 [-4.2, +1.0] | -1.8 [-3.9, +0.3] | +0.004 [-0.012, +0.020] |
| Tuned CAD, depth minus Tuned random, depth | -19.8 [-23.4, -16.1] | -18.0 [-22.1, -14.1] | -0.041 [-0.073, -0.008] |
| Tuned CAD, depth minus Tuned CAD, topology | -1.6 [-3.1, -0.3] | +0.8 [-1.6, +3.1] | +0.005 [-0.023, +0.035] |
| Tuned random, depth minus Tuned random, topology | -1.0 [-3.9, +1.8] | +2.3 [-0.8, +5.5] | -0.011 [-0.039, +0.015] |

## Did the predictions track physical depth?

The constant 0.35 estimate had confirmation blind-depth MAE 0.0500 CAD units. For the fine-tune, the depth sent to search is 0.64 on a through call; the conditional blind estimate is evaluated separately on every true blind part. The frozen head directly regresses effective depth regardless of topology call.

| Method | Depth sent to search, blind MAE | Conditional blind MAE | Same-stock endpoint order | Predicted change for a true +0.16 cut |
|---|---:|---:|---:|---:|
| Frozen CAD, depth | 0.1348 | — | 75.0% | +0.0715 |
| Frozen random, depth | 0.1177 | — | 79.7% | +0.0576 |
| Frozen CAD, topology | 0.1283 | — | 76.6% | +0.0668 |
| Frozen random, topology | 0.0996 | — | 76.6% | +0.0588 |
| Tuned CAD, depth | 0.1710 | 0.0509 | 48.4% | -0.0001 |
| Tuned random, depth | 0.1441 | 0.0439 | 84.4% | +0.0569 |
| Tuned CAD, topology | 0.2020 | 0.0501 | 62.5% | +0.0000 |
| Tuned random, topology | 0.1116 | 0.0498 | 45.3% | +0.0003 |

For the same-stock test, the only change within each of 64 fresh confirmation geometries was the physical blind depth, set to 0.27, 0.35 and 0.43. The comparison uses the conditional blind output of the tuned head and direct regression of the frozen head. Predictions were scored on each part independently. Endpoint order gives half credit to exact ties. These counterfactuals did not enter model fitting or inverse search.

![Estimated depth as the cut gets deeper in the same stock](depth_response.png)

## How was the 192-render budget used?

Each part received two views, one matched calibration image and 189 candidate renders. Search optimizes opening center, radius and depth. The predicted guide adds a candidate at the model's depth and a mixed-position candidate at that depth, replacing two existing slots per round. A fixed-guide control uses a nominal 0.40 for blind calls in those same slots. A through call always uses the stock thickness. Judging uses native CAD topology and the IoU of removed material.

| Depth-supervised arm | Topology gate only | Nominal depth guide | Predicted depth guide | Predicted minus nominal IoU [95% interval] |
|---|---:|---:|---:|---:|
| Frozen CAD, depth | 0.7551 | 0.7495 | 0.7486 | -0.001 [-0.015, +0.014] |
| Frozen random, depth | 0.7109 | 0.7216 | 0.7266 | +0.005 [-0.005, +0.016] |
| Tuned CAD, depth | 0.7143 | 0.7200 | 0.7228 | +0.003 [-0.013, +0.021] |
| Tuned random, depth | 0.7439 | 0.7583 | 0.7635 | +0.005 [-0.004, +0.014] |

[Visibility and panel design](../exp4_depth_panel/REPORT.md) · [Frozen classifier](../exp4_depth_bores/REPORT.md) · [Fine-tuning protocol](../exp4_depth_tuned/PROTOCOL.md) · [Inverse CAD and native audits](../exp3_depth_bores/REPORT.md) · [Controlled depth sweep](sweep.json) · [Paired summaries](summary.json) · [Study protocol](PROTOCOL.md)
