# Can two oblique views distinguish a blind bore from a through bore?

On independent confirmation, the trained CAD encoder classified **260/512** holes correctly and the matched untrained encoder classified **255/512**. The paired difference was +1.0 percentage points (95% interval -0.2 to +2.1). In reconstruction the paired difference in bore IoU was **-0.0471** (-0.0981 to +0.0043).

Both cameras viewed the drilled face of a synthetic single-bore plate. The projected entrance and exit rims were disjoint for every through hole in both views. Each matched pair shared its entrance position and diameter, camera rig, finish, texture and lighting. The classifiers received two RGB images of one individual. Test and confirmation each used 256 fresh pairs, with 64 more pairs, new cameras and new finishes reserved for reconstruction.

| Frozen encoder and head | Test correct / 512 | Confirmation correct / 512 | Correct final hole type / 128 | Mean reconstructed bore IoU |
|---|---:|---:|---:|---:|
| Trained CAD encoder | 257 | 260 | 65 | 0.5955 |
| Untrained seed 99 | 259 | 255 | 64 | 0.6426 |
| Untrained seed 7 | 257 | 256 | 64 | 0.6344 |
| Trained, pair-ranking loss | 262 | 258 | 66 | 0.6453 |
| Untrained seed 99, pair-ranking loss | 256 | 256 | 63 | 0.6324 |
| Trained CAD, calibrated bore crop | 275 | 269 | 67 | 0.6331 |
| Untrained seed 99, calibrated bore crop | 272 | 272 | 65 | 0.6344 |
| Unconstrained CAD search | — | — | 64 | 0.5781 |
| Always choose through | 256 | 256 | 64 | 0.6593 |

The primary head pools grayscale patches over both views; its weights and threshold were fitted separately for each fixed encoder using identical choices. The secondary loss also ranks siblings during training. Every held-out decision, including for this secondary head, was made on an individual part.

Adding the pair-ranking loss gave the trained encoder a small numerical lead on both classification panels. It correctly reconstructed 3 more hole types. The bore IoU difference was +0.0130 (95% interval -0.0347 to +0.0590). The intervals in this report resample matched geometry pairs 8,000 times using the archived individual predictions.

A second test used calibrated camera poses and the fixed stock plane to locate the bore via differences between registered views. It magnified that region in both original images. For these crops the trained-minus-untrained difference on confirmation was -0.6 percentage points (95% interval -2.9 to +1.8). The corresponding bore IoU difference was -0.0013 (-0.0475 to +0.0449). [Calibrated localization and crop experiment](../exp4_indirect_zoom/REPORT.md)

Each reconstruction used two observations, one matched stock calibration and 189 candidate renders, totaling 192. Search used the first view to score CAD proposals and the two-view classifier to choose the blind or through search. The simulator supplied calibrated cameras, lighting and material. Native geometry checks verified topology and intersection over union of reconstructed and true bore volumes.

## How much information reached the camera?

The floor-visibility test projects the blind floor into the entrance aperture for each camera. Both individuals in a sibling pair are assigned the visibility of its blind member. Identical RGB measurements compare all three channels of every pixel in both native 128 × 128 images.

| Confirmation subset | Parts | Trained correct | Untrained correct | Trained, calibrated crop | Untrained, calibrated crop |
|---|---:|---:|---:|---:|---:|
| A camera can see the blind floor | 264 | 136 | 131 | 145 | 148 |
| Blind floor hidden in both views | 248 | 124 | 124 | 124 | 124 |
| Both RGB captures identical across siblings | 212 | 106 | 106 | 106 | 106 |
| At least one pixel differs across siblings | 300 | 154 | 149 | 163 | 166 |
| At least four pixels differ by eight channel levels in one view | 224 | 116 | 111 | 125 | 128 |

On confirmation, 106 of the 256 sibling pairs supplied exactly the same two images. Any deterministic individual RGB classifier must miss at least one part in each such pair. This puts the accuracy ceiling for this panel at 79.3%, even if every visually distinct part is classified correctly.

In a diagnostic intervention we exchanged only the pixels inside the bore mouth and its two-pixel rim between siblings. Among the 12 individuals whose original trained predictions differed from their sibling's, 12 hybrid predictions followed the donor. Across 256 pairs, 230 had identical exterior pixels in both views. This intervention uses known geometry only for attribution.

![Matched blind and through bores and their pixel differences](../exp4_indirect_panel/pair_visibility.png)

The first row shows a shallow pair whose blind floor leaves a measurable signal. The second shows a deep pair whose two images agree in both views.

[Classification and uncertainty](../exp4_indirect_bores/REPORT.md) · [Geometry and visibility audit](../exp4_indirect_panel/REPORT.md) · [Reconstruction and native verification](../exp3_indirect_bores/REPORT.md) · [Locked follow-up protocol](PROTOCOL.md) · [All subgroup scores and paired intervals](summary.json) · [Pixel exchange results](attribution.json)
