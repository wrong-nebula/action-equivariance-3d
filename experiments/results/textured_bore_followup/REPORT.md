# Textured bores under varied lighting

With texture and varied lighting, the trained and untrained patch readouts scored **419/512 and 416/512** on confirmation. Their individual topology decisions agreed on all 128 reconstruction parts. Both reached **0.7344 bore IoU** at a strict budget of 192 images.

In the secondary grayscale test, the readout learned from all patches without a bore locator. The trained encoder classified 396/512 confirmation parts correctly against 346/512 for its matched untrained baseline. At 192 total images, training improved mean bore IoU by 0.0420 (paired 95% interval 0.0018 to 0.0817) and recovered the correct hole type on 11 additional parts.

Each plate carried a deterministic pattern in 3D coordinates. Each camera saw the same surface under the same world-space directional light and ambient term. Blind and through parts within a geometry pair shared the bore center, radius, cameras, finish, pattern seed and lighting. Both the classifier and inverse solver were tested on fresh geometry. All classifiers were scored per individual part.

![The same matched pair under different rendering conditions](textured_pair.png)

## Experiment 4 · Does texture make the old opening rule fail?

| Fixed underside rule | Test correct / 512 | Confirmation correct / 512 |
|---|---:|---:|
| Original uniform renderer | 511 | 512 |
| New renderer, no texture, fixed light | 512 | 512 |
| No texture, varied light | 510 | 512 |
| Texture, fixed light | 251 | 253 |
| Texture, varied light | 249 | 247 |

## Trained versus untrained encoders

Fit and validation used 400 and 128 disjoint geometry pairs with four and two randomized appearances per pair, respectively. Classification test and confirmation each used 256 new geometry pairs across four held-out camera rigs, four colors and four texture families. Seed 99 was the primary matched untrained encoder. The grayscale all-patch control smooths and normalizes the same input captures and fits a small supervised head over the patch grid independently of the opening detector.

| Method | Test correct / 512 | Confirmation correct / 512 | Reconstruction bore IoU | Correct final topology / 128 |
|---|---:|---:|---:|---:|
| Trained CAD, localized patches | 449 | 419 | 0.7347 | 113 |
| Untrained seed 99, localized patches | 448 | 416 | 0.7347 | 113 |
| Untrained seed 7, localized patches | 446 | 413 | 0.7264 | 110 |
| Trained CAD, whole-image token | 336 | 333 | 0.6594 | 87 |
| Untrained seed 99, whole-image token | 353 | 326 | 0.6817 | 92 |
| Trained CAD, grayscale all-patch head | 408 | 396 | 0.7345 | 108 |
| Untrained seed 99, grayscale all-patch head | 367 | 346 | 0.6927 | 97 |
| Original underside opening rule | 249 | 247 | 0.5905 | 62 |
| Unconstrained search | — | — | 0.6385 | 77 |

The primary trained and untrained readouts received identical RGB inputs, region selection, patch sizes, validation data and hyperparameter choices. Both encoders were frozen. Intervals resample geometry pairs and describe these held-out panels for the fitted checkpoints.

A classifier that received only the two maps of likely bore locations scored 451/512 on test and 423/512 on confirmation. The location maps themselves carry enough information to match the localized encoder readouts on these panels.

| Paired difference | Test accuracy change in points [95% interval] | Confirmation accuracy change in points [95% interval] | Change in bore IoU [95% interval] |
|---|---:|---:|---:|
| Trained CAD, localized patches minus Untrained seed 99, localized patches | +0.2 [-0.4, +0.8] | +0.6 [-0.4, +1.6] | +0.0000 [+0.0000, +0.0000] |
| Trained CAD, localized patches minus Untrained seed 7, localized patches | +0.6 [+0.0, +1.4] | +1.2 [+0.0, +2.5] | +0.0084 [-0.0025, +0.0239] |
| Trained CAD, localized patches minus Trained CAD, whole-image token | +22.1 [+18.9, +25.2] | +16.8 [+13.7, +19.9] | +0.0753 [+0.0384, +0.1136] |
| Trained CAD, grayscale all-patch head minus Untrained seed 99, grayscale all-patch head | +8.0 [+4.5, +11.5] | +9.8 [+6.2, +13.3] | +0.0418 [+0.0016, +0.0814] |

## Experiment 3 · Search budget and calibration

The inverse CAD search received two target images per part. It scored 24 candidate geometries from the upper camera in each of eight rounds, for exactly 192 candidate images per method and part. The camera, procedural material, lighting and stock reference were known to the inverse renderer. Classifiers received RGB only. Each individual call selected a constrained trajectory. Identical candidate renders across trajectories were cached. Ground truth was used afterwards to verify the removed 3D volumes, fit and topology. These tests use a synthetic single-bore plate family. They do not measure transfer to photographed or otherwise uncalibrated parts.

[Locked protocol](PROTOCOL.md) · [Rendering controls and cross-view registration](../exp4_textured_renderer/REPORT.md) · [Opening-rule scores](opening_rule.json) · [Classification details](../exp4_textured_bores/REPORT.md) · [Grayscale control protocol](../exp4_textured_grayscale/PROTOCOL.md) · [Reconstruction and native audits](../exp3_textured_bores/REPORT.md) · [Combined scores and intervals](summary.json)

### Strict budget including both captures and the stock reference

The eight-round search retains 24 candidate slots in each of its first seven rounds and 21 in its last. Two observations and one stock calibration plus 189 candidate images total 192 images per part.

| Method | Bore IoU at 192 images total | Correct topology / 128 |
|---|---:|---:|
| Trained CAD, localized patches | 0.7344 | 113 |
| Untrained seed 99, localized patches | 0.7344 | 113 |
| Untrained seed 7, localized patches | 0.7260 | 110 |
| Trained CAD, whole-image token | 0.6592 | 87 |
| Untrained seed 99, whole-image token | 0.6815 | 92 |
| Trained CAD, grayscale all-patch head | 0.7345 | 108 |
| Untrained seed 99, grayscale all-patch head | 0.6924 | 97 |
| Original underside opening rule | 0.5893 | 62 |
| Unconstrained search | 0.6374 | 77 |

[Strict search and native checks](../exp3_textured_bores/strict_192/REPORT.md)

### Visibility of the bore exit

On confirmation, the trained patch head got 341/356 right when a straight ray could cross the bore from at least one camera. Both encoders got 78/156 when neither camera could see straight through. Within all 78 matched pairs in the latter group, at least four image pixels differed by eight or more intensity levels in one view. The two cameras still supplied visual differences beyond direct background visibility.

This diagnostic intersects the near and far 24-sided rims along each camera direction, using geometry after predictions are locked. A matched blind/through pair is classified by whether a fully through cut of its radius could expose the background. [Sightline diagnostics](sightlines.json)
