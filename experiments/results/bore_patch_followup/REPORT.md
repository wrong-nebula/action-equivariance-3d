# Bore patches in classification and inverse CAD

The trained patch classifier got 498/512 on the first panel and 509/512 on confirmation. The matched untrained encoder scored 505/512 and 507/512. At 192 candidate renderings per plate, localizing tokens raised trained-encoder bore IoU from 0.693 to 0.757. With untrained localized tokens, IoU was 0.757.

Each classifier saw the same upper and underside RGB captures of each part. Trained and random encoders used the same ViT architecture, preprocessing, localization mask, readout choices and validation rule. The classifier received no CAD labels or simulator queries at inference. The two held-out panels each comprise 256 geometry pairs under four unseen camera rigs and four unseen uniform colors. The independent reconstruction panel contains 64 new geometry pairs.

![RGB and patch weights on the first matched test pair](bore_patch_example.png)

Orange shows the native 16-pixel token weights. A flat underside with no resolved opening produces diffuse weights. A visible opening generally concentrates weights around its rim. This behavior lets the location rule itself carry information about topology.

| Encoder and readout | Test correct / 512 | Confirmation correct / 512 | Bore IoU | Correct reconstruction topology / 128 |
|---|---:|---:|---:|---:|
| Trained, localized patches | 498 | 509 | 0.7574 | 125 |
| Untrained seed 99, localized patches | 505 | 507 | 0.7574 | 126 |
| Untrained seed 7, localized patches | 504 | 507 | 0.7574 | 126 |
| Untrained seed 202, localized patches | 507 | 507 | 0.7556 | 126 |
| Trained, whole-image token | 391 | 386 | 0.6932 | 96 |
| Untrained seed 99, whole-image token | 430 | 422 | 0.7263 | 110 |
| Trained, all-patch learned head | 467 | 490 | 0.7556 | 121 |
| Untrained seed 99, all-patch learned head | 484 | 502 | 0.7543 | 121 |
| Underside enclosure rule, RGB only | 510 | 511 | 0.7594 | 127 |

The primary comparison used the trained checkpoint and untrained seed 99. Seeds 7 and 202 repeated the same random-encoder procedure. The all-patch head was a separate control with no RGB location rule. It used whole-part labels to fit a per-patch transformation, then combined mean and maximum evidence from each view. The same head specification was applied to both encoders. The two additional random seeds and the all-patch control used the saved 192-render search branches on the same reconstruction targets.

For the reconstruction, each readout selected a blind or through branch. Both branches allowed eight rounds with 24 candidate renders per round, scored against the upper image. Ground truth entered only in retrospective evaluation. Bore IoU is the intersection over union of the removed 3D material. The native geometry audit verified the candidate solids and bore intersection volumes. Data here cover single-bore synthetic plates under uniform finishes and controlled lighting. The reconstruction search knows the camera and finish.

[Classification methods and paired intervals](../exp4_bore_patches/REPORT.md) · [RGB localization and mask controls](../exp4_bore_patch_localizer/REPORT.md) · [Reconstruction results and geometry audit](../exp3_bore_patches/REPORT.md) · [All-patch head protocol](../exp4_bore_mil/PROTOCOL.md) · [Readout comparisons and paired intervals](comparisons.json)

### All-patch control with no RGB detector

Trained minus seed-99 untrained on this secondary readout, using paired 95% bootstrap intervals:

| Outcome | Difference | Paired 95% interval |
|---|---:|---:|
| Test accuracy (percentage points) | -3.320 | [-5.664, -0.781] |
| Confirmation accuracy (percentage points) | -2.344 | [-4.297, -0.391] |
| Reconstruction bore IoU | +0.001 | [-0.013, +0.015] |
