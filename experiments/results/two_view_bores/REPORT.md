# What a second view reveals about a bore

The same unbacked plate was rendered from above and below. Either the drill stopped inside it or it exited the opposite face. All classes had equal representation. Geometry, camera and surface color were matched within each blind/through pair. Both views of an individual part were available together, and each part received its own classification.

![Blind and through bores in the upper and underside views](camera_pair.png)

## Experiment 4 · Single-part classification

The first held-out panel contains four unseen camera rigs and four unseen uniform colors. The confirmation panel contains four additional rigs and colors, on another 512 individual parts. Encoder weights were frozen. Readouts used separate fitting and validation geometries. The augmented head used 12 random rigs and colors per fit pair, while the fixed-rig head saw one. A boundary classifier reads enclosed regions of uniform color directly from RGB. The registered-stock control has access to an additional render of an uncut plate with the exact camera and finish.

| Panel | Method | Upper correct | Underside correct | Both correct |
|---|---|---:|---:|---:|
| Test | Frozen encoder, fixed rigs | 255/512 | 263/512 | 267/512 |
| Test | Frozen encoder, randomized training views | 266/512 | 318/512 | 337/512 |
| Test | Enclosed surface boundary | 396/512 | 510/512 | 510/512 |
| Test | Registered uncut stock | 401/512 | 512/512 | 500/512 |
| Test | Untrained encoder, randomized training views | 295/512 | 388/512 | 382/512 |
| Test | Pooled RGB, randomized training views | 319/512 | 398/512 | 378/512 |
| Confirmation | Frozen encoder, fixed rigs | 256/512 | 256/512 | 256/512 |
| Confirmation | Frozen encoder, randomized training views | 277/512 | 302/512 | 317/512 |
| Confirmation | Enclosed surface boundary | 402/512 | 509/512 | 509/512 |
| Confirmation | Untrained encoder, randomized training views | 309/512 | 435/512 | 409/512 |
| Confirmation | Pooled RGB, randomized training views | 314/512 | 387/512 | 407/512 |

## Experiment 3 · Reconstructing the volume removed by the drill

The independent reconstruction set contains 128 parts, in 64 matched geometry pairs. The search received RGB targets and a known renderer, stock, camera and finish. Each readout produced a blind/through decision for each part, which constrained the CAD edits. The primary cost-matched test used eight rounds of 24 proposals and the upper camera to score all proposals. Only the camera evidence supplied to the classifier changed. The two-camera scoring arm simulated each candidate twice. The final column halves the proposal count to keep the number of simulated images at 192.

| Classifier | Upper call + upper search | Two-view call + upper search | Paired change in bore IoU [95% interval] | Two-view call + two-view search | Two-view search, half the candidates |
|---|---:|---:|---:|---:|---:|
| Frozen encoder, fixed rigs | 0.590 | 0.622 | +0.033 [-0.027, +0.090] | 0.601 | 0.484 |
| Frozen encoder, randomized training views | 0.623 | 0.659 | +0.036 [+0.002, +0.072] | 0.618 | 0.476 |
| Enclosed surface boundary | 0.707 | 0.743 | +0.036 [+0.008, +0.065] | 0.756 | 0.593 |
| Registered uncut stock | 0.707 | 0.743 | +0.036 [+0.007, +0.065] | 0.756 | 0.593 |

Without a classification constraint, adding the underside to candidate scoring raised bore IoU from **0.660 to 0.702** (paired change +0.042, 95% interval +0.019 to +0.066). Correct final topologies rose from 80 to 101 of 128. This comparison used the same 192 candidate states per part, with 192 and 384 candidate images respectively.

Bore IoU measures overlap of the removed 3D material. Whole-plate IoU gives much more weight to unchanged stock. All intervals resample complete geometry pairs. The results concern one synthetic plate family under flat shading and known rigid camera poses. Color was varied under fixed lighting. The boundary and registered-stock methods depend on the rendering conditions. The inverse search uses camera and finish calibration even when the classifier itself sees only images.

[Panel protocol](PROTOCOL.md) · [Independent CAD checks](panel_checks.json) · [Fixed encoder](../exp4_two_view/REPORT.md) · [Augmented encoder](../exp4_two_view_augmented/REPORT.md) · [RGB boundary method](../exp4_two_view_boundaries/REPORT.md) · [Stock calibration](../exp4_two_view_metrology/REPORT.md) · [Reconstruction protocol and raw results](../exp3_two_view/REPORT.md) · [Augmented-encoder reconstructions](../exp3_two_view/augmented/summary.json) · [Boundary-guided reconstructions](../exp3_two_view/boundaries/summary.json)
