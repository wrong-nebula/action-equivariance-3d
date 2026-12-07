# Forma vision experiments at a glance

A *passing candidate* is an edit the independent geometry audit accepts. A *selected pass* is an accepted edit that the visual critic actually chose. Counts pooled across critics count each part once.

| Experiment | What the benchmark established |
|---|---|
| 0 · Data generation | Forma rendered thousands of labeled 3D frames per second on CPU, including watertight CAD edits. |
| 1 · Pose | Frozen features predicted position and rotation from RGB. Average yaw error was 14.9°. |
| 2 · Docking | Planning reduced goal distance by 18.6%. Only 4–8% of trials docked successfully. |
| 3 · Inverse CAD | Starting from one target image, a planner edited a procedural plate to about 0.96 whole-part volumetric IoU and usually recovered whether the bore went through. |
| 4 · Geometry probes | Frozen features predicted bore radius, wall thickness, volume, cross-section, pose and clearance on held-out procedural examples. At the largest original scale, wall-thickness R² reached 0.988. |
| 5 · Optimizer comparison | A three-seed factorial study attributed most of the pose gain to Muon. |
| 6 · Fresh training data | Streaming fresh examples lowered held-out prediction error by 46.5% for pose and 21.2% for CAD versus replaying a fixed dataset. |
| 7 · Real-mesh transfer | Orbit-trained features captured bulk geometry and struggled with local defects on real meshes. |
| 7b · Geometry-changing training | Training on CAD edits preserved more local spatial detail. Frozen DINOv2 still picked better real-mesh orientations. |
| 8 · Orientation and repair | DINOv2 chose a passing orientation on 32 of 88 meshes. Exhaustive search found 33. On 35 separate CAD parts, the two critics selected 31 and 29 passing repairs before fit constraints. |
| 9 · Fixed fit and image resolution | Each critic selected 7 of 35 repairs with mating dimensions fixed. Doubling section resolution did not improve detection near 0.8 mm. |
| 10 · Local edits | Fit-preserving local edits took each critic to 8 of 35 selected passes. |
| 11 · Candidate ranking | The combined searches generated passing edits on 11 parts and selected 9. Both critics missed passing gear 4 edits. |
| 12 · Failure-specific edits | Coverage rose to 15 of 35 parts and selections to 12 of 35. |
| 13 · Locate unsupported spans | Targeting the actual failing span raised coverage to 21 of 35 and selections to 17 of 35. |
| 14 · Recessed crowns | Shorter inner spans produced no extra pass. The protected outer edges still bridged the opening. |
| 15 · Arched edges | Arching both mouths repaired enclosure 21. Coverage rose to 22 of 35 and selections to 18 of 35. |
| 16 · Steeper arches and gantry stock | Coverage reached 25 of 35 with height fixed and 26 of 35 with a taller gantry allowed. The critics selected 19 distinct repairs in either case. |

The shape measurements above depend on the tested families and camera conditions. The orientation and repair verdicts come from software audits. [Methods, sample sizes and original results](REPORT.md)

## What held up in the follow-ups

| Experiment | Finding |
|---|---|
| 2 · Docking | Training the readout on both peg and socket color assignments raised successful insertions under swapped colors from 229 to 621 of 1,024. On original colors the count fell from 714 to 618. An image-edge measurement seated 893 in both conditions, close to the geometry limit of 896. [Docking report](results/exp2_clearance_docking/REPORT.md) |
| 3 · Inverse CAD | On the original ten plates, whole-part IoU of 0.944 concealed a bore IoU of only 0.394. Using the original encoder to propose an edit and rendering candidate edits raised bore IoU to 0.957. On fresh parts the extended encoder with refinement scored 0.864 in the original view and 0.612 when camera and finish changed. The corresponding scores for localized search alone were 0.807 and 0.599. [Reconstruction report](results/exp3_feature_fit/REPORT.md) |
| 4 · Shape vision | Another 1,048,576 CAD frames and a calibrated readout raised blind/through pair ranking under a new camera and finish from 69.2% to 74.9%. On 512 fresh pairs the new encoder ranked 72.5% correctly. With a fixed threshold, it called every image a through-hole. [Shape measurements](results/exp4_shape_vision/REPORT.md) · [Independent confirmation](results/exp4_pair_confirmation/REPORT.md) |
| 7b · Local defect detection | On 62 held-out meshes, RGB and edges gave the best average precision on thin walls, and DINOv2-S scored highest on spans. Forma's morph-trained model beat the RGB baseline on spans in nine animal and character meshes. [Localization report](exp7b_localization/REPORT.md) |
| 11 · Repair ranking | With the taller gantry allowed, 26 of 35 parts had a passing candidate. Choosing the largest RGB change found 18. A learned ranker found 20 when trained on examples of the same families and 14 with the entire test family held out. [Repair-ranking report](results/exp11_frozen_ranking/REPORT.md) |

[Two-view follow-up for Experiments 3 and 4](results/two_view_bores/REPORT.md) compares individual blind/through decisions with the resulting 3D bore reconstruction on independent geometry.

[Patch-level bore readouts and equal-budget CAD reconstruction](results/bore_patch_followup/REPORT.md) compare the trained CAD encoder with random initialization and isolate the signal supplied by RGB localization.

[Textured parts under varied light](results/textured_bore_followup/REPORT.md) tests the trained CAD encoder and untrained controls when uniform-face opening detection fails.

[Two oblique views with no visible bore exit](results/indirect_bore_followup/REPORT.md) compares individual hole classification and reconstruction at 192 renders, including cases where the blind floor disappears from both views.

[Choosing the second camera from the first image](results/active_bore_followup/REPORT.md) tests active viewpoint selection on level and tilted plates, blind-versus-through classification and reconstruction at 192 renders.

[Training on bore depth at a shared revealing view](results/depth_bore_followup/REPORT.md) compares CAD and random initializations, including a controlled change in cut depth on the same parts and measured 3D reconstruction at equal budget.
