# Experiment 2 follow-up · Clearance-sensitive insertion

An exact geometry audit found **896 feasible starts out of 1,024**. One visual correction based on RGB edge measurements seated **892**, both before and after swapping the peg and socket colors. On the original colors, the trained docking encoder seated **705**, the random encoder seated **711**, and inserting directly seated **512**. The original Experiment 2 included obstacle avoidance. This benchmark isolates the final alignment and insertion step.

## Locked primary evaluation

| Visual input and readout | Correctly ordered pairs, original / swapped | Direct fit accuracy, original / swapped | Successful insertions, original / swapped |
|---|---:|---:|---:|
| Calibrated RGB edge measurements | 77.9% / 79.1% | 85.2% / 85.2% | 892 / 892 |
| 16 × 16 pooled RGB | 89.8% / 42.2% | 68.8% / 49.5% | 881 / 531 |
| Random ViT + readout | 72.1% / 49.4% | 56.2% / 50.0% | 711 / 194 |
| Frozen docking JEPA + readout | 67.6% / 72.1% | 54.1% / 53.3% | 705 / 215 |

The exact expected success of a uniformly random action was 28.4%. The frozen JEPA planner’s improvement over direct insertion was 18.8 percentage points (paired-group bootstrap 95% interval +16.2 to +21.4). Its difference from the random encoder was −0.6 points (-3.4 to +2.1). With swapped colors it correctly ordered 72.1% of the matched pairs, yet seated only 21.0% of starts. An ordering score can stay high while the absolute alignment estimate used to act drifts.

![Pair ranking and successful insertions with group bootstrap intervals](clearance_docking.png)

## What the camera and judge see

- Each scene contains a fixed 4 mm thick rectangular socket and a straight, keyed 6 mm long peg. A calibrated overhead camera provides two 128 × 128 RGB frames, one of the empty socket and one with the peg hovering 1 mm above the rim. Both captures use the same locked camera and scale. Both encoders receive the same two frames independently.
- Siblings share the peg, offsets, fixture, camera and colors. Changing one opening dimension makes the direct path’s signed edge clearance either −ε or +ε, with ε equal to 0.08, 0.16 or 0.32 mm. The full aperture width differs by 4ε between siblings. One quarter of tight siblings have an intrinsically undersized opening, while all other starts can fit under at least one action.
- The planner chooses one of nine XY translations (each component −0.8, 0, or +0.8 mm) while hovering, then descends 5.5 mm. A seat requires zero peg/socket intersection volume within 0.00001 mm³. The vertical prismatic geometry guarantees any intrusion during descent persists at the final depth. A second judge computes the signed swept rectangle clearance and must agree with the Forma solid intersection for every action.
- The training set contains 640 matched pairs, validation 160, and the primary test 512. Both siblings stay together. Every geometry is disjoint across splits. A ridge readout estimates the two center offsets and two half-gaps from each image representation. The readout regularization is selected on validation mean absolute action-clearance error. Each policy selects the action with largest predicted clearance, breaking ties by closest predicted alignment. No CAD features or contact queries enter the test-time policy.
- The RGB metrology baseline extracts the aperture bounds against the background in the empty frame and the peg bounds by frame differencing. Its four pixel measurements are calibrated to millimetres on the training split. The frozen and random ViTs use the same architecture and readout protocol. The pooled RGB comparison uses the same regression and action selection.
- These are synthetic, rigid, axis-aligned insertions with a calibrated camera. The result establishes clearance-sensitive alignment under these conditions. General navigation, friction, tilt, moving cameras and physical robot performance require separate tests.

In the example below, rows are the two siblings, and columns show the empty socket and hovering peg.

![Matched aperture pair and two overhead observations](matched_pair.png)

## Confirmation on new geometries

The primary color-swap failure motivated one follow-up. The original checkpoint remained frozen. A second readout trained on both color assignments of the same 640 training pairs, then selected its regularization using both assignments of the same 160 validation pairs. Both readouts were evaluated on 512 new geometry pairs (seed 27004), twice per pair. The original readout and geometric metrology baseline were also rerun on exactly those same images. The confirmatory holdout contributed no fit or tuning examples.

| Readout | Seated with original colors, 1,024 starts | Seated with swapped colors, 1,024 starts | Correct pair ordering, original / swapped |
|---|---:|---:|---:|
| RGB metrology | 893 (87.2%) | 893 (87.2%) | 77.1% / 79.5% |
| Random ViT · one palette | 684 (66.8%) | 183 (17.9%) | 68.6% / 50.2% |
| Dock JEPA · one palette | 714 (69.7%) | 229 (22.4%) | 71.3% / 72.7% |
| Random ViT · two palettes | 516 (50.4%) | 528 (51.6%) | 70.7% / 67.2% |
| Dock JEPA · two palettes | 618 (60.4%) | 621 (60.6%) | 69.3% / 68.0% |
| Pooled RGB · two palettes | 845 (82.5%) | 843 (82.3%) | 42.8% / 43.0% |

On swapped colors the two-palette docking JEPA readout changed seating success by +392 starts (+38.3 percentage points, group-bootstrap 95% interval +34.6 to +42.2). Its success on original colors fell from 714 to 618 (−9.4 points). Both readouts used the same model weights, action set and geometry budget. The augmented readout received one extra appearance per training and validation part. The direct policy passed 512 starts and the action oracle passed 896.

For reproduction, run the same command with `--confirmation` after the primary run. [One-palette scores](confirmation_original/scores.json) · [Two-palette scores](confirmation_dual/scores.json) · [Paired gains](confirmation_gain.json).

## Reproduction

Build the [Forma example](../../../../crates/forma-jepa/examples/dock_clearance.rs) with `cargo build --release --locked -p forma-jepa --example dock_clearance`. From the worktree root, run the [experiment](../../exp2_clearance_docking.py) with `experiments/cleanjepa/.venv/bin/python experiments/cleanjepa/exp2_clearance_docking.py --device mps --cache /tmp/forma-docking2-features --out experiments/cleanjepa/results/exp2_clearance_docking`. CPU and CUDA are also accepted.

[Scores and confidence intervals](scores.json) · [Held-out action choices and exact audit matrix](heldout_decisions.npz)
