# Experiment 4 extension · 3D shape from RGB under changes of view

With a readout fitted on both original and calibration views, the extended encoder ranked the through-bore above its matched blind pocket in **74.9%** of shifted pairs, versus **69.2%** for the original encoder (paired difference +5.7 percentage points, 95% interval +1.4 to +9.6). With an original-view-only readout, the shifted pair score was 55.2%. All four numerical probes had negative R² on the combined camera and finish shift. On 512 fresh pairs the calibrated readout ranked 72.5% correctly. Its validation-fitted threshold classified 50.0% of individual images correctly. [Independent confirmation](../exp4_pair_confirmation/REPORT.md)

The original CAD encoder saw 512,000 frames. This run initialized from its weights and trained for another 4,096 steps on 1,048,576 frames (262,144 disjoint four-frame clips). The docking encoder was not part of this continuation. The CAD encoder saw **1,560,576 frames in total**.

The 12-layer ViT-Tiny used the same 128 px inputs, full patch set, Muon and SIGReg (0.06). The optimizer and learning-rate schedule restarted at initialization. The first Colab VM ended after the saved midpoint. Training resumed from step 2,048 weights with fresh optimizer moments, the globally scheduled learning rate and the next unused stream chunk. AdamW and Muon used peak learning rates of 0.0003 and 0.003. Training seed 4183 supplies a disjoint stream. For 75% of episodes in expectation, a real camera sampled an azimuth and an elevation of 28–70°, and the part had a uniform gray finish without backing. Camera and finish stayed fixed throughout each edit trajectory. The remaining episodes used the original rendering. Actions entered the predictor during training. The shape probes received RGB only.

## Held-out shape test

Each pair has the same bore center, radius and outer plate. One member has a blind pocket and the other a through-bore. There are 640 fit pairs, 192 validation pairs and 512 test pairs with disjoint geometry. A linear ridge readout per numerical target was fitted on the original view. Regularization was selected on validation data. The topology measure ranks each matched pair by predicted breakthrough, splitting ties evenly. Chance is 50%. The four numerical measures are R²; a negative score means the readout has more squared error than predicting the test mean. Edge ligament is the shortest planar distance between the primary bore and the plate boundary.

Test cameras use 18°, 22°, 76° or 80° elevation. In the original rendering the green backing can be seen through the hole. Finish changes remove the bore color and the green backing together. In the last condition an extra blind bore is placed across the plate, leaving the primary bore unchanged. The test contains a new construction within this plate family. All labels are checked on the actual watertight mesh. The second bore has fixed radius and depth, so it subtracts a constant from volume and section area. A lower R² can reflect this systematic offset.

| Condition | Encoder | Radius R² | Edge ligament R² | Volume R² | Section area R² | Breakthrough pair accuracy |
|---|---|---:|---:|---:|---:|---:|
| Original rendering | Original | 0.999 | 0.992 | 0.993 | 0.902 | 92.6% |
| Original rendering | Extended | 0.999 | 0.992 | 0.881 | 0.671 | 87.7% |
| New camera only | Original | -8.573 | -14.659 | -18.403 | -16.054 | 69.5% |
| New camera only | Extended | -2.487 | -12.134 | -695.575 | -543.818 | 59.6% |
| Uniform material, backing removed | Original | -21.436 | -30.120 | -2.821 | -3.022 | 74.4% |
| Uniform material, backing removed | Extended | 0.122 | -16.507 | -500.157 | -1923.277 | 82.8% |
| Camera and finish | Original | -29.518 | -37.064 | -34.166 | -85.851 | 52.8% |
| Camera and finish | Extended | -4.981 | -22.165 | -1122.940 | -1651.471 | 55.2% |
| Camera, finish and second bore | Original | -29.988 | -36.926 | -32.442 | -69.056 | 57.3% |
| Camera, finish and second bore | Extended | -4.600 | -21.985 | -1117.673 | -1568.914 | 55.6% |

![Shape transfer measurements](shape_transfer.png)

## Controls and uncertainty

The under-camera-and-finish comparison below includes an 8×8 RGB average-pooling baseline (192 inputs) and a seed-99 random encoder. Each method uses the same targets and validation rule. All inputs are standardized using fit-set feature statistics. Reference-only readouts can extrapolate strongly when lighting, camera or background changes. The calibrated readout also sees one bare in-range camera per fitting shape, with separate validation examples. Its test set and encoder weights are unchanged.

| Model | Reference-only radius R² | Calibrated radius R² | Reference-only breakthrough | Calibrated breakthrough | Top-10 retrieval, reference gallery |
|---|---:|---:|---:|---:|---:|
| Pixels | -21517.337 | -279.926 | 30.2% | 31.0% | 2.1% |
| Untrained | -14.703 | -16.971 | 47.8% | 71.0% | 2.1% |
| Original | -29.518 | -1.934 | 52.8% | 69.2% | 2.2% |
| Extended | -4.981 | -112.473 | 55.2% | 74.9% | 2.6% |

Retrieval asks the model to identify the exact same part across views among 512 same-topology gallery entries. Chance top-10 is 1.95%. The representation is centered on the fitting set and ranked by cosine similarity. The raw predictions, all scores, and paired 95% intervals using 1,000 shape-group bootstrap resamples are saved. Intervals describe uncertainty over test geometries for this training run.

| Checkpoint | Extra frames | Original view breakthrough | Camera + finish breakthrough | Calibrated camera + finish breakthrough |
|---|---:|---:|---:|---:|
| Original | 0 | 92.6% | 52.8% | 69.2% |
| 512 more steps | 131,072 | 91.4% | 18.1% | 47.8% |
| 2,048 more steps | 524,288 | 87.1% | 22.8% | 70.8% |
| Final | 1,048,576 | 87.7% | 55.2% | 74.9% |

## Can a camera see a hidden pocket?

A separate confirmatory panel uses 400 fitting, 128 validation and 384 test pairs. Both members have a blind pocket drilled from below. Only the radius changes within a pair. A probe fits the radius from either upper views or underside views. Test poses are drawn independently. Pixel equality is checked before encoding. Identical renders share a prediction. For the pair-ranking task, an identical pair permits only a tie.

| Model | Upper-view radius R² | Upper-view ranking | Underside radius R² | Underside ranking |
|---|---:|---:|---:|---:|
| Pixels | -0.003 | 49.0% | 0.512 | 99.2% |
| Untrained | -0.044 | 50.5% | -0.013 | 63.3% |
| Original | -0.030 | 50.1% | 0.046 | 78.6% |
| Extended | -0.037 | 48.0% | -0.016 | 70.8% |

342/384 upper-view pairs had byte-identical RGB, giving a maximum possible upper-view pair score of 55.5% on this panel. The corresponding count below was 0/384.

Across all upper-view pairs, at most 33 of 16,384 pixels differed within a pair, and the largest single-channel difference was 178 on the 0–255 scale.

## Reproduction

Build the release `forma-jepa` binary. Run [the CAD continuation](../../colab_scale_exp4/continue_cad_vision.py) using the original 512k-CAD-frame checkpoint, a new output directory and the binary. For the main evaluation, run [shape transfer](../../colab_scale_exp4/shape_transfer.py) with `extract` and `score`, passing the same feature cache and extended checkpoint. Run the [hidden-pocket test](../../colab_scale_exp4/hidden_bore.py) with `extract` and `score` in its own cache. The final protocol uses one continuation seed and changes both data volume and rendering diversity. It does not isolate the effect of either intervention on its own.

[Full scores and checkpoint hashes](scores.json) · [Calibrated probes](calibrated/scores.json) · [Hidden-pocket metrics](hidden_bore.json) · [First-segment log](training_first_segment.log) · [Midpoint weights](step_2048/cad3d_midpoint.pt) · [Second-segment log](training.jsonl) · [Checkpoint](cad3d_extended.pt)
