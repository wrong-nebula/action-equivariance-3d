# Frozen patch classification on textured bores

On individually classified, textured bores under movable lighting, the trained two-view patch system scored **449/512 (87.7%) on test** and **419/512 (81.8%) on independent confirmation**. The matched seed-99 untrained system scored 448 and 416. Trained minus untrained was +0.20 percentage points on test (paired 95% interval −0.39 to +0.98) and +0.59 on confirmation (−0.39 to +1.56). The experiment establishes that the selected views contain shape information across these textures. Its precision leaves any additional benefit from pretraining unresolved.

A ridge readout of the normalized RGB selector weights alone scored **451/512** and **423/512**. On confirmation it correctly classified four more blind bores than the trained patch readout and recovered the same number of through bores. The largest improvement came from selecting where to look. Relative to the legacy flat-color selector with retrained heads, the texture-tolerant selector gained 145 correct decisions on test and 111 on confirmation using the trained encoder.

| Encoder | Two-view features | Test / 512 | Test blind / through | Confirmation / 512 | Confirmation blind / through |
|---|---|---:|---:|---:|---:|
| Trained | Texture-tolerant selector | 449 | 255 / 194 | 419 | 249 / 170 |
| Untrained | Texture-tolerant selector | 448 | 256 / 192 | 416 | 251 / 165 |
| Trained | Legacy flat-color selector | 304 | 132 / 172 | 308 | 176 / 132 |
| Untrained | Legacy flat-color selector | 311 | 159 / 152 | 315 | 205 / 110 |
| Trained | Detector-free patch extrema | 370 | 199 / 171 | 352 | 186 / 166 |
| Untrained | Detector-free patch extrema | 358 | 195 / 163 | 361 | 220 / 141 |
| Trained | Uniform patch average | 359 | 214 / 145 | 347 | 230 / 117 |
| Untrained | Uniform patch average | 362 | 167 / 195 | 347 | 212 / 135 |
| Trained | CLS | 336 | 158 / 178 | 333 | 189 / 144 |
| Untrained | CLS | 353 | 219 / 134 | 326 | 235 / 91 |
| RGB only | Selector weights | 451 | 256 / 195 | 423 | 253 / 170 |

Each panel has 256 blind and 256 through bores. The trained primary head missed 86 through bores and seven blind bores on confirmation. Its accuracy by appearance is below. Each texture has 64 examples per class.

| Texture | Test / 128 | Test blind / through | Confirmation / 128 | Confirmation blind / through |
|---|---:|---:|---:|---:|
| Brushed | 111 | 64 / 47 | 105 | 64 / 41 |
| Mottled | 114 | 64 / 50 | 106 | 62 / 44 |
| Banded | 111 | 63 / 48 | 108 | 61 / 47 |
| Crosshatched | 113 | 64 / 49 | 100 | 62 / 38 |

The selector uses color differences from the image borders to identify an enclosed background-like region. Its fallback measures local luminance differences at two scales inside the estimated plate silhouette. The network receives only the RGB images, with selector weights used to average its 8×8 patch grid. The separate weights-only control scores those weights directly. The detector-free ablation pools the four strongest and weakest responses per native-token channel without the selector. Each classifier uses one or both images of the individual part. No measured geometry, camera metadata, provided mask or reference render enters a prediction.

Both encoders used identical fit and validation images and the same search over layers 6 and 12, linear or radial-basis ridge heads, penalties and thresholds. The trained primary selected layer 6, radial ridge and threshold 0.51216. The untrained primary selected layer 12, radial ridge and threshold 0.53071. Both decisions were fixed before the two held-out panels. Fit used 400 new geometry pairs under four randomized conditions and validation used 128 under two. Test and confirmation used disjoint geometries, rigs and colors, with all four texture families present during fitting and evaluation. Paired intervals resample whole geometry pairs 4,000 times and describe uncertainty conditional on the sampled conditions. [Prespecified protocol](PROTOCOL.md)

On the separate 128-shape reconstruction split, the trained and untrained patch heads both chose the correct topology 113 times. The trained and untrained CLS heads chose it 87 and 92 times. [Reconstruction calls](reconstruction_calls.json)

The report verifier regenerated the test, confirmation and reconstruction panel joins, recomputed all 46 sets of validation-thresholded test and confirmation decisions, and checked every per-texture and per-class count. The JSON includes single-view results, head selections and paired intervals. [Complete scores](scores.json) · [Test predictions](test_scores.npz) · [Confirmation predictions](confirmation_scores.npz)

From the worktree root run `experiments/cleanjepa/.venv/bin/python experiments/cleanjepa/colab_scale_exp4/textured_bore_classifier.py --device mps` to reproduce the run. Pass `--verify-only` to recheck saved outputs without model inference. [Experiment code](../../colab_scale_exp4/textured_bore_classifier.py)
