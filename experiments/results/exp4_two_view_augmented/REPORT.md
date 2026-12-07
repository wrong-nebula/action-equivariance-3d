# Broader camera and finish variation improves frozen bore classification

The extended CAD encoder's two-view readout improved from **267 to 337 correct out of 512** on the original held-out panel when trained on randomized camera rigs and finishes. On independent confirmation geometries, rigs and finishes, it improved from **256 to 317 out of 512**. The increases were 13.7 percentage points (paired 95% interval 10.9–16.8) and 11.9 points (9.4–14.6). Both panels used the same validation-selected threshold, 0.49371.

On the original panel the augmented head correctly classified 174/256 blind bores and 163/256 through bores. On confirmation it classified 102/256 blind bores and 215/256 through bores. The through-bore recall increased substantially across panels while blind-bore recall fell. The CAD encoder reached 61.9% two-view accuracy on confirmation. The untrained ViT reached 79.9% and pooled RGB reached 79.5% under the same training protocol.

| Frozen image features | Views | Original test, fixed → augmented | Independent confirmation, fixed → augmented |
|---|---|---:|---:|
| Extended CAD ViT | Upper | 255 → 266 | 256 → 277 |
| Extended CAD ViT | Lower | 263 → 318 | 256 → 302 |
| Extended CAD ViT | Both | 267 → 337 | 256 → 317 |
| Untrained ViT | Upper | 292 → 295 | 256 → 309 |
| Untrained ViT | Lower | 268 → 388 | 300 → 435 |
| Untrained ViT | Both | 260 → 382 | 306 → 409 |
| Pooled 8×8 RGB | Upper | 256 → 319 | 251 → 314 |
| Pooled 8×8 RGB | Lower | 256 → 398 | 256 → 387 |
| Pooled 8×8 RGB | Both | 259 → 378 | 256 → 407 |

Each count is out of 512 individual shapes. For the augmented CAD readout, adding the lower image to the upper image improved confirmation accuracy by 7.8 percentage points (paired 95% interval 4.5–10.9). Adding the upper image to the lower improved it by 2.9 points (0.4–5.5). Across the separate reconstruction split, the upper and two-view readouts selected the correct topology on 69 and 85 of 128 shapes, respectively. [Reconstruction calls](reconstruction_calls.json)

Both regimes used identical sets of 400 fit pairs and 128 validation pairs. The fixed regime rendered each pair under one of 16 camera–color combinations. The augmentation regime rendered each training pair under 12 independent rigs and colors and each validation pair under four. Both members of a geometry pair shared nuisance conditions. Camera metadata, color, geometry and the matched counterpart were excluded from the readout inputs. Wider sampling also increases the number of images per geometry, so this experiment measures their combined effect. Percentile intervals use 4,000 paired bootstrap draws over whole geometry groups and are conditional on the rigs and finishes evaluated. One frozen encoder checkpoint and one untrained initialization were tested. [Prespecified protocol](PROTOCOL.md)

The fixed-regime decisions exactly reproduced all nine prior classifiers' original test predictions. The saved arrays contain per-shape scores, scalar geometry and group IDs, and the summary includes class-specific counts, thresholds and controls. [Scores and intervals](scores.json) · [Test predictions](test_scores.npz) · [Confirmation predictions](confirmation_scores.npz)

Run `experiments/cleanjepa/.venv/bin/python experiments/cleanjepa/colab_scale_exp4/two_view_augmented.py --device mps` from the worktree root with the release renderer. [Implementation](../../colab_scale_exp4/two_view_augmented.py)
