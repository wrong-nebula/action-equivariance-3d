# Frozen patch features for blind and through bores

Averaging the CAD encoder's patch tokens around an RGB-detected bore region correctly classified **498/512 individual shapes** on the test panel and **509/512** on independent confirmation. The corresponding seed-99 untrained encoder scored **505/512** and **507/512**. The trained encoder's paired accuracy difference was −1.37 percentage points on test (95% interval −3.13 to +0.39) and +0.39 on confirmation (−0.59 to +1.37). These panels show a large benefit from localizing the bore region. They leave the effect of pretraining unresolved.

| Encoder | Features | Test correct / 512 | Test blind / through correct | Confirmation correct / 512 | Confirmation blind / through correct |
|---|---|---:|---:|---:|---:|
| Trained | Localized patches | 498 | 256 / 242 | 509 | 256 / 253 |
| Untrained | Localized patches | 505 | 250 / 255 | 507 | 254 / 253 |
| Trained | Uniform patch average | 377 | 167 / 210 | 424 | 218 / 206 |
| Untrained | Uniform patch average | 376 | 210 / 166 | 390 | 167 / 223 |
| Trained | CLS token | 391 | 186 / 205 | 386 | 212 / 174 |
| Untrained | CLS token | 430 | 255 / 175 | 422 | 220 / 202 |

Each row uses upper and lower images of the same shape. Each class contains 256 shapes per panel. On confirmation the trained localized readout beat uniform pooling by 16.6 percentage points (95% interval 13.7 to 19.5) and the CLS readout by 24.0 points (20.9 to 27.1).

The lower camera supplied most of the useful evidence. On confirmation the trained localized readout classified 393/512 from the upper view alone and 511/512 from the lower view alone. The untrained localized readout classified 378 and 511 respectively. A separate control fed only the RGB selector's normalized spatial weights to a ridge classifier. It correctly classified 510/512 two-view test shapes and 511/512 confirmation shapes. An enclosed region on the underside is already informative in this synthetic setting. The token readouts receive these weights only through their weighted feature averages. [Selector control](../exp4_bore_patch_localizer/REPORT.md)

The two encoders shared all images, normalized localizer weights and validation criteria. Each descriptor was a 192-coordinate token or weighted mean. The two-view heads concatenated these descriptors. Fit used 400 independent geometry groups under four randomized conditions. Validation used 128 additional groups under two conditions. For both encoders, the selection considered blocks 6 and 12, linear and 256-center radial-basis ridge heads, the same five penalties, and validation-set thresholds. The trained localized head selected block 6 and linear ridge (threshold 0.42284). The untrained localized head selected block 12 and radial-basis ridge (0.36133). The selected heads and thresholds stayed fixed for both 256-pair evaluation panels and for reconstruction. Intervals resample whole matched pairs and are conditional on the sampled camera rigs and finishes. These results cover synthetic single-bore plates. [Prespecified protocol](PROTOCOL.md)

On the 128 additional reconstruction shapes the trained and untrained localized readouts chose the correct topology 125 and 126 times. Their CLS controls did so 96 and 110 times. The reconstruction file contains the four independent two-view decisions per shape. [Reconstruction calls](reconstruction_calls.json)

The saved score arrays retain geometry, group identifiers and one score per image or view pair. The JSON records thresholds, per-class counts, selected layers and heads, and paired intervals. All calls were checked against their stored scores and thresholds. A CPU check on eight confirmation images agreed with the MPS descriptors to within 0.000003 for both encoders. [All scores](scores.json) · [Test predictions](test_scores.npz) · [Confirmation predictions](confirmation_scores.npz)

Run `experiments/cleanjepa/.venv/bin/python experiments/cleanjepa/colab_scale_exp4/bore_patch_classifier.py --device mps` at the worktree root with the release renderer. Alternate random initializations can use `--models random --random-seed N --out DIRECTORY`. [Experiment code](../../colab_scale_exp4/bore_patch_classifier.py)
