# Choosing a second bore view from the first image

With the trained classifier held fixed, the trained camera policy correctly classified **214/384** individual bores on test and **221/384** on independent confirmation. A validation-selected fixed camera gave 207 and 208, a random camera gave 198 and 202, and the first image alone gave 192 on both. On confirmation the active system recovered 111/192 blind and 110/192 through bores. On test it recovered 125/192 blind and 89/192 through bores.

The policy gained **7 correct classifications over fixed on test** (+1.82 percentage points, paired 95% interval −0.78 to +4.43) and **13 on confirmation** (+3.39 points, +0.78 to +5.99). Compared with taking only the first image, the active system gained 22 and 29 correct classifications (+5.73 points, +3.39 to +8.33, and +7.55 points, +4.69 to +10.42). Acquisition also worked with an untrained encoder. Holding the trained classifier fixed, the untrained selector scored 210/384 and 222/384.

| Camera choice | Test, trained classifier | Test, untrained classifier | Confirmation, trained classifier | Confirmation, untrained classifier |
|---|---:|---:|---:|---:|
| First image only | 192 | 192 | 192 | 192 |
| Fixed +45° | 207 | 200 | 208 | 200 |
| Uniform random action | 198 | 197 | 202 | 204 |
| RGB-utility policy, trained | 214 | 209 | 221 | 207 |
| RGB-utility policy, untrained | 210 | 207 | 222 | 208 |
| Classifier-margin policy, trained | 209 | 203 | 218 | 208 |
| Classifier-margin policy, untrained | 205 | 199 | 212 | 207 |

Each count is out of 384. Holding the trained policy's chosen images fixed, the trained classifier beat the untrained classifier by 5 on test (+1.30 points, paired 95% interval −1.82 to +4.43) and 14 on confirmation (+3.65 points, 0.00 to +7.29). The untrained camera selector selecting views for the trained classifier performed similarly to the trained selector. These results support acquiring another view and learning where a visual difference is likely. They provide limited evidence that pretraining itself improves camera selection across panels.

## Did the second view contain more visual evidence?

After all selections and classifications had been recorded, an independent full-menu audit scored each selected view by the pixel difference between the paired blind and through renderings. The oracle column denominator is the mean utility from always choosing the best of the four actions. Relative utility rescales each matched pair's weakest action to zero and strongest to one before averaging. All 192 groups on each panel had nonzero utility range. An individual prediction still receives one image from its own part at the chosen angle.

| Policy | Test, fraction of oracle mean | Confirmation, fraction of oracle mean | Test relative utility | Confirmation relative utility |
|---|---:|---:|---:|---:|
| Fixed +45° | 47.9% | 43.3% | 0.401 | 0.361 |
| Uniform random action | 49.8% | 53.6% | 0.387 | 0.451 |
| RGB-utility policy, trained | 85.4% | 82.0% | 0.767 | 0.768 |
| RGB-utility policy, untrained | 80.5% | 83.4% | 0.717 | 0.792 |
| Classifier-margin policy, trained | 72.8% | 69.8% | 0.635 | 0.626 |
| Classifier-margin policy, untrained | 56.7% | 65.8% | 0.496 | 0.551 |

The trained utility policy recovered 85.4% and 82.0% of the oracle mean across panels. Its advantage over the fixed policy in relative utility was 0.366 on test and 0.407 on confirmation. Better separation of rendered pixels yielded a smaller improvement in individual decisions. [Independent camera audit](camera_utility_audit.json) · [Panel geometry and image controls](../exp4_active_panel/REPORT.md)

## Method and verification

Each part was first seen at a low elevation that hid the bore floor. The policy used first-image grayscale patch features plus known camera angles to choose one of four second-camera azimuths, at +45°, +135°, +225° or +315° relative to the first view. All four options for that part used the same second elevation. Fit included 256 geometries under two nuisance settings. Validation used 96 additional geometries. Fit supervision for the primary policy was within-group RGB separation on those four views. Validation selected its ridge family and penalty. The fixed action maximized validation classification accuracy averaged across both downstream encoders. The alternative margin policies were fitted to validation classifier margins using first descriptors. [Primary protocol](PROTOCOL.md)

Each downstream classifier saw equally many two-view training examples per action. It kept one validation-selected threshold across all six policies. A separate classifier of the same architecture took two copies of the first view. All models used individually rendered RGB without oracle geometry as an input. Both policies, both alternative margin policies and both controls committed their held-out choices before any held-out second image was rendered by the classifier pipeline. Each policy received exactly one second image of its individual part. The evaluator reused the same image when different policies chose the same action. Paired uncertainty intervals resample matched geometry groups, conditional on each panel's tested camera rigs and materials.

The verification pass independently checked recorded choices, per-action capture counts, score thresholds, per-class outcomes and intervals on every panel. The 64-group reconstruction split has the six crossed two-view policies and the dedicated first-only decisions in panel order. [Reconstruction calls](reconstruction_calls.json) · [Test choices](test_committed_choices.json) · [Confirmation choices](confirmation_committed_choices.json) · [Full scores and intervals](scores.json)

From the worktree root, run `experiments/cleanjepa/.venv/bin/python experiments/cleanjepa/colab_scale_exp4/active_bore_classifier.py --device mps --secondary` for the crossed experiment. Run the same script with `--audit-only` after the separate geometry audit to score acquisition utility and recheck saved decisions. [Implementation](../../colab_scale_exp4/active_bore_classifier.py)
