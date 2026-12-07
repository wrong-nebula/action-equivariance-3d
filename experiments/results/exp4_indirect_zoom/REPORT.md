# Calibrated two-view bore magnification

The calibrated crop improved the trained encoder by 18 individual decisions on test and nine on confirmation. The trained-versus-random difference changed sign between panels, and both paired intervals included zero. The seed-99 encoder gained from the same magnification on both panels.

Each camera observes the drilled side. Rectification aligns the textured plate surface across views. The bore departs from that plane, giving a residual whose peak selects the center of two fixed 40 px crops. Each crop is magnified 3.2× for the frozen encoder. This method has access to camera calibration and known stock dimensions.

| Panel | Model | Full frame | Calibrated zoom | Zoom change, percentage points (95% CI) | Blind / through recall |
|---|---|---:|---:|---:|---:|
| Test | Trained | 257/512 | 275/512 (53.7%) | +3.5 (+1.4 to +5.7) | 55.1% / 52.3% |
| Test | Random | 259/512 | 272/512 (53.1%) | +2.5 (+1.0 to +4.3) | 40.6% / 65.6% |
| Confirmation | Trained | 260/512 | 269/512 (52.5%) | +1.8 (-0.4 to +3.9) | 54.3% / 50.8% |
| Confirmation | Random | 255/512 | 272/512 (53.1%) | +3.3 (+1.2 to +5.5) | 37.1% / 69.1% |
| Reconstruction | Trained | 65/128 | 67/128 (52.3%) | +1.6 (-2.3 to +5.5) | 56.2% / 48.4% |
| Reconstruction | Random | 64/128 | 65/128 (50.8%) | +0.8 (-3.1 to +4.7) | 32.8% / 68.8% |

The trained-minus-seed-99 comparison within the calibrated zoom used the same 4,000 paired whole-geometry bootstrap resamples.

- Test gave +0.6 percentage points (95% interval -1.6 to +2.7).
- Confirmation gave -0.6 percentage points (95% interval -2.7 to +1.8).
- Reconstruction gave +1.6 percentage points (95% interval -2.3 to +6.2).

## Localization and available evidence

| Panel | Estimated center inside the true bore radius | Median error (CAD units) | Trained correct when a blind floor was visible | Trained correct when both views obscured the floor |
|---|---:|---:|---:|---:|
| Test | 493/512 | 0.118 | 142/246 | 133/266 |
| Confirmation | 484/512 | 0.128 | 145/264 | 124/248 |
| Reconstruction | 120/128 | 0.118 | 33/60 | 34/68 |

An independent CAD audit determined floor visibility after scoring. It also identified pairs with two byte-identical input frames. Every trained and random readout produced the same binary decision for both siblings in those pairs. Interpolation changes sampling scale and supplies no additional sensor observations.

![Calibration and magnification on the first validation image](zoom_example.png)

The primary full-frame comparison used identical geometry splits, encoders, grayscale preprocessing, fit-only token whitening, BCE head architecture, optimizer and validation selection. Each encoder retained one threshold across test, confirmation and reconstruction. This is a prospective secondary comparison on panels used earlier for the full-frame experiments. The fit-only localization search used the 96 geometry centers specified in the protocol. No held-out CAD parameter, paired sibling or reference image entered inference.

Run the experiment and regenerate this report from the worktree root.

```bash
experiments/cleanjepa/.venv/bin/python experiments/cleanjepa/colab_scale_exp4/indirect_bore_zoom.py --device mps
experiments/cleanjepa/.venv/bin/python experiments/cleanjepa/colab_scale_exp4/report_indirect_zoom.py
```

[Protocol](PROTOCOL.md) · [Selection](selection.json) · [Scores and comparisons](scores.json) · [Visibility checks](visibility.json) · [Reconstruction calls](reconstruction_calls.json) · [Experiment code](../../colab_scale_exp4/indirect_bore_zoom.py)
