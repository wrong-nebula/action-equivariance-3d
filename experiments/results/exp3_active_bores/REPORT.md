# Active camera selection for bore reconstruction

The matched trained camera selector and topology detector scored **0.605 bore IoU** with first-camera edit scoring, and **0.730** when the edits were scored at its acquired camera. The final models had the correct blind/through topology on **71/128** parts. The evaluation budget in both cases is 192 native images per part.

Each camera policy chooses one of four possible follow-ups from the same initial observation. All four follow-ups have the same elevation within a rig and differ in azimuth. Their common elevation is higher than the first camera's. Both topology heads were evaluated at the same policy choices. The historical solver uses the second image to choose blind or through, then scores edits on the first image. The acquired-camera solver uses the same topology call but scores all edits against that policy's actual second camera, with matching stock calibration.

| Acquisition policy | Trained head, first / acquired IoU | Trained topology | Random head, first / acquired IoU | Random topology |
|---|---:|---:|---:|---:|
| Trained | 0.605 / 0.730 | 71/128 (35 blind, 36 through) | 0.586 / 0.741 | 71/128 (44 blind, 27 through) |
| Random weights | 0.608 / 0.712 | 71/128 (34 blind, 37 through) | 0.598 / 0.733 | 71/128 (44 blind, 27 through) |
| Fixed | 0.579 / 0.672 | 67/128 (41 blind, 26 through) | 0.598 / 0.670 | 68/128 (41 blind, 27 through) |
| Uniform | 0.596 / 0.694 | 67/128 (40 blind, 27 through) | 0.574 / 0.696 | 68/128 (45 blind, 23 through) |
| Task objective, trained | 0.595 / 0.736 | 72/128 (41 blind, 31 through) | 0.575 / 0.730 | 69/128 (40 blind, 29 through) |
| Task objective, random | 0.607 / 0.708 | 72/128 (35 blind, 37 through) | 0.582 / 0.715 | 70/128 (42 blind, 28 through) |

Trained and random-weight selectors use the primary camera objective. Fixed uses one validation-selected action. Uniform is seeded independently of the CAD target. Rows marked task objective use the separately specified validation-calibrated acquisition score.

## What changed the 3D fit

| Paired comparison | Bore IoU change [95% interval] | Correct topology change, percentage points [95% interval] |
|---|---:|---:|
| First-camera scoring, matched trained minus matched random | +0.0070 [-0.0327, +0.0479] | +0.0 [-6.2, +5.5] |
| First-camera scoring, trained minus fixed selector, same trained head | +0.0259 [-0.0055, +0.0597] | +3.1 [-0.8, +7.8] |
| First-camera scoring, trained minus uniform selector, same trained head | +0.0089 [-0.0190, +0.0371] | +3.1 [+0.0, +7.0] |
| First-camera scoring, trained minus random weights selector, same trained head | -0.0034 [-0.0217, +0.0127] | +0.0 [-2.3, +2.3] |
| First-camera scoring, trained minus random head, same trained selector | +0.0194 [-0.0166, +0.0567] | +0.0 [-6.2, +5.5] |
| Acquired-camera scoring, matched trained minus matched random | -0.0034 [-0.0381, +0.0311] | +0.0 [-6.2, +5.5] |
| Acquired-camera scoring, trained minus fixed selector, same trained head | +0.0577 [+0.0234, +0.0945] | +3.1 [-0.8, +7.8] |
| Acquired-camera scoring, trained minus uniform selector, same trained head | +0.0359 [-0.0008, +0.0733] | +3.1 [+0.0, +7.0] |
| Acquired-camera scoring, trained minus random weights selector, same trained head | +0.0178 [+0.0039, +0.0347] | +0.0 [-2.3, +2.3] |
| Acquired-camera scoring, trained minus random head, same trained selector | -0.0116 [-0.0450, +0.0210] | +0.0 [-6.2, +5.5] |
| First-camera scoring, matched trained minus repeated-first trained decoder | +0.0341 [+0.0011, +0.0696] | +5.5 [+1.6, +10.2] |
| First-camera scoring, fixed trained decoder minus repeated-first trained decoder | +0.0081 [-0.0169, +0.0339] | +2.3 [+0.0, +5.5] |
| Acquired minus first scoring, matched trained | +0.1248 [+0.0867, +0.1653] | +0.0 [+0.0, +0.0] |
| Acquired minus first scoring, fixed selector and trained head | +0.0930 [+0.0469, +0.1403] | +0.0 [+0.0, +0.0] |
| Acquired minus first scoring, trained selector and free topology | +0.1680 [+0.1304, +0.2083] | +3.9 [+0.8, +7.8] |
| Acquired scoring, matched trained minus free topology, same trained selector | -0.0345 [-0.0584, -0.0117] | +1.6 [-3.9, +7.0] |
| Acquired scoring, trained minus random selector, free topology | +0.0100 [-0.0047, +0.0272] | +0.0 [+0.0, +0.0] |
| Acquired scoring, trained minus fixed selector, free topology | +0.0556 [+0.0218, +0.0918] | +2.3 [-0.8, +6.2] |
| Acquired scoring, task-trained minus task-random, matched heads | +0.0212 [-0.0169, +0.0597] | +1.6 [-3.9, +7.0] |
| Acquired scoring, task-trained minus fixed acquisition, same trained head | +0.0640 [+0.0280, +0.1031] | +3.9 [-0.8, +8.6] |

Intervals use 10,000 paired bootstrap draws of whole geometry pairs. The 64 pairs comprise 128 individual decisions, one blind and one through per pair. In constrained arms a second versus first scoring comparison holds the topology decision fixed, so its bore-IoU change measures refitting the continuous bore shape. Comparing two second-view policies under the same head controls for the common elevation change. Estimates apply to the tested panel and selected validation settings.

## Constant and unconstrained controls

| Scoring camera | Free topology IoU / correct | Always blind IoU / correct | Always through IoU / correct |
|---|---:|---:|---:|
| First | 0.596 / 64/128 | 0.579 / 64/128 | 0.583 / 64/128 |
| Acquired by trained | 0.764 / 69/128 | 0.764 / 64/128 | 0.645 / 64/128 |
| Acquired by random weights | 0.754 / 69/128 | 0.754 / 64/128 | 0.635 / 64/128 |
| Acquired by fixed | 0.709 / 66/128 | 0.703 / 64/128 | 0.627 / 64/128 |
| Acquired by uniform | 0.722 / 67/128 | 0.721 / 64/128 | 0.642 / 64/128 |
| Acquired by task objective, trained | 0.765 / 69/128 | 0.764 / 64/128 | 0.642 / 64/128 |
| Acquired by task objective, random | 0.740 / 68/128 | 0.742 / 64/128 | 0.644 / 64/128 |

For an offline diagnostic, we scored unconstrained reconstructions at each possible second angle against the true CAD geometry. The four single-action means in menu order were 0.709, 0.727, 0.716, 0.753. Choosing the best angle retrospectively for each matched pair reached 0.839. Choosing separately with access to each individual's true IoU reached 0.876. These use all four angles and ground truth solely to measure selection headroom.

Each deployed arm uses two target images, one registered stock image at its scoring camera and 189 single-view candidate images. The first seven rounds score 24 proposals and the eighth scores 21. The family, camera poses, uniform finish, texture and illumination are known to the reconstruction renderer. All branches share the same bounded CAD edits and proposal randomness. Native render resolution is 128 × 128. Bore IoU measures overlap of the removed 3D volume. Solid IoU includes the surrounding 2.60 × 2.00 × 0.64 stock.

The benchmark rendered all five possible scoring angles offline so the matched comparisons could reuse identical trajectories. At deployment each arm charges and uses exactly one selected scoring camera for its stock and candidate renders. No target state enters the optimizer or camera decision. When deriving these results the targets were used to produce the goal images and for final grading.

All 30 single-part replayed paths reproduced the batched trajectories. At each camera our proposal renderer also reproduced the panel renderer's goal pixels exactly on the first pair. Independent mesh-volume checks had maximum absolute error 4.9e-15. Native mesh invariants confirmed watertightness and genus for every target/final state. Independent native Boolean intersections reproduced the removed-bore IoUs within 9e-08.

Full paired effects, per-topology strata and continuous errors are in the numerical summary. Each selected endpoint references its camera and branch in the five full trajectory files.

```sh
src=experiments/cleanjepa/colab_scale_exp4/active_bore_reconstruct.py
for v in first 0 1 2 3; do
  python "$src" precompute --view "$v" --forma /path/to/forma
done
python "$src" evaluate
```

[Frozen protocol](PROTOCOL.md) · [Numerical results](summary.json) · [Selected endpoints](selected.json) · [Individual camera and detector study](../exp4_active_bores/REPORT.md)
