# Reconstructing tilted plates at the acquired view

Across 64 fresh plates, the matched trained camera selector and topology head scored **0.743 bore IoU** and **37/64 correct topologies**. The matched random-weight selector and head scored **0.765** and **40/64** at the same 192-image budget. The trained pipeline recovered 22/32 blind and 15/32 through bores. The random-weight pipeline recovered 17/32 and 23/32, respectively.

| Camera policy | Trained head IoU / correct | Random head IoU / correct | Free IoU / correct | Always blind IoU | Always through IoU |
|---|---:|---:|---:|---:|---:|
| Trained | 0.743 / 37/64 | 0.760 / 38/64 | 0.719 / 33/64 | 0.719 | 0.698 |
| Random | 0.728 / 37/64 | 0.765 / 40/64 | 0.716 / 33/64 | 0.715 | 0.699 |
| Fixed | 0.592 / 33/64 | 0.614 / 33/64 | 0.562 / 32/64 | 0.562 | 0.661 |
| Uniform | 0.623 / 33/64 | 0.641 / 33/64 | 0.606 / 32/64 | 0.604 | 0.684 |

The chosen view would expose some of the blind floor on 64/64 trained, 64/64 random, 32/64 fixed and 26/64 uniform trials. The trained and random selectors chose the same azimuth in 58/64 trials. This post hoc visibility check uses the blind member's matching geometry for both individual trials.

The constants are each correct on half of the balanced panel. Free topology ranks candidates by their match to the acquired image. The paired comparisons below use 10,000 bootstrap samples of complete geometry pairs.

| Comparison | Change in bore IoU [95% interval] | Correct topology change, percentage points [95% interval] |
|---|---:|---:|
| Matched trained minus matched random | -0.0226 [-0.0511, +0.0041] | -4.7 [-10.9, +1.6] |
| Trained minus fixed selector, trained head | +0.1509 [+0.0837, +0.2212] | +6.2 [-1.6, +14.1] |
| Trained minus uniform selector, trained head | +0.1194 [+0.0523, +0.1922] | +6.2 [-4.7, +17.2] |
| Trained minus random selector, trained head | +0.0142 [-0.0071, +0.0462] | +0.0 [+0.0, +0.0] |
| Trained minus random head, trained selector | -0.0177 [-0.0456, +0.0072] | -1.6 [-9.4, +6.2] |
| Trained minus free topology, same trained selector | +0.0232 [-0.0273, +0.0758] | +6.2 [-3.1, +15.6] |
| Trained minus fixed selector, free topology | +0.1577 [+0.0910, +0.2237] | +1.6 [+0.0, +4.7] |
| Trained minus uniform selector, free topology | +0.1139 [+0.0398, +0.1834] | +1.6 [+0.0, +4.7] |

The four unconditionally fixed azimuth choices gave unconstrained bore IoUs of 0.677, 0.647, 0.665, 0.562. Using the true blind CAD to choose the largest visible floor area per pair gave 0.713 unconstrained IoU. Choosing retrospectively using ground-truth geometric overlap for each pair achieved 0.780. Allowing a separate oracle angle per individual achieved 0.835. These hindsight diagnostics use all four angles.

## Inputs, budget and checks

A policy sees the first RGB image and chooses one of four world-camera follow-ups. The evaluation charges two target observations, one registered stock render at the chosen angle and 189 candidate renders at exactly that angle. The first seven rounds score 24 proposals each and the final round scores 21. Precomputation of the offline alternatives gives identical proposals and bounded actions to every arm. The selector receives only the first RGB image and the world-camera menu. The classifier shares the already charged stock image with the inverse scorer and uses it to center its acquired-view crop. Numeric pose, material and lighting calibrations are withheld from the learned components. The simulation for edit scoring receives the calibrated world light, pose, camera, texture, finish and stock. Target states are used to produce observations and for final grading.

Bore IoU measures overlap of the removed 3D volume. The calibrated placement is the same rigid transform for target and reconstruction, so its application preserves this overlap and the stock volume. The renderer reproduced the native panel observations of the first pair at every action, and grossly different proposals gave different images. All 24 individually replayed edit histories agreed with batched search. Native watertightness, genus, solid volume and CSG checks covered all targets and final edits. Maximum absolute volume discrepancy was 4.9e-15. The maximum absolute bore-IoU discrepancy was 2.7e-15.

```sh
src=experiments/cleanjepa/colab_scale_exp4/active_pose_bore_reconstruct.py
for v in 0 1 2 3; do
  python "$src" precompute --view "$v" --forma /path/to/forma
done
python "$src" evaluate
```

[Protocol](PROTOCOL.md) · [Numerical results](summary.json) · [Selected endpoints](selected.json) · [Camera selection study](../exp4_active_pose_bores/REPORT.md)
