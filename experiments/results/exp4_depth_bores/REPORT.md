# Predicting effective depth and bore topology

Adding individual depth supervision **increased error on blind bores** for the frozen CAD encoder. Mean absolute depth error (MAE) rose from 0.1177 to **0.1264 CAD units** on test and from 0.1283 to **0.1348** on independent confirmation. The paired increases were 0.0087 (95% interval 0.0053–0.0120) and 0.0065 (0.0035–0.0095). A constant prediction of 0.35, the published midpoint for a blind bore, gave 0.0503 and 0.0500 error on the same blind shapes.

| Frozen features and supervision | Blind MAE, test | Blind MAE, confirmation | All-depth MAE, test | All-depth MAE, confirmation | Topology correct, test / 384 | Topology correct, confirmation / 384 | Confirmation blind / through correct, each / 192 |
|---|---:|---:|---:|---:|---:|---:|---:|
| CAD encoder, metric depth | 0.1264 | 0.1348 | 0.1248 | 0.1256 | 228 | 232 | 158 / 74 |
| CAD encoder, topology only | 0.1177 | 0.1283 | 0.1249 | 0.1251 | 233 | 234 | 140 / 94 |
| Untrained encoder, metric depth | 0.1220 | 0.1177 | 0.1324 | 0.1320 | 225 | 220 | 87 / 133 |
| Untrained encoder, topology only | 0.1035 | 0.0996 | 0.1343 | 0.1327 | 231 | 227 | 103 / 124 |

The trained depth head overestimated blind depth by 0.1204 CAD units on average on test and 0.1327 on confirmation. The mean predicted confirmation depth for blind shapes was 0.4816, above the deepest possible blind cut of 0.45. The model makes an independent numeric prediction even when its topology head calls a shape through. The blind metric includes all true blind cases. The 0.35 reference uses the prior for blind shapes and serves as a conditional depth benchmark.

On confirmation the trained depth head classified 232/384 shapes and the matched untrained depth head classified 220/384. The trained-minus-untrained accuracy difference was 3.13 percentage points (paired 95% interval −0.52 to +6.51). The trained head's blind-depth error exceeded the untrained head's by 0.0172 CAD units (0.0078–0.0265) on that panel and by 0.0044 (−0.0048 to +0.0138) on test. These heads showed modest topology discrimination. Neither produced accurate individual blind depths on both panels.

## What changed in the training targets

Every arm received the same first RGB image and the same independently prescribed second camera, with the blind floor geometrically visible. A registered render of uncut stock located the second-image crop. The classifier kept the observed RGB values inside the fixed 40×40-pixel field. This requires two observations of the target part and one calibrated blank-stock reference. The classifier received no scalar location, radius, pose, camera angle, true depth or sibling image. An audit found a difference of at least eight channel levels on at least four pixels in the two siblings' second images for 179/192 test pairs and 185/192 confirmation pairs. [View and geometry audit](../exp4_depth_panel/REPORT.md)

A seed-99 untrained ViT matched the trained encoder architecture. Every arm used the same PCA fitting rule, shared patch readout architecture, initialization, optimizer, validation epoch schedule, and threshold-selection procedure. Binary targets were identical. The numeric head in the metric-supervised arm learned the actual effective depth for every training part, with every through cut clipped to stock thickness 0.64. The topology-only arm learned class prototypes, 0.35 for all blind and 0.64 for all through. No arm used a geometry-dependent correction at inference. Selection used the corresponding validation targets. All four heads selected epoch 20. Intervals use 4,000 paired resamples of whole matched geometry groups. These data cover textured synthetic single-bore plates with blind depths in 0.25–0.45. [Prespecified protocol](PROTOCOL.md)

## Reproduction and saved predictions

The per-individual files contain a continuous depth and a through decision from each arm, with state and group identifiers for joining. The 128-shape reconstruction split is independent of both held-out classification panels. The verifier checked all joins, thresholds, class counts, blind and overall depth errors and paired intervals. Replaying the four snapshots on CPU for eight reconstruction shapes reproduced all 32 binary decisions and matched the MPS depths within 0.000006 CAD units. [Test forecasts](test_calls.json) · [Confirmation forecasts](confirmation_calls.json) · [Reconstruction forecasts](reconstruction_calls.json) · [Complete metrics](scores.json)

From the worktree root run `experiments/cleanjepa/.venv/bin/python experiments/cleanjepa/colab_scale_exp4/depth_bore_classifier.py --device mps`. Use `--verify-only` to recheck the archives. The source provides `capture` and `score_captures` for new observations using the same calibrated RGB inputs and saved heads. [Experiment code](../../colab_scale_exp4/depth_bore_classifier.py)
