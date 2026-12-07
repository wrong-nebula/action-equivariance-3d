# Reconstructing blind and through bores from two views

Adding an underside RGB view improved reconstruction without a topology classifier. Mean bore IoU rose from **0.660 to 0.702** (paired 95% interval for the gain **0.019 to 0.066**). The optimizer recovered the correct blind/through geometry on **101 of 128** parts, up from **80**. Center and radius errors changed little. Mean effective-depth error fell by 0.030 model units (95% interval for the reduction 0.015 to 0.045).

The most economical improvement came from using the underside to classify the bore, then scoring every proposed edit from the upper view alone. The stock-reference readout improved topology from **98 to 128 correct** and bore IoU from **0.707 to 0.743** at the same 192 candidate renders per part. Also scoring the proposals from below brought bore IoU to 0.756, with an interval for that incremental gain spanning zero. The learned CAD encoder's two-view calls gave 66 correct topologies and a combined IoU gain of 0.011, with an interval spanning zero.

We reconstructed 128 synthetic plates, organized in 64 matched blind/through pairs. Each part had an independent reconstruction starting from the same CAD state. The two siblings shared their bore center, radius, camera rig and uniform surface finish. Each of four held-out camera rigs appeared with each of four held-out finishes.

| Topology call | Images used to score edits | Proposals per step | Bore IoU | Correct topology | Solid IoU | Center error | Radius error | Effective depth error |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| None | Upper | 24 | 0.660 | 80/128 | 0.978 | 0.024 | 0.019 | 0.151 |
| None | Upper + lower | 24 | 0.702 | 101/128 | 0.981 | 0.025 | 0.018 | 0.121 |
| CAD encoder, upper | Upper | 24 | 0.590 | 64/128 | 0.971 | 0.067 | 0.051 | 0.131 |
| CAD encoder, paired | Upper | 24 | 0.622 | 66/128 | 0.975 | 0.030 | 0.028 | 0.164 |
| CAD encoder, paired | Upper + lower | 24 | 0.601 | 66/128 | 0.975 | 0.049 | 0.036 | 0.157 |
| CAD encoder, paired | Upper + lower | 12 | 0.484 | 66/128 | 0.966 | 0.082 | 0.047 | 0.182 |
| Stock comparison, upper | Upper | 24 | 0.707 | 98/128 | 0.982 | 0.023 | 0.022 | 0.099 |
| Stock comparison, paired | Upper | 24 | 0.743 | 128/128 | 0.983 | 0.033 | 0.026 | 0.048 |
| Stock comparison, paired | Upper + lower | 24 | 0.756 | 128/128 | 0.984 | 0.027 | 0.026 | 0.048 |
| Stock comparison, paired | Upper + lower | 12 | 0.593 | 128/128 | 0.972 | 0.075 | 0.046 | 0.064 |

The primary metric is the intersection over union of the removed bore volume. Solid IoU includes the common stock. Center, radius and physical cut-depth errors are in model length units. The plate dimensions are 2.60 × 2.00 × 0.64.

## What the second view changed

| Comparison | Mean change in bore IoU [paired 95% interval] |
|---|---:|
| No topology call, adding the lower image to edit scoring | +0.042 [+0.019, +0.066] |
| CAD encoder, change only the topology call | +0.033 [-0.027, +0.090] |
| CAD encoder, also score edits with the lower image | -0.022 [-0.042, -0.005] |
| CAD encoder, combined change | +0.011 [-0.050, +0.071] |
| CAD encoder, combined change at equal proposal-render budget | -0.106 [-0.168, -0.042] |
| Stock comparison, change only the topology call | +0.036 [+0.007, +0.065] |
| Stock comparison, also score edits with the lower image | +0.013 [-0.005, +0.033] |
| Stock comparison, combined change | +0.049 [+0.020, +0.079] |
| Stock comparison, combined change at equal proposal-render budget | -0.114 [-0.168, -0.059] |

The intervals resample the 64 matched geometry pairs 10,000 times. Their scope is the tested camera and finish mixture. Constraining topology forces the estimator to cross or stay below the through-depth threshold. A correct final topology in those arms measures the upstream decision. Bore IoU tests how precisely the search also recovered center, radius and depth.

## Budget and calibration

Every estimator executed eight reachable CAD edits. The full arms considered 24 candidates per round, corresponding to 192 proposal renderings for upper-only scoring and 384 for paired scoring. The reduced paired arm rendered 12 candidates in each view per step, totaling 192. Its candidate menu retained the incumbent and ten axis/depth moves, leaving just one mixed-coordinate random move per round. Eleven fixed slots also leave thirteen random moves in the full menu. The 12-candidate result depends on retaining those fixed slots when cutting the budget. Using paired topology calls with upper-only scoring provides a direct comparison at identical proposal cost and search breadth. The budget counts are per policy without caching. The implementation reused identical proposals across arms and siblings without sharing target observations or scoring information. Acquiring a second target image costs one extra render per part. The search stock calibration costs one image per camera and finish, totaling 16 for an upper-only study and 32 for two views. Classifier training and inference are separate.

All methods received the stock dimensions, editable CAD family, renderer, camera poses, finishes and rendering conditions. The objective compares RGB values and the first two spatial moments of the difference from registered stock. The paired objective averages the two per-view scores. The CAD encoder supplies a linear prediction on frozen features. The stock comparison is a separate, calibrated pixel method. Rendering another view reveals the underside of the plate, where a through-bore exit can be visible. These tests cover one circular bore in uniform synthetic stock.

## Verification and reproduction

We rebuilt target and final states in Forma, verified watertight topology, and checked mesh volumes against analytic 24-sided bore volumes. The maximum absolute solid-volume difference across all runs was 4e-15. Independently intersecting the 3D bore solids with the Rust CLI reproduced the analytic bore IoUs within 3e-08. The upper-only unconstrained paths matched exactly across all three runs.

From the worktree root, invoke the following commands with the experiment Python environment and a release build of forma-jepa.

```sh
src=experiments/cleanjepa/colab_scale_exp4/two_view_reconstruct.py
results=experiments/cleanjepa/results
python "$src"
python "$src" --free-pair --out "$results/exp3_two_view/free_pair"
python "$src" --calls "$results/exp4_two_view_metrology/reconstruction_calls.json" --out "$results/exp3_two_view/metrology"
```

Run the script with `--verify-intersections /path/to/forma` and each output directory to repeat the independent intersection audit. Each run stores the target, entire bounded edit path, topology call, feature metrics and final solid IoU per part in `per_part.json`. Per-topology strata and paired intervals are in `summary.json`. [Protocol](PROTOCOL.md) · [Learned classifier](../exp4_two_view/REPORT.md) · [Stock metrology](../exp4_two_view_metrology/REPORT.md)
