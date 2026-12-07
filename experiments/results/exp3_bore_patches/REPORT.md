# Predicting topology before inverse CAD reconstruction

The trained patch readout scored **0.757 bore IoU** and recovered **125/128** topologies. The same pipeline with seed-99 random encoder weights scored **0.757** and **126/128**. The paired interval for the trained-minus-random IoU difference was [-0.0048, +0.0054].

On a new panel of 128 plates, each classifier received upper and underside RGB images. Its predicted blind/through decision constrained eight physical CAD edits. The visual objective scored every candidate with the upper camera. Each arm received 192 proposal renderings per part.

| Decision source | Bore IoU | Blind correct | Through correct | Total correct | Solid IoU | Center error | Radius error | Depth error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Trained patch tokens | 0.757 | 64/64 | 61/64 | 125/128 | 0.982 | 0.035 | 0.032 | 0.037 |
| Random patch tokens | 0.757 | 64/64 | 62/64 | 126/128 | 0.982 | 0.034 | 0.032 | 0.039 |
| Trained CLS | 0.693 | 46/64 | 50/64 | 96/128 | 0.978 | 0.051 | 0.040 | 0.070 |
| Random CLS | 0.726 | 64/64 | 46/64 | 110/128 | 0.981 | 0.038 | 0.033 | 0.055 |
| Unconstrained | 0.685 | 63/64 | 17/64 | 80/128 | 0.976 | 0.028 | 0.029 | 0.114 |

Bore IoU measures the overlap of the removed 3D volumes. Solid IoU includes the surrounding stock. Center, radius and effective-depth errors are in model units. The plate measures 2.60 × 2.00 × 0.64.

| Trained patch minus comparator | Change in bore IoU [95% interval] | Change in correct topology, percentage points [95% interval] |
|---|---:|---:|
| Random patch tokens | -0.00005 [-0.0048, +0.0054] | -0.8 [-3.1, +1.6] |
| Trained CLS | +0.06411 [+0.0397, +0.0899] | +22.7 [+16.4, +28.9] |
| Unconstrained | +0.07281 [+0.0365, +0.1094] | +35.2 [+29.7, +40.6] |

The intervals use 10,000 paired bootstrap draws over the 64 matched geometry pairs. Each blind/through pair shared its center, radius, cameras and finish. These intervals apply to the four tested rigs and four finishes. Every classifier used both views and the same geometry scoring. A correct final topology in a constrained arm reflects its upstream call. Selecting the true topology retrospectively for each part gave mean bore IoU 0.761. The remaining error in that diagnostic comes from continuous geometry fitting.

## Controls and independent checks

For each part we precomputed the deterministic trajectories for forced blind, forced through and unconstrained optimization before loading predictions. Classifiers selected a path by their decision on that individual part. At decision time the solver received target RGB, stock RGB, camera and finish calibration and a group seed. Ground-truth CAD parameters were used to generate observations and to grade finished reconstructions.

All 12 trajectories on the first two matched pairs exactly reproduced the original fitter when called directly. The implementation rendered 36,073 distinct upper-view proposals summed over pair and round after reusing identical proposals across counterfactuals. The online cost of any one policy was 24 candidates in each of 8 rounds. All classifiers shared the same two target views, and upper-image scoring reused 16 stock references across the panel.

Forma checked watertightness, genus and volume on 394 distinct target/final solids. The largest absolute volume discrepancy was 4e-15. Independent 3D Boolean intersections on 276 distinct target/estimate pairs agreed with bore IoU to 1.9e-08.

The experiment covers a known stock plate and one circular bore. Every arm uses registered stock RGB and an accurate simulator for its edit ranking. Evidence about the classifier comes from changing the readout while holding that search fixed.

To reproduce, run the following with the experiment Python environment from the worktree root.

```sh
src=experiments/cleanjepa/colab_scale_exp4/bore_patch_reconstruct.py
python "$src" precompute --forma /path/to/forma
python "$src" evaluate
```

All native checks, the per-part selected paths and all three possible paths are saved alongside this report. [Protocol](PROTOCOL.md) · [Native checks](checks.json) · [Scores and paired intervals](summary.json) · [Selected paths](per_part.json) · [Classifier experiment](../exp4_bore_patches/REPORT.md)
