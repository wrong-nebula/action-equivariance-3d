# Inverse CAD from textured bore images

On 128 fresh plates, the trained patch readout produced mean bore IoU **0.735**. The seed-99 random patch readout reached **0.735**. The paired difference was +0.0000, with a 95% interval of +0.0000 to +0.0000. The trained and random patch readouts selected the same topology and identical edit paths on 128/128 individual parts.

| Topology decision | Bore IoU | Correct topology | Blind correct | Through correct | Solid IoU | Center error | Radius error | Depth error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Trained patch tokens | 0.735 | 113/128 | 64/64 | 49/64 | 0.983 | 0.035 | 0.021 | 0.073 |
| Random patch tokens | 0.735 | 113/128 | 64/64 | 49/64 | 0.983 | 0.035 | 0.021 | 0.073 |
| Trained CLS | 0.659 | 87/128 | 46/64 | 41/64 | 0.977 | 0.042 | 0.033 | 0.127 |
| Random CLS | 0.682 | 92/128 | 59/64 | 33/64 | 0.980 | 0.035 | 0.024 | 0.118 |
| Unconstrained | 0.638 | 77/128 | 63/64 | 14/64 | 0.976 | 0.041 | 0.020 | 0.157 |

Bore IoU measures the intersection over union of removed 3D volumes. Solid IoU includes the surrounding stock. The plate measures 2.60 × 2.00 × 0.64 model units. Depth error measures effective depth inside the stock.

| Trained patch minus comparator | Bore IoU difference [95% interval] | Topology difference in percentage points [95% interval] |
|---|---:|---:|
| Random patch tokens | +0.0000 [+0.0000, +0.0000] | +0.0 [+0.0, +0.0] |
| Trained CLS | +0.0753 [+0.0382, +0.1148] | +20.3 [+14.1, +26.6] |
| Unconstrained | +0.0963 [+0.0537, +0.1413] | +28.1 [+21.1, +35.2] |

The 95% intervals resample complete geometry pairs 10,000 times. Each pair contains a blind and a through bore with identical center, radius and appearance. Scope is the sampled rigs, textures, finishes and lighting. The CAD template, camera and per-group appearance are known to the proposer and its stock renderer. The four classifier arms receive the same two goal images.

Retrospectively supplying the correct topology for every part yields 0.774 bore IoU. The residual error in that diagnostic is geometric fitting error.

## Search and verification

We froze the previous search before scoring the panel. Each policy ranks 24 reachable upper-camera proposals per round for eight rounds, matching the earlier 192-proposal budget. All policies have the same random draws, edit limits, stock reference and objective. Each search produced one path for each possible topology call and one unconstrained path before any classifier decisions were loaded. Each decision selects the corresponding individual path.

The solver reused identical proposed states across counterfactuals and siblings, rendering 34,712 distinct candidates summed over group and round, plus 64 upper stock references. All 6 single-part paths checked on the first pair matched those from batched search. Classifier inference and the two target views are separate from the proposal count.

Native Forma checked the watertightness, topology and volume of 383 distinct target and reconstructed solids. The maximum absolute solid-volume discrepancy was 4.4e-15. Direct native Boolean intersection of 273 distinct target/estimate bore pairs agreed with analytic bore IoU within 3.6e-08.

To reproduce, call the following from the worktree root with the experiment Python environment.

```sh
src=experiments/cleanjepa/colab_scale_exp4/textured_bore_reconstruct.py
python "$src" precompute --forma /path/to/forma
python "$src" strict-budget --forma /path/to/forma
python "$src" evaluate
```

[192-total-image sensitivity](strict_192/REPORT.md) · [Protocol](PROTOCOL.md) · [All paths](branches.json) · [Selected paths](per_part.json) · [Intervals](summary.json) · [Native checks](checks.json) · [Classifier](../exp4_textured_bores/REPORT.md)
