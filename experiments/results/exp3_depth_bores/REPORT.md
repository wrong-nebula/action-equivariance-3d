# Can predicted physical depth improve inverse CAD?

All 128 parts used the same prescribed second camera for their matched pair. Every estimator received two target views and a single matched second-view stock reference shared with the classifier, and rendered 189 candidate edits at that camera. Unconstrained inverse rendering achieved **0.785 bore IoU** and 75/128 correct topologies.

The paired 95% interval for the individualized guide versus the fixed-depth guide included zero for all 8 heads. The highest guided mean was 0.775 for topology-tuned random encoder.

| Prediction source | Raw depth MAE / blind MAE | Correct topology, blind + through | Bore IoU, gate / fixed guide / predicted guide | Predicted-guide fit depth MAE / blind MAE | Parts choosing an injected candidate |
|---|---:|---:|---:|---:|---:|
| Trained encoder, physical-depth head | 0.127 / 0.145 | 52 + 20 = 72/128 | 0.755 / 0.750 / 0.749 | 0.105 / 0.099 | 52/128 |
| Trained encoder, topology head | 0.128 / 0.132 | 48 + 29 = 77/128 | 0.738 / 0.743 / 0.743 | 0.102 / 0.113 | 52/128 |
| Random encoder, physical-depth head | 0.137 / 0.122 | 28 + 43 = 71/128 | 0.711 / 0.722 / 0.727 | 0.115 / 0.178 | 59/128 |
| Random encoder, topology head | 0.138 / 0.105 | 28 + 42 = 70/128 | 0.708 / 0.715 / 0.722 | 0.118 / 0.177 | 62/128 |
| Depth-tuned trained encoder | 0.157 / 0.151 | 36 + 30 = 66/128 | 0.714 / 0.720 / 0.723 | 0.125 / 0.159 | 49/128 |
| Topology-tuned trained encoder | 0.152 / 0.179 | 28 + 37 = 65/128 | 0.708 / 0.711 / 0.718 | 0.125 / 0.183 | 64/128 |
| Depth-tuned random encoder | 0.094 / 0.150 | 34 + 56 = 90/128 | 0.744 / 0.758 / 0.764 | 0.089 / 0.150 | 69/128 |
| Topology-tuned random encoder | 0.102 / 0.095 | 49 + 40 = 89/128 | 0.764 / 0.771 / 0.775 | 0.081 / 0.093 | 60/128 |

The gate runs the original search under the model's blind/through decision. The fixed guide spends two existing slots per round on a generic depth target (0.40 for a blind call and stock thickness 0.64 for through). The predicted guide uses the model's own continuous depth for blind calls with the identical slot substitution. Through calls share the same physical trajectories. Raw commands beyond the plate can differ when they produce the same cut. The hard decision stays fixed between the three conditions. Raw depth error uses the numerical value sent by the upstream head, including on through calls. Retrospectively choosing the correctly gated ordinary path for every target gives 0.828 bore IoU.

| Paired comparison | Change in bore IoU [95% interval] | Change in fitted effective-depth MAE [95% interval] | Change in blind-only fitted depth MAE [95% interval] |
|---|---:|---:|---:|
| Trained encoder, physical-depth head, predicted guide minus gate only | -0.0065 [-0.0260, +0.0126] | -0.0019 [-0.0124, +0.0086] | +0.0011 [-0.0158, +0.0166] |
| Trained encoder, physical-depth head, predicted guide minus fixed guide | -0.0009 [-0.0148, +0.0136] | -0.0004 [-0.0089, +0.0076] | +0.0059 [-0.0051, +0.0173] |
| Trained encoder, topology head, predicted guide minus gate only | +0.0045 [-0.0171, +0.0265] | -0.0009 [-0.0110, +0.0095] | +0.0011 [-0.0156, +0.0167] |
| Trained encoder, topology head, predicted guide minus fixed guide | +0.0000 [-0.0135, +0.0143] | +0.0001 [-0.0075, +0.0075] | +0.0040 [-0.0061, +0.0145] |
| Random encoder, physical-depth head, predicted guide minus gate only | +0.0157 [-0.0048, +0.0385] | -0.0064 [-0.0161, +0.0017] | -0.0094 [-0.0239, +0.0014] |
| Random encoder, physical-depth head, predicted guide minus fixed guide | +0.0050 [-0.0048, +0.0156] | -0.0036 [-0.0093, +0.0016] | -0.0043 [-0.0133, +0.0030] |
| Random encoder, topology head, predicted guide minus gate only | +0.0143 [-0.0091, +0.0403] | -0.0044 [-0.0154, +0.0059] | -0.0080 [-0.0227, +0.0030] |
| Random encoder, topology head, predicted guide minus fixed guide | +0.0079 [-0.0018, +0.0185] | -0.0033 [-0.0089, +0.0021] | -0.0043 [-0.0120, +0.0022] |
| Depth-tuned trained encoder, predicted guide minus gate only | +0.0085 [-0.0073, +0.0250] | -0.0035 [-0.0130, +0.0047] | -0.0038 [-0.0151, +0.0075] |
| Depth-tuned trained encoder, predicted guide minus fixed guide | +0.0028 [-0.0131, +0.0206] | -0.0024 [-0.0120, +0.0060] | -0.0007 [-0.0086, +0.0072] |
| Topology-tuned trained encoder, predicted guide minus gate only | +0.0098 [-0.0082, +0.0283] | -0.0058 [-0.0148, +0.0026] | -0.0056 [-0.0174, +0.0063] |
| Topology-tuned trained encoder, predicted guide minus fixed guide | +0.0066 [-0.0051, +0.0223] | -0.0042 [-0.0141, +0.0029] | -0.0081 [-0.0194, -0.0007] |
| Depth-tuned random encoder, predicted guide minus gate only | +0.0197 [-0.0007, +0.0426] | -0.0021 [-0.0063, +0.0020] | -0.0073 [-0.0144, -0.0014] |
| Depth-tuned random encoder, predicted guide minus fixed guide | +0.0053 [-0.0040, +0.0145] | -0.0008 [-0.0057, +0.0042] | -0.0037 [-0.0108, +0.0029] |
| Topology-tuned random encoder, predicted guide minus gate only | +0.0104 [-0.0091, +0.0311] | -0.0047 [-0.0139, +0.0039] | -0.0104 [-0.0263, +0.0037] |
| Topology-tuned random encoder, predicted guide minus fixed guide | +0.0034 [-0.0063, +0.0131] | -0.0010 [-0.0067, +0.0043] | -0.0060 [-0.0166, +0.0039] |
| Trained encoder, physical-depth head minus Random encoder, physical-depth head, both with guide | +0.0220 [-0.0070, +0.0542] | -0.0100 [-0.0247, +0.0043] | -0.0795 [-0.1116, -0.0485] |
| Trained encoder, topology head minus Random encoder, topology head, both with guide | +0.0202 [-0.0100, +0.0508] | -0.0162 [-0.0300, -0.0035] | -0.0647 [-0.0959, -0.0352] |
| Trained encoder, physical-depth head minus Trained encoder, topology head, both with guide | +0.0061 [-0.0124, +0.0267] | +0.0031 [-0.0073, +0.0131] | -0.0141 [-0.0301, -0.0014] |
| Depth-tuned trained encoder minus Depth-tuned random encoder, both with guide | -0.0407 [-0.0727, -0.0074] | +0.0360 [+0.0170, +0.0551] | +0.0086 [-0.0333, +0.0513] |
| Depth-tuned trained encoder minus Trained encoder, physical-depth head, both with guide | -0.0258 [-0.0598, +0.0073] | +0.0200 [+0.0034, +0.0366] | +0.0601 [+0.0232, +0.0976] |
| Depth-tuned trained encoder minus Topology-tuned trained encoder, both with guide | +0.0051 [-0.0230, +0.0367] | +0.0001 [-0.0121, +0.0132] | -0.0241 [-0.0548, +0.0065] |
| Depth-tuned random encoder minus Topology-tuned random encoder, both with guide | -0.0111 [-0.0399, +0.0153] | +0.0076 [-0.0079, +0.0241] | +0.0567 [+0.0308, +0.0844] |
| Topology-tuned trained encoder minus Topology-tuned random encoder, both with guide | -0.0569 [-0.0925, -0.0219] | +0.0435 [+0.0251, +0.0622] | +0.0894 [+0.0477, +0.1310] |

Intervals use 10,000 matched-pair bootstrap draws over 64 geometry groups. The blind-only analysis uses the single blind member of each group. Lower depth error is better. Depth is the length removed inside the 0.64-thick stock. Depths beyond the exit have the same effective value. Bore IoU measures overlap of the removed 3D volume. Solid IoU and continuous center/radius errors are in the numerical results.

## Reconstruction and verification

Each pair shares its bore center, radius, cameras, finish, texture and light. All image heads see the same observations. The inverse renderer knows the stock/camera and appearance calibration. No individual target depth enters an edit proposal or decision. Starting from the same state, all algorithms execute eight reachable CAD edits. The first seven rounds receive 24 slots each and the eighth receives 21.

In the guided search, the penultimate slot retains the incumbent center and radius. The last slot retains its sampled center and radius. Both move in depth toward the predicted target by at most 0.22 model units. A raw through target of 0.68 clears the stock. The unchanged RGB/moment score chooses the edit. Counts of selected guided proposals use the first matching candidate in a tie, so duplicates of an original proposal do not count.

Six gated/free trajectories on the first pair exactly reproduced the frozen solver. Native invariants verified all target/final meshes' watertightness, genus and volume. Maximum absolute volume discrepancy was 4.4e-15. Independent native Boolean overlaps agreed with calculated bore IoU within 2.2e-15.

```sh
src=experiments/cleanjepa/colab_scale_exp4/depth_bore_reconstruct.py
results=experiments/cleanjepa/results
f="$results/exp4_depth_bores/reconstruction_calls.json"
t="$results/exp4_depth_tuned/reconstruction_calls.json"
python "$src" precompute --forma /path/to/forma
python "$src" guided --forma /path/to/forma --calls "$f" "$t"
python "$src" evaluate --calls "$f" "$t"
```

[Protocol](PROTOCOL.md) · [Matched depth comparisons](depth_comparisons.json) · [All paired differences](summary.json) · [Selected endpoints](selected.json) · [Frozen-head classifier study](../exp4_depth_bores/REPORT.md)
