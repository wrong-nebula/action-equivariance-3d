# Choosing a second image of a tilted plate

On 128 fresh blind plates, the trained selector exposed the floor on 127. The untrained selector exposed it on 127 and the validation-best fixed camera on 62. Camera choices were recorded from the first observation alone. The blind-versus-through classifier then used the chosen image and the matched stock reference to locate and enlarge the bore.

| Camera policy | Hole classifier | Test correct / 256 | Confirmation correct / 256 | Correct reconstructed type / 64 | Bore IoU |
|---|---|---:|---:|---:|---:|
| First image only | Trained CAD encoder | 128 | 128 | — | — |
| Validation-best fixed | Trained CAD encoder | 137 | 132 | 33 | 0.5917 |
| Random angle | Trained CAD encoder | 134 | 136 | 33 | 0.6233 |
| Untrained encoder | Untrained encoder | 142 | 143 | 40 | 0.7652 |
| Untrained encoder | Trained CAD encoder | 150 | 147 | 37 | 0.7284 |
| Trained CAD encoder | Untrained encoder | 140 | 144 | 38 | 0.7603 |
| Trained CAD encoder | Trained CAD encoder | 148 | 147 | 37 | 0.7426 |

[Fit and evaluation protocol](PROTOCOL.md) · [Committed choices on confirmation](confirmation_committed_choices.json) · [Individual classification and calibration scores](scores.json) · [Crossed analysis and confidence intervals](../active_bore_followup/REPORT.md) · [Code](../../colab_scale_exp4/active_pose_bore_classifier.py)
