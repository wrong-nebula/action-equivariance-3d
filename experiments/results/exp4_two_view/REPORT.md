# Two-view classification of blind and through bores

Adding the lower view to the upper view gave the extended CAD encoder **12 additional correct decisions on 512 held-out shapes**, from 255/512 (49.8%) to 267/512 (52.1%). The gain was 2.34 percentage points, with a paired 95% bootstrap interval of 1.17 to 3.71 points. Using the lower view alone gave 263/512. Adding the upper view to it gained 0.78 points (interval 0.00 to 1.76).

The two-view head scored 252/256 (98.4%) on the validation shapes used to select its threshold and penalty. Under the held-out camera rigs and surface colors it correctly classified 208 blind bores and 59 through bores. Three of the four test rigs scored 64/128, exactly the balanced chance rate. The fourth scored 75/128. The learned readout showed little transfer across these rigs and finishes. All 256 matched test pairs differed by at least one pixel in each view.

| Image features | Views | Blind correct / 256 | Through correct / 256 | Total correct / 512 | Accuracy |
|---|---|---:|---:|---:|---:|
| Extended CAD ViT | Upper | 32 | 223 | 255 | 49.8% |
| Extended CAD ViT | Lower | 224 | 39 | 263 | 51.4% |
| Extended CAD ViT | Both | 208 | 59 | 267 | 52.1% |
| Untrained ViT | Upper | 57 | 235 | 292 | 57.0% |
| Untrained ViT | Lower | 64 | 204 | 268 | 52.3% |
| Untrained ViT | Both | 64 | 196 | 260 | 50.8% |
| Pooled 8×8 RGB | Upper | 256 | 0 | 256 | 50.0% |
| Pooled 8×8 RGB | Lower | 256 | 0 | 256 | 50.0% |
| Pooled 8×8 RGB | Both | 208 | 51 | 259 | 50.6% |

Each matched group contains two plates with the same bore location and radius under the same camera rig and color. One plate has a blind bore and one a through bore. Each classifier made a separate decision for every plate. For two-view inference the classifier concatenated the upper and lower features of that plate. The readouts trained on 400 disjoint groups. The 128 validation groups used the same four camera rigs and four finishes as the fit set. The test set used four new rigs and four new finishes, with 16 groups per rig–finish combination. The intervals resample whole test groups 4,000 times and describe uncertainty conditional on the tested rigs and finishes. [Protocol](PROTOCOL.md)

The auxiliary reconstruction split contains another 64 disjoint groups. Its 128 rows carry the two validation-thresholded decisions from the extended encoder, plus a state and group identifier for joining. The classifiers received only the respective RGB features at inference. [Reconstruction calls](reconstruction_calls.json)

The per-shape records contain the target, camera rig, finish and all nine scores and predictions. The summary records per-class counts, validation-selected thresholds and penalties, paired intervals and the frozen checkpoint hash. [Test records](test_predictions.json) · [Scores](scores.json)

To reproduce from the worktree root with the Experiment 4 environment and release renderer, run `experiments/cleanjepa/.venv/bin/python experiments/cleanjepa/colab_scale_exp4/two_view_classification.py --device mps`. The default batch size is 24 images per view. [Readout implementation](../../colab_scale_exp4/two_view_classification.py) · [Shared panel](../../colab_scale_exp4/two_view_panel.py)
