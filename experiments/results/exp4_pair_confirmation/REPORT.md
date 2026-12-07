# Experiment 4 confirmation on blind and through bores

On shifted views of 512 new shape pairs, the extended CAD encoder ranked the through hole higher in 354 pairs with a pair-trained readout and 371 with conventional ridge. The difference was -3.3 percentage points (paired 95% interval -6.3 to -0.2). With the decision thresholds fixed on validation, both readouts called every shifted image a through hole. They correctly classified all 512 through holes and missed all 512 blind holes. The untrained encoder with conventional ridge ranked 366/512 pairs correctly on these same views.

| Image features | Readout | Reference pairs / 512 | Reference images / 1,024 | Shifted pairs / 512 | Shifted images / 1,024 |
|---|---|---:|---:|---:|---:|
| 8×8 RGB | Single-image ridge | 481 | 896 | 163 | 523 |
| 8×8 RGB | Pair-trained ridge | 473 | 570 | 250 | 512 |
| Untrained ViT | Single-image ridge | 460 | 825 | 366 | 514 |
| Untrained ViT | Pair-trained ridge | 466 | 720 | 351 | 512 |
| Original CAD ViT | Single-image ridge | 487 | 877 | 356 | 551 |
| Original CAD ViT | Pair-trained ridge | 485 | 572 | 357 | 512 |
| Extended CAD ViT | Single-image ridge | 467 | 774 | 371 | 512 |
| Extended CAD ViT | Pair-trained ridge | 470 | 512 | 354 | 512 |

Each matched pair shares the plate, bore radius, location, camera and material. Only bore depth changes. In a pair win, the through image receives a higher score. Image accuracy applies one validation-set threshold to each image separately. Random ordering averages 256 pair wins. A constant class prediction gets 512 images correct. Every matched pair had a pixel-level difference in both views. The test covers synthetic single-bore plates from Forma's generator.

The readouts used the same 640 training groups, 192 validation groups and two views per group. Training and validation used the reference rendering plus four neutral-finish calibration cameras. The 512 confirmation groups used a new seed and had no shape overlap with any previous split. The shifted condition used the four held-out cameras with a neutral, unbacked rendering. The pair-trained readout learned a unit difference between the through and blind image scores using the training pairs. Ridge learned the label for each image. Both methods selected their penalty and one threshold on validation. Each image was scored independently in both methods. Intervals use 2,000 bootstrap resamples of shape pairs. [Protocol](PROTOCOL.md)

The per-encoder JSON files contain thresholds, penalties, counts and paired uncertainty intervals. The corresponding NPZ files contain individual scores, alternating blind and through, with the same geometry order across rendering conditions. The JSON files identify each trained checkpoint by SHA-256.

## Reproduction

Run the following at the worktree root using the Experiment 4 Python environment and the release `forma-jepa` binary. The final shape-transfer run must have produced `exp4_shape_vision/scores.json` so the evaluator can verify the extended checkpoint. Set `fit` to that run's feature cache, or regenerate it with the first command.

```sh
src=experiments/cleanjepa/colab_scale_exp4
weights=experiments/cleanjepa/results/exp4_shape_vision/cad3d_extended.pt
fit=/tmp/shape4-features
confirm=/tmp/shape4-confirmation
python "$src/shape_transfer.py" extract --cache "$fit" --extended "$weights" --device mps
python "$src/confirm_breakthrough.py" extract --fit-cache "$fit" --cache "$confirm" --device mps
python "$src/confirm_breakthrough.py" evaluate --fit-cache "$fit" --cache "$confirm"
```
