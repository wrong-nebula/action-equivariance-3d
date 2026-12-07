# Grayscale patch classification without a direct view through the bore

The frozen CAD encoder scored **257/512 (50.2%)** on the test panel and **260/512 (50.8%)** on independent confirmation. The matched seed-99 untrained encoder scored 259 and 255. The trained-minus-untrained accuracy difference was −0.39 percentage points on test (paired 95% interval −1.76 to +0.98) and +0.98 points on confirmation (−0.005 to +2.15). The second random initialization gave a similar result. These observations provide little evidence that the detector-free grayscale readout can infer bore topology under these viewing conditions.

| Encoder | Test correct / 512 | Test blind / 256 | Test through / 256 | Confirmation correct / 512 | Confirmation blind / 256 | Confirmation through / 256 |
|---|---:|---:|---:|---:|---:|---:|
| Extended CAD ViT | 257 | 161 | 96 | 260 | 153 | 107 |
| Untrained ViT, seed 99 | 259 | 57 | 202 | 255 | 94 | 161 |
| Untrained ViT, seed 7 | 257 | 65 | 192 | 256 | 117 | 139 |

A constant class prediction gets 256/512 correct on either panel. The three heads favored different classes, especially on test. In the separate 128-shape reconstruction split the trained head selected the correct topology on 65 shapes, with 64 for each untrained initialization. [Reconstruction calls](reconstruction_calls.json)

Both oblique RGB views faced the drilled side. A geometric audit verified that no view had an open ray through the plate. Both images were exactly identical for the paired blind and through shapes in 120/256 test pairs and 106/256 confirmation pairs. Those equalities cap individual image-only accuracy at 392/512 (76.6%) and 406/512 (79.3%) respectively. The blind floor remained geometrically visible in at least one image in 123 test and 132 confirmation pairs. [Panel audit](../exp4_indirect_panel/REPORT.md)

The classifier used the previous detector-free grayscale method. Each native 128×128 RGB frame was converted to smoothed, contrast-normalized luminance. The frozen encoder processed each image separately. The head used all 64 final-layer patch tokens per view, with a fit-only 48-dimensional PCA and learned patch averages and maxima. It received two images of one part and predicted its topology independently. Fit used 400 distinct matched groups in four nuisance conditions and validation used 128 new groups in two. The trained and seed-99 heads both selected epoch 20 and correctly classified 263/512 validation examples. Their fixed logit thresholds were −0.11267 and −0.16014. The seed-7 head selected epoch 10 and 261/512. No held-out labels entered fitting, epoch selection or threshold selection. Percentile intervals use 4,000 bootstrap draws of whole matched geometry pairs and apply to the sampled conditions. [Prespecified protocol](PROTOCOL.md)

Per-individual logits are archived with their CAD identifiers. The verifier regenerated the geometry joins and independently reproduced the class counts and intervals. Pixel preprocessing matched the preceding grayscale implementation byte-for-byte on eight reconstruction shapes. Replaying the saved heads on those shapes on CPU gave the same 24 decisions across the three encoders, with maximum absolute logit difference below 0.000011 relative to MPS. [Complete scores](scores.json) · [Test logits](test_logits.npz) · [Confirmation logits](confirmation_logits.npz)

The saved heads contain the PCA matrix, state dictionary, decision threshold, validation count, epoch and encoder identity. The experiment code provides `score_captures` for scoring new two-view RGB arrays with the same preprocessing. [Trained head](trained_readout.pt) · [Untrained head, seed 99](random_readout.pt) · [Untrained head, seed 7](random_7_readout.pt)

Run `experiments/cleanjepa/.venv/bin/python experiments/cleanjepa/colab_scale_exp4/indirect_bore_classifier.py --device mps` from the worktree root. Pass `--verify-only` to check saved outputs or `--paired-readout` during fitting to run the separate matched-pair supervision experiment. [Implementation](../../colab_scale_exp4/indirect_bore_classifier.py)
