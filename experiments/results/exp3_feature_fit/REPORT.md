# Experiment 3 extension · Recovering the machined bore

The original ten targets and 64 fresh pairs of blind and through cuts were reconstructed from RGB. Each fresh pair shares its bore position and radius. The second rendering of the fresh set changes the camera and removes the material colors and backing plate. The camera and rendering setup are known to the inverse-rendering methods.

Solid IoU measures the whole plate. Bore IoU measures only the removed 3D volume. We calculated both using the intersection of the actual 24-sided bore polygons and their physical depths, including Forma’s depth snapping. We rebuilt every final estimate and checked the calculated solid volume against Forma. Topology accuracy is the fraction with the correct blind/through verdict.

| Targets | Method | Bore IoU | Solid IoU | Topology |
|---|---|---:|---:|---:|
| original ten | Original learned CEM | 0.394 | 0.944 | 80.0% |
| original ten | Pixel search | 0.875 | 0.990 | 100.0% |
| original ten | Bore-localized RGB search | 0.810 | 0.984 | 90.0% |
| original ten | Original encoder, direct readout | 0.650 | 0.968 | 100.0% |
| original ten | Original encoder + RGB refinement | 0.957 | 0.997 | 100.0% |
| original ten | Extended encoder, direct readout | 0.664 | 0.968 | 100.0% |
| original ten | Extended encoder + RGB refinement | 0.927 | 0.994 | 100.0% |
| fresh reference | Pixel search | 0.745 | 0.987 | 77.3% |
| fresh reference | Bore-localized RGB search | 0.807 | 0.990 | 78.1% |
| fresh reference | Original encoder, direct readout | 0.316 | 0.939 | 80.5% |
| fresh reference | Original encoder + RGB refinement | 0.874 | 0.995 | 85.2% |
| fresh reference | Extended encoder, direct readout | 0.313 | 0.951 | 66.4% |
| fresh reference | Extended encoder + RGB refinement | 0.864 | 0.995 | 82.8% |
| fresh camera finish | Pixel search | 0.463 | 0.969 | 71.1% |
| fresh camera finish | Bore-localized RGB search | 0.599 | 0.975 | 57.8% |
| fresh camera finish | Original encoder, direct readout | 0.037 | 0.916 | 50.8% |
| fresh camera finish | Original encoder + RGB refinement | 0.594 | 0.974 | 59.4% |
| fresh camera finish | Extended encoder, direct readout | 0.030 | 0.850 | 50.0% |
| fresh camera finish | Extended encoder + RGB refinement | 0.612 | 0.976 | 60.2% |

The legacy comparison reran the original eight-step CEM planner on its ten targets. The other searches all start at the same neutral plate, evaluate 24 physically reachable candidates per round and accept eight edits. Pixel search minimizes mean RGB error. Bore-localized search adds the location and extent of the image change against a stock template made from four synthetic renders per camera. The hybrid gives one of the same 24 proposal slots to a frozen-encoder readout. The direct readout predicts a CAD state in one pass. It uses labeled single-bore training pairs, separate validation for regularization and the blind/through threshold, and no target CAD values at inference.

These results measure single-bore reconstruction with a known simulator. The legacy planner searches latent rollouts, while the refinement methods render candidate CAD, so their computation differs. The 128 fresh images in each rendering condition represent 64 independent geometry pairs. Paired bootstrap intervals and per-target estimates are available in [the summary](summary.json) and [search traces](fits.json).

## Contribution of the learned proposal

Each hybrid spends one of its 24 slots per round on a learned proposal. The table shows its change in mean bore IoU relative to the same localized search using all 24 slots for unguided proposals. The interval resamples the 64 matched geometry pairs.

| Held-out condition | Encoder | Change in bore IoU | Paired 95% interval |
|---|---|---:|---:|
| Camera and finish changed | Extended | +0.012 | [-0.012, +0.039] |
| Camera and finish changed | Original | -0.005 | [-0.027, +0.016] |
| Original view | Extended | +0.057 | [+0.027, +0.092] |
| Original view | Original | +0.067 | [+0.037, +0.103] |

Use [the inverse-fit runner](../../colab_scale_exp4/inverse_feature_fit.py) for the legacy replay and the pixel and localized searches. The [encoder-proposal runner](../../colab_scale_exp4/inverse_visual_prior.py) takes the cached shape-probe fitting features and their matching checkpoint. Individual proposals and final estimates are available for the [original encoder](original_prior.json) and the [extended encoder](extended_prior.json).
