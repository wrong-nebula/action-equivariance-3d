# Experiment 4 control · what the RGB bore selector contributes

**Normalized selector weights alone classified 510/512 individual test parts and 511/512 confirmation parts from the underside.** Blind undersides present a flat face and receive diffuse weights. A through-bore usually produces a localized region and concentrated weights. This difference supplies nearly the entire classification signal on these panels before image features enter the readout.

| Single-part decision | Test · 512 parts | Confirmation · 512 parts |
|---|---:|---:|
| Upper, normalized weights alone | 261 (51.0%) | 264 (51.6%) |
| Underside, normalized weights alone | 510 (99.6%) | 511 (99.8%) |
| Both, normalized weights alone | 510 (99.6%) | 511 (99.8%) |
| Upper, weights and local color | 444 (86.7%) | 438 (85.5%) |
| Underside, weights and local color | 510 (99.6%) | 511 (99.8%) |
| Both, weights and local color | 510 (99.6%) | 511 (99.8%) |

The weights-only two-view accuracy interval was 99.0–100% on the test panel and 99.4–100% on confirmation. The simplest image rule, calling a part through when the selector finds an enclosed underside region, achieved the same counts on both panels. It located 254/256 and 255/256 through openings, and selected the flat-face fallback for every blind underside. The upper face has an opening on both types. There the local RGB measurements improved accuracy considerably over weights alone.

| Independent localization check | Test upper | Test underside | Confirmation upper | Confirmation underside |
|---|---:|---:|---:|---:|
| Visible openings | 512 | 256 | 512 | 256 |
| Enclosed regions found on those images | 510 | 254 | 501 | 255 |
| Mean pixel-mask IoU against projected rim | 0.844 | 0.828 | 0.826 | 0.840 |
| Mean pixel-mask center error (px) | 0.43 | 0.58 | 0.71 | 0.57 |
| Mean error from predicting image center (px) | 12.39 | 12.42 | 12.36 | 13.54 |

These localization errors apply to the full-resolution selector before pooling to 16 px tokens. The setup uses a rectilinear plate, uniform surface finish, one drilled feature and a clear studio backdrop. High performance by a learned encoder with this selector must be interpreted alongside the weights-only and random-encoder results on the same images.

## Where the weights come from

The selector takes one unsigned 8-bit RGB image at 128 × 128. At each image row it estimates the studio background from the two outer edge pixels, then finds the most frequent visible part color. It keeps the largest connected face within four channel levels of this color. Within that face's filled outline it selects the largest enclosed region, provided it occupies at least 12 pixels and spans at least three rows and columns. Otherwise it returns the visible face. An empty frame yields uniform weights.

It sums selected pixels over each native 16 × 16-pixel patch, yielding an 8 × 8 grid, then divides by the total. Every image therefore gets nonnegative weights summing to one. The encoder readout receives a weighted pool of its token vectors. The weighting step adds no scalar or spatial features to the encoder output. An independent synthetic disk check verifies the spatial mapping, whole-face fallback and consistent behavior within batches.

## How the controls were tested

The weights-only readout receives the 64 normalized grid values, their maximum, squared sum and entropy. All three summaries are functions of those same weights. A second readout adds simple color measurements over the selected pixels, comprising the fraction that matches the image's row background, the mean and standard deviation of each RGB channel, and two intensity quantiles. These are independent controls for how much the image selector itself contributes.

Both controls use the classification benchmark's standardized ridge readout. Training used 400 independent shape pairs at four poses/finishes each. The penalty and decision threshold for each view were chosen on 128 validation pairs at two poses/finishes each. The test and confirmation panels each contain 256 fresh blind/through pairs, 512 individual predictions and distinct sets of four fixed camera rigs and four uniform colors. The reported 95% intervals resample whole pairs. Each through and blind call is made on a single part.

The localization check uses CAD and camera parameters only after image measurements have been extracted. It independently projects the 24 cutter-rim vertices at the plate's upper or lower face and rasterizes the enclosed polygon at pixel centers. We measure mask IoU and centroid error for visible openings, including the full-face fallback in the average. Upper views always contain an opening. The lower face contains an opening on through parts only. This tests placement of the selected image region, separately from its ability to identify topology.

## Reproduce

With the worktree release binary built, the procedure below reruns the synthetic spatial checks, readouts, and both CAD-rim evaluations on CPU. Only compact per-part scores, labels and group identifiers persist.

```bash
PYTHONDONTWRITEBYTECODE=1 experiments/cleanjepa/.venv/bin/python \
  experiments/cleanjepa/colab_scale_exp4/check_bore_patch_localizer.py \
  --out experiments/cleanjepa/results/exp4_bore_patch_localizer
```

[Scores, thresholds and intervals](scores.json) · [Per-part predictions](predictions.npz) · [RGB selector](../../colab_scale_exp4/bore_patch_localizer.py) · [Controls and projection check](../../colab_scale_exp4/check_bore_patch_localizer.py) · [Fixed panel definitions](../../colab_scale_exp4/patch_bore_panel.py)
