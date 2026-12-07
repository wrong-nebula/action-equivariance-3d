# Experiment 4 control · single-part bore metrology against registered stock

**Comparing the underside with an uncut stock image classified all 512 held-out parts correctly.** Blind parts differed from their underside template at 0–3 pixels. Through parts differed at 100–833 pixels. The threshold learned before testing was 37 changed pixels. The upper camera alone correctly classified 401 parts. Adding its decisions to the underside with a logical OR introduced 12 false through calls.

| Images of one part | Correct | Accuracy (95% group bootstrap) | Through recall | Blind recall |
|---|---:|---:|---:|---:|
| Upper | 401/512 | 78.3% (75.2–81.2%) | 157/256 · 61.3% | 244/256 · 95.3% |
| Underside | 512/512 | 100% (100–100%) | 256/256 · 100% | 256/256 · 100% |
| Both, validation-selected OR | 500/512 | 97.7% (96.3–98.8%) | 256/256 · 100% | 244/256 · 95.3% |

The independent sampling unit was a pair of shapes with the same position and bore radius, one blind and one through. Each image received a standalone prediction. The 95% intervals use 3,000 bootstrap samples of whole test groups. Resampling a zero-error sample yields a degenerate interval. For the probability that **both** decisions in a fresh group are correct, the two-sided exact binomial 95% lower bound from 256/256 groups is 98.6% under independent sampling from this benchmark mixture.

## What the control measures

For each view the method receives a registered RGB render of the known, uncut stock at the same camera, finish, lighting and framing as the target. The frame is 128 × 128. The template renderer receives camera and finish alone. A per-pixel channel difference of at least eight on the 0–255 scale counts as a change. A changed pixel is counted as exposed background if its color is within three levels per channel of the studio background at that image row. The unchanged edge columns supply the background sample.

The three candidate measurements for each view were changed-pixel count, exposed-background count and exposed fraction of changed pixels. For each measurement we chose the accuracy-maximizing threshold on 400 fit pairs. We selected the measurement on 128 validation pairs. Upper views used at least one exposed-background pixel. Underside views used at least 37 changed pixels. For the explicit two-view decision we considered AND and OR of the two frozen rules. Validation selected OR (99.6%). The underside alone already reached 100% validation accuracy.

The 256 fresh test pairs used four new camera rigs and four new colors, balanced across all 16 combinations. This design changes camera and finish jointly. Upper-only accuracy at individual rigs ranged from 52.3% to 95.3%. The underside rule worked at all four. Every part is a single-bore plate of known size, and the templates are rendered by the same simulator with exact registration. The results establish what these calibrated images reveal about breakthrough. Transfer to misregistered or noisy images, unknown stock and new part families remains untested. Other RGB models that receive only the part image have less information.

On the separate reconstruction panel of 64 fresh pairs, upper-only calls were correct for 98/128 individual parts, and underside and two-view calls each reached 128/128. The saved calls preserve panel order for joining to the geometry benchmark. Cut-depth labels were used to check classification after prediction.

## Reproduction and records

Run the following from the worktree root with the release binary that supports `vision-rgb --stock`. The routine streams batches of at most 24 images. The outputs contain measurements, decisions and source geometry identifiers. Rendered frames are discarded after measuring each batch.

```bash
experiments/cleanjepa/.venv/bin/python \
  experiments/cleanjepa/colab_scale_exp4/two_view_metrology.py \
  --out experiments/cleanjepa/results/exp4_two_view_metrology
```

[Scores, thresholds and class recalls](scores.json) · [Individual test measurements and decisions](test_decisions.npz) · [Independent reconstruction calls](reconstruction_calls.json) · [Metrology code](../../colab_scale_exp4/two_view_metrology.py) · [Panel and camera definitions](../../colab_scale_exp4/two_view_panel.py)
