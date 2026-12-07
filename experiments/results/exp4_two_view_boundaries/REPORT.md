# Detecting the bore boundary from individual RGB renders

The two-view classifier learned one decision on validation-selected tree depth. It called the bore through if a uniform surface region in the underside image enclosed at least 38 pixels of a different color. Upper-only classification also used whether background-colored pixels were visible within the opening. The readout receives only RGB. It requires neither a camera pose nor a stock reference at inference.

| Panel | Upper correct | Lower correct | Both correct | Two-view gain, percentage points (paired 95% interval) |
|---|---:|---:|---:|---:|
| Original held-out rigs and colors | 396/512 | 510/512 | 510/512 | +22.3 (+19.3 to +25.4) |
| Four additional rigs and colors | 402/512 | 509/512 | 509/512 | +20.9 (+17.8 to +24.0) |
| Independent inverse CAD parts | 97/128 | 128/128 | 128/128 | +24.2 (+18.0 to +30.5) |

On the confirmation panel, the two-view rule identified all 256 blind pockets and 253 of 256 through-holes. The rule uses homogeneous colors from a flat-shaded renderer. Textured, noisy or reflective surfaces would change this visual cue.

This follow-up was motivated by the initial held-out results. Its confirmation panel uses fresh geometry, rig directions and finishes. The original panel and inverse CAD panel are reported as secondary comparisons. Sample counts and confidence intervals use individual predictions grouped by matched geometry.

[Predefined protocol](PROTOCOL.md) · [Scores and learned rules](scores.json) · [Confirmation calls](confirmation_calls.json) · [Implementation](../../colab_scale_exp4/two_view_boundaries.py)
