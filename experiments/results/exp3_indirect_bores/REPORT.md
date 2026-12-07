# Reconstructing bores without an open background ray

On 128 fresh synthetic plates, the trained detector reached **0.595 bore IoU**, compared with **0.643** using random encoder weights. The mean paired difference was -0.0471 with a 95% interval of -0.0978 to +0.0051. The heads chose the same topology on 49/128 individual parts.

| Decision source | Bore IoU | Correct topology | Blind correct | Through correct | Solid IoU | Bore center error | Radius error | Effective depth error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Trained detector | 0.595 | 65/128 | 46/64 | 19/64 | 0.980 | 0.022 | 0.011 | 0.193 |
| Random-weight detector | 0.643 | 64/128 | 23/64 | 41/64 | 0.981 | 0.025 | 0.015 | 0.161 |
| Unconstrained | 0.578 | 64/128 | 62/64 | 2/64 | 0.980 | 0.019 | 0.006 | 0.215 |

In 31/64 pairs the blind and through siblings had byte-identical images in both views. This caps deterministic individual image-only topology accuracy at 97/128 for this panel. On the 66 individuals whose siblings differed in at least one pixel, trained, random and unconstrained estimators recovered 34, 33 and 33 correct topologies, respectively. Tiny pixel differences can include rasterization artifacts. [Independent image and geometry audit](../exp4_indirect_panel/validation.json)

Bore IoU is overlap of the removed 3D volumes. Solid IoU also includes the uncut stock. Errors are in model length units. The stock measures 2.60 × 2.00 × 0.64.

| Paired comparison | Mean bore IoU difference [95% interval] | Topology difference, percentage points [95% interval] |
|---|---:|---:|
| Trained detector minus Random-weight detector | -0.0471 [-0.0978, +0.0051] | +0.8 [+0.0, +2.3] |
| Trained detector minus Unconstrained | +0.0174 [-0.0090, +0.0469] | +0.8 [+0.0, +2.3] |
| Random-weight detector minus Unconstrained | +0.0645 [+0.0142, +0.1134] | +0.0 [+0.0, +0.0] |

| Matched blind-depth stratum | Trained IoU / correct | Random IoU / correct | Unconstrained IoU / correct |
|---|---:|---:|---:|
| Shallow | 0.572 / 33/64 | 0.583 / 32/64 | 0.588 / 32/64 |
| Deep | 0.619 / 32/64 | 0.702 / 32/64 | 0.569 / 32/64 |

Each depth stratum includes the through partner of every blind bore in that stratum. Shallow blind depths range from 0.18 to 0.34 model units and deep blind depths from 0.42 to 0.60.

The intervals resample 64 complete geometry pairs 10,000 times. One blind and one through bore in each pair share center, radius, cameras, finish and illumination. The dataset constrains both oblique observations so no ray crosses the through bore from opening to background. Other appearance differences may still be visible.

## Budget and calibration

Every policy is charged two 128 × 128 target views, one upper-view stock reference, and 189 upper-view candidate renders. The first seven edits have 24 proposals each. The last uses the first 21 of the same draws. All policies share the same CAD family, camera calibration, appearance parameters, stock, random proposal draws and edit limits. The learned and random policies use the detectors' individual two-view topology calls. The baseline optimizes the upper-image error with no topology constraint.

Each individual had three trajectories computed before reading predictions. The solver saw the observed RGB and known calibration. Target CAD parameters enter only goal rendering and grading. Retrospectively selecting the true topology on all 128 gives mean bore IoU 0.736. This diagnostic includes the continuous error of fitting center, radius and depth. Always choosing blind scored 0.576 and always choosing through scored 0.659. Both constants had exactly 64 correct topologies. A method can improve mean overlap by changing its depth bias even at the same topology accuracy.

The solver rendered 23,348 distinct candidates over all counterfactuals after sharing identical proposals within a geometry pair and round. The first pair reproduced all six trajectories in separate individual runs. Independent native checks confirmed the genus, watertightness and volume of 282 distinct target and final meshes, with maximum solid-volume error 3.6e-15. Native Boolean intersections on 260 distinct final/target pairs reproduced bore IoU within 5.1e-08.

To reproduce from the worktree root using the experiment Python environment.

```sh
src=experiments/cleanjepa/colab_scale_exp4/indirect_bore_reconstruct.py
python "$src" precompute --forma /path/to/forma
python "$src" evaluate
```

[Frozen protocol](PROTOCOL.md) · [Native audit](checks.json) · [All possible paths](branches.json) · [Selected paths](per_part.json) · [Numerical summary](summary.json) · [Individual classifier](../exp4_indirect_bores/REPORT.md)
