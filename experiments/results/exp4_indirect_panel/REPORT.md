# Indirect blind/through benchmark · geometry and RGB observability

**Neither camera can see through any bore in this benchmark.** Across the two held-out classification panels, a blind floor remained visible to at least one camera in 255 of 512 matched pairs. Every pair with a difference of at least eight channel levels on four or more pixels had a geometrically visible blind floor.

| Held-out observation | Test | Confirmation | Reconstruction |
|---|---:|---:|---:|
| Independent blind/through pairs | 256 | 256 | 64 |
| Camera with a clear ray through the plate | 0 | 0 | 0 |
| Blind floor visible from at least one camera | 123 | 132 | 30 |
| Visible floor covers at least 4 projected px² in either view | 113 | 117 | 25 |
| Actual RGB differs on ≥4 pixels by ≥8 levels in either view | 98 | 112 | 26 |
| Both views byte-identical within the pair | 120 | 106 | 31 |
| Maximum possible individual accuracy from both RGB frames | **76.56%** | **79.30%** | **75.78%** |
| Historical opening rule on the second camera | 257/512 (50.2%) | 256/512 (50.0%) | 64/128 (50.0%) |

Every matched pair contains one blind and one through part. A deterministic single-part classifier receiving two identical images for opposite labels can classify at most one sibling correctly. The ceilings above grant perfect accuracy on every distinguishable pair, even when the only difference is one channel level. The original opening rule found an enclosed region on the second image, which in this protocol looks at the drilled side. On the first camera it scored exactly 50% on both held-out classification panels.

## Shallow and deep floors

The blind floor was visible in **114/128 shallow vs. 9/128 deep** test pairs, and **118/128 vs. 14/128** confirmation pairs. In the shallow strata, 94 and 110 pairs had four pixels differing by at least eight levels. The corresponding deep-stratum counts were 4 and 2. Even a positive geometric visibility area can project to less than one pixel or have no color contrast. Five test pairs and ten confirmation pairs had a theoretically visible floor and byte-identical renders.

For all 257 classification pairs whose floors were occluded in both views, the maximum within-pair RGB difference was **one level out of 255**, on at most three pixels in any view. Tiny raster differences therefore survive in some physically ambiguous pairs. The geometric floor-visibility check and the auditable pixel counts let readers separate visible floor evidence from these differences. The maximum changed channels in the plots are scaled separately per row.

![Blind, through, and RGB differences for a visible and an occluded floor](pair_visibility.png)

## Construction and independent checks

The native renderer produces 128 × 128 RGB views with the existing textured and relit material path. Both cameras observe the drilled side of the 0.64-unit-thick plate. Historical field names `upper` and `lower` index the first and second oblique cameras, respectively. Radius varies from 0.20 to 0.39 CAD units. Blind depths are sampled from 0.18–0.34 or 0.42–0.60. Through tooling travels 0.70–0.86. Position, radius, camera pair, finish, procedural material, light, ambient level and seed agree exactly between siblings. Geometry groups are disjoint across all five splits. Each held-out classification panel balances four rigs, four colors, four patterns and both blind-depth strata. Each uses independent camera rigs and finishes. Fit and validation camera draws span the held-out elevation range.

We projected the far 24-sided bore rim onto the near face under each actual camera and intersected it with the near rim. No polygons overlapped. A separate conservative clearance check using circumscribed disks gave a minimum separation of 0.0976 CAD units across all splits. Repeating the intersection with the blind floor gives its geometrically visible area. Pixel observability uses direct comparison of both independently rendered siblings. The native renderer and its fixed camera framing are shared with the candidate-search and classification benchmarks.

The fit split has 400 geometry pairs under four camera/material draws each. Validation has 128 pairs under two draws each. Test and confirmation each have 256 fresh pairs. Independent reconstruction has 64. Depth strata and materials were assigned before rendering. A shuffled-batch check reproduced identical RGB for every sampled part. Varying only the excess drill travel on 64 through parts left 56 first views and 60 second views byte-identical. Across the remainder at most two pixels changed, with one pixel above the eight-level threshold in the worst first-view case. This control quantifies numerical variation between geometrically equivalent cuts.

## Reproduce

From the worktree root with the native release binary built, run the command below. The audit files store states in sibling order and per-pair measurements in the same order as the panel generator. The camera axis is first view, then second view. The last axis of `conservative_and_exact_gap_floor_area` is conservative clearance, polygon clearance, and visible floor area on the plate plane. The last axis of `changed_pixels_delta8_count_peak_delta` is number of changed pixels, number changed by at least eight levels, and maximum channel difference.

```bash
experiments/cleanjepa/.venv/bin/python experiments/cleanjepa/colab_scale_exp4/check_indirect_bore_panel.py \
  --out experiments/cleanjepa/results/exp4_indirect_panel
```

[Geometry and pixel checks](validation.json) · [Test measurements](test_audit.npz) · [Confirmation measurements](confirmation_audit.npz) · [Reconstruction measurements](reconstruction_audit.npz) · [Panel generator](../../colab_scale_exp4/indirect_bore_panel.py) · [Independent audit](../../colab_scale_exp4/check_indirect_bore_panel.py)
