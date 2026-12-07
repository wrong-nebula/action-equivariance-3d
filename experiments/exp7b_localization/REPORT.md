# Experiment 7b follow-up · locating defects on held-out meshes

**Across 62 held-out external meshes, local RGB samples and edges led on thin walls (0.470 AP). DINOv2-S led on unsupported spans (0.491 AP).** The Forma morph-and-patch encoder showed its clearest transfer on the animal and character subset. On the nine meshes with evaluable spans, its AP was 0.413 versus 0.344 for RGB and edges. The paired 95% interval for that gain was +0.008 to +0.150. The same comparison across the full test set gave a difference of −0.030 (−0.094 to +0.048).

| Model | External thin walls | External spans | Animal/character thin walls | Animal/character spans |
|---|---:|---:|---:|---:|
| Expected random ranking | 0.426 | 0.338 | 0.268 | 0.281 |
| Position | 0.403 | 0.342 | 0.186 | 0.233 |
| RGB + edges | **0.470** | 0.471 | 0.258 | 0.344 |
| Randomly initialized ViT-Tiny | 0.418 | 0.441 | 0.252 | 0.381 |
| Frozen static-orbit ViT-Tiny (A) | 0.412 | 0.442 | **0.274** | 0.390 |
| Frozen morph-and-patch ViT-Tiny (B) | 0.439 | 0.441 | 0.270 | **0.413** |
| Frozen DINOv2-S | 0.428 | **0.491** | 0.233 | 0.359 |
| Evaluable meshes | 30 of 62 | 49 of 62 | 9 of 11 | 9 of 11 |
| Evaluable views | 401 | 257 | 141 | 65 |

The full-set comparison between morph-and-patch and static-orbit gave +0.028 AP for walls (95% interval −0.002 to +0.058) and −0.001 for spans (−0.037 to +0.044). On animal and character spans, the gain over static-orbit was +0.024 (−0.029 to +0.064). That subset contained only eight independent bootstrap clusters and the intervals are unadjusted across comparisons. Thin-wall ranking on figures stayed close to chance for both Forma encoders.

Occlusion strongly affected the span task. Of 927 external views of configurations with a flagged span, only 261 showed a positive foreground token. For thin walls, 583 of 768 such views showed one. Across all 52,341 eligible external patches, 15.7% carried a thin-wall label and 4.6% a span label. Pooling clean and defective views, the best wall AP was 0.240 for morph-and-patch (RGB + edges 0.215) and the best span AP was 0.141 for DINOv2-S (RGB + edges 0.112). DINO's within-view span advantage over RGB + edges was +0.021 with a paired interval of −0.026 to +0.073.

## Measurement

The unit of prediction is an 8 × 8 image patch. We ask whether a frozen visual encoder can rank the visible regions of a previously unseen mesh by their likelihood of containing a face flagged by Forma's print audit. A separate readout is fit for thin walls and unsupported spans.

We restored all 88 original Experiment 8 mesh files and verified their SHA-256 hashes. Each mesh was scaled independently to 32 and 62 mm maximum extent, seated in each of four original build poses, then rendered from an upper oblique, side oblique and underside camera. This produced 704 mesh-scale-pose audits and 2,112 RGB frames. All cameras used a fixed 112 mm field of view. At 128 pixels across the frame, one pixel spans 0.875 mm. A z-buffer records the visible mesh face at each pixel. We projected the exact face IDs returned by the Bambu P1S / PLA audit for wall thickness and bridges into that buffer. The bridge check includes unsupported ceiling regions. Wall labels describe sampled faces where the audit issued a warning or failure. Both RGB and labels respect the same occlusion. Normals and a constant finish determine RGB independently of every audit flag. A renderer regression test verifies hidden faces contribute zero label pixels and editing flags leaves RGB identical.

All six methods received the same RGB frames. The simple baselines use position alone or local grayscale samples, XY, contrast and edge strength. The three ViT-Tiny encoders use native 128 px images. DINOv2-S uses a bilinear enlargement of each same frame to 224 px, producing the same 16 × 16 token grid. Each frozen encoder uses a class-balanced ridge readout with a fixed penalty of 0.1, fit only on the 20 bundled calibration assets. The 68 external assets came from trimesh, PrusaSlicer, Cura and the common 3D test models. The evaluation excludes named variants of calibration cubes and external meshes with exactly matching full rendered sets. Assets recur across scales, poses and views exclusively inside their own split. The designated family-transfer slice comprises 11 named animal and character models. The bundled calibration set contains no such figures.

A token is scored if it contains at least four foreground pixels, and is positive if flagged faces cover at least 10% of its foreground pixels. Mesh-macro average precision (AP) first ranks foreground tokens within each view containing both positive and negative tokens, averages views within mesh, then gives each eligible mesh equal weight. Chance AP is the exact expectation under a uniform random ordering of the same tokens. Pointing accuracy asks whether the single highest-scored token is positive, sharing credit for ties. Pooled AP includes clean views and all other eligible test patches. Confidence intervals use 2,000 paired bootstrap samples of mesh clusters, keeping recognizable related models such as the Suzanne and monkey variants together.

All 704 audit configurations reproduced both original Experiment 8 issue flags. An independent threshold-count calculation on the saved predictions reproduced all 12 external pooled AP values and all 24 mesh-macro AP values. These results measure rendered visibility of a computational print audit on repository test meshes. The source files previously appeared in whole-mesh experiments. This run held out their localized labels. The 128 px render and 8 px patches give coarse localization near the nominal wall limit. Separate physical print outcomes and external natural-image pretraining overlap were unverified.

## Evidence

- [Per-mesh results, test split, coverage, pointing and paired intervals](../results/exp7b_localization/results.json)
- [All held-out patch scores, targets and view metadata](../results/exp7b_localization/heldout_patch_scores.npz)
- [Fitted linear readout weights and biases](../results/exp7b_localization/frozen_readouts.npz)
- [Localization examples](../results/exp7b_localization/localization.png) and [their mesh names, poses and cameras](../results/exp7b_localization/examples.json). Each row uses the first family-held-out view with at least eight positive and eight negative tokens.
- [Audit face projection and occlusion test](../../../crates/forma-jepa/examples/localize_faces.rs), [mesh restoration](fetch.py) and [feature extraction and scoring](localize.py).

## Reproduce

From the worktree root, with the original Experiment 7b checkpoints and the CleanJEPA Python environment installed, run the commands below. The original assets are verified against the tracked Experiment 8 hash manifest. Use an empty scratch directory per render run. CPU and MPS scoring are supported.

```bash
PY=experiments/cleanjepa/.venv/bin/python
EXP=experiments/cleanjepa/exp7b_localization
OUT=experiments/cleanjepa/results/exp7b_localization
MESHES=/tmp/forma7bloc-meshes
WORK=/tmp/forma7bloc-render

"$PY" "$EXP/fetch.py" "$MESHES"
cargo test --release --locked -p forma-jepa --example localize_faces
cargo run --release --locked -p forma-jepa --example localize_faces -- "$MESHES" "$WORK"
"$PY" "$EXP/localize.py" score --device mps --work "$WORK" --out "$OUT"
"$PY" "$EXP/localize.py" summarize --work "$WORK" --out "$OUT"
"$PY" "$EXP/plot.py" --work "$WORK" --out "$OUT"
```

The completed run produced the following SHA-256 digests.

| Artifact | SHA-256 |
|---|---|
| RGB byte stream | `e9efe474d8adbf6837b8bc5fd9fdf1351c0e3c3a2fa612b1af69dddb582a00fd` |
| Visible-face label stream | `56d3fefced7ad7a0c8d58b079681893e47929343396bc2fc561eeee962aa84d3` |
| Static-orbit checkpoint | `6f631f933788cbeb9845fae95b7016e7402b1b1c063883a77bfa918e44074ffe` |
| Morph-and-patch checkpoint | `e3ef61e418aba15b91af5e8f71fecc8cc029b7cc5bf3dd37b332dea8aa4626f0` |
| DINOv2-S checkpoint | `b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9` |
