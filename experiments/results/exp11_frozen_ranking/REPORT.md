# Experiment 11 follow-up · Ranking the frozen Experiment 16 repairs

On the raised-top 35-part benchmark, the largest RGB change selected 18 passing repairs from the pooled candidates. Always taking Tiny’s original choice passed 16. With entire CAD families held out, the RGB-change ranker and the frozen-risk ranker each selected 14. When other parts of the same family were available in training, the RGB-change ranker selected 20. The audit found a passing candidate for 26 parts. Each ranker made one choice per part. Each height contract used its own saved candidate lists for the same 35 parts.

## Held-out CAD families

Every repair for the evaluated family was excluded from ranker training. Each legacy critic is compared with the two new rankers on its own saved candidates. The combined pool’s legacy one-choice policy always returns Tiny’s original choice. Tiny led the two critics in Experiment 15. Retaining both original choices covered 19/35 parts in each trial.

| Gantry height | Pool | Legacy one choice | Largest RGB change | RGB-change ranker | Frozen-risk ranker | Audit upper bound |
|---|---|---:|---:|---:|---:|---:|
| Fixed | DINOv2-Forma-JEPA candidates | 13 | 17 | 13 | 10 | 22 |
| Fixed | Forma-DFM-Tiny candidates | 16 | 16 | 13 | 11 | 23 |
| Fixed | Combined candidates | 16 | 17 | 12 | 12 | 25 |
| Raised | DINOv2-Forma-JEPA candidates | 13 | 18 | 15 | 11 | 23 |
| Raised | Forma-DFM-Tiny candidates | 16 | 17 | 13 | 13 | 24 |
| Raised | Combined candidates | 16 | 18 | 14 | 14 | 26 |

### Which raised-top repairs changed

Part IDs are zero-based. Gains and losses use the legacy one-choice reference in the corresponding row.

| Pool | Ranker | Previously missed parts recovered | Previous successes lost |
|---|---|---|---|
| DINOv2-Forma-JEPA candidates | Largest change | 1, 4, 5, 9, 17, 24, 26, 34 | 15, 18, 33 |
| DINOv2-Forma-JEPA candidates | RGB-change ranker | 1, 4, 5, 24, 26, 34 | 0, 13, 16, 18 |
| DINOv2-Forma-JEPA candidates | Frozen-risk ranker | 5, 17, 23, 24, 34 | 8, 13, 15, 16, 21, 30, 33 |
| Forma-DFM-Tiny candidates | Largest change | 4, 5, 13, 16, 17, 26 | 6, 15, 18, 31, 33 |
| Forma-DFM-Tiny candidates | RGB-change ranker | 4, 5 | 6, 18, 20, 31, 33 |
| Forma-DFM-Tiny candidates | Frozen-risk ranker | 5, 17 | 1, 8, 15, 30, 33 |
| Combined candidates | Largest change | 4, 5, 13, 16, 17, 21, 26 | 6, 15, 18, 31, 33 |
| Combined candidates | RGB-change ranker | 4, 5, 21 | 0, 6, 18, 20, 31 |
| Combined candidates | Frozen-risk ranker | 5, 17, 23 | 1, 8, 15, 30, 33 |

## Held-out parts from represented families

Each part, including both of its original search trajectories, was withheld. Other parts of the same family are now available during training.

| Gantry height | Pool | Legacy one choice | RGB-change ranker | Frozen-risk ranker | Audit upper bound |
|---|---|---:|---:|---:|---:|
| Fixed | DINOv2-Forma-JEPA candidates | 13 | 20 | 15 | 22 |
| Fixed | Forma-DFM-Tiny candidates | 16 | 19 | 16 | 23 |
| Fixed | Combined candidates | 16 | 22 | 17 | 25 |
| Raised | DINOv2-Forma-JEPA candidates | 13 | 18 | 15 | 23 |
| Raised | Forma-DFM-Tiny candidates | 16 | 19 | 16 | 24 |
| Raised | Combined candidates | 16 | 20 | 17 | 26 |

## Benchmark and verification

Both evaluators consumed the visual-only 224 px quartet rendered by Forma from 2,981 distinct CAD requests across the two trials. The four images show an isometric view, a low-angle view, the underside and a color-coded cross-section. Baseline and edited quartets share camera conventions. All edits retain the previous experiment’s per-candidate framing, so any changes in the framing are available to both rankers.

The RGB-change ranker uses 368 image measurements from aligned before/after views. On a four-by-four grid it measures signed brightness change, absolute RGB change, fraction of changed pixels, and vertical and horizontal changes in local contrast. It also pools signed changes by color on a two-by-two grid. The largest-change comparator chooses the largest mean absolute RGB difference. The frozen-risk ranker uses the Experiment 8 distilled Tiny encoder and its original diagnostic heads. It measures changes in predicted risks, their magnitudes, and their interaction with the starting part’s predicted risks. Both rankers use only the rendered pixels at decision time.

For both models, a fixed pairwise ridge fit learns to prefer passing candidates to failing candidates of the same training part. Each training part with at least one passing and one failing example contributes equal weight. The moments integrate all pass/fail pairs. The penalty equals one times each training coordinate’s mean squared pair difference, with a variance floor of 1e-8. Neither the penalty nor the render resolution was tuned on test labels. The original geometry is an eligible candidate. Ties use first appearance in the frozen trace. Training uses the union of the two critic searches from the same trial. The random baseline’s proposals are excluded. Exact request duplicates are collapsed within each pool, and training after-images matching any test after-image are excluded by SHA-256. Exact family IDs are used for splits only.

Ranking models are fitted independently for each test fold and height contract. Family holdout applies to the supervised ranking fit. The pretrained Tiny encoder and its heads saw the generator families during earlier training. The 35 parts are a fixed benchmark selected for initial failure, with two to eight examples in each of seven families. The two contracts use overlapping geometries and are paired conditions. Each part received one test decision per model and pool. Results describe this cohort and the saved search distributions.

Before comparing models, the script verifies that the original selected and reachable part IDs exactly reproduce the Experiment 16 audit summaries. Raw outcomes include one chosen CAD request per fold, method and part. [RGB-change decisions and input hashes](ranking.json) · [Frozen-risk decisions](risk_ranking.json).

Run the two scripts from the worktree root after building the release `forma-jepa` binary. The second command accepts `--device cpu`, `mps` or `cuda`. The saved compact feature caches can be deleted to re-render all candidates.

```sh
experiments/cleanjepa/.venv/bin/python experiments/cleanjepa/exp11_frozen_ranking.py
experiments/cleanjepa/.venv/bin/python experiments/cleanjepa/exp11_risk_ranking.py --device mps
```
