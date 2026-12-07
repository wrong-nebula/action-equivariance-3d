# Experiment 4 — Scaled Forma + CleanJepa (LeVJEPA 1.6) Colab Pipeline

Production-ready Google Colab & local scaling pipeline for **Forma + CleanJepa** implementing **LeVJEPA 1.6** (`arXiv:2612.06223`) across all **4 downstream directions**:

1. **Direction 1 — CAD-Native Vision Backbone**: Held-out frozen linear/Ridge probes for `volume`, `surface_area`, `bore_r`, `min_wall`, `section_area`, and `Euler genus g`, plus `arXiv:2612.06223` Patch-Token PCA RGB maps and spatial coherence.
2. **Direction 2 — Zero-CAD Visual QA & DFM / Printability Screening**: RGB-only frozen Linear and 2-layer MLP QA heads predicting Forma-aligned DFM flags (`thin_wall_risk`, `breakthrough_risk`, `tight_clearance_risk`, `overall_dfm_fail`) with Accuracy, Macro-F1, Precision, Recall, AUROC, and PR-AUC.
3. **Direction 3 — Contact-Aware Robotics & VLA Perception**: Exact 3D relative pose `(x, y, z)`, BVH socket & obstacle `clearance` ($R^2$, MAE), and 4-way `classify_contact` (`DISJOINT / NEAR_GAP / FLUSH_CONTACT / INTERSECTING`) on `dock3d`.
4. **Direction 4 — Fast (~2 ms) Geometry-Aware Visual Critic & Inverse CAD Refiner**: Latent-space visual critic correlation (Pearson $r$, Spearman $\rho$) against exact 3D Volumetric IoU + single/batched ms latency, plus closed-loop `CEMSolver` & `MPPISolver` inverse CAD refinement via live pure-Rust `FormaServer`.

## Key LeVJEPA 1.6 Ingredients
- **Optimizer**: Pure-PyTorch `Muon` (5-step Newton-Schulz orthogonalization) on 2D hidden weight matrices + `AdamW` on 1D/embeddings.
- **Regularizer**: AMP-safe `SIGReg(weight=0.06)`.
- **Fresh Online Data Stream**: Background CPU producer thread (`AsyncFreshFormaStream`) streaming 100% fresh, zero-repeat trajectories from multi-threaded pure-Rust `forma-jepa` ($\beta=0.514$ regime).
- **Random Patch Token Dropping**: Native `ViTEncoder(..., mask_indices=...)` token dropping (`--drop-ratio 0.0..0.75`) for 2–4× faster pretraining.

## Hardware & Budget Presets

| Preset | Target GPU | Model | Resolution / Patch | Batch | Steps / Env | Drop Ratio | Precision | Est. Wall Time |
|---|---|---|---|---|---|---|---|---|
| `smoke` | Local CPU | `vit-micro` (D=96, L=4) | 64×64 / p=8 | 16 | 16 | 0.50 | `fp32` | ~0.5 min |
| `t4-15m` | Colab T4 (16 GB) | `vit-tiny` (D=192, L=12) | 128×128 / p=16 | 48 | 1,200 | 0.50 | `fp16` | ~12–15 min/env |
| `l4-45m` | Colab L4 (24 GB) | `vit-small-128` (D=384, L=12) | 128×128 / p=16 | 64 | 3,500 | 0.50 | `bf16` + compile | ~35–45 min total |
| `a100-2h` | Colab A100 (40/80 GB) | `vit-small-224` (D=384, L=12) | 224×224 / p=14 | 64 | 8,000 | 0.60 | `bf16` + compile | ~90–120 min total |
| `a100-vitb` | Colab A100 (40/80 GB) | `vit-base-224` (D=768, L=12) | 224×224 / p=16 | 48 | 6,000 | 0.65 | `bf16` + compile | ~110–140 min total |

## Quickstart (Local Smoke Test)

```bash
PY=experiments/cleanjepa/.venv/bin/python
BASE=experiments/cleanjepa/colab_scale_exp4

$PY $BASE/scale_trainer.py --smoke-test --env both --out-dir $BASE/smoke_run
$PY $BASE/eval_4_directions.py --run-dir $BASE/smoke_run --smoke-test
```

## Google Colab Notebook
Open `notebooks/forma_jepa_exp4_scale_colab.ipynb` in Google Colab, select a T4 / L4 / A100 GPU runtime, and run all cells top-to-bottom.
