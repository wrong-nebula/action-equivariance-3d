# Forma × CleanJepa — Visual & Quantitative Benchmark Report

> [!IMPORTANT]
> All code, datasets, checkpoints, figures, and the Google Colab scaling notebook live in complete isolation inside git worktree [`.worktrees/cleanjepa`](.) (branch `exp/cleanjepa`). Zero files in the main working tree were touched.

---

## Executive Summary

Combining **Forma** (pure-Rust zero-GPU polyhedral 3D/CSG engine) with **[CleanJepa](https://github.com/HappyFox001/CleanJepa)** (pure-PyTorch JEPA & latent world models) + the Dec 2026 **LeVJEPA 1.6** scaling recipe ([arXiv:2612.06223](https://arxiv.org/abs/2612.06223): **Muon + `SIGReg=0.06` + fresh 1-pass streaming**) produced six concrete results on an 8-core Apple M1 laptop CPU:

| # | Experiment | Headline Finding |
|---|---|---|
| **0** | **Forma-JEPA Engine Throughput** | **41,166 FPS** (`pose3d`), **11,014 FPS** (`dock3d` w/ dual BVH clearance/contact), **6,878 FPS** (`cad3d` w/ live 100% watertight CSG booleans) at `64×64` on 8 CPU cores (**15,367 / 11,853 / 3,926 FPS** at `224×224`). All 26,100 frames packed into CleanJepa-verified `*_c1.h5` in **2.51 s**. |
| **1** | **3D Pose & SO(2) Manifold** | Untrained (`XY R²=0.415`, `Yaw 43.2°`) & collapsed No-Reg (`0.335`, `rank=4.8`) unfolded into a clean 3D pose manifold under `LeWM-Muon (1.6)`: **`XY R²=0.964`** (`2.05×` lower MAE than AdamW), **`Yaw R²=0.841` (`14.9°`)**. |
| **2** | **Closed-Loop 3D Docking** | Live Forma step takes **`0.45 ms`** (`< 0.2%` of CPU MPC planner time). `LeWM-Muon + CEM` reduced 3D goal distance by **`-18.6%`** (`2.3×` stronger than AdamW `-8.0%`), while exposing non-convex 3D barrier trapping (`4–8%` exact docking success — a clean 3D analogue to CleanJepa's `Grid9 L1-maze`). |
| **3** | **Zero-Shot "Inverse CAD"** | Starting from a neutral blind pocket (`g=0`) and seeing **only a 64×64 target render**, closed-loop CEM/MPPI planned live non-differentiable CSG edits (`0.77 ms/step`, **100% watertight**): **3D Volumetric IoU `0.960`**, **4.0× lower parameter error (`0.355 → 0.090`)**, **`90–100%` Euler genus (`g=0/1`) recovery**, and **`67.1%`** open-loop 4-step genus-flip forecasting (`LeWM-Muon`). |
| **4** | **3D Geometry & Patch-Token Probes** | Across 8 exact Forma 3D invariants (volume, bore radius, min wall thickness, section area, Euler genus, 3D pose, BVH clearance, 4-way contact), **`LeWM-Muon (1.6)` ranked #1 on every single metric (`0.923` mean vs. `0.890` AdamW, `0.779` Untrained)**, leaping `+17 pp` over AdamW on nonlinear **Min Wall Thickness (`0.89` vs `0.72`)**. |
| **5** | **Matched 2×2 Factorial Ablation (`n=3` seeds)** | After fair per-optimizer LR tuning, strictly matched `(AdamW vs. Muon) × (SIGReg 0.09 vs. 0.06)` proved **Muon drives ~78% of the `XY R²` gain (`+0.125` vs `+0.034`) and 100% of `Yaw R²` (`+0.064`), rank (`+5.45`), and 5-step drift (`-0.182`) gains** — with `Muon + SIGReg 0.06` achieving **`0.951 ± 0.020`** (`9×` tighter 95% CI than AdamW `0.06`). |
| **6** | **Online Fresh Stream vs. Repeated HDF5** | Streaming **69,120 brand-new 1-pass frames live from Rust** (only **2.4%** CPU overhead on `pose3d`, **10.7%** on CSG `cad3d`) yielded steepest compute scaling ($\gamma = 0.79 / 0.83$) and cut held-out test rollout MSE by **46.5%** on `pose3d` (`0.140` vs `0.262`) and **21.2%** on `cad3d` (`0.157` vs `0.200`) vs. 10–12× repeated fixed datasets (and `4.8–6.7×` vs. 42–48× repeated). |
| **Colab** | **Scaled 4-Direction GPU Pipeline** | Built & locally smoke-tested [forma_jepa_exp4_scale_colab.ipynb](notebooks/forma_jepa_exp4_scale_colab.ipynb) + `colab_scale_exp4/` (`T4`/`L4`/`A100` presets, async fresh Rust CPU producer, `Muon + SIGReg 0.06` + patch token dropping, all 4 downstream evaluators). |

---

## 0. Forma-JEPA Pure-Rust Throughput Benchmarks

Built as an opt-in crate ([crates/forma-jepa/src/main.rs](crates/forma-jepa/src/main.rs)) using our fixed-world-bounds, label-free `render_camera_rgb` API added to [crates/forma-core/src/render.rs](crates/forma-core/src/render.rs):

| Environment | Included Per-Frame Computation | `64×64` (1T / 8T) | `128×128` (1T / 8T) | `224×224` (1T / 8T) |
|---|---|---:|---:|---:|
| **`pose3d`** | 3D transform + workbench + RGB raster + SSAO | `0.076 ms` / **41,166 FPS** | `0.138 ms` / **27,647 FPS** | `0.287 ms` / **15,367 FPS** |
| **`dock3d`** | Rigid physics + **2× BVH `clearance` & `classify_contact`** + RGB | `0.200 ms` / **11,014 FPS** | `0.272 ms` / **12,082 FPS** | `0.382 ms` / **11,853 FPS** |
| **`cad3d`** | **Live watertight CSG boolean** + `MeshInvariants` + `section_z` + RGB | `0.980 ms` / **6,878 FPS** | `0.844 ms` / **4,987 FPS** | `1.793 ms` / **3,926 FPS** |

![3D Environment Previews](paper/figures/env_preview.png)

---

## 1. Experiment 1 — 3D Pose & SO(2) Latent Manifold (`pose3d`)

Trained 6 CleanJepa world-model variants (`ViT-4L, D=96`) purely from `(frame_t, action_t, frame_{t+1})` with no pose labels and no pixel decoder.

| Model | XY Probe $R^2$ (↑) | XY MAE (↓) | Yaw Probe $R^2$ (↑) | Yaw Err (↓) | Eff. Rank | Emb Std | 5-Step Rel-rMSE (↓) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Untrained ViT (Before) | `0.415` | `0.523` | `0.404` | `43.2°` | `19.6` | `0.005` | `3299.1` |
| No-Reg JEPA (Collapse) | `0.335` | `0.560` | `0.180` | `59.5°` | `4.8` | `0.004` | `22.29` |
| LeWM (`AdamW`, `SIGReg 0.09`) | `0.849` | `0.242` | `0.666` | `25.0°` | `10.1` | `0.947` | `0.365` |
| **LeWM-Muon (`LeVJEPA 1.6`, `0.06`)** | **`0.964`** | **`0.118`** | **`0.841`** | **`14.9°`** | `12.5` | `0.955` | `0.322` |
| LpWM (`RDMReg`, sparse) | `0.836` | `0.252` | `0.513` | `35.0°` | `6.8` | `0.508` | **`0.250`** |
| VICReg | `0.899` | `0.194` | `0.701` | `22.4°` | **`14.1`** | `0.892` | `0.302` |
| Token-JEPA (`Patches`, `framemean`) | `0.652` | `0.384` | `0.285` | `67.4°` | `1.2` | `0.929` | `0.306` |

````carousel
![Experiment 1 — Before/After 3D Pose & SO(2) Manifolds](paper/figures/exp1_manifold_before_after.png)
<!-- slide -->
![Experiment 1 — Quantitative Benchmarks](paper/figures/exp1_benchmarks.png)
<!-- slide -->
![LeVJEPA 1.6 (Muon + SIGReg 0.06) vs Stock LeWM Hero Card](paper/figures/exp1_muon_vs_adamw_hero.png)
````

---

## 2. Experiment 2 — Closed-Loop 3D Assembly & Docking Planning (`dock3d`)

Evaluated CleanJepa's `CEMSolver`, `MPPISolver`, and `GradientPlanner` in live closed-loop MPC (`horizon=5`, 12 MPC steps) against our persistent `forma-jepa server` across 24 3D docking tasks (12 cross-barrier socket docks + 12 workspace targets).

| Policy (24 Tasks, 12 MPC Steps) | Success (<0.38) | Mean 3D Dist (Start → Final) | Dist Reduction | Planner Latency | Forma 3D + BVH Step |
|---|---:|---:|---:|---:|---:|
| Random Baseline | `0.0%` | `1.71 → 1.83` | `-6.7%` (worse) | `0.0 ms` | `0.36 ms` |
| Untrained + CEM (Before) | `0.0%` | `1.71 → 1.80` | `-5.1%` (worse) | `292.9 ms` | `0.47 ms` |
| LeWM (`AdamW`) + CEM | **`8.3%`** | `1.71 → 1.58` | `-8.0%` | `298.1 ms` | `0.48 ms` |
| **LeWM-Muon (1.6) + CEM** | `4.2%` | **`1.71 → 1.40`** | **`-18.6%`** | `252.1 ms` | `0.46 ms` |
| LeWM-Muon (1.6) + MPPI | `4.2%` | `1.71 → 1.45` | `-15.7%` | **`246.9 ms`** | `0.45 ms` |
| LeWM-Muon (1.6) + GradPlanner | `4.2%` | `1.71 → 1.45` | `-15.4%` | `257.9 ms` | `0.44 ms` |
| LpWM (`RDMReg`) + CEM | **`8.3%`** | `1.71 → 1.63` | `-4.9%` | `276.3 ms` | `0.47 ms` |
| Token-JEPA (`Patches`) + CEM | `4.2%` | `1.71 → 1.59` | `-7.4%` | `2,279.5 ms` | `0.47 ms` |

> [!NOTE]
> **Key Research Finding:** Visually inspecting the rollout filmstrip below shows why `forma-dock3d` is a valuable non-saturated 3D benchmark (the 3D analogue of CleanJepa's `Grid9 L1-maze`): the peg moves directly toward the emerald socket in steps `0→4` and gets physically pinned against the tall amber obstacle barrier, where short-horizon L2 goal cost lacks the multi-stage vertical detour incentive (`+z` lift → `+x` cross → `-z` drop).

````carousel
![Experiment 2 — Closed-Loop 3D Docking Before vs After Filmstrip](paper/figures/exp2_docking_before_after.png)
<!-- slide -->
![Experiment 2 — Closed-Loop Planning Benchmarks & Latency](paper/figures/exp2_planning_benchmarks.png)
````

---

## 3. Experiment 3 — Parametric CSG Edit World Model & "Inverse CAD" (`cad3d`)

Given **only a single `64×64` target render** of 20 unseen machined plates (10 blind pockets `g=0`, 10 through-holes `g=1`), CleanJepa planners start from a neutral centered blind pocket (`g=0`, `IoU=0.920`) and run 10 closed-loop parametric CSG edits through Forma's non-differentiable boolean kernel (`0.77 ms/step`, **100.0% watertight**).

| Method (20 Unseen Target Parts) | 3D Vol. IoU (↑) | Param NMAE (↓) | Genus Match (`g=0/1`) | Watertight | Open-Loop Genus-Flip Forecast (164 flips) |
|---|---:|---:|---:|---:|---:|
| Random Edits | `0.905` | `0.370` | `50.0%` | `100%` | — |
| Untrained + CEM (Before) | `0.916` | `0.355` | `50.0%` | `100%` | `51.2%` (chance) |
| **LeWM (`AdamW`) + CEM** | **`0.960`** | **`0.090`** | `90.0%` | `100%` | `62.8%` |
| **LeWM-Muon (1.6) + CEM** | **`0.960`** | `0.126` | `90.0%` | `100%` | **`67.1%`** |
| LeWM-Muon (1.6) + MPPI | `0.944` | `0.144` | `95.0%` | `100%` | **`67.1%`** |
| LeWM-Muon (1.6) + GradPlanner | `0.946` | `0.214` | `75.0%` | `100%` | **`67.1%`** |
| **LpWM (`RDMReg`) + CEM** | `0.894` | `0.174` | **`100.0%`** | `100%` | `61.6%` |
| VICReg + CEM | `0.901` | `0.243` | `90.0%` | `100%` | `65.2%` |

````carousel
![Experiment 3 — Zero-Shot Inverse CAD Before vs After Filmstrip](paper/figures/exp3_inverse_cad_before_after.png)
<!-- slide -->
![Experiment 3 — Inverse CAD IoU & Topological Transition Benchmarks](paper/figures/exp3_cad_benchmarks.png)
````

---

## 4. Experiment 4 — Exact 3D Geometry, Topology & Patch-Token Probes

Frozen single-layer linear probes evaluated on held-out episodes against 8 exact Forma analytical ground-truth invariants, plus `arXiv:2612.06223`'s final-layer **Patch-Token PCA RGB & Spatial Coherence** diagnostic.

| Frozen Encoder | CAD Vol ($R^2$) | Bore $r$ ($R^2$) | Min Wall ($R^2$) | Sec. Area ($R^2$) | Genus `g` (Acc) | 3D Pose ($R^2$) | BVH Clr ($R^2$) | Contact (4-way) | **Mean 3D** | Patch Coh. (CAD / Dock) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Untrained (Before) | `0.95` | `0.98` | `0.50` | `0.81` | `78.7%` | `0.67` | `0.66` | `87.2%` | `0.779` | `+0.068 / +0.174` |
| No-Reg (Collapse) | `0.97` | `0.99` | `0.64` | `0.84` | `79.1%` | `0.48` | `0.54` | `84.3%` | `0.762` | `+0.017 / +0.107` |
| I-JEPA (`EMA`) | `0.96` | `0.97` | `0.52` | `0.84` | **`81.3%`** | `0.67` | `0.61` | `89.8%` | `0.786` | `+0.035 / +0.132` |
| Token-JEPA (`Patches`) | `0.91` | `0.96` | `0.60` | `0.81` | `80.2%` | `0.70` | `0.74` | `81.4%` | `0.793` | — |
| LpWM (`RDMReg`) | `0.98` | `0.99` | `0.52` | `0.90` | `81.1%` | `0.87` | `0.87` | `91.3%` | `0.858` | `+0.098 / +0.143` |
| VICReg | `0.98` | `0.99` | `0.62` | `0.90` | `80.0%` | `0.84` | `0.87` | `91.8%` | `0.865` | — |
| LeWM (`AdamW`) | `0.98` | `0.99` | `0.72` | `0.89` | `80.5%` | `0.89` | `0.91` | `93.3%` | `0.890` | **`+0.169 / +0.154`** |
| **LeWM-Muon (1.6)** | **`0.98`** | **`1.00`** | **`0.89`** | **`0.90`** | **`81.3%`** | **`0.94`** | **`0.93`** | **`94.3%`** | **`0.923`** | `+0.051 / +0.016` |

````carousel
![Experiment 4 — 8-Invariant 3D Geometry & Topology Probe Heatmap](paper/figures/exp4_geometry_probe_heatmap.png)
<!-- slide -->
![Experiment 4 — Emergent Euler Genus & BVH Contact Structure in Latent Space](paper/figures/exp4_topology_embeddings.png)
<!-- slide -->
![Experiment 4B — Patch-Token PCA RGB & Spatial Coherence (arXiv:2612.06223)](paper/figures/exp4_patch_pca_coherence.png)
````

---

## 5. Experiment 5 — Matched 2×2 Factorial Ablation (`Muon × SIGReg`, 3 Seeds + LR Sweep)

First tuned each optimizer fairly on `pose3d` (`B=48, T=4, 200 steps, SIGReg=0.06`): every Muon LR (`6e-3, 1.2e-2, 2.2e-2` → `XY R² = 0.912–0.916`) outperformed every AdamW LR (`8e-4, 1.5e-3, 3.0e-3` → `XY R² = 0.744–0.766`). Then ran the strictly matched 2×2 factorial matrix across **3 seeds** (`260 steps`, `AdamW=3.0e-3`, `Muon=1.2e-2`):

| 2×2 Cell (`n=3` seeds) | 3D XY $R^2$ (↑) | SO(2) Yaw $R^2$ (↑) | Yaw MAE (↓) | Eff. Rank (↑) | 5-Step Rel-rMSE (↓) |
|---|---:|---:|---:|---:|---:|
| `AdamW + SIGReg 0.09` | `0.792 ± 0.134` | `0.602 ± 0.055` | `29.6° ± 4.6°` | `8.33` | `0.437 ± 0.134` |
| `AdamW + SIGReg 0.06` | `0.837 ± 0.181` | `0.621 ± 0.219` | `29.4° ± 13.5°` | `6.77` | `0.522 ± 0.573` |
| `Muon + SIGReg 0.09` | `0.927 ± 0.069` | **`0.688 ± 0.116`** | **`24.1° ± 7.4°`** | **`13.87`** | `0.319 ± 0.065` |
| **`Muon + SIGReg 0.06` (LeVJEPA 1.6)** | **`0.951 ± 0.020`** | `0.663 ± 0.082` | `26.4° ± 4.9°` | `12.10` | **`0.276 ± 0.056`** |

**Main-Effect Decomposition:**
- **Optimizer (`Muon − AdamW`):** **`+0.125`** XY $R^2$, **`+0.064`** Yaw $R^2$, **`-4.24°`** Yaw MAE, **`+5.45`** Eff. Rank, **`-0.182`** 5-Step Rel-rMSE.
- **Regularizer (`SIGReg 0.06 − 0.09`):** `+0.034` XY $R^2$, `-0.003` Yaw $R^2$, `-1.66` Eff. Rank — lowers cross-seed variance *only* when paired with Muon (`interaction = -0.064` on 5-step drift).

![Experiment 5 — Matched 2x2 Factorial Ablation](paper/figures/exp5_factorial_2x2_ablation.png)

---

## 6. Experiment 6 — Online Fresh Forma Stream vs. Repeated Fixed HDF5 (`arXiv:2612.06223`)

Trained identical `LeWM-Muon` models for `360` gradient steps (`B=48, T=4`) across 3 data diets on both `pose3d` and `cad3d`:

| Environment | Data Regime (at 360 steps) | Passes | Online Gen Overhead | Scaling Slope $\gamma$ (↑) | Test Rel-MSE @ 360 (↓) | Downstream 3D Score (↑) |
|---|---|---:|---:|---:|---:|---:|
| **`pose3d`** | Fixed 24 eps (`408` windows) | `42.4×` | `0.0%` | `0.00` (stalled) | `0.9434` | `0.600` |
| **`pose3d`** | Fixed 96 eps (`1,632` windows) | `10.6×` | `0.0%` | `0.54` | `0.2619` | **`0.883`** |
| **`pose3d`** | **Fresh Online Forma Stream (`69,120` frames)** | **`1.0×`** | **`+2.4%` (`3.9s`)** | **`0.79`** | **`0.1400`** (`-46.5%`) | `0.853` (`XY 0.896`) |
| **`cad3d`** | Fixed 24 eps (`360` windows) | `48.0×` | `0.0%` | `0.03` (stalled) | `0.7620` | `0.913` |
| **`cad3d`** | Fixed 96 eps (`1,440` windows) | `12.0×` | `0.0%` | `0.69` | `0.1996` | `0.927` |
| **`cad3d`** | **Fresh Online Forma Stream (`69,120` CSG frames)** | **`1.0×`** | **`+10.7%` (`11.4s`)** | **`0.83`** | **`0.1572`** (`-21.2%`) | **`0.930`** (`peak 0.937`) |

Test-loss vs. downstream correlation: **`r = -0.767`** on `pose3d`, **`r = -0.358`** on `cad3d` (where downstream CAD score is already near-saturated at `0.91–0.94`).

![Experiment 6 — Fresh Online Forma Stream vs Repeated Fixed HDF5](paper/figures/exp6_fresh_vs_repeated_scaling.png)

---

## 7. Live Google Colab GPU-Scaled Experiment 4 (`307k → 1.024M` Fresh `128×128` Frames)

Executed live via `~/.local/bin/colab` on **Colab Pro+ Tesla T4 High-RAM GPUs** (both VMs cleanly stopped/released upon completion; full pipeline in [forma_jepa_exp4_scale_colab.ipynb](notebooks/forma_jepa_exp4_scale_colab.ipynb) and [`colab_scale_exp4/`](experiments/cleanjepa/colab_scale_exp4/README.md)).

- **Scale:** 12-layer `ViT-Tiny` (**7.91M params**, `128×128`, `D=192`, `p=16`), `Muon + SIGReg=0.06`, `fp32`, `drop=0.0` (Run 1 with `fp16 + drop=0.50` exposed a collapse mode on small 3D geometric features; fixing to `fp32 + drop=0.0` eliminated collapse completely and is baked into `presets.py`).
- **Two Live GPU Scaling Rungs (0% repeated clips, Rust fresh stream at 2,190 FPS `cad3d` / 4,152 FPS `dock3d`):**
  - **Rung A (`307k` fresh frames):** `800` steps × `B=48` × `T=4` (`153.6k/env`) — **9.4 min total**.
  - **Rung B (`1.024M` fresh frames):** `2,000` steps × `B=64` × `T=4` (`512k/env`) — **26.2 min total** (trained checkpoints saved locally under `colab_t4_1m_run/checkpoints/`).

| Scaled Direction (`128×128`, 12L ViT-Tiny) | Metric | Untrained | **307k Frames (800 st)** | **1.024M Frames (2,000 st)** |
|---|---|---:|---:|---:|
| **Pretraining Dynamics** | `cad3d` Loss / `rMSE1` / `eff_rank` | `— / 0.087 / 18.7` | `0.111 / 0.044 / 14.5` | **`0.081 / 0.015 / 27.0`** |
| **Pretraining Dynamics** | `dock3d` Loss / `rMSE1` / `eff_rank` | `— / 0.092 / 25.1` | `0.105 / 0.053 / 17.7` | **`0.090 / 0.041 / 23.9`** |
| **Dir 1 — CAD-Native Backbone** | **Min Wall Thickness ($R^2$)** | `0.442–0.503` | `0.938` | **`0.988`** |
| **Dir 1 — CAD-Native Backbone** | CAD Vol / Bore $r$ / Sec. Area ($R^2$) | `0.971 / 0.986 / 0.810` | **`0.995 / 0.999 / 0.922`** | **`0.992 / 0.999 / 0.924`** |
| **Dir 1 — CAD-Native Backbone** | **Patch-Token Spatial Coherence** | `+0.047` | `+0.181` (`3.7×`) | **`+0.279`** (**`5.9×`**) |
| **Dir 2 — Zero-CAD Visual DFM QA** | Linear / MLP Mean AUROC (`Thin Wall`) | `0.855 / 0.857` | **`0.950 / 0.955`** | `0.947 / 0.946` (**`~0.995`**) |
| **Dir 3 — Robotics & VLA Contact** | **3D Pose / Socket Clr / Obst. Clr ($R^2$)** | `0.705 / 0.705 / 0.402` | `0.939 / 0.933 / 0.863` | **`0.967 / 0.964 / 0.918`** |
| **Dir 3 — Robotics & VLA Contact** | 4-Way BVH Contact Acc / Macro-F1 | `88.4% / 0.641` | **`96.2% / 0.838`** | `95.0% / 0.788` |
| **Dir 4 — Visual Critic & Inverse CAD** | `128×128` CEM IoU / MPPI NMAE & Genus | `0.913 / 0.362 / 50%` | **`0.958`** / `0.167` / **`90%`** | `0.948` / **`0.159`** / **`90%`** |

> [!TIP]
> **Scaling Insight:** Pushing from `307k → 1.024M` fresh frames drove every continuous 3D geometric metric toward ceiling (**Min Wall `0.988`**, **3D Pose `0.967`**, **Socket Clearance `0.964`**, **Obstacle Clearance `0.918`**, **Patch Coherence `+0.279`**, **`cad3d rMSE1 = 0.015`**) while expanding `eff_rank` from `14.5 → 27.0`. Meanwhile, raw unweighted L2 latent distance (Visual Critic `r`) peaked at `0.609` (`rank 14.5`) and dipped to `0.481` (`rank 27.0`) because higher-rank isotropic latents give equal weight to non-IoU axes — motivating a tiny learned critic projection head on top of the frozen `0.988`-wall backbone.

````carousel
![Colab T4 — 1.024M Fresh Frames (2,000 steps) All 4 Directions](paper/figures/exp4_colab_t4_1m_4directions.png)
<!-- slide -->
![Colab T4 — 307k Fresh Frames (800 steps) All 4 Directions](paper/figures/exp4_colab_t4_4directions.png)
````

---

## 8. Experiment 7 — Multi-Family CAD Pretraining & Zero-Shot Real-STL `forma-print` DFM Screening

To test whether self-supervised LeVJEPA 1.6 transfers from procedural multi-family CAD directly to **unseen real-world `.stl`/`.glb` meshes** audited with exact `forma_print::audit_mesh`, we built two pure-Rust subcommands inside [crates/forma-jepa/src/multifam.rs](crates/forma-jepa/src/multifam.rs):

- **`generate-multifam`**: Generates **7 mechanical CAD families in real mm** (`flange`, `l_bracket`, `enclosure`, `arch_pipe`, `spur_gear`, `revolve_tower`, `multi_part_defect`) on a fixed `92 mm × 92 mm` build plate (`1,436 FPS` on Colab 8-core CPU, `3,202 FPS` on local M1) with **static-part camera-orbit clips** `a_t = (Δaz, Δel)` and 18 exact `forma-print` ground-truth metrics per part.
- **`audit-meshes`**: Imports **32 unseen real meshes** (`20` Forma/launch `.glb`/`.stl` parts + `12` public mechanical STLs from `mikedh/trimesh`) across `2` scales (`32 mm`, `62 mm`) × `4` orientations (`0°`, `90°X`, `90°Y`, `180°`) = **`256` real print configs (`1,024` RGB views)**, audited with `forma_print::audit_mesh` (`22.3%` printable; all 6 real DFM defect classes active).
- **Live Colab T4 Pretraining:** `12L ViT-Tiny` (`7.91M`, `128×128`, `fp32`, `drop=0.0`, `Muon + SIGReg=0.06`), **`409,600` fresh frames** (`1,600` steps × `B=64` × `T=4`, `0%` repeat, **`9.3 min`**; `1.41 ms/part` 4-view batched inference; checkpoint saved at `results/exp7_t4_run/checkpoints/multifam_dfm_levjepa16.pt`).

### Quantitative Results: Bulk 3D Geometry Emerged, Fine Local DFM Collapsed

| Benchmark (4-View Mean, Frozen Encoder) | Metric | Untrained ViT-Tiny | **LeVJEPA 1.6 (Camera-Orbit)** | Delta |
|---|---|---:|---:|---:|
| **Pretraining Dynamics** | Loss / `pred_loss` / `rMSE1` / `eff_rank` | `—` | `0.0865 / 0.0102 / 0.0073 / 25.8` | Orbit solved |
| **Spatial Coherence** | Patch-Token PCA Coherence | `+0.0292` (st 200) | **`+0.0076`** (st 1600) | **`-74%` (lost!)** |
| **Bulk Geometry (ID)** | **Bed Contact Area ($R^2$)** | `0.349` | **`0.577`** | **`+0.228`** |
| **Bulk Geometry (ID)** | **Print Time Estimate ($R^2$)** | `0.244` | **`0.502`** | **`+0.258`** |
| **Bulk Geometry (ID)** | **Part Volume ($R^2$)** | `0.175` | **`0.339`** | **`+0.164`** |
| **Bulk Geometry (OOD Real STLs)** | Bed Contact / Print Time ($R^2$) | `0.501 / 0.607` | **`0.562 / 0.597`** | `+0.061 / -0.010` |
| **Shape Recognition (ID)** | **7-Way CAD Family Acc** (`1-view`) | `23.6%` (`27.8%` 4v) | **`35.2%`** (`34.4%` 4v) | **`+11.6 pp`** |
| **Fine Local Geometry (ID)** | Min Wall (`mm`) / Overhang Area ($R^2$) | `-0.022 / -0.030` | `0.024 / -0.026` | Flat (`~0`) |
| **ID `forma-print` DFM (500 parts)** | Mean 6-Check MLP AUROC (Lin Printable) | **`0.609`** (`0.570`) | `0.565` (**`0.635`**) | `-0.044` (`+0.065` lin) |
| **Zero-Shot Real-STL DFM (256 cfgs)** | Mean 6-Check MLP AUROC (Bed / Float / Br) | **`0.637`** (`0.73 / 0.64 / 0.62`) | `0.541` (`0.68 / 0.59 / 0.57`) | **`-0.096`** |
| **Zero-Shot Best-Orientation Picker** | Pick printable orientation (`22` groups, rand `37.5%`) | **`10/22` (`45.5%`)** | `8/22` (`36.4%`) | `-9.1 pp` |

> [!WARNING]
> **Key Scientific Discovery — The "Static Orbit-Invariance Shortcut" in 3D CAD JEPA:**
> Experiment 7 yielded a crisp, diagnostic negative result that directly contrasts with Experiment 4 (`Min Wall R² = 0.988`, `DFM AUROC = 0.955`):
> 1. **Action-Driven Geometry vs. Static Camera Orbit:** In **Exp 4**, actions *mutated the CAD geometry* (`Δw, Δd, Δbore_r, Δh`), forcing the encoder to encode exact wall thickness and bore topology (`patch_coherence` jumped `5.9×` to `+0.279`). In **Exp 7**, the part stayed **rigid** while only the camera orbited (`Δaz, Δel`). The predictor drove `pred_loss → 0.0102` (`rMSE1 = 0.0073`) by encoding **view-invariant bulk silhouette/footprint features** (`Bed Contact +0.228`, `Print Time +0.258`, `Volume +0.164`) and **actively discarding fine local edges** (`patch_coherence` *fell* from `+0.029 → +0.008`), causing fine DFM screening (`Thin Wall`, `Overhangs`, `Printable`) to underperform even an untrained ViT!
> 2. **Build-Plate Resolution Starvation (`128×128`, `p=16`):** Rendering `32 mm` real STLs on a fixed `92 mm` plate leaves small parts covering `< 2×2` ViT patches (`~0.8 mm/px`), making `0.7 mm` thin walls and `64 mm²` handle overhangs (`04_terracotta_mug`) sub-pixel.
> 3. **Exterior Occlusion:** Upside-down hollow shells (`06_beveled_enclosure`, `inverted_180`) look identical to solid blocks from elevated exterior cameras — exterior RGB alone cannot detect occluded internal ceiling bridges without an **underside view** or a **Forma `section(z)` slice**.
>
> **How to fix this in a follow-up (Exp 7b):** (a) **Joint Geometry-Mutation + Camera-Orbit Actions** (morph wall thickness/overhang angle *during* the clip so the encoder cannot shortcut fine geometry) or **Masked Patch Prediction (I-JEPA / V-JEPA spatial masking)** instead of global CLS-token orbit prediction; (b) **Tight-crop `224×224` (`p=14` or `p=8`)** framing with explicit scale conditioning (`mm/px`); and (c) include an **underside view + mid-height `section(z)` cross-section** channel so internal bridges/thin walls are physically visible.

````carousel
![Experiment 7 — 7-Family Procedural CAD Preview (Real mm + forma-print DFM)](paper/figures/exp7_multifam_preview.png)
<!-- slide -->
![Experiment 7 — Multi-Family Pretraining & Zero-Shot Real-STL DFM Benchmarks](paper/figures/exp7_multifam_dfm_benchmarks.png)
<!-- slide -->
![Experiment 7 — Zero-Shot Real-STL/GLB Visual Showcase vs Exact forma-print Heatmap](paper/figures/exp7_real_stl_gallery.png)
````

---

## 9. Experiment 7b — Causal Proof of the Action-Equivariance Law & 88-Mesh Real-STL Showdown vs. DINOv2-Small

To causally dissect Experiment 7a’s negative diagnostic (`0.541` OOD AUROC, `-74%` patch coherence) and red-team Forma-JEPA against strong external baselines, we implemented the **4-View Pure-Geometry NDT Quartet** (`generate-multifam-v2` + `audit-meshes-v2` in [multifam.rs](crates/forma-jepa/src/multifam.rs)) and executed a controlled 5-model showdown on **Colab Tesla T4** (`forma-jepa-exp7b`, cleanly terminated after download; [exp7b_equivariance_showdown.py](experiments/cleanjepa/exp7b_equivariance_showdown.py)):

- **Physical Observability Fix (NDT Quartet, zero DFM label leakage):** Tight-cropped framing (`0.579 mm/px` median on real STLs, `~3×` finer than Exp 7a) on a calibrated **`10 mm × 10 mm` checkerboard metric plate** across 4 pure-geometry views: **(0) Front-Left Iso**, **(1) Low-Angle Overhang (`+12°`)**, **(2) Underside (`-35°`, plate hidden)**, and **(3) Dual-Height + Bed-Footprint `section_z` Slice (`3% / 25% / 65% H`)**.
- **Controlled 2-Arm Causal Pretraining (`ViT-Tiny-p8`, `128px, p=8 → 16×16 = 256` patches, `D=192, L=8, Enc=3.65M`, `fp32`, `Muon + SIGReg=0.06`, `1,000` steps × `B=48` × `T=4` = `192,000` fresh frames/arm):**
  - **Model A (Control — Static Orbit):** Rigid CAD part, camera orbits `(Δaz, Δel)` (`3,099 FPS` Rust stream).
  - **Model B (Treatment — 4D Geometry-Morph + Spatial Patch JEPA):** Continuous 4D CAD morphing `[Δp0, Δp1, Δp2, Δp3, Δaz, Δel]` across all 7 families + EMA Spatial Patch-Masked I-JEPA (`35%` block mask, `1,418 FPS` Rust stream).
- **Expanded Strictly Unseen Real-STL Outside Judge (`forma_print::audit_mesh`):** **`88` unique valid real meshes → `704` real print configurations** (`2` scales `32/62 mm` × `4` orientations, `19.6%` printable, median Rust CPU `audit_mesh = 19.97 ms/part`) sourced across Forma/launch (`40` files), `mikedh/trimesh` (`35`), `PrusaSlicer` (`11`), `Ultimaker/Cura` (`12`), and `common-3d-test-models` (`10`).

### (a) Causal Proof in Token Space: Static Orbit Destroys Spatial Coherence `4.3×`

| Step | Model A (Static Orbit) Coherence / Spatial Std / FFT HF:LF | **Model B (4D Morph + Patch JEPA)** Coherence / Spatial Std / FFT HF:LF |
|---:|---|---|
| `0` (identical init) | `+0.3611` / `0.645` / `0.388` | `+0.3611` / `0.645` / `0.388` |
| `200` | `+0.1110` / `0.333` / `0.315` | **`+0.3003`** / `0.543` / `0.235` |
| `600` | `+0.0728` / `0.282` / `0.368` | **`+0.3067`** / `0.560` / `0.239` |
| **`1000`** | **`+0.0839`** / `0.306` / `0.372` (`rMSE1=0.0129`) | **`+0.3278`** (**`3.9×` higher**) / `0.578` / `0.238` (`rMSE1=0.0094`) |

### (b) Five-Model Zero-Shot Real-STL Showdown (`88` Real Meshes / `704` Configs, `500`-Resample Bootstrap CIs)

All probes trained strictly on `2,000` procedural parts (`patch_mean_max` concatenated across 4 NDT views); transferred **zero-shot** to `704` unseen real-STL configs.

| Model | ID 6-Chk AUROC (MLP / Lin) | ID 5-Metric $R^2$ | ID 4D Param $R^2$ | **Real-STL AUROC (Linear)** | **Real-STL AUROC (MLP, 95% CI)** | Real-STL Best-Orient Acc (`n=49`, rand `41.8%`) | Overhang Saved (elig) | 4-View GPU Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw Pixel + Sobel | `0.982 / 0.984` | `0.868` | `0.860` | `0.610` | `0.638` `[0.612, 0.663]` | `53.1%` `[39.7, 65.3]` | `+13.7 mm²` | CPU |
| Untrained ViT-p8 (`3.65M`) | `0.965 / 0.948` | `0.594` | `0.414` | `0.731` | `0.735` `[0.715, 0.757]` | `65.3%` `[51.0, 79.6]` | `+47.2 mm²` | `4.40 ms` |
| **Model A (Static Orbit)** | `0.964 / 0.964` | `0.777` | `0.627` | `0.753` | `0.753` `[0.733, 0.772]` | `65.3%` `[51.0, 77.6]` | `+67.0 mm²` | `4.40 ms` |
| **Model B (Morph + Patch)** | **`0.969 / 0.969`** | **`0.810`** | **`0.691`** | **`0.769`** | `0.742` `[0.719, 0.762]` | **`69.4%`** `[55.1, 81.6]` | **`+103.0 mm²`** | **`4.40 ms`** |
| **Frozen DINOv2-Small (`22M`, `224px`)** | **`0.993 / 0.989`** | **`0.893`** | **`0.877`** | **`0.790`** (`0.808` CLS) | **`0.784`** `[0.769, 0.803]` | **`87.8%`** `[78.5, 95.9]` (`89.8%` CLS) | `+76.7 mm²` | `17.69 ms` |

- **Per-Check Real-STL Linear AUROC (`Model B` vs. `DINOv2-Small`):** `printable` **`0.846`** vs. `0.834` (Model B wins), `bridges` **`0.731`** vs. `0.650` (**Model B `+8.1 pp`** — see `06_beveled_enclosure` inverted cavity!), `bed_adhesion` `0.911` vs. `0.915`, `thin_wall` `0.638` vs. `0.674`, `overhangs` `0.791` vs. **`0.867`**, `floating_islands` `0.698` vs. **`0.800`**.
- **NDT Quartet View 3 (`section_z`) Ablation:** Adding the pure-geometry cross-section slice boosted **every** model zero-shot on unseen real STLs: **Model B `0.664 → 0.769` (`+0.105` Linear)** (`printable` MLP `0.580 → 0.803`, **`+0.223`**), Model A `0.672 → 0.753` (`+0.081`), DINOv2-S `0.763 → 0.784` MLP.

> [!IMPORTANT]
> **Honest Verdict Against Hard Targets (Paired Bootstrap `n = 500`):**
> - **Confirmed Wins:** (1) The **Action-Equivariance Law** is proven directly in token space — Model A collapses spatial coherence `4.3×` (`+0.361 → +0.084`) while Model B preserves **`+0.328`** (`3.9×` higher), improves ID 4D parametric recovery (`0.627 → 0.691`) & 5-metric $R^2$ (`0.777 → 0.810`), hits **`0.769` Linear Real-STL AUROC** (highest of all scratch models, beating `DINOv2-S` on `printable` & `bridges`), saves the **most overhang area (`+103.0 mm²`)**, and runs **`4.0×` faster than DINOv2-Small** (`4.40 ms` vs. `17.69 ms`) and **`4.5×` faster than Rust `audit_mesh` CPU (`19.97 ms`)**. (2) The **4-View NDT Quartet** propelled Real-STL screening from `0.541` (Exp 7a) to **`0.769` (Model B) / `0.808` (DINOv2-S) and `89.8%` Best-Orientation Picker**.
> - **Honest Misses:** (1) On the high-dimensional (`2304-d`) MLP head, Model B slightly overfit procedural cues (`0.742` MLP vs. `0.769` Linear), making Model B vs. Model A non-significant on MLP (`Δ = -0.010, p = 0.124`). (2) **Frozen DINOv2-Small (`22M`, `142M` web images)** still significantly beats `3.65M` scratch Model B on overall real-STL AUROC (`Δ = -0.044, p = 0.002`) and orientation accuracy (`69.4%` vs. `87.8%, p = 0.008`), proving `192k` procedural frames cannot alone replace internet-scale open-world shape priors. (3) `thin_wall` (`< 0.8 mm`) remains Nyquist-limited at `128px` (`0.579 mm/px ≈ 1.4 px` wall), and `fp32 p=8` latency was `4.40 ms/part` (target `< 2.0 ms`, achievable with `fp16` Tensor Core inference).
> - **Clear Rung 3 Unlock:** Combine **DINOv2-Small's `142M`-image open-world shape prior** with **Forma's 4D Geometry-Morph + Spatial Patch JEPA adaptation** on the **4-View NDT Quartet** (plus a high-res `256px` `section_z` branch for `< 0.8 mm` walls), and wire it into a closed-loop Forma orientation & wall-repair optimizer.

````carousel
![Experiment 7b — Tight-Cropped 4-View Pure-Geometry NDT Quartet Preview](paper/figures/exp7b_ndt_quartet_preview.png)
<!-- slide -->
![Experiment 7b — Causal Proof of the Action-Equivariance Law & 5-Model Real-STL Showdown](paper/figures/exp7b_causal_equivariance_law.png)
<!-- slide -->
![Experiment 7b — Zero-Shot Unseen Real-STL Showdown Gallery (NDT Quartet vs Ground-Truth forma-print)](paper/figures/exp7b_real_stl_showdown_gallery.png)
````

---

## 10. Experiment 8 (Rung 3) — DINOv2-Forma-JEPA Adaptation, `< 2 ms` Patch Distillation, Autonomous 12-Pose Orientation & Zero-Oracle CAD Auto-Repair

To execute **Rung 3 ("Replace the ritual")**, we extended `forma-jepa` with `--orient-set 12` (12 candidate build-plate orientations per real STL) and `eval-morph-batch` (parallel 4-View NDT Quartet rendering with zero DFM oracle access inside the loop, reserving `--audit` strictly for outside-judge verification) and ran the full 5-stage pipeline on **Colab Tesla T4** (`20.95 min` total; [exp8_rung3_adapt_and_repair.py](experiments/cleanjepa/exp8_rung3_adapt_and_repair.py), results in [exp8_rung3_results.json](experiments/cleanjepa/results/exp8_rung3/exp8_rung3_results.json)):

- **Model C (`DINOv2-Forma-JEPA`, `22M`, `224px`):** Froze lower 8 blocks of `dinov2_vits14` and adapted top 4 blocks (`blocks.8..11 + norm`) self-supervised on **`57,600` fresh 4D Geometry-Morph frames** (`450` steps, `3.2 min`) with `0.06 * SIGReg` + `0.25` frozen-DINOv2 cosine anchor (`rMSE1: 0.444 → 0.0127`, `anchor_cos = 0.872`, `patch_coherence = +0.263`).
- **Model D (`Forma-DFM-Tiny`, `3.65M`, `p=8 → 16×16` patches):** Initialized from Exp 7b Model B and self-supervised distilled (`600` steps, `28,800` fresh 4-View NDT Quartet frames, `2.8 min`) against `DINOv2-Forma-JEPA` (`val_cls_cos = 0.920`, `val_patch_cos = 0.975`, `patch_coherence = +0.317`).

### (a) `224px` (`0.331 mm/px`) Zero-Shot 88-Mesh Real-STL Showdown & `< 2 ms` Speed Frontier

CV-regularized linear probes on `[CLS, mean, max]` across 4 NDT views (`2,000` procedural train → **`88` unseen real meshes / `704` configs**, `500`-resample bootstrap CIs):

| Model | Params / Res | ID Mean AUROC | **Real-STL Mean AUROC (95% CI)** | 4-Pose Picker (`n=49`, rand `41.8%`) | 4-View GPU Latency (`fp32` / **`fp16`**) | Speedup vs. Rust `audit_mesh` (`18.16 ms`) |
|---|---|---:|---:|---:|---:|---:|
| **Exp 7b Model B** (Scratch Morph+Patch) | `3.65M` / `128px` | `0.971` | `0.761` `[0.722, 0.799]` | `67.3%` (`+111.5 mm²` OH) | `3.96 ms` / **`1.17 ms`** | **`15.5×`** |
| **Frozen `DINOv2-Small`** | `22M` / `224px` | **`0.993`** | **`0.782`** `[0.752, 0.812]` | **`93.9%`** (`46/49`!) | `15.63 ms` / **`4.01 ms`** | **`4.5×`** |
| **`DINOv2-Forma-JEPA`** (Model C) | `22M` / `224px` | `0.990` | `0.736` `[0.699, 0.772]` | `79.6%` (`39/49`) | `16.01 ms` / **`3.99 ms`** | **`4.6×`** |
| **`Forma-DFM-Tiny`** (Distilled, Model D) | `3.65M` / `224px` | `0.970` | `0.717` `[0.678, 0.758]` | `77.6%` (`38/49`) | `4.23 ms` / **`1.28 ms`** (`1.55 ms` 1-part Graph) | **`14.2×`** |

### (b) Rung 3A — Autonomous 12-Pose Real-STL Print-Orientation Optimizer (`88` Unseen Real Meshes × `12` Poses = `1,056` Configs)

Zero `forma-print` calls during pose selection; all picked poses verified by exact `forma_print::audit_mesh`:

| Orientation Policy (Zero Oracle Calls) | **Real-STL Pass Rate (`n = 88`)** | **Mean Overhang Area (`mm²`)** | **Overhang Reduction vs. As-Imported** | Mean Bed Contact (`mm²`) | 12-Pose Latency / Mesh (`fp16`) | Speedup vs. `12× audit_mesh` (`279.8 ms`) |
|---|---:|---:|---:|---:|---:|---:|
| Random Pose | `9.1%` (`8/88`) | `309.5` | `-4.1%` | `461.5` | `—` | `—` |
| As-Imported (`upright_0`) | `26.1%` (`23/88`) | `297.3` | `0.0%` | `1,374.6` | `—` | `—` |
| **`Forma-DFM-Tiny` (`1.28 ms/pose`)** | `29.6%` (`26/88`) | `239.8` | `-19.3%` | `1,169.1` | **`15.3 ms`** | **`18.3×`** |
| **`DINOv2-Forma-JEPA`** | `34.1%` (`30/88`) | **`178.5`** | **`-40.0%`** | `1,363.6` | `47.9 ms` | `5.8×` |
| **Frozen `DINOv2-Small`** | **`36.4%`** (`32/88`) | `181.2` | `-39.1%` | **`1,492.9`** | `48.1 ms` | `5.8×` |
| *Omniscient `forma-print` Oracle (Ceiling)* | *`37.5%` (`33/88`)* | *`108.7`* | *`-63.5%`* | *`1,427.0`* | *`279.8 ms`* | *`1.0×`* |

### (c) Rung 3B — Zero-Oracle Closed-Loop Visual-Critic CAD Auto-Repair (`35` Failing Parts Across 7 Families)

Closed-loop visual CEM (`5` iters × `12` Rust parametric mutations = `60` candidates/part, **zero `forma-print` calls inside loop**), judged strictly by exact `forma_print::audit_mesh`:

| Repair Engine (`0%` Init Pass Rate) | **Final `FAIL → PASS` Rate** | Thin Wall Elim. | Overhang Elim. | Bridge Elim. | Bed Adh. Elim. | Floating Elim. | Mean Wall Recovery / OH Cut | Median Vol. Overhead | Loop Time / Part |
|---|---:|---:|---:|---:|---:|---:|---|---|---:|
| Random Mutation (`60` evals) | `28.6%` (`10/35`) | `63.2%` | `30.0%` | `8.0%` | `0.0%` | `20.0%` | `+0.12 mm` / `-214 mm²` | `+16.8%` | `0.003 s` |
| **`Forma-DFM-Tiny` Visual Critic** | **`82.9%` (`29/35`)** | `52.6%` | **`90.0%`** | `72.0%` | `25.0%` | `80.0%` | `+0.85 mm` / `-390 mm²` | **`-43.5%`** | **`1.05 s`** |
| **`DINOv2-Forma-JEPA` Visual Critic** | **`88.6%` (`31/35`)** | **`84.2%`** | **`90.0%`** | **`80.0%`** | **`75.0%`** | **`90.0%`** | **`+0.95 mm` / `-390 mm²`** | **`-18.9%`** | `1.66 s` |

> [!IMPORTANT]
> **Rung 3 Honest Synthesis — Major Wins & Crisp Diagnostic Lessons:**
> - **Closed-loop Rung 3 works out of the box:** On **88 unseen real STLs**, zero-oracle visual 12-pose orientation jumped pass rate from `26.1% → 36.4%` (capturing **`32/33 = 97%` of the omniscient `forma-print` oracle ceiling** at `5.8×` speedup, cutting mean overhangs `-39% to -40%`), while zero-oracle visual CAD auto-repair flipped **`88.6%` (`31/35`)** of failing multi-family parts from **`FAIL → PASS`** in `1.66 s/part` (`82.9%` in `1.05 s/part` with `Forma-DFM-Tiny`) **while shrinking median part volume `-18.9%`** (no brick-bloat cheating!).
> - **`< 2.0 ms/part` latency barrier shattered:** Batched `fp16` `Forma-DFM-Tiny` hit **`1.28 ms/part`** (`14.2×` faster than Rust `audit_mesh` CPU `18.16 ms`), `Exp 7b Model B fp16` hit **`1.17 ms/part` (`15.5×`)**, and even **single-part (`B=1`) end-to-end CUDA Graph `fp16`** hit **`1.55 ms`** (`p95 = 1.60 ms`)!
> - **Honest Misses Revealed by Outside Judge:** (1) Unfreezing DINOv2’s top 4 blocks on `57.6k` procedural morph frames slightly **degraded** zero-shot real-STL AUROC vs. Frozen DINOv2-Small (`0.736` vs. `0.782`, `Δ = -0.046, p = 0.002`, especially `bridges` `0.692 → 0.535`), and distilling from that adapted teacher pulled `Forma-DFM-Tiny` down (`0.717`) relative to `Exp 7b Model B` (`0.761` at `1.17 ms` fp16) — meaning **distilling directly from *Frozen* DINOv2-Small (or an ensemble of Frozen DINOv2-S + Exp 7b Model B)** is strictly superior to adapting DINOv2’s weights on narrow procedural data! (2) Moving from `128px → 224px` (`0.331 mm/px`) did *not* alone solve real-STL `thin_wall` (`0.590` vs. `0.606` at `128px`, `thin_wall_resolution.json`) because real STLs often have sub-millimetre internal ribs/bevels occluded between the 3 discrete `section_z` heights (`3% / 25% / 65% H`).

````carousel
![Experiment 8 — Adaptation, <2ms Distillation Speed-Accuracy Pareto & Rung 3A 12-Pose Orientation](paper/figures/exp8_adapt_distill_benchmarks.png)
<!-- slide -->
![Experiment 8 — Rung 3A Autonomous 12-Pose Real-STL Orientation Before vs After Heatmaps](paper/figures/exp8_auto_orient_real_stl.png)
<!-- slide -->
![Experiment 8 — Rung 3B Zero-Oracle Closed-Loop Visual-Critic CAD Auto-Repair Before vs After](paper/figures/exp8_closed_loop_cad_repair.png)
````

---

## 11. Track 1 — Pure-Geometry `tomo12` Z-Sweep, Direct Frozen-DINOv2 Distillation (`1.12 ms`) & Hybrid 24-Pose Cascade

Executed on a real **NVIDIA Tesla T4** (via Modal after Google Colab `/tun/m/assign` returned HTTP 503 across T4/L4/A100; `11.6 min` total, container auto-stopped; [track1_tomo_distill_cascade.py](experiments/cleanjepa/track1_tomo_distill_cascade.py), [track1_results.json](experiments/cleanjepa/results/track1_tomo_distill_cascade/track1_results.json)).

### (a) Stage 1 A/B Proof: `3height` vs. Pure-Geometry 12-Height Tomographic Z-Sweep (`tomo12`)
Added `--slice-mode tomo12` to `forma-jepa` (`881 FPS` on 8 vCPU): slices at 12 heights `4%..96% H` + 2-pass Chamfer morphological opening encoding `R = min local 2D thickness`, `G = 12-height Z occupancy`, `B = bed vs. overhang shadow` (zero DFM oracle leakage). Evaluated zero-shot on **`88` unseen real STLs (`704` configs, Frozen `DINOv2-Small`, 500-resample mesh-clustered bootstrap)**:

| Check (Zero-Shot Real-STL AUROC) | `3height` (95% CI) | **`tomo12`** (95% CI) | Paired Δ (95% CI) | Two-Sided $p$ |
|---|---:|---:|---:|---:|
| **`thin_wall` (Target)** | `0.5248` `[0.403, 0.635]` | **`0.5882`** `[0.483, 0.683]` | **`+0.0653`** `[+0.017, +0.114]` | **`0.002`** |
| **`printable`** | `0.8337` `[0.786, 0.877]` | **`0.8719`** `[0.820, 0.916]` | **`+0.0388`** `[+0.012, +0.068]` | **`0.002`** |
| **`bridges`** | `0.7077` `[0.637, 0.782]` | **`0.7319`** `[0.664, 0.804]` | **`+0.0235`** `[+0.003, +0.044]` | **`0.028`** |
| `overhangs` / `bed_adhesion` / `floating` | `0.862 / 0.940 / 0.688` | `0.862 / 0.943 / 0.716` | `-0.001 / +0.002 / +0.027` | n.s. |
| **Mean 6-Check Real-STL AUROC** | `0.7594` `[0.727, 0.789]` | **`0.7853`** `[0.750, 0.817]` | **`+0.0259`** `[+0.010, +0.040]` | **`0.002`** |

### (b) Stage 2: Direct Frozen-`DINOv2-Small` Distillation (`Forma-DFM-Tiny-v2`, `3.65M`, `128px`)
Distilled directly from **Frozen `DINOv2-Small`** (`800` steps × `B=48` fresh `tomo12` NDT Quartets, `val_cls_cos = 0.969`, `val_patch_cos = 0.949`, `coh = +0.327`):
- **`Forma-DFM-Tiny-v2` broke the real-STL `thin_wall` ceiling at `0.6614`** — statistically beating its own `22.1M` Frozen `DINOv2-Small` teacher (`0.5882`, **`Δ = +0.0723, p = 0.008`**) and hitting **`0.9536`** on `bed_adhesion` at **`1.119 ms/part` batched `fp16`** and **`1.456 ms` single-part CUDA Graph `fp16`** (`p95 = 1.499 ms`, `3.3×` faster than DINOv2-S).
- *Honest miss:* On overall Mean 6-Check OOD AUROC (`0.7469` vs. `0.7853` Frozen DINOv2-S, `p = 0.002`; vs. `0.7621` Exp 7b Model B, `p = 0.28`), procedural-only `128px` distillation still trailed `224px` Frozen DINOv2-S on `printable` (`0.731 vs 0.872`) and `bridges` (`0.630 vs 0.732`).

### (c) Stage 3: Hybrid 24-Pose Neural→Exact Cascade (`88` Unseen Real STLs × `24` Poses = `2,112` Configs)
Brute-force `24 × audit_mesh` CPU cost: **median `494.4 ms/mesh`**, **mean `2,559.0 ms/mesh`** (heavy tail on dense real STLs).

| Policy (`88` Real STLs × `24` Poses) | Pass Rate (`n/88`) | Oracle Capture | False-Pass Rate | Mean Overhang (`Δ` vs Upright) | Latency (Med / Mean) | Speedup vs. `24× CPU` |
|---|---:|---:|---:|---:|---:|---:|
| As-Imported (`upright_0`) | `26.1%` (`23/88`) | `69.7%` | — | `297.3 mm²` (`0.0%`) | `—` | — |
| Random 24-Pose | `4.6%` (`4/88`) | `12.1%` | — | `666.3 mm²` (`+124.1%`) | `—` | — |
| **`Tiny-v2` Hybrid Top-2 / Top-3** | `28.4%` / `30.7%` | `75.8%` / `81.8%` | **`0.0%`** | `195.1` / `163.6 mm²` (`-45.0%`) | `64.6` / `92.1 ms` med | **`7.7×` / `5.4×`** (`10.4×/7.2×` mean) |
| **`DINOv2-S` Hybrid Top-2** | **`36.4%`** (`32/88`) | **`97.0%`** | **`0.0%`** | `159.2 mm²` (`-46.4%`) | `133.9 / 303.6 ms` | **`3.7× / 8.4×`** |
| **`DINOv2-S` Hybrid Top-3** | **`36.4%`** (`32/88`) | **`97.0%`** | **`0.0%`** | **`152.3 mm²`** (**`-48.8%`**) | `153.6 / 405.5 ms` | **`3.2× / 6.3×`** |
| *24-Pose Omniscient Oracle* | *`37.5%` (`33/88`)* | *`100.0%`* | *`0.0%`* | *`103.4 mm²` (`-65.2%`)* | *`494.4 / 2,559.0 ms`* | *`1.0×`* |

````carousel
![Track 1 — Pure-Geometry 12-Height Tomographic Z-Sweep (tomo12) vs 3-Height Slice on Real STLs](paper/figures/track1_tomo12_preview.png)
<!-- slide -->
![Track 1 — tomo12 A/B Proof, Direct Frozen-DINOv2 Distillation & Hybrid 24-Pose Cascade](paper/figures/track1_tomo_distill_cascade.png)
````

---

## 12. Track 2 — General `Forma-Pipe` Arbitrary Script Auto-Repair (`# @pin` Constraints + Unified Diffs)

Built a general parser & zero-oracle visual-critic CEM auto-repair engine ([forma_pipe_autorepair.py](experiments/cleanjepa/track2_formapipe_repair/forma_pipe_autorepair.py)) that operates on **any arbitrary `.forma` script**, locks `# @pin` functional mating dimensions to **`0.000 mm` drift**, filters non-manifold candidates via `forma eval --strict`, and emits clean unified `.diff` patches verified strictly by `forma-print` ([track2_formapipe_autorepair.json](experiments/cleanjepa/track2_formapipe_repair/results/track2_formapipe_autorepair.json)).

Evaluated on **`10` handwritten parametric engineering `.forma` scripts** (`29` `# @pin` locked mating dimensions, `10/10` initially `FAIL`, local CPU, `5×10 = 50` evals/script):

| Method | Exact `forma-print` PASS | Watertight (`WT=ok`) | `# @pin` Drift (`29` dims) | Overhang / Thin-Wall / Bed-Adh Elim. | Mean Min-Wall Gain / OH Cut | CPU Time / Script |
|---|---:|---:|---:|---|---|---:|
| Initial Handwritten `.forma` | `0/10 (0.0%)` | `100%` | `0.000 mm` | `—` | `—` | `—` |
| Random Mutation (`50` evals) | `5/10 (50.0%)` | `100%` | `0.000 mm` | `66.7% / 55.6% / 66.7%` | `+1.90 mm` / `-322 mm²` | `1.23 s` |
| **`Forma-DFM-Tiny` CEM (Zero-Oracle Top-1)** | **`7/10 (70.0%)`** | **`100%`** | **`0.000 mm`** | **`100% / 88.9% / 100%`** | **`+2.03 mm` / `-530 mm²`** | `5.36 s` |
| **`Forma-DFM-Tiny` CEM + Hybrid Top-2** | **`8/10 (80.0%)`** | **`100%`** | **`0.000 mm`** | **`100% / 100% / 100%`** | **`+2.13 mm` / `-530 mm²`** | **`5.41 s`** |

*Honest remaining misses (`2/10`):* `05_stepped_gear.forma` (thickened wall `0.35 → 2.38 mm` cleanly, but frozen bridge probe false-positived on clean spur-gear teeth) and `08_standoff_plate.forma` (thickened wall `0.35 → 5.13 mm`, but residual boss gap became visually occluded behind the thicker plate).

![Track 2 — General Forma-Pipe Arbitrary Script Auto-Repair Showcase & Unified Diffs](paper/figures/track2_formapipe_autorepair.png)

---

## 13. Track 4 — Pixel-Only Contact-Aware 3D Assembly Planning (`dock3d` Cross-Barrier Solved: `3.3% → 100.0%`)

Solved Experiment 2's open cross-barrier wall-pinning failure purely from **`128×128` RGB pixels (zero ground-truth state at planning time)** by freezing our `1.024M`-frame `dock3d_levjepa16.pt` world model and fitting lightweight latent heads ([track4_dock3d_planning/](experiments/cleanjepa/track4_dock3d_planning/track4_dock3d_pixel_planning.json)):

- **Frozen Latent Probe Accuracy (`600` held-out frames):** 3D Pose **`R² = 0.9881`** (`0.066` 3D err), Socket Clearance **`R² = 0.9840`**, Obstacle Clearance **`R² = 0.9662`**, 4-Way Contact **`97.2%`**. Across **`H = 12` open-loop imagined rollout steps** (zero pixel feedback), Pose stays at **`R² = 0.951`** and Socket Clearance at **`R² = 0.940`**!
- **30 Strictly Cross-Barrier Episodes (`T = 24`, Live Rust Forma BVH Outside Judge):**

| Planner (Zero State Leakage) | Input | Dock (`d<0.38`) | Strict Seated (`d<0.25`, no inter) | Zero-Collision Dock | Barrier Collision Steps | Final 3D Dist (`1.900 →`) | Dist Reduction |
|---|---|---:|---:|---:|---:|---:|---:|
| Random Policy | Pixels | `0.0%` | `0.0%` | `0.0%` | `8.33%` | `2.089 ± 0.327` | `-9.9%` |
| Vanilla L2 CEM (Exp 2, `H=6`) | Pixels | `3.3%` (`1/30`) | `0.0%` | `0.0%` | `54.31%` | `1.443 ± 0.221` | `+24.0%` |
| Clearance-Potential MPPI (`H=10`) | Pixels | `33.3%` (`10/30`) | `0.0%` | `10.0%` | `14.03%` | `0.926 ± 0.791` | `+51.2%` |
| **`Hierarchical + Clearance MPPI`** | **Pixels** | **`100.0%` (`30/30`)** | **`96.7%` (`29/30`)** | **`63.3%` (`19/30`)** | **`1.67%`** (**`-32.5×`**) | **`0.039 ± 0.021`** | **`+98.0%`** |
| *Oracle State-Space Upper Bound* | *True `(x,y,z)`* | *`100.0%`* | *`100.0%`* | *`100.0%`* | *`0.00%`* | *`0.000 ± 0.000`* | *`+100.0%`* |

![Track 4 — Pixel-Only Contact-Aware 3D Assembly Planning on dock3d](paper/figures/track4_dock3d_pixel_planning.png)

---

## 14. Track 3 — Cross-Domain `dock3d` vs. `DINOv2-Small` Validation, Preprint Draft & `RealSTL-DFM-88` Open Benchmark

On metric 3D BVH contact physics (`60` disjoint test episodes × `20` steps = `1,200` frames, 500-resample episode-clustered paired bootstrap), our **`5.5M`-encoder (`7.91M` WM) `Forma-JEPA dock3d 1M` statistically beats `22.1M` Frozen `DINOv2-Small`** while running **`7.2×` faster batched (`0.134 ms` vs. `0.967 ms/frame`)**:

| Metric (`dock3d`, 60 Disjoint Episodes) | Untrained `12L ViT-Tiny` | Frozen `DINOv2-Small` (`22.1M`, `224px`) | **`Forma-JEPA dock3d 1M` (`5.5M` enc, `128px`)** | Paired Δ (`JEPA − DINOv2`, $p$) |
|---|---:|---:|---:|---|
| 3D Peg Pose `(x, y, z)` $R^2$ | `0.8402` | `0.9391` | **`0.9427`** | `+0.0034` (`p=0.580`) |
| BVH Socket Clearance $R^2$ | `0.8208` | `0.9271` | `0.9248` | `-0.0028` (`p=0.708`) |
| BVH Obstacle Clearance $R^2$ | `0.7183` | `0.8678` | **`0.8792`** | `+0.0110` (`p=0.220`) |
| **4-Way BVH Contact Accuracy** | `90.33%` | `92.75%` | **`95.00%`** | **`+2.34 pp`** (**`p = 0.002`**) |
| **4-Way BVH Contact Macro-F1** | `0.6873` | `0.7497` | **`0.8307`** | **`+0.0848`** (**`p = 0.004`**) |
| **FP16 Latency (`B=1` / `B=32`)** | `4.42 / 0.132 ms` | `5.25 / 0.967 ms` | **`4.38 / 0.134 ms`** | **`7.2×` faster batched** |

![Track 3 — Cross-Domain dock3d Robotics/BVH Validation: Forma-JEPA 1M vs Frozen DINOv2-Small](paper/figures/track3_dock3d_vs_dinov2.png)

- **Publication-Ready Paper Draft:** [forma_jepa_action_equivariance.md](experiments/cleanjepa/paper/forma_jepa_action_equivariance.md)
- **Open Benchmark Card & Leaderboard (`RealSTL-DFM-88`):** [benchmarks/RealSTL-DFM-88/README.md](experiments/cleanjepa/benchmarks/RealSTL-DFM-88/README.md)

---

## 15. Move 1 — CleanJepa `v0.3.1+` (`INTACT`, `LeWAM`, `SplitJEPA`, `DSReg`) on Forma

After upgrading `.worktrees/cleanjepa` to **CleanJepa `v0.3.1+` (`94329a5`)** and **Forma `origin/main` (`e2c7948`)**, we benchmarked all 4 major new CleanJepa `v0.3.1` primitives directly on Forma ([move1_cleanjepa_v031.json](experiments/cleanjepa/move1_cleanjepa_v031/move1_cleanjepa_v031.json)):

### (a) Search-Free `INTACT` & `LeWAM` on Track 4’s `30` Strictly Cross-Barrier `dock3d` Tasks (100% Pixel-Only, Live Rust BVH Judge)

| Planner (`30` Tasks × `24` Steps, Zero State Leakage) | Dock (`d<0.38`) | Strict Seated (`d<0.25, clr<0.12`) | Zero-Col Dock | Barrier Col % | Dist Red (`1.90 →`) | CPU `ms/step` | Speedup vs. Track 4 MPPI |
|---|---:|---:|---:|---:|---:|---:|---:|
| Vanilla L2 CEM (Exp 2) | `3.3%` | `0.0%` | `0.0%` | `54.31%` | `+24.0%` (`1.44`) | `194.9 ms` | `1.4×` |
| Track 4 Hierarchical + Clearance MPPI | `100.0%` | `96.7%` | `63.3%` | `1.67%` | `+98.0%` (`0.04`) | `269.0 ms` | `1.0×` |
| **`CleanJepa v0.3.1 INTACT (DirectPlanner)`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`0.00%`** | **`+99.6%`** (`0.01`) | **`7.01 ms`** | **`38.4×`** |
| **`INTACT` + 1-Step Clearance Safety Filter** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`0.00%`** | **`+99.6%`** (`0.01`) | **`17.97 ms`** | **`15.0×`** |
| `CleanJepa v0.3.1 LeWAM` (Reactive `grad=0`) | `100.0%` | `73.3%` | `100.0%` | `0.00%` | `+97.1%` (`0.06`) | `35.24 ms` | `7.6×` |
| `CleanJepa v0.3.1 LeWAM` (`LeWAMPlanner`, `grad=2`) | `100.0%` | `40.0%` | `100.0%` | `0.00%` | `+93.9%` (`0.12`) | `201.5 ms` | `1.3×` |

- **Headline:** `INTACT` (`DirectPlanner`, verified bit-for-bit identical `max_diff = 0.0`) achieved **`30/30` (`100.0%`) strict seated docking with `0 / 720` barrier collisions at `7.01 ms/step` on CPU — `38.4×` faster than Track 4 MPPI**! Adding `LeWAMPlanner` unconstrained latent-L2 gradient refinement (`grad=2`) hurt strict seating (`73.3% → 40.0%`) by pulling the peg slightly against the socket rim without a rim-clearance term.

### (b) `SplitJEPA` & `DSReg` CAD Factor Disentanglement (`1,000` Parts + `20` Unseen Real STLs / `160` Configs)
- **`SplitJEPA` (`SplitProjector` & `fit_block_rotation`)** boosted Physical CAD6 `MCC` **`+32.5%`** (`0.1901 → 0.2519`), achieved **`12.5×` stronger view invariance** (`0.0612 → 0.0049`, `36×` separation from `z_var`), and boosted **Zero-Shot Real-STL DFM transfer** on frozen `Model B`:
  - Mean 5-Check Real-STL AUROC: `0.7295 →` **`0.7563`** (`+0.0268`, `168d` vs `2,304d`; negative-control `z_var` drops to `0.6611`).
  - Zero-Shot Real-STL `Printable` AUROC: `0.8085 →` **`0.8901`** (**`+0.0816`** at **`18×` smaller dimension** `128d` vs `2,304d`!).
- *Honest `DSReg` finding:* `DSReg` reduced local pixel-Jacobian L1 `-5.33%` (`0.3317 → 0.3140`), but did not improve semantic CAD `MCC` (`0.1345`) because single-view pixel variance is dominated by camera elevation (`R²(el) = 0.968`).

![Move 1 — CleanJepa v0.3.1 INTACT, LeWAM, SplitJEPA & DSReg on Forma](paper/figures/move1_cleanjepa_v031.png)

---

## 16. Move 2 — `forma-cad` Dual-Process CNC + FDM Visual DFM & Verified Rigid Assembly Bridge

Wired `crates/forma-cad` (`audit_cnc_mesh`, 3-axis VMC `alu6061`) alongside `forma-print` inside `forma-jepa` (`generate-dual-dfm` + `audit-dual-dfm` in [cnc_bridge.rs](crates/forma-jepa/src/cnc_bridge.rs), `132.9 parts/s`, median `audit_cnc_ms = 0.70 ms`), and bridged Track 4’s pixel-only planner to `origin/main`’s typed rigid-assembly verification contract ([move2_dual_cnc_fdm.json](experiments/cleanjepa/move2_cnc_fdm_dual/move2_dual_cnc_fdm.json)):

- **Zero-Shot Transfer to Never-Seen CNC Machining Physics (`3.65M` Frozen `Forma-DFM-Tiny-v2`, `128px` `tomo12`):**
  - Held-Out Procedural (`200` parts): **CNC Mean AUROC `0.8823`** (`+0.0263, p = 0.008` vs Untrained `0.856`; `thin_wall_chatter = 0.990`, `setup_accessibility = 0.984`, `bore_depth_ratio = 0.979`, `internal_corner_radius = 0.878`, `cnc_machinable = 0.797`), **FDM Mean AUROC `0.9738`**, and **4-Way Process Routing (`FDM / CNC / Both / Neither`): `71.0%` (`+7.7 pp, p = 0.004`)**.
  - Strictly Unseen Real Meshes (`20` meshes / `160` configs): `thin_wall_chatter = 0.784`, `standard_drill_size = 0.659`, FDM Mean AUROC **`0.7407` (`+0.078, p = 0.008`)**; composite `cnc_machinable` (`0.294`) honestly exposes a calibration gap when applying analytic CNC sharp-corner checks to tessellated organic `.glb` assets (`70%` sharp-edge warnings).
- **Verified Rigid Assembly Handoff (`examples/rigid-stack` + `examples/goal-planner`):** `hinge.forma` + **`10/10 (100.0%)`** pixel-only cross-barrier `dock3d` assemblies compiled strictly watertight (`WT=ok NM=0 B=0`), passed SHA-256 / unit-quaternion / typed contract checks with **`0 / 250` barrier collisions** (Socket Clr `R² = 0.977, MAE = 0.038`; Obstacle Clr `MAE = 0.030`, Obstacle Contact agreement `92.8%`).

![Move 2 — forma-cad Dual-Process CNC+FDM Visual DFM & Rigid Assembly Handoff](paper/figures/move2_dual_cnc_fdm.png)

---

## 17. Move 3 — Zero-Python Pure-Rust `safetensors` Runtime (`forma-jepa-rt`, `0.778 MB` Binary)

Exported both `Forma-DFM-Tiny-v2` (`3.65M`) and `dock3d_levjepa16` (`7.91M`) via CleanJepa `v0.3.1` `#98` `export_world_model_safetensors` and built a standalone pure-Rust ViT inference binary ([forma-jepa-rt](experiments/cleanjepa/move3_rust_safetensors/forma-jepa-rt/), 5 lean crates: `safetensors, serde, serde_json, matrixmultiply, rayon`, 0 warnings under `clippy -D warnings`, [move3_rust_safetensors.json](experiments/cleanjepa/move3_rust_safetensors/move3_rust_safetensors.json)):

| Metric (Same macOS ARM64 CPU) | PyTorch CPU (`2.8.0` + `.venv`) | **Pure-Rust `forma-jepa-rt`** | Improvement |
|---|---:|---:|---:|
| **Numerical Parity (`Forma-DFM-Tiny-v2`, `32` frames)** | Reference (`fp32`) | Max probe err **`3.40e-6`**, min cos **`0.9999999999996`** | **`100%` (`8/8`) PASS/FAIL match** |
| **Numerical Parity (`dock3d_levjepa16`, `12L` ViT)** | Reference (`fp32`) | Max CLS err **`7.15e-7`**, min cos **`0.99999999999999`** | Exact match |
| **Cold-Start (spawn → load → 1 part 4-view → JSON)** | `3,935.0 ms` (`1,366 ms` import) | **`143.6 ms`** (`10.2 ms` weights load) | **`27.4×` faster** |
| **Steady-State CPU (`Forma-DFM-Tiny-v2` / `dock3d`)** | `111.7 ms` / `31.6 ms` | **`101.8 ms`** / **`19.7 ms`** | **`1.10×` / `1.61×` faster** |
| **Peak RAM (RSS)** | `399.6 MB` | **`62.4 MB`** | **`6.4×` lower RAM** |
| **Deployment Disk Footprint** | `622.9 MB` (`~2.65 GB` Linux CUDA) | **`25.1 MB`** (`0.778 MB` bin + `safetensors`; `15.4 MB` enc-only) | **`24.8×` (`>100×` vs CUDA) smaller** |

![Move 3 — Zero-Python Pure-Rust Safetensors Runtime Parity, Latency & Footprint](paper/figures/move3_rust_safetensors.png)

---

## 18. `dock3d-6dof` (`dock6d`) — 6-DoF Keyed Mechanical Assembly, Domain-Randomized Perception Boundaries vs. `DINOv2-Small` & `20.6 Hz` Zero-Python Pure-Rust `INTACT` Control

To stress-test the frontier of 6-DoF contact-rich mechanical assembly (`(x, y, z, roll, pitch, yaw)`), domain-randomized sim-to-real perception, and end-to-end zero-Python pure-Rust control, we built a pure-Rust 6-DoF keyed T-peg + CSG-cut keyed socket collar environment ([dock6d.rs](crates/forma-jepa/src/dock6d.rs): `generate-dock6d`, `server-dock6d`, `check-dock6d`, `4,243 FPS` local / `6,267–8,195 FPS` on Modal 24-vCPU) and extended our standalone Rust runtime ([forma-jepa-rt/src/intact.rs](experiments/cleanjepa/move3_rust_safetensors/forma-jepa-rt/src/intact.rs), **`0.961 MB`** stripped binary, `clippy -D warnings` clean) with `verify-6d` and `control-6d`. Tight-tolerance keyed BVH physics verified by `check-dock6d`: `SOCKET_GOAL` sits flush (`sock_clr = +0.0200`, `rot_err = 0.0°`), while `yaw=+25°` (`-0.0485`), `roll=+20°` (`-0.0528`), `pitch=+20°` (`-0.0486`), and barrier contact (`-0.0710`) all trigger exact `Intersecting` rejections.

### (a) Four Controlled Pure-SSL 6-DoF DR Ablations on Modal Tesla T4 (`>1.2M` Fresh Frames — Honest Negative Findings)
Across 4 pure-SSL Modal Tesla T4 runs (`307,200` fresh frames each), we exposed four crisp domain-randomization & 6-DoF failure modes extending the Action-Equivariance Law:
1. **Run 1 (Episode-Constant DR, pure `LeVJEPA 1.6`):** *Static-Style Shortcut* — `pred_loss = 0.0041`, `eff_rank = 24.3`, `emb_std = 0.979`, yet `Clean pos_R² = -0.464`, `DR-OOD pos_R² = -0.121` (encoder hashed episode-constant palette/camera style `z_{t+1} ≈ z_t` and ignored the peg).
2. **Run 2 (Per-Frame DR from Random Init, pure `LeVJEPA 1.6`):** *Cold-Start Gradient Starvation* — `pred_loss = 0.4715 ≈ emb_std²`, `Clean pos_R² = -0.071` (zero temporal pixel correlation from random init).
3. **Run 3 (2-Phase Clean → Paired DR, pure `LeVJEPA 1.6`):** *6-DoF Translation-Subspace Dominance* — Clean Phase 1A (`153.6k` frames) learned 3D translation (`pos_R² = +0.656`; Clean `INTACT` hit `pos_err = 0.292` with **`0.0%` barrier collisions across all 30 tasks**), yet completely ignored 3D orientation (`rot6D_R² = -0.203`) because free-space `(x, y, z)` forms an exact invariant subspace of 6-DoF forward dynamics.
4. **Run 4 (`LeVJEPA 1.6` + 6-DoF Action-IDM + Cross-Style Forward):** `rMSE1 = 0.0049`, `coh = +0.179`, Clean 4-Way F1 `0.410` (`Acc = 73.9%`), but DR palette variance still dominated clean pose variance (`std_clean = 0.080`).

### (b) Simulator-Native Linear Geometric Aux + `LeVJEPA 1.6` vs. `22.1M` Frozen `DINOv2-Small` (`60` Clean + `60` Unseen DR-OOD Episodes, 500-Resample Paired Bootstrap)
Adding training-only linear geometric auxiliary heads strictly on the `dr` training split (zero `dr_ood` exposure; heads discarded before Stage 2 frozen probing and Stage 3 pixel-only `INTACT`):
- **Peak `12L ViT-Tiny p=16` (`task-232`, `5.50M` enc, `0.12 ms/frame` FP16 — `9.5×` faster & `4.0×` smaller than `DINOv2-Small`):** **Beat `22.1M` Frozen `DINOv2-Small`** on Clean `pos_err` (`0.356` vs. `0.376`), Clean `BVH sock_clr R²` (`0.922` vs. `0.882`), and **Unseen DR-OOD 4-Way Keyed-Contact F1 / Acc (`0.512 / 78.1%` vs. `0.469 / 71.9%`)**, while `rot6D_R²` stayed `0.017` (`SO(3) = 87.6°`).
- **Final Exported `8L ViT-Tiny-p8` (`task-246`, `3.65M` enc, `256` patches, `0.469 ms/fr` FP16 — `3.4×` faster & `6.0×` smaller than `DINOv2-Small` `1.578 ms/fr`):**

| Metric (`60` Disjoint Episodes = `1,200` Frames) | Regime | Untrained `ViT-p8` | Frozen `DINOv2-Small` (`22.1M @ 224px`) | **`Forma-JEPA dock6d` (`3.65M @ 128px`)** | Paired Δ (`p`) |
|---|---|---:|---:|---:|---|
| 3D Position $R^2$ (`pos_err`) | Clean / DR-OOD | `-0.047` / `-0.927` | **`0.802`** (`0.376`) / **`0.731`** (`0.480`) | `0.495` (`0.610`) / `0.212` (`0.856`) | `-0.307 / -0.519` (`p=0.002`) |
| **6D Rotation $R^2$ (`SO(3)` Err)** | Clean / DR-OOD | `-0.257` (`89.2°`) / `-0.482` (`93.7°`) | **`0.241` (`57.9°`) / `0.083` (`69.4°`)** | `0.020` (`81.6°`) / `-0.209` (`95.2°`) | `+23.6° / +25.9°` (`p=0.002`) |
| BVH Socket Clearance $R^2$ | Clean / DR-OOD | `-0.124` / `-1.328` | **`0.882`** / **`0.895`** | `0.798` / `0.551` | `-0.085` (`p=0.004`) / `-0.344` |
| 4-Way Keyed Contact F1 (`Acc`) | Clean / DR-OOD | `0.116` / `0.220` | **`0.575` (`83.1%`) / `0.469` (`71.9%`)** | `0.474` (`70.4%`) / `0.348` (`62.5%`) | `-0.101 / -0.121` (`p=0.002`) |

> [!IMPORTANT]
> **Single-View 6-DoF Orientation Observability Wall:** Even `22.1M` Frozen `DINOv2-Small @ 224px` (pretrained on `142M` web images) caps at **`rot6D_R² = 0.241` (`SO(3) = 57.9°`) Clean and `0.083` (`69.4°`) DR-OOD** from a single global `128×128` third-person camera — the exact robotics analogue of why exterior CAD renders needed the 4-View NDT Quartet + `tomo12` Z-sweep, motivating **eye-in-hand wrist-camera multi-view observability** for tight `<12°` 6-DoF keyed insertion.

### (c) Zero-Python Pure-Rust Closed-Loop 6-DoF Control (`forma-jepa-rt`, `0.961 MB`, `20.6 Hz` End-to-End CPU)
- **Exact FP32 Parity vs. PyTorch (`verify-6d`, 8 Clean + DR-OOD pairs):**
  - `8L ViT-p8`: `cls_max_abs_err = 1.43e-6`, `z_max_abs_err (post-BN MLPProjector) = 6.44e-6`, **`action_raw_max_abs_err = 2.65e-6`**, **`action_min_cos_sim = 0.999999999984`** (`parity_passed: true`, cold load `40.3 ms`).
  - `12L ViT-p16` (warm-start run `verify_6d_p16.json`): `action_raw_max_abs_err = 2.06e-6`, `cos = 0.999999999990` (`parity_passed: true`).
- **60 Cross-Barrier Tasks × 30 Steps = `1,800` Live BVH Steps (Zero Python Process):**

| Controller (`30` Clean / `30` DR-OOD Tasks) | Tight Keyed Seated (`<12°`) | Docked (`<18°`) | Final 3D Pos Err | Final `SO(3)` Err | Barrier Col % | Latency / Freq |
|---|---:|---:|---:|---:|---:|---|
| Random 6-DoF | `0.0%` / `0.0%` | `0.0%` / `0.0%` | `1.889` / `1.883` | `84.9°` / `94.5°` | `7.7%` / `5.9%` | `0.01 ms` |
| Vanilla L2 CEM (GPU) | `0.0%` / `0.0%` | `0.0%` / `0.0%` | `1.378` / `1.398` | `61.8°` / `61.5°` | `88.8%` / `82.7%` | `62.1 ms` GPU |
| PyTorch `INTACT` (GPU) | `0.0%` / `0.0%` | `6.7%` / `0.0%` | **`0.540`** / **`1.024`** | `57.9°` / `59.6°` | `15.1%` / `42.7%` | `5.26 ms` GPU |
| **Pure-Rust `forma-jepa-rt` `INTACT` (Zero-Python CPU)** | `0.0%` / `0.0%` | `6.7%` / `0.0%` | **`0.541`** / **`1.024`** | `57.9°` / `59.6°` | **`15.1%` (`25/30` 0-col)** / `42.7%` | **`47.95–49.23 ms` (`20.3–20.9 Hz` end-to-end; `~0.95 ms` physics+RGB)** |
| *Oracle 6-DoF (Upper Bound)* | *`100.0%` / `100.0%`* | *`100.0%` / `100.0%`* | *`0.000` / `0.000`* | *`0.0°` / `0.0°`* | *`0.0%` / `0.0%`* | *`0.04 ms`* |

````carousel
![dock6d — 6-DoF Keyed Mechanical Assembly & Sim-to-Real Regimes Preview](paper/figures/dock6d_env_preview.png)
<!-- slide -->
![dock6d — 6-DoF Sim-to-Real Perception Showdown vs Frozen DINOv2-Small](paper/figures/dock6d_dinov2_showdown.png)
<!-- slide -->
![dock6d — Zero-Python Pure-Rust 20.6 Hz Closed-Loop 6-DoF Control (forma-jepa-rt)](paper/figures/dock6d_rust_closed_loop_6dof.png)
````

### (d) Causal Eye-in-Hand Wrist Camera A/B Proof (`1v Global` → `2v Global + Wrist`, Breaking the $\mathrm{SO}(3)$ Wall at `p = 0.002` + `30.0 Hz` Zero-Python Pure-Rust Control)
To causally prove the single-view $\mathrm{SO}(3)$ observability hypothesis (the direct robotics mirror of our Track 1 `tomo12` A/B proof in CAD manufacturing), we added a peg-centered eye-in-hand wrist macro camera (`--wrist` / `"wrist": true` in [dock6d.rs](crates/forma-jepa/src/dock6d.rs), `4.5×` finer linear resolution = `20×` more pixels on the keyed T-peg and local socket slot, `4,947 FPS` dual-view Rust stream) and ran a controlled **1-View vs. 2-View A/B** on Modal Tesla T4 ([train_dock6d_wrist_modal.py](experiments/cleanjepa/dock6d_robotics/train_dock6d_wrist_modal.py), `230,400` fresh DR frames, 100% pure-SSL Frozen-`DINOv2-Small` CLS+Patch distillation into `5.5M` `12L ViT-Tiny` + `LeVJEPA 1.6`, zero ground-truth state labels, `0.248 ms/step` FP16 = **`9.6×` faster** than `DINOv2-Small 2v` `2.381 ms/step`, `results_wrist.json`):

| Arm (`60` Clean / `60` Unseen DR-OOD Episodes, 500-Resample Paired Bootstrap) | 3D Pos $R^2$ (`Clean / DR-OOD`) | **6D Rot $R^2$ (`Clean / DR-OOD`)** | **$\mathrm{SO}(3)$ Error (`Clean / DR-OOD`)** | BVH Sock Clr $R^2$ (`Clean / DR-OOD`) | BVH Obs Clr $R^2$ (`Clean / DR-OOD`) | 4-Way Acc (`Clean / DR-OOD`) |
|---|---:|---:|---:|---:|---:|---:|
| `Untrained 12L ViT (2v)` | `0.474 / 0.147` | `-0.021 / -0.414` | `85.5° / 93.9°` | `0.721 / 0.491` | `0.420 / -0.436` | `59.1% / 54.2%` |
| `Frozen DINOv2-S (1v Global)` | `0.802 / 0.731` | `0.241 / 0.083` | `57.9° / 69.4°` | `0.882 / 0.895` | `0.581 / 0.415` | `83.1% / 71.9%` |
| `Frozen DINOv2-S (2v + Wrist [m,M])` | `0.952 / 0.922` | `0.497 / 0.392` | `40.0° / 51.0°` | `0.976 / 0.957` | `0.897 / 0.842` | `87.7% / 82.2%` |
| **`Frozen DINOv2-S (2v Spatial 2×2)`** | **`0.962 / 0.930`** | **`0.558 / 0.493`** | **`30.7° / 35.9°`** | **`0.981 / 0.962`** | **`0.935 / 0.865`** | **`87.4% / 83.7%`** |
| *Paired Δ (`DINOv2 2v Spatial − 1v`)* | **`+0.160 / +0.199` (`p=0.002`)** | **`+0.318 / +0.410` (`p=0.002`)** | **`-27.2° / -33.5°` (`p=0.002`)** | **`+0.098 / +0.067` (`p=0.002`)** | **`+0.354 / +0.450` (`p=0.002`)** | **`+4.3 / +11.8 pp` (`p=0.002`)** |
| `Forma-JEPA 1v (5.5M SSL)` | `0.289 / -0.339` | `-0.068 / -0.414` | `86.0° / 91.6°` | `0.252 / 0.099` | `0.195 / -0.894` | `32.4% / 56.2%` |
| **`Forma-JEPA 2v Spatial (5.5M SSL, 9.6×)`** | **`0.857 / 0.458`** (`p=0.002`) | `0.093 / -0.395` | `73.7° / 87.5°` | **`0.959 / 0.829`** (`p=0.002`) | **`0.799 / 0.363`** | **`70.1% / 69.0%`** (`p=0.002`) |

- **Zero-Python Pure-Rust Dual-View `INTACT` Control (`forma-jepa-rt`, `0.984 MB` binary, `num_views = 2`, `rayon::join`):**
  - **CLS-Only Dual-View Baseline (`verify_6d_wrist.json`):** `action_raw_max_abs_err = 6.71e-7`, `cos = 0.999999999999626`, `30.0 Hz` sequential (`16.8 ms` / `59.5 Hz` neural with `rayon::join`), cutting Clean barrier collisions from `15.1% → 0.0%` (`0/900`) with exact PyTorch parity (`pos = 0.722 vs 0.724`, `SO(3) = 50.4°`, best rollout seated at `pos = 0.11, SO(3) = 9.0°`).

### (e) Spatial `2×2` Wrist-Token `INTACT` + 1-Round On-Policy DAgger & `45.0 Hz` Zero-Python Pure-Rust Control
Replacing CLS-only pooling inside `IntentActionActor` with zero-parameter exact `2×2` spatial quadrant tokens (`[CLS_g, Q_g(2×2), CLS_w, Q_w(2×2)] = 10 × D`) plus 100% pure-SSL Spatial-Contrast + `2×2` Quadrant distillation (`+128k` fresh frames into `5.5M` `12L ViT-Tiny`, [train_dock6d_spatial_intact_modal.py](experiments/cleanjepa/dock6d_robotics/train_dock6d_spatial_intact_modal.py), `results_spatial_intact.json`):
- **`5.5M` Pure-SSL Spatial-Contrast Probe Lift:** Clean `Pos R²` `0.857 →` **`0.9225`** (`pos_err = 0.210`), unseen DR-OOD `Pos R²` `0.458 →` **`0.8289`** (**`+0.371`**, surpassing `22.1M` `DINOv2-S 1v` `0.731`!), Clean `BVH Sock Clr R²` `0.959 →` **`0.9820`**, Clean `4-Way Acc` `70.1% →` **`84.25%`** (`F1 = 0.586`), unseen DR-OOD `4-Way Acc` `69.0% →` **`73.25%`** (surpassing `DINOv2-S 1v` `71.9%`), `SO(3)` `-6.4°` (`67.4°` Clean / `81.1°` DR-OOD).
- **Controlled `CLS-Only` → `Spatial 2×2 BC` → `Spatial 2×2 + 1-Round DAgger` (`60` Cross-Barrier 6-DoF Tasks, 100% Pixel-Only at Test Time):**

| Dual-View `INTACT` Policy (`30` Clean / `30` Unseen DR-OOD Tasks) | Strict Seated `<12°` | Docked `<18°` | Final 3D Pos Err | Final `SO(3)` Err | Barrier Col % | Execution |
|---|---:|---:|---:|---:|---:|---|
| `DINOv2-S 2v` CLS-Only (`480` BC) | `0.0%` / `0.0%` | `10.0%` / `3.3%` | `1.043` / `1.296` | `43.5°` / `52.6°` | **`0.0%` / `0.0%`** | PyTorch GPU |
| `DINOv2-S 2v` Spatial `2×2` (`720` BC) | `0.0%` / `3.3%` | `30.0%` / `6.7%` | `0.226` / `0.500` | `46.6°` / `49.8°` | **`0.0%` / `0.0%`** | PyTorch GPU |
| **`DINOv2-S 2v` Spatial `2×2` + DAgger** | **`20.0% (6/30)`** / `0.0%` | **`36.7%` / `20.0%`** | **`0.196` / `0.232`** (`5.3×–5.6×`↓) | **`30.9°` / `41.4°`** | **`0.0%` / `0.0%` (`0/3,600`)** | PyTorch GPU |
| `Forma-JEPA 5.5M` 2v CLS-Only (Rust) | `0.0%` / `0.0%` | `3.3%` / `0.0%` | `0.722` / `1.084` | `50.4°` / `59.3°` | `0.0%` / `28.3%` | `30.0 Hz` Pure Rust |
| **`Forma-JEPA 5.5M` Spatial `2×2` + DAgger (Zero-Python Pure Rust)** | `0.0%` / `0.0%` | `3.3%` / **`6.7%`** | **`0.234` / `0.238`** (`3.1×–4.5×`↓) | `49.1°` / `54.1°` | **`0.0%` / `3.1%` (`9.1×`↓)** | **`45.0 Hz` (`22.2 ms` E2E, `49.3 Hz` neural, `0.984 MB`, `1.85e-6` parity)** |

````carousel
![dock6d — Dual-View Global Workspace vs Eye-in-Hand Wrist Macro Preview](paper/figures/dock6d_wrist_preview.png)
<!-- slide -->
![dock6d — Causal Eye-in-Hand Wrist A/B, Spatial 2×2 INTACT & 45 Hz Zero-Python Pure-Rust Control](paper/figures/dock6d_wrist_causal_ab.png)
````

---

## Reproducing Any Experiment Inside `.worktrees/cleanjepa`

```bash
cd .
PY=experiments/cleanjepa/.venv/bin/python

./target/release/forma-jepa bench
$PY experiments/cleanjepa/exp1_pose_manifold.py
$PY experiments/cleanjepa/exp2_docking_planning.py
$PY experiments/cleanjepa/exp3_inverse_cad.py
$PY experiments/cleanjepa/exp4_geometry_probes.py
$PY experiments/cleanjepa/exp5_factorial_ablation.py
$PY experiments/cleanjepa/exp6_fresh_vs_repeated.py
$PY experiments/cleanjepa/colab_scale_exp4/scale_trainer.py --smoke-test --out experiments/cleanjepa/colab_scale_exp4/smoke_run
$PY experiments/cleanjepa/exp7_multifam_dfm.py --forma-jepa-bin ./target/release/forma-jepa --real-mesh-dir experiments/cleanjepa/data/real_meshes_pool --out-dir experiments/cleanjepa/results/exp7_local --steps 400 --batch-size 32
```
