# Long-Horizon (`-SG`) Anti-Collapse & `<500 KB` Edge World Models for Sculta-JEPA

**Experiment Suite:** `experiments/long_horizon_anticollapse/`
**Hardware:** Parallel NVIDIA L4 GPUs (Modal, `52` Matrix A runs + `5` Matrix B runs) & Apple Silicon CPU (`forma-jepa-rt` pure-Rust runtime)
**Outside Judges:** Sculta exact BVH socket clearance & 4-way contact (`dock3d`, `dock6d`) + exact CSG solid geometry (`min_wall`, `bore_radius`, `volume`, Euler genus, and 3D voxel IoU on `cad3d`)

---

## Executive Summary — Four Falsifiable Takeaways

Motivated by `@MarcJSchmidt`’s `~474k`-parameter zero-stop-gradient (`-SG`) PushT report (`48×48` grayscale, 32-step `0.90+ R²`, 3D PCA manifold comparisons) and Ren et al. (`arXiv:2611.35007`, *SVReg / Slow SVReg*), we built and executed a controlled `57`-run GPU ablation suite plus a `<500 KB` pure-Rust `INT8 W8A32` inference engine.

1. **Zero Stop-Gradient (`-SG`) with Explicit Variance/Sketch Regularization Is Mandatory for 32-Step Autoregressive Rollouts:**
   Under `K=8` multi-step unrolled training on `~471k–587k` attention-free Conv/MLP world models (`dock3d` & `cad3d`, `n=3` seeds each), target-detached `Stop-Grad (+SG)`, `EMA Target`, and `Pixel Recon WM` collapse onto `PR = 1.4–5.9` subspaces and **diverge exponentially over 32 open-loop rollout steps** (`R²(32) < -10⁶`, `p = 0.004`), whereas all five `-SG` regularized arms remain bounded across all 32 autoregressive steps.
2. **Resolved Paradox — Why `SIGReg` Looks "Fractured" in 3D PCA & Fails Unprobed Flat-L2 CEM While Winning Multi-Factor Linear Probes:**
   - **Unprobed Flat-L2 Planning & 3D PCA (`Slow SVReg` wins by `+1.6×` to `+2.6×`):** `SIGReg` and `VICReg` force an **isotropic `PR = 20.1–27.2` spherical Gaussian** across latent dimensions. Consequently, the top-3 principal components capture only **`17%–22%`** of total variance (appearing as a knotted ball in 3D PCA), and unweighted Euclidean distance $\|\hat{\mathbf{z}} - \mathbf{z}_{\text{goal}}\|_2$ dilutes task coordinates across 20+ orthogonal dimensions (`ρ_all = 0.328` on `cad3d`, `0.523` on `dock3d` — directly explaining the Visual Critic rank-dilution drop in `REPORT.md`). By contrast, **`Slow SVReg + Gated Residual (-SG)`** (`470,996` params, `use_projector=False`, `c_0 = 0.1`) concentrates **`76%–87%`** of latent energy onto a smooth 3D geometric simplex (`PR = 3.04–4.44`, lowest jaggedness `J = 1.345–1.361`), driving **unprobed flat-L2 distance correlation `ρ_all` to `0.843` on `cad3d` (`+2.57×` vs `SIGReg`) and `0.832` on `dock3d` (`+1.59×` vs `SIGReg`)**, and achieving the highest near-goal correlation on `cad3d` (`ρ_near = 0.579`).
   - **Probed Multi-Factor 3D Geometric Audits (`SIGReg + SADL` wins `R²(32)`):** Conversely, `Slow SVReg`’s low-rank spectral concentration (`PR = 3.0–4.4`) acts as an implicit bottleneck that squeezes low-pixel-variance secondary 3D invariants at long horizons (`cad3d` `min_wall R²(32) = 0.597`, mean `R²(32) = 0.431`; `dock3d` `clr_socket R²(32) = 0.757` on `64×64` RGB and **`0.796` on `48×48` grayscale**). Wiring `CleanJepa`’s **`SIGReg + SADL (-SG)`** bridge preserves all ~21–26 orthogonal subspaces across 32 autoregressive rollout steps, reaching **`clr_socket R²(1 → 32) = 0.971 → 0.901`** (mean `R²(32) = 0.883 ± 0.005`, `p = 0.004`) on `dock3d` and **`min_wall R²(1 → 32) = 0.984 → 0.967`** (mean `R²(32) = 0.641 ± 0.005`, closed-loop Visual CEM 3D IoU `0.949`) on `cad3d`.
3. **Action-Equivariance Law Confirmed on 6-DoF Pure-SSL `dock6d` (`0 DINOv2`, `0 State Aux`):**
   On dual-view `128×128` (`p=8`, `3.61M` `ViTEncoderV2`) 6-DoF assembly without `DINOv2` or state supervision, **`Pure SVReg (-SG)` + zero-cost Sculta `RGBD`** boosts unseen `DR-OOD` 3D translation probe `pos R²` by **`+3.58×` over `Pure SIGReg` (`0.4403` vs `0.1231`)**, reaches the best unseen `DR-OOD` socket clearance (`0.6262`) and 4-way contact accuracy (`72.5%` DR-OOD / `87.2%` Clean), and is the **only** pure-SSL arm whose 12-step open-loop `DR-OOD` rollout stays positive (`pos R²(12) = +0.040`, `clr R²(12) = +0.093`). However, **all 5 pure macro-pooled action-rollout SSL runs hit the `90.3°–103.7°` unseen `DR-OOD` $\mathrm{SO}(3)$ keyway orientation ceiling** (resulting in `0%–6.7%` keyed seating). Because `dock6d`’s asymmetric keyway tab spans `<0.4%` of pixels (`~2–3` wrist patches), swapping the anti-collapse regularizer alone cannot replace fine-patch spatial supervision (`DINOv2` patch distillation or local patch-masked / contact-conditioned objectives).
4. **Sub-`500 KB` Pure-Rust Edge Rollouts (`forma-jepa-rt`):**
   Exporting the trained `471k` `ConvEncoder + MLPPredictor + GatedResidualHead` checkpoints into standalone pure-Rust `forma-jepa-rt` (`1.18 MB` binary, zero Python, `0` `clippy` warnings) achieves **`< 10⁻⁵` max absolute error across 32 autoregressive steps in `FP32`**, **`0.370 ms` per 32-step trajectory (`147,380` imagined steps/s across 64 MPC candidates) in `FP16` (`938 KB`)**, and **`492.3 KB` in `INT8 W8A32`** (`3.75×` compression, `0.71 ms` cold load, **`> 0.99979` cosine similarity at rollout step 32**).

---

## Visual Diagnostics — 3D PCA Manifolds & 32-Step Rollout Curves

![Summary Curves & Closed-Loop Showdown](out/long_horizon_showdown_summary.png)

![dock3d 3D PCA Latent Manifolds & 32-Step Rollouts](out/pca3d_manifolds_dock3d.png)

![cad3d 3D PCA Latent Manifolds & 32-Step Rollouts](out/pca3d_manifolds_cad3d.png)

---

## Matrix A — 8-Arm Anti-Collapse Showdown (`~471k` Attention-Free ConvWM, `n = 3` Seeds)

All arms share the exact same attention-free `ConvEncoder` (`4×4` spatial flatten-projection, `ChannelLayerNorm2d` for `B=1` train/eval parity) + causal `MLPPredictor` (`history_size=3`) trained on `3,000` steps × `B=64` × `T=10` (`1.92M` fresh Sculta frames streamed on-the-fly, rollout curriculum $K: 1 \to 4 \to 8$). Frozen Ridge & Logistic probes are fit strictly on ground-truth encoder latents of disjoint training episodes and evaluated open-loop across $k = 1 \dots 32$ autoregressive steps.

### A.1 `dock3d` (`64×64` RGB, 3-DoF Contact-Rich Peg-in-Socket)

| Anti-Collapse Arm | Params | Enc `R²` | Mean `R²(1)` | Mean `R²(16)` | Mean `R²(32)` (± SD) | Primary `clr_socket` `R²(1 → 32)` | 4-Way Contact F1 `(1 → 32)` | `PR` | Jaggedness `J` ↓ | Flat-L2 `ρ_all` ↑ | Near-Goal `ρ_near` ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `SIGReg + SADL (-SG)` | `587,220` | **`+0.970`** | **`+0.970`** | **`+0.922`** | **`+0.883 ± 0.005`** | **`+0.971 → +0.901`** | `0.629 → 0.698` | `20.67` | `1.451` | `+0.513` | `+0.708` |
| `SIGReg / LeVJEPA (-SG)` | `587,220` | `+0.968` | `+0.964` | `+0.910` | `+0.872 ± 0.009` | `+0.961 → +0.900` | `0.619 → 0.726` | `20.13` | `1.448` | `+0.523` | **`+0.712`** |
| `VICReg (-SG)` | `520,788` | `+0.918` | `+0.880` | `+0.782` | `+0.701 ± 0.011` | `+0.901 → +0.757` | `0.601 → 0.579` | `20.17` | `1.489` | `+0.484` | `+0.631` |
| `SVReg (-SG)` | `520,788` | `+0.877` | `+0.814` | `+0.712` | `+0.674 ± 0.020` | `+0.869 → +0.775` | `0.531 → 0.674` | `6.60` | `1.444` | `+0.787` | `+0.656` |
| **`Slow SVReg + GatedRes (-SG)`** | **`470,996`** | `+0.942` | `+0.944` | `+0.828` | `+0.650 ± 0.030` | `+0.939 → +0.757` | `0.607 → 0.570` | **`4.44`** | **`1.361`** | **`+0.832`** | `+0.665` |
| `Stop-Grad (+SG)` | `520,788` | `+0.589` | `-4.29e6` | `-1.84e6` | `-1.74e6` *(div)* | `-7.39e6 → -1.91e6` | `0.229 → 0.227` | `2.30` | `3.827` | `+0.242` | `+0.227` |
| `EMA Target (+SG)` | `520,788` | `+0.575` | `-2.84e8` | `-2.21e8` | `-2.22e8` *(div)* | `-7.96e7 → -2.84e7` | `0.123 → 0.157` | `2.07` | `9.136` | `+0.177` | `+0.194` |
| `Pixel Recon WM` | `520,788` | `+0.419` | `-2.62e8` | `-5.05e8` | `-6.20e8` *(div)* | `-2.12e8 → -3.87e8` | `0.135 → 0.140` | `1.36` | `8.579` | `+0.183` | `+0.213` |

### A.2 `cad3d` (`64×64` RGB, 4-DoF Parametric CSG Morphing + Closed-Loop Inverse CAD Visual CEM)

| Anti-Collapse Arm | Params | Enc `R²` | Mean `R²(1)` | Mean `R²(32)` (± SD) | Primary `min_wall` `R²(1 → 32)` | Genus AUROC `(1 → 32)` | `PR` | Jaggedness `J` ↓ | Flat-L2 `ρ_all` ↑ | Near-Goal `ρ_near` ↑ | Visual CEM 3D IoU ↑ | CEM Param NMAE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `SIGReg + SADL (-SG)` | `587,348` | **`+0.662`** | **`+0.737`** | **`+0.641 ± 0.005`** | **`+0.984 → +0.967`** | `0.472 → 0.617` | `25.51` | `1.514` | `+0.333` | `+0.550` | `0.949` | `0.148` |
| `SIGReg / LeVJEPA (-SG)` | `587,348` | `+0.661` | `+0.733` | `+0.639 ± 0.004` | `+0.986 → +0.961` | `0.424 → 0.627` | `25.06` | `1.511` | `+0.328` | `+0.551` | `0.950` | `0.144` |
| `VICReg (-SG)` | `520,916` | `+0.659` | `+0.732` | `+0.621 ± 0.001` | `+0.976 → +0.934` | `0.485 → 0.612` | `27.18` | `1.538` | `+0.255` | `+0.539` | **`0.953`** | **`0.137`** |
| **`Slow SVReg + GatedRes (-SG)`** | **`471,124`** | `+0.627` | `+0.670` | `+0.431 ± 0.033` | `+0.833 → +0.597` | **`0.546 → 0.630`** | **`3.04`** | **`1.345`** | **`+0.843`** | **`+0.579`** | `0.939` | `0.220` |
| `SVReg (-SG)` | `520,916` | `+0.327` | `+0.357` | `+0.237 ± 0.004` | `+0.653 → +0.379` | `0.419 → 0.596` | `7.49` | `1.433` | `+0.714` | `+0.578` | `0.939` | `0.220` |
| `Stop-Grad (+SG)` | `520,916` | `+0.636` | `-2.02e9` | `-2.70e10` *(div)* | `-4.98e9 → -6.64e10` | `0.591 → 0.532` | `5.86` | `2.862` | `+0.213` | `+0.173` | `0.919` | `0.363` |
| `EMA Target (+SG)` | `520,916` | `+0.667` | `-7.05e7` | `-1.56e8` *(div)* | `-3.26e7 → -7.30e7` | `0.578 → 0.550` | `3.01` | `8.726` | `+0.227` | `+0.178` | `0.918` | `0.350` |
| `Pixel Recon WM` | `520,916` | `+0.482` | `-2.37e8` | `-1.70e8` *(div)* | `-4.64e8 → -1.85e8` | `0.578 → 0.550` | `1.55` | `3.209` | `+0.205` | `+0.066` | `0.916` | `0.326` |

### A.3 Low-Resolution `48×48` Grayscale Ablation (`Slow SVReg + GatedRes`, `~427k` Params, `n = 2` Seeds)

Testing Marc’s exact `48×48` single-channel grayscale input regime (`in_chans=1`) on `Slow SVReg + GatedResidualHead`:

| Environment | Input Format | Total Params | Mean `R²(1)` | Mean `R²(32)` | Primary Invariant `R²(1 → 32)` | Closed-Loop CEM 3D IoU |
|---|---|---:|---:|---:|---:|---:|
| `dock3d` | `64×64` RGB (`C=3`) | `470,996` | `+0.9441` | `+0.6503` | `+0.939 → +0.757` (`clr_socket`) | — |
| `dock3d` | **`48×48` Gray (`C=1`)** | **`426,740`** | `+0.9346` | **`+0.6713`** | **`+0.938 → +0.796`** (`clr_socket`) | — |
| `cad3d` | `64×64` RGB (`C=3`) | `471,124` | `+0.6697` | `+0.4306` | `+0.833 → +0.597` (`min_wall`) | `0.939` |
| `cad3d` | **`48×48` Gray (`C=1`)** | **`426,868`** | `+0.6448` | **`+0.4753`** | **`+0.803 → +0.624`** (`min_wall`) | **`0.938`** |

**Result:** Stripping RGB color and dropping resolution to `48×48` grayscale (`426.7k` params, `-9.4%` smaller) **actually improves 32-step open-loop `R²(32)` retention** on both `dock3d` (`0.650 → 0.671`, primary `clr_socket R²(32): 0.757 → 0.796`) and `cad3d` (`0.431 → 0.475`, primary `min_wall R²(32): 0.597 → 0.624`) while matching closed-loop Visual CEM 3D IoU (`0.938` vs `0.939`). Removing redundant color channels prevents `Slow SVReg`’s low-rank variance floor from spending capacity on shading/albedo variations.

### A.4 Episode-Clustered Paired Bootstrap (`500` Resamples, Seed-Averaged)

| Comparison (`Slow SVReg -SG` vs. Baseline) | `dock3d` Long-Horizon MSE Reduction (`95% CI`, `p`) | `cad3d` Long-Horizon MSE Reduction (`95% CI`, `p`) | `cad3d` Visual CEM IoU Gain (`95% CI`, `p`) |
|---|---|---|---|
| vs. `Stop-Grad (+SG)` | `+1.91e6` (`[+1.84e6, +2.00e6]`, `p = 0.004`) | `+2.73e10` (`[+2.73e10, +2.73e10]`, `p = 0.004`) | **`+0.0199`** (`[+0.0168, +0.0227]`, `p = 0.004`) |
| vs. `EMA Target (+SG)` | `+2.36e8` (`[+2.35e8, +2.37e8]`, `p = 0.004`) | `+1.18e8` (`[+1.18e8, +1.18e8]`, `p = 0.004`) | **`+0.0209`** (`[+0.0167, +0.0250]`, `p = 0.004`) |
| vs. `Pixel Recon WM` | `+5.82e8` (`[+5.79e8, +5.86e8]`, `p = 0.004`) | `+1.72e8` (`[+1.72e8, +1.72e8]`, `p = 0.004`) | **`+0.0227`** (`[+0.0183, +0.0267]`, `p = 0.004`) |
| vs. `SVReg (-SG)` (no slow/gate) | `+0.0390` (`[-0.0466, +0.1137]`, `p = 0.291`) | **`+0.2224`** (`[+0.1587, +0.2991]`, `p = 0.004`) | `+0.0001` (`[-0.0012, +0.0014]`, `p = 0.930`) |
| vs. `VICReg (-SG)` | `-0.0218` (`[-0.0886, +0.0416]`, `p = 0.475`) | `-0.1385` (`[-0.1735, -0.1009]`, `p = 0.004`) | `-0.0147` (`[-0.0187, -0.0105]`, `p = 0.004`) |
| vs. `SIGReg (-SG)` | `-0.1784` (`[-0.2442, -0.1251]`, `p = 0.004`) | `-0.1557` (`[-0.1905, -0.1180]`, `p = 0.004`) | `-0.0114` (`[-0.0159, -0.0066]`, `p = 0.004`) |
| vs. `SIGReg + SADL (-SG)` | `-0.1937` (`[-0.2596, -0.1409]`, `p = 0.004`) | `-0.1569` (`[-0.1912, -0.1192]`, `p = 0.004`) | `-0.0106` (`[-0.0148, -0.0063]`, `p = 0.004`) |

---

## Matrix B — Pure-SSL 6-DoF `dock6d` Domain-Randomization Showdown (`0 DINOv2`, `0 State Aux`)

Identical `3.61M` `ViTEncoderV2` (`128×128`, `p=8`, `2D RoPE`, dual-view `global + wrist`) trained for `900` steps (`B=24`, multi-step token rollout curriculum $K: 2 \to 4$, independent per-frame RGB hue jitter) with **zero `DINOv2` teacher and zero privileged geometric heads**, followed by `400` shared expert demos (`DenseCrossAttnIntact`, `K=4` action chunking) + `140` on-policy DAgger episodes evaluated on the canonical `30 Clean + 30 Unseen DR-OOD` cross-barrier tasks:

| Pure-SSL Arm (`0 DINOv2`) | Modality | Clean `pos R²` | Unseen DR-OOD `pos R²` ↑ | Unseen DR-OOD `SO(3)` Err ↓ | Unseen DR-OOD `sock_clr R²` ↑ | DR-OOD Contact Acc ↑ | 12-Step Rollout DR-OOD `pos R²(12)` | 12-Step Rollout DR-OOD `clr R²(12)` | Clean / DR-OOD Docked % (DAgger) | Clean Barrier Collisions |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Pure SVReg (-SG)`** | `RGBD` (`C=4`) | `+0.569` | **`+0.440`** | **`90.31°`** | **`+0.626`** | **`72.5%`** | **`+0.040`** | **`+0.093`** | `0.0% / 0.0%` | **`2` (`0.22%`)** |
| `Pure Slow EMA v2 (+SG)` | `RGBD` (`C=4`) | **`+0.721`** | `+0.343` | `97.82°` | `+0.602` | `68.1%` | `-1.063` | `-5.664` | **`6.7% / 0.0%`** | `8` (`0.89%`) |
| `Pure SIGReg (-SG)` | `RGBD` (`C=4`) | `+0.465` | `+0.123` | `103.73°` | `+0.591` | `69.2%` | `-0.643` | `-0.526` | `3.3% / 0.0%` | `22` (`2.44%`) |
| `Pure Slow SVReg (-SG)` | `RGBD` (`C=4`) | `+0.608` | `+0.104` | `97.26°` | `+0.480` | `66.1%` | `-2.283` | `-4.308` | `3.3% / 0.0%` | `17` (`1.89%`) |
| `Pure Slow SVReg (-SG)` | `RGB` (`C=3`) | `-0.640` | `-0.317` | `97.07°` | `+0.059` | `59.4%` | `-0.534` | `-0.316` | `0.0% / 0.0%` | `403` (`44.78%`) |
| *Ref: `v2` (`EMA + DINOv2`, `V2_UPGRADES_REPORT.md`)* | *`RGBD` (`C=4`)* | *`+0.916`* | *`+0.883`* | *`17.57°`* | *`+0.903`* | *`86.4%`* | — | — | *`96.7% / 90.0%`* | *`0` (`0.0%`)* |

**Scientific Diagnosis:**
- **Where `SVReg (-SG)` + `RGBD` succeeds without any teacher:** Compared to `Pure SIGReg`, `Pure SVReg (-SG)` on `RGBD` multiplies unseen `DR-OOD` 3D position probe fidelity by `+3.58×` (`0.123 → 0.440`), avoids 12-step open-loop rollout drift (`pos R²(12) = +0.040` vs `-1.063` for `EMA` and `-0.643` for `SIGReg`), and reduces Clean barrier collisions to `0.22%` (`2` steps across `900` rollout steps, vs `44.8%` for `RGB`-only).
- **Why the `<12°` `SO(3)` keyway barrier persists under pure macro-pooled temporal prediction:** Unlike 2D PushT (`48×48`), where the T-block’s orthogonal arms span ~15% of the image area, `dock6d`’s asymmetric keyway tab occupies `<0.4%` of pixels on an otherwise axisymmetric cylinder under `±180°` HSV + clutter randomization. Macro-pooled (`[CLS, 2×2 quadrants]`) temporal prediction achieves low prediction loss using 3D peg translation and socket clearance alone, leaving keyway yaw unidentifiable (`90.3°–103.7°`). Breaking `<20°` unseen `DR-OOD` $\mathrm{SO}(3)$ without `DINOv2` therefore requires a **local sub-patch objective** (high-ratio spatial patch masking at `p ≤ 8` or explicit torque/keyway-jamming contact transitions), exactly as predicted by the Action-Equivariance Law.

---

## Phase 4 — Pure-Rust `<500 KB` `forma-jepa-rt` Edge Dynamics Runtime

Both trained `Slow SVReg + GatedResidualHead` checkpoints (`dock3d`: `470,996` params; `cad3d`: `471,124` params) were exported to `safetensors`, quantized to `FP16` and row-wise `INT8 W8A32`, and verified across **32 autoregressive rollout steps** in pure-Rust `forma-jepa-rt` (`1.183 MB` standalone binary, zero external ML runtime, `0` `clippy` warnings, `7/7` Rust unit tests passing):

| Checkpoint | Precision | `safetensors` Size | Cold Load | 32-Step Max Abs Err vs. PyTorch | Step-32 Min Cosine Sim | 1-Frame Encode | **1×32 Open-Loop Rollout** | **64×32 MPC Batch (`2,048` steps)** | **Imagined Steps / sec** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dock3d` (`471.0k`) | `FP32` | `1,846.1 KB` | `0.703 ms` | **`7.63 × 10⁻⁶`** | **`0.99999999999989`** | `1.837 ms` | **`0.379 ms`** | `14.73 ms` | `139,041 / s` |
| `dock3d` (`471.0k`) | `FP16` | `937.9 KB` (`2.0×`) | `1.581 ms` | `4.21 × 10⁻³` | **`0.99999986`** | `1.803 ms` | **`0.370 ms`** | **`13.90 ms`** | **`147,380 / s`** |
| `dock3d` (`471.0k`) | **`INT8 W8A32`** | **`492.3 KB` (`3.75×`)** | **`0.711 ms`** | `1.92 × 10⁻¹` | **`0.999797`** | `3.334 ms` | **`0.722 ms`** | `49.37 ms` | `41,480 / s` |
| `cad3d` (`471.1k`) | `FP32` | `1,846.6 KB` | `1.647 ms` | **`9.89 × 10⁻⁶`** | **`0.99999999999975`** | `2.971 ms` | **`0.441 ms`** | `16.44 ms` | `124,589 / s` |
| `cad3d` (`471.1k`) | `FP16` | `938.1 KB` (`2.0×`) | `2.140 ms` | `8.14 × 10⁻³` | **`0.99999981`** | `3.047 ms` | **`0.734 ms`** | `23.27 ms` | `87,998 / s` |
| `cad3d` (`471.1k`) | **`INT8 W8A32`** | **`492.5 KB` (`3.75×`)** | **`0.882 ms`** | `1.93 × 10⁻¹` | **`0.999876`** | `4.601 ms` | **`0.797 ms`** | `45.40 ms` | `45,110 / s` |

---

## Concrete Recommendations for `CleanJepa`, `action-equivariance-3d`, and `wrong.systems`

1. **Match the Anti-Collapse Regularizer to the Downstream Readout Geometry:**
   - Use **`SlowSVReg` + `GatedResidualHead` (`head_mode="gated_residual"`, `c_0 = 0.1`, `48×48` gray or `64×64` RGB)** whenever the planner or critic operates in **unprobed flat-L2 latent space** (zero-shot Visual CEM, MPPI, latent path-smoothing, or 3D manifold visualization), where `SIGReg`’s isotropic rank expansion dilutes Euclidean distance (`ρ_all: 0.33 → 0.84`).
   - Use **`SIGReg + SADL (-SG)`** whenever downstream heads use **learned linear probes or cross-attention** (`INTACT-v2`, multi-defect DFM screening) that must simultaneously read out low-pixel-variance geometric invariants (`min_wall R²(32) = 0.967`, `clr_socket R²(32) = 0.901`).
2. **Adopt 32-Step Probed Physical $R^2(k)$ + 3D PCA Rollout Overlays as Standard `CleanJepa` Gatekeepers:**
   `probed_rollout_r2`, `participation_ratio`, `trajectory_jaggedness`, and `distance_rank_correlation` (`ρ_all`, `ρ_near`) in `cleanjepa.evaluation` immediately catch catastrophic multi-step drift (`+SG`, `EMA`, `Pixel Recon`) and isotropic rank dilution (`SIGReg`, `VICReg`) that 1–3 step `rMSE` misses.
3. **Ship `<500 KB` `ConvWorldModel` (`INT8 W8A32` / `FP16`) for Real-Time MPC & WASM Imagination:**
   At `492 KB` (`INT8`) / `938 KB` (`FP16`) and `0.37 ms` per 32-step rollout (`147k` imagined steps/s on CPU), `forma-jepa-rt`’s attention-free `ConvWorldModel` provides a drop-in imagination and collision-lookahead engine inside `<8 MB` Rust/WASM tools.
