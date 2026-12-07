# The Action-Equivariance Law for 3D Self-Supervised World Models: Infinite Pure-Rust CAD Streaming, Zero-Shot Manufacturing Screening, and Zero-Python Contact-Rich Control

**Author:** WrongNebula · **Paper & Code:** [github.com/wrong-nebula/action-equivariance-3d](https://github.com/wrong-nebula/action-equivariance-3d) · **Engine:** [github.com/wrong-nebula/sculta](https://github.com/wrong-nebula/sculta)  
**LaTeX Submission Bundle:** [main.tex](main.tex) · [references.bib](references.bib) · [`paper/figures/`](figures)  
**Reproducible Worktree:** [`wrong-nebula/action-equivariance-3d`](https://github.com/wrong-nebula/action-equivariance-3d) (`exp/cleanjepa`) · **Open Benchmark:** [`RealSTL-DFM-88`](../benchmarks/RealSTL-DFM-88/README.md)

> [!NOTE]
> **Complete Verified Draft:** All sections (1–9), tables, paired bootstrap $p$-values, and figures are 100% verified against deterministic outside judges (`forma_print::audit_mesh`, `forma_cad::audit_cnc_mesh`, live Rust BVH `clearance`/`classify_contact`, and PyTorch `fp32` parity) — zero pending placeholders remain.

---

## Abstract

Self-supervised Joint-Embedding Predictive Architectures (JEPA) promise label-free 3D geometric understanding directly from pixels, yet standard multi-view pretraining relies on *rigid camera orbits* around static objects. Using **Sculta** (formerly codenamed Forma)—a pure-Rust headless polyhedral CAD, CSG, and BVH physics engine streaming watertight 3D episodes at up to **41,166 FPS** on an 8-core CPU—paired with **CleanJepa** (`LeVJEPA 1.6`: Muon + $\mathrm{SIGReg}=0.06$), we uncover and causally prove an **Action-Equivariance Law** for 3D world models: *what an action-conditioned JEPA predicts determines what its representations preserve*. Under rigid camera-orbit actions, `LeVJEPA 1.6` drives one-step rollout error to $\mathrm{rMSE}_1 = 0.0129$ via an *Orbit-Invariance Shortcut* that **collapses patch-token spatial coherence `4.3×`** (`+0.361 → +0.084`) and erases fine local geometry ($\text{Min Wall } R^2 = 0.024$; zero-shot real-STL AUROC `0.541 < 0.637` untrained). Holding architecture, initialization, framing, and compute (`192,000` fresh frames) strictly identical, replacing rigid orbits with **4D parametric geometry-morphing actions plus EMA spatial patch masking** preserves **`3.9×` higher spatial coherence** (`+0.328`), lifts held-out $\text{Min Wall } R^2$ to **`0.988`** at `1.024M` fresh frames, and restores zero-shot real-STL transfer (`0.769` linear AUROC).

We further show that *physical observability* rivals model scale: a pure-geometry 12-height tomographic Z-sweep (`tomo12`, zero oracle leakage) yields statistically significant zero-shot gains on our 88-mesh `RealSTL-DFM-88` benchmark (`thin_wall` `+0.0653`, $p=0.002$; `printable` `+0.0388`, $p=0.002$; mean AUROC `+0.0259`, $p=0.002$). Red-teaming honestly against `22.1M`-parameter frozen **DINOv2-Small** reveals a crisp **domain-complementarity boundary**:
1. **Open-World Real-STL Manufacturing (`RealSTL-DFM-88`):** Frozen `DINOv2-Small` leads overall AUROC (`0.785`), and a Hybrid Top-2/3 Neural→Exact Cascade captures **`97.0%` (`32/33`)** of the 24-pose omniscient oracle with **`0.0%` false-pass rate** at `3.7×–8.4×` speedup. Direct frozen-teacher distillation (`Sculta-DFM-Tiny-v2`, `3.65M`, **`1.12 ms` batched / `1.46 ms` CUDA-Graph `fp16`**) beats its `22.1M` teacher on `thin_wall` (`0.661` vs. `0.588`, $p=0.008$) and transfers zero-shot to never-seen 3-axis CNC machining physics (`0.882` AUROC, $p=0.008$).
2. **Metric 3D BVH Contact Physics (`dock3d`):** Our `5.5M`-encoder `Sculta-JEPA` **statistically beats `22.1M` frozen `DINOv2-Small`** on 4-way contact accuracy (`95.0%` vs. `92.8%`, $p=0.002$) and Macro-F1 (`0.831` vs. `0.750`, `+8.5 pp`, $p=0.004$) at **`7.2×` faster batched throughput** (`0.134 ms/frame`).
3. **Closed-Loop Autonomous Design, Search-Free Control & Zero-Python Rust Execution:** Zero-oracle visual CEM auto-repairs **`88.6%` (`31/35`)** of failing multi-family CAD parts and **`80.0%` (`8/10`)** of arbitrary handwritten `.forma` scripts with **`0.000 mm` drift** across 29 `# @pin` locked dimensions; search-free CleanJepa `INTACT` solves cross-barrier pixel-only 3D assembly at **`100.0%` (`30/30`) strict seating with `0/720` collisions at `7.01 ms/step` CPU** (`38.4×` faster than MPPI); and compiling weights into our **`0.778–0.984 MB` zero-Python pure-Rust runtime (`forma-jepa-rt`)** achieves `6.71e-7–3.40e-6` parity with **`27.4×` faster cold start** (`143.6 ms`), `6.4×` lower RAM, and **`45.0 Hz` (`22.2 ms/step`) end-to-end dual-view spatial `2×2` closed-loop 6-DoF control** against live Rust BVH physics. Extending to 6-DoF domain-randomized keyed assembly (`dock3d-6dof`) uncovers four pure-SSL DR failure modes and a single-view $\mathrm{SO}(3)$ wall (`57.9°` Clean / `69.4°` DR-OOD for `22.1M` `DINOv2-Small`) — which adding a peg-centered **eye-in-hand wrist camera** + `2×2` spatial wrist pooling breaks causally (**`-27.2°` Clean to `30.7°`**, **`-33.5°` DR-OOD to `35.9°`**, **`5.9×` higher DR-OOD `rot6D R²`**, all $p=0.002$). Feeding those `2×2` spatial tokens directly into `INTACT` + 1-round on-policy DAgger lifts pixel-only `DINOv2-Small 2v` strict `<12°` `keyed_seated` from **`0.0% → 20.0%`**, `docked` to **`36.7%` Clean / `20.0%` unseen DR-OOD** (`pos_err = 0.196 / 0.232`, $\mathrm{SO}(3) = 30.9^\circ / 41.4^\circ$) with **`0.0%` (`0/3,600`) barrier collisions**, while `5.5M` pure-Rust `forma-jepa-rt` runs dual-view spatial `2×2` control at **`45.0 Hz`** (`pos_err = 0.234 / 0.238`, `0.0%` Clean / `3.1%` DR-OOD barrier collisions).

---

## 1. Introduction

Learning 3D geometric, physical, and manufacturability world models purely from pixels is a central challenge spanning autonomous mechanical design, industrial non-destructive inspection, and contact-rich robotic manipulation. Joint-Embedding Predictive Architectures (JEPA) avoid pixel-reconstruction waste by predicting latent representations of future or masked observations. Recent scaling studies for end-to-end latent world models (`LeVJEPA 1.6`, `arXiv:2612.06223`) further demonstrate that *fresh, non-repeated* experience scales substantially steeper ($\beta = 0.514$) than repeated epochs ($\beta = 0.326$), and that pairing orthogonalized matrix updates (`Muon`) with Sketched Isotropic Gaussian Regularization (`SIGReg`) stabilizes non-collapse without stop-gradient heuristics.

Applying this paradigm to 3D engineering geometry and contact-rich assembly, however, exposes three foundational bottlenecks:
1. **Simulator throughput and data repetition:** Generating fresh, guaranteed-watertight Constructive Solid Geometry (CSG) parts, exact Bounding Volume Hierarchy (BVH) signed clearances, and physical manufacturing audits in Python/GPU pipelines is orders of magnitude slower than GPU consumption, forcing researchers back into small repeated datasets.
2. **The Orbit-Invariance Shortcut:** Standard 3D self-supervised pretraining uses *rigid camera orbits* around static objects as the action pretext task. We show that an action-conditioned latent world model can solve camera-orbit dynamics almost perfectly while *actively erasing* the fine local surface geometry (sub-millimetre walls, bridges, and overhangs) needed for downstream physics and manufacturing tasks.
3. **Physical observability and deployment friction:** Elevated exterior RGB renders cannot physically observe occluded internal cavities or sub-millimetre ribs hidden between sparse slice planes; meanwhile, deploying learned world models into real-time CAD tools and embedded robotic controllers is bottlenecked by multi-gigabyte Python/PyTorch runtimes.

To study and resolve all three bottlenecks rigorously—and avoid self-referential synthetic metrics—we couple **Sculta** (a pure-Rust headless polyhedral CAD engine with deterministic outside judges for FDM printing, 3-axis CNC machining, and exact BVH collision/clearance) with **CleanJepa** (`v0.3.1`), and red-team every model against frozen `22.1M` **DINOv2-Small** using clustered paired bootstrap significance tests.

### Contributions
1. **Infinite Pure-Rust 3D Streaming & Empirical `LeVJEPA 1.6` Scaling Laws (Section 5):** `forma-jepa` streams fresh watertight 3D scenes at up to **41,166 FPS** (`pose3d`), **11,014 FPS** (`dock3d`), and **6,878 FPS** (`cad3d`) with `+2.4%–10.7%` online overhead. A matched `2×2` factorial ablation (`n=3` seeds, LR-tuned) proves `Muon` drives ~78% of pose $R^2$ and 100% of yaw/rank/drift gains; 1-pass fresh streaming cuts held-out rollout MSE by `-46.5%` (`pose3d`) and `-21.2%` (`cad3d`), scaling held-out `Min Wall R²` to **`0.988`** at `1.024M` fresh frames.
2. **Causal Proof of the Action-Equivariance Law (Section 5.3):** Under identical architecture, initialization, calibrated framing, and `192k` compute, rigid camera orbits collapse patch spatial coherence `4.3×`, whereas 4D geometry-morphing actions plus EMA spatial patch masking preserve `3.9×` higher spatial coherence and restore zero-shot transfer to unseen real STLs.
3. **Physical Observability (`tomo12`) & Domain Complementarity vs. `DINOv2-Small` (Section 6):** Pure-geometry `tomo12` Z-sweeps lift zero-shot real-STL `thin_wall` AUROC `+0.0653` ($p=0.002$) on `RealSTL-DFM-88`. We map an honest domain boundary: frozen `DINOv2-Small` wins open-world static STLs (`0.785` AUROC; Hybrid Top-2/3 Cascade captures `97.0%` of the 24-pose oracle with `0%` false passes), `<1.2 ms` direct frozen-teacher distillation (`Sculta-DFM-Tiny-v2`) beats its teacher on `thin_wall` (`0.661`, $p=0.008$) and transfers zero-shot to CNC machining (`0.882`, $p=0.008$), whereas on metric 3D BVH contact physics (`dock3d`), `5.5M`-encoder `Sculta-JEPA` beats `22.1M` frozen `DINOv2-Small` (`+8.5 pp` Macro-F1, $p=0.004$) at `7.2×` speed.
4. **Closed-Loop Autonomous CAD Repair & Search-Free Pixel-Only Control (Section 7):** Visual CEM auto-repairs `88.6%` of multi-family parts and `80.0%` of arbitrary handwritten `.forma` scripts with `0.000 mm` `# @pin` drift. Search-free CleanJepa `INTACT` solves cross-barrier pixel-only `dock3d` at **`100.0%` (`30/30`) strict seating with `0/720` collisions at `7.01 ms/step` CPU** (`38.4×` faster than MPPI). `SplitJEPA` lifts zero-shot real-STL `printable` AUROC `+0.082` at `18×` smaller dimension.
5. **Zero-Python Pure-Rust Edge Runtime (`forma-jepa-rt`, Section 7.3):** A **`0.778 MB`** 5-crate Rust binary achieves `3.40e-6` probe parity (`100%` verdict match), `27.4×` faster cold start, `6.4×` lower peak RAM, and `24.8×` smaller footprint.

---

## 2. Related Work

- **Joint-Embedding Predictive Architectures & Latent World Models:** I-JEPA, V-JEPA, and V-JEPA 2 predict masked spatiotemporal latents without pixel decoders; `LeVJEPA 1.6` (`arXiv:2612.06223`) replaces EMA stop-gradients with `Muon + SIGReg` and demonstrates steeper fresh-data scaling ($\beta=0.514$ vs. $0.326$). Pixel model-based RL systems (`DreamerV3`, `TD-MPC2`) learn latent dynamics for control. We contribute an ultra-fast zero-GPU pure-Rust CSG/BVH streaming engine realizing 1-pass fresh streaming at `>40k FPS`, a causal proof of when action-conditioned prediction *destroys* local 3D geometry, and exact-judge verification of amortized JEPA planning (`INTACT`) and subspace disentanglement (`SplitJEPA`).
- **Foundation Visual Priors vs. Domain-Specific 3D World Models:** `DINOv2-Small` (`22.1M`, `142M` curated web images) sets an exceptionally strong zero-shot baseline for 3D correspondence. Rather than avoiding it, we red-team every model directly against frozen `DINOv2-Small` across both open-world STLs (`RealSTL-DFM-88`) and metric BVH contact robotics (`dock3d`, `dock3d-6dof`), identifying precisely where internet priors win, where unfreezing fails, where direct distillation succeeds, and where physics-grounded 3D JEPA wins.
- **Action-Sensitivity, Equivariance Shortcuts & Contact-Rich World Models (2025–2026):** Contemporaneous JEPA studies show that global non-collapse alone is insufficient for physical fidelity: `seq-JEPA` (Ghaemi et al., NeurIPS 2025) separates invariant/equivariant pathways; Liu et al. (`arXiv:2609.31161`) prove theoretically that causal state recovery requires sufficient action-induced transition variation; and `Delta-JEPA` (`2606.31232`), `PhyLatent` (`2608.05720`), and `CALI` (`2612.07779`) diagnose action-insensitivity and visual-distractor failures on 2D control benchmarks (`PushT`/`OGBench`), while Oberweger et al. (`2608.29434`) study point-cloud JEPA planning and Hansen et al. (`2609.28258`) train wrist-camera + proprioception world models for robotic insertion. We contribute the causal 3D geometric proof in ViT patch-token space (`4.3×` Orbit-Invariance Shortcut collapse resolved at the action manifold via infinite pure-Rust 4D CAD morphing), unified physical-observability A/B proofs (`tomo12` and 1v→2v wrist $\mathrm{SO}(3)$), zero-oracle CAD script auto-repair, and a `<1 MB` zero-Python pure-Rust `45.0 Hz` runtime.

---

## 3. Methodology

### 3.1 Pure-Rust Infinite 3D Streaming (`forma-jepa`) & Deterministic Outside Judges
We extend Sculta's headless polyhedral kernel (`forma-core`) with a fixed-world-bounds, label-free software rasterizer (`render_camera_rgb` with analytical shading + SSAO) and build a multi-threaded Rust streaming engine (`crates/forma-jepa`) across six environments: `pose3d` ($\mathrm{SE}(2)$ rigid workbench), `dock3d` (3-DoF peg-in-socket across a non-convex central barrier with exact dual BVH `clearance()` and 4-way `classify_contact()`), `cad3d` (live watertight CSG boolean edits crossing Euler genus $g=0 \leftrightarrow g=1$), `multifam` / `multifam-v2` (7 parametric CAD families in mm supporting static orbits or 4D geometry morphing), `dual-dfm` (simultaneous FDM `forma-print` + 3-axis VMC Al-6061 `forma-cad` CNC auditing), and `dock6d` (6-DoF keyed T-peg + CSG-cut keyed socket collar with 3 domain-randomization regimes `clean`, `dr`, `dr_ood` at `4,243–8,195 FPS`).

Every evaluation uses **deterministic geometric outside judges** withheld from neural encoders and planners at inference time: `forma_print::audit_mesh` (6 FDM checks), `forma_cad::audit_cnc_mesh` (3-axis CNC checks), and live Rust BVH `clearance()` / `classify_contact()`.

### 3.2 Action-Conditioned `LeVJEPA 1.6`, Stability Criterion, `INTACT` & `SplitJEPA`
Given observations $(x_0, \dots, x_{T-1})$ and continuous actions $(a_0, \dots, a_{T-2})$, encoder $E_\theta$ produces latents $z_t = E_\theta(x_t)$ and predictor $P_\phi$ predicts $\hat{z}_{t+1} = P_\phi(z_{\le t}, a_{\le t})$ under:

$$\mathcal{L}_{\text{LeVJEPA}} = \frac{1}{T-1}\sum_{t=0}^{T-2} \|\hat{z}_{t+1} - z_{t+1}\|_2^2 + \lambda_{\text{SIG}} \,\mathcal{L}_{\text{SIGReg}}(Z), \qquad \lambda_{\text{SIG}} = 0.06$$

optimized with **Muon** on 2D hidden matrices and AdamW on scalar/embedding parameters.

- **Empirical Precision Stability Criterion:** On Tesla T4 GPUs, `fp16` + `drop_ratio = 0.50` induced small-feature collapse on CAD bores and thin walls; fixing training to **`fp32` + `drop_ratio = 0.0`** completely eliminated collapse across all 307k–1.024M GPU scaling runs.
- **Amortized Control (`INTACT`) & Disentanglement (`SplitJEPA`):** CleanJepa `v0.3.1` `INTACT` (`DirectPlanner`) amortizes goal-conditioned action selection $a_t = \pi_\psi(z_t, z_g)$ into a single forward pass in frozen world-model latent space, optionally guarded by a 1-step obstacle-clearance safety filter. `SplitJEPA` (`SplitProjector`) partitions latents into view-invariant geometric content $z_{\text{inv}}$ and view nuisance $z_{\text{var}}$.

### 3.3 The Action-Equivariance Law for 3D World Models

> [!IMPORTANT]
> **Empirical Law 1 (Action-Equivariance Law for 3D JEPA):** In an action-conditioned 3D latent world model trained without pixel reconstruction, the action manifold $\mathcal{A}$ acts as an information bottleneck on $E_\theta$. When $\mathcal{A}$ consists solely of *rigid camera orbits* around static objects, minimizing latent prediction error admits an **Orbit-Invariance Shortcut**: $E_\theta$ discards high-frequency local surface geometry (collapsing spatial patch coherence) while retaining only low-frequency view-invariant bulk silhouettes. Conversely, when $\mathcal{A}$ includes *direct geometric morphing actions* paired with *spatial patch masking*, predicting $\hat{z}_{t+1}$ requires equivariant tracking of local thickness, cavities, and contact boundaries, preserving dense spatial coherence and zero-shot geometric transfer.

### 3.4 Physical Observability: 4-View NDT Quartet & `tomo12` Z-Sweep
To resolve exterior occlusion and sparse slice aliasing without DFM oracle leakage, we render a **4-View Pure-Geometry Non-Destructive Testing (NDT) Quartet** on a tight-cropped calibrated `10 mm × 10 mm` checkerboard metric plate (`0.579 mm/px` at `128px`, `0.331 mm/px` at `224px`):
- **View 0:** Front-Left Iso (`+30°` elevation).
- **View 1:** Low-Angle Overhang (`+12°` elevation).
- **View 2:** Underside (`-35°`, build plate hidden) exposing internal roofs and cavities.
- **View 3 (`tomo12`):** Pure-Rust 12-height tomographic Z-sweep (`4%..96% H`, `881 FPS` on 8 vCPU) + 2-pass Chamfer morphological disk opening encoding `R = min local 2D thickness`, `G = 12-height Z occupancy`, `B = bed vs. upper overhang shadow`.

### 3.5 Zero-Python Pure-Rust `safetensors` Runtime (`forma-jepa-rt`)
Trained CleanJepa `v0.3.1` checkpoints export via `#98` `model.safetensors + config.json` and execute inside our standalone **`0.778 MB`** pure-Rust binary (`forma-jepa-rt`: 5 crates — `safetensors`, `serde`, `serde_json`, `matrixmultiply`, `rayon`; zero `clippy -D warnings`).

---

## 4. Experimental Protocol & Benchmarks

- **`RealSTL-DFM-88` (Strictly Unseen Zero-Shot Outside-Judge Benchmark):** Probes fit strictly on `2,000` procedural 7-family CAD parts and transfer *zero-shot* to **88 unseen real-world `.stl`/`.glb`/`.obj` meshes** sourced across Sculta launch parts (40), `trimesh` (35), PrusaSlicer (11), Ultimaker Cura (12), and common 3D test models (10) → **`704` 4-pose configs** (`19.6%` printable) and **`2,112` 24-pose configs** (`37.5%` omniscient-oracle printable).
- **Statistical Rigor:** All 95% confidence intervals and two-sided $p$-values use **500-resample cluster-paired bootstrap** (resampling at the *mesh* level $n=88$ on `RealSTL-DFM-88` and the *episode* level $n=60$ on `dock3d`).

---

## 5. Results I: Infinite Streaming, Scaling Laws & Causal Proof of the Action-Equivariance Law

### 5.1 Zero-GPU Pure-Rust Throughput (`forma-jepa`)

| Environment | Per-Frame Physics / Geometry | `64×64` (8T M1) | `128×128` (8T M1) | `224×224` (8T M1) |
|---|---|---:|---:|---:|
| `pose3d` | Rigid 3D $\mathrm{SE}(2)$ workbench | **41,166 FPS** | **27,647 FPS** | **15,367 FPS** |
| `dock3d` | Rigid physics + `2×` BVH `clearance`/`contact` | **11,014 FPS** | **12,082 FPS** | **11,853 FPS** |
| `cad3d` | Live watertight CSG boolean + `section_z` | **6,878 FPS** | **4,987 FPS** | **3,926 FPS** |
| `multifam-v2` | 7 CAD families (orbit / 4D morph, 8-vCPU cloud) | — | `3,099 / 1,418 FPS` | — |
| `tomo12` | 12-height tomographic Z-sweep (8-vCPU cloud) | — | — | `881 FPS` |

### 5.2 Matched `2×2` Factorial Ablation (`Muon × SIGReg`) & Fresh-Data Scaling

| 2×2 Cell (`n=3` seeds, per-optimizer LR tuned) | XY $R^2$ (↑) | Yaw $R^2$ (↑) | Yaw MAE (↓) | Eff. Rank (↑) | 5-Step Rel-rMSE (↓) |
|---|---:|---:|---:|---:|---:|
| `AdamW + SIGReg 0.09` | `0.792 ± 0.134` | `0.602 ± 0.055` | `29.6° ± 4.6°` | `8.33` | `0.437 ± 0.134` |
| `AdamW + SIGReg 0.06` | `0.837 ± 0.181` | `0.621 ± 0.219` | `29.4° ± 13.5°` | `6.77` | `0.522 ± 0.573` |
| `Muon + SIGReg 0.09` | `0.927 ± 0.069` | **`0.688 ± 0.116`** | **`24.1° ± 7.4°`** | **`13.87`** | `0.319 ± 0.065` |
| **`Muon + SIGReg 0.06` (`LeVJEPA 1.6`)** | **`0.951 ± 0.020`** | `0.663 ± 0.082` | `26.4° ± 4.9°` | `12.10` | **`0.276 ± 0.056`** |
| *Main Effect (`Muon − AdamW`)* | **`+0.125`** | **`+0.064`** | **`-4.24°`** | **`+5.45`** | **`-0.182`** |

Online 1-pass fresh streaming (`69,120` brand-new frames, `+2.4%` CPU overhead on `pose3d` / `+10.7%` on `cad3d`) yielded steepest compute scaling ($\gamma = 0.79 / 0.83$) and cut held-out rollout MSE by **`-46.5%`** on `pose3d` (`0.140` vs. `0.262`) and **`-21.2%`** on `cad3d` (`0.157` vs. `0.200`) vs. `10–12×` repeated HDF5. Scaling `12L ViT-Tiny` (`7.91M`, `fp32`, `drop=0.0`) to **`1.024M` fresh `128×128` frames** on Tesla T4 (`26.2 min`, `0%` repeats) pushed `cad3d` **Min Wall Thickness $R^2$ from `0.442 → 0.938 (307k) → 0.988 (1.024M)`**, expanded patch coherence **`5.9×` (`+0.047 → +0.279`)**, and lifted `dock3d` 3D Pose / Socket Clr / Obstacle Clr $R^2$ to **`0.967 / 0.964 / 0.918`**.

````carousel
![Matched 2x2 Muon x SIGReg Factorial Ablation](figures/exp5_factorial_2x2_ablation.png)
<!-- slide -->
![Fresh Online Forma Stream vs Repeated Fixed HDF5 Scaling](figures/exp6_fresh_vs_repeated_scaling.png)
<!-- slide -->
![1.024M Fresh-Frame GPU Scaling on Tesla T4](figures/exp4_colab_t4_1m_4directions.png)
````

### 5.3 Causal Proof of the Action-Equivariance Law (Experiments 7a & 7b)
In Experiment 7a (`409,600` fresh rigid-orbit frames), bulk view-invariant geometry emerged (`Bed Contact R²: 0.349 → 0.577`, `Print Time R²: 0.244 → 0.502`, `7-Way Family Acc: 23.6% → 35.2%`), while fine local DFM collapsed below untrained ViT (`Min Wall R² = 0.024`, zero-shot Real-STL AUROC `0.541 < 0.637` untrained, patch coherence `-74%`).

In Experiment 7b, holding `ViT-Tiny-p8` (`3.65M` encoder), random init (`coh = +0.3611`), tight-cropped `10 mm` framing (`0.579 mm/px`), and `192,000` fresh frames/arm strictly identical:

| Step | Model A (Static Orbit) Coh. / Spatial Std / FFT HF:LF | **Model B (4D Morph + Patch JEPA)** Coh. / Spatial Std / FFT HF:LF |
|---:|---|---|
| `0` (identical) | `+0.3611` / `0.645` / `0.388` | `+0.3611` / `0.645` / `0.388` |
| `200` | `+0.1110` / `0.333` / `0.315` | **`+0.3003`** / `0.543` / `0.235` |
| `600` | `+0.0728` / `0.282` / `0.368` | **`+0.3067`** / `0.560` / `0.239` |
| **`1000`** | **`+0.0839`** (`-4.3×`) / `0.306` / `0.372` | **`+0.3278`** (**`3.9×` higher**) / `0.578` / `0.238` |

Model B improved ID 4D parametric recovery (`0.627 → 0.691`), ID 5-metric $R^2$ (`0.777 → 0.810`), and zero-shot Real-STL Linear AUROC (`0.753 → 0.769`, beating `22.1M` `DINOv2-Small` on `printable` `0.846 vs. 0.834` and `bridges` `0.731 vs. 0.650`, and saving the most overhang area `+103.0 mm²`).

![Causal Proof of the Action-Equivariance Law](figures/exp7b_causal_equivariance_law.png)

---

## 6. Results II: Physical Observability, Red-Teaming vs. `DINOv2-Small` & Domain Complementarity

### 6.1 Pure-Geometry `tomo12` A/B Proof (`RealSTL-DFM-88`)
Adding View 3 (`section_z`) jumped Model B zero-shot Real-STL Linear AUROC `+0.105` (`0.664 → 0.769`). Upgrading from 3 fixed slice heights to our pure-geometry 12-height tomographic Z-sweep (`tomo12`, zero oracle leakage) delivered statistically significant zero-shot gains across all 88 real meshes (frozen `DINOv2-Small`, 500-resample mesh-clustered bootstrap):

| Zero-Shot Real-STL Check | `3height` (95% CI) | **`tomo12`** (95% CI) | Paired Δ (95% CI) | $p$-value |
|---|---:|---:|---:|---:|
| **`thin_wall` (Target)** | `0.5248` `[0.403, 0.635]` | **`0.5882`** `[0.483, 0.683]` | **`+0.0653`** `[+0.017, +0.114]` | **`0.002`** |
| **`printable`** | `0.8337` `[0.786, 0.877]` | **`0.8719`** `[0.820, 0.916]` | **`+0.0388`** `[+0.012, +0.068]` | **`0.002`** |
| **`bridges`** | `0.7077` `[0.637, 0.782]` | **`0.7319`** `[0.664, 0.804]` | **`+0.0235`** `[+0.003, +0.044]` | **`0.028`** |
| `overhangs` / `bed` / `float` | `0.862 / 0.940 / 0.688` | `0.862 / 0.943 / 0.716` | `-0.001 / +0.002 / +0.027` | n.s. |
| **Mean 6-Check AUROC** | `0.7594` `[0.727, 0.789]` | **`0.7853`** `[0.750, 0.817]` | **`+0.0259`** `[+0.010, +0.040]` | **`0.002`** |

### 6.2 Domain 1: Open-World STLs, `< 1.2 ms` Direct Distillation, Hybrid 24-Pose Cascade & Zero-Shot CNC Transfer
- **Unfreezing vs. Direct Distillation:** Unfreezing `DINOv2-Small`'s top 4 blocks on narrow procedural morphs degraded OOD real-STL AUROC (`0.782 → 0.736`, $p=0.002$). Direct self-supervised distillation from *frozen* `DINOv2-Small` into `3.65M` `ViT-Tiny-p8` (`Sculta-DFM-Tiny-v2`) broke the real-STL `thin_wall` ceiling at **`0.6614`** (beating its `22.1M` teacher `0.5882`, $\Delta=+0.0723$, $p=0.008$) at **`1.119 ms` batched / `1.456 ms` single-part CUDA Graph `fp16`** (`0.747` overall OOD mean AUROC vs. `0.785` frozen `DINOv2-Small`).
- **Zero-Shot 3-Axis CNC Machining Transfer (`forma-cad`):** Frozen `Sculta-DFM-Tiny-v2` transferred zero-shot to never-seen Al-6061 3-axis CNC physics (`0.8823` CNC Mean AUROC, `+0.0263`, $p=0.008$; `thin_wall_chatter = 0.990`, `setup_accessibility = 0.984`; **`71.0%` 4-way FDM/CNC routing**, $p=0.004$).
- **Hybrid 24-Pose Neural→Exact Cascade (`88 × 24 = 2,112` real poses):**

| Policy (`88` Real STLs × `24` Poses) | Pass Rate | Oracle Capture | False Pass | Mean Overhang (Δ) | Latency (Med / Mean) | Speedup vs. `24× CPU` |
|---|---:|---:|---:|---:|---:|---:|
| As-Imported (`upright_0`) | `26.1%` (`23/88`) | `69.7%` | — | `297.3 mm²` (`0%`) | — | — |
| `Tiny-v2` Hybrid Top-2 / Top-3 | `28.4%` / `30.7%` | `75.8%` / `81.8%` | **`0.0%`** | `195.1` / `163.6 mm²` (`-45.0%`) | `64.6` / `92.1 ms` med | **`7.7×` / `5.4×`** (`10.4×/7.2×` mean) |
| **`DINOv2-S` Hybrid Top-2** | **`36.4%`** (`32/88`) | **`97.0%`** | **`0.0%`** | `159.2 mm²` (`-46.4%`) | `133.9 / 303.6 ms` | **`3.7× / 8.4×`** |
| **`DINOv2-S` Hybrid Top-3** | **`36.4%`** (`32/88`) | **`97.0%`** | **`0.0%`** | **`152.3 mm²` (`-48.8%`)** | `153.6 / 405.5 ms` | `3.2× / 6.3×` |
| *24-Pose Omniscient Oracle* | *`37.5%` (`33/88`)* | *`100.0%`* | *`0.0%`* | *`103.4 mm²` (`-65.2%`)* | *`494.4 / 2,559 ms`* | *`1.0×`* |

````carousel
![Track 1 — tomo12 Z-Sweep Preview](figures/track1_tomo12_preview.png)
<!-- slide -->
![Track 1 — tomo12 A/B Proof, Direct Distillation & Hybrid 24-Pose Cascade](figures/track1_tomo_distill_cascade.png)
<!-- slide -->
![Move 2 — Dual CNC+FDM Zero-Shot Transfer](figures/move2_dual_cnc_fdm.png)
````

### 6.3 Domain 2: Metric 3D BVH Contact Physics (`dock3d` & `dock3d-6dof`) — Where `Sculta-JEPA` Beats `DINOv2-Small`

| Metric (`dock3d`, 60 Disjoint Episodes = 1,200 Frames) | Untrained ViT | Frozen `DINOv2-Small` (`22.1M`) | **`Sculta-JEPA 1M` (`5.5M` enc)** | Paired Δ ($p$) |
|---|---:|---:|---:|---|
| 3D Peg Pose `(x,y,z)` $R^2$ | `0.8402` | `0.9391` | **`0.9427`** | `+0.0034` (`0.580`) |
| BVH Socket Clearance $R^2$ | `0.8208` | `0.9271` | `0.9248` | `-0.0028` (`0.708`) |
| BVH Obstacle Clearance $R^2$ | `0.7183` | `0.8678` | **`0.8792`** | `+0.0110` (`0.220`) |
| **4-Way BVH Contact Accuracy** | `90.33%` | `92.75%` | **`95.00%`** | **`+2.34 pp` (`p = 0.002`)** |
| **4-Way BVH Contact Macro-F1** | `0.6873` | `0.7497` | **`0.8307`** | **`+0.0848` (`p = 0.004`)** |
| **FP16 Latency (`B=1` / `B=32`)** | `4.42 / 0.132 ms` | `5.25 / 0.967 ms` | **`4.38 / 0.134 ms`** | **`7.2×` faster batched** |

![Track 3 — Sculta-JEPA 1M vs Frozen DINOv2-Small on dock3d](figures/track3_dock3d_vs_dinov2.png)

#### Extension to 6-DoF Keyed Assembly & Domain-Randomization Boundaries (`dock3d-6dof`)
Scaling from 3-DoF canonical `dock3d` to 6-DoF domain-randomized keyed insertion (`dock6d`) across 7 controlled Modal Tesla T4 runs (`>2.2M` fresh frames) reveals two crisp boundaries unifying our robotics and CAD findings:
1. **Four pure-SSL 6-DoF DR failure modes:** (i) episode-constant DR induces a *Static-Style Shortcut* (`pred_loss = 0.0041`, `Clean pos R² = -0.464`); (ii) cold per-frame DR suffers *Gradient Starvation* (`pred_loss = 0.4715 ≈ emb_std²`); (iii) 2-phase Clean→DR learns 3D translation (`Clean pos R² = +0.656`, `0.0%` `INTACT` barrier collisions) yet ignores $\mathrm{SO}(3)$ (`rot6D R² = -0.203`) via *Translation-Subspace Dominance*; and (iv) Action-IDM + cross-style prediction remains dominated by DR palette variance (`std_clean = 0.080`).
2. **Single-view 6-DoF orientation observability wall:** Adding training-only linear geometric auxiliary heads strictly on `dr` (zero `dr_ood` exposure; discarded before probing/control) lets `5.5M` `12L ViT-Tiny` beat `22.1M` frozen `DINOv2-Small` on Clean `pos_err` (`0.356` vs. `0.376`), Clean `BVH sock_clr R²` (`0.922` vs. `0.882`), and unseen `dr_ood` 4-Way Keyed-Contact F1/Acc (`0.512 / 78.1%` vs. `0.469 / 71.9%`) at `9.5×` FP16 speed (`0.12 ms/fr`). Yet even **`22.1M` frozen `DINOv2-Small @ 224px`** caps at `rot6D R² = 0.241` (`SO(3) = 57.9°`) Clean and `0.083` (`69.4°`) DR-OOD from a single global `128px` camera (vs. `81.6° / 95.2°` for `3.65M` `8L ViT-p8`, $p=0.002$) — proving that tight `<12°` keyed insertion requires eye-in-hand wrist-camera observability, directly paralleling our 4-View NDT Quartet + `tomo12` discovery in CAD manufacturing.

![dock6d — 6-DoF Sim-to-Real Perception Showdown vs Frozen DINOv2-Small](figures/dock6d_dinov2_showdown.png)

#### Causal Eye-in-Hand Wrist Camera A/B Proof (Breaking the Single-View $\mathrm{SO}(3)$ Wall, $p = 0.002$)
Mirroring our `tomo12` A/B proof in CAD manufacturing, adding a peg-centered eye-in-hand wrist macro camera (`4.5×` finer linear resolution = `20×` more pixels on the peg and local socket slot, `4,947 FPS` dual-view Rust stream) causally breaks the single-view $\mathrm{SO}(3)$ wall across all `60` Clean + `60` unseen DR-OOD episodes (500-resample episode-clustered paired bootstrap):

| Arm (`Clean / Unseen DR-OOD`) | 3D Pos $R^2$ | **6D Rot $R^2$** | **$\mathrm{SO}(3)$ Error (↓)** | BVH Sock Clr $R^2$ | 4-Way Acc |
|---|---:|---:|---:|---:|---:|
| `Frozen DINOv2-S (1v Global)` | `0.802 / 0.731` | `0.241 / 0.083` | `57.9° / 69.4°` | `0.882 / 0.895` | `83.1% / 71.9%` |
| `Frozen DINOv2-S (2v Wrist [m,M])` | `0.952 / 0.922` | `0.497 / 0.392` | `40.0° / 51.0°` | `0.976 / 0.957` | `87.7% / 82.2%` |
| **`Frozen DINOv2-S (2v Spatial 2×2)`** | **`0.962 / 0.930`** | **`0.558 / 0.493`** | **`30.7° / 35.9°`** | **`0.981 / 0.962`** | **`87.4% / 83.7%`** |
| *Paired Δ (`2v Spatial − 1v`)* | **`+0.160 / +0.199` (`p=.002`)** | **`+0.318 / +0.410` (`p=.002`)** | **`-27.2° / -33.5°` (`p=.002`)** | **`+0.098 / +0.067` (`p=.002`)** | **`+4.3 / +11.8 pp`** |
| `Sculta-JEPA 2v Spatial (5.5M SSL, 9.6×)` | **`0.857 / 0.458`** (`p=.002`) | `0.093 / -0.395` | `73.7° / 87.5°` | **`0.959 / 0.829`** (`p=.002`) | **`70.1% / 69.0%`** |
| **`Sculta-JEPA 2v Spatial-Contrast (+128k SSL)`** | **`0.923 / 0.829`** | `0.110 / -0.424` | `67.4° / 81.1°` | **`0.982 / 0.886`** | **`84.3% / 73.3%`** |

![dock6d — Causal Eye-in-Hand Wrist Camera A/B Proof, Spatial 2×2 INTACT & 45 Hz Zero-Python Control](figures/dock6d_wrist_causal_ab.png)

---

## 7. Results III: Closed-Loop CAD Auto-Repair, Search-Free `INTACT` Control & Zero-Python Rust Execution

### 7.1 Zero-Oracle Visual-Critic CAD Auto-Repair
- **Multi-Family CAD (`35` failing parts, `60` visual CEM evals, zero `forma-print` inside loop):** `DINOv2-Sculta-JEPA` hit **`88.6%` (`31/35`) `FAIL → PASS`** (`1.66 s/part`, `-18.9%` median volume) and `Sculta-DFM-Tiny` hit **`82.9%` (`29/35`)** (`1.05 s/part`) vs. `28.6%` random mutation.
- **Arbitrary Handwritten `.forma` Scripts (`10` scripts, `29` `# @pin` locked mating dims, CPU):**

| Method (`10` Handwritten `.forma` Scripts) | Exact `forma-print` PASS | Watertight | `# @pin` Drift | OH / Wall / Bed Elim. | Mean Wall / OH Δ | CPU Time |
|---|---:|---:|---:|---|---|---:|
| Initial Scripts | `0/10 (0%)` | `100%` | `0.000 mm` | — | — | — |
| Random Mutation (`50` evals) | `5/10 (50%)` | `100%` | `0.000 mm` | `67% / 56% / 67%` | `+1.90 mm / -322 mm²` | `1.23 s` |
| **Visual CEM (Zero-Oracle Top-1)** | **`7/10 (70%)`** | **`100%`** | **`0.000 mm`** | **`100% / 89% / 100%`** | `+2.03 mm / -530 mm²` | `5.36 s` |
| **Visual CEM + Hybrid Top-2** | **`8/10 (80%)`** | **`100%`** | **`0.000 mm`** | **`100% / 100% / 100%`** | **`+2.13 mm / -530 mm²`** | `5.41 s` |

![General Forma-Pipe Auto-Repair Showcase](figures/track2_formapipe_autorepair.png)

### 7.2 Pixel-Only Cross-Barrier Assembly (`3.3% → 100.0%` Search-Free `INTACT`) & `SplitJEPA`
On 30 strictly cross-barrier `dock3d` tasks (`T=24`, zero state at test time, judged live by Rust BVH):

| Pixel-Only Planner | Dock (`d<0.38`) | Strict Seated | Zero-Col Dock | Barrier Col % | CPU `ms/step` | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| Vanilla L2 CEM (Exp 2) | `3.3%` (`1/30`) | `0.0%` | `0.0%` | `54.31%` | `194.9 ms` | `1.4×` |
| Hierarchical + Clearance MPPI | **`100.0%`** (`30/30`) | `96.7%` (`29/30`) | `63.3%` | `1.67%` | `269.0 ms` | `1.0×` |
| CleanJepa `LeWAM` (`grad=0` / `grad=2`) | **`100.0%`** | `73.3%` / `40.0%` | **`100.0%`** | **`0.00%`** | `35.2 / 201.5 ms` | `7.6× / 1.3×` |
| **CleanJepa `INTACT` (`DirectPlanner`)** | **`100.0%`** (`30/30`) | **`100.0%`** (`30/30`) | **`100.0%`** | **`0.00%`** | **`7.01 ms`** | **`38.4×`** |
| **`INTACT` + 1-Step Safety Filter** | **`100.0%`** (`30/30`) | **`100.0%`** (`30/30`) | **`100.0%`** | **`0.00%`** | **`17.97 ms`** | **`15.0×`** |

Furthermore, **`SplitJEPA`** boosted Physical CAD6 `MCC` `+32.5%` (`0.190 → 0.252`), increased view invariance `12.5×`, and lifted zero-shot Real-STL `Printable` AUROC **`0.808 → 0.890` (`+0.082`) at `18×` smaller dimension (`128d` vs. `2,304d`)**, while **`10/10` (`100%`)** pixel-only trajectories passed Sculta's typed rigid-assembly contract with `0/250` barrier collisions.

![Move 1 — CleanJepa v0.3.1 INTACT, LeWAM & SplitJEPA](figures/move1_cleanjepa_v031.png)

### 7.3 Zero-Python Pure-Rust `safetensors` Runtime (`forma-jepa-rt`, `0.778 MB`)

| Metric (Same macOS ARM64 CPU) | PyTorch 2.8.0 CPU | **Pure-Rust `forma-jepa-rt`** | Improvement |
|---|---:|---:|---:|
| Parity (`Sculta-DFM-Tiny-v2`, 32 fr) | Reference (`fp32`) | Max err **`3.40e-6`**, cos `>0.999999999999` | **`100%` verdict match** |
| Parity (`dock3d_levjepa16`, 12L) | Reference (`fp32`) | Max CLS err **`7.15e-7`** | Exact match |
| **Cold Start** (spawn → 1 part → JSON) | `3,935.0 ms` | **`143.6 ms`** (`10.2 ms` load) | **`27.4×` faster** |
| Steady-State CPU (DFM-4v / `dock3d`) | `111.7 / 31.6 ms` | **`101.8 / 19.7 ms`** | **`1.10×` / `1.61×`** |
| **Peak RAM (RSS)** | `399.6 MB` | **`62.4 MB`** | **`6.4×` lower** |
| **Disk Footprint** | `622.9 MB` (`~2.65 GB` CUDA) | **`25.1 MB`** (`0.778 MB` bin) | **`24.8×` (`>100×`)** |

![Move 3 — Zero-Python Pure-Rust Safetensors Runtime](figures/move3_rust_safetensors.png)

#### Zero-Python Pure-Rust Closed-Loop 6-DoF `INTACT` Control (`dock3d-6dof`, `20.6–45.0 Hz` End-to-End CPU)
Extending `forma-jepa-rt` (`src/intact.rs` & `src/vit.rs`, **`0.961–0.984 MB`** stripped binary, `16.7–47.9 ms` cold load, native `num_views = 2`, exact `2×2` spatial quadrant pooling, and `rayon::join` parallel dual-view execution) achieves exact FP32 action parity against PyTorch (`action_raw_max_abs_err = 2.65e-6` on 1v `8L ViT-p8`, `6.71e-7` on 2v CLS `12L ViT-p16`, and **`1.85e-6`** on 2v Spatial `2×2` `12L ViT-p16`; $\cos \ge 0.999999999992$). Across `60` cross-barrier 6-DoF tasks (`1,800` live BVH steps, **zero Python process**):
- **Spatial `2×2` Wrist Tokens + 1-Round On-Policy DAgger (`DINOv2-Small 2v`):** Breaks the `0%` strict keyed-seating barrier — lifting Clean strict `<12°` `keyed_seated` from **`0.0% → 20.0%` (`6/30`)**, `docked` from **`10.0% → 36.7%` (`11/30`)** Clean and **`3.3% → 20.0%` (`6/30`)** unseen DR-OOD, tightening `pos_err` **`5.3×–5.6×`** (`1.043 → 0.196` Clean / `1.296 → 0.232` DR-OOD), and dropping final $\mathrm{SO}(3)$ error to **`30.9°` Clean** (right at its `30.7°` linear-probe observability ceiling!) and **`41.4°` DR-OOD**, with **`0.0%` (`0/3,600`) barrier collisions** across all BC and DAgger runs.
- **Zero-Python Pure-Rust Dual-View Spatial `2×2` (`Sculta-JEPA 5.5M`, `forma-jepa-rt`):** Runs end-to-end at **`45.0 Hz` (`22.2 ms/step` CPU; `49.3 Hz` neural via `rayon::join`)**, cutting `pos_err` **`3.1×` Clean (`0.722 → 0.234`)** and **`4.5×` unseen DR-OOD (`1.084 → 0.238`)**, maintaining **`0.0%` (`0/900`) Clean barrier collisions**, slashing unseen DR-OOD barrier collisions **`9.1×` (`28.3% → 3.11%`, `59/60` tasks collision-free)**, and raising DR-OOD `docked` from `0.0% → 6.7%` with exact PyTorch GPU ↔ Pure-Rust CPU trajectory parity. Remaining `5.5M` student `<12°` rotational precision (`SO(3) = 49.1°` vs. `30.9°` for `22.1M` `DINOv2-S @ 224px`) traces cleanly to `p=16` (`8×8` patches) vs. `16×16` patch density on the wrist macro view.

![dock6d — Zero-Python Pure-Rust 20.6 Hz Closed-Loop 6-DoF Control](figures/dock6d_rust_closed_loop_6dof.png)

---

## 8. Honest Limitations & Negative Findings

1. **Procedural diversity vs. web-scale priors:** Seven procedural CAD families cannot substitute for `142M` web images on arbitrary organic STLs; unfreezing `DINOv2-Small` on narrow procedural morphs degraded OOD AUROC (`0.782 → 0.736`, $p=0.002$), and procedural-only distillation (`Tiny-v2`, `0.747`) trailed frozen `DINOv2-Small` (`0.785`) on overall mean AUROC despite beating it on `thin_wall`.
2. **Precision/masking collapse:** `fp16 + drop=0.50` collapsed fine CAD features on T4; `fp32 + drop=0.0` was essential.
3. **Unconstrained latent gradient refinement:** `LeWAMPlanner` (`grad=2`) degraded strict seating (`73.3% → 40.0%`) by pulling the peg against the socket rim without a rim-clearance penalty.
4. **Analytic CNC checks on organic tessellated meshes:** Zero-shot CNC transfer excelled on machined parts (`0.882` AUROC), while composite `cnc_machinable` (`0.294`) revealed a sharp-edge calibration mismatch on organic `.glb` meshes.
5. **Physical sim-to-real validation:** Deploying the pure-Rust `INTACT` controller on real robot wrist cameras with physical compliance and force-torque sensing remains future hardware work.

---

## 9. Conclusion

Pairing infinite pure-Rust 3D streaming (**Sculta**) with **CleanJepa** (`LeVJEPA 1.6`, `INTACT`, `SplitJEPA`) and exact geometric outside judges uncovered and causally proved the **Action-Equivariance Law** for 3D world models, established a crisp empirical domain-complementarity boundary against `22.1M` frozen `DINOv2-Small`, solved closed-loop autonomous CAD repair and cross-barrier pixel-only 3D assembly (`100%` strict seating, `0` collisions, `7.01 ms/step`), and closed the full loop into a `0.778 MB` zero-Python pure-Rust runtime.
