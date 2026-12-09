# The Action-Equivariance Law for 3D Self-Supervised World Models

**Infinite Pure-Rust CAD Streaming, Zero-Shot Manufacturing Screening, and Zero-Python Contact-Rich Control**

**Author:** WrongNebula · **Core Engine:** [`wrong-nebula/sculta`](https://github.com/wrong-nebula/sculta) · **Paper PDF:** [`paper/main.pdf`](paper/main.pdf) · **Visual Manuscript:** [`paper/paper.md`](paper/paper.md) · **Full Experiment Log:** [`REPORT.md`](REPORT.md)

---

## Overview

Self-supervised Joint-Embedding Predictive Architectures (JEPA) promise label-free 3D geometric understanding directly from pixels, yet standard multi-view pretraining relies on *rigid camera orbits* around static objects. Pairing **[Sculta](https://github.com/wrong-nebula/sculta)** (formerly codenamed *Forma* — a pure-Rust headless polyhedral CAD, CSG, and BVH physics engine streaming watertight 3D episodes at up to **41,166 FPS** on an 8-core CPU) with **CleanJepa** (`LeVJEPA 1.6`: Muon + `SIGReg=0.06`), we uncover and causally prove the **Action-Equivariance Law** for 3D world models:

> **Empirical Law 1 (Action-Equivariance Law for 3D JEPA):** *What an action-conditioned JEPA predicts determines what its representations preserve.* Rigid camera orbits drive $\mathrm{rMSE}_1 = 0.0129$ via an *Orbit-Invariance Shortcut* that **collapses patch-token spatial coherence `4.3×`** (`+0.361 → +0.084`) and erases fine local geometry (`Min Wall R² = 0.024`; zero-shot real-STL AUROC `0.541 < 0.637` untrained). Under strictly identical architecture, initialization, framing, and compute (`192,000` fresh frames), replacing rigid orbits with **4D parametric geometry-morphing actions + EMA spatial patch masking** preserves **`3.9×` higher spatial coherence (`+0.328`)**, scales held-out `Min Wall R²` to **`0.988`** at `1.024M` fresh frames, and restores zero-shot real-STL transfer (`0.769` AUROC).

![Causal Proof of the Action-Equivariance Law](paper/figures/fig4_action_equivariance_law.png)

---

## Headline Verified Findings

Every claim in this repository is judged by **deterministic geometric outside judges** withheld from neural encoders and controllers at inference time (`forma_print::audit_mesh`, `forma_cad::audit_cnc_mesh`, and live Rust BVH `clearance()` / `classify_contact()`), with 500-resample cluster-paired bootstrap $p$-values against `22.1M` frozen **DINOv2-Small**.

| Pillar | Headline Verified Result | Statistical / Exact Proof |
|---|---|---|
| **Pure-Rust 3D Streaming** | **`41,166 FPS`** (`pose3d`), **`12,082 FPS`** (`dock3d` + `2×` BVH), **`6,878 FPS`** (`cad3d` live CSG) on 8-core CPU | Cuts held-out rollout MSE `-46.5%` / `-21.2%` vs. repeated HDF5; `Min Wall R² = 0.988` at `1.024M` fresh frames |
| **Action-Equivariance Law** | Rigid orbits collapse patch coherence **`4.3×`**; 4D morph + patch JEPA preserves **`3.9×` higher coherence** | Controlled 2-arm intervention (identical init, framing, `192k` frames) |
| **Physical Observability (`tomo12`)** | Pure-geometry 12-height tomographic Z-sweep (`0` oracle leakage) lifts zero-shot `RealSTL-DFM-88` AUROC | `thin_wall +0.0653` (`p=0.002`), `printable +0.0388` (`p=0.002`), mean `+0.0259` (`p=0.002`) across 88 real STLs |
| **Domain 1: Open-World STLs & CNC** | Hybrid Top-2/3 Cascade captures **`97.0%` (`32/33`)** of 24-pose oracle with **`0.0%` false passes** (`3.7×–8.4×` speedup); `<1.2 ms` `Sculta-DFM-Tiny-v2` beats `22.1M` teacher on `thin_wall` (`0.661` vs `0.588`, `p=0.008`) | Zero-shot transfer to never-seen 3-axis Al-6061 CNC machining (`0.882` AUROC, `p=0.008`) |
| **Domain 2: 3D BVH Contact Physics** | `5.5M`-encoder `Sculta-JEPA` **statistically beats `22.1M` frozen `DINOv2-Small`** on `dock3d` | `95.0%` vs `92.8%` 4-way contact Acc (`p=0.002`), `+8.5 pp` Macro-F1 (`p=0.004`) at `7.2×` GPU throughput |
| **Autonomous CAD Auto-Repair** | Zero-oracle visual CEM repairs **`88.6%` (`31/35`)** of multi-family parts & **`80.0%` (`8/10`)** of handwritten `.forma` scripts | `100%` watertight, **`0.000 mm` drift** across `29` locked `#@pin` mating dimensions |
| **Search-Free `INTACT` Control** | Pixel-only cross-barrier `dock3d`: **`100.0%` (`30/30`) strict seating**, **`0/720` collisions**, **`7.01 ms/step` CPU** | `38.4×` faster than Hierarchical MPPI (`269.0 ms`); `10/10` pass Sculta rigid-assembly contract |
| **6-DoF Eye-in-Hand Wrist & Spatial `2×2`** | Wrist macro camera + `2×2` spatial pooling breaks single-view $\mathrm{SO}(3)$ wall (**`-27.2°` Clean to `30.7°`**, **`-33.5°` unseen DR-OOD to `35.9°`**, `p=0.002`) | Spatial `2×2` `INTACT` + DAgger lifts `DINOv2-S 2v` to **`20.0%` strict `<12°` seating / `36.7%` Clean / `20.0%` DR-OOD docked** with **`0.0%` (`0/3,600`) collisions** |
| **Zero-Python Pure-Rust Runtime (`forma-jepa-rt`)** | **`0.778–1.183 MB`** standalone 5-crate Rust `safetensors` binary (`0` Python, `0` PyTorch) | **`6.71e-7–3.40e-6`** FP32 parity, **`27.4×` faster cold start** (`143.6 ms`), **`6.4×` lower RAM**, **`45.0 Hz`** (`22.2 ms/step`) end-to-end dual-view 6-DoF control |
| **Long-Horizon (`-SG`) Anti-Collapse & `<500 KB` Edge Dynamics** | `57`-run L4 GPU 8-arm 32-step showdown (`Slow SVReg` vs `SIGReg + SADL`) + **`492.3 KB` `INT8 W8A32`** attention-free `ConvWorldModel` ([`RESULTS.md`](experiments/long_horizon_anticollapse/RESULTS.md)) | `Slow SVReg (-SG)` lifts flat-L2 metric correlation **`2.57×`** (`ρ: 0.328 → 0.843`); `SIGReg + SADL (-SG)` holds **`0.967`** `min_wall` & **`0.901`** `clr_socket` $R^2(32)$; **`0.37 ms`** per 32-step rollout (**`147,380` steps/s** CPU) |

![Causal Eye-in-Hand Wrist Camera A/B Proof, Spatial 2x2 INTACT & 45 Hz Zero-Python Pure-Rust Control](paper/figures/fig16_dock6d_wrist_causal_ab.png)

---

## Repository Structure

```text
action-equivariance-3d/
├── paper/
│   ├── main.pdf                  # 21-page camera-ready PDF (0 warnings)
│   ├── main.tex                  # LaTeX source
│   ├── references.bib            # BibTeX bibliography
│   ├── paper.md                  # Visual Markdown version of the paper
│   ├── compile_paper_modal.py    # Reproducible TeX Live PDF compiler script
│   └── figures/                  # All 16 publication figures (PNG)
├── benchmarks/
│   └── RealSTL-DFM-88/           # 88 unseen real-world STL/GLB/OBJ benchmark manifests
├── runtime/
│   └── forma-jepa-rt/            # Standalone 0.778–0.984 MB zero-Python pure-Rust safetensors ViT + INTACT engine
├── crates/
│   └── forma-jepa/               # Pure-Rust 3D streaming & exact BVH / tomo12 / dock6d crate snapshot
├── experiments/                  # Experiment scripts (Exp 1–8, Track 1–4, Move 1–3, dock6d), Modal pipelines & verified JSON logs
├── notebooks/                    # 1.024M fresh-frame Tesla T4 scaling notebook
├── REPORT.md                     # Complete chronological 18-experiment technical report
└── LICENSE                       # GPL-3.0
```

> **Naming Note:** [Sculta](https://github.com/wrong-nebula/sculta) was formerly developed under the codename *Forma*. Existing Rust crate/CLI/DSL identifiers (`forma-core`, `forma-jepa`, `forma-jepa-rt`, `.forma`) and pre-rebrand figure labels are retained verbatim so every command, parity check, and JSON log reproduces identically.

---

## Building the Zero-Python Pure-Rust Runtime (`forma-jepa-rt`)

```bash
cd runtime/forma-jepa-rt
cargo build --release
./target/release/forma-jepa-rt --help
```

Supported subcommands:
- `verify` / `verify-6d` / `verify-rollout` — Verify exact `fp32` (`< 1e-5`), `fp16`, and `int8_w8_a32` parity across single-frame ViT encoders, dual-view 6-DoF policies, and 32-step autoregressive `ConvWorldModel` rollouts.
- `quantize` — Offline `FP32 → FP16` (`2.0×`) and row-wise `INT8 W8A32` (`3.75×`, `<500 KB` for `471k` `ConvWorldModel`) `safetensors` weight compressor.
- `screen` — Zero-Python single-part 4-view `tomo12` DFM screening (`PASS`/`FAIL` JSON in `143.6 ms` cold).
- `bench` / `bench-rollout` — Steady-state CPU latency & MPC batch rollout throughput benchmarks (`0.37 ms` per 32-step rollout, `147,380` imagined steps/s across 64 candidates).
- `control-6d` — Live zero-Python dual-view (`rayon::join`) spatial `2×2` `INTACT` 6-DoF closed-loop control against `forma-jepa server-dock6d` (`45.0 Hz` end-to-end on CPU).

---

## Citation

```bibtex
@misc{wrongnebula2026actionequivariance,
  title={The Action-Equivariance Law for 3D Self-Supervised World Models: Infinite Pure-Rust CAD Streaming, Zero-Shot Manufacturing Screening, and Zero-Python Contact-Rich Control},
  author={{WrongNebula}},
  year={2026},
  howpublished={\url{https://github.com/wrong-nebula/action-equivariance-3d}}
}
```
