# `RealSTL-DFM-88` — Open Zero-Shot 3D Printability & Orientation Benchmark

A reproducible, strictly **outside-judge-verified** benchmark for evaluating visual and 3D-geometric Design-for-Manufacturing (DFM) models on **88 unseen real-world `.stl` / `.glb` / `.obj` meshes** audited deterministically by `forma_print::audit_mesh`.

---

## 1. Benchmark Composition

| Split | Meshes | Scales | Orientations | Total Configs | Views / Config | Printable Rate | Exact CPU Audit Cost (`audit_mesh`) |
|---|---:|---:|---:|---:|---:|---:|---|
| **Standard 4-Pose Screening** | `88` | `2` (`32 mm`, `62 mm`) | `4` (`0°`, `90°X`, `90°Y`, `180°`) | **`704`** | `4` (NDT Quartet) | `19.6%` (`138/704`) | `18.2–20.0 ms` median / part |
| **12-Pose Autonomous Orientation** | `88` | `1` (`62 mm`) | `12` (`0°/±90°/180°/±45°/135°`) | **`1,056`** | `4` (NDT Quartet) | `37.5%` oracle (`33/88`) | `279.8 ms` median / 12 poses |
| **24-Pose Hybrid Cascade** | `88` | `1` (`62 mm`) | `24` (full practical tilt set) | **`2,112`** | `4` (NDT Quartet) | `37.5%` oracle (`33/88`) | `494.4 ms` med / `2,559 ms` mean |

### 5 Public & Engineering Mesh Sources (`88` valid watertight/auditable meshes from `108` candidate files)
1. **Forma Launch & Reference Mechanical Parts** (`experiments/cleanjepa/data/real_meshes_pool/`, `20` unique `.glb`/`.stl` meshes)
2. **`mikedh/trimesh` (`models/`)** — `35` real CAD/fixture/organic STLs & OBJs
3. **`prusa3d/PrusaSlicer` (`tests/data/`)** — `11` real FDM overhang/bridge/concave-hole test models
4. **`Ultimaker/Cura` (`resources/meshes/`)** — `12` real printer/mechanical test meshes
5. **`alecjacobson/common-3d-test-models` (`data/`)** — `10` standard 3D geometry test meshes (`fandisk`, `cow`, `beetle`, `suzanne`, `teapot`, etc.)

---

## 2. Protocol & Zero-Leakage Rules

1. **Zero Real-STL Training:** Both pretraining and probe fitting MUST run strictly on synthetic/procedural data (`generate-multifam-v2`, `2,000` procedural parts across 7 CAD families). All `88` real meshes are strictly held-out zero-shot evaluation targets.
2. **Pure-Geometry Observations Only:** Models may consume any pure-geometry render (e.g., 4-View NDT Quartet with `--slice-mode 3height` or `--slice-mode tomo12`), but MUST NEVER read `forma_print::audit_mesh` outputs during inference or orientation selection (except in explicitly declared Hybrid Top-K cascades where exact audit cost is charged to wall-clock latency!).
3. **Deterministic Outside Judge & Statistical Testing:** Ground-truth binary flags (`printable`, `overhangs`, `bridges`, `thin_wall`, `bed_adhesion`, `floating_islands`) and continuous metrics (`min_wall_mm`, `overhang_area_mm2`, `bed_contact_mm2`, `volume_cm3`, `print_time_min`) come strictly from `forma_print::audit_mesh`. Report **500-resample mesh-clustered bootstrap 95% CIs** and paired two-sided bootstrap p-values.

---

## 3. Official Baseline Leaderboard (`RealSTL-DFM-88`, `224px` `tomo12` NDT Quartet)

### (a) Zero-Shot 6-Check Real-STL DFM Screening (`704` Configs)

| Model | Params / Input | Mean 6-Check AUROC (95% CI) | `printable` | `overhangs` | `bridges` | `thin_wall` | `bed_adhesion` | `floating` | Batched `fp16` Latency |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw Pixel + Sobel (`3height`, `128px`) | `0` | `0.638` `[0.612, 0.663]` | `0.714` | `0.628` | `0.567` | `0.611` | `0.749` | `0.555` | CPU |
| Untrained `ViT-Tiny-p8` (`3height`, `128px`) | `3.65M` | `0.731` `[0.715, 0.757]` | `0.756` | `0.807` | `0.721` | `0.567` | `0.870` | `0.663` | `1.11 ms` |
| Exp 7b Model A — Static Orbit (`3height`) | `3.65M` | `0.753` `[0.733, 0.772]` | `0.862` | `0.773` | `0.656` | `0.591` | `0.931` | `0.705` | `1.11 ms` |
| **Exp 7b Model B — 4D Morph+Patch (`tomo12`)** | `3.65M` / `128px` | `0.762` `[0.725, 0.800]` | `0.838` | — | — | `0.631` | `0.945` | — | **`1.11 ms`** |
| **`Forma-DFM-Tiny-v2` (Direct Frozen-DINOv2 Distill)** | `3.65M` / `128px` | `0.747` `[0.708, 0.784]` | `0.731` | — | `0.630` | **`0.661`** | **`0.954`** | — | **`1.12 ms`** (`1.46 ms` CG) |
| **Frozen `DINOv2-Small` (`tomo12`)** | `22.1M` / `224px` | **`0.785`** `[0.750, 0.817]` | **`0.872`** | **`0.862`** | **`0.732`** | `0.588` | `0.943` | **`0.716`** | `3.73 ms` |

### (b) 24-Pose Autonomous Real-STL Orientation & Hybrid Cascade (`88` Meshes × `24` Poses = `2,112` Configs)

| Policy | Pass Rate (`n=88`) | Oracle Capture | False-Pass Rate | Mean Overhang (`Δ` vs. Upright) | Latency (Med / Mean) | Speedup vs. `24× CPU` |
|---|---:|---:|---:|---:|---:|---:|
| As-Imported (`upright_0`) | `26.1%` (`23/88`) | `69.7%` | — | `297.3 mm²` (`0.0%`) | `—` | — |
| Random 24-Pose | `4.6%` (`4/88`) | `12.1%` | — | `666.3 mm²` (`+124.1%`) | `—` | — |
| `Forma-DFM-Tiny-v2` Hybrid Top-3 | `30.7%` (`27/88`) | `81.8%` | **`0.0%`** | `163.6 mm²` (`-45.0%`) | `92.1 / 354.2 ms` | **`5.4× / 7.2×`** |
| **`Frozen DINOv2-S` Hybrid Top-2** | **`36.4%`** (`32/88`) | **`97.0%`** | **`0.0%`** | `159.2 mm²` (`-46.4%`) | `133.9 / 303.6 ms` | **`3.7× / 8.4×`** |
| **`Frozen DINOv2-S` Hybrid Top-3** | **`36.4%`** (`32/88`) | **`97.0%`** | **`0.0%`** | **`152.3 mm²`** (**`-48.8%`**) | `153.6 / 405.5 ms` | **`3.2× / 6.3×`** |
| *24-Pose Omniscient `forma-print` Oracle* | *`37.5%` (`33/88`)* | *`100.0%`* | *`0.0%`* | *`103.4 mm²` (`-65.2%`)* | *`494.4 / 2,559.0 ms`* | *`1.0×`* |

---

## 4. Reproducing From Scratch

```bash
cd .
cargo build --release -p forma-jepa

# Generate procedural 7-family NDT Quartet splits (tomo12)
./target/release/forma-jepa generate-multifam-v2 --mode morph --eval-quartet --slice-mode tomo12 --episodes 2000 --size 224 --seed 7101 --out /tmp/probe_tr

# Audit unseen real meshes (4-pose or 24-pose)
./target/release/forma-jepa audit-meshes-v2 --mesh-dir experiments/cleanjepa/data/real_meshes_pool --size 224 --orient-set 24 --slice-mode tomo12 --scales 62.0 --out /tmp/real_24pose

# Run full Track 1 + Track 3 evaluation suite
experiments/cleanjepa/.venv/bin/python experiments/cleanjepa/track1_tomo_distill_cascade.py --help
```
