#!/usr/bin/env python3
"""Track 2 — General Forma-Pipe Arbitrary Script Visual-Critic Auto-Repair Engine.

Generalizes Exp 8 Rung 3B closed-loop visual CAD auto-repair from fixed procedural
sliders to ANY arbitrary parametric Forma-Pipe (.forma) engineering script with:
  - Pinned functional mating constraints (# @pin -> 0.000 mm drift, asserted!)
  - Bounded tunable scalars (# @range(lo, hi)) & auto-discovered scalars
  - Discrete build-plate orientation repair (# @orient -> 0/90/180/270 deg)
  - Clean formatting-preserving unified git-style .forma diffs
  - STRICT ZERO-ORACLE Visual-Critic CEM optimization loop using frozen
    Forma-DFM-Tiny (forma_dfm_tiny_distilled.pt + forma_dfm_tiny_probes.npz)
    operating purely on 4-View NDT Quartet pixels + geometric volume
  - Matched Random Mutation Baseline + Hybrid Top-2 Visual+Verify comparison
  - Strict Outside-Judge verification via exact forma-print DFM audit AFTER loop.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import difflib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

TRACK2_DIR = Path(__file__).resolve().parent
EXP_DIR = TRACK2_DIR.parent
COLAB_DIR = EXP_DIR / "colab_scale_exp4"
for _p in (str(EXP_DIR), str(COLAB_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("MPLCONFIGDIR", str(EXP_DIR / ".mplconfig"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from exp7b_equivariance_showdown import build_vit_tiny_p8_wm
from exp8_rung3_adapt_and_repair import (
    LinearProbeBank,
    configure_tiny_224,
    extract_vit_pmm_from_224,
)

DEFAULT_FORMA_CLI = "/tmp/forma-cli-snapshot"
DEFAULT_FORMA_JEPA = "/tmp/forma-jepa-snapshot"
DEFAULT_CKPT_DIR = EXP_DIR / "results" / "exp8_rung3" / "checkpoints"
DEFAULT_SCRIPTS_DIR = TRACK2_DIR / "scripts"
DEFAULT_OUT_DIR = TRACK2_DIR / "results"

DEFECT_FLAGS = [
    ("overhang_flag", "OH", "overhangs"),
    ("bridge_flag", "BR", "bridges"),
    ("thin_wall_flag", "TW", "thin_wall"),
    ("bed_adhesion_flag", "BED", "bed_adhesion"),
    ("floating_flag", "FLT", "floating_islands"),
]

# Top-level scalar assignment: `name = 12.34 # optional comment`
# Excludes leading-underscore local helpers (_tmp = ...) and non-literal expressions.
SCALAR_RE = re.compile(
    r"^(?P<indent>[ \t]*)(?P<name>[a-zA-Z][a-zA-Z0-9_]*)(?P<eq>\s*=\s*)"
    r"(?P<val>[-+]?(?:\d+(?:\.\d*)?|\.\d+))(?P<tail>[ \t]*(?:#.*)?)$"
)
RANGE_RE = re.compile(
    r"@range\(\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+))\s*,\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+))\s*\)"
)
PIN_RE = re.compile(r"@pin\b")
ORIENT_RE = re.compile(r"@orient\b")

CANONICAL_ORIENT_2D: list[tuple[float, float]] = [
    (0.0, 0.0),
    (90.0, 0.0),
    (0.0, 90.0),
    (180.0, 0.0),
    (270.0, 0.0),
    (0.0, 270.0),
]
CANONICAL_ORIENT_1D: tuple[float, ...] = (0.0, 90.0, 180.0, 270.0)


# ---------------------------------------------------------------------------
# 1. Forma-Pipe Script Parser, Constraint Engine & Clean Unified Diff Engine
# ---------------------------------------------------------------------------


@dataclass
class ParamSpec:
    name: str
    init_value: float
    kind: str  # "pin" | "range" | "auto" | "orient"
    lo: float
    hi: float
    line_idx: int
    raw_val_str: str
    is_int_like: bool
    choices: tuple[float, ...] | None = None


@dataclass
class ParsedFormaScript:
    path: Path
    source_text: str
    lines: list[str]
    params: list[ParamSpec] = field(default_factory=list)
    final_part_name: str | None = None

    @property
    def pinned(self) -> list[ParamSpec]:
        return [p for p in self.params if p.kind == "pin"]

    @property
    def continuous(self) -> list[ParamSpec]:
        return [p for p in self.params if p.kind in ("range", "auto")]

    @property
    def orient_params(self) -> list[ParamSpec]:
        return [p for p in self.params if p.kind == "orient"]

    @property
    def tunable(self) -> list[ParamSpec]:
        return [p for p in self.params if p.kind != "pin"]

    def param_map(self) -> dict[str, ParamSpec]:
        return {p.name: p for p in self.params}


def parse_forma_script(path: Path, source_text: str | None = None) -> ParsedFormaScript:
    """Parse top-level scalar definitions & constraint annotations from any .forma script."""
    if source_text is None:
        source_text = path.read_text(encoding="utf-8")
    lines = source_text.splitlines(keepends=False)
    params: list[ParamSpec] = []
    seen: set[str] = set()
    final_part_name: str | None = None
    part_assign_re = re.compile(r"^([a-zA-Z][a-zA-Z0-9_]*)\s*=\s*(.+)$")

    for idx, line in enumerate(lines):
        stripped = line.lstrip()
        if not stripped or stripped.startswith("#") or stripped.startswith("def "):
            continue
        m = SCALAR_RE.match(line)
        if not m:
            pm = part_assign_re.match(line)
            if pm:
                final_part_name = pm.group(1)
            continue
        name = m.group("name")
        if name in seen:
            continue
        seen.add(name)
        raw_val = m.group("val")
        val = float(raw_val)
        tail = m.group("tail") or ""
        is_int_like = "." not in raw_val

        if PIN_RE.search(tail):
            params.append(
                ParamSpec(
                    name=name,
                    init_value=val,
                    kind="pin",
                    lo=val,
                    hi=val,
                    line_idx=idx,
                    raw_val_str=raw_val,
                    is_int_like=is_int_like,
                )
            )
        elif ORIENT_RE.search(tail):
            params.append(
                ParamSpec(
                    name=name,
                    init_value=val,
                    kind="orient",
                    lo=0.0,
                    hi=270.0,
                    line_idx=idx,
                    raw_val_str=raw_val,
                    is_int_like=is_int_like,
                    choices=CANONICAL_ORIENT_1D,
                )
            )
        else:
            rm = RANGE_RE.search(tail)
            if rm:
                lo, hi = float(rm.group(1)), float(rm.group(2))
                if lo > hi:
                    lo, hi = hi, lo
                params.append(
                    ParamSpec(
                        name=name,
                        init_value=val,
                        kind="range",
                        lo=lo,
                        hi=hi,
                        line_idx=idx,
                        raw_val_str=raw_val,
                        is_int_like=is_int_like,
                    )
                )
            else:
                # Auto-discovered tunable scalar with safe positive-clamped default bounds
                if val > 0.0:
                    lo = max(1e-3, round(0.35 * val, 4))
                    hi = round(2.2 * val, 4)
                elif val < 0.0:
                    lo = round(2.2 * val, 4)
                    hi = round(0.35 * val, 4)
                else:
                    lo, hi = -5.0, 5.0
                params.append(
                    ParamSpec(
                        name=name,
                        init_value=val,
                        kind="auto",
                        lo=lo,
                        hi=hi,
                        line_idx=idx,
                        raw_val_str=raw_val,
                        is_int_like=is_int_like,
                    )
                )

    return ParsedFormaScript(
        path=path,
        source_text=source_text,
        lines=lines,
        params=params,
        final_part_name=final_part_name,
    )


def format_scalar_value(spec: ParamSpec, val: float) -> str:
    if spec.kind == "orient":
        v = float(round(val)) % 360.0
        return f"{int(round(v))}" if spec.is_int_like else f"{v:.1f}"
    if spec.is_int_like:
        return str(int(round(val)))
    rounded = round(float(val), 2)
    if abs(rounded) < 1e-9:
        rounded = 0.0
    s = f"{rounded:.2f}"
    if "." in s:
        s = s.rstrip("0")
        if s.endswith("."):
            s += "0"
    return s


def render_mutated_script(
    parsed: ParsedFormaScript,
    overrides: dict[str, float],
    extra_reorient: tuple[float, float] | None = None,
) -> str:
    """Emit mutated .forma script preserving all comments, formatting, and pipeline structure."""
    pmap = parsed.param_map()
    for k in overrides:
        if k not in pmap:
            raise KeyError(f"Unknown parameter '{k}' for {parsed.path.name}")
        if pmap[k].kind == "pin":
            raise ValueError(f"CONSTRAINT VIOLATION: Attempted to mutate @pin parameter '{k}'!")

    out_lines = list(parsed.lines)
    for name, val in overrides.items():
        spec = pmap[name]
        clamped = float(np.clip(val, spec.lo, spec.hi)) if spec.kind != "orient" else float(val) % 360.0
        line = out_lines[spec.line_idx]
        m = SCALAR_RE.match(line)
        assert m is not None, f"Failed to rematch scalar line {spec.line_idx}: {line}"
        val_str = format_scalar_value(spec, clamped)
        # Preserve column spacing before trailing comment when lengths change slightly
        old_val = m.group("val")
        tail = m.group("tail")
        if "#" in tail:
            ws_len = len(tail) - len(tail.lstrip(" \t"))
            comment_part = tail[ws_len:]
            pad = max(1, ws_len + (len(old_val) - len(val_str)))
            new_tail = (" " * pad) + comment_part
        else:
            new_tail = tail
        out_lines[spec.line_idx] = f"{m.group('indent')}{m.group('name')}{m.group('eq')}{val_str}{new_tail}"

    if extra_reorient is not None and (abs(extra_reorient[0]) > 1e-6 or abs(extra_reorient[1]) > 1e-6):
        rx, ry = extra_reorient
        target = parsed.final_part_name or "part"
        out_lines.append("# Auto-reorient applied by forma_pipe_autorepair (--allow-reorient)")
        out_lines.append(f"{target} = {target} | rot({rx:.1f}, {ry:.1f}, 0.0) | align_z0(0.0)")

    trailing_nl = "\n" if parsed.source_text.endswith("\n") else ""
    return "\n".join(out_lines) + trailing_nl


def verify_pin_invariants(orig_parsed: ParsedFormaScript, repaired_text: str) -> dict[str, Any]:
    """Programmatically assert exact 0.000 mm drift on ALL # @pin variables."""
    rep_parsed = parse_forma_script(orig_parsed.path, source_text=repaired_text)
    rep_map = rep_parsed.param_map()
    deltas: dict[str, float] = {}
    max_drift = 0.0
    for p in orig_parsed.pinned:
        assert p.name in rep_map, f"@pin parameter '{p.name}' missing from repaired script!"
        rp = rep_map[p.name]
        assert rp.kind == "pin", f"@pin tag lost on parameter '{p.name}'!"
        drift = abs(float(rp.init_value) - float(p.init_value))
        assert drift == 0.0, f"@pin parameter '{p.name}' drifted by {drift} mm!"
        assert orig_parsed.lines[p.line_idx] == rep_parsed.lines[rp.line_idx], (
            f"@pin line altered for '{p.name}'"
        )
        deltas[p.name] = 0.0
        max_drift = max(max_drift, drift)
    return {
        "n_pinned": len(orig_parsed.pinned),
        "max_pin_drift_mm": round(max_drift, 6),
        "all_exact_zero": max_drift == 0.0,
        "pinned_deltas": deltas,
    }


def make_unified_diff(orig_text: str, repaired_text: str, filename: str) -> str:
    diff_lines = list(
        difflib.unified_diff(
            orig_text.splitlines(),
            repaired_text.splitlines(),
            fromfile=f"a/{filename}",
            tofile=f"b/{filename}",
            n=2,
            lineterm="",
        )
    )
    return "\n".join(diff_lines) + ("\n" if diff_lines else "")


# ---------------------------------------------------------------------------
# 2. Forma CLI Geometry Evaluation & Zero-Oracle 4-View NDT Quartet Rendering
# ---------------------------------------------------------------------------


SIZE_RE = re.compile(r"size=\[([-0-9.]+),([-0-9.]+),([-0-9.]+)\]")
VOL_RE = re.compile(r"\bvol=([-0-9.]+)")
WT_RE = re.compile(r"WT=(\S+)\s+NM=(\d+)\s+B=(\d+)")


def eval_forma_script_strict(
    forma_cli: str,
    script_text: str,
    out_glb: Path,
) -> dict[str, Any]:
    """Evaluate a .forma script with --strict manifold enforcement. Pure geometry only."""
    tmp_forma = out_glb.with_suffix(".forma")
    tmp_forma.write_text(script_text, encoding="utf-8")
    p = subprocess.run(
        [forma_cli, "eval", "--strict", "--out", str(out_glb), str(tmp_forma)],
        capture_output=True,
        text=True,
    )
    if p.returncode != 0 or not out_glb.exists():
        return {"valid": False, "error": (p.stdout + " " + p.stderr).strip()[:240]}

    m_sz = SIZE_RE.search(p.stdout)
    m_vol = VOL_RE.search(p.stdout)
    m_wt = WT_RE.search(p.stdout)
    if not m_sz or not m_vol or not m_wt:
        return {"valid": False, "error": f"Unparseable forma eval stdout: {p.stdout[:200]}"}

    sx, sy, sz = (float(x) for x in m_sz.groups())
    max_dim = max(sx, sy, sz)
    vol_mm3 = float(m_vol.group(1))
    wt_ok = m_wt.group(1) == "ok" and int(m_wt.group(2)) == 0 and int(m_wt.group(3)) == 0
    if not wt_ok or max_dim <= 1e-4 or vol_mm3 <= 1e-4:
        return {"valid": False, "error": f"Non-manifold or degenerate geometry: {p.stdout[:180]}"}

    return {
        "valid": True,
        "glb_path": out_glb,
        "size_mm": [sx, sy, sz],
        "max_dim_mm": max_dim,
        "vol_mm3": vol_mm3,
        "wt_ok": True,
        "nm": 0,
        "boundary_edges": 0,
    }


def _eval_and_render_single_candidate_zero_oracle(
    idx: int,
    script_text: str,
    forma_cli: str,
    forma_jepa: str,
    img_size: int,
) -> dict[str, Any]:
    """STRICT ZERO-ORACLE candidate evaluator:
    1) Compile .forma with `forma eval --strict` (rejecting any non-manifold CSG candidate).
    2) Render 4-View Pure-Geometry NDT Quartet (`pixels.bin` ONLY).
    3) IMMEDIATELY delete `states.bin` and `manifest.json` without ever opening/reading them!
    4) Return ONLY upright 4-view RGB pixels + geometric volume/size.
    """
    with tempfile.TemporaryDirectory(prefix=f"fpa_cand_{idx}_") as td:
        td_path = Path(td)
        mesh_dir = td_path / "mesh"
        mesh_dir.mkdir()
        glb = mesh_dir / f"cand_{idx:03d}.glb"

        ev = eval_forma_script_strict(forma_cli, script_text, glb)
        if not ev["valid"]:
            return {"idx": idx, "valid": False, "error": ev["error"]}

        max_dim = ev["max_dim_mm"]
        ren_dir = td_path / "render"
        p = subprocess.run(
            [
                forma_jepa,
                "audit-meshes-v2",
                "--mesh-dir", str(mesh_dir),
                "--orient-set", "4",
                "--scales", f"{max_dim:.4f}",
                "--size", str(img_size),
                "--out", str(ren_dir),
            ],
            capture_output=True,
            text=True,
        )
        # ZERO-ORACLE ENFORCEMENT: immediately unlink all audit files BEFORE reading pixels!
        states_file = ren_dir / "states.bin"
        manifest_file = ren_dir / "manifest.json"
        if states_file.exists():
            states_file.unlink()
        if manifest_file.exists():
            manifest_file.unlink()
        assert not states_file.exists() and not manifest_file.exists(), "Oracle files must be discarded!"

        px_file = ren_dir / "pixels.bin"
        if p.returncode != 0 or not px_file.exists():
            return {"idx": idx, "valid": False, "error": f"NDT render failed: {p.stderr[:180]}"}

        # Index 0 of orient_set=4 is ALWAYS upright_0 (exact orientation of script_text!)
        bytes_per_config = 4 * img_size * img_size * 3
        with open(px_file, "rb") as f:
            raw = f.read(bytes_per_config)
        if len(raw) != bytes_per_config:
            return {"idx": idx, "valid": False, "error": f"Short pixels.bin ({len(raw)} bytes)"}

        px = np.frombuffer(raw, dtype=np.uint8).reshape(4, img_size, img_size, 3).copy()
        return {
            "idx": idx,
            "valid": True,
            "pixels": px,
            "vol_mm3": ev["vol_mm3"],
            "size_mm": ev["size_mm"],
            "max_dim_mm": max_dim,
        }


def eval_batch_zero_oracle_parallel(
    script_texts: list[str],
    forma_cli: str,
    forma_jepa: str,
    img_size: int = 224,
    max_workers: int | None = None,
) -> list[dict[str, Any]]:
    """Parallel zero-oracle geometry eval + 4-View NDT Quartet rendering across CPU cores."""
    workers = max_workers or min(os.cpu_count() or 4, max(1, len(script_texts)))
    results: list[dict[str, Any]] = [{} for _ in range(len(script_texts))]
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [
            ex.submit(
                _eval_and_render_single_candidate_zero_oracle,
                i,
                txt,
                forma_cli,
                forma_jepa,
                img_size,
            )
            for i, txt in enumerate(script_texts)
        ]
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            results[r["idx"]] = r
    return results


# ---------------------------------------------------------------------------
# 3. STRICT OUTSIDE JUDGE (Exact forma-print DFM Audit — NEVER called in loop!)
# ---------------------------------------------------------------------------


def outside_judge_audit(
    script_text: str,
    forma_cli: str,
    forma_jepa: str,
    heatmap_out_png: Path | None = None,
    img_size: int = 224,
) -> dict[str, Any]:
    """Exact forma-print DFM audit at true physical mm scale. Used STRICTLY outside loop."""
    with tempfile.TemporaryDirectory(prefix="fpa_judge_") as td:
        td_path = Path(td)
        mesh_dir = td_path / "mesh"
        mesh_dir.mkdir()
        glb = mesh_dir / "part.glb"
        ev = eval_forma_script_strict(forma_cli, script_text, glb)
        if not ev["valid"]:
            return {"valid": False, "printable": False, "error": ev["error"]}

        # Ensure scale_mm > 50.0 only if heatmap_out_png requested? All 10 scripts have max_dim > 50mm;
        # still preserve EXACT physical max_dim_mm for exact DFM judgment!
        max_dim = ev["max_dim_mm"]
        audit_dir = td_path / "audit"
        cmd = [
            forma_jepa,
            "audit-meshes-v2",
            "--mesh-dir", str(mesh_dir),
            "--orient-set", "4",
            "--scales", f"{max_dim:.4f}",
            "--size", str(img_size),
            "--out", str(audit_dir),
        ]
        if heatmap_out_png is not None:
            cmd.append("--save-heatmaps")
        subprocess.run(cmd, capture_output=True, text=True, check=True)

        man = json.loads((audit_dir / "manifest.json").read_text())
        entry = man["entries"][0]  # upright_0 == exact script orientation!
        assert entry["orientation"] == "upright_0"

        saved_hm = None
        if heatmap_out_png is not None and entry.get("heatmap_png"):
            src_hm = audit_dir / "heatmaps" / entry["heatmap_png"]
            if src_hm.exists():
                heatmap_out_png.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_hm, heatmap_out_png)
                saved_hm = str(heatmap_out_png)

        active_defects = [short for key, short, _ in DEFECT_FLAGS if entry.get(key, False)]
        return {
            "valid": True,
            "wt_ok": ev["wt_ok"],
            "size_mm": [round(x, 2) for x in ev["size_mm"]],
            "vol_mm3": round(ev["vol_mm3"], 2),
            "volume_cm3": round(float(entry["volume_cm3"]), 3),
            "printable": bool(entry["printable"]),
            "overhang_flag": bool(entry["overhang_flag"]),
            "bridge_flag": bool(entry["bridge_flag"]),
            "thin_wall_flag": bool(entry["thin_wall_flag"]),
            "bed_adhesion_flag": bool(entry["bed_adhesion_flag"]),
            "floating_flag": bool(entry["floating_flag"]),
            "active_defects": active_defects,
            "min_wall_mm": float(entry["min_wall_mm"]),
            "overhang_area_mm2": float(entry["overhang_area_mm2"]),
            "bed_contact_mm2": float(entry["bed_contact_mm2"]),
            "audit_ms": float(entry["audit_ms"]),
            "heatmap_png": saved_hm,
        }


# ---------------------------------------------------------------------------
# 4. Frozen Forma-DFM-Tiny Visual Critic
# ---------------------------------------------------------------------------


class FormaDFMTinyCritic:
    """Frozen Exp 8 distilled ViT-Tiny-p8 (224px) + L2 linear DFM probe bank."""

    def __init__(self, ckpt_dir: Path, device: torch.device | None = None):
        self.device = device or torch.device("cpu")
        ckpt_path = ckpt_dir / "forma_dfm_tiny_distilled.pt"
        probes_path = ckpt_dir / "forma_dfm_tiny_probes.npz"
        assert ckpt_path.exists(), f"Missing checkpoint: {ckpt_path}"
        assert probes_path.exists(), f"Missing probes: {probes_path}"

        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        self.wm = build_vit_tiny_p8_wm(action_dim=6, seed=42).to(self.device)
        configure_tiny_224(self.wm)
        self.wm.load_state_dict(ckpt["state_dict"], strict=True)
        self.wm.eval()
        for p in self.wm.parameters():
            p.requires_grad_(False)
        self.bank = LinearProbeBank.load(probes_path)

    def score_batch(
        self,
        pixels_u8: np.ndarray,
        vol_cand_mm3: np.ndarray,
        vol_init_mm3: float,
        param_dev_l2: np.ndarray,
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Score candidates purely from 4-View NDT pixels + geometric volume + param deviation.

        Uses joint defect-free log-probability:
            log P(printable) + sum_d log(1 - P(defect_d))
        so ANY single active defect predicted by the frozen visual critic cannot hide behind
        a saturated P(printable) score, plus a bounded logarithmic volume & deviation tie-breaker.
        """
        assert pixels_u8.ndim == 5 and pixels_u8.shape[1] == 4, f"Expected (N,4,H,W,3), got {pixels_u8.shape}"
        feats = extract_vit_pmm_from_224(
            self.wm, pixels_u8, self.device, batch_size=32, use_fp16=False
        )
        pr = self.bank.predict_all(feats)
        eps = 1e-3
        log_p_pass = np.log(np.clip(pr["printable"], eps, 1.0))
        log_no_def = (
            np.log(np.clip(1.0 - pr["overhangs"], eps, 1.0))
            + np.log(np.clip(1.0 - pr["thin_wall"], eps, 1.0))
            + np.log(np.clip(1.0 - pr["bridges"], eps, 1.0))
            + np.log(np.clip(1.0 - pr["bed_adhesion"], eps, 1.0))
            + np.log(np.clip(1.0 - pr["floating_islands"], eps, 1.0))
        )
        vol_ratio = np.maximum(0.0, vol_cand_mm3 / max(vol_init_mm3, 1.0) - 1.0)
        vol_pen = 0.14 * np.log1p(vol_ratio)
        dev_pen = 0.06 * param_dev_l2
        scores = log_p_pass + 0.85 * log_no_def - vol_pen - dev_pen
        return scores.astype(np.float64), pr


# ---------------------------------------------------------------------------
# 5. Zero-Oracle Visual-Critic CEM Optimizer + Matched Random Mutation Baseline
# ---------------------------------------------------------------------------


def _u_to_overrides(
    parsed: ParsedFormaScript,
    u_cont: np.ndarray,
    orient_vals: list[float],
) -> dict[str, float]:
    ov: dict[str, float] = {}
    for j, spec in enumerate(parsed.continuous):
        ov[spec.name] = float(spec.lo + float(np.clip(u_cont[j], 0.0, 1.0)) * (spec.hi - spec.lo))
    for j, spec in enumerate(parsed.orient_params):
        ov[spec.name] = float(orient_vals[j]) % 360.0
    return ov


def _init_u_and_orient(parsed: ParsedFormaScript) -> tuple[np.ndarray, list[float]]:
    u0 = np.array(
        [
            (p.init_value - p.lo) / max(p.hi - p.lo, 1e-6)
            for p in parsed.continuous
        ],
        dtype=np.float64,
    )
    u0 = np.clip(u0, 0.0, 1.0)
    o0 = [float(p.init_value) % 360.0 for p in parsed.orient_params]
    return u0, o0


def _orient_choices_for(parsed: ParsedFormaScript) -> list[list[float]]:
    n_o = len(parsed.orient_params)
    if n_o == 0:
        return [[]]
    if n_o == 1:
        return [[a] for a in CANONICAL_ORIENT_1D]
    if n_o == 2:
        return [[rx, ry] for rx, ry in CANONICAL_ORIENT_2D]
    # General fallback for >=3 orient axes
    base = [float(p.init_value) % 360.0 for p in parsed.orient_params]
    out = [base]
    for j in range(n_o):
        for a in CANONICAL_ORIENT_1D:
            v = list(base)
            v[j] = a
            if v not in out:
                out.append(v)
    return out


def _param_l2_deviation(u_cand: np.ndarray, u_init: np.ndarray) -> float:
    if len(u_cand) == 0:
        return 0.0
    return float(np.sqrt(np.mean((u_cand - u_init) ** 2)))


def _candidate_signature(overrides: dict[str, float]) -> tuple[tuple[str, float], ...]:
    return tuple((k, round(float(v), 2)) for k, v in sorted(overrides.items()))


def repair_single_script_zero_oracle(
    parsed: ParsedFormaScript,
    critic: FormaDFMTinyCritic | None,
    forma_cli: str,
    forma_jepa: str,
    n_iters: int = 5,
    n_cands: int = 10,
    img_size: int = 224,
    seed: int = 42,
    max_workers: int | None = None,
    allow_reorient: bool = False,
) -> dict[str, Any]:
    """Run zero-oracle CEM (when critic is provided) or matched random mutation baseline.

    NEVER touches any forma-print audit flag, defect score, or min-wall/overhang oracle!
    """
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()

    u_init, o_init = _init_u_and_orient(parsed)
    d_cont = len(u_init)
    use_virtual_orient = allow_reorient and len(parsed.orient_params) == 0
    if use_virtual_orient:
        o_init = [0.0, 0.0]
        orient_pool = [[rx, ry] for rx, ry in CANONICAL_ORIENT_2D]
        has_orient = True
    else:
        orient_pool = _orient_choices_for(parsed)
        has_orient = len(parsed.orient_params) > 0

    # Evaluate initial script purely geometrically + visually (ZERO oracle!)
    init_eval = eval_batch_zero_oracle_parallel(
        [parsed.source_text], forma_cli, forma_jepa, img_size=img_size, max_workers=1
    )[0]
    assert init_eval["valid"], f"Initial script {parsed.path.name} failed strict eval!"
    vol_init = float(init_eval["vol_mm3"])

    best_u = u_init.copy()
    best_o = list(o_init)
    best_ov = _u_to_overrides(parsed, best_u, best_o)
    best_script = parsed.source_text
    best_score = -1e9
    init_vis_probs: dict[str, float] = {}

    if critic is not None:
        sc0, pr0 = critic.score_batch(
            init_eval["pixels"][None, ...],
            np.array([vol_init], dtype=np.float64),
            vol_init,
            np.array([0.0], dtype=np.float64),
        )
        best_score = float(sc0[0])
        init_vis_probs = {k: round(float(v[0]), 4) for k, v in pr0.items()}

    # Archive of distinct valid candidates ranked strictly by visual critic score
    archive: dict[tuple[tuple[str, float], ...], dict[str, Any]] = {}
    archive[_candidate_signature(best_ov)] = {
        "score": best_score,
        "overrides": dict(best_ov),
        "script_text": best_script,
        "vol_mm3": vol_init,
        "vis_probs": dict(init_vis_probs),
        "iter": 0,
    }

    cem_mean = u_init.copy()
    cem_std = np.full(d_cont, 0.34, dtype=np.float64)
    sigmas = [0.36, 0.28, 0.21, 0.14, 0.09]

    n_evals_total = 0
    n_manifold_valid = 0
    iter_history: list[dict[str, Any]] = [
        {
            "iter": 0,
            "best_visual_score": round(best_score, 4) if critic is not None else None,
            "best_overrides": {k: round(v, 3) for k, v in best_ov.items()},
        }
    ]

    for it in range(n_iters):
        sig = sigmas[min(it, len(sigmas) - 1)]
        cand_us: list[np.ndarray] = []
        cand_os: list[list[float]] = []
        cand_ovs: list[dict[str, float]] = []
        cand_texts: list[str] = []

        for c in range(n_cands):
            u_try = best_u.copy()
            o_try = list(best_o)

            if critic is None:
                # Matched Random Mutation Baseline: blind uniform-plus-Gaussian perturbation
                if d_cont > 0:
                    if c < max(1, n_cands // 2):
                        u_try = np.clip(u_init + rng.normal(0.0, 0.38, size=d_cont), 0.0, 1.0)
                    else:
                        u_try = rng.uniform(0.0, 1.0, size=d_cont)
                if has_orient:
                    o_try = list(orient_pool[int(rng.integers(0, len(orient_pool)))])
            else:
                # Structured zero-oracle Visual-CEM proposal mix
                if has_orient and it in (0, 2) and c < min(len(orient_pool), 4):
                    # Cleanly evaluate canonical 90-deg orientations at a shared continuous state
                    o_try = list(orient_pool[c % len(orient_pool)])
                    if d_cont > 0:
                        u_try = np.full(d_cont, 0.5, dtype=np.float64) if it == 0 else best_u.copy()
                elif c < min(d_cont, 4):
                    # Single-coordinate structured probe along axis c
                    if it == 0:
                        # On iter 0, push each axis substantially away from its initial value
                        target = 0.75 if best_u[c] < 0.5 else 0.15
                        u_try[c] = float(np.clip(target + rng.normal(0.0, 0.10), 0.0, 1.0))
                    else:
                        step = float(rng.choice([-1.0, 1.0])) * float(rng.uniform(0.15, min(0.65, sig * 2.0)))
                        u_try[c] = float(np.clip(best_u[c] + step, 0.0, 1.0))
                        if it <= 1 and rng.random() < 0.20:
                            u_try[c] = float(rng.choice([0.0, 1.0]))
                elif c < 7:
                    # Global CEM sampling around elite mean/std
                    if d_cont > 0:
                        if it == 0:
                            # Broad initial coverage across parameter box (including boundary snaps)
                            u_try = rng.uniform(0.0, 1.0, size=d_cont)
                            if c == 6:
                                u_try[int(rng.integers(0, d_cont))] = float(rng.choice([0.0, 1.0]))
                        else:
                            u_try = np.clip(
                                cem_mean + rng.normal(0.0, np.maximum(cem_std, sig), size=d_cont),
                                0.0,
                                1.0,
                            )
                    if has_orient and rng.random() < 0.25:
                        o_try = list(orient_pool[int(rng.integers(0, len(orient_pool)))])
                else:
                    # Local refinement around all-time best
                    if d_cont > 0:
                        u_try = np.clip(best_u + rng.normal(0.0, sig, size=d_cont), 0.0, 1.0)
                        if it <= 1 and rng.random() < 0.20:
                            j_snap = int(rng.integers(0, d_cont))
                            u_try[j_snap] = float(rng.choice([0.0, 1.0]))
                    if has_orient and rng.random() < 0.20:
                        o_try = list(orient_pool[int(rng.integers(0, len(orient_pool)))])

            ov = _u_to_overrides(parsed, u_try, [] if use_virtual_orient else o_try)
            extra_ro = (o_try[0], o_try[1]) if use_virtual_orient else None
            txt = render_mutated_script(parsed, ov, extra_reorient=extra_ro)
            if use_virtual_orient:
                ov = {**ov, "__reorient_rx": o_try[0], "__reorient_ry": o_try[1]}
            cand_us.append(u_try)
            cand_os.append(o_try)
            cand_ovs.append(ov)
            cand_texts.append(txt)

        n_evals_total += len(cand_texts)

        if critic is None:
            # Random Mutation Baseline: only filter via strict manifold eval (no visual critic!)
            valid_indices: list[int] = []
            with tempfile.TemporaryDirectory(prefix="fpa_rand_") as td:
                td_p = Path(td)
                for c_idx, txt in enumerate(cand_texts):
                    ev = eval_forma_script_strict(forma_cli, txt, td_p / f"c{c_idx}.glb")
                    if ev["valid"]:
                        valid_indices.append(c_idx)
            n_manifold_valid += len(valid_indices)
            if valid_indices:
                pick = int(rng.choice(valid_indices))
                best_u = cand_us[pick].copy()
                best_o = list(cand_os[pick])
                best_ov = dict(cand_ovs[pick])
                best_script = cand_texts[pick]
            iter_history.append(
                {
                    "iter": it + 1,
                    "n_valid": len(valid_indices),
                    "best_visual_score": None,
                    "best_overrides": {k: round(v, 3) for k, v in best_ov.items()},
                }
            )
            continue

        # Zero-Oracle parallel geometry eval + 4-View NDT Quartet rendering
        batch_res = eval_batch_zero_oracle_parallel(
            cand_texts, forma_cli, forma_jepa, img_size=img_size, max_workers=max_workers
        )
        valid_res = [r for r in batch_res if r.get("valid", False)]
        n_manifold_valid += len(valid_res)

        if valid_res:
            px_batch = np.stack([r["pixels"] for r in valid_res], axis=0)
            vol_batch = np.array([r["vol_mm3"] for r in valid_res], dtype=np.float64)
            dev_batch = np.array(
                [_param_l2_deviation(cand_us[r["idx"]], u_init) for r in valid_res],
                dtype=np.float64,
            )
            scores, pr_map = critic.score_batch(px_batch, vol_batch, vol_init, dev_batch)

            order = np.argsort(-scores)
            elite_us: list[np.ndarray] = []
            for rank_i, pos in enumerate(order):
                r = valid_res[int(pos)]
                ci = r["idx"]
                sc = float(scores[int(pos)])
                vp = {k: round(float(v[int(pos)]), 4) for k, v in pr_map.items()}
                sig_key = _candidate_signature(cand_ovs[ci])
                if sig_key not in archive or sc > archive[sig_key]["score"]:
                    archive[sig_key] = {
                        "score": sc,
                        "overrides": dict(cand_ovs[ci]),
                        "script_text": cand_texts[ci],
                        "vol_mm3": float(r["vol_mm3"]),
                        "vis_probs": vp,
                        "iter": it + 1,
                    }
                if rank_i < 3:
                    elite_us.append(cand_us[ci])
                if rank_i == 0 and sc > best_score:
                    best_score = sc
                    best_u = cand_us[ci].copy()
                    best_o = list(cand_os[ci])
                    best_ov = dict(cand_ovs[ci])
                    best_script = cand_texts[ci]

            if d_cont > 0 and elite_us:
                elites_arr = np.stack(elite_us, axis=0)
                cem_mean = 0.55 * elites_arr.mean(axis=0) + 0.45 * best_u
                cem_std = np.clip(elites_arr.std(axis=0), 0.06, 0.34)

        iter_history.append(
            {
                "iter": it + 1,
                "n_valid": len(valid_res),
                "best_visual_score": round(best_score, 4),
                "best_overrides": {k: round(v, 3) for k, v in best_ov.items()},
            }
        )

    elapsed_sec = time.perf_counter() - t0
    ranked_archive = sorted(archive.values(), key=lambda d: -d["score"])

    return {
        "script_name": parsed.path.name,
        "best_script_text": best_script,
        "best_overrides": {k: round(v, 3) for k, v in best_ov.items()},
        "best_visual_score": round(best_score, 4) if critic is not None else None,
        "init_visual_probs": init_vis_probs,
        "best_visual_probs": ranked_archive[0]["vis_probs"] if ranked_archive else {},
        "top_k_candidates": ranked_archive[:3],
        "n_evals_total": n_evals_total,
        "n_manifold_valid": n_manifold_valid,
        "manifold_valid_pct": round(100.0 * n_manifold_valid / max(n_evals_total, 1), 1),
        "elapsed_sec": round(elapsed_sec, 2),
        "iter_history": iter_history,
    }


# ---------------------------------------------------------------------------
# 6. Publication-Grade Figure Renderer (Before/After Heatmaps + Diffs + Bars)
# ---------------------------------------------------------------------------


def _compact_diff_snippet(diff_text: str, max_lines: int = 8) -> str:
    """Extract only the changed scalar lines (- / +) for crisp figure annotation."""
    lines = []
    for ln in diff_text.splitlines():
        if ln.startswith("---") or ln.startswith("+++") or ln.startswith("@@"):
            continue
        if ln.startswith("-") or ln.startswith("+"):
            # Trim long trailing comments so the snippet never clips
            clean = ln.split("#")[0].rstrip()
            lines.append(clean)
    if not lines:
        return "(no scalar changes)"
    return "\n".join(lines[:max_lines])


def make_track2_figure(report: dict[str, Any], out_png: Path) -> None:
    """Render 6 diverse .forma scripts (Before red vs After green heatmaps + unified diff)
    alongside overall FAIL -> PASS comparison bar chart."""
    scripts = report["scripts"]
    summary = report["summary"]

    # Pick 6 diverse repaired PASS scripts (preferring distinct defect types!)
    preferred_order = [
        "01_thin_flange.forma",
        "03_cantilever_bracket.forma",
        "04_cable_arch.forma",
        "06_nozzle_duct.forma",
        "08_standoff_plate.forma",
        "10_ribbed_housing.forma",
        "07_tipped_pipe_collar.forma",
        "09_tall_post_mount.forma",
        "05_stepped_gear.forma",
        "02_electronics_enclosure.forma",
    ]
    by_name = {s["script_name"]: s for s in scripts}
    chosen: list[dict[str, Any]] = []
    for pass_only in (True, False):
        for name in preferred_order:
            if len(chosen) >= 6:
                break
            s = by_name.get(name)
            if s is None or s in chosen:
                continue
            if pass_only and not s["cem_zero_oracle"]["audit"]["printable"]:
                continue
            chosen.append(s)

    fig = plt.figure(figsize=(17.5, 11.4), dpi=170, facecolor="white")
    # Top 2x3 gallery (each card has Before | After | Diff strip), bottom summary row
    outer = fig.add_gridspec(3, 3, height_ratios=[1.0, 1.0, 0.72], hspace=0.40, wspace=0.22,
                             left=0.04, right=0.97, top=0.88, bottom=0.06)

    for idx, sc in enumerate(chosen[:6]):
        r = idx // 3
        c = idx % 3
        cell = outer[r, c].subgridspec(2, 2, height_ratios=[2.35, 1.0], width_ratios=[1.0, 1.0],
                                       hspace=0.08, wspace=0.06)
        ax_b = fig.add_subplot(cell[0, 0])
        ax_a = fig.add_subplot(cell[0, 1])
        ax_d = fig.add_subplot(cell[1, :])

        b_aud = sc["initial_audit"]
        a_aud = sc["cem_zero_oracle"]["audit"]
        short_title = sc["script_name"].replace(".forma", "").replace("_", " ").title()
        b_def = "+".join(b_aud["active_defects"]) or "NONE"
        a_def = "+".join(a_aud["active_defects"]) or "CLEAN"
        a_ok = a_aud["printable"]

        for ax, hm_path, border_col, badge_txt in [
            (ax_b, b_aud.get("heatmap_png"), "#dc2626", f"BEFORE: FAIL ({b_def})"),
            (
                ax_a,
                a_aud.get("heatmap_png"),
                "#16a34a" if a_ok else "#d97706",
                f"AFTER: {'PASS' if a_ok else 'FAIL'} ({a_def})",
            ),
        ]:
            if hm_path and Path(hm_path).exists():
                ax.imshow(np.asarray(Image.open(hm_path)))
            else:
                ax.set_facecolor("#f1f5f9")
                ax.text(0.5, 0.5, "No preview", ha="center", va="center", fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor(border_col)
                sp.set_linewidth(2.0)
            ax.set_title(badge_txt, fontsize=7.6, fontweight="bold", color=border_col, pad=3)

        # Unified .forma diff snippet box (two-column: - before | + after, zero clipping!)
        ax_d.set_facecolor("#0f172a")
        ax_d.set_xticks([])
        ax_d.set_yticks([])
        for sp in ax_d.spines.values():
            sp.set_edgecolor("#334155")
            sp.set_linewidth(1.0)
        raw_lines = [
            ln.split("#")[0].rstrip()
            for ln in sc["cem_zero_oracle"]["unified_diff"].splitlines()
            if (ln.startswith("-") or ln.startswith("+"))
            and not ln.startswith("---")
            and not ln.startswith("+++")
        ]
        minus_lines = [ln for ln in raw_lines if ln.startswith("-")][:4]
        plus_lines = [ln for ln in raw_lines if ln.startswith("+")][:4]
        n_pins = sc["cem_zero_oracle"]["pin_check"]["n_pinned"]
        header = f"{sc['script_name']}  |  {n_pins} @pin locked (0.000 mm drift)"
        ax_d.text(
            0.03,
            0.92,
            header,
            transform=ax_d.transAxes,
            ha="left",
            va="top",
            fontsize=7.0,
            fontweight="bold",
            color="#93c5fd",
            family="monospace",
        )
        for row_i, (ml, pl) in enumerate(zip(minus_lines, plus_lines)):
            y_pos = 0.70 - row_i * 0.175
            ax_d.text(
                0.03,
                y_pos,
                ml[:24],
                transform=ax_d.transAxes,
                ha="left",
                va="top",
                fontsize=6.8,
                color="#f87171",
                family="monospace",
            )
            ax_d.text(
                0.51,
                y_pos,
                pl[:24],
                transform=ax_d.transAxes,
                ha="left",
                va="top",
                fontsize=6.8,
                color="#4ade80",
                family="monospace",
            )

    # Bottom row left: Overall FAIL -> PASS comparison bar chart
    ax_bar = fig.add_subplot(outer[2, 0:2])
    methods = [
        ("Initial Scripts\n(Handwritten .forma)", summary["initial_pass_pct"], "#dc2626"),
        ("Random Mutation\nBaseline (50 evals)", summary["random_mutation"]["final_pass_pct"], "#64748b"),
        ("Forma-DFM-Tiny CEM\n(Zero-Oracle Top-1)", summary["cem_zero_oracle"]["final_pass_pct"], "#d97706"),
        ("Forma-DFM-Tiny CEM\n+ Hybrid Top-2 Verify", summary["hybrid_top2"]["final_pass_pct"], "#16a34a"),
    ]
    labels = [m[0] for m in methods]
    vals = [m[1] for m in methods]
    cols = [m[2] for m in methods]
    x = np.arange(len(methods))
    bars = ax_bar.bar(x, vals, width=0.56, color=cols, edgecolor="#0f172a", linewidth=0.9)
    for b, v in zip(bars, vals):
        n_pass = int(round(v * len(scripts) / 100.0))
        ax_bar.text(
            b.get_x() + b.get_width() / 2.0,
            min(106.0, v + 3.0),
            f"{v:.0f}% ({n_pass}/{len(scripts)})",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color="#0f172a",
        )
    ax_bar.set_ylim(0, 118)
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(labels, fontsize=8.8, fontweight="bold")
    ax_bar.set_ylabel("Exact forma-print PASS Rate (%)", fontsize=9.5, fontweight="bold")
    ax_bar.set_title(
        "Arbitrary Forma-Pipe (.forma) Auto-Repair Benchmark — Outside-Judge Exact DFM Verification (n=10)",
        fontsize=10.2,
        fontweight="bold",
        pad=8,
    )
    ax_bar.grid(axis="y", linestyle="--", alpha=0.35)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)

    # Bottom row right: Key Verified Invariants & Metrics scorecard
    ax_kpi = fig.add_subplot(outer[2, 2])
    ax_kpi.set_facecolor("#f8fafc")
    ax_kpi.set_xticks([])
    ax_kpi.set_yticks([])
    for sp in ax_kpi.spines.values():
        sp.set_edgecolor("#cbd5e1")
        sp.set_linewidth(1.4)

    cem_s = summary["cem_zero_oracle"]
    hyb_s = summary["hybrid_top2"]
    kpi_lines = [
        ("TRACK 2 VERIFIED INVARIANTS", "#0f172a", True),
        (f"• Zero-Oracle CEM PASS:  {cem_s['n_pass']}/{len(scripts)} ({cem_s['final_pass_pct']:.0f}%)", "#b45309", True),
        (f"• Hybrid Top-2 PASS:     {hyb_s['n_pass']}/{len(scripts)} ({hyb_s['final_pass_pct']:.0f}%)", "#15803d", True),
        (f"• Random Baseline PASS:  {summary['random_mutation']['n_pass']}/{len(scripts)} ({summary['random_mutation']['final_pass_pct']:.0f}%)", "#475569", False),
        (f"• @pin Drift (max):      {cem_s['max_pin_drift_mm']:.3f} mm (100% locked)", "#0f172a", False),
        (f"• Watertight Manifold:   {cem_s['watertight_pct']:.0f}% (WT=ok NM=0 B=0)", "#0f172a", False),
        (f"• Mean Min-Wall Gain:    {cem_s['mean_min_wall_recovery_mm']:+.2f} mm", "#0f172a", False),
        (f"• Median Volume Delta:   {cem_s['median_vol_change_pct']:+.1f}%", "#0f172a", False),
        (f"• CPU Wall-Clock/Script: {cem_s['mean_sec_per_script']:.1f} s (5×10 CEM)", "#0f172a", False),
    ]
    y_k = 0.92
    for text, col, bold in kpi_lines:
        ax_kpi.text(
            0.05,
            y_k,
            text,
            transform=ax_kpi.transAxes,
            ha="left",
            va="top",
            fontsize=8.3 if bold else 8.0,
            fontweight="bold" if bold else "normal",
            color=col,
            family="monospace" if text.startswith("•") else "sans-serif",
        )
        y_k -= 0.105 if bold and not text.startswith("•") else 0.098

    fig.suptitle(
        "Track 2 — General Forma-Pipe (.forma) Arbitrary Script Auto-Repair via Frozen Forma-DFM-Tiny Visual Critic\n"
        "Zero-Oracle 5×10 Visual-CEM Loop (4-View NDT Quartet Pixels Only)  •  Pinned # @pin Mating Dimensions  •  Exact forma-print Outside Judge",
        fontsize=12.6,
        fontweight="bold",
        color="#0f172a",
        y=0.965,
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=170, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 7. Benchmark Runner & CLI
# ---------------------------------------------------------------------------


def summarize_method(
    script_rows: list[dict[str, Any]],
    method_key: str,
) -> dict[str, Any]:
    n = len(script_rows)
    n_pass = sum(1 for r in script_rows if r[method_key]["audit"]["printable"])
    n_wt = sum(1 for r in script_rows if r[method_key]["audit"].get("wt_ok", False))
    max_pin_drift = max(r[method_key]["pin_check"]["max_pin_drift_mm"] for r in script_rows)
    pin_ok_pct = 100.0 * sum(1 for r in script_rows if r[method_key]["pin_check"]["all_exact_zero"]) / max(n, 1)

    wall_deltas = [
        r[method_key]["audit"]["min_wall_mm"] - r["initial_audit"]["min_wall_mm"]
        for r in script_rows
        if r[method_key]["audit"].get("valid")
    ]
    oh_reds = [
        r["initial_audit"]["overhang_area_mm2"] - r[method_key]["audit"]["overhang_area_mm2"]
        for r in script_rows
        if r[method_key]["audit"].get("valid")
    ]
    vol_pcts = [
        100.0 * (r[method_key]["audit"]["vol_mm3"] - r["initial_audit"]["vol_mm3"])
        / max(r["initial_audit"]["vol_mm3"], 1e-3)
        for r in script_rows
        if r[method_key]["audit"].get("valid")
    ]

    defect_elim: dict[str, dict[str, Any]] = {}
    for flag_key, _, dname in DEFECT_FLAGS:
        had = [r for r in script_rows if r["initial_audit"].get(flag_key, False)]
        fixed = [r for r in had if not r[method_key]["audit"].get(flag_key, False)]
        defect_elim[dname] = {
            "initial_count": len(had),
            "eliminated_count": len(fixed),
            "elimination_pct": round(100.0 * len(fixed) / len(had), 1) if had else None,
        }

    secs = [r[method_key].get("elapsed_sec", 0.0) for r in script_rows]
    return {
        "n_scripts": n,
        "n_pass": n_pass,
        "final_pass_pct": round(100.0 * n_pass / max(n, 1), 1),
        "watertight_pct": round(100.0 * n_wt / max(n, 1), 1),
        "pin_preservation_pct": round(pin_ok_pct, 1),
        "max_pin_drift_mm": round(float(max_pin_drift), 6),
        "defect_elimination": defect_elim,
        "mean_min_wall_recovery_mm": round(float(np.mean(wall_deltas)) if wall_deltas else 0.0, 3),
        "mean_overhang_reduction_mm2": round(float(np.mean(oh_reds)) if oh_reds else 0.0, 1),
        "median_vol_change_pct": round(float(np.median(vol_pcts)) if vol_pcts else 0.0, 1),
        "mean_sec_per_script": round(float(np.mean(secs)) if secs else 0.0, 2),
        "total_sec": round(float(np.sum(secs)), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="General Forma-Pipe Visual-Critic CAD Auto-Repair Engine")
    parser.add_argument("--scripts-dir", type=Path, default=DEFAULT_SCRIPTS_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--ckpt-dir", type=Path, default=DEFAULT_CKPT_DIR)
    parser.add_argument("--forma-cli", type=str, default=DEFAULT_FORMA_CLI)
    parser.add_argument("--forma-jepa", type=str, default=DEFAULT_FORMA_JEPA)
    parser.add_argument("--n-iters", type=int, default=5)
    parser.add_argument("--n-cands", type=int, default=10)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    parser.add_argument("--allow-reorient", action="store_true", help="Allow discrete 90-deg reorientation even on scripts without # @orient")
    parser.add_argument("--only", type=str, default="", help="Optional substring filter for debugging a single script")
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    rep_dir = out_dir / "repaired_scripts"
    diff_dir = out_dir / "diffs"
    hm_dir = out_dir / "heatmaps"
    for d in (out_dir, rep_dir, diff_dir, hm_dir):
        d.mkdir(parents=True, exist_ok=True)

    scripts = sorted(args.scripts_dir.glob("*.forma"))
    if args.only:
        scripts = [s for s in scripts if args.only in s.name]
    assert scripts, f"No .forma scripts found in {args.scripts_dir}"

    print(
        f"[Track 2] Loading frozen Forma-DFM-Tiny critic from {args.ckpt_dir} "
        f"(CPU, {len(scripts)} scripts x {args.n_iters} iters x {args.n_cands} cands, workers={args.workers})",
        flush=True,
    )
    critic = FormaDFMTinyCritic(args.ckpt_dir, device=torch.device("cpu"))

    script_rows: list[dict[str, Any]] = []
    t_all = time.perf_counter()

    for idx, spath in enumerate(scripts):
        parsed = parse_forma_script(spath)
        print(
            f"\n[{idx+1:2d}/{len(scripts)}] {spath.name} | "
            f"pinned={[p.name for p in parsed.pinned]} | "
            f"tunable={[f'{p.name}({p.kind})' for p in parsed.tunable]}",
            flush=True,
        )

        # 1. Run Zero-Oracle Visual-Critic CEM Loop (NO oracle read inside!)
        cem_run = repair_single_script_zero_oracle(
            parsed,
            critic=critic,
            forma_cli=args.forma_cli,
            forma_jepa=args.forma_jepa,
            n_iters=args.n_iters,
            n_cands=args.n_cands,
            img_size=args.img_size,
            seed=args.seed + idx * 17,
            max_workers=args.workers,
            allow_reorient=args.allow_reorient,
        )

        # 2. Run Matched Random Mutation Baseline (same eval budget, blind selection)
        rand_run = repair_single_script_zero_oracle(
            parsed,
            critic=None,
            forma_cli=args.forma_cli,
            forma_jepa=args.forma_jepa,
            n_iters=args.n_iters,
            n_cands=args.n_cands,
            img_size=args.img_size,
            seed=args.seed + 900 + idx * 17,
            max_workers=args.workers,
            allow_reorient=args.allow_reorient,
        )

        # 3. STRICT OUTSIDE JUDGE (after loops finish!)
        init_audit = outside_judge_audit(
            parsed.source_text,
            args.forma_cli,
            args.forma_jepa,
            heatmap_out_png=hm_dir / f"{spath.stem}_before.png",
            img_size=args.img_size,
        )
        assert init_audit["valid"] and not init_audit["printable"], (
            f"Script {spath.name} must initially FAIL exact forma-print audit (got {init_audit})"
        )

        # Verify Zero-Oracle CEM Top-1
        cem_pin = verify_pin_invariants(parsed, cem_run["best_script_text"])
        cem_diff = make_unified_diff(parsed.source_text, cem_run["best_script_text"], spath.name)
        cem_audit = outside_judge_audit(
            cem_run["best_script_text"],
            args.forma_cli,
            args.forma_jepa,
            heatmap_out_png=hm_dir / f"{spath.stem}_after_cem.png",
            img_size=args.img_size,
        )

        # Verify Matched Random Baseline
        rand_pin = verify_pin_invariants(parsed, rand_run["best_script_text"])
        rand_diff = make_unified_diff(parsed.source_text, rand_run["best_script_text"], spath.name)
        rand_audit = outside_judge_audit(
            rand_run["best_script_text"],
            args.forma_cli,
            args.forma_jepa,
            heatmap_out_png=None,
            img_size=args.img_size,
        )

        # Hybrid Top-2 Verification: verify ONLY the top-2 distinct visual candidates AFTER loop!
        top2 = cem_run["top_k_candidates"][:2]
        hyb_best_cand = top2[0]
        hyb_best_audit = cem_audit
        hyb_picked_rank = 1
        t_hyb0 = time.perf_counter()
        if not cem_audit["printable"] and len(top2) >= 2:
            cand2 = top2[1]
            aud2 = outside_judge_audit(
                cand2["script_text"],
                args.forma_cli,
                args.forma_jepa,
                heatmap_out_png=hm_dir / f"{spath.stem}_after_hyb.png",
                img_size=args.img_size,
            )
            if aud2["printable"]:
                hyb_best_cand = cand2
                hyb_best_audit = aud2
                hyb_picked_rank = 2
        hyb_verify_sec = time.perf_counter() - t_hyb0
        hyb_pin = verify_pin_invariants(parsed, hyb_best_cand["script_text"])
        hyb_diff = make_unified_diff(parsed.source_text, hyb_best_cand["script_text"], spath.name)

        # Persist repaired .forma script & unified diff patch (Zero-Oracle CEM Top-1, plus Hybrid if distinct)
        (rep_dir / spath.name).write_text(cem_run["best_script_text"], encoding="utf-8")
        (diff_dir / f"{spath.stem}.diff").write_text(cem_diff, encoding="utf-8")
        if hyb_picked_rank == 2:
            (rep_dir / f"{spath.stem}_hybrid_top2.forma").write_text(
                hyb_best_cand["script_text"], encoding="utf-8"
            )
            (diff_dir / f"{spath.stem}_hybrid_top2.diff").write_text(hyb_diff, encoding="utf-8")

        row = {
            "script_name": spath.name,
            "pinned_params": [p.name for p in parsed.pinned],
            "tunable_params": [
                {"name": p.name, "kind": p.kind, "init": p.init_value, "lo": p.lo, "hi": p.hi}
                for p in parsed.tunable
            ],
            "initial_audit": init_audit,
            "random_mutation": {
                "audit": rand_audit,
                "pin_check": rand_pin,
                "overrides": rand_run["best_overrides"],
                "unified_diff": rand_diff,
                "manifold_valid_pct": rand_run["manifold_valid_pct"],
                "elapsed_sec": rand_run["elapsed_sec"],
            },
            "cem_zero_oracle": {
                "audit": cem_audit,
                "pin_check": cem_pin,
                "overrides": cem_run["best_overrides"],
                "unified_diff": cem_diff,
                "best_visual_score": cem_run["best_visual_score"],
                "init_visual_probs": cem_run["init_visual_probs"],
                "best_visual_probs": cem_run["best_visual_probs"],
                "manifold_valid_pct": cem_run["manifold_valid_pct"],
                "elapsed_sec": cem_run["elapsed_sec"],
                "iter_history": cem_run["iter_history"],
            },
            "hybrid_top2": {
                "audit": hyb_best_audit,
                "pin_check": hyb_pin,
                "overrides": {k: round(v, 3) for k, v in hyb_best_cand["overrides"].items()},
                "unified_diff": hyb_diff,
                "picked_visual_rank": hyb_picked_rank,
                "elapsed_sec": round(cem_run["elapsed_sec"] + hyb_verify_sec, 2),
            },
        }
        script_rows.append(row)

        print(
            f"   INIT: FAIL {init_audit['active_defects']} (wall={init_audit['min_wall_mm']}mm, oh={init_audit['overhang_area_mm2']}mm2)\n"
            f"   RAND: {'PASS' if rand_audit['printable'] else 'FAIL'} {rand_audit['active_defects']} ({rand_run['elapsed_sec']}s)\n"
            f"   CEM : {'PASS' if cem_audit['printable'] else 'FAIL'} {cem_audit['active_defects']} "
            f"(wall={cem_audit['min_wall_mm']}mm, oh={cem_audit['overhang_area_mm2']}mm2, "
            f"vis={cem_run['best_visual_score']:.3f}, pin_drift={cem_pin['max_pin_drift_mm']}mm, {cem_run['elapsed_sec']}s)\n"
            f"   HYB2: {'PASS' if hyb_best_audit['printable'] else 'FAIL'} (rank={hyb_picked_rank})",
            flush=True,
        )

    summary = {
        "n_scripts": len(script_rows),
        "n_iters": args.n_iters,
        "n_cands_per_iter": args.n_cands,
        "eval_budget_per_script": args.n_iters * args.n_cands,
        "initial_pass_pct": round(
            100.0 * sum(1 for r in script_rows if r["initial_audit"]["printable"]) / max(len(script_rows), 1), 1
        ),
        "random_mutation": summarize_method(script_rows, "random_mutation"),
        "cem_zero_oracle": summarize_method(script_rows, "cem_zero_oracle"),
        "hybrid_top2": summarize_method(script_rows, "hybrid_top2"),
        "wall_clock_total_sec": round(time.perf_counter() - t_all, 2),
    }

    report = {
        "experiment": "track2_formapipe_autorepair",
        "critic_checkpoint": str(args.ckpt_dir / "forma_dfm_tiny_distilled.pt"),
        "probes_checkpoint": str(args.ckpt_dir / "forma_dfm_tiny_probes.npz"),
        "zero_oracle_contract": "Inside the CEM optimization loop, states.bin and manifest.json are immediately deleted before reading pixels.bin; ONLY 4-view NDT Quartet pixels + geometric volume from forma eval are passed to Forma-DFM-Tiny.",
        "summary": summary,
        "scripts": script_rows,
    }

    json_path = out_dir / "track2_formapipe_autorepair.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    fig_path = out_dir / "track2_formapipe_autorepair.png"
    make_track2_figure(report, fig_path)

    print("\n================ TRACK 2 SUMMARY ================", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Saved JSON:   {json_path}", flush=True)
    print(f"Saved Figure: {fig_path}", flush=True)


if __name__ == "__main__":
    main()
