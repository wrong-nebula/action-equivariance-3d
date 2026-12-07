"""Experiment 16: steeper enclosure arches and two gantry height contracts."""

import argparse
import gzip
import json
import math
from collections import Counter, defaultdict
from functools import partial
from pathlib import Path

import exp11_candidate_audit as e11
import exp13_bridge_spans as e13
import exp14_short_spans as e14
import exp15_edge_arch as e15

PREVIOUS = e11.EXP / "results/exp15_edge_arch"
ENCLOSURES = {2, 9, 16, 26}
GANTRY = 17
TARGETS = ENCLOSURES | {GANTRY}
MODES = ("fixed", "raised")


class SteepArchMoves(e15.EdgeArchMoves):
    def __init__(self, cohort, work, recipes, mode):
        super().__init__(cohort, work, recipes)
        self.mode = mode

    def request(self, i, x):
        req = super().request(i, x)
        if req.get("bridge_edit") == "edge_arch" and x[2] < 0.43:
            if i in ENCLOSURES:
                req["bridge_edit"] = "steep_arch"
            elif i == GANTRY:
                req["bridge_edit"] = (
                    "raised_crossbar" if self.mode == "raised" else "stock_crossbar"
                )
        return req


def search(out, mode):
    import exp10_local_repair as e10

    moves = partial(SteepArchMoves, recipes=e14.RECIPES, mode=mode)
    e11.replay(out, repair_search=partial(e10.repair, moves_factory=moves))


def top_growth(i, req):
    if req.get("bridge_edit") != "raised_crossbar":
        return 0.0
    assert i == GANTRY and req["family_id"] == 3 and req["variant"] % 2 == 0
    u, _, _, t = req["local_edit"]
    _, b, _, d = req["p"]
    stock = min(8.5, max(0.5, 0.44 * 13.6**b), 0.4 * (16 + 32 * d))
    return 7 + 11 * u + 1.6 + 2 * t - stock


def audit(out, mode):
    e11.audit(
        out, compare_to_exp10=False, top_growth=top_growth if mode == "raised" else None
    )
    before = e11.read(PREVIOUS / "summary.json")
    after = e11.read(out / "summary.json")
    comparison = {}
    for method in (*e11.METHODS, "either_learned_critic"):
        old = before["methods"].get(method) or before[method]
        new = after["methods"].get(method) or after[method]
        comparison[method] = {
            k: {
                "before": len(old[k]),
                "after": len(new[k]),
                "gained": sorted(set(new[k]) - set(old[k])),
                "lost": sorted(set(old[k]) - set(new[k])),
            }
            for k in ("reachable", "selected")
        }
    control_count = 0
    by_part = defaultdict(dict)
    for row, prev in zip(e14.trace(out), e14.trace(PREVIOUS), strict=True):
        method, _, i, _, req, _ = row
        assert row[:4] == prev[:4]
        if i not in TARGETS:
            assert row == prev, row[:4]
            control_count += 1
        else:
            by_part[i][e11.key(req)] = req
    assert control_count == 30 * 61 * len(e11.METHODS)
    with gzip.open(out / "candidate_verdicts.jsonl.gz", "rt") as f:
        verdicts = {e11.key(req): passed for req, passed in map(json.loads, f)}
    targets = {}
    for i, unique in sorted(by_part.items()):
        rows = list(unique.values())
        passes = 0
        fails = Counter()
        crowns, thicknesses, angles, growths = [], [], [], []
        angle_gains = []
        new_edit = (
            "steep_arch"
            if i in ENCLOSURES
            else ("raised_crossbar" if mode == "raised" else "stock_crossbar")
        )
        for j in range(0, len(rows), 80):
            batch = rows[j : j + 80]
            for req, obs in zip(batch, e13.locate(batch), strict=True):
                assert (
                    not obs["opening"]["intrusion"]
                    and obs["printable"] == verdicts[e11.key(req)]
                )
                if req.get("bridge_edit") != new_edit:
                    continue
                section = obs["opening"]["sections"][0]
                crown_z, lo, hi = max(section["z_xmin_xmax_mm"], key=lambda run: run[0])
                crowns.append(hi - lo)
                height = obs["part_bounds_mm"][1][2]
                thicknesses.append(height - crown_z)
                if i == GANTRY:
                    orig_height = 16 + 32 * req["p"][3]
                    growths.append(height - orig_height)
                    stock = max(0.5, 0.44 * 13.6 ** req["p"][1])
                    assert (
                        height - crown_z
                        > (0.78 * stock if mode == "fixed" else stock) + 0.001
                    )
                else:
                    # Adjacent level toe and crown endpoints locate both straight flanks.
                    toe_l, crown, toe_r = sorted(
                        section["z_xmin_xmax_mm"], key=lambda run: run[1]
                    )
                    assert crown[0] > toe_l[0] and crown[0] > toe_r[0]
                    angles.append(
                        min(
                            math.degrees(
                                math.atan2(crown[0] - toe_l[0], crown[1] - toe_l[2])
                            ),
                            math.degrees(
                                math.atan2(crown[0] - toe_r[0], toe_r[1] - crown[2])
                            ),
                        )
                    )
                    # Compare against the shallowest of the four Experiment 15
                    # flank segments evaluated at these same search coordinates.
                    u, v, q, t = req["local_edit"]
                    stock = height - toe_l[0]
                    width = obs["opening"]["swept_width_mm"]
                    run = (
                        width
                        * 0.5
                        * (1 - (0.19 + 0.26 * v))
                        * (1 + 0.36 * abs(q - 0.5))
                    )
                    rise = stock * (0.37 + 0.51 * u)
                    lower = 0.35 + 0.20 * t
                    old_angle = math.degrees(
                        math.atan(
                            min(
                                0.65 * rise / (lower * run),
                                0.35 * rise / ((1 - lower) * run),
                            )
                        )
                    )
                    angle_gains.append(angles[-1] - old_angle)
                    assert angle_gains[-1] > 0
                passes += obs["printable"]
                fails.update(k for k, v in obs["checks"].items() if v == "fail")
        assert crowns

        def extent(values):
            return [min(values), max(values)] if values else None

        targets[i] = {
            "clearance_checked": len(rows),
            "new_edits": len(crowns),
            "new_passes": passes,
            "failed_checks": fails,
            "crown_width_mm": extent(crowns),
            "crown_stock_mm": extent(thicknesses),
            "shallower_flank_degrees": extent(angles),
            "top_growth_mm": extent(growths),
            "flank_angle_gain_over_paired_edge_arch_degrees": extent(angle_gains),
        }
    e11.save(
        out / "comparison.json",
        {
            "methods": comparison,
            "targets": targets,
            "matched_control_rows": control_count,
        },
    )
    print(mode, comparison, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["search", "audit"])
    p.add_argument("--mode", choices=MODES, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    {"search": search, "audit": audit}[a.stage](a.out, a.mode)
