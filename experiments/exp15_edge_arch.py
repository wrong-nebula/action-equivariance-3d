"""Experiment 15. Extend the short-crown arch through both edges of each opening."""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from functools import partial
from pathlib import Path

import exp11_candidate_audit as e11
import exp13_bridge_spans as e13
import exp14_short_spans as e14

PREVIOUS = e11.EXP / "results/exp14_short_spans"


class EdgeArchMoves(e14.ShortSpanMoves):
    def request(self, i, x):
        req = super().request(i, x)
        if req.get("bridge_edit") == "short_crown" and x[2] < 0.52:
            req["bridge_edit"] = "edge_arch"
        return req


def search(out):
    import exp10_local_repair as e10

    moves = partial(EdgeArchMoves, recipes=e14.RECIPES)
    e11.replay(out, repair_search=partial(e10.repair, moves_factory=moves))


def audit(out):
    e11.audit(out, compare_to_exp10=False)
    previous = e11.read(PREVIOUS / "summary.json")
    current = e11.read(out / "summary.json")
    comparison = {}
    for method in (*e11.METHODS, "either_learned_critic"):
        old = previous["methods"].get(method) or previous[method]
        new = current["methods"].get(method) or current[method]
        comparison[method] = {
            k: {
                "before": len(old[k]),
                "after": len(new[k]),
                "gained": sorted(set(new[k]) - set(old[k])),
                "lost": sorted(set(old[k]) - set(new[k])),
            }
            for k in ("reachable", "selected")
        }

    requests = defaultdict(dict)
    control_rows = 0
    for row, prev in zip(e14.trace(out), e14.trace(PREVIOUS), strict=True):
        method, _, i, _, req, _ = row
        assert row[:4] == prev[:4]
        if i in e14.TARGETS:
            requests[i][e11.key(req)] = req
        else:
            assert row == prev, row[:4]
            control_rows += 1
    assert control_rows == (35 - len(e14.TARGETS)) * 61 * len(e11.METHODS)
    with gzip.open(out / "candidate_verdicts.jsonl.gz", "rt") as f:
        verdicts = {e11.key(req): passed for req, passed in map(json.loads, f)}
    cohort = e11.read(e11.EXP / "exp8_repair_cohort.json")
    targets = {}
    for i in sorted(e14.TARGETS):
        baseline = e14.spans(e13.locate([cohort[i]])[0])
        arch_pass = 0
        failures = Counter()
        bridge_pass = 0
        edge_runs = []
        rows = list(requests[i].values())
        for start in range(0, len(rows), 80):
            batch = rows[start : start + 80]
            for req, obs in zip(batch, e13.locate(batch), strict=True):
                facts = e14.spans(obs)
                assert not facts["clearance_intrusion"]
                assert facts["printable"] == verdicts[e11.key(req)]
                if req.get("bridge_edit") != "edge_arch":
                    continue
                lengths = facts["horizontal_runs_mm"]
                edge_runs.append([lengths["front_land"], lengths["back_land"]])
                assert all(
                    0 < lengths[side] < baseline["horizontal_runs_mm"][side] - 0.001
                    for side in ("front_land", "back_land")
                )
                arch_pass += facts["printable"]
                bridge_pass += facts["bridge_check"] == "pass"
                failures.update(k for k, v in obs["checks"].items() if v == "fail")
        assert edge_runs
        targets[i] = {
            "requests_clearance_checked": len(rows),
            "original_outer_span_mm": baseline["horizontal_runs_mm"]["front_land"],
            "edge_arches": len(edge_runs),
            "passing_edge_arches": arch_pass,
            "edge_arches_passing_bridge_check": bridge_pass,
            "edge_arch_failure_checks": dict(failures),
            "front_and_back_run_range_mm": [
                min(min(r) for r in edge_runs),
                max(max(r) for r in edge_runs),
            ],
        }
    e11.save(
        out / "comparison.json",
        {
            "methods": comparison,
            "targets": targets,
            "matched_control_rows": control_rows,
        },
    )
    print(comparison, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["search", "audit"])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    {"search": search, "audit": audit}[args.stage](args.out)
