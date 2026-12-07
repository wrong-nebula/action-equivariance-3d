"""Experiment 14. Shorten recessed crowns without losing port or underpass clearance."""

import argparse
import gzip
import json
from collections import defaultdict
from functools import partial
from pathlib import Path

import exp11_candidate_audit as e11
import exp13_bridge_spans as e13

PREVIOUS = e11.EXP / "results/exp13_bridge_spans"
LOCATIONS = e11.read(PREVIOUS / "bridge_locations.json")
RECIPES = {int(i): row["edit"] for i, row in LOCATIONS.items()}
TARGETS = {i for i, recipe in RECIPES.items() if recipe in {"port_lintels", "crossbar"}}


class ShortSpanMoves(e13.SpanMoves):
    def short_crown(self, i, x):
        return i in TARGETS and max(x) > 0.015 and x[2] < 0.72

    def new_operator(self, i, x):
        return self.short_crown(i, x) or super().new_operator(i, x)

    def request(self, i, x):
        if self.short_crown(i, x):
            return {**self.cohort[i], "bridge_edit": "short_crown", "local_edit": x}
        return super().request(i, x)

    def constrain(self, rows, best):
        super().constrain(rows, best)
        n = len(rows) // len(self.cohort)
        physical = self.materialize(rows)
        indices = [j for j in range(len(rows)) if j // n in TARGETS]
        checks = self.measure([physical[j] for j in indices])
        for j, check in zip(indices, checks, strict=True):
            if check["swept_opening_intrusion"]:
                rows[j]["p"] = best[j // n].tolist()


def search(out):
    import exp10_local_repair as e10

    assert len(TARGETS) == 6
    moves = partial(ShortSpanMoves, recipes=RECIPES)
    e11.replay(out, repair_search=partial(e10.repair, moves_factory=moves))


def spans(obs):
    opening = obs["opening"]
    measures = {}
    for cut in opening["sections"]:
        runs = [right - left for _, left, right in cut["z_xmin_xmax_mm"]]
        measures[cut["section"]] = max(runs, default=None)
    issues = obs["regions"]
    return {
        "horizontal_runs_mm": measures,
        "clearance_intrusion": opening["intrusion"],
        "max_reported_span_mm": max(
            (
                r["issue"]["measured_value"]
                for r in issues
                if r["issue"]["threshold_value"] > 0
            ),
            default=None,
        ),
        "unsupported_ceiling_regions": sum(
            r["issue"]["threshold_value"] == 0 for r in issues
        ),
        "bridge_check": obs["checks"]["bridges"],
        "printable": obs["printable"],
    }


def trace(path):
    with gzip.open(path / "proposals.jsonl.gz", "rt") as stream:
        yield from map(json.loads, stream)


def audit(out):
    e11.audit(out, compare_to_exp10=False)
    cohort = e11.read(e11.EXP / "exp8_repair_cohort.json")
    sorted_ids = sorted(TARGETS)
    baseline = {
        i: spans(v)
        for i, v in zip(
            sorted_ids, e13.locate([cohort[i] for i in sorted_ids]), strict=True
        )
    }
    assert all(not b["clearance_intrusion"] for b in baseline.values())
    old = e11.read(PREVIOUS / "summary.json")
    curr = e11.read(out / "summary.json")
    decisions = e11.read(out / "selected.json")
    prior = e11.read(PREVIOUS / "selected.json")
    proposals = defaultdict(dict)
    visits = defaultdict(set)
    control_rows = 0
    for row, prev in zip(trace(out), trace(PREVIOUS), strict=True):
        method, _it, i, _slot, req, _score = row
        assert row[:4] == prev[:4]
        if i not in TARGETS:
            assert row == prev
            control_rows += 1
            continue
        key = e11.key(req)
        proposals[i][key] = req
        if req.get("bridge_edit") == "short_crown":
            visits[method, i].add(key)
    assert control_rows == 29 * 61 * 3
    rows = {}
    with gzip.open(out / "candidate_verdicts.jsonl.gz", "rt") as stream:
        verdicts = {e11.key(r): v for r, v in map(json.loads, stream)}
    for i in sorted_ids:
        requests = list(proposals[i].values())
        observed = {}
        for j in range(0, len(requests), 80):
            batch = requests[j : j + 80]
            for r, obs in zip(batch, e13.locate(batch), strict=True):
                k = e11.key(r)
                observed[k] = spans(obs)
                assert not observed[k]["clearance_intrusion"], (i, r)
                assert observed[k]["printable"] == verdicts[k]
        per_method = {}
        prior_selected = {
            m: spans(obs)
            for m, obs in zip(
                e11.METHODS,
                e13.locate([prior[m][i][1] for m in e11.METHODS]),
                strict=True,
            )
        }
        for m in e11.METHODS:
            new = visits[m, i]
            assert new
            per_method[m] = {
                "distinct_short_crowns": len(new),
                "selected": observed[e11.key(decisions[m][i][1])],
                "experiment_13_selected": prior_selected[m],
                "new_printable": sum(observed[k]["printable"] for k in new),
                "new_bridge_pass": sum(
                    observed[k]["bridge_check"] == "pass" for k in new
                ),
            }
        combined = set.union(
            *(visits[m, i] for m in e11.METHODS if m != "random_mutation")
        )

        def interval(values):
            present = [v for v in values if v is not None]
            return [min(present), max(present)] if present else None

        sections = {
            name: interval(observed[k]["horizontal_runs_mm"][name] for k in combined)
            for name in baseline[i]["horizontal_runs_mm"]
        }
        rows[i] = {
            "baseline": baseline[i],
            "learned_new_edit_section_ranges_mm": sections,
            "learned_new_edit_max_reported_span_range_mm": interval(
                observed[k]["max_reported_span_mm"] for k in combined
            ),
            "learned_new_edits_without_reported_span": sum(
                observed[k]["max_reported_span_mm"] is None for k in combined
            ),
            "distinct_learned_short_crowns": len(combined),
            "all_target_requests_clearance_checked": len(observed),
            "methods": per_method,
        }
    changes = {}
    for m in [*e11.METHODS, "either_learned_critic"]:
        if m in e11.METHODS:
            before, after = old["methods"][m], curr["methods"][m]
            assert all(
                decisions[m][i] == prior[m][i]
                for i in set(range(e11.N_PARTS)) - TARGETS
            )
        else:
            before, after = old[m], curr[m]
        changes[m] = {
            metric: {
                "before": len(before[metric]),
                "after": len(after[metric]),
                "gained": sorted(set(after[metric]) - set(before[metric])),
                "lost": sorted(set(before[metric]) - set(after[metric])),
            }
            for metric in ("reachable", "selected")
        }
    e11.save(
        out / "comparison.json",
        {
            "methods": changes,
            "spans_by_part": rows,
            "matched_control_rows": control_rows,
        },
    )
    print(json.dumps(changes, indent=2))


def plot(out):
    import matplotlib.pyplot as plt

    results = e11.read(out / "comparison.json")["spans_by_part"]
    fig, ax = plt.subplots(figsize=(8.0, 3.75))
    for row, (part, entry) in enumerate(results.items()):
        spans = entry["learned_new_edit_section_ranges_mm"]
        inner = spans["front_inner"]
        outer = spans["front_land"]
        ax.plot(
            inner,
            [row, row],
            color="#16716d",
            lw=6,
            solid_capstyle="round",
            label="Recessed inner crown, range" if row == 0 else None,
        )
        ax.plot(
            outer,
            [row, row],
            "o",
            color="#994822",
            ms=6,
            label="Outer opening edge" if row == 0 else None,
        )
    ax.axvline(22, linestyle="--", color="#565d62", lw=1.2, label="22 mm bridge limit")
    ax.set_yticks(
        range(len(results)),
        [f"{'Gantry' if int(i) == 17 else 'Enclosure'} {i}" for i in results],
    )
    ax.invert_yaxis()
    ax.set_xlim(0, 50)
    ax.set_xlabel("Horizontal length (mm)")
    ax.set_title("Inner crowns and preserved opening edges", loc="left", weight="bold")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="x", alpha=0.15)
    ax.tick_params(axis="y", length=0)
    ax.legend(
        loc="upper left", bbox_to_anchor=(0, -0.21), ncol=3, fontsize=8, frameon=False
    )
    fig.tight_layout()
    fig.savefig(out / "span_lengths.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["search", "audit", "plot"])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    {"search": search, "audit": audit, "plot": plot}[args.stage](args.out)
