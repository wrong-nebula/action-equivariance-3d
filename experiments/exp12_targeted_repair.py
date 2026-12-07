"""Experiment 12. Fit-preserving edits for parts unreached by the previous searches."""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from functools import partial
from pathlib import Path

import exp11_candidate_audit as e11

PREVIOUS = e11.EXP / "results/exp11_candidate_audit"
TARGETS = set(
    e11.read(PREVIOUS / "summary.json")["either_learned_critic"]["no_passing_proposal"]
)


def flags(entry):
    return tuple(
        sorted(
            k.removesuffix("_flag")
            for k, v in entry.items()
            if k.endswith("_flag") and v
        )
    )


def diagnose(out):
    cohort = e11.read(e11.EXP / "exp8_repair_cohort.json")
    requests = defaultdict(dict)
    with gzip.open(PREVIOUS / "proposals.jsonl.gz", "rt") as stream:
        for m, _, i, _, r, _ in map(json.loads, stream):
            if i in TARGETS and m != "random_mutation":
                requests[i][e11.key(r)] = r
    audited = e11.audit_unique(
        {k: r for batch in requests.values() for k, r in batch.items()}, details=True
    )
    parts = {}
    for i in sorted(TARGETS):
        base = flags(audited[e11.key(cohort[i])])
        rows = [audited[k] for k in requests[i]]
        assert all(not r["printable"] for r in rows)
        signatures = Counter(flags(r) for r in rows)
        if "floating" in base:
            group = "Floating feature"
        elif "bed_adhesion" in base:
            group = "Bed adhesion and overhang"
        elif "bridge" in base:
            group = "Bridge"
        else:
            assert base == ("overhang",)
            group = "Flare overhang"
        parts[i] = {
            "group": group,
            "baseline_flags": base,
            "persistent_flags": sorted(
                set.intersection(*(set(flags(r)) for r in rows))
            ),
            "exp11_unique_requests": len(rows),
            "exp11_flag_combinations": {
                ",".join(k): v for k, v in sorted(signatures.items())
            },
        }
    assert len(parts) == 24
    e11.save(out / "failure_modes.json", parts)


class TargetedMoves:
    def __init__(self, cohort, work):
        from exp10_local_repair import LocalMoves

        self.old = LocalMoves(cohort, work)
        self.cohort = cohort
        self.target = (
            self.old.target
        )  # Preserve the original initial search coordinates.
        self.fit = self.old.fit
        self.explored = self.old.explored
        self.measure = self.old.measure
        self.valid = self.old.valid

    def new_operator(self, i, x):
        if i not in TARGETS:
            return False
        # All-zero local coordinates are the original geometry. On the other
        # families the first coordinate was fixed by the old fit projection.
        if i in self.target:
            return any(x) and (0 < x[0] < 0.72 or (x[0] == 0 and x[1] > 0.075))
        return abs(x[0] - self.cohort[i]["p"][0]) > 0.025

    def request(self, i, x):
        return {**self.cohort[i], "targeted": True, "local_edit": x}

    def materialize(self, rows):
        physical = self.old.materialize(rows)
        n = len(rows) // len(self.cohort)
        for j, r in enumerate(rows):
            i = j // n
            if self.new_operator(i, r["p"]):
                physical[j] = self.request(i, r["p"])
        return physical

    def constrain(self, rows, best):
        n = len(rows) // len(self.cohort)
        edits = {
            j: r["p"].copy()
            for j, r in enumerate(rows)
            if self.new_operator(j // n, r["p"])
        }
        self.old.constrain(rows, best)
        reqs = [self.request(j // n, x) for j, x in edits.items()]
        for (j, x), check in zip(edits.items(), self.measure(reqs), strict=True):
            i = j // n
            if self.valid(check) and abs(check["volume_delta_mm3"]) > 1e-5:
                rows[j]["p"] = x
                self.explored.setdefault(i, set()).add(tuple(x))
            else:
                rows[j]["p"] = best[i].tolist()


def search(out):
    import exp10_local_repair as e10

    e11.replay(out, repair_search=partial(e10.repair, moves_factory=TargetedMoves))


def audit(out):
    e11.audit(out, compare_to_exp10=False)
    after = e11.read(out / "summary.json")
    before = e11.read(PREVIOUS / "summary.json")
    groups = e11.read(out / "failure_modes.json")
    accepted = defaultdict(set)
    passing_sources = {m: defaultdict(Counter) for m in e11.METHODS}
    with gzip.open(out / "candidate_verdicts.jsonl.gz", "rt") as stream:
        passed = {e11.key(r) for r, verdict in map(json.loads, stream) if verdict}
    with gzip.open(out / "proposals.jsonl.gz", "rt") as stream:
        for method, _, i, _, req, _ in map(json.loads, stream):
            if i in TARGETS and e11.key(req) in passed:
                source = "targeted" if req.get("targeted", False) else "previous"
                passing_sources[method][i][source] += 1
            if req.get("targeted", False):
                assert i in TARGETS
                accepted[method].add(i)

    def delta(old, new):
        return {
            metric: {
                "before": len(old[metric]),
                "after": len(new[metric]),
                "gained": sorted(set(new[metric]) - set(old[metric])),
                "lost": sorted(set(old[metric]) - set(new[metric])),
            }
            for metric in ("reachable", "selected")
        }

    results = {}
    previous_choices = e11.read(PREVIOUS / "selected.json")
    choices = e11.read(out / "selected.json")
    for method in e11.METHODS:
        assert accepted[method] == TARGETS
        for i in set(range(e11.N_PARTS)) - TARGETS:
            assert choices[method][i] == previous_choices[method][i]
            assert (
                after["methods"][method]["parts"][i]["passing_slots"]
                == before["methods"][method]["parts"][i]["passing_slots"]
            )
        results[method] = delta(before["methods"][method], after["methods"][method])
    union = after["either_learned_critic"]
    results["either_learned_critic"] = delta(before["either_learned_critic"], union)
    by_group = {}
    for name in sorted({r["group"] for r in groups.values()}):
        ids = {int(i) for i, r in groups.items() if r["group"] == name}
        by_group[name] = {
            "parts": sorted(ids),
            "reachable": sorted(ids & set(union["reachable"])),
            "selected": sorted(ids & set(union["selected"])),
        }
    e11.save(
        out / "comparison.json",
        {
            "methods": results,
            "target_groups": by_group,
            "passing_proposal_slots_on_targets": passing_sources,
        },
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["diagnose", "search", "audit"])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    {"diagnose": diagnose, "search": search, "audit": audit}[args.stage](args.out)
