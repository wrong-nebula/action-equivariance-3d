"""Experiment 11. Replay the fixed search, then audit the sealed candidate traces."""

import argparse
import gzip
import json
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

EXP = Path(__file__).resolve().parent
BIN = EXP.parents[1] / "target/release/forma-jepa"
METHODS = ("random_mutation", "forma_dfm_tiny", "dinov2_forma_jepa")
N_PARTS, N_ROUNDS, N_SLOTS = 35, 5, 12


def read(path):
    return json.loads(path.read_text())


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def replay(out, repair_search=None):
    import exp10_local_repair as e10

    with tempfile.TemporaryDirectory(dir=out) as tmp:
        work = Path(tmp)
        trace = work / "proposals.jsonl.gz"
        with gzip.open(trace, "wt") as stream:

            def record(method, iteration, reqs, scores):
                slots = N_SLOTS if iteration else 1
                assert len(reqs) == slots * N_PARTS
                assert (scores is None) == (method == "random_mutation")
                for j, req in enumerate(reqs):
                    row = [
                        method,
                        iteration,
                        j // slots,
                        j % slots,
                        req,
                        None if scores is None else float(scores[j]),
                    ]
                    stream.write(json.dumps(row, allow_nan=False) + "\n")

            (repair_search or e10.repair)(work, log_candidates=record)
        rerun = read(work / "repair.json")
        original = read(EXP / "results/exp10_local_repair/repair.json")
        final = {}
        for method in METHODS:
            decisions = [
                (r["id"], r["request"], r["exp10_pass"]) for r in rerun[method]["parts"]
            ]
            expected = [
                (r["id"], r["request"], r["exp10_pass"])
                for r in original[method]["parts"]
            ]
            if repair_search is None and decisions != expected:
                raise ValueError(
                    f"{method} did not reproduce the Experiment 10 final decisions"
                )
            final[method] = decisions
        trace.replace(out / trace.name)
        save(out / "selected.json", final)


def key(req):
    # Canonicalize the two spellings of the zero local edit.
    return (
        req["family_id"],
        req["variant"],
        req["allow_flip"],
        req["color_idx"],
        tuple(req["p"]),
        bool(req.get("targeted", False)),
        req.get("bridge_edit", "none"),
        tuple(req.get("local_edit", [0.0] * 4)),
    )


def verify_candidate_fit(requests, cohort, top_growth=None):
    """Independently check physical fit on the logged, post-projection requests."""

    def measure(command, rows):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "requests.json"
            save(path, rows)
            return json.loads(subprocess.check_output([BIN, command, path]))

    original = measure("measure-morph-bounds", cohort)
    max_envelope, max_gauge, max_error = 0.0, 0.0, 0.0
    for i, reqs in requests.items():
        batch = list(reqs.values())
        for req, bounds in zip(
            batch, measure("measure-morph-bounds", batch), strict=True
        ):
            delta = max(abs(a - b) for a, b in zip(bounds, original[i], strict=True))
            expected = list(original[i])
            if top_growth:
                expected[5] += top_growth(i, req)
            error = max(abs(a - b) for a, b in zip(bounds, expected, strict=True))
            assert error <= 0.001, (i, req, bounds, expected)
            max_error = max(max_error, error)
            max_envelope = max(max_envelope, delta)
        if cohort[i]["family_id"] not in {0, 2, 3, 4}:
            batch = [r for r in batch if r.get("targeted", False)]
            if not batch:
                continue
        assert all(r["p"] == cohort[i]["p"] for r in batch)
        for r, check in zip(batch, measure("check-local-fit", batch), strict=True):
            assert check["gauge_error_mm"] <= 0.001
            max_gauge = max(max_gauge, check["gauge_error_mm"])
            if any(r.get("local_edit", [])):
                assert check["valid_topology"] and abs(check["volume_delta_mm3"]) > 1e-5
    return {
        "max_envelope_delta_mm": max_envelope,
        **({"max_specified_envelope_error_mm": max_error} if top_growth else {}),
        "max_local_gauge_error_mm": max_gauge,
    }


def audit_unique(requests, details=False):
    """The judge sees only physical CAD requests, independent of method or score."""
    answers = {}
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        unique = list(requests.items())
        for start in range(0, len(unique), 128):
            batch = unique[start : start + 128]
            path = work / "requests.json"
            save(path, [r for _, r in batch])
            subprocess.run(
                [
                    BIN,
                    "eval-morph-batch",
                    "--req",
                    path,
                    "--out",
                    work,
                    "--audit",
                    "--size",
                    "32",
                ],
                capture_output=True,
                check=True,
            )
            entries = read(work / "meta.json")["entries"]
            for (k, r), e in zip(batch, entries, strict=True):
                assert e["p"] == r["p"] and tuple(e["local_edit"]) == k[-1]
                assert e.get("targeted", False) == r.get("targeted", False)
                assert e.get("bridge_edit", "none") == r.get("bridge_edit", "none")
                answers[k] = e if details else e["printable"]
    return answers


def summarize_part(rows, selected, answers):
    original = rows[0]
    assert not answers[key(original[4])]
    edits = rows[1:]
    passing = [r for r in edits if answers[key(r[4])]]
    selected_key = key(selected[1])
    assert selected_key in {key(r[4]) for r in rows}
    selected_pass = answers[selected_key]
    assert selected_pass == selected[2]
    if original[5] is not None:
        chosen_score = max(r[5] for r in rows if key(r[4]) == selected_key)
        assert chosen_score == max(r[5] for r in rows)
    best_pass = (
        max(passing, key=lambda r: r[5])
        if passing and original[5] is not None
        else None
    )
    # Rank all 60 proposal slots plus the initial incumbent, giving ties equal rank.
    return {
        "id": selected[0],
        "selected_pass": selected_pass,
        "passing_slots": len(passing),
        "distinct_passing_requests": len({key(r[4]) for r in passing}),
        "unique_proposals": len({key(r[4]) for r in edits}),
        "first_passing_round": passing[0][1] if passing else None,
        "best_passing_rank": 1 + sum(r[5] > best_pass[5] for r in rows)
        if best_pass
        else None,
        "best_passing_score": best_pass[5] if best_pass else None,
        "highest_score": max(r[5] for r in rows) if original[5] is not None else None,
        "passing_slots_by_round": [
            sum(r[1] == it for r in passing) for it in range(1, N_ROUNDS + 1)
        ],
    }


def audit(out, compare_to_exp10=True, top_growth=None):
    grouped = defaultdict(list)
    unique = {}
    by_part = defaultdict(dict)
    expected = read(EXP / "results/exp10_local_repair/repair.json")
    cohort = read(EXP / "exp8_repair_cohort.json")
    selected = read(out / "selected.json")
    with gzip.open(out / "proposals.jsonl.gz", "rt") as stream:
        for line in stream:
            row = json.loads(line)
            method, _iteration, i, _slot, req, _score = row
            assert method in METHODS and 0 <= i < N_PARTS
            assert all(
                req[k] == cohort[i][k]
                for k in ("variant", "family_id", "color_idx", "allow_flip")
            )
            grouped[method, i].append(row)
            unique[key(req)] = req
            by_part[i][key(req)] = req
    fit = verify_candidate_fit(by_part, cohort, top_growth)
    answers = audit_unique(unique)
    methods = {}
    grid = [(0, 0)] + [(r, s) for r in range(1, N_ROUNDS + 1) for s in range(N_SLOTS)]
    judge_file = out / "candidate_verdicts.jsonl.gz"
    with gzip.open(judge_file, "wt") as labels:
        for k, req in unique.items():
            labels.write(json.dumps([req, answers[k]]) + "\n")
    for method in METHODS:
        parts = []
        for i in range(N_PARTS):
            rows = grouped[method, i]
            assert [(r[1], r[3]) for r in rows] == grid
            assert key(rows[0][4]) == key(cohort[i])
            old = expected[method]["parts"][i]
            assert selected[method][i][0] == i
            if compare_to_exp10:
                assert selected[method][i] == [i, old["request"], old["exp10_pass"]]
            parts.append(summarize_part(rows, selected[method][i], answers))
        methods[method] = {
            "selected": [r["id"] for r in parts if r["selected_pass"]],
            "reachable": [r["id"] for r in parts if r["passing_slots"]],
            "missed": [
                r["id"] for r in parts if r["passing_slots"] and not r["selected_pass"]
            ],
            "no_passing_proposal": [r["id"] for r in parts if not r["passing_slots"]],
            "passing_slots": sum(r["passing_slots"] for r in parts),
            "passing_slots_on_missed_parts": sum(
                r["passing_slots"] for r in parts if not r["selected_pass"]
            ),
            "distinct_passing_requests_on_missed_parts": sum(
                r["distinct_passing_requests"] for r in parts if not r["selected_pass"]
            ),
            "parts": parts,
        }
    learned = [methods[m] for m in METHODS if m != "random_mutation"]
    picked = set.union(*(set(v["selected"]) for v in learned))
    reachable = set.union(*(set(v["reachable"]) for v in learned))
    summary = {
        "cohort_size": N_PARTS,
        "proposals_per_search": N_ROUNDS * N_SLOTS * N_PARTS,
        "unique_requests_audited": len(answers),
        "measured_fit": fit,
        "methods": methods,
        "either_learned_critic": {
            "selected": sorted(picked),
            "reachable": sorted(reachable),
            "missed": sorted(reachable - picked),
            "no_passing_proposal": sorted(set(range(N_PARTS)) - reachable),
        },
    }
    save(out / "summary.json", summary)
    for name, m in methods.items():
        print(
            name,
            "selected",
            len(m["selected"]),
            "reachable",
            len(m["reachable"]),
            "missed",
            m["missed"],
            "gear 4",
            m["parts"][4],
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["replay", "audit"])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    (replay if args.stage == "replay" else audit)(args.out)
