"""Experiment 10. Local CAD edits under the Experiment 9 fit contract."""

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

import exp9_fit_section as e9
from exp9_fit_section import e8

LOCAL_FAMILIES = {0, 2, 3, 4}
ZERO = [0.0] * 4


def envelope_error(check):
    return check.get("fit_bounds_error_mm", check["bounds_delta_mm"])


class LocalMoves:
    def __init__(self, cohort, work):
        self.cohort = cohort
        self.work = work
        self.target = {
            i for i, r in enumerate(cohort) if r["family_id"] in LOCAL_FAMILIES
        }
        self.fit = e9.FitGuard(cohort, work)
        self.checks = {}
        self.explored = {i: set() for i in self.target}

    def materialize(self, rows):
        n = len(rows) // len(self.cohort)
        assert n * len(self.cohort) == len(rows)
        return [
            {**self.cohort[j // n], "local_edit": r["p"]}
            if j // n in self.target
            else r
            for j, r in enumerate(rows)
        ]

    def measure(self, requests):
        keys = [json.dumps(r, sort_keys=True) for r in requests]
        missing = {k: r for k, r in zip(keys, requests) if k not in self.checks}
        if missing:
            path = self.work / "local-fit.json"
            e9.save(path, list(missing.values()))
            values = json.loads(
                subprocess.check_output([e9.BIN, "check-local-fit", path])
            )
            assert len(values) == len(missing)
            self.checks.update(zip(missing, values))
        return [self.checks[k] for k in keys]

    @staticmethod
    def valid(check):
        return (
            check["valid_topology"]
            and envelope_error(check) <= 0.001
            and check["gauge_error_mm"] <= 0.001
        )

    def constrain(self, rows, incumbent):
        n = len(rows) // len(self.cohort)
        other = [j for j in range(len(rows)) if j // n not in self.target]
        for j in other:
            rows[j]["p"] = e9.project_fit(self.cohort[j // n], rows[j]["p"])
        measured = self.fit.bounds([rows[j] for j in other])
        for j, bounds in zip(other, measured):
            if np.max(np.abs(bounds - self.fit.original[j // n])) > 0.001:
                rows[j]["p"] = incumbent[j // n].tolist()
        local = [
            j for j in range(len(rows)) if j // n in self.target and any(rows[j]["p"])
        ]
        requests = self.materialize(rows)
        for j, check in zip(local, self.measure([requests[j] for j in local])):
            if self.valid(check) and abs(check["volume_delta_mm3"]) > 1e-5:
                self.explored[j // n].add(tuple(rows[j]["p"]))
            else:
                rows[j]["p"] = incumbent[j // n].tolist()


def repair(out, log_candidates=None, moves_factory=LocalMoves):
    cohort = e9.read(e9.EXP / "exp8_repair_cohort.json")
    prior = e9.read(e9.EXP / "results/exp9_fit_section/repair.json")
    assert len(cohort) == 35 and all(not r["allow_flip"] for r in cohort)
    models = None
    results = {}
    with tempfile.TemporaryDirectory(dir=out) as temp:
        work = Path(temp)
        before = e8.call_eval_morph_batch(
            e9.BIN, cohort, 64, work / "baseline", audit=True
        )
        assert not before["states"][:, 1].any()
        for method in e9.METHODS:
            print("Starting", method, flush=True)
            moves = moves_factory(cohort, work)
            assert len(moves.target) == 20
            init = [
                {**r, "p": ZERO.copy()} if i in moves.target else r
                for i, r in enumerate(cohort)
            ]
            score = None
            if method != "random_mutation":
                if models is None:
                    models = e9.load_repair_critics()
                score = e9.repair_scorer(method, *models)
            run = e8.run_visual_cad_repair(
                method,
                init,
                before["volumes"],
                e9.BIN,
                work,
                score,
                render_size=224,
                n_iters=5,
                n_cands=12,
                seed=101,
                constrain_candidates=moves.constrain,
                materialize_requests=moves.materialize,
                log_candidates=log_candidates,
            )
            final = moves.materialize(
                [{**r, "p": v.tolist()} for r, v in zip(init, run["final_p"])]
            )
            summary = e8.summarize_repair_outcome(
                before["states"], before["volumes"], run
            )
            parts = []
            for i, (base, r, judge, old) in enumerate(
                zip(cohort, final, run["final_entries"], prior[method]["parts"])
            ):
                assert old["id"] == i and base["p"] == old["start"]
                assert e9.fit_signature(r) == e9.fit_signature(base)
                assert (
                    r["p"] == judge["p"]
                    and r.get("local_edit", ZERO) == judge["local_edit"]
                )
                local = i in moves.target or r.get("targeted", False)
                check = moves.measure([r])[0] if local else None
                if local:
                    assert (
                        envelope_error(check) <= 0.001
                        and check["gauge_error_mm"] <= 0.001
                    )
                    if any(r["local_edit"]):
                        assert moves.valid(check)
                delta = (
                    envelope_error(check)
                    if local
                    else float(
                        np.max(np.abs(moves.fit.bounds([r])[0] - moves.fit.original[i]))
                    )
                )
                assert delta <= 0.001
                parts.append(
                    dict(
                        id=i,
                        request=r,
                        local_target=local,
                        local_fit=check,
                        distinct_feasible_edits=len(moves.explored.get(i, ())),
                        bounds_delta_mm=check["bounds_delta_mm"] if local else delta,
                        exp9_pass=old["pass"],
                        exp10_pass=judge["printable"],
                        audit_flags={
                            k: val for k, val in judge.items() if k.endswith("_flag")
                        },
                    )
                )
            summary.update(
                parts=parts,
                gained=[
                    p["id"] for p in parts if p["exp10_pass"] and not p["exp9_pass"]
                ],
                lost=[p["id"] for p in parts if not p["exp10_pass"] and p["exp9_pass"]],
            )
            results[method] = summary
            e9.save(out / "repair.json", results)
            shutil.copytree(
                work / f"repair_after_{method}" / "heatmaps",
                out / "heatmaps" / method,
                dirs_exist_ok=True,
            )
            print(
                method,
                summary["n_repaired_pass"],
                "gained",
                summary["gained"],
                "lost",
                summary["lost"],
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    repair(out)
