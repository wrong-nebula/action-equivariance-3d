"""Rebuild and audit each final Experiment 10 part using the local release binary."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

EXP = Path(__file__).resolve().parent
BIN = EXP.parents[1] / "target/release/forma-jepa"
OLD = EXP / "results/exp9_fit_section/repair.json"


def verify(out):
    cohort = json.loads((EXP / "exp8_repair_cohort.json").read_text())
    old = json.loads(OLD.read_text())
    runs = json.loads((out / "repair.json").read_text())
    assert runs.keys() == old.keys()
    result = {}
    learned_then, learned_now = set(), set()
    with tempfile.TemporaryDirectory() as scratch:
        work = Path(scratch)
        batch = work / "requests.json"

        def measure(command, rows):
            batch.write_text(json.dumps(rows))
            return json.loads(subprocess.check_output([BIN, command, batch]))

        def audit(rows, name):
            batch.write_text(json.dumps(rows))
            directory = work / name
            subprocess.run(
                [
                    BIN,
                    "eval-morph-batch",
                    "--req",
                    batch,
                    "--size",
                    "32",
                    "--out",
                    directory,
                    "--audit",
                ],
                capture_output=True,
                check=True,
            )
            return json.loads((directory / "meta.json").read_text())["entries"]

        original = measure("measure-morph-bounds", cohort)
        initial = audit(cohort, "initial")
        assert len(cohort) == len(initial) == 35 and not any(
            e["printable"] for e in initial
        )
        for name, run in runs.items():
            parts = run["parts"]
            rows = [p["request"] for p in parts]
            judged = audit(rows, name)
            measured = measure("measure-morph-bounds", rows)
            targets = [
                i for i, r in enumerate(cohort) if r["family_id"] in (0, 2, 3, 4)
            ]
            checks = dict(
                zip(
                    targets,
                    measure("check-local-fit", [rows[i] for i in targets]),
                    strict=True,
                )
            )
            gains, losses, passing, control_drift = [], [], [], []
            assert len(rows) == len(judged) == len(measured) == 35
            max_envelope, max_gauge = 0.0, 0.0
            for i, r in enumerate(rows):
                p = parts[i]
                ref = old[name]["parts"][i]
                assert ref["id"] == p["id"] == i and ref["start"] == cohort[i]["p"]
                assert all(
                    r[k] == cohort[i][k]
                    for k in ("family_id", "variant", "color_idx", "allow_flip")
                )
                current = judged[i]["printable"]
                prior = ref["pass"]
                assert current == p["exp10_pass"] and prior == p["exp9_pass"]
                delta = max(abs(x - y) for x, y in zip(measured[i], original[i]))
                assert delta <= 0.001
                max_envelope = max(max_envelope, delta)
                if i in checks:
                    assert r["p"] == cohort[i]["p"] and p["distinct_feasible_edits"] > 0
                    ch = checks[i]
                    assert ch["gauge_error_mm"] <= 0.001
                    if any(r["local_edit"]):
                        assert (
                            ch["valid_topology"] and abs(ch["volume_delta_mm3"]) > 1e-5
                        )
                    max_gauge = max(max_gauge, ch["gauge_error_mm"])
                elif r["p"] != ref["final"]:
                    control_drift.append(i)
                if current:
                    passing.append(i)
                if current and not prior:
                    gains.append(i)
                if prior and not current:
                    losses.append(i)
                if name != "random_mutation":
                    if current:
                        learned_now.add(i)
                    if prior:
                        learned_then.add(i)
            assert gains == run["gained"] and losses == run["lost"]
            result[name] = dict(
                passing=passing,
                gained=gains,
                lost=losses,
                net=len(gains) - len(losses),
                initial_flags_of_new_passes={
                    i: [
                        k
                        for k, val in initial[i].items()
                        if k.endswith("_flag") and val
                    ]
                    for i in gains
                },
                unchanged_move_set_parts_with_different_final_parameters=control_drift,
                target_parts_with_feasible_edits=len(checks),
                max_envelope_delta_mm=max_envelope,
                max_local_gauge_error_mm=max_gauge,
            )
    result["either_learned_critic"] = dict(
        exp9=sorted(learned_then),
        exp10=sorted(learned_now),
        gained=sorted(learned_now - learned_then),
        lost=sorted(learned_then - learned_now),
    )
    (out / "verification.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    verify(parser.parse_args().out)
