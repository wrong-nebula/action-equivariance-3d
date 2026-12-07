"""Experiment 13. Locate failing bridge clusters and replay with span-specific CAD edits."""

import argparse
import gzip
import json
import subprocess
import tempfile
from collections import Counter, defaultdict
from functools import partial
from pathlib import Path

import exp11_candidate_audit as e11
import exp12_targeted_repair as e12

PREVIOUS = e11.EXP / "results/exp12_targeted_repair"
IDS = e11.read(PREVIOUS / "comparison.json")["target_groups"]["Bridge"]["parts"]


def locate(rows):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "requests.json"
        e11.save(path, rows)
        return json.loads(subprocess.check_output([e11.BIN, "locate-bridges", path]))


def diagnose(out):
    cohort = e11.read(e11.EXP / "exp8_repair_cohort.json")
    observations = locate([cohort[i] for i in IDS])
    locations = {}
    for i, obs in zip(IDS, observations, strict=True):
        r = cohort[i]
        assert not obs["printable"] and obs["regions"]
        for region in obs["regions"]:
            issue = region["issue"]
            assert issue["affected_faces"] and issue["count"] == len(
                issue["affected_faces"]
            )
            lo, hi = region["bounds_mm"]
            if r["family_id"] == 0:
                plate = max(0.45, 0.44 * 13.6 ** r["p"][1])
                feature = (
                    "bore_roof" if abs(lo[2] - (plate - 0.15)) < 0.002 else "collar"
                )
            elif r["family_id"] == 2:
                feature = "port_lintels"
                region["wall"] = "front" if hi[1] < 0 else "back"
            else:
                assert r["family_id"] == 3 and r["variant"] % 2 == 0
                feature = "crossbar"
            region["feature"] = feature
            region["measurement_unit"] = "mm" if issue["threshold_value"] else "mm2"
        features = {r["feature"] for r in obs["regions"]}
        recipe = (
            "collar_and_bore"
            if features == {"collar", "bore_roof"}
            else next(iter(features))
        )
        assert len(features) == 1 or recipe == "collar_and_bore"
        locations[i] = {"edit": recipe, **obs}
    e11.save(out / "bridge_locations.json", locations)


def plot(out):
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.patches import Patch, Rectangle

    observations = e11.read(out / "bridge_locations.json")
    colors = {
        "collar": "#b44c21",
        "bore_roof": "#385fa1",
        "port_lintels": "#007568",
        "crossbar": "#724d83",
    }
    names = {
        "collar": "Collar underside",
        "bore_roof": "Blind-bore roof",
        "port_lintels": "Port lintels",
        "crossbar": "Gantry crossbar",
    }
    families = {
        "collar": "Flange",
        "bore_roof": "Flange",
        "collar_and_bore": "Flange",
        "port_lintels": "Enclosure",
        "crossbar": "Gantry",
    }
    fig, axes = plt.subplots(3, 5, figsize=(13.6, 8.5))
    for ax, (i, row) in zip(axes.flat, observations.items()):
        lo, hi = row["part_bounds_mm"]
        ax.add_patch(
            Rectangle(
                lo[:2], hi[0] - lo[0], hi[1] - lo[1], lw=0.9, ec="#849398", fc="#f5f7f7"
            )
        )
        for r in row["regions"]:
            ax.add_collection(
                PolyCollection(
                    r["faces_xy_mm"],
                    facecolors=colors[r["feature"]],
                    edgecolors="none",
                    antialiased=False,
                )
            )
        ax.set(xlim=(-35, 35), ylim=(-35, 35), aspect="equal")
        ax.set_title(
            f"{i}   {families[row['edit']]}", loc="left", fontsize=10, fontweight="bold"
        )
        ax.axis("off")
    ax = axes.flat[-1]
    ax.axis("off")
    ax.legend(
        handles=[Patch(facecolor=c, label=names[k]) for k, c in colors.items()],
        loc="center left",
        frameon=False,
        fontsize=9,
    )
    fig.subplots_adjust(
        top=0.88, bottom=0.06, left=0.04, right=0.98, wspace=0.18, hspace=0.22
    )
    fig.text(
        0.04,
        0.956,
        "Unsupported faces on the 14 bridge failures",
        fontsize=20,
        fontweight="bold",
    )
    fig.text(
        0.04,
        0.914,
        "Top view in build coordinates. Gray rectangles show the seated envelope. All panels use the same 70 mm field of view.",
        fontsize=11,
    )
    fig.savefig(out / "bridge_faces.png", dpi=160, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


class SpanMoves(e12.TargetedMoves):
    def __init__(self, cohort, work, recipes):
        super().__init__(cohort, work)
        self.recipes = recipes

    def span_operator(self, i, x):
        return i in self.recipes and max(x) > 0.015 and x[1] < 0.68

    def new_operator(self, i, x):
        return self.span_operator(i, x) or super().new_operator(i, x)

    def request(self, i, x):
        if self.span_operator(i, x):
            return {**self.cohort[i], "bridge_edit": self.recipes[i], "local_edit": x}
        return super().request(i, x)


def search(out):
    import exp10_local_repair as e10

    recipes = {
        int(i): rec["edit"]
        for i, rec in e11.read(out / "bridge_locations.json").items()
    }
    assert set(recipes) == set(IDS) and len(IDS) == 14
    moves = partial(SpanMoves, recipes=recipes)
    e11.replay(out, repair_search=partial(e10.repair, moves_factory=moves))


def audit(out):
    e11.audit(out, compare_to_exp10=False)
    after = e11.read(out / "summary.json")
    before = e11.read(PREVIOUS / "summary.json")
    choices = e11.read(out / "selected.json")
    old = e11.read(PREVIOUS / "selected.json")
    with gzip.open(out / "candidate_verdicts.jsonl.gz", "rt") as stream:
        passing = {e11.key(r) for r, v in map(json.loads, stream) if v}
    counts = {m: defaultdict(Counter) for m in e11.METHODS}
    unique = {}
    with gzip.open(out / "proposals.jsonl.gz", "rt") as stream:
        for method, it, i, _, req, _ in map(json.loads, stream):
            if req.get("bridge_edit"):
                assert i in IDS and it > 0
                k = e11.key(req)
                unique[k] = req
                counts[method][i]["new_edit_slots"] += 1
                if k in passing:
                    counts[method][i]["new_edit_passing_slots"] += 1
    changes = {}
    for m in [*e11.METHODS, "either_learned_critic"]:
        if m in e11.METHODS:
            assert set(counts[m]) == set(IDS)
            a, b = before["methods"][m], after["methods"][m]
            for i in set(range(35)) - set(IDS):
                assert old[m][i] == choices[m][i]
                assert a["parts"][i]["passing_slots"] == b["parts"][i]["passing_slots"]
        else:
            a, b = before[m], after[m]
        changes[m] = {
            metric: {
                "before": len(a[metric]),
                "after": len(b[metric]),
                "gained": sorted(set(b[metric]) - set(a[metric])),
                "lost": sorted(set(a[metric]) - set(b[metric])),
            }
            for metric in ("reachable", "selected")
        }
    # Diagnose bridge clearance separately from whole-part pass. All searches have finished.
    keys = list(unique)
    bridge_free = set()
    witnesses = {m: {} for m in e11.METHODS}
    for start in range(0, len(keys), 100):
        batch = keys[start : start + 100]
        for k, obs in zip(batch, locate([unique[key] for key in batch]), strict=True):
            if not obs["regions"]:
                bridge_free.add(k)
    cleared = {m: set() for m in e11.METHODS}
    with gzip.open(out / "proposals.jsonl.gz", "rt") as stream:
        for m, rnd, i, slot, r, _ in map(json.loads, stream):
            k = e11.key(r)
            if k in bridge_free:
                cleared[m].add(i)
            if i in IDS and k in passing and i not in witnesses[m]:
                witnesses[m][i] = {
                    "round": rnd,
                    "slot": slot,
                    "request": r,
                    "bridge_issue_free": k in bridge_free
                    if r.get("bridge_edit")
                    else None,
                }

    result = {
        "methods": changes,
        "new_edit_counts": counts,
        "first_passing_proposals_on_targets": witnesses,
        "parts_with_bridge_free_new_edit": {m: sorted(v) for m, v in cleared.items()},
    }
    e11.save(out / "comparison.json", result)
    print(json.dumps(changes, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["diagnose", "search", "audit", "plot"])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    {"diagnose": diagnose, "search": search, "audit": audit, "plot": plot}[args.stage](
        args.out
    )
