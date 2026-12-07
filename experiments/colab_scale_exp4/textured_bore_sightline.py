"""Secondary diagnostic for matched pairs without a direct sightline through the bore."""

import json
from pathlib import Path

import numpy as np
from inverse_feature_fit import RING
from shapely.geometry import Polygon
from textured_bore_panel import get_panel, render

ROOT = Path(__file__).resolve().parents[1] / "results"
OUT = ROOT / "textured_bore_followup"


def visibility(row, view):
    # Intersect the near and projected far rims in the XY plane of the near face.
    az, el = np.deg2rad(row[view])
    shift = 0.64 / np.tan(abs(el)) * np.array([np.cos(az), np.sin(az)])
    ring = row["state"][2] * RING
    return Polygon(ring).intersection(Polygon(ring + shift)).area > 1e-12


def run():
    import summarize_textured_bores as summary

    results = {}
    for split in ("test", "confirmation"):
        rows = get_panel(split)
        can_see = np.array(
            [visibility(r, "upper") or visibility(r, "lower") for r in rows]
        )
        assert np.array_equal(can_see[::2], can_see[1::2])
        truth = np.array([r["state"][3] >= 0.64 for r in rows])
        # A blocked straight line does not imply identical RGB: a shallow blind floor can still be visible.
        changed = []
        for start in range(0, len(rows), 24):
            batch = rows[start : start + 24]
            per_view = []
            for view in ("upper", "lower"):
                frames = render(None, batch, view).astype(np.int16)
                difference = np.abs(frames[1::2] - frames[::2]).max(axis=3)
                per_view.append(
                    np.stack(
                        ((difference > 0).sum((1, 2)), (difference >= 8).sum((1, 2))),
                        axis=1,
                    )
                )
            changed.extend(np.max(per_view, axis=0))
        changed = np.array(changed)
        sides = {}
        for name, use in (("no_open_ray", ~can_see), ("open_ray", can_see)):
            assert use.sum() > 0
            preds = {}
            for key in ("trained_patch", "random_patch", "trained_cls", "random_cls"):
                preds[key] = (
                    summary.classifier_calls(summary.MAIN, key, split)[use]
                    == truth[use]
                )
            preds["old_rule"] = (
                summary.classifier_calls(OUT, "rule", split)[use] == truth[use]
            )
            with np.load(summary.MAIN / f"{split}_scores.npz") as d:
                th = summary.read(summary.MAIN / "scores.json")["panels"][split][
                    "readouts"
                ]["weights_both"]["threshold"]
                preds["new_weights"] = (d["weights_both"][use] >= th) == truth[use]
            sides[name] = {
                "n": int(use.sum()),
                "correct": {k: int(x.sum()) for k, x in preds.items()},
                "trained_minus_random": summary.paired(
                    preds["trained_patch"].astype(int) - preds["random_patch"]
                ),
            }
            subset = changed[use[::2]]
            sides[name]["identical_pairs_both_cameras"] = int((subset[:, 0] == 0).sum())
            sides[name]["pairs_with_at_least_4_pixels_different_by_8_in_one_view"] = (
                int((subset[:, 1] >= 4).sum())
            )
        results[split] = sides
    (OUT / "sightlines.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    run()
