"""Check line-of-sight eligibility and observable RGB differences independently of predictors."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from bore_patch_localizer import _region
from indirect_bore_panel import SPLITS, get_panel, render
from shapely.geometry import Polygon

VIEWS = ("upper", "lower")
ANGLES = np.arange(24) * 2 * np.pi / 24
RING = np.column_stack((np.cos(ANGLES), np.sin(ANGLES)))


def check_rows(seen, split, rows):
    count, _, repeats = SPLITS[split]
    assert len(rows) == 2 * repeats * count
    keys = {}
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        assert a["group"] == b["group"] and a["state"][:3] == b["state"][:3]
        assert 0.18 <= a["state"][3] <= 0.60 and 0.70 <= b["state"][3] <= 0.86
        assert all(a[k] == b[k] for k in a if k != "state")
        key = tuple(a["state"] + b["state"][3:])
        assert keys.setdefault(a["group"], key) == key
        assert all(0 < a[v][1] <= 36.5 for v in VIEWS)
    assert len(keys) == count
    # Split by base geometry (exclude depths, poses, colors and seeds).
    shapes = {x[:3] for x in keys.values()}
    assert len(shapes) == count and seen.isdisjoint(shapes)
    seen.update(shapes)


def geometry(row, view):
    # Project the bottom 24-gon and blind floor onto the near XY face. A
    # non-empty polygon intersection gives the unobstructed set of rays.
    az, el = np.radians(row[view])
    dxdy = np.array([np.cos(az), np.sin(az)]) / np.tan(el)
    radius, depth = row["state"][2:]
    ring = radius * RING
    near = Polygon(ring)
    far = Polygon(ring + 0.64 * dxdy)
    floor = Polygon(ring + depth * dxdy)
    assert near.intersection(far).area == 0
    # Circumscribed disks provide a lower bound on actual polygon separation.
    conservative_gap = 0.64 / np.tan(el) - 2 * radius
    assert conservative_gap > 0.06 and near.distance(far) >= conservative_gap - 1e-9
    return conservative_gap, near.distance(far), near.intersection(floor).area


def render_check(rows, split, out):
    y = np.array([r["state"][3] >= 0.64 for r in rows])
    pairs = rows[::2]
    n = len(pairs)
    diff = np.empty((n, 2, 3), dtype=int)
    geo = np.array([[geometry(r, v) for v in VIEWS] for r in pairs])
    # The opening rule is exactly the existing 'enclosed region found' rule.
    # Its historical second camera faced the underside. Here both see the drilled face.
    rules = np.full((len(rows), 2), False)
    groups = np.array([r["group"] for r in pairs])
    shallow = np.array([r["state"][3] < 0.4 for r in pairs])
    for j, v in enumerate(VIEWS):
        for i in range(0, len(rows), 24):
            chunk = rows[i : i + 24]
            frames = render(None, chunk, v)
            assert (
                frames.shape == (len(chunk), 128, 128, 3) and frames.dtype == np.uint8
            )
            delta = np.max(np.abs(frames[::2].astype(np.int16) - frames[1::2]), axis=-1)
            diff[i // 2 : (i + len(chunk)) // 2, j, :] = np.column_stack(
                ((delta > 0).sum((1, 2)), (delta >= 8).sum((1, 2)), delta.max((1, 2)))
            )
            if split not in ("fit", "validation"):
                rules[i : i + len(chunk), j] = [_region(f)[1] for f in frames]
    visible = (geo[:, :, 2] > 1e-12).any(1)
    identical = (diff[:, :, 0] == 0).all(1)
    strong = (diff[:, :, 1] >= 4).any(1)

    def stats(mask):
        ncase = int(mask.sum())
        if not ncase:
            return {"pairs": 0}
        return {
            "pairs": ncase,
            "visible_floor_any": int((mask & visible).sum()),
            "identical_rgb_both": int((mask & identical).sum()),
            "at_least_four_pixels_delta8": int((mask & strong).sum()),
            "median_max_changed_pixels_per_view": float(
                np.median(diff[mask, :, 0].max(1))
            ),
            "max_changed_pixels_one_view": int(diff[mask, :, 0].max()),
            "max_channel_delta": int(diff[mask, :, 2].max()),
            "byte_equality_accuracy_ceiling": 1 - float(identical[mask].mean()) / 2,
        }

    result = {
        "paired_camera_draws": n,
        "unique_geometries": len(set(groups)),
        "min_conservative_gap": geo[:, :, 0].min(),
        "min_exact_polygon_gap": geo[:, :, 1].min(),
        "open_background_sightlines": 0,
        "groups": {
            "all": stats(np.ones(n, bool)),
            "shallow_blind": stats(shallow),
            "deep_blind": stats(~shallow),
            "floor_geometrically_visible": stats(visible),
            "floor_geometrically_occluded": stats(~visible),
        },
    }
    arrays = {
        "group": groups,
        "state": np.array([r["state"] for r in rows]),
        "camera": np.array([[r[v] for v in VIEWS] for r in pairs]),
        "conservative_and_exact_gap_floor_area": geo,
        "changed_pixels_delta8_count_peak_delta": diff,
    }
    if split not in ("fit", "validation"):
        arrays["opening_calls"] = rules
        result["unenhanced_opening_rule"] = {}
        for j, v in enumerate(VIEWS):
            p = rules[:, j]
            result["unenhanced_opening_rule"][v] = {
                "correct": int((p == y).sum()),
                "parts": len(y),
                "blind_correct": int((~p[~y]).sum()),
                "through_correct": int(p[y].sum()),
            }
    np.savez_compressed(out / f"{split}_audit.npz", **arrays)
    print(split, result["groups"]["all"], flush=True)
    return result


def controls(rows):
    # Fixed stratified sample across every four test-pair positions; nuisance held fixed.
    selected = rows[1::8]
    stats = {}
    for v in VIEWS:
        differences = []
        for i in range(0, len(selected), 24):
            chunk = selected[i : i + 24]
            a, b = [
                render(None, [{**r, "state": [*r["state"][:3], d]} for r in chunk], v)
                for d in (0.71, 0.84)
            ]
            d = np.abs(a.astype(np.int16) - b).max(-1)
            differences.extend(
                np.column_stack(
                    ((d > 0).sum((1, 2)), (d >= 8).sum((1, 2)), d.max((1, 2)))
                ).tolist()
            )
        mat = np.asarray(differences)
        sample = rows[:24]
        perm = np.random.default_rng(2191).permutation(len(sample))
        ordered = render(None, sample, v)
        shuffled = render(None, [sample[i] for i in perm], v)
        assert np.array_equal(ordered, shuffled[np.argsort(perm)])
        stats[v] = {
            "byte_identical_when_batch_shuffled": True,
            "effective_through_depth_cases": len(mat),
            "effective_through_depth_exact_rgb_ties": int((mat[:, 0] == 0).sum()),
            "max_changed_pixels": int(mat[:, 0].max()),
            "max_delta8_pixels": int(mat[:, 1].max()),
            "max_channel_delta": int(mat[:, 2].max()),
        }
    return stats


def floor_resolution(result, out):
    # Convert the visible floor polygon's XY area to continuous projected pixel
    # area using the native orthographic camera. This is not a pixel count.
    for split, findings in result["splits"].items():
        with np.load(out / f"{split}_audit.npz") as cache:
            cam = np.radians(cache["camera"])
            az, el = cam[..., 0], cam[..., 1]
            right = np.stack((np.sin(az), -np.cos(az), np.zeros_like(az)), axis=-1)
            fwd = np.stack(
                (np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), -np.sin(el)), axis=-1
            )
            up = np.cross(right, fwd)
            half = np.array([1.65, 1.35, 0.55])
            scale = 0.92 * 128 / (2 * np.maximum(abs(right) @ half, abs(up) @ half))
            area = (
                cache["conservative_and_exact_gap_floor_area"][:, :, 2]
                * np.sin(el)
                * scale**2
            ).max(axis=1)
            shallow = cache["state"][::2, 3] < 0.4
            for key, take in (
                ("all", np.ones(len(area), bool)),
                ("shallow_blind", shallow),
                ("deep_blind", ~shallow),
            ):
                findings["groups"][key]["visible_floor_at_least_one_projected_px2"] = (
                    int((area[take] >= 1).sum())
                )
                findings["groups"][key]["visible_floor_at_least_four_projected_px2"] = (
                    int((area[take] >= 4).sum())
                )


def illustrate(out):
    import matplotlib.pyplot as plt

    rows = get_panel("confirmation")
    with np.load(out / "confirmation_audit.npz") as audit:
        d = audit["changed_pixels_delta8_count_peak_delta"].copy()
        floor = audit["conservative_and_exact_gap_floor_area"][:, :, 2].copy()
        shallow = audit["state"][::2, 3] < 0.4
    # Pick the first shallow group with a measurable floor signal and first deep
    # group with no remaining ray to a floor and identical observations.
    ids = (
        np.flatnonzero(shallow & (floor.max(1) > 0) & (d[:, :, 1].max(1) >= 4))[0],
        np.flatnonzero(~shallow & (floor.max(1) == 0) & (d[:, :, 0].max(1) == 0))[0],
    )
    fig, axes = plt.subplots(2, 3, figsize=(7.8, 5.1), layout="constrained")
    for row, i in enumerate(ids):
        j = int(d[i, :, 1].argmax())
        blind, through = render(None, rows[2 * i : 2 * i + 2], VIEWS[j])
        delta = np.max(np.abs(through.astype(np.int16) - blind), axis=2)
        for col, img in enumerate((blind, through, delta)):
            ax = axes[row, col]
            if col == 2:
                ax.imshow(img, cmap="inferno", vmin=0, vmax=max(1, int(delta.max())))
            else:
                ax.imshow(img)
            ax.set(xticks=[], yticks=[])
            if row == 0:
                ax.set_title(("Blind", "Through", "RGB difference")[col])
            for spine in ax.spines.values():
                spine.set_visible(False)
        axes[row, 0].set_ylabel(("Visible blind floor", "Occluded blind floor")[row])
    fig.suptitle("Two pairs with no clear ray through the stock", fontweight="bold")
    fig.supxlabel(
        "Difference brightness shows the maximum channel change at each pixel, scaled within each row.",
        fontsize=9,
    )
    fig.savefig(out / "pair_visibility.png", dpi=150)
    plt.close(fig)


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    seen = set()
    res = {}
    for split in SPLITS:
        rows = get_panel(split)
        check_rows(seen, split, rows)
        res[split] = render_check(rows, split, out)
        res[split]["row_sha256"] = hashlib.sha256(
            json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
    result = {
        "native_rgb_shape": [128, 128, 3],
        "splits": res,
        "through_depth_and_order_controls": controls(get_panel("confirmation")),
    }
    floor_resolution(result, out)
    illustrate(out)
    (out / "validation.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
