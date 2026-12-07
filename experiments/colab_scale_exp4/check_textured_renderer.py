"""Independent paired controls for the native world-space material and light renderer."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.ndimage import map_coordinates
from shape_transfer import BIN

LEGACY = {
    "bore": "58fbcbd7bdb14f2bc83306fc40125f97310aa0a107e2ab42abfb75248611e707",
    "stock": "fe5bd3efc7d5c801eb103dcee1f5bcc3d4b21e2779ffa2fd19cdf84446bedc82",
}
TEXTURES = ("Brushed", "Mottled", "Banded", "Crosshatched")


def render(rows, stock=False):
    args = [str(BIN), "vision-rgb"] + (["--stock"] if stock else [])
    raw = subprocess.check_output(args, input=json.dumps(rows).encode())
    return np.frombuffer(raw, dtype=np.uint8).reshape(-1, 128, 128, 3)


def project_samples(xyz, camera):
    az, el = np.radians(camera)
    fwd = np.array([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), -np.sin(el)])
    right = np.cross(fwd, [0, 0, 1])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    half = np.array([1.65, 1.35, 0.55])
    scale = 0.92 * 128 / (2 * max(abs(right) @ half, abs(up) @ half))
    # Index zero corresponds to the 0.5-pixel raster sample.
    return np.stack((63.5 - (xyz @ up) * scale, 63.5 + (xyz @ right) * scale))


def foreground(px):
    return np.any(px != px[:, :, :1, :], axis=-1)


def compare(a, b, fg):
    d = np.abs(np.int16(a) - np.int16(b))
    return {
        "changed_foreground_fraction": np.any(d[fg] != 0, axis=-1).mean(),
        "mean_absolute_channel_difference": d[fg].mean(),
    }


def gallery(out, frames, relit):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, len(TEXTURES), figsize=(8.0, 4.5), layout="constrained")
    for t, label in enumerate(TEXTURES):
        for row, image in enumerate((frames[t], relit[t])):
            ax = axes[row, t]
            ax.imshow(image)
            ax.set(xticks=[], yticks=[])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if row == 0:
                ax.set_title(label)
            if t == 0:
                ax.set_ylabel("Light from above" if row == 0 else "Light from below")
    fig.suptitle("Four world-space finishes on the same blind bore", fontweight="bold")
    fig.savefig(out / "appearance_controls.png", dpi=150)
    plt.close(fig)


def run(out):
    rows = [
        {
            "state": [0.37, -0.24, 0.32, d],
            "camera": [125, e],
            "finish": [0.7, 0.55, 0.41],
        }
        for d in (0.32, 0.8)
        for e in (48, -36, 74)
    ]
    ap = {
        "texture": 1,
        "seed": 101,
        "scale": 1.2,
        "strength": 0.35,
        "ambient": 0.41,
        "light": [0, 0, 1],
    }
    painted = [{**r, "appearance": ap} for r in rows]
    digest = {}
    silhouette = {}
    for kind in ("bore", "stock"):
        old = render(rows, stock=kind == "stock")
        digest[kind] = hashlib.sha256(old.tobytes()).hexdigest()
        assert digest[kind] == LEGACY[kind]
        new = render(painted, stock=kind == "stock")
        np.testing.assert_array_equal(new, render(painted, stock=kind == "stock"))
        fg_old, fg_new = foreground(old), foreground(new)
        assert np.all(fg_new.sum((1, 2)) > 0)
        silhouette[kind] = (
            (fg_old & fg_new).sum((1, 2)) / (fg_old | fg_new).sum((1, 2))
        ).tolist()
        assert min(silhouette[kind]) > 0.90
    variants = [{**rows[0], "appearance": {**ap, "texture": t}} for t in range(4)]
    frames = render(variants)
    relit = render(
        [
            {**r, "appearance": {**r["appearance"], "light": [0, 0, -1]}}
            for r in variants
        ]
    )
    reseeded = render(
        [{**r, "appearance": {**r["appearance"], "seed": 202}} for r in variants]
    )
    untextured = render(
        [
            {
                **r,
                "appearance": {
                    **r["appearance"],
                    "strength": 0.0,
                    "seed": 340 + i,
                    "scale": 1.5,
                },
            }
            for i, r in enumerate(variants)
        ]
    )
    np.testing.assert_array_equal(untextured, np.repeat(untextured[:1], 4, axis=0))
    flat_relit = render(
        [{**variants[0], "appearance": {**ap, "strength": 0.0, "light": [0, 0, -1]}}]
    )[0]
    flat_light_only = compare(untextured[0], flat_relit, foreground(untextured[:1])[0])
    assert flat_light_only["mean_absolute_channel_difference"] > 1
    masks = foreground(frames)
    for alternative in (relit, reseeded):
        np.testing.assert_array_equal(foreground(alternative), masks)
    texture_controls = {}
    for t, name in enumerate(TEXTURES):
        ctrl = {
            key: compare(frames[t], other[t], masks[t])
            for key, other in (("light_only", relit), ("seed_only", reseeded))
        }
        assert all(v["mean_absolute_channel_difference"] > 1 for v in ctrl.values())
        texture_controls[name] = ctrl
    # Same world points observed from two different upper cameras on uncut stock.
    rng = np.random.default_rng(27051)
    xyz = np.column_stack(
        (rng.uniform(-0.75, 0.75, 512), rng.uniform(-0.5, 0.5, 512), np.full(512, 0.32))
    )
    cams = ([17, 61], [213, 51])
    correlations = {}
    for t, name in enumerate(TEXTURES):
        sampled = []
        for cam in cams:
            img = render([{**variants[t], "camera": cam}], stock=True)[0]
            sampled.append(
                map_coordinates(
                    img[..., 0].astype(float), project_samples(xyz, cam), order=1
                )
            )
        correlations[name] = {
            "same_world_point": np.corrcoef(sampled)[0, 1],
            "permuted_world_points": np.corrcoef(
                sampled[0], rng.permutation(sampled[1])
            )[0, 1],
        }
        assert correlations[name]["same_world_point"] > 0.75
    candidate_rows = []
    for i in range(192):
        candidate_rows.append(
            {
                **variants[i % 4],
                "state": [
                    rng.uniform(-0.65, 0.65),
                    rng.uniform(-0.43, 0.43),
                    rng.uniform(0.18, 0.48),
                    rng.uniform(0.18, 0.85),
                ],
            }
        )
    times = []
    for _ in range(3):
        start = perf_counter()
        assert len(render(candidate_rows)) == 192
        times.append(perf_counter() - start)
    out.mkdir(exist_ok=True, parents=True)
    gallery(out, frames, relit)
    summary = {
        "legacy_prechange_sha256_verified": digest,
        "repeat_batch_byte_identical": True,
        "zero_strength_pattern_and_seed_byte_identical": True,
        "zero_strength_light_only": flat_light_only,
        "legacy_textured_silhouette_iou": silhouette,
        "isolated_appearance_changes": texture_controls,
        "world_point_correlations": correlations,
        "batch_192_wall_seconds": times,
    }
    (out / "checks.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    run(parser.parse_args().out)
