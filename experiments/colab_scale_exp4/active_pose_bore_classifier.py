"""Select a second world camera using the first image of a tilted plate."""
import argparse

import numpy as np
import torch
from scipy.ndimage import map_coordinates

import active_bore_classifier as study
import active_pose_bore_panel as panel
from indirect_bore_classifier import grayscale
from streams import normalize_clip_tensor

OUT = study.ROOT / "results/exp4_active_pose_bores"
Y, X = np.indices((128, 128))
CROP = (np.arange(128) - 63.5) * (40.0 / 128.0)


def magnify(observed, stock):
    difference = np.max(np.abs(observed.astype(np.int16) - stock.astype(np.int16)), axis=3)
    normalized = grayscale(observed)[..., 0]
    zoom = np.empty_like(normalized)
    for i, (frame, delta) in enumerate(zip(normalized, difference, strict=True)):
        weights = np.clip(delta - 3, 0, 24).astype(float)
        mass = weights.sum()
        y = np.sum(weights * Y) / mass if mass else 63.5
        x = np.sum(weights * X) / mass if mass else 63.5
        coords = np.meshgrid(y + CROP, x + CROP, indexing="ij")
        zoom[i] = map_coordinates(frame, coords, order=1, mode="nearest")
    return np.repeat(zoom[..., None], 3, axis=3)


def captures(work, rows, view):
    obs = panel.render(work, rows, view)
    if view == "first":
        return grayscale(obs)
    return magnify(obs, panel.render_stock(work, rows, view))


def to_tensor(rgb, device):
    return normalize_clip_tensor(torch.from_numpy(rgb).to(device).permute(0, 3, 1, 2).float() / 255)


def run(device):
    torch.set_num_threads(2)
    rows = {s: panel.get_panel(s) for s in panel.SPLITS}
    study.check_rows(rows, panel.SPLITS)
    nets, digest = study.get_nets(study.CKPT, device)
    matrices = study.projection(rows["fit"], nets, device, render_fn=captures, tensor_fn=to_tensor)
    def area(blind_rows, k):
        return np.array([panel.floor_area(r, k) for r in blind_rows])
    # fit_policy normalizes each row by its range, with a numerical floor of one.
    # Use square millipart-units so every nonzero area range exceeds that floor.
    def teacher(blind_rows, k):
        return 1_000_000 * area(blind_rows, k)
    first, desc, heads, params, policies, fixed, info = study.prepare(
        OUT, rows, nets, matrices, device, render_fn=captures, tensor_fn=to_tensor, teacher_utility=teacher)
    decisions = study.commit(OUT, rows, desc, policies, fixed, secondary=False)
    result = {"checkpoint_sha256": digest, "selection": info, "heads": params, "panels": {}}
    for split in ("reconstruction", "test", "confirmation"):
        result["panels"][split] = study.assess(
            OUT, split, rows[split], decisions[split], first[split], nets, matrices, heads,
            params, device, render_fn=captures, tensor_fn=to_tensor)
    study.dump(OUT / "scores.json", result)
    study.verify(OUT, panel_source=panel.get_panel)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="mps")
    run(torch.device(parser.parse_args().device))
