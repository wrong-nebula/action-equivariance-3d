"""Recover a CAD bore from calibrated RGB; audit the removed feature separately from stock."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from shape_transfer import BIN, CAMERAS, ORIGINAL
from shapely.geometry import Polygon

LO = np.array([-0.72, -0.45, 0.18, 0.16])
HI = np.array([0.72, 0.45, 0.48, 0.88])
STEP = np.array([0.24, 0.18, 0.09, 0.22])
START = np.array([0.0, 0.0, 0.24, 0.30])
ANGLES = np.arange(24) * np.pi / 12
RING = np.column_stack((np.cos(ANGLES), np.sin(ANGLES)))


def removed(p):
    x, y, r, d = p
    if abs(d - 0.64) < 0.025:
        d = 0.61 if d < 0.64 else 0.68
    poly = Polygon(r * RING + [x, y])
    return poly, min(0.64, d)


def metrics(p, q):
    a, da = removed(p)
    b, db = removed(q)
    inter = a.intersection(b).area * min(da, db)
    union = a.area * da + b.area * db - inter
    stock = 2.60 * 2.00 * 0.64
    return {
        "bore_iou": inter / union,
        "solid_iou": (stock - union) / (stock - inter),
        "correct_topology": bool((da == 0.64) == (db == 0.64)),
        "center_error": float(np.linalg.norm(p[:2] - q[:2])),
        "radius_error": float(abs(p[2] - q[2])),
        "depth_error": float(abs(da - db)),
    }


def legacy(out):
    import torch
    from eval_4_directions import make_inverse_cad_targets, run_inverse_cad_refiner
    from forma_env import FormaServer
    from scale_trainer import load_checkpoint
    from streams import DEFAULT_ACTION_STATS

    class LoggedServer(FormaServer):
        def step(self, *args, **kwargs):
            state, measures, rgb = super().step(*args, **kwargs)
            self.states.append(state.copy())
            return state, measures, rgb

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    wm, _ = load_checkpoint(ORIGINAL, device)
    mean, std = map(torch.as_tensor, DEFAULT_ACTION_STATS["cad3d"])
    with LoggedServer(BIN) as srv:
        srv.states = []
        targets = make_inverse_cad_targets()
        stats = run_inverse_cad_refiner(
            srv, wm, "cem", targets, 128, mean.float(), std.float(), device
        )
        assert len(srv.states) == 8 * len(targets)
        rows = [
            dict(target=t.tolist(), estimate=p.tolist(), **metrics(p, t))
            for (t, _), p in zip(targets, srv.states[7::8], strict=True)
        ]
    (out / "legacy_cem.json").write_text(
        json.dumps({"stats": stats, "rows": rows}, indent=2) + "\n"
    )


def render(work, states, camera, bare):
    req = [
        {"state": p.tolist(), "camera": camera, "bare": bare, "double_bore": False}
        for p in states
    ]
    path = work / "req.json"
    path.write_text(json.dumps(req))
    subprocess.run([BIN, "vision-panel", path, work], check=True)
    return np.fromfile(work / "rgb.bin", np.uint8).reshape(len(states), 128, 128, 3)


def signature(rgb, background):
    # First two moments of visible material changes supply a search direction
    # even when the proposed and target bores do not overlap in the image.
    weight = np.abs(rgb.astype(np.float32) - background).mean(axis=3) / 255
    xy = np.linspace(-1, 1, 128, dtype=np.float32)
    mass = weight.sum((1, 2)).clip(1e-5)
    cx = weight.sum(1) @ xy / mass
    cy = weight.sum(2) @ xy / mass
    vx = (weight.sum(1) @ (xy * xy) / mass - cx * cx).clip(0)
    vy = (weight.sum(2) @ (xy * xy) / mass - cy * cy).clip(0)
    return np.stack([cx, cy, np.sqrt(vx), np.sqrt(vy)], axis=1)


def calibrate(work, camera, bare):
    # Four known, mutually separated small bores give a clean stock template
    # by a per-pixel median. Reused across all targets under the same camera.
    ps = np.array([[x, y, 0.18, 0.25] for x in (-0.68, 0.68) for y in (-0.4, 0.4)])
    return np.median(render(work, ps, camera, bare), axis=0).astype(np.float32)


def fit(work, target_rgb, camera, bare, background, method, seed, prior=None):
    rng = np.random.default_rng(seed)
    state = START.copy()
    feat = signature(target_rgb[None], background)
    history = []
    for step in range(8):
        scale = [1, 1, 1, 0.75, 0.50, 0.32, 0.19, 0.10][step]
        inc = rng.uniform(-1, 1, size=(24, 4))
        inc[0] = 0  # keep incumbent
        # Axis moves and explicit depth alternatives are shared by both methods.
        inc[1:9] = np.concatenate((np.eye(4), -np.eye(4)))
        ps = np.clip(state + scale * STEP * inc, LO, HI)
        ps[9:11] = state
        ps[9:11, 3] = np.clip([state[3] - 0.22, state[3] + 0.22], LO[3], HI[3])
        if prior is not None:
            ps[11] = state + np.clip(prior - state, -STEP, STEP)
        frames = render(work, ps, camera, bare)
        residual = np.abs(frames.astype(np.float32) - target_rgb) / 255
        loss = residual.mean((1, 2, 3))
        if method == "feature_rgb":
            # Weight geometry location strongly early; refine pixel match at the end.
            loss = loss + (0.09 if step < 4 else 0.025) * np.abs(
                signature(frames, background) - feat
            ).sum(1)
        next_state = ps[loss.argmin()]
        assert np.all(np.abs(next_state - state) <= STEP + 1e-8)
        state = next_state
        history.append(state.tolist())
    return state, history


def target_sets():
    from eval_4_directions import make_inverse_cad_targets

    rng = np.random.default_rng(810341)
    pairs = []
    for i in range(64):
        pos = rng.uniform(LO[:3], HI[:3])
        for d in (rng.uniform(0.18, 0.60), rng.uniform(0.70, 0.86)):
            pairs.append(np.r_[pos, d])
    sets = {
        "original_ten": ([p for p, _ in make_inverse_cad_targets()], False),
        "fresh_reference": (pairs, False),
        "fresh_camera_finish": (pairs, True),
    }
    return sets


def challenge(out):
    sets = target_sets()
    all_rows = []
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        bg = {}
        for split, (parts, shift) in sets.items():
            for i, t in enumerate(parts):
                camera = CAMERAS[(i // 2) % 4] if shift else None
                if camera not in bg:
                    bg[camera] = calibrate(work, camera, shift)
                goal = render(work, [t], camera, shift)[0]
                for method in ("pixel_rgb", "feature_rgb"):
                    state, history = fit(
                        work, goal, camera, shift, bg[camera], method, 90210 + i
                    )
                    all_rows.append(
                        dict(
                            split=split,
                            id=i,
                            model=method,
                            target=t.tolist(),
                            estimate=state.tolist(),
                            history=history,
                            **metrics(state, t),
                        )
                    )
            print(split, len(parts), flush=True)
    (out / "fits.json").write_text(json.dumps(all_rows, separators=(",", ":")) + "\n")
    return all_rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["legacy", "challenge"])
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    {"legacy": legacy, "challenge": challenge}[a.stage](a.out)
