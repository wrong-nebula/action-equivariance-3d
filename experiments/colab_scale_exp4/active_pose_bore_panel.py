"""World-fixed cameras observing a rigidly tilted, textured single-bore plate."""

from functools import lru_cache

import numpy as np
from shapely.geometry import Polygon
from two_view_panel import render as native_render
from two_view_panel import render_stock as native_stock

SPLITS = {
    "fit": (128, 5311021, 2),
    "validation": (64, 5311039, 1),
    "test": (128, 5311057, 1),
    "confirmation": (128, 5311071, 1),
    "reconstruction": (32, 5311093, 1),
}
ACTION_OFFSETS = (45, 135, 225, 315)
RIGS = {
    "test": ((24, 14.5, 31), (117, 15.5, 32), (201, 16, 32.5), (297, 15, 31.5)),
    "confirmation": ((47, 15.5, 32.5), (139, 14, 31.5), (222, 15, 32), (325, 16, 31)),
    "reconstruction": (
        (58, 15, 32),
        (150, 15.5, 31.5),
        (237, 16, 31),
        (339, 14.5, 32.5),
    ),
}
COLORS = {
    "test": (
        (0.40, 0.53, 0.67),
        (0.71, 0.52, 0.41),
        (0.46, 0.68, 0.59),
        (0.65, 0.58, 0.70),
    ),
    "confirmation": (
        (0.42, 0.44, 0.57),
        (0.72, 0.57, 0.45),
        (0.45, 0.65, 0.68),
        (0.62, 0.68, 0.53),
    ),
    "reconstruction": (
        (0.48, 0.52, 0.63),
        (0.72, 0.54, 0.42),
        (0.47, 0.66, 0.55),
        (0.66, 0.55, 0.69),
    ),
}
NATIVE_HALF = np.array([1.65, 1.35, 0.55])
WORLD_HALF = np.array([1.65, 1.35, 0.78])
GY, GX = np.indices((128, 128), dtype=np.float64)
GRID = np.stack(((GX - 63.5).ravel(), (GY - 63.5).ravel()))
ANGLE = np.arange(24) * np.pi / 12
RING = np.column_stack((np.cos(ANGLE), np.sin(ANGLE)))


def camera(row, view):
    if view == "first":
        return row["first"]
    if isinstance(view, (int, np.integer)) and 0 <= view < 4:
        return row["actions"][view]
    raise ValueError(f"Unknown view {view!r}")


def _rotation(pose):
    az, tilt = np.radians(pose)
    u = np.array([np.cos(az), np.sin(az), 0.0])
    cross = np.array([[0, 0, u[1]], [0, 0, -u[0]], [-u[1], u[0], 0]])
    return (
        np.cos(tilt) * np.eye(3)
        + (1 - np.cos(tilt)) * np.outer(u, u)
        + np.sin(tilt) * cross
    )


def _direction(cam):
    az, el = np.radians(cam)
    return np.array([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), -np.sin(el)])


def _screen(direction):
    r = np.cross(direction, [0, 0, 1])
    r /= np.linalg.norm(r)
    return np.stack((r, -np.cross(r, direction)))


def _scale(screen, half):
    return 0.92 * 128 / (2 * (abs(screen) @ half).max())


def local_direction(row, view):
    """Renderer and geometry auditor only. Policies use camera(), in world coordinates."""
    return _rotation(row["_pose"]).T @ _direction(camera(row, view))


def geometry(row, view):
    """Independent polygon measurements. Floor area is defined for a blind row."""
    d = local_direction(row, view)
    if d[2] >= 0:
        raise ValueError("Camera must see the drilled side")
    radius, depth = row["state"][2:]
    ray = d[:2] / (-d[2])
    ring = radius * RING
    main = Polygon(ring)
    far = Polygon(ring + 0.64 * ray)
    floor = Polygon(ring + depth * ray)
    return {
        "floor_area": float(main.intersection(floor).area) if depth < 0.64 else 0.0,
        "floor_gap": float(main.distance(floor)) if depth < 0.64 else 0.0,
        "exit_area": float(main.intersection(far).area),
        "exit_gap": float(main.distance(far)),
        "local_elevation": float(np.degrees(np.arcsin(-d[2]))),
    }


def floor_area(row, view):
    """Privileged fit/audit visibility in square CAD units. Through rows have zero floor area."""
    return geometry(row, view)["floor_area"]


def floor_areas(rows):
    """One row per supplied part, columns in action order; use blind rows for group teachers."""
    return np.array([[floor_area(r, j) for j in range(4)] for r in rows])


@lru_cache(maxsize=24)
def _warp(pose, angle):
    rot = _rotation(pose)
    world = _direction(angle)
    local = rot.T @ world
    bs, bt = _screen(local), _screen(world)
    matrix = _scale(bs, NATIVE_HALF) / _scale(bt, WORLD_HALF) * (bs @ rot.T @ bt.T)
    xy = 63.5 + matrix @ GRID
    ix = np.floor(xy).astype(np.int32)
    dx, dy = (xy - ix).astype(np.float32)
    samples = []
    for oy, wy in ((0, 1 - dy), (1, dy)):
        for ox, wx in ((0, 1 - dx), (1, dx)):
            xx, yy = ix[0] + ox, ix[1] + oy
            inside = (xx >= 0) & (xx < 128) & (yy >= 0) & (yy < 128)
            samples.append(
                ((yy.clip(0, 127) * 128 + xx.clip(0, 127)), wx * wy * inside)
            )
    return samples


def _world_image(native, pose, angle):
    # Bilinear resampling only applies to material-covered source samples.
    # The studio backdrop remains fixed in output screen coordinates, so roll
    # cannot be read from an artificial tilted or rotated background gradient.
    opacity = (native != native[:, :1]).any(axis=2).ravel()
    source = native.reshape(-1, 3)
    backdrop = (
        np.broadcast_to(native[:, :1], native.shape).reshape(-1, 3).astype(np.float32)
    )
    result = backdrop.copy()
    for indices, weights in _warp(tuple(pose), tuple(angle)):
        result += (weights * opacity[indices])[:, None] * (source[indices] - backdrop)
    return result.round().clip(0, 255).astype(np.uint8).reshape(128, 128, 3)


def _render(work, rows, view, stock):
    native = []
    for row in rows:
        rot = _rotation(row["_pose"])
        local = rot.T @ _direction(camera(row, view))
        angles = np.degrees([np.arctan2(local[1], local[0]), np.arcsin(-local[2])])
        light = rot.T @ np.array(row["appearance"]["light"])
        native.append(
            {
                **row,
                "upper": angles.tolist(),
                "appearance": {**row["appearance"], "light": light.tolist()},
            }
        )
    images = (native_stock if stock else native_render)(work, native, "upper")
    return np.stack(
        [
            _world_image(image, row["_pose"], camera(row, view))
            for row, image in zip(rows, images, strict=True)
        ]
    )


def render(work, rows, view):
    return _render(work, rows, view, False)


def render_stock(work, rows, view):
    return _render(work, rows, view, True)


def get_panel(split):
    count, seed, repeats = SPLITS[split]
    rng = np.random.default_rng(seed)
    codes = rng.permutation(count)
    groups = []
    sectors = rng.permutation(np.arange(count) % 4)
    for code, sector in zip(codes, sectors, strict=True):
        cell = int(code) % 64
        rig, rem = divmod(cell, 16)
        color, tex = divmod(rem, 4)
        x, y, r = rng.uniform([-0.69, -0.42, 0.24], [0.69, 0.42, 0.284])
        # Every first effective elevation is below this floor threshold. The
        # second ring straddles it after rotation; the far rim stays occluded.
        d = 2 * r * np.tan(np.radians(rng.uniform(32.8, 36.4)))
        groups.append((rig, color, tex, sector, [x, y, r], d, rng.uniform(0.70, 0.86)))
    rows = []
    for repeat in range(repeats):
        for g, (rig, col, tex, sector, state, blind, through) in enumerate(groups):
            if split in ("fit", "validation"):
                az, el, later = rng.uniform([0, 14, 31], [360, 16, 32.5])
                finish = rng.uniform(0.32, 0.81, 3).tolist()
            else:
                az, el, later = RIGS[split][rig]
                finish = list(COLORS[split][col])
            el = 16.0 + 0.6 * (el - 14.0)
            tilt = rng.uniform(12.0, 14.5)
            # The orientation of the hidden physical tilt varies independently
            # of labels in a matched pair. Jitter prevents four exact templates.
            axis = (az + 90 * ((sector + repeat) % 4) + rng.uniform(-34, 34)) % 360
            light_az = rng.uniform(0, 2 * np.pi)
            z = rng.uniform(-0.55, 0.55)
            xy = np.sqrt(1 - z * z)
            ap = {
                "texture": (tex + repeat) % 4,
                "seed": 690000000
                + list(SPLITS).index(split) * 100000
                + 1000 * repeat
                + g,
                "scale": rng.uniform(0.65, 1.6),
                "strength": rng.uniform(0.16, 0.48),
                "light": [xy * np.cos(light_az), xy * np.sin(light_az), z],
                "ambient": rng.uniform(0.28, 0.65),
            }
            actions = [[(az + a) % 360, later] for a in ACTION_OFFSETS]
            for d in (blind, through):
                rows.append(
                    {
                        "group": g,
                        "state": [*state, d],
                        "first": [az, el],
                        "actions": actions,
                        "finish": finish,
                        "appearance": ap,
                        "_pose": [axis, tilt],
                    }
                )
    return rows
