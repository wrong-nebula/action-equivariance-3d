"""Localize enclosed shading changes on a nominally flat plate using one RGB image."""

import numpy as np
from scipy import ndimage

STRUCTURE = ndimage.generate_binary_structure(2, 1)


def _largest(mask):
    labels, count = ndimage.label(mask, STRUCTURE)
    if count == 0:
        return mask
    areas = np.bincount(labels.ravel())
    areas[0] = 0
    return labels == np.argmax(areas)


def _region(frame):
    px = frame.astype(np.int16)
    # The clear outer image columns reveal the studio gradient at each row.
    background = (px[:, :1, :] + px[:, -1:, :]) // 2
    fg = np.max(np.abs(px - background), axis=2) >= 6
    if not fg.any():
        return np.ones(fg.shape, dtype=bool), False
    rgb32 = frame.astype(np.int32)
    keys = (rgb32[..., 0] << 16) | (rgb32[..., 1] << 8) | rgb32[..., 2]
    colors, counts = np.unique(keys[fg], return_counts=True)
    # Look for a plate face with a broad, uniform interior. Exclude pocket
    # walls and outlines by retaining the connected exterior face by area.
    dominant = colors[np.argmax(counts)]
    color = np.array([dominant >> 16, (dominant >> 8) & 255, dominant & 255])
    face = _largest(fg & (np.max(np.abs(px - color), axis=2) <= 4))
    envelope = ndimage.binary_fill_holes(face, STRUCTURE)
    pocket = _largest(envelope & ~face)
    if pocket.sum() >= 12:
        ys, xs = np.nonzero(pocket)
        if min(np.ptp(ys), np.ptp(xs)) >= 2:
            return pocket, True
    return envelope, False


def _weights(mask):
    cells = mask.reshape(8, 16, 8, 16).sum((1, 3)).astype(np.float32)
    return cells / cells.sum()


def patch_weights(rgb):
    """Return normalized native 8×8 token weights per uint8 128×128 RGB image.

    Accepts a batch (B,H,W,3) or one frame (H,W,3). In the absence of a
    resolved pocket, distribute attention across the broad visible face.
    """
    rgb = np.asarray(rgb)
    single = rgb.ndim == 3
    if single:
        rgb = rgb[None]
    if rgb.dtype != np.uint8 or rgb.ndim != 4 or rgb.shape[1:] != (128, 128, 3):
        raise ValueError("Expected uint8 RGB images of size 128 × 128")
    result = np.empty((len(rgb), 8, 8), dtype=np.float32)
    for i, frame in enumerate(rgb):
        result[i] = _weights(_region(frame)[0])
    return result[0] if single else result
