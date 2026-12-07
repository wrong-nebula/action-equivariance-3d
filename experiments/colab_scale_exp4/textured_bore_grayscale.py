"""Image-only grayscale ablation using all native patches and a matched downstream head."""

from pathlib import Path

import numpy as np
import torch
from bore_patch_mil import run
from scipy.ndimage import gaussian_filter
from textured_bore_panel import get_panel, render


def grayscale_capture(work, rows, view):
    rgb = render(work, rows, view)
    pix = rgb.astype(np.float32)
    bg = (pix[:, :, :1] + pix[:, :, -1:]) * 0.5
    fg = np.max(np.abs(pix - bg), axis=3) > 8
    luminance = np.einsum(
        "bhwc,c->bhw", pix, np.array([0.299, 0.587, 0.114], dtype=np.float32)
    )
    filtered = gaussian_filter(luminance, sigma=(0, 1.25, 1.25))
    output = np.empty_like(rgb)
    for i, frame in enumerate(filtered):
        mask = fg[i]
        if mask.any():
            lo, hi = np.quantile(frame[mask], [0.05, 0.95])
            value = np.clip(35 + 172 * (frame - lo) / max(hi - lo, 5), 0, 255)
            gray = np.where(mask, value, 234).round().astype(np.uint8)
        else:
            gray = np.full_like(frame, 234, dtype=np.uint8)
        output[i] = gray[:, :, None]
    return output


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "results/exp4_textured_grayscale"
    out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    run(out, "cpu", get_panel, grayscale_capture)
