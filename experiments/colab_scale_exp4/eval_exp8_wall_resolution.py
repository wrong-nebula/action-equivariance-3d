"""Compare native and downsampled views with the same frozen Rung 3 student."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from exp8_rung3_adapt_and_repair import (
    LinearProbeBank,
    binary_auroc,
    build_vit_tiny_p8_wm,
    configure_tiny_224,
    extract_vit_pmm_from_224,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument(
        "--pixels",
        type=Path,
        required=True,
        help="Retained real_stl_audit_v2_224/pixels.bin",
    )
    args = parser.parse_args()
    run = args.run_dir
    metrics = json.loads((run / "exp8_rung3_results.json").read_text())
    checks = metrics["showdown"]["models"]["forma_dfm_tiny"]["per_check"]
    device = torch.device("cuda")
    model = build_vit_tiny_p8_wm()
    configure_tiny_224(model)
    ckpt = torch.load(
        run / "checkpoints/forma_dfm_tiny_distilled.pt",
        map_location="cpu",
        weights_only=True,
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval().to(device)
    bank = LinearProbeBank.load(run / "checkpoints/forma_dfm_tiny_probes.npz")

    audit = run / "real_stl_audit_v2_224"
    entries = json.loads((audit / "manifest.json").read_text())["entries"]
    pixels = np.memmap(
        args.pixels, mode="r", dtype=np.uint8, shape=(len(entries), 4, 224, 224, 3)
    )
    states = np.fromfile(audit / "states.bin", dtype=np.float32).reshape(
        len(entries), 18
    )
    labels = states[:, 4] > 0.5
    names = np.array([e["filename"] for e in entries])
    scores = {}
    for px in (224, 128):
        parts = []
        for start in range(0, len(entries), 16):
            batch = pixels[start : start + 16].copy()
            if px == 128:
                inp = (
                    torch.from_numpy(batch)
                    .reshape(-1, 224, 224, 3)
                    .permute(0, 3, 1, 2)
                    .float()
                )
                low = F.interpolate(inp, size=(128, 128), mode="area")
                batch = (
                    low.round()
                    .byte()
                    .permute(0, 2, 3, 1)
                    .numpy()
                    .reshape(-1, 4, 128, 128, 3)
                )
            parts.append(extract_vit_pmm_from_224(model, batch, device, use_fp16=True))
        scores[px] = bank.predict_proba(np.concatenate(parts), "thin_wall")
    report = {}
    for label, mask in {
        "all": np.ones(len(states), dtype=bool),
        "wall_0.6_to_1.0_mm": (states[:, 7] >= 0.6) & (states[:, 7] <= 1.0),
    }.items():
        y = labels[mask]
        report[label] = {
            "configs": int(mask.sum()),
            "meshes": len(set(names[mask])),
            "thin_wall_flags": int(y.sum()),
            "auroc": {
                str(px): round(float(binary_auroc(y, p[mask])), 4)
                for px, p in scores.items()
                if len(np.unique(y)) == 2
            },
        }
    report["reference_224_auroc"] = checks["thin_wall"]["ood_auroc"]
    if abs(report["all"]["auroc"]["224"] - report["reference_224_auroc"]) > 0.005:
        raise ValueError(
            f"Saved probe failed to reproduce the original held-out AUROC: {report}"
        )
    (run / "thin_wall_resolution.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
