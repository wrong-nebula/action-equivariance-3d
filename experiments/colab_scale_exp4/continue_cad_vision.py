"""Extend the Experiment 4 CAD model on a disjoint stream of genuine camera views."""

import argparse
from pathlib import Path

from presets import MODEL_PRESETS
from scale_trainer import train_env_scaled

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bin", type=Path, required=True)
    parser.add_argument("--resume-from-weights", action="store_true")
    args = parser.parse_args()
    train_env_scaled(
        "cad3d",
        MODEL_PRESETS["vit-tiny"],
        args.out,
        init_checkpoint=args.checkpoint,
        resume_from_weights=args.resume_from_weights,
        bin_path=args.bin,
        batch_size=64,
        total_steps=4096,
        drop_ratio=0,
        lr=0.0003,
        muon_lr=0.003,
        sigreg_weight=0.06,
        precision="fp32",
        viewpoint_aug=False,
        varied_cad_views=True,
        seed=4183,
        eval_every=512,
        eval_episodes=64,
    )
