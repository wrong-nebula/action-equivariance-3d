"""Add sibling ranking during training while keeping the individual inference task fixed."""

import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from bore_patch_mil import PartHead, logits
from confirm_breakthrough import set_threshold

OUT = Path(__file__).resolve().parents[1] / "results/indirect_bore_followup"


def run_one(name, x, rows, truth):
    for split, items in rows.items():
        for left, right in zip(items[::2], items[1::2], strict=True):
            assert left["group"] == right["group"]
            assert left["state"][:3] == right["state"][:3]
            assert left["state"][3] < 0.64 <= right["state"][3]
    torch.manual_seed(9773)
    head = PartHead()
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.002, weight_decay=0.001)
    y = torch.as_tensor(truth["fit"], dtype=torch.float32)
    best_count = -1
    for epoch in range(1, 31):
        for groups in torch.randperm(len(y) // 2).split(32):
            indices = torch.stack((2 * groups, 2 * groups + 1), dim=1).flatten()
            scores = head(x["fit"][indices])
            individual = F.binary_cross_entropy_with_logits(scores, y[indices])
            rank = F.softplus(scores[::2] - scores[1::2]).mean()
            optimizer.zero_grad()
            ((individual + rank) * 0.5).backward()
            optimizer.step()
        if epoch in (5, 10, 20, 30):
            scores = logits(head, x["validation"])
            threshold = set_threshold(scores, truth["validation"])
            count = int(((scores >= threshold) == truth["validation"]).sum())
            if count > best_count:
                best_count = count
                choice = dict(epoch=epoch, threshold=float(threshold), validation_correct=count)
                state = {k: v.detach().clone() for k, v in head.state_dict().items()}
    head.load_state_dict(state)
    OUT.mkdir(exist_ok=True, parents=True)
    for split in ("test", "confirmation", "reconstruction"):
        outcomes = logits(head, x[split])
        np.savez(OUT / f"rank_{name}_{split}.npz", logits=outcomes,
                 state=np.array([r["state"] for r in rows[split]]),
                 threshold=choice["threshold"])
    (OUT / f"rank_{name}_selection.json").write_text(json.dumps(choice, indent=2) + "\n")
