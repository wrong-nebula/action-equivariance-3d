"""Learn visual evidence from all native patches using only part-level labels."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from confirm_breakthrough import set_threshold
from patch_bore_panel import SPLITS, get_panel
from presets import MODEL_PRESETS
from scale_trainer import build_scaled_world_model, load_checkpoint
from streams import normalize_clip_tensor
from torch import nn
from two_view_panel import render

ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / "results/exp4_shape_vision/cad3d_extended.pt"


@torch.inference_mode()
def tokens(encoder, rows, view, device, capture=render):
    images = capture(None, rows, view)
    x = torch.from_numpy(images).to(device).permute(0, 3, 1, 2).float() / 255.0
    z = encoder(normalize_clip_tensor(x), return_tokens="patches")
    assert z.shape[1:] == (64, 192)
    return z - z.mean(1, keepdim=True)


def projection(encoder, fit, device, capture=render):
    indices = np.random.default_rng(1442).choice(len(fit), 128, replace=False)
    sample = [fit[i] for i in indices]
    sets = [
        tokens(encoder, sample[i : i + 16], v, device, capture).cpu().numpy()
        for v in ("upper", "lower")
        for i in range(0, len(sample), 16)
    ]
    points = np.concatenate(sets).astype(float).reshape(-1, 192)
    values, vectors = np.linalg.eigh(points.T @ points / len(points))
    selected = vectors[:, -48:] / np.sqrt(values[-48:].clip(1e-6))
    return torch.as_tensor(selected, dtype=torch.float32, device=device)


def features(encoder, rows, matrix, device, capture=render):
    output = np.empty((len(rows), 2, 64, 48), np.float16)
    for i in range(0, len(rows), 24):
        for j, v in enumerate(("upper", "lower")):
            z = tokens(encoder, rows[i : i + 24], v, device, capture) @ matrix
            output[i : i + len(z), j] = z.cpu().numpy()
    return torch.from_numpy(output)


class PartHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(nn.Linear(48, 32), nn.GELU())
        self.score = nn.Linear(128, 1)

    def forward(self, x):
        h = self.local(x.float())
        pooled = torch.cat([h.amax(2), h.mean(2)], dim=2)
        return self.score(pooled.flatten(1)).squeeze(1)


@torch.no_grad()
def logits(model, x):
    return torch.cat([model(batch) for batch in x.split(64)]).numpy()


def fit_head(x, truth):
    torch.manual_seed(9773)
    head = PartHead()
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.002, weight_decay=0.001)
    y = torch.from_numpy(truth["fit"].astype(np.float32))
    best_count = -1
    for epoch in range(1, 31):
        for indices in torch.randperm(len(y)).split(64):
            optimizer.zero_grad()
            loss = nn.functional.binary_cross_entropy_with_logits(
                head(x["fit"][indices]), y[indices]
            )
            loss.backward()
            optimizer.step()
        if epoch in {5, 10, 20, 30}:
            score = logits(head, x["validation"])
            threshold = set_threshold(score, truth["validation"])
            count = int(((score >= threshold) == truth["validation"]).sum())
            if count > best_count:
                best_count = count
                choice = {
                    "epoch": epoch,
                    "threshold": float(threshold),
                    "validation_correct": count,
                }
                state = {k: v.detach().clone() for k, v in head.state_dict().items()}
    head.load_state_dict(state)
    return head, choice


def run(out, device, panel_source=get_panel, capture=render):
    rows = {s: panel_source(s) for s in SPLITS}
    truth = {
        s: np.asarray([r["state"][3] >= 0.64 for r in rs]) for s, rs in rows.items()
    }
    calls, scores = {}, {}
    for name in ("trained", "random"):
        net = (
            load_checkpoint(CKPT, device)[0]
            if name == "trained"
            else build_scaled_world_model(4, MODEL_PRESETS["vit-tiny"], seed=99).to(
                device
            )
        )
        encoder = net.eval().encoder
        proj = projection(encoder, rows["fit"], device, capture)
        x = {s: features(encoder, rs, proj, device, capture) for s, rs in rows.items()}
        print("Extracted", name, flush=True)
        head, choice = fit_head(x, truth)
        scores[name] = {"selection": choice}
        for s in ("test", "confirmation", "reconstruction"):
            z = logits(head, x[s])
            pred = z >= choice["threshold"]
            correct = pred == truth[s]
            scores[name][s] = {
                "correct": int(correct.sum()),
                "blind_correct": int(correct[~truth[s]].sum()),
                "through_correct": int(correct[truth[s]].sum()),
            }
            calls.setdefault(s, {})[name] = pred
            np.save(out / f"{s}_{name}_logits.npy", z)
        del x, net, encoder
    for s, heads in calls.items():
        records = [
            {
                "state": r["state"],
                "group": r["group"],
                **{name: bool(q[i]) for name, q in heads.items()},
            }
            for i, r in enumerate(rows[s])
        ]
        (out / f"{s}_calls.json").write_text(
            json.dumps(records, separators=(",", ":")) + "\n"
        )
    (out / "scores.json").write_text(json.dumps(scores, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "results/exp4_bore_mil")
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    run(a.out, a.device)
