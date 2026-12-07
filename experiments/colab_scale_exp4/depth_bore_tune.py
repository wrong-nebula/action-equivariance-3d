"""Tune a matched ViT block on individual bore depths, with a binary-only control."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from active_bore_classifier import get_nets
from bore_patch_mil import CKPT, ROOT
from confirm_breakthrough import set_threshold
from depth_bore_panel import get_panel
from streams import normalize_clip_tensor

OUT = ROOT / "results/exp4_depth_tuned"
EVAL = ("reconstruction", "test", "confirmation")


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    temp.replace(path)


def tensor(rgb, device):
    return normalize_clip_tensor(torch.from_numpy(rgb).to(device).permute(0, 3, 1, 2).float() / 255)


@torch.no_grad()
def prefix(encoder, x):
    patches = encoder.patch_embed(x).flatten(2).transpose(1, 2) + encoder.pos_embed[:, 1:]
    cls = (encoder.cls_token + encoder.pos_embed[:, :1]).expand(len(x), -1, -1)
    z = torch.cat([cls, patches], dim=1)
    for block in encoder.blocks[:-1]:
        z = block(z)
    return z


@torch.no_grad()
def prepare(encoder, all_rows, device):
    from depth_bore_classifier import capture
    arrays, digests = {}, {}
    for split, rows in all_rows.items():
        out = torch.empty((len(rows), 2, 65, 192), dtype=torch.float16)
        hasher = hashlib.sha256()
        for start in range(0, len(rows), 32):
            batch = rows[start:start + 32]
            for vi, view in enumerate(("first", "second")):
                rgb = np.ascontiguousarray(capture(None, batch, view))
                hasher.update(rgb)
                x = tensor(rgb, device)
                z = prefix(encoder, x)
                if split == "fit" and start == 0:
                    reconstructed = encoder.norm(encoder.blocks[-1](z))
                    torch.testing.assert_close(reconstructed, encoder(x, return_tokens="all"))
                out[start:start + len(batch), vi] = z.cpu().half()
        digests[split] = hasher.hexdigest()
        arrays[split] = out
        print(split, "prefix ready", flush=True)
    return arrays, digests


class DepthReadout(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.block = copy.deepcopy(encoder.blocks[-1])
        self.norm = copy.deepcopy(encoder.norm)
        self.patch = nn.Sequential(nn.Linear(192, 32), nn.GELU())
        self.head = nn.Sequential(nn.LayerNorm(544), nn.Linear(544, 64), nn.GELU(),
                                  nn.Dropout(0.10), nn.Linear(64, 2))

    def forward(self, x):
        b = x.shape[0]
        tokens = self.norm(self.block(x.flatten(0, 1).float()))[:, 1:]
        patches = self.patch(tokens).reshape(b, 2, 8, 8, 32)
        first = patches[:, 0].mean(dim=(1, 2))
        second = patches[:, 1].reshape(b, 4, 2, 4, 2, 32).mean(dim=(2, 4))
        values = self.head(torch.cat([first, second.flatten(1)], dim=1))
        return values[:, 0], 0.64 * values[:, 1].sigmoid()


@torch.no_grad()
def predict(model, features, device):
    model.eval()
    scores, depths = [], []
    for batch in features.split(48):
        a, b = model(batch.to(device))
        scores.append(a.cpu().numpy())
        depths.append(b.cpu().numpy())
    return np.concatenate(scores), np.concatenate(depths)


def fit(encoder, features, targets, individual_depth, device):
    torch.manual_seed(51803)
    model = DepthReadout(encoder).to(device)
    optimizer = torch.optim.AdamW([
        {"params": list(model.block.parameters()) + list(model.norm.parameters()), "lr": .0001},
        {"params": list(model.patch.parameters()) + list(model.head.parameters()), "lr": .001},
    ], weight_decay=.01)
    target = torch.as_tensor(targets["fit"], dtype=torch.float32, device=device)
    blind = targets["validation"] < .64
    blind_target = targets["validation"][blind] if individual_depth else .35
    best, choice, state = None, None, None
    history = []
    for epoch in range(1, 13):
        model.train()
        for group in torch.randperm(len(target) // 2).split(16):
            idx = torch.stack((group * 2, group * 2 + 1), dim=1).flatten()
            scores, depth = model(features["fit"][idx].to(device))
            actual = target[idx.to(device)]
            is_through = actual >= .64
            target_depth = actual[::2] if individual_depth else torch.full_like(depth[::2], .35)
            binary = F.binary_cross_entropy_with_logits(scores, is_through.float())
            ranking = F.softplus(scores[::2] - scores[1::2]).mean()
            error = F.smooth_l1_loss((depth[::2] - target_depth) / .10, torch.zeros_like(target_depth))
            optimizer.zero_grad(set_to_none=True)
            (binary + .25 * ranking + .5 * error).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        if epoch % 3 == 0:
            s, d = predict(model, features["validation"], device)
            threshold = float(set_threshold(s, ~blind))
            count = int(((s >= threshold) == ~blind).sum())
            mae = float(np.abs(d[blind] - blind_target).mean())
            item = dict(epoch=epoch, threshold=threshold, correct=count, blind_target_mae=mae)
            history.append(item)
            if best is None or (count, -mae) > best:
                best, choice = (count, -mae), item
                state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    return model, choice, history


def run(device):
    torch.set_num_threads(2)
    rows = {s: get_panel(s) for s in ("fit", "validation", *EVAL)}
    truths = {s: np.minimum(.64, [r["state"][3] for r in v]) for s, v in rows.items()}
    for t in truths.values():
        assert (t[::2] < .64).all() and (t[1::2] == .64).all()
    nets, ckpt_hash = get_nets(CKPT, device)
    configs = {"checkpoint_sha256": ckpt_hash, "selections": {}}
    calls = {s: [dict(state=r["state"], group=r["group"], arms={}) for r in rows[s]] for s in EVAL}
    for name, encoder in nets.items():
        features, hashes = prepare(encoder, rows, device)
        if "input_sha256" in configs:
            assert configs["input_sha256"] == hashes
        configs["input_sha256"] = hashes
        for real_depth in (True, False):
            arm = "tuned_" + name + ("" if real_depth else "_topology")
            model, choice, curve = fit(encoder, features, truths, real_depth, device)
            configs["selections"][arm] = dict(selected=choice, validation=curve)
            torch.save({k: v.detach().cpu() for k,v in model.state_dict().items()}, OUT / f"{arm}.pt")
            for split in EVAL:
                logits, blind = predict(model, features[split], device)
                prob = 1 / (1 + np.exp(-np.clip(logits, -50., 50.)))
                through = logits >= choice["threshold"]
                effective = np.where(through, .64, blind)
                for idx, r in enumerate(calls[split]):
                    r["arms"][arm] = dict(through=bool(through[idx]), depth=float(effective[idx]),
                                          blind_depth=float(blind[idx]),
                                          expected_depth=float(prob[idx] * .64 + (1-prob[idx]) * blind[idx]),
                                          logit=float(logits[idx]))
                write_json(OUT / f"{split}_calls.json", calls[split])
            write_json(OUT / "selections.json", configs)
            print(arm, "selected", choice, flush=True)
            del model
        del features
        if device.type == "mps":
            torch.mps.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="mps")
    run(torch.device(p.parse_args().device))
