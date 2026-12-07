"""Repeat the frozen-pool ranking test using Experiment 8's image-only risk probes."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import exp9_fit_section as e9
import exp11_frozen_ranking as opt
import numpy as np
import torch


class CpuPool(torch.nn.Module):
    """Preserve exact 28→16 adaptive pooling when using an MPS encoder."""

    def forward(self, x):
        return torch.nn.functional.adaptive_avg_pool2d(x.cpu(), (16, 16)).to(x.device)


def risk_vectors(requests, device, cache):
    keys = list(requests)
    signature = hashlib.sha256(repr(keys).encode()).hexdigest()
    if cache.exists():
        with np.load(cache) as d:
            assert d["signature"].item() == signature
            return dict(zip(keys, d["vectors"], strict=True))
    e9.DEVICE = torch.device(device)
    tiny = e9.student()
    if device == "mps":
        tiny.encoder.patch_embed[1] = CpuPool()
    bank = e9.e8.LinearProbeBank.load(e9.BASE / "checkpoints/forma_dfm_tiny_probes.npz")
    # Reuse identical rendered views across distinct edits. Train/test labels never enter extraction.
    view_features = {}
    vectors = []
    with tempfile.TemporaryDirectory() as tmp, torch.inference_mode():
        for start in range(0, len(keys), 24):
            px = opt.render([requests[k] for k in keys[start : start + 24]], Path(tmp))
            flat = px.reshape(-1, *px.shape[2:])
            hashes = [hashlib.sha256(v).digest() for v in flat]
            missing = {k: i for i, k in enumerate(hashes) if k not in view_features}
            todo = list(missing)
            for j in range(0, len(todo), 12):
                sl = todo[j : j + 12]
                x = e9.e8.norm_u8_chw(flat[[missing[k] for k in sl]], e9.DEVICE)
                tok = tiny.encoder(x, return_tokens="all", pool=1)
                z = (
                    torch.cat(
                        [tok[:, 0], tok[:, 1:].mean(1), tok[:, 1:].amax(1)], dim=-1
                    )
                    .cpu()
                    .numpy()
                )
                view_features.update(zip(sl, z, strict=True))
            X = np.asarray([view_features[k] for k in hashes]).reshape(len(px), -1)
            probs = bank.predict_all(X)
            names = sorted(probs)
            vectors.extend(np.stack([probs[n] for n in names], axis=-1))
            if start % 240 == 0:
                print(
                    f"Risk features {start + len(px)}/{len(keys)}, {len(view_features)} distinct RGB views",
                    flush=True,
                )
    np.savez_compressed(cache, signature=signature, names=names, vectors=vectors)
    return dict(zip(keys, vectors, strict=True))


def run(out, device):
    pools = {t: opt.load_pool(t) for t in ("fixed", "raised")}
    optical, hashes = opt.make_features(pools, out / "pixel_features.npz")
    requests = {k: r for _, req, _, _, _ in pools.values() for k, r in req.items()}
    vectors = risk_vectors(requests, device, out / "risk_features.npz")
    results = {}
    for trial, pool in pools.items():
        bases, _, camps, _, _ = pool
        features = {}
        for i, ks in camps["union"].items():
            before = vectors[bases[i]]
            for k in ks:
                d = vectors[k] - before
                # The outer product lets the assessor weight each risk change by initial risk.
                features[k] = np.r_[d, np.abs(d), np.outer(before, d).ravel()]
        results[trial] = {}
        for split in ("family", "part"):
            methods = opt.benchmark(pool, features, hashes, split, optical=optical)
            opt.check_against_search(trial, methods)
            results[trial][split] = methods
            print(
                trial, split, {m: r["ranker"] for m, r in methods.items()}, flush=True
            )
    (out / "risk_ranking.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=opt.DEFAULT_OUT)
    p.add_argument("--device", default="cpu", choices=["mps", "cpu", "cuda"])
    a = p.parse_args()
    run(a.out, a.device)
