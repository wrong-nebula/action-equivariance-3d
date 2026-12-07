"""Detector-free classification on the indirect-evidence bore panel."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from bore_patch_mil import CKPT, ROOT, PartHead, fit_head, logits
from indirect_bore_panel import get_panel, render
from presets import MODEL_PRESETS
from scale_trainer import build_scaled_world_model, load_checkpoint
from scipy.ndimage import gaussian_filter
from streams import normalize_clip_tensor
from two_view_classification import dump, interval

OUT = ROOT / "results/exp4_indirect_bores"
MODELS = ("trained", "random", "random_7")
VIEWS = ("upper", "lower")
SPLITS = ("fit", "validation", "test", "confirmation", "reconstruction")


def grayscale(rgb):
    assert rgb.ndim == 4 and rgb.shape[-1] == 3 and rgb.dtype == np.uint8
    assert rgb.shape[1:3] == (128, 128)
    pix = rgb.astype(np.float32)
    bg = (pix[:, :, :1] + pix[:, :, -1:]) * 0.5
    fg = np.max(np.abs(pix - bg), axis=3) > 8
    lum = np.einsum("bhwc,c->bhw", pix, np.array([0.299, 0.587, 0.114], np.float32))
    filtered = gaussian_filter(lum, sigma=(0, 1.25, 1.25))
    output = np.empty_like(rgb)
    for i, frame in enumerate(filtered):
        mask = fg[i]
        if mask.any():
            lo, hi = np.quantile(frame[mask], [0.05, 0.95])
            val = np.clip(35 + 172 * (frame - lo) / max(hi - lo, 5), 0, 255)
            gray = np.where(mask, val, 234).round().astype(np.uint8)
        else:
            gray = np.full_like(frame, 234, dtype=np.uint8)
        output[i] = gray[:, :, None]
    return output


def input_tensor(rgb, device):
    x = torch.from_numpy(grayscale(rgb)).to(device).permute(0, 3, 1, 2).float() / 255
    return normalize_clip_tensor(x)


def tokens(encoder, x):
    z = encoder(x, return_tokens="patches")
    assert z.shape[1:] == (64, 192)
    return z - z.mean(1, keepdim=True)


@torch.inference_mode()
def score_captures(encoder, snapshot, upper_rgb, lower_rgb, device):
    """Score two arrays of aligned captures with a saved head/PCA on this encoder."""
    matrix = snapshot["matrix"].to(device)
    head = PartHead().eval()
    head.load_state_dict(snapshot["head_state_dict"])
    parts = []
    for i in range(0, len(upper_rgb), 24):
        views = [
            (tokens(encoder, input_tensor(images[i : i + 24], device)) @ matrix)
            .cpu()
            .half()
            for images in (upper_rgb, lower_rgb)
        ]
        parts.append(logits(head, torch.stack(views, dim=1)))
    return np.concatenate(parts)


@torch.inference_mode()
def projection(encoders, rows, device, native_sizes):
    idx = np.random.default_rng(1442).choice(len(rows), 128, replace=False)
    sample = [rows[i] for i in idx]
    pieces = {m: [] for m in encoders}
    for view in VIEWS:
        for i in range(0, len(sample), 16):
            rgb = render(None, sample[i : i + 16], view)
            native_sizes.add(tuple(rgb.shape[1:3]))
            x = input_tensor(rgb, device)
            for m, enc in encoders.items():
                pieces[m].append(tokens(enc, x).cpu().numpy())
    proj = {}
    for m, arrays in pieces.items():
        points = np.concatenate(arrays).astype(float).reshape(-1, 192)
        vals, vecs = np.linalg.eigh(points.T @ points / len(points))
        proj[m] = torch.as_tensor(
            vecs[:, -48:] / np.sqrt(vals[-48:].clip(1e-6)),
            dtype=torch.float32,
            device=device,
        )
    return proj


@torch.inference_mode()
def extract(encoders, rows, proj, device, native_sizes):
    output = {m: np.empty((len(rows), 2, 64, 48), np.float16) for m in encoders}
    for i in range(0, len(rows), 24):
        for j, v in enumerate(VIEWS):
            rgb = render(None, rows[i : i + 24], v)
            native_sizes.add(tuple(rgb.shape[1:3]))
            x = input_tensor(rgb, device)
            for m, enc in encoders.items():
                z = tokens(enc, x) @ proj[m]
                output[m][i : i + len(z), j] = z.cpu().numpy()
    assert all(np.isfinite(array).all() for array in output.values())
    return {m: torch.from_numpy(x) for m, x in output.items()}


def check_panels(rows):
    seen = set()
    for split, rg in rows.items():
        unique = {tuple(r["state"][:3]) for r in rg}
        assert (
            seen.isdisjoint(unique)
            and len(unique)
            == {
                "fit": 400,
                "validation": 128,
                "test": 256,
                "confirmation": 256,
                "reconstruction": 64,
            }[split]
        )
        seen.update(unique)
        for blind, through in zip(rg[::2], rg[1::2], strict=True):
            assert (
                blind["state"][:3] == through["state"][:3]
                and blind["state"][3] < 0.64 <= through["state"][3]
            )
            for k in ("upper", "lower", "finish", "appearance", "group"):
                assert blind[k] == through[k]


def export_recon(out, rows, calls):
    dump(
        out / "reconstruction_calls.json",
        [
            {
                "group": r["group"],
                "state": r["state"],
                "trained": bool(calls["trained"][i]),
                "random": bool(calls["random"][i]),
            }
            for i, r in enumerate(rows)
        ],
    )


def run(a):
    torch.set_num_threads(2)
    a.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(a.device)
    full, metadata = load_checkpoint(a.checkpoint, device)
    digest = hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()
    official = json.loads((a.checkpoint.parent / "scores.json").read_text())
    assert (
        metadata["env"] == "cad3d"
        and metadata["step"] == 4096
        and digest == official["checkpoint_sha256"]["extended"]
    )
    encs = {"trained": full.encoder.eval()}
    seeds = {"trained": None, "random": 99, "random_7": 7}
    for m in MODELS[1:]:
        encs[m] = (
            build_scaled_world_model(4, MODEL_PRESETS["vit-tiny"], seed=seeds[m])
            .encoder.to(device)
            .eval()
        )
    rows = {s: get_panel(s) for s in SPLITS}
    check_panels(rows)
    truth = {s: np.array([r["state"][3] >= 0.64 for r in rg]) for s, rg in rows.items()}
    native_sizes = set()
    proj = projection(encs, rows["fit"], device, native_sizes)
    features = {}
    for s in ("fit", "validation", "reconstruction"):
        features[s] = extract(encs, rows[s], proj, device, native_sizes)
        print(s, "features ready", flush=True)
    heads = {}
    choices = {}
    rec_calls = {}
    for m in MODELS:
        x = {s: features[s][m] for s in features}
        head, choice = fit_head(x, truth)
        heads[m], choices[m] = head, choice
        torch.save(
            {
                "matrix": proj[m].cpu(),
                "head_state_dict": head.state_dict(),
                "encoder": m,
                "seed": seeds[m],
                **choice,
            },
            a.out / f"{m}_readout.pt",
        )
        z = logits(head, x["reconstruction"])
        np.save(a.out / f"reconstruction_{m}_logits.npy", z)
        rec_calls[m] = z >= choice["threshold"]
        if m == "random":
            export_recon(a.out, rows["reconstruction"], rec_calls)
            print("Primary reconstruction calls ready", flush=True)
        print(m, "head selected", choice, flush=True)
    del x
    summary = {
        "checkpoint_sha256": digest,
        "primary_random_seed": 99,
        "sensitivity_seed": 7,
        "heads": choices,
        "panels": {},
    }
    for s in ("test", "confirmation"):
        rg = rows[s]
        x = extract(encs, rg, proj, device, native_sizes)
        features[s] = x
        y = truth[s]
        groups = len(rg) // 2
        draws = np.random.default_rng(6613709).integers(groups, size=(4000, groups))
        results = {}
        scores = {}
        correct = {}
        for m in MODELS:
            z = logits(heads[m], x[m])
            scores[m] = z
            preds = z >= choices[m]["threshold"]
            hit = preds == y
            correct[m] = hit.reshape(-1, 2).mean(1)
            results[m] = {
                "n": len(y),
                "correct": int(hit.sum()),
                "blind_correct": int(hit[~y].sum()),
                "through_correct": int(hit[y].sum()),
                "accuracy_ci95": interval(correct[m], draws),
            }
        contrasts = {}
        for m in MODELS[1:]:
            diffs = correct["trained"] - correct[m]
            contrasts[f"trained_minus_{m}"] = {
                "gain": float(diffs.mean()),
                "ci95": interval(diffs, draws),
            }
        summary["panels"][s] = {"models": results, "paired": contrasts}
        np.savez_compressed(
            a.out / f"{s}_logits.npz",
            state=np.asarray([r["state"] for r in rg]),
            group=np.asarray([r["group"] for r in rg]),
            **scores,
        )
        print(s, results, flush=True)
    assert len(native_sizes) == 1
    summary["native_size"] = list(next(iter(native_sizes)))
    summary["reconstruction_correct"] = {
        m: int((v == truth["reconstruction"]).sum()) for m, v in rec_calls.items()
    }
    dump(a.out / "scores.json", summary)
    if a.paired_readout:
        from indirect_bore_pair_head import run_one

        for name in ("trained", "random"):
            run_one(name, {s: features[s][name] for s in SPLITS}, rows, truth)
            print(name, "secondary paired training finished", flush=True)


def verify(out):
    summary = json.loads((out / "scores.json").read_text())
    for m in MODELS:
        saved = torch.load(
            out / f"{m}_readout.pt", map_location="cpu", weights_only=True
        )
        assert saved["encoder"] == m and saved["matrix"].shape == (192, 48)
        assert saved["threshold"] == summary["heads"][m]["threshold"]
        head = PartHead()
        head.load_state_dict(saved["head_state_dict"])
    for split, entries in summary["panels"].items():
        rows = get_panel(split)
        a = np.load(out / f"{split}_logits.npz")
        np.testing.assert_array_equal(a["state"], [r["state"] for r in rows])
        np.testing.assert_array_equal(a["group"], [r["group"] for r in rows])
        y = a["state"][:, 3] >= 0.64
        size = len(y) // 2
        draws = np.random.default_rng(6613709).integers(size, size=(4000, size))
        correct = {}
        for m in MODELS:
            z = a[m]
            assert z.shape == y.shape and np.isfinite(z).all()
            hit = (z >= summary["heads"][m]["threshold"]) == y
            metrics = entries["models"][m]
            assert (
                hit.sum() == metrics["correct"]
                and hit[y].sum() == metrics["through_correct"]
                and hit[~y].sum() == metrics["blind_correct"]
            )
            correct[m] = hit.reshape(-1, 2).mean(1)
            np.testing.assert_allclose(
                interval(correct[m], draws), metrics["accuracy_ci95"]
            )
        for m in MODELS[1:]:
            delta = correct["trained"] - correct[m]
            entry = entries["paired"][f"trained_minus_{m}"]
            assert delta.mean() == entry["gain"]
            np.testing.assert_allclose(interval(delta, draws), entry["ci95"])
        print(split, "score joins, class counts and intervals verified")
    calls = json.loads((out / "reconstruction_calls.json").read_text())
    rg = get_panel("reconstruction")
    for rec, r in zip(calls, rg, strict=True):
        assert set(rec) == {"state", "group", "trained", "random"}
        assert r["state"] == rec["state"] and r["group"] == rec["group"]
    for m in MODELS[:2]:
        z = np.load(out / f"reconstruction_{m}_logits.npy")
        np.testing.assert_array_equal(
            z >= summary["heads"][m]["threshold"], [r[m] for r in calls]
        )
    print("Saved heads and reconstruction choices verified")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--device", default="cpu")
    p.add_argument("--checkpoint", type=Path, default=CKPT)
    p.add_argument("--paired-readout", action="store_true")
    p.add_argument("--verify-only", action="store_true")
    args = p.parse_args()
    if not args.verify_only:
        run(args)
    verify(args.out)
