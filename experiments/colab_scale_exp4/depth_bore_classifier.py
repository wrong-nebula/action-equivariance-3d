"""Compare metric-depth and topology-only supervision on matched frozen ViT inputs."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from bore_patch_mil import CKPT, ROOT
from confirm_breakthrough import set_threshold
from depth_bore_panel import SPLITS, get_panel, render, render_stock
from presets import MODEL_PRESETS
from scale_trainer import build_scaled_world_model, load_checkpoint
from scipy.ndimage import map_coordinates
from streams import normalize_clip_tensor
from torch import nn
from two_view_classification import dump, interval

OUT = ROOT / "results/exp4_depth_bores"
MODELS = ("trained", "random")
TRAINING = ("depth", "topology")
STOCK = 0.64
BLIND_MID = 0.35
Y, X = np.indices((128, 128))
CROP = (np.arange(128) - 63.5) * (40 / 128)


def magnify_rgb(observed, stock):
    delta = np.abs(observed.astype(np.int16) - stock.astype(np.int16)).max(3)
    output = np.empty_like(observed)
    for i, (image, diff) in enumerate(zip(observed, delta, strict=True)):
        w = np.clip(diff - 3, 0, 24).astype(float)
        mass = w.sum()
        x = (w * X).sum() / mass if mass else 63.5
        y = (w * Y).sum() / mass if mass else 63.5
        coords = np.meshgrid(y + CROP, x + CROP, indexing="ij")
        for c in range(3):
            output[i, :, :, c] = map_coordinates(
                image[:, :, c], coords, order=1, mode="nearest"
            )
    return output


def capture(work, rows, view):
    """Shared RGB observation pipeline; second-view localization uses matched stock."""
    image = render(work, rows, view)
    if view == "first":
        return image
    if view != "second":
        raise ValueError("Expected first or second camera")
    return magnify_rgb(image, render_stock(work, rows, view))


def patch_tokens(enc, x):
    value = enc(x, return_tokens="patches")
    assert value.shape[1:] == (64, 192)
    return value - value.mean(1, keepdim=True)


def patches_input(rgb, device):
    image = torch.from_numpy(rgb).to(device).permute(0, 3, 1, 2).float() / 255
    return normalize_clip_tensor(image)


@torch.inference_mode()
def projection(nets, rows, device):
    samples = np.random.default_rng(1442).choice(len(rows), 128, replace=False)
    selected = [rows[i] for i in samples]
    arrays = {m: [] for m in MODELS}
    for view in ("first", "second"):
        for i in range(0, len(selected), 24):
            x = patches_input(capture(None, selected[i : i + 24], view), device)
            for m, enc in nets.items():
                arrays[m].append(patch_tokens(enc, x).cpu().numpy())
    matrices = {}
    for m, blocks in arrays.items():
        points = np.concatenate(blocks).astype(float).reshape(-1, 192)
        vals, vecs = np.linalg.eigh(points.T @ points / len(points))
        matrices[m] = torch.tensor(
            vecs[:, -48:] / np.sqrt(vals[-48:].clip(1e-6)),
            dtype=torch.float32,
            device=device,
        )
    return matrices


@torch.inference_mode()
def extract(nets, rows, pca, device):
    blocks = {m: np.empty((len(rows), 2, 64, 48), np.float16) for m in MODELS}
    for i in range(0, len(rows), 24):
        for v, view in enumerate(("first", "second")):
            x = patches_input(capture(None, rows[i : i + 24], view), device)
            for m, enc in nets.items():
                patches = patch_tokens(enc, x) @ pca[m]
                blocks[m][i : i + len(patches), v] = patches.cpu().numpy()
    assert all(np.isfinite(b).all() for b in blocks.values())
    return {m: torch.from_numpy(b) for m, b in blocks.items()}


class DepthHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(nn.Linear(48, 32), nn.GELU())
        self.predictor = nn.Sequential(
            nn.Linear(2 * 5 * 32, 64), nn.GELU(), nn.Linear(64, 2)
        )

    def forward(self, t):
        h = self.local(t.float())
        quad = h.reshape(len(t), 2, 2, 4, 2, 4, 32).mean((3, 5)).flatten(2)
        pooled = torch.cat([h.amax(2), quad], dim=2)
        output = self.predictor(pooled.flatten(1))
        return torch.stack([output[:, 0], 0.445 + 0.15 * output[:, 1]], dim=1)


def loss_terms(pred, target):
    return nn.functional.binary_cross_entropy_with_logits(
        pred[:, 0], target[:, 0]
    ) + nn.functional.smooth_l1_loss(
        (pred[:, 1] - target[:, 1]) / 0.1, torch.zeros_like(target[:, 1]), beta=0.5
    )


@torch.no_grad()
def predictions(head, x):
    return torch.cat([head(b) for b in x.split(64)])


def training_targets(rows, kind):
    through = np.array([r["state"][3] >= STOCK for r in rows], dtype=np.float32)
    if kind == "depth":
        depth = np.minimum([r["state"][3] for r in rows], STOCK)
    else:
        depth = np.where(through, STOCK, BLIND_MID)
    return torch.tensor(np.column_stack([through, depth]), dtype=torch.float32)


def fit(train, val, fit_y, val_y):
    torch.manual_seed(674311)
    head = DepthHead()
    opt = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.005)
    best = None
    for epoch in range(1, 41):
        for ix in torch.randperm(len(train)).split(64):
            opt.zero_grad()
            loss = loss_terms(head(train[ix]), fit_y[ix])
            loss.backward()
            opt.step()
        if epoch in (5, 10, 20, 30, 40):
            outputs = predictions(head, val)
            objective = loss_terms(outputs, val_y).item()
            if best is None or objective < best["objective"]:
                threshold = set_threshold(outputs[:, 0].numpy(), val_y[:, 0].numpy())
                best = {"epoch": epoch, "objective": objective, "threshold": threshold}
                weights = {k: v.detach().clone() for k, v in head.state_dict().items()}
    head.load_state_dict(weights)
    return head.eval(), best


def verify_panels(rows):
    seen = set()
    for split, rg in rows.items():
        groups = {tuple(r["state"][:3]) for r in rg}
        n, _, repeats = SPLITS[split]
        assert (
            len(groups) == n and len(rg) == 2 * n * repeats and seen.isdisjoint(groups)
        )
        seen.update(groups)
        for blind, through in zip(rg[::2], rg[1::2], strict=True):
            assert (
                blind["state"][:3] == through["state"][:3]
                and blind["state"][3] < STOCK <= through["state"][3]
            )
            for key in ("first", "second", "finish", "appearance", "group"):
                assert blind[key] == through[key]


@torch.inference_mode()
def score_captures(encoder, snapshot, first_rgb, second_crop_rgb, device="cpu"):
    """Replay a frozen readout on first RGB and already calibrated second RGB."""
    assert len(first_rgb) == len(second_crop_rgb)
    head = DepthHead().eval()
    head.load_state_dict(snapshot["head_state_dict"])
    matrix = snapshot["matrix"].to(device)
    results = []
    for i in range(0, len(first_rgb), 24):
        features = []
        for capture_rgb in (first_rgb, second_crop_rgb):
            x = patches_input(capture_rgb[i : i + 24], device)
            features.append((patch_tokens(encoder, x) @ matrix).cpu().half())
        results.append(head(torch.stack(features, dim=1)).numpy())
    output = np.concatenate(results)
    return {
        "depth": output[:, 1].clip(0, STOCK),
        "through": output[:, 0] >= snapshot["threshold"],
        "logits": output[:, 0],
    }


def forecast(rows, data, heads, choices):
    records = [{"state": r["state"], "group": r["group"], "arms": {}} for r in rows]
    logits = {}
    for key, (m, head) in heads.items():
        out = predictions(head, data[m]).numpy()
        assert np.isfinite(out).all()
        topology_logit = out[:, 0]
        physical = out[:, 1].clip(0, STOCK)
        through = topology_logit >= choices[key]["threshold"]
        for entry, depth, call in zip(records, physical, through, strict=True):
            entry["arms"][key] = {"depth": float(depth), "through": bool(call)}
        logits[key] = topology_logit
    return records, logits


def metrics(records):
    commanded = np.array([row["state"][3] for row in records])
    actual = np.minimum(commanded, STOCK)
    y = commanded >= STOCK
    n = len(records) // 2
    assert np.array_equal(y, np.tile([False, True], n))
    draws = np.random.default_rng(5900671).integers(n, size=(4000, n))
    summaries = {}
    measures = {}
    for arm in records[0]["arms"]:
        call = np.array([r["arms"][arm]["through"] for r in records])
        depth = np.array([r["arms"][arm]["depth"] for r in records])
        assert np.all((depth >= 0) & (depth <= STOCK + 1e-7))
        good = call == y
        residual = depth - actual
        error = np.abs(residual)
        by_group = {
            "blind_mae": error[~y],
            "effective_mae": error.reshape(-1, 2).mean(1),
            "accuracy": good.reshape(-1, 2).mean(1),
        }
        measures[arm] = by_group
        summaries[arm] = {
            "correct": int(good.sum()),
            "blind_correct": int(good[~y].sum()),
            "through_correct": int(good[y].sum()),
            "blind_bias": float(residual[~y].mean()),
            "through_mae": float(error[y].mean()),
            **{
                k: {"mean": float(x.mean()), "ci95": interval(x, draws)}
                for k, x in by_group.items()
            },
        }
    diffs = {}
    for lhs, rhs in (
        ("trained_depth", "trained_topology"),
        ("random_depth", "random_topology"),
        ("trained_depth", "random_depth"),
        ("trained_topology", "random_topology"),
    ):
        nested = {}
        for name, v in measures[lhs].items():
            delta = v - measures[rhs][name]
            nested[name] = {"mean": float(delta.mean()), "ci95": interval(delta, draws)}
        diffs[f"{lhs}_minus_{rhs}"] = nested
    midpoint = np.abs(BLIND_MID - actual[~y])
    return {
        "groups": n,
        "arms": summaries,
        "paired": diffs,
        "blind_midpoint_mae": float(midpoint.mean()),
        "blind_midpoint_ci95": interval(midpoint, draws),
    }


def verify(out):
    summary = json.loads((out / "scores.json").read_text())
    for s, trial in summary["panels"].items():
        seen = json.loads((out / f"{s}_calls.json").read_text())
        logits = np.load(out / f"{s}_logits.npz")
        for row, r in zip(seen, get_panel(s), strict=True):
            assert row["state"] == r["state"] and row["group"] == r["group"]
        for k, h in summary["selections"].items():
            assert np.isfinite(logits[k]).all() and np.array_equal(
                logits[k] >= h["threshold"], [r["arms"][k]["through"] for r in seen]
            )
        assert trial == metrics(seen)
        print(
            s,
            "depth errors, topology decisions, paired intervals and geometry joins verified",
            flush=True,
        )


def run(a):
    torch.set_num_threads(2)
    a.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(a.device)
    wm, meta = load_checkpoint(a.checkpoint, device)
    digest = hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()
    gold = json.loads((a.checkpoint.parent / "scores.json").read_text())
    assert (
        digest == gold["checkpoint_sha256"]["extended"]
        and meta["env"] == "cad3d"
        and meta["step"] == 4096
    )
    nets = {
        "trained": wm.encoder.eval(),
        "random": build_scaled_world_model(4, MODEL_PRESETS["vit-tiny"], seed=99)
        .encoder.to(device)
        .eval(),
    }
    rows = {s: get_panel(s) for s in SPLITS}
    verify_panels(rows)
    pca = projection(nets, rows["fit"], device)
    train = extract(nets, rows["fit"], pca, device)
    print("Fit features ready", flush=True)
    val = extract(nets, rows["validation"], pca, device)
    heads, choices = {}, {}
    for m in MODELS:
        for kind in TRAINING:
            key = f"{m}_{kind}"
            h, choice = fit(
                train[m],
                val[m],
                training_targets(rows["fit"], kind),
                training_targets(rows["validation"], kind),
            )
            heads[key] = (m, h)
            choices[key] = choice
            torch.save(
                {"matrix": pca[m].cpu(), "head_state_dict": h.state_dict(), **choice},
                a.out / f"{key}_head.pt",
            )
            print(key, "head selected", choice, flush=True)
    del train, val
    summary = {
        "checkpoint_sha256": digest,
        "random_encoder_seed": 99,
        "stock_thickness": STOCK,
        "blind_midpoint": BLIND_MID,
        "selections": choices,
        "panels": {},
    }
    for s in ("reconstruction", "test", "confirmation"):
        x = extract(nets, rows[s], pca, device)
        rec, z = forecast(rows[s], x, heads, choices)
        dump(a.out / f"{s}_calls.json", rec)
        np.savez_compressed(a.out / f"{s}_logits.npz", **z)
        print(s, "four-arm forecasts ready", flush=True)
        summary["panels"][s] = metrics(rec)
    dump(a.out / "scores.json", summary)
    verify(a.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--checkpoint", type=Path, default=CKPT)
    p.add_argument("--verify-only", action="store_true")
    a = p.parse_args()
    if a.verify_only:
        verify(a.out)
    else:
        run(a)
