"""Visually forecast prismatic insertion and select a single pre-insertion correction."""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "colab_scale_exp4"))
BIN = ROOT.parents[1] / "target/release/examples/dock_clearance"
CHECKPOINT = ROOT / "colab_scale_exp4/colab_t4_1m_run/checkpoints/dock3d_levjepa16.pt"
ACTIONS = np.array([(x, y) for x in (-0.8, 0.0, 0.8) for y in (-0.8, 0.0, 0.8)])
SPLITS = {
    "train": (640, 27001),
    "val": (160, 27002),
    "test": (512, 27003),
    "confirm": (512, 27004),
}
EPS = np.array([0.08, 0.16, 0.32])
MODELS = ("metrology", "pixels", "untrained", "dock_jepa")
ALPHAS = np.array([0.001, 0.1, 10, 100, 1000])


def scenes(split, swap=False):
    n, seed = SPLITS[split]
    rng = np.random.default_rng(seed)
    rows, groups = [], []
    for i in range(n):
        axis = rng.integers(2)
        eps = EPS[i % len(EPS)]
        blocked = i % 4 == 0
        origin = rng.uniform(-1.6, 1.6, 2)
        bore = origin + rng.uniform(-0.85, 0.85, 2)
        peg = rng.uniform([6.2, 4.5], [9.0, 7.1])
        off = rng.uniform(-0.35, 0.35, 2)
        off[axis] = rng.choice([-1, 1]) * (
            rng.uniform(0.03, 0.24) * eps if blocked else rng.uniform(0.62, 1.05)
        )
        gap = rng.uniform(0.58, 1.05, 2)
        socket_color = rng.uniform([0.62, 0.30, 0.15], [0.9, 0.55, 0.29]).tolist()
        peg_color = rng.uniform([0.12, 0.27, 0.63], [0.26, 0.50, 0.94]).tolist()
        if swap:
            socket_color, peg_color = peg_color, socket_color
        for sign in [-1, 1]:
            gap[axis] = abs(off[axis]) + sign * eps
            rows.append(
                {
                    "fixture": origin.tolist(),
                    "bore": bore.tolist(),
                    "peg": peg.tolist(),
                    "offset": off.tolist(),
                    "opening": (peg + 2 * gap).tolist(),
                    "socket_rgb": socket_color,
                    "peg_rgb": peg_color,
                }
            )
        groups.append(
            {"axis": int(axis), "eps": eps, "undersized_tight_sibling": blocked}
        )
    return rows, groups


def extent(a):
    return a.max() + a.min(), a.max() - a.min()


def metrology(frames):
    # Calibration is fit on the training split below. The geometry of the
    # aperture is measured before the peg obscures the rim.
    results = []
    for empty, hover in frames.astype(np.int16):
        bg = empty[:, :1]
        fore = np.max(abs(empty - bg), axis=2) > 45
        yy, xx = np.where(fore)
        hole = np.max(abs(empty - bg), axis=2) < 18
        crop = np.zeros_like(hole)
        crop[yy.min() + 4 : yy.max() - 3, xx.min() + 4 : xx.max() - 3] = True
        hy, hx = np.where(hole & crop)
        py, px = np.where(np.max(abs(hover - empty), axis=2) > 35)

        cx, wx = extent(hx)
        cy, wy = extent(hy)
        ox, pw = extent(px)
        oy, ph = extent(py)
        results.append([(ox - cx) / 2, (cy - oy) / 2, (wx - pw) / 2, (wy - ph) / 2])
    return np.array(results)


def geometry(rows):
    return np.array(
        [r["offset"] + ((np.array(r["opening"]) - r["peg"]) / 2).tolist() for r in rows]
    )


def margins(geo):
    return np.min(
        geo[:, None, 2:] - np.abs(geo[:, None, :2] + ACTIONS[None, :, :]), axis=2
    )


def extract(run, cache, device, confirmation=False):
    import torch
    from presets import MODEL_PRESETS
    from scale_trainer import build_scaled_world_model, load_checkpoint
    from streams import normalize_clip_tensor

    torch.set_num_threads(2)
    nets = {
        "dock_jepa": load_checkpoint(CHECKPOINT, device)[0].eval(),
        "untrained": build_scaled_world_model(3, MODEL_PRESETS["vit-tiny"], seed=99)
        .eval()
        .to(device),
    }
    if confirmation:
        conditions = [
            ("train", True),
            ("val", True),
            ("confirm", False),
            ("confirm", True),
        ]
    else:
        conditions = [("train", False), ("val", False), ("test", False), ("test", True)]
    for split, swap in conditions:
        name = split + ("_swap" if swap else "")
        rows, groups = scenes(split, swap)
        feats = {m: [] for m in MODELS}
        gaps = []
        volumes = []
        with tempfile.TemporaryDirectory() as d, torch.inference_mode():
            tmp = Path(d)
            req = tmp / "in.json"
            for i in range(0, len(rows), 32):
                batch = rows[i : i + 32]
                req.write_text(json.dumps(batch))
                subprocess.run([BIN, req, tmp], check=True)
                judge = json.loads((tmp / "audit.json").read_text())
                gaps.extend(row["margins_mm"] for row in judge)
                volumes.extend(row["overlap_mm3"] for row in judge)
                rgb = np.fromfile(tmp / "views.rgb", dtype=np.uint8).reshape(
                    -1, 2, 128, 128, 3
                )
                feats["metrology"].append(metrology(rgb))
                feats["pixels"].append(
                    rgb.reshape(-1, 2, 16, 8, 16, 8, 3)
                    .mean(axis=(3, 5))
                    .reshape(len(batch), -1)
                )
                x = normalize_clip_tensor(
                    torch.from_numpy(rgb)
                    .reshape(-1, 128, 128, 3)
                    .permute(0, 3, 1, 2)
                    .to(device)
                    .float()
                    / 255.0
                )
                for m, net in nets.items():
                    z = net.encode_pixels(x[:, None]).reshape(len(batch), -1)
                    feats[m].append(z.cpu().numpy())
                if split == "test" and i == 0 and not swap:
                    from PIL import Image

                    Image.fromarray(
                        np.concatenate(
                            [np.concatenate(p, axis=1) for p in rgb[:2]], axis=0
                        )
                    ).save(run / "matched_pair.png")
        truth = geometry(rows)
        gaps = np.asarray(gaps)
        volumes = np.asarray(volumes)
        ok = volumes <= 1e-5
        np.testing.assert_allclose(margins(truth), gaps)
        assert np.array_equal(ok, gaps > 0) and np.array_equal(
            ok[:, 4], np.tile([False, True], len(groups))
        )
        np.testing.assert_array_equal(
            ok[::2].any(axis=1), [not r["undersized_tight_sibling"] for r in groups]
        )
        np.savez_compressed(
            cache / f"{name}.npz",
            geo=truth,
            pass_grid=ok,
            clearance_mm=gaps,
            overlap_mm3=volumes,
            eps=np.array([r["eps"] for r in groups]),
            **{m: np.concatenate(f).astype(np.float32) for m, f in feats.items()},
        )
        print(
            name,
            len(groups),
            "matched pairs and",
            volumes.size,
            "audited endpoints",
            flush=True,
        )


def select(scores, geometry_estimate):
    # Break equal minimum-clearance scores by predicted center alignment.
    distance = np.sum(
        (geometry_estimate[:, None, :2] + ACTIONS[None, :, :]) ** 2, axis=2
    )
    return np.argmax(scores - 1e-9 * distance, axis=1)


def roc_auc_score(truth, scores):
    differences = scores[truth, None] - scores[~truth][None, :]
    return np.mean((differences > 0) + 0.5 * (differences == 0))


def evaluate(run, cache, test="test", augmented=False):
    run.mkdir(parents=True, exist_ok=True)

    def split_data(split):
        files = [np.load(cache / f"{split}.npz")]
        if augmented:
            files.append(np.load(cache / f"{split}_swap.npz"))
        return {
            key: np.concatenate([f[key] for f in files])
            for key in (*MODELS, "geo", "clearance_mm")
        }

    train, val = split_data("train"), split_data("val")
    groups = []
    for split in SPLITS:
        rows, _ = scenes(split)
        groups.append(
            {tuple(r["fixture"] + r["bore"] + r["peg"] + r["offset"]) for r in rows}
        )
    assert [len(g) for g in groups] == [n for n, _ in SPLITS.values()]
    assert all(
        groups[i].isdisjoint(groups[j]) for i in range(len(groups)) for j in range(i)
    )
    params = {}
    for m in MODELS:
        x = train[m].astype(float)
        y = train["geo"]
        mu = x.mean(0)
        x -= mu
        sd = max(np.sqrt(np.mean(x * x)), 1e-6)
        x /= sd
        # Reuse one thin SVD for all regularization levels.
        u, s, vh = np.linalg.svd(x, full_matrices=False)
        w0 = u.T @ (y - y.mean(0))
        v = (val[m] - mu) / sd
        Ws = [vh.T @ ((s / (s * s + a))[:, None] * w0) for a in ALPHAS]
        pred = [v @ w + y.mean(0) for w in Ws]
        best = min(
            range(len(Ws)),
            key=lambda j: np.mean(abs(margins(pred[j]) - val["clearance_mm"])),
        )
        params[m] = (mu, sd, Ws[best], y.mean(0), float(ALPHAS[best]))
    results = {}
    traces = {}
    for condition in [test, test + "_swap"]:
        data = np.load(cache / f"{condition}.npz")
        ok = data["pass_grid"]
        N = len(ok)
        direct = ok[:, 4]
        rand = ok.mean(axis=1)
        oracle = ok.any(axis=1)
        rng = np.random.default_rng(17177)
        group = rng.integers(N // 2, size=(2000, N // 2))

        def interval(a, group=group):
            paired = np.asarray(a).reshape(-1, 2).mean(1)
            return np.quantile(paired[group].mean(1), [0.025, 0.975]).tolist()

        result = {
            "direct": float(direct.mean()),
            "random_expected": float(rand.mean()),
            "oracle": float(oracle.mean()),
            "methods": {},
        }
        traces.update(
            {
                f"{condition}_pass_grid": ok,
                f"{condition}_overlap_mm3": data["overlap_mm3"],
                f"{condition}_clearance_mm": data["clearance_mm"],
                f"{condition}_eps": data["eps"],
            }
        )
        for m in MODELS:
            mu, sd, W, b, alpha = params[m]
            geo = (data[m] - mu) / sd @ W + b
            score = margins(geo)
            chosen = select(score, geo)
            succeeded = ok[np.arange(N), chosen]
            pairs = score[:, 4].reshape(-1, 2)
            rank = (pairs[:, 1] > pairs[:, 0]) + 0.5 * (pairs[:, 1] == pairs[:, 0])
            order_ci = np.quantile(rank[group].mean(1), [0.025, 0.975]).tolist()
            acc = (score[:, 4] > 0) == direct
            result["methods"][m] = {
                "alpha": alpha,
                "margin_mae_mm": float(
                    np.mean(abs(score[:, 4] - data["clearance_mm"][:, 4]))
                ),
                "direct_fit_accuracy": float(acc.mean()),
                "direct_fit_auc": float(roc_auc_score(direct, score[:, 4])),
                "pair_ranking": float(rank.mean()),
                "pair_ranking_ci95": order_ci,
                "pair_ranking_by_epsilon": {
                    f"{e:.2f}": float(rank[data["eps"] == e].mean()) for e in EPS
                },
                "successful": int(succeeded.sum()),
                "success_rate": float(succeeded.mean()),
                "success_ci95": interval(succeeded),
                "delta_ci95_vs_direct": interval(succeeded.astype(float) - direct),
                "rescued": int((succeeded & ~direct).sum()),
                "spoiled": int((~succeeded & direct).sum()),
                "oracle_feasible": int(oracle.sum()),
            }
            traces.update(
                {f"{condition}_{m}_action": chosen, f"{condition}_{m}_score": score}
            )
        for m in MODELS:
            chosen = traces[f"{condition}_{m}_action"]
            ref = traces[f"{condition}_untrained_action"]
            diff = ok[np.arange(N), chosen].astype(float) - ok[np.arange(N), ref]
            result["methods"][m]["delta_ci95_vs_untrained"] = interval(diff)
        results[condition] = result
    (run / "scores.json").write_text(
        json.dumps(
            {
                "splits": SPLITS,
                "actions_mm": ACTIONS.tolist(),
                "training_palettes": 2 if augmented else 1,
                "results": results,
                "checkpoint_sha256": hashlib.sha256(
                    CHECKPOINT.read_bytes()
                ).hexdigest(),
            },
            indent=2,
        )
        + "\n"
    )
    np.savez_compressed(run / "heldout_decisions.npz", **traces)


def confirmation_gains(run):
    original, dual = [
        np.load(run / name / "heldout_decisions.npz")
        for name in ("confirmation_original", "confirmation_dual")
    ]
    rng = np.random.default_rng(27104)
    n = SPLITS["confirm"][0]
    draws = rng.integers(n, size=(2000, n))
    stats = {}
    for condition in ("confirm", "confirm_swap"):
        ok = original[f"{condition}_pass_grid"]
        np.testing.assert_array_equal(ok, dual[f"{condition}_pass_grid"])
        np.testing.assert_array_equal(ok, original["confirm_pass_grid"])
        stats[condition] = {}
        for model in MODELS:
            actions = [r[f"{condition}_{model}_action"] for r in (original, dual)]
            a, b = [ok[np.arange(len(ok)), idx] for idx in actions]
            delta = b.astype(float) - a
            grouped = delta.reshape(n, 2).mean(1)
            stats[condition][model] = {
                "delta_success_count": int(delta.sum()),
                "delta_success_rate": float(delta.mean()),
                "ci95": np.quantile(grouped[draws].mean(1), [0.025, 0.975]).tolist(),
            }
    (run / "confirmation_gain.json").write_text(json.dumps(stats, indent=2) + "\n")


def plot_result(run):
    import matplotlib.pyplot as plt

    result = json.loads((run / "scores.json").read_text())["results"]
    fig, axes = plt.subplots(1, 2, figsize=(10.3, 3.7), constrained_layout=True)
    labels = ["RGB metrology", "Pooled pixels", "Random ViT", "Dock JEPA"]
    for ax, metric, interval, title in zip(
        axes,
        ("pair_ranking", "success_rate"),
        ("pair_ranking_ci95", "success_ci95"),
        (
            "Which sibling clears the socket?",
            "Collision-free seating after one correction",
        ),
    ):
        for j, (condition, label, color) in enumerate(
            [
                ("test", "Original colors", "#37649a"),
                ("test_swap", "Swapped colors", "#ad5624"),
            ]
        ):
            items = result[condition]["methods"]
            v = np.array([items[m][metric] for m in MODELS])
            bounds = np.array([items[m][interval] for m in MODELS]).T
            ax.errorbar(
                np.arange(4) + (j - 0.5) * 0.16,
                v,
                yerr=np.maximum(0, np.stack([v - bounds[0], bounds[1] - v])),
                label=label,
                fmt="o",
                capsize=3,
                color=color,
            )
        ax.axhline(0.5, ls="--", lw=1, color="#77838d")
        if metric == "success_rate":
            ax.axhline(result["test"]["oracle"], ls=":", lw=1.1, color="#495f4a")
            ax.text(
                3.5, result["test"]["oracle"] + 0.015, "Oracle", ha="right", fontsize=8
            )
        ax.set_xticks(np.arange(4), labels, rotation=17, ha="right")
        ax.set_ylim(0, 1.035)
        ax.set_title(title, loc="left", weight="bold", fontsize=11)
        ax.set_ylabel(
            "Fraction of matched pairs"
            if metric == "pair_ranking"
            else "Fraction of starts"
        )
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(loc="lower left", frameon=False, fontsize=8)
    fig.savefig(run / "clearance_docking.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    parser.add_argument(
        "--stage", choices=["extract", "evaluate", "both"], default="both"
    )
    parser.add_argument(
        "--confirmation",
        action="store_true",
        help="Evaluate both frozen readouts on fresh seed 27004.",
    )
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    a.cache.mkdir(parents=True, exist_ok=True)
    if a.stage != "evaluate":
        extract(a.out, a.cache, a.device, confirmation=a.confirmation)
    if a.stage != "extract":
        if a.confirmation:
            for aug in (False, True):
                evaluate(
                    a.out / ("confirmation_dual" if aug else "confirmation_original"),
                    a.cache,
                    test="confirm",
                    augmented=aug,
                )
            confirmation_gains(a.out)
        else:
            evaluate(a.out, a.cache)
            plot_result(a.out)
