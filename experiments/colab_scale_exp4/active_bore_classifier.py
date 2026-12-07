"""Cross independent first-image camera policies and second-view classifiers."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from active_bore_panel import ACTION_OFFSETS, SPLITS, get_panel, render
from bore_patch_classifier import squared_distance
from bore_patch_mil import CKPT, ROOT, fit_head, logits
from indirect_bore_classifier import input_tensor, tokens
from presets import MODEL_PRESETS
from scale_trainer import build_scaled_world_model, load_checkpoint
from two_view_classification import dump, interval

MODELS = ("trained", "random")
EVAL = ("test", "confirmation", "reconstruction")
OUT = ROOT / "results/exp4_active_bores"
ACTIONS = tuple(range(len(ACTION_OFFSETS)))


@torch.inference_mode()
def projection(rows, nets, dev, render_fn=render, tensor_fn=input_tensor):
    rng = np.random.default_rng(1442)
    ids = rng.choice(len(rows), 128, replace=False)
    option = rng.integers(4, size=len(ids))
    used = {m: [] for m in MODELS}
    for view in ("first", *ACTIONS):
        rr = [
            rows[i] for j, i in enumerate(ids) if view == "first" or option[j] == view
        ]
        for i in range(0, len(rr), 24):
            x = tensor_fn(render_fn(None, rr[i : i + 24], view), dev)
            for m in MODELS:
                used[m].append(tokens(nets[m], x).cpu().numpy())
    matrices = {}
    for m, parts in used.items():
        points = np.concatenate(parts).astype(float).reshape(-1, 192)
        values, vecs = np.linalg.eigh(points.T @ points / len(points))
        matrices[m] = torch.as_tensor(
            vecs[:, -48:] / np.sqrt(values[-48:].clip(1e-6)),
            device=dev,
            dtype=torch.float32,
        )
    return matrices


@torch.inference_mode()
def capture(rows, view, nets, pca, dev, teacher=False, render_fn=render, tensor_fn=input_tensor):
    arrays = {m: np.empty((len(rows), 64, 48), np.float16) for m in MODELS}
    utilities = []
    for i in range(0, len(rows), 24):
        rgb = render_fn(None, rows[i : i + 24], view)
        if teacher:
            differences = np.abs(
                rgb[::2].astype(np.int16) - rgb[1::2].astype(np.int16)
            ).max(axis=3)
            utilities.extend(np.maximum(differences - 2, 0).sum((1, 2)))
        x = tensor_fn(rgb, dev)
        for m in MODELS:
            z = tokens(nets[m], x) @ pca[m]
            arrays[m][i : i + len(z)] = z.cpu().numpy()
    return {m: torch.from_numpy(a) for m, a in arrays.items()}, np.asarray(utilities)


def descriptor(t, rows):
    image = (
        t.float()
        .numpy()
        .reshape(-1, 4, 2, 4, 2, 48)
        .mean((2, 4))
        .reshape(len(rows), -1)
    )
    angles = np.radians(np.array([[*r["first"], r["actions"][0][1]] for r in rows]))
    return np.column_stack(
        [image, np.sin(angles[:, 0]), np.cos(angles[:, 0]), angles[:, 1], angles[:, 2]]
    ).astype(np.float32)


def relative_utility(u):
    low = u.min(1, keepdims=True)
    span = u.max(1, keepdims=True) - low
    return (u - low) / np.maximum(span, 1), span[:, 0] > 0


def mapping(x, model):
    z = (x.astype(float) - model["mu"]) / model["sd"]
    if model["family"] == "radial":
        z = np.exp(-squared_distance(z, model["centers"]) / (2 * model["width"]))
    return z


def policy_scores(x, policy):
    return (mapping(x, policy) - policy["design_mean"]) @ policy["weights"] + policy[
        "offset"
    ]


def fit_policy(train, valid, ut, uv):
    target, _ = relative_utility(ut)
    target = np.repeat(target - target.mean(1, keepdims=True), 2, axis=0)
    benefit, inform = relative_utility(uv)
    benefit = np.repeat(benefit, 2, axis=0)
    informative = np.repeat(inform, 2)
    assert informative.any()
    selected = None
    idx = np.random.default_rng(84911).choice(len(train), 128, replace=False)
    x = train.astype(float)
    for family in ("linear", "radial"):
        p = {
            "family": family,
            "mu": x.mean(0),
            "sd": x.std(0).clip(1e-6),
            "offset": target.mean(0),
        }
        if family == "radial":
            cent = (x[idx] - p["mu"]) / p["sd"]
            p["centers"] = cent
            p["width"] = np.median(
                squared_distance(cent, cent)[np.triu_indices(len(cent), 1)]
            )
        design = mapping(train, p)
        p["design_mean"] = design.mean(0)
        u, s, vt = np.linalg.svd(design - p["design_mean"], full_matrices=False)
        rhs = u.T @ (target - p["offset"])
        for alpha in (1, 10, 100, 1000):
            p["weights"] = vt.T @ ((s / (s * s + alpha))[:, None] * rhs)
            acts = policy_scores(valid, p).argmax(1)
            quality = benefit[np.arange(len(acts)), acts][informative].mean()
            if selected is None or quality > selected["validation_utility"]:
                selected = {**p, "validation_utility": float(quality), "alpha": alpha}
    return selected


def two(first, second):
    return torch.stack((first, second), dim=1)


def split_features(first, seconds, m, typ):
    return (
        two(first[m], first[m])
        if typ == "first"
        else torch.cat([two(first[m], s[m]) for s in seconds])
    )


def class_labels(rows):
    return np.array([r["state"][3] >= 0.64 for r in rows])


def check_rows(rows, splits=SPLITS):
    seen = set()
    for split, rg in rows.items():
        n, _, rep = splits[split]
        geo = {tuple(r["state"][:3]) for r in rg}
        assert len(geo) == n and seen.isdisjoint(geo) and len(rg) == n * rep * 2
        seen.update(geo)
        for b, t in zip(rg[::2], rg[1::2], strict=True):
            assert (
                b["state"][:3] == t["state"][:3]
                and b["state"][3] < 0.64 <= t["state"][3]
            )
            for k in ("first", "actions", "finish", "appearance", "group"):
                assert b[k] == t[k]


def get_nets(checkpoint, device):
    wm, meta = load_checkpoint(checkpoint, device)
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    gold = json.loads((checkpoint.parent / "scores.json").read_text())
    assert meta["step"] == 4096 and gold["checkpoint_sha256"]["extended"] == digest
    rand = build_scaled_world_model(4, MODEL_PRESETS["vit-tiny"], seed=99)
    return {
        "trained": wm.encoder.eval(),
        "random": rand.encoder.to(device).eval(),
    }, digest


def prepare(out, rows, nets, pca, dev, render_fn=render, teacher_utility=None, tensor_fn=input_tensor):
    first = {}
    desc = {}
    seconds = {}
    util = {}
    for s in ("fit", "validation"):
        first[s], _ = capture(rows[s], "first", nets, pca, dev, render_fn=render_fn, tensor_fn=tensor_fn)
        desc[s] = {m: descriptor(first[s][m], rows[s]) for m in MODELS}
        sec, utilities = [], []
        for k in ACTIONS:
            feat, u = capture(rows[s], k, nets, pca, dev, teacher=teacher_utility is None, render_fn=render_fn, tensor_fn=tensor_fn)
            if teacher_utility is not None:
                u = teacher_utility(rows[s][::2], k)
            sec.append(feat)
            utilities.append(u)
        seconds[s], util[s] = sec, np.column_stack(utilities)
        print(s, "menu features ready", flush=True)
    policies = {
        m: fit_policy(
            desc["fit"][m], desc["validation"][m], util["fit"], util["validation"]
        )
        for m in MODELS
    }
    heads, choices, val_scores = {}, {}, {}
    truth = {s: class_labels(rows[s]) for s in seconds}
    for m in MODELS:
        for typ in ("two", "first"):
            xy = {s: split_features(first[s], seconds[s], m, typ) for s in seconds}
            yy = {s: np.tile(y, 4 if typ == "two" else 1) for s, y in truth.items()}
            head, params = fit_head(xy, yy)
            heads[m, typ] = head
            choices[f"{m}_{typ}"] = params
            if typ == "two":
                val_scores[m] = logits(head, xy["validation"]).reshape(4, -1).T.copy()
            torch.save(
                {
                    "matrix": pca[m].cpu(),
                    "head_state_dict": head.state_dict(),
                    **params,
                },
                out / f"{m}_{typ}_head.pt",
            )
            del xy
        print(m, "supervised heads ready", flush=True)
    dump(out / "heads.json", choices)
    uv, _ = relative_utility(util["validation"])
    acc = np.stack(
        [
            (z >= choices[f"{m}_two"]["threshold"]) == truth["validation"][:, None]
            for m, z in val_scores.items()
        ]
    ).mean((0, 1))
    fixed = max(ACTIONS, key=lambda k: (acc[k], uv[:, k].mean(), -k))
    for s in ("validation", *EVAL):
        if s != "validation":
            first[s], _ = capture(rows[s], "first", nets, pca, dev, render_fn=render_fn, tensor_fn=tensor_fn)
            desc[s] = {m: descriptor(first[s][m], rows[s]) for m in MODELS}
        payload = {f"{m}_first": desc[s][m] for m in MODELS}
        payload["group"] = np.array([r["group"] for r in rows[s]])
        if s == "validation":
            payload.update(
                truth=truth[s], **{f"{m}_logits": v for m, v in val_scores.items()}
            )
        np.savez_compressed(out / f"{s}_policy_inputs.npz", **payload)
    info = {
        "fixed_action": fixed,
        "validation_fixed_accuracy": acc.tolist(),
        "policy_selection": {
            m: {k: p[k] for k in ("family", "alpha", "validation_utility")}
            for m, p in policies.items()
        },
    }
    return first, desc, heads, choices, policies, fixed, info


def commit(out, rows, desc, policies, fixed, secondary):
    extra = {}
    if secondary:
        from active_bore_task_policy import commit as secondary_commit

        extra = secondary_commit(out)
    by_split = {}
    for n, s in enumerate(EVAL):
        length = len(rows[s])
        act = {m: policy_scores(desc[s][m], policies[m]).argmax(1) for m in MODELS}
        act["fixed"] = np.full(length, fixed, dtype=int)
        act["uniform"] = (
            np.random.default_rng(75291 + n).integers(4, size=length // 2).repeat(2)
        )
        for k, values in extra.get(s, {}).items():
            assert k not in act
            act[k] = np.asarray(values)
        assert all(
            z.shape == (length,)
            and np.issubdtype(z.dtype, np.integer)
            and np.all((0 <= z) & (z < 4))
            for z in act.values()
        )
        by_split[s] = act
        dump(
            out / f"{s}_committed_choices.json", {k: v.tolist() for k, v in act.items()}
        )
    print("All held-out camera choices committed", flush=True)
    return by_split


def paired(hit, reference, draws):
    delta = hit.reshape(-1, 2).mean(1) - reference.reshape(-1, 2).mean(1)
    return {"gain": float(delta.mean()), "ci95": interval(delta, draws)}


def assess(out, split, rows, acts, first, nets, matrices, heads, params, dev, render_fn=render, tensor_fn=input_tensor):
    wanted = np.stack(list(acts.values()))
    # Only committed row/action pairs ever reach the renderer.
    acquired = {m: np.full((len(rows), 4), np.nan) for m in MODELS}
    counts = []
    for a in ACTIONS:
        idx = np.flatnonzero((wanted == a).any(0))
        counts.append(len(idx))
        if not len(idx):
            continue
        selected = [rows[i] for i in idx]
        second, _ = capture(selected, a, nets, matrices, dev, render_fn=render_fn, tensor_fn=tensor_fn)
        for m in MODELS:
            acquired[m][idx, a] = logits(heads[m, "two"], two(first[m][idx], second[m]))
    scores = {}
    calls = {}
    for p, seq in acts.items():
        calls[p] = {}
        for m in MODELS:
            z = acquired[m][np.arange(len(rows)), seq]
            assert np.isfinite(z).all()
            scores[f"{p}_{m}"] = z
            calls[p][m] = z >= params[f"{m}_two"]["threshold"]
    first_calls = {}
    for m in MODELS:
        z = logits(heads[m, "first"], two(first[m], first[m]))
        scores[f"first_{m}"] = z
        first_calls[m] = z >= params[f"{m}_first"]["threshold"]
    records = [
        {
            "group": r["group"],
            "state": r["state"],
            "choices": {p: int(v[i]) for p, v in acts.items()},
            "calls": {
                p: {m: bool(pred[i]) for m, pred in vals.items()}
                for p, vals in calls.items()
            },
            "first_only": {m: bool(v[i]) for m, v in first_calls.items()},
        }
        for i, r in enumerate(rows)
    ]
    dump(out / f"{split}_calls.json", records)
    print(split, "crossed calls ready", flush=True)
    y = class_labels(rows)
    hits = {}
    measures = {}
    for p, vals in {**calls, "first": first_calls}.items():
        for m, pred in vals.items():
            good = pred == y
            name = f"{p}_{m}"
            hits[name] = good
            measures[name] = {
                "n": len(y),
                "correct": int(good.sum()),
                "blind_correct": int(good[~y].sum()),
                "through_correct": int(good[y].sum()),
            }
    draws = np.random.default_rng(84022).integers(len(y) // 2, size=(4000, len(y) // 2))
    comparisons = {}
    for p in acts:
        for m in MODELS:
            key = f"{p}_{m}"
            for other in (f"fixed_{m}", f"uniform_{m}", f"first_{m}", f"random_{m}"):
                if key != other:
                    comparisons[f"{key}_minus_{other}"] = paired(
                        hits[key], hits[other], draws
                    )
        comparisons[f"{p}_trained_minus_{p}_random"] = paired(
            hits[f"{p}_trained"], hits[f"{p}_random"], draws
        )
    np.savez_compressed(out / f"{split}_scores.npz", **scores)
    return {
        "counts": measures,
        "paired": comparisons,
        "distinct_second_renders_by_action": counts,
        "action_histograms": {
            p: np.bincount(a, minlength=4).tolist() for p, a in acts.items()
        },
    }


def run(args):
    torch.set_num_threads(2)
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    nets, digest = get_nets(args.checkpoint, device)
    rows = {s: get_panel(s) for s in SPLITS}
    check_rows(rows)
    matrices = projection(rows["fit"], nets, device)
    first, desc, heads, params, policies, fixed, info = prepare(
        args.out, rows, nets, matrices, device
    )
    decisions = commit(args.out, rows, desc, policies, fixed, args.secondary)
    summary = {
        "checkpoint_sha256": digest,
        "offsets": ACTION_OFFSETS,
        "selection": info,
        "heads": params,
        "panels": {},
    }
    for split in ("reconstruction", "test", "confirmation"):
        summary["panels"][split] = assess(
            args.out,
            split,
            rows[split],
            decisions[split],
            first[split],
            nets,
            matrices,
            heads,
            params,
            device,
        )
    dump(args.out / "scores.json", summary)


def verify(out, panel_source=get_panel):
    summary = json.loads((out / "scores.json").read_text())
    params = summary["heads"]
    for s in EVAL:
        rows = panel_source(s)
        records = json.loads((out / f"{s}_calls.json").read_text())
        frozen = json.loads((out / f"{s}_committed_choices.json").read_text())
        matrix = np.stack(list(frozen.values()))
        acq = [int((matrix == a).any(0).sum()) for a in ACTIONS]
        panel = summary["panels"][s]
        assert panel["distinct_second_renders_by_action"] == acq
        logits_archive = np.load(out / f"{s}_scores.npz")
        decisions = {}
        truth = class_labels(rows)
        for record, r in zip(records, rows, strict=True):
            assert record["group"] == r["group"] and record["state"] == r["state"]
        for pol, actions in frozen.items():
            assert [r["choices"][pol] for r in records] == actions
        for name, count in panel["counts"].items():
            pol, model = name.rsplit("_", 1)
            if pol == "first":
                typ = "first"
                classified = [r["first_only"][model] for r in records]
            else:
                typ = "two"
                classified = [r["calls"][pol][model] for r in records]
            z = logits_archive[name]
            assert np.isfinite(z).all() and len(z) == len(truth)
            np.testing.assert_array_equal(
                z >= params[f"{model}_{typ}"]["threshold"], classified
            )
            h = np.asarray(classified) == truth
            assert (
                count["correct"] == h.sum()
                and count["through_correct"] == h[truth].sum()
                and count["blind_correct"] == h[~truth].sum()
            )
            decisions[name] = h
        draws = np.random.default_rng(84022).integers(
            len(truth) // 2, size=(4000, len(truth) // 2)
        )
        for key, comp in panel["paired"].items():
            lhs, rhs = key.split("_minus_")
            assert paired(decisions[lhs], decisions[rhs], draws) == comp
        print(
            s,
            "verified committed cameras, distinct captures, all crossed decisions and paired intervals.",
        )


def audit_acquisition(out):
    # Input choices and all downstream calls must have already been archived.
    verify(out)
    source = out.parent / "exp4_active_panel"
    results = {}
    for s in EVAL:
        actions = json.loads((out / f"{s}_committed_choices.json").read_text())
        utility = np.load(source / f"{s}_audit.npz")["utility"].astype(float)
        rel, informative = relative_utility(utility)
        n = len(utility)
        draws = np.random.default_rng(58903).integers(
            informative.sum(), size=(4000, informative.sum())
        )
        groups = np.arange(n).repeat(2)
        by_policy, chosen_scores = {}, {}
        for name, a in actions.items():
            assert len(a) == n * 2
            selected = utility[groups, a].reshape(n, 2).mean(1)
            relative = rel[groups, a].reshape(n, 2).mean(1)[informative]
            chosen_scores[name] = relative
            by_policy[name] = {
                "mean_rgb_difference": float(selected.mean()),
                "fraction_of_oracle_mean": float(
                    selected.mean() / utility.max(1).mean()
                ),
                "mean_relative_nonflat": float(relative.mean()),
                "relative_ci95": interval(relative, draws),
            }
        comparisons = {}
        for name in actions:
            for baseline in ("fixed", "uniform", "random"):
                if name != baseline:
                    delta = chosen_scores[name] - chosen_scores[baseline]
                    comparisons[f"{name}_minus_{baseline}"] = {
                        "gain": float(delta.mean()),
                        "ci95": interval(delta, draws),
                    }
        results[s] = {
            "informative_groups": int(informative.sum()),
            "groups": n,
            "measures": by_policy,
            "paired": comparisons,
        }
    dump(out / "camera_utility_audit.json", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu")
    p.add_argument("--checkpoint", type=Path, default=CKPT)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--secondary", action="store_true")
    p.add_argument("--verify-only", action="store_true")
    p.add_argument("--audit-only", action="store_true")
    args = p.parse_args()
    if args.audit_only:
        audit_acquisition(args.out)
    elif not args.verify_only:
        run(args)
    verify(args.out)
