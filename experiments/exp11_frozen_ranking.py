"""Family-held-out visual reranking of the frozen Experiment 16 search traces."""

import argparse
import gzip
import hashlib
import json
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

import exp11_candidate_audit as audit
import numpy as np

EXP = Path(__file__).resolve().parent
POOLS = EXP / "results/exp16_steep_arch"
DEFAULT_OUT = EXP / "results/exp11_frozen_ranking"
METHODS = ("dinov2_forma_jepa", "forma_dfm_tiny")
SIZE = 224
RIDGE = 1.0


def rows(path):
    with gzip.open(path, "rt") as f:
        return list(map(json.loads, f))


def load_pool(trial):
    path = POOLS / trial
    campaigns = {m: defaultdict(dict) for m in METHODS}
    bases, requests = {}, {}
    for m, it, i, _, req, _ in rows(path / "proposals.jsonl.gz"):
        if m not in METHODS:
            continue
        k = audit.key(req)
        if it == 0:
            assert bases.setdefault(i, k) == k
        requests[k] = req
        campaigns[m][i].setdefault(k, None)
    campaigns["union"] = {
        i: dict.fromkeys(k for m in METHODS for k in campaigns[m][i]) for i in bases
    }
    verdicts = {
        audit.key(r): bool(v) for r, v in rows(path / "candidate_verdicts.jsonl.gz")
    }
    old = json.loads((path / "selected.json").read_text())
    selected = {m: {i: audit.key(q) for i, q, _ in old[m]} for m in METHODS}
    for m in METHODS:
        for i, req, flag in old[m]:
            assert selected[m][i] in campaigns[m][i]
            assert verdicts[audit.key(req)] == flag
    assert len(bases) == 35 and all(not verdicts[k] for k in bases.values())
    return bases, requests, campaigns, verdicts, selected


def render(requests, tmp):
    path = tmp / "req.json"
    path.write_text(json.dumps(requests))
    subprocess.run(
        [
            audit.BIN,
            "eval-morph-batch",
            "--req",
            path,
            "--out",
            tmp,
            "--size",
            str(SIZE),
        ],
        check=True,
        capture_output=True,
    )
    return np.fromfile(tmp / "pixels.bin", dtype=np.uint8).reshape(
        len(requests), 4, SIZE, SIZE, 3
    )


def cells(x, grid):
    n, h, w = x.shape[:3]
    return x.reshape(n, grid, h // grid, grid, w // grid, -1).mean(axis=(2, 4)).ravel()


def describe(before, after):
    # Four aligned 224px views. Preserve subcell edits as mean signed and
    # absolute changes; a second channel counts visibly changed pixels.
    diff = (after.astype(np.float32) - before) / 255.0
    signed = diff.mean(axis=-1)
    magnitude = np.abs(diff).mean(axis=-1)
    visible = np.max(np.abs(diff), axis=-1) > 4 / 255
    grad_h = np.abs(np.diff(signed, axis=1, append=signed[:, -1:]))
    grad_w = np.abs(np.diff(signed, axis=2, append=signed[:, :, -1:]))
    fields = np.stack([signed, magnitude, visible, grad_h, grad_w], axis=-1)
    # Include signed channel changes to distinguish the color-coded section heights.
    return np.concatenate([cells(fields, 4), cells(diff, 2)]).astype(np.float32)


def make_features(pools, cache):
    bases, requests, owners = {}, {}, {}
    for starts, reqs, campaigns, _, _ in pools.values():
        for i, k in starts.items():
            assert bases.setdefault(i, k) == k
        for i, keys in campaigns["union"].items():
            for k in keys:
                assert owners.setdefault(k, i) == i
        requests.update(reqs)
    keys = list(requests)
    signature = hashlib.sha256(repr(keys).encode()).hexdigest()
    if cache.exists():
        with np.load(cache) as data:
            assert data["signature"].item() == signature
            return dict(zip(keys, data["features"], strict=True)), dict(
                zip(keys, data["hashes"].tolist(), strict=True)
            )
    features, hashes = [], []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        baseline_images = dict(
            zip(bases, render([requests[k] for k in bases.values()], tmp), strict=True)
        )
        for start in range(0, len(keys), 24):
            batch = keys[start : start + 24]
            images = render([requests[k] for k in batch], tmp)
            for k, after in zip(batch, images, strict=True):
                before = baseline_images[owners[k]]
                features.append(describe(before, after))
                hashes.append(hashlib.sha256(after).hexdigest())
            if start % 480 == 0:
                print(
                    f"Rendered {start + len(batch)}/{len(keys)} unique requests",
                    flush=True,
                )
    np.savez_compressed(
        cache, signature=signature, features=np.array(features), hashes=hashes
    )
    return dict(zip(keys, features, strict=True)), dict(zip(keys, hashes, strict=True))


def fit(train, campaign, truth, features, hashes, blocked_images):
    # Each train part contributes equal mass. Within a part, use the exact
    # expected moments for all pass/fail difference vectors (uniform pairs).
    groups = []
    for i in train:
        keys = [k for k in campaign[i] if hashes[k] not in blocked_images]
        yes = [features[k] for k in keys if truth[k]]
        no = [features[k] for k in keys if not truth[k]]
        if yes and no:
            groups.append((np.asarray(yes, dtype=float), np.asarray(no, dtype=float)))
    assert groups
    # Normalize on training differences only. Floor the scale so sparse pixel
    # changes in a single train family cannot dominate unfamiliar shapes.
    cov = np.zeros((groups[0][0].shape[1],) * 2)
    moment = np.zeros(len(cov))
    for pos, neg in groups:
        u, v = pos.mean(0), neg.mean(0)
        cov += (
            pos.T @ pos / len(pos)
            + neg.T @ neg / len(neg)
            - np.outer(u, v)
            - np.outer(v, u)
        )
        moment += u - v
    cov /= len(groups)
    moment /= len(groups)
    variance = np.diag(cov).clip(1e-8)
    return np.linalg.solve(cov + RIDGE * np.diag(variance), moment)


def benchmark(pool, features, hashes, split, optical=None):
    if optical is None:
        optical = features
    bases, requests, campaigns, truth, old = pool
    cohort = sorted(bases)
    family = {i: requests[bases[i]]["family_id"] for i in cohort}
    group = family if split == "family" else {i: i for i in cohort}
    decisions = defaultdict(list)
    for g in sorted(set(group.values())):
        train = [i for i in cohort if group[i] != g]
        test = [i for i in cohort if group[i] == g]
        if split == "family":
            assert {family[i] for i in train}.isdisjoint(family[i] for i in test)
        protected = {hashes[k] for i in test for k in campaigns["union"][i]}
        w = fit(train, campaigns["union"], truth, features, hashes, protected)
        for m, campaign in campaigns.items():
            for i in test:
                keys = list(campaign[i])
                # max() preserves trace order on ties, including unchanged originals.
                k = max(keys, key=lambda k: float(features[k] @ w))
                # A parameter-free pixel comparator chooses the greatest average RGB change.
                most_changed = max(
                    keys,
                    key=lambda q: (
                        optical[q][: 4 * 4 * 4 * 5].reshape(-1, 5)[:, 1].mean()
                    ),
                )
                outcomes_by_image = defaultdict(set)
                for q in keys:
                    outcomes_by_image[hashes[q]].add(truth[q])
                mixed_images = sum(
                    len(flags) > 1 for flags in outcomes_by_image.values()
                )
                decisions[m].append(
                    {
                        "most_changed": truth[most_changed],
                        "most_changed_request": requests[most_changed],
                        "legacy_single": truth[
                            old["forma_dfm_tiny" if m == "union" else m][i]
                        ],
                        "mixed_images": mixed_images,
                        "part": i,
                        "family": family[i],
                        "index": keys.index(k),
                        "chosen_request": requests[k],
                        "ranker": truth[k],
                        "oracle": any(truth[q] for q in keys),
                        "original": (
                            truth[old[m][i]]
                            if m in old
                            else any(truth[old[n][i]] for n in METHODS)
                        ),
                        "uniform": sum(truth[q] for q in keys) / len(keys),
                        "unique_candidates": len(keys),
                    }
                )
    report = {}
    for m, records in decisions.items():
        records.sort(key=lambda r: r["part"])

        def count(t, records=records):
            return sum(r[t] for r in records)

        report[m] = {
            "original": count("original"),
            "legacy_single": count("legacy_single"),
            "ranker": count("ranker"),
            "oracle": count("oracle"),
            "most_changed": count("most_changed"),
            "mixed_images": count("mixed_images"),
            "uniform_expected": count("uniform"),
            "gained": [r["part"] for r in records if r["ranker"] and not r["original"]],
            "lost": [r["part"] for r in records if r["original"] and not r["ranker"]],
            "decisions": records,
        }
    return report


def check_against_search(trial, methods):
    prior = json.loads((POOLS / trial / "summary.json").read_text())
    for m, row in methods.items():
        old = prior["either_learned_critic"] if m == "union" else prior["methods"][m]
        for metric, old_metric in (("original", "selected"), ("oracle", "reachable")):
            actual = sorted(r["part"] for r in row["decisions"] if r[metric])
            assert actual == sorted(old[old_metric]), (trial, m, metric)
        legacy = prior["methods"]["forma_dfm_tiny" if m == "union" else m]
        assert [r["part"] for r in row["decisions"] if r["legacy_single"]] == sorted(
            legacy["selected"]
        )
        assert row["ranker"] == row["original"] + len(row["gained"]) - len(row["lost"])


def run(out):
    out.mkdir(exist_ok=True, parents=True)
    pools = {t: load_pool(t) for t in ("fixed", "raised")}
    features, hashes = make_features(pools, out / "pixel_features.npz")
    result = {
        "trials": {},
        "ridge": RIDGE,
        "views": 4,
        "native_size": SIZE,
        "rendered_unique": len(features),
        "frozen_inputs_sha256": {
            trial: {
                f: hashlib.sha256((POOLS / trial / f).read_bytes()).hexdigest()
                for f in (
                    "proposals.jsonl.gz",
                    "candidate_verdicts.jsonl.gz",
                    "selected.json",
                )
            }
            for trial in pools
        },
    }
    for t, pool in pools.items():
        result["trials"][t] = {
            split: benchmark(pool, features, hashes, split)
            for split in ("family", "part")
        }
        for split, methods in result["trials"][t].items():
            check_against_search(t, methods)
            print(
                t,
                split,
                {
                    m: (r["original"], r["ranker"], r["oracle"])
                    for m, r in methods.items()
                },
                flush=True,
            )
    (out / "ranking.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    run(p.parse_args().out)
