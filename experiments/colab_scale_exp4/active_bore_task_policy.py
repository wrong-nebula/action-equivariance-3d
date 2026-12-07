"""Choose the second camera from one image using a validation-calibrated readout margin."""
from pathlib import Path
import numpy as np


ENCODERS = ("trained", "random")
SPLITS = ("test", "confirmation", "reconstruction")


def teacher_margins(calibration):
    truth = calibration["truth"]
    groups = calibration["group"]
    assert np.all(truth[1::2]) and not np.any(truth[::2])
    np.testing.assert_array_equal(groups[::2], groups[1::2])
    targets = []
    for name in ENCODERS:
        scores = calibration[name + "_logits"].astype(float)
        assert scores.shape == (len(truth), 4)
        margins = scores[1::2] - scores[::2]
        centered = margins - margins.mean(axis=1, keepdims=True)
        targets.append(centered / max(np.sqrt(np.mean(centered**2)), 1e-6))
    return np.mean(targets, axis=0)


def fit_ridge(features, target):
    pairs = features.astype(float).reshape(len(target), 2, -1).mean(axis=1)
    mu = pairs.mean(axis=0)
    sd = pairs.std(axis=0).clip(1e-6)
    x = (pairs - mu) / sd
    _, scale, vt = np.linalg.svd(x, full_matrices=False)
    keep = min(12, np.count_nonzero(scale > 1e-6))
    basis = vt[:keep].T * (np.sqrt(len(x)) / scale[:keep])
    x = x @ basis
    intercept = target.mean(axis=0)
    coef = np.linalg.solve(x.T @ x + 12 * np.eye(keep), x.T @ (target - intercept))
    return mu, sd, basis, coef, intercept


def commit(out: Path):
    destination = out.parent / "active_bore_followup"
    destination.mkdir(exist_ok=True, parents=True)
    with np.load(out / "validation_policy_inputs.npz") as calibration:
        target = teacher_margins(calibration)
        fits = {name: fit_ridge(calibration[name + "_first"], target) for name in ENCODERS}
    choices = {}
    for split in SPLITS:
        choices[split] = {}
        predictions = {}
        with np.load(out / f"{split}_policy_inputs.npz") as obs:
            for name in ENCODERS:
                mu, sd, basis, coef, intercept = fits[name]
                x = obs[name + "_first"].astype(float)
                predicted = ((x - mu) / sd) @ basis @ coef + intercept
                assert predicted.shape == (len(x), 4) and np.isfinite(predicted).all()
                key = "task_" + name
                predictions[key] = predicted
                choices[split][key] = predicted.argmax(axis=1)
            np.savez_compressed(destination / f"{split}_task_preferences.npz",
                                group=obs["group"], **predictions)
    return choices
