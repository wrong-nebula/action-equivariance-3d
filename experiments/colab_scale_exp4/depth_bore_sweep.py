"""Change only blind depth after training and measure responses on the same stocks."""
import json
from pathlib import Path

import numpy as np
import torch

from active_bore_classifier import get_nets
from bore_patch_mil import ROOT, CKPT
from depth_bore_classifier import capture, score_captures
from depth_bore_panel import get_panel
from depth_bore_tune import DepthReadout, prefix, predict, tensor

OUT = ROOT / "results/depth_bore_followup"
FROZEN = ROOT / "results/exp4_depth_bores"
TUNED = ROOT / "results/exp4_depth_tuned"
STEPS = (.27, .35, .43)


def interval(values):
    rng = np.random.default_rng(624917)
    values = np.asarray(values)
    boot = rng.choice(values, (6000, len(values))).mean(1)
    return [float(values.mean()), *np.quantile(boot, [.025, .975]).tolist()]


def compare(x):
    endpoints = x[:, -1] - x[:, 0]
    return dict(response=interval(endpoints), order_accuracy=interval((endpoints > 0) + .5 * (endpoints == 0)),
                mae=interval(np.abs(x - np.asarray(STEPS)).mean(1)))


@torch.no_grad()
def run(device):
    torch.set_num_threads(2)
    confirm = get_panel("confirmation")
    sweep = [dict(r, state=[*r["state"][:3], d]) for r in confirm[::2][:64] for d in STEPS]
    # Verify the circular upper bound for first/exit blockage and the polygon's
    # inscribed diameter for positive visibility of even the deepest blind floor.
    for r in sweep:
        dia = 2 * r["state"][2]
        t1, t2 = [np.tan(np.radians(r[v][1])) for v in ("first", "second")]
        assert r["state"][3] / t1 > dia and .64 / t2 > dia
        assert r["state"][3] / t2 < dia * np.cos(np.pi / 24)
    references = confirm[:8]
    rows = sweep + references
    images = [np.concatenate([capture(None, rows[i:i+16], v) for i in range(0, len(rows), 16)])
              for v in ("first", "second")]
    nets, _ = get_nets(CKPT, device)
    records = {mode: json.loads((path / "confirmation_calls.json").read_text())
               for mode, path in (("tuned", TUNED), ("frozen", FROZEN))}
    configs = json.loads((TUNED / "selections.json").read_text())["selections"]
    raw, summary = {}, {}
    for name, encoder in nets.items():
        packed = []
        for i in range(0, len(rows), 24):
            packed.append(torch.stack([prefix(encoder, tensor(rgb[i:i+24], device)).half().cpu()
                                       for rgb in images], dim=1))
        features = torch.cat(packed)
        for metric in (True, False):
            fk = name + ("_depth" if metric else "_topology")
            snap = torch.load(FROZEN / f"{fk}_head.pt", weights_only=True, map_location="cpu")
            frozen = score_captures(encoder, snap, *images, device=device)
            tk = "tuned_" + name + ("" if metric else "_topology")
            tuned = DepthReadout(encoder).to(device)
            tuned.load_state_dict(torch.load(TUNED / f"{tk}.pt", weights_only=True, map_location="cpu"))
            z, b = predict(tuned, features, device)
            cut = configs[tk]["selected"]["threshold"]
            thr_called = z >= cut
            estimates = {fk: frozen["depth"], tk: np.where(thr_called, .64, b),
                         tk + "_conditional_blind": b}
            for key, depth in estimates.items():
                x = depth[:len(sweep)].reshape(-1, 3).astype(float)
                raw[key] = x
                summary[key] = compare(x)
            for i in range(len(references)):
                a = records["tuned"][i]["arms"][tk]
                f = records["frozen"][i]["arms"][fk]
                k = i + len(sweep)
                assert abs(float(b[k])-a["blind_depth"]) < .002
                assert abs(float(frozen["depth"][k])-f["depth"]) < .002
                assert thr_called[k] == a["through"] and frozen["through"][k] == f["through"]
    np.savez_compressed(OUT / "sweep_predictions.npz", state=[r["state"] for r in sweep], **raw)
    (OUT / "sweep.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    run(torch.device("mps"))
