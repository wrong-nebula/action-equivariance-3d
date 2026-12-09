"""Known-answer unit tests for `cleanjepa_primitives` (`SVReg`, `SlowSVReg`, `ConvEncoder`, `probed_rollout_r2`)."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

THIS_DIR = Path(__file__).resolve().parent.parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from cleanjepa_primitives import (  # noqa: E402
    ConvEncoder,
    SlowSVReg,
    SVReg,
    distance_rank_correlation,
    make_conv_jepa_world_model,
    multistep_rollout_loss,
    participation_ratio,
    probed_rollout_r2,
    trajectory_jaggedness,
)


def test_svreg_and_slow_svreg_known_answers() -> None:
    torch.manual_seed(0)
    reg = SVReg(num_proj=512, target_std=1.0)
    # Collapsed zero tensor incurs exact (1 - sqrt(eps))^2 = (1 - 0.01)^2 = 0.9801; wide Gaussian -> 0.0
    l_zero, _ = reg(torch.zeros(32, 4, 16))
    l_wide, _ = reg(torch.randn(64, 4, 16) * 2.5)
    assert abs(float(l_zero) - (1.0 - 1e-2) ** 2) < 1e-5
    assert float(l_wide) < 1e-4

    # SlowSVReg slowness term is invariant to positive scalar rescaling of slow channels
    slow = SlowSVReg(num_proj=256, svreg_weight=0.0, slow_weight=1.0, slow_frac=0.25, eps=1e-10)
    x = torch.randn(16, 6, 32)
    l1, _ = slow(x)
    l2, _ = slow(x * 7.5)
    assert abs(float(l1) - float(l2)) < 1e-5


def test_conv_wm_param_budget_and_multistep_grad_flow() -> None:
    torch.manual_seed(7)
    enc = ConvEncoder(img_size=64, in_chans=3, embed_dim=128, channels=(32, 44, 56, 48), blocks_per_stage=(1, 1, 1, 0))
    wm = make_conv_jepa_world_model(
        encoder=enc,
        action_dim=4,
        embed_dim=128,
        history_size=2,
        head_mode="gated_residual",
        gate_init=0.1,
        predictor_depth=2,
        predictor_mlp_dim=192,
        use_projector=False,
    )
    n_params = sum(p.numel() for p in wm.parameters())
    assert 450_000 <= n_params <= 480_000, f"Unexpected param count {n_params}"

    px = torch.randn(4, 6, 3, 64, 64)
    ac = torch.randn(4, 5, 4)
    emb = wm.encode_pixels(px)
    loss, per_step = multistep_rollout_loss(wm, emb, ac, init_steps=2, stop_grad_target=False)
    assert per_step.shape == (4,)
    loss.backward()
    assert wm.encoder.head.weight.grad is not None and wm.encoder.head.weight.grad.abs().sum() > 0
    assert wm.pred_head.gate.grad is not None and wm.pred_head.gate.grad.abs().sum() > 0


def test_evaluation_diagnostics_and_probed_rollout_r2() -> None:
    torch.manual_seed(11)
    # Isotropic 4D subspace inside 16D -> participation ratio ~ 4
    u, _ = torch.linalg.qr(torch.randn(16, 4))
    z_sub = (torch.randn(512, 4) @ u.T)
    pr = float(participation_ratio(z_sub))
    assert 3.5 <= pr <= 4.5

    # Straight constant-velocity line has jaggedness == 1.0; alternating zig-zag > 1.5
    t = torch.linspace(0.0, 1.0, 12).view(1, 12, 1).expand(4, 12, 8)
    assert abs(float(trajectory_jaggedness(t)) - 1.0) < 1e-5
    zig = ((-1.0) ** torch.arange(12).float()).view(1, 12, 1).expand(4, 12, 8)
    assert float(trajectory_jaggedness(zig)) > 1.8

    # Isometric map has Spearman distance rank correlation == 1.0
    s = torch.randn(40, 3)
    q, _ = torch.linalg.qr(torch.randn(8, 3))
    rho = distance_rank_correlation(s @ q.T, s)
    assert rho["rho_all"] > 0.999 and rho["rho_near"] > 0.999

    # Probed rollout R^2 shape & exact linear readout check across K = 8 steps (M_tr = 144 >> D = 32)
    enc = ConvEncoder(img_size=32, in_chans=3, embed_dim=32, channels=(16, 24, 32, 32), blocks_per_stage=(0, 0, 0, 0))
    wm = make_conv_jepa_world_model(encoder=enc, action_dim=3, embed_dim=32, history_size=2, predictor_mlp_dim=64)
    tr_px = torch.randn(48, 3, 3, 32, 32)
    with torch.no_grad():
        tr_z = wm.encode_pixels(tr_px)
    tr_y = tr_z[..., :2] * 2.0 + 1.0
    te_px = torch.randn(16, 10, 3, 32, 32)
    te_ac = torch.randn(16, 9, 3)
    with torch.no_grad():
        te_y = wm.encode_pixels(te_px)[..., :2] * 2.0 + 1.0
    res = probed_rollout_r2(wm, tr_z, tr_y, te_px, te_ac, te_y, init_steps=2, ridge=1e-4)
    assert res["rollout_r2_per_step"].shape == (8,)
    assert float(res["encoder_r2_per_step"].mean()) > 0.995
