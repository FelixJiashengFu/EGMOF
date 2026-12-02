"""Prop2Desc diffusion: noise schedule algebra, scaler round trips, sampling shapes."""

from __future__ import annotations

import math

import pytest
import torch

from egmof.prop2desc.model import Prop2Desc
from egmof.prop2desc.scheduler import BetaScheduler
from egmof.prop2desc.utils import Scaler


def test_schedule_is_zero_prepended():
    s = BetaScheduler(timestep=1000)
    assert s.betas.shape == (1001,)
    assert s.betas[0] == 0 and s.alphas_cumprod[0] == 1
    assert math.isclose(s.betas[1].item(), 1e-4, rel_tol=1e-5)
    assert math.isclose(s.betas[-1].item(), 0.02, rel_tol=1e-5)
    # abar_T is tiny: x_T is (almost) pure noise, which is what sampling starts from.
    assert s.alphas_cumprod[-1] < 1e-4


def test_sigma_is_posterior_std():
    s = BetaScheduler(timestep=1000)
    assert s.sigmas[1] == 0, "no noise is added on the last reverse step"
    t = 400
    var = s.betas[t] * (1 - s.alphas_cumprod[t - 1]) / (1 - s.alphas_cumprod[t])
    assert torch.isclose(s.sigmas[t] ** 2, var)
    assert s.sigmas[t] ** 2 <= s.betas[t]


def test_q_sample_matches_closed_form_statistics():
    torch.manual_seed(0)
    s = BetaScheduler(timestep=1000)
    x0 = torch.full((20000, 1, 4), 2.0)
    t = torch.full((20000,), 300, dtype=torch.long)
    xt = s.q_sample(x0, t, torch.randn_like(x0))
    abar = s.alphas_cumprod[300]
    assert torch.allclose(xt.mean(), 2.0 * abar.sqrt(), atol=0.02)
    assert torch.allclose(xt.std(), (1 - abar).sqrt(), atol=0.02)


def test_unknown_schedule_rejected():
    with pytest.raises(ValueError):
        BetaScheduler(timestep=10, scheduler_mode="quadratic")


def _scaler(**kw):
    return Scaler(mode="standard", mean=[1.0, 0.0], std=[2.0, 0.0], target_mean=10.0, target_std=5.0, **kw)


def test_scaler_roundtrip_and_eps():
    sc = _scaler()
    x = torch.tensor([[3.0, 3e-6]])
    z = sc.encode(batch=x)
    # The zero-std column is divided by eps = 1e-6, so a 3e-6 deviation becomes ~3.
    # (Had the column mean been 2.0, float32 rounding of 2.000003 alone would shift this
    # by ~0.1: a zero-variance column amplifies every rounding error by 1e6.)
    assert torch.allclose(z[0, 1], torch.tensor(3.0), atol=1e-3)
    assert torch.allclose(sc.decode(batch=z), x, atol=1e-6)
    t = sc.encode(target=torch.tensor([20.0]))
    assert torch.allclose(sc.decode(target=t), torch.tensor([20.0]))


def test_conditional_sampling_shapes():
    torch.manual_seed(0)
    scaler_value = {"mean": [0.0] * 183, "std": [1.0] * 183, "target_mean": 15.0, "target_std": 7.5}
    m = Prop2Desc(in_channels=8, timestep=5, lr=1e-3, dim=183, dim_mults=[1, 2],
                  condition="numeric", scaler_mode="standard", scaler_value=scaler_value).eval()
    out = m.sample(num_samples=3, target=25.0)
    assert out.shape == (3, 1, 183)  # EGMOF.generate squeezes the channel axis later
    assert torch.isfinite(out).all()
    traj = m.sample(num_samples=2, target=25.0, return_trajectory=True)
    assert len(traj) == 6  # x_T plus one entry per reverse step
    loss = m.diffusion_loss(torch.randn(4, 183), torch.randn(4, 1))
    assert loss.ndim == 0 and torch.isfinite(loss)
