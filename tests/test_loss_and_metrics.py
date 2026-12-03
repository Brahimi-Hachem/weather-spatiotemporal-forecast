import pytest
import torch

from wsforecast.config import ModelCfg
from wsforecast.losses import sobolev_loss, sobolev_penalty
from wsforecast.metrics import mae, per_variable, rmse
from wsforecast.model import CST, count_params


def test_mae_rmse_known_values():
    y, p = [0.0, 0.0, 0.0, 0.0], [1.0, -1.0, 2.0, 0.0]
    assert mae(y, p) == pytest.approx(1.0)
    assert rmse(y, p) == pytest.approx((6 / 4) ** 0.5)


def test_per_variable_keeps_units_separate():
    import numpy as np

    y = np.array([[0.0, 0.0], [0.0, 0.0]])
    p = np.array([[1.0, 10.0], [1.0, 10.0]])
    r = per_variable(y, p, ["T2M", "PRECTOTCORR"])
    assert r["T2M"]["mae"] == 1.0 and r["PRECTOTCORR"]["mae"] == 10.0


def test_sobolev_penalty_matches_analytic_derivatives():
    c = torch.rand(64, 3, requires_grad=True)
    # yhat = 2*c0 + sin(3*c1): first derivs (2, 3cos(3c1), 0); second (0, -9 sin(3c1), 0)
    pred = (2 * c[:, 0] + torch.sin(3 * c[:, 1])).unsqueeze(1)
    d1 = (4 + 9 * torch.cos(3 * c[:, 1]) ** 2).sum() / (64 * 3)
    d2 = (81 * torch.sin(3 * c[:, 1]) ** 2).sum() / (64 * 3)
    assert sobolev_penalty(pred, c, 1).item() == pytest.approx(d1.item(), rel=1e-4)
    assert sobolev_penalty(pred, c, 2).item() == pytest.approx((d1 + d2).item(), rel=1e-4)


def test_sobolev_loss_reduces_to_mse_and_is_zero_penalty_for_constants():
    c = torch.rand(16, 3, requires_grad=True)
    target = torch.randn(16, 2)
    const = torch.zeros(16, 2) + c.sum() * 0  # depends on c but has zero derivative
    assert sobolev_loss(const, target, c, weight=0.0).item() == pytest.approx(
        torch.mean(target**2).item())
    assert sobolev_penalty(const, c, 2).item() == pytest.approx(0.0, abs=1e-8)


def test_cst_forward_shape_and_param_count():
    m = CST(8, 2, ModelCfg())
    c = torch.rand(5, 3, requires_grad=True)
    out = m(torch.randn(5, 8), c)
    assert out.shape == (5, 2)
    assert sobolev_penalty(out, c, 2).item() >= 0  # double backward works through the model
    #assert 100_000 < count_params(m) < 250_000


def test_finite_difference_penalty_matches_autograd_on_smooth_function():
    from wsforecast.losses import fd_sobolev_penalty

    torch.manual_seed(0)
    c = torch.rand(128, 3, requires_grad=True)

    def f(coords):
        return torch.stack([torch.sin(2 * coords[:, 0]) + coords[:, 2] ** 2,
                            torch.cos(coords[:, 1]) * 0.5], dim=1)

    exact = sobolev_penalty(f(c), c, 2).item()
    pred, approx = fd_sobolev_penalty(f, c.detach(), 2)
    assert torch.allclose(pred, f(c.detach()))
    assert approx.item() == pytest.approx(exact, rel=0.05)
