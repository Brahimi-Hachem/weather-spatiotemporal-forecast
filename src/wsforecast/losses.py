"""Sobolev loss: MSE plus a penalty on derivatives of the prediction w.r.t. the continuous
coordinates (lat, lon, time). It discourages predictions that change sharply in space and time.

penalty = mean over outputs of [ mean(|grad yhat|^2) + (order 2) mean(diag Hessian of yhat ^2) ]
Only the diagonal of the Hessian (pure second derivatives) is used, to keep it cheap.
Supported orders: 1 and 2.

Two implementations of the same penalty:
- `sobolev_penalty` : exact, uses autograd double backward. Correct but ~40x slower per step
  for order 2 on this model (3 coordinates x 2 outputs of nested gradients).
- `fd_sobolev_penalty` : central finite differences from one batched forward pass at
  coordinate +/- step. Used for training. Agrees with the exact version on smooth functions
  (see tests), and is only a smoothness regulariser, so small discretisation error is fine.
"""
from __future__ import annotations

from collections.abc import Callable

import torch


def _grad(scalar_sum: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
    if not scalar_sum.requires_grad:  # e.g. derivative of a linear function is constant
        return torch.zeros_like(coords)
    g = torch.autograd.grad(scalar_sum, coords, create_graph=True, allow_unused=True)[0]
    return torch.zeros_like(coords) if g is None else g


def first_derivatives(pred: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
    """d pred_j / d coord_c per sample, shape (B, O, C)."""
    return torch.stack([_grad(pred[:, j].sum(), coords) for j in range(pred.shape[1])], dim=1)


def sobolev_penalty(pred: torch.Tensor, coords: torch.Tensor, order: int = 2) -> torch.Tensor:
    """pred (B, O) must be computed from `coords` (B, C) with coords.requires_grad=True."""
    if order not in (1, 2):
        raise ValueError("order must be 1 or 2")
    d1 = first_derivatives(pred, coords)  # (B, O, C)
    total = (d1**2).mean()
    if order == 2:
        d2 = torch.stack(
            [torch.stack([_grad(d1[:, j, c].sum(), coords)[:, c] for c in range(coords.shape[1])],
                         dim=1) for j in range(pred.shape[1])], dim=1)  # (B, O, C)
        total = total + (d2**2).mean()
    return total


def sobolev_loss(pred: torch.Tensor, target: torch.Tensor, coords: torch.Tensor,
                 weight: float = 0.03, order: int = 2) -> torch.Tensor:
    mse = torch.mean((pred - target) ** 2)
    if weight == 0:
        return mse
    return mse + weight * sobolev_penalty(pred, coords, order)


# step sizes in coordinate units: lat/10 deg, lon/10 deg, days (0.05 = 0.5 degree, 0.25 = 6 h)
DEFAULT_STEPS = (0.05, 0.05, 0.25)


def fd_sobolev_penalty(model_fn: Callable[[torch.Tensor], torch.Tensor], coords: torch.Tensor,
                       order: int = 2, steps: tuple[float, ...] = DEFAULT_STEPS
                       ) -> tuple[torch.Tensor, torch.Tensor]:
    """Finite-difference version of `sobolev_penalty`.

    model_fn maps coords (B, C) -> pred (B, O) (features captured in a closure; it is called
    once on a batch of (1 + 2C) * B rows). Returns (pred at coords, penalty).
    """
    if order not in (1, 2):
        raise ValueError("order must be 1 or 2")
    b, n_c = coords.shape
    shifts = [torch.zeros(n_c, device=coords.device)]
    for c in range(n_c):
        for sign in (1.0, -1.0):
            e = torch.zeros(n_c, device=coords.device)
            e[c] = sign * steps[c]
            shifts.append(e)
    all_pred = model_fn(torch.cat([coords + e for e in shifts], dim=0))
    p0, rest = all_pred[:b], all_pred[b:].reshape(n_c, 2, b, -1)  # [coord, (+,-), B, O]
    plus, minus = rest[:, 0], rest[:, 1]
    h = torch.tensor(steps, device=coords.device).view(n_c, 1, 1)
    d1 = (plus - minus) / (2 * h)
    total = (d1**2).mean()
    if order == 2:
        d2 = (plus - 2 * p0.unsqueeze(0) + minus) / h**2
        total = total + (d2**2).mean()
    return p0, total
