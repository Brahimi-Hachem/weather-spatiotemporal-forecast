"""Training and prediction for the CST model."""
from __future__ import annotations

import copy

import numpy as np
import torch

from .config import Config
from .data import Samples, Scaler
from .losses import fd_sobolev_penalty, first_derivatives
from .model import CST


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _tensors(s: Samples, scaler: Scaler, device: torch.device):
    return (torch.from_numpy(scaler.x(s.X)).to(device), torch.from_numpy(s.coords).to(device),
            torch.from_numpy(scaler.y(s.y)).to(device))


def train_cst(train: Samples, val: Samples, scaler: Scaler, cfg: Config, seed: int,
              sobolev_weight: float | None = None) -> tuple[CST, dict]:
    """Train with Adam; keep the weights of the epoch with the best validation MSE (z-scored)."""
    device = get_device()
    torch.manual_seed(seed)
    np.random.seed(seed)
    w = cfg.train.sobolev_weight if sobolev_weight is None else sobolev_weight
    model = CST(train.X.shape[1], 2, cfg.model).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.train.lr)
    xtr, ctr, ytr = _tensors(train, scaler, device)
    xva, cva, yva = _tensors(val, scaler, device)
    g = torch.Generator(device="cpu").manual_seed(seed)
    best, best_state, history = float("inf"), None, {"train_loss": [], "val_mse": []}
    bs = cfg.train.batch_size
    for _ in range(cfg.train.epochs):
        model.train()
        perm = torch.randperm(len(ytr), generator=g).to(device)
        losses = []
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            if w > 0:
                x_b, n_rep = xtr[b], 1 + 2 * ctr.shape[1]
                pred, pen = fd_sobolev_penalty(
                    lambda c, x_b=x_b, n=n_rep: model(x_b.repeat(n, 1), c), ctr[b],
                    cfg.train.sobolev_order)
                loss = torch.mean((pred - ytr[b]) ** 2) + w * pen
            else:
                loss = torch.mean((model(xtr[b], ctr[b]) - ytr[b]) ** 2)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        model.eval()
        with torch.no_grad():
            val_mse = float(torch.mean((model(xva, cva) - yva) ** 2))
        history["train_loss"].append(float(np.mean(losses)))
        history["val_mse"].append(val_mse)
        if val_mse < best:
            best, best_state = val_mse, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    history["best_val_mse"] = best
    return model.eval(), history


def predict_cst(model: CST, s: Samples, scaler: Scaler, batch: int = 4096) -> np.ndarray:
    device = next(model.parameters()).device
    x, c, _ = _tensors(s, scaler, device)
    out = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            out.append(model(x[i:i + batch], c[i:i + batch]).cpu().numpy())
    return scaler.y_inv(np.concatenate(out))


def roughness(model: CST, s: Samples, scaler: Scaler, max_n: int = 5000) -> dict:
    """Mean squared first derivative of the (z-scored) prediction w.r.t. lat/10, lon/10 and day.

    Lower = smoother in space/time. Used to check whether the Sobolev term really smooths.
    """
    device = next(model.parameters()).device
    n = min(len(s), max_n)
    idx = np.linspace(0, len(s) - 1, n).astype(int)
    x, c, _ = _tensors(s.subset(idx), scaler, device)
    c = c.clone().requires_grad_(True)
    d = first_derivatives(model(x, c), c)  # (n, 2, 3)
    m = (d**2).mean(0).detach().cpu().numpy()  # (2, 3)
    return {"T2M": {"lat": float(m[0, 0]), "lon": float(m[0, 1]), "time": float(m[0, 2])},
            "PRECTOTCORR": {"lat": float(m[1, 0]), "lon": float(m[1, 1]), "time": float(m[1, 2])}}
