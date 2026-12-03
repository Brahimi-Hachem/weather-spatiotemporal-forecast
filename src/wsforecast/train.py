
"""Training and prediction for the CST model."""
from __future__ import annotations

import copy
import time

import numpy as np
import torch

from .config import Config
from .data import TARGETS, Samples, Scaler
from .losses import fd_sobolev_penalty, first_derivatives
from .model import CST, count_params


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _tensors(s: Samples, scaler: Scaler, device: torch.device):
    return (
        torch.from_numpy(scaler.x(s.X)).to(device),
        torch.from_numpy(s.coords).to(device),
        torch.from_numpy(scaler.y(s.y)).to(device),
    )


def _original_metrics(pred_z, target_z, scaler):
    """Calculate MAE and RMSE in original weather-variable units."""
    pred = scaler.y_inv(pred_z)
    target = scaler.y_inv(target_z)

    errors = pred - target

    return {
        "mae": np.abs(errors).mean(axis=0),
        "rmse": np.sqrt((errors ** 2).mean(axis=0)),
    }


def train_cst(
    train: Samples,
    val: Samples,
    scaler: Scaler,
    cfg: Config,
    seed: int,
    sobolev_weight: float | None = None,
) -> tuple[CST, dict]:
    """Train CST and retain the checkpoint with the best validation MSE."""

    device = get_device()

    torch.manual_seed(seed)
    np.random.seed(seed)

    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    w = cfg.train.sobolev_weight if sobolev_weight is None else sobolev_weight

    model = CST(train.X.shape[1], 2, cfg.model).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.train.lr)

    xtr, ctr, ytr = _tensors(train, scaler, device)
    xva, cva, yva = _tensors(val, scaler, device)

    g = torch.Generator(device="cpu").manual_seed(seed)

    best = float("inf")
    best_state = None

    history = {
        "train_loss": [],
        "val_mse": [],
        "val_mae": [],
        "val_rmse": [],
        "epoch_seconds": [],
    }

    bs = cfg.train.batch_size
    epochs = cfg.train.epochs
    #n_batches = (len(ytr) + bs - 1) // bs

    print("\n" + "=" * 76, flush=True)
    print(
        f"CST TRAINING | Seed: {seed} | "
        f"Sobolev weight: {w} | Device: {device}",
        flush=True,
    )
    print(f"Parameters: {count_params(model):,}", flush=True)
    print(
        f"Train samples: {len(ytr):,} | "
        f"Validation samples: {len(yva):,} | "
        f"Epochs: {epochs} | Batch size: {bs}",
        flush=True,
    )
    print("=" * 76, flush=True)

    training_start = time.perf_counter()

    for epoch in range(epochs):
        epoch_start = time.perf_counter()

        model.train()

        perm = torch.randperm(len(ytr), generator=g).to(device)
        losses = []

        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]

            if w > 0:
                x_b = xtr[b]
                n_rep = 1 + 2 * ctr.shape[1]

                pred, pen = fd_sobolev_penalty(
                    lambda c, x_b=x_b, n=n_rep:
                        model(x_b.repeat(n, 1), c),
                    ctr[b],
                    cfg.train.sobolev_order,
                )

                loss = torch.mean((pred - ytr[b]) ** 2) + w * pen

            else:
                loss = torch.mean(
                    (model(xtr[b], ctr[b]) - ytr[b]) ** 2
                )

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            losses.append(loss.item())

        # Validation: never update model weights here.
        model.eval()

        with torch.no_grad():
            val_pred = model(xva, cva)
            val_mse = torch.mean((val_pred - yva) ** 2).item()

            metrics = _original_metrics(
                val_pred.cpu().numpy(),
                yva.cpu().numpy(),
                scaler,
            )

        train_loss = float(np.mean(losses))

        val_mae = metrics["mae"]
        val_rmse = metrics["rmse"]

        history["train_loss"].append(train_loss)
        history["val_mse"].append(val_mse)
        history["val_mae"].append(val_mae.tolist())
        history["val_rmse"].append(val_rmse.tolist())

        epoch_seconds = time.perf_counter() - epoch_start
        history["epoch_seconds"].append(epoch_seconds)

        improved = val_mse < best

        if improved:
            best = val_mse
            best_state = copy.deepcopy(model.state_dict())

        elapsed = time.perf_counter() - training_start
        eta = elapsed / (epoch + 1) * (epochs - epoch - 1)

        status = "NEW BEST" if improved else ""

        print(
            f"Epoch {epoch + 1:02d}/{epochs:02d} | "
            f"Train Loss: {train_loss:.6f} | "
            f"Val MSE: {val_mse:.6f} | "
            f"Duration: {epoch_seconds:.1f}s | "
            f"ETA: {eta / 60:.1f}min | {status}",
            flush=True,
        )

        for j, target in enumerate(TARGETS):
            print(
                f"    {target:<12} "
                f"MAE: {val_mae[j]:.4f} | "
                f"RMSE: {val_rmse[j]:.4f}",
                flush=True,
            )

    model.load_state_dict(best_state)

    history["best_val_mse"] = best
    history["total_training_seconds"] = (
        time.perf_counter() - training_start
    )

    print("-" * 76, flush=True)
    print(
        f"Training completed | Best validation MSE: {best:.6f} | "
        f"Total time: {history['total_training_seconds'] / 60:.2f} min",
        flush=True,
    )
    print("Restored best validation checkpoint.", flush=True)
    print("=" * 76, flush=True)

    return model.eval(), history


def predict_cst(
    model: CST,
    s: Samples,
    scaler: Scaler,
    batch: int = 4096,
) -> np.ndarray:

    device = next(model.parameters()).device
    x, c, _ = _tensors(s, scaler, device)

    out = []

    with torch.no_grad():
        for i in range(0, len(x), batch):
            out.append(
                model(x[i:i + batch], c[i:i + batch]).cpu().numpy()
            )

    return scaler.y_inv(np.concatenate(out))


def roughness(
    model: CST,
    s: Samples,
    scaler: Scaler,
    max_n: int = 5000,
) -> dict:
    """Mean squared first derivative of predictions w.r.t. coordinates."""

    device = next(model.parameters()).device

    n = min(len(s), max_n)
    idx = np.linspace(0, len(s) - 1, n).astype(int)

    x, c, _ = _tensors(s.subset(idx), scaler, device)

    c = c.clone().requires_grad_(True)

    d = first_derivatives(model(x, c), c)

    m = (d ** 2).mean(0).detach().cpu().numpy()

    return {
        "T2M": {
            "lat": float(m[0, 0]),
            "lon": float(m[0, 1]),
            "time": float(m[0, 2]),
        },
        "PRECTOTCORR": {
            "lat": float(m[1, 0]),
            "lon": float(m[1, 1]),
            "time": float(m[1, 2]),
        },
    }
