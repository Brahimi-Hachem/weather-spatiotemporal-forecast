"""Per-variable error metrics. Never averaged across variables (different units)."""
from __future__ import annotations

import numpy as np

VAR_UNITS = {"T2M": "degC", "PRECTOTCORR": "mm/h"}


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def per_variable(y_true: np.ndarray, y_pred: np.ndarray, names: list[str]) -> dict:
    """y_* have shape (N, n_vars). Returns {var: {"mae": .., "rmse": ..}}."""
    return {
        n: {"mae": mae(y_true[:, j], y_pred[:, j]), "rmse": rmse(y_true[:, j], y_pred[:, j])}
        for j, n in enumerate(names)
    }
