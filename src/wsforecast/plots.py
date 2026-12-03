"""Figures: error bars per model, forecast example, training curves."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .data import TARGETS  # noqa: E402
from .metrics import VAR_UNITS  # noqa: E402

LABELS = {"persistence": "Persistence", "climatology": "Climatology (train period)",
          "climatology_full_year": "Climatology (full year, optimistic)", "lightgbm": "LightGBM",
          "cst_sobolev": "CST + Sobolev", "cst_no_sobolev": "CST (no Sobolev)"}
COLORS = {"persistence": "#9aa0a6", "climatology": "#c9a227", "climatology_full_year": "#e8d48b",
          "lightgbm": "#2a9d8f",
          "cst_sobolev": "#1d4ed8", "cst_no_sobolev": "#93b4f5"}


def fig_errors(results: dict, path: Path) -> None:
    hs = list(results["horizons"])
    fig, axes = plt.subplots(len(hs), 2, figsize=(12, 4.2 * len(hs)), squeeze=False)
    for r, h in enumerate(hs):
        res = results["horizons"][h]["unseen"]
        for c, var in enumerate(TARGETS):
            ax = axes[r][c]
            models = list(res)
            m = [res[k][var]["mae"]["mean"] for k in models]
            s = [res[k][var]["mae"]["std"] for k in models]
            ax.bar(range(len(models)), m, yerr=s, color=[COLORS[k] for k in models], capsize=3)
            ax.set_xticks(range(len(models)), [LABELS[k] for k in models], rotation=25, ha="right",
                          fontsize=7)
            ax.set_title(f"{var} MAE ({VAR_UNITS[var]}), horizon {h} h, unseen locations")
            ax.set_ylabel("MAE")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fig_forecast(arts: dict, horizon: int, seed: int, path: Path) -> None:
    s = arts["sets"]["unseen"]
    loc = int(np.unique(s.loc)[0])
    m = s.loc == loc
    t = s.t_target[m]
    n = min(24 * 5, m.sum())
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.plot(t[:n], s.y[m][:n, 0], color="black", lw=2, label="Observed")
    for k in ("persistence", "climatology_full_year", "lightgbm", "cst_sobolev"):
        ax.plot(t[:n], arts["preds"][k][seed]["unseen"][m][:n, 0], color=COLORS[k], lw=1.3,
                label=LABELS[k])
    ax.set_title(f"T2M, {arts['locs'][loc][0]} (unseen location), horizon {horizon} h", y=1.15)
    ax.set_ylabel("degC")
    ax.legend(ncol=5, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.2))
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fig_curves(arts: dict, horizon: int, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for k in ("cst_sobolev", "cst_no_sobolev"):
        ax.plot(arts["history"][k]["val_mse"], color=COLORS[k], label=LABELS[k])
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation MSE (z-scored targets)")
    ax.set_title(f"Ablation: validation curve, horizon {horizon} h")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def make_figures(results: dict, arts: dict, out_dir: Path, seed: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_errors(results, out_dir / "mae_by_model.png")
    h = max(arts)
    fig_forecast(arts[h], h, seed, out_dir / "forecast_example.png")
    fig_curves(arts[h], h, out_dir / "ablation_validation_curve.png")
