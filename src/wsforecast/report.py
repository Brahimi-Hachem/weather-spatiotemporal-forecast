"""Print the results tables (markdown) from results.json, so README numbers are copied, not typed.

Usage: python -m wsforecast.report [results.json]
"""
from __future__ import annotations

import json
import sys

from .plots import LABELS

UNITS = {"T2M": "degC", "PRECTOTCORR": "mm/h"}


def _cell(d: dict, digits: int) -> str:
    return f"{d['mean']:.{digits}f} +/- {d['std']:.{digits}f}"


def markdown(results: dict) -> str:
    lines = []
    for h, r in results["horizons"].items():
        n = r["n_samples"]
        lines.append(f"**Horizon {h} h** - unseen locations: {', '.join(r['unseen_locations'])} "
                     f"({n['test_unseen']} hourly test samples, Nov-Dec 2024). "
                     f"Mean +/- std over {len(results['config']['run']['seeds'])} seeds "
                     f"(baselines without randomness have std 0).\n")
        lines.append("| Model | T2M MAE (degC) | T2M RMSE (degC) | PRECTOTCORR MAE (mm/h) "
                     "| PRECTOTCORR RMSE (mm/h) |")
        lines.append("|---|---|---|---|---|")
        for m, v in r["unseen"].items():
            t, p = v["T2M"], v["PRECTOTCORR"]
            lines.append(f"| {LABELS[m]} | {_cell(t['mae'], 3)} | {_cell(t['rmse'], 3)} | "
                         f"{_cell(p['mae'], 4)} | {_cell(p['rmse'], 4)} |")
        lines.append("")
        lines.append("Smoothness of the CST output on the unseen test set (mean squared "
                     "derivative of the standardised prediction w.r.t. each coordinate, lower = "
                     "smoother):\n")
        lines.append("| Model | T2M d/dlat | T2M d/dlon | T2M d/dtime | CST val MSE (z) |")
        lines.append("|---|---|---|---|---|")
        for m, v in r["roughness_unseen_test"].items():
            t = v["T2M"]
            lines.append(f"| {LABELS[m]} | {t['lat']:.4f} | {t['lon']:.4f} | {t['time']:.4f} | "
                         f"{r['best_val_mse_z'][m]:.4f} |")
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "results.json"
    print(markdown(json.load(open(path, encoding="utf-8"))))
