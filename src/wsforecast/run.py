"""End-to-end pipeline: load data, split, fit baselines + CST + ablation, evaluate, save outputs.

Usage: python -m wsforecast.run [--config configs/default.toml]
Writes results.json and figures/*.png.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .baselines import Climatology, LightGBMForecaster, persistence
from .config import Config, load_config
from .data import TARGETS, Scaler, build_samples, load_frames, make_splits
from .locations import get_locations
from .metrics import per_variable
from .model import count_params
from .plots import make_figures
from .train import predict_cst, roughness, train_cst

MODELS = ["persistence", "climatology", "climatology_full_year", "lightgbm", "cst_sobolev",
          "cst_no_sobolev"]


def _agg(per_seed: list[dict]) -> dict:
    """mean/std over seeds for {var: {metric: value}}."""
    out = {}
    for var in per_seed[0]:
        out[var] = {}
        for met in per_seed[0][var]:
            vals = np.array([d[var][met] for d in per_seed])
            out[var][met] = {"mean": float(vals.mean()), "std": float(vals.std())}
    return out


def run_horizon(cfg: Config, frames, locs, horizon: int) -> tuple[dict, dict]:
    samples = build_samples(frames, [(la, lo) for _, la, lo in locs], horizon, cfg.data.n_lags)
    sp = make_splits(samples, cfg, len(locs))
    scaler = Scaler.fit(sp.train)
    sets = {"unseen": sp.test_unseen, "seen": sp.test_seen}
    # preds[model][seed][set] -> (N, 2)
    preds: dict[str, dict[int, dict[str, np.ndarray]]] = {m: {} for m in MODELS}
    extra = {"cst_sobolev": {"history": {}, "roughness": {}},
             "cst_no_sobolev": {"history": {}, "roughness": {}}}

    clim = Climatology(sp.train)
    clim_full = Climatology(sp.seen_all)
    for seed in cfg.run.seeds:
        preds["persistence"][seed] = {k: persistence(v) for k, v in sets.items()}
        preds["climatology"][seed] = {k: clim.predict(v) for k, v in sets.items()}
        preds["climatology_full_year"][seed] = {k: clim_full.predict(v) for k, v in sets.items()}
        gbm = LightGBMForecaster(seed).fit(sp.train, sp.val)
        preds["lightgbm"][seed] = {k: gbm.predict(v) for k, v in sets.items()}
        for name, w in [("cst_sobolev", None), ("cst_no_sobolev", 0.0)]:
            model, hist = train_cst(sp.train, sp.val, scaler, cfg, seed, sobolev_weight=w)
            preds[name][seed] = {k: predict_cst(model, v, scaler) for k, v in sets.items()}
            extra[name]["history"][seed] = hist
            extra[name]["roughness"][seed] = roughness(model, sp.test_unseen, scaler)
            n_params = count_params(model)
        print(f"h={horizon} seed={seed} done", flush=True)

    res = {
        "n_train_locations": int(len(locs) - len(sp.unseen_ids)),
        "unseen_locations": [locs[i][0] for i in sp.unseen_ids],
        "n_samples": {"train": len(sp.train), "val": len(sp.val),
                      "test_unseen": len(sp.test_unseen), "test_seen": len(sp.test_seen)},
        "cst_parameters": n_params,
    }
    for set_name, s in sets.items():
        res[set_name] = {
            m: _agg([per_variable(s.y, preds[m][seed][set_name], TARGETS)
                     for seed in cfg.run.seeds]) for m in MODELS
        }
    res["roughness_unseen_test"] = {
        m: {var: {ax: float(np.mean([extra[m]["roughness"][sd][var][ax] for sd in cfg.run.seeds]))
                  for ax in ("lat", "lon", "time")} for var in TARGETS}
        for m in ("cst_sobolev", "cst_no_sobolev")
    }
    res["best_val_mse_z"] = {
        m: float(np.mean([extra[m]["history"][sd]["best_val_mse"] for sd in cfg.run.seeds]))
        for m in ("cst_sobolev", "cst_no_sobolev")
    }
    artefacts = {"sets": sets, "preds": preds, "history": {
        m: extra[m]["history"][cfg.run.seeds[0]] for m in ("cst_sobolev", "cst_no_sobolev")},
        "locs": locs}
    return res, artefacts


def main(cfg: Config) -> dict:
    locs = get_locations(cfg.data.n_locations)
    frames = load_frames(cfg)
    results = {"config": asdict(cfg), "horizons": {}}
    arts = {}
    for h in cfg.run.horizons:
        results["horizons"][str(h)], arts[h] = run_horizon(cfg, frames, locs, h)
    out = Path(cfg.run.out_dir) / "results.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    make_figures(results, arts, Path(cfg.run.figures_dir), cfg.run.seeds[0])
    print(f"wrote {out}")
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    main(load_config(ap.parse_args().config))
