# weather-spatiotemporal-forecast

[![CI](https://github.com/Brahimi-Hachem/weather-spatiotemporal-forecast/actions/workflows/ci.yml/badge.svg)](https://github.com/Brahimi-Hachem/weather-spatiotemporal-forecast/actions)

Hourly 2 m temperature and precipitation forecasts for Algerian cities that were **not in the training data**. It compares a small continuous spatiotemporal transformer (CST, with a Sobolev smoothness penalty) against persistence, climatology and LightGBM. Headline: the model wins on temperature at 1 hour, but it does not beat persistence on temperature at 24 hours, or on precipitation MAE.

## Problem
Weather models are usually fitted and judged on the same places. The question here is whether a model trained on some locations can forecast at a new location, using only that location's recent observations, its coordinates and the time of year, and whether a smoothness penalty over space and time helps. A neural model is only useful if it beats simple baselines, so every result is checked against them.


## Data
- Source: NASA POWER hourly point API, community `RE` (https://power.larc.nasa.gov/api/temporal/hourly/point). Variables: T2M, PRECTOTCORR, RH2M, WS2M.
- Licence: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/), per the NASA POWER site.
- Citation: The data was obtained from the POWER Project's Hourly API v2.10.5 (MERRA-2 source), accessed 2026/12/03. NASA Langley Research Center (LaRC) POWER Project, funded through the NASA Earth Science Directorate Applied Science Program. Citation guidance: https://power.larc.nasa.gov/docs/referencing/
- Date range: 2024-01-01 00:00 to 2024-12-31 23:00 (8,784 hours per location). Default run: 12 locations.
- Dataset link: https://power.larc.nasa.gov/
- Note: values are model/satellite-derived (MERRA-2 and others), not station measurements.

Raw data is not committed (`data/raw/` is git-ignored). Download it with `./tasks.ps1 download`. See `data/README.md`.

## Approach
- **Samples:** one sample per origin hour t, with the last 3 hours of T2M and PRECTOTCORR, RH2M and WS2M at t, and lat/lon/day-of-year at t. Targets: T2M and PRECTOTCORR at t+h, for h = 1 and 24 hours.
- **Split (spatial and temporal):** 3 of the 12 locations are held out (Alger, Djelfa, Ghardaia; chosen with a fixed seed). Training uses seen locations with target time before 2024-09-01. Validation is 2024-09-01 to 2024-10-31 on seen locations, used only to pick the best epoch. The primary test is the unseen locations from 2024-11-01 to 2024-12-31 (4,392 hourly samples). A secondary test uses seen locations over the same period.
- **Model (CST):** each input feature becomes a token; the (lat, lon, time) coordinates go through a Fourier encoding and become one more token. A transformer encoder mixes the tokens, and a decoder with one learned query per target outputs T2M and PRECTOTCORR. About 175k parameters.
- **Sobolev penalty:** the training loss adds 0.03 times the mean squared first and second derivatives of the prediction with respect to lat, lon and time, computed with central finite differences. The ablation is the same model with weight 0.
- **Training:** Adam, lr 1e-4, batch 256, 50 epochs; the epoch with the lowest validation MSE is kept.
- **Baselines:** persistence (last observed value); climatology from the training period (month × hour; nearest training location for unseen sites); climatology from the full year (optimistic, see Limits); LightGBM on the same inputs plus lat/lon/hour/day-of-year, with early stopping on validation.
- **Evaluation:** MAE and RMSE per variable (never averaged across units), mean ± std over 3 training seeds (0, 1, 2). Baselines without randomness have std 0.

## Results
Numbers are copied from `results.json`, rendered by `python -m wsforecast.report results.json`. Full default run: 12 locations, 3 seeds, 50 epochs, RTX 5060 Ti, about 33 minutes.

**Horizon 1 h**, unseen locations (Alger, Djelfa, Ghardaia), Nov–Dec 2024, 4,392 test hours. Best trained or baseline value in bold.

| Model | T2M MAE (degC) | T2M RMSE (degC) | PRECTOTCORR MAE (mm/h) | PRECTOTCORR RMSE (mm/h) |
|---|---|---|---|---|
| Persistence | 0.728 +/- 0.000 | 1.130 +/- 0.000 | **0.0058 +/- 0.0000** | 0.0406 +/- 0.0000 |
| Climatology (train period) | 6.357 +/- 0.000 | 7.754 +/- 0.000 | 0.0344 +/- 0.0000 | 0.1284 +/- 0.0000 |
| Climatology (full year, optimistic) | 5.142 +/- 0.000 | 6.230 +/- 0.000 | 0.0305 +/- 0.0000 | 0.1278 +/- 0.0000 |
| LightGBM | 0.605 +/- 0.030 | 0.862 +/- 0.038 | 0.0066 +/- 0.0003 | 0.0426 +/- 0.0029 |
| **CST + Sobolev** | **0.502 +/- 0.003** | **0.724 +/- 0.013** | 0.0110 +/- 0.0010 | **0.0406 +/- 0.0051** |
| CST (no Sobolev) | 0.981 +/- 0.122 | 1.282 +/- 0.117 | 0.0173 +/- 0.0015 | 0.0516 +/- 0.0123 |

**Horizon 24 h**, same test set.

| Model | T2M MAE (degC) | T2M RMSE (degC) | PRECTOTCORR MAE (mm/h) | PRECTOTCORR RMSE (mm/h) |
|---|---|---|---|---|
| **Persistence** | **1.413 +/- 0.000** | **1.948 +/- 0.000** | 0.0319 +/- 0.0000 | 0.1683 +/- 0.0000 |
| Climatology (train period) | 6.342 +/- 0.000 | 7.739 +/- 0.000 | 0.0346 +/- 0.0000 | 0.1284 +/- 0.0000 |
| Climatology (full year, optimistic) | 5.142 +/- 0.000 | 6.230 +/- 0.000 | **0.0305 +/- 0.0000** | **0.1278 +/- 0.0000** |
| LightGBM | 2.451 +/- 0.014 | 3.059 +/- 0.018 | 0.0833 +/- 0.0067 | 0.1449 +/- 0.0040 |
| CST + Sobolev | 1.619 +/- 0.056 | 2.150 +/- 0.065 | 0.0640 +/- 0.0111 | 0.1341 +/- 0.0038 |
| CST (no Sobolev) | 3.485 +/- 0.536 | 4.110 +/- 0.571 | 0.0594 +/- 0.0209 | 0.1352 +/- 0.0047 |

**Smoothness of the CST output** on the unseen test set (mean squared derivative of the standardised prediction; lower = smoother), and validation MSE (z-scored targets, best epoch, mean over seeds):

| Horizon | Model | T2M d/dlat | T2M d/dlon | T2M d/dtime | Val MSE (z) |
|---|---|---|---|---|---|
| 1 h | CST + Sobolev | 0.0048 | 0.0028 | 0.0037 | 0.6676 |
| 1 h | CST (no Sobolev) | 0.1182 | 0.2261 | 1.0339 | 0.6274 |
| 24 h | CST + Sobolev | 0.0087 | 0.0057 | 0.0062 | 2.0690 |
| 24 h | CST (no Sobolev) | 1.5153 | 2.4988 | 2.5736 | 2.0366 |


![MAE by model](figures/mae_by_model.png)

What the numbers say:
- **Temperature, 1 h:** CST + Sobolev is the best model (MAE 0.50 against 0.61 for LightGBM and 0.73 for persistence). The gap to LightGBM is larger than the seed spread, but there are only 3 unseen locations and 2 months (see Limits).
- **Temperature, 24 h:** persistence (MAE 1.41) beats CST + Sobolev (1.62). CST beats LightGBM (2.45) and the no-Sobolev ablation (3.49).
- **Precipitation:** no trained model beats persistence at 1 h on MAE (persistence 0.0058, LightGBM 0.0066, CST 0.0110). At 24 h, CST (0.0640) is worse than persistence and both climatologies, and only beats LightGBM (0.0833). RMSE says something else at 24 h: CST (0.134), its no-Sobolev version (0.135) and LightGBM (0.145) all beat persistence (0.168), but none beats climatology (0.128). At 1 h, CST and persistence are level on RMSE (0.0406).
- **Sobolev term:** it makes the output much smoother (about 170 times lower lat derivative at 24 h) and sharply reduces seed variance on temperature. Its validation MSE is slightly higher than the no-penalty ablation, so the gain on unseen locations is not explained by a better fit on validation. It is a generalisation effect, measured on 3 locations.

## How to run
```powershell
./tasks.ps1 setup      # venv + CUDA torch (cu128) + package
./tasks.ps1 test       # ruff check + pytest (no data or GPU needed)
./tasks.ps1 download   # NASA POWER CSVs into data/raw (needs internet)
./tasks.ps1 run        # full pipeline: results.json + figures/ (GPU recommended, ~33 min)
./tasks.ps1 report     # markdown tables from results.json
```
Config: `configs/default.toml` (12 locations, 3 seeds, horizons 1 and 24, 50 epochs). Pass another file with `--config`.

Tested on 2026-12-03: `ruff check` and `pytest` pass (10 tests). `results.json` comes from a full run of `configs/default.toml` on one machine (torch 2.11.0+cu128, RTX 5060 Ti).

## Project structure
```
src/wsforecast/     package code (data, model, losses, train, baselines, run, report, plots)
configs/            run configuration (TOML)
tests/              pytest tests (splits, sample alignment, Sobolev penalty, metrics)
data/               raw data (git-ignored) + download notes
figures/            saved plots
results.json        full output of the default run
```

## Relation to my thesis
This repo is a smaller public rebuild of the model from my master's thesis on Continuous Spatiotemporal Transformers (CST); the full report is in [docs/thesis-CST.pdf](docs/thesis-CST.pdf). The thesis report uses 48 locations and about 160,522 parameters; this repo uses 12 locations and about 175k parameters. The setups differ (locations, held-out split, parameter count), so the numbers here are not comparable with the thesis report and do not reproduce it. A 48-location run with more seeds is planned and will be added here when done.

## Limits
- **Small test:** 3 unseen locations and 2 months (Nov–Dec 2024). Hourly samples are strongly autocorrelated, so the effective sample size is far below 4,392. Seed std measures training randomness only, not variation between locations or seasons. No bootstrap intervals were computed (predictions were not saved).
- **Season extrapolation:** training targets stop at 2024-08-31. Validation (Sep–Oct) is used only to pick the best epoch. The model never trained on autumn targets, and the test months lie outside its training season.
- **One split:** the held-out locations come from one seed (42). No other split was tried.
- **Data:** NASA POWER is model/satellite-derived, not station data. Precipitation in particular is smooth and should not be compared directly with gauge rainfall.
- **Baselines:** the monthly climatology for Nov–Dec falls back to the nearest month in training (January or August), so it is weak by construction. The full-year climatology uses the test months of seen locations and is optimistic. LightGBM has early stopping but no hyperparameter search.
- **Tuning:** the CST configuration, Sobolev weight (0.03) and finite-difference step sizes were fixed in advance; no search was run for any model.
- **Scope:** 12 of the 48 locations in `locations.py`. The 48-location option is supported by the code but was not run.
- **Hardware:** the exact reproduction was on one GPU and one torch version. Other setups may differ slightly.

## Next steps
- Run all 48 locations and check whether the temperature result holds with more places.
- Add rolling-origin evaluation so the test is not one season or one split.
- Bootstrap over locations and days for confidence intervals on the MAE differences.
- Try a precipitation-specific model (for example zero-inflated), since no trained model beats persistence on precipitation MAE, or climatology on 24 h RMSE.

## Licence
Code: MIT (see LICENSE). Data: NASA POWER, CC BY 4.0, cited in the Data section.

## Built with AI assistance
Built with AI assistance for scaffolding and review; data choices, analysis and write-up are mine.
