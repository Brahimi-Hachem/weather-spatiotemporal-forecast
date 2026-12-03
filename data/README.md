# Data

Raw data is git-ignored (`data/raw/`). Do not commit it.

- Source: NASA POWER hourly point API, `https://power.larc.nasa.gov/api/temporal/hourly/point`
  (community `RE`). No key needed.
- Variables: T2M (2 m temperature, degC), PRECTOTCORR (corrected precipitation, mm/h),
  RH2M (relative humidity, %), WS2M (wind speed at 2 m, m/s).
- Period: 2024-01-01 00:00 to 2024-12-31 23:00 (8,784 hours per location).
- Download: `python -m wsforecast.download --config configs/default.toml`
  (one CSV per location, `data/raw/<Location>_2024.csv`; existing files are not re-downloaded).
- Locations: `src/wsforecast/locations.py` (48 Algerian cities, approximate centre coordinates).
  Set `n_locations` in the config (12 default, up to 48).
- NASA POWER values are model/satellite-derived (MERRA-2 and others), not station measurements.
