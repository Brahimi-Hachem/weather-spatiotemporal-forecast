"""Download hourly NASA POWER point data for the configured locations and cache it as CSV.

Public API, no key needed. Files land in data/raw (git-ignored).
Usage: python -m wsforecast.download [--config configs/default.toml]
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
import requests

from .config import Config, load_config
from .locations import get_locations

API = "https://power.larc.nasa.gov/api/temporal/hourly/point"
MISSING = -999.0


def parse_power_json(payload: dict) -> pd.DataFrame:
    """Turn a POWER JSON response into a tidy frame (time index, one column per variable)."""
    params = payload["properties"]["parameter"]
    df = pd.DataFrame(params)
    df.index = pd.to_datetime(df.index, format="%Y%m%d%H")
    df.index.name = "time"
    return df.where(df != MISSING)


def cache_path(raw_dir: str | Path, name: str, year: int) -> Path:
    return Path(raw_dir) / f"{name.replace(' ', '_').replace(chr(39), '')}_{year}.csv"


def fetch_location(lat: float, lon: float, year: int, variables: list[str]) -> pd.DataFrame:
    params = {
        "parameters": ",".join(variables), "community": "RE", "latitude": lat,
        "longitude": lon, "start": f"{year}0101", "end": f"{year}1231", "format": "JSON",
    }
    for attempt in range(4):
        r = requests.get(API, params=params, timeout=120)
        if r.status_code == 200:
            return parse_power_json(r.json())
        time.sleep(5 * (attempt + 1))
    r.raise_for_status()
    raise RuntimeError("unreachable")


def download_all(cfg: Config) -> list[Path]:
    out = []
    Path(cfg.data.raw_dir).mkdir(parents=True, exist_ok=True)
    for name, lat, lon in get_locations(cfg.data.n_locations):
        path = cache_path(cfg.data.raw_dir, name, cfg.data.year)
        if not path.exists():
            print(f"downloading {name} ({lat}, {lon})")
            df = fetch_location(lat, lon, cfg.data.year, cfg.data.variables)
            df.to_csv(path)
            time.sleep(1)
        out.append(path)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    paths = download_all(load_config(args.config))
    print(f"{len(paths)} files in cache")
