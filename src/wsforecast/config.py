"""Typed configuration loaded from a TOML file."""
from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path


@dataclass
class DataCfg:
    n_locations: int = 12
    year: int = 2024
    variables: list[str] = field(default_factory=lambda: ["T2M", "PRECTOTCORR", "RH2M", "WS2M"])
    raw_dir: str = "data/raw"
    unseen_fraction: float = 0.25
    split_seed: int = 42
    train_end: str = "2024-09-01"
    val_end: str = "2024-11-01"
    n_lags: int = 3


@dataclass
class RunCfg:
    horizons: list[int] = field(default_factory=lambda: [1, 24])
    seeds: list[int] = field(default_factory=lambda: [0, 1, 2])
    out_dir: str = "."
    figures_dir: str = "figures"


@dataclass
class ModelCfg:
    d_model: int = 64
    n_heads: int = 4
    d_ff: int = 128
    n_layers: int = 2
    n_freq: int = 4


@dataclass
class TrainCfg:
    epochs: int = 50
    batch_size: int = 256
    lr: float = 1e-4
    sobolev_order: int = 2
    sobolev_weight: float = 0.03


@dataclass
class Config:
    data: DataCfg = field(default_factory=DataCfg)
    run: RunCfg = field(default_factory=RunCfg)
    model: ModelCfg = field(default_factory=ModelCfg)
    train: TrainCfg = field(default_factory=TrainCfg)


def _fill(cls, values: dict):
    known = {f.name for f in fields(cls)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"Unknown keys for {cls.__name__}: {sorted(unknown)}")
    return cls(**values)


def load_config(path: str | Path | None = None) -> Config:
    if path is None:
        return Config()
    raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    return Config(
        data=_fill(DataCfg, raw.get("data", {})),
        run=_fill(RunCfg, raw.get("run", {})),
        model=_fill(ModelCfg, raw.get("model", {})),
        train=_fill(TrainCfg, raw.get("train", {})),
    )
