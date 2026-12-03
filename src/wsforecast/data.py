"""Build supervised samples from cached NASA POWER CSVs, with spatial and time splits.

A sample at origin hour t uses the last `n_lags` hours of T2M and PRECTOTCORR (t, t-1, ...),
RH2M and WS2M at t, and the location/time of t. The target is T2M and PRECTOTCORR at t+h.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import Config
from .download import cache_path
from .locations import get_locations

TARGETS = ["T2M", "PRECTOTCORR"]


def feature_names(n_lags: int) -> list[str]:
    return [f"T2M_l{i}" for i in range(n_lags)] + [f"PRECTOTCORR_l{i}" for i in range(n_lags)] + [
        "RH2M",
        "WS2M",
    ]


@dataclass
class Samples:
    X: np.ndarray  # (N, F) raw features, columns as feature_names
    coords: np.ndarray  # (N, 3) lat/10, lon/10, days since start of year (at origin time t)
    y: np.ndarray  # (N, 2) targets at t+h
    loc: np.ndarray  # (N,) location index
    t_origin: np.ndarray  # (N,) datetime64[ns]
    t_target: np.ndarray  # (N,) datetime64[ns]
    horizon: int
    n_lags: int

    def subset(self, mask: np.ndarray) -> Samples:
        return Samples(self.X[mask], self.coords[mask], self.y[mask], self.loc[mask],
                       self.t_origin[mask], self.t_target[mask], self.horizon, self.n_lags)

    def __len__(self) -> int:
        return len(self.y)


def load_frames(cfg: Config) -> list[pd.DataFrame]:
    frames = []
    for name, _, _ in get_locations(cfg.data.n_locations):
        path = cache_path(cfg.data.raw_dir, name, cfg.data.year)
        if not path.exists():
            raise FileNotFoundError(f"{path} missing. Run: python -m wsforecast.download")
        df = pd.read_csv(path, index_col="time", parse_dates=True)
        # short gaps -> interpolate in time; long gaps stay NaN and their samples are dropped
        frames.append(df[cfg.data.variables].interpolate(limit=3))
    return frames


def build_samples(frames: list[pd.DataFrame], coords_ll: list[tuple[float, float]],
                  horizon: int, n_lags: int) -> Samples:
    Xs, Cs, Ys, Ls, To, Tt = [], [], [], [], [], []
    for i, (df, (lat, lon)) in enumerate(zip(frames, coords_ll, strict=True)):
        t = df["T2M"].to_numpy()
        p = df["PRECTOTCORR"].to_numpy()
        rh = df["RH2M"].to_numpy()
        ws = df["WS2M"].to_numpy()
        n = len(df)
        idx = np.arange(n_lags - 1, n - horizon)  # origin indices
        cols = [t[idx - k] for k in range(n_lags)] + [p[idx - k] for k in range(n_lags)]
        cols += [rh[idx], ws[idx]]
        X = np.stack(cols, axis=1)
        y = np.stack([t[idx + horizon], p[idx + horizon]], axis=1)
        times = df.index.to_numpy()
        days = (df.index - pd.Timestamp(df.index[0].year, 1, 1)).total_seconds().to_numpy() / 86400
        C = np.stack([np.full(len(idx), lat / 10), np.full(len(idx), lon / 10), days[idx]], axis=1)
        ok = ~(np.isnan(X).any(1) | np.isnan(y).any(1))
        Xs.append(X[ok])
        Cs.append(C[ok])
        Ys.append(y[ok])
        Ls.append(np.full(ok.sum(), i))
        To.append(times[idx][ok])
        Tt.append(times[idx + horizon][ok])
    cat = np.concatenate
    return Samples(cat(Xs).astype(np.float32), cat(Cs).astype(np.float32),
                   cat(Ys).astype(np.float32), cat(Ls), cat(To), cat(Tt), horizon, n_lags)


def choose_unseen(n_locations: int, fraction: float, seed: int) -> np.ndarray:
    """Deterministically pick the held-out location indices (at least 1, at most n-1)."""
    k = min(max(1, round(n_locations * fraction)), n_locations - 1)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n_locations, size=k, replace=False))


@dataclass
class Splits:
    train: Samples  # seen locations, target time < train_end
    val: Samples  # seen locations, train_end <= target time < val_end
    test_unseen: Samples  # UNSEEN locations, target time >= val_end (primary evaluation)
    test_seen: Samples  # seen locations, target time >= val_end (secondary)
    seen_all: Samples  # all seen-location samples, any time (only for the optimistic baseline)
    unseen_ids: np.ndarray


def make_splits(s: Samples, cfg: Config, n_locations: int) -> Splits:
    unseen = choose_unseen(n_locations, cfg.data.unseen_fraction, cfg.data.split_seed)
    is_unseen = np.isin(s.loc, unseen)
    tt = pd.to_datetime(s.t_target)
    train_end, val_end = pd.Timestamp(cfg.data.train_end), pd.Timestamp(cfg.data.val_end)
    tr, va, te = tt < train_end, (tt >= train_end) & (tt < val_end), tt >= val_end
    return Splits(
        train=s.subset(~is_unseen & tr), val=s.subset(~is_unseen & va),
        test_unseen=s.subset(is_unseen & te), test_seen=s.subset(~is_unseen & te),
        seen_all=s.subset(~is_unseen), unseen_ids=unseen,
    )


@dataclass
class Scaler:
    """z-score statistics fitted on the training split only."""

    x_mean: np.ndarray
    x_std: np.ndarray
    y_mean: np.ndarray
    y_std: np.ndarray

    @classmethod
    def fit(cls, train: Samples) -> Scaler:
        return cls(train.X.mean(0), train.X.std(0) + 1e-6, train.y.mean(0), train.y.std(0) + 1e-6)

    def x(self, X: np.ndarray) -> np.ndarray:
        return ((X - self.x_mean) / self.x_std).astype(np.float32)

    def y(self, Y: np.ndarray) -> np.ndarray:
        return ((Y - self.y_mean) / self.y_std).astype(np.float32)

    def y_inv(self, Z: np.ndarray) -> np.ndarray:
        return Z * self.y_std + self.y_mean
