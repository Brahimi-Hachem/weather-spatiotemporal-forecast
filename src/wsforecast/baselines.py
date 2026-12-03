"""Baselines: persistence, climatology, LightGBM with lag features."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from .data import Samples


def persistence(s: Samples) -> np.ndarray:
    """Forecast = latest observed value (lag 0)."""
    return np.stack([s.X[:, 0], s.X[:, s.n_lags]], axis=1)


class Climatology:
    """Mean of the target by (month, hour-of-day), per training location.

    An unseen location has no history, so it uses the climatology of the NEAREST training
    location (Euclidean distance in lat/lon degrees). A month absent from the fitting data
    (e.g. Nov/Dec when fitting on Jan-Aug only) falls back to the nearest available month.
    Fit it on the training split for a strict baseline; fit it on all seen-location data for an
    optimistic one (that variant has seen the test months at other locations).
    """

    def __init__(self, train: Samples):
        self.loc_ids = np.unique(train.loc)
        self.pos = {int(i): train.coords[train.loc == i][0, :2] for i in self.loc_ids}
        tt = pd.to_datetime(train.t_target)
        self.table = {}
        for i in self.loc_ids:
            m = train.loc == i
            df = pd.DataFrame({"mo": tt.month[m], "hr": tt.hour[m],
                               "T": train.y[m, 0], "P": train.y[m, 1]})
            self.table[int(i)] = df.groupby(["mo", "hr"])[["T", "P"]].mean()
        self.global_table = pd.DataFrame(
            {"mo": tt.month, "hr": tt.hour, "T": train.y[:, 0], "P": train.y[:, 1]}
        ).groupby(["mo", "hr"])[["T", "P"]].mean()

    def predict(self, s: Samples) -> np.ndarray:
        out = np.zeros((len(s), 2), dtype=np.float32)
        tt = pd.to_datetime(s.t_target)
        months = np.array(sorted(self.global_table.index.get_level_values("mo").unique()))
        dist = np.abs(np.arange(1, 13)[:, None] - months[None, :])
        nearest_month = months[np.argmin(np.minimum(dist, 12 - dist), axis=1)]  # index = month-1
        mo = nearest_month[tt.month.to_numpy() - 1]
        ids = list(self.pos)
        P = np.stack([self.pos[i] for i in ids])
        for loc in np.unique(s.loc):
            m = s.loc == loc
            ll = s.coords[m][0, :2]
            nearest = ids[int(np.argmin(((P - ll) ** 2).sum(1)))]
            tab = self.table[nearest]
            key = pd.MultiIndex.from_arrays([mo[m], tt.hour[m]])
            out[m] = tab.reindex(key).fillna(self.global_table.mean()).to_numpy()
        return out


def gbm_features(s: Samples) -> np.ndarray:
    t = pd.to_datetime(s.t_origin)
    extra = np.stack([s.coords[:, 0] * 10, s.coords[:, 1] * 10, t.hour.to_numpy(),
                      t.dayofyear.to_numpy()], axis=1)
    return np.concatenate([s.X, extra], axis=1)


class LightGBMForecaster:
    """One regressor per target, same lag inputs as the CST plus lat/lon, hour, day of year."""

    def __init__(self, seed: int = 0, n_estimators: int = 500):
        self.params = dict(n_estimators=n_estimators, learning_rate=0.05, num_leaves=31,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                           random_state=seed, verbose=-1)
        self.models: list[lgb.LGBMRegressor] = []

    def fit(self, train: Samples, val: Samples) -> LightGBMForecaster:
        Xtr, Xva = gbm_features(train), gbm_features(val)
        self.models = []
        for j in range(2):
            m = lgb.LGBMRegressor(**self.params)
            m.fit(Xtr, train.y[:, j], eval_set=[(Xva, val.y[:, j])],
                  callbacks=[lgb.early_stopping(30, verbose=False)])
            self.models.append(m)
        return self

    def predict(self, s: Samples) -> np.ndarray:
        X = gbm_features(s)
        return np.stack([m.predict(X) for m in self.models], axis=1).astype(np.float32)
