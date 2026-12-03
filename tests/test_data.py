import numpy as np
import pandas as pd

from wsforecast.config import Config
from wsforecast.data import Scaler, build_samples, choose_unseen, make_splits
from wsforecast.download import parse_power_json


def _frame(n=24 * 300, offset=0.0):
    idx = pd.date_range("2024-01-01", periods=n, freq="h")
    t = np.arange(n, dtype=float) + offset
    return pd.DataFrame({"T2M": t, "PRECTOTCORR": t * 0.001, "RH2M": 50.0, "WS2M": 2.0}, index=idx)


def test_sample_shapes_and_alignment():
    s = build_samples([_frame()], [(36.0, 3.0)], horizon=24, n_lags=3)
    assert s.X.shape == (len(s), 8) and s.coords.shape == (len(s), 3) and s.y.shape == (len(s), 2)
    # T2M equals the hour index here: lag0 at origin t, target at t+24, lag1 at t-1
    assert np.allclose(s.y[:, 0] - s.X[:, 0], 24)
    assert np.allclose(s.X[:, 0] - s.X[:, 1], 1)
    assert (s.t_target - s.t_origin == np.timedelta64(24, "h")).all()


def test_spatial_and_time_split_have_no_overlap():
    cfg = Config()
    frames = [_frame(24 * 366, offset=i) for i in range(8)]
    s = build_samples(frames, [(30.0 + i, float(i)) for i in range(8)], 1, 3)
    sp = make_splits(s, cfg, 8)
    train_locs, test_locs = set(sp.train.loc.tolist()), set(sp.test_unseen.loc.tolist())
    assert train_locs.isdisjoint(test_locs) and len(test_locs) == 2
    assert pd.to_datetime(sp.train.t_target).max() < pd.Timestamp(cfg.data.train_end)
    assert pd.to_datetime(sp.test_unseen.t_target).min() >= pd.Timestamp(cfg.data.val_end)
    assert (choose_unseen(8, 0.25, 42) == choose_unseen(8, 0.25, 42)).all()


def test_scaler_roundtrip_and_power_parser():
    s = build_samples([_frame()], [(36.0, 3.0)], 1, 3)
    sc = Scaler.fit(s)
    assert np.allclose(sc.y_inv(sc.y(s.y)), s.y, atol=1e-3)
    payload = {"properties": {"parameter": {"T2M": {"2024010100": 10.0, "2024010101": -999.0}}}}
    df = parse_power_json(payload)
    assert df["T2M"].iloc[0] == 10.0 and np.isnan(df["T2M"].iloc[1])


def test_climatology_falls_back_to_nearest_month_and_persistence_baseline():
    from wsforecast.baselines import Climatology, persistence

    s = build_samples([_frame(24 * 100)], [(36.0, 3.0)], 1, 3)  # Jan-Apr only
    assert np.allclose(persistence(s)[:, 0], s.X[:, 0])
    clim = Climatology(s)
    late = build_samples([_frame(24 * 366)], [(36.0, 3.0)], 1, 3)
    pred = clim.predict(late.subset(pd.to_datetime(late.t_target).month >= 11))
    assert np.isfinite(pred).all()
