"""lightgbm_wx: v1 features, same LightGBM setup as live v2, and the source rules (ERA5 to train, previous_day2 to predict)."""

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from src import backtest_weather as BW
from src import config
from src import forecast_task as task
from src import weather as W
from src.models import FEATURE_SETS, LightGBMModel, features
from src.weather_features import (
    WX_TEMP,
    WX_V1,
    LightGBMWxModel,
    LoadedLightGBMWx,
    heat_index_c,
    needed_hours,
    wx_features,
)

POINTS = list(config.WEATHER_POINTS)
EQUAL = {m: {p: 1 / len(POINTS) for p in POINTS} for m in range(1, 13)}
D0 = dt.date(2019, 3, 20)


def demand(start="2018-01-01", end="2019-04-30"):
    idx = pd.date_range(start, end, freq="h", tz="UTC", name="period_utc")
    k = np.arange(len(idx))
    rng = np.random.default_rng(0)
    y = (
        14000
        + 2000 * np.sin(2 * np.pi * (k - 9) / 24)
        + 1500 * np.cos(2 * np.pi * k / 8766)
        + rng.normal(0, 150, len(idx))
    )
    return pd.Series(y, index=idx, name="demand_mwh")


def weather(source, base, start="2018-01-01", end="2019-04-30"):
    """Hourly rows for every point with the source's real issued/available stamps. Temperatures stay near `base`."""
    valid = pd.date_range(start, end, freq="h", tz="UTC")
    issued, available = W.stamps(source, valid)
    k = np.arange(len(valid))
    parts = []
    for j, p in enumerate(POINTS):
        t = base + 5 * np.sin(2 * np.pi * k / 24) + 0.1 * j
        parts.append(
            pd.DataFrame(
                {
                    "valid_utc": valid,
                    "point": p,
                    "source": source,
                    "issued_utc": issued,
                    "available_utc": available,
                    "temperature_2m": t,
                    "dew_point_2m": t - 5,
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


@pytest.fixture(scope="module")
def world():
    s = demand()
    imp = pd.Series(False, index=s.index)
    era5, pd2 = weather(config.ERA5, 5.0), weather(config.PD2, 5.7)  # inside the training range, distinguishable
    return s, imp, era5, pd2


def model(world, source=config.PD2, **kw):
    s, imp, era5, _ = world
    return LightGBMWxModel(
        s, imp, era5, EQUAL, inference_source=source, first_origin=dt.date(2018, 1, 16), rounds=20, **kw
    )


# --- features --------------------------------------------------------------------------------------------------


def test_heat_index_matches_noaa_table():
    t = (90 - 32) * 5 / 9
    td = (
        243.04 * (np.log(0.5) + 17.625 * t / (243.04 + t)) / (17.625 - np.log(0.5) - 17.625 * t / (243.04 + t))
    )  # RH 50 %
    assert heat_index_c(np.array([t]), np.array([td]))[0] * 9 / 5 + 32 == pytest.approx(95, abs=1)
    assert heat_index_c(np.array([10.0]), np.array([0.0]))[0] == pytest.approx(10.0)  # below 80 F: the temperature


def test_wx_features_weighting_lags_and_gaps():
    D = dt.date(2019, 7, 1)
    t = task.target_periods(D)
    hrs = needed_hours(t)
    rows = []
    for j, p in enumerate(POINTS):
        rows.append(
            pd.DataFrame(
                {
                    "valid_utc": hrs,
                    "point": p,
                    "source": "x",
                    "temperature_2m": j + np.arange(len(hrs)),
                    "dew_point_2m": 0.0,
                }
            )
        )
    wx = pd.concat(rows, ignore_index=True)
    w = {m: {p: (1.0 if p == "CT" else 0.0) for p in POINTS} for m in range(1, 13)}
    f = wx_features(wx, "x", t, w, WX_V1)
    j = POINTS.index("CT")
    ramp = j + np.arange(len(hrs))
    assert np.array_equal(f.wx_t.to_numpy(), ramp[23:])
    assert np.array_equal(f.wx_t_lag1.to_numpy(), ramp[22:-1]) and np.array_equal(f.wx_t_lag3.to_numpy(), ramp[20:-3])
    assert np.allclose(f.wx_t_roll24.to_numpy(), ramp[23:] - 11.5)
    assert f.wx_day_tmax.iloc[0] == ramp[-1] and f.wx_day_tmin.iloc[0] == ramp[23]
    with pytest.raises(ValueError, match="missing"):
        wx_features(wx[~((wx.valid_utc == hrs[0]) & (wx.point == "VT"))], "x", t, w, WX_V1)


# --- same LightGBM as live v2 --------------------------------------------------------------------------------


def test_same_params_schedule_and_demand_features_as_live_v2(world):
    s, imp, era5, pd2 = world
    m = LightGBMWxModel(s, imp, era5, EQUAL)
    ref = LightGBMModel(s, imp)
    assert m.params == ref.params == {**config.LGB_PARAMS}
    assert m.rounds == ref.rounds == config.LGB_ROUNDS and m.first_origin == ref.first_origin
    assert m.retrain_date(D0) == ref.retrain_date(D0)
    assert m.cols == FEATURE_SETS["v2"] + WX_V1 and config.LGB_FEATURE_SET == "v2"
    t = task.target_periods(D0)
    avail = task.available(s, D0)
    X = m.inference_frame(avail, D0, t, task.weather_available(pd2, D0, [config.PD2]))
    pd.testing.assert_frame_equal(X[FEATURE_SETS["v2"]], features(avail, D0, t)[FEATURE_SETS["v2"]], check_exact=True)


# --- the source rules ---------------------------------------------------------------------------------------


def test_training_reads_era5_only(world):
    s, imp, era5, pd2 = world
    with pytest.raises(ValueError, match="ERA5 only"):
        LightGBMWxModel(s, imp, pd.concat([era5, pd2]), EQUAL)
    with pytest.raises(ValueError, match="ERA5 only"):
        LightGBMWxModel(s, imp, pd2, EQUAL)
    X, _ = model(world).training_frame(dt.date(2019, 3, 1))
    D = dt.date(2019, 1, 10)
    t = task.target_periods(D)
    from_era5 = wx_features(era5, config.ERA5, t, EQUAL, WX_V1)
    from_pd2 = wx_features(pd2, config.PD2, t, EQUAL, WX_V1)
    pd.testing.assert_frame_equal(X.loc[t, WX_V1], from_era5, check_exact=True, check_freq=False)
    assert not np.allclose(X.loc[t, "wx_t"], from_pd2.wx_t)


def test_training_stops_at_era5_availability(world):
    s, imp, era5, _ = world
    R = dt.date(2019, 3, 1)
    m = model(world)
    X, _ = m.training_frame(R)
    cut = m.train_cutoff(R)
    assert cut == pd.Timestamp("2019-03-01 00:00", tz=config.TZ).tz_convert("UTC")
    assert X.index.max() <= cut - config.ERA5_AVAILABILITY_LAG and m.skipped[R] >= 6
    later = era5.available_utc > cut
    p = era5.copy()
    p.loc[later, "temperature_2m"] = 999.0
    m2 = LightGBMWxModel(s, imp, p, EQUAL, first_origin=dt.date(2018, 1, 16), rounds=20)
    pd.testing.assert_frame_equal(m2.training_frame(R)[0], X, check_exact=True)


@pytest.mark.parametrize("D", [D0, dt.date(2019, 3, 9), dt.date(2019, 3, 10)])  # ordinary, 23-h target, DST origin
def test_inference_reads_previous_day2_only(world, D):
    s, _, era5, pd2 = world
    m = model(world)
    both = pd.concat([era5, pd2], ignore_index=True)
    base = task.forecast(m, s, D, weather=both)
    p = both.copy()
    p.loc[p.source == config.ERA5, "temperature_2m"] = -50.0
    assert np.array_equal(task.forecast(m, s, D, weather=p).to_numpy(), base.to_numpy()), "ERA5 leaked into inference"
    with pytest.raises(ValueError, match="missing"):
        task.forecast(m, s, D, weather=era5)  # no previous_day2: no forecast, never an ERA5 fallback
    q = both.copy()
    hit = (q.source == config.PD2) & q.valid_utc.isin(task.target_periods(D))
    q.loc[hit, "temperature_2m"] += 10
    assert not np.array_equal(task.forecast(m, s, D, weather=q).to_numpy(), base.to_numpy())


def test_inference_ignores_previous_day2_issued_after_origin(world):
    s, _, _, pd2 = world
    m = model(world)
    base = task.forecast(m, s, D0, weather=pd2)
    later = pd2.available_utc > task.origin(D0)
    assert (later & pd2.valid_utc.isin(task.target_periods(D0))).sum() == 0  # previous_day2: none, by construction
    p = pd2.copy()
    p.loc[later, "temperature_2m"] = 999.0
    assert np.array_equal(task.forecast(m, s, D0, weather=p).to_numpy(), base.to_numpy())
    d = s.copy()
    d[d.index > task.cutoff(D0)] = 1.0
    assert np.array_equal(task.forecast(m, d, D0, weather=pd2).to_numpy(), base.to_numpy())


def test_loaded_live_model_is_previous_day2_only_and_matches(world, tmp_path):
    s, _, era5, pd2 = world
    m = model(world)
    f = task.forecast(m, s, D0, weather=pd2)
    path = tmp_path / "m.txt"
    path.write_text(m.boosters[m.retrain_date(D0)].model_to_string())
    live = LoadedLightGBMWx(path, EQUAL)
    assert live.weather_sources == (config.PD2,)
    assert np.allclose(task.forecast(live, s, D0, weather=pd.concat([era5, pd2])).to_numpy(), f.to_numpy())
    with pytest.raises(ValueError, match="missing"):
        task.forecast(live, s, D0, weather=era5)


def test_temperature_only_variant(world):
    m = model(world, wx_cols=WX_TEMP)
    assert m.cols == FEATURE_SETS["v2"] + WX_TEMP and m._vars == ["temperature_2m"]


# --- test period locked ---------------------------------------------------------------------------------------


def test_weather_backtest_cannot_compute_test_period():
    assert config.WEATHER_TEST_PERIOD_LOCKED is True
    BW.check_dev_only([dt.date(2021, 12, 30)])
    with pytest.raises(BW.TestPeriodLocked):
        BW.check_dev_only([dt.date(2021, 12, 31)])  # target 2022-01-01
    assert max(BW.dev_origins()) + dt.timedelta(days=1) == config.DEV_END
    with pytest.raises(BW.TestPeriodLocked):
        BW.run(None, None, None, [dt.date(2023, 6, 1)], oracle=True)


def test_existing_forecasts_are_read_dev_only():
    f = BW.existing_dev_forecasts()
    assert f.origin_date.max() + dt.timedelta(days=1) <= config.DEV_END
    assert set(f.model) == set(BW.EXISTING)


def test_zone_weights_recompute_from_committed_raw_pages():
    import json

    from src import zone_weights

    committed = json.loads(zone_weights.OUT.read_text())
    again = zone_weights.compute(zone_weights.load_raw())
    assert again["weights"] == {int(k): v for k, v in committed["weights"].items()}
    assert committed["hours_used"] == 26304 and committed["hours_dropped_incomplete"] == 0  # 2019-2021, every hour
    for m, w in zone_weights.load().items():
        assert set(w) == set(POINTS) and abs(sum(w.values()) - 1) < 1e-12, m
