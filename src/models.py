"""Forecast models. Each implements predict(available, D, targets). See src/forecast_task.py."""
from __future__ import annotations

import datetime as dt

import lightgbm as lgb
import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from .forecast_task import TZ, available, operating_day_periods, origin, shift_local, target_periods


class SeasonalNaive:
    """Same local hour, 7 days earlier (target day D+1 -> D-6)."""
    name = "seasonal_naive"

    def predict(self, avail, D, targets):
        return avail.reindex(shift_local(targets, 7)).to_numpy()


class MSTLModel:
    """statsforecast MSTL, daily (24) + weekly (168) seasonality, fitted on the last 8 weeks before the cutoff."""
    name = "mstl"
    weeks = 8

    def predict(self, avail, D, targets):
        from statsforecast.models import MSTL
        y = avail.iloc[-self.weeks * 168:]
        if len(y) < self.weeks * 168 or (y.index[-1] - y.index[0]) != pd.Timedelta(hours=len(y) - 1):
            raise ValueError(f"MSTL needs {self.weeks * 168} consecutive hours before the cutoff of {D}")
        y = y.interpolate(limit_direction="both")
        h = int((targets[-1] - y.index[-1]) / pd.Timedelta(hours=1))
        mean = MSTL(season_length=[24, 168]).forecast(y=y.to_numpy(dtype=float), h=h)["mean"]
        steps = ((targets - y.index[-1]) / pd.Timedelta(hours=1)).astype(int) - 1
        return np.asarray(mean)[steps]


# ---------------------------------------------------------------- LightGBM
_HOL = set(USFederalHolidayCalendar().holidays("2010-01-01", "2035-12-31").date)
FEATURES = ["lag_D1", "lag_D7", "lag_D14", "dm1_mean", "dm1_max", "dm1_min", "last_value", "mean_last24",
            "hour", "weekday", "month", "doy_sin", "doy_cos", "holiday", "day_before_holiday", "day_after_holiday",
            "dst", "hours_from_origin"]
# Day 2.5 additions (chosen on the development period only; see README):
#   lag_T7 / lag_T14: same local hour 7 / 14 days before the TARGET day (= D-6 / D-13), i.e. same weekday as the target.
#   partial day D (hours of operating day D ending at or before the 08:00 ET cutoff):
#     dpart_mean, dpart_ratio_Dm7 / dpart_ratio_Dm1 (mean of those hours / mean of the same local hours on D-7 / D-1),
#     last_minus_Dm7 (last available hour minus the same local hour on D-7).
NEW_FEATURES = ["lag_T7", "lag_T14", "dpart_mean", "dpart_ratio_Dm7", "dpart_ratio_Dm1", "last_minus_Dm7"]
FEATURE_SETS = {"v1": FEATURES, "v2": FEATURES + NEW_FEATURES}
FEATURE_SET = "v2"  # default for live; chosen on the development period (2019-2021): v2 better on MAPE, MAE and peak error


def _ratio_to_same_hours(avail: pd.Series, hours: pd.Series, days: int) -> float:
    ref = avail.reindex(shift_local(hours.index, days)).to_numpy()
    ok = ~np.isnan(hours.to_numpy()) & ~np.isnan(ref)
    return float(hours.to_numpy()[ok].mean() / ref[ok].mean()) if ok.any() else np.nan


def features(avail: pd.Series, D: dt.date, targets: pd.DatetimeIndex) -> pd.DataFrame:
    """All features (v1 + v2) for the target hours of origin D, from available data only.
    lag_Dk = same local hour k days before the ORIGIN day D; lag_Tk = k days before the TARGET day D+1."""
    n = len(targets)
    f = {}
    for k in (7, 14):
        f[f"lag_T{k}"] = avail.reindex(shift_local(targets, k)).to_numpy()
    part = avail.loc[operating_day_periods(D)[0]:]  # hours of D up to the cutoff (avail already ends there)
    f["dpart_mean"] = np.full(n, part.mean() if part.notna().any() else np.nan)
    f["dpart_ratio_Dm7"] = np.full(n, _ratio_to_same_hours(avail, part, 7))
    f["dpart_ratio_Dm1"] = np.full(n, _ratio_to_same_hours(avail, part, 1))
    lastv = avail.dropna()
    if len(lastv):
        ref = avail.reindex(shift_local(lastv.index[-1:], 7)).iloc[0]
        f["last_minus_Dm7"] = np.full(n, lastv.iloc[-1] - ref)
    else:
        f["last_minus_Dm7"] = np.full(n, np.nan)
    for k in (1, 7, 14):  # same local hour on D-k; the target day is D+1, so that is (1 + k) days back
        f[f"lag_D{k}"] = avail.reindex(shift_local(targets, 1 + k)).to_numpy()
    dm1 = avail.reindex(operating_day_periods(D - dt.timedelta(days=1))).to_numpy()
    ok = ~np.isnan(dm1)
    f["dm1_mean"] = np.full(n, dm1[ok].mean() if ok.any() else np.nan)
    f["dm1_max"] = np.full(n, dm1[ok].max() if ok.any() else np.nan)
    f["dm1_min"] = np.full(n, dm1[ok].min() if ok.any() else np.nan)
    last = avail.dropna()
    f["last_value"] = np.full(n, last.iloc[-1] if len(last) else np.nan)
    f["mean_last24"] = np.full(n, last.iloc[-24:].mean() if len(last) else np.nan)  # last 24 AVAILABLE hours
    loc = targets.tz_convert(TZ)
    tday = D + dt.timedelta(days=1)
    f["hour"] = (loc - pd.Timedelta(hours=1)).hour.to_numpy()  # local hour the interval starts in, 0..23
    f["weekday"] = np.full(n, tday.weekday())
    f["month"] = np.full(n, tday.month)
    doy = tday.timetuple().tm_yday
    f["doy_sin"], f["doy_cos"] = np.full(n, np.sin(2 * np.pi * doy / 365.25)), np.full(n, np.cos(2 * np.pi * doy / 365.25))
    f["holiday"] = np.full(n, int(tday in _HOL))
    f["day_before_holiday"] = np.full(n, int(tday + dt.timedelta(days=1) in _HOL))
    f["day_after_holiday"] = np.full(n, int(tday - dt.timedelta(days=1) in _HOL))
    f["dst"] = np.array([int(x.dst() != pd.Timedelta(0)) for x in loc])
    f["hours_from_origin"] = ((targets - origin(D)) / pd.Timedelta(hours=1)).to_numpy()
    return pd.DataFrame(f, index=targets)[FEATURE_SETS["v2"]]


PARAMS = {"objective": "l1", "learning_rate": 0.05, "num_leaves": 31, "min_data_in_leaf": 50, "feature_fraction": 0.9,
          "bagging_fraction": 0.8, "bagging_freq": 1, "seed": 0, "deterministic": True, "force_row_wise": True,
          "num_threads": 4, "verbose": -1}
ROUNDS = 600


class LightGBMModel:
    """One global model; retrained on the 1st of every month on all origins whose target day ended before that date."""
    name = "lightgbm"

    def __init__(self, series: pd.Series, imputed: pd.Series, first_origin=dt.date(2015, 7, 16), params=None, rounds=ROUNDS,
                 feature_set: str | None = None):
        self.series, self.imputed = series, imputed  # full series: only ever sliced through forecast_task.available()
        self.first_origin = first_origin
        self.feature_set = feature_set or FEATURE_SET
        self.cols = FEATURE_SETS[self.feature_set]
        self.params, self.rounds = {**PARAMS, **(params or {})}, rounds
        self.boosters: dict[dt.date, lgb.Booster] = {}
        self._feat: dict[dt.date, pd.DataFrame] = {}

    def _features_for(self, D):
        if D not in self._feat:
            self._feat[D] = features(available(self.series, D), D, target_periods(D))[self.cols]
        return self._feat[D]

    @staticmethod
    def retrain_date(D) -> dt.date:
        return D.replace(day=1)

    def train(self, R: dt.date) -> lgb.Booster:
        """Training rows: origins D with target day D+1 < R, so every label ended before R (and before any origin >= R's cutoff)."""
        X, y = [], []
        D = self.first_origin
        while D + dt.timedelta(days=1) < R:
            fx = self._features_for(D)
            lab = self.series.reindex(fx.index)
            keep = lab.notna().to_numpy() & ~self.imputed.reindex(fx.index, fill_value=False).to_numpy()
            X.append(fx[keep]); y.append(lab[keep])
            D += dt.timedelta(days=1)
        X, y = pd.concat(X), pd.concat(y)
        ds = lgb.Dataset(X.to_numpy(dtype=float), y.to_numpy(dtype=float), feature_name=self.cols, free_raw_data=True)
        b = lgb.train(self.params, ds, num_boost_round=self.rounds)
        self.boosters[R] = b
        return b

    def predict(self, avail, D, targets):
        R = self.retrain_date(D)
        b = self.boosters[R] if R in self.boosters else self.train(R)
        return b.predict(features(avail, D, targets)[self.cols].to_numpy(dtype=float))

