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


def features(avail: pd.Series, D: dt.date, targets: pd.DatetimeIndex) -> pd.DataFrame:
    """Features for the target hours of origin D, from available data only. D-k = k days before the origin day."""
    n = len(targets)
    f = {}
    for k in (1, 7, 14):  # same local hour on D-k; the target day is D+1, so that is (1 + k) days back
        f[f"lag_D{k}"] = avail.reindex(shift_local(targets, 1 + k)).to_numpy()
    dm1 = avail.reindex(operating_day_periods(D - dt.timedelta(days=1))).to_numpy()
    ok = ~np.isnan(dm1)
    f["dm1_mean"] = np.full(n, dm1[ok].mean() if ok.any() else np.nan)
    f["dm1_max"] = np.full(n, dm1[ok].max() if ok.any() else np.nan)
    f["dm1_min"] = np.full(n, dm1[ok].min() if ok.any() else np.nan)
    last = avail.dropna()
    f["last_value"] = np.full(n, last.iloc[-1] if len(last) else np.nan)
    f["mean_last24"] = np.full(n, avail.iloc[-24:].mean())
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
    return pd.DataFrame(f, index=targets)[FEATURES]


PARAMS = {"objective": "l1", "learning_rate": 0.05, "num_leaves": 31, "min_data_in_leaf": 50, "feature_fraction": 0.9,
          "bagging_fraction": 0.8, "bagging_freq": 1, "seed": 0, "deterministic": True, "force_row_wise": True,
          "num_threads": 4, "verbose": -1}
ROUNDS = 600


class LightGBMModel:
    """One global model; retrained on the 1st of every month on all origins whose target day ended before that date."""
    name = "lightgbm"

    def __init__(self, series: pd.Series, imputed: pd.Series, first_origin=dt.date(2015, 7, 16), params=None, rounds=ROUNDS):
        self.series, self.imputed = series, imputed  # full series: only ever sliced through forecast_task.available()
        self.first_origin = first_origin
        self.params, self.rounds = {**PARAMS, **(params or {})}, rounds
        self.boosters: dict[dt.date, lgb.Booster] = {}
        self._feat: dict[dt.date, pd.DataFrame] = {}

    def _features_for(self, D):
        if D not in self._feat:
            self._feat[D] = features(available(self.series, D), D, target_periods(D))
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
        ds = lgb.Dataset(X.to_numpy(dtype=float), y.to_numpy(dtype=float), feature_name=FEATURES, free_raw_data=True)
        b = lgb.train(self.params, ds, num_boost_round=self.rounds)
        self.boosters[R] = b
        return b

    def predict(self, avail, D, targets):
        R = self.retrain_date(D)
        b = self.boosters[R] if R in self.boosters else self.train(R)
        return b.predict(features(avail, D, targets).to_numpy(dtype=float))

