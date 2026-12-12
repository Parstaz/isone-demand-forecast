from __future__ import annotations

import datetime as dt

import lightgbm as lgb
import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from .config import (
    HOLIDAY_RANGE,
    LGB_FEATURE_SET,
    LGB_FIRST_ORIGIN,
    LGB_PARAMS,
    LGB_ROUNDS,
    MSTL_SEASON_LENGTHS,
    MSTL_WEEKS,
    NAIVE_LAG_DAYS,
    TZ,
)
from .forecast_task import available, operating_day_periods, origin, shift_local, target_periods


class SeasonalNaive:
    name = "seasonal_naive"

    def predict(self, avail, D, targets):
        return avail.reindex(shift_local(targets, NAIVE_LAG_DAYS)).to_numpy()


class MSTLModel:
    name = "mstl"
    weeks = MSTL_WEEKS

    def predict(self, avail, D, targets):
        from statsforecast.models import MSTL

        week = max(MSTL_SEASON_LENGTHS)
        y = avail.iloc[-self.weeks * week :]
        if len(y) < self.weeks * week or (y.index[-1] - y.index[0]) != pd.Timedelta(hours=len(y) - 1):
            raise ValueError(f"MSTL needs {self.weeks * week} consecutive hours before the cutoff of {D}")
        y = y.interpolate(limit_direction="both")
        h = int((targets[-1] - y.index[-1]) / pd.Timedelta(hours=1))
        mean = MSTL(season_length=list(MSTL_SEASON_LENGTHS)).forecast(y=y.to_numpy(dtype=float), h=h)["mean"]
        steps = ((targets - y.index[-1]) / pd.Timedelta(hours=1)).astype(int) - 1
        return np.asarray(mean)[steps]


_HOL = set(USFederalHolidayCalendar().holidays(*HOLIDAY_RANGE).date)
FEATURES = [
    "lag_D1",
    "lag_D7",
    "lag_D14",
    "dm1_mean",
    "dm1_max",
    "dm1_min",
    "last_value",
    "mean_last24",
    "hour",
    "weekday",
    "month",
    "doy_sin",
    "doy_cos",
    "holiday",
    "day_before_holiday",
    "day_after_holiday",
    "dst",
    "hours_from_origin",
]
# lag_Tk: k days before the target day (same weekday); dpart_*: day D up to the cutoff
NEW_FEATURES = ["lag_T7", "lag_T14", "dpart_mean", "dpart_ratio_Dm7", "dpart_ratio_Dm1", "last_minus_Dm7"]
FEATURE_SETS = {"v1": FEATURES, "v2": FEATURES + NEW_FEATURES}


def _ratio_to_same_hours(avail: pd.Series, hours: pd.Series, days: int) -> float:
    ref = avail.reindex(shift_local(hours.index, days)).to_numpy()
    ok = ~np.isnan(hours.to_numpy()) & ~np.isnan(ref)
    return float(hours.to_numpy()[ok].mean() / ref[ok].mean()) if ok.any() else np.nan


def features(avail: pd.Series, D: dt.date, targets: pd.DatetimeIndex) -> pd.DataFrame:
    n = len(targets)
    f = {}
    for k in (7, 14):
        f[f"lag_T{k}"] = avail.reindex(shift_local(targets, k)).to_numpy()
    part = avail.loc[operating_day_periods(D)[0] :]
    f["dpart_mean"] = np.full(n, part.mean() if part.notna().any() else np.nan)
    f["dpart_ratio_Dm7"] = np.full(n, _ratio_to_same_hours(avail, part, 7))
    f["dpart_ratio_Dm1"] = np.full(n, _ratio_to_same_hours(avail, part, 1))
    lastv = avail.dropna()
    if len(lastv):
        ref = avail.reindex(shift_local(lastv.index[-1:], 7)).iloc[0]
        f["last_minus_Dm7"] = np.full(n, lastv.iloc[-1] - ref)
    else:
        f["last_minus_Dm7"] = np.full(n, np.nan)
    for k in (1, 7, 14):  # target is D+1, so D-k is 1+k days back
        f[f"lag_D{k}"] = avail.reindex(shift_local(targets, 1 + k)).to_numpy()
    dm1 = avail.reindex(operating_day_periods(D - dt.timedelta(days=1))).to_numpy()
    ok = ~np.isnan(dm1)
    f["dm1_mean"] = np.full(n, dm1[ok].mean() if ok.any() else np.nan)
    f["dm1_max"] = np.full(n, dm1[ok].max() if ok.any() else np.nan)
    f["dm1_min"] = np.full(n, dm1[ok].min() if ok.any() else np.nan)
    last = avail.dropna()
    f["last_value"] = np.full(n, last.iloc[-1] if len(last) else np.nan)
    f["mean_last24"] = np.full(n, last.iloc[-24:].mean() if len(last) else np.nan)
    loc = targets.tz_convert(TZ)
    tday = D + dt.timedelta(days=1)
    f["hour"] = (loc - pd.Timedelta(hours=1)).hour.to_numpy()  # hour-ending -> starting hour
    f["weekday"] = np.full(n, tday.weekday())
    f["month"] = np.full(n, tday.month)
    doy = tday.timetuple().tm_yday
    f["doy_sin"], f["doy_cos"] = (
        np.full(n, np.sin(2 * np.pi * doy / 365.25)),
        np.full(n, np.cos(2 * np.pi * doy / 365.25)),
    )
    f["holiday"] = np.full(n, int(tday in _HOL))
    f["day_before_holiday"] = np.full(n, int(tday + dt.timedelta(days=1) in _HOL))
    f["day_after_holiday"] = np.full(n, int(tday - dt.timedelta(days=1) in _HOL))
    f["dst"] = np.array([int(x.dst() != pd.Timedelta(0)) for x in loc])
    f["hours_from_origin"] = ((targets - origin(D)) / pd.Timedelta(hours=1)).to_numpy()
    return pd.DataFrame(f, index=targets)[FEATURE_SETS["v2"]]


class LightGBMModel:
    name = "lightgbm"

    def __init__(
        self,
        series: pd.Series,
        imputed: pd.Series,
        first_origin=LGB_FIRST_ORIGIN,
        params=None,
        rounds=LGB_ROUNDS,
        feature_set: str | None = None,
    ):
        self.series, self.imputed = series, imputed  # full series; only read through available()
        self.first_origin = first_origin
        self.feature_set = feature_set or LGB_FEATURE_SET
        self.cols = FEATURE_SETS[self.feature_set]
        self.params, self.rounds = {**LGB_PARAMS, **(params or {})}, rounds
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
        X, y = [], []
        D = self.first_origin
        while D + dt.timedelta(days=1) < R:  # every label ends before R
            fx = self._features_for(D)
            lab = self.series.reindex(fx.index)
            keep = lab.notna().to_numpy() & ~self.imputed.reindex(fx.index, fill_value=False).to_numpy()
            X.append(fx[keep])
            y.append(lab[keep])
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
