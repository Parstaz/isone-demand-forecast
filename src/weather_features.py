"""Weather features (v1) and LightGBMWxModel (docs/WEATHER_PLAN.md §0 decisions 3, 6, 8).

Feature set v1, temperature and humidity groups only, all load-weighted over the 8 zone points with the fixed
monthly weights of src/zone_weights.py (month of the target day). Weather at valid hour t describes the period
ending at t (instantaneous at the hour end), matching EIA's hour-ending periods.
- wx_t, wx_t_lag1, wx_t_lag3: temperature at the target hour, 1 h and 3 h earlier
- wx_t_roll24: mean temperature over the 24 hours ending at the target hour
- wx_hdd, wx_cdd: max(0, base - wx_t), max(0, wx_t - base), base = WX_DEGREE_DAY_BASE_C
- wx_day_tmax, wx_day_tmin: max / min of wx_t over the target day
- wx_td: dew point; wx_hi: NOAA heat index from wx_t and wx_td (deg C; equals wx_t below about 80 F)

LightGBMWxModel = the live LightGBM (same parameters, same monthly retrain, same v2 demand/calendar features)
plus these columns. Sources are fixed by construction:
- training: ERA5 only, and only rows with available_utc <= the retrain date (00:00 ET), i.e. ERA5_AVAILABILITY_LAG;
- inference: only `inference_source`, received through forecast_task.forecast() -> weather_available().
  PD2 (previous_day2) in variant (b) and live; ERA5 only for the dev diagnostic (variant a, oracle=True).
"""

from __future__ import annotations

import datetime as dt

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import weather as W
from .config import ERA5, PD2, TZ, WEATHER_POINTS, WX_DEGREE_DAY_BASE_C
from .forecast_task import available, target_periods
from .models import FEATURE_SETS, LightGBMModel, features

WX_TEMP = ["wx_t", "wx_t_lag1", "wx_t_lag3", "wx_t_roll24", "wx_hdd", "wx_cdd", "wx_day_tmax", "wx_day_tmin"]
WX_HUMIDITY = ["wx_td", "wx_hi"]
WX_V1 = WX_TEMP + WX_HUMIDITY
LOOKBACK = pd.Timedelta(hours=23)  # wx_t_roll24 at the first target hour needs the 23 hours before it


def heat_index_c(t_c: np.ndarray, td_c: np.ndarray) -> np.ndarray:
    """NOAA heat index (Rothfusz regression with its adjustments), in deg C. Where NOAA's simple-formula average is
    below 80 F the heat index is not defined, and the air temperature is returned."""
    t = np.asarray(t_c, dtype=float)
    td = np.asarray(td_c, dtype=float)
    rh = 100 * np.exp(17.625 * td / (243.04 + td)) / np.exp(17.625 * t / (243.04 + t))
    rh = np.clip(rh, 0, 100)
    f = t * 9 / 5 + 32
    simple = 0.5 * (f + 61.0 + (f - 68.0) * 1.2 + rh * 0.094)
    hi = (
        -42.379
        + 2.04901523 * f
        + 10.14333127 * rh
        - 0.22475541 * f * rh
        - 6.83783e-3 * f**2
        - 5.481717e-2 * rh**2
        + 1.22874e-3 * f**2 * rh
        + 8.5282e-4 * f * rh**2
        - 1.99e-6 * f**2 * rh**2
    )
    low_rh = (rh < 13) & (f >= 80) & (f <= 112)
    hi = np.where(low_rh, hi - (13 - rh) / 4 * np.sqrt(np.clip((17 - np.abs(f - 95)) / 17, 0, None)), hi)
    high_rh = (rh > 85) & (f >= 80) & (f <= 87)
    hi = np.where(high_rh, hi + (rh - 85) / 10 * (87 - f) / 5, hi)
    out = np.where((simple + f) / 2 < 80, f, hi)
    return (out - 32) * 5 / 9


def needed_hours(targets: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return pd.date_range(targets[0] - LOOKBACK, targets[-1], freq="h")


def weighted(values: pd.DataFrame, month_weights: dict[str, float]) -> pd.Series:
    """Load-weighted mean over points; `values` has one column per point."""
    w = np.array([month_weights[p] for p in WEATHER_POINTS])
    return pd.Series(values[list(WEATHER_POINTS)].to_numpy() @ w, index=values.index)


def from_weighted(t: pd.Series, td: pd.Series | None, targets: pd.DatetimeIndex, cols: list[str]) -> pd.DataFrame:
    """v1 features from load-weighted hourly series covering needed_hours(targets)."""
    tt = t.reindex(needed_hours(targets))
    f = {
        "wx_t": tt.reindex(targets).to_numpy(),
        "wx_t_lag1": tt.shift(1).reindex(targets).to_numpy(),
        "wx_t_lag3": tt.shift(3).reindex(targets).to_numpy(),
        "wx_t_roll24": tt.rolling(24).mean().reindex(targets).to_numpy(),
    }
    f["wx_hdd"] = np.maximum(0.0, WX_DEGREE_DAY_BASE_C - f["wx_t"])
    f["wx_cdd"] = np.maximum(0.0, f["wx_t"] - WX_DEGREE_DAY_BASE_C)
    f["wx_day_tmax"] = np.full(len(targets), np.max(f["wx_t"]))
    f["wx_day_tmin"] = np.full(len(targets), np.min(f["wx_t"]))
    if td is not None:
        f["wx_td"] = td.reindex(targets).to_numpy()
        f["wx_hi"] = heat_index_c(f["wx_t"], f["wx_td"])
    out = pd.DataFrame({c: f[c] for c in cols}, index=targets)
    if out.isna().any().any():
        raise ValueError("missing weather in features")
    return out


def target_month(targets: pd.DatetimeIndex) -> int:
    return (targets[0] - pd.Timedelta(hours=1)).tz_convert(TZ).month


def wx_features(
    wx_available: pd.DataFrame, source: str, targets: pd.DatetimeIndex, weights: dict, cols: list[str]
) -> pd.DataFrame:
    """v1 features from weather already filtered by forecast_task.weather_available(). Raises on any gap (W4)."""
    hum = any(c in WX_HUMIDITY for c in cols)
    variables = ["temperature_2m", "dew_point_2m"] if hum else ["temperature_2m"]
    x = W.select(wx_available, source, needed_hours(targets), variables)
    mw = weights[target_month(targets)]
    td = weighted(x["dew_point_2m"], mw) if hum else None
    return from_weighted(weighted(x["temperature_2m"], mw), td, targets, cols)


class LightGBMWxModel(LightGBMModel):
    name = "lightgbm_wx"
    uses_weather = True

    def __init__(
        self,
        series: pd.Series,
        imputed: pd.Series,
        era5: pd.DataFrame,
        weights: dict,
        inference_source: str = PD2,
        wx_cols: list[str] | None = None,
        **kw,
    ):
        super().__init__(series, imputed, feature_set="v2", **kw)
        if set(era5.source.unique()) != {ERA5}:
            raise ValueError(f"training weather must be ERA5 only, got {sorted(era5.source.unique())}")
        if inference_source not in (PD2, ERA5):
            raise ValueError(inference_source)
        self.weights = weights
        self.inference_source = inference_source
        self.weather_sources = (inference_source,)
        self.wx_cols = list(wx_cols or WX_V1)
        self.demand_cols = FEATURE_SETS["v2"]
        self.cols = self.demand_cols + self.wx_cols
        self._vars = (
            ["temperature_2m", "dew_point_2m"] if any(c in WX_HUMIDITY for c in self.wx_cols) else ["temperature_2m"]
        )
        e = era5.sort_values("valid_utc")
        self._era5_wide = {
            v: e.pivot_table(index="valid_utc", columns="point", values=v, aggfunc="first").reindex(
                columns=list(WEATHER_POINTS)
            )
            for v in self._vars
        }
        self._era5_available = e.groupby("valid_utc").available_utc.max()  # all points must be available
        self._demand: dict[dt.date, pd.DataFrame] = {}
        self._wx_train: dict[dt.date, pd.DataFrame | None] = {}
        self.skipped: dict[dt.date, int] = {}  # retrain date -> origins without complete ERA5 weather

    def _demand_for(self, D):
        if D not in self._demand:
            self._demand[D] = features(available(self.series, D), D, target_periods(D))[self.demand_cols]
        return self._demand[D]

    def _wx_train_for(self, D):
        """ERA5 features for the target day of origin D (observed weather, training only); None if incomplete."""
        if D not in self._wx_train:
            t = target_periods(D)
            hrs = needed_hours(t)
            mw = self.weights[target_month(t)]
            x = {v: self._era5_wide[v].reindex(hrs) for v in self._vars}
            try:
                td = weighted(x["dew_point_2m"], mw) if "dew_point_2m" in x else None
                self._wx_train[D] = from_weighted(weighted(x["temperature_2m"], mw), td, t, self.wx_cols)
            except ValueError:
                self._wx_train[D] = None
        return self._wx_train[D]

    def train_cutoff(self, R: dt.date) -> pd.Timestamp:
        """Retrain R uses ERA5 rows with available_utc <= R 00:00 ET (= valid_utc <= that - ERA5_AVAILABILITY_LAG)."""
        return pd.Timestamp(R).tz_localize(TZ).tz_convert("UTC")

    def training_frame(self, R: dt.date) -> tuple[pd.DataFrame, pd.Series]:
        cut = self.train_cutoff(R)
        ok_hours = self._era5_available.index[self._era5_available.to_numpy() <= cut]
        last_ok = ok_hours.max() if len(ok_hours) else pd.Timestamp.min.tz_localize("UTC")
        X, y, skipped = [], [], 0
        D = self.first_origin
        while D + dt.timedelta(days=1) < R:
            wx = self._wx_train_for(D)
            t = target_periods(D)
            if wx is None or t[-1] > last_ok:  # available_utc = valid_utc + lag, so this cuts on availability
                skipped += 1
                D += dt.timedelta(days=1)
                continue
            fx = pd.concat([self._demand_for(D), wx], axis=1)[self.cols]
            lab = self.series.reindex(fx.index)
            keep = lab.notna().to_numpy() & ~self.imputed.reindex(fx.index, fill_value=False).to_numpy()
            X.append(fx[keep])
            y.append(lab[keep])
            D += dt.timedelta(days=1)
        self.skipped[R] = skipped
        return pd.concat(X), pd.concat(y)

    def train(self, R: dt.date) -> lgb.Booster:
        X, y = self.training_frame(R)
        ds = lgb.Dataset(X.to_numpy(dtype=float), y.to_numpy(dtype=float), feature_name=self.cols, free_raw_data=True)
        b = lgb.train(self.params, ds, num_boost_round=self.rounds)
        self.boosters[R] = b
        return b

    def inference_frame(self, avail, D, targets, weather) -> pd.DataFrame:
        wx = wx_features(weather, self.inference_source, targets, self.weights, self.wx_cols)
        return pd.concat([features(avail, D, targets)[self.demand_cols], wx], axis=1)[self.cols]

    def predict(self, avail, D, targets, weather):
        R = self.retrain_date(D)
        b = self.boosters[R] if R in self.boosters else self.train(R)
        return b.predict(self.inference_frame(avail, D, targets, weather).to_numpy(dtype=float))


class LoadedLightGBMWx:
    """A saved lightgbm_wx booster for live use. Inference weather is previous_day2 only, by construction."""

    name = "lightgbm_wx"
    uses_weather = True
    weather_sources = (PD2,)

    def __init__(self, path, weights: dict):
        self.path = path
        self.booster = lgb.Booster(model_file=str(path))
        self.cols = list(self.booster.feature_name())
        self.wx_cols = [c for c in self.cols if c.startswith("wx_")]
        self.demand_cols = [c for c in self.cols if not c.startswith("wx_")]
        self.weights = weights

    def predict(self, avail, D, targets, weather):
        wx = wx_features(weather, PD2, targets, self.weights, self.wx_cols)
        X = pd.concat([features(avail, D, targets)[self.demand_cols], wx], axis=1)[self.cols]
        return self.booster.predict(X.to_numpy(dtype=float))
