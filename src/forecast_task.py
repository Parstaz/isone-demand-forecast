"""The forecast task, defined once. Both the backtest and the future live job use these functions.

On day D (America/New_York) at 10:00 we forecast every hour of operating day D+1 (23, 24 or 25 hours).
Information at the origin: demand for hours ending at or before 08:00 ET on D. That assumes a 2-hour
publication delay, which is deliberately conservative.

Periods are hour-ending UTC instants, as EIA gives them. The operating day D+1 is covered by the hours
ending after local midnight starting D+1 up to and including local midnight ending it.

A model is any object with `predict(available, D, targets) -> array-like of len(targets)`. It only ever
receives `available` (the demand series truncated at the cutoff), so it cannot see later data.
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

TZ = "America/New_York"
ORIGIN_LOCAL = "10:00"
AVAILABLE_UNTIL_LOCAL = "08:00"  # last available hour-ending at the origin (2 h delay)


def _day(D) -> dt.date:
    return pd.Timestamp(D).date()


def origin(D) -> pd.Timestamp:
    """Forecast issue time: 10:00 local on D, as a UTC instant (DST-safe: built from wall clock)."""
    return pd.Timestamp(f"{_day(D)} {ORIGIN_LOCAL}").tz_localize(TZ).tz_convert("UTC")


def cutoff(D) -> pd.Timestamp:
    """Latest hour-ending period whose demand may be used: 08:00 local on D, as UTC."""
    return pd.Timestamp(f"{_day(D)} {AVAILABLE_UNTIL_LOCAL}").tz_localize(TZ).tz_convert("UTC")


def operating_day_periods(day) -> pd.DatetimeIndex:
    """Hour-ending UTC periods of local operating day `day` (23/24/25 of them)."""
    d = _day(day)
    start = pd.Timestamp(d).tz_localize(TZ).tz_convert("UTC")
    end = pd.Timestamp(d + dt.timedelta(days=1)).tz_localize(TZ).tz_convert("UTC")
    return pd.date_range(start + pd.Timedelta(hours=1), end, freq="h", name="period_utc")


def target_periods(D) -> pd.DatetimeIndex:
    return operating_day_periods(_day(D) + dt.timedelta(days=1))


def available(series: pd.Series, D) -> pd.Series:
    """Demand known at the origin of D: hours ending at or before the cutoff. `series` is indexed by UTC period."""
    return series.loc[: cutoff(D)]


def shift_local(periods: pd.DatetimeIndex, days: int) -> pd.DatetimeIndex:
    """Same local wall-clock hour `days` days earlier, as UTC periods.
    Ambiguous wall times (fall-back) take the first (DST) occurrence; a non-existent one (spring-forward) moves to the next hour."""
    wall = periods.tz_convert(TZ).tz_localize(None) - pd.Timedelta(days=days)
    return wall.tz_localize(TZ, ambiguous=np.ones(len(wall), dtype=bool), nonexistent="shift_forward").tz_convert("UTC")


def forecast(model, series: pd.Series, D) -> pd.Series:
    """Run `model` for origin D. Returns the forecast indexed by the target periods."""
    targets = target_periods(D)
    avail = available(series, D)
    f = np.asarray(model.predict(avail, _day(D), targets), dtype=float)
    if f.shape != (len(targets),):
        raise ValueError(f"{type(model).__name__} returned {f.shape} for {len(targets)} target hours")
    return pd.Series(f, index=targets, name="forecast")
