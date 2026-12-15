from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from .config import CUTOFF_TIME, ORIGIN_TIME, TZ


def _day(D) -> dt.date:
    return pd.Timestamp(D).date()


def _local(day: dt.date, t: dt.time) -> pd.Timestamp:
    return pd.Timestamp(f"{day} {t:%H:%M}").tz_localize(TZ).tz_convert("UTC")


def origin(D) -> pd.Timestamp:
    """Forecast issue time for origin day D, as UTC."""
    return _local(_day(D), ORIGIN_TIME)


def cutoff(D) -> pd.Timestamp:
    """Last hour-ending period whose demand the forecast for D may use, as UTC."""
    return _local(_day(D), CUTOFF_TIME)


def operating_day_periods(day) -> pd.DatetimeIndex:
    """Hour-ending UTC periods of local operating day `day` (23, 24 or 25)."""
    d = _day(day)
    start = pd.Timestamp(d).tz_localize(TZ).tz_convert("UTC")
    end = pd.Timestamp(d + dt.timedelta(days=1)).tz_localize(TZ).tz_convert("UTC")
    return pd.date_range(start + pd.Timedelta(hours=1), end, freq="h", name="period_utc")


def target_periods(D) -> pd.DatetimeIndex:
    """Hour-ending UTC periods of operating day D+1."""
    return operating_day_periods(_day(D) + dt.timedelta(days=1))


def available(series: pd.Series, D) -> pd.Series:
    """The part of `series` known at the origin of D; models only ever see this."""
    return series.loc[: cutoff(D)]


def shift_local(periods: pd.DatetimeIndex, days: int) -> pd.DatetimeIndex:
    """Same local wall-clock hour `days` days earlier, as UTC periods."""
    wall = periods.tz_convert(TZ).tz_localize(None) - pd.Timedelta(days=days)
    # fall-back: first occurrence; spring-forward gap: next hour
    return wall.tz_localize(TZ, ambiguous=np.ones(len(wall), dtype=bool), nonexistent="shift_forward").tz_convert("UTC")


def forecast(model, series: pd.Series, D) -> pd.Series:
    """Run `model.predict(available, D, targets)` for origin D; returns a Series on the target periods."""
    targets = target_periods(D)
    avail = available(series, D)
    f = np.asarray(model.predict(avail, _day(D), targets), dtype=float)
    if f.shape != (len(targets),):
        raise ValueError(f"{type(model).__name__} returned {f.shape} for {len(targets)} target hours")
    return pd.Series(f, index=targets, name="forecast")
