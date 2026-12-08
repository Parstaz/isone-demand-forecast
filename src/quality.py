"""Quality report for data/clean/hourly.parquet, and the target check (report only).

    python -m src.quality            # prints the report, writes data/clean/quality.json
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .clean import CLEAN, TZ, load_sources


def gaps(present: pd.DatetimeIndex, start, end) -> list[dict]:
    """Runs of missing hours between start and end (inclusive), as hour-ending UTC."""
    full = pd.date_range(start, end, freq="h", tz="UTC")
    miss = full.difference(present)
    if not len(miss):
        return []
    run = (pd.Series(miss).diff() != pd.Timedelta(hours=1)).cumsum()
    out = []
    for _, g in pd.Series(miss).groupby(run.to_numpy()):
        out.append({"first_missing_utc": g.iloc[0].isoformat(), "last_missing_utc": g.iloc[-1].isoformat(), "hours": len(g)})
    return out


def quality(h: pd.DataFrame) -> dict:
    h = h.sort_values("period_utc")
    t0, t1 = h.period_utc.min(), h.period_utc.max()
    d = h.set_index("period_utc").demand_mwh
    f = h.set_index("period_utc").isone_forecast_archived_mwh

    # raw duplicates inside individual sources (the clean table cannot hold duplicates by construction)
    raw_dups = {s.name: s.duplicate_hours for s in load_sources() if s.duplicate_hours}

    # values above 1.5x the highest demand seen in all EARLIER hours (the series' own max can't be exceeded)
    prior_max = d.cummax().shift(1)
    spikes = d[d > 1.5 * prior_max]

    # local days by hour count (complete calendar between first and last full operating date)
    hours_per_day = h.groupby("operating_date").size()
    first_full, last_full = hours_per_day.index[1], hours_per_day.index[-2]
    inner = hours_per_day.loc[first_full:last_full]
    cal = pd.date_range(pd.Timestamp(first_full).tz_localize(TZ), pd.Timestamp(last_full).tz_localize(TZ) + pd.Timedelta(days=1), freq="h", tz=TZ)
    cal_sizes = pd.Series(1, index=cal[:-1]).groupby(cal[:-1].date).size()

    neg = d[d <= 0]
    r = {
        "generated_at_utc": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
        "history": {"first_period_utc": t0.isoformat(), "last_period_utc": t1.isoformat(),
                    "first_operating_date": str(h.operating_date.min()), "last_operating_date": str(h.operating_date.max()),
                    "last_demand_period_utc": d.dropna().index.max().isoformat(),
                    "last_forecast_period_utc": f.dropna().index.max().isoformat()},
        "rows": int(len(h)),
        "rows_by_source": h.source.value_counts().to_dict(),
        "duplicate_hours_in_clean_table": int(h.period_utc.duplicated().sum()),
        "duplicate_hours_inside_raw_sources": raw_dups,
        "missing_hours": {"count": int(len(pd.date_range(t0, t1, freq="h")) - h.period_utc.nunique()),
                          "gaps": gaps(pd.DatetimeIndex(h.period_utc), t0, t1)},
        "missing_demand_values": {"count_up_to_last_reported_hour": int(d[:d.dropna().index.max()].isna().sum()),
                                  "trailing_hours_with_forecast_but_no_demand_yet": int(d[d.dropna().index.max():].isna().sum()), "gaps": gaps(d.dropna().index, t0, d.dropna().index.max())},
        "missing_forecast_values": {"count": int(f[:f.dropna().index.max()].isna().sum()), "gaps": gaps(f.dropna().index, t0, f.dropna().index.max())},
        "zero_or_negative_demand": {"count": int(len(neg)), "hours": [{"period_utc": i.isoformat(), "demand_mwh": v} for i, v in neg.items()]},
        "demand_above_1.5x_prior_max": {"definition": "demand > 1.5 x max(demand over all earlier hours)", "count": int(len(spikes)),
                                        "historical_max_mwh": float(d.max()), "historical_max_at_utc": d.idxmax().isoformat(),
                                        "hours": [{"period_utc": i.isoformat(), "demand_mwh": v, "prior_max": float(prior_max[i])} for i, v in spikes.items()]},
        "imputed_demand_hours": {"count": int(h.is_imputed.sum()), "periods_utc": [x.isoformat() for x in h.period_utc[h.is_imputed]],
                                 "note": "filled from bulk 'Demand (MW) (Adjusted)'; usable as model inputs, never scored"},
        "forecast_zero_or_negative": int((f <= 0).sum()),
        "local_days": {"range": [str(first_full), str(last_full)],
                       "hours_per_day_counts": {str(k): int(v) for k, v in inner.value_counts().sort_index().items()},
                       "calendar_23h_days": int((cal_sizes == 23).sum()), "calendar_25h_days": int((cal_sizes == 25).sum()),
                       "days_with_23h_in_data": [str(x) for x in inner.index[inner == 23]],
                       "days_with_25h_in_data": [str(x) for x in inner.index[inner == 25]],
                       "days_with_other_counts": {str(k): int(v) for k, v in inner[~inner.isin([23, 24, 25])].items()}},
    }
    return r


def _short(r: dict) -> dict:
    """Printable view: gap lists and hour lists truncated."""
    def cut(x):
        if isinstance(x, list) and len(x) > 12:
            return x[:12] + [f"... {len(x) - 12} more (see JSON)"]
        if isinstance(x, dict):
            return {k: cut(v) for k, v in x.items()}
        return x
    return cut(r)


if __name__ == "__main__":
    CLEAN.mkdir(parents=True, exist_ok=True)
    r = quality(pd.read_parquet(CLEAN / "hourly.parquet"))
    json.dump(r, open(CLEAN / "quality.json", "w"), indent=1, default=str)
    print(json.dumps(_short(r), indent=1, default=str))
