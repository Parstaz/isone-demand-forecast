"""Quality report for data/clean/hourly.parquet, and the target check (report only).

    python -m src.quality            # prints the report, writes data/clean/quality.json
    python -m src.quality target     # prints the target check, writes data/clean/target_check.json

Target check: compares, hour by hour over all history, the API's D (data/raw/api_target_check, full-history
pull) with the bulk files' "Demand (MW)" and "Demand (MW) (Adjusted)" (latest extract of each source file).
"""
from __future__ import annotations

import gzip
import json
import sys

import numpy as np
import pandas as pd

from .clean import BULK_TIME, CLEAN, TZ, load_sources
from .ingest import API_HIST_DIR, BULK_DIR, read_manifest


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
        "forecast_zero_or_negative": int((f <= 0).sum()),
        "local_days": {"range": [str(first_full), str(last_full)],
                       "hours_per_day_counts": {str(k): int(v) for k, v in inner.value_counts().sort_index().items()},
                       "calendar_23h_days": int((cal_sizes == 23).sum()), "calendar_25h_days": int((cal_sizes == 25).sum()),
                       "days_with_23h_in_data": [str(x) for x in inner.index[inner == 23]],
                       "days_with_25h_in_data": [str(x) for x in inner.index[inner == 25]],
                       "days_with_other_counts": {str(k): int(v) for k, v in inner[~inner.isin([23, 24, 25])].items()}},
    }
    return r


# ---------------------------------------------------------------- target check
def latest_bulk_demand() -> pd.DataFrame:
    latest = {}
    for e in read_manifest():
        if e.get("written"):
            latest[e["source_file"]] = e["extract_file"]
    fr = []
    for f, x in sorted(latest.items()):
        raw = pd.read_csv(BULK_DIR / x, dtype=str, keep_default_na=False)
        df = pd.DataFrame({"period_utc": pd.to_datetime(raw["UTC Time at End of Hour"], format=BULK_TIME).dt.tz_localize("UTC")})
        for c, n in (("Demand (MW)", "bulk_D"), ("Demand (MW) (Adjusted)", "bulk_D_adj")):
            s = raw[c] if c in raw else pd.Series("", index=raw.index)
            df[n] = pd.to_numeric(s.str.replace(",", "", regex=False).str.strip().replace("", np.nan))
        df["bulk_file"] = f
        fr.append(df)
    return pd.concat(fr, ignore_index=True)


def api_history_demand() -> tuple[pd.DataFrame, str]:
    files = sorted(API_HIST_DIR.glob("isne_D_*.json.gz"))
    if not files:
        raise SystemExit("run `python -m src.ingest api-history` first")
    prefix = files[-1].name.rsplit("_p", 1)[0]
    rows = []
    for p in [x for x in files if x.name.startswith(prefix + "_p")]:
        rows += json.loads(gzip.decompress(p.read_bytes()))["response"]["data"]
    d = pd.DataFrame(rows)
    d = d[d["type"] == "D"]
    return pd.DataFrame({"period_utc": pd.to_datetime(d.period, format="%Y-%m-%dT%H").dt.tz_localize("UTC"),
                         "api_D": pd.to_numeric(d.value)}), prefix


def _cmp(m: pd.DataFrame, a: str, b: str) -> dict:
    both = m[a].notna() & m[b].notna()
    diff = (m.loc[both, a] - m.loc[both, b])
    ne = diff != 0
    ad = diff[ne].abs()
    pct = (100 * ad / m.loc[both, b][ne].abs().replace(0, np.nan))
    yr = m.loc[both].period_utc.dt.year
    by_year = pd.DataFrame({"hours_compared": both[both].groupby(yr).size(), "hours_differ": ne.groupby(yr).sum(),
                            "median_abs_diff": ad.groupby(yr[ne]).median(), "max_abs_diff": ad.groupby(yr[ne]).max()}).fillna(0)
    by_year["pct_hours_differ"] = (100 * by_year.hours_differ / by_year.hours_compared).round(2)
    return {"hours_both_present": int(both.sum()), "hours_equal": int((~ne).sum()), "hours_differ": int(ne.sum()),
            "pct_differ": round(100 * ne.mean(), 3) if len(ne) else None,
            "only_in_" + a: int((m[a].notna() & m[b].isna()).sum()), "only_in_" + b: int((m[b].notna() & m[a].isna()).sum()),
            "abs_diff_MW": ad.describe(percentiles=[.5, .9, .99]).round(1).to_dict() if len(ad) else None,
            "pct_diff": pct.describe(percentiles=[.5, .9, .99]).round(3).to_dict() if len(ad) else None,
            "by_year": {int(k): {kk: (float(vv) if isinstance(vv, (float, np.floating)) else int(vv)) for kk, vv in v.items()} for k, v in by_year.iterrows()},
            "largest_10": [{"period_utc": r.period_utc.isoformat(), a: r[a], b: r[b]} for _, r in
                           m.loc[both][ne].assign(_d=ad).sort_values("_d", ascending=False).head(10).iterrows()]}


def target_check() -> dict:
    bulk = latest_bulk_demand()
    dup = int(bulk.period_utc.duplicated().sum())
    bulk = bulk.drop_duplicates("period_utc", keep="last")
    api, prefix = api_history_demand()
    m = api.merge(bulk, on="period_utc", how="outer").sort_values("period_utc")
    r = {"api_pull": prefix, "bulk_duplicate_hours_dropped": dup,
         "range_api": [api.period_utc.min().isoformat(), api.period_utc.max().isoformat()],
         "range_bulk": [bulk.period_utc.min().isoformat(), bulk.period_utc.max().isoformat()],
         "api_D_vs_bulk_D": _cmp(m, "api_D", "bulk_D"),
         "api_D_vs_bulk_D_adj": _cmp(m, "api_D", "bulk_D_adj"),
         "bulk_D_vs_bulk_D_adj": _cmp(m, "bulk_D", "bulk_D_adj")}
    tri = m.dropna(subset=["api_D", "bulk_D", "bulk_D_adj"])
    r["three_way_on_hours_with_all_three"] = {
        "hours": int(len(tri)),
        "api_eq_D_and_eq_adj": int(((tri.api_D == tri.bulk_D) & (tri.api_D == tri.bulk_D_adj)).sum()),
        "api_eq_D_only": int(((tri.api_D == tri.bulk_D) & (tri.api_D != tri.bulk_D_adj)).sum()),
        "api_eq_adj_only": int(((tri.api_D != tri.bulk_D) & (tri.api_D == tri.bulk_D_adj)).sum()),
        "api_eq_neither": int(((tri.api_D != tri.bulk_D) & (tri.api_D != tri.bulk_D_adj)).sum())}
    gap = m[m.bulk_D.isna() & m.api_D.notna() & m.bulk_D_adj.notna()]
    r["hours_where_bulk_D_is_empty_but_api_D_exists"] = {
        "hours": int(len(gap)), "api_D_equals_bulk_D_adj": int((gap.api_D == gap.bulk_D_adj).sum()),
        "periods_utc": [x.isoformat() for x in gap.period_utc]}
    r["note"] = "API history starts at range_api[0]; earlier hours exist only in the bulk files."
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
    if sys.argv[1:] == ["target"]:
        r = target_check()
        json.dump(r, open(CLEAN / "target_check.json", "w"), indent=1, default=str)
    else:
        r = quality(pd.read_parquet(CLEAN / "hourly.parquet"))
        json.dump(r, open(CLEAN / "quality.json", "w"), indent=1, default=str)
    print(json.dumps(_short(r), indent=1, default=str))
