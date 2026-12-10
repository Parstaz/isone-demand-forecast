"""Daily-origin backtest of all models through src.forecast_task.

    python -m src.backtest                         # full run: data/backtest/{forecasts.parquet, metrics.json, sample_week.png}
    python -m src.backtest dev '{"objective":"l1"}'  # development period only, LightGBM variant (for parameter choices)

Origins: every day D from 2019-01-01 to the day before the latest fully published operating day.
Periods are split by target operating day: development = targets up to 2021-12-31, test = targets from 2022-01-01 onward.
Scoring excludes imputed hours and covers only hours where every model, and the archived ISO-NE forecast, has a value.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import forecast_task as task
from .models import FEATURE_SET, FEATURE_SETS, PARAMS, ROUNDS, LightGBMModel, MSTLModel, SeasonalNaive

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "backtest"
FIRST_ORIGIN = dt.date(2019, 1, 1)
DEV_END = dt.date(2021, 12, 31)  # last target day in development
ARCHIVED = "isone_archived"
ARCHIVED_LABEL = "ISO-NE forecast (archived, may have been revised after publication)"
SEASON = {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring",
          6: "summer", 7: "summer", 8: "summer", 9: "fall", 10: "fall", 11: "fall"}


def load():
    h = pd.read_parquet(ROOT / "data" / "clean" / "hourly.parquet")
    s = h.set_index("period_utc")
    return s.demand_mwh.sort_index(), s.is_imputed.sort_index(), s.isone_forecast_archived_mwh.sort_index()


def last_full_day(series: pd.Series) -> dt.date:
    d = (series.dropna().index.max() - pd.Timedelta(hours=1)).tz_convert(task.TZ).date()
    while True:
        p = task.operating_day_periods(d)
        if series.reindex(p).notna().all():
            return d
        d -= dt.timedelta(days=1)


# ---------------------------------------------------------------- runners
_S = None


def _init(series):
    global _S
    _S = series


def _mstl_chunk(days):
    m = MSTLModel()
    return [task.forecast(m, _S, D) for D in days]


def run_mstl(series, origins, workers=None):
    workers = workers or min(8, os.cpu_count() or 1)
    chunks = [origins[i::workers] for i in range(workers)]
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(series,)) as ex:
        res = list(ex.map(_mstl_chunk, chunks))
    out = {}
    for c, r in zip(chunks, res):
        out.update(dict(zip(c, r)))
    return [out[D] for D in origins]


def to_long(name, origins, fcs):
    return pd.concat([pd.DataFrame({"model": name, "origin_date": D, "period_utc": f.index, "forecast": f.to_numpy()})
                      for D, f in zip(origins, fcs)], ignore_index=True)


def run(origins, series, imputed, archived, lgb_params=None, lgb_rounds=ROUNDS, models=("seasonal_naive", "mstl", "lightgbm")):
    parts, timing = [], {}
    if "seasonal_naive" in models:
        t = time.time(); m = SeasonalNaive()
        parts.append(to_long(m.name, origins, [task.forecast(m, series, D) for D in origins])); timing[m.name] = time.time() - t
    if "mstl" in models:
        t = time.time()
        parts.append(to_long("mstl", origins, run_mstl(series, origins))); timing["mstl"] = time.time() - t
    for name in [x for x in models if x.startswith("lightgbm")]:  # "lightgbm" = default feature set, "lightgbm_v1"/"lightgbm_v2" explicit
        fs = name.split("_", 1)[1] if "_" in name else None
        t = time.time(); m = LightGBMModel(series, imputed, params=lgb_params, rounds=lgb_rounds, feature_set=fs)
        parts.append(to_long(name, origins, [task.forecast(m, series, D) for D in origins]))
        timing[name] = time.time() - t; timing[name + "_retrains"] = len(m.boosters)
    tp = pd.concat([pd.DataFrame({"origin_date": D, "period_utc": task.target_periods(D)}) for D in origins], ignore_index=True)
    parts.append(tp.assign(model=ARCHIVED, forecast=archived.reindex(tp.period_utc).to_numpy()))
    f = pd.concat(parts, ignore_index=True)
    f["target_date"] = f.origin_date + dt.timedelta(days=1)
    f["period_local"] = f.period_utc.dt.tz_convert(task.TZ)
    f["actual"] = series.reindex(f.period_utc).to_numpy()
    f["is_imputed"] = imputed.reindex(f.period_utc, fill_value=False).to_numpy()
    f["split"] = np.where(f.target_date <= DEV_END, "dev", "test")
    cols = ["model", "origin_date", "target_date", "period_utc", "period_local", "forecast", "actual", "is_imputed", "split"]
    return f[cols], timing


# ---------------------------------------------------------------- metrics
def scored(f: pd.DataFrame) -> pd.DataFrame:
    """Wide table of hours that count: actual present, not imputed, every model has a forecast."""
    w = f.pivot(index="period_utc", columns="model", values="forecast")
    models = list(w.columns)
    attrs = f.drop_duplicates("period_utc").set_index("period_utc")[["split", "target_date", "actual", "is_imputed"]]
    w = attrs.join(w).reset_index()
    w = w[w.actual.notna() & ~w.is_imputed.astype(bool)].dropna(subset=models)
    return w, models


def metric_block(w, models, base="seasonal_naive"):
    out = {}
    for m in models:
        e = w[m] - w.actual
        peaks = w.groupby("target_date").agg(fmax=(m, "max"), amax=("actual", "max"))
        out[m] = {"MAPE_pct": float((100 * e.abs() / w.actual).mean()), "MAE_MWh": float(e.abs().mean()),
                  "peak_error_MWh": float((peaks.fmax - peaks.amax).abs().mean()), "bias_MWh": float(e.mean()),
                  "hours": int(len(w)), "days": int(w.target_date.nunique())}
    for m in models:
        out[m]["skill_vs_naive_MAE_pct"] = 100 * (1 - out[m]["MAE_MWh"] / out[base]["MAE_MWh"])
        out[m]["skill_vs_naive_MAPE_pct"] = 100 * (1 - out[m]["MAPE_pct"] / out[base]["MAPE_pct"])
    return {m: {k: (round(v, 3) if isinstance(v, float) else v) for k, v in d.items()} for m, d in out.items()}


def metrics(f):
    w, models = scored(f)
    r = {}
    for sp in ("dev", "test"):
        if (w.split == sp).any():
            r[sp] = metric_block(w[w.split == sp], models)
    t = w[w.split == "test"]
    if len(t):
        r["test_by_year"] = {int(y): metric_block(g, models) for y, g in t.groupby(pd.to_datetime(t.target_date).dt.year)}
        seas = pd.to_datetime(t.target_date).dt.month.map(SEASON)
        r["test_by_season"] = {s: metric_block(t[seas == s], models) for s in ("winter", "spring", "summer", "fall")}
    return r


def table(block: dict) -> str:
    cols = ["MAPE_pct", "MAE_MWh", "peak_error_MWh", "skill_vs_naive_MAE_pct", "bias_MWh"]
    lines = ["| model | " + " | ".join(cols) + " |", "|---|" + "---:|" * len(cols)]
    for m, d in block.items():
        lines.append(f"| {m} | " + " | ".join(f"{d[c]:.2f}" if 'pct' in c else f"{d[c]:.0f}" for c in cols) + " |")
    return "\n".join(lines)


def plot_week(f, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = f[(f.split == "test") & (f.model == "seasonal_naive")]
    peak_day = t.loc[t.actual.idxmax(), "target_date"]
    start = peak_day - dt.timedelta(days=peak_day.weekday())  # Monday of the week holding the test-period peak
    days = {start + dt.timedelta(days=i) for i in range(7)}
    wk = f[f.target_date.isin(days)]
    fig, ax = plt.subplots(figsize=(13, 5), dpi=120)
    a = wk[wk.model == "seasonal_naive"].sort_values("period_local")
    ax.plot(a.period_local, a.actual, color="black", lw=2.2, label="actual (EIA adjusted demand)")
    styles = {"seasonal_naive": ("#9e9e9e", "--"), "mstl": ("#1f77b4", "-"), "lightgbm_v1": ("#ff9896", "-"),
              "lightgbm_v2": ("#d62728", "-"), ARCHIVED: ("#2ca02c", ":")}
    for m, (c, ls) in styles.items():
        x = wk[wk.model == m].sort_values("period_local")
        ax.plot(x.period_local, x.forecast, color=c, ls=ls, lw=1.4, label=ARCHIVED_LABEL if m == ARCHIVED else m)
    ax.set_title(f"Day-ahead forecasts vs actual, ISO-NE, week of {start} (holds the test-period peak)")
    ax.set_ylabel("MWh"); ax.grid(alpha=.3); ax.legend(fontsize=8, loc="upper left")
    fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(path); plt.close(fig)
    return str(start)


def main(argv):
    series, imputed, archived = load()
    last = last_full_day(series)
    if argv[:1] == ["dev"]:
        params = json.loads(argv[1]) if len(argv) > 1 else {}
        rounds = params.pop("rounds", ROUNDS)
        origins = list(pd.date_range(FIRST_ORIGIN, DEV_END - dt.timedelta(days=1)).date)
        t0 = time.time()
        lgbs = tuple(params.pop("models", ["lightgbm"]))
        f, timing = run(origins, series, imputed, archived, lgb_params=params, lgb_rounds=rounds, models=("seasonal_naive",) + lgbs)
        r = metrics(f)["dev"]
        print(f"DEV {params} rounds={rounds}: {time.time() - t0:.0f}s"); print(table(r))
        return
    origins = list(pd.date_range(FIRST_ORIGIN, last - dt.timedelta(days=1)).date)
    t0 = time.time()
    f, timing = run(origins, series, imputed, archived, models=("seasonal_naive", "mstl", "lightgbm_v1", "lightgbm_v2"))
    total = time.time() - t0
    OUT.mkdir(parents=True, exist_ok=True)
    f.to_parquet(OUT / "forecasts.parquet", index=False)
    r = metrics(f)
    week = plot_week(f, OUT / "sample_week.png")
    meta = {"generated_at_utc": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
            "origins": [str(origins[0]), str(origins[-1])], "n_origins": len(origins), "latest_full_operating_day": str(last),
            "dev_targets": f"{FIRST_ORIGIN + dt.timedelta(days=1)}..{DEV_END}", "test_targets": f"{DEV_END + dt.timedelta(days=1)}..{last}",
            "origin": "10:00 America/New_York on D; target = operating day D+1; demand available through hour ending 08:00 ET on D",
            "scoring": "imputed hours excluded; only hours where every model and the archived forecast have a value",
            "isone_archived": ARCHIVED_LABEL, "lightgbm_params": {**PARAMS, "rounds": ROUNDS},
            "lightgbm_feature_sets": FEATURE_SETS, "live_feature_set": FEATURE_SET,
            "runtime_s": {k: round(v, 1) if isinstance(v, float) else v for k, v in timing.items()} | {"total": round(total, 1)},
            "sample_week_start": week}
    json.dump({"meta": meta, **r}, open(OUT / "metrics.json", "w"), indent=1, default=str)
    print(json.dumps(meta, indent=1, default=str))
    for k in ("dev", "test"):
        print(f"\n### {k}\n" + table(r[k]))
    for k in ("test_by_year", "test_by_season"):
        for g, b in r[k].items():
            print(f"\n### {k} {g}\n" + table(b))


if __name__ == "__main__":
    main(sys.argv[1:])
