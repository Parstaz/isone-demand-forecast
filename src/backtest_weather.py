"""Weather backtest (docs/WEATHER_PLAN.md §5). Stage 2: development period only.

While config.WEATHER_TEST_PERIOD_LOCKED is True, run() refuses any origin whose target day is after DEV_END,
and the existing models' forecasts are read with a parquet filter on split == "dev", so no test-period row is loaded.

  python -m src.backtest_weather dev       # lightgbm_wx with ERA5 inputs (variant a, oracle) vs v2 / MSTL / naive
  python -m src.backtest_weather fecheck   # temperature-only variant: ERA5 vs GFS previous_day2 inputs, Apr-Dec 2021

Outputs: data/backtest/weather/ (never data/backtest/forecasts.parquet or metrics.json).
"""

from __future__ import annotations

import datetime as dt
import json
import sys
import time

import pandas as pd

from . import forecast_task as task
from . import weather as W
from . import zone_weights
from .backtest import load
from .config import (
    BACKTEST_DIR,
    BACKTEST_FIRST_ORIGIN,
    DEV_END,
    ERA5,
    PD2,
    SEASONS,
    TZ,
    WEATHER_TEST_PERIOD_LOCKED,
)
from .weather_features import WX_TEMP, LightGBMWxModel

OUT = BACKTEST_DIR / "weather"
EXISTING = ("seasonal_naive", "mstl", "lightgbm_v2")
FECHECK_TARGETS = (dt.date(2021, 4, 1), dt.date(2021, 12, 31))


class TestPeriodLocked(RuntimeError):
    pass


def check_dev_only(origins) -> None:
    if WEATHER_TEST_PERIOD_LOCKED and any(D + dt.timedelta(days=1) > DEV_END for D in origins):
        raise TestPeriodLocked(f"test-period targets (after {DEV_END}) are locked in this stage")


def dev_origins() -> list[dt.date]:
    return list(pd.date_range(BACKTEST_FIRST_ORIGIN, DEV_END - dt.timedelta(days=1)).date)


def existing_dev_forecasts() -> pd.DataFrame:
    """The committed backtest forecasts of the existing models, dev rows only (filtered while reading)."""
    f = pd.read_parquet(BACKTEST_DIR / "forecasts.parquet", filters=[("split", "==", "dev")])
    assert (f.split == "dev").all()
    return f[f.model.isin(EXISTING)][["model", "origin_date", "period_utc", "forecast"]]


def run(model: LightGBMWxModel, series, weather: pd.DataFrame, origins, oracle: bool) -> tuple[pd.DataFrame, list]:
    """Forecast every origin; origins without complete inference weather are skipped and returned."""
    check_dev_only(origins)
    w = weather[weather.source.isin(model.weather_sources)].sort_values("valid_utc")
    vt = pd.DatetimeIndex(w.valid_utc)
    parts, skipped = [], []
    for D in origins:
        t = task.target_periods(D)
        lo, hi = vt.searchsorted(t[0] - pd.Timedelta(hours=30)), vt.searchsorted(t[-1], side="right")
        try:
            f = task.forecast(model, series, D, weather=w.iloc[lo:hi], oracle=oracle)  # window only for speed
        except ValueError:
            skipped.append(D)
            continue
        parts.append(pd.DataFrame({"origin_date": D, "period_utc": f.index, "forecast": f.to_numpy()}))
    return pd.concat(parts, ignore_index=True), skipped


def scored_frame(fc: dict[str, pd.DataFrame], series, imputed) -> pd.DataFrame:
    """Wide frame of hours where every model has a forecast and the actual is known and not imputed."""
    w = None
    for name, f in fc.items():
        x = f.set_index("period_utc").forecast.rename(name)
        w = x.to_frame() if w is None else w.join(x, how="inner")
    w["actual"] = series.reindex(w.index).to_numpy()
    w = w[w.actual.notna() & ~imputed.reindex(w.index, fill_value=False).to_numpy()]
    loc = (w.index - pd.Timedelta(hours=1)).tz_convert(TZ)
    w["target_date"] = loc.date
    w["season"] = pd.Series(loc.month, index=w.index).map(SEASONS).to_numpy()
    w["hour"] = loc.hour  # local starting hour 0-23
    return w


def block(w: pd.DataFrame, models: list[str], peak: bool = True) -> dict:
    out = {}
    for m in models:
        e = w[m] - w.actual
        d = {"MAPE_pct": float((100 * e.abs() / w.actual).mean()), "MAE_MWh": float(e.abs().mean())}
        if peak:
            pk = w.groupby("target_date").agg(f=(m, "max"), a=("actual", "max"))
            d["peak_error_MWh"] = float((pk.f - pk.a).abs().mean())
        out[m] = {k: round(v, 3) for k, v in d.items()} | {"hours": len(w), "days": int(w.target_date.nunique())}
    return out


def report(w, models) -> dict:
    return {
        "overall": block(w, models),
        "by_season": {
            s: block(w[w.season == s], models) for s in ("winter", "spring", "summer", "fall") if (w.season == s).any()
        },
        "by_hour": {int(h): block(g, models, peak=False) for h, g in w.groupby("hour")},
    }


def md_table(b: dict, cols=("MAPE_pct", "MAE_MWh", "peak_error_MWh")) -> str:
    cols = [c for c in cols if c in next(iter(b.values()))]
    lines = ["| model | " + " | ".join(cols) + " |", "|---|" + "---:|" * len(cols)]
    for m, d in b.items():
        lines.append(f"| {m} | " + " | ".join(f"{d[c]:.2f}" if "pct" in c else f"{d[c]:.0f}" for c in cols) + " |")
    return "\n".join(lines)


def setup():
    series, imputed, _ = load()
    wx = W.read_clean()
    return series, imputed, wx, zone_weights.load()


def dev():
    series, imputed, wx, weights = setup()
    origins = dev_origins()
    t0 = time.time()
    m = LightGBMWxModel(series, imputed, wx[wx.source == ERA5], weights, inference_source=ERA5)
    f, skipped = run(m, series, wx, origins, oracle=True)
    secs = time.time() - t0
    fc = {"lightgbm_wx_era5": f} | {k: g for k, g in existing_dev_forecasts().groupby("model")}
    models = ["lightgbm_wx_era5", "lightgbm_v2", "mstl", "seasonal_naive"]
    w = scored_frame({k: fc[k] for k in models}, series, imputed)
    assert w.target_date.max() <= DEV_END
    r = report(w, models)
    meta = {
        "variant": "a (ERA5 inputs at inference, oracle; upper bound, not achievable live)",
        "targets": f"{w.target_date.min()}..{w.target_date.max()}",
        "origins_run": len(origins) - len(skipped),
        "origins_skipped_missing_weather": [str(d) for d in skipped],
        "training_origins_skipped_by_retrain": {str(k): v for k, v in m.skipped.items()},
        "features": m.cols,
        "runtime_s": round(secs, 1),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    f.assign(model="lightgbm_wx_era5").to_parquet(OUT / "dev_forecasts_lightgbm_wx_era5.parquet", index=False)
    (OUT / "dev_metrics.json").write_text(json.dumps({"meta": meta, **r}, indent=1, default=str) + "\n")
    print(json.dumps(meta, indent=1, default=str)[:1500])
    print("\n### dev overall\n" + md_table(r["overall"]))
    for s, b in r["by_season"].items():
        print(f"\n### dev {s}\n" + md_table(b))


def fecheck():
    series, imputed, wx, weights = setup()
    a, b = FECHECK_TARGETS
    origins = list(pd.date_range(a - dt.timedelta(days=1), b - dt.timedelta(days=1)).date)
    m = LightGBMWxModel(series, imputed, wx[wx.source == ERA5], weights, inference_source=ERA5, wx_cols=WX_TEMP)
    f_era5, sk1 = run(m, series, wx, origins, oracle=True)
    m.inference_source, m.weather_sources = PD2, (PD2,)  # same trained boosters, honest previous_day2 inputs
    f_pd2, sk2 = run(m, series, wx, origins, oracle=False)
    w = scored_frame({"temp_only_era5": f_era5, "temp_only_gfs_pd2": f_pd2}, series, imputed)
    assert w.target_date.max() <= DEV_END
    r = report(w, ["temp_only_era5", "temp_only_gfs_pd2"])
    meta = {
        "variant": "temperature-only lightgbm_wx trained on ERA5; scored with ERA5 vs GFS previous_day2 temperature",
        "targets": f"{w.target_date.min()}..{w.target_date.max()}",
        "skipped": {"era5": [str(d) for d in sk1], "gfs_pd2": [str(d) for d in sk2]},
        "features": m.cols,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "dev_fecheck.json").write_text(json.dumps({"meta": meta, **r}, indent=1, default=str) + "\n")
    print(json.dumps(meta, indent=1, default=str))
    print("\n### overall\n" + md_table(r["overall"]))
    for s, bl in r["by_season"].items():
        print(f"\n### {s}\n" + md_table(bl))


if __name__ == "__main__":
    {"dev": dev, "fecheck": fecheck}[sys.argv[1]]()
