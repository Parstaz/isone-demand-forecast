"""Record the fixture for test W5: previous_day1/2 values vs the individual GFS runs they could come from.

Valid days 2026-09-30..2026-12-06 (68 days, includes the 2026-11-01 fall-back change) at two points (Boston, Burlington).
- tests/fixtures/w5_previous_runs.parquet: previous_day1 and previous_day2 for 5 variables, per valid hour and point.
- tests/fixtures/w5_runs.parquet: every 6-hourly gfs_global run from the Single Runs API, at lead 18..66 h.
Single Runs history only starts in April 2026, so this window cannot include a spring change.
Usage: python -m analysis.weather_probe.record_w5
"""

import datetime as dt
from pathlib import Path

import pandas as pd

from src.config import PREVIOUS_RUNS_URL, SINGLE_RUNS_URL, WEATHER_POINTS, WEATHER_VARS, WX_MODEL
from src.weather import RateLimiter, fetch

OUT = Path(__file__).resolve().parents[2] / "tests" / "fixtures"
POINTS = ["NEMA", "VT"]
FIRST, LAST = dt.date(2026, 9, 30), dt.date(2026, 12, 6)
LEADS = (18, 66)


def frames(body: bytes, names: list[str], rename: dict) -> list[pd.DataFrame]:
    import json

    d = json.loads(body)
    out = []
    for p, x in zip(POINTS, d if isinstance(d, list) else [d]):
        h = x["hourly"]
        f = pd.DataFrame({rename.get(n, n): pd.to_numeric(pd.Series(h[n]), errors="coerce") for n in names})
        f.insert(0, "valid_utc", pd.to_datetime(h["time"]).tz_localize("UTC"))
        f.insert(1, "point", p)
        out.append(f)
    return out


def main():
    lim = RateLimiter(400)
    lat = ",".join(str(WEATHER_POINTS[p][0]) for p in POINTS)
    lon = ",".join(str(WEATHER_POINTS[p][1]) for p in POINTS)
    names = [f"{v}_previous_day{k}" for k in (1, 2) for v in WEATHER_VARS]
    body, _ = fetch(
        PREVIOUS_RUNS_URL,
        {
            "latitude": lat,
            "longitude": lon,
            "start_date": str(FIRST),
            "end_date": str(LAST),
            "hourly": ",".join(names),
            "timezone": "GMT",
            "models": WX_MODEL,
        },
        3.0,
        lim,
    )
    prev = pd.concat(frames(body, names, {}), ignore_index=True)
    runs = pd.date_range(pd.Timestamp(FIRST - dt.timedelta(days=3), tz="UTC"), pd.Timestamp(LAST, tz="UTC"), freq="6h")
    parts, missing = [], []
    for r in runs:
        try:
            body, _ = fetch(
                SINGLE_RUNS_URL,
                {
                    "latitude": lat,
                    "longitude": lon,
                    "hourly": ",".join(WEATHER_VARS),
                    "timezone": "GMT",
                    "models": WX_MODEL,
                    "run": f"{r:%Y-%m-%dT%H:%M}",
                    "forecast_days": 4,
                },
                1.0,
                lim,
                retries=1,
            )
        except RuntimeError:
            missing.append(r)
            continue
        for f in frames(body, WEATHER_VARS, {}):
            lead = (f.valid_utc - r) / pd.Timedelta(hours=1)
            f = f[(lead >= LEADS[0]) & (lead <= LEADS[1])]
            parts.append(f.assign(run_utc=r))
    sr = pd.concat(parts, ignore_index=True)[["run_utc", "valid_utc", "point", *WEATHER_VARS]]
    OUT.mkdir(parents=True, exist_ok=True)
    prev.to_parquet(OUT / "w5_previous_runs.parquet", index=False)
    sr.to_parquet(OUT / "w5_runs.parquet", index=False)
    print(f"previous runs: {len(prev)} rows; single runs: {sr.run_utc.nunique()} runs, {len(sr)} rows")
    print("runs not available:", [f"{r:%Y-%m-%d %HZ}" for r in missing])


if __name__ == "__main__":
    main()
