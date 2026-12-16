"""For an origin day D: how many target hours of D+1 could use previous_day1 / previous_day2 without leakage?

Assumes previous_dayN at valid hour t comes from the run initialised at floor_6h(t - 24*N h) (see match_runs.py),
and conservative availability lags after initialisation (GFS 6.5 h, ECMWF 8.5 h).
Usage: python -m analysis.weather_probe.leak_table 2026-01-14 2026-07-14 2026-03-07 2026-03-08 2026-10-31
"""

import datetime as dt
import sys

import pandas as pd

TZ = "America/New_York"
LAG = {"GFS": pd.Timedelta(hours=6.5), "ECMWF IFS 0.25": pd.Timedelta(hours=8.5)}

if __name__ == "__main__":
    for D in (dt.date.fromisoformat(x) for x in sys.argv[1:]):
        origin = pd.Timestamp(f"{D} 10:00").tz_localize(TZ).tz_convert("UTC")
        s = pd.Timestamp(D + dt.timedelta(days=1)).tz_localize(TZ).tz_convert("UTC")
        e = pd.Timestamp(D + dt.timedelta(days=2)).tz_localize(TZ).tz_convert("UTC")
        tg = pd.date_range(s + pd.Timedelta(hours=1), e, freq="h")
        print(f"D={D} origin={origin:%H:%MZ} targets {len(tg)} h, {tg[0]:%d %H}Z..{tg[-1]:%d %H}Z")
        for name, lag in LAG.items():
            for n in (1, 2):
                init = (tg - pd.Timedelta(hours=24 * n)).floor("6h")
                ok = (init + lag) <= origin
                lead = ((tg - init) / pd.Timedelta(hours=1)).astype(int)
                print(
                    f"   {name:15s} previous_day{n}: safe {ok.sum():2d}/{len(tg)}; "
                    f"runs {init.min():%d %HZ}..{init.max():%d %HZ}; lead {lead.min()}-{lead.max()} h"
                )
            r = (origin - lag).floor("6h")
            lo, hi = (int((x - r) / pd.Timedelta(hours=1)) for x in (tg[0], tg[-1]))
            print(f"   {name:15s} freshest run at origin: {r:%d %HZ}, lead {lo}-{hi} h")
