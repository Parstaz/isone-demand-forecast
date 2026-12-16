"""Daily coverage runs of Previous Runs API variables at one point (Boston), 2021-01-01..today.

A day counts as "full" only if all 24 UTC hours are non-null.
Usage: python -m analysis.weather_probe.scan_coverage gfs_global ecmwf_ifs025
"""

import datetime as dt
import json
import sys
import urllib.request
from collections import OrderedDict

VARS = ["temperature_2m", "dew_point_2m", "cloud_cover", "shortwave_radiation", "wind_speed_10m"]


def runs(times, values):
    days = OrderedDict()
    for t, a in zip(times, values):
        days.setdefault(t[:10], 0)
        days[t[:10]] += a is not None
    out, cur = [], None
    for day, n in days.items():
        st = "full" if n == 24 else ("none" if n == 0 else "part")
        if cur and cur[0] == st:
            cur[2] = day
        else:
            cur = [st, day, day]
            out.append(cur)
    return out


if __name__ == "__main__":
    end = dt.date.today() + dt.timedelta(days=1)
    vs = [f"{v}_previous_day{k}" for v in VARS for k in (1, 2)]
    for model in sys.argv[1:]:
        url = (
            "https://previous-runs-api.open-meteo.com/v1/forecast?latitude=42.36&longitude=-71.06"
            f"&start_date=2021-01-01&end_date={end}&hourly={','.join(vs)}&timezone=GMT&models={model}"
        )
        with urllib.request.urlopen(url, timeout=300) as r:
            print(model, "cost", r.headers.get("X-RateLimit-Cost"))
            h = json.loads(r.read())["hourly"]
        for v in vs:
            rr = [x for x in runs(h["time"], h[v]) if x[0] != "part"]
            print(f"  {v:38s}", "; ".join(f"{s}:{a}..{b}" for s, a, b in rr))
