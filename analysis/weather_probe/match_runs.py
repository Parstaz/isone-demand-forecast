"""Which model run does each previous_dayN value come from? Matches Previous Runs API values against Single Runs.

For valid hours on two days, every 6-hourly run from 3 days earlier is fetched from the Single Runs API, and
each previous_day0/1/2 value is listed with the runs (and lead times) that give the same value.
Usage: python -m analysis.weather_probe.match_runs 2026-12-11 2026-12-12
"""

import datetime as dt
import json
import sys
import urllib.error
import urllib.request

P = "latitude=42.36&longitude=-71.06&timezone=GMT"


def get(url):
    try:
        with urllib.request.urlopen(url, timeout=120) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError:
        return None


if __name__ == "__main__":
    first, last = (dt.date.fromisoformat(x) for x in sys.argv[1:3])
    start = dt.datetime.combine(first - dt.timedelta(days=3), dt.time())
    runs = [start + dt.timedelta(hours=6 * i) for i in range(4 * ((last - first).days + 4))]
    for model in ("gfs_global", "ecmwf_ifs025"):
        vals = {}
        for r in runs:
            d = get(
                f"https://single-runs-api.open-meteo.com/v1/forecast?{P}&hourly=temperature_2m"
                f"&models={model}&run={r:%Y-%m-%dT%H:%M}&forecast_days=5"
            )
            vals[r] = dict(zip(d["hourly"]["time"], d["hourly"]["temperature_2m"])) if d else {}
        ks = ["temperature_2m", "temperature_2m_previous_day1", "temperature_2m_previous_day2"]
        h = get(
            f"https://previous-runs-api.open-meteo.com/v1/forecast?{P}&hourly={','.join(ks)}"
            f"&models={model}&start_date={first}&end_date={last}"
        )["hourly"]
        print(model, "runs available:", [f"{r:%d/%HZ}" for r in runs if vals[r]])
        for k in ks:
            out = []
            for t, v in zip(h["time"], h[k]):
                vt = dt.datetime.fromisoformat(t)
                m = [r for r in runs if v is not None and vals[r].get(t) == v]
                out.append(
                    f"{t[8:13]}Z<-"
                    + ("/".join(f"{r:%d.%H}Z(+{int((vt - r).total_seconds() // 3600)}h)" for r in m) or "?")
                )
            print(" ", k)
            print("   ", " ".join(out[::3]))
