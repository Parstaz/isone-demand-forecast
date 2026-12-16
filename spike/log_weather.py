"""Weather spike (temporary, branch weather-spike only): log what Open-Meteo serves around the 09:40 ET forecast time.

Each run saves, under spike/logs/<ET date>/<HHMM>_<name>.json.gz, the raw bytes of:
- meta.json for ncep_gfs013, ncep_gfs025 and ecmwf_ifs025, read before and after the forecast calls;
- the Forecast API response for gfs_global and ecmwf_ifs025 (8 points, D..D+2, 5 variables);
- the Previous Runs API previous_day2 response for gfs_global (8 points, D-1..D+2, 5 variables).
One line per run goes to spike/logs/log.jsonl: run times from meta.json, HTTP status, X-RateLimit-* headers, timings
and any error text. HTTP errors and 429s are logged, never raised, so every run leaves a record.
Self-contained on purpose: it imports nothing from src/.
"""

from __future__ import annotations

import datetime as dt
import gzip
import hashlib
import io
import json
import time
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

ET = ZoneInfo("America/New_York")
OUT = Path(__file__).resolve().parent / "logs"
POINTS = {  # same as src/config.py WEATHER_POINTS on branch weather
    "ME": (43.66, -70.26),
    "NH": (42.99, -71.46),
    "VT": (44.48, -73.21),
    "CT": (41.76, -72.68),
    "RI": (41.82, -71.41),
    "SEMA": (41.64, -70.93),
    "WCMA": (42.26, -71.80),
    "NEMA": (42.36, -71.06),
}
VARS = ["temperature_2m", "dew_point_2m", "cloud_cover", "shortwave_radiation", "wind_speed_10m"]
META = ["ncep_gfs013", "ncep_gfs025", "ecmwf_ifs025"]
HEADERS = ["X-RateLimit-Cost", "X-RateLimit-Limit", "X-RateLimit-Remaining", "X-RateLimit-Reset", "Retry-After"]


def gz(body: bytes) -> bytes:
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as fh:
        fh.write(body)
    return buf.getvalue()


def call(name: str, url: str, params: dict | None, folder: Path, prefix: str) -> dict:
    """GET once; save the body whatever the status; return a log record."""
    rec = {"name": name, "url": url, "params": params, "requested_utc": dt.datetime.now(dt.UTC).isoformat()}
    t0 = time.monotonic()
    try:
        r = requests.get(url, params=params, timeout=120)
    except requests.RequestException as e:
        return rec | {"error": f"{type(e).__name__}: {e}"[:500], "seconds": round(time.monotonic() - t0, 2)}
    rec |= {
        "status": r.status_code,
        "seconds": round(time.monotonic() - t0, 2),
        "headers": {h: r.headers[h] for h in HEADERS if h in r.headers},
        "bytes": len(r.content),
        "sha256": hashlib.sha256(r.content).hexdigest(),
        "file": f"{folder.name}/{prefix}_{name}.json.gz",
    }
    (folder / f"{prefix}_{name}.json.gz").write_bytes(gz(r.content))
    if r.status_code != 200:
        rec["error"] = r.text[:500]
    return rec


def run_times(rec: dict, folder: Path) -> dict:
    """Run initialisation and availability from a saved meta.json, as ISO UTC."""
    if rec.get("status") != 200:
        return {}
    m = json.loads(gzip.decompress((folder.parent / rec["file"]).read_bytes()))
    iso = lambda k: dt.datetime.fromtimestamp(m[k], dt.UTC).isoformat() if k in m else None
    return {"init_utc": iso("last_run_initialisation_time"), "available_utc": iso("last_run_availability_time")}


def main() -> None:
    now = dt.datetime.now(ET)
    D = now.date()
    folder = OUT / str(D)
    folder.mkdir(parents=True, exist_ok=True)
    prefix = now.strftime("%H%M")
    lat = ",".join(str(p[0]) for p in POINTS.values())
    lon = ",".join(str(p[1]) for p in POINTS.values())
    common = {"latitude": lat, "longitude": lon, "timezone": "GMT"}
    log = {"run_et": now.isoformat(timespec="seconds"), "origin_day": str(D), "calls": []}

    def meta(tag):
        out = {}
        for m in META:
            rec = call(f"meta_{m}_{tag}", f"https://api.open-meteo.com/data/{m}/static/meta.json", None, folder, prefix)
            log["calls"].append(rec)
            out[m] = run_times(rec, folder)
        return out

    log["meta_before"] = meta("before")
    for model in ("gfs_global", "ecmwf_ifs025"):
        p = common | {"hourly": ",".join(VARS), "models": model, "start_date": str(D)}
        p["end_date"] = str(D + dt.timedelta(days=2))
        log["calls"].append(call(f"forecast_{model}", "https://api.open-meteo.com/v1/forecast", p, folder, prefix))
    p = common | {"hourly": ",".join(v + "_previous_day2" for v in VARS), "models": "gfs_global"}
    p |= {"start_date": str(D - dt.timedelta(days=1)), "end_date": str(D + dt.timedelta(days=2))}
    log["calls"].append(
        call("previous_day2_gfs_global", "https://previous-runs-api.open-meteo.com/v1/forecast", p, folder, prefix)
    )
    log["meta_after"] = meta("after")
    log["run_changed_during_fetch"] = {m: log["meta_before"][m] != log["meta_after"][m] for m in META}
    log["errors"] = [
        {"name": c["name"], "status": c.get("status"), "error": c["error"]} for c in log["calls"] if "error" in c
    ]
    with open(OUT / "log.jsonl", "a") as fh:
        fh.write(json.dumps(log) + "\n")
    print(json.dumps({k: log[k] for k in ("run_et", "meta_before", "run_changed_during_fetch", "errors")}, indent=1))


if __name__ == "__main__":
    main()
