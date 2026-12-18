"""Weather inputs from Open-Meteo (see docs/WEATHER_PLAN.md).

Raw responses are saved byte for byte (gzip) and never overwritten. The clean table has one row per
(valid_utc, point, source, issued_utc), with one column per variable. Every row carries:
- `issued_utc`: when the value was produced (model run initialisation; for ERA5 the valid hour itself);
- `available_utc`: the earliest time the value could have been fetched. forecast_task.weather_available()
  filters on it, so a forecast for origin D only ever sees weather that existed at the origin.

Sources:
- `era5`: Historical Weather API, models=era5. Available at valid_utc + ERA5_AVAILABILITY_LAG. Training only.
- `gfs_global_pd2`: Previous Runs API, <var>_previous_day2 of gfs_global. previous_day2 at valid hour t comes from
  the run initialised at floor_6h(t - 48 h) (analysis/weather_probe/, test W5), so it is available at that run's
  initialisation + GFS_AVAILABILITY_LAG.

CLI:
  python -m src.weather backfill [era5|pd2] [--end YYYY-MM-DD]   # chunked, within rate limits; resumable
  python -m src.weather build                                     # raw -> data/clean/weather/
"""

from __future__ import annotations

import argparse
import datetime as dt
import gzip
import hashlib
import io
import json
import sys
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .config import (
    ERA5,
    ERA5_AVAILABILITY_LAG,
    ERA5_START,
    ERA5_URL,
    GFS_AVAILABILITY_LAG,
    OPEN_METEO_COST_PER_MINUTE,
    OPEN_METEO_TIMEOUT_S,
    PD2,
    PD2_LEAD,
    PD2_START,
    PREVIOUS_RUNS_URL,
    RUN_CYCLE,
    TZ,
    WEATHER_BACKFILL_DIR,
    WEATHER_CLEAN_DIR,
    WEATHER_POINTS,
    WEATHER_VARS,
    WX_MODEL,
)

KEY = ["valid_utc", "point", "source", "issued_utc"]
COLUMNS = [*KEY, "available_utc", *WEATHER_VARS, "lat_grid", "lon_grid", "raw_file"]
PD2_SUFFIX = "_previous_day2"


# --- timestamps ------------------------------------------------------------------------------------------------


def pd2_issued(valid_utc: pd.DatetimeIndex | pd.Series) -> pd.DatetimeIndex:
    """Run initialisation behind previous_day2 at each valid hour: floor_6h(valid - 48 h). Pure UTC, so DST-free."""
    v = pd.DatetimeIndex(valid_utc)
    return (v - PD2_LEAD).floor(RUN_CYCLE)


def stamps(source: str, valid_utc: pd.DatetimeIndex) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    """(issued_utc, available_utc) for each valid hour of a source."""
    v = pd.DatetimeIndex(valid_utc)
    if source == ERA5:
        return v, v + ERA5_AVAILABILITY_LAG
    if source == PD2:
        issued = pd2_issued(v)
        return issued, issued + GFS_AVAILABILITY_LAG
    raise ValueError(f"unknown weather source {source!r}")


# --- requests and rate limiting ------------------------------------------------------------------------------


def estimated_cost(n_locations: int, n_vars: int, days: int) -> float:
    """Open-Meteo's weighting, as measured: locations x vars/10 x max(1, days/14), at least 1."""
    return max(1.0, n_locations * n_vars / 10 * max(1.0, days / 14))


class RateLimiter:
    """Keeps the summed cost of requests in any 60 s window below `per_minute`."""

    def __init__(self, per_minute: float = OPEN_METEO_COST_PER_MINUTE, clock=time.monotonic, sleep=time.sleep):
        self.per_minute, self.clock, self.sleep = per_minute, clock, sleep
        self.spent: deque[tuple[float, float]] = deque()

    def wait(self, cost: float) -> None:
        cost = min(cost, self.per_minute)  # a single larger request is allowed once the window is empty
        while True:
            now = self.clock()
            while self.spent and now - self.spent[0][0] >= 60:
                self.spent.popleft()
            if sum(c for _, c in self.spent) + cost <= self.per_minute:
                self.spent.append((now, cost))
                return
            self.sleep(60 - (now - self.spent[0][0]) + 0.5)


def fetch(url: str, params: dict, cost: float, limiter: RateLimiter, get: Callable | None = None, retries: int = 3):
    """GET with rate limiting; retries 429 and 5xx. Returns (body_bytes, info). Raises on failure."""
    get = get or requests.get
    info = {"url": url, "params": params, "estimated_cost": cost}
    for attempt in range(retries + 1):
        limiter.wait(cost)
        try:
            r = get(url, params=params, timeout=OPEN_METEO_TIMEOUT_S)
        except requests.RequestException as e:
            if attempt == retries:
                raise
            print(f"  retry {attempt + 1}: {type(e).__name__}", file=sys.stderr)
            limiter.sleep(10 * 2**attempt)
            continue
        info |= {"status": r.status_code, "cost": r.headers.get("X-RateLimit-Cost")}
        if r.status_code == 200:
            return r.content, info
        if (r.status_code == 429 or r.status_code >= 500) and attempt < retries:
            print(f"  HTTP {r.status_code}, retry {attempt + 1} in 65 s", file=sys.stderr)
            limiter.sleep(65)
            continue
        raise RuntimeError(f"Open-Meteo HTTP {r.status_code}: {r.text[:300]}")
    raise AssertionError("unreachable")


def check_body(body: bytes, variables: list[str]) -> dict:
    """Parse and validate one single-location response; raises if it is not a complete hourly payload."""
    d = json.loads(body)
    if not isinstance(d, dict) or "hourly" not in d:
        raise ValueError(f"no hourly data: {str(d)[:200]}")
    h = d["hourly"]
    n = len(h.get("time", []))
    missing = [v for v in variables if len(h.get(v, [])) != n]
    if n == 0 or missing:
        raise ValueError(f"incomplete response: {n} hours, bad variables {missing}")
    if d.get("utc_offset_seconds", 0) != 0:
        raise ValueError("expected timezone=GMT")
    return d


# --- raw files ---------------------------------------------------------------------------------------------


def gz(body: bytes) -> bytes:
    """Deterministic gzip (mtime 0), so the same response always gives the same file."""
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as fh:
        fh.write(body)
    return buf.getvalue()


def write_raw(body: bytes, path: Path, manifest: Path, info: dict) -> None:
    """Save one response (exclusive create) and append its manifest line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "xb") as fh:
        fh.write(gz(body))
    entry = {
        "file": str(path.relative_to(manifest.parent)),
        "sha256_body": hashlib.sha256(body).hexdigest(),
        "bytes": len(body),
        "fetched_utc": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
        **info,
    }
    with open(manifest, "a") as fh:
        fh.write(json.dumps(entry, default=str) + "\n")


def chunks(start: dt.date, end: dt.date) -> list[tuple[dt.date, dt.date]]:
    """Calendar-year chunks covering start..end (inclusive)."""
    out, a = [], start
    while a <= end:
        b = min(dt.date(a.year, 12, 31), end)
        out.append((a, b))
        a = b + dt.timedelta(days=1)
    return out


def backfill(
    source: str, end: dt.date, root: Path = WEATHER_BACKFILL_DIR, get=None, limiter=None, start: dt.date | None = None
) -> list[Path]:
    """Fetch one source for every point, one request per point and calendar year. Skips files that exist.
    `start` defaults to the source's first date (ERA5_START / PD2_START); pass it to add an earlier range."""
    limiter = limiter or RateLimiter()
    manifest = root / "manifest.jsonl"
    if source == ERA5:
        url, default_start, extra, names = ERA5_URL, ERA5_START, {"models": "era5"}, WEATHER_VARS
    elif source == PD2:
        url, default_start, extra, names = (
            PREVIOUS_RUNS_URL,
            PD2_START,
            {"models": WX_MODEL},
            [v + PD2_SUFFIX for v in WEATHER_VARS],
        )
    else:
        raise ValueError(source)
    start = start or default_start
    written = []
    for point, (lat, lon) in WEATHER_POINTS.items():
        for a, b in chunks(start, end):
            path = root / source / f"{point}_{a}_{b}.json.gz"
            if path.exists():
                continue
            params = {
                "latitude": lat,
                "longitude": lon,
                "start_date": str(a),
                "end_date": str(b),
                "hourly": ",".join(names),
                "timezone": "GMT",
                **extra,
            }
            cost = estimated_cost(1, len(names), (b - a).days + 1)
            body, info = fetch(url, params, cost, limiter, get=get)
            check_body(body, names)
            write_raw(body, path, manifest, info | {"source": source, "point": point})
            written.append(path)
            print(f"  {source} {point} {a}..{b}: cost {info.get('cost')}")
    return written


# --- parsing and the clean table ------------------------------------------------------------------------------


def parse(body: bytes, point: str, source: str, raw_file: str = "") -> pd.DataFrame:
    """One single-location response -> clean rows. Hours with every variable null are dropped."""
    d = json.loads(body)
    h = d["hourly"]
    valid = pd.DatetimeIndex(pd.to_datetime(h["time"]), name="valid_utc").tz_localize("UTC")
    suffix = PD2_SUFFIX if source == PD2 else ""
    vals = {v: np.array(h[v + suffix], dtype=float) for v in WEATHER_VARS}  # None -> nan
    issued, available = stamps(source, valid)
    df = pd.DataFrame(
        {
            "valid_utc": valid,
            "point": point,
            "source": source,
            "issued_utc": issued,
            "available_utc": available,
            **vals,
            "lat_grid": float(d["latitude"]),
            "lon_grid": float(d["longitude"]),
            "raw_file": raw_file,
        }
    )
    return df[df[WEATHER_VARS].notna().any(axis=1)].reset_index(drop=True)[COLUMNS]


def read_manifest(root: Path = WEATHER_BACKFILL_DIR) -> list[dict]:
    m = root / "manifest.jsonl"
    return [json.loads(x) for x in m.read_text().splitlines()] if m.exists() else []


def build_clean(raw_root: Path = WEATHER_BACKFILL_DIR, clean_root: Path = WEATHER_CLEAN_DIR) -> list[Path]:
    """Rebuild data/clean/weather/<source>/YYYY-MM.parquet from the raw files. Rewrites only changed partitions."""
    parts = []
    for e in read_manifest(raw_root):
        body = gzip.decompress((raw_root / e["file"]).read_bytes())
        parts.append(parse(body, e["point"], e["source"], raw_file=e["file"]))
    if not parts:
        return []
    df = pd.concat(parts, ignore_index=True)
    df = df.drop_duplicates(KEY, keep="last").sort_values(["source", "point", "valid_utc", "issued_utc"])
    changed = []
    month = df.valid_utc.dt.strftime("%Y-%m")
    for (source, m), g in df.groupby([df.source, month], sort=True):
        path = clean_root / source / f"{m}.parquet"
        buf = io.BytesIO()
        g.reset_index(drop=True).to_parquet(buf, index=False)
        if path.exists() and path.read_bytes() == buf.getvalue():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(buf.getvalue())
        changed.append(path)
    return changed


def read_clean(sources=(ERA5, PD2), clean_root: Path = WEATHER_CLEAN_DIR) -> pd.DataFrame:
    files = [p for s in sources for p in sorted((clean_root / s).glob("*.parquet"))]
    if not files:
        return pd.DataFrame(columns=COLUMNS)
    return pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)


# --- use by models -----------------------------------------------------------------------------------------


def select(wx_available: pd.DataFrame, source: str, periods: pd.DatetimeIndex, variables: list[str]) -> pd.DataFrame:
    """Values of `variables` for every point at every period, from already-filtered weather.

    Returns a frame indexed by period with columns (variable, point). Raises if any value is missing:
    a model never fills a weather gap silently (test W4)."""
    w = wx_available[wx_available.source == source]
    points = list(WEATHER_POINTS)
    out = {}
    for v in variables:
        wide = w.pivot_table(index="valid_utc", columns="point", values=v, aggfunc="first")
        out[v] = wide.reindex(index=periods, columns=points)
    res = pd.concat(out, axis=1)
    if res.isna().any().any():
        bad = res.columns[res.isna().any()].tolist()
        n = int(res.isna().any(axis=1).sum())
        raise ValueError(f"missing {source} weather for {n} of {len(periods)} hours ({bad[:4]}...)")
    return res


def coverage(df: pd.DataFrame, source: str, variables=WEATHER_VARS) -> pd.Series:
    """Per UTC date: True when every point has every variable for all 24 hours of that date."""
    w = df[df.source == source]
    ok = w[variables].notna().all(axis=1)
    per = w[ok].groupby([w.valid_utc.dt.date, "point"]).size()
    full = per[per == 24].reset_index().groupby("valid_utc").point.nunique()
    return full == len(WEATHER_POINTS)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["backfill", "build"])
    ap.add_argument("source", nargs="?", choices=["era5", "pd2"])
    ap.add_argument("--end", default=str(pd.Timestamp.now(tz=TZ).date()))
    ap.add_argument("--start")
    a = ap.parse_args(argv)
    if a.cmd == "backfill":
        for s in [ERA5, PD2] if a.source is None else [ERA5 if a.source == "era5" else PD2]:
            print(
                f"backfill {s} to {a.end}: {len(backfill(s, dt.date.fromisoformat(a.end), start=dt.date.fromisoformat(a.start) if a.start else None))} new files"
            )
    else:
        print(f"build: {len(build_clean())} partitions written")


if __name__ == "__main__":
    main(sys.argv[1:])
