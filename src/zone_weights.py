"""Fixed monthly load-zone weights for weather features (docs/WEATHER_PLAN.md §2.2, decision 6).

Method:
- Source: EIA-930 `electricity/rto/region-sub-ba-data`, parent ISNE, hourly demand of the 8 subregions
  (4001 ME ... 4008 NEMA), UTC hours ending 2019-01-01T01 .. 2022-01-01T00 = operating days 2019-01-01..2021-12-31.
  This is development-period data only; the weights are never updated.
- Raw pages are saved byte for byte to data/raw/eia_subba/ (gzip) with a manifest (sha256 per page).
- Each hour is assigned to its local operating month (America/New_York, hour-ending minus 1 h).
  Only hours where all 8 zones have a value are used.
- weight[month][zone] = sum of that zone's demand in that calendar month over 2019-2021 / sum over all 8 zones.
  Each month's weights sum to 1.
Output: data/clean/weather/zone_weights.json (weights + method + input hashes).

CLI: python -m src.zone_weights fetch   # once; needs EIA_API_KEY
     python -m src.zone_weights build   # raw -> zone_weights.json
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import requests

from .config import API_TIMEOUT_S, RAW_DIR, TZ, WEATHER_CLEAN_DIR, WEATHER_POINTS
from .ingest import api_key, get_with_retry, write_pages

URL = "https://api.eia.gov/v2/electricity/rto/region-sub-ba-data/data/"
RAW = RAW_DIR / "eia_subba"
OUT = WEATHER_CLEAN_DIR / "zone_weights.json"
START, END = "2019-01-01T01", "2022-01-01T00"  # UTC hour-ending; operating days 2019-01-01..2021-12-31
SUBBA_TO_ZONE = {
    "4001": "ME",
    "4002": "NH",
    "4003": "VT",
    "4004": "CT",
    "4005": "RI",
    "4006": "SEMA",
    "4007": "WCMA",
    "4008": "NEMA",
}
PAGE = 5000


def fetch(get=None) -> list[Path]:
    get = get or requests.get
    bodies, offset, total = [], 0, None
    while total is None or offset < total:
        params = {
            "api_key": api_key(),
            "frequency": "hourly",
            "data[0]": "value",
            "facets[parent][]": "ISNE",
            "start": START,
            "end": END,
            "sort[0][column]": "period",
            "sort[0][direction]": "asc",
            "sort[1][column]": "subba",
            "sort[1][direction]": "asc",
            "offset": offset,
            "length": PAGE,
        }
        r = get_with_retry(get, URL, params=params, timeout=API_TIMEOUT_S)
        resp = json.loads(r.content)["response"]
        total = int(resp["total"]) if total is None else total
        if len(resp["data"]) != min(PAGE, total - offset):
            raise RuntimeError(f"short page at offset {offset}")
        bodies.append(r.content)
        offset += len(resp["data"])
        print(f"  {offset}/{total}", file=sys.stderr)
    paths = write_pages(bodies, RAW, f"isne_subba_{START}_{END}")
    with open(RAW / "manifest.jsonl", "w") as fh:
        fh.writelines(
            json.dumps({"file": p.name, "sha256_body": hashlib.sha256(b).hexdigest(), "rows_total": total}) + "\n"
            for p, b in zip(paths, bodies)
        )
    return paths


def load_raw(raw: Path = RAW) -> pd.DataFrame:
    rows = []
    for e in (json.loads(x) for x in (raw / "manifest.jsonl").read_text().splitlines()):
        rows += json.loads(gzip.decompress((raw / e["file"]).read_bytes()))["response"]["data"]
    df = pd.DataFrame(rows)
    df["period_utc"] = pd.to_datetime(df.period).dt.tz_localize("UTC")
    df["zone"] = df.subba.map(SUBBA_TO_ZONE)
    df["value"] = pd.to_numeric(df.value, errors="coerce")
    return df


def compute(df: pd.DataFrame) -> dict:
    wide = df.pivot_table(index="period_utc", columns="zone", values="value", aggfunc="first")[list(WEATHER_POINTS)]
    complete = wide.dropna()
    month = (complete.index - pd.Timedelta(hours=1)).tz_convert(TZ).month
    sums = complete.groupby(month).sum()
    w = sums.div(sums.sum(axis=1), axis=0)
    return {
        "weights": {int(m): {z: float(w.loc[m, z]) for z in w.columns} for m in w.index},
        "hours_used": len(complete),
        "hours_dropped_incomplete": int(len(wide) - len(complete)),
    }


def build(raw: Path = RAW, out: Path = OUT) -> dict:
    res = compute(load_raw(raw))
    res["method"] = __doc__.split("Output:")[0].strip()
    res["inputs"] = [json.loads(x) for x in (raw / "manifest.jsonl").read_text().splitlines()]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1) + "\n")
    return res


def load(path: Path = OUT) -> dict[int, dict[str, float]]:
    """month (1-12) -> {zone: weight}."""
    return {int(m): w for m, w in json.loads(path.read_text())["weights"].items()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fetch", "build"])
    if ap.parse_args(sys.argv[1:]).cmd == "fetch":
        print(f"{len(fetch())} pages")
    else:
        r = build()
        print(json.dumps({m: {z: round(v, 4) for z, v in w.items()} for m, w in r["weights"].items()}, indent=0)[:2000])
        print("hours used", r["hours_used"], "dropped", r["hours_dropped_incomplete"])
