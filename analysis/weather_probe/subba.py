"""EIA-930 ISNE subregion (load zone) demand probe. Reads the key from the repo's .env and never prints it.

Usage: python -m analysis.weather_probe.subba <start> <end> [<start> <end> ...]   (e.g. 2019-01-01T00 2019-01-08T00)
Writes subba_<start>.json in the current directory.
"""

import json
import re
import sys
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = "https://api.eia.gov/v2/electricity/rto/region-sub-ba-data/data/"


def key() -> str:
    return re.search(r"^EIA_API_KEY=(.+)$", (ROOT / ".env").read_text(), re.MULTILINE).group(1).strip().strip("'\"")


def get(params):
    q = [("api_key", key()), ("frequency", "hourly"), ("data[0]", "value"), ("facets[parent][]", "ISNE")]
    url = BASE + "?" + urllib.parse.urlencode(q + params)
    with urllib.request.urlopen(url, timeout=120) as r:
        return json.loads(r.read())["response"]


def window(start, end):
    rows, off = [], 0
    while True:
        sort = [("sort[0][column]", "period"), ("sort[0][direction]", "asc")]
        r = get([("start", start), ("end", end), ("offset", off), ("length", 5000), *sort])
        rows += r["data"]
        off += len(r["data"])
        if off >= int(r["total"]) or not r["data"]:
            return rows


if __name__ == "__main__":
    for start, end in zip(sys.argv[1::2], sys.argv[2::2]):
        rows = window(start, end)
        by = defaultdict(list)
        for x in rows:
            by[(x["subba"], x["subba-name"])].append(x)
        print(f"== {start}..{end}: {len(rows)} rows, {len(by)} subregions")
        for (s, n), xs in sorted(by.items()):
            vals = [float(x["value"]) for x in xs if x["value"] is not None]
            mean = sum(vals) / max(1, len(vals))
            print(
                f"  {s:6s} {n:28s} n={len(xs):5d} nonnull={len(vals):5d} mean={mean:7.0f} {xs[0]['period']}..{xs[-1]['period']}"
            )
        Path(f"subba_{start}.json").write_text(json.dumps(rows))
