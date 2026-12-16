"""Fetch one Open-Meteo URL, save the body, print the rate-limit cost and per-variable non-null counts.

Usage: python -m analysis.weather_probe.probe <name> <url>   (writes <name>.json in the current directory)
"""

import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

UA = {"User-Agent": "research-probe/0.1"}


def get(url, out):
    for attempt in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=300) as r:
                body, hdr = r.read(), dict(r.headers)
                Path(out).write_bytes(body)
                return json.loads(body), hdr
        except urllib.error.HTTPError as e:
            body = e.read()
            if e.code == 429 and attempt < 2:
                time.sleep(65)
                continue
            return {"http_error": e.code, "body": body.decode()[:400]}, dict(e.headers)


def avail(d):
    h = d["hourly"]
    n = len(h["time"])
    return {v: f"{n - sum(a is None for a in h[v])}/{n}" for v in h if v != "time"}


if __name__ == "__main__":
    d, h = get(sys.argv[2], sys.argv[1] + ".json")
    print(sys.argv[1], "cost", h.get("X-RateLimit-Cost"), "remaining", h.get("X-RateLimit-Remaining"))
    print(json.dumps(avail(d) if "hourly" in d else d, indent=0))
