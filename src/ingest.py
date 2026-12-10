"""Raw ingestion for ISNE. Everything written under data/raw/ is the source's bytes, unchanged.

    python -m src.ingest bulk            # ISNE rows from every EIA-930 six-month BALANCE file
    python -m src.ingest api [days]      # trailing N days (default 45) of D + DF from the EIA API v2

Bulk: data/raw/bulk/<source file stem>.ISNE.lm-<Last-Modified>.csv holds the header line and every ISNE
line exactly as it appears in the source file. data/raw/bulk/manifest.jsonl records the source file, URL,
Last-Modified, download time, row count and sha256. A new extract is written only when its content
differs from the latest extract of the same source file (EIA bumps Last-Modified daily even when
nothing changed).

API: each page body is saved byte-for-byte as gzip under
data/raw/api/isne_<types>_<pulled UTC>_p<NNN>.json.gz. All pages are downloaded and checked first. If
anything is missing (HTTP error after retries, row count != reported total, a short page), the pull
raises and nothing is written.
"""
from __future__ import annotations

import csv
import datetime as dt
import gzip
import hashlib
import io
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
BULK_DIR, API_DIR = RAW / "bulk", RAW / "api"
BULK_URL = "https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/"
API_URL = "https://api.eia.gov/v2/electricity/rto/region-data/data/"
BA = "ISNE"
PAGE = 5000  # EIA v2 hard cap per request
RETRIES = 3


class IncompletePull(RuntimeError):
    """The pull did not return every row the API reported; nothing was written."""


def api_key() -> str:
    if os.environ.get("EIA_API_KEY"):
        return os.environ["EIA_API_KEY"]
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if line.startswith("EIA_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("EIA_API_KEY not set (environment or .env)")


def utcnow() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0)


def stamp(t: dt.datetime) -> str:
    return t.strftime("%Y%m%dT%H%M%SZ")


def get_with_retry(get, url, **kw):
    """Call get(url, **kw) up to 1 + RETRIES times with exponential backoff; raise on final failure."""
    for attempt in range(RETRIES + 1):
        try:
            r = get(url, **kw)
            r.raise_for_status()
            return r
        except requests.RequestException as e:
            if attempt == RETRIES:
                raise
            wait = 2 ** (attempt + 1)
            print(f"  retry {attempt + 1}/{RETRIES} in {wait}s: {type(e).__name__}: {e}"[:200], file=sys.stderr)
            time.sleep(wait)


# ---------------------------------------------------------------- bulk
def bulk_file_names(today: dt.date | None = None) -> list[str]:
    today = today or utcnow().date()
    out = []
    for y in range(2015, today.year + 1):
        for half, first_month in (("Jan_Jun", 1), ("Jul_Dec", 7)):
            if (y, first_month) < (2015, 7) or (y, first_month) > (today.year, today.month):
                continue
            out.append(f"EIA930_BALANCE_{y}_{half}.csv")
    return out


def extract_ba_lines(content: bytes, ba: str = BA) -> tuple[bytes, int]:
    """Header line + every line whose first CSV field is `ba`, byte-for-byte, in file order."""
    lines = content.splitlines(keepends=True)
    keep, n = [lines[0]], 0
    for ln in lines[1:]:
        if ba.encode() not in ln[:20]:
            continue
        first = next(csv.reader([ln.decode("utf-8-sig")]))[0]
        if first == ba:
            keep.append(ln)
            n += 1
    return b"".join(keep), n


def read_manifest() -> list[dict]:
    m = BULK_DIR / "manifest.jsonl"
    return [json.loads(x) for x in m.read_text().splitlines() if x.strip()] if m.exists() else []


def backfill_bulk(session=None) -> list[dict]:
    s = session or requests.Session()
    BULK_DIR.mkdir(parents=True, exist_ok=True)
    latest_sha = {}
    for e in read_manifest():
        if e.get("written"):
            latest_sha[e["source_file"]] = e["sha256"]
    entries = []
    for f in bulk_file_names():
        t0 = time.time()
        r = get_with_retry(s.get, BULK_URL + f, timeout=600)
        downloaded = utcnow()
        lm = r.headers.get("Last-Modified")
        body = r.content
        if not body.lstrip(b"\xef\xbb\xbf").startswith(b'"Balancing Authority"') and not body.startswith(b"Balancing Authority"):
            raise IncompletePull(f"{f}: response is not an EIA-930 BALANCE CSV (starts {body[:60]!r})")
        extract, n = extract_ba_lines(body)
        # independent check: a full CSV parse must find the same number of ISNE rows
        rows = csv.reader(io.StringIO(body.decode("utf-8-sig")))
        hdr = next(rows)
        i = hdr.index("Balancing Authority")
        n_check = sum(1 for row in rows if row and row[i] == BA)
        if n != n_check:
            raise IncompletePull(f"{f}: line filter found {n} ISNE rows, CSV parse found {n_check}")
        sha = hashlib.sha256(extract).hexdigest()
        lm_dt = dt.datetime.strptime(lm, "%a, %d %b %Y %H:%M:%S %Z").replace(tzinfo=dt.timezone.utc) if lm else downloaded
        name = f"{Path(f).stem}.{BA}.lm-{stamp(lm_dt)}.csv"
        written = latest_sha.get(f) != sha
        if written:
            tmp = BULK_DIR / (name + ".part")
            tmp.write_bytes(extract)
            tmp.rename(BULK_DIR / name)
        e = {"source_file": f, "url": BULK_URL + f, "last_modified": lm, "downloaded_at_utc": downloaded.isoformat(),
             "source_bytes": len(body), "isne_rows": n, "sha256": sha, "extract_file": name if written else None,
             "written": written, "unchanged_since_previous_extract": not written}
        with open(BULK_DIR / "manifest.jsonl", "a") as fh:
            fh.write(json.dumps(e) + "\n")
        entries.append(e)
        print(f"{f}: {n} ISNE rows, Last-Modified {lm}, {'written' if written else 'unchanged, skipped'} ({time.time() - t0:.1f}s)")
    return entries


# ---------------------------------------------------------------- API
def fetch_pages(params: dict, get=None) -> list[bytes]:
    """All pages for `params`, as raw bodies. Raises IncompletePull unless every reported row arrived."""
    get = get or requests.get
    bodies, total, offset = [], None, 0
    while True:
        p = {**params, "offset": offset, "length": PAGE}
        r = get_with_retry(get, API_URL, params=p, timeout=120)
        body = r.content
        try:
            j = json.loads(body)
            resp = j["response"]
            data = resp["data"]
            page_total = int(resp["total"])
        except (ValueError, KeyError, TypeError) as e:
            raise IncompletePull(f"unreadable page at offset {offset}: {e}") from e
        if total is None:
            total = page_total
        elif page_total != total:
            raise IncompletePull(f"reported total changed mid-pull: {total} -> {page_total}")
        expected = min(PAGE, total - offset)
        if len(data) != expected:
            raise IncompletePull(f"page at offset {offset} has {len(data)} rows, expected {expected} (total {total})")
        bodies.append(body)
        offset += len(data)
        if offset >= total:
            break
    if offset != total:
        raise IncompletePull(f"got {offset} rows, API reported {total}")
    return bodies


def write_pages(bodies: list[bytes], out_dir: Path, prefix: str) -> list[Path]:
    """Write all pages atomically-ish: stage in a temp dir, then move each into place."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
        staged = []
        for i, b in enumerate(bodies):
            p = Path(tmp) / f"{prefix}_p{i:03d}.json.gz"
            p.write_bytes(gzip.compress(b, mtime=0))
            staged.append(p)
        for p in staged:
            dest = out_dir / p.name
            os.replace(p, dest)
            paths.append(dest)
    return paths


def fetch_api(days: int = 45, types=("D", "DF"), start: str | None = None, get=None, now=None) -> list[bytes]:
    """All pages of a trailing-window pull, in memory (nothing written). Raises IncompletePull if anything is missing."""
    now = now or utcnow()
    if start is None:
        start = (now - dt.timedelta(days=days)).strftime("%Y-%m-%dT%H")
    params = {"api_key": api_key(), "frequency": "hourly", "data[0]": "value", "facets[respondent][]": BA,
              "facets[type][]": list(types), "start": start,
              "sort[0][column]": "period", "sort[0][direction]": "asc", "sort[1][column]": "type", "sort[1][direction]": "asc"}
    return fetch_pages(params, get=get)


def pull_api(days: int = 45, types=("D", "DF"), out_dir: Path = API_DIR, start: str | None = None, get=None, now=None) -> list[Path]:
    """Fetch, then save every page unchanged (gzip) under out_dir. Writes nothing unless the pull is complete."""
    now = now or utcnow()
    if start is None:
        start = (now - dt.timedelta(days=days)).strftime("%Y-%m-%dT%H")
    bodies = fetch_api(types=types, start=start, get=get, now=now)
    prefix = f"isne_{'-'.join(types)}_{stamp(now)}"
    paths = write_pages(bodies, out_dir, prefix)
    n = sum(len(json.loads(b)["response"]["data"]) for b in bodies)
    print(f"API pull {prefix}: start {start}, {len(bodies)} page(s), {n} rows -> {out_dir}")
    return paths


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "bulk":
        backfill_bulk()
    elif cmd == "api":
        pull_api(days=int(sys.argv[2]) if len(sys.argv) > 2 else 45)
    else:
        sys.exit(__doc__)
