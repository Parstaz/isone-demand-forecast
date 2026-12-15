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

from .config import (
    API_DIR,
    API_TIMEOUT_S,
    API_URL,
    BA,
    BULK_DIR,
    BULK_FIRST_HALF,
    BULK_TIMEOUT_S,
    BULK_URL,
    ROOT,
    SNAPSHOT_DAYS,
)
from .config import API_PAGE_SIZE as PAGE
from .config import HTTP_RETRIES as RETRIES

USAGE = "usage: python -m src.ingest bulk | api [days]"


class IncompletePull(RuntimeError):
    pass


def api_key() -> str:
    """EIA key from the environment, else from .env."""
    if os.environ.get("EIA_API_KEY"):
        return os.environ["EIA_API_KEY"]
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if line.startswith("EIA_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("EIA_API_KEY not set (environment or .env)")


def utcnow() -> dt.datetime:
    """Current UTC time, whole seconds."""
    return dt.datetime.now(dt.UTC).replace(microsecond=0)


def stamp(t: dt.datetime) -> str:
    """Compact UTC timestamp used in raw file names."""
    return t.strftime("%Y%m%dT%H%M%SZ")


def get_with_retry(get, url, **kw):
    """get(url, **kw) with up to RETRIES retries and exponential backoff."""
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


def bulk_file_names(today: dt.date | None = None) -> list[str]:
    """EIA-930 six-month BALANCE file names from the first ISNE half-year to today."""
    today = today or utcnow().date()
    out = []
    for y in range(BULK_FIRST_HALF[0], today.year + 1):
        for half, first_month in (("Jan_Jun", 1), ("Jul_Dec", 7)):
            if (y, first_month) < BULK_FIRST_HALF or (y, first_month) > (today.year, today.month):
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
    """Entries of data/raw/bulk/manifest.jsonl, oldest first."""
    m = BULK_DIR / "manifest.jsonl"
    return [json.loads(x) for x in m.read_text().splitlines() if x.strip()] if m.exists() else []


def backfill_bulk(session=None) -> list[dict]:
    """Download every bulk file; write a new ISNE extract only if its content changed."""
    s = session or requests.Session()
    BULK_DIR.mkdir(parents=True, exist_ok=True)
    latest_sha = {}
    for e in read_manifest():
        if e.get("written"):
            latest_sha[e["source_file"]] = e["sha256"]
    entries = []
    for f in bulk_file_names():
        t0 = time.time()
        r = get_with_retry(s.get, BULK_URL + f, timeout=BULK_TIMEOUT_S)
        downloaded = utcnow()
        lm = r.headers.get("Last-Modified")
        body = r.content
        if not body.lstrip(b"\xef\xbb\xbf").startswith(b'"Balancing Authority"') and not body.startswith(
            b"Balancing Authority"
        ):
            raise IncompletePull(f"{f}: response is not an EIA-930 BALANCE CSV (starts {body[:60]!r})")
        extract, n = extract_ba_lines(body)
        # cross-check the byte filter with a real CSV parse
        rows = csv.reader(io.StringIO(body.decode("utf-8-sig")))
        hdr = next(rows)
        i = hdr.index("Balancing Authority")
        n_check = sum(1 for row in rows if row and row[i] == BA)
        if n != n_check:
            raise IncompletePull(f"{f}: line filter found {n} ISNE rows, CSV parse found {n_check}")
        sha = hashlib.sha256(extract).hexdigest()
        lm_dt = dt.datetime.strptime(lm, "%a, %d %b %Y %H:%M:%S %Z").replace(tzinfo=dt.UTC) if lm else downloaded
        name = f"{Path(f).stem}.{BA}.lm-{stamp(lm_dt)}.csv"
        written = latest_sha.get(f) != sha  # EIA bumps Last-Modified daily even when unchanged
        if written:
            tmp = BULK_DIR / (name + ".part")
            tmp.write_bytes(extract)
            tmp.rename(BULK_DIR / name)
        e = {
            "source_file": f,
            "url": BULK_URL + f,
            "last_modified": lm,
            "downloaded_at_utc": downloaded.isoformat(),
            "source_bytes": len(body),
            "isne_rows": n,
            "sha256": sha,
            "extract_file": name if written else None,
            "written": written,
            "unchanged_since_previous_extract": not written,
        }
        with open(BULK_DIR / "manifest.jsonl", "a") as fh:
            fh.write(json.dumps(e) + "\n")
        entries.append(e)
        print(
            f"{f}: {n} ISNE rows, Last-Modified {lm}, {'written' if written else 'unchanged, skipped'} ({time.time() - t0:.1f}s)"
        )
    return entries


def fetch_pages(params: dict, get=None) -> list[bytes]:
    """All pages for `params`, as raw bodies. Raises IncompletePull unless every reported row arrived."""
    get = get or requests.get
    bodies, total, offset = [], None, 0
    while True:
        p = {**params, "offset": offset, "length": PAGE}
        r = get_with_retry(get, API_URL, params=p, timeout=API_TIMEOUT_S)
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
    """Write pages via a temp dir so a crash never leaves a partial pull."""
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


def fetch_api(
    days: int = SNAPSHOT_DAYS, types=("D", "DF"), start: str | None = None, get=None, now=None
) -> list[bytes]:
    """All pages of a trailing-window pull, in memory; raises IncompletePull if any row is missing."""
    now = now or utcnow()
    if start is None:
        start = (now - dt.timedelta(days=days)).strftime("%Y-%m-%dT%H")
    params = {
        "api_key": api_key(),
        "frequency": "hourly",
        "data[0]": "value",
        "facets[respondent][]": BA,
        "facets[type][]": list(types),
        "start": start,
        "sort[0][column]": "period",
        "sort[0][direction]": "asc",
        "sort[1][column]": "type",
        "sort[1][direction]": "asc",
    }
    return fetch_pages(params, get=get)


def pull_api(
    days: int = SNAPSHOT_DAYS, types=("D", "DF"), out_dir: Path = API_DIR, start: str | None = None, get=None, now=None
) -> list[Path]:
    """Fetch, then save every page byte for byte (gzip); writes nothing unless complete."""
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
        pull_api(days=int(sys.argv[2]) if len(sys.argv) > 2 else SNAPSHOT_DAYS)
    else:
        sys.exit(USAGE)
