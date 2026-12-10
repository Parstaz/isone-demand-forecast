"""Build data/clean/hourly.parquet and data/clean/revisions.parquet from everything under data/raw/.

    python -m src.clean

The clean table is rebuilt by replaying every raw source in pull-time order (bulk extracts by download
time, API pulls by pull time). When a later source carries a different value for an hour already in the
table, that change is logged in revisions.parquet before the value is replaced; nothing is overwritten
silently. Rules:
  * API data overrides bulk data for the same hour; a bulk value never overrides an API value.
  * A value that disappears (number -> empty) is logged as kind "dropped" and the old value is kept.
  * An empty value that gets filled is logged as kind "filled".

Time convention: EIA hourly periods are UTC and hour-ENDING. The local operating date of the hour
ending at period p is the America/New_York date of (p - 1 h); hour-ending 24:00 belongs to the day before.
"""
from __future__ import annotations

import gzip
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .ingest import API_DIR, BULK_DIR, read_manifest

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "clean"
TZ = "America/New_York"
VALUE_COLS = ["demand_mwh", "isone_forecast_archived_mwh"]
# Target = EIA's adjusted demand (identical to the API's D; equals reported demand except where EIA imputed it).
BULK_DEMAND, BULK_DEMAND_ADJ, BULK_DEMAND_IMP = "Demand (MW)", "Demand (MW) (Adjusted)", "Demand (MW) (Imputed)"
BULK_FORECAST = "Demand Forecast (MW)"
API_TYPES = {"D": "demand_mwh", "DF": "isone_forecast_archived_mwh"}
BULK_TIME = "%m/%d/%Y %I:%M:%S %p"


# ---------------------------------------------------------------- time
def to_local(period_utc: pd.Series) -> pd.Series:
    """Hour-ending UTC instant -> the same instant in America/New_York."""
    return pd.to_datetime(period_utc, utc=True).dt.tz_convert(TZ)


def operating_date(period_utc: pd.Series) -> pd.Series:
    """Local date the hour belongs to: the hour ending at p runs from p-1h to p, so use local(p - 1h)."""
    return (pd.to_datetime(period_utc, utc=True) - pd.Timedelta(hours=1)).dt.tz_convert(TZ).dt.date


# ---------------------------------------------------------------- sources
@dataclass
class Source:
    kind: str                 # "bulk" | "api"
    name: str                 # raw file (bulk) or pull prefix (api)
    pulled_at: pd.Timestamp   # UTC
    data: pd.DataFrame        # period_utc + VALUE_COLS (float), one row per hour
    duplicate_hours: int = 0  # duplicate periods dropped inside this source


def _dedupe(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    dup = int(df.period_utc.duplicated().sum())
    return df.drop_duplicates("period_utc", keep="first").reset_index(drop=True), dup


def parse_bulk_extract(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    out = pd.DataFrame({"period_utc": pd.to_datetime(raw["UTC Time at End of Hour"], format=BULK_TIME).dt.tz_localize("UTC")})
    def num(c):
        col = raw[c] if c in raw else pd.Series("", index=raw.index)
        return pd.to_numeric(col.str.replace(",", "", regex=False).str.strip().replace("", np.nan), errors="raise").astype(float)
    reported, adjusted = num(BULK_DEMAND), num(BULK_DEMAND_ADJ)
    out["demand_mwh"] = adjusted.where(adjusted.notna(), reported)
    out["isone_forecast_archived_mwh"] = num(BULK_FORECAST)
    imputed_col = raw[BULK_DEMAND_IMP].str.strip().ne("") if BULK_DEMAND_IMP in raw else pd.Series(False, index=raw.index)
    out["is_imputed"] = (imputed_col | (reported.isna() & adjusted.notna())).astype(bool)
    return out


def parse_api_pages(paths: list[Path]) -> pd.DataFrame:
    return parse_api_bodies([gzip.decompress(p.read_bytes()) for p in sorted(paths)], name=sorted(paths)[0].name)


def parse_api_bodies(bodies: list[bytes], name: str = "api") -> pd.DataFrame:
    rows = []
    for b in bodies:
        rows += json.loads(b)["response"]["data"]
    d = pd.DataFrame(rows, columns=["period", "respondent", "type", "value"])
    d = d[d["type"].isin(API_TYPES)]
    d["period_utc"] = pd.to_datetime(d["period"], format="%Y-%m-%dT%H").dt.tz_localize("UTC")
    d["value"] = pd.to_numeric(d["value"], errors="raise").astype(float)
    if d.duplicated(["period_utc", "type"]).any():
        raise ValueError(f"duplicate (period, type) rows in API pull {name}")
    w = d.pivot(index="period_utc", columns="type", values="value").rename(columns=API_TYPES).reset_index()
    for c in VALUE_COLS:
        if c not in w:
            w[c] = np.nan
    return w[["period_utc"] + VALUE_COLS]


API_NAME = re.compile(r"^(isne_[A-Z-]+_(\d{8}T\d{6}Z))_p\d{3}\.json\.gz$")


def load_sources() -> list[Source]:
    out = []
    for e in read_manifest():
        if e.get("written"):
            df, dup = _dedupe(parse_bulk_extract(BULK_DIR / e["extract_file"]))
            out.append(Source("bulk", e["extract_file"], pd.Timestamp(e["downloaded_at_utc"]), df, dup))
    pulls: dict[str, list[Path]] = {}
    for p in API_DIR.glob("isne_*.json.gz"):
        m = API_NAME.match(p.name)
        if m:
            pulls.setdefault(m.group(1), []).append(p)
    for prefix, paths in pulls.items():
        ts = pd.Timestamp(API_NAME.match(paths[0].name).group(2))
        df, dup = _dedupe(parse_api_pages(paths))
        out.append(Source("api", prefix, ts.tz_localize("UTC") if ts.tzinfo is None else ts, df, dup))
    return sorted(out, key=lambda s: (s.pulled_at, s.kind, s.name))


# ---------------------------------------------------------------- replay
REV_COLS = ["period_utc", "column", "old_value", "new_value", "kind", "old_source", "new_source", "pulled_at_utc", "source_name"]


def empty_state() -> pd.DataFrame:
    state = pd.DataFrame(columns=VALUE_COLS + ["source", "first_seen", "last_updated"],
                         index=pd.DatetimeIndex([], tz="UTC", name="period_utc"))
    state = state.astype({c: float for c in VALUE_COLS} | {"source": object})
    state["is_imputed"] = pd.Series(dtype=bool)
    state["first_seen"] = pd.Series(dtype="datetime64[us, UTC]")
    state["last_updated"] = pd.Series(dtype="datetime64[us, UTC]")
    return state


def state_from_hourly(h: pd.DataFrame) -> pd.DataFrame:
    return h.set_index("period_utc").drop(columns=["period_local", "operating_date"])


def replay(sources: list[Source], state: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply sources in order on top of `state` (empty if None). Returns (state indexed by period_utc, revisions)."""
    state = empty_state() if state is None else state.copy()
    revs = []
    for s in sources:
        inc = s.data.set_index("period_utc")
        t = pd.Timestamp(s.pulled_at).tz_convert("UTC")
        common = inc.index.intersection(state.index)
        if s.kind == "bulk":  # bulk never overrides an API value
            common = common[state.loc[common, "source"].ne("api").to_numpy()]
        touched = pd.Series(False, index=common)
        for c in VALUE_COLS:
            old, new = state.loc[common, c], inc.loc[common, c]
            changed = old.notna() & new.notna() & (old != new)
            filled = old.isna() & new.notna()
            dropped = old.notna() & new.isna()
            for kind, mask in (("changed", changed), ("filled", filled), ("dropped", dropped)):
                if mask.any():
                    idx = mask[mask].index
                    revs.append(pd.DataFrame({"period_utc": idx, "column": c, "old_value": old[idx].to_numpy(),
                                              "new_value": new[idx].to_numpy(), "kind": kind,
                                              "old_source": state.loc[idx, "source"].to_numpy(), "new_source": s.kind,
                                              "pulled_at_utc": t, "source_name": s.name}))
            upd = changed | filled
            state.loc[upd[upd].index, c] = new[upd]
            touched |= upd
        state.loc[touched[touched].index, "last_updated"] = t
        if "is_imputed" in inc:  # only bulk files say whether demand was imputed; their latest word wins
            both = inc.index.intersection(state.index)
            state.loc[both, "is_imputed"] = inc.loc[both, "is_imputed"].to_numpy()
        if s.kind == "api":
            state.loc[common, "source"] = "api"
        else:
            state.loc[touched[touched].index, "source"] = "bulk"
        fresh = inc.index.difference(state.index)
        if len(fresh):
            add = inc.loc[fresh, VALUE_COLS].copy()
            add["source"], add["first_seen"], add["last_updated"] = s.kind, t, t
            add["is_imputed"] = inc.loc[fresh, "is_imputed"].to_numpy() if "is_imputed" in inc else False
            state = pd.concat([state, add]) if len(state) else add
    state = state.sort_index()
    state["is_imputed"] = state["is_imputed"].astype(bool)
    state.index.name = "period_utc"
    rev = pd.concat(revs, ignore_index=True) if revs else pd.DataFrame(columns=REV_COLS)
    return state, rev[REV_COLS]


def to_hourly(state: pd.DataFrame) -> pd.DataFrame:
    h = state.reset_index()
    h["period_local"] = to_local(h.period_utc)
    h["operating_date"] = operating_date(h.period_utc)
    cols = ["period_utc", "period_local", "operating_date", "demand_mwh", "is_imputed", "isone_forecast_archived_mwh", "source", "first_seen", "last_updated"]
    return h[cols]


# ---------------------------------------------------------------- storage: monthly partitions
# hourly/YYYY-MM.parquet by operating month; revisions/YYYY-MM.parquet by pull month. The live tick rewrites only the
# partitions it changed, so git history grows by a small file per tick instead of the whole table.
def _read_dir(d: Path) -> pd.DataFrame | None:
    files = sorted(d.glob("*.parquet"))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True) if files else None


def read_hourly(clean_dir: Path = CLEAN) -> pd.DataFrame:
    h = _read_dir(clean_dir / "hourly")
    if h is None:
        raise FileNotFoundError(f"no partitions in {clean_dir / 'hourly'}")
    return h.sort_values("period_utc").reset_index(drop=True)


def read_revisions(clean_dir: Path = CLEAN) -> pd.DataFrame:
    r = _read_dir(clean_dir / "revisions")
    return pd.DataFrame(columns=REV_COLS) if r is None else r


def _write_if_changed(df: pd.DataFrame, path: Path) -> bool:
    if path.exists():
        old = pd.read_parquet(path)
        if old.shape == df.shape and old.reset_index(drop=True).equals(df.reset_index(drop=True)):
            return False
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return True


def write_hourly(hourly: pd.DataFrame, clean_dir: Path = CLEAN) -> list[Path]:
    """Write monthly partitions; returns the files actually changed."""
    month = pd.to_datetime(hourly.operating_date).dt.strftime("%Y-%m")
    return [p for m, g in hourly.groupby(month) if _write_if_changed(g.reset_index(drop=True), p := clean_dir / "hourly" / f"{m}.parquet")]


def append_revisions(rev: pd.DataFrame, clean_dir: Path = CLEAN) -> list[Path]:
    if rev.empty:
        return []
    out = []
    month = pd.to_datetime(rev.pulled_at_utc, utc=True).dt.strftime("%Y-%m")
    for m, g in rev.groupby(month):
        p = clean_dir / "revisions" / f"{m}.parquet"
        old = pd.read_parquet(p) if p.exists() else None
        new = g if old is None else pd.concat([old, g], ignore_index=True)
        p.parent.mkdir(parents=True, exist_ok=True)
        new.reset_index(drop=True).to_parquet(p, index=False)
        out.append(p)
    return out


def build(force: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Bootstrap the clean table by replaying data/raw. Once the live tick runs, the partitioned table holds intraday
    revisions that are not in data/raw, so a rebuild would lose them: refuse unless force=True."""
    if (CLEAN / "hourly").exists() and not force:
        raise SystemExit("data/clean/hourly/ exists; the live table is the record. Use --force to rebuild from raw.")
    sources = load_sources()
    if not sources:
        raise SystemExit("no raw sources: run `python -m src.ingest bulk` and `python -m src.ingest api` first")
    state, rev = replay(sources)
    hourly = to_hourly(state)
    for d in ("hourly", "revisions"):
        for f in (CLEAN / d).glob("*.parquet"):
            f.unlink()
    write_hourly(hourly)
    append_revisions(rev)
    print(f"{len(sources)} sources replayed -> data/clean/hourly/ {len(hourly)} rows "
          f"({hourly.period_utc.min()} .. {hourly.period_utc.max()}), revisions {len(rev)} rows")
    print("source of rows:", hourly.source.value_counts().to_dict())
    if len(rev):
        print("revisions by kind/column:\n", rev.groupby(["kind", "column", "old_source", "new_source"]).size().to_string())
    return hourly, rev


if __name__ == "__main__":
    import sys
    build(force="--force" in sys.argv)
