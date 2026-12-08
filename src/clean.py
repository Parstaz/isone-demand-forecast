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
    rows = []
    for p in sorted(paths):
        rows += json.loads(gzip.decompress(p.read_bytes()))["response"]["data"]
    d = pd.DataFrame(rows, columns=["period", "respondent", "type", "value"])
    d = d[d["type"].isin(API_TYPES)]
    d["period_utc"] = pd.to_datetime(d["period"], format="%Y-%m-%dT%H").dt.tz_localize("UTC")
    d["value"] = pd.to_numeric(d["value"], errors="raise").astype(float)
    if d.duplicated(["period_utc", "type"]).any():
        raise ValueError(f"duplicate (period, type) rows in API pull {paths[0].name}")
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


def replay(sources: list[Source]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply sources in order. Returns (state indexed by period_utc, revisions)."""
    state = pd.DataFrame(columns=VALUE_COLS + ["source", "first_seen", "last_updated"],
                         index=pd.DatetimeIndex([], tz="UTC", name="period_utc"))
    state = state.astype({c: float for c in VALUE_COLS} | {"source": object})
    state["is_imputed"] = pd.Series(dtype=bool)
    state["first_seen"] = pd.Series(dtype="datetime64[us, UTC]")
    state["last_updated"] = pd.Series(dtype="datetime64[us, UTC]")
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


def build() -> tuple[pd.DataFrame, pd.DataFrame]:
    sources = load_sources()
    if not sources:
        raise SystemExit("no raw sources: run `python -m src.ingest bulk` and `python -m src.ingest api` first")
    state, rev = replay(sources)
    hourly = to_hourly(state)
    CLEAN.mkdir(parents=True, exist_ok=True)
    hourly.to_parquet(CLEAN / "hourly.parquet", index=False)
    rev.to_parquet(CLEAN / "revisions.parquet", index=False)
    print(f"{len(sources)} sources replayed -> hourly.parquet {len(hourly)} rows "
          f"({hourly.period_utc.min()} .. {hourly.period_utc.max()}), revisions.parquet {len(rev)} rows")
    print("source of rows:", hourly.source.value_counts().to_dict())
    if len(rev):
        print("revisions by kind/column:\n", rev.groupby(["kind", "column", "old_source", "new_source"]).size().to_string())
    return hourly, rev


if __name__ == "__main__":
    build()
