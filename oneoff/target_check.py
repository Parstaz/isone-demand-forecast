"""ONE-OFF target check, run once on 2026-12-05. NOT part of the pipeline: nothing in src/ reads
data/raw/api_target_check/. Kept for the record.

    python -m oneoff.target_check pull    # full-history API D -> data/raw/api_target_check/ (already done)
    python -m oneoff.target_check         # -> oneoff/target_check_result.json

Compares hour by hour the API's D with the bulk files' "Demand (MW)" and "Demand (MW) (Adjusted)".
Result: they agree on every hour where both exist; the API's D equals "Adjusted" (it carries EIA's imputed
values where ISNE reported nothing). The API history only starts 2019-01-01.
"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.clean import BULK_TIME
from src.ingest import BULK_DIR, RAW, pull_api, read_manifest

API_HIST_DIR = RAW / "api_target_check"
OUT = Path(__file__).with_name("target_check_result.json")


# ---------------------------------------------------------------- target check
def latest_bulk_demand() -> pd.DataFrame:
    latest = {}
    for e in read_manifest():
        if e.get("written"):
            latest[e["source_file"]] = e["extract_file"]
    fr = []
    for f, x in sorted(latest.items()):
        raw = pd.read_csv(BULK_DIR / x, dtype=str, keep_default_na=False)
        df = pd.DataFrame({"period_utc": pd.to_datetime(raw["UTC Time at End of Hour"], format=BULK_TIME).dt.tz_localize("UTC")})
        for c, n in (("Demand (MW)", "bulk_D"), ("Demand (MW) (Adjusted)", "bulk_D_adj")):
            s = raw[c] if c in raw else pd.Series("", index=raw.index)
            df[n] = pd.to_numeric(s.str.replace(",", "", regex=False).str.strip().replace("", np.nan))
        df["bulk_file"] = f
        fr.append(df)
    return pd.concat(fr, ignore_index=True)


def api_history_demand() -> tuple[pd.DataFrame, str]:
    files = sorted(API_HIST_DIR.glob("isne_D_*.json.gz"))
    if not files:
        raise SystemExit("run `python -m src.ingest api-history` first")
    prefix = files[-1].name.rsplit("_p", 1)[0]
    rows = []
    for p in [x for x in files if x.name.startswith(prefix + "_p")]:
        rows += json.loads(gzip.decompress(p.read_bytes()))["response"]["data"]
    d = pd.DataFrame(rows)
    d = d[d["type"] == "D"]
    return pd.DataFrame({"period_utc": pd.to_datetime(d.period, format="%Y-%m-%dT%H").dt.tz_localize("UTC"),
                         "api_D": pd.to_numeric(d.value)}), prefix


def _cmp(m: pd.DataFrame, a: str, b: str) -> dict:
    both = m[a].notna() & m[b].notna()
    diff = (m.loc[both, a] - m.loc[both, b])
    ne = diff != 0
    ad = diff[ne].abs()
    pct = (100 * ad / m.loc[both, b][ne].abs().replace(0, np.nan))
    yr = m.loc[both].period_utc.dt.year
    by_year = pd.DataFrame({"hours_compared": both[both].groupby(yr).size(), "hours_differ": ne.groupby(yr).sum(),
                            "median_abs_diff": ad.groupby(yr[ne]).median(), "max_abs_diff": ad.groupby(yr[ne]).max()}).fillna(0)
    by_year["pct_hours_differ"] = (100 * by_year.hours_differ / by_year.hours_compared).round(2)
    return {"hours_both_present": int(both.sum()), "hours_equal": int((~ne).sum()), "hours_differ": int(ne.sum()),
            "pct_differ": round(100 * ne.mean(), 3) if len(ne) else None,
            "only_in_" + a: int((m[a].notna() & m[b].isna()).sum()), "only_in_" + b: int((m[b].notna() & m[a].isna()).sum()),
            "abs_diff_MW": ad.describe(percentiles=[.5, .9, .99]).round(1).to_dict() if len(ad) else None,
            "pct_diff": pct.describe(percentiles=[.5, .9, .99]).round(3).to_dict() if len(ad) else None,
            "by_year": {int(k): {kk: (float(vv) if isinstance(vv, (float, np.floating)) else int(vv)) for kk, vv in v.items()} for k, v in by_year.iterrows()},
            "largest_10": [{"period_utc": r.period_utc.isoformat(), a: r[a], b: r[b]} for _, r in
                           m.loc[both][ne].assign(_d=ad).sort_values("_d", ascending=False).head(10).iterrows()]}


def target_check() -> dict:
    bulk = latest_bulk_demand()
    dup = int(bulk.period_utc.duplicated().sum())
    bulk = bulk.drop_duplicates("period_utc", keep="last")
    api, prefix = api_history_demand()
    m = api.merge(bulk, on="period_utc", how="outer").sort_values("period_utc")
    r = {"api_pull": prefix, "bulk_duplicate_hours_dropped": dup,
         "range_api": [api.period_utc.min().isoformat(), api.period_utc.max().isoformat()],
         "range_bulk": [bulk.period_utc.min().isoformat(), bulk.period_utc.max().isoformat()],
         "api_D_vs_bulk_D": _cmp(m, "api_D", "bulk_D"),
         "api_D_vs_bulk_D_adj": _cmp(m, "api_D", "bulk_D_adj"),
         "bulk_D_vs_bulk_D_adj": _cmp(m, "bulk_D", "bulk_D_adj")}
    tri = m.dropna(subset=["api_D", "bulk_D", "bulk_D_adj"])
    r["three_way_on_hours_with_all_three"] = {
        "hours": int(len(tri)),
        "api_eq_D_and_eq_adj": int(((tri.api_D == tri.bulk_D) & (tri.api_D == tri.bulk_D_adj)).sum()),
        "api_eq_D_only": int(((tri.api_D == tri.bulk_D) & (tri.api_D != tri.bulk_D_adj)).sum()),
        "api_eq_adj_only": int(((tri.api_D != tri.bulk_D) & (tri.api_D == tri.bulk_D_adj)).sum()),
        "api_eq_neither": int(((tri.api_D != tri.bulk_D) & (tri.api_D != tri.bulk_D_adj)).sum())}
    gap = m[m.bulk_D.isna() & m.api_D.notna() & m.bulk_D_adj.notna()]
    r["hours_where_bulk_D_is_empty_but_api_D_exists"] = {
        "hours": int(len(gap)), "api_D_equals_bulk_D_adj": int((gap.api_D == gap.bulk_D_adj).sum()),
        "periods_utc": [x.isoformat() for x in gap.period_utc]}
    r["note"] = "API history starts at range_api[0]; earlier hours exist only in the bulk files."
    return r


if __name__ == "__main__":
    if sys.argv[1:] == ["pull"]:
        pull_api(types=("D",), out_dir=API_HIST_DIR, start="2015-07-01T00")
    else:
        r = target_check()
        json.dump(r, open(OUT, "w"), indent=1, default=str)
        print(json.dumps(r, indent=1, default=str))
