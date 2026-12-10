"""ONE-OFF check (report only; nothing in the pipeline uses it): is ISO-NE's overnight under-forecast pumped-storage load?

    python -m oneoff.pumped_storage_check      # -> oneoff/pumped_storage_result.json

pumping_load = max(0, -"Net Generation (MW) from Pumped Storage") from the bulk extracts (latest extract of each file).
ISO-NE archived error = DF - D over test-period hours (operating days 2022-01-01 .. latest full day), imputed hours excluded.
Hour of day = local hour-ending label HE1..HE24 (HE24 = the hour ending at midnight).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.backtest import DEV_END, last_full_day
from src.clean import BULK_TIME, CLEAN, TZ
from src.ingest import BULK_DIR, read_manifest

COL = "Net Generation (MW) from Pumped Storage"
OUT = Path(__file__).with_name("pumped_storage_result.json")


def pumped_storage() -> pd.Series:
    latest = {}
    for e in read_manifest():
        if e.get("written"):
            latest[e["source_file"]] = e["extract_file"]
    fr = []
    for x in latest.values():
        raw = pd.read_csv(BULK_DIR / x, dtype=str, keep_default_na=False)
        if COL not in raw:
            continue
        fr.append(pd.DataFrame({
            "period_utc": pd.to_datetime(raw["UTC Time at End of Hour"], format=BULK_TIME).dt.tz_localize("UTC"),
            "ps": pd.to_numeric(raw[COL].str.replace(",", "", regex=False).str.strip().replace("", np.nan))}))
    ps = pd.concat(fr).drop_duplicates("period_utc", keep="last").set_index("period_utc").ps.sort_index()
    return ps


def main():
    h = pd.read_parquet(CLEAN / "hourly.parquet").set_index("period_utc")
    last = last_full_day(h.demand_mwh)
    t = h[(h.operating_date > DEV_END) & (h.operating_date <= last) & ~h.is_imputed].copy()
    t = t.dropna(subset=["demand_mwh", "isone_forecast_archived_mwh"])
    ps = pumped_storage()
    t["pumped_storage_mw"] = ps.reindex(t.index)
    n_missing_ps = int(t.pumped_storage_mw.isna().sum())
    t = t.dropna(subset=["pumped_storage_mw"])
    t["pumping_load"] = (-t.pumped_storage_mw).clip(lower=0)
    t["error"] = t.isone_forecast_archived_mwh - t.demand_mwh
    t["error_adj"] = t.error + t.pumping_load
    t["HE"] = (t.index - pd.Timedelta(hours=1)).tz_convert(TZ).hour + 1
    g = t.groupby("HE")
    by = pd.DataFrame({"hours": g.size(), "mean_error_MWh": g.error.mean(), "mean_pumping_load_MW": g.pumping_load.mean(),
                       "share_hours_pumping": g.pumping_load.apply(lambda s: (s > 0).mean()),
                       "mean_pumped_storage_mw": g.pumped_storage_mw.mean(),
                       "share_pumped_storage_exactly_zero": g.pumped_storage_mw.apply(lambda s: (s == 0).mean()),
                       "corr_error_pumping": g.apply(lambda x: x.error.corr(x.pumping_load)),
                       "mean_error_after_adding_pumping_MWh": g.error_adj.mean()})
    overall = {"hours": int(len(t)), "hours_without_pumped_storage_value": n_missing_ps,
               "mean_error_MWh": float(t.error.mean()), "mean_pumping_load_MW": float(t.pumping_load.mean()),
               "corr_error_pumping_all_hours": float(t.error.corr(t.pumping_load)),
               "mean_error_after_adding_pumping_MWh": float(t.error_adj.mean()),
               "MAE_DF": float(t.error.abs().mean()), "MAE_DF_plus_pumping": float(t.error_adj.abs().mean()),
               "MAPE_DF_pct": float((100 * t.error.abs() / t.demand_mwh).mean()),
               "MAPE_DF_plus_pumping_pct": float((100 * t.error_adj.abs() / t.demand_mwh).mean()),
               "pumped_storage_range_MW": [float(t.pumped_storage_mw.min()), float(t.pumped_storage_mw.max())],
               "negative_pumped_storage_hours": int((t.pumped_storage_mw < 0).sum()),
               "first_hour_with_pumped_storage_value": str(t.index.min())}
    r = {"window": [str(t.operating_date.min()), str(t.operating_date.max())], "overall": overall,
         "by_hour_ending_local": by.round(3).reset_index().to_dict(orient="records")}
    json.dump(r, open(OUT, "w"), indent=1, default=str)
    print(json.dumps(overall, indent=1))
    print(by.round(2).to_string())


if __name__ == "__main__":
    main()
