# analysis/weather_probe/

These are one-off checks of the free weather APIs, run by hand on 2026-12-15 between 18:20 and 18:45 ET. They answer the questions in `docs/WEATHER_PLAN.md` §1. Nothing in `src/` imports these scripts.

## Scripts

All of them run from the repo root with `python -m analysis.weather_probe.<name> ...`.

| Script | What it does |
|---|---|
| `probe.py` | Fetches one Open-Meteo URL. Prints `X-RateLimit-Cost` and how many hourly values are non-null for each variable. |
| `scan_coverage.py` | Finds which date ranges the Previous Runs API covers in full, for each variable, from 2021 onward, at one point (Boston). |
| `match_runs.py` | Matches `previous_day0/1/2` values against individual runs from the Single Runs API, to show which run each value comes from. |
| `leak_table.py` | For a given origin day, counts how many target hours could use `previous_day1` or `previous_day2` without leakage. |
| `subba.py` | Pulls EIA-930 demand for the ISNE subregions. It reads the API key from `.env` and never prints it. |

## What was found

### ERA5 (Historical Weather API, `models=era5`)
- **Coverage:** 8 points × 5 variables, 2019-01-01 onward. Every hour is present, with no gaps.
- **Delay:** about 6 days. At 23:35 UTC on Dec 15, the last value was for 2026-12-09 23:00 UTC.
- **Recent values change:** `ecmwf_ifs` and `best_match` return values up to the current hour, but those recent values are forecasts that later get replaced.

### Previous Runs API

What `previous_dayN` means:
- **Which run:** the value for hour *t* comes from the run started at *t* − 24·N h, rounded down to the 6-hour cycle. That makes `previous_day1` 24–29 h old and `previous_day2` 48–53 h old.
- **Missing runs:** when a run is missing, the next older run is used.
- **Safety at our 10:00 ET origin:** `previous_day1` leaks for 17–23 of the 24 target hours. `previous_day2` is safe for every target hour, including on DST days.

Coverage, `gfs_global`:

| Variable | Complete from | Gap |
|---|---|---|
| Temperature | 2021-03-24 | 2023-12-30 to 2024-01-20 |
| Other 4 variables | 2024-01-20 (`previous_day1`) / 2024-01-21 (`previous_day2`) | — |

Coverage, `ecmwf_ifs025`:

| Variables | Complete from | Gap |
|---|---|---|
| Temperature, cloud cover, wind speed | 2024-02-04 / 05 | Cloud cover `previous_day2`: 2026-04-18 to 22 |
| Dew point | 2024-03-01 / 02 | `previous_day1`: 2026-04-18 to 22 |
| Shortwave radiation | 2024-03-07 / 08 | — |

### Live Forecast API

**Run time:** the response doesn't say which model run it used. The response JSON has only location and timing fields, and the headers carry only `X-RateLimit-*`.

`/data/<model>/static/meta.json` gives the time of the latest run and when it became available. The Forecast API serves exactly that run (24/24 values matched).

Delay from model start to availability, measured:

| Model | Run | Delay |
|---|---|---|
| `ncep_gfs025` | 12Z | 6 h 20 min |
| `ncep_gfs013` | 18Z | 5 h 30 min |
| `ecmwf_ifs025` | 12Z | 8 h 04 min |

**Single Runs API:** history starts between 2026-04-01 and 2026-05-01.

### Rate limits
- **Free tier:** at most 10,000 calls a day, 5,000 an hour and 600 a minute. Non-commercial use only. The data is licensed CC BY 4.0, which requires attribution.
- **How cost is counted:** `X-RateLimit-Cost` ≈ locations × variables / 10 × max(1, days / 14), with a minimum of 1.
- **Large requests aren't refused:** one 8-point ERA5 request cost 830, more than the per-minute limit. The server still answered and set the remaining allowance to 0.

### EIA-930 subregions
- **Zones:** 8, matching ISO-NE's load zones: ME, NH, VT, CT, RI, SEMA, WCMA, NEMA.
- **Coverage:** every hour from 2019 to 2025 is present.
- **Delay:** about 9 to 10 days.
- **Match to ISNE demand:** the sum of the zones lines up hour for hour with ISNE adjusted demand, but differs from it by 1.9–2.9 % on average. Shifting it by ±1 h makes the match worse.
- **Use:** good for load-share weights, but not as a target.
