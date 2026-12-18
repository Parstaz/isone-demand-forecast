# Weather inputs: plan

Status: **approved with changes on 2026-12-15**. The decisions are in §0, which overrides anything later in this file that conflicts with it.
Branch `weather`. Stage 1 (§10) is the backfill, the weather module, the availability filter and tests W1–W8. It trains no model and computes no metrics.

## 0. Decisions (2026-12-15)

| # | Decision |
|---|---|
| 1 | **Live inputs: `previous_day2`.** The freshest GFS and ECMWF runs are also saved raw on every tick. They are only logged, never used as model inputs. |
| 2 | **GFS only for modelling** (`gfs_global`). ECMWF is fetched and stored, never used. |
| 3 | **`lightgbm_wx` is trained on ERA5 only (2019+).** The 2021 comparison between forecast and observed weather is dropped (no b1/b2). Variant (b) is the same trained model fed `previous_day2` inputs, scored from 2024-01-20. **In variant (b) and live, every weather input comes from `previous_day2`, never ERA5.** That includes past-hour inputs such as lags and the 24-hour mean. |
| 4 | **The raw backfill is committed, gzipped**, to `data/raw/weather/backfill/`. |
| 5 | **Both models are always shown.** No headline switch. |
| 6 | **Weights: fixed monthly zone shares from 2019–2021** (approved). |
| 7 | **Spike approved**, on a separate branch `weather-spike`. It only logs, and runs in parallel with stage 1. |
| 8 | **Feature set v1 = temperature and humidity groups only:** `wx_t`, `wx_t_lag1`, `wx_t_lag3`, `wx_t_roll24`, `wx_hdd`, `wx_cdd`, `wx_day_tmax`, `wx_day_tmin`, `wx_td`, `wx_hi`. Cloud, solar and wind are fetched and stored but not used in v1. The differences against the lag days (§3) and `wx_dm1_tmean` are not part of v1. |
| 9 | **The monthly retrain uses ERA5 only up to its actual availability.** The cutoff is explicit in config as `ERA5_AVAILABILITY_LAG` (7 days). A value counts as available only at `valid_utc + ERA5_AVAILABILITY_LAG`. A retrain on date R uses only rows with `available_utc ≤ R 00:00 ET`. |

**What follows from these:**
- **ERA5 rows are used only for training.** Backtest variant (a) remains as a diagnostic, scored on dev only until the test run (§5.1).
- **Gaps in variant (b).** A D+1 hour without a complete `previous_day2` input gets no `lightgbm_wx` forecast (W4). Because of the lag-1/3 h and 24-hour-mean features, the first fully covered target day comes a little after 2024-01-20. §10 gives the exact date found by the backfill.
- **When the freshest runs are saved.** "Saved every tick" means each tick reads `meta.json`, and the run is saved only when it is newer than the last one saved. That's about 4 runs a day per model, rather than about 50 identical copies. **Please confirm this interpretation.**

Context: the origin is 10:00 ET on D, the demand cutoff is the hour ending 08:00 ET on D, and the targets are all hours of D+1 (23, 24 or 25).
Demand-only LightGBM is at 7.17 % test MAPE and ISO-NE at 2.64 %; summer is worst (9.20 % vs 2.81 %).
Weather must come from free sources only (Open-Meteo).

---

## 1. What the APIs actually do (verified 2026-12-15, 18:20–18:45 ET)

All findings below come from real calls made from this machine. "Verified" means I saw it in a response. "Inferred" means I worked it out from responses and it still needs more checking.

### 1.1 Historical Weather API (ERA5): works from 2019

- **Call:** `archive-api.open-meteo.com/v1/archive`, `models=era5`, 8 points in one request, `temperature_2m, dew_point_2m, cloud_cover, shortwave_radiation, wind_speed_10m`, 2019-01-01..2026-12-14, `timezone=GMT`.
- **Result:** HTTP 200 with 69,720 hourly rows per point and no gaps in the UTC time axis. **There are zero nulls in any variable at any point through 2026-12-09 23:00 UTC.**
- **Latency:** ERA5 runs about **6 days** behind. At 23:35 UTC on Dec 15, the last value was for 2026-12-09 23:00 UTC. `era5_seamless` and `era5_land` show the same lag, and `era5_land` has no cloud or radiation data.
- **Grid:** points snap to the 0.25° ERA5 grid. Each point's requested and snapped coordinates are in §2.1.
- **Units:** °C, °C, %, W/m², km/h.
- **Low-latency archive models are not usable as is.** `models=ecmwf_ifs` and `best_match` have data through the current hour, and the archive refuses any `end_date` after today. Their most recent hours must therefore be model forecasts that are later replaced. `ecmwf_ifs` covers 2019 with all 5 variables. **Any recent value from the archive must be frozen when it is fetched, because it will change later.**
- **Rate-limit catch:** this single request cost **830** "calls" against a limit of **600 per minute**. The server returned it anyway and set `X-RateLimit-Remaining: 0`. The backfill must be split into chunks (see §1.5).

### 1.2 Previous Runs API: coverage is narrower and patchier than the docs suggest

Endpoint: `previous-runs-api.open-meteo.com/v1/forecast`, with variables named `<var>_previous_day1` and `<var>_previous_day2`.
I scanned 2021-01-01..2026-12-16 at Boston (42.36, −71.06) and counted a day as covered only if all 24 hours had values.

| Model | Variable | `previous_day1` full days | `previous_day2` full days |
|---|---|---|---|
| `gfs_seamless` / `best_match` / `gfs_global` | temperature_2m | 2021-03-24..2023-12-29, **gap 2023-12-30..2024-01-18**, then 2024-01-20..today | 2021-03-25..2023-12-29, **gap 2023-12-30..2024-01-19**, then 2024-01-21..today |
| same | dew_point_2m, cloud_cover, shortwave_radiation, wind_speed_10m | **from 2024-01-20** | **from 2024-01-21** |
| `ecmwf_ifs025` | temperature_2m, cloud_cover, wind_speed_10m | from 2024-02-04 | from 2024-02-05 |
| same | dew_point_2m | from 2024-03-01, **gap 2026-04-18..22** | from 2024-03-02 |
| same | cloud_cover | (from 2024-02-04) | from 2024-02-05, **gap 2026-04-18..22** |
| same | shortwave_radiation | from 2024-03-07 | from 2024-03-08 |

(`gfs_global` was scanned for `previous_day2` only and matches `gfs_seamless`. ECMWF has nothing before 2024.)

What this means:
- **GFS 2 m temperature is available from 2021-03-24.** That date is inside the development period, which is useful for §5.
- **The other variables start in 2024, and the start date differs by model and variable.**
- **There is a 3-week hole in January 2024 for GFS temperature.**

### 1.3 What `previous_day1` / `previous_day2` mean

**Method.** I matched each hourly value against individual model runs fetched from the Single Runs API: every 6-hour run from Dec 8 to Dec 12, for valid days Dec 11–12, using `gfs_global` and `ecmwf_ifs025`.

**Result (inferred from 2 days, both models agree):**
- `previous_dayN` at valid hour *t* (UTC) comes from the run initialised at *t* − 24·N h, rounded **down** to the model's cycle (00/06/12/18Z).
- That gives a lead time of **24–29 h for day1** and **48–53 h for day2**.
- When a run is missing from the archive (for example GFS 11 Dec 12Z), the value comes from the next **older** run. A missing run therefore only ever makes the data older, never newer.

Values are rounded to 0.1 °C, so some hours match several runs by coincidence. The pattern holds on every hour with a single match.

Before it is relied on, **this must be checked on a larger sample** that includes both DST changes (see §4.4, test W5).

**What this means for our origin.** The table below assumes conservative availability lags: GFS 6.5 h and ECMWF 8.5 h after run initialisation. Today I measured 6 h 20 m for GFS 0.25° 12Z, 8 h 04 m for ECMWF 12Z, and 5 h 30 m for GFS 0.13° 18Z (§1.4).

Time zones: the API's valid times are UTC. The origin is 10:00 ET, which is 15:00 UTC in winter and 14:00 UTC in summer. D+1 runs from about 05:00 or 06:00 UTC on D+1 to about 04:00 or 05:00 UTC on D+2.

| Origin day D | Series | Target hours whose run was available before the origin | Runs used | Lead |
|---|---|---|---|---|
| 2026-01-14 (EST) | GFS `previous_day1` | **6 of 24** (HE01–06) | D 06Z .. D+1 00Z | 24–29 h |
| 2026-01-14 (EST) | GFS / ECMWF `previous_day2` | **24 of 24** | D−1 06Z .. D 00Z | 48–53 h |
| 2026-07-14 (EDT) | GFS `previous_day1` | 7 of 24 | D 00Z .. D+1 00Z | 24–29 h |
| 2026-07-14 (EDT) | ECMWF `previous_day1` | **1 of 24** | | |
| 2026-07-14 (EDT) | GFS / ECMWF `previous_day2` | **24 of 24** | D−1 00Z .. D 00Z | 48–53 h |
| 2026-03-07 (target is the 23 h spring day) | `previous_day2` | 23 of 23 | | 48–53 h |
| 2026-03-08 (origin on the spring day) | `previous_day2` | 24 of 24 | | 48–53 h |
| 2026-10-31 (target is the 25 h fall day) | `previous_day2` | 25 of 25 | | 48–53 h |

**Conclusion:**
- **`previous_day1` leaks.** For 17–23 of the 24 target hours, its run was initialised *after* the forecast could have been issued.
- **`previous_day2` is safe for every target hour, every season and every DST day.** The newest run it needs (D 00Z) is available by about 01:30 ET (GFS) or about 04:30 ET (ECMWF) on D, at least 5.5 h before the origin.
- **The cost:** `previous_day2` is 24 h older than what the live job can fetch. At 10:00 ET, the freshest GFS run is D 06Z, with a lead of 23–47 h to D+1.
- **DST** changes only how ET hours map to UTC. The API is UTC throughout, so no hour is duplicated or skipped on our side if we request `timezone=GMT` and convert ourselves, as the demand pipeline already does.

### 1.4 Live Forecast API: which run, and whether it says so

- **The body does not say which run it used**, and neither do the headers. The JSON has only `latitude, longitude, generationtime_ms, utc_offset_seconds, timezone, elevation, hourly_units`. The headers are `Content-Type` and the `X-RateLimit-*` fields.
- **The run time is available elsewhere:** `https://api.open-meteo.com/data/<model>/static/meta.json` gives `last_run_initialisation_time`, `last_run_availability_time` and `update_interval_seconds`. Measured at 23:33 UTC:

  | meta model | last run | became available | delay |
  |---|---|---|---|
  | `ncep_gfs025` | 15 Dec 12Z | 18:20 UTC | 6 h 20 m |
  | `ncep_gfs013` | 15 Dec 18Z | 23:30 UTC | 5 h 30 m |
  | `ecmwf_ifs025` | 15 Dec 12Z | 20:04 UTC | 8 h 04 m |

- **Checked: the Forecast API returns exactly the run in `meta.json`.** I compared the 24 values for 2026-12-17:
  - `models=gfs_global`: 24 of 24 match the 15 Dec 18Z single run, and at most 2 of 24 match any other run. `gfs_global` is served from `ncep_gfs013`; the Single Runs API error messages name that model.
  - `models=ecmwf_ifs025`: 24 of 24 match 15 Dec 12Z.
- **What a 09:40 ET request would return (inferred, not observed).** It was 18:20 ET when I started, so I could not watch 09:40 ET today.
  - From the delays above: in winter, 09:40 ET is 14:40 UTC, so the request would get **GFS D 06Z** (available about 11:30–12:20 UTC). **ECMWF D 06Z** would be borderline, since 06Z + 8 h 04 m is 14:04 UTC.
  - In summer, 09:40 ET is 13:40 UTC: **GFS D 06Z**, but **ECMWF D 00Z**.
  - So the live ECMWF run would flip between 00Z and 06Z with the season, and possibly from day to day.
- **Recommendation:** read `meta.json` before and after each forecast fetch, and keep the response only if the run time did not change in between. Store that run time with the data.
- **Avoid `gfs_seamless` and `best_match` for this.** They blend models (including HRRR over the US), so the run behind a given value is not well defined. Request `gfs_global` and `ecmwf_ifs025` explicitly.
- **Single Runs API** (`single-runs-api.open-meteo.com/v1/forecast?run=...`): it works, but its history starts **between 2026-04-01 and 2026-05-01**. Runs on 2026-04-01 and earlier return "requested model run is not available"; 2026-05-01 works. That is about 7.5 months of exactly replayable runs, which is too short for training but useful for validation (§5.3).

### 1.5 Rate limits and terms

- **Terms page, verbatim:** "Less than 10'000 API calls per day, 5'000 per hour and 600 per minute. You may only use the free API services for non-commercial purposes. You accept to the CC-BY 4.0 licence."
- **Pricing page:** the free API has "no uptime guarantee". The data is CC BY 4.0, so **attribution is required**.
- **Measured cost per request (`X-RateLimit-Cost`):** about locations × (variables / 10) × max(1, days / 14), with a minimum of 1.0. Every request I made fits that:

  | Request | Cost |
  |---|---|
  | 8 points × 5 vars × 2,905 days | 830 |
  | 1 point × 10 vars × 2,176 days | 155.4 |
  | 1 point × 4 vars × 2,176 days | 62.2 |
  | 1 point × 15 vars × 7 days | 1.5 |
  | 1 point × 1 var × 3 days | 1.0 |

- **What the live job would use:** weather is fetched only on forecast ticks, from 09:00 ET until the forecast exists. One complete fetch is Previous Runs for 2 models and Forecast for 2 models, at 8 points × about 15 variables × 17 days, which comes to about **40 calls**. Even with 6 retries that is under 250 calls a day, against a limit of 10,000. The other 30-minute ticks make no weather calls.
- **One-time backfill:** ERA5 is about 1,700 calls (8 points, about 10 variables, 2019–2026). Previous Runs is about 1,900 calls per model (2021–2026). Split into chunks of 500 or fewer per minute, this fits in one day; spread over two days for margin.
- **Risk:** GitHub-hosted runners share IP pools. If the limits are per IP, which the terms don't say, other users' traffic could cause a 429. The fallback in §6.3 handles that.
- **Non-commercial use:** a public research repo fits the terms. **If the project is ever used commercially, it needs a paid licence.**

### 1.6 EIA-930 ISNE subregion demand: exists and is complete, but only for weights

- **Endpoint:** `electricity/rto/region-sub-ba-data`, with `parent=ISNE`, has 8 subregions: 4001 Maine, 4002 New Hampshire, 4003 Vermont, 4004 Connecticut, 4005 Rhode Island, 4006 Southeast Mass., 4007 Western/Central Mass., 4008 Northeast Mass. These match ISO-NE's 8 load zones.
- **Coverage:** row counts per year for 2019–2025 are exactly 8 × hours in the year (70,080, or 70,272 in leap years), so nothing is missing. 2026 has 65,136 rows through 2026-12-06 05:00 UTC.
- **Lag:** about **9–10 days**, longer than for ISNE itself.
- **The zone sum is not the target.** The sum of the 8 zones lines up best with ISNE adjusted demand at zero offset, but differs by **1.9 %** (Jan 2019) to **2.9 %** (Jul 2021) mean absolute, with a maximum of about 1,100 MWh in one hour. Shifting by ±1 h makes it worse.
- **Shares are stable:**

  | Week | CT | NEMA | WCMA | SEMA | ME | NH | RI | VT |
  |---|---|---|---|---|---|---|---|---|
  | Jan 2019 | 24.0 % | 19.8 % | 13.8 % | 11.5 % | 10.1 % | 9.7 % | 6.3 % | 4.9 % |
  | Jul 2021 | 24.5 % | 19.6 % | 13.2 % | 12.6 % | 9.6 % | 9.6 % | 6.9 % | 4.0 % |

  Seasonal shifts are under 1.3 points.
- **Verdict:** usable for **load-share weights**, not as a target or input series.

---

## 2. Points and weighting

### 2.1 Points: one per load zone, at the main load centre

| Zone | Point | Requested | ERA5 cell (snapped) |
|---|---|---|---|
| ME | Portland | 43.66, −70.26 | 43.75, −70.50 |
| NH | Manchester | 42.99, −71.46 | 43.00, −71.50 |
| VT | Burlington | 44.48, −73.21 | 44.50, −73.25 |
| CT | Hartford | 41.76, −72.68 | 41.75, −72.75 |
| RI | Providence | 41.82, −71.41 | 41.75, −71.50 |
| SEMA | New Bedford | 41.64, −70.93 | 41.75, −71.00 |
| WCMA | Worcester | 42.26, −71.80 | 42.25, −71.75 |
| NEMA | Boston | 42.36, −71.06 | 42.25, −71.00 |

- **Why:** this matches the 8 EIA subregions one to one, so the weights in §2.2 are direct. All 8 ERA5 cells are distinct.
- **Different grids:** forecast models snap to their own grids (GFS 0.13°/0.25°, IFS 0.25°), so the coordinates differ between sources. Each source's snapped coordinates are stored with its data.
- **Coastal cells:** Portland's and Boston's cells partly cover the sea, which damps temperature extremes. This is acceptable for a first version, and the per-zone check in §4.2 will show whether it matters.

### 2.2 Weighting

- **Rule:** load-weighted mean across zones, with weights equal to each zone's share of the zone total by **calendar month**. The shares are computed **from development-period subregion data only (2019–2021)** and fixed after that.
- **Why fixed dev-period shares:**
  - They are leak-free by construction.
  - They are stable (shares move less than about 1.5 points), so trailing weights would gain little and add complexity.
  - The 9–10 day subregion lag doesn't matter if weights are never updated live.
- **Second feature:** the spread across zones (max − min of zone temperatures) at each hour. It shows north–south contrasts that a weighted mean hides.
- **Dev-only choice:** weighted mean plus spread (default) vs all 8 per-zone temperatures as separate features. Pick per-zone only if it improves dev MAPE by at least 0.1 points; otherwise keep the simpler set.

---

## 3. Features

**v1 is fixed by decision 8 (§0):** the temperature and humidity groups only. The rest of this section is the original list of candidates, kept for later versions.

"Wx" below is the load-weighted value from §2.2. Each feature carries the hour of D+1 it describes.

**Temperature (main signal):**
- `wx_t`: temperature at the target hour.
- `wx_t_lag1`, `wx_t_lag3`: temperature 1 and 3 hours earlier. Buildings respond with a delay.
- `wx_t_roll24`: mean over the 24 hours ending at the target hour. This captures heat building up over a day.
- `wx_hdd`, `wx_cdd`: hourly max(0, 18.3 − T) and max(0, T − 18.3), using a 65 °F base.
- `wx_day_tmax`, `wx_day_tmin`, `wx_day_hdd`, `wx_day_cdd` for D+1.
- `wx_dm1_tmean`: forecast mean temperature for D, for multi-day heat waves and cold snaps.

**Change relative to the demand lag days.** This is the most important new idea. Our strongest demand features are `lag_T7`/`lag_T14` (same weekday) and `lag_D1`. Telling the model how different the weather will be from those days lets it adjust the lag:
- `wx_dt_T7` = T(D+1, h) − T(D−6, h)
- `wx_dt_T14`
- `wx_dt_D1` = T(D+1, h) − T(D−1, h)
- the same differences for daily CDD and HDD.

The lag-day temperatures must come from the **same source and the same kind of lead** as the D+1 values (§4.1):
- In the oracle variant, both are ERA5.
- In the forecast variant, both are `previous_day2`. Lag days are at least 7 days old, so `previous_day2` exists for them, and using the same lead means the forecast bias largely cancels in the difference.
- Do **not** take the lag days from ERA5 live. ERA5 is about 6 days behind, so the D−6 day is incomplete at the origin (§1.1).

**Humidity (summer):**
- `wx_td`: dew point.
- `wx_hi`: NOAA heat index, computed from T and Td.
- `wx_cdd_hi`: CDD computed on the heat index.

Why: air-conditioning load depends on humidity, and summer is our worst season.

**Behind-the-meter solar and lighting:**
- `wx_sw`: shortwave radiation at the target hour (W/m²). Open-Meteo gives the mean over the preceding hour, which lines up with EIA's hour-ending label.
- `wx_cloud`, `wx_day_sw` (daily total).

Why: rooftop solar behind the meter reduces midday demand as EIA sees it on sunny days. (I did not check its capacity in this session.) Clouds also raise lighting load in winter afternoons.

**Wind:**
- `wx_wind`: wind speed.
- Wind chill as an interaction, `wx_t × wx_wind`, in winter.

**Not included:** precipitation and snow. There's no strong demand mechanism, and adding them gives more ways to overfit. They can be revisited later.

**Choosing the set:** it is chosen on dev with ERA5 (variant a). Start with temperature only, then add groups (deltas, humidity, solar, wind) one at a time. Keep a group only if it lowers dev MAPE by at least 0.05 points. This mirrors how v2 was chosen. The LightGBM hyperparameters stay as they are (L1, 600 rounds, etc.); no retuning unless you ask for it.

---

## 4. How weather enters the forecast task

### 4.1 Data model: every weather value carries its availability time

New table `data/clean/weather/YYYY-MM.parquet`, partitioned by the month of `valid_utc`. One row per (`valid_utc`, `point`, `variable`, `source`, `issued_utc`):

| Column | Meaning |
|---|---|
| `valid_utc` | the hour the value describes (UTC; instantaneous, or the mean over the preceding hour for radiation) |
| `point` | zone code (ME … NEMA) |
| `variable` | Open-Meteo variable name |
| `value` | number, in Open-Meteo units |
| `source` | `era5`, `gfs_global_pd2`, `ecmwf_ifs025_pd2`, `gfs_global_live`, … |
| `issued_utc` | model run initialisation. ERA5 has no run, so this is `valid_utc`. |
| `available_utc` | the earliest time the value could have been fetched |
| `fetched_utc`, `raw_file` | where it came from |

How `available_utc` is set:
- **`*_pd2` (backtest):** `issued_utc` + the conservative lag (GFS 6.5 h, ECMWF 8.5 h). `issued_utc` = floor to the cycle of (`valid_utc` − 48 h), following §1.3.
- **`*_live`:** the `last_run_availability_time` from `meta.json` at fetch time. If that's missing, `fetched_utc`.
- **`era5`:** `valid_utc` + 5 days. This automatically keeps ERA5 out of any honest forecast, so the oracle variant must bypass the filter explicitly (§4.3).

### 4.2 `forecast_task.py`

Add the following, alongside the existing demand code:

```python
def weather_available(wx: pd.DataFrame, D, sources) -> pd.DataFrame:
    """Weather known at the origin of D: rows from `sources` with available_utc <= origin(D).
    For each (valid_utc, point, variable, source), keep the latest issued_utc among those rows.
    May describe any valid hour, including D+1. That is the point of a forecast."""

def forecast(model, series, D, weather=None):
    # unchanged for models without `uses_weather`; weather is filtered by weather_available first
```

The rules:
- **Same principle as demand:** a model never sees the raw weather table, only what `weather_available()` returns for that origin.
- **Existing models are untouched.** `SeasonalNaive`, `MSTLModel` and `LightGBMModel` don't set `uses_weather`, so they get exactly the same call as today. Their code, features and backtest outputs stay byte for byte the same.
- **New model `LightGBMWxModel`.** It wraps the demand features, so `features()` is called unchanged, and adds the `wx_*` columns computed from the filtered weather. It lives in a new module, `src/weather_features.py`, so `src/models.py` doesn't change.
- **Missing values:** if any D+1 hour lacks a required weather value after filtering, the model raises an error. It does not fill the gap. The tick turns that error into `no_weather` (§6.3).

### 4.3 The oracle variant

`weather_available(..., oracle=True)` returns ERA5 for any `valid_utc` and ignores `available_utc`.
- **Where it's allowed:** only by `src/backtest_weather.py`. The keyword is named `oracle`, and a test checks that `src/tick.py` never contains the string `oracle` (W6).
- **How it's labelled:** oracle results are always labelled "observed weather (upper bound, not achievable live)".

### 4.4 Leakage tests

**Existing:** every test in `tests/test_forecast_task.py` stays as it is and must still pass. `tests/test_backtest_reproduction.py` stays as it is too.

**New tests** (in `tests/test_weather.py`), using synthetic weather tables with known `issued_utc`/`available_utc`, origins on an ordinary day, the 23 h day and the 25 h day, and an origin on each DST change:

| # | Test |
|---|---|
| W1 | **Later issues are invisible.** Change, NaN out or delete every row with `available_utc > origin(D)`, including rows that describe D+1 hours. The forecast and every `wx_*` feature must be bit-identical. |
| W2 | **Earlier issues describing D+1 are used, so W1 isn't vacuous.** Add 5 °C to one D+1 value whose `available_utc ≤ origin`; `wx_t` for that hour must change. |
| W3 | **Latest-issued wins.** Given two runs both available before the origin, the newer one is used. |
| W4 | **No silent gaps.** A missing D+1 weather hour raises an error; it is never filled with a number. |
| W5 | **The `previous_day2` → run mapping holds.** Check the inferred `issued_utc` against Single Runs API data for at least 60 days from May 2026 onward, including 2026-11-01 (fall back). This is a recorded fixture, so the test needs no network. The same check also confirms `previous_day1` would have leaked. |
| W6 | **The oracle can't reach the live path.** `src/tick.py` has no `oracle` argument, and `weather_available` defaults to `oracle=False`. |
| W7 | **Demand cutoff unchanged.** Repeat the existing perturbation tests for `LightGBMWxModel` with fixed weather. Demand after the cutoff still cannot change the forecast. |
| W8 | **Availability lag stays conservative.** The lag constants in `config.py` must be at least the largest delay measured in the spike (§6.5) plus a margin. |

---

## 5. Backtest variants

**Rule for every variant:** design choices (feature groups, per-zone vs weighted, base temperature, model source) are made on **dev targets 2019-01-02..2021-12-31 only**. Test metrics are not computed until the design is frozen and recorded in `docs/DECISIONS.md` with a date. Then the test period is run once.

New outputs go to `data/backtest/weather/`. `data/backtest/forecasts.parquet` and `metrics.json` are never rewritten, so `test_backtest_reproduction.py` keeps comparing against the same bytes.

### 5.1 Variant (a): observed weather (oracle), 2019+

- Same origins, same dev/test split, same monthly retraining as the demand-only LightGBM. The only difference is the `wx_*` features from ERA5.
- **Purpose:** an upper bound on what weather can add. If the oracle doesn't come close to ISO-NE in summer, no forecast-weather version will.
- **Training:** ERA5 is available back to 1940, so training can start at the same first origin as today (2015-07-16) with weather for every row.

### 5.2 Variant (b), as decided (§0, decision 3)

- **Model:** the ERA5-trained `lightgbm_wx` with its monthly retrains, unchanged.
- **Inputs at prediction time:** `previous_day2` from `gfs_global` only, for every weather input. That includes past hours (lag 1 h, lag 3 h, the 24-hour mean) and the hours of day D. There is no fallback to ERA5.
- **Scoring:** from target day 2024-01-20. Hours without complete inputs are not forecast. The demand-only model is shown on the same hours for comparison.
- **Freezing the design:** the design is frozen in DECISIONS before the first test run. No choice is made on the 2024+ slice.

The original text below (b1/b2 and the 2021 check) is **superseded**.

### 5.2-old Variant (b): forecast weather (honest), 2024+ slice

- **Inputs:** `previous_day2` values from `gfs_global`. ECMWF is an option, decided in the open questions.
- **Scored slice:** targets from **2024-01-22** (all 5 GFS variables available) to the latest complete day. This is **entirely inside the test period**, so **no design choice can be made on it.**
- **How (b) is still designed without looking at test data:**
  1. The features are the ones chosen in (a).
  2. There are two ways to train, and they're compared on dev using **temperature only**, because GFS temperature exists from 2021-03-25:
     - **(b1)** train on ERA5, predict with forecast weather.
     - **(b2)** train on forecast weather, which is limited to temperature before 2024.
     
     The dev window is targets 2021-04-01..2021-12-31 (9 months). Whichever is better on dev is used for the full-variable 2024+ run. It is recorded in DECISIONS before that run.
  3. If (b2) wins, the model is retrained monthly on all `previous_day2` data before the 1st, as live already does. Scoring then starts only once there are 12 months of training data (targets from 2025-01-22). That is an open question for you.
- **Report:** (b) alongside demand-only LightGBM, oracle (a) and ISO-NE archived, all on **identical hours**, overall and for summer.

### 5.3 Check against the live setup (validation, not a choice)

- **Why:** `previous_day2` is 24 h older than what the live job can fetch (§1.3).
- **How:** from 2026-05 onward, rebuild the live inputs exactly using the Single Runs API (D 06Z for GFS). Compare the forecast errors of the `pd2` model and the fresh-run model on the same days.
- **Use:** this measures train/serve skew. It feeds the decision on which inputs the live job should use (open question 1). It is not used to tune anything.

---

## 6. Live operation

### 6.1 Fetch and freeze

There is a new tick step, `step_weather`, that runs before `step_forecast`. It runs on ticks from 09:00 ET on D until `forecasts/live/{D+1}.parquet` exists.

**Calls:**
- **Previous Runs API:** `gfs_global`, plus `ecmwf_ifs025` if chosen, for 8 points. Variables `<var>`, `<var>_previous_day1` and `<var>_previous_day2` for D−14..D+2. The lag-day deltas need D−13..D−1; D+1 is the target.
- **Forecast API:** `gfs_global` and `ecmwf_ifs025` for 8 points, D..D+2. These are recorded for later analysis; the live model does not use them unless you choose otherwise (open question 1).
- **`meta.json`:** for `ncep_gfs013` and `ecmwf_ifs025`, read before and after the Forecast API call. If the run changed in between, the call is repeated once.

**Storage:**
- The raw bytes are written gzipped to `data/raw/weather/{D}/<source>.json.gz`.
- `data/raw/weather/manifest.jsonl` gets one line per file: the URL (Open-Meteo needs no key), `fetched_utc`, sha256, run time and availability time from `meta.json`, snapped coordinates, and HTTP status.
- Files are created exclusively and never overwritten, like the forecasts.
- A pull counts only if every request succeeds and every needed D+1 hour is non-null. Otherwise nothing is written for that attempt, which mirrors the demand ingest.

**Commits:** `TICK_COMMIT_PATHS` gains `data/raw/weather` and `data/clean/weather`.

### 6.2 Models in production

- **`lightgbm`** (demand-only) stays exactly as it is: same files, same monthly model, same scoring. It is both the **comparison** and the **fallback**.
- **New `lightgbm_wx`**, written as extra rows in the same `forecasts/live/{D+1}.parquet` (column `model`).
- **New columns in live files from go-live on:** `no_weather`, `weather_source`, `weather_issued_utc_max`, `weather_raw_sha256`. Old files are never rewritten.
- **Retraining:**
  - Monthly, on the first tick of the month, like today. The file is `models/lightgbm_wx_YYYY-MM.txt`.
  - The manifest records the weather source, feature list and training window.
  - The weather history for retraining comes from the clean weather table: the one-time backfill plus the daily frozen pulls.

### 6.3 Failure: `no_weather`

- **When:** at 09:40 ET (the existing `REDUCED_INPUTS_FROM`), if there is still no complete weather pull for D.
- **What happens:**
  - The demand-only `lightgbm` and `seasonal_naive` forecasts are written as usual.
  - `lightgbm_wx` gets **no forecast**.
  - The day's score row for `lightgbm_wx` is written with `scored=False, no_weather=True`.
  - A missing weather day therefore counts as a missed forecast, and the weather model's record can't be improved by dropping bad days.
- **Considered and rejected:** filling `lightgbm_wx` with the demand-only forecast. It blurs which model produced what.
- **`reduced_inputs` and `late`** apply to `lightgbm_wx` exactly as they do now.

### 6.4 Backfill

- **ERA5:** one run, 2015-07-01 to now, 8 points, the chosen variables, split into requests of at most 500 calls a minute.
- **Previous Runs:** 2021-03-24 to now for `gfs_global` (and 2024-02 to now for ECMWF if chosen).
- **Saved:** raw bytes go to `data/raw/weather/backfill/` with a manifest, like the bulk EIA extracts.
- **Size estimate:** the 5-variable ERA5 response for 8 points was 22.8 MB as JSON. Gzipped that's probably about 5 MB. Ten variables, plus Previous Runs, is probably 15–25 MB in total. Whether to commit it is open question 4.
- **This is separate from the demand pipeline:** it does not run `src.ingest bulk` or `src.clean --force`, or touch `data/clean/hourly`.

### 6.5 Spike before go-live (1 week, branch only)

- **What:** a tick that only logs `meta.json` for `ncep_gfs013`, `ncep_gfs025` and `ecmwf_ifs025` every 10 minutes from 08:00 to 10:00 ET. It doesn't forecast.
- **What it measures:** the real availability times of the 00Z and 06Z runs on our trigger schedule. This replaces the guesses in §1.4, and it sets the lag constants checked by test W8.
- **Why first:** this is the one claim in this plan I could not observe directly.

---

## 7. Scoreboard, dashboard, README

**Scoreboard:**
- `scores/daily.parquet` gains rows with `model = lightgbm_wx` and a new column `no_weather`, false for every other model.
- Existing rows aren't rewritten: the column is added with false for old rows when the file is next written. Because that rewrites the file once, it needs your approval.
- The README live table gains a "LightGBM + weather" column and a `no_weather` flag.

**Dashboard (`app.py`):**
- **"Latest forecast":** shows the `lightgbm_wx` line with its own line style, and a small panel with the load-weighted D+1 temperature forecast and which run it came from.
- **"Live scoreboard":** adds the new model and the `no_weather` count.
- **"Backtest":** adds the oracle and forecast-weather results, clearly labelled.
- **Attribution footer:** "Weather data by Open-Meteo.com (CC BY 4.0)" with a link, plus the ERA5 credit, "Contains modified Copernicus Climate Change Service information".

**README:**
- **Data sources:** Open-Meteo (Historical/ERA5, Previous Runs, Forecast), plus the licence and attribution. Also the EIA-930 subregion data, used only for weights.
- **Method:** the weather model, the availability-time rule, and why `previous_day2` is used.
- **Results:** a new table, **reported once after the design is frozen**: demand-only vs oracle vs forecast-weather vs ISO-NE, overall and summer, on the 2024+ slice and, for the oracle, on the full test period.
- **Limitations:** "demand only, no weather" is replaced with the actual remaining limits: weather is 24 h older than the freshest run, there's no ensemble, it uses point weather, and it depends on the free tier.

**`docs/DECISIONS.md`** gets one dated entry per choice: points, weights, feature groups, b1 vs b2, source model, `previous_day2`, the `no_weather` policy.

---

## 8. Risks

1. **The `previous_dayN` mapping is inferred from 2 days.** If it's wrong in a way that makes data look older than it is, the backtest leaks. Test W5 covers this before anything depends on it.
2. **Gaps in the Previous Runs history:** GFS temperature is missing 2023-12-30..2024-01-20, and ECMWF dew point and cloud are missing 2026-04-18..22.
   - In backtests those days get no weather forecast, so the weather model is scored only on the hours it has. The demand-only model is shown on the same hours for comparison.
   - Nothing is filled from ERA5 in the honest variant.
3. **Train/serve skew.** Training on `previous_day2` (48–53 h lead) while live could use 23–47 h data. If the live job uses `previous_day2` too, the skew is zero but some skill is lost. Section 5.3 measures how much.
4. **The free tier has no uptime guarantee, and GitHub runners share IPs.** Handled by `no_weather` and the demand-only fallback. A long outage would leave gaps in the weather model's record, which stay visible.
5. **The oracle is easy to overread.** ERA5 at 0.25° is not station data, and real forecasts are worse than reanalysis. The oracle result must never appear in the README without the "upper bound" label.
6. **The test period has been seen before.** Demand-only test results were viewed on 2026-12-09, but none for weather. The weather design must be frozen in DECISIONS before the first weather test run, and that run is reported as is.
7. **Repo growth:** about 50 KB of gzipped raw weather per day (about 18 MB a year), plus the backfill. That's acceptable, but it adds to every clone.
8. **Archive values can change.** As §1.1 showed, recent values do change. The plan freezes all raw responses. Previous Runs history might also be reprocessed by Open-Meteo; the frozen backfill protects the backtest.

## 9. Open questions for you (answered 2026-12-15, see §0)

1. **Live inputs:** use `previous_day2` live as well, which is exactly what was trained and backtested? Or the freshest run (D 06Z GFS), which is about 24 h fresher but has no matching training history until about mid-2027? **I recommend `previous_day2` now.** The freshest-run responses would be frozen anyway, and we'd revisit once §5.3 has a year of data.
2. **Forecast source:** GFS only (temperature from 2021, so a dev check is possible), ECMWF only (often more accurate, but only from 2024 and no dev window), or both as features? **I recommend GFS for the pre-registered (b) run, with ECMWF recorded live for later.**
3. **Scoring window for (b2):** if b2 wins on dev, do you accept scoring only from 2025-01-22 (after 12 months of training data)? The alternative is scoring from 2024-01-22 with a model trained on only a few months at first.
4. **Commit the raw backfill** (about 15–25 MB) to the repo, as with the EIA bulk extracts? Or store only the clean table plus the manifest with hashes?
5. **Headline model:** should `lightgbm_wx` become "the" live model in the README and app once it beats demand-only on the live scoreboard for N days? Or should it always be shown as a second model?
6. **Weights:** fixed monthly shares from the 2019–2021 dev period (my proposal), or something else?
7. **Spike timing:** is a 1-week `meta.json` logging spike on a branch acceptable before any live change? It needs a temporary workflow on that branch.

---

## 10. Stage 1: done on 2026-12-16 (branch `weather`)

**Built:**
- `src/weather.py`: chunked fetching within the rate limits (`RateLimiter`, with `X-RateLimit-Cost` recorded), raw bytes saved exactly as received (deterministic gzip, exclusive create, `manifest.jsonl` with sha256), parsing, the clean table, and `select()`. `select()` raises an error on any missing value (W4).
- `src/config.py`: points, variables, URLs, `ERA5_AVAILABILITY_LAG` (7 d), `GFS_AVAILABILITY_LAG` (7 h), `ECMWF_AVAILABILITY_LAG` (9 h), and `PD2_LEAD` / `RUN_CYCLE`.
- `src/forecast_task.py`: `weather_available()` and an optional `weather=` / `oracle=` on `forecast()`. Models without `uses_weather` are called exactly as before.
- `tests/test_weather.py`: W1–W8, plus tests for the module itself. The fixtures are `tests/fixtures/w5_*.parquet`, recorded by `analysis/weather_probe/record_w5.py`, and `weather_availability.json`.

**Change from §4.1:** the clean table is **wide**: one row per (`valid_utc`, `point`, `source`, `issued_utc`), with one column per variable plus `lat_grid`, `lon_grid` and `raw_file`. It is stored as `data/clean/weather/<source>/YYYY-MM.parquet`. That is 5× fewer rows than the long format, with the same information.

**Backfill (real calls, 2026-12-16):**
- **Requests:** 104 in total, each covering one point and one calendar year, at a total cost of 1,157. None hit a 429 or needed a retry.
- **Duration:** wall time was about 17.5 h. The manifest shows two pauses (131 min and 905 min) with no errors logged, which fits this Mac sleeping. The requests themselves take about 3 minutes in total.
- **Size:** raw files are 6.2 MB gzipped (`data/raw/weather/backfill/`); the clean table is 7.8 MB.
- **`era5`:**
  - Range: 2018-12-01 to 2026-12-10 23:00 UTC.
  - Every UTC day is complete for all 8 points and 5 variables, with no gaps.
- **`gfs_global_pd2`:**
  - Every UTC day is complete for all 8 points and 5 variables from **2024-01-21** to 2026-12-15, with no gaps.
  - Before that, temperature and dew point exist for December 2023, but the other variables don't.
- **First target day with complete `previous_day2` inputs** (all 8 points, including the 24 h before the first hour for `wx_t_roll24` and the lags): **2024-01-22**, two days after the 2024-01-20 start in decision 3. Under W4, target days 2024-01-20 and 21 get no `lightgbm_wx` forecast.
- **Grid points:** these differ by source. ERA5 snaps to 0.25°, GFS to about 0.13°. Both are stored per row.

**W5 result** (68 valid days, 2026-09-30..12-06, Boston and Burlington, both `previous_day1` and `previous_day2`, checked against 279 single runs):
- **Exact matches:** 98.4 % of hours match the predicted run on all 5 variables.
- **Missing runs:** 2 runs are missing from Open-Meteo (2026-10-21 18Z and 11-23 12Z). For the hours they would have covered, the value comes from the next older run.
- **Replaced runs:** the hours of 2 runs (2026-11-29 12Z and 11-30 12Z) match no single run in either series. These are most likely runs Open-Meteo replaced in one archive. The test treats them pessimistically, as one cycle newer, and they are still safe.
- **Coincidental newer matches:** 4 hours also match a newer run with identical values. That carries no extra information.
- **Availability:** every target hour of every origin was available before the origin under the strictest reading, including target 2026-11-01 (25 h) and the origin on the fall-back day.
- **`previous_day1` would have leaked:** 12–18 of 24 hours per origin.
- **Limit:** single runs start in April 2026, so the spring change can't be checked directly. A computed sweep covers every origin from 2024 to 2026, with at least 5 h of margin.

**Not done, as agreed:** no `lightgbm_wx` training, no features, no metrics, no tick changes. `data/backtest/` is unchanged, and all 106 tests pass (71 existing plus 35 new).

**Next (stage 2, needs your go-ahead):**
- Zone weights from 2019–2021 subregion data.
- `src/weather_features.py` (v1).
- `LightGBMWxModel`, with an ERA5 retrain cutoff.
- Dev-only backtest (a).
- Freezing the design, then the single (b) run.
- Live `step_weather`.

---

## 11. Stage 2: done on 2026-12-18 (branch `weather`). Development period only.

**Changes and additions:**
- **ERA5 start moved to 2015-06-01** (decided 2026-12-17). `lightgbm_wx` now trains on exactly the same origins as v2 (from 2015-07-16). The 32 extra ERA5 requests and 8 GFS `previous_day2` requests for 2021 were appended to the same manifest. All ERA5 requests pin `models=era5`.
- **Zone weights:** `src/zone_weights.py` and `data/clean/weather/zone_weights.json`.
  - Input: EIA-930 subregion demand, 2019–2021. Raw pages are in `data/raw/eia_subba/` (43 pages, sha256 in the manifest; no page contains the API key).
  - All 26,304 hours were used and none dropped.
  - Each month's weights are that month's share of each zone's demand and sum to 1. For example, July: CT 25.1 %, NEMA 19.8 %, WCMA 13.2 %, SEMA 12.6 %, NH 9.5 %, ME 9.0 %, RI 7.1 %, VT 3.8 %.
- **v1 features** (`src/weather_features.py`):
  - As fixed in §0.
  - `wx_hi` equals `wx_t` wherever NOAA's heat index is not defined (below about 80 °F). Below that point, NOAA's simple formula runs up to about 1.6 °C below the air temperature.
- **`LightGBMWxModel`:**
  - Same as live v2: the parameters, the 600 rounds, the monthly retrain, the first origin and the v2 demand and calendar features. Only the weather columns are added.
  - Training reads ERA5 only, cut at `available_utc ≤ R 00:00 ET`. Every retrain drops exactly 7 trailing origins for that reason.
  - Inference reads only `inference_source`.
  - Tests cover both sources:
    - training rows equal the ERA5-derived features, and the model refuses non-ERA5 training data;
    - changing ERA5 can't change a `previous_day2` forecast;
    - a forecast without `previous_day2` raises an error instead of falling back to ERA5;
    - `LoadedLightGBMWx` is `previous_day2` only.
- **`src/backtest_weather.py`:**
  - `WEATHER_TEST_PERIOD_LOCKED = True` makes it refuse any origin with a target after 2021-12-31.
  - It reads the existing models' forecasts with a `split == "dev"` parquet filter.
  - Outputs go only to `data/backtest/weather/`.
- **Live step** (`src/tick_weather.py` plus gated hooks in `tick.py`): off via `WEATHER_LIVE_ENABLED = False`.
  - It freezes the `previous_day2` pull from 09:00 ET on D. A pull counts only if every point has every v1 variable for every needed hour.
  - It waits for weather until 09:40, then forecasts without `lightgbm_wx` and writes `state/no_weather.jsonl`. The score row is then `scored=False, no_weather=True`.
  - It saves each new freshest GFS or ECMWF run once, but not if `meta.json` changed during the fetch. Failures there never stop the tick.
  - Monthly: an ERA5 top-up and retrain, written to `models/lightgbm_wx_YYYY-MM.txt`.
  - It has 8 tests against a mocked Open-Meteo. With the flag off, Open-Meteo is never called and the output files are unchanged.
- **Tests:** 128 pass (106 before, plus 22). `data/backtest/forecasts.parquet` and `metrics.json` are unchanged, and the byte-identical reproduction test passes.

### Dev results, variant (a): ERA5 inputs at forecast time, an upper bound and not achievable live

Targets 2019-01-02..2021-12-31. All 4 models are scored on the same 26,280 hours (1,095 days). The v2, MSTL and naive numbers equal the committed dev metrics.

| Dev | MAPE % | MAE MWh | Daily peak error MWh |
|---|---:|---:|---:|
| lightgbm_wx (ERA5) | 3.56 | 470 | 380 |
| lightgbm v2 | 6.27 | 857 | 988 |
| MSTL | 6.99 | 959 | 1,140 |
| Seasonal naive | 9.30 | 1,279 | 1,390 |

| Dev MAPE % | Winter | Spring | Summer | Fall |
|---|---:|---:|---:|---:|
| lightgbm_wx (ERA5) | 2.97 | 3.87 | 4.06 | 3.33 |
| lightgbm v2 | 4.79 | 5.74 | 8.82 | 5.68 |
| MSTL | 5.65 | 5.94 | 9.58 | 6.75 |
| Seasonal naive | 7.61 | 7.39 | 14.03 | 8.13 |

By hour of day (local start hour), `lightgbm_wx` is lowest at night and in the evening: 2.5–3.1 % from 18:00 to 07:00. It is highest at midday: 5.1–5.5 % from 10:00 to 14:00, against 7.7–8.8 % for v2. The full tables by hour, with MAE as well, are in `data/backtest/weather/dev_metrics.json`.

### Dev forecast-error check (item 5): temperature-only model trained on ERA5, targets 2021-04-01..2021-12-30

Both inputs are scored on the same 6,577 hours. Target 2021-12-31 has no GFS input, because the 2021 `previous_day2` backfill ends at 2021-12-31 UTC.

| MAPE % (MAE MWh) | Overall | Winter (Dec) | Spring (Apr–May) | Summer | Fall |
|---|---:|---:|---:|---:|---:|
| ERA5 temperature | 3.63 (476) | 3.18 (437) | 3.81 (437) | 3.80 (561) | 3.49 (429) |
| GFS `previous_day2` temperature | 4.35 (590) | 3.50 (481) | 4.18 (486) | 5.41 (827) | 3.67 (455) |
| Gap | +0.72 | +0.32 | +0.37 | **+1.61** | +0.18 |

Daily peak error: 428 MWh with ERA5 vs 604 MWh with GFS (summer: 604 vs 1,007).

**Diagnostic** (no metrics): load-weighted GFS `previous_day2` minus ERA5 temperature, at target hours.

| Season | Bias | MAE |
|---|---:|---:|
| Summer | −0.98 °C | 1.42 °C |
| Spring | −1.36 °C | 1.63 °C |
| Fall | −0.39 °C | 1.07 °C |
| Winter | +0.02 °C | 1.25 °C |

In summer, GFS runs 1.5–2.0 °C cooler than ERA5 overnight and in the evening (18:00–06:00), and is unbiased from 08:00 to 13:00.
