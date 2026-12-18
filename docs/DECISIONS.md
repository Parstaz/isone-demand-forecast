# Decisions

One entry per decision: what was decided, why, and when. Dates come from the git history.

### Adjusted demand as the target (2026-12-08)
- **What:** the target is EIA-930 adjusted demand for ISNE. Eight hours that EIA imputed are flagged `is_imputed`.
- **Why:** the API's demand series (D) equals adjusted demand on every hour (`analysis/target_check.py`). Imputed hours can be used as model inputs but are never scored.

### 2-hour data delay (2026-12-08)
- **What:** at the 10:00 ET origin, the forecast uses demand only through the hour ending 08:00 ET.
- **Why:** EIA publishes about 1 hour late. Assuming 2 hours is conservative, so the backtest never uses data the live job would not have had.

### Development / test split (2026-12-08)
- **What:** targets up to 2021-12-31 are development. Targets from 2022-01-01 onward are test.
- **Why:** every choice is made on development data. The test period is only reported, so its numbers are not tuned.

### L1 objective for LightGBM (2026-12-08)
- **What:** LightGBM trains on absolute error (`objective: l1`).
- **Why:** four LightGBM settings were compared on the development period (2019–2021) only; all were within 0.1 MAPE points; L1 was best on MAPE, MAE and peak error.

### Lag fix after the first test results (2026-12-09)
- **What:** added weekly lags aligned to the target day (D-6, D-13) and features from day D up to 08:00 ET (feature set `v2`).
- **Why:** the original weekly lags were aligned to the origin day, so they fell on a different weekday from the target. This was noticed after the first test results. v2 was chosen on the development period only. The test period was then run once for v1 and v2, with no further tuning.

### Frozen ISO-NE copy (2026-12-09)
- **What:** each morning from 08:30 ET, the tick saves ISO-NE's forecast for the day to `forecasts/isone/{D}.parquet` and never overwrites it. If no complete copy exists by 17:00 ET, the day is logged as "no benchmark".
- **Why:** EIA's archive of ISO-NE's forecast is sometimes revised after publication. The live comparison needs the version that existed before the day began.

### Tick design (2026-12-09)
- **What:** a single idempotent job runs every 30 minutes, and every 10 minutes during the 09:00–10:00 ET forecast window. It does only what is due: ingest, retrain, capture, forecast, score. The trigger is cron-job.org calling `workflow_dispatch`. GitHub's own schedule is kept as a backup.
- **Why:** GitHub's `schedule:` trigger is unreliable. It fired about 2 % of the expected times in production and 11–21 % in the test spike. Because each tick is idempotent, a missed or repeated trigger does no harm. A concurrency group prevents two ticks from running at once.

### One raw API snapshot per day (2026-12-08)
- **What:** only the first tick of each operating day saves its raw pull: the trailing 45 days, byte for byte. Later ticks pull 2 days and update the clean table without saving raw pages.
- **Why:** this keeps the repo small, but each day still has one auditable raw record. The 45-day window covers EIA's late revisions.

### Monthly partitions (2026-12-09)
- **What:** the clean table is stored as `data/clean/hourly/YYYY-MM.parquet` and `data/clean/revisions/YYYY-MM.parquet`.
- **Why:** a tick rewrites only the months it changed, so each commit adds a small file instead of a full copy of the table.

### Weather inputs: design (2026-12-15)
- **What:** a second LightGBM, `lightgbm_wx`, adds weather from Open-Meteo, using GFS only. It is trained on ERA5 observed weather (2019+). In the backtest on 2024-01-20 onward and in live operation, every weather input comes from the Previous Runs API's `previous_day2` series. The monthly retrain uses ERA5 only up to `ERA5_AVAILABILITY_LAG` (7 days) before the retrain date.
- **Feature set v1:** temperature and humidity groups only. Cloud, solar and wind are stored but not used.
- **Points and weights:** one point per load zone, weighted by fixed monthly zone shares from the 2019–2021 EIA-930 subregion data.
- **Live models:** demand-only `lightgbm` stays live, and both models are always shown.
- **Why:**
  - `previous_dayN` comes from the run started 24·N h before the valid hour (`analysis/weather_probe/`). At the 10:00 ET origin, `previous_day1` would leak for 17–23 of 24 target hours. `previous_day2` is safe for every hour, including on DST days.
  - The Forecast API's freshest run has no history before 2026-04, so it can't be backtested. It is saved for later analysis only.
  - Every weather value carries an `available_utc`, and `forecast_task.weather_available()` drops anything that was not available at the origin.
- **Plan:** `docs/WEATHER_PLAN.md`.

### Weather stage 2 choices (2026-12-17)
- **ERA5 from 2015-06-01:** `lightgbm_wx` trains on the same origins as the live v2 model. With ERA5 from 2018-12 only, the early-2019 dev models would have had a few weeks of training rows, so the comparison would have measured training length, not weather.
- **Heat index below about 80 °F equals the air temperature:** NOAA's heat index is not defined there, and NOAA's simple formula gives values up to about 1.6 °C below the air temperature.
- **Clean weather table is wide:** one column per variable, with the same keys and timestamps as before.
- **Live weather step is built but off:** `WEATHER_LIVE_ENABLED = False`. When it's on and no complete `previous_day2` exists by 09:40 ET, `lightgbm_wx` gets no forecast, and the day counts as missed (`no_weather`).
- **Test period stays locked:** the weather backtest cannot compute test-period targets while `WEATHER_TEST_PERIOD_LOCKED` is True.
