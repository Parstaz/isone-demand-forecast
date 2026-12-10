# isone-demand-forecast

Day-ahead hourly electricity demand forecasting for ISO New England (EIA-930 respondent `ISNE`), using only past demand.
Each day D, before 10:00 ET, forecast every hour of D+1 (Eastern time). Each forecast is later scored against actual demand and against ISO-NE's own day-ahead forecast.

**Status: Day 2.** The data pipeline, models and backtest are in place. There are no workflows or app yet.

## Setup
```bash
uv venv -p 3.12 .venv && uv pip install -p .venv -r requirements.txt
echo 'EIA_API_KEY=...' > .env        # gitignored; in CI the key comes from the secret EIA_API_KEY
```

## Pipeline
```bash
.venv/bin/python -m src.ingest bulk          # ISNE rows from every EIA-930 six-month BALANCE file -> data/raw/bulk/
.venv/bin/python -m src.ingest api           # trailing 45 days of D + DF from the EIA API v2 -> data/raw/api/
.venv/bin/python -m src.clean                # -> data/clean/hourly.parquet, data/clean/revisions.parquet
.venv/bin/python -m src.quality              # -> data/clean/quality.json
.venv/bin/python -m src.backtest             # -> data/backtest/{forecasts.parquet, metrics.json, sample_week.png}
.venv/bin/python -m pytest
```

## Data
- `data/raw/` holds the source bytes, unchanged. Bulk extracts keep the source file's header line and its ISNE lines verbatim, and `manifest.jsonl` records each one's source file, Last-Modified time and sha256. API pages are saved byte for byte as gzip.
- **Raw retention rule:** `data/raw/api/` keeps **only one API snapshot per operating day**: the trailing 45-day re-pull. When a later pull is made on an operating day that already has a snapshot, the newer one replaces it. Bulk extracts are kept whenever their content changes.
- **`data/raw/api_target_check/` is a one-off check** (2026-12-05, full-history API D used to choose the demand target). Nothing in the pipeline (`src/`) reads it, and a test enforces that. The code and its result are in `oneoff/`.
- `data/clean/hourly.parquet` has one row per hour. `period_utc` is hour-ending UTC, as EIA gives it. `period_local` is America/New_York. `operating_date` is the local date of (period_utc − 1 h). Value columns are `demand_mwh`, the target, and `isone_forecast_archived_mwh`. `demand_mwh` is EIA's adjusted demand: it is identical to the API's D, and equal to reported demand except for the 8 hours where EIA imputed it. Those hours have `is_imputed = True`; they may be used as model inputs but are never scored. The forecast column holds EIA's DF as archived; ISO-NE can revise it after first publication. Each row also has `source`, `first_seen` and `last_updated`. API values override bulk values.
- `data/clean/revisions.parquet` records every value that a later pull changed, filled or dropped. Nothing is overwritten silently.

## Forecast task (`src/forecast_task.py`)
- **Origin:** 10:00 America/New_York on day D.
- **Target:** every hour of operating day D+1 in local time (23, 24 or 25 hours).
- **Available data:** demand for hours ending at or before 08:00 ET on D (a 2-hour delay, chosen to be conservative).
- **Leakage test:** `tests/test_forecast_task.py` changes, blanks or deletes every value after the cutoff and asserts that every model's forecast is unchanged.
- **Models:** seasonal naive (same local hour 7 days earlier), MSTL (daily and weekly seasonality, 8 weeks of data) and LightGBM (one global model, retrained monthly on an expanding window).
- **Backtest:** daily origins from 2019-01-01. Development period: targets up to 2021-12-31. Test period: targets from 2022 onward, reported only.
- **Note on the LightGBM features (Day 2.5):** the feature set was changed *after* the first test results had been seen. The original spec aligned the weekly lags to the origin day D (D-7, D-14), which falls on a different weekday from the target day D+1. The fix adds lags aligned to the target day (D-6, D-13) and partial-day features from D up to the 08:00 ET cutoff (`v2` in `src/models.py`). v2 was chosen by comparing it with the old set on the development period (2019–2021) only. The test period was then run once for both sets, with no further tuning.
- `oneoff/` holds one-off checks (the target check and the pumped-storage check). Nothing in `src/` uses them.
