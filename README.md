# isone-demand-forecast

Day-ahead hourly electricity demand forecasting for ISO New England (EIA-930 respondent `ISNE`), using only past demand.
Each day D, before 10:00 ET, forecast every hour of D+1 (Eastern time). Each forecast is later scored against actual demand and against ISO-NE's own day-ahead forecast.

**Status: Day 1, data only.** There are no models, app or workflows yet.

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
.venv/bin/python -m src.ingest api-history   # full-history API D (for the target check only)
.venv/bin/python -m src.quality target       # -> data/clean/target_check.json
.venv/bin/python -m pytest
```

## Data
- `data/raw/` holds the source bytes, unchanged. Bulk extracts keep the source file's header line and its ISNE lines verbatim, and `manifest.jsonl` records each one's source file, Last-Modified time and sha256. API pages are saved byte for byte as gzip.
- `data/clean/hourly.parquet` has one row per hour. `period_utc` is hour-ending UTC, as EIA gives it. `period_local` is America/New_York. `operating_date` is the local date of (period_utc − 1 h). Value columns are `demand_mwh` and `isone_forecast_archived_mwh`. The forecast column holds EIA's DF as archived; ISO-NE can revise it after first publication. Each row also has `source`, `first_seen` and `last_updated`. API values override bulk values.
- `data/clean/revisions.parquet` records every value that a later pull changed, filled or dropped. Nothing is overwritten silently.
