# isone-demand-forecast

Day-ahead hourly electricity demand forecasting for ISO New England (EIA-930 respondent `ISNE`), using past demand only.
**A research project, not an operational forecast.**

## Problem
Every day D, before 10:00 Eastern, forecast each hour of the next operating day D+1. That is 24 hours normally, 23 on the spring clock change and 25 on the fall one.

Each forecast is then scored against actual demand. It is compared with a seasonal naive baseline, and with ISO-NE's own day-ahead forecast as captured that morning.

The forecast may use demand only for hours ending at or before 08:00 ET on D. That assumes a 2-hour publication delay, which is deliberately conservative.

## Architecture
```mermaid
flowchart LR
  subgraph EIA["EIA-930"]
    API["API v2<br/>D + DF hourly"]
    BULK["six-month bulk CSVs"]
  end
  CRON["cron-job.org<br/>every 10 min 09:00–09:50 ET<br/>every 30 min otherwise"] -->|workflow_dispatch| TICK
  GHS["GitHub schedule<br/>(backup, every 30 min)"] --> TICK
  subgraph GHA["GitHub Actions: tick.yml"]
    TICK["src/tick.py<br/>ingest → retrain → capture → forecast → score"]
  end
  API --> TICK
  BULK -.->|one-time backfill<br/>src/ingest.py| RAW
  TICK --> RAW["data/raw/api<br/>1 snapshot / day"]
  TICK --> CLEAN["data/clean<br/>hourly + revisions<br/>(monthly partitions)"]
  TICK --> MODELS["models/<br/>lightgbm_YYYY-MM.txt + hash"]
  TICK --> LIVE["forecasts/live/{D+1}"]
  TICK --> ISO["forecasts/isone/{D}<br/>frozen ISO-NE copy"]
  TICK --> SCORES["scores/daily.parquet"]
  TICK -->|git commit + push| REPO[("this repo")]
  REPO --> APP["Streamlit app.py<br/>reads small files only"]
```

## Data layers
| Layer | Location | Rule |
|---|---|---|
| Raw | `data/raw/bulk/` | ISNE lines copied verbatim from each EIA-930 six-month BALANCE file. `manifest.jsonl` records the source file, Last-Modified time and sha256. A new extract is written only when the content changes. |
| Raw | `data/raw/api/` | **Only one API snapshot per operating day**: the trailing 45-day re-pull made by that day's first tick. Pages are saved byte for byte (gzip). An incomplete pull writes nothing. |
| One-off | `data/raw/api_target_check/`, `oneoff/` | A full-history API pull used once (2026-12-05) to choose the target, plus the pumped-storage check. **Nothing in `src/` reads them**, and a test enforces that. |
| Clean | `data/clean/hourly/YYYY-MM.parquet` | One row per hour; see the column details below. API values override bulk values. Split by operating month so a tick rewrites only small files. |
| Clean | `data/clean/revisions/YYYY-MM.parquet` | Every change, fill or drop of an existing value, with its old and new value and the pull time. Nothing is overwritten silently. |
| Live | `forecasts/live/{D+1}.parquet` | Our forecasts (LightGBM and seasonal naive) for every hour of D+1. Each file records when it was made, what data it used, its flags, the git SHA and the model hash. **Never overwritten.** |
| Live | `forecasts/isone/{D}.parquet` | ISO-NE's forecast for D, frozen the first time EIA has all of D's hours (from 08:30 ET). **Never overwritten.** |
| Live | `scores/daily.parquet` | One row per (day, model): MAPE, MAE, peak error and flags. Appended only; a day is never rescored. |
| Models | `models/lightgbm_YYYY-MM.txt` | Retrained on the first tick of each month on all data before the 1st. Old models are kept, and `manifest.jsonl` records each one's hash and settings. |

**Columns of `data/clean/hourly/`:**
- `period_utc`: the hour, in UTC, labelled by when it ends (as EIA gives it).
- `period_local`: the same instant in America/New_York.
- `operating_date`: the local date of (`period_utc` − 1 h).
- `demand_mwh`: the target. This is EIA's adjusted demand, which is identical to the API's D.
- `is_imputed`: True for the 8 hours where EIA estimated demand. They may be used as model inputs but are never scored.
- `isone_forecast_archived_mwh`: EIA's archive of ISO-NE's forecast (DF). It can be revised after publication.
- `source`, `first_seen`, `last_updated`: where each row came from and when it was first and last changed.

After go-live, the partitioned clean table is the record. `python -m src.clean` rebuilds it from raw only with `--force`, because a rebuild would lose the revisions seen between daily snapshots.

## The tick, and why it works this way
`src/tick.py` is a single idempotent job. Each run does only what is due, in Eastern time:
1. **Ingest.** Pull the last 2 days of D and DF and update the clean table and revision log. The first tick of an operating day does the 45-day re-pull instead and saves it as the day's raw snapshot.
2. **Retrain.** On the first tick of a month, train LightGBM on all data before the 1st, with the same settings and features as the backtest.
3. **Capture ISO-NE.** From 08:30, once EIA has every DF hour for today, freeze a copy. If there is no capture by 17:00, the day is logged as "no benchmark".
4. **Forecast tomorrow.** From 09:00, if no forecast for D+1 exists:
   - If demand through 08:00 is published, forecast with it.
   - Otherwise wait until 09:40, then forecast with the latest data and set `reduced_inputs=True`.
   - Any forecast made at 10:00 or later is marked `late=True` and is never scored.
5. **Score.** A day is scored once all its actual demand is published and 24 hours have passed since it ended. On-time LightGBM and naive forecasts and the frozen ISO-NE copy are scored; imputed hours are skipped.
6. **Commit and push** any changed files, for example "forecast: 2026-12-12 made 09:12 ET". It pulls with rebase first and retries once on a conflict.

Running the tick again with nothing new changes no file; a test checks this.

**Why an external trigger:** while testing, GitHub's own `schedule:` trigger fired only **11–21 %** of the expected times, with gaps of up to 10.7 h. So the tick is triggered every 10 minutes through the 09:00–10:00 forecast window, and every 30 minutes otherwise, by cron-job.org calling the `workflow_dispatch` API. GitHub's schedule stays as a backup. A concurrency group makes sure two ticks never run at once.

## Pre-registration via git history
- Every live forecast is committed and pushed before the day it forecasts begins. It carries its creation time, the data it used, the git SHA and the model's sha256.
- Forecast and capture files are created with exclusive-create and are never rewritten.
- The repository history is therefore an auditable record of what was predicted and when. `git log -- forecasts/live/2026-12-12.parquet` shows exactly one commit.

## Results (backtest)
- **Origins:** daily, from 2019-01-01 to 2026-12-03.
- **Development period** (targets 2019–2021): used for every choice.
- **Test period** (targets 2022-01-01 to 2026-12-04): reported only. Imputed hours are excluded.

| Test period | MAPE % | MAE MWh | Daily peak error MWh | Skill vs naive (MAE) |
|---|---:|---:|---:|---:|
| ISO-NE (archived, may have been revised) | 2.64 | 323 | 218 | 77.0 % |
| **LightGBM (live model, v2 features)** | **7.17** | **937** | **936** | **33.4 %** |
| LightGBM, original features (v1) | 7.29 | 952 | 938 | 32.3 % |
| MSTL | 8.04 | 1,056 | 1,131 | 24.9 % |
| Seasonal naive | 10.58 | 1,406 | 1,396 | 0 |

LightGBM's MAPE by season: winter 6.0 %, spring 7.3 %, summer 9.2 % and fall 6.1 %. ISO-NE is at 2.2–2.9 % in every season. Full tables are in `data/backtest/metrics.json`, and the app shows them.

**Note on the LightGBM features:** the feature set was changed *after* the first test results had been seen.
- The original spec aligned the weekly lags to the origin day D (D-7, D-14), which falls on a different weekday from the target day D+1.
- The fix adds lags aligned to the target day (D-6, D-13) and partial-day features from D up to 08:00 ET (`v2` in `src/models.py`).
- v2 was chosen by comparing it with the old set on the development period only.
- The test period was then run once for both sets, with no further tuning.

## Limitations
- **Demand only, no weather.** This is the dominant limitation. LightGBM is about 4.5 MAPE points behind ISO-NE overall, and about 6.4 points behind in summer.
- **ISO-NE's archived forecast can be revised.** EIA's archive is sometimes overwritten after publication, on the evening of the operating day. Backtest comparisons with ISO-NE therefore use a possibly revised forecast. The live scoreboard uses the frozen morning copy.
- **An unexplained ISO-NE bias.** ISO-NE's forecast runs below EIA's demand by about 205 MWh on average, and by about 650 MWh at 02:00–05:00. Pumped-storage pumping load could not be tested, because EIA never reports ISNE pumped storage as negative (`oneoff/pumped_storage_check.py`).
- **Two clocks.** EIA publishes with a delay of about an hour; the task assumes 2 hours. When even that is missing, the forecast is flagged `reduced_inputs`.
- **A research project, not an operational forecast.**

## Run locally
```bash
uv venv -p 3.12 .venv && uv pip install -p .venv -r requirements.txt   # macOS also needs: brew install libomp
echo 'EIA_API_KEY=...' > .env                 # gitignored; in Actions the key is the secret EIA_API_KEY
.venv/bin/python -m pytest -q                 # all tests
.venv/bin/python -m src.tick --no-git         # one tick against the real EIA API, without committing
.venv/bin/streamlit run app.py                # the dashboard
# history / research
.venv/bin/python -m src.ingest bulk           # re-extract ISNE rows from the bulk files
.venv/bin/python -m src.quality               # data/clean/quality.json
.venv/bin/python -m src.backtest              # data/backtest/* (about 16 min)
```
