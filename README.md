# isone-demand-forecast

Day-ahead hourly electricity demand forecasts for ISO New England, using past demand only.
This is a research project, not an operational forecast.

## Problem

Each day D, before 10:00 Eastern, the job forecasts every hour of the next operating day, D+1.
That is 24 hours on most days, 23 on the spring clock change and 25 on the fall one.

The forecast may use demand only for hours ending at or before 08:00 ET on D.
That allows for a 2-hour publication delay.

Each forecast is scored against actual demand.
It is compared with a seasonal naive baseline and with ISO-NE's own day-ahead forecast.

## Data sources

All data is public and comes from the U.S. Energy Information Administration (EIA).

- **EIA-930 Hourly Electric Grid Monitor**, respondent `ISNE` (ISO New England).
  Source: U.S. Energy Information Administration, Form EIA-930.
- **Bulk six-month BALANCE files** (from July 2015): `https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/`.
- **EIA API v2**, `electricity/rto/region-data`, series D (demand) and DF (ISO-NE's day-ahead forecast).
  An API key is required. It is read from the `EIA_API_KEY` environment variable or from `.env`.

The target is EIA's adjusted demand. It equals reported demand except for 8 hours that EIA imputed.
Those hours are flagged and never scored.

## Method

- **Task.** Origin 10:00 ET on D. Data cutoff: the hour ending 08:00 ET on D. Target: every hour of D+1.
  Every model gets the same truncated series (`src/forecast_task.py`), so none of them can see later data.
  Tests check this for every model and every feature.
- **Models.**
  - Seasonal naive: the same local hour 7 days before the target.
  - MSTL: daily and weekly seasonality, fitted on the last 8 weeks.
  - LightGBM: one global model on lagged demand and calendar features, retrained on the 1st of each month.
- **Backtest.** One origin per day from 2019-01-01.
  Development period: targets 2019-01-02 to 2021-12-31, used for every choice.
  Test period: targets from 2022-01-01, reported only.
  Imputed hours are excluded. Every model is scored on the same hours.
- **Live.** A tick job runs on GitHub Actions every 30 minutes, and more often in the forecast window.
  It pulls new data, retrains monthly, saves a frozen copy of ISO-NE's forecast, forecasts tomorrow, and scores finished days.
  Every forecast is committed to git before its day starts and is never overwritten.
  The git history is therefore a public record of what was predicted, and when.

The reasons behind these choices are in [docs/DECISIONS.md](docs/DECISIONS.md).

## Backtest results

Test period: targets 2022-01-01 to 2026-12-04 (1,799 days, 43,171 hours).

| Model | MAPE % | MAE MWh | Daily peak error MWh | Skill vs naive (MAE) |
|---|---:|---:|---:|---:|
| ISO-NE (archived, may have been revised) | 2.64 | 323 | 218 | 77.0 % |
| LightGBM (live model, v2 features) | 7.17 | 937 | 936 | 33.4 % |
| LightGBM, original features (v1) | 7.29 | 952 | 938 | 32.3 % |
| MSTL | 8.04 | 1,056 | 1,131 | 24.9 % |
| Seasonal naive | 10.58 | 1,406 | 1,396 | 0 |

| Test MAPE % by season | Winter | Spring | Summer | Fall |
|---|---:|---:|---:|---:|
| LightGBM (live model) | 6.02 | 7.26 | 9.20 | 6.10 |
| MSTL | 6.61 | 8.05 | 10.10 | 7.26 |
| Seasonal naive | 8.91 | 9.58 | 14.86 | 8.83 |
| ISO-NE (archived) | 2.17 | 2.89 | 2.81 | 2.64 |

![Test-period MAPE by season](docs/figures/mape_by_season.png)

![Forecasts vs actual for the week of 2025-06-23](docs/figures/sample_week.png)

Full results, by year and by season, are in `data/backtest/metrics.json`.

## Live status

- Live operation began 2026-12-12 (first on-time forecast: 2026-12-13).
- Forecasts for 2026-12-10 to 2026-12-12 were made after the 10:00 ET deadline during scheduler setup. They are marked `late` and excluded from scoring.

On-time scored days so far (from `scores/daily.parquet`; a day is scored once all its demand is published and 24 h have passed since it ended):

| Operating day | LightGBM MAPE % | Naive MAPE % | ISO-NE (frozen copy) MAPE % | Hours scored | Imputed hours skipped | Flags |
|---|---:|---:|---:|---:|---:|---|
| 2026-12-13 | 4.20 | 5.97 | 3.04 | 24 | 0 | none (`late`, `reduced_inputs`, `no_benchmark` all false) |

- Latest forecasts: `forecasts/live/`. Scores: `scores/daily.parquet`. Last tick: `state/status.json`.

## Architecture

```mermaid
flowchart LR
  subgraph EIA["EIA-930"]
    API["API v2<br/>D + DF hourly"]
    BULK["six-month bulk CSVs"]
  end
  CRON["cron-job.org<br/>workflow_dispatch"] --> TICK
  GHS["GitHub schedule<br/>(backup)"] --> TICK
  subgraph GHA["GitHub Actions: tick.yml"]
    TICK["src/tick.py<br/>ingest → retrain → capture → forecast → score"]
  end
  API --> TICK
  BULK -.->|one-time backfill<br/>src/ingest.py| RAW
  TICK --> RAW["data/raw/api<br/>1 snapshot per day"]
  TICK --> CLEAN["data/clean<br/>hourly + revisions<br/>monthly partitions"]
  TICK --> MODELS["models/<br/>lightgbm_YYYY-MM.txt"]
  TICK --> LIVE["forecasts/live/{D+1}"]
  TICK --> ISO["forecasts/isone/{D}<br/>frozen ISO-NE copy"]
  TICK --> SCORES["scores/daily.parquet"]
  TICK -->|git commit + push| REPO[("this repo")]
  REPO --> APP["Streamlit app.py"]
```

## Reproduce

Requires Python 3.12. On macOS, LightGBM also needs `brew install libomp`.
Times are wall-clock times on an Apple Silicon laptop, except the tick (GitHub Actions).

```bash
uv venv -p 3.12 .venv
uv pip install -p .venv -r requirements-dev.txt    # pipeline + app + tests; requirements.txt alone for production
echo 'EIA_API_KEY=your-key' > .env                 # gitignored

.venv/bin/python -m pytest -q                      # all tests: ~1.5 min. Incl. backtest reproduction: LightGBM and naive byte-identical on macOS and Linux, MSTL within 1e-9 relative
.venv/bin/ruff check . && .venv/bin/ruff format --check .   # lint: ~1 s
.venv/bin/python -m src.quality                    # data/clean/quality.json: ~2 s
.venv/bin/python -m src.backtest                   # data/backtest/*: ~16 min (944 s)
.venv/bin/python -m src.figures                    # docs/figures/*.png from the backtest: ~2 s
.venv/bin/python -m src.tick --no-git              # one live tick against the EIA API: ~40–70 s on Actions
.venv/bin/streamlit run app.py                     # dashboard
```

Rebuilding the data from scratch is possible but should not be needed: the committed data is the record.
`python -m src.ingest bulk` re-downloads the bulk files. **Warning: overwrites the live data table; don't run on main.**
`python -m src.clean --force` rebuilds `data/clean/` from `data/raw/`. **Warning: overwrites the live data table; don't run on main.**
It would drop revisions that ticks saw between daily snapshots, so it refuses to run without `--force`.

## Limitations

- **No weather data.** This is the main limitation.
  LightGBM is about 4.5 MAPE points behind ISO-NE overall, and about 6.4 points behind in summer, when air-conditioning load follows temperature.
- **ISO-NE's archived forecast can be revised.** EIA sometimes overwrites it after publication.
  The backtest compares against this possibly revised archive. The live scoreboard uses the frozen morning copy.
- **An unexplained ISO-NE bias.** ISO-NE's forecast runs about 205 MWh below EIA demand on average, and about 650 MWh below at 02:00–05:00.
  Pumped-storage load could not be tested, because EIA never reports ISNE pumped storage as negative (`analysis/`).
- **Late data.** If demand through 08:00 ET is still missing at 09:40 ET, the forecast uses what is available and is flagged `reduced_inputs`.
  Forecasts made at 10:00 ET or later are flagged `late` and not scored.
- **The LightGBM features were changed after the first test results were seen.** See [docs/DECISIONS.md](docs/DECISIONS.md).
- **This is a research project, not an operational forecast.**

## Project structure

```
src/
  config.py          all settings: deadlines, data delay, paths, model parameters
  forecast_task.py   the task: origin, cutoff, target hours, the available data
  ingest.py          EIA bulk and API downloads (raw bytes, all-or-nothing)
  clean.py           replays raw sources into the clean table and revision log
  quality.py         data-quality report
  models.py          seasonal naive, MSTL, LightGBM
  backtest.py        daily-origin backtest and metrics
  figures.py         README figures
  tick.py            the live job
app.py               Streamlit dashboard (reads committed files only)
analysis/            one-off checks, not used by src/
tests/               unit, leakage, tick and backtest-reproduction tests
data/raw/            bulk extracts and daily API snapshots, byte for byte
data/clean/          hourly table and revision log, monthly partitions
data/backtest/       backtest forecasts and metrics
forecasts/           live forecasts and frozen ISO-NE copies
models/              monthly LightGBM models and manifest
scores/, state/      live scores and tick status
docs/                decisions log and figures
.github/workflows/   tick and tests
```

## License

MIT. See [LICENSE](LICENSE).
