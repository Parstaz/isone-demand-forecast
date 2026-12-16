# Weather spike (temporary)

This lives only on branch `weather-spike` and is logging only. It must never be merged.

**Purpose:** measure what Open-Meteo actually serves at the live forecast time, 09:40 ET:
- which GFS and ECMWF run the Forecast API returns;
- when each run became available (from `meta.json`);
- whether the run changes while we fetch;
- what `previous_day2` returns;
- any HTTP errors or rate-limit responses.

The measured delays feed `tests/fixtures/weather_availability.json` on branch `weather` (test W8). See `docs/WEATHER_PLAN.md` §6.5 on that branch.

## What one run does
`spike/log_weather.py` saves raw responses, gzipped, to `spike/logs/<ET date>/<HHMM>_*.json.gz`:
- `meta.json` for `ncep_gfs013`, `ncep_gfs025` and `ecmwf_ifs025`, read before and after the forecast calls;
- the Forecast API response for `gfs_global` and for `ecmwf_ifs025`;
- the Previous Runs API response for `gfs_global` `previous_day2`.

Each run also adds one summary line to `spike/logs/log.jsonl`. It costs 24 API calls (measured).

## Triggering
GitHub runs `schedule:` only from the default branch, so the workflow can't schedule itself here.
An external cron must call:

```
POST https://api.github.com/repos/<owner>/<repo>/actions/workflows/weather-spike.yml/dispatches
{"ref": "weather-spike"}
```

Set it for 09:40 America/New_York every day, for one week, using the same kind of token as the tick job's cron-job.org entry.
The workflow also runs once whenever `spike/log_weather.py` or the workflow file changes on this branch.

## Ending the spike
1. Delete the cron job.
2. Copy the measured delays into the W8 fixture on `weather`.
3. Delete the branch.
