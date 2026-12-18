"""Live weather steps for the tick (docs/WEATHER_PLAN.md §6). Used only when config.WEATHER_LIVE_ENABLED is True.

- step_freshest: every tick, read meta.json for GFS and ECMWF; when a run is newer than the last one saved, fetch
  the Forecast API once, re-read meta.json, and save the raw bytes if the run did not change meanwhile. Logged only;
  no model reads these files.
- step_pd2: from FORECAST_FROM on day D until tomorrow's forecast exists, fetch previous_day2 (gfs_global, 8 points)
  once. A pull counts only if every point has every v1 variable for every hour the features need; then the raw
  bytes are frozen (exclusive create) and never refetched. Failures write nothing and are logged.
- pd2_rows / log_no_weather: used by tick.step_forecast. Without a complete pull by REDUCED_INPUTS_FROM (or once
  late), the forecast is made without lightgbm_wx and the day is logged in state/no_weather.jsonl; scoring then
  records lightgbm_wx as a missed forecast.
- step_retrain_wx: first tick of a month, top up ERA5 (same raw/manifest rules), rebuild the clean table and train
  lightgbm_wx on ERA5 up to its availability cut. Saved as models/lightgbm_wx_YYYY-MM.txt with a manifest line.
"""

from __future__ import annotations

import datetime as dt
import gzip
import hashlib
import json
import sys

import pandas as pd

from . import forecast_task as task
from . import weather as W
from . import zone_weights
from .config import (
    ERA5,
    FORECAST_FROM,
    FORECAST_URL,
    FORECASTS_DIR,
    FRESHEST_MODELS,
    LGB_FIRST_ORIGIN_OFFSET,
    LGB_PARAMS,
    META_URL,
    MODELS_DIR,
    PD2,
    PREVIOUS_RUNS_URL,
    STATE_DIR,
    WEATHER_BACKFILL_DIR,
    WEATHER_CLEAN_DIR,
    WEATHER_LIVE_DIR,
    WEATHER_POINTS,
    WEATHER_V1_VARS,
    WEATHER_VARS,
    WX_MODEL,
)
from .weather_features import LightGBMWxModel, LoadedLightGBMWx, needed_hours

LAT = ",".join(str(p[0]) for p in WEATHER_POINTS.values())
LON = ",".join(str(p[1]) for p in WEATHER_POINTS.values())


def _limiter(c) -> W.RateLimiter:
    return W.RateLimiter(sleep=c.wx_sleep)


def _get(c, url, params, cost, retries=1):
    return W.fetch(url, params, cost, _limiter(c), get=c.wx_get, retries=retries)


def _append(path, entry) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as fh:
        fh.write(json.dumps(entry, default=str) + "\n")


def _save(c, body: bytes, path, info: dict) -> None:
    W.write_raw(body, path, c.p(WEATHER_LIVE_DIR, "manifest.jsonl"), info)
    c.changed += [path, c.p(WEATHER_LIVE_DIR, "manifest.jsonl")]


def split_locations(body: bytes) -> list[bytes]:
    """A multi-location response is a JSON list in WEATHER_POINTS order; return one body per point."""
    d = json.loads(body)
    d = d if isinstance(d, list) else [d]
    if len(d) != len(WEATHER_POINTS):
        raise ValueError(f"expected {len(WEATHER_POINTS)} locations, got {len(d)}")
    return [json.dumps(x).encode() for x in d]


# --- freshest runs (logged only) -----------------------------------------------------------------------------


def run_init(c, meta_name: str) -> pd.Timestamp:
    body, _ = _get(c, META_URL.format(meta_name), None, 1.0)
    return pd.Timestamp(json.loads(body)["last_run_initialisation_time"], unit="s", tz="UTC")


def step_freshest(c) -> None:
    for model, meta in FRESHEST_MODELS.items():
        try:
            init = run_init(c, meta)
            path = c.p(WEATHER_LIVE_DIR, "freshest", model, f"{init:%Y-%m-%dT%HZ}.json.gz")
            if path.exists():
                continue
            params = {"latitude": LAT, "longitude": LON, "hourly": ",".join(WEATHER_VARS), "models": model}
            params |= {"timezone": "GMT", "start_date": str(c.today), "end_date": str(c.today + dt.timedelta(days=2))}
            body, info = _get(c, FORECAST_URL, params, W.estimated_cost(len(WEATHER_POINTS), len(WEATHER_VARS), 3))
            if run_init(c, meta) != init:
                print(f"weather: {model} run changed during fetch; retry next tick", file=sys.stderr)
                continue
            for b in split_locations(body):
                W.check_body(b, WEATHER_VARS)
            _save(c, body, path, info | {"kind": "freshest", "model": model, "run_init_utc": init.isoformat()})
            c.actions.append(f"weather: {model} run {init:%Y-%m-%d %HZ} saved")
        except (RuntimeError, ValueError, KeyError, OSError) as e:  # logging only: never stops the tick
            print(f"weather: freshest {model} failed: {e}"[:300], file=sys.stderr)


# --- previous_day2 for tomorrow's forecast ------------------------------------------------------------------


def pd2_path(c, D: dt.date):
    return c.p(WEATHER_LIVE_DIR, "pd2", f"{D}.json.gz")


def pd2_rows(c, D: dt.date) -> pd.DataFrame | None:
    """Clean rows parsed from the frozen previous_day2 pull for origin D, or None if there is none."""
    path = pd2_path(c, D)
    if not path.exists():
        return None
    bodies = split_locations(gzip.decompress(path.read_bytes()))
    return pd.concat(
        [W.parse(b, p, PD2, raw_file=path.name) for b, p in zip(bodies, WEATHER_POINTS)], ignore_index=True
    )


def step_pd2(c) -> None:
    D = c.today
    target = D + dt.timedelta(days=1)
    if c.now_et.time() < FORECAST_FROM or pd2_path(c, D).exists():
        return
    if c.p(FORECASTS_DIR, "live", f"{target}.parquet").exists():
        return
    names = [v + W.PD2_SUFFIX for v in WEATHER_VARS]
    params = {"latitude": LAT, "longitude": LON, "hourly": ",".join(names), "models": WX_MODEL, "timezone": "GMT"}
    params |= {"start_date": str(D - dt.timedelta(days=1)), "end_date": str(D + dt.timedelta(days=2))}
    try:
        body, info = _get(c, PREVIOUS_RUNS_URL, params, W.estimated_cost(len(WEATHER_POINTS), len(names), 4))
        rows = []
        for b, p in zip(split_locations(body), WEATHER_POINTS):
            W.check_body(b, names)
            rows.append(W.parse(b, p, PD2))
        df = pd.concat(rows, ignore_index=True)
        W.select(task.weather_available(df, D, [PD2]), PD2, needed_hours(task.target_periods(D)), WEATHER_V1_VARS)
    except (RuntimeError, ValueError, KeyError, OSError) as e:
        _append(
            c.p(STATE_DIR, "weather_errors.jsonl"),
            {"at_utc": c.now.isoformat(), "operating_date": str(D), "step": "pd2", "error": str(e)[:300]},
        )
        c.changed.append(c.p(STATE_DIR, "weather_errors.jsonl"))
        c.actions.append(f"weather: previous_day2 for {target} failed")
        return
    _save(c, body, pd2_path(c, D), info | {"kind": "pd2", "origin_date": str(D), "model": WX_MODEL})
    c.actions.append(f"weather: previous_day2 for {target} frozen {c.now_et:%H:%M} ET")


def log_no_weather(c, target: dt.date) -> None:
    _append(
        c.p(STATE_DIR, "no_weather.jsonl"),
        {"operating_date": str(target), "logged_at_utc": c.now.isoformat(), "reason": "no complete previous_day2"},
    )
    c.changed.append(c.p(STATE_DIR, "no_weather.jsonl"))
    c.actions.append(f"no weather: {target}")


def no_weather_days(c) -> set[str]:
    p = c.p(STATE_DIR, "no_weather.jsonl")
    return {json.loads(x)["operating_date"] for x in p.read_text().splitlines()} if p.exists() else set()


# --- monthly retrain ---------------------------------------------------------------------------------------


def wx_model_path(c, month_start: dt.date):
    return c.p(MODELS_DIR, f"lightgbm_wx_{month_start:%Y-%m}.txt")


def weights(c) -> dict:
    return zone_weights.load(c.p(WEATHER_CLEAN_DIR, "zone_weights.json"))


def live_model(c, D: dt.date) -> LoadedLightGBMWx | None:
    path = wx_model_path(c, D.replace(day=1))
    return LoadedLightGBMWx(path, weights(c)) if path.exists() else None


def step_retrain_wx(c, h: pd.DataFrame) -> None:
    R = c.today.replace(day=1)
    path = wx_model_path(c, R)
    if path.exists():
        return
    raw, clean = c.p(WEATHER_BACKFILL_DIR), c.p(WEATHER_CLEAN_DIR)
    era5_ends = [dt.date.fromisoformat(e["params"]["end_date"]) for e in W.read_manifest(raw) if e["source"] == ERA5]
    start = max(era5_ends) + dt.timedelta(days=1) if era5_ends else None
    try:
        new = W.backfill(ERA5, c.today, root=raw, get=c.wx_get, limiter=_limiter(c), start=start)
    except (RuntimeError, ValueError, OSError) as e:
        print(f"weather: ERA5 top-up failed, retrain later: {e}"[:300], file=sys.stderr)
        return
    c.changed += new + ([raw / "manifest.jsonl"] if new else [])
    c.changed += W.build_clean(raw, clean)
    era5 = W.read_clean([ERA5], clean)
    s = h.set_index("period_utc")
    first_origin = min(h.operating_date) + LGB_FIRST_ORIGIN_OFFSET
    m = LightGBMWxModel(s.demand_mwh, s.is_imputed, era5, weights(c), first_origin=first_origin, rounds=c.lgb_rounds)
    b = m.train(R)
    text = b.model_to_string().encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "xb") as fh:
        fh.write(text)
    entry = {
        "file": path.name,
        "sha256": hashlib.sha256(text).hexdigest(),
        "retrain_date": str(R),
        "trained_at_utc": c.now.isoformat(),
        "training_weather": f"ERA5, available_utc <= {m.train_cutoff(R).isoformat()}",
        "inference_weather": PD2,
        "origins_skipped_missing_era5": m.skipped[R],
        "features": m.cols,
        "params": LGB_PARAMS,
        "rounds": c.lgb_rounds,
        "git_sha": c.git_sha,
    }
    _append(c.p(MODELS_DIR, "manifest.jsonl"), entry)
    c.changed += [path, c.p(MODELS_DIR, "manifest.jsonl")]
    c.actions.append(f"retrain: lightgbm_wx {R:%Y-%m}")
