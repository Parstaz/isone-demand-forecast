from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import io
import json
import os
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import config
from . import forecast_task as task
from .clean import (
    Source,
    append_revisions,
    parse_api_bodies,
    read_hourly,
    replay,
    state_from_hourly,
    to_hourly,
    write_hourly,
)
from .config import (
    API_DIR,
    CAPTURE_FROM,
    CLEAN_DIR,
    FORECAST_FROM,
    FORECASTS_DIR,
    LATE_FROM,
    LGB_FEATURE_SET,
    LGB_FIRST_ORIGIN_OFFSET,
    LGB_PARAMS,
    LGB_ROUNDS,
    MODELS_DIR,
    NO_BENCHMARK_FROM,
    REDUCED_INPUTS_FROM,
    ROOT,
    SCORE_DELAY,
    SCORES_DIR,
    SNAPSHOT_DAYS,
    STATE_DIR,
    TICK_COMMIT_PATHS,
    TICK_PULL_DAYS,
    TZ,
    WEATHER_LIVE_ENABLED,
)
from .ingest import fetch_api, stamp, write_pages
from .models import FEATURE_SETS, LightGBMModel, SeasonalNaive, features


@dataclass
class Ctx:
    root: Path
    now: pd.Timestamp  # UTC
    fetch: Callable[[int, pd.Timestamp], list[bytes]]  # (days, now) -> raw page bodies
    git_sha: str = "unknown"
    lgb_rounds: int = LGB_ROUNDS
    weather_enabled: bool = WEATHER_LIVE_ENABLED  # live weather steps (src/tick_weather.py); off for now
    wx_get: Callable | None = None  # requests.get-like, for Open-Meteo; None = requests.get
    wx_sleep: Callable[[float], None] = time.sleep
    actions: list[str] = field(default_factory=list)
    changed: list[Path] = field(default_factory=list)

    def p(self, base: Path, *parts) -> Path:
        return self.root.joinpath(base.relative_to(config.ROOT), *parts)  # tests run with another root

    @property
    def now_et(self) -> pd.Timestamp:
        return self.now.tz_convert(TZ)

    @property
    def today(self) -> dt.date:
        return self.now_et.date()


def _sha256(path_or_bytes) -> str:
    b = path_or_bytes if isinstance(path_or_bytes, bytes) else Path(path_or_bytes).read_bytes()
    return hashlib.sha256(b).hexdigest()


def write_exclusive(df: pd.DataFrame, path: Path) -> None:
    """Write a parquet file; raises FileExistsError if it already exists."""
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "xb") as fh:
        fh.write(buf.getvalue())


def hhmm(ts: pd.Timestamp) -> str:
    """Eastern wall-clock time for log lines."""
    return ts.tz_convert(TZ).strftime("%H:%M ET")


def snapshot_dates(api_dir: Path) -> set[dt.date]:
    """Local dates that already have a raw API snapshot."""
    out = set()
    for p in api_dir.glob("isne_D-DF_*_p000.json.gz"):
        ts = pd.Timestamp(p.name.split("_")[2])
        out.add((ts.tz_localize("UTC") if ts.tzinfo is None else ts).tz_convert(TZ).date())
    return out


def step_ingest(c: Ctx) -> pd.DataFrame:
    """Pull recent D and DF into the clean table; the day's first tick also saves a raw snapshot."""
    api_dir = c.p(API_DIR)
    first_of_day = c.today not in snapshot_dates(api_dir)
    days = SNAPSHOT_DAYS if first_of_day else TICK_PULL_DAYS
    bodies = c.fetch(days, c.now)
    name = f"isne_D-DF_{stamp(c.now.to_pydatetime())}"
    if first_of_day:
        c.changed += write_pages(bodies, api_dir, name)
        c.actions.append(f"ingest: {c.today} {SNAPSHOT_DAYS}-day snapshot")
    h = read_hourly(c.p(CLEAN_DIR))
    state = state_from_hourly(h)
    new_state, rev = replay(
        [Source("api", name if first_of_day else f"tick_{name}", c.now, parse_api_bodies(bodies, name))], state
    )
    new_h = to_hourly(new_state)
    files = write_hourly(new_h, c.p(CLEAN_DIR)) + append_revisions(rev, c.p(CLEAN_DIR))
    if files:
        c.changed += files
        added = len(new_state) - len(state)
        n_rev = len(rev)
        if not first_of_day:
            c.actions.append(f"ingest: +{added} hours, {n_rev} value updates")
        else:
            c.actions[-1] += f" (+{added} hours, {n_rev} value updates)"
    return new_h


class LiveLightGBM:
    name = "lightgbm"

    def __init__(self, path: Path):
        self.path = path
        self.booster = lgb.Booster(model_file=str(path))
        self.sha256 = _sha256(path)
        self.cols = list(self.booster.feature_name())

    def predict(self, avail, D, targets):
        return self.booster.predict(features(avail, D, targets)[self.cols].to_numpy(dtype=float))


def model_path(c: Ctx, month_start: dt.date) -> Path:
    """Saved LightGBM model for the month starting `month_start`."""
    return c.p(MODELS_DIR, f"lightgbm_{month_start:%Y-%m}.txt")


def step_retrain(c: Ctx, h: pd.DataFrame) -> None:
    """Train and save this month's model if it does not exist yet."""
    R = c.today.replace(day=1)
    path = model_path(c, R)
    if path.exists():
        return
    s = h.set_index("period_utc")
    first_origin = min(h.operating_date) + LGB_FIRST_ORIGIN_OFFSET  # = backtest's on real data
    m = LightGBMModel(
        s.demand_mwh, s.is_imputed, first_origin=first_origin, rounds=c.lgb_rounds, feature_set=LGB_FEATURE_SET
    )
    b = m.train(R)
    text = b.model_to_string().encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "xb") as fh:
        fh.write(text)
    manifest = c.p(MODELS_DIR, "manifest.jsonl")
    entry = {
        "file": path.name,
        "sha256": _sha256(text),
        "retrain_date": str(R),
        "trained_at_utc": c.now.isoformat(),
        "trained_on": f"origins {first_origin}..{R - dt.timedelta(days=2)} (target days before {R})",
        "feature_set": LGB_FEATURE_SET,
        "features": FEATURE_SETS[LGB_FEATURE_SET],
        "params": LGB_PARAMS,
        "rounds": c.lgb_rounds,
        "git_sha": c.git_sha,
    }
    with open(manifest, "a") as fh:
        fh.write(json.dumps(entry) + "\n")
    c.changed += [path, manifest]
    c.actions.append(f"retrain: model {R:%Y-%m}")


def step_capture(c: Ctx, h: pd.DataFrame) -> None:
    """Freeze today's ISO-NE forecast once complete, or log a day without one."""
    D, t = c.today, c.now_et.time()
    path = c.p(FORECASTS_DIR, "isone", f"{D}.parquet")
    if path.exists() or t < CAPTURE_FROM:
        return
    if t >= NO_BENCHMARK_FROM:
        log = c.p(STATE_DIR, "no_benchmark.jsonl")
        logged = {json.loads(x)["operating_date"] for x in log.read_text().splitlines()} if log.exists() else set()
        if str(D) not in logged:
            log.parent.mkdir(parents=True, exist_ok=True)
            with open(log, "a") as fh:
                fh.write(
                    json.dumps(
                        {
                            "operating_date": str(D),
                            "logged_at_utc": c.now.isoformat(),
                            "reason": f"no complete ISO-NE DF captured by {NO_BENCHMARK_FROM:%H:%M} ET",
                        }
                    )
                    + "\n"
                )
            c.changed.append(log)
            c.actions.append(f"no benchmark: {D}")
        return
    periods = task.operating_day_periods(D)
    df = h.set_index("period_utc").isone_forecast_archived_mwh.reindex(periods)
    if df.isna().any():
        return
    out = pd.DataFrame(
        {
            "operating_date": D,
            "period_utc": periods,
            "period_local": periods.tz_convert(TZ),
            "isone_forecast_mwh": df.to_numpy(),
            "captured_at_utc": c.now,
        }
    )
    write_exclusive(out, path)
    c.changed.append(path)
    c.actions.append(f"isone: {D} captured {hhmm(c.now)}")


def forecast_decision(now_utc: pd.Timestamp, data_through_cutoff: bool) -> tuple[bool, bool, bool]:
    """(make_forecast, reduced_inputs, late) for tomorrow's forecast, by Eastern wall-clock time."""
    t = now_utc.tz_convert(TZ).time()
    if t < FORECAST_FROM:
        return False, False, False
    late = t >= LATE_FROM
    if data_through_cutoff:
        return True, False, late
    if t >= REDUCED_INPUTS_FROM:
        return True, True, late
    return False, False, False


def step_forecast(c: Ctx, h: pd.DataFrame) -> None:
    """Forecast tomorrow once, if due."""
    D = c.today
    target = D + dt.timedelta(days=1)
    path = c.p(FORECASTS_DIR, "live", f"{target}.parquet")
    if path.exists():
        return
    series = h.set_index("period_utc").demand_mwh
    cut = task.cutoff(D)
    data_ok = bool(pd.notna(series.get(cut, np.nan)))
    go, reduced, late = forecast_decision(c.now, data_ok)
    wx_rows = None
    if go and c.weather_enabled:
        from . import tick_weather as tw

        wx_rows = tw.pd2_rows(c, D)
        if wx_rows is None and c.now_et.time() < REDUCED_INPUTS_FROM and not late:
            return  # wait for previous_day2 until the reduced-inputs time, like missing demand
    if not go:
        return
    avail = task.available(series, D).dropna()
    data_through = avail.index.max()
    mpath = model_path(c, D.replace(day=1))
    lgbm = LiveLightGBM(mpath)
    parts = []
    runs = [(SeasonalNaive(), "", ""), (lgbm, mpath.name, lgbm.sha256)]
    if c.weather_enabled:
        wx_model = tw.live_model(c, D)
        if wx_rows is not None and wx_model is not None:
            runs.append((wx_model, wx_model.path.name, _sha256(wx_model.path)))
        else:
            tw.log_no_weather(c, target)
    for model, file, sha in runs:
        f = task.forecast(model, series, D, weather=wx_rows) if c.weather_enabled else task.forecast(model, series, D)
        parts.append(
            pd.DataFrame(
                {
                    "model": model.name,
                    "target_date": target,
                    "origin_date": D,
                    "period_utc": f.index,
                    "period_local": f.index.tz_convert(TZ),
                    "forecast_mwh": f.to_numpy(),
                    "created_at_utc": c.now,
                    "data_through_utc": data_through,
                    "reduced_inputs": reduced,
                    "late": late,
                    "git_sha": c.git_sha,
                    "model_file": file,
                    "model_sha256": sha,
                }
            )
        )
    out = pd.concat(parts, ignore_index=True)
    if c.weather_enabled:
        out["no_weather"] = wx_rows is None
        out["weather_raw_file"] = tw.pd2_path(c, D).name if wx_rows is not None else ""
    if out.forecast_mwh.isna().any():
        raise RuntimeError(f"forecast for {target} has missing values")
    write_exclusive(out, path)
    c.changed.append(path)
    c.actions.append(
        f"forecast: {target} made {hhmm(c.now)}"
        + (" (reduced inputs)" if reduced else "")
        + (" (LATE)" if late else "")
    )


SCORE_COLS = [
    "operating_date",
    "model",
    "scored",
    "mape_pct",
    "mae_mwh",
    "peak_error_mwh",
    "hours_scored",
    "hours_imputed_skipped",
    "reduced_inputs",
    "late",
    "no_benchmark",
    "forecast_made_at_utc",
    "scored_at_utc",
]


def _metrics(f: np.ndarray, a: np.ndarray) -> dict:
    if len(a) == 0:
        return {"mape_pct": np.nan, "mae_mwh": np.nan, "peak_error_mwh": np.nan}
    e = f - a
    return {
        "mape_pct": float(np.mean(100 * np.abs(e) / a)),
        "mae_mwh": float(np.mean(np.abs(e))),
        "peak_error_mwh": float(abs(f.max() - a.max())),
    }


def step_score(c: Ctx, h: pd.DataFrame) -> None:
    """Score each finished, complete, not yet scored day; late forecasts are recorded unscored."""
    path = c.p(SCORES_DIR, "daily.parquet")
    old = pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=SCORE_COLS)
    done = set(old.operating_date.astype(str))
    hi = h.set_index("period_utc")
    rows = []
    for fpath in sorted(c.p(FORECASTS_DIR, "live").glob("*.parquet")):
        X = dt.date.fromisoformat(fpath.stem)
        if str(X) in done:
            continue
        periods = task.operating_day_periods(X)
        if c.now < periods[-1] + SCORE_DELAY:
            continue
        actual = hi.demand_mwh.reindex(periods)
        if actual.isna().any():
            continue
        keep = ~hi.is_imputed.reindex(periods, fill_value=False).to_numpy()
        a = actual.to_numpy()[keep]
        cap = c.p(FORECASTS_DIR, "isone", f"{X}.parquet")
        no_bench = not cap.exists()
        fc = pd.read_parquet(fpath)
        base = {
            "operating_date": str(X),
            "hours_scored": int(keep.sum()),
            "hours_imputed_skipped": int((~keep).sum()),
            "no_benchmark": no_bench,
            "scored_at_utc": c.now,
        }
        for m, g in fc.groupby("model", sort=True):
            g = g.set_index("period_utc").reindex(periods)
            late = bool(g.late.iloc[0])
            met = _metrics(g.forecast_mwh.to_numpy()[keep], a) if not late else _metrics(np.array([]), np.array([]))
            rows.append(
                {
                    **base,
                    "model": m,
                    "scored": not late,
                    **met,
                    "reduced_inputs": bool(g.reduced_inputs.iloc[0]),
                    "late": late,
                    "forecast_made_at_utc": g.created_at_utc.iloc[0],
                }
            )
        if c.weather_enabled:
            from . import tick_weather as tw

            for r in rows:
                if r["operating_date"] == str(X):
                    r.setdefault("no_weather", False)
            if "lightgbm_wx" not in set(fc.model) and str(X) in tw.no_weather_days(c):
                rows.append(
                    {
                        **base,
                        "model": "lightgbm_wx",
                        "scored": False,
                        **_metrics(np.array([]), np.array([])),
                        "reduced_inputs": bool(fc.reduced_inputs.iloc[0]),
                        "late": bool(fc.late.iloc[0]),
                        "no_weather": True,
                        "forecast_made_at_utc": fc.created_at_utc.iloc[0],
                    }
                )
        if no_bench:
            rows.append(
                {
                    **base,
                    "model": "isone",
                    "scored": False,
                    **_metrics(np.array([]), np.array([])),
                    "reduced_inputs": False,
                    "late": False,
                    "forecast_made_at_utc": pd.NaT,
                }
            )
        else:
            g = pd.read_parquet(cap).set_index("period_utc").reindex(periods)
            rows.append(
                {
                    **base,
                    "model": "isone",
                    "scored": True,
                    **_metrics(g.isone_forecast_mwh.to_numpy()[keep], a),
                    "reduced_inputs": False,
                    "late": False,
                    "forecast_made_at_utc": g.captured_at_utc.iloc[0],
                }
            )
    if not rows:
        return
    cols = SCORE_COLS + (["no_weather"] if c.weather_enabled else [])
    new = pd.DataFrame(rows)
    if c.weather_enabled:
        new["no_weather"] = new.get("no_weather", pd.Series(False, index=new.index)).fillna(False).astype(bool)
    new = new[cols]
    out = new if old.empty else pd.concat([old, new], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    c.changed.append(path)
    c.actions.append("score: " + ", ".join(sorted(new.operating_date.unique())))


def write_status(c: Ctx, h: pd.DataFrame) -> None:
    """Write state/status.json for the app."""
    d = h.dropna(subset=["demand_mwh"])
    st = {
        "last_tick_with_changes_utc": c.now.isoformat(),
        "actions": c.actions,
        "latest_demand_hour_utc": d.period_utc.max().isoformat(),
        "latest_forecast_hour_utc": h.dropna(subset=["isone_forecast_archived_mwh"]).period_utc.max().isoformat(),
        "git_sha": c.git_sha,
    }
    p = c.p(STATE_DIR, "status.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(st, indent=1) + "\n")
    c.changed.append(p)


def run(c: Ctx) -> list[str]:
    """One idempotent tick; returns the actions taken."""
    h = step_ingest(c)
    step_retrain(c, h)
    if c.weather_enabled:
        from . import tick_weather as tw

        tw.step_retrain_wx(c, h)
    step_capture(c, h)
    if c.weather_enabled:
        tw.step_freshest(c)
        tw.step_pd2(c)
    step_forecast(c, h)
    step_score(c, h)
    if c.changed:
        write_status(c, h)
    return c.actions


def git(*args, check=True) -> subprocess.CompletedProcess:
    """Run git in the repo root."""
    return subprocess.run(["git", *args], cwd=ROOT, check=check, capture_output=True, text=True)


def commit_and_push(actions: list[str]) -> None:
    """Commit tick outputs, then pull --rebase and push, with one retry."""
    paths = [p for p in TICK_COMMIT_PATHS if (ROOT / p).exists()]  # git add fails on a missing pathspec
    git("add", "--", *paths)
    if not git("diff", "--cached", "--quiet", check=False).returncode:
        print("nothing to commit")
        return
    order = ("forecast:", "isone:", "score:", "retrain:", "no benchmark:", "ingest:")
    lead = min(actions, key=lambda a: next((i for i, p in enumerate(order) if a.startswith(p)), len(order)))
    subject = lead if len(actions) == 1 else f"{lead} (+{len(actions) - 1} more)"
    body = "\n".join(f"- {a}" for a in actions)
    git("commit", "-m", subject, "-m", body)
    for attempt in (1, 2):
        pull = git("pull", "--rebase", check=False)
        if pull.returncode != 0:
            git("rebase", "--abort", check=False)
            if attempt == 2:
                raise RuntimeError(f"git pull --rebase failed: {pull.stderr}")
            continue
        push = git("push", check=False)
        if push.returncode == 0:
            print(f"pushed: {subject}")
            return
        if attempt == 2:
            raise RuntimeError(f"git push failed twice: {push.stderr}")


def current_sha() -> str:
    """HEAD commit, or GITHUB_SHA if git is unavailable."""
    try:
        return git("rev-parse", "HEAD").stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return os.environ.get("GITHUB_SHA", "unknown")


def main(argv=None):
    """CLI: run one tick, then commit and push unless --no-git."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-git", action="store_true")
    ap.add_argument("--now")
    a = ap.parse_args(argv)
    now = pd.Timestamp(a.now).tz_convert("UTC") if a.now else pd.Timestamp.now(tz="UTC").floor("s")
    c = Ctx(
        root=ROOT, now=now, fetch=lambda days, n: fetch_api(days=days, now=n.to_pydatetime()), git_sha=current_sha()
    )
    actions = run(c)
    print(f"tick {now.isoformat()} ({hhmm(now)}): " + ("; ".join(actions) if actions else "nothing due"))
    if actions and not a.no_git:
        commit_and_push(actions)


if __name__ == "__main__":
    main(sys.argv[1:])
