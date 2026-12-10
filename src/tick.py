"""The live loop: one idempotent tick that does whatever is due and nothing else.

    python -m src.tick                 # real run: EIA API, then git commit + push if anything changed
    python -m src.tick --no-git        # same, without committing
    python -m src.tick --now 2026-12-12T14:05Z --no-git   # pretend it is another time (testing)

Steps, in order (all times America/New_York; D = today's local date):
  ingest   every tick: pull the last 2 days of D and DF and apply them to the clean table and revision log.
           First tick of an operating day: the 45-day re-pull instead, saved as that day's single raw snapshot.
  retrain  first tick of a month: train LightGBM on all data before the 1st; save models/lightgbm_YYYY-MM.txt + hash.
  capture  from 08:30, once EIA has every DF hour of today: freeze ISO-NE's forecast to forecasts/isone/{D}.parquet.
           No capture by 17:00 -> the day is logged as "no benchmark".
  forecast from 09:00, if forecasts/live/{D+1}.parquet doesn't exist: forecast with data through 08:00 if present;
           otherwise wait until 09:40 and then use the latest data (reduced_inputs=True). From 10:00: late=True.
  score    days whose actual demand is complete and that ended >= 24 h ago, not yet scored: append to
           scores/daily.parquet. Late forecasts are recorded but not scored; imputed hours are skipped.
Forecast and capture files are written with exclusive create: an existing file is never overwritten.
A second tick with no new data changes no file.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import io
import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import forecast_task as task
from .clean import Source, append_revisions, parse_api_bodies, read_hourly, replay, state_from_hourly, to_hourly, write_hourly
from .ingest import fetch_api, stamp, write_pages
from .models import FEATURE_SET, FEATURE_SETS, PARAMS, ROUNDS, LightGBMModel, SeasonalNaive, features

ROOT = Path(__file__).resolve().parents[1]
TZ = task.TZ
SNAPSHOT_DAYS, TICK_DAYS = 45, 2
T_CAPTURE, T_FORECAST, T_REDUCED, T_LATE, T_NO_BENCHMARK = dt.time(8, 30), dt.time(9, 0), dt.time(9, 40), dt.time(10, 0), dt.time(17, 0)
COMMIT_PATHS = ["data/clean", "data/raw/api", "forecasts", "scores", "models", "state"]


@dataclass
class Ctx:
    root: Path
    now: pd.Timestamp                                       # UTC
    fetch: Callable[[int, pd.Timestamp], list[bytes]]       # (days, now) -> raw page bodies
    git_sha: str = "unknown"
    lgb_rounds: int = ROUNDS
    actions: list[str] = field(default_factory=list)
    changed: list[Path] = field(default_factory=list)

    def p(self, *parts) -> Path:
        return self.root.joinpath(*parts)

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
    """Write a parquet file only if it does not exist yet (raises FileExistsError otherwise)."""
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "xb") as fh:
        fh.write(buf.getvalue())


def hhmm(ts: pd.Timestamp) -> str:
    return ts.tz_convert(TZ).strftime("%H:%M ET")


# ---------------------------------------------------------------- ingest
def snapshot_dates(api_dir: Path) -> set[dt.date]:
    out = set()
    for p in api_dir.glob("isne_D-DF_*_p000.json.gz"):
        ts = pd.Timestamp(p.name.split("_")[2])
        out.add((ts.tz_localize("UTC") if ts.tzinfo is None else ts).tz_convert(TZ).date())
    return out


def step_ingest(c: Ctx) -> pd.DataFrame:
    api_dir = c.p("data", "raw", "api")
    first_of_day = c.today not in snapshot_dates(api_dir)
    days = SNAPSHOT_DAYS if first_of_day else TICK_DAYS
    bodies = c.fetch(days, c.now)  # raises (and writes nothing) if incomplete
    name = f"isne_D-DF_{stamp(c.now.to_pydatetime())}"
    if first_of_day:
        c.changed += write_pages(bodies, api_dir, name)
        c.actions.append(f"ingest: {c.today} 45-day snapshot")
    h = read_hourly(c.p("data", "clean"))
    state = state_from_hourly(h)
    new_state, rev = replay([Source("api", name if first_of_day else f"tick_{name}", c.now, parse_api_bodies(bodies, name))], state)
    new_h = to_hourly(new_state)
    files = write_hourly(new_h, c.p("data", "clean")) + append_revisions(rev, c.p("data", "clean"))
    if files:
        c.changed += files
        added = len(new_state) - len(state)
        n_rev = len(rev)
        if not first_of_day:
            c.actions.append(f"ingest: +{added} hours, {n_rev} value updates")
        else:
            c.actions[-1] += f" (+{added} hours, {n_rev} value updates)"
    return new_h


# ---------------------------------------------------------------- retrain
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
    return c.p("models", f"lightgbm_{month_start:%Y-%m}.txt")


def step_retrain(c: Ctx, h: pd.DataFrame) -> None:
    R = c.today.replace(day=1)
    path = model_path(c, R)
    if path.exists():
        return
    s = h.set_index("period_utc")
    first_origin = min(h.operating_date) + dt.timedelta(days=15)  # same as the backtest (2015-07-16 on the real data)
    m = LightGBMModel(s.demand_mwh, s.is_imputed, first_origin=first_origin, rounds=c.lgb_rounds, feature_set=FEATURE_SET)
    b = m.train(R)
    text = b.model_to_string().encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "xb") as fh:
        fh.write(text)
    manifest = c.p("models", "manifest.jsonl")
    entry = {"file": path.name, "sha256": _sha256(text), "retrain_date": str(R), "trained_at_utc": c.now.isoformat(),
             "trained_on": f"origins {first_origin}..{R - dt.timedelta(days=2)} (target days before {R})",
             "feature_set": FEATURE_SET, "features": FEATURE_SETS[FEATURE_SET], "params": PARAMS, "rounds": c.lgb_rounds,
             "git_sha": c.git_sha}
    with open(manifest, "a") as fh:
        fh.write(json.dumps(entry) + "\n")
    c.changed += [path, manifest]
    c.actions.append(f"retrain: model {R:%Y-%m}")


# ---------------------------------------------------------------- ISO-NE capture
def step_capture(c: Ctx, h: pd.DataFrame) -> None:
    D, t = c.today, c.now_et.time()
    path = c.p("forecasts", "isone", f"{D}.parquet")
    if path.exists() or t < T_CAPTURE:
        return
    if t >= T_NO_BENCHMARK:
        log = c.p("state", "no_benchmark.jsonl")
        logged = {json.loads(x)["operating_date"] for x in log.read_text().splitlines()} if log.exists() else set()
        if str(D) not in logged:
            log.parent.mkdir(parents=True, exist_ok=True)
            with open(log, "a") as fh:
                fh.write(json.dumps({"operating_date": str(D), "logged_at_utc": c.now.isoformat(),
                                     "reason": "no complete ISO-NE DF captured by 17:00 ET"}) + "\n")
            c.changed.append(log)
            c.actions.append(f"no benchmark: {D}")
        return
    periods = task.operating_day_periods(D)
    df = h.set_index("period_utc").isone_forecast_archived_mwh.reindex(periods)
    if df.isna().any():
        return
    out = pd.DataFrame({"operating_date": D, "period_utc": periods, "period_local": periods.tz_convert(TZ),
                        "isone_forecast_mwh": df.to_numpy(), "captured_at_utc": c.now})
    write_exclusive(out, path)
    c.changed.append(path)
    c.actions.append(f"isone: {D} captured {hhmm(c.now)}")


# ---------------------------------------------------------------- forecast
def forecast_decision(now_utc: pd.Timestamp, data_through_cutoff: bool) -> tuple[bool, bool, bool]:
    """(make_forecast, reduced_inputs, late) for the forecast of tomorrow, by Eastern wall-clock time."""
    t = now_utc.tz_convert(TZ).time()
    if t < T_FORECAST:
        return False, False, False
    late = t >= T_LATE
    if data_through_cutoff:
        return True, False, late
    if t >= T_REDUCED:
        return True, True, late
    return False, False, False


def step_forecast(c: Ctx, h: pd.DataFrame) -> None:
    D = c.today
    target = D + dt.timedelta(days=1)
    path = c.p("forecasts", "live", f"{target}.parquet")
    if path.exists():
        return
    series = h.set_index("period_utc").demand_mwh
    cut = task.cutoff(D)
    data_ok = bool(pd.notna(series.get(cut, np.nan)))
    go, reduced, late = forecast_decision(c.now, data_ok)
    if not go:
        return
    avail = task.available(series, D).dropna()
    data_through = avail.index.max()
    mpath = model_path(c, D.replace(day=1))
    lgbm = LiveLightGBM(mpath)
    parts = []
    for model, file, sha in ((SeasonalNaive(), "", ""), (lgbm, mpath.name, lgbm.sha256)):
        f = task.forecast(model, series, D)
        parts.append(pd.DataFrame({"model": model.name, "target_date": target, "origin_date": D, "period_utc": f.index,
                                   "period_local": f.index.tz_convert(TZ), "forecast_mwh": f.to_numpy(),
                                   "created_at_utc": c.now, "data_through_utc": data_through, "reduced_inputs": reduced,
                                   "late": late, "git_sha": c.git_sha, "model_file": file, "model_sha256": sha}))
    out = pd.concat(parts, ignore_index=True)
    if out.forecast_mwh.isna().any():
        raise RuntimeError(f"forecast for {target} has missing values")
    write_exclusive(out, path)
    c.changed.append(path)
    c.actions.append(f"forecast: {target} made {hhmm(c.now)}" + (" (reduced inputs)" if reduced else "") + (" (LATE)" if late else ""))


# ---------------------------------------------------------------- score
SCORE_COLS = ["operating_date", "model", "scored", "mape_pct", "mae_mwh", "peak_error_mwh", "hours_scored",
              "hours_imputed_skipped", "reduced_inputs", "late", "no_benchmark", "forecast_made_at_utc", "scored_at_utc"]


def _metrics(f: np.ndarray, a: np.ndarray) -> dict:
    if len(a) == 0:
        return {"mape_pct": np.nan, "mae_mwh": np.nan, "peak_error_mwh": np.nan}
    e = f - a
    return {"mape_pct": float(np.mean(100 * np.abs(e) / a)), "mae_mwh": float(np.mean(np.abs(e))),
            "peak_error_mwh": float(abs(f.max() - a.max()))}


def step_score(c: Ctx, h: pd.DataFrame) -> None:
    path = c.p("scores", "daily.parquet")
    old = pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=SCORE_COLS)
    done = set(old.operating_date.astype(str))
    hi = h.set_index("period_utc")
    rows = []
    for fpath in sorted(c.p("forecasts", "live").glob("*.parquet")):
        X = dt.date.fromisoformat(fpath.stem)
        if str(X) in done:
            continue
        periods = task.operating_day_periods(X)
        if c.now < periods[-1] + pd.Timedelta(hours=24):
            continue
        actual = hi.demand_mwh.reindex(periods)
        if actual.isna().any():
            continue  # actuals not complete yet
        keep = ~hi.is_imputed.reindex(periods, fill_value=False).to_numpy()
        a = actual.to_numpy()[keep]
        cap = c.p("forecasts", "isone", f"{X}.parquet")
        no_bench = not cap.exists()
        fc = pd.read_parquet(fpath)
        base = {"operating_date": str(X), "hours_scored": int(keep.sum()), "hours_imputed_skipped": int((~keep).sum()),
                "no_benchmark": no_bench, "scored_at_utc": c.now}
        for m, g in fc.groupby("model", sort=True):
            g = g.set_index("period_utc").reindex(periods)
            late = bool(g.late.iloc[0])
            met = _metrics(g.forecast_mwh.to_numpy()[keep], a) if not late else _metrics(np.array([]), np.array([]))
            rows.append({**base, "model": m, "scored": not late, **met, "reduced_inputs": bool(g.reduced_inputs.iloc[0]),
                         "late": late, "forecast_made_at_utc": g.created_at_utc.iloc[0]})
        if no_bench:
            rows.append({**base, "model": "isone", "scored": False, **_metrics(np.array([]), np.array([])),
                         "reduced_inputs": False, "late": False, "forecast_made_at_utc": pd.NaT})
        else:
            g = pd.read_parquet(cap).set_index("period_utc").reindex(periods)
            rows.append({**base, "model": "isone", "scored": True, **_metrics(g.isone_forecast_mwh.to_numpy()[keep], a),
                         "reduced_inputs": False, "late": False, "forecast_made_at_utc": g.captured_at_utc.iloc[0]})
    if not rows:
        return
    new = pd.DataFrame(rows)[SCORE_COLS]
    out = new if old.empty else pd.concat([old, new], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    c.changed.append(path)
    c.actions.append("score: " + ", ".join(sorted(new.operating_date.unique())))


# ---------------------------------------------------------------- status + git
def write_status(c: Ctx, h: pd.DataFrame) -> None:
    d = h.dropna(subset=["demand_mwh"])
    st = {"last_tick_with_changes_utc": c.now.isoformat(), "actions": c.actions,
          "latest_demand_hour_utc": d.period_utc.max().isoformat(),
          "latest_forecast_hour_utc": h.dropna(subset=["isone_forecast_archived_mwh"]).period_utc.max().isoformat(),
          "git_sha": c.git_sha}
    p = c.p("state", "status.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(st, indent=1) + "\n")
    c.changed.append(p)


def run(c: Ctx) -> list[str]:
    h = step_ingest(c)
    step_retrain(c, h)
    step_capture(c, h)
    step_forecast(c, h)
    step_score(c, h)
    if c.changed:
        write_status(c, h)
    return c.actions


def git(*args, check=True) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=ROOT, check=check, capture_output=True, text=True)


def commit_and_push(actions: list[str]) -> None:
    paths = [p for p in COMMIT_PATHS if (ROOT / p).exists()]  # git add fails on a pathspec that doesn't exist yet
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
    try:
        return git("rev-parse", "HEAD").stdout.strip()
    except Exception:
        return os.environ.get("GITHUB_SHA", "unknown")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-git", action="store_true")
    ap.add_argument("--now")
    a = ap.parse_args(argv)
    now = pd.Timestamp(a.now).tz_convert("UTC") if a.now else pd.Timestamp.now(tz="UTC").floor("s")
    c = Ctx(root=ROOT, now=now, fetch=lambda days, n: fetch_api(days=days, now=n.to_pydatetime()), git_sha=current_sha())
    actions = run(c)
    print(f"tick {now.isoformat()} ({hhmm(now)}): " + ("; ".join(actions) if actions else "nothing due"))
    if actions and not a.no_git:
        commit_and_push(actions)


if __name__ == "__main__":
    main(sys.argv[1:])
