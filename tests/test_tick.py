import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import forecast_task as task
from src import tick
from src.clean import Source, read_hourly, replay, to_hourly, write_hourly

ET = task.TZ


def et(s):
    return pd.Timestamp(s).tz_localize(ET).tz_convert("UTC")


def truth(start, end):
    idx = pd.date_range(start, end, freq="h", tz="UTC", name="period_utc")
    k = np.arange(len(idx))
    rng = np.random.default_rng(0)
    d = 14000 + 2000 * np.sin(2 * np.pi * (k - 9) / 24) + 800 * np.sin(2 * np.pi * k / 168) + rng.normal(0, 150, len(idx))
    return pd.DataFrame({"period_utc": idx, "demand_mwh": d.round(), "isone_forecast_archived_mwh": (d + rng.normal(0, 300, len(idx))).round()})


class World:
    """A fake EIA: demand published up to `demand_until`, DF for every hour of every day up to `df_until`."""

    def __init__(self, tmp: Path, start: str, now: pd.Timestamp, history_days=70):
        self.root = tmp
        self.t = truth(pd.Timestamp(start, tz="UTC") - pd.Timedelta(days=history_days), now + pd.Timedelta(days=3))
        self.demand_until = now - pd.Timedelta(minutes=70)
        self.df_until = task.operating_day_periods(now.tz_convert(ET).date())[-1]
        seed = self.t[self.t.period_utc <= now - pd.Timedelta(days=2)].copy()
        state, _ = replay([Source("api", "seed", now - pd.Timedelta(days=2), seed)])
        write_hourly(to_hourly(state), tmp / "data" / "clean")
        (tmp / "data" / "raw" / "api").mkdir(parents=True, exist_ok=True)
        self.calls = []

    def fetch(self, days, now):
        self.calls.append(days)
        t = self.t[(self.t.period_utc >= now - pd.Timedelta(days=days))]
        rows = []
        for _, r in t.iterrows():
            p = r.period_utc.strftime("%Y-%m-%dT%H")
            if r.period_utc <= self.demand_until and pd.notna(r.demand_mwh):
                rows.append({"period": p, "respondent": "ISNE", "type": "D", "value": str(int(r.demand_mwh))})
            if r.period_utc <= self.df_until:
                rows.append({"period": p, "respondent": "ISNE", "type": "DF", "value": str(int(r.isone_forecast_archived_mwh))})
        return [json.dumps({"response": {"total": len(rows), "data": rows}}).encode()]

    def ctx(self, now):
        return tick.Ctx(root=self.root, now=now, fetch=self.fetch, git_sha="test", lgb_rounds=20)


def snapshot(root: Path) -> dict:
    return {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}


# ---------------------------------------------------------------- idempotency + never overwrite
def test_second_tick_changes_nothing(tmp_path):
    now = et("2026-01-15 09:15")
    w = World(tmp_path, "2026-01-01", now)
    first = tick.run(w.ctx(now))
    assert any(a.startswith("forecast: 2026-01-16") for a in first)
    assert any(a.startswith("isone: 2026-01-15") for a in first)
    assert any(a.startswith("retrain: model 2026-01") for a in first)
    before = snapshot(tmp_path)
    assert tick.run(w.ctx(now)) == []
    assert snapshot(tmp_path) == before
    assert w.calls == [45, 2]  # 45-day snapshot only on the first tick of the day


def test_existing_forecast_and_capture_are_never_overwritten(tmp_path):
    now = et("2026-01-15 09:15")
    w = World(tmp_path, "2026-01-01", now)
    live = tmp_path / "forecasts" / "live" / "2026-01-16.parquet"
    cap = tmp_path / "forecasts" / "isone" / "2026-01-15.parquet"
    for p in (live, cap):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"sentinel")
    actions = tick.run(w.ctx(now))
    assert live.read_bytes() == b"sentinel" and cap.read_bytes() == b"sentinel"
    assert not any(a.startswith(("forecast:", "isone:")) for a in actions)
    with pytest.raises(FileExistsError):
        tick.write_exclusive(pd.DataFrame({"x": [1]}), live)


# ---------------------------------------------------------------- deadlines in Eastern time
@pytest.mark.parametrize("local,data_ok,expected", [
    ("2026-01-15 08:59", True, (False, False, False)),
    ("2026-01-15 09:00", True, (True, False, False)),
    ("2026-01-15 09:39", False, (False, False, False)),
    ("2026-01-15 09:40", False, (True, True, False)),
    ("2026-01-15 09:59", True, (True, False, False)),
    ("2026-01-15 10:00", True, (True, False, True)),
    ("2026-07-15 09:00", True, (True, False, False)),
    ("2026-07-15 09:40", False, (True, True, False)),
    ("2026-07-15 10:00", False, (True, True, True)),
])
def test_deadlines_use_eastern_time_winter_and_summer(local, data_ok, expected):
    assert tick.forecast_decision(et(local), data_ok) == expected


def test_deadline_utc_differs_between_winter_and_summer():
    assert tick.forecast_decision(pd.Timestamp("2026-01-15T14:30Z"), True)[2] is False  # 09:30 EST
    assert tick.forecast_decision(pd.Timestamp("2026-07-15T14:30Z"), True)[2] is True   # 10:30 EDT


def test_reduced_inputs_when_data_through_0800_is_missing(tmp_path):
    now = et("2026-01-15 09:45")
    w = World(tmp_path, "2026-01-01", now)
    w.demand_until = task.cutoff(dt.date(2026, 1, 15)) - pd.Timedelta(hours=3)  # data only through 05:00 ET
    tick.run(w.ctx(now))
    f = pd.read_parquet(tmp_path / "forecasts" / "live" / "2026-01-16.parquet")
    assert f.reduced_inputs.all() and not f.late.any()
    assert (f.data_through_utc == task.cutoff(dt.date(2026, 1, 15)) - pd.Timedelta(hours=3)).all()


def test_waits_before_0940_when_data_missing(tmp_path):
    now = et("2026-01-15 09:20")
    w = World(tmp_path, "2026-01-01", now)
    w.demand_until = task.cutoff(dt.date(2026, 1, 15)) - pd.Timedelta(hours=3)
    tick.run(w.ctx(now))
    assert not (tmp_path / "forecasts" / "live" / "2026-01-16.parquet").exists()


# ---------------------------------------------------------------- DST
@pytest.mark.parametrize("origin,hours", [("2026-03-07 09:15", 23), ("2026-10-31 09:15", 25)])
def test_dst_days_produce_23_or_25_hours(tmp_path, origin, hours):
    now = et(origin)
    w = World(tmp_path, str(now.date() - dt.timedelta(days=20)), now)
    tick.run(w.ctx(now))
    target = now.tz_convert(ET).date() + dt.timedelta(days=1)
    f = pd.read_parquet(tmp_path / "forecasts" / "live" / f"{target}.parquet")
    assert f.groupby("model").size().to_dict() == {"lightgbm": hours, "seasonal_naive": hours}
    assert f.forecast_mwh.notna().all()


# ---------------------------------------------------------------- scoring
def _forecast_file(root, day, late=False, reduced=False):
    periods = task.operating_day_periods(day)
    rows = [pd.DataFrame({"model": m, "target_date": day, "period_utc": periods, "forecast_mwh": 14000.0,
                          "created_at_utc": pd.Timestamp("2026-01-01", tz="UTC"), "reduced_inputs": reduced, "late": late})
            for m in ("lightgbm", "seasonal_naive")]
    tick.write_exclusive(pd.concat(rows, ignore_index=True), root / "forecasts" / "live" / f"{day}.parquet")


def _scoring_world(tmp_path):
    now = et("2026-01-20 12:00")
    w = World(tmp_path, "2026-01-01", now)
    return w, now


def test_late_forecasts_are_not_scored_and_reduced_ones_are(tmp_path):
    w, now = _scoring_world(tmp_path)
    _forecast_file(tmp_path, dt.date(2026, 1, 16), late=True)
    _forecast_file(tmp_path, dt.date(2026, 1, 17), reduced=True)
    tick.run(w.ctx(now))
    s = pd.read_parquet(tmp_path / "scores" / "daily.parquet")
    late = s[s.operating_date == "2026-01-16"]
    red = s[s.operating_date == "2026-01-17"]
    ours = lambda d: d[d.model.isin(["lightgbm", "seasonal_naive"])]
    assert ours(late).late.all() and not ours(late).scored.any() and ours(late).mape_pct.isna().all()
    assert ours(red).reduced_inputs.all() and ours(red).scored.all() and ours(red).mape_pct.notna().all()
    assert late[late.model == "isone"].no_benchmark.all()


def test_scoring_skips_imputed_hours_and_incomplete_days(tmp_path):
    w, now = _scoring_world(tmp_path)
    clean = tmp_path / "data" / "clean"
    h = read_hourly(clean)
    p16 = task.operating_day_periods(dt.date(2026, 1, 16))
    p17 = task.operating_day_periods(dt.date(2026, 1, 17))
    h.loc[h.period_utc.isin(p16[:3]), "is_imputed"] = True        # 3 imputed hours on the 16th
    h.loc[h.period_utc.isin(p16[:3]), "demand_mwh"] = 1.0           # absurd values: would wreck MAPE if scored
    write_hourly(h, clean)
    w.t.loc[w.t.period_utc.isin(p16[:3]), "demand_mwh"] = 1.0
    w.t.loc[w.t.period_utc == p17[5], "demand_mwh"] = np.nan        # the 17th stays incomplete
    h.loc[h.period_utc == p17[5], "demand_mwh"] = np.nan
    write_hourly(h, clean)
    _forecast_file(tmp_path, dt.date(2026, 1, 16))
    _forecast_file(tmp_path, dt.date(2026, 1, 17))
    tick.run(w.ctx(now))
    s = pd.read_parquet(tmp_path / "scores" / "daily.parquet")
    assert set(s.operating_date) == {"2026-01-16"}
    r = s[(s.operating_date == "2026-01-16") & (s.model == "lightgbm")].iloc[0]
    assert r.hours_scored == 21 and r.hours_imputed_skipped == 3 and r.mape_pct < 50


def test_days_are_never_rescored(tmp_path):
    w, now = _scoring_world(tmp_path)
    _forecast_file(tmp_path, dt.date(2026, 1, 16))
    tick.run(w.ctx(now))
    first = (tmp_path / "scores" / "daily.parquet").read_bytes()
    tick.run(w.ctx(now + pd.Timedelta(hours=1)))
    assert (tmp_path / "scores" / "daily.parquet").read_bytes() == first


def test_not_scored_until_24h_after_day_end(tmp_path):
    now = et("2026-01-17 23:30")  # the 16th ended at 00:00 on the 17th: only 23.5 h ago
    w = World(tmp_path, "2026-01-01", now)
    _forecast_file(tmp_path, dt.date(2026, 1, 16))
    tick.run(w.ctx(now))
    assert not (tmp_path / "scores" / "daily.parquet").exists()


def test_no_benchmark_logged_after_1700(tmp_path):
    now = et("2026-01-15 17:05")
    w = World(tmp_path, "2026-01-01", now)
    w.df_until = task.operating_day_periods(dt.date(2026, 1, 14))[-1]  # today's DF never published
    tick.run(w.ctx(now))
    log = (tmp_path / "state" / "no_benchmark.jsonl").read_text().splitlines()
    assert [json.loads(x)["operating_date"] for x in log] == ["2026-01-15"]
    tick.run(w.ctx(now + pd.Timedelta(minutes=30)))
    assert len((tmp_path / "state" / "no_benchmark.jsonl").read_text().splitlines()) == 1


def test_commit_and_push_skips_missing_paths(tmp_path, monkeypatch):
    """Regression: `git add` exits 128 on a missing pathspec (e.g. scores/ before the first day is scored)."""
    import subprocess
    repo = tmp_path / "repo"
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(remote)], check=True)
    subprocess.run(["git", "init", "-q", "-b", "main", str(repo)], check=True)
    for k, v in (("user.name", "t"), ("user.email", "t@example.com")):
        subprocess.run(["git", "-C", str(repo), "config", k, v], check=True)
    (repo / "README").write_text("x")
    subprocess.run(["git", "-C", str(repo), "add", "README"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-qm", "init"], check=True)
    subprocess.run(["git", "-C", str(repo), "remote", "add", "origin", str(remote)], check=True)
    subprocess.run(["git", "-C", str(repo), "push", "-q", "-u", "origin", "main"], check=True)
    (repo / "forecasts" / "live").mkdir(parents=True)
    (repo / "forecasts" / "live" / "2026-01-16.parquet").write_bytes(b"f")
    monkeypatch.setattr(tick, "ROOT", repo)
    tick.commit_and_push(["ingest: +1 hours, 0 value updates", "forecast: 2026-01-16 made 09:12 ET"])
    log = subprocess.run(["git", "-C", str(remote), "log", "--format=%s", "main"], capture_output=True, text=True).stdout
    assert log.splitlines()[0] == "forecast: 2026-01-16 made 09:12 ET (+1 more)"
