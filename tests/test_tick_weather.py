"""Live weather steps (src/tick_weather.py) against a mocked Open-Meteo. Off by default; nothing here goes live."""

import datetime as dt
import gzip
import json

import numpy as np
import pandas as pd
import pytest

from src import config, tick
from src import forecast_task as task
from src import tick_weather as tw
from src import weather as W
from tests.test_tick import World, et, snapshot

POINTS = list(config.WEATHER_POINTS)


class FakeResp:
    def __init__(self, body: bytes, status=200):
        self.content, self.status_code, self.text = body, status, body.decode(errors="replace")
        self.headers = {"X-RateLimit-Cost": "1.0"}


class FakeOpenMeteo:
    """Answers meta.json, Forecast, Previous Runs and ERA5 requests with synthetic hourly data."""

    def __init__(self):
        self.calls: list[str] = []
        self.fail: dict[str, int] = {}  # kind -> HTTP status
        self.inits = {m: pd.Timestamp("2026-01-15 06:00", tz="UTC") for m in config.FRESHEST_MODELS.values()}
        self.init_after: dict[str, pd.Timestamp] = {}  # meta name -> init returned from the 2nd read on
        self.meta_reads: dict[str, int] = {}
        self.drop_hour: pd.Timestamp | None = None  # previous_day2: drop this valid hour for one point

    @staticmethod
    def kind(url):
        if "meta.json" in url:
            return "meta"
        return {
            config.FORECAST_URL: "forecast",
            config.PREVIOUS_RUNS_URL: "pd2",
            config.ERA5_URL: "era5",
        }[url]

    def location(self, start, end, names, lat, lon):
        t = pd.date_range(start, pd.Timestamp(end) + pd.Timedelta(hours=23), freq="h")
        k = np.arange(len(t))
        h = {"time": t.strftime("%Y-%m-%dT%H:%M").tolist()}
        for n in names:
            v = (2 + 5 * np.sin(2 * np.pi * k / 24)) if n.startswith(("temperature", "dew")) else np.full(len(t), 10.0)
            vals = [round(float(x), 1) for x in v]
            if self.drop_hour is not None and lat == config.WEATHER_POINTS["VT"][0]:
                vals = [None if ts == self.drop_hour.tz_localize(None) else x for ts, x in zip(t, vals)]
            h[n] = vals
        return {"latitude": lat, "longitude": lon, "utc_offset_seconds": 0, "hourly": h}

    def __call__(self, url, params=None, timeout=None):
        kind = self.kind(url)
        self.calls.append(kind)
        if kind in self.fail:
            return FakeResp(b'{"error":true,"reason":"mock failure"}', self.fail[kind])
        if kind == "meta":
            name = url.split("/data/")[1].split("/")[0]
            self.meta_reads[name] = self.meta_reads.get(name, 0) + 1
            init = (
                self.init_after.get(name) if self.meta_reads[name] > 1 and name in self.init_after else self.inits[name]
            )
            return FakeResp(json.dumps({"last_run_initialisation_time": int(init.timestamp())}).encode())
        names = params["hourly"].split(",")
        lats = [float(x) for x in str(params["latitude"]).split(",")]
        lons = [float(x) for x in str(params["longitude"]).split(",")]
        locs = [self.location(params["start_date"], params["end_date"], names, a, b) for a, b in zip(lats, lons)]
        return FakeResp(json.dumps(locs if len(locs) > 1 else locs[0]).encode())


def weather_world(tmp_path, now, monkeypatch, start="2026-01-01"):
    w = World(tmp_path, start, now)
    monkeypatch.setattr(W, "ERA5_START", dt.date(2025, 10, 1))
    wdir = tmp_path / "data" / "clean" / "weather"
    wdir.mkdir(parents=True, exist_ok=True)
    (wdir / "zone_weights.json").write_text(
        json.dumps({"weights": {str(m): {p: 1 / len(POINTS) for p in POINTS} for m in range(1, 13)}})
    )
    om = FakeOpenMeteo()

    def ctx(t):
        c = w.ctx(t)
        c.weather_enabled, c.wx_get, c.wx_sleep = True, om, (lambda s: None)
        return c

    return w, om, ctx


def test_weather_is_off_by_default(tmp_path):
    assert config.WEATHER_LIVE_ENABLED is False
    now = et("2026-01-15 09:15")
    w = World(tmp_path, "2026-01-01", now)
    c = w.ctx(now)
    assert c.weather_enabled is False

    def boom(*a, **k):
        raise AssertionError("Open-Meteo must not be called while weather is off")

    c.wx_get = boom
    tick.run(c)
    f = pd.read_parquet(tmp_path / "forecasts" / "live" / "2026-01-16.parquet")
    assert set(f.model) == {"lightgbm", "seasonal_naive"} and "no_weather" not in f.columns
    assert not (tmp_path / "data" / "raw" / "weather").exists()


def test_previous_day2_frozen_and_lightgbm_wx_forecast(tmp_path, monkeypatch):
    now = et("2026-01-15 09:15")
    _w, om, ctx = weather_world(tmp_path, now, monkeypatch)
    actions = tick.run(ctx(now))
    assert "retrain: lightgbm_wx 2026-01" in actions
    raw = tmp_path / "data" / "raw" / "weather" / "live" / "pd2" / "2026-01-15.json.gz"
    assert raw.exists()
    f = pd.read_parquet(tmp_path / "forecasts" / "live" / "2026-01-16.parquet")
    assert set(f.model) == {"lightgbm", "seasonal_naive", "lightgbm_wx"}
    assert not f.no_weather.any() and (f.weather_raw_file[f.model == "lightgbm_wx"] == raw.name).all()
    wx = f[f.model == "lightgbm_wx"]
    assert len(wx) == 24 and wx.forecast_mwh.notna().all() and wx.model_file.iloc[0] == "lightgbm_wx_2026-01.txt"
    m = json.loads((tmp_path / "models" / "manifest.jsonl").read_text().splitlines()[-1])
    assert m["inference_weather"] == config.PD2 and m["training_weather"].startswith("ERA5, available_utc <=")
    # the live model reads only what the frozen pull holds
    rows = tw.pd2_rows(ctx(now), dt.date(2026, 1, 15))
    assert set(rows.source) == {config.PD2}
    assert tw.live_model(ctx(now), dt.date(2026, 1, 15)).weather_sources == (config.PD2,)
    n_pd2 = om.calls.count("pd2")
    before = snapshot(tmp_path)
    assert tick.run(ctx(now + pd.Timedelta(minutes=10))) == []  # nothing due: no refetch, no file changes
    assert om.calls.count("pd2") == n_pd2 and snapshot(tmp_path) == before


def test_previous_day2_failure_waits_then_no_weather_then_missed(tmp_path, monkeypatch):
    now = et("2026-01-15 09:15")
    w, om, ctx = weather_world(tmp_path, now, monkeypatch)
    om.fail["pd2"] = 500
    tick.run(ctx(now))
    live = tmp_path / "forecasts" / "live" / "2026-01-16.parquet"
    assert not live.exists(), "waits for weather until 09:40"
    err = (tmp_path / "state" / "weather_errors.jsonl").read_text().splitlines()
    assert json.loads(err[0])["step"] == "pd2"
    assert not list((tmp_path / "data" / "raw" / "weather" / "live").glob("pd2/*"))
    tick.run(ctx(et("2026-01-15 09:45")))
    f = pd.read_parquet(live)
    assert set(f.model) == {"lightgbm", "seasonal_naive"} and f.no_weather.all()
    log = [json.loads(x) for x in (tmp_path / "state" / "no_weather.jsonl").read_text().splitlines()]
    assert [x["operating_date"] for x in log] == ["2026-01-16"]
    later = et("2026-01-18 12:00")
    w.demand_until = later - pd.Timedelta(minutes=70)
    w.df_until = task.operating_day_periods(dt.date(2026, 1, 18))[-1]
    tick.run(ctx(later))
    s = pd.read_parquet(tmp_path / "scores" / "daily.parquet")
    d = s[s.operating_date == "2026-01-16"].set_index("model")
    assert d.loc["lightgbm_wx", "no_weather"] and not d.loc["lightgbm_wx", "scored"]
    assert d.loc["lightgbm", "scored"] and not d.loc["lightgbm", "no_weather"]


def test_incomplete_previous_day2_counts_as_failure(tmp_path, monkeypatch):
    now = et("2026-01-15 09:15")
    _w, om, ctx = weather_world(tmp_path, now, monkeypatch)
    om.drop_hour = task.target_periods(dt.date(2026, 1, 15))[10]
    tick.run(ctx(now))
    assert not (tmp_path / "data" / "raw" / "weather" / "live" / "pd2" / "2026-01-15.json.gz").exists()
    assert (tmp_path / "state" / "weather_errors.jsonl").exists()


def test_freshest_runs_saved_once_per_run(tmp_path, monkeypatch):
    now = et("2026-01-15 07:00")  # before the forecast window: only freshest-run logging is due
    _w, om, ctx = weather_world(tmp_path, now, monkeypatch)
    tick.run(ctx(now))
    fresh = tmp_path / "data" / "raw" / "weather" / "live" / "freshest"
    assert sorted(p.relative_to(fresh).as_posix() for p in fresh.rglob("*.gz")) == [
        "ecmwf_ifs025/2026-01-15T06Z.json.gz",
        "gfs_global/2026-01-15T06Z.json.gz",
    ]
    body = gzip.decompress((fresh / "gfs_global" / "2026-01-15T06Z.json.gz").read_bytes())
    assert len(json.loads(body)) == len(POINTS)
    n = om.calls.count("forecast")
    tick.run(ctx(now + pd.Timedelta(minutes=30)))
    assert om.calls.count("forecast") == n, "same run: no second fetch"
    om.inits["ncep_gfs013"] = pd.Timestamp("2026-01-15 12:00", tz="UTC")
    tick.run(ctx(now + pd.Timedelta(minutes=60)))
    assert (fresh / "gfs_global" / "2026-01-15T12Z.json.gz").exists()
    assert len(list(fresh.rglob("*.gz"))) == 3


def test_freshest_not_saved_when_run_changes_during_fetch(tmp_path, monkeypatch):
    now = et("2026-01-15 07:00")
    _w, om, ctx = weather_world(tmp_path, now, monkeypatch)
    om.init_after["ncep_gfs013"] = pd.Timestamp("2026-01-15 12:00", tz="UTC")
    tick.run(ctx(now))
    fresh = tmp_path / "data" / "raw" / "weather" / "live" / "freshest"
    assert not (fresh / "gfs_global").exists() and (fresh / "ecmwf_ifs025").exists()


@pytest.mark.parametrize("kind", ["meta", "forecast"])
def test_freshest_failures_never_stop_the_tick(tmp_path, monkeypatch, kind):
    now = et("2026-01-15 09:15")
    _w, om, ctx = weather_world(tmp_path, now, monkeypatch)
    om.fail[kind] = 429
    tick.run(ctx(now))
    f = pd.read_parquet(tmp_path / "forecasts" / "live" / "2026-01-16.parquet")
    assert "lightgbm_wx" in set(f.model)
