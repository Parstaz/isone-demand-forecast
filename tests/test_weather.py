"""Weather inputs: availability timestamps, the forecast_task filter, and the leakage tests W1-W8 (docs/WEATHER_PLAN.md)."""

import datetime as dt
import gzip
import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import config
from src import forecast_task as task
from src import weather as W
from src.models import LightGBMModel, MSTLModel, SeasonalNaive

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "tests" / "fixtures"
POINTS = list(config.WEATHER_POINTS)
SYN = "syn_runs"

# ordinary day, 23-hour target day, origin on spring-forward, 25-hour target day, origin on fall-back
ORIGINS = [dt.date(2025, 5, 20), dt.date(2025, 3, 8), dt.date(2025, 3, 9), dt.date(2025, 11, 1), dt.date(2025, 11, 2)]


LAG7 = pd.Timedelta(hours=7)


def synthetic_runs(D, lag=LAG7) -> pd.DataFrame:
    """6-hourly runs from D-4 to D+2, each covering lead 1..72 h, for every point. Values encode run, lead and point."""
    runs = pd.date_range(
        pd.Timestamp(D, tz="UTC") - pd.Timedelta(days=4), pd.Timestamp(D, tz="UTC") + pd.Timedelta(days=2), freq="6h"
    )
    rows = []
    for i, r in enumerate(runs):
        valid = pd.date_range(r + pd.Timedelta(hours=1), r + pd.Timedelta(hours=72), freq="h")
        lead = np.arange(1, 73)
        for j, p in enumerate(POINTS):
            rows.append(
                pd.DataFrame(
                    {
                        "valid_utc": valid,
                        "point": p,
                        "source": SYN,
                        "issued_utc": r,
                        "available_utc": r + lag,
                        "temperature_2m": 10 + 0.1 * i + 0.001 * lead + j,
                        "dew_point_2m": 5 + 0.1 * i + j,
                    }
                )
            )
    return pd.concat(rows, ignore_index=True)


class WxStub:
    """Minimal weather model: last demand value plus 100 x the mean temperature over points at each target hour."""

    uses_weather = True
    weather_sources = (SYN,)

    def predict(self, avail, D, targets, weather):
        x = W.select(weather, SYN, targets, ["temperature_2m"])
        return avail.iloc[-1] + 100 * x.mean(axis=1).to_numpy()


def demand(start="2025-01-01", end="2025-12-31"):
    idx = pd.date_range(start, end, freq="h", tz="UTC", name="period_utc")
    k = np.arange(len(idx))
    return pd.Series(14000 + 2000 * np.sin(2 * np.pi * k / 24), index=idx, name="demand_mwh")


# --- W1: weather issued after the origin is invisible, even when it describes D+1 ---------------------------------


@pytest.mark.parametrize("D", ORIGINS)
def test_W1_weather_available_after_origin_cannot_change_anything(D):
    wx, s = synthetic_runs(D), demand()
    later = wx.available_utc > task.origin(D)
    describes_target = wx.valid_utc.isin(task.target_periods(D))
    assert (later & describes_target).sum() > 0, "need later runs that describe D+1, or the test is vacuous"
    base_wx = task.weather_available(wx, D, [SYN])
    base = task.forecast(WxStub(), s, D, weather=wx)
    rng = np.random.default_rng(0)
    changed = wx.copy()
    changed.loc[later, "temperature_2m"] = rng.uniform(-40, 40, later.sum())
    nan = wx.copy()
    nan.loc[later, "temperature_2m"] = np.nan
    for kind, p in {"changed": changed, "nan": nan, "deleted": wx[~later]}.items():
        pd.testing.assert_frame_equal(task.weather_available(p, D, [SYN]), base_wx, check_exact=True, obj=kind)
        f = task.forecast(WxStub(), s, D, weather=p)
        assert np.array_equal(f.to_numpy(), base.to_numpy()), f"forecast changed when later weather was {kind}"


# --- W2: weather issued before the origin that describes D+1 is used -----------------------------------------------


@pytest.mark.parametrize("D", ORIGINS)
def test_W2_available_weather_for_target_hours_is_used(D):
    wx, s = synthetic_runs(D), demand()
    targets = task.target_periods(D)
    base = task.forecast(WxStub(), s, D, weather=wx)
    used = task.weather_available(wx, D, [SYN])
    row = used[(used.valid_utc == targets[5]) & (used.point == "NEMA")].iloc[0]
    hit = (wx.valid_utc == row.valid_utc) & (wx.point == "NEMA") & (wx.issued_utc == row.issued_utc)
    assert hit.sum() == 1
    p = wx.copy()
    p.loc[hit, "temperature_2m"] += 5
    f = task.forecast(WxStub(), s, D, weather=p)
    diff = np.flatnonzero(f.to_numpy() != base.to_numpy())
    assert diff.tolist() == [5]


# --- W3: the latest issue available at the origin wins ------------------------------------------------------------


@pytest.mark.parametrize("D", ORIGINS)
def test_W3_latest_available_issue_is_used(D):
    wx = synthetic_runs(D)
    o = task.origin(D)
    used = task.weather_available(wx, D, [SYN])
    assert (used.available_utc <= o).all()
    best = wx[wx.available_utc <= o].groupby(["valid_utc", "point"]).issued_utc.max()
    got = used.set_index(["valid_utc", "point"]).issued_utc
    pd.testing.assert_series_equal(got.sort_index(), best.sort_index(), check_names=False)
    t = task.target_periods(D)
    newest_run_for_targets = wx[wx.valid_utc.isin(t)].issued_utc.max()
    assert newest_run_for_targets > got.loc[t].max(), "newer runs exist but must not be used"


# --- W4: no silent gaps ------------------------------------------------------------------------------------------


def test_W4_missing_target_hour_raises():
    D = ORIGINS[0]
    wx, s = synthetic_runs(D), demand()
    t = task.target_periods(D)[7]
    gap = (wx.valid_utc == t) & (wx.point == "VT")
    with pytest.raises(ValueError, match="missing"):
        task.forecast(WxStub(), s, D, weather=wx[~gap])
    nan = wx.copy()
    nan.loc[gap, "temperature_2m"] = np.nan
    with pytest.raises(ValueError, match="missing"):
        task.forecast(WxStub(), s, D, weather=nan)
    with pytest.raises(ValueError, match="needs weather"):
        task.forecast(WxStub(), s, D)


# --- W5: previous_day2 comes from the run we think it does (recorded, 68 days incl. fall-back) ---------------------

# Previous Runs values for these runs' hours (previous_day1 and previous_day2 alike) match no Single Runs copy.
# Most likely Open-Meteo replaced the run in one archive. Recorded 2026-12-16.
KNOWN_REPLACED_RUNS = {pd.Timestamp("2026-11-29 12:00", tz="UTC"), pd.Timestamp("2026-11-30 12:00", tz="UTC")}


def _w5(k):
    prev = pd.read_parquet(FIX / "w5_previous_runs.parquet")
    runs = pd.read_parquet(FIX / "w5_runs.parquet")
    cols = {f"{v}_previous_day{k}": v for v in config.WEATHER_VARS}
    p = prev[["valid_utc", "point", *cols]].rename(columns=cols).dropna()
    m = p.merge(runs, on=["valid_utc", "point"], suffixes=("", "_run"))
    same = np.all([m[v] == m[v + "_run"] for v in config.WEATHER_VARS], axis=0)
    matches = m[same].groupby(["valid_utc", "point"]).run_utc.apply(set)
    predicted = (p.valid_utc - pd.Timedelta(hours=24 * k)).dt.floor("6h")
    p = p.assign(predicted=predicted.to_numpy()).set_index(["valid_utc", "point"])
    return p, matches, set(runs.run_utc)


def test_W5_previous_day2_maps_to_the_run_48h_earlier():
    p, matches, have = _w5(2)
    assert p.index.get_level_values(0).normalize().nunique() >= 60
    assert pd.Timestamp("2026-11-01 06:00", tz="UTC") in p.index.get_level_values(0)  # fall-back day covered
    assert (p.predicted.to_numpy() == W.pd2_issued(p.index.get_level_values(0))).all()
    exact = older = unmatched = 0
    for key, pred in p.predicted.items():
        ms = matches.get(key, set())
        if pred in ms:
            exact += 1  # a newer run may coincide on all 5 values; the predicted run is still a match
        elif ms:
            assert max(ms) < pred, f"{key}: only a NEWER run than predicted matches {ms}"
            assert pred not in have, f"{key}: predicted run exists but an older one was used"
            older += 1
        else:
            assert pred in KNOWN_REPLACED_RUNS, f"{key}: no run matches"
            unmatched += 1
    n = len(p)
    assert exact / n >= 0.98 and unmatched / n <= 0.01, (exact, older, unmatched, n)


def _origins_in_window(p):
    lo, hi = p.index.get_level_values(0).min(), p.index.get_level_values(0).max()
    D, out = dt.date(2026, 9, 30), []
    while D < dt.date(2026, 12, 6):
        t = task.target_periods(D)
        if t[0] >= lo and t[-1] <= hi:
            out.append(D)
        D += dt.timedelta(days=1)
    return out


def _source_run(key, pred, matches):
    """The run a value came from, as pessimistically as the data allows.
    - predicted run matches: that run (a newer run with identical values carries the same information);
    - only other runs match: the newest of them;
    - nothing matches (replaced run): one cycle newer than predicted."""
    ms = matches.get(key, set())
    if pred in ms:
        return pred
    return max(ms) if ms else pred + config.RUN_CYCLE


def test_W5_previous_day2_was_available_at_every_origin_including_dst():
    p, matches, _ = _w5(2)
    origins = _origins_in_window(p)
    assert dt.date(2026, 10, 31) in origins and dt.date(2026, 11, 1) in origins  # 25-hour target, origin on fall-back
    for D in origins:
        t = task.target_periods(D)
        for point in ("NEMA", "VT"):
            for h in t:
                key = (h, point)
                run = _source_run(key, p.predicted.loc[key], matches)
                assert run + config.GFS_AVAILABILITY_LAG <= task.origin(D), (D, h, point, run)


def test_W5_previous_day1_would_have_leaked():
    p, matches, _ = _w5(1)
    counts = []
    for D in _origins_in_window(p):
        t = task.target_periods(D)
        key = [(h, "NEMA") for h in t]
        late = [_source_run(k, p.predicted.loc[k], matches) + config.GFS_AVAILABILITY_LAG > task.origin(D) for k in key]
        counts.append(sum(late))
    # at least half the target hours leak on every day; 17+ on all but days with a missing run (2026-11-23: 12)
    assert min(counts) >= 12 and np.mean(np.array(counts) >= 17) >= 0.95, counts


def test_pd2_availability_holds_for_every_origin_2024_2026():
    D = dt.date(2024, 1, 1)
    worst = pd.Timedelta(days=1)
    while D <= dt.date(2026, 12, 31):
        t = task.target_periods(D)
        _, available = W.stamps(config.PD2, t)
        worst = min(worst, task.origin(D) - available.max())
        D += dt.timedelta(days=1)
    assert worst >= pd.Timedelta(hours=5), worst


# --- W6: the oracle cannot reach the live path --------------------------------------------------------------------


def test_W6_oracle_is_off_by_default_and_absent_from_tick():
    assert inspect.signature(task.weather_available).parameters["oracle"].default is False
    assert inspect.signature(task.forecast).parameters["oracle"].default is False
    for live in ("tick.py", "tick_weather.py"):
        assert "oracle" not in (ROOT / "src" / live).read_text(), live
    D = ORIGINS[0]
    wx = synthetic_runs(D)
    assert len(task.weather_available(wx, D, [SYN], oracle=True)) > len(task.weather_available(wx, D, [SYN]))


# --- W7: the demand cutoff still holds, and models without weather are untouched ------------------------------------


@pytest.mark.parametrize("D", ORIGINS)
def test_W7_demand_after_cutoff_cannot_change_weather_forecast(D):
    wx, s = synthetic_runs(D), demand()
    base = task.forecast(WxStub(), s, D, weather=wx)
    after = s.index > task.cutoff(D)
    changed = s.copy()
    changed[after] = 99999.0
    for p in (changed, s[~after]):
        assert np.array_equal(task.forecast(WxStub(), p, D, weather=wx).to_numpy(), base.to_numpy())


def test_W7_models_without_weather_ignore_it():
    s, D = demand(), dt.date(2025, 5, 20)
    wx = synthetic_runs(D)
    for m in (SeasonalNaive(), MSTLModel()):
        a = task.forecast(m, s, D)
        b = task.forecast(m, s, D, weather=wx)
        assert a.to_numpy().tobytes() == b.to_numpy().tobytes()
    lgb = LightGBMModel(s, pd.Series(False, index=s.index), first_origin=dt.date(2025, 1, 16), rounds=20)
    a = task.forecast(lgb, s, D)
    assert a.to_numpy().tobytes() == task.forecast(lgb, s, D, weather=wx).to_numpy().tobytes()


# --- W8: availability lags stay conservative -----------------------------------------------------------------------


def test_W8_availability_lags_exceed_measured_delays():
    m = json.loads((FIX / "weather_availability.json").read_text())
    margin = pd.Timedelta(minutes=m["margin_minutes"])
    gfs = pd.Timedelta(minutes=max(x["delay_minutes"] for x in m["gfs"]))
    ecmwf = pd.Timedelta(minutes=max(x["delay_minutes"] for x in m["ecmwf"]))
    assert config.GFS_AVAILABILITY_LAG >= gfs + margin
    assert config.ECMWF_AVAILABILITY_LAG >= ecmwf + margin
    assert config.ERA5_AVAILABILITY_LAG >= pd.Timedelta(days=6) + margin


# --- module behaviour --------------------------------------------------------------------------------------------


def response(variables, hours=3, start="2025-01-01T00:00", lat=42.25, lon=-71.0, nulls=()):
    t = pd.date_range(start, periods=hours, freq="h").strftime("%Y-%m-%dT%H:%M").tolist()
    h = {"time": t} | {v: [None if i in nulls else 1.0 + i for i in range(hours)] for v in variables}
    return json.dumps({"latitude": lat, "longitude": lon, "utc_offset_seconds": 0, "hourly": h}).encode()


def test_parse_era5_stamps_and_drops_empty_hours():
    df = W.parse(response(config.WEATHER_VARS, nulls=(2,)), "NEMA", config.ERA5)
    assert len(df) == 2 and list(df.columns) == W.COLUMNS
    assert (df.issued_utc == df.valid_utc).all()
    assert (df.available_utc == df.valid_utc + config.ERA5_AVAILABILITY_LAG).all()
    assert str(df.valid_utc.dt.tz) == "UTC"


def test_parse_pd2_stamps():
    names = [v + W.PD2_SUFFIX for v in config.WEATHER_VARS]
    df = W.parse(response(names, hours=8, start="2025-03-09T00:00"), "VT", config.PD2)
    expect = (df.valid_utc - pd.Timedelta(hours=48)).dt.floor("6h")
    assert (df.issued_utc == expect).all()
    assert (df.available_utc == expect + config.GFS_AVAILABILITY_LAG).all()
    assert df.temperature_2m.tolist() == [1.0 + i for i in range(8)]


def test_rate_limiter_waits_when_window_is_full():
    now, slept = [0.0], []
    lim = W.RateLimiter(10, clock=lambda: now[0], sleep=lambda s: (slept.append(s), now.__setitem__(0, now[0] + s)))
    for _ in range(3):
        lim.wait(4)
    assert slept and sum(slept) >= 59


def test_estimated_cost_matches_measured():
    assert W.estimated_cost(8, 5, 2905) == pytest.approx(830, rel=0.01)
    assert W.estimated_cost(1, 10, 2176) == pytest.approx(155.4, rel=0.01)
    assert W.estimated_cost(1, 15, 7) == pytest.approx(1.5)
    assert W.estimated_cost(1, 1, 3) == 1.0


class FakeResp:
    def __init__(self, body, status=200):
        self.content, self.status_code, self.headers, self.text = (
            body,
            status,
            {"X-RateLimit-Cost": "1.0"},
            body.decode(),
        )


def test_backfill_writes_raw_bytes_and_is_resumable(tmp_path, monkeypatch):
    monkeypatch.setattr(W, "WEATHER_POINTS", {"NEMA": (42.36, -71.06)})
    monkeypatch.setattr(W, "ERA5_START", dt.date(2025, 12, 30))
    calls = []

    def get(url, params, timeout):
        calls.append(params)
        return FakeResp(response(config.WEATHER_VARS, hours=24 * 3))

    lim = W.RateLimiter(1e9, sleep=lambda s: None)
    files = W.backfill(config.ERA5, dt.date(2026, 1, 1), root=tmp_path, get=get, limiter=lim)
    assert len(files) == 2 and len(calls) == 2  # one per calendar year
    assert gzip.decompress(files[0].read_bytes()) == response(config.WEATHER_VARS, hours=24 * 3)
    assert W.backfill(config.ERA5, dt.date(2026, 1, 1), root=tmp_path, get=get, limiter=lim) == []
    assert len(calls) == 2
    assert len(W.build_clean(tmp_path, tmp_path / "clean")) > 0
    assert W.build_clean(tmp_path, tmp_path / "clean") == []  # second build changes nothing


def test_backfill_writes_nothing_for_a_bad_response(tmp_path, monkeypatch):
    monkeypatch.setattr(W, "WEATHER_POINTS", {"NEMA": (42.36, -71.06)})
    monkeypatch.setattr(W, "ERA5_START", dt.date(2026, 1, 1))
    lim = W.RateLimiter(1e9, sleep=lambda s: None)
    bad = json.dumps({"hourly": {"time": ["2026-01-01T00:00"], "temperature_2m": []}}).encode()
    with pytest.raises(ValueError):
        W.backfill(config.ERA5, dt.date(2026, 1, 1), root=tmp_path, get=lambda *a, **k: FakeResp(bad), limiter=lim)
    with pytest.raises(RuntimeError):
        W.backfill(
            config.ERA5, dt.date(2026, 1, 1), root=tmp_path, get=lambda *a, **k: FakeResp(b"no", 400), limiter=lim
        )
    assert not list(tmp_path.rglob("*.gz")) and not (tmp_path / "manifest.jsonl").exists()


def test_committed_backfill_matches_manifest_and_clean_table():
    entries = W.read_manifest()
    assert {e["source"] for e in entries} == {config.ERA5, config.PD2}
    import hashlib

    for e in entries:
        body = gzip.decompress((config.WEATHER_BACKFILL_DIR / e["file"]).read_bytes())
        assert hashlib.sha256(body).hexdigest() == e["sha256_body"], e["file"]
    df = W.read_clean()
    assert not df.duplicated(W.KEY).any()
    era5 = df[df.source == config.ERA5]
    assert era5.valid_utc.min() <= pd.Timestamp(config.ERA5_START, tz="UTC")
    assert W.coverage(df, config.PD2).loc[dt.date(2024, 1, 21)]
