import json

import pandas as pd
import pytest
import requests

from src import clean, ingest
from src.clean import Source, operating_date, replay, to_local


def ts(s):
    return pd.Series(pd.to_datetime([s] if isinstance(s, str) else s, utc=True))


# ---------------------------------------------------------------- time conversion
def test_hour_ending_utc_to_local_spring_forward():
    # 2026-03-08: clocks jump 02:00 EST -> 03:00 EDT at 07:00 UTC
    loc = to_local(ts(["2026-03-08T06:00", "2026-03-08T07:00"]))
    assert [x.isoformat() for x in loc] == ["2026-03-08T01:00:00-05:00", "2026-03-08T03:00:00-04:00"]


def test_hour_ending_utc_to_local_fall_back():
    # 2026-11-01: clocks fall back 02:00 EDT -> 01:00 EST at 06:00 UTC; local 01:00 occurs twice
    loc = to_local(ts(["2026-11-01T05:00", "2026-11-01T06:00", "2026-11-01T07:00"]))
    assert [x.isoformat() for x in loc] == ["2026-11-01T01:00:00-04:00", "2026-11-01T01:00:00-05:00", "2026-11-01T02:00:00-05:00"]


@pytest.mark.parametrize("day,hours", [("2026-03-08", 23), ("2026-11-01", 25), ("2026-07-15", 24)])
def test_operating_day_hour_count_on_dst_days(day, hours):
    periods = pd.Series(pd.date_range("2026-01-01", "2026-12-31", freq="h", tz="UTC"))
    assert (operating_date(periods) == pd.Timestamp(day).date()).sum() == hours


def test_operating_date_around_midnight():
    # hour ending 00:00 EST Dec 2 (= 05:00 UTC) is HE24 of Dec 1; the next hour is HE1 of Dec 2
    od = operating_date(ts(["2026-12-02T04:00", "2026-12-02T05:00", "2026-12-02T06:00"]))
    assert list(od) == [pd.Timestamp("2026-12-01").date()] * 2 + [pd.Timestamp("2026-12-02").date()]
    # summer (EDT): midnight is 04:00 UTC
    od = operating_date(ts(["2026-07-02T04:00", "2026-07-02T05:00"]))
    assert list(od) == [pd.Timestamp("2026-07-01").date(), pd.Timestamp("2026-07-02").date()]


# ---------------------------------------------------------------- revision log
def src(kind, name, pulled, rows):
    df = pd.DataFrame(rows, columns=["period_utc", "demand_mwh", "isone_forecast_archived_mwh"])
    df["period_utc"] = pd.to_datetime(df.period_utc, utc=True)
    return Source(kind, name, pd.Timestamp(pulled, tz="UTC"), df.astype({"demand_mwh": float, "isone_forecast_archived_mwh": float}))


def test_revision_log_catches_changed_value():
    a = src("api", "pull1", "2026-12-01T12:00", [("2026-12-01T06:00", 11000, 11100), ("2026-12-01T07:00", 11500, 11400)])
    b = src("api", "pull2", "2026-12-02T12:00", [("2026-12-01T06:00", 11000, 11100), ("2026-12-01T07:00", 11650, 11400)])
    state, rev = replay([a, b])
    assert len(rev) == 1
    r = rev.iloc[0]
    assert (r.period_utc, r.column, r.old_value, r.new_value, r.kind) == (pd.Timestamp("2026-12-01T07:00", tz="UTC"), "demand_mwh", 11500, 11650, "changed")
    assert r.pulled_at_utc == pd.Timestamp("2026-12-02T12:00", tz="UTC")
    assert state.loc[pd.Timestamp("2026-12-01T07:00", tz="UTC"), "demand_mwh"] == 11650
    assert state.loc[pd.Timestamp("2026-12-01T07:00", tz="UTC"), "first_seen"] == pd.Timestamp("2026-12-01T12:00", tz="UTC")
    assert state.loc[pd.Timestamp("2026-12-01T07:00", tz="UTC"), "last_updated"] == pd.Timestamp("2026-12-02T12:00", tz="UTC")


def test_api_overrides_bulk_but_bulk_never_overrides_api_and_drops_are_logged():
    b1 = src("bulk", "b1", "2026-12-01T00:00", [("2026-11-30T06:00", 100, 90), ("2026-11-30T07:00", 200, None)])
    a1 = src("api", "a1", "2026-12-01T01:00", [("2026-11-30T06:00", 101, 90), ("2026-11-30T07:00", None, 210)])
    b2 = src("bulk", "b2", "2026-12-02T00:00", [("2026-11-30T06:00", 100, 90)])
    state, rev = replay([b1, a1, b2])
    t6, t7 = pd.Timestamp("2026-11-30T06:00", tz="UTC"), pd.Timestamp("2026-11-30T07:00", tz="UTC")
    assert state.loc[t6, "demand_mwh"] == 101 and state.loc[t6, "source"] == "api"
    assert state.loc[t7, "demand_mwh"] == 200  # dropped value kept, not silently blanked
    assert set(zip(rev.kind, rev.column)) == {("changed", "demand_mwh"), ("dropped", "demand_mwh"), ("filled", "isone_forecast_archived_mwh")}
    assert (rev.source_name == "b2").sum() == 0


def test_replay_twice_is_idempotent():
    a = src("api", "p", "2026-12-01T12:00", [("2026-12-01T06:00", 1, 2)])
    _, rev = replay([a, a])
    assert rev.empty


# ---------------------------------------------------------------- incomplete pull writes nothing
class FakeResp:
    def __init__(self, body, status=200):
        self.content, self.status_code = json.dumps(body).encode(), status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code}")


def page(total, n, start=0):
    return {"response": {"total": str(total), "data": [{"period": f"2026-12-01T{(start + i) % 24:02d}", "respondent": "ISNE",
                                                        "type": "D", "value": str(10000 + i)} for i in range(n)]}}


@pytest.fixture
def no_wait(monkeypatch, tmp_path):
    monkeypatch.setattr(ingest.time, "sleep", lambda s: None)
    monkeypatch.setenv("EIA_API_KEY", "test-key")
    return tmp_path / "api"


def test_incomplete_pull_writes_nothing_short_page(no_wait):
    get = lambda url, params, timeout: FakeResp(page(total=10, n=7))  # API says 10 rows, sends 7
    with pytest.raises(ingest.IncompletePull):
        ingest.pull_api(days=2, out_dir=no_wait, get=get)
    assert not no_wait.exists() or not any(no_wait.rglob("*"))


def test_failed_second_page_writes_nothing(no_wait, monkeypatch):
    monkeypatch.setattr(ingest, "PAGE", 5)
    calls = []

    def get(url, params, timeout):
        calls.append(params["offset"])
        if params["offset"] == 0:
            return FakeResp(page(total=8, n=5))
        return FakeResp({}, status=503)  # second page never succeeds

    with pytest.raises(requests.HTTPError):
        ingest.pull_api(days=2, out_dir=no_wait, get=get)
    assert calls == [0, 5, 5, 5, 5]  # 1 try + 3 retries on the failing page
    assert not no_wait.exists() or not any(no_wait.rglob("*"))


def test_complete_pull_writes_pages_unchanged(no_wait, monkeypatch):
    import gzip
    monkeypatch.setattr(ingest, "PAGE", 5)
    bodies = {0: FakeResp(page(8, 5)), 5: FakeResp(page(8, 3, start=5))}
    paths = ingest.pull_api(days=2, out_dir=no_wait, get=lambda url, params, timeout: bodies[params["offset"]])
    assert [gzip.decompress(p.read_bytes()) for p in paths] == [bodies[0].content, bodies[5].content]
    assert b"test-key" not in b"".join(p.read_bytes() for p in paths)


def test_bulk_line_filter_keeps_lines_verbatim():
    content = b'"Balancing Authority","Demand (MW)"\nISNE,"12,345"\nISNEX,1\nNYIS,ISNE\nISNE,7\r\n'
    out, n = ingest.extract_ba_lines(content)
    assert n == 2 and out == b'"Balancing Authority","Demand (MW)"\nISNE,"12,345"\nISNE,7\r\n'
