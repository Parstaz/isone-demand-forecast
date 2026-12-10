import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import forecast_task as task
from src.clean import parse_bulk_extract
from src.models import FEATURE_SETS, NEW_FEATURES, LightGBMModel, MSTLModel, SeasonalNaive, features

ROOT = Path(__file__).resolve().parents[1]


def synthetic(start="2018-01-01", end="2019-06-01", seed=0):
    idx = pd.date_range(start, end, freq="h", tz="UTC", name="period_utc")
    k = np.arange(len(idx))
    y = 14000 + 2000 * np.sin(2 * np.pi * (k - 9) / 24) + 800 * np.sin(2 * np.pi * k / 168) + 1500 * np.cos(2 * np.pi * k / 8766)
    y = y + np.random.default_rng(seed).normal(0, 150, len(idx))
    return pd.Series(y, index=idx, name="demand_mwh")


# ---------------------------------------------------------------- task definition
def test_origin_cutoff_and_targets_on_dst_days():
    D = dt.date(2026, 3, 7)  # target day 2026-03-08 = spring forward
    assert task.origin(D) == pd.Timestamp("2026-03-07T15:00Z")  # 10:00 EST
    assert task.cutoff(D) == pd.Timestamp("2026-03-07T13:00Z")  # 08:00 EST
    t = task.target_periods(D)
    assert len(t) == 23 and t[0] == pd.Timestamp("2026-03-08T06:00Z") and t[-1] == pd.Timestamp("2026-03-09T04:00Z")
    D = dt.date(2026, 3, 8)  # origin ON spring-forward day: 10:00 EDT
    assert task.origin(D) == pd.Timestamp("2026-03-08T14:00Z") and task.cutoff(D) == pd.Timestamp("2026-03-08T12:00Z")
    assert len(task.target_periods(dt.date(2026, 10, 31))) == 25
    assert len(task.target_periods(dt.date(2026, 7, 1))) == 24


def test_available_stops_at_hour_ending_0800_local():
    s = synthetic("2026-06-01", "2026-06-10")
    a = task.available(s, dt.date(2026, 6, 5))
    assert a.index[-1] == pd.Timestamp("2026-06-05T12:00Z")  # 08:00 EDT


# ---------------------------------------------------------------- no leakage
def perturbations(s, D):
    c = task.cutoff(D)
    after = s.index > c
    rng = np.random.default_rng(1)
    changed = s.copy(); changed[after] = rng.uniform(0, 50000, after.sum())
    nan = s.copy(); nan[after] = np.nan
    return {"changed": changed, "nan": nan, "deleted": s[~after]}


MODELS = {
    "seasonal_naive": lambda s: SeasonalNaive(),
    "mstl": lambda s: MSTLModel(),
    "lightgbm_v1": lambda s: LightGBMModel(s, pd.Series(False, index=s.index), first_origin=dt.date(2018, 1, 16), rounds=60, feature_set="v1"),
    "lightgbm_v2": lambda s: LightGBMModel(s, pd.Series(False, index=s.index), first_origin=dt.date(2018, 1, 16), rounds=60, feature_set="v2"),
}


@pytest.mark.parametrize("D", [dt.date(2019, 3, 9), dt.date(2019, 5, 20)])  # 23-hour target day, ordinary day
@pytest.mark.parametrize("name", list(MODELS))
def test_no_leakage(name, D):
    s = synthetic()
    base = task.forecast(MODELS[name](s), s, D)
    assert base.notna().all()
    for kind, p in perturbations(s, D).items():
        f = task.forecast(MODELS[name](p), p, D)
        assert np.array_equal(f.to_numpy(), base.to_numpy()), f"{name}: forecast changed when data after the cutoff was {kind}"


@pytest.mark.parametrize("D", [dt.date(2019, 3, 10), dt.date(2019, 3, 9), dt.date(2019, 5, 20)])  # origin on a DST day, before one, ordinary
def test_every_feature_ignores_data_after_cutoff(D):
    """Feature-level leakage check, covering every feature in every set (incl. the partial-day and target-aligned ones)."""
    s = synthetic()
    targets = task.target_periods(D)
    base = features(task.available(s, D), D, targets)
    assert list(base.columns) == FEATURE_SETS["v2"] and set(FEATURE_SETS["v1"]) <= set(base.columns)
    assert base[NEW_FEATURES].notna().all().all(), "new features must be populated, or the check below is vacuous"
    for kind, p in perturbations(s, D).items():
        # pass the FULL perturbed series: the truncation inside forecast_task.available() is what's being tested
        f = features(task.available(p, D), D, targets)
        pd.testing.assert_frame_equal(f, base, check_exact=True, obj=f"features with data after cutoff {kind}")


def test_partial_day_features_use_day_D_up_to_cutoff():
    """Other side of the boundary: the new day-D features do respond to the last available hour (08:00 ET on D)."""
    s, D = synthetic(), dt.date(2019, 5, 20)
    targets = task.target_periods(D)
    base = features(task.available(s, D), D, targets)
    p = s.copy(); p[task.cutoff(D)] += 3000
    f = features(task.available(p, D), D, targets)
    changed = [c for c in NEW_FEATURES if not np.array_equal(f[c].to_numpy(), base[c].to_numpy())]
    assert changed == ["dpart_mean", "dpart_ratio_Dm7", "dpart_ratio_Dm1", "last_minus_Dm7"]


def test_target_aligned_lags_are_same_weekday_as_target():
    s, D = synthetic(), dt.date(2019, 5, 20)
    targets = task.target_periods(D)
    f = features(task.available(s, D), D, targets)
    for k in (7, 14):
        src = task.shift_local(targets, k)
        weekday = lambda p: (p - pd.Timedelta(hours=1)).tz_convert(task.TZ).day_of_week  # weekday of the operating day
        assert (weekday(src) == weekday(targets)).all()
        assert np.array_equal(f[f"lag_T{k}"].to_numpy(), s.reindex(src).to_numpy())
        assert ((targets - src) == pd.Timedelta(days=k)).all()  # no DST change in May: exactly k*24 h earlier


@pytest.mark.parametrize("name", ["mstl", "lightgbm_v1", "lightgbm_v2"])
def test_last_available_hour_is_used(name):
    """Sanity check on the other side of the boundary: the hour AT the cutoff does reach the model."""
    s, D = synthetic(), dt.date(2019, 5, 20)
    base = task.forecast(MODELS[name](s), s, D)
    p = s.copy(); p[task.cutoff(D)] += 3000
    assert not np.array_equal(task.forecast(MODELS[name](p), p, D).to_numpy(), base.to_numpy())


def test_lightgbm_is_deterministic():
    s, D = synthetic(), dt.date(2019, 5, 20)
    a, b = (task.forecast(MODELS["lightgbm_v2"](s), s, D) for _ in range(2))
    assert np.array_equal(a.to_numpy(), b.to_numpy())


# ---------------------------------------------------------------- Day-2 fixes
def test_bulk_demand_uses_adjusted_and_flags_imputed(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text('"UTC Time at End of Hour","Demand Forecast (MW)","Demand (MW)","Demand (MW) (Imputed)","Demand (MW) (Adjusted)"\n'
                 '05/24/2016 8:00:00 PM,"14,500","14,480",,"14,480"\n'
                 '05/24/2016 9:00:00 PM,"14,600",,"14,550","14,550"\n')
    d = parse_bulk_extract(p)
    assert d.demand_mwh.tolist() == [14480.0, 14550.0] and d.is_imputed.tolist() == [False, True]


def test_pipeline_never_reads_one_off_target_check_data():
    for f in (ROOT / "src").glob("*.py"):
        assert "api_target_check" not in f.read_text(), f.name
