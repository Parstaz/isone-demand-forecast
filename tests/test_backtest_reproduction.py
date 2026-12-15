import datetime as dt

import numpy as np
import pandas as pd
import pytest

from src import config
from src import forecast_task as task
from src.backtest import load
from src.models import LightGBMModel, MSTLModel, SeasonalNaive

# summer; target is the 25-hour fall-back day; origin on the spring-forward day
ORIGINS = [dt.date(2022, 8, 15), dt.date(2024, 11, 2), dt.date(2025, 3, 9)]
MODELS = ["seasonal_naive", "mstl", "lightgbm_v1", "lightgbm_v2"]


@pytest.fixture(scope="module")
def setup():
    series, imputed, _ = load()
    expected = pd.read_parquet(config.BACKTEST_DIR / "forecasts.parquet")
    models = {
        "seasonal_naive": SeasonalNaive(),
        "mstl": MSTLModel(),
        "lightgbm_v1": LightGBMModel(series, imputed, feature_set="v1"),
        "lightgbm_v2": LightGBMModel(series, imputed, feature_set="v2"),
    }
    return series, expected, models


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("D", ORIGINS)
def test_forecast_reproduces_backtest(setup, D, name):
    series, expected, models = setup
    f = task.forecast(models[name], series, D)
    exp = expected[(expected.model == name) & (expected.origin_date == D)].sort_values("period_utc")
    assert len(exp) in (23, 24, 25)
    assert f.index.equals(pd.DatetimeIndex(exp.period_utc, name="period_utc"))
    if name == "mstl":
        # MSTL differs in the last bits between macOS and Linux (cross-platform float differences); it is backtest-only.
        np.testing.assert_allclose(f.to_numpy(), exp.forecast.to_numpy(), rtol=1e-9, atol=0)
    else:
        assert f.to_numpy().tobytes() == exp.forecast.to_numpy().tobytes()
