import datetime as dt
from pathlib import Path

# Paths
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
BULK_DIR = RAW_DIR / "bulk"
API_DIR = RAW_DIR / "api"
CLEAN_DIR = DATA_DIR / "clean"
BACKTEST_DIR = DATA_DIR / "backtest"
FORECASTS_DIR = ROOT / "forecasts"
MODELS_DIR = ROOT / "models"
SCORES_DIR = ROOT / "scores"
STATE_DIR = ROOT / "state"
FIGURES_DIR = ROOT / "docs" / "figures"
TICK_COMMIT_PATHS = ["data/clean", "data/raw/api", "forecasts", "scores", "models", "state"]

# Forecast task (America/New_York wall clock)
TZ = "America/New_York"
ORIGIN_TIME = dt.time(10, 0)
DATA_DELAY = dt.timedelta(hours=2)
CUTOFF_TIME = (dt.datetime.combine(dt.date.min, ORIGIN_TIME) - DATA_DELAY).time()

# Live tick deadlines (ET)
CAPTURE_FROM = dt.time(8, 30)
FORECAST_FROM = dt.time(9, 0)
REDUCED_INPUTS_FROM = dt.time(9, 40)
LATE_FROM = ORIGIN_TIME
NO_BENCHMARK_FROM = dt.time(17, 0)
SCORE_DELAY = dt.timedelta(hours=24)

# EIA sources
BA = "ISNE"
BULK_URL = "https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/"
BULK_FIRST_HALF = (2015, 7)
API_URL = "https://api.eia.gov/v2/electricity/rto/region-data/data/"
API_PAGE_SIZE = 5000  # EIA v2 hard cap per request
HTTP_RETRIES = 3
BULK_TIMEOUT_S = 600
API_TIMEOUT_S = 120
SNAPSHOT_DAYS = 45
TICK_PULL_DAYS = 2

# Data quality
SPIKE_FACTOR = 1.5
QUALITY_PRINT_ITEMS = 12

# Models
NAIVE_LAG_DAYS = 7
MSTL_WEEKS = 8
MSTL_SEASON_LENGTHS = [24, 168]
MSTL_MAX_WORKERS = 8
HOLIDAY_RANGE = ("2010-01-01", "2035-12-31")
LGB_FIRST_ORIGIN = dt.date(2015, 7, 16)
LGB_FIRST_ORIGIN_OFFSET = dt.timedelta(days=15)  # live: first origin = first data day + offset
LGB_FEATURE_SET = "v2"  # chosen on dev only
LGB_ROUNDS = 600
LGB_PARAMS = {
    "objective": "l1",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_data_in_leaf": 50,
    "feature_fraction": 0.9,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "seed": 0,
    "deterministic": True,
    "force_row_wise": True,
    "num_threads": 4,
    "verbose": -1,
}

# Backtest
BACKTEST_FIRST_ORIGIN = dt.date(2019, 1, 1)
DEV_END = dt.date(2021, 12, 31)  # last dev target day
SEASONS = {
    12: "winter",
    1: "winter",
    2: "winter",
    3: "spring",
    4: "spring",
    5: "spring",
    6: "summer",
    7: "summer",
    8: "summer",
    9: "fall",
    10: "fall",
    11: "fall",
}
