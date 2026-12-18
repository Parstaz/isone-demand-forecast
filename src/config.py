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

# Weather (Open-Meteo; see docs/WEATHER_PLAN.md). Nothing above this block depends on it.
WEATHER_RAW_DIR = RAW_DIR / "weather"
WEATHER_BACKFILL_DIR = WEATHER_RAW_DIR / "backfill"
WEATHER_CLEAN_DIR = CLEAN_DIR / "weather"
WEATHER_POINTS = {  # one per ISO-NE load zone, at its main load centre: (lat, lon)
    "ME": (43.66, -70.26),  # Portland
    "NH": (42.99, -71.46),  # Manchester
    "VT": (44.48, -73.21),  # Burlington
    "CT": (41.76, -72.68),  # Hartford
    "RI": (41.82, -71.41),  # Providence
    "SEMA": (41.64, -70.93),  # New Bedford
    "WCMA": (42.26, -71.80),  # Worcester
    "NEMA": (42.36, -71.06),  # Boston
}
WEATHER_VARS = ["temperature_2m", "dew_point_2m", "cloud_cover", "shortwave_radiation", "wind_speed_10m"]
WEATHER_V1_VARS = ["temperature_2m", "dew_point_2m"]  # feature set v1: temperature and humidity groups only
ERA5_URL = "https://archive-api.open-meteo.com/v1/archive"
PREVIOUS_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
SINGLE_RUNS_URL = "https://single-runs-api.open-meteo.com/v1/forecast"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
WX_MODEL = "gfs_global"  # the only forecast model used for modelling
ERA5 = "era5"
PD2 = f"{WX_MODEL}_pd2"  # Previous Runs API, <var>_previous_day2
ERA5_START = dt.date(
    2015, 6, 1
)  # before the first LightGBM origin (2015-07-16), so lightgbm_wx trains on the same origins as v2
PD2_START = dt.date(2023, 12, 1)  # variant (b) scores from 2024-01-22; GFS has all variables from 2024-01-21
PD2_DEV_CHECK = (dt.date(2021, 3, 24), dt.date(2021, 12, 31))  # temperature-only forecast-error check (dev only)
# A value counts as available only at valid_utc + ERA5_AVAILABILITY_LAG. Measured lag on 2026-12-15: about 6 days.
ERA5_AVAILABILITY_LAG = dt.timedelta(days=7)
PD2_LEAD = dt.timedelta(hours=48)  # previous_day2 at valid t comes from the run initialised at floor(t - 48 h)
RUN_CYCLE = dt.timedelta(hours=6)
# Run initialisation -> available on Open-Meteo. Measured max 6 h 20 min (GFS) and 8 h 04 min (ECMWF), plus margin.
GFS_AVAILABILITY_LAG = dt.timedelta(hours=7)
ECMWF_AVAILABILITY_LAG = dt.timedelta(hours=9)
WX_DEGREE_DAY_BASE_C = 18.3  # 65 F, the usual degree-day base
# Stage 2 runs the weather backtest on the development period only. While True, no test-period target can be computed.
WEATHER_TEST_PERIOD_LOCKED = True
# Live weather step in the tick (previous_day2 fetch, lightgbm_wx, freshest-run logging). Off: nothing goes live yet.
WEATHER_LIVE_ENABLED = False
WEATHER_LIVE_DIR = WEATHER_RAW_DIR / "live"
FRESHEST_MODELS = {"gfs_global": "ncep_gfs013", "ecmwf_ifs025": "ecmwf_ifs025"}  # Forecast API model -> meta.json name
META_URL = "https://api.open-meteo.com/data/{}/static/meta.json"
OPEN_METEO_COST_PER_MINUTE = 500  # free tier allows 600 per minute; stay below it
OPEN_METEO_TIMEOUT_S = 300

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
