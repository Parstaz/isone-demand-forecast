import datetime as dt
import shutil
from pathlib import Path

from streamlit.testing.v1 import AppTest

from src import tick
from tests.test_tick import World, _forecast_file, et

REPO = Path(__file__).resolve().parents[1]
APP = REPO / "app.py"


def test_app_renders_on_the_repo_state():
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception
    assert any("Backtest" in h.value for h in at.header)


def test_app_renders_with_forecast_capture_and_scores(tmp_path):
    """Populate a fake repo with the tick's own outputs, then render the app against it."""
    now = et("2026-01-20 09:15")
    w = World(tmp_path, "2026-01-01", now)
    _forecast_file(tmp_path, dt.date(2026, 1, 16))
    _forecast_file(tmp_path, dt.date(2026, 1, 17), late=True)
    tick.run(w.ctx(now))  # scores the 16th/17th, captures ISO-NE for the 20th, forecasts the 21st
    shutil.copy(APP, tmp_path / "app.py")
    (tmp_path / "data" / "backtest").mkdir(parents=True)
    shutil.copy(REPO / "data" / "backtest" / "metrics.json", tmp_path / "data" / "backtest" / "metrics.json")
    at = AppTest.from_file(str(tmp_path / "app.py"), default_timeout=60).run()
    assert not at.exception
    assert any("Days scored" in m.label for m in at.metric)


def test_app_never_calls_eia_trains_or_injects_css():
    src = APP.read_text()
    for forbidden in ("api.eia.gov", "import lightgbm", "from src", "import src", "unsafe_allow_html", "st.html", "<style"):
        assert forbidden not in src, forbidden
