"""ISO-NE day-ahead demand forecast: live dashboard.

    streamlit run app.py

Reads only small files committed by the tick job (state/, forecasts/, scores/, data/backtest/metrics.json).
Never calls EIA, never trains anything. Theme (light/dark) comes from .streamlit/config.toml; no custom CSS.
"""
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
ET = "America/New_York"
NAMES = {"lightgbm": "LightGBM (ours)", "seasonal_naive": "Seasonal naive", "isone": "ISO-NE (frozen capture)",
         "mstl": "MSTL", "lightgbm_v1": "LightGBM, old features", "lightgbm_v2": "LightGBM (ours)",
         "isone_archived": "ISO-NE (archived, may be revised)"}

st.set_page_config(page_title="ISO-NE day-ahead demand", layout="wide")


@st.cache_data
def _read(path: str, mtime: float, kind: str):
    return json.loads(Path(path).read_text()) if kind == "json" else pd.read_parquet(path)


def _load(rel, kind):
    p = ROOT / rel
    # the cache key includes the absolute path and modification time, so a new tick's files show up immediately
    return _read(str(p), p.stat().st_mtime, kind) if p.exists() else None


def load_json(rel):
    return _load(rel, "json")


def load_parquet(rel):
    return _load(rel, "parquet")


def latest_file(folder):
    files = sorted((ROOT / folder).glob("*.parquet"))
    return files[-1].relative_to(ROOT).as_posix() if files else None


def fmt_et(ts):
    if ts is None or pd.isna(ts):
        return "–"
    return pd.Timestamp(ts).tz_convert(ET).strftime("%a %b %d, %H:%M ET")


# ---------------------------------------------------------------- header
st.title("ISO New England: day-ahead hourly demand forecast")
st.caption("A research project, not an operational forecast. Forecasts are made each morning before 10:00 ET for every hour "
           "of the next day, from past demand only, and frozen in git before the day starts.")

status = load_json("state/status.json") or {}
c1, c2, c3 = st.columns(3)
c1.metric("Latest demand hour (hour ending)", fmt_et(status.get("latest_demand_hour_utc")))
c2.metric("Data as of", fmt_et(status.get("last_tick_with_changes_utc")))
c3.metric("Last tick that changed something", fmt_et(status.get("last_tick_with_changes_utc")))
if status.get("actions"):
    st.caption("Last tick: " + "; ".join(status["actions"]))

# ---------------------------------------------------------------- tomorrow
st.header("Latest forecast")
lf = latest_file("forecasts/live")
if lf is None:
    st.info("No live forecast yet.")
else:
    f = load_parquet(lf)
    target = str(f.target_date.iloc[0])
    cap = load_parquet(f"forecasts/isone/{target}.parquet")
    flags = []
    if f.reduced_inputs.any():
        flags.append("reduced inputs (data through 08:00 ET was not yet published)")
    if f.late.any():
        flags.append("LATE: made after 10:00 ET, excluded from scoring")
    st.subheader(f"Operating day {target}")
    st.caption(f"Made {fmt_et(f.created_at_utc.iloc[0])} with demand through {fmt_et(f.data_through_utc.iloc[0])}."
               + (" Flags: " + "; ".join(flags) + "." if flags else ""))
    fig = go.Figure()
    for m in ("lightgbm", "seasonal_naive"):
        g = f[f.model == m].sort_values("period_local")
        fig.add_trace(go.Scatter(x=g.period_local, y=g.forecast_mwh, name=NAMES[m], mode="lines",
                                 line={"dash": "dot"} if m == "seasonal_naive" else {}))
    if cap is not None:
        cap = cap.sort_values("period_local")
        fig.add_trace(go.Scatter(x=cap.period_local, y=cap.isone_forecast_mwh, name=NAMES["isone"], mode="lines"))
    else:
        st.caption("ISO-NE's forecast for this day is captured from 08:30 ET on the day itself, once EIA publishes it.")
    fig.update_layout(yaxis_title="MWh", xaxis_title="Hour ending (Eastern)", hovermode="x unified",
                      margin={"t": 10}, legend={"orientation": "h"})
    st.plotly_chart(fig, theme="streamlit", width="stretch")

# ---------------------------------------------------------------- live scoreboard
st.header("Live scoreboard")
sc = load_parquet("scores/daily.parquet")
if sc is None or sc.empty:
    st.info("No day scored yet. A day is scored once all its actual demand is published and 24 hours have passed since it ended.")
else:
    ok = sc[sc.scored]
    n_days = sc.operating_date.nunique()
    cols = st.columns(4)
    cols[0].metric("Days scored", n_days)
    for col, m in zip(cols[1:], ("lightgbm", "seasonal_naive", "isone")):
        x = ok[ok.model == m]
        col.metric(f"{NAMES[m]}: MAPE, all scored days", f"{x.mape_pct.mean():.2f} %" if len(x) else "–",
                   help=f"{len(x)} days")
    piv = ok.pivot_table(index="operating_date", columns="model", values="mape_pct").sort_index()
    roll = piv.rolling(7, min_periods=1).mean()
    fig = go.Figure()
    for m in [m for m in ("lightgbm", "seasonal_naive", "isone") if m in roll]:
        fig.add_trace(go.Scatter(x=roll.index, y=roll[m], name=NAMES[m], mode="lines+markers"))
    fig.update_layout(yaxis_title="MAPE % (7-day rolling mean)", margin={"t": 10}, legend={"orientation": "h"})
    st.plotly_chart(fig, theme="streamlit", width="stretch")
    show = sc.assign(model=sc.model.map(NAMES))[["operating_date", "model", "scored", "mape_pct", "mae_mwh", "peak_error_mwh",
                                                 "hours_scored", "hours_imputed_skipped", "reduced_inputs", "late", "no_benchmark"]]
    st.dataframe(show.sort_values(["operating_date", "model"], ascending=[False, True]), hide_index=True, width="stretch",
                 column_config={"mape_pct": st.column_config.NumberColumn("MAPE %", format="%.2f"),
                                "mae_mwh": st.column_config.NumberColumn("MAE MWh", format="%.0f"),
                                "peak_error_mwh": st.column_config.NumberColumn("Peak error MWh", format="%.0f")})
    st.caption("Late forecasts are listed but not scored. Imputed demand hours are never scored. "
               "no_benchmark = ISO-NE's forecast was not captured by 17:00 ET that day.")

# ---------------------------------------------------------------- backtest
st.header("Backtest (2019 to 2026)")
bt = load_json("data/backtest/metrics.json")
if bt is None:
    st.info("No backtest results found.")
else:
    meta = bt["meta"]
    st.caption(f"Daily origins {meta['origins'][0]} to {meta['origins'][1]}. Development period (used for every choice): "
               f"targets {meta['dev_targets']}. Test period (reported only): targets {meta['test_targets']}. "
               "Imputed hours excluded.")

    def table(block):
        rows = [{"Model": NAMES.get(m, m), "MAPE %": d["MAPE_pct"], "MAE MWh": d["MAE_MWh"], "Peak error MWh": d["peak_error_MWh"],
                 "Skill vs naive (MAE) %": d["skill_vs_naive_MAE_pct"]} for m, d in block.items()]
        return pd.DataFrame(rows).sort_values("MAPE %")

    fmt = {"MAPE %": st.column_config.NumberColumn(format="%.2f"), "MAE MWh": st.column_config.NumberColumn(format="%.0f"),
           "Peak error MWh": st.column_config.NumberColumn(format="%.0f"),
           "Skill vs naive (MAE) %": st.column_config.NumberColumn(format="%.1f")}
    st.subheader("Test period")
    st.dataframe(table(bt["test"]), hide_index=True, width="stretch", column_config=fmt)
    st.subheader("Test period by season (MAPE %)")
    seas = pd.DataFrame({s: {NAMES.get(m, m): d["MAPE_pct"] for m, d in b.items()} for s, b in bt["test_by_season"].items()})
    seas = seas.loc[seas.mean(axis=1).sort_values().index]
    fig = go.Figure()
    for model in seas.index:
        fig.add_trace(go.Bar(x=seas.columns, y=seas.loc[model], name=model))
    fig.update_layout(barmode="group", yaxis_title="MAPE %", margin={"t": 10}, legend={"orientation": "h"})
    st.plotly_chart(fig, theme="streamlit", width="stretch")
    st.dataframe(seas.round(2), width="stretch")

# ---------------------------------------------------------------- method
st.header("Method and limitations")
st.markdown("""
- **Task.** At 10:00 ET on day D, forecast every hour of operating day D+1 (23, 24 or 25 hours on clock-change days),
  using demand for hours ending at or before 08:00 ET on D. The target is EIA-930 demand for ISO-NE (respondent `ISNE`),
  EIA's adjusted series.
- **Models.** LightGBM is one global model on lagged demand and calendar features, retrained monthly. It is compared
  with a seasonal naive forecast (same hour one week earlier) and with ISO-NE's own day-ahead forecast.
- **Demand only, no weather.** This is the main limitation. In the backtest test period our model is about
  **4.5 MAPE points** behind ISO-NE (7.2 % vs 2.6 %). The gap is widest in **summer** (9.2 % vs 2.8 %),
  when air-conditioning load follows temperature.
- **ISO-NE's archived forecast can be revised.** EIA's archive of ISO-NE's forecast is sometimes overwritten after
  publication. The backtest comparison therefore uses an archive that may have been revised. The live scoreboard uses a
  frozen copy captured on the morning of each day.
- **ISO-NE's forecast runs below EIA's demand** by about 200 MWh on average, and by about 650 MWh overnight. Pumped-storage
  pumping load was a candidate explanation, but EIA's data for ISNE cannot test it: pumped storage is never reported as
  negative. The bias remains unexplained.
- **Pre-registration.** Every forecast is committed to git before the day it forecasts, with the code version and model
  hash. Forecast files are never overwritten, so the git history shows what was predicted and when.
- **A research project, not an operational forecast.**
""")
