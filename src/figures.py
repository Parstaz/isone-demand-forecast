import datetime as dt
import json

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .backtest import ARCHIVED
from .config import BACKTEST_DIR, FIGURES_DIR

SURFACE, INK, MUTED, GRID = "#fcfcfb", "#1c1c1a", "#6b6a63", "#e4e3de"
# (label, color, linestyle); colors are the fixed categorical order, never cycled
SERIES = {
    "lightgbm_v2": ("LightGBM (live model)", "#2a78d6", "-"),
    "mstl": ("MSTL", "#eb6834", "-"),
    "seasonal_naive": ("Seasonal naive", "#1baf7a", "--"),
    ARCHIVED: ("ISO-NE (archived)", "#eda100", ":"),
    "lightgbm_v1": ("LightGBM, v1 features", "#e87ba4", "-."),
}
SEASON_MODELS = ["lightgbm_v2", "mstl", "seasonal_naive", ARCHIVED]


def _style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def mape_by_season(path):
    by = json.loads((BACKTEST_DIR / "metrics.json").read_text())["test_by_season"]
    seasons = list(by)
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=150, facecolor=SURFACE)
    _style(ax)
    width = 0.2
    for i, m in enumerate(SEASON_MODELS):
        label, color, _ = SERIES[m]
        xs = [j + (i - 1.5) * width for j in range(len(seasons))]
        ax.bar(xs, [by[s][m]["MAPE_pct"] for s in seasons], width * 0.9, color=color, label=label)
    ax.set_xticks(range(len(seasons)), [s.capitalize() for s in seasons], color=INK)
    ax.set_ylabel("MAPE %", color=MUTED)
    ax.set_title("Test-period MAPE by season (targets 2022-01-01 onward)", color=INK, loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=9, ncol=4, loc="upper left", labelcolor=INK)
    ax.set_ylim(0, max(by[s][m]["MAPE_pct"] for s in seasons for m in SEASON_MODELS) * 1.2)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def sample_week(path):
    meta = json.loads((BACKTEST_DIR / "metrics.json").read_text())["meta"]
    start = dt.date.fromisoformat(meta["sample_week_start"])
    days = [start + dt.timedelta(days=i) for i in range(7)]
    f = pd.read_parquet(BACKTEST_DIR / "forecasts.parquet", filters=[("target_date", "in", days)])
    fig, ax = plt.subplots(figsize=(11, 5.4), dpi=150, facecolor=SURFACE)
    _style(ax)
    a = f[f.model == "seasonal_naive"].sort_values("period_local")
    ax.plot(a.period_local, a.actual, color=INK, lw=2.4, label="Actual (EIA adjusted demand)")
    for m, (label, color, ls) in SERIES.items():
        x = f[f.model == m].sort_values("period_local")
        ax.plot(x.period_local, x.forecast, color=color, ls=ls, lw=1.6, label=label)
    ax.set_ylabel("MWh", color=MUTED)
    ax.set_title(f"Day-ahead forecasts vs actual, week of {start} (holds the test-period peak)", color=INK, loc="left")
    ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    ax.legend(frameon=False, fontsize=8.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.22), labelcolor=INK)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    mape_by_season(FIGURES_DIR / "mape_by_season.png")
    sample_week(FIGURES_DIR / "sample_week.png")


if __name__ == "__main__":
    main()
