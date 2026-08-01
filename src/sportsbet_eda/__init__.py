"""sportsbet_eda -- tiny EDA + seaborn helpers for sports-betting data.

    import pandas as pd
    import sportsbet_eda as sb

    df = sb.sample_bets()          # or your own bet log
    sb.summarize(df)               # rows, columns, dtypes
    sb.bet_summary(df)             # win rate, ROI, profit
    sb.plot_cumulative_profit(df)  # seaborn bankroll curve

Install name: sportsbet-eda-vanshs29362   Import name: sportsbet_eda
"""

from __future__ import annotations

from .core import (
    american_to_decimal,
    bet_summary,
    bookmaker_margin,
    categorical_columns,
    decimal_to_american,
    implied_probability,
    missing,
    no_vig_probability,
    numeric_columns,
    roi,
    summarize,
    win_rate,
)
from .datasets import sample_bets
from .plots import (
    plot_correlation,
    plot_cumulative_profit,
    plot_odds_distribution,
    plot_profit_by,
    plot_win_rate_by,
    set_theme,
)

__version__ = "0.1.0"

__all__ = [
    # EDA
    "summarize",
    "missing",
    "numeric_columns",
    "categorical_columns",
    # odds math
    "implied_probability",
    "american_to_decimal",
    "decimal_to_american",
    "bookmaker_margin",
    "no_vig_probability",
    # performance metrics
    "win_rate",
    "roi",
    "bet_summary",
    # sample data
    "sample_bets",
    # seaborn plots
    "set_theme",
    "plot_odds_distribution",
    "plot_profit_by",
    "plot_win_rate_by",
    "plot_cumulative_profit",
    "plot_correlation",
    "__version__",
]
