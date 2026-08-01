"""Seaborn visualisations for a sports-betting log.

Every plotting function:

* takes a pandas ``DataFrame`` plus a few boring keyword arguments,
* draws onto a matplotlib ``Axes`` (a new one, or the ``ax`` you pass in),
* and returns that ``Axes`` so you can tweak, show or save it.

No function calls ``plt.show()`` for you -- you stay in control.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from .core import _check_column, _check_frame, _normalize_results

__all__ = [
    "set_theme",
    "plot_odds_distribution",
    "plot_profit_by",
    "plot_win_rate_by",
    "plot_cumulative_profit",
    "plot_correlation",
]


def set_theme(style: str = "whitegrid", context: str = "notebook") -> None:
    """Apply a clean seaborn theme. Call once before plotting if you like."""
    sns.set_theme(style=style, context=context)


def plot_odds_distribution(
    df: pd.DataFrame,
    odds_col: str = "odds",
    bins: int = 30,
    ax: "plt.Axes | None" = None,
):
    """Histogram of the odds column -- how long or short your bets are."""
    _check_frame(df)
    _check_column(df, odds_col)
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(data=df, x=odds_col, bins=bins, kde=True, ax=ax)
    ax.set_title("Distribution of odds")
    ax.set_xlabel("Decimal odds")
    ax.set_ylabel("Number of bets")
    return ax


def plot_profit_by(
    df: pd.DataFrame,
    by: str,
    profit_col: str = "profit",
    ax: "plt.Axes | None" = None,
):
    """Bar chart of total profit grouped by a category (sport, market, ...)."""
    _check_frame(df)
    _check_column(df, by)
    _check_column(df, profit_col)
    totals = (
        df.groupby(by)[profit_col].sum().sort_values(ascending=False).reset_index()
    )
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    sns.barplot(data=totals, x=by, y=profit_col, hue=by, legend=False, ax=ax)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title(f"Total profit by {by}")
    ax.set_xlabel(by)
    ax.set_ylabel("Total profit")
    for label in ax.get_xticklabels():
        label.set_rotation(30)
        label.set_horizontalalignment("right")
    return ax


def plot_win_rate_by(
    df: pd.DataFrame,
    by: str,
    result_col: str = "result",
    ax: "plt.Axes | None" = None,
):
    """Bar chart of win rate (pushes excluded) grouped by a category."""
    _check_frame(df)
    _check_column(df, by)
    _check_column(df, result_col)
    work = df.copy()
    work["_outcome"] = _normalize_results(work[result_col])
    decided = work[work["_outcome"].notna()]
    rates = (
        decided.assign(_won=(decided["_outcome"] == "win").astype(float))
        .groupby(by)["_won"]
        .mean()
        .sort_values(ascending=False)
        .reset_index()
    )
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    sns.barplot(data=rates, x=by, y="_won", hue=by, legend=False, ax=ax)
    ax.set_ylim(0, 1)
    ax.set_title(f"Win rate by {by}")
    ax.set_xlabel(by)
    ax.set_ylabel("Win rate")
    for label in ax.get_xticklabels():
        label.set_rotation(30)
        label.set_horizontalalignment("right")
    return ax


def plot_cumulative_profit(
    df: pd.DataFrame,
    profit_col: str = "profit",
    date_col: "str | None" = "date",
    ax: "plt.Axes | None" = None,
):
    """Line chart of cumulative profit -- your bankroll curve over time.

    If ``date_col`` is given the bets are ordered by date; otherwise the
    existing row order is used.
    """
    _check_frame(df)
    _check_column(df, profit_col)
    work = df.copy()
    if date_col is not None and date_col in work.columns:
        work = work.sort_values(date_col)
        x = pd.to_datetime(work[date_col])
        xlabel = "Date"
    else:
        x = range(1, len(work) + 1)
        xlabel = "Bet number"
    cumulative = work[profit_col].cumsum()
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    sns.lineplot(x=list(x), y=cumulative.to_numpy(), ax=ax)
    ax.axhline(0, color="red", linewidth=0.8, linestyle="--")
    ax.set_title("Cumulative profit")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Cumulative profit")
    return ax


def plot_correlation(df: pd.DataFrame, ax: "plt.Axes | None" = None):
    """Heatmap of the correlations between the numeric columns."""
    _check_frame(df)
    numeric = df.select_dtypes(include="number")
    if numeric.shape[1] < 2:
        raise ValueError("need at least two numeric columns to correlate")
    corr = numeric.corr()
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", center=0, ax=ax)
    ax.set_title("Correlation of numeric columns")
    return ax
