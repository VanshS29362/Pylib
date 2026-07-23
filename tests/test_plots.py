"""Tests for the seaborn plotting helpers.

Uses the non-interactive Agg backend so the tests run headless in CI.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402

import sportsbet_eda as sb  # noqa: E402


@pytest.fixture
def df():
    return sb.sample_bets(120, seed=1)


def test_sample_bets_shape(df):
    assert len(df) == 120
    expected = {"date", "sport", "team", "market", "bookmaker",
                "odds", "stake", "result", "profit"}
    assert expected.issubset(df.columns)


def test_sample_bets_reproducible():
    a = sb.sample_bets(50, seed=42)
    b = sb.sample_bets(50, seed=42)
    assert a.equals(b)


def test_plot_odds_distribution(df):
    ax = sb.plot_odds_distribution(df)
    assert isinstance(ax, Axes)
    plt.close("all")


def test_plot_profit_by(df):
    ax = sb.plot_profit_by(df, by="sport")
    assert isinstance(ax, Axes)
    plt.close("all")


def test_plot_win_rate_by(df):
    ax = sb.plot_win_rate_by(df, by="market")
    assert isinstance(ax, Axes)
    assert ax.get_ylim() == (0.0, 1.0)
    plt.close("all")


def test_plot_cumulative_profit(df):
    ax = sb.plot_cumulative_profit(df)
    assert isinstance(ax, Axes)
    plt.close("all")


def test_plot_correlation(df):
    ax = sb.plot_correlation(df)
    assert isinstance(ax, Axes)
    plt.close("all")


def test_plot_correlation_needs_two_numeric():
    import pandas as pd

    with pytest.raises(ValueError):
        sb.plot_correlation(pd.DataFrame({"only": [1, 2, 3]}))
