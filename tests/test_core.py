"""Tests for the EDA and performance-metric helpers."""

import math

import pandas as pd
import pytest

import sportsbet_eda as sb


@pytest.fixture
def tiny():
    return pd.DataFrame(
        {
            "team": ["A", "B", "C", "D"],
            "odds": [2.0, 3.0, 1.5, 4.0],
            "stake": [10.0, 10.0, 10.0, 10.0],
            "result": ["win", "loss", "push", "won"],
            "profit": [10.0, -10.0, 0.0, 30.0],
        }
    )


def test_summarize(tiny):
    out = sb.summarize(tiny)
    assert out["rows"] == 4
    assert out["columns"] == 5
    assert out["names"][0] == "team"
    assert "odds" in out["dtypes"]


def test_missing_counts_and_order():
    df = pd.DataFrame({"a": [1, None, None], "b": [1, 2, None], "c": [1, 2, 3]})
    result = sb.missing(df)
    assert result["a"] == 2
    assert list(result.index)[0] == "a"  # most-missing first


def test_numeric_and_categorical_columns(tiny):
    assert sb.numeric_columns(tiny) == ["odds", "stake", "profit"]
    assert sb.categorical_columns(tiny) == ["team", "result"]


def test_win_rate_excludes_pushes(tiny):
    # 2 wins, 1 loss, 1 push -> 2 / 3 decided
    assert sb.win_rate(tiny) == pytest.approx(2 / 3)


def test_roi(tiny):
    # profit 30 on 40 staked
    assert sb.roi(tiny) == pytest.approx(30 / 40)


def test_bet_summary(tiny):
    s = sb.bet_summary(tiny)
    assert s["bets"] == 4
    assert s["wins"] == 2
    assert s["losses"] == 1
    assert s["pushes"] == 1
    assert s["win_rate"] == pytest.approx(2 / 3)
    assert s["total_staked"] == pytest.approx(40.0)
    assert s["total_profit"] == pytest.approx(30.0)
    assert s["roi"] == pytest.approx(0.75)


def test_win_rate_all_pushes_is_nan():
    df = pd.DataFrame({"result": ["push", "void"]})
    assert math.isnan(sb.win_rate(df))


def test_frame_type_checked():
    with pytest.raises(TypeError):
        sb.summarize([1, 2, 3])


def test_missing_column_raises(tiny):
    with pytest.raises(KeyError):
        sb.win_rate(tiny, result_col="nope")
