"""Tests for the odds-conversion helpers."""

import pandas as pd
import pytest

import sportsbet_eda as sb


def test_implied_probability_decimal():
    assert sb.implied_probability(2.0) == pytest.approx(0.5)
    assert sb.implied_probability(4.0) == pytest.approx(0.25)


def test_implied_probability_american():
    assert sb.implied_probability(100, kind="american") == pytest.approx(0.5)
    assert sb.implied_probability(-150, kind="american") == pytest.approx(0.6)
    assert sb.implied_probability(150, kind="american") == pytest.approx(0.4)


def test_implied_probability_series_keeps_index():
    s = pd.Series([2.0, 4.0], index=["x", "y"])
    out = sb.implied_probability(s)
    assert isinstance(out, pd.Series)
    assert list(out.index) == ["x", "y"]
    assert out["x"] == pytest.approx(0.5)


def test_american_to_decimal():
    assert sb.american_to_decimal(150) == pytest.approx(2.5)
    assert sb.american_to_decimal(-200) == pytest.approx(1.5)


def test_decimal_to_american():
    assert sb.decimal_to_american(2.5) == pytest.approx(150.0)
    assert sb.decimal_to_american(1.5) == pytest.approx(-200.0)


def test_round_trip_decimal_american():
    for d in [1.25, 1.5, 2.0, 3.3, 5.0]:
        assert sb.american_to_decimal(sb.decimal_to_american(d)) == pytest.approx(d)


def test_bookmaker_margin_positive():
    margin = sb.bookmaker_margin([1.91, 1.91])
    assert margin == pytest.approx(0.0471, abs=1e-4)


def test_no_vig_probability_sums_to_one():
    probs = sb.no_vig_probability([1.5, 3.0, 6.0])
    assert sum(probs) == pytest.approx(1.0)


def test_bad_decimal_odds_raises():
    with pytest.raises(ValueError):
        sb.implied_probability(0.9)


def test_bad_kind_raises():
    with pytest.raises(ValueError):
        sb.implied_probability(2.0, kind="martian")
