"""Core EDA and odds helpers for sports-betting data.

Every public function follows the same rules:

* Input is a plain pandas ``DataFrame`` (or a plain number / Series for the
  odds helpers).
* Output is a plain object -- a ``dict``, ``list``, ``float`` or pandas
  ``Series``. No custom classes to learn.
* Functions read the data and return a result. They never mutate the frame
  in place and never print.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = [
    "summarize",
    "missing",
    "numeric_columns",
    "categorical_columns",
    "implied_probability",
    "american_to_decimal",
    "decimal_to_american",
    "bookmaker_margin",
    "no_vig_probability",
    "win_rate",
    "roi",
    "bet_summary",
]


# --------------------------------------------------------------------------- #
# Generic EDA (works on any DataFrame, tuned for a betting log)
# --------------------------------------------------------------------------- #
def summarize(df: pd.DataFrame) -> dict:
    """Return the shape, column names and dtypes of ``df``.

    >>> summarize(sample_bets(10))["rows"]
    10
    """
    _check_frame(df)
    return {
        "rows": len(df),
        "columns": len(df.columns),
        "names": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
    }


def missing(df: pd.DataFrame) -> pd.Series:
    """Return the number of missing values per column, largest first."""
    _check_frame(df)
    counts = df.isna().sum()
    return counts.sort_values(ascending=False)


def numeric_columns(df: pd.DataFrame) -> list:
    """Return the names of the numeric columns in ``df``."""
    _check_frame(df)
    return list(df.select_dtypes(include="number").columns)


def categorical_columns(df: pd.DataFrame) -> list:
    """Return the names of the text / categorical columns in ``df``.

    Numeric, datetime and timedelta columns are excluded, which leaves the
    text (``object`` / ``str``), ``category`` and ``bool`` columns. Using
    ``exclude`` keeps this working cleanly across pandas 1.x-3.x.
    """
    _check_frame(df)
    sel = df.select_dtypes(
        exclude=["number", "datetime", "datetimetz", "timedelta"]
    )
    return list(sel.columns)


# --------------------------------------------------------------------------- #
# Odds conversions (scalar or Series in, same shape out)
# --------------------------------------------------------------------------- #
def implied_probability(odds, kind: str = "decimal"):
    """Convert betting odds to their implied probability.

    Parameters
    ----------
    odds : number or array-like
        Decimal odds (e.g. ``2.50``) or American odds (e.g. ``-150``).
    kind : {"decimal", "american"}
        The format ``odds`` is given in.

    Returns
    -------
    float or numpy.ndarray
        The implied probability, between 0 and 1.

    >>> round(implied_probability(2.0), 3)
    0.5
    >>> round(implied_probability(-150, kind="american"), 3)
    0.6
    """
    kind = _check_kind(kind)
    values = np.asarray(odds, dtype="float64")
    if kind == "decimal":
        if np.any(values <= 1):
            raise ValueError("decimal odds must be greater than 1")
        prob = 1.0 / values
    else:  # american
        # Both branches are evaluated by np.where; the losing branch can
        # divide by zero at odds == +100, so silence that harmless warning.
        with np.errstate(divide="ignore", invalid="ignore"):
            prob = np.where(
                values > 0,
                100.0 / (values + 100.0),
                -values / (-values + 100.0),
            )
    return _unwrap(prob, odds)


def american_to_decimal(odds):
    """Convert American odds to decimal odds.

    >>> american_to_decimal(150)
    2.5
    >>> american_to_decimal(-200)
    1.5
    """
    values = np.asarray(odds, dtype="float64")
    decimal = np.where(values > 0, values / 100.0 + 1.0, 100.0 / -values + 1.0)
    return _unwrap(decimal, odds)


def decimal_to_american(odds):
    """Convert decimal odds to American odds.

    >>> decimal_to_american(2.5)
    150.0
    >>> decimal_to_american(1.5)
    -200.0
    """
    values = np.asarray(odds, dtype="float64")
    if np.any(values <= 1):
        raise ValueError("decimal odds must be greater than 1")
    american = np.where(
        values >= 2.0,
        (values - 1.0) * 100.0,
        -100.0 / (values - 1.0),
    )
    return _unwrap(american, odds)


def bookmaker_margin(odds, kind: str = "decimal") -> float:
    """Return the bookmaker's margin (the "vig") for one market.

    Pass every outcome's odds for a single event. A fair market sums to a
    probability of 1.0; anything above that is the bookmaker's edge.

    >>> round(bookmaker_margin([1.91, 1.91]), 4)
    0.0471
    """
    probs = np.asarray(implied_probability(list(odds), kind=kind), dtype="float64")
    return float(probs.sum() - 1.0)


def no_vig_probability(odds, kind: str = "decimal") -> list:
    """Return true probabilities with the bookmaker margin removed.

    The implied probabilities of every outcome are rescaled to sum to 1.0.

    >>> [round(p, 3) for p in no_vig_probability([1.91, 1.91])]
    [0.5, 0.5]
    """
    probs = np.asarray(implied_probability(list(odds), kind=kind), dtype="float64")
    total = probs.sum()
    if total == 0:
        raise ValueError("odds must contain at least one outcome")
    return [float(p) for p in probs / total]


# --------------------------------------------------------------------------- #
# Bankroll / performance metrics on a bet log
# --------------------------------------------------------------------------- #
def win_rate(df: pd.DataFrame, result_col: str = "result") -> float:
    """Return the fraction of decided bets that won (pushes excluded).

    Recognised win markers: ``win``, ``won``, ``w``, ``1``, ``True``.
    Recognised push markers: ``push``, ``void``, ``tie``, ``p``.
    """
    _check_frame(df)
    _check_column(df, result_col)
    outcome = _normalize_results(df[result_col])
    decided = outcome[outcome.isin(["win", "loss"])]  # pushes excluded
    if len(decided) == 0:
        return float("nan")
    return float((decided == "win").mean())


def roi(
    df: pd.DataFrame,
    profit_col: str = "profit",
    stake_col: str = "stake",
) -> float:
    """Return return on investment: total profit / total staked."""
    _check_frame(df)
    _check_column(df, profit_col)
    _check_column(df, stake_col)
    staked = df[stake_col].sum()
    if staked == 0:
        return float("nan")
    return float(df[profit_col].sum() / staked)


def bet_summary(
    df: pd.DataFrame,
    result_col: str = "result",
    profit_col: str = "profit",
    stake_col: str = "stake",
) -> dict:
    """Return headline betting metrics as a plain dictionary.

    Keys: ``bets``, ``wins``, ``losses``, ``pushes``, ``win_rate``,
    ``total_staked``, ``total_profit``, ``roi``.
    """
    _check_frame(df)
    _check_column(df, result_col)
    outcome = _normalize_results(df[result_col])
    counts = outcome.value_counts()
    summary = {
        "bets": int(len(df)),
        "wins": int(counts.get("win", 0)),
        "losses": int(counts.get("loss", 0)),
        "pushes": int(counts.get("push", 0)),
        "win_rate": win_rate(df, result_col=result_col),
    }
    if profit_col in df.columns and stake_col in df.columns:
        summary["total_staked"] = float(df[stake_col].sum())
        summary["total_profit"] = float(df[profit_col].sum())
        summary["roi"] = roi(df, profit_col=profit_col, stake_col=stake_col)
    return summary


# --------------------------------------------------------------------------- #
# Small internal helpers (not part of the public API)
# --------------------------------------------------------------------------- #
_WIN_TOKENS = {"win", "won", "w", "1", "true", "yes"}
_PUSH_TOKENS = {"push", "void", "tie", "draw", "p", "cancelled", "canceled"}


def _normalize_results(series: pd.Series) -> pd.Series:
    """Map assorted result labels to ``win`` / ``loss`` / ``push`` / NaN."""

    def classify(value):
        if pd.isna(value):
            return np.nan
        token = str(value).strip().lower()
        if token in _WIN_TOKENS:
            return "win"
        if token in _PUSH_TOKENS:
            return "push"
        return "loss"

    return series.map(classify)


def _unwrap(result: np.ndarray, original):
    """Return a plain float for scalar input, else keep the array shape."""
    if isinstance(original, pd.Series):
        return pd.Series(result, index=original.index)
    if np.ndim(original) == 0:
        return float(result)
    return result


def _check_frame(df) -> None:
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"expected a pandas DataFrame, got {type(df).__name__}")


def _check_column(df: pd.DataFrame, col: str) -> None:
    if col not in df.columns:
        raise KeyError(f"column {col!r} not found; available: {list(df.columns)}")


def _check_kind(kind: str) -> str:
    kind = str(kind).lower()
    if kind not in {"decimal", "american"}:
        raise ValueError("kind must be 'decimal' or 'american'")
    return kind
