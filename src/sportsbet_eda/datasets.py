"""A synthetic sports-betting log so the package is useful with zero setup."""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["sample_bets"]

_SPORTS = {
    "NBA": ["Lakers", "Celtics", "Warriors", "Bucks", "Heat", "Nuggets"],
    "NFL": ["Chiefs", "Eagles", "49ers", "Cowboys", "Bills", "Ravens"],
    "EPL": ["Arsenal", "Man City", "Liverpool", "Chelsea", "Spurs", "Newcastle"],
    "MLB": ["Yankees", "Dodgers", "Astros", "Braves", "Mets", "Cubs"],
}
_MARKETS = ["moneyline", "spread", "total", "prop"]
_BOOKS = ["DraftKings", "FanDuel", "BetMGM", "Caesars"]


def sample_bets(n: int = 200, seed: int = 7) -> pd.DataFrame:
    """Return a synthetic but realistic sports-betting log.

    The frame has one row per settled bet with columns:
    ``date``, ``sport``, ``team``, ``market``, ``bookmaker``, ``odds``
    (decimal), ``stake``, ``result`` (win/loss/push) and ``profit``.

    Parameters
    ----------
    n : int
        Number of bets to generate.
    seed : int
        Seed for the random generator so results are reproducible.

    >>> df = sample_bets(50)
    >>> list(df.columns)[:3]
    ['date', 'sport', 'market']
    >>> len(df)
    50
    """
    if n <= 0:
        raise ValueError("n must be a positive integer")

    rng = np.random.default_rng(seed)
    sports = list(_SPORTS)

    sport = rng.choice(sports, size=n)
    team = np.array([rng.choice(_SPORTS[s]) for s in sport])
    market = rng.choice(_MARKETS, size=n)
    bookmaker = rng.choice(_BOOKS, size=n)

    # Decimal odds mostly between short favourites and longshots.
    odds = np.round(rng.gamma(shape=4.0, scale=0.45, size=n) + 1.05, 2)
    odds = np.clip(odds, 1.10, 8.00)

    stake = np.round(rng.choice([10, 25, 50, 100], size=n).astype(float), 2)

    # Win probability is the fair (no-vig) probability minus a small edge,
    # so the sample book is slightly profitable -- like real life.
    fair_prob = 1.0 / odds
    win_prob = np.clip(fair_prob - 0.03, 0.02, 0.95)
    won = rng.random(n) < win_prob
    push = rng.random(n) < 0.03  # occasional void / push

    result = np.where(push, "push", np.where(won, "win", "loss"))
    profit = np.where(
        result == "win",
        stake * (odds - 1.0),
        np.where(result == "push", 0.0, -stake),
    )
    profit = np.round(profit, 2)

    start = np.datetime64("2024-01-01")
    day_offsets = np.sort(rng.integers(0, 180, size=n))
    date = start + day_offsets.astype("timedelta64[D]")

    return pd.DataFrame(
        {
            "date": date,
            "sport": sport,
            "team": team,
            "market": market,
            "bookmaker": bookmaker,
            "odds": odds,
            "stake": stake,
            "result": result,
            "profit": profit,
        }
    )
