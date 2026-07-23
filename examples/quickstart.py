"""Run me:  python examples/quickstart.py

Generates a synthetic bet log, prints the headline metrics, and saves a
seaborn bankroll curve to examples/bankroll.png.
"""

import matplotlib

matplotlib.use("Agg")  # headless-safe; drop this line to view interactively
import matplotlib.pyplot as plt

import sportsbet_eda as sb


def main() -> None:
    df = sb.sample_bets(300)

    print("Summary:", sb.summarize(df))
    print("Bet summary:", sb.bet_summary(df))
    print("Implied prob of 2.50 odds:", sb.implied_probability(2.50))

    sb.set_theme()
    ax = sb.plot_cumulative_profit(df)
    ax.figure.savefig("examples/bankroll.png", dpi=120, bbox_inches="tight")
    plt.close("all")
    print("Saved examples/bankroll.png")


if __name__ == "__main__":
    main()
