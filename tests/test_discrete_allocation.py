import pandas as pd

from pyfolioanalytics.discrete_allocation import DiscreteAllocation, get_latest_prices


def test_get_latest_prices():
    df = pd.DataFrame({"A": [10, 11, 12], "B": [20, 21, 22]})
    latest = get_latest_prices(df)
    assert latest["A"] == 12
    assert latest["B"] == 22


def test_greedy_portfolio_long_only():
    weights = {"AAPL": 0.5, "GOOG": 0.5}
    latest_prices = pd.Series({"AAPL": 150, "GOOG": 2800})
    total_val = 10000

    da = DiscreteAllocation(weights, latest_prices, total_portfolio_value=total_val)
    allocation, leftover = da.greedy_portfolio()

    # Round 1:
    # AAPL: floor(0.5 * 10000 / 150) = 33 shares ($4950, 63.9% of invested)
    # GOOG: floor(0.5 * 10000 / 2800) = 1 share ($2800, 36.1% of invested)
    # Leftover: 10000 - 7750 = 2250
    # Round 2: Only GOOG has positive deficit (0.5 - 0.361 > 0), but 2800 > 2250.
    # AAPL already has negative deficit, so stop without overweighting AAPL (matches PyPortfolioOpt).
    assert allocation["AAPL"] == 33
    assert allocation["GOOG"] == 1
    assert leftover == 2250


def test_lp_portfolio_long_only():
    weights = {"AAPL": 0.6, "GOOG": 0.4}
    latest_prices = pd.Series({"AAPL": 150, "GOOG": 2800})
    total_val = 10000

    da = DiscreteAllocation(weights, latest_prices, total_portfolio_value=total_val)
    allocation, leftover = da.lp_portfolio()

    total_spent = sum(allocation[t] * latest_prices[t] for t in allocation)
    assert total_spent <= total_val
    assert leftover >= 0
    # LP might trade off some cash for better weight alignment
    assert leftover < total_val * 0.2


def test_greedy_portfolio_shorts():
    weights = {"AAPL": 1.3, "GOOG": -0.3}
    latest_prices = pd.Series({"AAPL": 150, "GOOG": 2800})
    total_val = 10000

    da = DiscreteAllocation(weights, latest_prices, total_portfolio_value=total_val)
    allocation, leftover = da.greedy_portfolio()

    assert allocation["AAPL"] > 0
    assert allocation["GOOG"] < 0

    allocation["AAPL"] * latest_prices["AAPL"]
    total_short = -allocation["GOOG"] * latest_prices["GOOG"]

    # Short value should be approx 0.3 * 10000 = 3000
    assert 2800 <= total_short <= 5600  # At least 1 share
