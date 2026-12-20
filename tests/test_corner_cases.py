import numpy as np
import pandas as pd

from pyfolioanalytics.optimize import optimize_portfolio
from pyfolioanalytics.portfolio import Portfolio


def test_single_asset_portfolio():
    """Test N=1 edge case for optimization and risk attribution."""
    # N=1 means optimization should trivially return 1.0 (if fully invested)
    R = pd.DataFrame(np.random.randn(100, 1), columns=["Asset_X"])

    port = Portfolio(assets=["Asset_X"])
    port.add_constraint(type="full_investment")
    port.add_objective(type="risk", name="StdDev")

    # Should not crash on shape errors or division by zero
    res = optimize_portfolio(R, port)
    assert res["status"] in ["optimal", "optimal_inaccurate"]
    assert len(res["weights"]) == 1
    assert np.isclose(res["weights"]["Asset_X"], 1.0)

def test_dollar_neutral_with_ratio():
    """Test target_sum=0 (Market Neutral) when executing Charnes-Cooper Ratio Optimization."""
    # Normally Ratio = Return / Risk, scaled by kappa.
    # With sum=0, sum(y) = 0 * kappa = 0.
    R = pd.DataFrame(np.random.randn(100, 3) * 0.01, columns=["A", "B", "C"])
    R["A"] += 0.005  # Make A slightly profitable

    port = Portfolio(assets=["A", "B", "C"])
    port.add_constraint(type="dollar_neutral") # min_sum = 0, max_sum = 0
    port.add_constraint(type="box", min=[-1, -1, -1], max=[1, 1, 1])

    port.add_objective(type="return", name="mean")
    port.add_objective(type="risk", name="StdDev")

    res = optimize_portfolio(R, port, optimize_method="ROI")
    assert res["status"] in ["optimal", "optimal_inaccurate"]
    w = res["weights"].values

    # Check that it actually kept it neutral
    assert np.isclose(np.sum(w), 0.0, atol=1e-5)

def test_singular_covariance():
    """Test optimization behavior when assets are perfectly collinear (Singular Covariance Matrix)."""
    # Create two identical assets
    np.random.seed(42)
    s = np.random.randn(100)
    R = pd.DataFrame({
        "A": s * 0.01 + 0.002,
        "B": s * 0.01 + 0.002,
        "C": np.random.randn(100) * 0.01
    })

    port = Portfolio(assets=["A", "B", "C"])
    port.add_constraint(type="full_investment")
    port.add_constraint(type="long_only")
    port.add_objective(type="risk", name="CVaR")

    # CVXPY SOCP formulation should gracefully handle collinearity
    res = optimize_portfolio(R, port)
    assert res["status"] in ["optimal", "optimal_inaccurate"]
    assert np.isclose(res["weights"].sum(), 1.0)


def test_high_dimensional_short_sample_t_less_than_n():
    """When T < N (singular sample covariance), shrinkage, RMT denoising, and HRP/HERC/NCO must succeed."""
    rng = np.random.default_rng(123)
    T, N = 15, 25
    R = pd.DataFrame(
        rng.normal(0.0005, 0.015, size=(T, N)),
        columns=[f"A{i}" for i in range(N)],
    )
    port = Portfolio(assets=list(R.columns))
    port.add_constraint(type="full_investment").add_constraint(type="long_only")
    port.add_objective(type="risk", name="StdDev")

    for moment_method in ("shrinkage", "denoised"):
        res = optimize_portfolio(R, port, optimize_method="ROI", moment_method=moment_method)
        assert res["status"] in ("optimal", "optimal_inaccurate")
        assert np.isclose(res["weights"].sum(), 1.0, atol=1e-5)
        assert np.all(res["weights"] >= -1e-6)

    for ml_method in ("HRP", "HERC", "NCO"):
        res = optimize_portfolio(R, port, optimize_method=ml_method)
        assert res["status"] == "optimal"
        assert np.isclose(res["weights"].sum(), 1.0, atol=1e-5)
        assert np.all(res["weights"] >= -1e-6)


def test_return_scale_invariance():
    """Multiplying returns by a positive constant must leave optimal min-risk weights unchanged."""
    rng = np.random.default_rng(42)
    R = pd.DataFrame(rng.normal(0.001, 0.015, size=(120, 4)), columns=["A", "B", "C", "D"])
    port = Portfolio(assets=list(R.columns))
    port.add_constraint(type="full_investment").add_constraint(type="long_only")
    port.add_objective(type="risk", name="CVaR", arguments={"p": 0.95})

    w_base = optimize_portfolio(R, port, optimize_method="ROI")["weights"].values
    w_small = optimize_portfolio(R * 1e-2, port, optimize_method="ROI")["weights"].values
    w_large = optimize_portfolio(R * 1e2, port, optimize_method="ROI")["weights"].values

    np.testing.assert_allclose(w_small, w_base, atol=1e-3)
    np.testing.assert_allclose(w_large, w_base, atol=1e-3)


def test_all_negative_returns_max_ratio_fails_safely():
    """Charnes-Cooper with strictly negative returns everywhere must not crash or emit NaNs."""
    rng = np.random.default_rng(8)
    R = pd.DataFrame(-np.abs(rng.normal(0.01, 0.005, size=(80, 4))) - 0.005, columns=["A", "B", "C", "D"])
    port = Portfolio(assets=list(R.columns))
    port.add_constraint(type="full_investment").add_constraint(type="long_only")
    port.add_objective(type="return", name="mean")
    port.add_objective(type="risk", name="StdDev")

    res = optimize_portfolio(R, port, optimize_method="ROI", max_ratio=True)
    assert isinstance(res, dict) and "status" in res
    if res.get("weights") is not None:
        assert np.all(np.isfinite(res["weights"].values))


def test_backtest_preserves_portfolio_value_semantics(stocks_data):
    """Running backtest_portfolio must not mutate caller's Portfolio constraints or weight_initial."""
    from pyfolioanalytics.backtest import backtest_portfolio

    R = stocks_data.iloc[:320, :4]
    port = Portfolio(assets=list(R.columns))
    port.add_constraint(type="full_investment").add_constraint(type="long_only")
    port.add_constraint(type="turnover", turnover_target=0.4)
    port.add_objective(type="risk", name="StdDev")

    before_w0 = np.array(port.get_constraints()["weight_initial"], dtype=float)
    bt1 = backtest_portfolio(R, port, rebalance_periods="ME", training_period=120, rolling_window=120)
    after_w0 = np.array(port.get_constraints()["weight_initial"], dtype=float)

    np.testing.assert_allclose(after_w0, before_w0, atol=1e-12)

    bt2 = backtest_portfolio(R, port, rebalance_periods="ME", training_period=120, rolling_window=120)
    np.testing.assert_allclose(bt1.weights.values, bt2.weights.values, atol=1e-10)

