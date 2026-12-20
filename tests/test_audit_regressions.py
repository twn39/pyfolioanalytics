"""Regression tests for mathematical and algorithmic parity fixes."""

import numpy as np
import pandas as pd
import pytest

from pyfolioanalytics.backtest import BacktestResult
from pyfolioanalytics.black_litterman import black_litterman
from pyfolioanalytics.cla import CLA
from pyfolioanalytics.dbht import FindDisjoint
from pyfolioanalytics.discrete_allocation import DiscreteAllocation
from pyfolioanalytics.meucci import centroid_ranking
from pyfolioanalytics.optimize import optimize_portfolio
from pyfolioanalytics.portfolio import MultLayerPortfolio, Portfolio, RegimePortfolio
from pyfolioanalytics.risk import (
    ES,
    VaR,
    calculate_drawdowns,
    owa_l_moment_crm_weights,
    owa_risk,
)
from pyfolioanalytics.rmt import denoise_covariance, detone_covariance


def test_modified_es_edgeworth_formula():
    """Modified ES must exceed Gaussian ES and Modified VaR under negative skew / fat tails."""
    w = np.array([1.0])
    mu = np.array([0.001])
    sigma = np.array([[0.02**2]])
    sd = 0.02

    # Zero skew, zero excess kurtosis -> matches Gaussian ES exactly
    m3_zero = np.array([[0.0]])
    m4_gauss = np.array([[3.0 * sd**4]])
    es_g = ES(w, mu, sigma, p=0.95, method="gaussian")
    es_m0 = ES(w, mu, sigma, m3=m3_zero, m4=m4_gauss, p=0.95, method="modified")
    np.testing.assert_allclose(es_m0, es_g, rtol=1e-12)

    # Negative skew (-0.8) and positive excess kurtosis (+3.0)
    skew = -0.8
    ex_kurt = 3.0
    m3 = np.array([[skew * sd**3]])
    m4 = np.array([[(ex_kurt + 3.0) * sd**4]])
    var_m = VaR(w, mu, sigma, m3=m3, m4=m4, p=0.95, method="modified")
    es_m = ES(w, mu, sigma, m3=m3, m4=m4, p=0.95, method="modified")
    assert es_m > es_g
    assert es_m >= var_m


def test_calculate_drawdowns_initial_zero_peak():
    """Drawdown must reflect an immediate first-period loss relative to initial peak 0."""
    rets = np.array([-0.10, 0.05, -0.02, 0.10])
    dd = calculate_drawdowns(rets)
    np.testing.assert_allclose(dd, np.array([-0.10, -0.05, -0.07, 0.0]))


def test_owa_crm_monotonicity_and_risk_direction_invariance():
    """All owa_l_moment_crm_weights methods return non-decreasing weights and owa_risk is invariant."""
    T = 20
    w_crra = owa_l_moment_crm_weights(T, k=4, method="CRRA", g=0.5)
    w_msd = owa_l_moment_crm_weights(T, k=4, method="MSD")
    assert np.all(np.diff(w_crra) >= -1e-8)
    assert np.all(np.diff(w_msd) >= -1e-8)

    rng = np.random.default_rng(0)
    R = rng.normal(0.0, 0.02, size=(T, 3))
    w = np.array([0.4, 0.3, 0.3])
    np.testing.assert_allclose(
        owa_risk(w, R, w_crra), owa_risk(w, R, w_crra[::-1]), rtol=1e-12
    )


def test_backtest_sortino_ratio_annualization():
    """Sortino ratio must use annualized excess return over RMS downside deviation."""
    rng = np.random.default_rng(123)
    dates = pd.date_range("2020-01-01", periods=504, freq="B")
    rets = pd.Series(rng.normal(0.0005, 0.01, len(dates)), index=dates)
    weights = pd.DataFrame({"A": 1.0}, index=dates)
    rf = 0.02
    ppy = 252.0

    br = BacktestResult(weights=weights, returns=rets, opt_results=[])
    summary = br.summary(risk_free_rate=rf, periods_per_year=ppy)

    mar = rf / ppy
    expected_dd = np.sqrt(np.mean(np.minimum(rets - mar, 0.0) ** 2)) * np.sqrt(ppy)
    expected_sortino = ((rets - mar).mean() * ppy) / expected_dd
    np.testing.assert_allclose(summary.loc["Sortino Ratio", "Gross"], expected_sortino, rtol=1e-12)


def test_composite_portfolio_clear_objectives():
    """RegimePortfolio and MultLayerPortfolio clear_objectives must clear child portfolios."""
    p1 = Portfolio(assets=["A", "B"])
    p1.add_objective(type="risk", name="StdDev")
    p2 = Portfolio(assets=["A", "B"])
    p2.add_objective(type="return", name="mean")

    rp = RegimePortfolio([p1, p2], ["bull", "bear"])
    rp.clear_objectives()
    assert p1.objectives == []
    assert p2.objectives == []

    root = Portfolio(assets=["Sub1", "C"])
    root.add_objective(type="risk", name="StdDev")
    sub = Portfolio(assets=["A", "B"])
    sub.add_objective(type="risk", name="StdDev")
    mlp = MultLayerPortfolio(root_portfolio=root)
    mlp.add_sub_portfolio(meta_asset_name="Sub1", sub_portfolio=sub)
    mlp.clear_objectives()
    assert root.objectives == []
    assert sub.objectives == []


def test_he_litterman_default_omega_matches_pypfopt():
    """He-Litterman Omega=None must default to diag(diag(tau * P @ Sigma @ P.T))."""
    rng = np.random.default_rng(7)
    R = rng.normal(0.001, 0.02, (120, 4))
    Sigma = np.cov(R.T, ddof=1)
    P = np.array([[1.0, -1.0, 0.0, 0.0], [0.0, 1.0, -1.0, 0.0]])
    q = np.array([0.005, 0.002])
    tau = 0.05

    expected_omega = np.diag(np.diag(tau * P @ Sigma @ P.T))
    res_default = black_litterman(R, P, q, tau=tau, formulation="he_litterman")
    res_explicit = black_litterman(
        R, P, q, Omega=expected_omega, tau=tau, formulation="he_litterman"
    )
    np.testing.assert_allclose(res_default["mu"], res_explicit["mu"], rtol=1e-12)
    np.testing.assert_allclose(res_default["sigma"], res_explicit["sigma"], rtol=1e-12)


@pytest.mark.parametrize("N", [2, 3, 5, 10])
def test_centroid_ranking_simplex_properties(N):
    """Almgren-Chriss centroid vector must sum to 1 and be strictly decreasing."""
    c = centroid_ranking(N)
    np.testing.assert_allclose(c.sum(), 1.0, rtol=1e-12)
    assert np.all(np.diff(c) < 0)


def test_rmt_shrunk_differs_from_fixed_and_detone_correlation_space():
    """Targeted shrinkage (alpha=0) must differ from constant-residual fixed denoising."""
    rng = np.random.default_rng(42)
    T, N = 200, 30
    signal = rng.normal(size=(T, 2)) @ rng.normal(size=(2, N)) * 0.6
    X = signal + rng.normal(size=(T, N))
    sigma = np.cov(X, rowvar=False)
    q = T / N

    cov_fixed = denoise_covariance(sigma, q, method="fixed")
    cov_shrunk = denoise_covariance(sigma, q, method="shrunk", alpha=0.0)
    assert not np.allclose(cov_fixed, cov_shrunk)
    np.testing.assert_allclose(np.diag(cov_shrunk), np.diag(sigma), rtol=1e-10)

    # Detone in correlation space removes market mode regardless of asset variance scaling
    cov_detoned = detone_covariance(sigma, n_components=1)
    assert np.min(np.linalg.eigvalsh(cov_detoned)) > 0


def test_dbht_find_disjoint_excludes_all_three_clique_vertices():
    """FindDisjoint must exclude all three vertices of the separating 3-clique."""
    adj = np.ones((6, 6)) - np.eye(6)
    cliq = np.array([1, 3, 5])
    _, indx_not = FindDisjoint(adj, cliq)
    remaining = set(indx_not.flatten().tolist())
    assert remaining == {0, 2, 4}


def test_charnes_cooper_lpm_nonzero_mar_and_box_robust_short():
    """LPM/SemiStdDev ratio optimization scales mar by kappa; box robust works with shorts."""
    rng = np.random.default_rng(11)
    R = pd.DataFrame(
        rng.normal([0.002, 0.001, 0.0005, 0.0015], [0.02, 0.015, 0.01, 0.018], (120, 4)),
        columns=["A", "B", "C", "D"],
    )

    # 1. Ratio optimization with non-zero MAR
    port = Portfolio(assets=list(R.columns))
    port.add_constraint(type="full_investment")
    port.add_constraint(type="long_only")
    port.add_objective(type="return", name="mean")
    port.add_objective(type="risk", name="SemiStdDev", arguments={"mar": 0.001})
    res = optimize_portfolio(R, port, optimize_method="ROI", maxSR=True)
    assert res["status"] in ["optimal", "optimal_inaccurate"]
    w_opt = res["weights"].values
    np.testing.assert_allclose(w_opt.sum(), 1.0, atol=1e-5)

    # Verify Sortino ratio at w_opt beats equal-weight
    def sortino_val(w):
        pr = R.values @ w
        dd = np.sqrt(np.mean(np.minimum(pr - 0.001, 0.0) ** 2))
        return np.mean(pr) / dd

    assert sortino_val(w_opt) >= sortino_val(np.full(4, 0.25)) - 1e-6

    # 2. Box return uncertainty with short selling allowed
    port_no_rob = Portfolio(assets=list(R.columns))
    port_no_rob.add_constraint(type="full_investment")
    port_no_rob.add_constraint(type="box", min=-0.5, max=1.0)
    port_no_rob.add_objective(type="return", name="mean")
    port_no_rob.add_objective(type="risk", name="StdDev", risk_aversion=2.0)

    w_base = optimize_portfolio(R, port_no_rob, optimize_method="ROI")["weights"].values
    w_rob = optimize_portfolio(
        R, port_no_rob, optimize_method="ROI", delta_mu=0.002, robust_mu_type="box"
    )["weights"].values
    assert not np.allclose(w_base, w_rob, atol=1e-4)


def test_cla_handles_equal_expected_returns_without_type_error():
    """CLA must not raise TypeError when equal expected returns yield lam=None in Case B."""
    mu = np.array([0.05, 0.05, 0.05, 0.08])
    cov = np.array(
        [
            [0.04, 0.01, 0.005, 0.01],
            [0.01, 0.05, 0.01, 0.005],
            [0.005, 0.01, 0.03, 0.01],
            [0.01, 0.005, 0.01, 0.06],
        ]
    )
    cla = CLA(mu, cov, np.zeros(4), np.ones(4))
    cla.solve()
    w = cla.min_volatility()
    np.testing.assert_allclose(w.sum(), 1.0, atol=1e-6)


def test_discrete_allocation_lp_alignment_and_greedy_fallback():
    """lp_portfolio must align prices with weights even after greedy_portfolio sorts weights."""
    weights = {"CHEAP": 0.2, "EXPENSIVE": 0.8}
    prices = pd.Series({"EXPENSIVE": 500.0, "CHEAP": 10.0})
    da = DiscreteAllocation(weights, prices, total_portfolio_value=1000.0)
    da.greedy_portfolio()  # sorts self.weights in-place
    alloc_lp, leftover_lp = da.lp_portfolio()

    # Exact optimal allocation: 1 share of EXPENSIVE ($500) + 50? No, 80% of 1000 is $800 -> 1 or 2 shares:
    # 2 * 500 = $1000 (delta_E=200, delta_C=200, sum=400) vs 1 * 500 + 20 * 10 = $700 (delta=300+0+300=600)
    # Key invariant: total cost using real prices <= 1000 and matches direct aligned LP
    da_fresh = DiscreteAllocation(weights, prices, total_portfolio_value=1000.0)
    alloc_fresh, leftover_fresh = da_fresh.lp_portfolio()
    assert alloc_lp == alloc_fresh
    np.testing.assert_allclose(leftover_lp, leftover_fresh, atol=1e-9)
    total_spent = sum(shares * prices[t] for t, shares in alloc_lp.items())
    assert total_spent <= 1000.0 + 1e-6

    # Greedy fallback when current_total == 0 and top-weight asset is unaffordable
    da_small = DiscreteAllocation(
        {"EXPENSIVE": 0.8, "CHEAP": 0.2},
        pd.Series({"EXPENSIVE": 500.0, "CHEAP": 10.0}),
        total_portfolio_value=50.0,
    )
    alloc_small, leftover_small = da_small.greedy_portfolio()
    assert alloc_small.get("CHEAP", 0) == 1
    assert leftover_small == 40.0
