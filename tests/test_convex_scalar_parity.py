"""Contract tests verifying exact parity between convex optimization objectives and scalar risk.py evaluators."""

import numpy as np
import pandas as pd
import pytest

from pyfolioanalytics.convex_solvers import ConvexOptimizer
from pyfolioanalytics.moments import set_portfolio_moments
from pyfolioanalytics.optimize import optimize_portfolio
from pyfolioanalytics.portfolio import Portfolio
from pyfolioanalytics.random_portfolios import rp_transform
from pyfolioanalytics.risk import (
    LPM,
    MAD,
    UCI,
    CDaR,
    CVaR,
    EDaR,
    EVaR,
    RLDaR,
    RLVaR,
    owa_gmd_weights,
    owa_l_moment_crm_weights,
    owa_risk,
    semi_MAD,
)
from pyfolioanalytics.solvers import create_penalized_objective, solve_milp_cardinality


@pytest.fixture(scope="module")
def fractional_tail_returns():
    """Returns with T=73 so alpha*T = 0.05*73 = 3.65 (non-integer tail count)."""
    rng = np.random.default_rng(2026)
    data = rng.normal(0.0005, 0.015, size=(73, 5))
    return pd.DataFrame(data, columns=[f"A{i}" for i in range(5)])


@pytest.mark.parametrize(
    "risk_name,risk_args,scalar_fn",
    [
        ("CVaR", {"p": 0.95}, lambda w, R: CVaR(w, R, p=0.95)),
        ("CDaR", {"p": 0.95}, lambda w, R: CDaR(w, R, p=0.95)),
        ("EVaR", {"p": 0.95}, lambda w, R: EVaR(w, R, p=0.95)),
        ("EDaR", {"p": 0.95}, lambda w, R: EDaR(w, R, p=0.95)),
        ("RLVaR", {"p": 0.95, "kappa": 0.3}, lambda w, R: RLVaR(w, R, p=0.95, kappa=0.3)),
        ("RLDaR", {"p": 0.95, "kappa": 0.3}, lambda w, R: RLDaR(w, R, p=0.95, kappa=0.3)),
        ("MAD", {}, lambda w, R: MAD(w, R)),
        ("semi_MAD", {}, lambda w, R: semi_MAD(w, R)),
        ("UCI", {}, lambda w, R: UCI(w, R)),
        ("LPM", {"p": 1, "rf": 0.0002}, lambda w, R: LPM(w, R, p=1, rf=0.0002)),
        ("LPM", {"p": 2, "rf": 0.0002}, lambda w, R: LPM(w, R, p=2, rf=0.0002)),
        ("SemiStdDev", {"mar": 0.0002}, lambda w, R: LPM(w, R, p=2, rf=0.0002)),
        (
            "OWA",
            {"owa_weights": owa_gmd_weights(73)},
            lambda w, R: owa_risk(w, R, owa_gmd_weights(73)),
        ),
        (
            "OWA",
            {"owa_weights": owa_l_moment_crm_weights(73, k=3)},
            lambda w, R: owa_risk(w, R, owa_l_moment_crm_weights(73, k=3)),
        ),
    ],
)
def test_convex_objective_matches_scalar_risk(
    fractional_tail_returns, risk_name, risk_args, scalar_fn
):
    """ConvexOptimizer objective value at w* must match scalar risk.py(w*) even for fractional alpha*T."""
    R = fractional_tail_returns
    port = Portfolio(assets=list(R.columns))
    port.add_constraint(type="full_investment")
    port.add_constraint(type="long_only")
    port.add_objective(type="risk", name=risk_name, arguments=risk_args)

    moments = set_portfolio_moments(R, port)
    opt = ConvexOptimizer(moments, port.get_constraints(), port.objectives, R=R.values)
    res = opt.solve()

    assert res["status"] in ("optimal", "optimal_inaccurate")
    w_opt = res["weights"]
    scalar_val = scalar_fn(w_opt, R.values)
    np.testing.assert_allclose(res["obj_value"], scalar_val, rtol=1e-3, atol=1e-4)


def test_milp_cardinality_allows_short_selling_and_reads_p(fractional_tail_returns):
    """solve_milp_cardinality must honor negative lower bounds and p=0.95 for CVaR."""
    R = fractional_tail_returns
    port = Portfolio(assets=list(R.columns))
    port.add_constraint(type="full_investment")
    port.add_constraint(type="box", min=-0.5, max=1.5)
    port.add_objective(type="risk", name="CVaR", arguments={"p": 0.90})

    moments = set_portfolio_moments(R, port)
    res = solve_milp_cardinality(
        moments, port.get_constraints(), port.objectives, max_pos=3, R=R.values
    )
    assert res["status"] in ("optimal", "optimal_inaccurate")
    w = res["weights"]
    assert int(np.sum(np.abs(w) > 1e-5)) <= 3
    np.testing.assert_allclose(res["obj_value"], CVaR(w, R.values, p=0.90), rtol=1e-3, atol=1e-4)


def test_penalized_objective_risk_budget_fraction_scale(fractional_tail_returns):
    """Risk-budget max_prisk in [0, 1] must not falsely trigger penalties against [0, 1] pct_contrib."""
    R = fractional_tail_returns
    port = Portfolio(assets=list(R.columns))
    port.add_constraint(type="full_investment")
    port.add_constraint(type="long_only")
    port.add_objective(type="risk_budget", name="StdDev", max_prisk=0.35, min_prisk=0.05)

    moments = set_portfolio_moments(R, port)
    obj_fn = create_penalized_objective(moments, port.get_constraints(), port.objectives, R=R.values)
    w_eq = np.full(R.shape[1], 1.0 / R.shape[1])
    # Equal weight has ~0.20 risk contribution per asset, well inside [0.05, 0.35] -> zero penalty
    assert obj_fn(w_eq) < 1e-6


def test_rp_transform_terminates_on_zero_slack_bounds():
    """rp_transform must terminate cleanly when box bounds pin every asset weight."""
    port = Portfolio(assets=["A", "B", "C"])
    port.add_constraint(type="full_investment")
    port.add_constraint(type="box", min=[0.3, 0.3, 0.4], max=[0.3, 0.3, 0.4])
    pts = rp_transform(port, permutations=50, max_iter=100)
    assert len(pts) >= 1
    np.testing.assert_allclose(pts[0], [0.3, 0.3, 0.4])


def test_multiple_group_constraints_do_not_overwrite(fractional_tail_returns):
    """Adding multiple group constraints must accumulate rather than overwrite."""
    R = fractional_tail_returns
    port = Portfolio(assets=list(R.columns))
    port.add_constraint(type="full_investment")
    port.add_constraint(type="long_only")
    port.add_constraint(type="group", groups=[[0, 1]], group_min=[0.3], group_max=[0.5])
    port.add_constraint(type="group", groups=[[2, 3, 4]], group_min=[0.5], group_max=[0.7])

    c = port.get_constraints()
    assert len(c["groups"]) == 2
    res = optimize_portfolio(R, port, optimize_method="ROI")
    w = res["weights"].values
    assert 0.3 - 1e-5 <= w[0] + w[1] <= 0.5 + 1e-5
    assert 0.5 - 1e-5 <= w[2] + w[3] + w[4] <= 0.7 + 1e-5


@pytest.mark.parametrize(
    "risk_name,risk_args,scalar_fn",
    [
        ("StdDev", {}, lambda w, R: float(np.sqrt(w @ np.cov(R, rowvar=False) @ w))),
        ("CVaR", {"p": 0.95}, lambda w, R: CVaR(w, R, p=0.95)),
        ("CDaR", {"p": 0.95}, lambda w, R: CDaR(w, R, p=0.95)),
        ("MAD", {}, lambda w, R: MAD(w, R)),
    ],
)
def test_charnes_cooper_ratio_beats_random_simplex_portfolios(
    fractional_tail_returns, risk_name, risk_args, scalar_fn
):
    """Charnes-Cooper max_ratio solution must dominate 500 random feasible portfolios."""
    R = fractional_tail_returns + 0.001  # Guarantee strictly positive excess returns
    port = Portfolio(assets=list(R.columns))
    port.add_constraint(type="full_investment").add_constraint(type="long_only")
    port.add_objective(type="return", name="mean")
    port.add_objective(type="risk", name=risk_name, arguments=risk_args)

    res = optimize_portfolio(R, port, optimize_method="ROI", max_ratio=True)
    assert res["status"] in ("optimal", "optimal_inaccurate")
    w_star = res["weights"].values
    mu = R.mean().values
    star_ratio = float(mu @ w_star) / scalar_fn(w_star, R.values)

    rng = np.random.default_rng(77)
    samples = rng.dirichlet(np.ones(R.shape[1]), size=500)
    max_rand_ratio = max(float(mu @ w) / scalar_fn(w, R.values) for w in samples)
    assert star_ratio >= max_rand_ratio - 1e-4


def test_explicit_moments_kwarg_matches_internal_estimation(fractional_tail_returns):
    """Passing precomputed moments= explicitly must succeed and match default estimation."""
    R = fractional_tail_returns
    port = Portfolio(assets=list(R.columns))
    port.add_constraint(type="full_investment").add_constraint(type="long_only")
    port.add_objective(type="risk", name="StdDev")

    moments = set_portfolio_moments(R, port, method="sample")
    res_auto = optimize_portfolio(R, port, optimize_method="ROI")
    res_explicit = optimize_portfolio(R, port, optimize_method="ROI", moments=moments)

    assert res_explicit["status"] == res_auto["status"]
    np.testing.assert_allclose(
        res_explicit["weights"].values, res_auto["weights"].values, atol=1e-10
    )
