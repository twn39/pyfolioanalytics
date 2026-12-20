import numpy as np
import pytest

from pyfolioanalytics.optimize import optimize_portfolio
from pyfolioanalytics.portfolio import Portfolio


def test_cross_solver_stability(stocks_data):
    """
    Test that mathematically equivalent convex problems yield the same optimal weights
    regardless of the underlying solver engine (CLARABEL vs OSQP vs SCS).
    This acts as a proof of mathematical stability for our risk models.
    """
    R = stocks_data.iloc[:, :5]
    port = Portfolio(assets=list(R.columns))
    port.add_constraint(type="full_investment")
    port.add_constraint(type="long_only")

    # Use StdDev (Quadratic) to test cross-solver capabilities for all convex solvers
    port.add_objective(type="risk", name="StdDev")

    # 1. Force SCS Solver (First-order Splitting Conic Solver)
    res_scs = optimize_portfolio(
        R, port, optimize_method="ROI", solver="SCS", solver_kwargs={"eps": 1e-6}
    )
    assert res_scs["status"] in ["optimal", "optimal_inaccurate"]
    w_scs = res_scs["weights"]

    # 2. Force OSQP Solver (Operator Splitting Quadratic Program)
    res_osqp = optimize_portfolio(R, port, optimize_method="ROI", solver="OSQP")
    assert res_osqp["status"] in ["optimal", "optimal_inaccurate"]
    w_osqp = res_osqp["weights"]

    # 3. Force CLARABEL Solver (Modern robust Interior Point)
    res_clarabel = optimize_portfolio(R, port, optimize_method="ROI", solver="CLARABEL")
    assert res_clarabel["status"] in ["optimal", "optimal_inaccurate"]
    w_clarabel = res_clarabel["weights"]

    # Assert Cross-Solver Homotopy / Equivalence
    # Because solvers have different precision limits (SCS is often ~1e-4), we use a tolerant atol.
    assert np.allclose(w_scs, w_osqp, atol=2e-3), f"SCS vs OSQP mismatch: {w_scs} vs {w_osqp}"
    assert np.allclose(w_osqp, w_clarabel, atol=2e-3), f"OSQP vs CLARABEL mismatch: {w_osqp} vs {w_clarabel}"

def test_fallback_cascade(stocks_data):
    """
    Test the cascade fallback mechanism by asking for a dummy non-existent solver.
    It should warn, then fall back to CLARABEL/OSQP/SCS and succeed.
    """
    R = stocks_data.iloc[:, :3]
    port = Portfolio(assets=list(R.columns))
    port.add_constraint(type="full_investment")
    port.add_objective(type="risk", name="StdDev")

    with pytest.warns(UserWarning, match="attempting fallback solvers"):
        res = optimize_portfolio(R, port, optimize_method="ROI", solver="NON_EXISTENT_SOLVER_123")

    assert res["status"] in ["optimal", "optimal_inaccurate"]
    assert np.isclose(np.sum(res["weights"]), 1.0)


def test_roi_vs_cla_min_vol_and_max_sharpe(stocks_data):
    """Strongly convex GMV and Max Sharpe weights must match between ROI (CLARABEL) and CLA."""
    R = stocks_data.iloc[:, :5]

    port_gmv = Portfolio(assets=list(R.columns))
    port_gmv.add_constraint(type="full_investment").add_constraint(type="box", min=0.05, max=0.45)
    port_gmv.add_objective(type="risk", name="StdDev")
    w_roi = optimize_portfolio(R, port_gmv, optimize_method="ROI")["weights"].values
    w_cla = optimize_portfolio(R, port_gmv, optimize_method="CLA")["weights"].values
    np.testing.assert_allclose(w_roi, w_cla, atol=1e-4)

    port_sr = Portfolio(assets=list(R.columns))
    port_sr.add_constraint(type="full_investment").add_constraint(type="box", min=0.05, max=0.45)
    port_sr.add_objective(type="return", name="mean")
    port_sr.add_objective(type="risk", name="StdDev")
    w_roi_sr = optimize_portfolio(R, port_sr, optimize_method="ROI", maxSR=True)["weights"].values
    w_cla_sr = optimize_portfolio(R, port_sr, optimize_method="CLA")["weights"].values
    np.testing.assert_allclose(w_roi_sr, w_cla_sr, atol=1e-3)


@pytest.mark.parametrize("risk_name,risk_args", [("CVaR", {"p": 0.95}), ("MAD", {})])
def test_lp_cross_solver_objective_equivalence(stocks_data, risk_name, risk_args):
    """LP objectives (CVaR/MAD) can have multiple optimal vertices; optimal objective values must match across solvers."""
    R = stocks_data.iloc[:150, :5]
    port = Portfolio(assets=list(R.columns))
    port.add_constraint(type="full_investment").add_constraint(type="long_only")
    port.add_objective(type="risk", name=risk_name, arguments=risk_args)

    res_clarabel = optimize_portfolio(R, port, optimize_method="ROI", solver="CLARABEL")
    res_highs = optimize_portfolio(R, port, optimize_method="ROI", solver="HIGHS")
    res_scs = optimize_portfolio(
        R, port, optimize_method="ROI", solver="SCS", solver_kwargs={"eps": 1e-6}
    )

    for res in (res_clarabel, res_highs, res_scs):
        assert res["status"] in ("optimal", "optimal_inaccurate")
        assert np.isclose(res["weights"].sum(), 1.0, atol=1e-4)

    from pyfolioanalytics.risk import MAD, CVaR

    eval_fn = (
        (lambda w: CVaR(w, R.values, p=0.95))
        if risk_name == "CVaR"
        else (lambda w: MAD(w, R.values))
    )
    v_clarabel = eval_fn(res_clarabel["weights"].values)
    v_highs = eval_fn(res_highs["weights"].values)
    v_scs = eval_fn(res_scs["weights"].values)
    np.testing.assert_allclose(v_clarabel, v_highs, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(v_clarabel, v_scs, rtol=1e-3, atol=1e-4)


def test_erc_spinu_convex_matches_slsqp_nonlinear(stocks_data):
    """Spinu convex log-barrier ERC must agree with SLSQP nonlinear ERC."""
    from pyfolioanalytics.moments import set_portfolio_moments
    from pyfolioanalytics.solvers import solve_nonlinear

    R = stocks_data.iloc[:, :5]
    port = Portfolio(assets=list(R.columns))
    port.add_constraint(type="full_investment").add_constraint(type="long_only")
    port.add_objective(type="risk_budget", name="StdDev", min_concentration=True)

    res_convex = optimize_portfolio(R, port, optimize_method="ROI")
    moments = set_portfolio_moments(R, port)
    res_slsqp = solve_nonlinear(moments, port.get_constraints(), port.objectives, R=R.values)

    assert res_convex["status"] in ("optimal", "optimal_inaccurate")
    assert res_slsqp["status"] in ("optimal", "optimal_inaccurate")
    np.testing.assert_allclose(res_convex["weights"].values, res_slsqp["weights"], atol=1e-3)

