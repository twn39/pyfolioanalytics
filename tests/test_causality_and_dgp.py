"""Temporal causality (look-ahead), independent ledger replay, DGP calibration, and value-function convexity tests."""

import numpy as np
import pandas as pd
import pytest

from pyfolioanalytics.backtest import _infer_periods_per_year, backtest_portfolio
from pyfolioanalytics.moments import set_portfolio_moments
from pyfolioanalytics.optimize import optimize_portfolio
from pyfolioanalytics.portfolio import Portfolio, RegimePortfolio

# ── 1. Temporal Causality & Look-Ahead Probes ──────────────────────────────────


def test_backtest_prefix_invariance_under_future_perturbation(stocks_data):
    """Mutating returns strictly after cutoff must leave all pre-cutoff weights and returns identical."""
    R = stocks_data.iloc[:360, :4].copy()
    cutoff_idx = 240
    cutoff_date = R.index[cutoff_idx]

    R_perturbed = R.copy()
    # Wildly flip and amplify all future returns from cutoff onward
    R_perturbed.iloc[cutoff_idx:] = -5.0 * R.iloc[cutoff_idx:] + 0.03

    port = Portfolio(assets=list(R.columns))
    port.add_constraint(type="full_investment").add_constraint(type="long_only")
    port.add_objective(type="risk", name="StdDev")

    bt_base = backtest_portfolio(
        R, port, rebalance_periods="ME", ptc=0.001, training_period=100, rolling_window=100
    )
    bt_pert = backtest_portfolio(
        R_perturbed,
        port,
        rebalance_periods="ME",
        ptc=0.001,
        training_period=100,
        rolling_window=100,
    )

    pre = bt_base.returns.index < cutoff_date
    assert pre.sum() > 50
    np.testing.assert_allclose(
        bt_base.weights.loc[pre].values, bt_pert.weights.loc[pre].values, atol=1e-12
    )
    np.testing.assert_allclose(
        bt_base.eop_weights.loc[pre].values,
        bt_pert.eop_weights.loc[pre].values,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        bt_base.returns.loc[pre].values, bt_pert.returns.loc[pre].values, atol=1e-12
    )
    np.testing.assert_allclose(
        bt_base.turnover.loc[pre].values, bt_pert.turnover.loc[pre].values, atol=1e-12
    )


def test_backtest_same_bar_rebalance_day_isolation(stocks_data):
    """Mutating ONLY the rebalance day's return must not alter that day's target BOP weights."""
    R = stocks_data.iloc[:260, :4].copy()
    port = Portfolio(assets=list(R.columns))
    port.add_constraint(type="full_investment").add_constraint(type="long_only")
    port.add_objective(type="risk", name="CVaR", arguments={"p": 0.95})

    bt_base = backtest_portfolio(
        R, port, rebalance_periods="ME", training_period=100, rolling_window=100
    )
    # Pick an actual rebalance date from opt_results (2nd rebalance)
    rebal_date = bt_base.opt_results[1]["date"]
    # First trading day in R on or after rebal_date
    bar_idx = R.index.get_indexer([rebal_date], method="bfill")[0]
    bar_date = R.index[bar_idx]

    R_shocked = R.copy()
    R_shocked.loc[bar_date] = np.array([0.25, -0.25, 0.15, -0.15])

    bt_shocked = backtest_portfolio(
        R_shocked, port, rebalance_periods="ME", training_period=100, rolling_window=100
    )
    # Target BOP weights on bar_date must depend strictly on t < bar_date
    np.testing.assert_allclose(
        bt_base.weights.loc[bar_date].values,
        bt_shocked.weights.loc[bar_date].values,
        atol=1e-12,
    )


def test_regime_portfolio_causality_and_negative_control(stocks_data):
    """Future regime changes must not leak backward; negative control proves probe catches leaks."""
    R = stocks_data.iloc[:320, :4].copy()
    cutoff_date = R.index[220]

    p_calm = Portfolio(assets=list(R.columns)).add_constraint(type="full_investment").add_constraint(type="long_only")
    p_calm.add_objective(type="risk", name="StdDev")
    p_stress = Portfolio(assets=list(R.columns)).add_constraint(type="full_investment").add_constraint(type="box", min=0.2, max=0.3)
    p_stress.add_objective(type="risk", name="StdDev")

    regimes_a = pd.Series(0, index=R.index)
    regimes_b = pd.Series(0, index=R.index)
    regimes_b.loc[regimes_b.index >= cutoff_date] = 1

    rp_a = RegimePortfolio([p_calm, p_stress], [0, 1])
    rp_b = RegimePortfolio([p_calm, p_stress], [0, 1])

    bt_a = backtest_portfolio(R, rp_a, rebalance_periods="ME", training_period=100, regimes=regimes_a)
    bt_b = backtest_portfolio(R, rp_b, rebalance_periods="ME", training_period=100, regimes=regimes_b)

    pre = bt_a.returns.index < cutoff_date
    np.testing.assert_allclose(
        bt_a.weights.loc[pre].values, bt_b.weights.loc[pre].values, atol=1e-12
    )

    # Negative control: a leaky full-sample z-score pipeline MUST fail prefix invariance
    def leaky_weights(df: pd.DataFrame) -> pd.DataFrame:
        z = (df - df.mean()) / df.std()
        w = np.exp(z.values)
        return pd.DataFrame(w / w.sum(axis=1, keepdims=True), index=df.index, columns=df.columns)

    R_future_shock = R.copy()
    R_future_shock.iloc[220:] *= 10.0
    w_leak_a = leaky_weights(R).iloc[:220].values
    w_leak_b = leaky_weights(R_future_shock).iloc[:220].values
    assert np.max(np.abs(w_leak_a - w_leak_b)) > 1e-3


# ── 2. Independent Pure-Python Scalar Ledger Replay ────────────────────────────


def test_backtest_reconciles_with_independent_scalar_ledger(stocks_data):
    """Verify vectorized drift, PTC, management fee, and HWM performance fee against bar-by-bar scalar replay."""
    R = stocks_data.iloc[:280, :4]
    port = Portfolio(assets=list(R.columns))
    port.add_constraint(type="full_investment").add_constraint(type="long_only")
    port.add_objective(type="risk", name="StdDev")

    ptc = 0.002
    mgt_fee = 0.015
    perf_fee = 0.20
    init_aum = 1_000_000.0

    bt = backtest_portfolio(
        R,
        port,
        rebalance_periods="ME",
        ptc=ptc,
        initial_aum=init_aum,
        management_fee=mgt_fee,
        performance_fee=perf_fee,
        training_period=100,
        rolling_window=100,
    )

    # Independent bar-by-bar scalar replay using only bt's recorded rebalance dates & target weights
    ppy = _infer_periods_per_year(R.index)
    daily_mgt = mgt_fee / ppy
    rebal_map = {entry["date"]: entry["weights"].values for entry in bt.opt_results}
    rebal_dates = sorted(rebal_map.keys())

    # Identify exact start date of each rebalance slice in bt.returns.index
    slice_starts = set()
    for d in rebal_dates:
        idx = bt.returns.index.get_indexer([d], method="bfill")[0]
        if idx >= 0:
            slice_starts.add(bt.returns.index[idx])
    slice_starts.add(bt.returns.index[0])

    # Identify last trading day of each rebalance slice (where HWM performance fee crystallizes)
    ordered_dates = list(bt.returns.index)
    slice_ends = set()
    for pos, dt in enumerate(ordered_dates):
        if pos == len(ordered_dates) - 1 or ordered_dates[pos + 1] in slice_starts:
            slice_ends.add(dt)

    nav = init_aum
    hwm = init_aum
    eop_w = np.zeros(R.shape[1])
    bop_w = np.full(R.shape[1], 1.0 / R.shape[1])
    replay_gross = []
    replay_net = []
    replay_eop = []

    for dt in ordered_dates:
        prev_nav = nav
        if dt in slice_starts:
            bop_w = bt.weights.loc[dt].values.copy()
            turn = float(np.sum(np.abs(bop_w - eop_w)) / 2.0)
            nav = nav * (1.0 - turn * ptc)
        else:
            bop_w = eop_w.copy()

        r_vec = R.loc[dt].values
        gross_r = float(np.dot(bop_w, r_vec))
        eop_w = (bop_w * (1.0 + r_vec)) / (1.0 + gross_r)
        nav = nav * (1.0 + gross_r) * (1.0 - daily_mgt)

        if dt in slice_ends and nav > hwm:
            nav -= (nav - hwm) * perf_fee
            hwm = nav

        replay_gross.append(gross_r)
        replay_net.append(nav / prev_nav - 1.0)
        replay_eop.append(eop_w.copy())

    np.testing.assert_allclose(bt.returns.values, replay_gross, atol=1e-10)
    np.testing.assert_allclose(bt.net_returns.values, replay_net, atol=1e-10)
    np.testing.assert_allclose(bt.eop_weights.values, np.array(replay_eop), atol=1e-10)


# ── 3. Known Ground-Truth DGP Statistical Calibration ──────────────────────────


def test_dgp_high_dimensional_shrinkage_and_rmt_beat_sample_covariance():
    """In the high-dimensional spiked-factor regime (q = N/T = 0.5), shrinkage & RMT beat sample covariance."""
    N, T = 20, 40
    # True 2-factor spiked covariance matrix with realistic signal-to-noise ratio
    base_rng = np.random.default_rng(100)
    B = base_rng.normal(0.0, 0.006, size=(N, 2))
    sigma_true = B @ B.T + np.diag(np.full(N, 0.01**2))
    L = np.linalg.cholesky(sigma_true)
    cols = [f"A{i}" for i in range(N)]
    port = Portfolio(assets=cols)

    err_sample, err_lw, err_oas, err_rmt = [], [], [], []
    cond_sample, cond_lw, cond_rmt = [], [], []

    for seed in (10, 20, 30, 40, 50):
        rng = np.random.default_rng(seed)
        X = rng.standard_normal((T, N)) @ L.T
        R = pd.DataFrame(X, columns=cols)

        s_samp = set_portfolio_moments(R, port, method="sample")["sigma"]
        s_lw = set_portfolio_moments(R, port, method="ledoit_wolf")["sigma"]
        s_oas = set_portfolio_moments(R, port, method="oas")["sigma"]
        s_rmt = set_portfolio_moments(
            R, port, method="denoised", denoise_method="fixed"
        )["sigma"]

        err_sample.append(float(np.linalg.norm(s_samp - sigma_true, ord="fro")))
        err_lw.append(float(np.linalg.norm(s_lw - sigma_true, ord="fro")))
        err_oas.append(float(np.linalg.norm(s_oas - sigma_true, ord="fro")))
        err_rmt.append(float(np.linalg.norm(s_rmt - sigma_true, ord="fro")))
        cond_sample.append(float(np.linalg.cond(s_samp)))
        cond_lw.append(float(np.linalg.cond(s_lw)))
        cond_rmt.append(float(np.linalg.cond(s_rmt)))

    assert np.mean(err_lw) < np.mean(err_sample)
    assert np.mean(err_oas) < np.mean(err_sample)
    assert np.mean(err_rmt) < np.mean(err_sample)
    assert np.mean(cond_lw) < np.mean(cond_sample)
    assert np.mean(cond_rmt) < np.mean(cond_sample)


def test_dgp_boudt_and_mcd_beat_sample_under_outlier_contamination():
    """Under 5% 10-sigma outlier shocks, Boudt cleaning and MCD robust covariance outperform raw sample."""
    N, T = 5, 240
    vols = np.array([0.008, 0.010, 0.012, 0.014, 0.016])
    corr_true = np.full((N, N), 0.35)
    np.fill_diagonal(corr_true, 1.0)
    sigma_true = corr_true * np.outer(vols, vols)
    L = np.linalg.cholesky(sigma_true)
    cols = [f"A{i}" for i in range(N)]
    port = Portfolio(assets=cols)

    rng = np.random.default_rng(2025)
    X = rng.standard_normal((T, N)) @ L.T
    # Inject 5% extreme 10-sigma black-swan spikes
    shock_rows = rng.choice(T, size=12, replace=False)
    X[shock_rows] += rng.choice([-1.0, 1.0], size=(12, N)) * 10.0 * vols
    R = pd.DataFrame(X, columns=cols)

    s_samp = set_portfolio_moments(R, port, method="sample")["sigma"]
    s_boudt = set_portfolio_moments(
        R, port, method="sample", clean_returns="boudt", clean_alpha=0.05
    )["sigma"]
    s_mcd = set_portfolio_moments(R, port, method="mcd")["sigma"]

    e_samp = float(np.linalg.norm(s_samp - sigma_true, ord="fro"))
    e_boudt = float(np.linalg.norm(s_boudt - sigma_true, ord="fro"))
    e_mcd = float(np.linalg.norm(s_mcd - sigma_true, ord="fro"))
    assert e_boudt < 0.5 * e_samp
    assert e_mcd < 0.5 * e_samp


def test_dgp_asymptotic_consistency_with_sample_size():
    """As sample size T grows (100 -> 800 -> 4000), covariance error shrinks monotonically."""
    N = 6
    base_rng = np.random.default_rng(7)
    A = base_rng.normal(0.0, 0.01, size=(N, N))
    sigma_true = A @ A.T + np.diag(np.full(N, 0.005**2))
    L = np.linalg.cholesky(sigma_true)
    cols = [f"A{i}" for i in range(N)]
    port = Portfolio(assets=cols)

    rng = np.random.default_rng(999)
    X_big = rng.standard_normal((4000, N)) @ L.T

    errs = []
    for T in (100, 800, 4000):
        R = pd.DataFrame(X_big[:T], columns=cols)
        s_hat = set_portfolio_moments(R, port, method="ledoit_wolf")["sigma"]
        errs.append(float(np.linalg.norm(s_hat - sigma_true, ord="fro")))

    assert errs[0] > errs[1] > errs[2]


# ── 4. Black-Box Strong Duality Consequences (Value-Function Convexity) ────────


@pytest.mark.parametrize("risk_name,risk_args", [
    ("StdDev", {}),
    ("CVaR", {"p": 0.95}),
    ("CDaR", {"p": 0.95}),
    ("MAD", {}),
])
def test_pareto_frontier_value_function_convexity_and_monotonicity(
    stocks_data, risk_name, risk_args
):
    """By convex duality, optimal risk f*(mu_target) must be convex and non-decreasing in mu_target."""
    from pyfolioanalytics.risk import MAD, CDaR, CVaR

    R = stocks_data.iloc[:180, :5]
    mu = R.mean().values

    # Find feasible minimum-risk portfolio return and highest asset return
    p_base = Portfolio(assets=list(R.columns)).add_constraint(type="full_investment").add_constraint(type="long_only")
    p_base.add_objective(type="risk", name=risk_name, arguments=risk_args)
    w_min = optimize_portfolio(R, p_base, optimize_method="ROI")["weights"].values
    mu_min_risk = float(mu @ w_min)
    mu_max = float(np.max(mu))
    # Pick three strictly increasing targets between min-risk return and max achievable return
    mu1 = mu_min_risk + 0.15 * (mu_max - mu_min_risk)
    mu3 = mu_min_risk + 0.75 * (mu_max - mu_min_risk)
    mu2 = 0.5 * (mu1 + mu3)

    sigma = R.cov().values

    def _eval(w: np.ndarray) -> float:
        if risk_name == "StdDev":
            return float(np.sqrt(w @ sigma @ w))
        if risk_name == "CVaR":
            return CVaR(w, R.values, p=0.95)
        if risk_name == "CDaR":
            return CDaR(w, R.values, p=0.95)
        return MAD(w, R.values)

    vals = []
    for target in (mu1, mu2, mu3):
        p = Portfolio(assets=list(R.columns)).add_constraint(type="full_investment").add_constraint(type="long_only")
        p.add_objective(type="return", name="mean", target=target)
        p.add_objective(type="risk", name=risk_name, arguments=risk_args)
        res = optimize_portfolio(R, p, optimize_method="ROI")
        assert res["status"] in ("optimal", "optimal_inaccurate")
        vals.append(_eval(res["weights"].values))

    f1, f2, f3 = vals
    # Non-decreasing along efficient frontier
    assert f1 <= f2 + 1e-4
    assert f2 <= f3 + 1e-4
    # Convexity of optimal value function: f*(mid) <= 0.5*(f*(lo) + f*(hi))
    assert f2 <= 0.5 * (f1 + f3) + 1e-4


def test_constraint_relaxation_monotonically_improves_optimal_risk(stocks_data):
    """Widening box bounds or turnover limits must never worsen the global optimum."""
    R = stocks_data.iloc[:200, :5]
    sigma = R.cov().values

    box_risks = []
    for lo, hi in [(0.18, 0.22), (0.05, 0.45), (0.0, 1.0)]:
        p = Portfolio(assets=list(R.columns)).add_constraint(type="full_investment")
        p.add_constraint(type="box", min=lo, max=hi)
        p.add_objective(type="risk", name="StdDev")
        w = optimize_portfolio(R, p, optimize_method="ROI")["weights"].values
        box_risks.append(float(np.sqrt(w @ sigma @ w)))
    assert box_risks[0] >= box_risks[1] - 1e-6 >= box_risks[2] - 1e-6

    w0 = np.full(5, 0.2)
    turn_risks = []
    for cap in (0.05, 0.25, 1.0):
        p = Portfolio(assets=list(R.columns)).add_constraint(type="full_investment").add_constraint(type="long_only")
        p.add_constraint(type="turnover", turnover_target=cap)
        p.add_objective(type="risk", name="StdDev")
        w = optimize_portfolio(R, p, optimize_method="ROI", weight_initial=w0)["weights"].values
        turn_risks.append(float(np.sqrt(w @ sigma @ w)))
    assert turn_risks[0] >= turn_risks[1] - 1e-6 >= turn_risks[2] - 1e-6
