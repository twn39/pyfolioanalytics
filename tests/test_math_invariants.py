"""Mathematical invariant, closed-form analytical solution, KKT, and finite-difference tests."""

import numpy as np
import pandas as pd
import pytest

from pyfolioanalytics.black_litterman import black_litterman, idzorek_omega
from pyfolioanalytics.meucci import entropy_prog, meucci_moments
from pyfolioanalytics.ml import herc_optimization, hrp_optimization
from pyfolioanalytics.optimize import optimize_portfolio
from pyfolioanalytics.portfolio import Portfolio
from pyfolioanalytics.risk import (
    MAD,
    UCI,
    CDaR,
    CVaR,
    EDaR,
    EVaR,
    RLDaR,
    RLVaR,
    SemiDeviation,
    average_drawdown,
    factor_risk_decomposition,
    max_drawdown,
    risk_contribution,
    semi_MAD,
)


@pytest.fixture(scope="module")
def synth_returns():
    rng = np.random.default_rng(31415)
    T, N = 140, 5
    # Distinct asset volatilities and factor loadings prevent clustering distance ties
    vols = np.array([0.008, 0.011, 0.015, 0.020, 0.026])
    drifts = np.array([0.0002, 0.0005, 0.0007, 0.0009, 0.0011])
    f1 = rng.normal(0.0, 1.0, size=(T, 1))
    f2 = rng.normal(0.0, 1.0, size=(T, 1))
    load1 = np.array([0.7, 0.6, 0.2, -0.1, 0.3])
    load2 = np.array([0.1, -0.2, 0.6, 0.7, -0.4])
    idio = rng.normal(0.0, 1.0, size=(T, N))
    raw = f1 * load1 + f2 * load2 + 0.8 * idio
    raw = (raw - raw.mean(axis=0)) / raw.std(axis=0)
    data = raw * vols + drifts
    return pd.DataFrame(data, columns=[f"A{i}" for i in range(N)])


# ── 1. Closed-Form Analytical Solutions ────────────────────────────────────────


def test_unconstrained_gmv_matches_closed_form(synth_returns):
    R = synth_returns
    sigma = R.cov().values
    ones = np.ones(R.shape[1])
    w_exact = np.linalg.solve(sigma, ones)
    w_exact /= ones @ w_exact

    port = Portfolio(assets=list(R.columns))
    port.add_constraint(type="full_investment")
    port.add_constraint(type="box", min=-5.0, max=5.0)
    port.add_objective(type="risk", name="StdDev")

    res = optimize_portfolio(R, port, optimize_method="ROI")
    assert res["status"] in ("optimal", "optimal_inaccurate")
    np.testing.assert_allclose(res["weights"].values, w_exact, atol=1e-6)


def test_unconstrained_max_sharpe_matches_closed_form(synth_returns):
    R = synth_returns
    mu = R.mean().values
    sigma = R.cov().values
    rf = 0.0001
    excess = mu - rf
    w_exact = np.linalg.solve(sigma, excess)
    w_exact /= np.sum(w_exact)

    port = Portfolio(assets=list(R.columns))
    port.add_constraint(type="full_investment")
    port.add_constraint(type="box", min=-5.0, max=5.0)
    port.add_objective(type="return", name="mean")
    port.add_objective(type="risk", name="StdDev")

    res = optimize_portfolio(R, port, optimize_method="ROI", maxSR=True, rf=rf)
    assert res["status"] in ("optimal", "optimal_inaccurate")
    np.testing.assert_allclose(res["weights"].values, w_exact, atol=1e-4)


def test_diagonal_covariance_erc_and_risk_budget_closed_form():
    """For diagonal Sigma = diag(s_i^2), risk budget b_i has exact solution w_i ~ sqrt(b_i) / s_i."""
    vols = np.array([0.05, 0.10, 0.20, 0.40])
    sigma = np.diag(vols**2)
    mu = np.array([[0.01], [0.02], [0.03], [0.04]])
    assets = ["A", "B", "C", "D"]
    dummy_R = pd.DataFrame(np.zeros((10, 4)), columns=assets)

    # Equal risk contribution: w_i ~ 1 / s_i
    w_erc_exact = (1.0 / vols) / np.sum(1.0 / vols)
    port_erc = Portfolio(assets=assets)
    port_erc.add_constraint(type="full_investment").add_constraint(type="long_only")
    port_erc.add_objective(type="risk_budget", name="StdDev", min_concentration=True)

    res_erc = optimize_portfolio(
        dummy_R, port_erc, optimize_method="ROI", moments={"mu": mu, "sigma": sigma}
    )
    assert res_erc["status"] in ("optimal", "optimal_inaccurate")
    np.testing.assert_allclose(res_erc["weights"].values, w_erc_exact, atol=1e-5)

    # Verify equal component risk contributions
    ccr = risk_contribution(res_erc["weights"].values, sigma)
    np.testing.assert_allclose(ccr / ccr.sum(), np.full(4, 0.25), atol=1e-4)


def test_independent_equal_vol_yields_equal_weights_for_hierarchical():
    """Zero-mean orthonormal columns (exact c*I sample covariance) yield 1/N under HRP and HERC."""
    rng = np.random.default_rng(7)
    X = rng.normal(size=(64, 4))
    X = X - X.mean(axis=0, keepdims=True)
    # Orthogonalize centered columns via QR while preserving zero mean
    Q, _ = np.linalg.qr(np.column_stack([np.ones((64, 1)), X]))
    R = pd.DataFrame(Q[:, 1:] * 0.05, columns=["A", "B", "C", "D"])

    w_hrp = hrp_optimization(R)
    # With k=2 on orthogonal equal-vol assets, any (2,2) or (3,1) split yields exact 1/N under HERC-MV
    w_herc = herc_optimization(R, rm="MV", n_clusters=2)
    np.testing.assert_allclose(w_hrp.values, np.full(4, 0.25), atol=1e-7)
    np.testing.assert_allclose(w_herc.values, np.full(4, 0.25), atol=1e-7)


def test_black_litterman_confidence_limits_and_idzorek(synth_returns):
    R = synth_returns.values
    sigma = np.cov(R, rowvar=False)
    mu_prior = R.mean(axis=0)
    P = np.array([[1.0, -1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0, 0.0]])
    q = np.array([0.002, 0.003])

    # Near-zero confidence -> Meucci converges to Mu; He-Litterman converges to equilibrium Pi
    res_zero_m = black_litterman(
        R, P, q=q, Mu=mu_prior, Sigma=sigma,
        Omega="idzorek", view_confidences=np.array([1e-6, 1e-6]),
        formulation="meucci", tau=0.05,
    )
    np.testing.assert_allclose(res_zero_m["mu"].flatten(), mu_prior, atol=1e-7)

    w_mkt = np.full(R.shape[1], 1.0 / R.shape[1])
    pi_eq = 2.5 * (sigma @ w_mkt)
    res_zero_hl = black_litterman(
        R, P, q=q, Sigma=sigma, w_mkt=w_mkt, risk_aversion=2.5,
        Omega="idzorek", view_confidences=np.array([1e-6, 1e-6]),
        formulation="he_litterman", tau=0.05,
    )
    np.testing.assert_allclose(res_zero_hl["mu"].flatten(), pi_eq, atol=1e-7)

    # Full confidence -> posterior satisfies P @ mu_BL == q
    res_full = black_litterman(
        R, P, q=q, Mu=mu_prior, Sigma=sigma,
        Omega="idzorek", view_confidences=np.array([1.0, 1.0]),
        formulation="he_litterman", tau=0.05,
    )
    np.testing.assert_allclose(P @ res_full["mu"].flatten(), q, atol=1e-7)

    # Intermediate confidence strictly interpolates view residual between equilibrium Pi and q
    omega_half = idzorek_omega(np.array([0.5, 0.5]), P, sigma, tau=0.05)
    assert np.all(np.diag(omega_half) > 0)
    res_half = black_litterman(
        R, P, q=q, Sigma=sigma, w_mkt=w_mkt, risk_aversion=2.5,
        Omega=omega_half, formulation="he_litterman", tau=0.05,
    )
    prior_view = P @ pi_eq
    half_view = P @ res_half["mu"].flatten()
    for i in range(2):
        lo, hi = min(prior_view[i], q[i]), max(prior_view[i], q[i])
        assert lo - 1e-9 <= half_view[i] <= hi + 1e-9


def test_meucci_entropy_pooling_identity_and_view_satisfaction(synth_returns):
    R = synth_returns.values
    J = R.shape[0]
    p_prior = np.full(J, 1.0 / J)

    # Simplex-only constraint -> posterior equals prior, zero KL divergence
    res_id = entropy_prog(p_prior, Aeq=np.ones((1, J)), beq=np.array([1.0]))
    q_id = res_id["p_"].flatten()
    np.testing.assert_allclose(q_id, p_prior, atol=1e-7)
    kl_id = float(np.sum(q_id * np.log(q_id / p_prior)))
    assert abs(kl_id) < 1e-10

    # Equality mean view on asset 0
    target_mean = float(R[:, 0].mean() + 0.002)
    Aeq = np.vstack([np.ones(J), R[:, 0]])
    beq = np.array([1.0, target_mean])
    res_view = entropy_prog(p_prior, Aeq=Aeq, beq=beq)
    q_post = res_view["p_"].flatten()

    assert np.isclose(q_post.sum(), 1.0, atol=1e-7)
    assert np.all(q_post > 0.0)
    mom = meucci_moments(R, q_post)
    assert np.isclose(mom["mu"][0], target_mean, atol=1e-6)

    # Posterior must strictly minimize KL divergence vs any feasible perturbation
    # Build perturbation in nullspace of Aeq
    _, _, Vt = np.linalg.svd(Aeq, full_matrices=True)
    null_vec = Vt[2]
    q_pert = q_post + 1e-4 * null_vec
    assert np.all(q_pert > 0)
    kl_post = float(np.sum(q_post * np.log(q_post / p_prior)))
    kl_pert = float(np.sum(q_pert * np.log(q_pert / p_prior)))
    assert kl_post <= kl_pert + 1e-10


# ── 2. Risk Measure Axioms (Properly Stratified by Family) ─────────────────────


@pytest.mark.parametrize(
    "fn",
    [
        lambda w, R: CVaR(w, R, p=0.95),
        lambda w, R: EVaR(w, R, p=0.95),
        lambda w, R: RLVaR(w, R, p=0.95, kappa=0.3),
    ],
)
def test_coherent_tail_risk_axioms(synth_returns, fn):
    """Coherent tail risks satisfy positive homogeneity, cash translation, monotonicity, and subadditivity."""
    R = synth_returns.values
    w1 = np.array([0.4, 0.3, 0.2, 0.1, 0.0])
    w2 = np.array([0.1, 0.1, 0.3, 0.3, 0.2])
    lam = 2.5
    cash = 0.005

    # Positive homogeneity
    np.testing.assert_allclose(fn(lam * w1, R), lam * fn(w1, R), rtol=1e-4, atol=1e-5)
    # Cash translation invariance: rho(R + c) == rho(R) - c (when sum(w) == 1)
    np.testing.assert_allclose(fn(w1, R + cash), fn(w1, R) - cash, rtol=1e-4, atol=1e-5)
    # Monotonicity: strictly higher returns -> lower or equal risk
    assert fn(w1, R + 0.01) <= fn(w1, R) + 1e-6
    # Subadditivity
    assert fn(w1 + w2, R) <= fn(w1, R) + fn(w2, R) + 1e-4


@pytest.mark.parametrize(
    "fn",
    [
        lambda w, R: MAD(w, R),
        lambda w, R: semi_MAD(w, R),
        lambda w, R: SemiDeviation(w, R, rf=0.0),
    ],
)
def test_general_deviation_measure_axioms(synth_returns, fn):
    """Deviation measures satisfy non-negativity, positive homogeneity, and subadditivity."""
    R = synth_returns.values
    w1 = np.array([0.4, 0.3, 0.2, 0.1, 0.0])
    w2 = np.array([0.1, 0.1, 0.3, 0.3, 0.2])

    assert fn(w1, R) >= 0.0
    np.testing.assert_allclose(fn(2.0 * w1, R), 2.0 * fn(w1, R), rtol=1e-6, atol=1e-8)
    assert fn(w1 + w2, R) <= fn(w1, R) + fn(w2, R) + 1e-7


def test_mad_shift_invariance(synth_returns):
    R = synth_returns.values
    w = np.array([0.2, 0.2, 0.2, 0.2, 0.2])
    np.testing.assert_allclose(MAD(w, R + 0.05), MAD(w, R), atol=1e-12)
    np.testing.assert_allclose(semi_MAD(w, R + 0.05), semi_MAD(w, R), atol=1e-12)
    assert MAD(w, np.full_like(R, 0.01)) == 0.0


@pytest.mark.parametrize(
    "fn",
    [
        lambda w, R: CDaR(w, R, p=0.95),
        lambda w, R: EDaR(w, R, p=0.95),
        lambda w, R: RLDaR(w, R, p=0.95, kappa=0.3),
        lambda w, R: max_drawdown(w, R),
        lambda w, R: UCI(w, R),
    ],
)
def test_drawdown_risk_axioms(synth_returns, fn):
    """Drawdown risks satisfy non-negativity, positive homogeneity, subadditivity, and zero on non-negative returns."""
    R = synth_returns.values
    w1 = np.array([0.4, 0.3, 0.2, 0.1, 0.0])
    w2 = np.array([0.1, 0.1, 0.3, 0.3, 0.2])

    assert fn(w1, R) >= 0.0
    np.testing.assert_allclose(fn(2.0 * w1, R), 2.0 * fn(w1, R), rtol=1e-4, atol=1e-5)
    assert fn(w1 + w2, R) <= fn(w1, R) + fn(w2, R) + 1e-4
    # Constant non-negative returns produce zero drawdown
    assert fn(w1, np.full_like(R, 0.002)) <= 1e-7


def test_risk_ordering_chains_and_relativistic_limits(synth_returns):
    """Verify Ahmadi-Javid (2012) & Cajas (2023) ordering chains and kappa -> 0+ limit."""
    R = synth_returns.values
    w = np.array([0.25, 0.20, 0.20, 0.20, 0.15])
    losses = -(R @ w)

    # Tail risk chain: VaR_hist <= CVaR <= EVaR <= RLVaR <= MaxLoss
    var_h = float(np.quantile(losses, 0.95))
    cvar = CVaR(w, R, p=0.95)
    evar = EVaR(w, R, p=0.95)
    rlvar = RLVaR(w, R, p=0.95, kappa=0.3)
    max_loss = float(np.max(losses))
    assert var_h <= cvar + 1e-6
    assert cvar <= evar + 1e-5
    assert evar <= rlvar + 1e-4
    assert rlvar <= max_loss + 1e-4

    # Drawdown risk chain: AvgDD <= CDaR <= EDaR <= RLDaR <= MaxDD
    avg_dd = average_drawdown(w, R)
    cdar = CDaR(w, R, p=0.95)
    edar = EDaR(w, R, p=0.95)
    rldar = RLDaR(w, R, p=0.95, kappa=0.3)
    max_dd = max_drawdown(w, R)
    assert avg_dd <= cdar + 1e-6
    assert cdar <= edar + 1e-5
    assert edar <= rldar + 1e-4
    assert rldar <= max_dd + 1e-4

    # Relativistic limit: lim_{kappa -> 0+} RLVaR == EVaR, RLDaR == EDaR
    rlvar_small = RLVaR(w, R, p=0.95, kappa=1e-2)
    rldar_small = RLDaR(w, R, p=0.95, kappa=1e-2)
    np.testing.assert_allclose(rlvar_small, evar, rtol=1e-2, atol=2e-4)
    np.testing.assert_allclose(rldar_small, edar, rtol=1e-2, atol=2e-4)


# ── 3. Euler Attribution & Finite-Difference Oracles ───────────────────────────


def test_euler_risk_contribution_matches_finite_difference(synth_returns):
    sigma = synth_returns.cov().values
    w = np.array([0.30, 0.25, 0.20, 0.15, 0.10])
    port_std = float(np.sqrt(w @ sigma @ w))

    ccr = risk_contribution(w, sigma)
    np.testing.assert_allclose(ccr.sum(), port_std, rtol=1e-12)

    eps = 1e-6
    fd_ccr = np.empty_like(w)
    for i in range(len(w)):
        e = np.zeros_like(w)
        e[i] = eps
        s_plus = float(np.sqrt((w + e) @ sigma @ (w + e)))
        s_minus = float(np.sqrt((w - e) @ sigma @ (w - e)))
        fd_ccr[i] = w[i] * (s_plus - s_minus) / (2.0 * eps)

    np.testing.assert_allclose(ccr, fd_ccr, rtol=1e-7, atol=1e-9)


def test_factor_risk_decomposition_euler_identity():
    rng = np.random.default_rng(11)
    B = rng.normal(0.5, 0.4, size=(5, 2))
    sigma_f = np.array([[0.04, 0.01], [0.01, 0.02]])
    resid = np.diag([0.005, 0.008, 0.004, 0.007, 0.006])
    w = np.array([0.25, 0.20, 0.20, 0.20, 0.15])

    total_sigma = B @ sigma_f @ B.T + resid
    total_std = float(np.sqrt(w @ total_sigma @ w))
    decomp = factor_risk_decomposition(w, B, sigma_f, residual_sigma=resid, type="StdDev")
    np.testing.assert_allclose(
        float(np.sum(decomp["ccr_factor"]) + decomp["ccr_residual"]),
        total_std,
        rtol=1e-10,
    )


# ── 4. Exact QP KKT & Non-Smooth Local Optimality Certificates ─────────────────


def test_box_constrained_gmv_exact_kkt_conditions(synth_returns):
    """Verify exact KKT stationarity and complementarity on box-constrained GMV."""
    R = synth_returns
    sigma = R.cov().values
    lb = np.array([0.05, 0.05, 0.05, 0.05, 0.05])
    ub = np.array([0.35, 0.35, 0.35, 0.35, 0.35])

    port = Portfolio(assets=list(R.columns))
    port.add_constraint(type="full_investment")
    port.add_constraint(type="box", min=lb.tolist(), max=ub.tolist())
    port.add_objective(type="risk", name="StdDev")

    res = optimize_portfolio(R, port, optimize_method="ROI")
    assert res["status"] in ("optimal", "optimal_inaccurate")
    w = res["weights"].values
    grad = sigma @ w

    interior = (w > lb + 1e-4) & (w < ub - 1e-4)
    at_lb = w <= lb + 1e-4
    at_ub = w >= ub - 1e-4
    assert np.any(interior)

    lam = float(np.mean(grad[interior]))
    # Interior assets share identical marginal variance
    np.testing.assert_allclose(grad[interior], lam, atol=1e-6)
    # Assets pinned at lower bound have marginal variance >= lam
    if np.any(at_lb):
        assert np.all(grad[at_lb] >= lam - 1e-6)
    # Assets pinned at upper bound have marginal variance <= lam
    if np.any(at_ub):
        assert np.all(grad[at_ub] <= lam + 1e-6)


@pytest.mark.parametrize(
    "risk_name,risk_args,eval_fn",
    [
        ("CVaR", {"p": 0.95}, lambda w, R: CVaR(w, R, p=0.95)),
        ("CDaR", {"p": 0.95}, lambda w, R: CDaR(w, R, p=0.95)),
        ("MAD", {}, lambda w, R: MAD(w, R)),
        ("EVaR", {"p": 0.95}, lambda w, R: EVaR(w, R, p=0.95)),
    ],
)
def test_nonsmooth_convex_solution_is_locally_unimprovable(
    synth_returns, risk_name, risk_args, eval_fn
):
    R = synth_returns
    port = Portfolio(assets=list(R.columns))
    port.add_constraint(type="full_investment").add_constraint(type="long_only")
    port.add_objective(type="risk", name=risk_name, arguments=risk_args)

    res = optimize_portfolio(R, port, optimize_method="ROI")
    assert res["status"] in ("optimal", "optimal_inaccurate")
    w_star = res["weights"].values
    f_star = eval_fn(w_star, R.values)

    # Convex combinations with feasible simplex vertices cannot beat w*
    rng = np.random.default_rng(99)
    for _ in range(30):
        v = rng.dirichlet(np.ones(R.shape[1]))
        for step in (1e-3, 1e-2, 0.1):
            w_cand = (1.0 - step) * w_star + step * v
            assert eval_fn(w_cand, R.values) >= f_star - 1e-4


# ── 5. Column Permutation Invariance (Distinguishing Convex/HERC vs HRP) ───────


@pytest.mark.parametrize("method", ["ROI", "CLA", "HERC"])
def test_column_permutation_invariance_strong_methods(synth_returns, method):
    """Permuting asset columns must yield identically permuted weights for ROI, CLA, and HERC."""
    R = synth_returns
    perm = ["A3", "A0", "A4", "A1", "A2"]
    R_perm = R[perm]

    def _run(df):
        p = Portfolio(assets=list(df.columns))
        p.add_constraint(type="full_investment").add_constraint(type="long_only")
        p.add_objective(type="risk", name="StdDev")
        return optimize_portfolio(df, p, optimize_method=method)["weights"]

    w_orig = _run(R)
    w_perm = _run(R_perm).reindex(R.columns)
    np.testing.assert_allclose(w_perm.values, w_orig.values, atol=1e-5)


def test_hrp_even_bisection_swap_symmetry():
    """HRP recursive bisection is invariant to swapping left/right halves of an even ordered list."""
    from pyfolioanalytics.ml import get_recursive_bisection

    rng = np.random.default_rng(5)
    A = rng.normal(size=(4, 4))
    cov = A @ A.T + np.eye(4) * 0.5
    w1 = get_recursive_bisection(cov, [0, 1, 2, 3], method="HRP")
    w2 = get_recursive_bisection(cov, [2, 3, 0, 1], method="HRP")
    np.testing.assert_allclose(w1.values, w2.values, atol=1e-12)


# ── 6. Higher Co-Moments & Modified VaR/ES Gaussian Degeneration ───────────────


def test_comoments_symmetry_projection_and_shrinkage(synth_returns):
    """M3 and M4 tensors must be fully symmetric and project exactly to portfolio central moments."""
    from pyfolioanalytics.moments import M3_MM, M4_MM, shrink_comoments

    R = synth_returns.values
    R_centered = R - R.mean(axis=0, keepdims=True)
    N = R.shape[1]
    M3 = M3_MM(R_centered)
    M4 = M4_MM(R_centered)

    T3 = M3.reshape(N, N, N)
    T4 = M4.reshape(N, N, N, N)
    # Full permutation symmetry
    np.testing.assert_allclose(T3, np.transpose(T3, (1, 0, 2)), atol=1e-14)
    np.testing.assert_allclose(T3, np.transpose(T3, (0, 2, 1)), atol=1e-14)
    np.testing.assert_allclose(T4, np.transpose(T4, (1, 0, 2, 3)), atol=1e-14)
    np.testing.assert_allclose(T4, np.transpose(T4, (0, 1, 3, 2)), atol=1e-14)
    np.testing.assert_allclose(T4, np.transpose(T4, (2, 3, 0, 1)), atol=1e-14)

    # Exact projection identity: w^T M3 (w x w) == E[(r_p - mu_p)^3]
    w = np.array([0.3, 0.25, 0.2, 0.15, 0.1])
    rp = R @ w
    centered = rp - rp.mean()
    m3_proj = float(w @ M3 @ np.kron(w, w))
    m4_proj = float(w @ M4 @ np.kron(w, np.kron(w, w)))
    np.testing.assert_allclose(m3_proj, float(np.mean(centered**3)), rtol=1e-10)
    np.testing.assert_allclose(m4_proj, float(np.mean(centered**4)), rtol=1e-10)

    # Shrinkage boundary identities
    target = np.zeros_like(M3)
    np.testing.assert_allclose(shrink_comoments(M3, target, alpha=0.0), M3, atol=1e-15)
    np.testing.assert_allclose(shrink_comoments(M3, target, alpha=1.0), target, atol=1e-15)


def test_modified_var_es_degenerate_to_gaussian_for_normal_moments():
    """With zero skewness (M3=0) and Gaussian kurtosis (m4=3*var^2), Modified VaR/ES equal Gaussian."""
    from pyfolioanalytics.risk import ES, VaR

    mu = np.array([0.001, 0.002, 0.0015])
    sigma = np.array([[0.0004, 0.0001, 0.0], [0.0001, 0.0009, 0.0002], [0.0, 0.0002, 0.0005]])
    w = np.array([0.4, 0.35, 0.25])
    N = len(w)

    # Exact Gaussian 3rd and 4th central moment tensors: E[X_i X_j X_k] = 0,
    # E[X_i X_j X_k X_l] = S_ij S_kl + S_ik S_jl + S_il S_jk
    M3_gauss = np.zeros((N, N * N))
    T4_gauss = np.zeros((N, N, N, N))
    for i in range(N):
        for j in range(N):
            for k in range(N):
                for l_idx in range(N):
                    T4_gauss[i, j, k, l_idx] = (
                        sigma[i, j] * sigma[k, l_idx]
                        + sigma[i, k] * sigma[j, l_idx]
                        + sigma[i, l_idx] * sigma[j, k]
                    )
    M4_gauss = T4_gauss.reshape(N, N**3)

    for p in (0.95, 0.99):
        var_g = VaR(w, mu, sigma, p=p, method="gaussian")
        var_m = VaR(w, mu, sigma, m3=M3_gauss, m4=M4_gauss, p=p, method="modified")
        es_g = ES(w, mu, sigma, p=p, method="gaussian")
        es_m = ES(w, mu, sigma, m3=M3_gauss, m4=M4_gauss, p=p, method="modified")
        np.testing.assert_allclose(var_m, var_g, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(es_m, es_g, rtol=1e-10, atol=1e-12)


# ── 7. RMT Denoising, Detoning & Gerber Scale Invariants ───────────────────────


@pytest.mark.parametrize("method", ["fixed", "spectral", "shrunk"])
def test_rmt_denoise_preserves_symmetry_psd_and_trace(synth_returns, method):
    from pyfolioanalytics.rmt import denoise_covariance

    R = synth_returns
    T, N = R.shape
    corr = R.corr().values
    denoised = denoise_covariance(corr, q=T / N, method=method, alpha=0.5, is_correlation=True)

    np.testing.assert_allclose(denoised, denoised.T, atol=1e-10)
    eigvals = np.linalg.eigvalsh(denoised)
    assert np.min(eigvals) >= -1e-10
    np.testing.assert_allclose(np.diag(denoised), np.ones(N), atol=1e-8)

    if method == "shrunk":
        # alpha=1.0 shrinks nothing on noise block -> exact original correlation
        orig = denoise_covariance(corr, q=T / N, method="shrunk", alpha=1.0, is_correlation=True)
        np.testing.assert_allclose(orig, corr, atol=1e-10)


def test_rmt_detone_rank_and_gerber_scale_invariance(synth_returns):
    from pyfolioanalytics.rmt import detone_covariance, gerber_statistic

    corr = synth_returns.corr().values
    orig_vals = np.sort(np.linalg.eigvalsh(corr))
    for k in (1, 2):
        detoned = detone_covariance(corr, n_components=k, is_correlation=True)
        np.testing.assert_allclose(detoned, detoned.T, atol=1e-10)
        det_vals = np.sort(np.linalg.eigvalsh(detoned))
        # Top k eigenvalues floored to 1e-8; remaining N-k eigenvalues preserved exactly
        np.testing.assert_allclose(det_vals[:k], np.full(k, 1e-8), atol=1e-12)
        np.testing.assert_allclose(det_vals[k:], orig_vals[:-k], atol=1e-10)

    # Gerber covariance scales as c^2 under return scaling R -> c*R
    c = 3.5
    g1 = gerber_statistic(synth_returns, threshold=0.5, method=1).values
    gc = gerber_statistic(synth_returns * c, threshold=0.5, method=1).values
    np.testing.assert_allclose(gc, (c**2) * g1, rtol=1e-10, atol=1e-12)


# ── 8. Codependence Metric Axioms, Monotone Invariance & PMFG Euler Formula ────


@pytest.mark.parametrize("dist_method", ["standard", "absolute"])
def test_distance_matrices_satisfy_metric_triangle_inequality(synth_returns, dist_method):
    from pyfolioanalytics.codependence import (
        get_codependence_matrix,
        get_distance_matrix,
        variation_of_information_matrix,
    )

    corr = get_codependence_matrix(synth_returns, method="pearson")
    D = get_distance_matrix(corr, method=dist_method)
    N = D.shape[0]

    np.testing.assert_allclose(np.diag(D), 0.0, atol=1e-12)
    np.testing.assert_allclose(D, D.T, atol=1e-12)
    assert np.all(D >= -1e-12)
    for i in range(N):
        for j in range(N):
            for k in range(N):
                assert D[i, k] <= D[i, j] + D[j, k] + 1e-10

    # Normalized VI is also a metric (non-negative, symmetric, triangle inequality)
    vi = variation_of_information_matrix(synth_returns.values, bins=10)
    np.testing.assert_allclose(np.diag(vi), 0.0, atol=1e-12)
    np.testing.assert_allclose(vi, vi.T, atol=1e-12)
    for i in range(N):
        for j in range(N):
            for k in range(N):
                assert vi[i, k] <= vi[i, j] + vi[j, k] + 1e-10


@pytest.mark.parametrize("codep_method", ["spearman", "kendall", "tail"])
def test_rank_and_tail_codependence_monotone_transform_invariant(synth_returns, codep_method):
    """Strictly increasing nonlinear transforms must leave rank and tail codependence unchanged."""
    from pyfolioanalytics.codependence import get_codependence_matrix

    R_transformed = pd.DataFrame(
        np.exp(10.0 * synth_returns.values), columns=synth_returns.columns
    )
    c1 = get_codependence_matrix(synth_returns, method=codep_method)
    c2 = get_codependence_matrix(R_transformed, method=codep_method)
    np.testing.assert_allclose(c1, c2, atol=1e-12)


def test_pmfg_euler_planar_edge_count_and_connectivity():
    """For N >= 4, the Planar Maximally Filtered Graph must be connected with exactly 3*(N-2) edges."""
    import networkx as nx

    from pyfolioanalytics.dbht import PMFG_T2s

    rng = np.random.default_rng(21)
    N = 10
    X = rng.normal(size=(80, N))
    S = np.abs(np.corrcoef(X, rowvar=False))
    np.fill_diagonal(S, 0.0)

    A = PMFG_T2s(S)[0]
    adj = (A > 0).astype(int)
    np.testing.assert_allclose(adj, adj.T)
    n_edges = int(adj.sum() // 2)
    assert n_edges == 3 * (N - 2)

    G = nx.from_numpy_array(adj)
    assert nx.is_connected(G)
    is_planar, _ = nx.check_planarity(G)
    assert is_planar


# ── 9. Special Solvers, Frontier Geometry & AC Ranking Monotonicity ────────────


def test_cla_turning_points_frontier_monotonicity(synth_returns):
    from pyfolioanalytics.cla import CLA

    mu = synth_returns.mean().values
    sigma = synth_returns.cov().values
    N = len(mu)
    cla = CLA(mu, sigma, np.zeros(N), np.ones(N))
    cla.solve()

    rets, stds, _ = cla.efficient_frontier(points=25)
    # Moving along the efficient frontier from high return to min-vol decreases both return and risk
    assert np.all(np.diff(rets) <= 1e-6)
    assert np.all(np.diff(stds) <= 1e-6)


def test_mdiv_diagonal_closed_form_and_diversification_ratio(synth_returns):
    # Diagonal covariance: Max Diversification ratio solution is w_i ~ 1 / sigma_i
    vols = np.array([0.05, 0.10, 0.20, 0.40])
    sigma = np.diag(vols**2)
    mu = np.zeros((4, 1))
    assets = ["A", "B", "C", "D"]
    dummy_R = pd.DataFrame(np.zeros((10, 4)), columns=assets)

    port = Portfolio(assets=assets)
    port.add_constraint(type="full_investment").add_constraint(type="long_only")
    res = optimize_portfolio(
        dummy_R, port, optimize_method="MDIV", moments={"mu": mu, "sigma": sigma}
    )
    assert res["status"] in ("optimal", "optimal_inaccurate")
    w_exact = (1.0 / vols) / np.sum(1.0 / vols)
    np.testing.assert_allclose(res["weights"].values, w_exact, atol=1e-5)

    # On general correlated returns, DR(w*) = (w^T sigma_vec) / sqrt(w^T Sigma w) >= 1
    port_gen = Portfolio(assets=list(synth_returns.columns))
    port_gen.add_constraint(type="full_investment").add_constraint(type="long_only")
    res_gen = optimize_portfolio(synth_returns, port_gen, optimize_method="MDIV")
    w = res_gen["weights"].values
    S = synth_returns.cov().values
    dr = float((w @ np.sqrt(np.diag(S))) / np.sqrt(w @ S @ w))
    assert dr >= 1.0 - 1e-7


def test_kelly_growth_unimprovable_and_ac_ranking_monotonicity(synth_returns):
    from pyfolioanalytics.factors import ac_ranking

    R = synth_returns + 0.001
    port = Portfolio(assets=list(R.columns))
    port.add_constraint(type="full_investment").add_constraint(type="long_only")
    res_k = optimize_portfolio(R, port, optimize_method="Kelly")
    assert res_k["status"] in ("optimal", "optimal_inaccurate")
    w_k = res_k["weights"].values
    g_star = float(np.mean(np.log1p(R.values @ w_k)))

    rng = np.random.default_rng(19)
    for _ in range(30):
        v = rng.dirichlet(np.ones(R.shape[1]))
        w_cand = 0.95 * w_k + 0.05 * v
        assert float(np.mean(np.log1p(R.values @ w_cand))) <= g_star + 1e-6

    # Almgren-Chriss centroid strictly preserves requested ascending rank order
    order = [2, 0, 4, 1, 3]
    centroids = ac_ranking(R, order=order)
    ordered_vals = [centroids[i] for i in order]
    assert np.all(np.diff(ordered_vals) > 0.0)


# ── 10. Discrete Allocation & Backtest Accounting Conservation ─────────────────


def test_discrete_allocation_budget_conservation_and_lp_dominates_greedy():
    from pyfolioanalytics.discrete_allocation import DiscreteAllocation

    weights = {"AAPL": 0.31, "MSFT": 0.27, "GOOGL": 0.23, "AMZN": 0.19}
    prices = pd.Series({"AAPL": 182.5, "MSFT": 415.0, "GOOGL": 154.2, "AMZN": 178.9})
    total = 25000.0

    da_g = DiscreteAllocation(weights, prices, total_portfolio_value=total)
    alloc_g, left_g = da_g.greedy_portfolio()
    spent_g = sum(shares * float(prices[a]) for a, shares in alloc_g.items())
    np.testing.assert_allclose(spent_g + left_g, total, atol=1e-6)
    assert left_g >= -1e-6

    da_lp = DiscreteAllocation(weights, prices, total_portfolio_value=total)
    alloc_lp, left_lp = da_lp.lp_portfolio()
    spent_lp = sum(shares * float(prices[a]) for a, shares in alloc_lp.items())
    np.testing.assert_allclose(spent_lp + left_lp, total, atol=1e-6)
    assert left_lp >= -1e-6

    # LP objective directly minimizes L1 cash deviation -> L1 error <= greedy L1 error
    l1_g = sum(abs(weights[a] * total - alloc_g.get(a, 0) * float(prices[a])) for a in weights) + abs(left_g)
    l1_lp = sum(abs(weights[a] * total - alloc_lp.get(a, 0) * float(prices[a])) for a in weights) + abs(left_lp)
    assert l1_lp <= l1_g + 1e-4


def test_backtest_zero_fee_drift_and_hwm_accounting_identities(stocks_data):
    from pyfolioanalytics.backtest import backtest_portfolio

    R = stocks_data.iloc[:260, :4]
    port = Portfolio(assets=list(R.columns))
    port.add_constraint(type="full_investment").add_constraint(type="long_only")
    port.add_objective(type="risk", name="StdDev")

    # Zero fees: net_returns == returns identically
    bt0 = backtest_portfolio(
        R, port, rebalance_periods="ME", ptc=0.0, training_period=100, rolling_window=100
    )
    np.testing.assert_allclose(bt0.net_returns.values, bt0.returns.values, atol=1e-12)

    # First-day EOP drift identity: w_eop[0] == w_bop[0] * (1 + r[0]) / (1 + r_p[0])
    d0 = bt0.weights.index[0]
    w_bop = bt0.weights.loc[d0].values
    r0 = R.loc[d0].values
    expected_eop = (w_bop * (1.0 + r0)) / (1.0 + float(w_bop @ r0))
    np.testing.assert_allclose(bt0.eop_weights.loc[d0].values, expected_eop, atol=1e-10)

    # Strictly monotone losing returns must never trigger HWM performance fee
    dates = pd.date_range("2024-01-01", periods=90, freq="B")
    R_down = pd.DataFrame(-0.002, index=dates, columns=["A", "B", "C"])
    p_down = Portfolio(assets=["A", "B", "C"]).add_constraint(type="full_investment").add_constraint(type="long_only")
    p_down.add_objective(type="risk", name="StdDev")
    bt_nofee = backtest_portfolio(R_down, p_down, rebalance_periods="ME", training_period=20, performance_fee=0.0)
    bt_pfee = backtest_portfolio(R_down, p_down, rebalance_periods="ME", training_period=20, performance_fee=0.20)
    np.testing.assert_allclose(bt_pfee.net_returns.values, bt_nofee.net_returns.values, atol=1e-12)
