import numpy as np
import pandas as pd
import pytest

from pyfolioanalytics import (
    Portfolio,
    check_constraints,
    clean_weights,
    create_efficient_frontier,
    fix_nonpositive_semidefinite,
    herc_optimization,
    hrp_optimization,
    optimize_portfolio,
    sca_optimization,
    worst_realization,
)
from pyfolioanalytics.risk import CDaR, average_drawdown, max_drawdown

# ── Item 2: WR, MDD, ADD Convex LP Strategies & Parity ────────────────────────


class TestNewLPRiskStrategies:
    @pytest.mark.parametrize(
        "risk_name,scalar_fn",
        [
            ("WR", worst_realization),
            ("WorstRealization", worst_realization),
            ("MDD", max_drawdown),
            ("MaxDrawdown", max_drawdown),
            ("ADD", average_drawdown),
            ("AverageDrawdown", average_drawdown),
        ],
    )
    def test_convex_scalar_parity_and_measures(self, edhec_data, risk_name, scalar_fn):
        R = edhec_data.iloc[:80, :6]
        port = Portfolio(assets=list(R.columns))
        port.add_constraint("full_investment")
        port.add_constraint("long_only")
        port.add_objective("risk", name=risk_name)

        res = optimize_portfolio(R, port, optimize_method="ROI")
        assert res["status"] in ("optimal", "optimal_inaccurate")
        w = res["weights"].values
        assert np.isclose(np.sum(w), 1.0, atol=1e-6)
        assert np.all(w >= -1e-6)

        scalar_val = scalar_fn(w, R.values)
        assert np.isclose(res["objective_measures"][risk_name], scalar_val, rtol=1e-7, atol=1e-9)

        # Optimal portfolio must beat equal-weight under its own risk measure
        w_eq = np.full(R.shape[1], 1.0 / R.shape[1])
        assert scalar_val <= scalar_fn(w_eq, R.values) + 1e-8

    def test_drawdown_ordering_chain_invariant(self, edhec_data):
        R = edhec_data.iloc[:100, :6]
        w_eq = np.full(R.shape[1], 1.0 / R.shape[1])
        add_eq = average_drawdown(w_eq, R.values)
        cdar_eq = CDaR(w_eq, R.values, p=0.95)
        mdd_eq = max_drawdown(w_eq, R.values)
        assert add_eq <= cdar_eq + 1e-12
        assert cdar_eq <= mdd_eq + 1e-12

        min_vals = {}
        for name, fn in [
            ("ADD", average_drawdown),
            ("CDaR", lambda w, r: CDaR(w, r, p=0.95)),
            ("MDD", max_drawdown),
        ]:
            port = Portfolio(assets=list(R.columns))
            port.add_constraint("full_investment")
            port.add_constraint("long_only")
            port.add_objective("risk", name=name)
            res = optimize_portfolio(R, port, optimize_method="ROI")
            min_vals[name] = fn(res["weights"].values, R.values)

        assert min_vals["ADD"] <= min_vals["CDaR"] + 1e-7
        assert min_vals["CDaR"] <= min_vals["MDD"] + 1e-7

    @pytest.mark.parametrize(
        "risk_name,scalar_fn",
        [
            ("MDD", max_drawdown),
            ("ADD", average_drawdown),
            ("WR", worst_realization),
        ],
    )
    def test_charnes_cooper_ratio_optimization(self, edhec_data, risk_name, scalar_fn):
        R = edhec_data.iloc[:100, :5]
        port_min = Portfolio(assets=list(R.columns))
        port_min.add_constraint("full_investment")
        port_min.add_constraint("long_only")
        port_min.add_objective("risk", name=risk_name)
        res_min = optimize_portfolio(R, port_min, optimize_method="ROI")

        port_ratio = Portfolio(assets=list(R.columns))
        port_ratio.add_constraint("full_investment")
        port_ratio.add_constraint("long_only")
        port_ratio.add_objective("return", name="mean")
        port_ratio.add_objective("risk", name=risk_name)
        res_ratio = optimize_portfolio(R, port_ratio, optimize_method="ROI", max_ratio=True)

        assert res_ratio["status"] in ("optimal", "optimal_inaccurate")
        w_min = res_min["weights"].values
        w_rat = res_ratio["weights"].values
        mu = R.mean().values
        ratio_min = float(mu @ w_min) / scalar_fn(w_min, R.values)
        ratio_opt = float(mu @ w_rat) / scalar_fn(w_rat, R.values)
        assert ratio_opt >= ratio_min - 1e-6

    def test_wr_ratio_unbounded_on_strictly_positive_returns(self):
        rng = np.random.default_rng(7)
        R = pd.DataFrame(rng.uniform(0.01, 0.05, size=(30, 4)), columns=list("ABCD"))
        port = Portfolio(assets=list(R.columns))
        port.add_constraint("full_investment")
        port.add_constraint("long_only")
        port.add_objective("return", name="mean")
        port.add_objective("risk", name="WR")

        res = optimize_portfolio(R, port, optimize_method="ROI", max_ratio=True)
        assert res["status"] in ("unbounded", "unbounded_inaccurate", "failed")
        assert "weights" not in res or res["weights"] is None

    def test_risk_parity_with_add_and_mdd(self, edhec_data):
        R = edhec_data.iloc[:80, :5]
        for risk_name in ("ADD", "MDD"):
            port = Portfolio(assets=list(R.columns))
            port.add_constraint("full_investment")
            port.add_constraint("long_only")
            port.add_objective("risk_budget", name=risk_name)
            res = optimize_portfolio(R, port, optimize_method="ROI")
            assert res["status"] in ("optimal", "optimal_inaccurate")
            w = res["weights"].values
            assert np.isclose(np.sum(w), 1.0, atol=1e-6)
            assert np.all(w > 0)

    @pytest.mark.parametrize(
        "risk_name,scalar_fn",
        [
            ("WR", worst_realization),
            ("MDD", max_drawdown),
            ("ADD", average_drawdown),
        ],
    )
    def test_cross_validation_against_riskfolio(self, edhec_data, risk_name, scalar_fn):
        rp = pytest.importorskip("riskfolio")
        R = edhec_data.iloc[:100, :5]

        rf_port = rp.Portfolio(returns=R)
        rf_port.assets_stats(method_mu="hist", method_cov="hist")
        w_rf = rf_port.optimization(model="Classic", rm=risk_name, obj="MinRisk", hist=True)
        val_rf = scalar_fn(w_rf["weights"].values, R.values)

        port = Portfolio(assets=list(R.columns))
        port.add_constraint("full_investment")
        port.add_constraint("long_only")
        port.add_objective("risk", name=risk_name)
        res = optimize_portfolio(R, port, optimize_method="ROI")
        val_py = scalar_fn(res["weights"].values, R.values)

        assert np.isclose(val_py, val_rf, rtol=1e-5, atol=1e-7)


# ── Item 1: General Risk-Measure Efficient Frontier ───────────────────────────


class TestGeneralEfficientFrontier:
    @pytest.mark.parametrize(
        "risk_measure,col_name",
        [
            ("StdDev", "StdDev"),
            ("CVaR", "CVaR"),
            ("CDaR", "CDaR"),
            ("MAD", "MAD"),
            ("MDD", "MDD"),
            ("ADD", "ADD"),
            ("WR", "WR"),
        ],
    )
    def test_frontier_monotonicity_and_value_semantics(self, edhec_data, risk_measure, col_name):
        R = edhec_data.iloc[:80, :5]
        port = Portfolio(assets=list(R.columns))
        port.add_constraint("full_investment")
        port.add_constraint("long_only")
        port.add_objective("risk", name=risk_measure)
        orig_objs = len(port.objectives)

        ef = create_efficient_frontier(R, port, n_portfolios=6)
        # Value semantics: caller's portfolio is never mutated
        assert len(port.objectives) == orig_objs
        assert len(ef) == 6
        assert col_name in ef.columns
        assert "mean" in ef.columns

        means = ef["mean"].to_numpy()
        risks = ef[col_name].to_numpy()
        assert np.all(np.diff(means) >= -1e-7)
        assert np.all(np.diff(risks) >= -1e-6)

        # Convexity of risk(mean): midpoint lies below or on the chord
        slope = (risks[-1] - risks[0]) / max(means[-1] - means[0], 1e-12)
        chord = risks[0] + slope * (means - means[0])
        assert np.all(risks <= chord + 1e-5)

    def test_explicit_risk_measure_override_and_tied_max_return(self):
        rng = np.random.default_rng(42)
        T = 60
        base = rng.normal(0.01, 0.02, size=T)
        # Asset A and B have identical mean return, but B has 3x volatility
        r_a = base
        r_b = base + rng.normal(0.0, 0.05, size=T)
        r_b = r_b - r_b.mean() + r_a.mean()
        r_c = rng.normal(0.002, 0.005, size=T)
        R = pd.DataFrame({"A": r_a, "B": r_b, "C": r_c})

        port = Portfolio(assets=["A", "B", "C"])
        port.add_constraint("full_investment")
        port.add_constraint("long_only")

        ef = create_efficient_frontier(R, port, n_portfolios=5, risk_measure="CVaR")
        assert len(ef) == 5
        # Pareto-efficient upper endpoint beats both single-asset max-return vertices
        from pyfolioanalytics.risk import CVaR

        cvar_a = CVaR(np.array([1.0, 0.0, 0.0]), R.values)
        cvar_b = CVaR(np.array([0.0, 1.0, 0.0]), R.values)
        assert ef.iloc[-1]["CVaR"] <= cvar_a + 1e-6
        assert ef.iloc[-1]["CVaR"] < cvar_b
        assert ef.iloc[-1]["A"] > ef.iloc[-1]["B"]


# ── Item 3: Constrained HRP/HERC & Schur Complementary Allocation ─────────────


class TestHierarchicalBoundsAndSCA:
    def test_hrp_herc_bounds_cross_validation_riskfolio(self, edhec_data):
        rp = pytest.importorskip("riskfolio")
        R = edhec_data.iloc[:100, :6]
        lb = pd.Series(0.05, index=R.columns)
        ub = pd.Series(0.25, index=R.columns)

        for model, fn, linkage_m, leaf_o in [
            ("HRP", hrp_optimization, "single", False),
            ("HERC", herc_optimization, "ward", True),
        ]:
            hc = rp.HCPortfolio(returns=R)
            hc.w_min = lb
            hc.w_max = ub
            w_rf = hc.optimization(
                model=model,
                codependence="pearson",
                rm="MV",
                linkage=linkage_m,
                leaf_order=leaf_o,
            )["weights"]

            w_py = fn(
                R,
                min_weights=lb,
                max_weights=ub,
                linkage_method=linkage_m,
                leaf_order=leaf_o,
            )
            assert np.all(w_py.values >= lb.values - 1e-10)
            assert np.all(w_py.values <= ub.values + 1e-10)
            assert np.isclose(w_py.sum(), 1.0, atol=1e-10)
            np.testing.assert_allclose(w_py.values, w_rf.reindex(R.columns).values, rtol=1e-7, atol=1e-9)

    def test_bounds_edge_cases_and_auto_wiring(self, edhec_data):
        R = edhec_data.iloc[:60, :5]
        # Exact sum(lb) == 1 corner case (zero-sum free set)
        w_exact = hrp_optimization(R, min_weights=0.2, max_weights=0.5)
        assert np.all(np.isfinite(w_exact.values))
        np.testing.assert_allclose(w_exact.values, np.full(5, 0.2), atol=1e-10)

        # Infeasible bounds raise ValueError
        with pytest.raises(ValueError, match="Sum of min_weights"):
            hrp_optimization(R, min_weights=0.3)
        with pytest.raises(ValueError, match="Sum of max_weights"):
            hrp_optimization(R, max_weights=0.1)
        with pytest.raises(ValueError, match=">= min_weights"):
            hrp_optimization(R, min_weights=0.3, max_weights=0.2)

        # Auto-wiring via optimize_portfolio with explicit box constraint
        port = Portfolio(assets=list(R.columns))
        port.add_constraint("full_investment")
        port.add_constraint("box", min=0.05, max=0.28)
        for method in ("HRP", "HERC", "SCA"):
            res = optimize_portfolio(R, port, optimize_method=method)
            w = res["weights"]
            assert np.all(w.values >= 0.05 - 1e-9)
            assert np.all(w.values <= 0.28 + 1e-9)
            assert np.isclose(w.sum(), 1.0, atol=1e-9)

    def test_sca_portfoliooptimisers_jl_doctest_parity(self):
        # Exact reference from PortfolioOptimisers.jl
        # 03_SchurComplementHierarchicalRiskParity.jl lines 185-203
        sigma = np.array(
            [
                [4.0, 1.0, 1.0, 0.0],
                [1.0, 3.0, 0.0, 1.0],
                [1.0, 0.0, 2.0, 0.0],
                [0.0, 1.0, 0.0, 1.0],
            ]
        ) / 100.0
        R_dummy = pd.DataFrame(np.zeros((2, 4)), columns=["A1", "A2", "A3", "A4"])
        w = sca_optimization(
            R_dummy,
            gamma=0.4,
            keep_monotonic=False,
            cov=sigma,
            sort_indices=[0, 1, 2, 3],
        )
        expected = np.array([0.0872, 0.0956, 0.2616, 0.5557])
        np.testing.assert_allclose(w.values, expected, atol=1e-4)

    def test_sca_gamma_zero_equals_hrp_and_monotonic_variance(self, edhec_data):
        R = edhec_data.iloc[:120, :8]
        w_hrp = hrp_optimization(R, linkage_method="single", leaf_order=False)
        w_sca0 = sca_optimization(R, gamma=0.0, linkage_method="single", leaf_order=False)
        np.testing.assert_allclose(w_sca0.values, w_hrp.values, atol=1e-13)

        cov = R.cov().values
        var_hrp = float(w_sca0.values @ cov @ w_sca0.values)
        for g in (0.25, 0.5, 0.75, 1.0):
            w_g = sca_optimization(
                R, gamma=g, keep_monotonic=True, linkage_method="single", leaf_order=False
            )
            var_g = float(w_g.values @ cov @ w_g.values)
            assert var_g <= var_hrp + 1e-12
            assert np.isclose(w_g.sum(), 1.0, atol=1e-10)

        with pytest.raises(ValueError, match="gamma must be in"):
            sca_optimization(R, gamma=1.5)


# ── Item 4: Return Constraint, Quadratic Utility, L2_reg, MILP & Utilities ────


class TestConstraintsObjectivesMILPAndUtils:
    def test_return_constraint(self, edhec_data):
        R = edhec_data.iloc[:100, :6]
        mu = R.mean().values
        target = float(np.median(mu))

        port = Portfolio(assets=list(R.columns))
        port.add_constraint("full_investment")
        port.add_constraint("long_only")
        port.add_constraint("return", return_target=target)
        port.add_objective("risk", name="StdDev")

        res = optimize_portfolio(R, port, optimize_method="ROI")
        assert res["status"] in ("optimal", "optimal_inaccurate")
        assert float(mu @ res["weights"].values) >= target - 1e-7
        report = check_constraints(res["weights"], port, R=R)
        assert report["feasible"] is True

    def test_quadratic_utility_matches_r_and_kkt(self, edhec_data):
        R = edhec_data.iloc[:100, :5]
        lam = 5.0

        # Via quadratic_utility convenience objective
        p1 = Portfolio(assets=list(R.columns))
        p1.add_constraint("full_investment")
        p1.add_constraint("box", min=-0.5, max=1.0)
        p1.add_objective("quadratic_utility", risk_aversion=lam)
        res1 = optimize_portfolio(R, p1, optimize_method="ROI")

        # Via R-equivalent return + var pair
        p2 = Portfolio(assets=list(R.columns))
        p2.add_constraint("full_investment")
        p2.add_constraint("box", min=-0.5, max=1.0)
        p2.add_objective("return", name="mean")
        p2.add_objective("risk", name="var", risk_aversion=lam)
        res2 = optimize_portfolio(R, p2, optimize_method="ROI")

        np.testing.assert_allclose(res1["weights"].values, res2["weights"].values, atol=1e-7)

        # Interior KKT check: grad(lam * w'Sigma w - mu'w) = 2*lam*Sigma*w - mu = const * 1
        w = res1["weights"].values
        if np.all((w > -0.49) & (w < 0.99)):
            grad = 2.0 * lam * (R.cov().values @ w) - R.mean().values
            assert np.ptp(grad) < 1e-5

    def test_l2_reg_shrinks_toward_equal_weight_and_blocks_max_ratio(self, edhec_data):
        R = edhec_data.iloc[:100, :6]
        norms = []
        for gamma in (0.0, 0.01, 0.5):
            port = Portfolio(assets=list(R.columns))
            port.add_constraint("full_investment")
            port.add_constraint("long_only")
            port.add_objective("risk", name="StdDev")
            if gamma > 0:
                port.add_objective("L2_reg", gamma=gamma)
            res = optimize_portfolio(R, port, optimize_method="ROI")
            norms.append(float(np.sum(res["weights"].values ** 2)))

        assert norms[0] >= norms[1] - 1e-6
        assert norms[1] >= norms[2] - 1e-6

        port_bad = Portfolio(assets=list(R.columns))
        port_bad.add_constraint("full_investment")
        port_bad.add_constraint("long_only")
        port_bad.add_objective("return", name="mean")
        port_bad.add_objective("risk", name="StdDev")
        port_bad.add_objective("L2_reg", gamma=0.1)
        with pytest.raises(ValueError, match="positively homogeneous"):
            optimize_portfolio(R, port_bad, optimize_method="ROI", max_ratio=True)

    @pytest.mark.parametrize("risk_name", ["CVaR", "MDD", "ADD", "WR", "CDaR"])
    def test_milp_long_only_min_pos_max_pos_and_buy_in(self, edhec_data, risk_name):
        R = edhec_data.iloc[:60, :6]
        port = Portfolio(assets=list(R.columns))
        port.add_constraint("full_investment")
        port.add_constraint("long_only")
        port.add_constraint("position_limit", min_pos=3, max_pos=4, min_weight=0.10)
        port.add_objective("risk", name=risk_name)

        res = optimize_portfolio(R, port, optimize_method="ROI")
        assert res["status"] in ("optimal", "optimal_inaccurate")
        w = res["weights"].values
        active = np.abs(w) > 1e-6
        assert 3 <= int(np.sum(active)) <= 4
        assert np.all(w[active] >= 0.10 - 1e-5)
        assert check_constraints(res["weights"], port, R=R)["feasible"] is True

    def test_milp_long_short_dual_binary_cardinality_and_buy_in(self, edhec_data):
        R = edhec_data.iloc[:60, :6]
        port = Portfolio(assets=list(R.columns))
        port.add_constraint("full_investment")
        port.add_constraint("box", min=-0.30, max=0.60)
        port.add_constraint(
            "position_limit",
            min_pos=3,
            max_pos=5,
            max_pos_long=3,
            max_pos_short=2,
            min_weight=0.05,
        )
        port.add_objective("risk", name="CVaR")

        res = optimize_portfolio(R, port, optimize_method="ROI")
        assert res["status"] in ("optimal", "optimal_inaccurate")
        w = res["weights"].values
        long_mask = w > 1e-6
        short_mask = w < -1e-6
        assert int(np.sum(long_mask)) <= 3
        assert int(np.sum(short_mask)) <= 2
        assert 3 <= int(np.sum(long_mask | short_mask)) <= 5
        assert np.all(w[long_mask] >= 0.05 - 1e-5)
        assert np.all(w[short_mask] <= -0.05 + 1e-5)
        assert check_constraints(res["weights"], port, R=R)["feasible"] is True

    def test_fix_nonpositive_semidefinite_parity_pypfopt(self):
        rm_pypfopt = pytest.importorskip("pypfopt.risk_models")
        bad = np.array(
            [
                [1.0, 0.9, 0.9],
                [0.9, 1.0, 0.2],
                [0.9, 0.2, 1.0],
            ]
        )
        # Verify bad has a negative eigenvalue
        assert np.min(np.linalg.eigvalsh(bad)) < 0
        bad_copy = bad.copy()

        df_bad = pd.DataFrame(bad, index=["A", "B", "C"], columns=["A", "B", "C"])
        fixed_spec = fix_nonpositive_semidefinite(df_bad, fix_method="spectral")
        assert isinstance(fixed_spec, pd.DataFrame)
        assert np.min(np.linalg.eigvalsh(fixed_spec.values)) >= -1e-12
        np.testing.assert_array_equal(bad, bad_copy)  # no mutation

        fixed_diag = fix_nonpositive_semidefinite(bad, fix_method="diag")
        assert isinstance(fixed_diag, np.ndarray)
        assert np.min(np.linalg.eigvalsh(fixed_diag)) > 0

        # Cross-validate against PyPortfolioOpt spectral repair
        with pytest.warns(UserWarning):
            ref = rm_pypfopt.fix_nonpositive_semidefinite(df_bad.copy(), fix_method="spectral")
        np.testing.assert_allclose(fixed_spec.values, ref.values, atol=1e-12)

        with pytest.raises(ValueError, match="Unknown fix_method"):
            fix_nonpositive_semidefinite(bad, fix_method="invalid")

    def test_clean_weights_and_check_constraints(self):
        s = pd.Series({"A": 0.49996, "B": 0.49999, "C": 0.00005})
        s_clean = clean_weights(s, cutoff=1e-4, rounding=5, renormalize=False)
        assert isinstance(s_clean, pd.Series)
        assert s["C"] == 0.00005  # original untouched
        assert s_clean["C"] == 0.0
        assert s_clean["B"] <= 0.5  # tight upper cap preserved

        d_clean = clean_weights({"A": 0.6, "B": 0.39995, "C": 0.00005}, cutoff=1e-4, renormalize=True)
        assert isinstance(d_clean, dict)
        assert d_clean["C"] == 0.0
        assert np.isclose(sum(d_clean.values()), 1.0, atol=1e-4)

        arr = np.array([0.5, 0.49995, 0.00005])
        arr_clean = clean_weights(arr, cutoff=1e-4)
        assert isinstance(arr_clean, np.ndarray)
        assert arr_clean[2] == 0.0

        # check_constraints detects multiple violations cleanly
        port = Portfolio(assets=["A", "B", "C"])
        port.add_constraint("full_investment")
        port.add_constraint("box", min=0.0, max=0.5)
        port.add_constraint("position_limit", max_pos=2, min_weight=0.1)
        bad_report = check_constraints(np.array([0.8, 0.05, 0.05]), port)
        assert bad_report["feasible"] is False
        assert bad_report["max_violation"] >= 0.3 - 1e-9
        assert len(bad_report["violations"]) >= 3
