import copy
from collections.abc import Callable
from dataclasses import fields as _dc_fields
from typing import Any

import numpy as np
import pandas as pd

from .convex_solvers import RISK_STRATEGIES, ConvexOptimizer
from .ml import (
    herc_optimization,
    hrp_optimization,
    nco_optimization,
    sca_optimization,
)
from .moments import MomentConfig, set_portfolio_moments
from .portfolio import Portfolio, SubPortfolioConfig
from .random_portfolios import random_portfolios
from .risk import (
    ES,
    LPM,
    MAD,
    UCI,
    CDaR,
    CVaR,
    EDaR,
    EVaR,
    RLDaR,
    RLVaR,
    SemiDeviation,
    SemiVariance,
    VaR,
    average_drawdown,
    hhi,
    max_drawdown,
    owa_gmd_weights,
    owa_l_moment_crm_weights,
    owa_risk,
    risk_contribution,
    semi_MAD,
    worst_realization,
)
from .solvers import (
    solve_cla,
    solve_global_heuristic,
    solve_kelly,
    solve_mdiv,
    solve_milp_cardinality,
    solve_noc,
    solve_nonlinear,
)

# Pre-computed set of MomentConfig field names for O(1) kwargs filtering.
# Built once at import time; avoids per-call overhead in optimize_portfolio.
_MOMENT_CONFIG_KEYS: frozenset[str] = frozenset(
    f.name for f in _dc_fields(MomentConfig)
)

_ML_SOLVERS: dict[str, Callable[..., pd.Series]] = {
    "HRP": hrp_optimization,
    "HERC": herc_optimization,
    "NCO": nco_optimization,
    "SCA": sca_optimization,
}

_ROBUST_CONSTRAINT_KEYS: tuple[str, ...] = (
    "delta_mu",
    "robust_mu_type",
    "sigma_mu",
    "k_mu",
    "robust_sigma_type",
    "sigma_sigma",
    "k_sigma",
)


def calculate_objective_measures(
    weights: np.ndarray,
    moments: dict[str, Any],
    objectives: list[dict[str, Any]],
    R: np.ndarray | None = None,
    constraints: dict[str, Any] | None = None,
) -> dict[str, Any]:
    measures = {}
    mu = moments.get("mu")
    sigma = moments.get("sigma")
    m3 = moments.get("m3")
    m4 = moments.get("m4")

    if mu is not None and len(mu) == len(weights):
        measures["mean"] = np.dot(weights, mu).item()
    if sigma is not None and sigma.shape[0] == len(weights):
        p_var = np.dot(weights.T, np.dot(sigma, weights))
        p_sd = np.sqrt(max(0, float(p_var)))
        measures["sd"] = p_sd
        measures["StdDev"] = p_sd

    for obj in objectives:
        if not obj.get("enabled", True):
            continue
        obj_name = obj["name"]
        obj_type = obj.get("type")
        obj_args = obj.get("arguments", {})

        if obj_name == "VaR" and mu is not None and sigma is not None:
            measures[obj_name] = VaR(weights, mu, sigma, m3, m4, **obj_args)
        elif obj_name == "ES" and mu is not None and sigma is not None:
            measures[obj_name] = ES(weights, mu, sigma, m3, m4, **obj_args)
        elif obj_name == "CVaR" and R is not None:
            measures[obj_name] = CVaR(weights, R, **obj_args)
        elif obj_name == "EVaR" and R is not None:
            measures[obj_name] = EVaR(weights, R, **obj_args)
        elif obj_name == "EDaR" and R is not None:
            measures[obj_name] = EDaR(weights, R, **obj_args)
        elif obj_name == "MAD" and R is not None:
            measures[obj_name] = MAD(weights, R)
        elif obj_name == "semi_MAD" and R is not None:
            measures[obj_name] = semi_MAD(weights, R)
        elif obj_name == "RLVaR" and R is not None:
            measures[obj_name] = RLVaR(weights, R, **obj_args)
        elif obj_name == "RLDaR" and R is not None:
            measures[obj_name] = RLDaR(weights, R, **obj_args)
        elif obj_name == "L_Moment_CRM" and R is not None:
            T = R.shape[0]
            w_owa = owa_l_moment_crm_weights(T, **obj_args)
            measures[obj_name] = owa_risk(weights, R, w_owa)
        elif obj_name in ("max_drawdown", "MaxDrawdown", "MDD") and R is not None:
            measures[obj_name] = max_drawdown(weights, R)
        elif obj_name in ("average_drawdown", "AverageDrawdown", "ADD") and R is not None:
            measures[obj_name] = average_drawdown(weights, R)
        elif obj_name in ("worst_realization", "WorstRealization", "WR") and R is not None:
            measures[obj_name] = worst_realization(weights, R)
        elif obj_name == "CDaR" and R is not None:
            measures[obj_name] = CDaR(weights, R, **obj_args)
        elif obj_name == "LPM" and R is not None:
            measures[obj_name] = LPM(weights, R, **obj_args)
        elif obj_name in ("SemiStdDev", "SemiDeviation") and R is not None:
            mar = float(obj_args.get("mar", obj_args.get("rf", 0.0)))
            measures[obj_name] = SemiDeviation(weights, R, rf=mar)
        elif obj_name == "SemiVariance" and R is not None:
            mar = float(obj_args.get("mar", obj_args.get("rf", 0.0)))
            measures[obj_name] = SemiVariance(weights, R, rf=mar)
        elif obj_name == "UCI" and R is not None:
            measures[obj_name] = UCI(weights, R, **obj_args)
        elif obj_name in ("var", "Variance", "MV") and sigma is not None:
            measures[obj_name] = float(np.dot(weights.T, np.dot(sigma, weights)))
        elif obj_name == "OWA" and R is not None:
            owa_weights = obj_args.get("owa_weights")
            if owa_weights is None:
                owa_weights = owa_gmd_weights(R.shape[0])
            measures[obj_name] = owa_risk(weights, R, owa_weights)

        # Track tracking error for objectives or constraints
        te_benchmark = obj_args.get("benchmark") or (
            constraints.get("benchmark") if constraints else None
        )

        if (
            obj_name == "tracking_error"
            or obj_type == "tracking_error"
            or (obj_name == "StdDev" and te_benchmark is not None)
        ) and sigma is not None:
            if te_benchmark is not None:
                w_b = te_benchmark
                if isinstance(w_b, dict) and constraints is not None:
                    asset_names = list(constraints["min"].index)
                    w_b = np.array([w_b.get(name, 0.0) for name in asset_names])
                elif isinstance(w_b, pd.Series):
                    w_b = w_b.values

                if isinstance(w_b, (list, np.ndarray)) and len(w_b) == len(weights):
                    diff = weights - w_b
                    te_var = np.dot(diff.T, np.dot(sigma, diff))
                    measures["tracking_error"] = np.sqrt(max(0, float(te_var)))

        if obj_type == "risk_budget":
            if obj_name in ["StdDev", "Variance"] and sigma is not None:
                rc = risk_contribution(weights, sigma)
            else:
                import pyfolioanalytics.risk as pr

                from .risk import numerical_risk_contribution

                func = getattr(pr, obj_name, None)
                if func is None:
                    # Fallback to StdDev if not found or something else
                    rc = (
                        risk_contribution(weights, sigma)
                        if sigma is not None
                        else np.zeros_like(weights)
                    )
                else:
                    if R is None:
                        raise ValueError(
                            f"Historical returns R must be provided for alternative risk parity using {obj_name}"
                        )
                    rc = numerical_risk_contribution(weights, R, func, **obj_args)

            measures["risk_contribution_" + obj_name] = rc
            sum_rc = np.sum(rc)
            if sum_rc > 1e-12:
                measures["pct_contrib_" + obj_name] = rc / sum_rc
            else:
                measures["pct_contrib_" + obj_name] = np.zeros_like(rc)

    if constraints is not None:
        if "weight_initial" in constraints and "ptc" in constraints:
            w_init = constraints["weight_initial"]
            ptc = constraints["ptc"]
            measures["transaction_cost"] = np.sum(np.abs(weights - w_init) * ptc)
        if "weight_initial" in constraints and "turnover_target" in constraints:
            w_init = constraints["weight_initial"]
            measures["turnover"] = np.sum(np.abs(weights - w_init))

    return measures


def _check_returns(R: pd.DataFrame | np.ndarray | None):
    if R is None:
        return
    if isinstance(R, pd.DataFrame):
        vals = R.values
    else:
        vals = R

    if np.isnan(vals).any():
        raise ValueError("Historical returns 'R' contain NaN values. Please clean or impute missing data before optimization.")
    if np.isinf(vals).any():
        raise ValueError("Historical returns 'R' contain infinite values.")


def _solve_random_portfolio(
    R: pd.DataFrame,
    portfolio: Portfolio,
    moments: dict[str, Any],
    constraints: dict[str, Any],
    **kwargs: Any,
) -> dict[str, Any]:
    rp_kwargs = kwargs.copy()
    permutations = rp_kwargs.pop("permutations", 2000)
    rp_method = rp_kwargs.pop("rp_method", "transform")
    rp_weights = random_portfolios(
        portfolio, permutations=permutations, method=rp_method, **rp_kwargs
    )

    if len(rp_weights) == 0:
        return {
            "weights": None,
            "status": "infeasible",
            "moments": moments,
            "portfolio": portfolio,
        }

    best_score = float("inf")
    best_w = None
    best_measures: dict[str, Any] = {}
    R_vals = R.values
    enabled_objs = [obj for obj in portfolio.objectives if obj.get("enabled", True)]
    RPENALTY = 1e4

    for w in rp_weights:
        measures = calculate_objective_measures(
            w, moments, enabled_objs, R=R_vals, constraints=constraints
        )
        penalty = 0.0
        if "max_pos" in constraints:
            pos_count = int(np.sum(np.abs(w) > 1e-6))
            if pos_count > constraints["max_pos"]:
                penalty += (pos_count - constraints["max_pos"]) * RPENALTY

        score = penalty
        for obj in enabled_objs:
            mult = obj.get("multiplier", 1.0)
            val = measures.get(obj["name"], 0.0)
            obj_type = obj.get("type", "")
            target = obj.get("target")

            if obj_type == "minmax":
                obj_min = obj.get("min_val")
                obj_max = obj.get("max_val")
                if obj_min is not None and val < obj_min:
                    score += RPENALTY * mult * (obj_min - val)
                if obj_max is not None and val > obj_max:
                    score += RPENALTY * mult * (val - obj_max)
            elif obj_type == "weight_concentration":
                conc_aversion = obj.get("conc_aversion", 0.0)
                conc_groups = obj.get("conc_groups")
                result = hhi(w, groups=conc_groups)
                if not isinstance(result, dict):
                    score += RPENALTY * float(conc_aversion) * float(result)
                else:
                    group_hhi_arr = np.asarray(result["Groups_HHI"], dtype=float)
                    alpha = np.asarray(conc_aversion, dtype=float)
                    if len(alpha) == len(group_hhi_arr):
                        score += RPENALTY * float(np.dot(alpha, group_hhi_arr))
            elif target is not None:
                score += RPENALTY * abs(mult) * abs(val - target)
                score += mult * val
            else:
                score += mult * val

        if score < best_score:
            best_score = score
            best_w = w
            best_measures = measures

    return {
        "weights": pd.Series(best_w, index=R.columns),
        "objective_measures": best_measures,
        "status": "optimal",
        "moments": moments,
        "portfolio": portfolio,
    }


def _solve_convex_or_cardinality(
    R: pd.DataFrame,
    portfolio: Portfolio,
    moments: dict[str, Any],
    constraints: dict[str, Any],
    enabled_objs: list[dict[str, Any]],
    **kwargs: Any,
) -> dict[str, Any] | None:
    risk_obj = next(
        (
            o
            for o in enabled_objs
            if o.get("type") in ["risk", "portfolio_risk_objective"]
        ),
        None,
    )
    risk_name = risk_obj.get("name", "StdDev") if risk_obj else "StdDev"

    if risk_name == "L_Moment_CRM":
        w_owa = owa_l_moment_crm_weights(
            R.shape[0],
            **(risk_obj.get("arguments", {}) if risk_obj and risk_obj.get("arguments") else {}),
        )
        opt_portfolio = copy.deepcopy(portfolio)
        for o in opt_portfolio.objectives:
            if o.get("name") == "L_Moment_CRM":
                o["name"] = "OWA"
                o.setdefault("arguments", {})["owa_weights"] = w_owa
        risk_name = "OWA"
        opt_objs = opt_portfolio.objectives
    else:
        opt_objs = portfolio.objectives

    if risk_name not in RISK_STRATEGIES and risk_name != "var":
        return None

    max_pos = constraints.get("max_pos")
    assets_keys = list(portfolio.assets.keys())
    R_values = R.values
    has_cardinality = (
        (max_pos is not None and max_pos < len(assets_keys))
        or constraints.get("min_pos") is not None
        or constraints.get("max_pos_long") is not None
        or constraints.get("max_pos_short") is not None
        or constraints.get("min_weight") is not None
    )

    if has_cardinality:
        result = solve_milp_cardinality(
            moments, constraints, opt_objs, max_pos=max_pos, R=R_values
        )
        if result.get("weights") is not None:
            return result
        if (
            result.get("status") != "unsupported_risk"
            or max_pos is None
            or max_pos >= len(assets_keys)
        ):
            return result

        # Two-step heuristic fallback when MILP cannot handle the cone type
        relaxed = ConvexOptimizer(
            moments, constraints, opt_objs, R=R_values, **kwargs
        ).solve()
        if relaxed.get("status") not in ["optimal", "optimal_inaccurate"]:
            return relaxed

        top_indices = np.argsort(relaxed["weights"])[-max_pos:]
        locked = constraints.copy()
        locked_max = locked["max"].copy()
        locked_min = locked["min"].copy()
        mask = np.ones(len(assets_keys), dtype=bool)
        mask[top_indices] = False
        locked_max.iloc[mask] = locked_min.iloc[mask]
        locked["max"] = locked_max
        return ConvexOptimizer(
            moments, locked, opt_objs, R=R_values, **kwargs
        ).solve()

    return ConvexOptimizer(
        moments, constraints, opt_objs, R=R_values, **kwargs
    ).solve()


def _optimize_single_layer(
    R: pd.DataFrame, portfolio: Portfolio, optimize_method: str = "ROI", **kwargs: Any
) -> dict[str, Any]:
    _check_returns(R)

    moments = kwargs.pop("moments", None)
    if moments is None:
        moment_method = kwargs.get("moment_method", "sample")
        moment_kwargs = {k: v for k, v in kwargs.items() if k in _MOMENT_CONFIG_KEYS}
        moments = set_portfolio_moments(
            R, portfolio, config=MomentConfig(method=moment_method, **moment_kwargs)
        )

    constraints = portfolio.get_constraints()
    for k in _ROBUST_CONSTRAINT_KEYS:
        if k in kwargs:
            constraints[k] = kwargs[k]
    if "weight_initial" in kwargs and (
        "turnover_target" in constraints or "ptc" in constraints
    ):
        w_init = kwargs["weight_initial"]
        if isinstance(w_init, pd.Series):
            w_init = w_init.reindex(list(portfolio.assets.keys())).fillna(0.0).values
        constraints["weight_initial"] = np.asarray(w_init, dtype=float)

    if optimize_method in _ML_SOLVERS:
        ml_kwargs = dict(kwargs)
        if (
            optimize_method in ("HRP", "HERC", "SCA")
            and "min_weights" not in ml_kwargs
            and "max_weights" not in ml_kwargs
        ):
            has_explicit_box = any(
                c.get("enabled", True) and c.get("type") == "box"
                for c in portfolio.constraints
            )
            if has_explicit_box:
                lb_s = constraints["min"]
                ub_s = constraints["max"]
                if bool((lb_s > 0.0).any() or (ub_s < 1.0).any()):
                    ml_kwargs["min_weights"] = lb_s
                    ml_kwargs["max_weights"] = ub_s
        w_ml = _ML_SOLVERS[optimize_method](R, **ml_kwargs)
        return {
            "weights": w_ml,
            "objective_measures": calculate_objective_measures(
                w_ml.values,
                moments,
                portfolio.objectives,
                R=R.values,
                constraints=constraints,
            ),
            "status": "optimal",
            "moments": moments,
            "portfolio": portfolio,
        }

    if optimize_method == "random":
        return _solve_random_portfolio(R, portfolio, moments, constraints, **kwargs)

    enabled_objs = [obj for obj in portfolio.objectives if obj.get("enabled", True)]
    has_risk_budget = any(obj.get("type") == "risk_budget" for obj in enabled_objs)
    result: dict[str, Any] | None = None

    if optimize_method in ("DEoptim", "GenSA", "PSO"):
        result = solve_global_heuristic(
            moments,
            constraints,
            portfolio.objectives,
            method=optimize_method,
            R=R.values,
            **kwargs,
        )
    elif optimize_method == "Kelly":
        result = solve_kelly(R.values, constraints, **kwargs)
    elif optimize_method == "MDIV":
        result = solve_mdiv(moments, constraints, **kwargs)
    elif optimize_method == "NOC":
        result = solve_noc(R.values, moments, constraints, portfolio.objectives, **kwargs)
    elif optimize_method == "CLA":
        result = solve_cla(moments, constraints, portfolio.objectives, **kwargs)
    elif has_risk_budget:
        result = ConvexOptimizer(
            moments, constraints, portfolio.objectives, R=R.values, **kwargs
        ).solve()
        if result.get("status") not in ["optimal", "optimal_inaccurate"]:
            result = solve_nonlinear(
                moments, constraints, portfolio.objectives, R=R.values, **kwargs
            )
    else:
        result = _solve_convex_or_cardinality(
            R, portfolio, moments, constraints, enabled_objs, **kwargs
        )
        if result is None:
            result = ConvexOptimizer(
                moments, constraints, portfolio.objectives, R=R.values, **kwargs
            ).solve()

    status = result.get("status", "failed")
    if (
        optimize_method in ("DEoptim", "GenSA", "PSO")
        and result.get("weights") is not None
        and status not in ("optimal", "feasible", "optimal_inaccurate")
    ):
        status = "optimal_inaccurate"

    if status in ["optimal", "feasible", "optimal_inaccurate"]:
        w = result["weights"]
        assets_keys = list(portfolio.assets.keys())
        return {
            "weights": pd.Series(w, index=assets_keys),
            "objective_measures": calculate_objective_measures(
                w, moments, portfolio.objectives, R=R.values, constraints=constraints
            ),
            "status": status,
            "moments": moments,
            "portfolio": portfolio,
        }
    return {
        "status": result.get("status", "failed"),
        "message": result.get("message", "Optimization failed"),
        "moments": moments,
        "portfolio": portfolio,
    }


def optimize_portfolio(
    R: pd.DataFrame, portfolio: Portfolio | Any, optimize_method: str = "ROI", **kwargs
) -> dict[str, Any]:
    """Optimize a single-layer ``Portfolio`` or hierarchical ``MultLayerPortfolio``."""
    _check_returns(R)
    if (
        hasattr(portfolio, "sub_portfolios")
        and len(getattr(portfolio, "sub_portfolios", {})) > 0
    ):
        return optimize_portfolio_multi_layer(
            R, portfolio, optimize_method=optimize_method, **kwargs
        )
    return _optimize_single_layer(R, portfolio, optimize_method=optimize_method, **kwargs)


def optimize_portfolio_multi_layer(
    R: pd.DataFrame,
    portfolio: Any,
    optimize_method: str = "ROI",
    **kwargs,
) -> dict[str, Any]:
    """Optimise a multi-layer (hierarchical) portfolio.

    Each sub-portfolio is optimised independently using its own
    ``optimize_method`` and ``search_size`` as stored in its
    ``SubPortfolioConfig``.  The resulting proxy returns are fed into the
    root-level optimisation which uses the ``optimize_method`` supplied to
    this function (forwarded from the top-level ``optimize_portfolio()``
    call).

    Parameters
    ----------
    R:
        Full asset returns DataFrame (all leaf assets as columns).
    portfolio:
        A ``MultLayerPortfolio`` instance.
    optimize_method:
        Optimisation method for the *root* portfolio.  Sub-portfolios use
        their own per-``SubPortfolioConfig`` method.
    **kwargs:
        Additional kwargs passed to the *root* portfolio optimisation only.
        Sub-portfolio kwargs are configured inside ``add_sub_portfolio()``.
    """
    sub_results: dict[str, Any] = {}
    sub_returns: dict[str, pd.Series] = {}

    for meta_asset, config in portfolio.sub_portfolios.items():
        # ── Unpack config, supporting legacy bare-Portfolio storage ──────────
        if isinstance(config, SubPortfolioConfig):
            sub_port        = config.portfolio
            sub_method      = config.optimize_method
            sub_search_size = config.search_size
            sub_kwargs      = dict(config.kwargs)   # per-sub extra kwargs
        else:
            # Legacy: bare Portfolio stored before SubPortfolioConfig existed.
            sub_port        = config
            sub_method      = "ROI"
            sub_search_size = 20_000
            sub_kwargs      = {}

        # ── Subset R to the assets in this sub-portfolio ─────────────────────
        # Mirrors R's ``R[,names(tmp$portfolio$assets)]``.
        # For nested MultLayerPortfolio, use leaf_assets() to resolve the real
        # (non-virtual) asset names — root.assets contains meta-asset names
        # that are not columns of R.
        if hasattr(sub_port, "leaf_assets"):
            # Nested MultLayerPortfolio: recurse to leaf level.
            sub_asset_names = sub_port.leaf_assets()
        else:
            # Plain Portfolio: assets are real leaf assets.
            sub_asset_names = list(sub_port.assets.keys())
        R_sub = R[sub_asset_names]

        if (
            hasattr(sub_port, "sub_portfolios")
            and len(getattr(sub_port, "sub_portfolios", {})) > 0
        ):
            res = optimize_portfolio_multi_layer(
                R_sub,
                sub_port,
                optimize_method=sub_method,
                permutations=sub_search_size,
                **sub_kwargs,
            )
        else:
            res = _optimize_single_layer(
                R_sub,
                sub_port,
                optimize_method=sub_method,
                permutations=sub_search_size,
                **sub_kwargs,
            )
        sub_results[meta_asset] = res

        # Proxy return series = weighted leaf returns of the sub-portfolio.
        w_sub = res["weights"].reindex(sub_asset_names).fillna(0.0)
        sub_returns[meta_asset] = R_sub @ w_sub

    # ── Build meta-asset returns DataFrame for the root optimisation ─────────
    meta_R = pd.DataFrame(sub_returns)
    other_assets = [
        a for a in portfolio.root.assets.keys()
        if a not in portfolio.sub_portfolios
    ]
    if other_assets:
        meta_R = pd.concat([meta_R, R[other_assets]], axis=1)

    # ── Optimise root portfolio with the top-level method ────────────────────
    root_res = _optimize_single_layer(
        meta_R, portfolio.root, optimize_method=optimize_method, **kwargs
    )

    # ── Assemble final leaf-level weights ────────────────────────────────────
    final_weights = pd.Series(0.0, index=R.columns)
    for meta_asset, w_meta in root_res["weights"].items():
        if meta_asset in sub_results:
            w_sub = sub_results[meta_asset]["weights"]
            for asset, w in w_sub.items():
                if asset in final_weights.index:
                    final_weights.loc[asset] += w * w_meta
        else:
            if meta_asset in final_weights.index:
                final_weights.loc[meta_asset] += w_meta

    # ── Compute objective measures on final leaf-level weights ───────────────
    full_port = Portfolio(assets=list(R.columns))
    moments = set_portfolio_moments(R, full_port)
    measures = calculate_objective_measures(
        final_weights.values, moments, portfolio.root.objectives, R=R.values
    )

    return {
        "weights":            final_weights,
        "objective_measures": measures,
        "root_result":        root_res,
        "sub_results":        sub_results,
        "status":             root_res["status"],
        "portfolio":          portfolio,
    }


def create_efficient_frontier(
    R: pd.DataFrame,
    portfolio: Portfolio,
    n_portfolios: int = 10,
    risk_measure: str | None = None,
    risk_arguments: dict[str, Any] | None = None,
    **kwargs,
) -> pd.DataFrame:
    """Trace the Pareto-efficient frontier for any convex risk measure.

    If ``risk_measure`` is ``None``, it is inferred from the first enabled
    ``risk`` objective on ``portfolio`` (defaulting to ``"StdDev"``).
    Value-semantic: never mutates *portfolio*.
    """
    inferred_args: dict[str, Any] = {}
    if risk_measure is None:
        risk_obj = next(
            (
                o
                for o in portfolio.objectives
                if o.get("enabled", True)
                and o.get("type") in ("risk", "portfolio_risk_objective")
            ),
            None,
        )
        if risk_obj is not None:
            risk_measure = str(risk_obj.get("name", "StdDev"))
            inferred_args = dict(risk_obj.get("arguments", {}))
        else:
            risk_measure = "StdDev"
    eff_args = dict(inferred_args if risk_arguments is None else risk_arguments)

    base_port = portfolio.copy().clear_objectives()

    port_min = base_port.copy().add_objective(
        type="risk", name=risk_measure, arguments=dict(eff_args)
    )
    res_min = optimize_portfolio(R, port_min, **kwargs)
    if res_min["status"] not in ["optimal", "feasible", "optimal_inaccurate"]:
        raise ValueError(f"Min risk portfolio failed for risk_measure={risk_measure!r}")

    port_max = base_port.copy().add_objective(type="return", name="mean")
    res_max = optimize_portfolio(R, port_max, **kwargs)
    if res_max["status"] not in ["optimal", "feasible", "optimal_inaccurate"]:
        raise ValueError("Max return portfolio failed")

    min_ret = float(res_min["objective_measures"]["mean"])
    raw_max_ret = float(res_max["objective_measures"]["mean"])
    span = max(raw_max_ret - min_ret, 0.0)
    # Trim the upper endpoint by a small relative tolerance (above interior-point
    # feasibility tolerances ~1e-8) so LP/QP/conic frontiers stay strictly feasible
    # and select the Pareto-efficient (min-risk) max-return vertex cleanly.
    eps = 1e-4 * span if span > 1e-12 else 0.0
    upper_ret = max(min_ret, raw_max_ret - eps)

    target_returns = np.linspace(min_ret, upper_ret, n_portfolios)
    frontier_data = []
    for ret in target_returns:
        port_tmp = (
            base_port.copy()
            .add_objective(type="risk", name=risk_measure, arguments=dict(eff_args))
            .add_objective(type="return", name="mean", target=float(ret))
        )
        res = optimize_portfolio(R, port_tmp, **kwargs)
        if res["status"] in ["optimal", "feasible", "optimal_inaccurate"]:
            row = res["objective_measures"].copy()
            for asset, weight in res["weights"].items():
                row[asset] = weight
            frontier_data.append(row)
    return pd.DataFrame(frontier_data)
