from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


class Portfolio:
    def __init__(
        self,
        assets: int | list[str] | dict[str, float],
        name: str = "portfolio",
    ):
        self.name = name
        if isinstance(assets, int):
            self.assets = {f"Asset.{i + 1}": 0.0 for i in range(assets)}
        elif isinstance(assets, list):
            self.assets = {a: 0.0 for a in assets}
        else:
            self.assets = assets
        self.constraints = []
        self.objectives = []

    def add_constraint(self, type: str, enabled: bool = True, **kwargs):
        constraint = {"type": type, "enabled": enabled}
        nassets = len(self.assets)
        asset_names = list(self.assets.keys())

        if type in [
            "weight_sum",
            "leverage",
            "full_investment",
            "dollar_neutral",
            "active",
        ]:
            min_sum, max_sum = 0.99, 1.01
            if type == "full_investment":
                min_sum, max_sum = 1.0, 1.0
            elif type in ["dollar_neutral", "active"]:
                min_sum, max_sum = 0.0, 0.0
            else:
                min_sum = kwargs.get("min_sum", min_sum)
                max_sum = kwargs.get("max_sum", max_sum)
            constraint.update({"min_sum": min_sum, "max_sum": max_sum})
        elif type in ["box", "long_only"]:
            if type == "long_only":
                min_val, max_val = 0.0, 1.0
            else:
                min_val = kwargs.get("min", 0.0)
                max_val = kwargs.get("max", 1.0)

            if isinstance(min_val, (int, float)):
                min_vec = np.full(nassets, float(min_val))
            else:
                min_vec = np.array(min_val)

            if isinstance(max_val, (int, float)):
                max_vec = np.full(nassets, float(max_val))
            else:
                max_vec = np.array(max_val)

            constraint.update(
                {
                    "min": pd.Series(min_vec, index=asset_names),
                    "max": pd.Series(max_vec, index=asset_names),
                }
            )
        elif type == "group":
            constraint.update(
                {
                    "groups": kwargs.get("groups"),
                    "group_min": kwargs.get("group_min"),
                    "group_max": kwargs.get("group_max"),
                }
            )
        elif type in ["turnover", "transaction_cost"]:
            init_weights = kwargs.get("weight_initial")
            if init_weights is None:
                init_weights = np.array(list(self.assets.values()))
            elif isinstance(init_weights, dict):
                init_weights = np.array(
                    [init_weights.get(name, 0.0) for name in asset_names]
                )
            elif isinstance(init_weights, pd.Series):
                init_weights = init_weights.reindex(asset_names).values
            constraint.update({"weight_initial": init_weights})
            if type == "turnover":
                constraint.update({"turnover_target": kwargs.get("turnover_target")})
            else:
                ptc = kwargs.get("ptc", 0.0)
                if isinstance(ptc, (int, float)):
                    ptc = np.full(nassets, float(ptc))
                constraint.update({"ptc": ptc})
        elif type == "position_limit":
            max_pos = kwargs.get("max_pos")
            min_pos = kwargs.get("min_pos")
            max_pos_long = kwargs.get("max_pos_long")
            max_pos_short = kwargs.get("max_pos_short")
            min_weight = kwargs.get("min_weight")
            if min_pos is not None and max_pos is not None and min_pos > max_pos:
                raise ValueError(
                    f"position_limit: min_pos ({min_pos}) must be <= max_pos ({max_pos})."
                )
            if min_weight is not None:
                if isinstance(min_weight, (int, float)):
                    mw = np.full(nassets, float(min_weight))
                else:
                    mw = np.asarray(min_weight, dtype=float)
                if mw.shape != (nassets,):
                    raise ValueError(
                        f"min_weight must be a scalar or have length {nassets}."
                    )
                if np.any(mw < 0):
                    raise ValueError("min_weight must be non-negative.")
                min_weight = pd.Series(mw, index=asset_names)
            pos_fields = {
                "max_pos": max_pos,
                "min_pos": min_pos,
                "max_pos_long": max_pos_long,
                "max_pos_short": max_pos_short,
                "min_weight": min_weight,
            }
            constraint.update({k: v for k, v in pos_fields.items() if v is not None})
        elif type == "return":
            ret_target = kwargs.get("return_target", kwargs.get("target"))
            if ret_target is None:
                raise ValueError("return constraint requires 'return_target'.")
            constraint.update({"return_target": float(ret_target)})
        elif type == "tracking_error":
            if "benchmark" not in kwargs:
                raise ValueError("tracking_error constraint requires a 'benchmark' argument.")
            constraint.update(
                {
                    "target": kwargs.get("target", 0.05),
                    "benchmark": kwargs.get("benchmark"),
                    "p_norm": kwargs.get("p_norm", 2),
                }
            )
        elif type == "active_share":
            if "benchmark" not in kwargs:
                raise ValueError("active_share constraint requires a 'benchmark' argument.")
            constraint.update(
                {
                    "active_share_target": kwargs.get("target", 0.6),
                    "active_share_benchmark": kwargs.get("benchmark"),
                }
            )
        elif type == "factor_exposure":
            B = kwargs.get("B")
            lower = kwargs.get("lower")
            upper = kwargs.get("upper")

            if B is None or lower is None or upper is None:
                raise ValueError(
                    "Factor exposure constraint requires B, lower, and upper."
                )

            # Convert B to matrix if it's a list or vector
            if isinstance(B, (list, np.ndarray)) and not isinstance(B, pd.DataFrame):
                B = np.array(B)
                if B.ndim == 1:
                    B = B.reshape(-1, 1)

            # Validate dimensions
            if B.shape[0] != nassets:
                raise ValueError(f"B must have {nassets} rows (number of assets).")

            nfactors = B.shape[1]
            if len(lower) != nfactors or len(upper) != nfactors:
                raise ValueError(
                    f"lower and upper must have length {nfactors} (number of factors)."
                )

            constraint.update(
                {"B": B, "lower": np.array(lower), "upper": np.array(upper)}
            )
        elif type == "leverage_exposure":
            leverage = kwargs.get("leverage")
            if leverage is None:
                raise ValueError(
                    "leverage_exposure constraint requires 'leverage' parameter."
                )
            constraint.update({"leverage": float(leverage)})
        elif type in ["diversification", "HHI"]:
            div_target = kwargs.get("div_target")
            if div_target is None:
                # If HHI is passed, convert to div_target
                hhi_target = kwargs.get("hhi_target")
                if hhi_target is not None:
                    div_target = 1.0 - hhi_target
                else:
                    raise ValueError(
                        "diversification constraint requires 'div_target' or 'hhi_target'."
                    )
            constraint.update({"div_target": float(div_target)})
        elif type == "robust":
            delta_mu = kwargs.get("delta_mu", 0.0)
            if isinstance(delta_mu, (int, float)):
                delta_mu_vec = np.full(nassets, float(delta_mu))
            else:
                delta_mu_vec = np.array(delta_mu)
            constraint.update({"delta_mu": pd.Series(delta_mu_vec, index=asset_names)})
        elif type == "linear":
            A = kwargs.get("A")
            b = kwargs.get("b")
            A_eq = kwargs.get("A_eq")
            b_eq = kwargs.get("b_eq")
            if A is not None and b is not None:
                constraint.update({"A": np.array(A), "b": np.array(b)})
            if A_eq is not None and b_eq is not None:
                constraint.update({"A_eq": np.array(A_eq), "b_eq": np.array(b_eq)})

        self.constraints.append(constraint)
        return self

    def add_objective(
        self,
        type: str,
        name: str | None = None,
        enabled: bool = True,
        arguments: dict[str, Any] | None = None,
        multiplier: float | None = None,
        **kwargs,
    ):
        """Add an optimization objective to the portfolio.

        Supported types and their key kwargs:
          - ``'return'`` / ``'return_objective'``: ``target`` (optional)
          - ``'risk'`` / ``'portfolio_risk'``: ``target`` (optional)
          - ``'risk_budget'``: ``min_prisk``, ``max_prisk``,
            ``min_concentration``, ``min_difference``
          - ``'turnover'``: ``target`` (optional)
          - ``'weight_concentration'`` / ``'weight_conc'``:

            - ``conc_aversion`` *(required)* — scalar, or a list of
              per-group aversion values when ``conc_groups`` is given.
              A scalar is automatically broadcast to all groups.
            - ``conc_groups`` *(optional)* — list of index lists that
              partition (or overlap) the assets into groups.  Indices
              are **0-based** by default.
            - ``from_r_index`` *(optional, default False)* — set to
              ``True`` to automatically convert 1-based R indices in
              ``conc_groups`` to 0-based Python indices.

          - ``'minmax'``: **``min_val``** and/or **``max_val``** — the
            objective value must stay inside ``[min_val, max_val]``.  Both
            bounds are optional (a one-sided range is also valid).
        """
        if type == "quadratic_utility":
            risk_aversion = float(kwargs.get("risk_aversion", 1.0))
            if risk_aversion <= 0:
                raise ValueError("quadratic_utility requires positive 'risk_aversion'.")
            target = kwargs.get("target")
            self.add_objective(
                type="return",
                name="mean",
                enabled=enabled,
                target=target,
            )
            self.add_objective(
                type="risk",
                name="var",
                enabled=enabled,
                risk_aversion=risk_aversion,
            )
            return self

        if type == "L2_reg":
            gamma = float(
                kwargs.get("gamma", (arguments or {}).get("gamma", 1.0))
            )
            if gamma < 0:
                raise ValueError("L2_reg requires non-negative 'gamma'.")
            kwargs["gamma"] = gamma

        if name is None:
            name = type
        if multiplier is None:
            if type in ["return", "return_objective"]:
                multiplier = -1.0
            else:
                multiplier = 1.0

        # Validate minmax-specific arguments early so the error is obvious.
        if type in ["minmax", "minmax_objective", "tmp_minmax"]:
            min_val = kwargs.get("min_val")
            max_val = kwargs.get("max_val")
            if min_val is None and max_val is None:
                raise ValueError(
                    "'minmax' objective requires at least one of 'min_val' or "
                    "'max_val' to be specified."
                )
            if min_val is not None and max_val is not None and min_val > max_val:
                raise ValueError(
                    f"'minmax' objective: min_val ({min_val}) must be <= "
                    f"max_val ({max_val})."
                )
            # Normalise the type to a single canonical string.
            type = "minmax"

        # Validate and normalise weight_concentration arguments.
        if type in ["weight_concentration", "weight_conc"]:
            conc_aversion = kwargs.get("conc_aversion")
            conc_groups   = kwargs.get("conc_groups")      # list[list[int]] or None
            from_r_index  = kwargs.get("from_r_index", False)

            if conc_aversion is None:
                raise ValueError(
                    "'weight_concentration' objective requires 'conc_aversion'."
                )

            if conc_groups is not None:
                # Apply 1-based → 0-based index conversion if requested.
                if from_r_index:
                    conc_groups = [[idx - 1 for idx in g] for g in conc_groups]

                n_groups = len(conc_groups)
                # Broadcast scalar conc_aversion to all groups (mirrors R behaviour).
                if isinstance(conc_aversion, (int, float)):
                    conc_aversion = [float(conc_aversion)] * n_groups
                conc_aversion = list(conc_aversion)
                if len(conc_aversion) != n_groups:
                    raise ValueError(
                        f"'conc_aversion' length ({len(conc_aversion)}) must equal "
                        f"number of groups ({n_groups})."
                    )
            else:
                if not isinstance(conc_aversion, (int, float)):
                    raise ValueError(
                        "'conc_aversion' must be a scalar when 'conc_groups' is None."
                    )
                conc_aversion = float(conc_aversion)

            # Write back the normalised values so obj.update(kwargs) picks them up.
            kwargs["conc_aversion"] = conc_aversion
            kwargs["conc_groups"]   = conc_groups
            # Remove the helper flag — it is not needed by downstream code.
            kwargs.pop("from_r_index", None)
            type = "weight_concentration"  # normalise alias

        obj: dict[str, Any] = {
            "type": type,
            "name": name,
            "enabled": enabled,
            "arguments": arguments or {},
            "multiplier": multiplier,
            "target": kwargs.get("target"),
        }
        obj.update(kwargs)
        self.objectives.append(obj)
        return self

    def get_constraints(self) -> dict[str, Any]:
        asset_names = list(self.assets.keys())
        res: dict[str, Any] = {
            "min_sum": -np.inf,
            "max_sum": np.inf,
            "min": pd.Series(-np.inf, index=asset_names),
            "max": pd.Series(np.inf, index=asset_names),
            "linear_A": [],
            "linear_b": [],
            "linear_A_eq": [],
            "linear_b_eq": [],
        }
        for constr in self.constraints:
            if not constr.get("enabled", True):
                continue
            ctype = constr["type"]
            if ctype in [
                "weight_sum",
                "leverage",
                "full_investment",
                "dollar_neutral",
                "active",
            ]:
                res["min_sum"] = max(res["min_sum"], constr["min_sum"])
                res["max_sum"] = min(res["max_sum"], constr["max_sum"])
            elif ctype in ["box", "long_only"]:
                res["min"] = np.maximum(res["min"], constr["min"])
                res["max"] = np.minimum(res["max"], constr["max"])
            elif ctype == "linear":
                if "A" in constr and "b" in constr:
                    if "linear_A" not in res:
                        res["linear_A"] = []
                        res["linear_b"] = []
                    res["linear_A"].append(constr["A"])
                    res["linear_b"].append(constr["b"])
                if "A_eq" in constr and "b_eq" in constr:
                    if "linear_A_eq" not in res:
                        res["linear_A_eq"] = []
                        res["linear_b_eq"] = []
                    res["linear_A_eq"].append(constr["A_eq"])
                    res["linear_b_eq"].append(constr["b_eq"])
            elif ctype == "group" and "groups" in res:
                res["groups"] = list(res["groups"]) + list(constr["groups"])
                res["group_min"] = list(res["group_min"]) + list(constr["group_min"])
                res["group_max"] = list(res["group_max"]) + list(constr["group_max"])
            elif ctype == "factor_exposure" and "B" in res:
                res["B"] = np.hstack([res["B"], constr["B"]])
                res["lower"] = np.concatenate([res["lower"], constr["lower"]])
                res["upper"] = np.concatenate([res["upper"], constr["upper"]])
            else:
                res.update(
                    {k: v for k, v in constr.items() if k not in ["type", "enabled"]}
                )

        # Final cleanup of box defaults if still -inf/inf
        res["min"] = res["min"].replace(-np.inf, -1.0)
        res["max"] = res["max"].replace(np.inf, 1.0)
        return res

    def clear_objectives(self):
        self.objectives = []
        return self

    def copy(self):
        import copy

        return copy.deepcopy(self)

    def __repr__(self):
        return f"Portfolio(name={self.name}, assets={list(self.assets.keys())})"


class RegimePortfolio:
    def __init__(self, portfolios: list[Portfolio], regime_labels: list[Any]):
        if len(portfolios) != len(regime_labels):
            raise ValueError("Number of portfolios must match number of regime labels.")
        self.portfolios = dict(zip(regime_labels, portfolios))
        self.regime_labels = regime_labels

    def get_portfolio(self, regime: Any) -> Portfolio:
        if regime not in self.portfolios:
            return next(iter(self.portfolios.values()))
        return self.portfolios[regime]

    def clear_objectives(self):
        for p in self.portfolios.values():
            p.clear_objectives()
        return self

    def copy(self):
        import copy

        return copy.deepcopy(self)

    def __repr__(self):
        return f"RegimePortfolio(regimes={self.regime_labels})"


@dataclass
class SubPortfolioConfig:
    """Per-sub-portfolio optimization configuration.

    Wraps a ``Portfolio`` (or nested ``MultLayerPortfolio``) together with
    the optimization parameters that apply **only** to that sub-portfolio.
    This mirrors R's ``sub.portfolio`` object in ``mult.layer.portfolio.R``.

    Parameters
    ----------
    portfolio:
        The Portfolio spec for this sub-portfolio (constraints + objectives).
    optimize_method:
        Optimization method for this sub-portfolio only.  Completely
        independent of the root portfolio's method and other sub-portfolios.
        Defaults to ``"ROI"``.
    search_size:
        Number of random portfolios to evaluate when
        ``optimize_method="random"``.  Mapped to the ``permutations``
        parameter of ``optimize_portfolio()`` at call time.
        Mirrors R's ``search_size``.  Defaults to ``20_000``.
    kwargs:
        Any additional keyword arguments forwarded **exclusively** to
        ``optimize_portfolio()`` for this sub-portfolio (e.g. ``itermax``,
        ``moment_method``).
    """

    portfolio: "Portfolio | MultLayerPortfolio"
    optimize_method: str = "ROI"
    search_size: int = 20_000
    kwargs: dict = field(default_factory=dict)

    def __repr__(self) -> str:
        return (
            f"SubPortfolioConfig(optimize_method={self.optimize_method!r}, "
            f"search_size={self.search_size}, "
            f"portfolio={self.portfolio!r})"
        )




class MultLayerPortfolio:
    """Multi-layer (hierarchical) portfolio.

    A ``MultLayerPortfolio`` optimises a set of sub-portfolios independently
    and then feeds their proxy returns into a root-level optimisation.
    Each sub-portfolio can use a completely different optimization method,
    mirroring R's ``mult.portfolio.spec`` / ``add.sub.portfolio`` design.

    Parameters
    ----------
    root_portfolio:
        The top-level ``Portfolio`` that defines constraints and objectives
        over the meta-assets (each meta-asset is one sub-portfolio).
    """

    def __init__(self, root_portfolio: "Portfolio"):
        self.root = root_portfolio
        # Values are SubPortfolioConfig instances (legacy bare Portfolios are
        # auto-wrapped on access inside optimize_portfolio_multi_layer).
        self.sub_portfolios: dict[str, SubPortfolioConfig] = {}

    def add_sub_portfolio(
        self,
        meta_asset_name: str,
        sub_portfolio: "Portfolio | SubPortfolioConfig | MultLayerPortfolio",
        optimize_method: str = "ROI",
        search_size: int = 20_000,
        **sub_kwargs,
    ) -> "MultLayerPortfolio":
        """Add a sub-portfolio to this multi-layer portfolio.

        Parameters
        ----------
        meta_asset_name:
            Name of the meta-asset in the root portfolio that this
            sub-portfolio represents.  Must already exist in ``root.assets``.
        sub_portfolio:
            A ``Portfolio``, ``MultLayerPortfolio``, or pre-built
            ``SubPortfolioConfig``.  Bare ``Portfolio`` /
            ``MultLayerPortfolio`` objects are automatically wrapped in a
            ``SubPortfolioConfig`` using the remaining parameters.
        optimize_method:
            Optimization method for *this* sub-portfolio only.
            Independent of the root portfolio and every other sub-portfolio.
        search_size:
            Random-portfolio search size for this sub-portfolio.
            Only relevant when ``optimize_method="random"``.
            Mapped to ``permutations`` inside ``optimize_portfolio()``.
        **sub_kwargs:
            Additional kwargs forwarded exclusively to ``optimize_portfolio()``
            for this sub-portfolio (e.g. ``itermax=100``,
            ``moment_method="ledoit_wolf"``).
        """
        if meta_asset_name not in self.root.assets:
            raise ValueError(
                f"'{meta_asset_name}' must be defined as an asset in the "
                "root portfolio."
            )

        if isinstance(sub_portfolio, SubPortfolioConfig):
            # Already a fully-specified config — store as-is.
            config = sub_portfolio
        else:
            # Bare Portfolio or MultLayerPortfolio → auto-wrap.
            config = SubPortfolioConfig(
                portfolio=sub_portfolio,
                optimize_method=optimize_method,
                search_size=search_size,
                kwargs=sub_kwargs,
            )

        self.sub_portfolios[meta_asset_name] = config
        return self

    def leaf_assets(self) -> list[str]:
        """Return the names of all real (leaf) assets in this hierarchy.

        For a nested ``MultLayerPortfolio``, the root's ``assets`` dict
        contains virtual meta-asset names that do not correspond to columns
        in the returns DataFrame ``R``.  This method recursively resolves
        every sub-portfolio to its actual leaf assets so that ``R`` can be
        subset correctly at any nesting depth.
        """
        leaves: list[str] = []
        for meta_asset, config in self.sub_portfolios.items():
            sub = config.portfolio if isinstance(config, SubPortfolioConfig) else config
            if isinstance(sub, MultLayerPortfolio):
                # Nested MultLayerPortfolio — recurse.
                leaves.extend(sub.leaf_assets())
            else:
                # Plain Portfolio — its assets are the real leaf assets.
                leaves.extend(sub.assets.keys())
        # Append any root assets that are NOT backed by a sub-portfolio
        # (i.e. real assets at the root level).
        for asset in self.root.assets:
            if asset not in self.sub_portfolios:
                leaves.append(asset)
        return leaves

    def clear_objectives(self):
        self.root.clear_objectives()
        for config in self.sub_portfolios.values():
            sub = config.portfolio if isinstance(config, SubPortfolioConfig) else config
            sub.clear_objectives()
        return self

    def copy(self):
        import copy

        return copy.deepcopy(self)

    def __repr__(self):
        return f"MultLayerPortfolio(root={self.root.name}, sub={list(self.sub_portfolios.keys())})"


def clean_weights(
    weights: pd.Series | np.ndarray | dict[str, float],
    cutoff: float = 1e-4,
    rounding: int | None = 5,
    renormalize: bool = False,
) -> pd.Series | np.ndarray | dict[str, float]:
    """Zero out tiny weights below ``cutoff`` and optionally round or renormalize.

    Value-semantic: never mutates *weights*, and returns the same container type.
    Defaults to ``renormalize=False`` so tight box upper bounds are not violated.
    """
    if isinstance(weights, pd.Series):
        vals = weights.to_numpy(dtype=float, copy=True)
    elif isinstance(weights, dict):
        keys = list(weights.keys())
        vals = np.array([float(weights[k]) for k in keys], dtype=float)
    else:
        vals = np.asarray(weights, dtype=float).copy()

    orig_sum = float(np.sum(vals))
    vals[np.abs(vals) < cutoff] = 0.0

    if renormalize:
        new_sum = float(np.sum(vals))
        if abs(new_sum) > 1e-12 and abs(orig_sum) > 1e-12:
            vals = vals * (orig_sum / new_sum)

    if rounding is not None:
        vals = np.round(vals, rounding)
        vals[vals == 0.0] = 0.0

    if isinstance(weights, pd.Series):
        return pd.Series(vals, index=weights.index, name=weights.name)
    if isinstance(weights, dict):
        return {k: float(v) for k, v in zip(keys, vals)}
    return vals


def check_constraints(
    weights: pd.Series | np.ndarray | dict[str, float],
    portfolio: Portfolio,
    R: pd.DataFrame | np.ndarray | None = None,
    moments: dict[str, Any] | None = None,
    tol: float = 1e-6,
) -> dict[str, Any]:
    """Verify whether *weights* satisfy all enabled constraints on *portfolio*."""
    asset_names = list(portfolio.assets.keys())
    n = len(asset_names)
    if isinstance(weights, pd.Series):
        w = weights.reindex(asset_names).to_numpy(dtype=float)
    elif isinstance(weights, dict):
        w = np.array([float(weights.get(a, 0.0)) for a in asset_names], dtype=float)
    else:
        w = np.asarray(weights, dtype=float).ravel()

    if w.shape != (n,):
        raise ValueError(f"Expected {n} weights, got shape {w.shape}.")

    c = portfolio.get_constraints()
    violations: list[str] = []
    max_violation = 0.0

    def _record(gap: float, msg: str) -> None:
        nonlocal max_violation
        if gap > tol:
            violations.append(msg)
            max_violation = max(max_violation, float(gap))

    w_sum = float(np.sum(w))
    if np.isfinite(c["min_sum"]):
        _record(c["min_sum"] - w_sum, f"weight_sum {w_sum:.6f} < min_sum {c['min_sum']:.6f}")
    if np.isfinite(c["max_sum"]):
        _record(w_sum - c["max_sum"], f"weight_sum {w_sum:.6f} > max_sum {c['max_sum']:.6f}")

    lb = c["min"].to_numpy(dtype=float)
    ub = c["max"].to_numpy(dtype=float)
    has_pos_limit = any(
        c.get(k) is not None
        for k in ("max_pos", "min_pos", "max_pos_long", "max_pos_short", "min_weight")
    )
    for i, name in enumerate(asset_names):
        if has_pos_limit and abs(w[i]) <= tol:
            continue
        _record(lb[i] - w[i], f"box min violated for {name}: {w[i]:.6f} < {lb[i]:.6f}")
        _record(w[i] - ub[i], f"box max violated for {name}: {w[i]:.6f} > {ub[i]:.6f}")

    if c.get("groups") is not None:
        group_min = c.get("group_min")
        group_max = c.get("group_max")
        for idx, grp in enumerate(c["groups"]):
            indices = [asset_names.index(g) if isinstance(g, str) else int(g) for g in grp]
            gsum = float(np.sum(w[indices]))
            if group_min is not None:
                _record(group_min[idx] - gsum, f"group[{idx}] sum {gsum:.6f} < {group_min[idx]:.6f}")
            if group_max is not None:
                _record(gsum - group_max[idx], f"group[{idx}] sum {gsum:.6f} > {group_max[idx]:.6f}")

    if c.get("leverage") is not None:
        lev = float(np.sum(np.abs(w)))
        _record(lev - float(c["leverage"]), f"leverage {lev:.6f} > {c['leverage']:.6f}")

    if c.get("div_target") is not None:
        div = 1.0 - float(np.sum(w**2))
        _record(float(c["div_target"]) - div, f"diversification {div:.6f} < {c['div_target']:.6f}")

    if c.get("turnover_target") is not None and c.get("weight_initial") is not None:
        to = float(np.sum(np.abs(w - np.asarray(c["weight_initial"], dtype=float))))
        _record(to - float(c["turnover_target"]), f"turnover {to:.6f} > {c['turnover_target']:.6f}")

    if c.get("B") is not None:
        exp = np.asarray(c["B"], dtype=float).T @ w
        low = np.asarray(c["lower"], dtype=float)
        high = np.asarray(c["upper"], dtype=float)
        for k in range(len(exp)):
            _record(low[k] - exp[k], f"factor[{k}] exposure {exp[k]:.6f} < {low[k]:.6f}")
            _record(exp[k] - high[k], f"factor[{k}] exposure {exp[k]:.6f} > {high[k]:.6f}")

    for idx, (A, b) in enumerate(zip(c.get("linear_A", []), c.get("linear_b", []))):
        diff = np.atleast_1d(np.asarray(A, dtype=float) @ w - np.asarray(b, dtype=float))
        gap = float(np.max(diff))
        _record(gap, f"linear_A[{idx}] violated by {gap:.6f}")

    for idx, (A_eq, b_eq) in enumerate(zip(c.get("linear_A_eq", []), c.get("linear_b_eq", []))):
        diff = np.atleast_1d(np.abs(np.asarray(A_eq, dtype=float) @ w - np.asarray(b_eq, dtype=float)))
        gap = float(np.max(diff))
        _record(gap, f"linear_A_eq[{idx}] violated by {gap:.6f}")

    active_mask = np.abs(w) > tol
    long_mask = w > tol
    short_mask = w < -tol
    n_pos = int(np.sum(active_mask))
    n_long = int(np.sum(long_mask))
    n_short = int(np.sum(short_mask))
    if c.get("max_pos") is not None and n_pos > int(c["max_pos"]):
        _record(float(n_pos - int(c["max_pos"])), f"n_positions {n_pos} > max_pos {int(c['max_pos'])}")
    if c.get("min_pos") is not None and n_pos < int(c["min_pos"]):
        _record(float(int(c["min_pos"]) - n_pos), f"n_positions {n_pos} < min_pos {int(c['min_pos'])}")
    if c.get("max_pos_long") is not None and n_long > int(c["max_pos_long"]):
        _record(float(n_long - int(c["max_pos_long"])), f"n_long {n_long} > max_pos_long {int(c['max_pos_long'])}")
    if c.get("max_pos_short") is not None and n_short > int(c["max_pos_short"]):
        _record(float(n_short - int(c["max_pos_short"])), f"n_short {n_short} > max_pos_short {int(c['max_pos_short'])}")
    if c.get("min_weight") is not None:
        mw = np.asarray(c["min_weight"], dtype=float)
        for i in np.where(active_mask)[0]:
            _record(mw[i] - abs(w[i]), f"min_weight violated for {asset_names[i]}: |{w[i]:.6f}| < {mw[i]:.6f}")

    ret_target = c.get("return_target", c.get("min_return"))
    if ret_target is not None:
        mu_vec: np.ndarray | None = None
        if moments is not None and "mu" in moments:
            mu_vec = np.asarray(moments["mu"], dtype=float).ravel()
        elif R is not None:
            R_arr = R[asset_names].to_numpy(dtype=float) if isinstance(R, pd.DataFrame) else np.asarray(R, dtype=float)
            mu_vec = np.mean(R_arr, axis=0)
        if mu_vec is not None:
            port_ret = float(mu_vec @ w)
            _record(float(ret_target) - port_ret, f"return {port_ret:.6f} < return_target {float(ret_target):.6f}")

    return {
        "feasible": len(violations) == 0,
        "violations": violations,
        "max_violation": max_violation,
    }
