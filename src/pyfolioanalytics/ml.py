from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import (
    cut_tree,
    fcluster,
    is_monotonic,
    leaves_list,
    linkage,
    to_tree,
)
from scipy.spatial.distance import squareform

from .codependence import get_codependence_matrix, get_distance_matrix
from .dbht import DBHTs
from .risk import MAD, UCI, CDaR, CVaR, EDaR, EVaR, semi_MAD

_SIGNED_CODEP = frozenset({"pearson", "spearman", "kendall", "gerber"})


def get_ivp(cov: np.ndarray) -> np.ndarray:
    """Inverse-Variance Portfolio (IVP) weights."""
    ivp = 1.0 / np.diag(cov)
    ivp /= ivp.sum()
    return ivp


def get_cluster_var(cov: np.ndarray, cluster_indices: list[int]) -> float:
    """Variance of a cluster based on IVP weights within the cluster."""
    cov_slice = cov[np.ix_(cluster_indices, cluster_indices)]
    w = get_ivp(cov_slice)
    return float(w.T @ cov_slice @ w)


def _eval_risk(
    R_vals: np.ndarray,
    cov: np.ndarray,
    w: np.ndarray,
    rm: str | Callable[[np.ndarray, np.ndarray], float] = "MV",
    p: float = 0.95,
) -> float:
    if not isinstance(rm, str):
        return max(float(rm(w, R_vals)), 1e-12)
    key = rm.upper()
    if key == "MV":
        return max(float(w.T @ cov @ w), 1e-12)
    if key in ("STDDEV", "VOL"):
        return max(float(np.sqrt(max(0.0, float(w.T @ cov @ w)))), 1e-12)
    if key == "MAD":
        return max(float(MAD(w, R_vals)), 1e-12)
    if key in ("SEMI_MAD", "SMAD"):
        return max(float(semi_MAD(w, R_vals)), 1e-12)
    if key in ("CVAR", "ES"):
        return max(float(CVaR(w, R_vals, p=p)), 1e-12)
    if key == "CDAR":
        return max(float(CDaR(w, R_vals, p=p)), 1e-12)
    if key == "EVAR":
        return max(float(EVaR(w, R_vals, p=p)), 1e-12)
    if key == "EDAR":
        return max(float(EDaR(w, R_vals, p=p)), 1e-12)
    if key == "UCI":
        return max(float(UCI(w, R_vals)), 1e-12)
    raise ValueError(f"Unsupported hierarchical risk measure: {rm}")


def _naive_risk_weights(
    R_sub: np.ndarray,
    cov_sub: np.ndarray,
    rm: str | Callable[[np.ndarray, np.ndarray], float] = "MV",
    p: float = 0.95,
) -> np.ndarray:
    """Inverse-risk (or equal) weights within a cluster, matching Riskfolio-Lib _naive_risk."""
    n = cov_sub.shape[0]
    if n == 1:
        return np.array([1.0])
    if isinstance(rm, str) and rm.lower() == "equal":
        return np.full(n, 1.0 / n)
    if isinstance(rm, str) and rm.upper() == "MV":
        return get_ivp(cov_sub)

    inv_risk = np.empty(n, dtype=float)
    for i in range(n):
        e_i = np.zeros(n, dtype=float)
        e_i[i] = 1.0
        r_i = _eval_risk(R_sub, cov_sub, e_i, rm=rm, p=p)
        inv_risk[i] = 1.0 / max(r_i, 1e-12)
    total = float(np.sum(inv_risk))
    return inv_risk / total if total > 0 else np.full(n, 1.0 / n)


def _compute_clustering(
    R: pd.DataFrame,
    default_linkage: str,
    default_leaf_order: bool,
    **kwargs: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Shared codependence, distance, and hierarchical linkage computation."""
    codep_method = kwargs.get("codependence", "pearson")
    dist_method = kwargs.get("distance", "standard")
    leaf_order = bool(kwargs.get("leaf_order", default_leaf_order))

    if codep_method == "custom" and "custom_matrix" in kwargs:
        corr = kwargs["custom_matrix"]
    else:
        codep_kwargs = {
            k: v
            for k, v in kwargs.items()
            if k not in ("codependence", "distance", "method")
        }
        corr = get_codependence_matrix(R, method=codep_method, **codep_kwargs)

    if dist_method == "custom" and "custom_distance" in kwargs:
        dist = kwargs["custom_distance"]
    else:
        dist_kwargs = {
            k: v
            for k, v in kwargs.items()
            if k not in ("codependence", "distance", "method")
        }
        dist = get_distance_matrix(corr, method=dist_method, **dist_kwargs)

    clustering = kwargs.get("clustering", "linkage")
    if clustering == "DBHT":
        S = (1.0 - dist**2) if codep_method in _SIGNED_CODEP else corr
        res = DBHTs(dist, S, leaf_order=leaf_order)
        return dist, res[5], res[0].flatten() + 1

    method = kwargs.get("linkage_method", default_linkage)
    Z = linkage(
        squareform(dist, checks=False), method=method, optimal_ordering=leaf_order
    )
    return dist, Z, None


def _two_diff_optimal_k(
    dist: np.ndarray, Z: np.ndarray, max_k: int = 10
) -> int:
    """Optimal cluster count via Two-Difference Gap Statistic (Riskfolio-Lib parity)."""
    n = dist.shape[0]
    if n <= 2:
        return n

    monotonic = bool(is_monotonic(Z))
    raw_levels = cut_tree(Z)
    # Reverse column order so column 0 corresponds to 1 cluster, up to n clusters
    cluster_lvls = pd.DataFrame(raw_levels[:, ::-1])
    if not monotonic:
        for col in cluster_lvls.columns:
            _, inv = np.unique(cluster_lvls[col], return_inverse=True)
            cluster_lvls[col] = inv
    cluster_lvls = cluster_lvls.T.drop_duplicates().T
    level_cols = cluster_lvls.columns.tolist()
    cluster_k = [int(cluster_lvls[c].nunique()) for c in level_cols]

    k_limit = min(max_k, int(np.sqrt(n))) + 2
    w_list: list[float] = []
    valid_ks: list[int] = []
    for k, col in zip(cluster_k, level_cols):
        if k == 1:
            w_list.append(-np.inf)
            valid_ks.append(k)
        elif k > k_limit:
            break
        else:
            labels = cluster_lvls[col].to_numpy()
            d_sum = 0.0
            for cid in np.unique(labels):
                idx = np.where(labels == cid)[0]
                if len(idx) > 1:
                    sub_pdist = squareform(dist[np.ix_(idx, idx)], checks=False)
                    if len(sub_pdist) > 0:
                        d_sum += float(np.nan_to_num(sub_pdist.std()))
            w_list.append(d_sum)
            valid_ks.append(k)

    w_ser = pd.Series(w_list, dtype=float)
    gaps = w_ser.shift(-2) + w_ser - 2.0 * w_ser.shift(-1)
    finite_gaps = gaps.replace([np.inf, -np.inf], np.nan).dropna()
    if finite_gaps.empty:
        return min(max(2, int(np.sqrt(n))), n)
    best_pos = int(np.argmax(finite_gaps.to_numpy(dtype=float)))
    best_idx = int(finite_gaps.index.to_numpy()[best_pos])
    return max(2, min(valid_ks[best_idx], n))


def get_recursive_bisection(
    cov: np.ndarray,
    sort_indices: list[int],
    method: str = "HRP",
    R_vals: np.ndarray | None = None,
    rm: str | Callable[[np.ndarray, np.ndarray], float] = "MV",
    p: float = 0.95,
) -> pd.Series:
    """Recursive bisection to allocate weights along quasi-diagonalized leaf order."""
    w = pd.Series(1.0, index=range(len(sort_indices)))
    items = [sort_indices]

    while len(items) > 0:
        items = [i for i in items if len(i) > 1]
        if not items:
            break
        curr_items = items.pop(0)
        mid = len(curr_items) // 2
        left_items = curr_items[:mid]
        right_items = curr_items[mid:]

        if R_vals is not None and not (isinstance(rm, str) and rm.upper() == "MV"):
            cov_l = cov[np.ix_(left_items, left_items)]
            cov_r = cov[np.ix_(right_items, right_items)]
            R_l = R_vals[:, left_items]
            R_r = R_vals[:, right_items]
            wl = _naive_risk_weights(R_l, cov_l, rm=rm, p=p)
            wr = _naive_risk_weights(R_r, cov_r, rm=rm, p=p)
            v_left = _eval_risk(R_l, cov_l, wl, rm=rm, p=p)
            v_right = _eval_risk(R_r, cov_r, wr, rm=rm, p=p)
        else:
            v_left = get_cluster_var(cov, left_items)
            v_right = get_cluster_var(cov, right_items)

        if method == "HRP":
            alpha = 1.0 - v_left / (v_left + v_right)
        elif method == "HERC":
            std_l = np.sqrt(v_left)
            std_r = np.sqrt(v_right)
            alpha = 1.0 - std_l / (std_l + std_r)
        else:
            alpha = 0.5

        w.loc[left_items] *= alpha
        w.loc[right_items] *= 1.0 - alpha

        items.append(left_items)
        items.append(right_items)
    return w


def hrp_optimization(R: pd.DataFrame, **kwargs) -> pd.Series:
    """Hierarchical Risk Parity (López de Prado, 2016)."""
    asset_names = R.columns.tolist()
    cov = R.cov().values
    rm = kwargs.get("rm", "MV")
    p = float(kwargs.get("p", 0.95))

    _, Z, _ = _compute_clustering(
        R, default_linkage="single", default_leaf_order=False, **kwargs
    )
    sort_indices = leaves_list(Z).tolist()
    weights = get_recursive_bisection(
        cov, sort_indices, method="HRP", R_vals=R.values, rm=rm, p=p
    )
    return pd.Series([weights.loc[i] for i in range(len(asset_names))], index=asset_names)


def herc_optimization(R: pd.DataFrame, **kwargs) -> pd.Series:
    """Hierarchical Equal Risk Contribution (Raffinot, 2018; Riskfolio-Lib parity).

    Selects optimal cluster count *k* via the Two-Difference Gap Statistic
    (unless ``n_clusters`` / ``max_clusters`` is given), traverses the top
    ``k - 1`` dendrogram splits to allocate inter-cluster risk parity weights,
    and applies inverse-risk weights inside each cluster.
    """
    asset_names = R.columns.tolist()
    n = len(asset_names)
    cov = R.cov().values
    R_vals = R.values
    rm = kwargs.get("rm", "MV")
    p = float(kwargs.get("p", 0.95))
    max_k = int(kwargs.get("max_k", 10))

    dist, Z, dbht_clusters = _compute_clustering(
        R, default_linkage="ward", default_leaf_order=True, **kwargs
    )

    k = kwargs.get("n_clusters", kwargs.get("max_clusters"))
    if k is None:
        if dbht_clusters is not None:
            k = int(len(np.unique(dbht_clusters)))
        else:
            k = _two_diff_optimal_k(dist, Z, max_k=max_k)
    k = max(1, min(int(k), n))

    # Build dendrogram nodes sorted top-down by (merge distance, node id) descending
    _, raw_nodes = to_tree(Z, rd=True)
    nodes = sorted(raw_nodes, key=lambda nd: (nd.dist, nd.id), reverse=True)

    # Use cut_tree consistently for both inter-cluster risk and intra-cluster weights
    # so tied linkage distances never desynchronize the top k - 1 splits from cluster membership.
    cut_labels = cut_tree(Z, n_clusters=k).flatten()
    clusters: dict[int, list[int]] = {}
    for idx, cid in enumerate(cut_labels):
        clusters.setdefault(int(cid), []).append(idx)

    weights = np.ones(n, dtype=float)

    # Top k - 1 splits of the dendrogram allocate inter-cluster weights
    for node in nodes[: max(0, k - 1)]:
        if node.is_leaf():
            continue
        left_node = node.get_left()
        right_node = node.get_right()
        if left_node is None or right_node is None:
            continue
        left = left_node.pre_order()
        right = right_node.pre_order()
        left_set = set(left)
        right_set = set(right)

        if isinstance(rm, str) and rm.lower() == "equal":
            alpha = 0.5
        else:
            left_risk = 0.0
            right_risk = 0.0
            for c_idx in clusters.values():
                c_set = set(c_idx)
                if c_set.issubset(left_set):
                    c_cov = cov[np.ix_(c_idx, c_idx)]
                    c_R = R_vals[:, c_idx]
                    c_w = _naive_risk_weights(c_R, c_cov, rm=rm, p=p)
                    left_risk += _eval_risk(c_R, c_cov, c_w, rm=rm, p=p)
                elif c_set.issubset(right_set):
                    c_cov = cov[np.ix_(c_idx, c_idx)]
                    c_R = R_vals[:, c_idx]
                    c_w = _naive_risk_weights(c_R, c_cov, rm=rm, p=p)
                    right_risk += _eval_risk(c_R, c_cov, c_w, rm=rm, p=p)
            denom = left_risk + right_risk
            alpha = 1.0 - left_risk / denom if denom > 0 else 0.5

        weights[left] *= alpha
        weights[right] *= 1.0 - alpha

    # Intra-cluster naive inverse-risk allocation
    for c_idx in clusters.values():
        c_cov = cov[np.ix_(c_idx, c_idx)]
        c_R = R_vals[:, c_idx]
        c_w = _naive_risk_weights(c_R, c_cov, rm=rm, p=p)
        weights[c_idx] *= c_w

    total = float(np.sum(weights))
    if total > 0:
        weights /= total
    return pd.Series(weights, index=asset_names)


def nco_optimization(R: pd.DataFrame, **kwargs) -> pd.Series:
    """Nested Clustered Optimization (López de Prado, 2019)."""
    from .convex_solvers import ConvexOptimizer

    asset_names = R.columns.tolist()
    n = len(asset_names)
    max_k = int(kwargs.get("max_k", 10))

    dist, Z, dbht_clusters = _compute_clustering(
        R, default_linkage="ward", default_leaf_order=True, **kwargs
    )

    if dbht_clusters is not None:
        clusters = dbht_clusters
    else:
        max_clusters = kwargs.get("max_clusters")
        if max_clusters is None:
            max_clusters = _two_diff_optimal_k(dist, Z, max_k=max_k)
        max_clusters = max(1, min(int(max_clusters), n))
        clusters = fcluster(Z, max_clusters, criterion="maxclust")

    cluster_ids = np.unique(clusters)
    w_intra = pd.Series(0.0, index=asset_names)

    # Intra-cluster optimization
    for cid in cluster_ids:
        c_assets = [asset_names[i] for i, v in enumerate(clusters) if v == cid]
        R_c = R[c_assets]
        mu_c = R_c.mean().values.reshape(-1, 1)
        sigma_c = R_c.cov().values

        opt = ConvexOptimizer(
            {"mu": mu_c, "sigma": sigma_c},
            {
                "min_sum": 1.0,
                "max_sum": 1.0,
                "min": pd.Series(0.0, index=c_assets),
                "max": pd.Series(1.0, index=c_assets),
            },
            [],
        )
        res = opt.solve()
        if res["weights"] is not None:
            w_intra[c_assets] = res["weights"]

    # Inter-cluster optimization
    R_inter = pd.DataFrame(index=R.index)
    for cid in cluster_ids:
        c_assets = [asset_names[i] for i, v in enumerate(clusters) if v == cid]
        R_inter[f"cluster_{cid}"] = R[c_assets] @ w_intra[c_assets].values

    mu_inter = R_inter.mean().values.reshape(-1, 1)
    sigma_inter = R_inter.cov().values

    opt_inter = ConvexOptimizer(
        {"mu": mu_inter, "sigma": sigma_inter},
        {
            "min_sum": 1.0,
            "max_sum": 1.0,
            "min": pd.Series(0.0, index=R_inter.columns),
            "max": pd.Series(1.0, index=R_inter.columns),
        },
        [],
    )
    res_inter = opt_inter.solve()

    w_inter = res_inter["weights"]
    final_w = pd.Series(0.0, index=asset_names)
    for i, cid in enumerate(cluster_ids):
        c_assets = [asset_names[j] for j, v in enumerate(clusters) if v == cid]
        final_w[c_assets] = w_intra[c_assets] * w_inter[i]

    return final_w
