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
from .moments import fix_nonpositive_semidefinite
from .risk import (
    MAD,
    UCI,
    CDaR,
    CVaR,
    EDaR,
    EVaR,
    average_drawdown,
    max_drawdown,
    semi_MAD,
    worst_realization,
)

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
    if key in ("WR", "WORSTREALIZATION"):
        return max(float(worst_realization(w, R_vals)), 1e-12)
    if key in ("MDD", "MAXDRAWDOWN"):
        return max(float(max_drawdown(w, R_vals)), 1e-12)
    if key in ("ADD", "AVERAGEDRAWDOWN"):
        return max(float(average_drawdown(w, R_vals)), 1e-12)
    raise ValueError(f"Unsupported hierarchical risk measure: {rm}")


def _resolve_weight_bounds(
    asset_names: list[str],
    min_weights: float | np.ndarray | pd.Series | dict[str, float] | None,
    max_weights: float | np.ndarray | pd.Series | dict[str, float] | None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Resolve optional hierarchical box bounds into validated long-only arrays."""
    if min_weights is None and max_weights is None:
        return None
    n = len(asset_names)

    def _to_vec(
        val: float | np.ndarray | pd.Series | dict[str, float] | None, default: float
    ) -> np.ndarray:
        if val is None:
            return np.full(n, default, dtype=float)
        if isinstance(val, (int, float)):
            return np.full(n, float(val), dtype=float)
        if isinstance(val, pd.Series):
            return val.reindex(asset_names, fill_value=default).to_numpy(dtype=float)
        if isinstance(val, dict):
            return np.array([float(val.get(a, default)) for a in asset_names], dtype=float)
        arr = np.asarray(val, dtype=float).ravel()
        if arr.shape != (n,):
            raise ValueError(f"Weight bound array must have length {n}, got {arr.shape}.")
        return arr

    lb = np.maximum(0.0, _to_vec(min_weights, 0.0))
    ub = np.minimum(1.0, _to_vec(max_weights, 1.0))

    if np.any(lb > ub + 1e-12):
        raise ValueError("All max_weights must be >= min_weights.")
    if float(np.sum(lb)) > 1.0 + 1e-9:
        raise ValueError("Sum of min_weights must be <= 1.")
    if float(np.sum(ub)) < 1.0 - 1e-9:
        raise ValueError("Sum of max_weights must be >= 1.")
    return lb, ub


def _apply_weight_bounds(
    weights: np.ndarray, lb: np.ndarray, ub: np.ndarray, max_iter: int = 100
) -> np.ndarray:
    """Iterative proportional clipping matching Riskfolio-Lib HCPortfolio Step-4."""
    w = np.asarray(weights, dtype=float).copy()
    for _ in range(max_iter):
        if (
            np.all(w >= lb - 1e-12)
            and np.all(w <= ub + 1e-12)
            and abs(float(np.sum(w)) - 1.0) <= 1e-12
        ):
            break
        w_orig = w.copy()
        w = np.clip(w, lb, ub)
        delta = float(np.sum(w_orig) - np.sum(w))
        if abs(delta) <= 1e-15:
            break
        free = (w < ub - 1e-12) & (w > lb + 1e-12)
        if not np.any(free):
            free = (w < ub - 1e-12) if delta > 0 else (w > lb + 1e-12)
        if not np.any(free):
            break
        free_sum = float(np.sum(w[free]))
        if free_sum > 1e-15:
            w[free] += delta * (w[free] / free_sum)
        else:
            w[free] += delta / int(np.sum(free))
    return np.clip(w, lb, ub)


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


def hrp_optimization(
    R: pd.DataFrame,
    min_weights: float | np.ndarray | pd.Series | dict[str, float] | None = None,
    max_weights: float | np.ndarray | pd.Series | dict[str, float] | None = None,
    **kwargs,
) -> pd.Series:
    """Hierarchical Risk Parity (López de Prado, 2016)."""
    asset_names = R.columns.tolist()
    bounds = _resolve_weight_bounds(asset_names, min_weights, max_weights)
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
    w_arr = np.array([weights.loc[i] for i in range(len(asset_names))], dtype=float)
    if bounds is not None:
        w_arr = _apply_weight_bounds(w_arr, bounds[0], bounds[1])
    return pd.Series(w_arr, index=asset_names)


def herc_optimization(
    R: pd.DataFrame,
    min_weights: float | np.ndarray | pd.Series | dict[str, float] | None = None,
    max_weights: float | np.ndarray | pd.Series | dict[str, float] | None = None,
    **kwargs,
) -> pd.Series:
    """Hierarchical Equal Risk Contribution (Raffinot, 2018; Riskfolio-Lib parity).

    Selects optimal cluster count *k* via the Two-Difference Gap Statistic
    (unless ``n_clusters`` / ``max_clusters`` is given), traverses the top
    ``k - 1`` dendrogram splits to allocate inter-cluster risk parity weights,
    and applies inverse-risk weights inside each cluster.
    """
    asset_names = R.columns.tolist()
    bounds = _resolve_weight_bounds(asset_names, min_weights, max_weights)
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
    if bounds is not None:
        weights = _apply_weight_bounds(weights, bounds[0], bounds[1])
    return pd.Series(weights, index=asset_names)


def _symmetric_step_up_matrix(n1: int, n2: int) -> np.ndarray:
    """Symmetric step-up matrix M_{n1, n2} with unit row sums for |n1 - n2| <= 1."""
    if abs(n1 - n2) > 1:
        raise ValueError(f"Bisection halves must satisfy |n1 - n2| <= 1, got ({n1}, {n2}).")
    if n1 == n2:
        return np.eye(n1, dtype=float)
    if n1 < n2:
        return _symmetric_step_up_matrix(n2, n1).T * (n1 / n2)

    m = np.zeros((n1, n2), dtype=float)
    row = np.full(n2, 1.0 / n2, dtype=float)
    eye = np.eye(n2, dtype=float)
    for i in range(n1):
        m[:i, :] += eye[:i, :] / n1
        m[i, :] += row / n1
        m[i + 1 :, :] += eye[i:, :] / n1
    return m


def _schur_augment(
    A: np.ndarray, B: np.ndarray, C: np.ndarray, gamma: float
) -> np.ndarray:
    """Cotton (2024) pseudo-Schur covariance block augmentation."""
    if gamma == 0.0 or A.shape[0] <= 1 or C.shape[0] <= 1:
        return A.copy()
    a_aug = A - gamma * (B @ np.linalg.solve(C, B.T))
    m_mat = _symmetric_step_up_matrix(A.shape[0], C.shape[0])
    r_mat = np.eye(A.shape[0], dtype=float) - gamma * (B @ np.linalg.solve(C.T, m_mat.T))
    sigma_hat = np.linalg.solve(r_mat, a_aug)
    return 0.5 * (sigma_hat + sigma_hat.T)


def _is_posdef(mat: np.ndarray) -> bool:
    try:
        np.linalg.cholesky(mat)
        return True
    except np.linalg.LinAlgError:
        return False


def _sca_weights_fixed_gamma(
    cov: np.ndarray,
    sort_indices: list[int],
    gamma: float,
    repair_psd: bool = True,
) -> np.ndarray | None:
    """Run Schur Complementary Allocation recursion at a fixed ``gamma``."""
    sigma = np.asarray(cov, dtype=float).copy()
    n = sigma.shape[0]
    w = np.ones(n, dtype=float)
    items: list[list[int]] = [list(sort_indices)]

    while items:
        next_items: list[list[int]] = []
        for group in items:
            if len(group) > 1:
                mid = len(group) // 2
                next_items.append(group[:mid])
                next_items.append(group[mid:])
        items = next_items
        if not items:
            break

        for idx in range(0, len(items), 2):
            lc = items[idx]
            rc = items[idx + 1]
            A = sigma[np.ix_(lc, lc)].copy()
            C = sigma[np.ix_(rc, rc)].copy()
            if len(lc) <= 1 or gamma == 0.0:
                A_aug = A
                C_aug = C
            else:
                B = sigma[np.ix_(lc, rc)].copy()
                try:
                    A_aug = _schur_augment(A, B, C, gamma)
                    C_aug = _schur_augment(C, B.T, A, gamma)
                except np.linalg.LinAlgError:
                    return None

            if not _is_posdef(A_aug) or not _is_posdef(C_aug):
                if not repair_psd:
                    return None
                A_aug = np.asarray(fix_nonpositive_semidefinite(A_aug), dtype=float)
                C_aug = np.asarray(fix_nonpositive_semidefinite(C_aug), dtype=float)
                if not _is_posdef(A_aug):
                    A_aug = A_aug + 1e-12 * np.eye(A_aug.shape[0])
                if not _is_posdef(C_aug):
                    C_aug = C_aug + 1e-12 * np.eye(C_aug.shape[0])

            sigma[np.ix_(lc, lc)] = A_aug
            sigma[np.ix_(rc, rc)] = C_aug

            wl = get_ivp(A_aug)
            wr = get_ivp(C_aug)
            v_left = max(float(wl @ A_aug @ wl), 1e-16)
            v_right = max(float(wr @ C_aug @ wr), 1e-16)
            alpha = 1.0 - v_left / (v_left + v_right)

            w[lc] *= alpha
            w[rc] *= 1.0 - alpha

    total = float(np.sum(w))
    return w / total if total > 0 else w


def sca_optimization(
    R: pd.DataFrame,
    gamma: float = 0.5,
    keep_monotonic: bool = True,
    min_weights: float | np.ndarray | pd.Series | dict[str, float] | None = None,
    max_weights: float | np.ndarray | pd.Series | dict[str, float] | None = None,
    **kwargs,
) -> pd.Series:
    """Schur Complementary Allocation (Cotton, 2024; PortfolioOptimisers.jl parity).

    Interpolates from HRP (``gamma = 0``) toward lower-variance allocations as
    ``gamma`` increases toward ``1``. When ``keep_monotonic=True`` (default),
    caps ``gamma`` at the first variance turning point so that
    ``var(SCA) <= var(HRP)`` even on ill-conditioned sample covariances.
    """
    if not 0.0 <= float(gamma) <= 1.0:
        raise ValueError(f"gamma must be in [0, 1], got {gamma}.")
    gamma = float(gamma)

    asset_names = R.columns.tolist()
    bounds = _resolve_weight_bounds(asset_names, min_weights, max_weights)
    cov = np.asarray(kwargs.get("cov", R.cov().values), dtype=float)

    if "sort_indices" in kwargs and kwargs["sort_indices"] is not None:
        sort_indices = [int(i) for i in kwargs["sort_indices"]]
    else:
        _, Z, _ = _compute_clustering(
            R, default_linkage="ward", default_leaf_order=True, **kwargs
        )
        sort_indices = leaves_list(Z).tolist()

    def _eval_gamma(g: float, repair: bool) -> tuple[np.ndarray | None, float]:
        w_try = _sca_weights_fixed_gamma(cov, sort_indices, g, repair_psd=repair)
        if w_try is None:
            return None, float("inf")
        return w_try, float(w_try @ cov @ w_try)

    if gamma == 0.0 or not keep_monotonic:
        w_arr = _sca_weights_fixed_gamma(cov, sort_indices, gamma, repair_psd=True)
        if w_arr is None:
            w_arr = _sca_weights_fixed_gamma(cov, sort_indices, 0.0, repair_psd=True)
            assert w_arr is not None
    else:
        tol = float(kwargs.get("tol", 1e-4))
        n_grid = int(kwargs.get("n_grid", 10))
        grid = np.linspace(0.0, gamma, max(2, n_grid))

        def _bisect_turning_point(low: float, high: float) -> np.ndarray:
            best_w, _ = _eval_gamma(low, repair=False)
            if best_w is None:
                best_w, _ = _eval_gamma(0.0, repair=True)
                assert best_w is not None
            max_steps = max(1, int(np.ceil(np.log2(max(high - low, tol) / tol) * 2 + 1)))
            for _ in range(max_steps):
                if high - low <= tol:
                    break
                mid = 0.5 * (low + high)
                w_m, v_m = _eval_gamma(mid, repair=False)
                probe = max(0.0, mid - tol)
                _, v_p = _eval_gamma(probe, repair=False)
                if w_m is not None and v_m <= v_p:
                    low = mid
                    best_w = w_m
                else:
                    high = mid
            return best_w

        w_prev, v_prev = _eval_gamma(float(grid[0]), repair=False)
        if w_prev is None:
            w_prev, v_prev = _eval_gamma(0.0, repair=True)
            assert w_prev is not None
        w_arr = w_prev
        turned = False
        for i in range(1, len(grid)):
            w_cur, v_cur = _eval_gamma(float(grid[i]), repair=False)
            if w_cur is None or v_cur >= v_prev:
                bracket_low = float(grid[max(0, i - 2)])
                bracket_high = float(grid[i])
                w_arr = _bisect_turning_point(bracket_low, bracket_high)
                turned = True
                break
            w_prev, v_prev = w_cur, v_cur
            w_arr = w_cur

        if not turned:
            probe = max(0.0, gamma - tol)
            _, v_probe = _eval_gamma(probe, repair=False)
            if v_prev > v_probe:
                w_arr = _bisect_turning_point(float(grid[-2]), gamma)

    if bounds is not None:
        w_arr = _apply_weight_bounds(w_arr, bounds[0], bounds[1])
    return pd.Series(w_arr, index=asset_names)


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
