"""Frozen E16 observed-target reconstruction and portable inference.

No project-data loading, query truth, validation selection or launch occurs here.
Public predictions are unclipped raw beta values.
"""
from __future__ import annotations

import hashlib
import json
import time
import warnings

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from sklearn.linear_model import ElasticNet
from threadpoolctl import threadpool_limits

PLAN_SHA = "d9fa3e8633430ac9b0da8444dd1cc0be5b5e591ecbac9692f28c569e39631043"
METHODS = ("real", "rew0", "rew1", "dense", "enet", "pca", "mean")
SELECTABLE_METHODS = METHODS[:-1]
RIDGE_GRID = np.asarray([.001, .03, 1., 30., 300.], dtype=np.float64)
EN_FRACTIONS = np.asarray([.9, .5, .1, .01], dtype=np.float64)
PCA_TAUS = np.asarray([0., .01, .1, 1.], dtype=np.float64)
RANK, NEIGHBORS, THREADS = 16, 16, 4
SD_FLOOR, RHO = 1e-6, .5
CERT_COLUMNS = ("data_loss", "penalty", "objective", "kkt_inf", "intercept_gradient_abs",
                "dual_gap", "n_iter", "nonzero_count")


def array_hash(value):
    """Hash dtype, shape and C bytes without modifying missing-value payloads."""
    value = np.ascontiguousarray(value)
    h = hashlib.sha256()
    h.update(json.dumps([list(value.shape), value.dtype.str], separators=(",", ":")).encode())
    h.update(value.tobytes())
    return h.hexdigest()


def finite(value, label):
    """Reject nonfinite derived numeric values."""
    if not np.isfinite(value).all():
        raise FloatingPointError("nonfinite " + label)
    return value


def raw_beta(value, label):
    """Copy original float32 beta entries, preserving NaNs as missing."""
    value = np.asarray(value)
    if value.dtype != np.float32 or value.ndim != 2 or min(value.shape) < 1:
        raise ValueError("invalid " + label)
    observed = value[np.isfinite(value)]
    if np.isinf(value).any() or ((observed < 0.) | (observed > 1.)).any():
        raise ValueError("invalid observed beta in " + label)
    return np.array(value, order="C", copy=True)


def indices(value, size, label, upper=None):
    """Validate unique nonnegative int64 identities or positions."""
    value = np.asarray(value)
    if value.dtype != np.int64 or value.shape != (size,) or (value < 0).any() or len(np.unique(value)) != size:
        raise ValueError("invalid " + label)
    if upper is not None and (value >= upper).any():
        raise ValueError("out-of-range " + label)
    return value.copy()


def freeze(arrays):
    """Prevent exported numerical state from accidental mutation."""
    for value in arrays.values():
        value.setflags(write=False)


def observed_moments(values):
    """Use original observed fitting entries and detect constants before sums."""
    values = np.asarray(values, dtype=np.float64)
    mean, sd = np.empty(values.shape[1]), np.empty(values.shape[1])
    count = np.empty(values.shape[1], dtype=np.int64)
    constant = np.empty(values.shape[1], dtype=np.uint8)
    for j in range(values.shape[1]):
        column = np.ascontiguousarray(values[np.isfinite(values[:, j]), j])
        if len(column) == 0:
            raise ValueError("fitting column has no observed entry")
        count[j] = len(column)
        constant[j] = np.all(column == column[0])
        mean[j] = column[0] if constant[j] else np.mean(column, dtype=np.float64)
        sd[j] = 0. if constant[j] else np.sqrt(np.mean((column - mean[j]) ** 2, dtype=np.float64))
    finite(mean, "observed mean"); finite(sd, "observed SD")
    return mean, sd, constant, count


def center_columns(values):
    """Center finite fitting columns with robust exact-constant handling."""
    center, _, constant, _ = observed_moments(values)
    centered = np.ascontiguousarray(values - center)
    centered[:, constant.astype(bool)] = 0.
    return center, centered


def normalize(values, mean, scale):
    """Mean-fill only predictor entries, retaining a separate original mask."""
    values = np.asarray(values, dtype=np.float64)
    observed = np.isfinite(values)
    result = (np.where(observed, values, mean) - mean) / scale
    return finite(np.ascontiguousarray(result), "standardized predictor"), observed


def candidate_values(method):
    """Expose means first and the fixed numerical candidates in tie order."""
    if method in ("real", "rew0", "rew1", "dense"):
        return np.r_[-1., RIDGE_GRID]
    if method == "enet":
        return np.r_[-1., EN_FRACTIONS]
    if method == "pca":
        return np.r_[-1., PCA_TAUS]
    if method == "mean":
        return np.asarray([-1.])
    raise ValueError("unknown method")


def rewire(edges, width, seed):
    """Perform exactly ten simple degree-preserving swap attempts per edge."""
    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    current = edges.copy()
    pairs = set(map(tuple, current.tolist()))
    if len(pairs) != len(current):
        raise ValueError("duplicate graph edge")
    rng = np.random.Generator(np.random.PCG64(seed))
    accepted = 0
    for _ in range(10 * len(current)):
        i, j = rng.integers(0, len(current), size=2)
        if i == j:
            continue
        u, a = map(int, current[i]); v, b = map(int, current[j])
        if u == v or a == b or (u, b) in pairs or (v, a) in pairs:
            continue
        pairs.remove((u, a)); pairs.remove((v, b))
        pairs.add((u, b)); pairs.add((v, a))
        current[i, 1], current[j, 1] = b, a
        accepted += 1
    if len(current):
        current = current[np.lexsort((current[:, 1], current[:, 0]))]
    for axis in (0, 1):
        if not np.array_equal(np.bincount(edges[:, axis], minlength=width), np.bincount(current[:, axis], minlength=width)):
            raise AssertionError("rewire degree changed")
    overlap = len(set(map(tuple, edges.tolist())) & pairs)
    return current, {"attempts": 10 * len(edges), "accepted": accepted, "overlap_count": overlap,
                     "edge_count": len(edges), "unchanged": bool(np.array_equal(edges, current)), "seed": int(seed)}


def ridge_certificate(xc, yc, coefficient, lam):
    """Compute direct-residual objective and stationarity, independently of Gram."""
    residual = xc @ coefficient - yc
    gradient = xc.T @ residual / len(yc) + lam * coefficient
    kkt = float(np.max(np.abs(gradient))) if len(coefficient) else 0.
    intercept_gradient = abs(float(np.mean(residual, dtype=np.float64)))
    data = float(.5 * np.mean(residual * residual, dtype=np.float64))
    penalty = float(.5 * lam * np.sum(coefficient * coefficient, dtype=np.float64))
    result = np.asarray([data, penalty, data + penalty, kkt, intercept_gradient, 0., 0., np.count_nonzero(coefficient)])
    finite(result, "ridge certificate")
    if kkt > 1e-8 or intercept_gradient > 1e-10:
        raise FloatingPointError("ridge stationarity failed")
    return result


def en_certificate(xc, yc, coefficient, alpha, dual_gap, iterations):
    """Check the actual elastic-net residual subgradient and dual gap."""
    residual = xc @ coefficient - yc
    gradient = xc.T @ residual / len(yc) + alpha * (1. - RHO) * coefficient
    nonzero = coefficient != 0.
    violation = np.maximum(np.abs(gradient) - alpha * RHO, 0.)
    violation[nonzero] = np.abs(gradient[nonzero] + alpha * RHO * np.sign(coefficient[nonzero]))
    kkt = float(np.max(violation))
    intercept_gradient = abs(float(np.mean(residual, dtype=np.float64)))
    data = float(.5 * np.mean(residual * residual, dtype=np.float64))
    penalty = float(alpha * (RHO * np.sum(np.abs(coefficient)) + .5 * (1. - RHO) * np.sum(coefficient ** 2)))
    result = np.asarray([data, penalty, data + penalty, kkt, intercept_gradient, dual_gap, iterations, np.count_nonzero(nonzero)])
    finite(result, "ElasticNet certificate")
    upper = 1.01e-8 * float(np.mean(yc * yc, dtype=np.float64)) + 1e-12
    if kkt > 1e-6 or intercept_gradient > 1e-10 or dual_gap < -1e-12 or dual_gap > upper:
        raise FloatingPointError("ElasticNet convergence certificate failed")
    return result


def fit_reference(fit_beta_F_float32, screen_global_columns, fit_rows):
    """Fit observed normalization and one full-spectrum PCA using fitting rows only."""
    started = time.monotonic()
    raw = raw_beta(fit_beta_F_float32, "fitting F")
    n, width = raw.shape
    if min(n, width) < RANK:
        raise ValueError("PCA dimensions below16")
    global_columns = indices(screen_global_columns, width, "global CpG columns")
    rows = indices(fit_rows, n, "fitting rows")
    with threadpool_limits(limits=THREADS):
        mean, sd, constant, count = observed_moments(raw)
        small = (constant.astype(bool) | (sd < SD_FLOOR)).astype(np.uint8)
        scale = np.where(small, 1., sd)
        z, observed = normalize(raw, mean, scale)
        pca_center, centered = center_columns(z)
        _, singular, right = np.linalg.svd(centered, full_matrices=False)
        finite(singular, "PCA spectrum"); finite(right, "PCA right vectors")
        loadings = np.ascontiguousarray(right[:RANK].T)
        pivots = np.argmax(np.abs(loadings), axis=0).astype(np.int64)
        loadings *= np.where(loadings[pivots, np.arange(RANK)] < 0., -1., 1.)[None, :]
    arrays = {"ref__global_columns": global_columns, "ref__fit_rows": rows, "ref__mean": mean,
              "ref__sd": sd, "ref__scale": scale, "ref__constant": constant, "ref__small": small,
              "ref__observed_count": count, "ref__pca_center": pca_center, "ref__pca_loadings": loadings,
              "ref__pca_singular_values": singular, "ref__pca_sign_pivots": pivots}
    diagnostics = {"plan_sha256": PLAN_SHA, "n_fit": n, "n_features": width, "blas_threads": THREADS,
                   "raw_fit_sha256": array_hash(raw), "elapsed_seconds": time.monotonic() - started,
                   "constant_columns": int(constant.sum()), "small_columns": int(small.sum()),
                   "pca_orthogonality_error": float(np.max(np.abs(loadings.T @ loadings - np.eye(RANK)))),
                   "array_hashes": {k: array_hash(v) for k, v in arrays.items()}}
    freeze(arrays)
    return Reference(raw, z, observed, arrays), arrays, diagnostics


class Reference:
    """Retain fitting data only until panel states have been serialized."""

    def __init__(self, raw, standardized, observed, arrays):
        """Bind prepared fitting references with no query state."""
        self.raw, self.z, self.observed, self.arrays = raw, standardized, observed, arrays

    def fit_panel(self, available_positions, target_positions, seed, fold, panel_id):
        """Fit every declared candidate without seeing validation or scoring data."""
        with threadpool_limits(limits=THREADS):
            arrays, diagnostics = _fit_panel(self, available_positions, target_positions, seed, fold, panel_id)
        return Panel(self.arrays, arrays), arrays, diagnostics


class Panel:
    """Offer a convenience view over independently replayable numeric states."""

    def __init__(self, reference_arrays, panel_arrays):
        """Keep only serialized reference and panel arrays for inference."""
        self.reference_arrays, self.arrays = reference_arrays, panel_arrays

    def predict(self, method, candidate_index, query_beta_A_float32, query_rows):
        """Predict through the same pure replay function used after restoration."""
        return predict(self.reference_arrays, self.arrays, method, candidate_index, query_beta_A_float32, query_rows)


def _fit_panel(reference, available_positions, target_positions, seed, fold, panel_id):
    """Fit grouped dense paths and target-conditioned correlation evidence."""
    started = time.monotonic()
    n, width = reference.z.shape
    available = indices(available_positions, len(available_positions), "available positions", width)
    targets = indices(target_positions, len(target_positions), "target positions", width)
    if not len(available) or not len(targets) or np.intersect1d(available, targets).size:
        raise ValueError("empty or overlapping panel inputs/targets")
    if (np.diff(available) <= 0).any() or seed not in (0, 1, 2) or fold not in range(5) or panel_id not in range(3):
        raise ValueError("invalid panel order or identity")
    nt, na = len(targets), len(available)
    observed = reference.observed[:, targets]
    arrays = {
        "panel__available_positions": available, "panel__target_positions": targets,
        "panel__seed_fold_id": np.asarray([seed, fold, panel_id], dtype=np.int64),
        "panel__target_observed": observed.astype(np.uint8),
        "panel__target_observed_count": observed.sum(axis=0, dtype=np.int64),
        "panel__target_fallback": reference.arrays["ref__small"][targets].copy(),
        "panel__target_group": np.zeros(nt, dtype=np.int64),
        "panel__source_center": np.zeros((nt, na)), "panel__target_center": np.zeros(nt),
        "panel__source_squared_norm": np.zeros((nt, na)), "panel__target_squared_norm": np.zeros(nt),
        "panel__correlation": np.zeros((nt, na)),
        "panel__correlation_defined": np.zeros((nt, na), dtype=np.uint8),
        "panel__correlation_eligible": np.zeros((nt, na), dtype=np.uint8),
        "panel__certificate_columns": np.asarray(CERT_COLUMNS),
    }
    for method in METHODS:
        candidates = candidate_values(method)
        arrays[f"panel__{method}__candidate_values"] = candidates
        if method in ("pca", "mean"):
            continue
        columns = NEIGHBORS if method in ("real", "rew0", "rew1") else na
        prefix = f"panel__{method}__"
        arrays[prefix + "coefficient"] = np.zeros((len(candidates), nt, columns))
        arrays[prefix + "intercept"] = np.zeros((len(candidates), nt))
        arrays[prefix + "certificate"] = np.zeros((len(candidates), nt, len(CERT_COLUMNS)))
        arrays[prefix + "certificate_defined"] = np.zeros((len(candidates), nt), dtype=np.uint8)
        arrays[prefix + "dual_gap_defined"] = np.zeros((len(candidates), nt), dtype=np.uint8)
        arrays[prefix + "route"] = np.full((len(candidates), nt), "target_mean", dtype="U16")
        arrays[prefix + "route"][0] = "mean"
        arrays[prefix + "source_positions"] = (np.full((nt, NEIGHBORS), -1, dtype=np.int64)
                                                if method in ("real", "rew0", "rew1") else available.copy())
    arrays["panel__enet__alpha_max"] = np.zeros(nt)
    arrays["panel__enet__alpha"] = np.zeros((1 + len(EN_FRACTIONS), nt))
    groups = {}
    for j in range(nt):
        groups.setdefault(observed[:, j].tobytes(), []).append(j)
    for group_id, members_list in enumerate(groups.values()):
        members = np.asarray(members_list, dtype=np.int64)
        rows = observed[:, members[0]]
        x = np.ascontiguousarray(reference.z[rows][:, available])
        xmean, xc = center_columns(x)
        y = np.ascontiguousarray(reference.z[rows][:, targets[members]])
        ymean, yc = center_columns(y)
        square_x = np.sum(xc * xc, axis=0, dtype=np.float64)
        square_y = np.sum(yc * yc, axis=0, dtype=np.float64)
        cross = xc.T @ yc
        for local, j in enumerate(members):
            arrays["panel__target_group"][j] = group_id
            arrays["panel__source_center"][j] = xmean
            arrays["panel__target_center"][j] = ymean[local]
            arrays["panel__source_squared_norm"][j] = square_x
            arrays["panel__target_squared_norm"][j] = square_y[local]
            defined = (square_x > 0.) & (square_y[local] > 0.)
            corr = np.zeros(na)
            corr[defined] = cross[defined, local] / np.sqrt(square_x[defined] * square_y[local])
            finite(corr, "fitting Pearson correlation")
            eligible = defined & (corr != 0.) & ~reference.arrays["ref__small"][available].astype(bool)
            if arrays["panel__target_fallback"][j]:
                eligible[:] = False
            arrays["panel__correlation"][j] = corr
            arrays["panel__correlation_defined"][j] = defined
            arrays["panel__correlation_eligible"][j] = eligible
        active_local = np.flatnonzero(~arrays["panel__target_fallback"][members].astype(bool))
        if not len(active_local):
            continue
        gram = np.ascontiguousarray(xc.T @ xc)
        count = len(xc)
        for ci, lam in enumerate(RIDGE_GRID, 1):
            system = np.array(gram / count, order="F")
            system.flat[::na + 1] += lam
            factor = cho_factor(system, lower=True, overwrite_a=True, check_finite=True)
            coefficients = cho_solve(factor, cross[:, active_local] / count, check_finite=True)
            for k, local in enumerate(active_local):
                j, coef = members[local], coefficients[:, k]
                prefix = "panel__dense__"
                arrays[prefix + "coefficient"][ci, j] = coef
                arrays[prefix + "intercept"][ci, j] = ymean[local] - xmean @ coef
                arrays[prefix + "certificate"][ci, j] = ridge_certificate(xc, yc[:, local], coef, lam)
                arrays[prefix + "certificate_defined"][ci, j] = 1
                arrays[prefix + "route"][ci, j] = "solver"
        xf = np.asfortranarray(xc)
        for local in active_local:
            j = members[local]
            target = np.ascontiguousarray(yc[:, local])
            alpha_max = float(np.max(np.abs(cross[:, local])) / (count * RHO))
            arrays["panel__enet__alpha_max"][j] = alpha_max
            arrays["panel__enet__alpha"][1:, j] = EN_FRACTIONS * alpha_max
            if alpha_max == 0.:
                arrays["panel__enet__route"][1:, j] = "alpha_max_zero"
                continue
            model = ElasticNet(l1_ratio=RHO, fit_intercept=False, precompute=gram, copy_X=False,
                               max_iter=50000, tol=1e-8, warm_start=True, selection="cyclic")
            for ci, fraction in enumerate(EN_FRACTIONS, 1):
                alpha = fraction * alpha_max
                model.set_params(alpha=alpha)
                with warnings.catch_warnings():
                    warnings.simplefilter("error")
                    model.fit(xf, target)
                coef = model.coef_
                prefix = "panel__enet__"
                arrays[prefix + "coefficient"][ci, j] = coef
                arrays[prefix + "intercept"][ci, j] = ymean[local] - xmean @ coef
                arrays[prefix + "certificate"][ci, j] = en_certificate(xc, target, coef, alpha,
                                                                                    model.dual_gap_, model.n_iter_)
                arrays[prefix + "certificate_defined"][ci, j] = 1
                arrays[prefix + "dual_gap_defined"][ci, j] = 1
                arrays[prefix + "route"][ci, j] = "solver"
    return _finish_graphs(reference, arrays, available, targets, seed, fold, panel_id, started, len(groups))


def _finish_graphs(reference, arrays, available, targets, seed, fold, panel_id, started, n_groups):
    """Select the real graph, rewire it exactly once and fit local ridge paths."""
    width = reference.z.shape[1]
    edges = []
    global_columns = reference.arrays["ref__global_columns"]
    for j, target in enumerate(targets):
        eligible = np.flatnonzero(arrays["panel__correlation_eligible"][j])
        order = np.lexsort((global_columns[available[eligible]], -np.abs(arrays["panel__correlation"][j, eligible])))
        edges.extend((int(available[k]), int(target)) for k in eligible[order[:NEIGHBORS]])
    real = np.asarray(sorted(edges), dtype=np.int64).reshape(-1, 2)
    rew0, diag0 = rewire(real, width, 301000 + 1000 * seed + 100 * fold + panel_id)
    rew1, diag1 = rewire(real, width, 302000 + 1000 * seed + 100 * fold + panel_id)
    graph_diagnostics = {}
    for method, graph, rewire_diag in (("real", real, None), ("rew0", rew0, diag0), ("rew1", rew1, diag1)):
        prefix = f"panel__{method}__"
        arrays[prefix + "edges"] = graph
        arrays[prefix + "source_degree"] = np.bincount(graph[:, 0], minlength=width).astype(np.int64)
        arrays[prefix + "target_degree"] = np.bincount(graph[:, 1], minlength=width).astype(np.int64)
        if len(graph) and (not np.isin(graph[:, 0], available).all() or not np.isin(graph[:, 1], targets).all()):
            raise AssertionError("edge outside permitted bipartite endpoints")
        if rewire_diag is not None:
            arrays[prefix + "rewire_counts"] = np.asarray([rewire_diag[k] for k in
                ("seed", "attempts", "accepted", "overlap_count", "edge_count", "unchanged")], dtype=np.int64)
        for j, target in enumerate(targets):
            sources = graph[graph[:, 1] == target, 0]
            degree = len(sources)
            if degree > NEIGHBORS:
                raise AssertionError("target degree exceeds16")
            arrays[prefix + "source_positions"][j, :degree] = sources
            if arrays["panel__target_fallback"][j]:
                continue
            if degree == 0:
                arrays[prefix + "route"][1:, j] = "isolated"
                continue
            rows = reference.observed[:, target]
            x = np.ascontiguousarray(reference.z[rows][:, sources])
            xmean, xc = center_columns(x)
            y = np.ascontiguousarray(reference.z[rows, target])
            ymean, centered_y = center_columns(y[:, None])
            yc = centered_y[:, 0]
            gram = xc.T @ xc / len(xc)
            cross = xc.T @ yc / len(xc)
            for ci, lam in enumerate(RIDGE_GRID, 1):
                system = np.array(gram, order="F")
                system.flat[::degree + 1] += lam
                factor = cho_factor(system, lower=True, overwrite_a=True, check_finite=True)
                coef = cho_solve(factor, cross, check_finite=True)
                arrays[prefix + "coefficient"][ci, j, :degree] = coef
                arrays[prefix + "intercept"][ci, j] = ymean[0] - xmean @ coef
                arrays[prefix + "certificate"][ci, j] = ridge_certificate(xc, yc, coef, lam)
                arrays[prefix + "certificate_defined"][ci, j] = 1
                arrays[prefix + "route"][ci, j] = "solver"
        graph_diagnostics[method] = {
            "edge_count": len(graph), "isolated_targets": int(np.sum(arrays[prefix + "target_degree"][targets] == 0)),
            "rewire": rewire_diag,
        }
    for key, value in arrays.items():
        if value.dtype.kind in "fiu":
            finite(value, key)
    diagnostics = {
        "plan_sha256": PLAN_SHA, "elapsed_seconds": time.monotonic() - started,
        "n_targets": len(targets), "n_available": len(available), "observed_row_groups": n_groups,
        "fallback_targets": int(arrays["panel__target_fallback"].sum()), "graphs": graph_diagnostics,
        "edge_order": "lexicographic (source F position, target F position)",
        "source_order": "ascending F position within target; -1 padding to16",
        "rewire_primitive": "PCG64; each attempt integers(0,m,size=2); reject same indices, source, target or duplicate crossed pairs; swap target endpoints in-place; final lexsort",
        "rewire_count_columns": ["seed", "attempts", "accepted", "overlap_count", "edge_count", "unchanged"],
        "certificate_columns": list(CERT_COLUMNS),
        "ridge_kkt_tolerance": 1e-8, "enet_kkt_tolerance": 1e-6, "intercept_tolerance": 1e-10,
        "enet_dual_gap_lower": -1e-12, "enet_dual_gap_upper_rule": "1.01e-8*mean(yc**2)+1e-12",
        "enet_tol": 1e-8, "enet_max_iter": 50000,
        "array_hashes": {key: array_hash(value) for key, value in arrays.items()},
    }
    freeze(arrays)
    return arrays, diagnostics


def predict(reference_arrays, panel_arrays, method, candidate_index, query_beta_A_float32, query_rows):
    """Replay one saved candidate from permissible query columns, never query truth."""
    started = time.monotonic()
    if method not in METHODS or not isinstance(candidate_index, (int, np.integer)):
        raise ValueError("invalid prediction method/index")
    ref, panel = reference_arrays, panel_arrays
    candidates = candidate_values(method)
    if candidate_index < 0 or candidate_index >= len(candidates):
        raise ValueError("candidate out of range")
    if not np.array_equal(panel[f"panel__{method}__candidate_values"], candidates):
        raise ValueError("saved candidate path differs from frozen recipe")
    available, targets = panel["panel__available_positions"], panel["panel__target_positions"]
    raw = raw_beta(query_beta_A_float32, "query A")
    if raw.shape[1] != len(available):
        raise ValueError("query must contain exactly the saved available columns")
    rows = indices(query_rows, len(raw), "query rows")
    if np.intersect1d(rows, ref["ref__fit_rows"]).size:
        raise ValueError("fitting rows cannot be query rows")
    with threadpool_limits(limits=THREADS):
        z, observed = normalize(raw, ref["ref__mean"][available], ref["ref__scale"][available])
        result = np.broadcast_to(ref["ref__mean"][targets], (len(raw), len(targets))).copy()
        arrays = {"query__rows": rows, "query__available_observed_count": observed.sum(axis=1, dtype=np.int64),
                  "query__candidate_index": np.asarray([candidate_index], dtype=np.int64)}
        if method in ("real", "rew0", "rew1"):
            positions = panel[f"panel__{method}__source_positions"]
            counts = np.zeros((len(raw), len(targets)), dtype=np.int64)
            for j, sources in enumerate(positions):
                valid_sources = sources[sources >= 0]
                in_a = np.searchsorted(available, valid_sources)
                if len(in_a) and (np.any(in_a >= len(available)) or not np.array_equal(available[in_a], valid_sources)):
                    raise ValueError("saved source is not available")
                counts[:, j] = observed[:, in_a].sum(axis=1, dtype=np.int64)
            arrays["query__graph_observed_source_count"] = counts
        if candidate_index > 0 and method not in ("pca", "mean"):
            prefix = f"panel__{method}__"
            for j, target in enumerate(targets):
                if panel["panel__target_fallback"][j] or panel[prefix + "route"][candidate_index, j] != "solver":
                    continue
                if method in ("real", "rew0", "rew1"):
                    sources = panel[prefix + "source_positions"][j]
                    source_count = np.count_nonzero(sources >= 0)
                    use = np.searchsorted(available, sources[:source_count])
                    coef = panel[prefix + "coefficient"][candidate_index, j, :source_count]
                else:
                    use = np.arange(len(available))
                    coef = panel[prefix + "coefficient"][candidate_index, j]
                # A row-wise 1-D reduction fixes query batch/permutation arithmetic.
                for i in range(len(raw)):
                    value = np.sum(z[i, use] * coef, dtype=np.float64) + panel[prefix + "intercept"][candidate_index, j]
                    result[i, j] = ref["ref__mean"][target] + ref["ref__sd"][target] * value
        if method == "pca":
            result, pca_arrays = _predict_pca(ref, panel, candidate_index, z, observed, result)
            arrays.update(pca_arrays)
    finite(result, "unclipped beta prediction")
    arrays["query__prediction_unclipped"] = result.copy()
    diagnostics = {"method": method, "candidate_index": int(candidate_index), "n_query": len(raw),
                   "query_A_sha256": array_hash(raw), "query_rows_sha256": array_hash(rows),
                   "elapsed_seconds": time.monotonic() - started,
                   "out_of_range_count": int(np.sum((result < 0.) | (result > 1.))),
                   "array_hashes": {key: array_hash(value) for key, value in arrays.items()}}
    freeze(arrays)
    return result, arrays, diagnostics


def _predict_pca(ref, panel, candidate_index, z, observed, result):
    """Solve each observed-query loading system without filling query PCA inputs."""
    n = len(z)
    arrays = {"query__pca_singular_values": np.zeros((n, RANK)),
              "query__pca_singular_count": np.zeros(n, dtype=np.int64),
              "query__pca_cutoff": np.zeros(n), "query__pca_retained_rank": np.zeros(n, dtype=np.int64),
              "query__pca_latent": np.zeros((n, RANK)),
              "query__pca_solve_defined": np.zeros(n, dtype=np.uint8),
              "query__pca_empty_observed": (~observed.any(axis=1)).astype(np.uint8)}
    if candidate_index == 0:
        return result, arrays
    tau = PCA_TAUS[candidate_index - 1]
    available, targets = panel["panel__available_positions"], panel["panel__target_positions"]
    loadings, center = ref["ref__pca_loadings"], ref["ref__pca_center"]
    cache = {}
    for i in range(n):
        mask = observed[i]
        if not mask.any():
            continue
        key = mask.tobytes()
        if key not in cache:
            b = np.ascontiguousarray(loadings[available[mask]])
            u, singular, right = np.linalg.svd(b, full_matrices=False)
            finite(u, "conditional PCA left vectors"); finite(singular, "conditional PCA spectrum")
            finite(right, "conditional PCA right vectors")
            cutoff = float(np.finfo(np.float64).eps * max(len(b), RANK) * singular[0])
            cache[key] = (u, singular, right, cutoff)
        u, singular, right, cutoff = cache[key]
        factor = np.zeros_like(singular)
        retained = singular > cutoff
        if tau == 0.:
            factor[retained] = 1. / singular[retained]
        else:
            factor = singular / (singular * singular + tau)
        vector = np.ascontiguousarray(z[i, mask] - center[available[mask]])
        h = right.T @ (factor * (u.T @ vector))
        finite(h, "conditional PCA latent")
        value = center[targets] + loadings[targets] @ h
        result[i] = ref["ref__mean"][targets] + ref["ref__scale"][targets] * value
        fallback = panel["panel__target_fallback"].astype(bool)
        result[i, fallback] = ref["ref__mean"][targets[fallback]]
        arrays["query__pca_singular_values"][i, :len(singular)] = singular
        arrays["query__pca_singular_count"][i] = len(singular)
        arrays["query__pca_cutoff"][i] = cutoff
        arrays["query__pca_retained_rank"][i] = np.count_nonzero(retained)
        arrays["query__pca_latent"][i] = h
        arrays["query__pca_solve_defined"][i] = 1
    return result, arrays
