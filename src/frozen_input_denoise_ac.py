"""E13 fitting-only input reconstruction for an unchanged compact MLP.

The public fitting routine accepts fitting CpGs only. Returned models transform
one role and one fixed alpha at a time; they never read ages or run inference.
The command-line entry point runs generated mathematical checks only.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

ALPHA_GRID = np.asarray([0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50], dtype=np.float64)
KINDS = ("real", "rew0", "rew1", "pca16", "shrink")
GRAPH_KINDS = KINDS[:3]
SCALE_FLOOR = 1e-6
CORRELATION_TOL = 1e-12
PCA_COMPONENTS = 16
PCA_RANK_TOL = 1e-10
BLAS_THREADS = 4


def array_hash(value):
    """Use the inherited shape/dtype/contiguous-byte numerical hash convention."""
    value = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(json.dumps([list(value.shape), value.dtype.str], separators=(",", ":")).encode())
    digest.update(value.tobytes())
    return digest.hexdigest()


def mapping_hash(value):
    """Hash a finite, canonical JSON mapping."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def finite_array(value, ndim, name):
    """Convert supplied values to finite float64 with the requested dimension."""
    value = np.asarray(value, dtype=np.float64)
    if value.ndim != ndim or not np.isfinite(value).all():
        raise ValueError("invalid " + name)
    return value


def column_statistics(value):
    """Measure population moments, detecting exactly repeated values first."""
    value = finite_array(value, 2, "moment input")
    if not len(value):
        raise ValueError("moments require at least one fitting row")
    constant = np.all(value == value[0], axis=0)
    center = value[0].copy()
    sd = np.zeros(value.shape[1], dtype=np.float64)
    # Repeated floating-point values must not acquire artificial variance from
    # mean summation. Only nonconstant columns enter floating mean/SD arithmetic.
    active = ~constant
    if active.any():
        center[active] = value[:, active].mean(axis=0)
        sd[active] = value[:, active].std(axis=0, ddof=0)
    if not np.isfinite(center).all() or not np.isfinite(sd).all():
        raise FloatingPointError("nonfinite fitting moments")
    return center, sd, constant


def centered_l2(value, center, constant):
    """Return centered columns and their L2 norms, with exact constants zeroed."""
    centered = value - center
    centered[:, constant] = 0.0
    norms = np.linalg.norm(centered, axis=0)
    if not np.isfinite(norms).all():
        raise FloatingPointError("nonfinite centered L2 norm")
    return centered, norms


def checked_correlations(numerator, denominator, defined):
    """Divide defined Pearson numerators and clip only within declared tolerance."""
    result = np.zeros(np.asarray(numerator).shape, dtype=np.float64)
    result[defined] = numerator[defined] / denominator[defined]
    if not np.isfinite(result).all() or (np.abs(result[defined]) > 1 + CORRELATION_TOL).any():
        raise FloatingPointError("Pearson correlation outside numerical tolerance")
    result[defined] = np.clip(result[defined], -1, 1)
    return result


def paired_statistics(first, second):
    """Record columnwise covariance/correlation with an explicit defined mask."""
    first, second = finite_array(first, 2, "first paired input"), finite_array(second, 2, "second paired input")
    if first.shape != second.shape or not len(first):
        raise ValueError("paired input shape mismatch")
    first_center, _, first_constant = column_statistics(first)
    second_center, _, second_constant = column_statistics(second)
    first_zero, first_norm = centered_l2(first, first_center, first_constant)
    second_zero, second_norm = centered_l2(second, second_center, second_constant)
    numerator = np.einsum("ij,ij->j", first_zero, second_zero)
    denominator = first_norm * second_norm
    defined = (~first_constant) & (~second_constant) & (denominator > 0)
    correlation = checked_correlations(numerator, denominator, defined)
    return correlation, defined, numerator / len(first)


def input_diagnostics(anchors, transformed):
    """Describe exact input identity, float64 perturbation and inference-input hashes."""
    anchors = finite_array(anchors, 2, "original anchors")
    transformed = finite_array(transformed, 2, "transformed anchors")
    if anchors.shape != transformed.shape or not anchors.size:
        raise ValueError("input diagnostic shapes differ or are empty")
    difference = transformed - anchors
    return {"input_sha256": array_hash(transformed),
            "input_float32_sha256": array_hash(transformed.astype(np.float32)),
            "original_input_sha256": array_hash(anchors),
            "perturbation_rms": float(np.sqrt(np.mean(difference * difference))),
            "perturbation_max_abs": float(np.abs(difference).max()),
            "exact_input_identity": bool(np.array_equal(anchors, transformed)),
            "changed_entries": int(np.count_nonzero(difference)),
            "changed_columns": int(np.any(difference != 0, axis=0).sum())}


def validate_support(support, n_panel):
    """Preserve the supplied support order while rejecting invalid indices."""
    support = np.asarray(support)
    if (support.dtype != np.int64 or support.ndim != 1 or not len(support)
            or len(np.unique(support)) != len(support)
            or support.min() < 0 or support.max() >= n_panel):
        raise ValueError("support must be unique valid int64 panel positions")
    return support.copy()


def validate_graph(edges, support, n_panel):
    """Keep exact E8 edge order and verify simple outside-to-support membership."""
    edges = np.asarray(edges)
    if edges.dtype != np.int64 or edges.ndim != 2 or edges.shape[1] != 2:
        raise ValueError("graph must have int64 [E,2] edges")
    if len(edges) and (edges.min() < 0 or edges.max() >= n_panel):
        raise ValueError("graph endpoint outside panel")
    local = np.full(n_panel, -1, dtype=np.int64)
    local[support] = np.arange(len(support), dtype=np.int64)
    if len(edges) and ((local[edges[:, 0]] >= 0).any() or (local[edges[:, 1]] < 0).any()):
        raise ValueError("graph is not outside-to-support")
    if len(np.unique(edges, axis=0)) != len(edges):
        raise ValueError("graph contains duplicate edges")
    return edges.copy(), local[edges[:, 1]]


def orient_loadings(loadings):
    """Make the first largest-magnitude entry positive in every loading column."""
    loadings = finite_array(loadings, 2, "PCA loadings").copy()
    pivots = np.argmax(np.abs(loadings), axis=0).astype(np.int64)
    signs = np.where(loadings[pivots, np.arange(loadings.shape[1])] < 0, -1.0, 1.0)
    loadings *= signs
    return loadings, pivots, signs


@dataclass(frozen=True)
class FittedInputTransform:
    """A fitting-only transform with no retained fitting or evaluation samples."""

    kind: str
    n_panel: int
    support: np.ndarray
    anchor_center: np.ndarray
    anchor_sd: np.ndarray
    arrays: dict

    def raw_backup(self, full):
        """Apply fixed sparse weighted means or centered PCA reconstruction."""
        full = finite_array(full, 2, "prepared role")
        if full.shape[1] != self.n_panel:
            raise ValueError("prepared role has wrong panel width")
        anchors = full[:, self.support]
        if self.kind == "pca16":
            loadings = self.arrays["pca_loadings"]
            center = self.arrays["pca_center"]
            return center + ((anchors - center) @ loadings) @ loadings.T
        if self.kind not in GRAPH_KINDS:
            raise ValueError("shrinkage has no reconstruction backup")
        result = anchors.copy()
        edges = self.arrays["edges"]
        local = self.arrays["edge_target_local"]
        weights = self.arrays["edge_weights"]
        for target in np.flatnonzero(self.arrays["correlation_abs_sum"] > 0):
            positions = np.flatnonzero(local == target)
            result[:, target] = full[:, edges[positions, 0]] @ weights[positions]
        return result

    def normalized_backup(self, full):
        """Match each usable backup to its anchor's actual fitting mean and SD."""
        full = finite_array(full, 2, "prepared role")
        if full.shape[1] != self.n_panel:
            raise ValueError("prepared role has wrong panel width")
        anchors = full[:, self.support]
        result = anchors.copy()
        active = ~self.arrays["backup_copy"].astype(bool)
        if active.any():
            raw = self.raw_backup(full)
            result[:, active] = (self.anchor_center[active] + self.anchor_sd[active]
                                 * (raw[:, active] - self.arrays["backup_center"][active])
                                 / self.arrays["backup_sd"][active])
        if not np.isfinite(result).all():
            raise FloatingPointError("nonfinite normalized backup")
        return result

    @threadpool_limits.wrap(limits=BLAS_THREADS, user_api="blas")
    def transform(self, full, alpha):
        """Transform one supplied role at one declared alpha, in float64 only."""
        full = finite_array(full, 2, "prepared role")
        if full.shape[1] != self.n_panel:
            raise ValueError("prepared role has wrong panel width")
        indices = np.flatnonzero(ALPHA_GRID == alpha)
        if len(indices) != 1:
            raise ValueError("alpha is outside the fixed grid")
        index = int(indices[0])
        anchors = full[:, self.support]
        if index == 0:
            return anchors.copy()
        if self.kind == "shrink":
            result = self.anchor_center + (1 - alpha) * (anchors - self.anchor_center)
        else:
            result = anchors.copy()
            active = ~self.arrays["blend_copy"][index].astype(bool)
            if active.any():
                backup = self.normalized_backup(full)
                blend = (1 - alpha) * anchors[:, active] + alpha * backup[:, active]
                result[:, active] = (self.anchor_center[active] + self.anchor_sd[active]
                                     * (blend - self.arrays["blend_center"][index, active])
                                     / self.arrays["blend_sd"][index, active])
        if not np.isfinite(result).all():
            raise FloatingPointError("nonfinite transformed input")
        return result


def fit_graph_arrays(fit, support, edges, panel_center, panel_constant, panel_norm):
    """Estimate signed Pearson weights and graph fallback masks from fitting rows."""
    edges, local = validate_graph(edges, support, fit.shape[1])
    correlations = np.zeros(len(edges), dtype=np.float64)
    defined = np.zeros(len(edges), dtype=bool)
    # Chunk edgewise products so the full n_fit-by-E matrix is never materialized.
    for start in range(0, len(edges), 128):
        stop = min(start + 128, len(edges))
        source, target = edges[start:stop].T
        eligible = ((~panel_constant[source]) & (~panel_constant[target])
                    & (panel_norm[source] > 0) & (panel_norm[target] > 0))
        numerator = np.einsum("ij,ij->j", fit[:, source] - panel_center[source],
                              fit[:, target] - panel_center[target])
        denominator = panel_norm[source] * panel_norm[target]
        correlations[start:stop] = checked_correlations(numerator, denominator, eligible)
        defined[start:stop] = eligible
    nominal = np.bincount(local, minlength=len(support)).astype(np.int64)
    absolute_sum = np.bincount(local, weights=np.abs(correlations), minlength=len(support))
    weights = np.zeros(len(edges), dtype=np.float64)
    use = absolute_sum[local] > 0
    weights[use] = correlations[use] / absolute_sum[local[use]]
    effective = np.bincount(local[weights != 0], minlength=len(support)).astype(np.int64)
    return {"edges": edges, "edge_target_local": local, "edge_correlations": correlations,
            "edge_defined": defined.astype(np.uint8), "edge_weights": weights,
            "nominal_degree": nominal, "effective_nonzero_weight_degree": effective,
            "correlation_abs_sum": absolute_sum,
            "fallback_isolated": (nominal == 0).astype(np.uint8),
            "fallback_zero_correlation": ((nominal > 0) & (absolute_sum == 0)).astype(np.uint8)}


def fit_pca_arrays(anchors, center):
    """Fit fixed PCA16 with deterministic signs and no adaptation to eigengaps."""
    if min(anchors.shape) < PCA_COMPONENTS:
        raise ValueError("PCA16 requires at least sixteen rows and columns")
    _, singular, right = np.linalg.svd(anchors - center, full_matrices=False)
    if not singular[PCA_COMPONENTS - 1] > PCA_RANK_TOL * singular[0]:
        raise ValueError("sixteenth PCA singular value fails the fixed rank criterion")
    loadings, pivots, signs = orient_loadings(right[:PCA_COMPONENTS].T)
    return {"pca_center": center.copy(), "pca_loadings": loadings,
            "pca_singular_values": singular, "pca_sign_pivots": pivots,
            "pca_applied_signs": signs}


def fit_one_model(kind, fit, support, anchor_center, anchor_sd, arrays):
    """Fit backup and all blend moments without consulting any held-out rows."""
    anchors = fit[:, support]
    width = len(support)
    model = FittedInputTransform(kind, fit.shape[1], support.copy(), anchor_center.copy(), anchor_sd.copy(), arrays)
    arrays["blend_center"] = np.empty((len(ALPHA_GRID), width), dtype=np.float64)
    arrays["blend_sd"] = np.empty_like(arrays["blend_center"])
    arrays["blend_constant"] = np.zeros((len(ALPHA_GRID), width), dtype=np.uint8)
    arrays["blend_copy"] = np.zeros_like(arrays["blend_constant"])
    arrays["blend_small_sd"] = np.zeros_like(arrays["blend_constant"])
    if kind != "shrink":
        raw = model.raw_backup(fit)
        center, sd, constant = column_statistics(raw)
        arrays.update(backup_center=center, backup_sd=sd, backup_constant=constant.astype(np.uint8))
        arrays["fallback_anchor_small_sd"] = (anchor_sd < SCALE_FLOOR).astype(np.uint8)
        arrays["fallback_backup_small_sd"] = (sd < SCALE_FLOOR).astype(np.uint8)
        if kind == "pca16":
            arrays["fallback_isolated"] = np.zeros(width, dtype=np.uint8)
            arrays["fallback_zero_correlation"] = np.zeros(width, dtype=np.uint8)
        copied = np.logical_or.reduce([arrays[name].astype(bool) for name in
                    ("fallback_isolated", "fallback_zero_correlation", "fallback_anchor_small_sd", "fallback_backup_small_sd")])
        arrays["backup_copy"] = copied.astype(np.uint8)
        backup = model.normalized_backup(fit)
        bcenter, bsd, bconstant = column_statistics(backup)
        correlation, defined, covariance = paired_statistics(anchors, backup)
        arrays.update(normalized_backup_center=bcenter, normalized_backup_sd=bsd,
                      normalized_backup_constant=bconstant.astype(np.uint8),
                      fit_anchor_backup_correlation=correlation,
                      fit_anchor_backup_correlation_defined=defined.astype(np.uint8),
                      fit_anchor_backup_covariance=covariance)
    for index, alpha in enumerate(ALPHA_GRID):
        if index == 0:
            blended = anchors
            copy = np.ones(width, dtype=bool)
        elif kind == "shrink":
            blended = anchor_center + (1 - alpha) * (anchors - anchor_center)
            copy = np.zeros(width, dtype=bool)
        else:
            blended = (1 - alpha) * anchors + alpha * backup
            # Columns declared copied are never passed through reconstruction or
            # normalization; make their fitting moments describe that exact path.
            blended[:, copied] = anchors[:, copied]
            copy = copied.copy()
        center, sd, constant = column_statistics(blended)
        small = sd < SCALE_FLOOR
        if kind != "shrink" and index:
            copy |= (anchor_sd < SCALE_FLOOR) | small
        arrays["blend_center"][index] = center
        arrays["blend_sd"][index] = sd
        arrays["blend_constant"][index] = constant
        arrays["blend_copy"][index] = copy
        arrays["blend_small_sd"][index] = small
    arrays["transformed_fit_center"] = np.empty((len(ALPHA_GRID), width), dtype=np.float64)
    arrays["transformed_fit_sd"] = np.empty_like(arrays["transformed_fit_center"])
    candidates = []
    for index, alpha in enumerate(ALPHA_GRID):
        transformed = model.transform(fit, float(alpha))
        center, sd, _ = column_statistics(transformed)
        arrays["transformed_fit_center"][index] = center
        arrays["transformed_fit_sd"][index] = sd
        candidates.append({"candidate_index": index, "alpha": float(alpha),
                           "copied_columns": int(arrays["blend_copy"][index].sum()),
                           "blend_small_sd_columns": int(arrays["blend_small_sd"][index].sum()),
                           "fit_center_max_abs_error": float(np.abs(center - anchor_center).max()),
                           "fit_sd_max_abs_error": float(np.abs(sd - anchor_sd).max()),
                           **input_diagnostics(anchors, transformed)})
    record = {"kind": kind, "n_inputs": width, "n_panel": fit.shape[1], "fit_candidates": candidates,
              "fitting_only": True, "restandardizes_blends": kind != "shrink"}
    if kind != "shrink":
        eligible = ~arrays["backup_copy"].astype(bool)
        defined = arrays["fit_anchor_backup_correlation_defined"].astype(bool)
        reported = eligible & defined
        correlation = arrays["fit_anchor_backup_correlation"]
        record.update({name + "_count": int(arrays[name].sum()) for name in
                       ("fallback_isolated", "fallback_zero_correlation", "fallback_anchor_small_sd", "fallback_backup_small_sd", "backup_copy")})
        record.update(eligible_backup_columns=int(eligible.sum()),
                      anchor_backup_defined_columns=int(defined.sum()),
                      eligible_anchor_backup_defined_columns=int(reported.sum()),
                      eligible_anchor_backup_mean_correlation=float(correlation[reported].mean()) if reported.any() else None,
                      eligible_anchor_backup_mean_abs_correlation=float(np.abs(correlation[reported]).mean()) if reported.any() else None)
    if kind in GRAPH_KINDS:
        record.update(edge_count=len(arrays["edges"]),
                      defined_edges=int(arrays["edge_defined"].sum()),
                      undefined_edges=int((arrays["edge_defined"] == 0).sum()),
                      effective_nonzero_weight_edges=int(np.count_nonzero(arrays["edge_weights"])))
    if kind == "pca16":
        singular = arrays["pca_singular_values"]
        gap = float(singular[15] - singular[16]) if len(singular) > 16 else None
        record.update(pca_components=PCA_COMPONENTS,
                      pca_sixteenth_to_first_singular_ratio=float(singular[15] / singular[0]),
                      pca_sixteenth_minus_seventeenth_singular_gap=gap,
                      pca_sixteenth_minus_seventeenth_relative_gap=gap / float(singular[0]) if gap is not None else None,
                      pca_orthogonality_max_abs=float(np.abs(arrays["pca_loadings"].T @ arrays["pca_loadings"] - np.eye(PCA_COMPONENTS)).max()))
    record["transform_sha256"] = mapping_hash({name: array_hash(value) for name, value in arrays.items()})
    return model, record


@threadpool_limits.wrap(limits=BLAS_THREADS, user_api="blas")
def fit_models(x_fit_full, support, graphs):
    """Return five fitted transforms, flat NPZ arrays and JSON-safe diagnostics."""
    fit = finite_array(x_fit_full, 2, "fitting CpGs")
    if not len(fit) or not fit.shape[1] or set(graphs) != set(GRAPH_KINDS):
        raise ValueError("fitting CpGs and exactly the three fixed graphs are required")
    support = validate_support(support, fit.shape[1])
    panel_center, panel_sd, panel_constant = column_statistics(fit)
    _, panel_norm = centered_l2(fit, panel_center, panel_constant)
    anchor_center, anchor_sd, anchor_constant = column_statistics(fit[:, support])
    arrays = {"input_support_positions": support.copy(), "input_alpha_grid": ALPHA_GRID.copy(),
              "input_anchor_center": anchor_center, "input_anchor_sd": anchor_sd,
              "input_anchor_constant": anchor_constant.astype(np.uint8),
              "input_panel_center": panel_center, "input_panel_sd": panel_sd,
              "input_panel_constant": panel_constant.astype(np.uint8), "input_panel_centered_l2": panel_norm}
    models, records = {}, {}
    for kind in KINDS:
        if kind in GRAPH_KINDS:
            fitted = fit_graph_arrays(fit, support, graphs[kind], panel_center, panel_constant, panel_norm)
        elif kind == "pca16":
            fitted = fit_pca_arrays(fit[:, support], anchor_center)
        else:
            fitted = {}
        model, record = fit_one_model(kind, fit, support, anchor_center, anchor_sd, fitted)
        models[kind], records[kind] = model, record
        arrays.update({kind + "__" + key: value for key, value in fitted.items()})
    diagnostics = {"n_fit": len(fit), "n_panel": fit.shape[1], "n_S": len(support),
                   "alpha_grid": ALPHA_GRID.tolist(), "scale_floor": SCALE_FLOOR,
                   "pca_rank_tolerance": PCA_RANK_TOL, "blas_threads": BLAS_THREADS,
                   "prepared_fit_sha256": array_hash(fit), "kinds": records,
                   "arrays_sha256": mapping_hash({key: array_hash(value) for key, value in arrays.items()})}
    # The inference objects and returned archive arrays share these read-only
    # fitting quantities. Transforming another role cannot update them.
    for value in arrays.values():
        value.setflags(write=False)
    for model in models.values():
        model.support.setflags(write=False)
        model.anchor_center.setflags(write=False)
        model.anchor_sd.setflags(write=False)
    return models, arrays, diagnostics


def self_check():
    """Exercise the declared reconstruction on generated data, never project files."""
    rng = np.random.default_rng(42133)
    fit = rng.normal(size=(72, 42))
    fit[:, 18] *= 1e-8
    fit[:, 19] = 1.7
    fit[:, 20] = -fit[:, 0] + 0.05 * rng.normal(size=len(fit))
    fit[:, 21] = fit[:, 0] + 0.05 * rng.normal(size=len(fit))
    fit[:, 40] = 0.4
    support = np.arange(20, dtype=np.int64)
    real = np.asarray([(20 + (2 * i + j) % 22, i) for i in range(20) for j in range(2)], dtype=np.int64)
    graphs = {"real": real, "rew0": real.copy(), "rew1": real.copy()}
    graphs["rew0"][:, 1] = (graphs["rew0"][:, 1] + 1) % len(support)
    graphs["rew1"][:, 1] = (graphs["rew1"][:, 1] + 2) % len(support)
    models, arrays, diagnostics = fit_models(fit, support, graphs)
    assert arrays["input_anchor_sd"][19] == 0 and arrays["input_anchor_center"][19] == 1.7
    assert models["real"].arrays["edge_weights"][0] < 0 < models["real"].arrays["edge_weights"][1]
    held = rng.normal(size=(13, fit.shape[1])) + 0.7
    before = diagnostics["arrays_sha256"]
    for kind, model in models.items():
        assert np.array_equal(model.transform(held, 0.0), held[:, support])
        for index, alpha in enumerate(ALPHA_GRID[1:], start=1):
            result = model.transform(fit, float(alpha))
            center, sd, _ = column_statistics(result)
            np.testing.assert_allclose(center, arrays["input_anchor_center"], atol=2e-14, rtol=1e-12)
            if kind != "shrink":
                np.testing.assert_allclose(sd, arrays["input_anchor_sd"], atol=2e-14, rtol=1e-12)
                copied = model.arrays["blend_copy"][index].astype(bool)
                assert np.array_equal(model.transform(held, float(alpha))[:, copied], held[:, support][:, copied])
                backup = model.normalized_backup(fit)
                variance = ((1 - alpha) ** 2 * arrays["input_anchor_sd"] ** 2
                            + alpha ** 2 * model.arrays["normalized_backup_sd"] ** 2
                            + 2 * alpha * (1 - alpha) * model.arrays["fit_anchor_backup_covariance"])
                np.testing.assert_allclose(model.arrays["blend_sd"][index] ** 2, variance, atol=2e-14, rtol=1e-12)
                assert np.isfinite(backup).all()
            else:
                np.testing.assert_allclose(sd, (1 - alpha) * arrays["input_anchor_sd"], atol=2e-14, rtol=1e-12)
                np.testing.assert_array_equal(model.transform(held, float(alpha)),
                                              arrays["input_anchor_center"] + (1 - alpha) * (held[:, support] - arrays["input_anchor_center"]))
        changed = held.copy()
        changed[0] += 100
        np.testing.assert_allclose(model.transform(held, .3)[1:], model.transform(changed, .3)[1:], atol=1e-13, rtol=0)
    assert before == mapping_hash({key: array_hash(value) for key, value in arrays.items()})
    expected = fit[:, support] - arrays["pca16__pca_center"]
    loadings = arrays["pca16__pca_loadings"]
    np.testing.assert_allclose(models["pca16"].raw_backup(fit), arrays["pca16__pca_center"] + (expected @ loadings) @ loadings.T, atol=0, rtol=0)
    assert np.all(loadings[arrays["pca16__pca_sign_pivots"], np.arange(16)] > 0)
    tied, pivots, signs = orient_loadings(np.asarray([[-1., 0], [1., -1], [0, 1.]]))
    np.testing.assert_array_equal(pivots, [0, 1])
    np.testing.assert_array_equal(signs, [-1, -1])
    assert tied[0, 0] > 0 and tied[1, 1] > 0
    # Exactly orthogonal integer columns give a truly zero Pearson numerator.
    small = np.column_stack(([-1., -1, 1, 1], [-1., 1, -1, 1], [3.7] * 4,
                             [1., 1, -1, -1], [-1., -1, 1, 1], [2.4] * 4))
    s = np.asarray([0, 1, 2], dtype=np.int64)
    center, sd, constant = column_statistics(small)
    _, norm = centered_l2(small, center, constant)
    edges = np.asarray([[3, 0], [4, 0], [4, 1], [5, 1]], dtype=np.int64)
    graph = fit_graph_arrays(small, s, edges, center, constant, norm)
    np.testing.assert_allclose(graph["edge_correlations"], [-1, 1, 0, 0], atol=0, rtol=0)
    np.testing.assert_array_equal(graph["edge_defined"], [1, 1, 1, 0])
    np.testing.assert_allclose(graph["edge_weights"], [-.5, .5, 0, 0], atol=0, rtol=0)
    model, _ = fit_one_model("real", small, s, center[s], sd[s], graph)
    assert graph["fallback_zero_correlation"][1] == 1 and graph["fallback_isolated"][2] == 1
    np.testing.assert_array_equal(model.transform(small, .5), small[:, s])
    # A correlated but tiny backup is copied, not amplified by normalization.
    tiny = np.column_stack((small[:, 0], small[:, 0] * 1e-8))
    tiny_support = np.asarray([0], dtype=np.int64)
    one_edge = np.asarray([[1, 0]], dtype=np.int64)
    center, sd, constant = column_statistics(tiny)
    _, norm = centered_l2(tiny, center, constant)
    graph = fit_graph_arrays(tiny, tiny_support, one_edge, center, constant, norm)
    model, _ = fit_one_model("real", tiny, tiny_support, center[:1], sd[:1], graph)
    assert graph["fallback_backup_small_sd"][0] == 1 and graph["effective_nonzero_weight_degree"][0] == 1
    shifted = tiny.copy()
    shifted[:, 1] += 100
    np.testing.assert_array_equal(model.transform(shifted, .5), shifted[:, :1])
    # Blend SD can cross the floor even when both normalized inputs exceed it.
    marginal = np.column_stack((small[:, 0] * 1.1e-6,
                                .01 * small[:, 0] + np.sqrt(1 - .01 ** 2) * small[:, 1]))
    center, sd, constant = column_statistics(marginal)
    _, norm = centered_l2(marginal, center, constant)
    graph = fit_graph_arrays(marginal, tiny_support, one_edge, center, constant, norm)
    model, _ = fit_one_model("real", marginal, tiny_support, center[:1], sd[:1], graph)
    assert graph["backup_copy"][0] == 0 and graph["blend_small_sd"][-1, 0] == 1
    np.testing.assert_array_equal(model.transform(marginal, .5), marginal[:, :1])
    edge_centers = np.asarray([1. + 0.5e-12])
    np.testing.assert_array_equal(checked_correlations(edge_centers, np.ones(1), np.ones(1, dtype=bool)), [1.])
    try:
        checked_correlations(np.asarray([1. + 2e-12]), np.ones(1), np.ones(1, dtype=bool))
    except FloatingPointError:
        pass
    else:
        raise AssertionError("correlation tolerance failed to reject invalid value")
    low_rank = rng.normal(size=(40, 15)) @ rng.normal(size=(15, 20))
    try:
        fit_pca_arrays(low_rank, low_rank.mean(axis=0))
    except ValueError:
        pass
    else:
        raise AssertionError("rank-deficient PCA16 was accepted")
    tied_basis = rng.normal(size=(40, 17))
    tied_basis -= tied_basis.mean(axis=0)
    tied_basis, _ = np.linalg.qr(tied_basis)
    tied_pca = fit_pca_arrays(tied_basis, tied_basis.mean(axis=0))
    assert tied_pca["pca_singular_values"][16] > .99
    assert all(value.dtype.kind in "iuf" for value in arrays.values())
    for invalid in (-.1, .03, float("nan")):
        try:
            models["real"].transform(held, invalid)
        except ValueError:
            pass
        else:
            raise AssertionError("undeclared alpha was accepted")
    return {"valid": True, "checks": ["signed_Pearson_weights", "explicit_undefined_edges", "nominal_vs_effective_degree",
            "exact_constant_first", "isolated_and_zero_weight_fallback", "anchor_and_backup_small_SD_fallback",
            "blend_small_SD_fallback", "tied_PCA_subspace_is_not_new_failure_gate",
            "actual_anchor_mean_SD_recovery", "blend_variance_identity", "PCA16_reconstruction_and_signs",
            "PCA_rank_failure", "heldout_row_independence", "immutable_fitting_statistics",
            "exact_alpha_zero_inputs", "mean_preserving_unstandardized_shrinkage", "fixed_alpha_grid"],
            "array_count": len(arrays), "diagnostic_keys": sorted(diagnostics),
            "kind_diagnostic_keys": {kind: sorted(record) for kind, record in diagnostics["kinds"].items()},
            "array_schema": {key: {"shape": list(value.shape), "dtype": value.dtype.str} for key, value in arrays.items()}}


def main():
    """Run generated checks and optionally preserve their finite JSON certificate."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-check", action="store_true", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = self_check()
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        with args.output.open("x") as stream:
            stream.write(text)
    print(text, end="")


if __name__ == "__main__":
    main()
