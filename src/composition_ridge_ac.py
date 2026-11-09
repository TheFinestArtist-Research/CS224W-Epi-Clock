"""E11 composition transforms, bounded permutations and nested convex corrections.

Only supplied arrays are processed. This module loads no project data and trains
no neural model. Its command-line entry point runs generated-data checks only.
"""
from __future__ import annotations

import argparse
import json
import numpy as np
from threadpoolctl import threadpool_limits
import graph_interaction_context_ac as e8

FRACTION_COLUMNS = ("reinius__neutrophil", "reinius__nk_cell", "reinius__b_cell",
                    "reinius__cd4_t_cell", "reinius__cd8_t_cell", "reinius__monocyte")
QUALITY_COLUMNS = ("reinius__raw_sum", "reinius__rmse", "reinius__intercept_fit_offset",
                   "sample__median_beta", "sample__frac_beta_gt_0.8")
ROLES = ("fit", "val", "score")
PREFIX_KINDS = ("A0", "Ac", "Afull")
PRODUCT_KINDS = ("cell_products", "cell_perm0", "cell_perm1", "pc_products")
BLOCK_KINDS = PREFIX_KINDS + PRODUCT_KINDS
PERMUTATION_SEED_BASES = (101000, 102000)
N_CONTRASTS = 5
PRODUCT_SCALE = 1 / np.sqrt(N_CONTRASTS)
PCA_RANK_TOL = 1e-10
RIDGE_GRID = e8.RIDGE_GRID


def finite_array(value, ndim, name):
    """Convert supplied numerical data to finite float64 without changing values."""
    result = np.asarray(value, dtype=np.float64)
    if result.ndim != ndim or not np.isfinite(result).all():
        raise ValueError("invalid " + name)
    return result


def helmert_matrix():
    """Construct the fixed six-by-five orientation stated in the frozen E11 plan."""
    result = np.zeros((6, 5), dtype=np.float64)
    for k in range(1, 6):
        denominator = np.sqrt(k * (k + 1))
        result[:k, k - 1] = 1 / denominator
        result[k, k - 1] = -k / denominator
    if not np.allclose(result.T @ result, np.eye(5), atol=1e-15, rtol=0) or not np.allclose(result.sum(axis=0), 0, atol=1e-15, rtol=0):
        raise AssertionError("invalid fixed Helmert matrix")
    return result


def standardize(raw, kind, output_scale=1.0):
    """Fit population-SD scaling, zero exactly constant columns, then scale the block."""
    values = tuple(finite_array(value, 2, kind) for value in raw)
    if len(values) != 3 or not len(values[0]) or any(value.shape[1] != values[0].shape[1] for value in values):
        raise ValueError("invalid feature roles")
    center = values[0].mean(axis=0)
    sd = values[0].std(axis=0, ddof=0)
    # A repeated floating value can have a rounded nonzero np.std. Preserve the
    # intended constant-column rule rather than amplify that roundoff.
    constant = np.all(values[0] == values[0][0], axis=0)
    center[constant] = values[0][0, constant]
    sd[constant] = 0.0
    scale = np.maximum(sd, e8.SCALE_FLOOR)
    transformed = []
    for value in values:
        result = ((value - center) / scale) * output_scale
        result[:, constant] = 0.0
        if not np.isfinite(result).all():
            raise FloatingPointError("nonfinite standardized block")
        transformed.append(result)
    arrays = {"column_center": center, "column_raw_sd": sd, "column_scale": scale,
              "column_constant": constant.astype(np.uint8), "column_floored": (sd < e8.SCALE_FLOOR).astype(np.uint8),
              "output_scale": np.asarray([output_scale], dtype=np.float64)}
    record = {"context_kind": kind, "source_dim": values[0].shape[1], "projection": "none",
              "constant_columns": int(constant.sum()), "floored_columns": int((sd < e8.SCALE_FLOOR).sum()),
              "fit_score_max_abs_mean": float(np.abs(transformed[0].mean(axis=0)).max(initial=0)),
              "output_scale": float(output_scale), "transform_sha256": e8.mapping_hash({key: e8.array_hash(value) for key, value in arrays.items()}),
              "fit_features_sha256": e8.array_hash(transformed[0])}
    return tuple(transformed), record, arrays


def validate_context(fractions, quality, cohorts, global_rows, sizes):
    """Check supplied context values and role memberships without normalization."""
    if any(len(value) != 3 for value in (fractions, quality, cohorts, global_rows)):
        raise ValueError("context requires fitting, validation and scoring roles")
    fs, qs, labels, rows = [], [], [], []
    for role, f, q, cohort, row, n in zip(ROLES, fractions, quality, cohorts, global_rows, sizes):
        f, q = finite_array(f, 2, role + " fractions"), finite_array(q, 2, role + " quality")
        row = np.asarray(row)
        cohort = np.asarray(cohort, dtype=str)
        if f.shape != (n, 6) or q.shape != (n, 5) or cohort.shape != (n,) or row.shape != (n,):
            raise ValueError("context row or column mismatch")
        if (f < 0).any() or (f > 1).any() or (np.abs(f.sum(axis=1) - 1) > 1e-6).any():
            raise ValueError("invalid normalized fractions; no normalization is allowed")
        if row.dtype.kind not in "iu" or (row < 0).any() or len(set(row.tolist())) != n:
            raise ValueError("invalid global row identities")
        if any(label in ("", "nan", "None") for label in cohort):
            raise ValueError("missing inherited cohort label")
        fs.append(f)
        qs.append(q)
        labels.append(cohort)
        rows.append(row.astype(np.int64))
    for first in range(3):
        for second in range(first + 1, 3):
            if set(rows[first]) & set(rows[second]) or set(labels[first]) & set(labels[second]):
                raise ValueError("data roles overlap in rows or inherited cohorts")
    return tuple(fs), tuple(qs), tuple(labels), tuple(rows)


def permutation_controls(fractions, cohorts, rows, seed, fold):
    """Permute complete vectors within each lexical cohort and role, without redraws."""
    controls, arrays, records = {}, {}, []
    for repeat, seed_base in enumerate(PERMUTATION_SEED_BASES):
        actual_seed = seed_base + 1000 * int(seed) + int(fold)
        rng = np.random.default_rng(actual_seed)
        values = []
        for role, f, labels, global_rows in zip(ROLES, fractions, cohorts, rows):
            mapping = np.arange(len(f), dtype=np.int64)
            for label in sorted(set(labels.tolist())):
                local = np.flatnonzero(labels == label)
                ordered = local[np.argsort(global_rows[local], kind="stable")]
                mapping[ordered] = rng.permutation(ordered)
            permuted = f[mapping].copy()
            moved = mapping != np.arange(len(f))
            changed = np.any(permuted != f, axis=1)
            for label in sorted(set(labels.tolist())):
                local = np.flatnonzero(labels == label)
                records.append({"repeat": repeat, "permutation_seed": actual_seed, "role": role, "cohort": label,
                                "n_rows": len(local), "moved_indices": int(moved[local].sum()),
                                "fixed_indices": int((~moved[local]).sum()), "changed_vectors": int(changed[local].sum())})
            prefix = f"permutation_{repeat}_{role}__"
            arrays.update({prefix + "source_local": mapping, prefix + "destination_global": global_rows.copy(),
                           prefix + "source_global": global_rows[mapping], prefix + "moved": moved.astype(np.uint8),
                           prefix + "vector_changed": changed.astype(np.uint8)})
            values.append(permuted)
        controls[f"cell_perm{repeat}"] = tuple(values)
    return controls, arrays, records


def fit_pca(anchors):
    """Fit exactly five centered S PCs with deterministic signs and no whitening."""
    fit = anchors[0]
    if min(fit.shape) < 5:
        raise ValueError("five within-S PCs require at least five rows and columns")
    center = fit.mean(axis=0)
    _, singular, right = np.linalg.svd(fit - center, full_matrices=False)
    if len(singular) < 5 or not singular[4] > PCA_RANK_TOL * singular[0]:
        raise ValueError("fifth within-S PC fails the fixed rank criterion")
    loadings = right[:5].T.copy()
    pivots = np.argmax(np.abs(loadings), axis=0).astype(np.int64)
    signs = np.where(loadings[pivots, np.arange(5)] < 0, -1.0, 1.0)
    loadings *= signs
    scores = tuple((value - center) @ loadings for value in anchors)
    arrays = {"pca_center": center, "pca_loadings": loadings, "pca_singular_values": singular,
              "pca_sign_pivots": pivots, "pca_applied_signs": signs}
    arrays.update({f"pca_scores_{role}": score for role, score in zip(ROLES, scores)})
    diagnostics = {"pca_components": 5, "pca_rank_tolerance": PCA_RANK_TOL,
                   "pca_fifth_to_first_singular_ratio": float(singular[4] / singular[0]),
                   "pca_orthogonality_max_abs": float(np.abs(loadings.T @ loadings - np.eye(5)).max()),
                   "pca_fit_max_abs_score_mean": float(np.abs(scores[0].mean(axis=0)).max()),
                   "pca_center_sha256": e8.array_hash(center), "pca_loadings_sha256": e8.array_hash(loadings)}
    return scores, arrays, diagnostics


def raw_products(anchors, contexts):
    """Construct anchor-major products without a three-dimensional tensor."""
    output = []
    for x, context in zip(anchors, contexts):
        if context.shape != (len(x), 5):
            raise ValueError("product context must contain five aligned components")
        product = np.empty((len(x), 5 * x.shape[1]), dtype=np.float64)
        for component in range(5):
            product[:, component::5] = x * context[:, component, None]
        output.append(product)
    return tuple(output)


@threadpool_limits.wrap(limits=e8.BLAS_THREADS, user_api="blas")
def build_features(designs, bases, fractions, quality, cohorts, global_rows, support, seed, fold):
    """Prepare seven fixed blocks and auditable fitting-only transforms."""
    xs = tuple(finite_array(value, 2, "prepared methylation") for value in designs)
    bs = tuple(finite_array(value, 1, "transformed backbone") for value in bases)
    support = np.asarray(support, dtype=np.int64)
    if len(xs) != 3 or len(bs) != 3 or support.ndim != 1 or not len(support):
        raise ValueError("invalid feature roles or support")
    if (len(set(support.tolist())) != len(support) or support.min() < 0 or support.max() >= xs[0].shape[1]
            or any(x.shape[1] != xs[0].shape[1] or b.shape != (len(x),) for x, b in zip(xs, bs))):
        raise ValueError("misaligned prepared features")
    fs, qs, labels, rows = validate_context(fractions, quality, cohorts, global_rows, tuple(map(len, xs)))
    anchors = tuple(x[:, support] for x in xs)
    h = helmert_matrix()
    contrasts = tuple(f @ h for f in fs)
    contrast_center = contrasts[0].mean(axis=0)
    constant_contrast = np.all(contrasts[0] == contrasts[0][0], axis=0)
    contrast_center[constant_contrast] = contrasts[0][0, constant_contrast]
    centered_contrasts = tuple(c - contrast_center for c in contrasts)
    additive_raw = tuple(np.column_stack((x, b, c, q)) for x, b, c, q in zip(anchors, bs, contrasts, qs))
    additive, _, additive_transform = standardize(additive_raw, "additive_full")
    widths = {"A0": len(support) + 1, "Ac": len(support) + 6, "Afull": len(support) + 11}
    blocks, records = {}, []
    arrays = {"helmert_matrix": h, "contrast_fit_center": contrast_center,
              "contrast_fit_constant": constant_contrast.astype(np.uint8), "context_support_positions": support.copy(),
              "fraction_column_names": np.asarray(FRACTION_COLUMNS), "quality_column_names": np.asarray(QUALITY_COLUMNS)}
    arrays.update({"additive_full__" + key: value for key, value in additive_transform.items()})
    for kind, width in widths.items():
        blocks[kind] = tuple(value[:, :width] for value in additive)
        transform = {key: value.copy() if key == "output_scale" else value[:width].copy()
                     for key, value in additive_transform.items()}
        arrays.update({kind + "__" + key: value for key, value in transform.items()})
        records.append({"context_kind": kind, "source_dim": width, "n_additive_features": width, "n_extension_features": 0,
                        "projection": "none", "output_scale": 1.0,
                        "constant_columns": int(transform["column_constant"].sum()),
                        "floored_columns": int(transform["column_floored"].sum()),
                        "fit_score_max_abs_mean": float(np.abs(blocks[kind][0].mean(axis=0)).max()),
                        "transform_sha256": e8.mapping_hash({key: e8.array_hash(value) for key, value in transform.items()}),
                        "fit_features_sha256": e8.array_hash(blocks[kind][0])})
    for role, f, q, label, row, c0 in zip(ROLES, fs, qs, labels, rows, centered_contrasts):
        arrays.update({f"context_{role}__fractions": f.copy(), f"context_{role}__quality": q.copy(),
                       f"context_{role}__cohorts": label.copy(), f"context_{role}__global_rows": row.copy(),
                       f"context_{role}__centered_contrasts": c0.copy()})
    controls, permutation_arrays, permutation_records = permutation_controls(fs, labels, rows, seed, fold)
    arrays.update(permutation_arrays)
    scores, pca_arrays, pca_diagnostics = fit_pca(anchors)
    arrays.update(pca_arrays)
    contexts = {"cell_products": centered_contrasts, "pc_products": scores}
    for kind, control in controls.items():
        contexts[kind] = tuple(f @ h - contrast_center for f in control)
        arrays.update({f"{kind}_{role}__centered_contrasts": c0 for role, c0 in zip(ROLES, contexts[kind])})
    for kind in PRODUCT_KINDS:
        blocks[kind], record, transform = standardize(raw_products(anchors, contexts[kind]), kind, PRODUCT_SCALE)
        record.update({"n_additive_features": widths["Afull"], "n_extension_features": 5 * len(support),
                       "feature_construction": "raw anchor times fitting-centered contrast" if kind != "pc_products" else "raw anchor times fitting-centered S PC score",
                       "effective_product_penalty_ratio": 5})
        records.append(record)
        arrays.update({kind + "__" + key: value for key, value in transform.items()})
    arrays["product_anchor_positions"] = np.repeat(support, 5)
    arrays["product_component_indices"] = np.tile(np.arange(5, dtype=np.int64), len(support))
    diagnostics = {"seed": int(seed), "fold": int(fold), "n_S": len(support), "n_fit": len(xs[0]),
                   "fraction_columns": list(FRACTION_COLUMNS), "quality_columns": list(QUALITY_COLUMNS),
                   "prefix_widths": widths, "product_width": 5 * len(support),
                   "joint_width": 6 * len(support) + 11, "product_output_scale": PRODUCT_SCALE,
                   "effective_product_penalty_ratio": 5, "constant_fitting_contrasts": int(constant_contrast.sum()),
                   "helmert_sha256": e8.array_hash(h), "contrast_fit_center_sha256": e8.array_hash(contrast_center),
                   "permutation_seeds": [base + 1000 * int(seed) + int(fold) for base in PERMUTATION_SEED_BASES],
                   "permutation_groups": permutation_records, **pca_diagnostics}
    for role, x, b in zip(ROLES, xs, bs):
        diagnostics[f"prepared_{role}_sha256"] = e8.array_hash(x)
        diagnostics[f"backbone_{role}_sha256"] = e8.array_hash(b)
    return blocks, records, arrays, diagnostics


def design_for(blocks, kind, role):
    """Return one primitive prefix or full-additive-plus-product design."""
    if kind in PREFIX_KINDS:
        return blocks[kind][role]
    if kind in PRODUCT_KINDS:
        return np.column_stack((blocks["Afull"][role], blocks[kind][role]))
    raise ValueError("unknown primitive design")


def ridge_coefficients(design, residual, mode):
    """Solve positive penalties with an untruncated primal or dual factorization."""
    z = finite_array(design, 2, "ridge design")
    r = finite_array(residual, 1, "ridge residual")
    n, p = z.shape
    if not n or not p or r.shape != (n,) or mode not in ("primal", "dual"):
        raise ValueError("invalid ridge solve")
    gram = (z.T @ z if mode == "primal" else z @ z.T) / n
    gram = (gram + gram.T) / 2
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    rhs = z.T @ r / n
    projected = eigenvectors.T @ (rhs if mode == "primal" else r)
    denominators = eigenvalues[:, None] + np.asarray(RIDGE_GRID[1:])[None, :]
    if not np.isfinite(denominators).all() or (denominators <= 0).any():
        raise ValueError("nonpositive penalized ridge eigenvalue")
    solution = eigenvectors @ (projected[:, None] / denominators)
    beta = solution if mode == "primal" else z.T @ solution / n
    coefficients = np.vstack((np.zeros(p), beta.T))
    if not np.isfinite(coefficients).all():
        raise FloatingPointError("nonfinite ridge coefficients")
    return coefficients, rhs, {"solver_mode": mode, "solver_dimension": len(eigenvalues),
                               "primitive_design_width": p, "gram_min_eigenvalue": float(eigenvalues[0]),
                               "gram_max_eigenvalue": float(eigenvalues[-1])}


def primitive_path(z_fit, residual, z_val, base_val, age_val, y_sd, off_val):
    """Use the fixed smaller-Gram rule and record one complete primitive ridge path."""
    n, p = z_fit.shape
    mode = "primal" if p <= n else "dual"
    coefficients, rhs, solver = ridge_coefficients(z_fit, residual, mode)
    fit_corrections, val_corrections = (z_fit @ coefficients.T).T, (z_val @ coefficients.T).T
    predictions, records = [], []
    for index, penalty in enumerate(RIDGE_GRID):
        beta, correction = coefficients[index], fit_corrections[index]
        prediction = off_val.copy() if index == 0 else e8.horvath_inverse(base_val + y_sd * val_corrections[index])
        errors = residual - correction
        data_loss = float(np.square(errors).mean() / 2)
        penalty_loss = 0.0 if penalty is None else float(penalty * np.square(beta).sum() / 2)
        gradient = None if penalty is None else z_fit.T @ (-errors) / n + penalty * beta
        relative = None if gradient is None else float(np.linalg.norm(gradient) / max(np.linalg.norm(rhs), 1e-30))
        if relative is not None and relative > 1e-7:
            raise ValueError("ridge solution fails relative stationarity check")
        row = {"candidate_index": index, "candidate": "off" if penalty is None else f"ridge_{penalty:g}",
               "ridge_lambda": penalty, "fit_data_loss": data_loss, "fit_penalty": penalty_loss,
               "fit_objective": data_loss + penalty_loss,
               "stationarity_max_abs": None if gradient is None else float(np.abs(gradient).max()),
               "stationarity_relative_l2": relative, "val_mae_pooled": float(np.abs(prediction - age_val).mean()),
               "coefficient_l2": float(np.linalg.norm(beta)),
               "fit_correction_rms": float(np.sqrt(np.square(correction).mean())),
               "val_correction_rms": float(np.sqrt(np.square(val_corrections[index]).mean())),
               "residual_fit_mean": float(residual.mean()), **solver}
        if not np.isfinite(prediction).all() or any(not np.isfinite(v) for v in row.values() if isinstance(v, (int, float))):
            raise FloatingPointError("nonfinite ridge path")
        predictions.append(prediction)
        records.append(row)
    return {"coefficients": coefficients, "records": records, "predictions": np.asarray(predictions),
            "fit_corrections": fit_corrections, "val_corrections": val_corrections}


@threadpool_limits.wrap(limits=e8.BLAS_THREADS, user_api="blas")
def fit_nested_paths(blocks, residual, base_val, age_val, y_sd, off_val):
    """Cache seven primitive fits and select the fixed 10/19/28/37-candidate hierarchies."""
    if set(blocks) != set(BLOCK_KINDS) or not np.isfinite(y_sd) or y_sd <= 0:
        raise ValueError("invalid E11 blocks or target scale")
    residual, base_val, age_val, off_val = (finite_array(value, 1, name) for value, name in (
        (residual, "fitting residual"), (base_val, "validation backbone"), (age_val, "validation ages"), (off_val, "cached validation predictions")))
    if not (base_val.shape == age_val.shape == off_val.shape):
        raise ValueError("validation row mismatch")
    cache = {}
    for kind in BLOCK_KINDS:
        fit, val = design_for(blocks, kind, 0), design_for(blocks, kind, 1)
        if fit.shape[0] != len(residual) or val.shape[0] != len(age_val) or fit.shape[1] != val.shape[1]:
            raise ValueError("ridge design row mismatch")
        cache[kind] = primitive_path(fit, residual, val, base_val, age_val, y_sd, off_val)
    choices, records, arrays = {}, [], {}
    for kind in BLOCK_KINDS:
        width = cache[kind]["coefficients"].shape[1]
        prefixes = PREFIX_KINDS[:PREFIX_KINDS.index(kind) + 1] if kind in PREFIX_KINDS else PREFIX_KINDS + (kind,)
        candidates = [("off", 0)] + [(primitive, index) for primitive in prefixes for index in range(1, 10)]
        coefficients = np.zeros((len(candidates), width), dtype=np.float64)
        predictions, nested = [], []
        for position, (primitive, index) in enumerate(candidates):
            source = cache["A0"] if primitive == "off" else cache[primitive]
            row = dict(source["records"][index])
            beta = source["coefficients"][index]
            coefficients[position, :len(beta)] = beta
            family = "joint" if primitive in PRODUCT_KINDS else primitive
            row.update({"candidate_index": position, "candidate": "off" if primitive == "off" else primitive + "_" + row["candidate"],
                        "candidate_family": family, "primitive_kind": primitive, "source_candidate_index": index,
                        "stationarity_space": "none" if primitive == "off" else primitive, "context_kind": kind,
                        "design_width": width, "selected_fitted_parameters": 0 if primitive == "off" else len(beta),
                        "n_additive_features": blocks[kind if kind in PREFIX_KINDS else "Afull"][0].shape[1],
                        "n_extension_features": 0 if kind in PREFIX_KINDS else blocks[kind][0].shape[1]})
            if primitive == "off":
                row["solver_mode"] = "off"
            nested.append(row)
            predictions.append(source["predictions"][index])
        predictions = np.asarray(predictions)
        selected = int(np.argmin([row["val_mae_pooled"] for row in nested]))
        for position, row in enumerate(nested):
            row["selected"] = position == selected
        chosen = nested[selected]
        primitive, index = candidates[selected]
        source = cache["A0"] if primitive == "off" else cache[primitive]
        beta = coefficients[selected].copy()
        choices[kind] = {"beta": beta, "record": dict(chosen), "selected_index": selected,
                         "val_predictions": predictions[selected].copy(), "coefficient_path": coefficients,
                         "val_prediction_path": predictions, "primitive_coefficient_path": cache[kind]["coefficients"],
                         "fit_correction": source["fit_corrections"][index].copy(),
                         "val_correction": source["val_corrections"][index].copy(),
                         "design_width": width, "n_additive_features": chosen["n_additive_features"],
                         "n_extension_features": chosen["n_extension_features"],
                         "selected_fitted_parameters": chosen["selected_fitted_parameters"]}
        records.extend(nested)
        arrays.update({kind + "__coefficient_path": coefficients, kind + "__selected_coefficients": beta,
                       kind + "__validation_prediction_path": predictions,
                       "primitive_" + kind + "__coefficient_path": cache[kind]["coefficients"],
                       "primitive_" + kind + "__validation_prediction_path": cache[kind]["predictions"]})
    if len(records) != 205:
        raise AssertionError("nested E11 path coverage changed")
    return choices, records, arrays


@threadpool_limits.wrap(limits=e8.BLAS_THREADS, user_api="blas")
def predict_choices(choices, blocks, base_score, y_sd, off_score):
    """Evaluate selected primitive score predictions once, preserving every fallback."""
    if set(choices) != set(BLOCK_KINDS):
        raise ValueError("all seven choices must be fixed before scoring")
    base, off = finite_array(base_score, 1, "scoring backbone"), finite_array(off_score, 1, "cached scoring prediction")
    if base.shape != off.shape or not np.isfinite(y_sd) or y_sd <= 0:
        raise ValueError("invalid scoring scale or rows")
    cached = {("off", 0): (off.copy(), np.zeros(len(off), dtype=np.float64))}
    predictions, corrections = {}, {}
    for kind in BLOCK_KINDS:
        row = choices[kind]["record"]
        primitive, index = row["primitive_kind"], row["source_candidate_index"]
        key = (primitive, index)
        if key not in cached:
            design = design_for(blocks, primitive, 2)
            correction = design @ choices[primitive]["primitive_coefficient_path"][index]
            cached[key] = (e8.horvath_inverse(base + y_sd * correction), correction)
        prediction, correction = cached[key]
        if not np.isfinite(prediction).all() or not np.isfinite(correction).all():
            raise FloatingPointError("nonfinite selected scoring prediction")
        predictions[kind], corrections[kind] = prediction.copy(), correction.copy()
    return predictions, corrections


def _expect_error(function, *args):
    """Require a generated invalid-input example to fail explicitly."""
    try:
        function(*args)
    except (ValueError, FloatingPointError):
        return
    raise AssertionError("invalid generated example was accepted")


@threadpool_limits.wrap(limits=e8.BLAS_THREADS, user_api="blas")
def self_check():
    """Verify recipes and control bookkeeping using generated arrays only."""
    rng = np.random.default_rng(20261109)
    sizes, p = (90, 21, 18), 12
    designs = tuple(rng.normal(size=(n, p)) for n in sizes)
    support = np.arange(7, dtype=np.int64)
    bases = tuple(0.2 * x[:, 0] ** 2 + 1.0 for x in designs)
    fractions = tuple(rng.dirichlet(np.ones(6), size=n) for n in sizes)
    quality = tuple(rng.normal(size=(n, 5)) for n in sizes)
    cohorts = tuple(np.asarray([f"{role}_cohort_{i // 7}" for i in range(n)]) for role, n in zip(ROLES, sizes))
    cohorts[0][-1] = "fit_singleton"
    fractions[0][7:14] = fractions[0][7]
    rows = tuple(np.arange(start, start + n, dtype=np.int64) for start, n in zip((0, 200, 400), sizes))
    blocks, records, arrays, diagnostics = build_features(designs, bases, fractions, quality, cohorts, rows, support, 0, 0)
    h = arrays["helmert_matrix"]
    np.testing.assert_allclose(h.T @ h, np.eye(5), atol=1e-15, rtol=0)
    np.testing.assert_allclose(h.sum(axis=0), 0, atol=1e-15, rtol=0)
    checks = {"Helmert_identities": True}
    repeated = build_features(designs, bases, fractions, quality, cohorts, rows, support, 0, 0)
    assert diagnostics == repeated[3] and all(np.array_equal(value, repeated[2][key]) for key, value in arrays.items())
    for repeat in range(2):
        for role, f, label, row in zip(ROLES, fractions, cohorts, rows):
            prefix = f"permutation_{repeat}_{role}__"
            mapping = arrays[prefix + "source_local"]
            np.testing.assert_array_equal(label[mapping], label)
            np.testing.assert_array_equal(arrays[prefix + "source_global"], row[mapping])
            np.testing.assert_array_equal(arrays[prefix + "vector_changed"], np.any(f[mapping] != f, axis=1).astype(np.uint8))
            assert sorted(mapping.tolist()) == list(range(len(f)))
    assert any(row["n_rows"] == 1 and row["moved_indices"] == 0 for row in diagnostics["permutation_groups"])
    assert any(row["moved_indices"] > row["changed_vectors"] for row in diagnostics["permutation_groups"])
    checks["deterministic_role_cohort_permutations_and_repeated_vectors"] = True
    altered_designs = (designs[0], designs[1] * 3 + 7, designs[2] * 4 - 6)
    altered_fractions = (fractions[0], fractions[1][:, ::-1], fractions[2][:, ::-1])
    altered = build_features(altered_designs, (bases[0], bases[1] + 10, bases[2] - 10), altered_fractions,
                             (quality[0], quality[1] + 6, quality[2] - 6), cohorts, rows, support, 0, 0)
    for kind in BLOCK_KINDS:
        np.testing.assert_array_equal(blocks[kind][0], altered[0][kind][0])
        for field in ("column_center", "column_raw_sd", "column_scale", "column_constant"):
            np.testing.assert_array_equal(arrays[kind + "__" + field], altered[2][kind + "__" + field])
    np.testing.assert_array_equal(arrays["pca_loadings"], altered[2]["pca_loadings"])
    pivots = arrays["pca_sign_pivots"]
    assert (arrays["pca_loadings"][pivots, np.arange(5)] > 0).all()
    _expect_error(fit_pca, tuple(x[:, :4] for x in designs))
    _expect_error(fit_pca, tuple(np.ones((len(x), 7)) for x in designs))
    checks.update({"fit_only_transforms": True, "fixed_PCA_signs_and_rank_failures": True})
    constant_f = (np.tile(np.array([0.1, 0.2, 0.15, 0.25, 0.2, 0.1]), (sizes[0], 1)), fractions[1], fractions[2])
    constant = build_features(designs, bases, constant_f, quality, cohorts, rows, support, 0, 0)
    assert constant[3]["constant_fitting_contrasts"] == 5
    assert all(np.count_nonzero(value) == 0 for value in constant[0]["cell_products"])
    checks["constant_contrasts_do_not_duplicate_S"] = True
    c0 = fractions[0] @ h - arrays["contrast_fit_center"]
    for anchor in range(len(support)):
        for component in range(5):
            column = 5 * anchor + component
            raw = designs[0][:, support[anchor]] * c0[:, component]
            expected = (raw - arrays["cell_products__column_center"][column]) / arrays["cell_products__column_scale"][column] / np.sqrt(5)
            np.testing.assert_allclose(blocks["cell_products"][0][:, column], expected, atol=1e-15, rtol=1e-14)
    standardized_theta = rng.normal(size=5 * len(support))
    scaled_beta = np.sqrt(5) * standardized_theta
    np.testing.assert_allclose(np.square(scaled_beta).sum(), 5 * np.square(standardized_theta).sum(), rtol=1e-14)
    assert not np.isclose(5 * np.square(scaled_beta).sum(), 5 * np.square(standardized_theta).sum())
    checks["anchor_major_raw_products_and_single_penalty_scaling"] = True
    for shape in ((70, 11), (13, 41), (40, 18)):
        z = rng.normal(size=shape)
        if shape == (40, 18):
            z[:, -5:] = z[:, :5]
        r = rng.normal(size=len(z))
        primal, _, _ = ridge_coefficients(z, r, "primal")
        dual, _, _ = ridge_coefficients(z, r, "dual")
        np.testing.assert_allclose(z @ primal.T, z @ dual.T, rtol=1e-8, atol=1e-9)
        for index, penalty in enumerate(RIDGE_GRID[1:], start=1):
            for coefficient in (primal[index], dual[index]):
                gradient = z.T @ (z @ coefficient - r) / len(z) + penalty * coefficient
                assert np.linalg.norm(gradient) / np.linalg.norm(z.T @ r / len(z)) <= 1e-7
            objectives = [np.square(r - z @ coefficient).mean() / 2 + penalty * np.square(coefficient).sum() / 2
                          for coefficient in (primal[index], dual[index])]
            np.testing.assert_allclose(objectives[0], objectives[1], atol=1e-10, rtol=1e-9)
    checks["tall_wide_rank_deficient_primal_dual_equivalence"] = True
    residual = rng.normal(size=sizes[0]) * 0.1
    off_val = e8.horvath_inverse(bases[1])
    age_val = off_val + rng.normal(size=sizes[1])
    choices, paths, path_arrays = fit_nested_paths(blocks, residual, bases[1], age_val, 0.7, off_val)
    assert len(paths) == 205 and [len(choices[k]["coefficient_path"]) for k in BLOCK_KINDS] == [10, 19, 28, 37, 37, 37, 37]
    for kind in BLOCK_KINDS:
        assert choices[kind]["selected_index"] == int(np.argmin(np.abs(choices[kind]["val_prediction_path"] - age_val).mean(axis=1)))
        np.testing.assert_array_equal(choices[kind]["val_prediction_path"][:10], choices["A0"]["val_prediction_path"])
    for kind in ("Afull",) + PRODUCT_KINDS:
        np.testing.assert_array_equal(choices[kind]["val_prediction_path"][:19], choices["Ac"]["val_prediction_path"])
    for kind in PRODUCT_KINDS:
        np.testing.assert_array_equal(choices[kind]["val_prediction_path"][:28], choices["Afull"]["val_prediction_path"])
    off_score = e8.horvath_inverse(bases[2])
    for primitive, prefix in (("A0", BLOCK_KINDS), ("Ac", BLOCK_KINDS[1:]), ("Afull", BLOCK_KINDS[2:])):
        target = path_arrays[f"primitive_{primitive}__validation_prediction_path"][4]
        fallback, _, _ = fit_nested_paths(blocks, residual, bases[1], target, 0.7, off_val)
        predictions, corrections = predict_choices(fallback, blocks, bases[2], 0.7, off_score)
        for kind in prefix:
            assert fallback[kind]["record"]["primitive_kind"] == primitive
            np.testing.assert_array_equal(predictions[kind], predictions[primitive])
            np.testing.assert_array_equal(corrections[kind], corrections[primitive])
    off_choices, _, _ = fit_nested_paths(blocks, residual, bases[1], off_val, 0.7, off_val)
    predictions, _ = predict_choices(off_choices, blocks, bases[2], 0.7, off_score)
    assert all(choice["selected_index"] == 0 for choice in off_choices.values())
    assert all(np.array_equal(prediction, off_score) for prediction in predictions.values())
    checks["nested_hierarchy_exact_prefix_fallbacks_and_off"] = True
    bad_fraction = list(fractions)
    bad_fraction[0] = fractions[0].copy()
    bad_fraction[0][0, 0] += 0.1
    _expect_error(validate_context, bad_fraction, quality, cohorts, rows, sizes)
    bad_quality = list(quality)
    bad_quality[0] = quality[0].copy()
    bad_quality[0][0, 0] = np.nan
    _expect_error(validate_context, fractions, bad_quality, cohorts, rows, sizes)
    _expect_error(validate_context, fractions, quality, cohorts, (rows[0], rows[0][:sizes[1]], rows[2]), sizes)
    checks.update({"context_value_and_role_identity_gates": True, "new_outputs": 7, "path_rows": len(paths),
                   "product_width": 5 * len(support), "joint_width": 6 * len(support) + 11})
    return {"valid": True, "generated_data_only": True, "checks": checks, "script_sha256": e8.sha256(__file__)}


def main(argv=None):
    """Expose generated numerical checks without a project-data execution option."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-check-only", required=True, action="store_true")
    parser.parse_args(argv)
    print(json.dumps(self_check(), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
