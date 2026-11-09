"""Generated-checkable E10 supervised product discovery and convex correction helpers.

This module never loads project data or trains a neural model. Product discovery
uses fitting rows only. Its conditional OLS gain is a predictive screening score,
not population conditional information or evidence of a biological interaction.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from threadpoolctl import threadpool_limits

import graph_interaction_context_ac as e8

RANK_TOL = 1e-10
CANDIDATES_PER_ANCHOR = 32
PRODUCT_BATCH_SIZE = 256
OUTSIDE_SEED_BASE = 91000
WITHIN_SEED_BASE = 92000
EXTENSION_KINDS = ("out_selected", "out_rew0", "out_rew1", "endpoint_squares", "within_s")
BLOCK_KINDS = ("additive",) + EXTENSION_KINDS


def _finite_array(value, ndim, name):
    """Require a finite float64 array with an explicit dimensionality."""
    result = np.asarray(value, dtype=np.float64)
    if result.ndim != ndim or not np.isfinite(result).all():
        raise ValueError("invalid " + name)
    return result


def conditioning_basis(x_fit, base_fit, support):
    """Factor normalized [1, X_S, B] once using the fixed relative SVD tolerance."""
    x = _finite_array(x_fit, 2, "fitting design")
    base = _finite_array(base_fit, 1, "fitting backbone")
    support = np.asarray(support, dtype=np.int64)
    if len(x) == 0 or base.shape != (len(x),) or support.ndim != 1 or len(support) == 0:
        raise ValueError("empty or misaligned conditioning design")
    if len(set(support.tolist())) != len(support) or support.min() < 0 or support.max() >= x.shape[1]:
        raise ValueError("invalid support")
    raw = np.column_stack((x[:, support], base))
    center = raw.mean(axis=0)
    centered = raw - center
    norms = np.linalg.norm(centered, axis=0)
    normalized = np.divide(centered, norms, out=np.zeros_like(centered), where=norms > 0)
    design = np.column_stack((np.full(len(x), 1 / np.sqrt(len(x))), normalized))
    with threadpool_limits(limits=e8.BLAS_THREADS, user_api="blas"):
        left, singular, _ = np.linalg.svd(design, full_matrices=False)
    retained = singular > RANK_TOL * singular[0]
    basis = np.ascontiguousarray(left[:, retained])
    orthogonality = float(np.abs(basis.T @ basis - np.eye(basis.shape[1])).max())
    arrays = {"discovery_d0_column_center": center, "discovery_d0_column_l2": norms,
              "discovery_d0_singular_values": singular,
              "discovery_d0_singular_retained": retained.astype(np.uint8)}
    diagnostics = {"conditioning_basis": "normalized intercept plus centered L2-normalized X_S and transformed B",
                   "rank_relative_tolerance": RANK_TOL, "conditioning_columns": design.shape[1],
                   "conditioning_rank": int(retained.sum()), "conditioning_zero_columns": int((norms == 0).sum()),
                   "conditioning_orthogonality_max_abs": orthogonality,
                   "conditioning_basis_sha256": e8.array_hash(basis),
                   "conditioning_design_sha256": e8.array_hash(design)}
    return basis, arrays, diagnostics


def score_candidates(x_fit, residual, basis, targets, sources, family):
    """Score given products in batches using a shared basis and source rank-one updates."""
    x = _finite_array(x_fit, 2, "fitting design")
    r = _finite_array(residual, 1, "fitting residual")
    q = _finite_array(basis, 2, "conditioning basis")
    targets, sources = (np.asarray(value, dtype=np.int64) for value in (targets, sources))
    if family not in ("outside", "within_s") or r.shape != (len(x),) or q.shape[0] != len(x):
        raise ValueError("invalid discovery family or row alignment")
    if targets.ndim != 1 or sources.shape != targets.shape:
        raise ValueError("misaligned product endpoints")
    if len(targets) and (min(targets.min(), sources.min()) < 0 or max(targets.max(), sources.max()) >= x.shape[1]):
        raise ValueError("product endpoint outside the panel")
    count = len(targets)
    fields = {name: np.zeros(count, dtype=np.float64) for name in (
        "gain", "product_norm", "residual_product_norm", "residual_dot", "source_norm", "source_incremental_norm")}
    fields["valid"] = np.zeros(count, dtype=np.uint8)
    fields["source_direction_used"] = np.zeros(count, dtype=np.uint8)
    unique_sources, source_lookup = np.unique(sources, return_inverse=True)
    with threadpool_limits(limits=e8.BLAS_THREADS, user_api="blas"):
        source_values = x[:, unique_sources]
        source_residual = source_values - q @ (q.T @ source_values)
        source_norms = np.linalg.norm(source_values, axis=0)
        residual_norms = np.linalg.norm(source_residual, axis=0)
        direction_valid = (residual_norms > RANK_TOL * source_norms) if family == "outside" else np.zeros(len(unique_sources), bool)
        directions = np.divide(source_residual, residual_norms, out=np.zeros_like(source_residual),
                               where=direction_valid & (residual_norms > 0))
        for start in range(0, count, PRODUCT_BATCH_SIZE):
            stop = min(start + PRODUCT_BATCH_SIZE, count)
            section = slice(start, stop)
            lookup = source_lookup[section]
            h = x[:, targets[section]] * x[:, sources[section]]
            z = h - q @ (q.T @ h)
            if family == "outside":
                direction = directions[:, lookup]
                z -= direction * np.sum(direction * z, axis=0)
            h_norm, z_norm = np.linalg.norm(h, axis=0), np.linalg.norm(z, axis=0)
            valid = (h_norm > 0) & (z_norm > RANK_TOL * h_norm)
            dot = z.T @ r
            gain = np.zeros(stop - start, dtype=np.float64)
            gain[valid] = np.square(dot[valid] / z_norm[valid]) / (2 * len(x))
            fields["gain"][section] = gain
            fields["product_norm"][section] = h_norm
            fields["residual_product_norm"][section] = z_norm
            fields["residual_dot"][section] = dot
            fields["source_norm"][section] = source_norms[lookup]
            fields["source_incremental_norm"][section] = residual_norms[lookup]
            fields["valid"][section] = valid.astype(np.uint8)
            fields["source_direction_used"][section] = direction_valid[lookup].astype(np.uint8)
    if any(not np.isfinite(value).all() for value in fields.values()):
        raise FloatingPointError("nonfinite product screening statistic")
    return fields


def discover_products(x_fit, base_fit, residual, screen_cpgs, support, seed, fold):
    """Sample fixed canonical-ID candidate pools and select one valid product per anchor."""
    x = _finite_array(x_fit, 2, "fitting design")
    base = _finite_array(base_fit, 1, "fitting backbone")
    r = _finite_array(residual, 1, "fitting residual")
    cpgs = np.asarray(screen_cpgs, dtype=str)
    support = np.asarray(support, dtype=np.int64)
    if cpgs.shape != (x.shape[1],) or len(set(cpgs.tolist())) != len(cpgs) or r.shape != (len(x),):
        raise ValueError("nonunique panel identities or inconsistent discovery dimensions")
    q, arrays, diagnostics = conditioning_basis(x, base, support)
    canonical = np.argsort(cpgs, kind="stable").astype(np.int64)
    support_set = set(support.tolist())
    canonical_inside = np.asarray([p for p in canonical if p in support_set], dtype=np.int64)
    anchors = support.copy()
    outside = np.asarray([p for p in canonical if p not in support_set], dtype=np.int64)
    records, chosen = [], {}
    for family, seed_base in (("outside", OUTSIDE_SEED_BASE), ("within_s", WITHIN_SEED_BASE)):
        rng_seed = seed_base + 1000 * int(seed) + int(fold)
        rng = np.random.default_rng(rng_seed)
        target_list, source_list, positions = [], [], []
        for anchor in anchors:
            pool = outside if family == "outside" else canonical_inside[canonical_inside != anchor]
            budget = min(CANDIDATES_PER_ANCHOR, len(pool))
            sampled = rng.choice(pool, size=budget, replace=False)
            target_list.extend([int(anchor)] * budget)
            source_list.extend(map(int, sampled))
            positions.extend(range(budget))
        targets, sources = np.asarray(target_list, np.int64), np.asarray(source_list, np.int64)
        stats = score_candidates(x, r, q, targets, sources, family)
        selected = np.zeros(len(targets), dtype=np.uint8)
        edges = []
        for anchor in anchors:
            eligible = np.flatnonzero((targets == anchor) & stats["valid"].astype(bool))
            if len(eligible):
                best = min(eligible, key=lambda k: (-float(stats["gain"][k]), str(cpgs[sources[k]])))
                selected[best] = 1
                edges.append((int(sources[best]), int(anchor)))
        chosen[family] = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
        prefix = "discovery_" + family + "__"
        payload = {"target_positions": targets, "source_positions": sources,
                   "target_ids": cpgs[targets], "source_ids": cpgs[sources],
                   "candidate_position": np.asarray(positions, dtype=np.int64), **stats, "selected": selected}
        arrays.update({prefix + key: value for key, value in payload.items()})
        diagnostics.update({family + "_candidate_seed": rng_seed,
                            family + "_candidates_per_anchor": min(32, len(outside)) if family == "outside" else min(32, len(support) - 1),
                            family + "_candidate_rows": len(targets), family + "_valid_candidates": int(stats["valid"].sum()),
                            family + "_selected_directed_pairs": len(edges), family + "_no_valid_anchors": len(anchors) - len(edges)})
        for k in range(len(targets)):
            record = {"family": family, "candidate_position": positions[k], "target_position": int(targets[k]),
                      "source_position": int(sources[k]), "target_id": str(cpgs[targets[k]]),
                      "source_id": str(cpgs[sources[k]]), "selected": bool(selected[k])}
            record.update({name: bool(value[k]) if value.dtype == np.uint8 else float(value[k]) for name, value in stats.items()})
            records.append(record)
    outside_edges = np.asarray(sorted(map(tuple, chosen["outside"].tolist())), np.int64).reshape(-1, 2)
    directed = chosen["within_s"]
    unordered = {tuple(sorted((int(a), int(b)))) for a, b in directed}
    within_pairs = np.asarray(sorted(unordered), np.int64).reshape(-1, 2)
    used = np.asarray(sorted(set(outside_edges[:, 0].tolist()), key=lambda p: str(cpgs[p])), dtype=np.int64)
    source_degree = np.bincount(outside_edges[:, 0], minlength=x.shape[1]).astype(np.int64)
    target_degree = np.bincount(outside_edges[:, 1], minlength=x.shape[1]).astype(np.int64)
    arrays.update({"discovery_outside_edges": outside_edges, "discovery_within_directed_pairs": directed,
                   "discovery_within_pairs": within_pairs, "discovery_outside_sources": used,
                   "discovery_anchor_positions": anchors, "discovery_canonical_anchor_positions": canonical_inside,
                   "discovery_canonical_outside_positions": outside, "discovery_selected_source_degree": source_degree,
                   "discovery_selected_target_degree": target_degree})
    diagnostics.update({"n_fit": len(x), "n_screen": x.shape[1], "n_S": len(support), "n_O": len(outside),
                        "n_selected_outside_sources": len(used), "within_unique_pairs": len(within_pairs),
                        "maximum_selected_source_usage": int(source_degree.max()), "anchor_order": "inherited support order",
                        "within_duplicate_unordered_pairs_removed": len(directed) - len(within_pairs),
                        "product_batch_size": PRODUCT_BATCH_SIZE,
                        "gain_definition": "(z.T r)^2 / (2*n_fit*z.T z); D=[1,X_S,B,x_source] outside, D0 within-S",
                        "fitting_design_sha256": e8.array_hash(x), "fitting_backbone_sha256": e8.array_hash(base),
                        "fitting_residual_sha256": e8.array_hash(r), "screen_cpgs_sha256": e8.ordered_hash(cpgs),
                        "outside_edges_sha256": e8.array_hash(outside_edges), "within_pairs_sha256": e8.array_hash(within_pairs)})
    return {"outside_edges": outside_edges, "within_directed_pairs": directed, "within_pairs": within_pairs,
            "outside_sources": used, "screen_cpgs": cpgs.copy(), "candidate_records": records,
            "arrays": arrays, "diagnostics": diagnostics}


def make_selected_graphs(discovery, n_total, support, seed, fold):
    """Pass selected symmetric edges through the unchanged E8 simple-rewire helper."""
    edges = discovery["outside_edges"]
    edge_index = e8.torch.as_tensor(np.concatenate((edges, edges[:, ::-1]), axis=0).T, dtype=e8.torch.long)
    graphs, arrays, records = e8.make_graphs(edge_index, n_total, support, seed, fold)
    if not np.array_equal(graphs["real"], edges):
        raise ValueError("inherited extraction changed selected outside edges")
    for record in records:
        record["graph_construction"] = "fitting supervised complementary products with fixed 32-candidate pools"
    return graphs, arrays, records


def _scale_block(raw, kind):
    """Apply inherited fitting-only standardization, including safe zero-width controls."""
    if raw[0].shape[1]:
        return e8.fit_block(raw, kind)
    normalized = tuple(np.asarray(value, dtype=np.float64).copy() for value in raw)
    transform = {key: np.zeros(0, dtype=np.uint8 if key in ("column_constant", "column_floored") else np.float64)
                 for key in ("column_center", "column_raw_sd", "column_scale", "column_constant", "column_floored")}
    record = {"context_kind": kind, "source_dim": 0, "projection": "none", "constant_columns": 0,
              "floored_columns": 0, "fit_score_max_abs_mean": 0.0,
              "transform_sha256": e8.mapping_hash({key: e8.array_hash(value) for key, value in transform.items()}),
              "fit_features_sha256": e8.array_hash(normalized[0])}
    return normalized, record, transform


def build_features(designs, bases, support, discovery, graphs):
    """Build shared A and raw product/quadratic extensions with fitting-only scaling."""
    designs = tuple(_finite_array(value, 2, "prepared role design") for value in designs)
    bases = tuple(_finite_array(value, 1, "prepared role backbone") for value in bases)
    support = np.asarray(support, dtype=np.int64)
    if len(designs) != 3 or len(bases) != 3 or any(x.shape[1] != designs[0].shape[1] or len(x) != len(b) for x, b in zip(designs, bases)):
        raise ValueError("expected aligned fitting, validation and scoring feature roles")
    used = discovery["outside_sources"]
    endpoints = np.concatenate((support, used))
    cpgs = discovery["screen_cpgs"]
    raw = {"additive": tuple(np.column_stack((x[:, endpoints], b)) for x, b in zip(designs, bases)),
           "endpoint_squares": tuple(np.square(x[:, endpoints]) for x in designs)}
    arrays = {"additive__feature_positions": np.concatenate((endpoints, [-1])).astype(np.int64),
              "additive__feature_ids": np.concatenate((cpgs[endpoints], ["__frozen_transformed_B__"])),
              "endpoint_squares__feature_positions": endpoints.copy(),
              "endpoint_squares__feature_ids": cpgs[endpoints].copy()}
    anchor_lookup = {int(column): index for index, column in enumerate(support)}
    real_source, real_target = e8.validate_edges(graphs["real"], designs[0].shape[1], support)
    if (real_target > 1).any() or set(np.flatnonzero(real_source)) != set(used.tolist()):
        raise ValueError("selected products do not have one partner per active anchor and the declared U")
    for graph_key, kind in (("real", "out_selected"), ("rew0", "out_rew0"), ("rew1", "out_rew1")):
        edges = graphs[graph_key]
        source_degree, target_degree = e8.validate_edges(edges, designs[0].shape[1], support)
        if not np.array_equal(source_degree, real_source) or not np.array_equal(target_degree, real_target):
            raise ValueError("product controls changed source usage or anchor degrees")
        sources = np.full(len(support), -1, dtype=np.int64)
        for source, target in edges:
            sources[anchor_lookup[int(target)]] = source
        active = sources >= 0
        values = []
        for x in designs:
            product = np.zeros((len(x), len(support)), dtype=np.float64)
            product[:, active] = x[:, support[active]] * x[:, sources[active]]
            values.append(product)
        raw[kind] = tuple(values)
        arrays[kind + "__feature_source_positions"] = sources
        arrays[kind + "__feature_target_positions"] = support.copy()
    pairs = discovery["within_pairs"]
    raw["within_s"] = tuple(x[:, pairs[:, 0]] * x[:, pairs[:, 1]] for x in designs)
    arrays["within_s__feature_pairs"] = pairs.copy()
    blocks, records = {}, []
    for kind in BLOCK_KINDS:
        blocks[kind], record, transform = _scale_block(raw[kind], kind)
        record.update({"feature_construction": "shared X_S,X_U,B" if kind == "additive" else
                       "unique endpoint squares X_S^2,X_U^2" if kind == "endpoint_squares" else "raw products; no residualization",
                       "n_additive_features": len(endpoints) + 1, "n_selected_outside_sources": len(used)})
        records.append(record)
        arrays.update({kind + "__" + key: value for key, value in transform.items()})
    return blocks, records, arrays


def _path_predictions(features, coefficients, base, y_sd, off):
    """Evaluate validation candidates while retaining the exact original off prediction."""
    return np.asarray([np.asarray(off).copy() if index == 0 else e8.horvath_inverse(base + y_sd * (features @ beta))
                       for index, beta in enumerate(coefficients)], dtype=np.float64)


@threadpool_limits.wrap(limits=e8.BLAS_THREADS, user_api="blas")
def fit_joint_paths(blocks, residual, base_val, age_val, y_sd, off_val):
    """Fit A once and select each extension from off, nine cached A, nine joint fits."""
    if set(blocks) != set(BLOCK_KINDS) or not np.isfinite(y_sd) or y_sd <= 0:
        raise ValueError("invalid E10 blocks or target scale")
    residual = _finite_array(residual, 1, "fitting residual")
    base_val, age_val, off_val = (_finite_array(value, 1, name) for value, name in (
        (base_val, "validation backbone"), (age_val, "validation ages"), (off_val, "cached validation predictions")))
    additive = blocks["additive"]
    coefficients_a, records_a, selected_a = e8.fit_ridge_path(
        additive[0], residual, additive[1], base_val, age_val, y_sd, off_val)
    predictions_a = _path_predictions(additive[1], coefficients_a, base_val, y_sd, off_val)
    choices, path_records, path_arrays = {}, [], {}
    for kind in BLOCK_KINDS:
        width_a = additive[0].shape[1]
        if kind == "additive":
            coefficients, records, predictions = coefficients_a.copy(), [dict(row) for row in records_a], predictions_a.copy()
            z_fit, z_val, width_e = additive[0], additive[1], 0
            for index, row in enumerate(records):
                row.update({"candidate_family": "off" if index == 0 else "additive", "source_candidate_index": index,
                            "stationarity_space": "none" if index == 0 else "additive"})
        else:
            width_e = blocks[kind][0].shape[1]
            z_fit = np.column_stack((additive[0], blocks[kind][0]))
            z_val = np.column_stack((additive[1], blocks[kind][1]))
            if width_e:
                coefficients_j, records_j, _ = e8.fit_ridge_path(z_fit, residual, z_val, base_val, age_val, y_sd, off_val)
                predictions_j = _path_predictions(z_val, coefficients_j, base_val, y_sd, off_val)
            else:
                coefficients_j, records_j, predictions_j = coefficients_a.copy(), [dict(row) for row in records_a], predictions_a.copy()
            coefficients = np.zeros((19, width_a + width_e), dtype=np.float64)
            coefficients[:10, :width_a] = coefficients_a
            coefficients[10:] = coefficients_j[1:]
            predictions = np.concatenate((predictions_a.copy(), predictions_j[1:]), axis=0)
            records = []
            for index in range(19):
                source_index = index if index < 10 else index - 9
                family = "off" if index == 0 else "additive" if index < 10 else "joint"
                row = dict(records_a[source_index] if index < 10 else records_j[source_index])
                row.update({"candidate_index": index, "candidate_family": family, "source_candidate_index": source_index,
                            "candidate": "off" if index == 0 else family + "_" + row["candidate"],
                            "stationarity_space": "none" if index == 0 else family})
                records.append(row)
        # Every cached candidate's MAE comes from the exact cached age predictions.
        for index, row in enumerate(records):
            actual = float(np.abs(predictions[index] - age_val).mean())
            if actual != row["val_mae_pooled"]:
                raise ValueError("ridge path prediction cache changed its validation MAE")
        selected = int(np.argmin([row["val_mae_pooled"] for row in records]))
        for index, row in enumerate(records):
            row.update({"selected": index == selected, "context_kind": kind,
                        "n_additive_features": width_a, "n_extension_features": width_e})
        beta, record = coefficients[selected].copy(), records[selected]
        if record["candidate_family"] in ("off", "additive"):
            source_beta = coefficients_a[record["source_candidate_index"]]
            fit_correction, val_correction = additive[0] @ source_beta, additive[1] @ source_beta
        else:
            fit_correction, val_correction = z_fit @ beta, z_val @ beta
        choices[kind] = {"beta": beta, "record": dict(record), "selected_index": selected,
                         "val_predictions": predictions[selected].copy(), "fit_correction": fit_correction,
                         "val_correction": val_correction, "coefficient_path": coefficients,
                         "val_prediction_path": predictions, "n_additive_features": width_a,
                         "n_extension_features": width_e}
        path_records.extend(records)
        path_arrays.update({kind + "__coefficient_path": coefficients,
                            kind + "__selected_coefficients": beta,
                            kind + "__validation_prediction_path": predictions})
    if choices["additive"]["selected_index"] != selected_a or len(path_records) != 105:
        raise AssertionError("shared additive path selection or fixed path count changed")
    return choices, path_records, path_arrays


@threadpool_limits.wrap(limits=e8.BLAS_THREADS, user_api="blas")
def predict_choices(choices, blocks, base_score, y_sd, off_score):
    """Evaluate only fixed selected score heads, caching every actually used A solution."""
    if set(choices) != set(BLOCK_KINDS):
        raise ValueError("all head choices must be fixed before scoring")
    base = _finite_array(base_score, 1, "scoring backbone")
    off = _finite_array(off_score, 1, "cached scoring predictions")
    additive = blocks["additive"][2]
    if base.shape != off.shape or additive.shape[0] != len(base):
        raise ValueError("scoring row misalignment")
    cache = {0: (off.copy(), np.zeros(len(off), dtype=np.float64))}
    predictions, corrections = {}, {}
    for kind in BLOCK_KINDS:
        choice, row = choices[kind], choices[kind]["record"]
        if row["candidate_family"] in ("off", "additive"):
            index = row["source_candidate_index"]
            if index not in cache:
                correction = additive @ choices["additive"]["coefficient_path"][index]
                cache[index] = (e8.horvath_inverse(base + y_sd * correction), correction)
            prediction, correction = cache[index]
        else:
            design = np.column_stack((additive, blocks[kind][2]))
            correction = design @ choice["beta"]
            prediction = e8.horvath_inverse(base + y_sd * correction)
        predictions[kind], corrections[kind] = prediction.copy(), correction.copy()
        if not np.isfinite(prediction).all() or not np.isfinite(correction).all():
            raise FloatingPointError("nonfinite selected correction prediction")
    return predictions, corrections


def self_check():
    """Run generated-only algebra, discovery, feature and shared-path regression checks."""
    rng = np.random.default_rng(20261108)
    x = rng.normal(size=(160, 40))
    support = np.arange(8, dtype=np.int64)
    names = np.asarray([f"cg{1000 + p:05d}" for p in range(40)])
    base = 0.3 * x[:, 0] ** 2 + 0.4 * x[:, 1]
    residual = x[:, 0] * x[:, 8] + 0.1 * rng.normal(size=len(x))
    q, _, diag = conditioning_basis(x, base, support)
    targets, sources = np.asarray([0, 1, 3]), np.asarray([8, 15, 34])
    stats = score_candidates(x, residual, q, targets, sources, "outside")
    for k, (target, source) in enumerate(zip(targets, sources)):
        d = np.column_stack((np.ones(len(x)), x[:, support], base, x[:, source]))
        h = x[:, target] * x[:, source]
        z = h - d @ np.linalg.lstsq(d, h, rcond=RANK_TOL)[0]
        expected = float((z @ residual) ** 2 / (2 * len(x) * (z @ z)))
        np.testing.assert_allclose(stats["gain"][k], expected, rtol=1e-10, atol=1e-14)
    checks = {"direct_projection_score_equality": True}
    batched = score_candidates(x, residual, q, np.tile(targets, 171), np.tile(sources, 171), "outside")
    np.testing.assert_allclose(batched["gain"], np.tile(stats["gain"], 171), rtol=1e-11, atol=1e-14)
    checks["multiple_256_column_batches"] = True
    duplicate = x.copy()
    duplicate[:, 8] = base
    duplicate_stats = score_candidates(duplicate, residual, q, [0], [8], "outside")
    assert not duplicate_stats["source_direction_used"][0]
    d = np.column_stack((np.ones(len(x)), x[:, support], base))
    h = duplicate[:, 0] * duplicate[:, 8]
    z = h - d @ np.linalg.lstsq(d, h, rcond=RANK_TOL)[0]
    np.testing.assert_allclose(duplicate_stats["gain"][0], (z @ residual) ** 2 / (2 * len(x) * (z @ z)), rtol=1e-10)
    checks["duplicate_outside_backbone_rank_handling"] = True
    additive_target = 3 + 2 * x[:, 2] - 0.5 * x[:, 8]
    null = score_candidates(x, additive_target - base, q, [0], [8], "outside")
    assert null["gain"][0] < 1e-24
    # The actual backbone sees only S: an outside duplicate of x0 creates x0^2.
    # Omitting B then rewards correction of its S-only nonlinear error even when
    # the age target is purely additive. Including B removes this exact product.
    duplicate_support = x.copy()
    duplicate_support[:, 8] = x[:, 0]
    additive_residual = 3 + 2 * x[:, 0] - base
    q_with, _, _ = conditioning_basis(duplicate_support, base, support)
    q_without, _, _ = conditioning_basis(duplicate_support, np.zeros(len(x)), support)
    controlled = score_candidates(duplicate_support, additive_residual, q_with, [0], [8], "outside")
    uncontrolled = score_candidates(duplicate_support, additive_residual, q_without, [0], [8], "outside")
    assert not controlled["valid"][0] and uncontrolled["gain"][0] > 0.01
    assert not controlled["source_direction_used"][0] and controlled["gain"][0] == 0
    checks["additive_target_null_and_S_only_backbone_duplicate_counterexample"] = True
    represented = score_candidates(x, x[:, 4], q, targets, sources, "outside")
    assert represented["gain"].max() < 1e-24
    checks["another_support_main_effect_is_conditioned"] = True
    discovery = discover_products(x, base, residual, names, support, 0, 0)
    repeated = discover_products(x, base, residual, names, support, 0, 0)
    assert discovery["candidate_records"] == repeated["candidate_records"]
    assert (8, 0) in set(map(tuple, discovery["outside_edges"]))
    permutation = rng.permutation(x.shape[1])
    inverse = np.argsort(permutation)
    permuted = discover_products(x[:, permutation], base, residual, names[permutation], inverse[support], 0, 0)
    actual_ids = {(str(names[a]), str(names[b])) for a, b in discovery["outside_edges"]}
    permuted_ids = {(str(names[permutation[a]]), str(names[permutation[b]])) for a, b in permuted["outside_edges"]}
    assert actual_ids == permuted_ids
    reordered_support = np.asarray([3, 0, 6, 1, 7, 2, 5, 4], dtype=np.int64)
    reordered = discover_products(x, base, residual, names, reordered_support, 0, 0)
    expected_rng = np.random.default_rng(OUTSIDE_SEED_BASE)
    expected_pool = np.arange(8, 40, dtype=np.int64)
    outside_rows = [row for row in reordered["candidate_records"] if row["family"] == "outside"]
    for anchor_index, anchor in enumerate(reordered_support):
        rows = outside_rows[32 * anchor_index:32 * (anchor_index + 1)]
        assert [row["target_position"] for row in rows] == [int(anchor)] * 32
        assert [row["source_position"] for row in rows] == expected_rng.choice(expected_pool, 32, replace=False).tolist()
    small_outside = discover_products(x[:, :11], base, residual, names[:11], support, 0, 0)
    assert small_outside["diagnostics"]["outside_candidate_rows"] == 3 * len(support)
    deduplicated = discover_products(x, np.zeros(len(x)), x[:, 0] * x[:, 1], names, support[:2], 0, 0)
    assert len(deduplicated["within_directed_pairs"]) == 2
    np.testing.assert_array_equal(deduplicated["within_pairs"], [[0, 1]])
    tie = discover_products(x, base, np.zeros(len(x)), names, support, 0, 0)
    for family in ("outside", "within_s"):
        for target in names[support]:
            eligible = [r for r in tie["candidate_records"] if r["family"] == family and r["target_id"] == target and r["valid"]]
            selected = [r for r in eligible if r["selected"]]
            if eligible:
                assert len(selected) == 1 and selected[0]["source_id"] == min(r["source_id"] for r in eligible)
    checks.update({"deterministic_pools_and_ID_ties": True, "canonical_panel_permutation": True,
                   "independent_interaction_selected": True, "inherited_anchor_order_and_small_pools": True,
                   "within_S_unordered_deduplication": True})
    zero = discover_products(np.zeros_like(x), np.zeros(len(x)), np.ones(len(x)), names, support, 0, 0)
    assert len(zero["outside_edges"]) == 0 and len(zero["within_pairs"]) == 0
    assert zero["diagnostics"]["outside_no_valid_anchors"] == len(support)
    one = discover_products(x, base, residual, names, support[:1], 0, 0)
    assert one["diagnostics"]["within_s_candidate_rows"] == 0 and len(one["within_pairs"]) == 0
    checks["zero_constant_and_empty_within_cases"] = True
    # A deterministic graph fixture keeps this algebra test independent of screen winners.
    fixture = dict(discovery)
    fixture["outside_edges"] = np.column_stack((np.arange(8, 16), support)).astype(np.int64)
    fixture["outside_sources"] = np.arange(8, 16, dtype=np.int64)
    graphs, _, _ = make_selected_graphs(fixture, x.shape[1], support, 0, 0)
    designs = (x, rng.normal(size=(45, 40)), rng.normal(size=(35, 40)))
    bases = (base, 0.3 * designs[1][:, 0] ** 2, 0.3 * designs[2][:, 0] ** 2)
    blocks, records, arrays = build_features(designs, bases, support, fixture, graphs)
    np.testing.assert_allclose(blocks["out_selected"][0],
                               (x[:, support] * x[:, np.arange(8, 16)] - arrays["out_selected__column_center"]) /
                               arrays["out_selected__column_scale"], rtol=0, atol=0)
    altered, _, altered_arrays = build_features((x, designs[1] + 17, designs[2] - 41),
                                               (base, bases[1] + 9, bases[2] - 19), support, fixture, graphs)
    for kind in BLOCK_KINDS:
        assert np.array_equal(blocks[kind][0], altered[kind][0])
        for field in ("column_center", "column_scale", "column_constant"):
            assert np.array_equal(arrays[kind + "__" + field], altered_arrays[kind + "__" + field])
    checks.update({"raw_product_basis_preserved": True, "fit_only_transforms": True, "simple_degree_preserving_rewires": True})
    age_val = e8.horvath_inverse(bases[1] + 0.2 * blocks["out_selected"][1][:, 0])
    off_val = e8.horvath_inverse(bases[1])
    choices, paths, path_arrays = fit_joint_paths(blocks, residual, bases[1], age_val, 1.0, off_val)
    assert len(paths) == 105 and len(choices) == 6
    for kind in EXTENSION_KINDS:
        np.testing.assert_array_equal(choices[kind]["val_prediction_path"][:10], choices["additive"]["val_prediction_path"])
        selected = int(np.argmin(np.abs(choices[kind]["val_prediction_path"] - age_val).mean(axis=1)))
        assert choices[kind]["selected_index"] == selected
        zf = np.column_stack((blocks["additive"][0], blocks[kind][0]))
        zv = np.column_stack((blocks["additive"][1], blocks[kind][1]))
        direct, direct_records, _ = e8.fit_ridge_path(zf, residual, zv, bases[1], age_val, 1, off_val)
        np.testing.assert_array_equal(choices[kind]["coefficient_path"][10:], direct[1:])
        assert [r["val_mae_pooled"] for r in paths if r["context_kind"] == kind][10:] == [r["val_mae_pooled"] for r in direct_records][1:]
    off_score = e8.horvath_inverse(bases[2])
    predictions, corrections = predict_choices(choices, blocks, bases[2], 1, off_score)
    assert all(np.isfinite(v).all() for v in predictions.values())
    exact_a_target = choices["additive"]["val_prediction_path"][4].copy()
    fallback_choices, _, _ = fit_joint_paths(blocks, residual, bases[1], exact_a_target, 1, off_val)
    assert all(choice["record"]["candidate_family"] == "additive"
               and choice["record"]["source_candidate_index"] == 4 for choice in fallback_choices.values())
    cached_predictions, cached_corrections = predict_choices(fallback_choices, blocks, bases[2], 1, off_score)
    for kind in BLOCK_KINDS:
        np.testing.assert_array_equal(cached_predictions[kind], cached_predictions["additive"])
        np.testing.assert_array_equal(cached_corrections[kind], cached_corrections["additive"])
    off_choices, _, _ = fit_joint_paths(blocks, residual, bases[1], off_val, 1, off_val)
    assert all(choice["selected_index"] == 0 for choice in off_choices.values())
    all_off, _ = predict_choices(off_choices, blocks, bases[2], 1, off_score)
    assert all(np.array_equal(value, off_score) for value in all_off.values())
    zero_extension = dict(blocks)
    zero_extension["within_s"] = tuple(np.zeros((len(value), 0)) for value in designs)
    empty_choices, _, _ = fit_joint_paths(zero_extension, residual, bases[1], age_val, 1, off_val)
    assert empty_choices["within_s"]["selected_index"] < 10
    checks.update({"full_path_decision_equality": True, "joint_raw_ridge_coefficients": True,
                   "exact_shared_A_and_off_predictions": True, "zero_width_extension": True,
                   "path_rows": len(paths), "candidate_rows": len(discovery["candidate_records"]),
                   "conditioning_rank": diag["conditioning_rank"]})
    return {"valid": True, "generated_data_only": True, "checks": checks,
            "script_sha256": e8.sha256(__file__)}


def main(argv=None):
    """Expose only a generated-data self-check, with no project-data execution option."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-check-only", action="store_true", required=True)
    parser.parse_args(argv)
    print(json.dumps(self_check(), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
