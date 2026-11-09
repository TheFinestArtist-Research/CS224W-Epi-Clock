"""E14 fixed fitting-participant retrieval without query ages or learned metrics.

This module reads no project files and runs no neural fitting. The fitting bank
is immutable, and each query is processed independently by direct distances.
The CLI performs generated mathematical checks only.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

K = 32
ALPHA_GRID = np.asarray([0.0, .02, .05, .10, .15, .20, .30, .50, 1.0], dtype=np.float64)
KINDS = ("target", "mlp_pred", "scalar_b_target", "cohort_mean_target", "perm0", "perm1", "global_target_mean")
PERMUTATION_SEED_BASES = (91000, 92000)
BLAS_THREADS = 4


def array_hash(value):
    """Hash shape, dtype and contiguous bytes using the inherited convention."""
    value = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(json.dumps([list(value.shape), value.dtype.str], separators=(",", ":")).encode())
    digest.update(value.tobytes())
    return digest.hexdigest()


def mapping_hash(value):
    """Hash canonical finite JSON without relying on dictionary insertion order."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def prepared_matrix(value, name):
    """Copy a finite prepared floating matrix while preserving its original dtype."""
    value = np.asarray(value)
    if (value.ndim != 2 or not value.shape[0] or not value.shape[1]
            or value.dtype not in (np.dtype(np.float32), np.dtype(np.float64)) or not np.isfinite(value).all()):
        raise ValueError("invalid " + name + "; expected nonempty finite float32/float64 matrix")
    return np.array(value, copy=True, order="C")


def finite_vector(value, length, name):
    """Copy a finite, aligned numerical vector into float64."""
    value = np.asarray(value, dtype=np.float64)
    if value.shape != (length,) or not np.isfinite(value).all():
        raise ValueError("invalid " + name)
    return value.copy()


def row_identities(value, length, name):
    """Require unique nonnegative int64 global row identifiers without reordering."""
    value = np.asarray(value)
    if (value.dtype != np.int64 or value.shape != (length,) or (value < 0).any()
            or len(np.unique(value)) != length):
        raise ValueError("invalid " + name)
    return value.copy()


def cohort_identities(value, length, name):
    """Copy aligned cohort strings and reject missing/empty identities."""
    value = np.asarray(value, dtype=str)
    if value.shape != (length,) or any(item in ("", "None", "nan", "<NA>") for item in value.tolist()):
        raise ValueError("invalid " + name)
    return value.copy()


def quantile_summary(value):
    """Summarize a nonempty finite array with fixed linear quantiles."""
    value = np.asarray(value, dtype=np.float64)
    if not value.size or not np.isfinite(value).all():
        raise ValueError("invalid diagnostic values")
    names = ("minimum", "q25", "median", "q75", "maximum")
    values = np.quantile(value, [0, .25, .5, .75, 1], method="linear")
    return {name: float(item) for name, item in zip(names, values)}


def freeze_arrays(arrays):
    """Make saved numeric/string arrays read-only before returning them."""
    for value in arrays.values():
        value.setflags(write=False)


def permutation_arrays(target, rows, cohorts, labels, seed, fold):
    """Create two once-per-bank PCG64 target assignments within fitting cohorts."""
    arrays, records = {}, []
    for repeat, base in enumerate(PERMUTATION_SEED_BASES):
        actual_seed = base + 1000 * seed + fold
        rng = np.random.Generator(np.random.PCG64(actual_seed))
        mapping = np.arange(len(target), dtype=np.int64)
        by_cohort = []
        for label in labels:
            local = np.flatnonzero(cohorts == label)
            # Existing bank order is part of the recipe; do not resort by row ID.
            mapping[local] = rng.permutation(local)
            by_cohort.append({"cohort": str(label), "n_rows": len(local),
                              "fixed_indices": int(np.count_nonzero(mapping[local] == local)),
                              "changed_targets": int(np.count_nonzero(target[mapping[local]] != target[local]))})
        if (not np.array_equal(np.sort(mapping), np.arange(len(target)))
                or not np.array_equal(cohorts[mapping], cohorts)):
            raise AssertionError("invalid within-cohort permutation")
        prefix = f"bank__permutation_{repeat}_"
        arrays.update({prefix + "source_local": mapping,
                       prefix + "source_global": rows[mapping],
                       prefix + "target": target[mapping],
                       prefix + "seed": np.asarray([actual_seed], dtype=np.int64)})
        records.append({"repeat": repeat, "seed": actual_seed,
                        "fixed_indices": int(np.count_nonzero(mapping == np.arange(len(target)))),
                        "changed_targets": int(np.count_nonzero(target[mapping] != target)),
                        "changed_target_fraction": float(np.mean(target[mapping] != target)),
                        "identity_permutation": bool(np.array_equal(mapping, np.arange(len(target)))),
                        "cohorts": by_cohort})
    records[1]["same_map_as_perm0"] = bool(np.array_equal(arrays["bank__permutation_0_source_local"],
                                                         arrays["bank__permutation_1_source_local"]))
    records[1]["same_values_as_perm0"] = bool(np.array_equal(arrays["bank__permutation_0_target"],
                                                            arrays["bank__permutation_1_target"]))
    return arrays, records


def nearest_arrays(bank_values, query_values, bank_rows, bank_codes, n_cohorts):
    """Retrieve fixed-k neighbors by direct float64 differences and complete sorting."""
    bank_values = np.ascontiguousarray(bank_values, dtype=np.float64)
    query_values = np.ascontiguousarray(query_values, dtype=np.float64)
    if (bank_values.ndim != 2 or query_values.ndim != 2 or bank_values.shape[1] != query_values.shape[1]
            or len(bank_values) < K or not len(query_values)
            or not np.isfinite(bank_values).all() or not np.isfinite(query_values).all()):
        raise ValueError("invalid distance geometry")
    n_query = len(query_values)
    local = np.empty((n_query, K), dtype=np.int64)
    selected_distances = np.empty((n_query, K), dtype=np.float64)
    boundary = np.empty(n_query, dtype=np.float64)
    boundary_total = np.empty(n_query, dtype=np.int64)
    boundary_selected = np.empty(n_query, dtype=np.int64)
    strictly_nearer = np.empty(n_query, dtype=np.int64)
    max_share = np.empty(n_query, dtype=np.float64)
    effective = np.empty(n_query, dtype=np.float64)
    represented = np.empty(n_query, dtype=np.int64)
    for query_index, query in enumerate(query_values):
        # No norm-minus-dot-product shortcut, partial selection, fitted metric,
        # or cross-query arithmetic enters this distance calculation.
        with np.errstate(over="raise", invalid="raise"):
            difference = bank_values - query
            distances = np.sum(difference * difference, axis=1, dtype=np.float64)
        if not np.isfinite(distances).all() or (distances < 0).any():
            raise FloatingPointError("nonfinite or negative squared distance")
        order = np.lexsort((bank_rows, distances))
        chosen = order[:K]
        local[query_index] = chosen
        selected_distances[query_index] = distances[chosen]
        threshold = distances[chosen[-1]]
        boundary[query_index] = threshold
        boundary_total[query_index] = np.count_nonzero(distances == threshold)
        strictly_nearer[query_index] = np.count_nonzero(distances < threshold)
        boundary_selected[query_index] = K - strictly_nearer[query_index]
        if not 0 < boundary_selected[query_index] <= boundary_total[query_index]:
            raise AssertionError("invalid boundary tie accounting")
        counts = np.bincount(bank_codes[chosen], minlength=n_cohorts)
        shares = counts.astype(np.float64) / K
        max_share[query_index] = shares.max()
        effective[query_index] = 1.0 / np.sum(shares * shares, dtype=np.float64)
        represented[query_index] = np.count_nonzero(counts)
    arrays = {"local": local, "global": bank_rows[local],
              "squared_distance": selected_distances,
              "weights": np.full((n_query, K), 1.0 / K, dtype=np.float64),
              "boundary_distance": boundary, "boundary_tie_total": boundary_total,
              "boundary_tie_selected": boundary_selected, "n_strictly_nearer": strictly_nearer,
              "max_cohort_share": max_share, "effective_cohorts": effective,
              "represented_cohorts": represented}
    diagnostic = {"n_queries": n_query, "k": K,
                  "distance_weighting": "equal selected edges; fixed32 edges per query",
                  "cohort_concentration_weighting": "equal queries",
                  "squared_distance_quantiles": quantile_summary(selected_distances),
                  "boundary_distance_quantiles": quantile_summary(boundary),
                  "max_cohort_share_quantiles": quantile_summary(max_share),
                  "effective_cohorts_quantiles": quantile_summary(effective),
                  "mean_max_cohort_share": float(max_share.mean()),
                  "mean_effective_cohorts": float(effective.mean()),
                  "queries_with_boundary_ties": int(np.count_nonzero(boundary_total > 1)),
                  "queries_with_excluded_boundary_ties": int(np.count_nonzero(boundary_total > boundary_selected)),
                  "maximum_boundary_tie_count": int(boundary_total.max()),
                  "arrays_sha256": mapping_hash({key: array_hash(value) for key, value in arrays.items()})}
    return arrays, diagnostic


@dataclass(frozen=True)
class FittingBank:
    """An immutable fitting bank; querying never records or learns from queries."""

    prepared_float64: np.ndarray
    arrays: dict

    @threadpool_limits.wrap(limits=BLAS_THREADS, user_api="blas")
    def query(self, query_S, query_B, query_global_rows, query_cohorts):
        """Return seven transformed messages and replay evidence without query ages."""
        query = prepared_matrix(query_S, "query prepared S")
        if query.shape[1] != self.prepared_float64.shape[1]:
            raise ValueError("query and fitting S widths differ")
        n_query = len(query)
        baseline = finite_vector(query_B, n_query, "query transformed baseline")
        rows = row_identities(query_global_rows, n_query, "query global rows")
        cohorts = cohort_identities(query_cohorts, n_query, "query cohorts")
        bank_rows, bank_cohorts = self.arrays["bank__global_rows"], self.arrays["bank__cohorts"]
        if np.intersect1d(rows, bank_rows).size or np.intersect1d(cohorts, bank_cohorts).size:
            raise ValueError("query and fitting bank overlap in rows or cohorts")
        bank_codes = self.arrays["bank__cohort_codes"]
        n_cohorts = len(self.arrays["bank__cohort_labels"])
        s_arrays, s_diag = nearest_arrays(self.prepared_float64, query, bank_rows, bank_codes, n_cohorts)
        bank_baseline = self.arrays["bank__baseline_transformed"]
        b_arrays, b_diag = nearest_arrays(bank_baseline[:, None], baseline[:, None], bank_rows, bank_codes, n_cohorts)
        target = self.arrays["bank__transformed_target"]
        s_local, b_local = s_arrays["local"], b_arrays["local"]
        values = {
            "target": target[s_local].mean(axis=1),
            "mlp_pred": bank_baseline[s_local].mean(axis=1),
            "scalar_b_target": target[b_local].mean(axis=1),
            "cohort_mean_target": self.arrays["bank__cohort_target_assignment"][s_local].mean(axis=1),
            "perm0": self.arrays["bank__permutation_0_target"][s_local].mean(axis=1),
            "perm1": self.arrays["bank__permutation_1_target"][s_local].mean(axis=1),
            "global_target_mean": np.full(n_query, self.arrays["bank__global_target_mean"][0], dtype=np.float64),
        }
        if tuple(values) != KINDS or any(value.shape != (n_query,) or not np.isfinite(value).all() for value in values.values()):
            raise FloatingPointError("invalid transformed retrieval values")
        arrays = {"prepared_S": query, "baseline_transformed": baseline,
                  "global_rows": rows, "cohorts": cohorts,
                  "neighbor_target_minus_mlp_pred": (target[s_local] - bank_baseline[s_local]).mean(axis=1)}
        arrays.update({"neighbors_S__" + key: value for key, value in s_arrays.items()})
        arrays.update({"neighbors_B__" + key: value for key, value in b_arrays.items()})
        arrays.update({"value__" + kind: value for kind, value in values.items()})
        diagnostics = {"n_queries": n_query, "n_fit": len(bank_rows), "n_S": query.shape[1],
                       "prepared_dtype": query.dtype.str, "math_dtype": "float64", "k": K,
                       "query_ages_received": False, "geometry": {"S": s_diag, "B": b_diag},
                       "target_minus_mlp_message_mean": float(arrays["neighbor_target_minus_mlp_pred"].mean()),
                       "target_minus_mlp_message_rms": float(np.sqrt(np.mean(arrays["neighbor_target_minus_mlp_pred"] ** 2))),
                       "arrays_sha256": mapping_hash({key: array_hash(value) for key, value in arrays.items()})}
        freeze_arrays(arrays)
        return values, arrays, diagnostics


@threadpool_limits.wrap(limits=BLAS_THREADS, user_api="blas")
def fit_bank(fit_S, T_fit, B_fit, fit_global_rows, fit_cohorts, seed, fold):
    """Build fixed values and permutations from fitting participants alone."""
    prepared = prepared_matrix(fit_S, "fitting prepared S")
    n_fit = len(prepared)
    if n_fit < K:
        raise ValueError("fitting bank contains fewer than32 rows; fixed k cannot change")
    if seed not in (0, 1, 2) or fold not in (0, 1, 2, 3, 4) or int(seed) != seed or int(fold) != fold:
        raise ValueError("invalid inherited seed/fold identity")
    seed, fold = int(seed), int(fold)
    target = finite_vector(T_fit, n_fit, "fitting transformed target")
    baseline = finite_vector(B_fit, n_fit, "fitting transformed baseline")
    rows = row_identities(fit_global_rows, n_fit, "fitting global rows")
    cohorts = cohort_identities(fit_cohorts, n_fit, "fitting cohorts")
    labels, codes = np.unique(cohorts, return_inverse=True)
    codes = codes.astype(np.int64)
    cohort_means = np.asarray([target[cohorts == label].mean() for label in labels], dtype=np.float64)
    global_mean = np.asarray([target.mean()], dtype=np.float64)
    if not np.isfinite(cohort_means).all() or not np.isfinite(global_mean).all():
        raise FloatingPointError("nonfinite transformed target mean")
    arrays = {"bank__prepared_S": prepared, "bank__transformed_target": target,
              "bank__baseline_transformed": baseline, "bank__global_rows": rows,
              "bank__cohorts": cohorts, "bank__cohort_labels": labels,
              "bank__cohort_codes": codes, "bank__cohort_mean_target": cohort_means,
              "bank__cohort_target_assignment": cohort_means[codes],
              "bank__global_target_mean": global_mean,
              "retrieval_k": np.asarray([K], dtype=np.int64), "alpha_grid": ALPHA_GRID.copy()}
    perm_arrays, perm_records = permutation_arrays(target, rows, cohorts, labels, seed, fold)
    arrays.update(perm_arrays)
    diagnostics = {"n_fit": n_fit, "n_S": prepared.shape[1], "n_cohorts": len(labels),
                   "prepared_dtype": prepared.dtype.str, "math_dtype": "float64", "k": K,
                   "seed": seed, "fold": fold, "blas_threads": BLAS_THREADS,
                   "alpha_grid": ALPHA_GRID.tolist(), "value_scale": "Horvath transformed age",
                   "permutations": perm_records,
                   "arrays_sha256": mapping_hash({key: array_hash(value) for key, value in arrays.items()})}
    prepared_float64 = np.array(prepared, dtype=np.float64, copy=True, order="C")
    prepared_float64.setflags(write=False)
    freeze_arrays(arrays)
    return FittingBank(prepared_float64, arrays), arrays, diagnostics


def self_check():
    """Verify the fixed geometry and value rules using independently generated data."""
    from io import BytesIO

    rng = np.random.default_rng(67219)
    fit = rng.normal(size=(80, 6)).astype(np.float32)
    target = rng.integers(-3, 10, size=len(fit)).astype(np.float64)
    baseline = target + rng.normal(size=len(fit)) * .4
    rows = rng.permutation(np.arange(100, 180, dtype=np.int64))
    cohorts = np.asarray([f"fit_{j % 10}" for j in range(len(fit))])
    bank, bank_arrays, bank_diagnostics = fit_bank(fit, target, baseline, rows, cohorts, 1, 2)
    query = (rng.normal(size=(7, 6)) + .3).astype(np.float32)
    query_base = rng.normal(size=len(query)) * 3
    query_rows = np.arange(10000, 10000 + len(query), dtype=np.int64)
    query_cohorts = np.asarray([f"query_{j % 2}" for j in range(len(query))])
    values, arrays, diagnostics = bank.query(query, query_base, query_rows, query_cohorts)
    assert tuple(values) == KINDS
    assert bank_arrays["bank__prepared_S"].dtype == fit.dtype and arrays["prepared_S"].dtype == query.dtype
    assert all(not value.flags.writeable for value in bank_arrays.values())
    assert all(not value.flags.writeable for value in arrays.values())
    # A scalar Python reference has a different implementation from the array
    # subtraction/summation path while testing the same declared geometry.
    for query_index in range(len(query)):
        distances = [sum((float(left) - float(right)) ** 2 for left, right in zip(point, query[query_index]))
                     for point in fit]
        expected = sorted(range(len(fit)), key=lambda j: (distances[j], int(rows[j])))[:K]
        np.testing.assert_array_equal(arrays["neighbors_S__local"][query_index], expected)
        np.testing.assert_allclose(arrays["neighbors_S__squared_distance"][query_index],
                                   np.asarray(distances)[expected], atol=2e-14, rtol=1e-15)
    np.testing.assert_array_equal(arrays["neighbors_S__weights"], np.full((len(query), K), 1.0 / K))
    np.testing.assert_allclose(values["target"] - values["mlp_pred"], arrays["neighbor_target_minus_mlp_pred"], atol=2e-15, rtol=0)
    for alpha in ALPHA_GRID:
        direct = (1 - alpha) * query_base + alpha * values["target"]
        decomposed = (query_base + alpha * arrays["neighbor_target_minus_mlp_pred"]
                      + alpha * (values["mlp_pred"] - query_base))
        np.testing.assert_allclose(direct, decomposed, atol=3e-15, rtol=1e-14)
    np.testing.assert_array_equal((1 - ALPHA_GRID[-1]) * query_base + ALPHA_GRID[-1] * values["target"], values["target"])
    for repeat, base in enumerate(PERMUTATION_SEED_BASES):
        mapping = bank_arrays[f"bank__permutation_{repeat}_source_local"]
        np.testing.assert_array_equal(np.sort(mapping), np.arange(len(fit)))
        np.testing.assert_array_equal(cohorts[mapping], cohorts)
        np.testing.assert_array_equal(bank_arrays[f"bank__permutation_{repeat}_target"], target[mapping])
        assert bank_arrays[f"bank__permutation_{repeat}_seed"][0] == base + 1000 + 2
    # Query permutation and chunking must preserve every per-query numeric and
    # identity array exactly, not merely their averages.
    order = np.asarray([5, 1, 6, 0, 3, 4, 2])
    reordered = bank.query(query[order], query_base[order], query_rows[order], query_cohorts[order])
    for key, value in arrays.items():
        np.testing.assert_array_equal(reordered[1][key], value[order])
    first = bank.query(query[:3], query_base[:3], query_rows[:3], query_cohorts[:3])
    second = bank.query(query[3:], query_base[3:], query_rows[3:], query_cohorts[3:])
    for key, value in arrays.items():
        np.testing.assert_array_equal(np.concatenate((first[1][key], second[1][key])), value)
    assert bank_diagnostics["arrays_sha256"] == mapping_hash({key: array_hash(value) for key, value in bank_arrays.items()})
    # Geometry uses global row IDs for ties; reordering a bank must not change
    # selected identities. Permutation maps intentionally use the fixed bank order.
    bank_order = rng.permutation(len(fit))
    reordered_bank = fit_bank(fit[bank_order], target[bank_order], baseline[bank_order],
                              rows[bank_order], cohorts[bank_order], 1, 2)[0]
    reordered_query = reordered_bank.query(query, query_base, query_rows, query_cohorts)
    for geometry in ("S", "B"):
        for key in ("global", "squared_distance", "weights", "max_cohort_share", "effective_cohorts"):
            np.testing.assert_array_equal(reordered_query[1][f"neighbors_{geometry}__{key}"], arrays[f"neighbors_{geometry}__{key}"])
    for kind in ("target", "mlp_pred", "scalar_b_target"):
        np.testing.assert_array_equal(reordered_query[0][kind], values[kind])
    # Force a tie spanning the32nd boundary and an entirely constant scalar B.
    tied_fit = np.r_[np.zeros(31), np.ones(9)][:, None]
    tied_rows = np.arange(40, dtype=np.int64)[::-1].copy()
    tied_bank = fit_bank(tied_fit, np.arange(40, dtype=np.float64), np.zeros(40),
                         tied_rows, np.full(40, "fitting"), 0, 0)[0]
    tied = tied_bank.query(np.zeros((1, 1)), np.zeros(1), np.asarray([1000], dtype=np.int64), np.asarray(["new"]))
    np.testing.assert_array_equal(tied[1]["neighbors_S__global"][0], np.r_[np.arange(9, 40), 0])
    assert tied[1]["neighbors_S__n_strictly_nearer"][0] == 31
    assert tied[1]["neighbors_S__boundary_tie_total"][0] == 9
    assert tied[1]["neighbors_S__boundary_tie_selected"][0] == 1
    np.testing.assert_array_equal(tied[1]["neighbors_B__global"][0], np.arange(32))
    assert tied[1]["neighbors_B__boundary_tie_total"][0] == 40
    assert tied[1]["neighbors_B__boundary_tie_selected"][0] == 32
    assert tied[1]["neighbors_S__max_cohort_share"][0] == tied[1]["neighbors_S__effective_cohorts"][0] == 1
    # Direct differences retain tiny separation despite a large common offset.
    near = np.column_stack((1e8 + np.arange(40) * 1e-6, 1e8 - np.arange(40) * 3e-6))
    near_query = np.asarray([[1e8 + 7.5e-6, 1e8 - 22.5e-6]])
    near_bank = fit_bank(near, np.arange(40, dtype=np.float64), np.arange(40, dtype=np.float64),
                         np.arange(40, dtype=np.int64), np.full(40, "fitting"), 0, 0)[0]
    near_output = near_bank.query(near_query, np.asarray([7.5]), np.asarray([1000], dtype=np.int64), np.asarray(["new"]))
    reference_distance = np.asarray([sum((float(left) - float(right)) ** 2 for left, right in zip(row, near_query[0])) for row in near])
    near_expected = np.lexsort((np.arange(40), reference_distance))[:32]
    np.testing.assert_array_equal(near_output[1]["neighbors_S__local"][0], near_expected)
    np.testing.assert_array_equal(near_output[1]["neighbors_S__squared_distance"][0], reference_distance[near_expected])
    assert reference_distance.min() > 0
    # Only one two-member cohort is partly retrieved; enumerate both possible
    # assignments to verify the cohort-mean expectation without a Monte Carlo claim.
    toy_x = np.arange(34, dtype=np.float64)[:, None]
    toy_target = np.arange(34, dtype=np.float64)
    toy_cohort = np.asarray([f"solo_{j}" for j in range(34)])
    toy_cohort[[0, 33]] = "shared"
    toy_bank = fit_bank(toy_x, toy_target, toy_target - 1, np.arange(34, dtype=np.int64), toy_cohort, 0, 1)[0]
    toy = toy_bank.query(np.zeros((1, 1)), np.asarray([0.]), np.asarray([1000], dtype=np.int64), np.asarray(["new"]))
    selected = toy[1]["neighbors_S__local"][0]
    swapped = toy_target.copy()
    swapped[[0, 33]] = swapped[[33, 0]]
    expected_mean = .5 * (toy_target[selected].mean() + swapped[selected].mean())
    assert toy[0]["cohort_mean_target"][0] == expected_mean
    singleton = fit_bank(fit, np.zeros(len(fit)), baseline, rows,
                         np.asarray([f"single_{j}" for j in range(len(fit))]), 2, 4)
    for repeat in (0, 1):
        np.testing.assert_array_equal(singleton[1][f"bank__permutation_{repeat}_source_local"], np.arange(len(fit)))
        assert singleton[2]["permutations"][repeat]["identity_permutation"]
    assert singleton[2]["permutations"][1]["same_map_as_perm0"]
    # Lossless arrays plus fixed C-contiguous working copies reproduce geometry
    # exactly even if callers supplied Fortran-layout prepared matrices.
    fortran = fit_bank(np.asfortranarray(fit), target, baseline, rows, cohorts, 1, 2)[0]
    fortran_query = fortran.query(np.asfortranarray(query), query_base, query_rows, query_cohorts)
    for key, value in arrays.items():
        np.testing.assert_array_equal(fortran_query[1][key], value)
    memory = BytesIO()
    np.savez_compressed(memory, **bank_arrays, **{"query__" + key: value for key, value in arrays.items()})
    memory.seek(0)
    with np.load(memory, allow_pickle=False) as archive:
        for key, value in bank_arrays.items():
            np.testing.assert_array_equal(archive[key], value)
        restored = fit_bank(archive["bank__prepared_S"], archive["bank__transformed_target"], archive["bank__baseline_transformed"],
                            archive["bank__global_rows"], archive["bank__cohorts"], 1, 2)[0]
        restored_query = restored.query(archive["query__prepared_S"], archive["query__baseline_transformed"],
                                        archive["query__global_rows"], archive["query__cohorts"])
    for key, value in arrays.items():
        np.testing.assert_array_equal(restored_query[1][key], value)

    def must_reject(call):
        """Require a malformed generated bank/query to fail without a fallback."""
        try:
            call()
        except (ValueError, FloatingPointError):
            return
        raise AssertionError("invalid generated retrieval input was accepted")

    must_reject(lambda: fit_bank(fit[:31], target[:31], baseline[:31], rows[:31], cohorts[:31], 0, 0))
    bad_rows = rows.copy()
    bad_rows[0] = bad_rows[1]
    must_reject(lambda: fit_bank(fit, target, baseline, bad_rows, cohorts, 0, 0))
    bad_fit = fit.copy()
    bad_fit[0, 0] = np.nan
    must_reject(lambda: fit_bank(bad_fit, target, baseline, rows, cohorts, 0, 0))
    must_reject(lambda: fit_bank(fit, target[:-1], baseline, rows, cohorts, 0, 0))
    must_reject(lambda: fit_bank(fit, target, baseline, rows.astype(np.float64), cohorts, 0, 0))
    must_reject(lambda: bank.query(query[:, :-1], query_base, query_rows, query_cohorts))
    overlapping_rows = query_rows.copy()
    overlapping_rows[0] = rows[0]
    must_reject(lambda: bank.query(query, query_base, overlapping_rows, query_cohorts))
    overlapping_cohorts = np.asarray([cohorts[0]] * len(query))
    must_reject(lambda: bank.query(query, query_base, query_rows, overlapping_cohorts))
    assert bank_diagnostics["arrays_sha256"] == mapping_hash({key: array_hash(value) for key, value in bank_arrays.items()})
    return {"valid": True, "checks": ["direct_distance_scalar_reference", "uniform_weights",
            "fixed_alpha_transformed_decomposition", "alpha_one_pure_message", "PCG64_cohort_bijections",
            "query_permutation_independence", "query_batch_independence", "bank_geometry_reorder_independence",
            "32nd_neighbor_boundary_ties", "constant_scalar_baseline", "cohort_concentration",
            "large_offset_near_neighbors", "cohort_mean_exact_permutation_expectation",
            "singleton_identity_without_redraw", "original_prepared_dtype", "fixed_C_layout",
            "lossless_NPZ_replay", "immutable_bank", "invalid_bank_and_overlap_rejected"],
            "bank_array_schema": {key: {"shape": list(value.shape), "dtype": value.dtype.str} for key, value in bank_arrays.items()},
            "query_array_schema": {key: {"shape": list(value.shape), "dtype": value.dtype.str} for key, value in arrays.items()},
            "bank_diagnostic_keys": sorted(bank_diagnostics), "query_diagnostic_keys": sorted(diagnostics),
            "geometry_diagnostic_keys": sorted(diagnostics["geometry"]["S"])}


def main():
    """Run generated checks and optionally write their certificate to a new file."""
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
