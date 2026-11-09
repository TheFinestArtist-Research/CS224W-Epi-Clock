"""Prospective E16 numerical amendment with full-objective certified ElasticNet.

The original helper is hash-bound and never patched. Preparation, ridge, graphs
and query replay reuse that source; only the ElasticNet fitting path changes.
"""
from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
import sys
import time
import warnings

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet
from threadpoolctl import threadpool_limits

BASE_SHA = "b5588673049a618caa13dfde69ce82221d8310149da8259cc4d79c676a34d0ed"
BASE_PLAN_SHA = "d9fa3e8633430ac9b0da8444dd1cc0be5b5e591ecbac9692f28c569e39631043"
PLAN_SHA = "b69d91ccea9f230d367198d13b34a41d477c362b7126cd0bb414bb255f4d0c18"
_base_path = Path(__file__).resolve().with_name("masked_probe_ac.py")
if hashlib.sha256(_base_path.read_bytes()).hexdigest() != BASE_SHA:
    raise RuntimeError("frozen original masked-probe helper differs")
_spec = importlib.util.spec_from_file_location("e16_polished_frozen_base", _base_path)
base = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = base
_spec.loader.exec_module(base)

METHODS, SELECTABLE_METHODS = base.METHODS, base.SELECTABLE_METHODS
RIDGE_GRID, EN_FRACTIONS, PCA_TAUS = base.RIDGE_GRID, base.EN_FRACTIONS, base.PCA_TAUS
THREADS, NEIGHBORS, RHO, CERT_COLUMNS = base.THREADS, base.NEIGHBORS, base.RHO, base.CERT_COLUMNS
MAX_BLOCKS, BLOCK_SWEEPS = 50, 1000
array_hash, candidate_values, predict, Panel = base.array_hash, base.candidate_values, base.predict, base.Panel


def frozen_guard():
    """Prevent execution before the parent supplies the final scientific hash."""
    if len(PLAN_SHA) != 64 or any(c not in "0123456789abcdef" for c in PLAN_SHA):
        raise RuntimeError("numerical amendment is not frozen for execution")


def direct_certificate(xc, yc, coefficient, alpha, cumulative_iterations):
    """Evaluate the signed augmented-Lasso gap and all original full-X checks."""
    n = len(yc)
    ell, eta = alpha * RHO, alpha * (1. - RHO)
    residual = yc - xc @ coefficient
    squared = float(residual @ residual)
    beta_squared = float(coefficient @ coefficient)
    data = squared / (2. * n)
    penalty = ell * float(np.sum(np.abs(coefficient), dtype=np.float64)) + .5 * eta * beta_squared
    primal = data + penalty
    dual_direction = xc.T @ residual / n - eta * coefficient
    dual_norm = float(np.max(np.abs(dual_direction), initial=0.))
    scale = min(1., ell / dual_norm) if dual_norm > 0. else 1.
    dual = scale * float(yc @ residual) / n - scale * scale * (squared + n * eta * beta_squared) / (2. * n)
    gap = primal - dual
    gradient = -dual_direction
    active = coefficient != 0.
    violation = np.maximum(np.abs(gradient) - ell, 0.)
    violation[active] = np.abs(gradient[active] + ell * np.sign(coefficient[active]))
    kkt = float(np.max(violation, initial=0.))
    intercept = abs(float(np.mean(residual, dtype=np.float64)))
    result = np.asarray([data, penalty, primal, kkt, intercept, gap,
                         cumulative_iterations, np.count_nonzero(active)], dtype=np.float64)
    base.finite(result, "direct ElasticNet certificate")
    return result


def certificate_passes(certificate, yc):
    """Apply exactly the original signed-gap, full-KKT and intercept bounds."""
    upper = 1.01e-8 * float(np.mean(yc * yc, dtype=np.float64)) + 1e-12
    return bool(-1e-12 <= certificate[5] <= upper and certificate[3] <= 1e-6 and certificate[4] <= 1e-10)


def polish_fixed_support(xc, yc, coefficient, alpha):
    """Make exactly one signed Cholesky trial, leaving the supplied state intact."""
    active = np.flatnonzero(coefficient != 0.)
    if not len(active):
        raise ValueError("empty active support has no Cholesky trial")
    xa = np.ascontiguousarray(xc[:, active])
    signs = np.sign(coefficient[active])
    system = np.array(xa.T @ xa / len(yc), order="F")
    system.flat[::len(active) + 1] += alpha * (1. - RHO)
    right = xa.T @ yc / len(yc) - alpha * RHO * signs
    base.finite(system, "polish system"); base.finite(right, "polish right-hand side")
    factor = cho_factor(system, lower=True, overwrite_a=True, check_finite=True)
    solution = cho_solve(factor, right, check_finite=True)
    base.finite(solution, "polish solution")
    trial = np.zeros_like(coefficient)
    trial[active] = solution
    signs_preserved = bool(np.all(signs * solution > 0.))
    inactive_zero = bool(np.all(trial[coefficient == 0.] == 0.))
    return trial, signs_preserved, inactive_zero


def _stack_records(records, columns, names):
    """Encode only actual stage records using finite numeric/string arrays."""
    output = {}
    for name, dtype in names.items():
        if name == "coefficient":
            output[name] = np.stack([r[name] for r in records]) if records else np.empty((0, columns), dtype=np.float64)
        elif name == "certificate":
            output[name] = np.stack([r[name] for r in records]) if records else np.empty((0, 8), dtype=np.float64)
        else:
            output[name] = np.asarray([r[name] for r in records], dtype=dtype)
    return output


CD_SCHEMA = {"block_index": np.int64, "iterations": np.int64, "cumulative_iterations": np.int64,
             "reported_dual_gap": np.float64, "warning_count": np.int64, "warning_text": np.str_,
             "input_coefficient_sha256": "U64", "coefficient": np.float64, "certificate": np.float64,
             "pass": np.uint8, "polish_index": np.int64, "empty_support_skipped": np.uint8}
POLISH_SCHEMA = {"parent_cd_index": np.int64, "coefficient": np.float64, "certificate": np.float64,
                 "sign_preserved": np.uint8, "inactive_zero": np.uint8,
                 "objective_delta": np.float64, "objective_allowance": np.float64,
                 "objective_pass": np.uint8, "certificate_pass": np.uint8, "accepted": np.uint8}


def fit_en_alpha(xc, yc, gram, alpha, initial_coefficient):
    """Solve one fixed alpha using at most50 CD blocks and certified single trials."""
    frozen_guard()
    with threadpool_limits(limits=THREADS), warnings.catch_warnings():
        warnings.simplefilter("error")
        return _fit_en_alpha(xc, yc, gram, alpha, initial_coefficient)


def _fit_en_alpha(xc, yc, gram, alpha, initial_coefficient):
    """Run the fixed production algorithm; private entry permits generated spies."""
    xc = np.asarray(xc, dtype=np.float64)
    yc = np.ascontiguousarray(yc, dtype=np.float64)
    gram = np.asarray(gram, dtype=np.float64)
    initial = np.asarray(initial_coefficient, dtype=np.float64).copy()
    if xc.ndim != 2 or not len(xc) or xc.shape[1] < 1 or yc.shape != (len(xc),) or initial.shape != (xc.shape[1],):
        raise ValueError("invalid centered ElasticNet problem dimensions")
    if gram.shape != (xc.shape[1], xc.shape[1]) or not np.isfinite(alpha) or alpha <= 0.:
        raise ValueError("invalid ElasticNet Gram or alpha")
    for name, value in (("X", xc), ("y", yc), ("Gram", gram), ("initial", initial)):
        base.finite(value, name)
    xf = np.asfortranarray(xc)
    model = ElasticNet(alpha=alpha, l1_ratio=RHO, fit_intercept=False, precompute=gram, copy_X=False,
                       max_iter=BLOCK_SWEEPS, tol=1e-8, warm_start=True, selection="cyclic")
    model.coef_ = initial.copy()
    cd_records, polish_records = [], []
    cumulative, accepted, acceptance_route, accepted_polish = 0, None, None, -1
    for block in range(1, MAX_BLOCKS + 1):
        before_hash = array_hash(np.asarray(model.coef_, dtype=np.float64))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("error")
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(xf, yc)
        count = int(model.n_iter_)
        if count < 1 or count > BLOCK_SWEEPS:
            raise FloatingPointError("invalid CD iteration count")
        cumulative += count
        if cumulative > 50000:
            raise FloatingPointError("CD sweep budget exceeded")
        cd = np.asarray(model.coef_, dtype=np.float64).copy()
        base.finite(cd, "CD coefficients")
        reported_gap = float(model.dual_gap_)
        base.finite(np.asarray([reported_gap]), "reported CD gap")
        cert = direct_certificate(xc, yc, cd, alpha, cumulative)
        passed = certificate_passes(cert, yc)
        warning_text = "\n".join(str(item.message) for item in caught)
        if any(not issubclass(item.category, ConvergenceWarning) for item in caught):
            raise RuntimeError("unexpected nonconvergence warning type")
        cd_record = {"block_index": block, "iterations": count, "cumulative_iterations": cumulative,
                     "reported_dual_gap": reported_gap, "warning_count": len(caught), "warning_text": warning_text,
                     "input_coefficient_sha256": before_hash, "coefficient": cd, "certificate": cert,
                     "pass": passed, "polish_index": -1, "empty_support_skipped": False}
        cd_records.append(cd_record)
        if passed:
            accepted, final_certificate, acceptance_route = cd.copy(), cert.copy(), "cd"
            break
        if not np.any(cd != 0.):
            cd_record["empty_support_skipped"] = True
            continue
        trial, signs_preserved, inactive_zero = polish_fixed_support(xc, yc, cd, alpha)
        trial_certificate = direct_certificate(xc, yc, trial, alpha, cumulative)
        trial_pass = certificate_passes(trial_certificate, yc)
        objective_delta = float(trial_certificate[2] - cert[2])
        allowance = 1e-12 * max(1., abs(float(cert[2])))
        objective_pass = bool(trial_certificate[2] <= cert[2] + allowance)
        take = bool(signs_preserved and inactive_zero and trial_pass and objective_pass)
        cd_record["polish_index"] = len(polish_records)
        polish_records.append({"parent_cd_index": len(cd_records) - 1, "coefficient": trial,
                               "certificate": trial_certificate, "sign_preserved": signs_preserved,
                               "inactive_zero": inactive_zero, "objective_delta": objective_delta,
                               "objective_allowance": allowance, "objective_pass": objective_pass,
                               "certificate_pass": trial_pass, "accepted": take})
        if take:
            accepted, final_certificate, acceptance_route = trial.copy(), trial_certificate.copy(), "polish"
            accepted_polish = len(polish_records) - 1
            break
        # The trial never touches model.coef_; the next CD call resumes the CD vector.
        if not np.array_equal(model.coef_, cd):
            raise AssertionError("rejected polish mutated the CD continuation state")
    if accepted is None:
        raise FloatingPointError("ElasticNet candidate uncertified after50 CD blocks")
    evidence = {"cd_" + k: v for k, v in _stack_records(cd_records, xc.shape[1], CD_SCHEMA).items()}
    evidence.update({"polish_" + k: v for k, v in _stack_records(polish_records, xc.shape[1], POLISH_SCHEMA).items()})
    evidence.update(acceptance_route=np.asarray([acceptance_route]),
                    accepted_cd_index=np.asarray([len(cd_records) - 1], dtype=np.int64),
                    accepted_polish_index=np.asarray([accepted_polish], dtype=np.int64),
                    total_iterations=np.asarray([cumulative], dtype=np.int64),
                    initial_coefficient_sha256=np.asarray([array_hash(initial)]),
                    final_coefficient_sha256=np.asarray([array_hash(accepted)]))
    return accepted, final_certificate, evidence


def fit_reference(fit_beta_F_float32, screen_global_columns, fit_rows):
    """Reuse frozen original fitting normalization and PCA without any changes."""
    frozen_guard()
    original, arrays, diagnostics = base.fit_reference(fit_beta_F_float32, screen_global_columns, fit_rows)
    diagnostics.update(plan_sha256=PLAN_SHA, original_plan_sha256=BASE_PLAN_SHA, original_helper_sha256=BASE_SHA)
    return Reference(original.raw, original.z, original.observed, arrays), arrays, diagnostics


class Reference(base.Reference):
    """Use original fitting state with the revised local fitting orchestrator."""

    def fit_panel(self, available_positions, target_positions, seed, fold, panel_id):
        """Fit the unchanged candidate set with the certified EN numerical path."""
        frozen_guard()
        with threadpool_limits(limits=THREADS):
            arrays, diagnostics = _fit_panel(self, available_positions, target_positions, seed, fold, panel_id)
        return Panel(self.arrays, arrays), arrays, diagnostics


def _fit_panel(reference, available_positions, target_positions, seed, fold, panel_id):
    """Preserve original panel arithmetic, replacing only the EN path solver."""
    started = time.monotonic()
    n, width = reference.z.shape
    available = base.indices(available_positions, len(available_positions), "available positions", width)
    targets = base.indices(target_positions, len(target_positions), "target positions", width)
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
    arrays["panel__enet__solver_route"] = np.full((5, nt), "analytic", dtype="U8")
    for name in ("accepted_cd_index", "accepted_polish_index"):
        arrays["panel__enet__" + name] = np.full((5, nt), -1, dtype=np.int64)
    for name in ("stage_count", "total_iterations"):
        arrays["panel__enet__" + name] = np.zeros((5, nt), dtype=np.int64)
    arrays["panel__enet__last_sklearn_gap"] = np.zeros((5, nt))
    cd_chunks, polish_chunks = [], []
    cd_offset, polish_offset = 0, 0
    groups = {}
    for j in range(nt):
        groups.setdefault(observed[:, j].tobytes(), []).append(j)
    for group_id, members_list in enumerate(groups.values()):
        members = np.asarray(members_list, dtype=np.int64)
        rows = observed[:, members[0]]
        x = np.ascontiguousarray(reference.z[rows][:, available])
        xmean, xc = base.center_columns(x)
        y = np.ascontiguousarray(reference.z[rows][:, targets[members]])
        ymean, yc = base.center_columns(y)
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
            base.finite(corr, "fitting Pearson correlation")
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
                arrays[prefix + "certificate"][ci, j] = base.ridge_certificate(xc, yc[:, local], coef, lam)
                arrays[prefix + "certificate_defined"][ci, j] = 1
                arrays[prefix + "route"][ci, j] = "solver"
        for local in active_local:
            j = members[local]
            target = np.ascontiguousarray(yc[:, local])
            alpha_max = float(np.max(np.abs(cross[:, local])) / (count * RHO))
            arrays["panel__enet__alpha_max"][j] = alpha_max
            arrays["panel__enet__alpha"][1:, j] = EN_FRACTIONS * alpha_max
            if alpha_max == 0.:
                arrays["panel__enet__route"][1:, j] = "alpha_max_zero"
                continue
            initial = np.zeros(na)
            for ci, fraction in enumerate(EN_FRACTIONS, 1):
                alpha = fraction * alpha_max
                coef, cert, evidence = fit_en_alpha(xc, target, gram, alpha, initial)
                initial = coef.copy()
                prefix = "panel__enet__"
                arrays[prefix + "coefficient"][ci, j] = coef
                arrays[prefix + "intercept"][ci, j] = ymean[local] - xmean @ coef
                arrays[prefix + "certificate"][ci, j] = cert
                arrays[prefix + "certificate_defined"][ci, j] = 1
                arrays[prefix + "dual_gap_defined"][ci, j] = 1
                arrays[prefix + "route"][ci, j] = "solver"
                cd_offset, polish_offset = _append_trace(arrays, j, ci, evidence, cd_chunks, polish_chunks, cd_offset, polish_offset)
    return _complete_panel(reference, arrays, available, targets, seed, fold, panel_id, started,
                           len(groups), cd_chunks, polish_chunks, cd_offset, polish_offset)


def _append_trace(arrays, j, ci, evidence, cd_chunks, polish_chunks, cd_offset, polish_offset):
    """Link one accepted candidate's actual stages into the panel-wide trace."""
    prefix = "panel__enet__"
    nc, npol = len(evidence["cd_block_index"]), len(evidence["polish_parent_cd_index"])
    arrays[prefix + "solver_route"][ci, j] = evidence["acceptance_route"][0]
    arrays[prefix + "accepted_cd_index"][ci, j] = cd_offset + evidence["accepted_cd_index"][0]
    local_polish = int(evidence["accepted_polish_index"][0])
    arrays[prefix + "accepted_polish_index"][ci, j] = polish_offset + local_polish if local_polish >= 0 else -1
    arrays[prefix + "stage_count"][ci, j] = nc
    arrays[prefix + "total_iterations"][ci, j] = evidence["total_iterations"][0]
    arrays[prefix + "last_sklearn_gap"][ci, j] = evidence["cd_reported_dual_gap"][-1]
    cd_chunk = {key: evidence["cd_" + key].copy() for key in CD_SCHEMA}
    cd_chunk["target_index"] = np.full(nc, j, dtype=np.int64)
    cd_chunk["candidate_index"] = np.full(nc, ci, dtype=np.int64)
    linked = cd_chunk["polish_index"] >= 0
    cd_chunk["polish_index"][linked] += polish_offset
    cd_chunks.append(cd_chunk)
    pol_chunk = {key: evidence["polish_" + key].copy() for key in POLISH_SCHEMA}
    pol_chunk["parent_cd_index"] += cd_offset
    pol_chunk["target_index"] = np.full(npol, j, dtype=np.int64)
    pol_chunk["candidate_index"] = np.full(npol, ci, dtype=np.int64)
    polish_chunks.append(pol_chunk)
    return cd_offset + nc, polish_offset + npol


def _complete_panel(reference, arrays, available, targets, seed, fold, panel_id, started,
                    n_groups, cd_chunks, polish_chunks, cd_offset, polish_offset):
    """Reuse frozen graph/local-ridge completion after concatenating actual stages."""
    for stage, chunks, schema in (("cd", cd_chunks, CD_SCHEMA), ("polish", polish_chunks, POLISH_SCHEMA)):
        empty = _stack_records([], len(available), schema)
        empty.update(target_index=np.empty(0, dtype=np.int64), candidate_index=np.empty(0, dtype=np.int64))
        for key in empty:
            arrays[f"panel__enet__stage__{stage}_{key}"] = np.concatenate([chunk[key] for chunk in chunks], axis=0) if chunks else empty[key]
    arrays, diagnostics = base._finish_graphs(reference, arrays, available, targets, seed, fold, panel_id, started, n_groups)
    diagnostics.update(plan_sha256=PLAN_SHA, original_plan_sha256=BASE_PLAN_SHA, original_helper_sha256=BASE_SHA,
                       en_max_cd_calls=MAX_BLOCKS, en_max_iter_per_call=BLOCK_SWEEPS,
                       en_final_gap="signed independently recomputed direct full-X augmented-Lasso gap",
                       en_actual_cd_stages=cd_offset, en_actual_polish_stages=polish_offset,
                       en_warning_policy="record ConvergenceWarning per block; every other warning is fatal",
                       en_trace_indexing="global zero-based stage links; -1 absent; block_index1-based")
    return arrays, diagnostics
