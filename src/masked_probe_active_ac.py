"""Frozen E16 feasible-orthant solver with independently replayable traces.

Only ElasticNet optimization changes. The original scientific helper and the
previous amendment's direct certificate are hash-bound and never monkeypatched.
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

PLAN_SHA = "cb07f1215e479842b2b4a1e373c654c1d0bd70e78ba36af5ca83acbde20173f9"
BASE_SHA = "b5588673049a618caa13dfde69ce82221d8310149da8259cc4d79c676a34d0ed"
BASE_PLAN_SHA = "d9fa3e8633430ac9b0da8444dd1cc0be5b5e591ecbac9692f28c569e39631043"
CERTIFICATE_SOURCE_SHA = "85ed4a8d540e0c26a855fa90a40f6f10b53a86a9f9de00b6d28078a7d6cf742d"


def _load_bound(filename, sha, name):
    """Import an unchanged adjacent dependency after verifying its exact bytes."""
    path = Path(__file__).resolve().with_name(filename)
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise RuntimeError("frozen helper dependency differs: " + filename)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


certificate_source = _load_bound("masked_probe_polished_ac.py", CERTIFICATE_SOURCE_SHA,
                                 "e16_active_frozen_certificate_source")
base = certificate_source.base
if hashlib.sha256(Path(base.__file__).read_bytes()).hexdigest() != BASE_SHA:
    raise RuntimeError("frozen original helper differs")
direct_certificate = certificate_source.direct_certificate
certificate_passes = certificate_source.certificate_passes
METHODS, SELECTABLE_METHODS = base.METHODS, base.SELECTABLE_METHODS
RIDGE_GRID, EN_FRACTIONS, PCA_TAUS = base.RIDGE_GRID, base.EN_FRACTIONS, base.PCA_TAUS
THREADS, NEIGHBORS, RHO, CERT_COLUMNS = base.THREADS, base.NEIGHBORS, base.RHO, base.CERT_COLUMNS
array_hash, candidate_values, predict, Panel = base.array_hash, base.candidate_values, base.predict, base.Panel
BLOCK_SWEEPS, MAX_ACTIVE_STEPS = 1000, 256

# Shapes with an initial N are actual stages, never padded to the iteration cap.
CD_SCHEMA = {"iterations": np.int64, "reported_dual_gap": np.float64,
             "warning_count": np.int64, "warning_text": np.str_,
             "input_coefficient_sha256": "U64", "coefficient": np.float64,
             "certificate": np.float64, "pass": np.uint8}
ACTIVE_SCHEMA = {
    "iteration": np.int64, "parent_cd_index": np.int64, "action": "U24",
    "coefficient_before": np.float64, "coefficient_after": np.float64,
    "proposed": np.float64, "solve_defined": np.uint8,
    "before_certificate": np.float64, "after_certificate": np.float64,
    "before_certificate_reused": np.uint8, "after_certificate_reused": np.uint8,
    "entrant_before": np.int64, "entering_index": np.int64,
    "entering_gradient": np.float64, "entering_violation": np.float64,
    "step_length": np.float64, "quadratic_decrement": np.float64,
    "objective_delta": np.float64, "objective_allowance": np.float64,
    "objective_pass": np.uint8, "certificate_pass": np.uint8,
    "accepted": np.uint8, "state_sha256": "U64", "after_state_sha256": "U64",
    "solve_residual_inf": np.float64,
}
# Each offsets array has N+1 entries. Indices are LOCAL source positions. Working
# indices are increasing local positions; tied hits are ordered by global IDs.
RAGGED_SCHEMA = {"working_before": {"indices": np.int64, "signs": np.int8},
                 "working_after": {"indices": np.int64, "signs": np.int8},
                 "crossing": {"indices": np.int64, "ratios": np.float64},
                 "hit": {"indices": np.int64}}


def frozen_guard():
    """Require a concrete frozen plan binding before any numerical operation."""
    if len(PLAN_SHA) != 64 or any(c not in "0123456789abcdef" for c in PLAN_SHA):
        raise RuntimeError("active-set plan is not frozen")


def state_hash(coefficient, working, signs):
    """Hash ASCII concatenation of three shape/dtype/content array hashes.

    Coefficient is C-float64, working indices C-int64, and working signs C-int8.
    The three 64-character hashes have no separator and are in that order.
    """
    values = (np.ascontiguousarray(coefficient, dtype=np.float64),
              np.ascontiguousarray(working, dtype=np.int64),
              np.ascontiguousarray(signs, dtype=np.int8))
    return hashlib.sha256("".join(array_hash(v) for v in values).encode("ascii")).hexdigest()


def _stack_records(records, width, schema):
    """Pack finite numeric/string records, with explicit empty array shapes."""
    output = {}
    vectors = {"coefficient", "coefficient_before", "coefficient_after", "proposed"}
    for name, dtype in schema.items():
        if name in vectors:
            output[name] = np.stack([r[name] for r in records]) if records else np.empty((0, width))
        elif name in {"certificate", "before_certificate", "after_certificate"}:
            output[name] = np.stack([r[name] for r in records]) if records else np.empty((0, 8))
        else:
            output[name] = np.asarray([r[name] for r in records], dtype=dtype)
    return output


def pack_active_records(records, width):
    """Pack all actual active steps and their variable-length working sets."""
    output = _stack_records(records, width, ACTIVE_SCHEMA)
    for group, fields in RAGGED_SCHEMA.items():
        lengths = [len(r[group + "_indices"]) for r in records]
        output[group + "_offsets"] = np.asarray([0] + list(np.cumsum(lengths)), dtype=np.int64)
        for field, dtype in fields.items():
            key = group + "_" + field
            output[key] = np.concatenate([r[key] for r in records]).astype(dtype, copy=False) if records else np.empty(0, dtype=dtype)
    return output


def _new_record(iteration, coefficient, working, signs, entrant, certificate):
    """Start a trace row; absent proposals/activations are explicitly marked."""
    record = {key: 0 for key in ACTIVE_SCHEMA}
    record.update(iteration=iteration, parent_cd_index=0, action="pending",
                  coefficient_before=coefficient.copy(), coefficient_after=coefficient.copy(),
                  proposed=np.zeros_like(coefficient), before_certificate=certificate.copy(),
                  after_certificate=certificate.copy(), before_certificate_reused=1,
                  after_certificate_reused=1, entrant_before=entrant, entering_index=-1,
                  objective_allowance=1e-12 * max(1., abs(float(certificate[2]))),
                  objective_pass=1, state_sha256=state_hash(coefficient, working, signs),
                  after_state_sha256=state_hash(coefficient, working, signs),
                  working_before_indices=working.copy(), working_before_signs=signs.copy(),
                  working_after_indices=working.copy(), working_after_signs=signs.copy(),
                  crossing_indices=np.empty(0, dtype=np.int64), crossing_ratios=np.empty(0),
                  hit_indices=np.empty(0, dtype=np.int64))
    return record


def _activation(xc, yc, coefficient, alpha, working, source_ids):
    """Select one exact maximal inactive violation, breaking ties by global ID."""
    gradient = xc.T @ (xc @ coefficient - yc) / len(yc) + alpha * .5 * coefficient
    base.finite(gradient, "direct activation gradient")
    inactive = np.ones(len(coefficient), dtype=bool)
    inactive[working] = False
    violation = np.maximum(np.abs(gradient) - alpha * .5, 0.)
    candidates = np.flatnonzero(inactive & (violation > 0.))
    if not len(candidates):
        raise FloatingPointError("uncertified conditional optimum has no positive inactive violation")
    maximum = np.max(violation[candidates])
    tied = candidates[violation[candidates] == maximum]
    chosen = int(tied[np.argmin(source_ids[tied])])
    return chosen, float(gradient[chosen]), float(violation[chosen]), int(-np.sign(gradient[chosen]))


def _solve_signed(system, q, working, signs, ell):
    """Make one Cholesky factorization and solve for the declared working signs."""
    sub = np.array(system[np.ix_(working, working)], order="F")
    right = q[working] - ell * signs
    factor = cho_factor(sub, lower=True, overwrite_a=True, check_finite=True)
    solution = cho_solve(factor, right, check_finite=True)
    base.finite(solution, "signed working solution")
    return solution


def _finish_record(record, coefficient, working, signs, certificate):
    """Close an actual iteration after all movement and certificate guards."""
    record.update(coefficient_after=coefficient.copy(), working_after_indices=working.copy(),
                  working_after_signs=signs.copy(), after_certificate=certificate.copy(),
                  after_state_sha256=state_hash(coefficient, working, signs))


def _refine(xc, yc, gram, grouped_xty, alpha, coefficient, source_ids,
            certificate, cd_iterations, records):
    """Follow feasible signed segments, adding only after conditional optima.

    Actions are accepted_start, activate_empty, boundary, conditional_accept,
    and conditional_activate. W is sorted by local index for every solve. A
    deliberate zero entrant remains in W until its first positive movement.
    """
    b = coefficient.copy()
    working = np.flatnonzero(b != 0.).astype(np.int64)
    signs = np.sign(b[working]).astype(np.int8)
    entrant = -1
    n = len(yc)
    q = grouped_xty / n
    system = np.array(gram / n, order="C")
    system.flat[::len(b) + 1] += alpha * .5
    base.finite(system, "active system"); base.finite(q, "grouped normalized cross")
    cached_hash = array_hash(b)
    seen = set()
    for iteration in range(1, MAX_ACTIVE_STEPS + 1):
        # Every entry uses the immediately preceding check on identical bytes.
        if cached_hash != array_hash(b):
            raise AssertionError("cached certificate coefficient bytes changed")
        record = _new_record(iteration, b, working, signs, entrant, certificate)
        records.append(record)
        if certificate_passes(certificate, yc):
            record.update(action="accepted_start", certificate_pass=1, accepted=1)
            return b, certificate
        if record["state_sha256"] in seen:
            raise FloatingPointError("uncertified active-set state repeated")
        seen.add(record["state_sha256"])
        if len(working) != len(signs) or np.any(np.abs(signs) != 1):
            raise FloatingPointError("invalid explicit working signs")
        zeros = working[b[working] == 0.]
        if (entrant < 0 and len(zeros)) or (entrant >= 0 and not np.array_equal(zeros, [entrant])):
            raise FloatingPointError("unexplained exact-zero working member")
        if np.any(signs[b[working] != 0.] * b[working][b[working] != 0.] <= 0.):
            raise FloatingPointError("working sign disagrees with current coefficient")
        if not len(working):
            chosen, gradient, violation, sign = _activation(xc, yc, b, alpha, working, source_ids)
            working, signs = np.asarray([chosen], dtype=np.int64), np.asarray([sign], dtype=np.int8)
            entrant = chosen
            record.update(action="activate_empty", entering_index=chosen,
                          entering_gradient=gradient, entering_violation=violation)
            _finish_record(record, b, working, signs, certificate)
            continue
        solution = _solve_signed(system, q, working, signs, alpha * .5)
        proposed = np.zeros_like(b)
        proposed[working] = solution
        sub = system[np.ix_(working, working)]
        right = q[working] - alpha * .5 * signs
        residual = sub @ solution - right
        base.finite(residual, "signed solve residual")
        record.update(solve_defined=1, proposed=proposed,
                      solve_residual_inf=float(np.max(np.abs(residual), initial=0.)))
        if entrant >= 0:
            at = int(np.flatnonzero(working == entrant)[0])
            if signs[at] * solution[at] <= 0.:
                raise FloatingPointError("new entrant has zero or wrong signed direction")
        crossings = (b[working] != 0.) & (signs * solution <= 0.)
        crossing_indices = working[crossings]
        ratios = b[crossing_indices] / (b[crossing_indices] - proposed[crossing_indices])
        base.finite(ratios, "boundary ratios")
        if np.any(ratios <= 0.) or np.any(ratios > 1.):
            raise FloatingPointError("nonpositive or out-of-segment boundary step")
        record.update(crossing_indices=crossing_indices.copy(), crossing_ratios=ratios.copy())
        step = float(np.min(ratios)) if len(ratios) else 1.
        hit = crossing_indices[ratios == step] if len(ratios) else np.empty(0, dtype=np.int64)
        hit = hit[np.argsort(source_ids[hit], kind="stable")]
        record["hit_indices"] = hit.copy()
        previous = b.copy()
        previous_certificate = certificate
        d = solution - b[working]
        moving = bool(np.any(d != 0.))
        decrement = 0.
        if moving:
            signed_gradient = sub @ b[working] - q[working] + alpha * .5 * signs
            decrement = float(step * (signed_gradient @ d) + .5 * step * step * (d @ (sub @ d)))
            base.finite(np.asarray([decrement]), "quadratic decrement")
            b = b.copy()
            b[working] = b[working] + step * d if len(hit) else solution
            b[hit] = 0.
            base.finite(b, "active movement")
            certificate = direct_certificate(xc, yc, b, alpha, cd_iterations)
            cached_hash = array_hash(b)
            record["after_certificate_reused"] = 0
        else:
            if len(hit):
                raise FloatingPointError("boundary has no nonzero movement")
            step = 0.
        # Evaluate the changed-state certificate before diagnosing a movement
        # failure. Passing certification does not override mandatory guards.
        passed = certificate_passes(certificate, yc)
        allowance = 1e-12 * max(1., abs(float(previous_certificate[2])))
        delta = float(certificate[2] - previous_certificate[2])
        objective_pass = bool(certificate[2] <= previous_certificate[2] + allowance)
        record.update(step_length=step, quadratic_decrement=decrement,
                      objective_delta=delta, objective_allowance=allowance,
                      objective_pass=objective_pass, certificate_pass=passed,
                      coefficient_after=b.copy(), after_certificate=certificate.copy())
        if moving and decrement >= 0.:
            raise FloatingPointError("nonnegative quadratic decrement at uncertified movement")
        if not objective_pass:
            raise FloatingPointError("direct primal objective increased beyond fixed roundoff allowance")
        remaining = ~np.isin(working, hit)
        if np.any(signs[remaining] * b[working[remaining]] <= 0.):
            raise FloatingPointError("unexplained non-hitting sign crossing or zero")
        working, signs = working[remaining], signs[remaining]
        entrant = -1
        if passed:
            record.update(action="boundary" if len(hit) else "conditional_accept", accepted=1)
            _finish_record(record, b, working, signs, certificate)
            return b, certificate
        if len(hit):
            record["action"] = "boundary"
            _finish_record(record, b, working, signs, certificate)
            continue
        # A full feasible signed solve (including exact u==b) precedes entry.
        chosen, gradient, violation, sign = _activation(xc, yc, b, alpha, working, source_ids)
        working = np.append(working, chosen)
        signs = np.append(signs, np.int8(sign))
        order = np.argsort(working, kind="stable")
        working, signs = working[order], signs[order]
        entrant = chosen
        record.update(action="conditional_activate", entering_index=chosen,
                      entering_gradient=gradient, entering_violation=violation)
        _finish_record(record, b, working, signs, certificate)
    raise FloatingPointError("ElasticNet candidate uncertified after256 active refinement iterations")


def fit_en_alpha(xc, yc, gram, alpha, initial_coefficient,
                 source_global_columns, grouped_Xty):
    """Solve one alpha using one CD1000 call and at most256 active iterations.

    grouped_Xty is the target column of the original grouped Xc.T@Yc product;
    source IDs retain available-column order and are used only for exact ties.
    """
    frozen_guard()
    with threadpool_limits(limits=THREADS), warnings.catch_warnings():
        warnings.simplefilter("error")
        return _fit_en_alpha(xc, yc, gram, alpha, initial_coefficient,
                             source_global_columns, grouped_Xty)


def _fit_en_alpha(xc, yc, gram, alpha, initial_coefficient, source_global_columns, grouped_Xty):
    """Implement the fixed production path; private entry supports generated spies."""
    xc = np.asarray(xc, dtype=np.float64)
    yc = np.ascontiguousarray(yc, dtype=np.float64)
    gram = np.asarray(gram, dtype=np.float64)
    initial = np.ascontiguousarray(initial_coefficient, dtype=np.float64).copy()
    cross = np.ascontiguousarray(grouped_Xty, dtype=np.float64)
    ids = np.asarray(source_global_columns)
    if xc.ndim != 2 or not len(xc) or xc.shape[1] < 1 or yc.shape != (len(xc),):
        raise ValueError("invalid centered ElasticNet dimensions")
    p = xc.shape[1]
    if gram.shape != (p, p) or initial.shape != (p,) or cross.shape != (p,):
        raise ValueError("invalid Gram, initial vector or grouped cross dimensions")
    if ids.dtype != np.dtype("int64") or ids.shape != (p,) or np.any(ids < 0) or len(np.unique(ids)) != p:
        raise ValueError("source global IDs must be unique nonnegative int64")
    if not np.isfinite(alpha) or alpha <= 0.:
        raise ValueError("alpha must be finite and positive")
    for name, value in (("X", xc), ("y", yc), ("Gram", gram), ("initial", initial), ("grouped cross", cross)):
        base.finite(value, name)
    model = ElasticNet(alpha=alpha, l1_ratio=RHO, fit_intercept=False, precompute=gram,
                       copy_X=False, max_iter=BLOCK_SWEEPS, tol=1e-8, warm_start=True,
                       selection="cyclic")
    model.coef_ = initial.copy()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("error")
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(np.asfortranarray(xc), yc)
    iterations = int(model.n_iter_)
    if iterations < 1 or iterations > BLOCK_SWEEPS:
        raise FloatingPointError("invalid single-CD iteration count")
    cd = np.ascontiguousarray(model.coef_, dtype=np.float64).copy()
    gap = float(model.dual_gap_)
    base.finite(cd, "CD coefficients"); base.finite(np.asarray([gap]), "CD reported gap")
    if any(not issubclass(item.category, ConvergenceWarning) for item in caught):
        raise RuntimeError("unexpected CD warning type")
    certificate = direct_certificate(xc, yc, cd, alpha, iterations)
    cd_pass = certificate_passes(certificate, yc)
    cd_record = {"iterations": iterations, "reported_dual_gap": gap,
                 "warning_count": len(caught), "warning_text": "\n".join(str(x.message) for x in caught),
                 "input_coefficient_sha256": array_hash(initial), "coefficient": cd,
                 "certificate": certificate.copy(), "pass": cd_pass}
    active_records = []
    accepted = cd.copy()
    if not cd_pass:
        accepted, certificate = _refine(xc, yc, gram, cross, alpha, cd, ids,
                                        certificate, iterations, active_records)
    evidence = {"cd_" + key: value for key, value in _stack_records([cd_record], p, CD_SCHEMA).items()}
    evidence.update({"active_" + key: value for key, value in pack_active_records(active_records, p).items()})
    evidence.update(acceptance_route=np.asarray(["cd" if cd_pass else "active"]),
                    accepted_cd_index=np.asarray([0], dtype=np.int64),
                    accepted_active_index=np.asarray([-1 if cd_pass else len(active_records) - 1], dtype=np.int64),
                    total_iterations=np.asarray([iterations], dtype=np.int64),
                    active_step_count=np.asarray([len(active_records)], dtype=np.int64),
                    initial_coefficient_sha256=np.asarray([array_hash(initial)]),
                    final_coefficient_sha256=np.asarray([array_hash(accepted)]),
                    source_global_columns=ids.copy(), grouped_Xty=cross.copy())
    return accepted, certificate, evidence


def fit_reference(fit_beta_F_float32, screen_global_columns, fit_rows):
    """Reuse frozen original fitting normalization and PCA without any changes."""
    frozen_guard()
    original, arrays, diagnostics = base.fit_reference(fit_beta_F_float32, screen_global_columns, fit_rows)
    diagnostics.update(plan_sha256=PLAN_SHA, original_plan_sha256=BASE_PLAN_SHA, original_helper_sha256=BASE_SHA, certificate_source_sha256=CERTIFICATE_SOURCE_SHA)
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
    arrays["panel__enet__grouped_Xty"] = np.zeros((nt, na))
    arrays["panel__enet__alpha"] = np.zeros((1 + len(EN_FRACTIONS), nt))
    arrays["panel__enet__solver_route"] = np.full((5, nt), "analytic", dtype="U8")
    for name in ("accepted_cd_index", "accepted_active_index"):
        arrays["panel__enet__" + name] = np.full((5, nt), -1, dtype=np.int64)
    for name in ("stage_count", "total_iterations", "active_step_count"):
        arrays["panel__enet__" + name] = np.zeros((5, nt), dtype=np.int64)
    arrays["panel__enet__last_sklearn_gap"] = np.zeros((5, nt))
    cd_chunks, active_chunks = [], []
    cd_offset, active_offset = 0, 0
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
            arrays["panel__enet__grouped_Xty"][j] = cross[:, local]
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
                coef, cert, evidence = fit_en_alpha(xc, target, gram, alpha, initial,
                    reference.arrays["ref__global_columns"][available], cross[:, local])
                initial = coef.copy()
                prefix = "panel__enet__"
                arrays[prefix + "coefficient"][ci, j] = coef
                arrays[prefix + "intercept"][ci, j] = ymean[local] - xmean @ coef
                arrays[prefix + "certificate"][ci, j] = cert
                arrays[prefix + "certificate_defined"][ci, j] = 1
                arrays[prefix + "dual_gap_defined"][ci, j] = 1
                arrays[prefix + "route"][ci, j] = "solver"
                cd_offset, active_offset = _append_trace(arrays, j, ci, evidence, cd_chunks, active_chunks, cd_offset, active_offset)
    return _complete_panel(reference, arrays, available, targets, seed, fold, panel_id, started,
                           len(groups), cd_chunks, active_chunks, cd_offset, active_offset)


def _append_trace(arrays, j, ci, evidence, cd_chunks, active_chunks, cd_offset, active_offset):
    """Link one candidate's single CD stage and actual active steps globally."""
    prefix = "panel__enet__"
    count = len(evidence["active_iteration"])
    arrays[prefix + "solver_route"][ci, j] = evidence["acceptance_route"][0]
    arrays[prefix + "accepted_cd_index"][ci, j] = cd_offset
    last_active = int(evidence["accepted_active_index"][0])
    arrays[prefix + "accepted_active_index"][ci, j] = active_offset + last_active if last_active >= 0 else -1
    arrays[prefix + "stage_count"][ci, j] = 1
    arrays[prefix + "active_step_count"][ci, j] = count
    arrays[prefix + "total_iterations"][ci, j] = evidence["total_iterations"][0]
    arrays[prefix + "last_sklearn_gap"][ci, j] = evidence["cd_reported_dual_gap"][0]
    cd = {key: evidence["cd_" + key].copy() for key in CD_SCHEMA}
    cd.update(target_index=np.asarray([j], dtype=np.int64), candidate_index=np.asarray([ci], dtype=np.int64))
    cd_chunks.append(cd)
    active = {key: evidence["active_" + key].copy() for key in pack_active_records([], len(evidence["source_global_columns"]))}
    active["parent_cd_index"] += cd_offset
    active.update(target_index=np.full(count, j, dtype=np.int64), candidate_index=np.full(count, ci, dtype=np.int64))
    active_chunks.append(active)
    return cd_offset + 1, active_offset + count


def concatenate_active_chunks(chunks, width):
    """Concatenate actual stage rows and rebase each ragged offsets vector."""
    empty = pack_active_records([], width)
    empty.update(target_index=np.empty(0, dtype=np.int64), candidate_index=np.empty(0, dtype=np.int64))
    result = {}
    for key, empty_value in empty.items():
        if key.endswith("_offsets"):
            merged, offset = [0], 0
            for chunk in chunks:
                values = chunk[key]
                merged.extend((values[1:] + offset).tolist())
                offset += int(values[-1])
            result[key] = np.asarray(merged, dtype=np.int64)
        else:
            result[key] = np.concatenate([chunk[key] for chunk in chunks], axis=0) if chunks else empty_value
    return result


def _complete_panel(reference, arrays, available, targets, seed, fold, panel_id, started,
                    n_groups, cd_chunks, active_chunks, cd_offset, active_offset):
    """Finish unchanged graph/ridge models and record complete numerical traces."""
    empty_cd = _stack_records([], len(available), CD_SCHEMA)
    empty_cd.update(target_index=np.empty(0, dtype=np.int64), candidate_index=np.empty(0, dtype=np.int64))
    for key, empty_value in empty_cd.items():
        arrays["panel__enet__stage__cd_" + key] = np.concatenate([c[key] for c in cd_chunks], axis=0) if cd_chunks else empty_value
    for key, value in concatenate_active_chunks(active_chunks, len(available)).items():
        arrays["panel__enet__stage__active_" + key] = value
    arrays, diagnostics = base._finish_graphs(reference, arrays, available, targets, seed, fold, panel_id, started, n_groups)
    diagnostics.update(plan_sha256=PLAN_SHA, original_plan_sha256=BASE_PLAN_SHA,
                       original_helper_sha256=BASE_SHA, certificate_source_sha256=CERTIFICATE_SOURCE_SHA,
                       en_max_cd_calls=1, en_max_iter_per_call=BLOCK_SWEEPS,
                       en_max_active_steps=MAX_ACTIVE_STEPS,
                       en_final_gap="unchanged signed direct full-X augmented-Lasso gap",
                       en_actual_cd_stages=cd_offset, en_actual_active_stages=active_offset,
                       en_warning_policy="record CD ConvergenceWarning; every other warning is fatal",
                       en_trace_indexing="global zero-based CD/active links; -1 absent; active iteration1-based",
                       en_trace_certificate_iteration_column="actual single CD sweep count, including all active rows",
                       en_trace_working_order="increasing local source position; exact ties use explicit global source IDs",
                       en_trace_warning_text="newline-joined per-CD warning strings; empty string for none",
                       en_trace_actions=["accepted_start", "activate_empty", "boundary", "conditional_accept", "conditional_activate"],
                       en_state_hash="SHA256 ASCII concatenation of array_hash(float64 C beta), array_hash(int64 C working indices), array_hash(int8 C working signs)")
    return arrays, diagnostics

