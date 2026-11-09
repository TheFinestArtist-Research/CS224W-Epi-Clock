"""One fitting-only E16 fixed-support stationarity solve; root execution only.

No iterative support adaptation, coordinate-descent continuation, query input or
held-out result is permitted. The failed original study remains incomplete.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from threadpoolctl import threadpool_info, threadpool_limits

HELPER_SHA = "b5588673049a618caa13dfde69ce82221d8310149da8259cc4d79c676a34d0ed"
AUDITOR_SHA = "e0a9673b7f8db4d98d230af7c076e001f588a49d05d0dfc419400ec196d0aeb0"
PLAN_SHA = "d9fa3e8633430ac9b0da8444dd1cc0be5b5e591ecbac9692f28c569e39631043"
CAPTURE_SCRIPT_SHA = "914ba5f505313e4edec3b25b38f563375687a1facdffb28de826218d4f529568"
SUMMARY_SHA = "4b0839852ec079795113eef4d4f004e96ede21fc4cacefbae0bead33815c61c0"
WARNING_SHA = "67e6f58e575eb98514549468c602f6fcd6ccee1466ac6d501a66f47389fe9976"
COEFFICIENT_SHA = "cdb5333a3efd533c16a7134c0cfae74b87fe08ff1c9afc15e5f8262ebf84b96d"


def require(condition, message):
    """Reject an unbound input or an unexpected fitting identity."""
    if not condition:
        raise ValueError(message)


def safe_path(value):
    """Require explicit paths without symlinks or closed components."""
    path = Path(value).expanduser().absolute()
    require(".." not in path.parts and not {part.lower() for part in path.parts} &
            {"agent", "third_party", "runs_with_test_metrics"}, "unsafe path")
    require(all(not part.is_symlink() for part in (path, *path.parents)), "symlinked path")
    return path.resolve()


def sha(path):
    """Hash an explicitly selected source or completed fitting artifact."""
    digest = hashlib.sha256()
    with safe_path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path, expected_sha):
    """Read a completed, exactly pinned fitting-only diagnostic."""
    require(sha(path) == expected_sha, "JSON pin differs: " + str(path))
    return json.loads(safe_path(path).read_text())


def numeric(path, expected_sha):
    """Read only a specified pickle-free fitting-state archive."""
    require(sha(path) == expected_sha, "NPZ pin differs: " + str(path))
    with np.load(safe_path(path), allow_pickle=False) as saved:
        return {name: saved[name] for name in saved.files}


def module(path, name, expected_sha):
    """Import a pinned source without executing its main entry point."""
    require(sha(path) == expected_sha, "source pin differs: " + str(path))
    spec = importlib.util.spec_from_file_location(name, safe_path(path))
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


def save_json(path, value):
    """Create finite output without replacing any prior diagnostic."""
    with Path(path).open("x") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def reconstruct(args):
    """Rebuild exactly the captured centered X/y from fitting-only pinned caches."""
    capture = read_json(args.capture_summary, SUMMARY_SHA)
    warning = read_json(args.capture_warning, WARNING_SHA)
    require(capture["status"] == "stopped_at_first_recorded_warning" and capture["diagnostic_only"] is True
            and capture["no_query_caches_or_outcomes_read"] is True
            and capture["helper_sha256"] == HELPER_SHA and capture["auditor_sha256"] == AUDITOR_SHA
            and capture["plan_sha256"] == PLAN_SHA and capture["script_sha256"] == CAPTURE_SCRIPT_SHA,
            "completed capture provenance differs")
    require(warning["coefficient_artifact_sha256"] == COEFFICIENT_SHA, "capture coefficient binding differs")
    helper = module(args.helper_path, "e16_active_support_frozen_helper", HELPER_SHA)
    auditor = module(args.auditor_path, "e16_active_support_independent_audit", AUDITOR_SHA)
    captured = numeric(args.capture_coefficients, COEFFICIENT_SHA)
    require(set(captured) == set(warning["coefficient_array_hashes"]), "captured array coverage differs")
    for name, value in captured.items():
        require(helper.array_hash(value) == warning["coefficient_array_hashes"][name], "captured array differs: " + name)
    fitting = numeric(args.raw_fit, capture["fitting_cache_sha256"])
    reference = numeric(args.reference, capture["reference_sha256"])
    raw = helper.raw_beta(fitting["raw_beta_F"], "fixed-support diagnostic fitting F")
    require(helper.array_hash(raw) == capture["fitting_raw_array_sha256"], "captured raw fitting values differ")
    require(np.array_equal(reference["ref__fit_rows"], fitting["rows"])
            and np.array_equal(reference["ref__global_columns"], fitting["screen_global_columns"]), "fitting reference identity differs")
    target = int(warning["target_position"])
    available = np.asarray(captured["available_positions"], dtype=np.int64)
    require(target not in available and raw.shape[1] == 2000 and len(available) == 1800, "frozen panel dimensions differ")
    require(int(reference["ref__global_columns"][target]) == warning["target_global_column"]
            and np.array_equal(reference["ref__global_columns"][available], captured["available_global_columns"]), "target/source identities differ")
    z, observed = helper.normalize(raw, reference["ref__mean"], reference["ref__scale"])
    row_mask = observed[:, target]
    require(np.array_equal(row_mask.astype(np.uint8), captured["target_observed"])
            and np.array_equal(reference["ref__fit_rows"][row_mask], captured["fit_observed_rows"]), "target observed-row identity differs")
    x = np.ascontiguousarray(z[row_mask][:, available])
    xmean, xc = helper.center_columns(x)
    target_values = np.ascontiguousarray(z[row_mask, target])
    ymean, centered_y = helper.center_columns(target_values[:, None])
    yc = np.ascontiguousarray(centered_y[:, 0])
    require(helper.array_hash(xc) == warning["X_centered_sha256"], "captured centered X differs")
    require(helper.array_hash(yc) == warning["target_y_sha256"]
            and np.array_equal(yc, captured["target_y_centered"]), "captured centered y differs")
    require(np.array_equal(xmean, captured["source_center"])
            and np.array_equal(ymean, captured["target_center"]), "captured centering differs")
    require(len(yc) == warning["n_observed_target"] and xc.shape[1] == warning["n_sources"], "captured objective dimensions differ")
    coefficient = np.asarray(captured["coefficient"], dtype=np.float64).copy()
    require(coefficient.shape == (len(available),) and np.isfinite(coefficient).all(), "invalid captured coefficient")
    alpha = float(warning["alpha"])
    require(alpha > 0. and alpha == float(warning["alpha_max"]) * float(warning["fraction"]), "captured alpha path differs")
    return helper, auditor, capture, warning, captured, reference, xc, yc, xmean, ymean, coefficient, alpha


def certificate(auditor, X, y, coefficient, alpha, active):
    """Evaluate the unchanged full objective and active/inactive conditions."""
    result = auditor.optimality(X, y, coefficient, alpha, elastic=True)
    residual = X @ coefficient - y
    gradient = X.T @ residual / len(y) + .5 * alpha * coefficient
    inactive = np.ones(len(coefficient), dtype=bool)
    inactive[active] = False
    result["inactive_kkt_max_abs"] = float(np.max(np.maximum(np.abs(gradient[inactive]) - .5 * alpha, 0.), initial=0.))
    result["inactive_violation_count_over_1e_6"] = int(np.sum(np.maximum(np.abs(gradient[inactive]) - .5 * alpha, 0.) > 1e-6))
    result["declared_dual_gap_pass"] = bool(-1e-12 <= result["dual_gap"] <= result["dual_gap_upper"])
    result["declared_kkt_pass"] = bool(result["kkt_max_abs"] <= 1e-6)
    result["declared_intercept_pass"] = bool(result["intercept_gradient_abs"] <= 1e-10)
    result["declared_numerical_certificates_pass"] = bool(result["declared_dual_gap_pass"]
        and result["declared_kkt_pass"] and result["declared_intercept_pass"])
    return result


def diagnose(args):
    """Perform exactly one Cholesky solve on the captured nonzero support."""
    started = time.monotonic()
    (helper, auditor, capture, warning, captured, reference, X, y, xmean, ymean,
     original, alpha) = reconstruct(args)
    out = safe_path(args.out)
    require(not out.exists(), "fresh output directory required")
    out.mkdir(parents=True)
    active = np.flatnonzero(original != 0.).astype(np.int64)
    require(len(active) > 0 and len(active) == warning["independent_optimality"]["nonzero_count"], "captured active support differs")
    original_sign = np.sign(original[active])
    provenance = {"script_sha256": sha(__file__), "helper_sha256": HELPER_SHA, "auditor_sha256": AUDITOR_SHA,
                  "plan_sha256": PLAN_SHA, "capture_script_sha256": CAPTURE_SCRIPT_SHA,
                  "capture_summary_sha256": SUMMARY_SHA, "capture_warning_sha256": WARNING_SHA,
                  "capture_coefficients_sha256": COEFFICIENT_SHA,
                  "raw_fit_sha256": capture["fitting_cache_sha256"], "reference_sha256": capture["reference_sha256"],
                  "paths": {key: str(safe_path(getattr(args, key))) for key in
                            ("helper_path", "auditor_path", "capture_summary", "capture_warning", "capture_coefficients", "raw_fit", "reference")},
                  "centered_X_sha256": helper.array_hash(X), "centered_y_sha256": helper.array_hash(y),
                  "no_query_caches_or_outcomes_read": True, "pca_refitted": False,
                  "support_rule": "exactly nonzero captured coefficient; no adaptation",
                  "objective_or_penalty_changed": False, "original_study_complete": False,
                  "blas_threads": 4, "threadpools": threadpool_info(),
                  "packages": {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "scikit-learn", "threadpoolctl")}}
    save_json(out / "provenance.json", provenance)
    before = certificate(auditor, X, y, original, alpha, active)
    for key, expected in warning["independent_optimality"].items():
        require(np.isclose(before[key], expected, rtol=1e-8, atol=1e-12), "original coefficient certificate differs: " + key)
    xa = np.ascontiguousarray(X[:, active])
    n = len(y)
    system = np.array(xa.T @ xa / n, order="F")
    system.flat[::len(active) + 1] += alpha * .5
    right = xa.T @ y / n - alpha * .5 * original_sign
    solve_started = time.monotonic()
    factor = cho_factor(system, lower=True, overwrite_a=True, check_finite=True)
    active_solution = cho_solve(factor, right, check_finite=True)
    solve_elapsed = time.monotonic() - solve_started
    require(np.isfinite(active_solution).all(), "nonfinite fixed-support solution")
    polished = np.zeros_like(original)
    polished[active] = active_solution
    after = certificate(auditor, X, y, polished, alpha, active)
    sign_preserved = np.sign(active_solution) == original_sign
    shift = polished - original
    fixed_sign_stationarity = xa.T @ (X @ polished - y) / n + .5 * alpha * active_solution + .5 * alpha * original_sign
    available = captured["available_positions"]
    arrays = {"original_coefficient": original, "polished_coefficient": polished,
              "active_available_indices": active, "active_F_positions": available[active],
              "active_global_columns": captured["available_global_columns"][active],
              "original_active_sign": original_sign, "sign_preserved": sign_preserved.astype(np.uint8),
              "coefficient_shift": shift, "source_center": xmean, "target_center": ymean,
              "original_intercept": np.asarray([ymean[0] - xmean @ original]),
              "polished_intercept": np.asarray([ymean[0] - xmean @ polished]),
              "fixed_sign_active_stationarity": fixed_sign_stationarity}
    with (out / "fixed_support_coefficients.npz").open("xb") as handle:
        np.savez_compressed(handle, **arrays)
    summary = {"status": "one_fixed_support_solve_completed", "diagnostic_only": True,
               "elapsed_seconds": time.monotonic() - started, "cholesky_solve_seconds": solve_elapsed,
               "cholesky_factorizations": 1, "cholesky_solves": 1, "active_set_adaptations": 0,
               "n_fitting_observed": n, "n_sources": X.shape[1], "active_count": len(active),
               "target_position": warning["target_position"], "target_global_column": warning["target_global_column"],
               "target_cpg": warning["target_cpg"], "fraction": warning["fraction"], "alpha": alpha, "rho": .5,
               "original_certificate": before, "polished_certificate": after,
               "all_active_signs_preserved": bool(sign_preserved.all()),
               "active_sign_change_count": int(np.sum(~sign_preserved)),
               "new_exact_zero_count_within_active": int(np.sum(active_solution == 0.)),
               "inactive_coefficients_remain_exact_zero": bool(np.all(polished[original == 0.] == 0.)),
               "fixed_sign_active_stationarity_max_abs": float(np.max(np.abs(fixed_sign_stationarity))),
               "coefficient_shift_l1": float(np.sum(np.abs(shift))),
               "coefficient_shift_l2": float(np.linalg.norm(shift)),
               "coefficient_shift_max_abs": float(np.max(np.abs(shift))),
               "original_min_nonzero_absolute_coefficient": float(np.min(np.abs(original[active]))),
               "full_objective_change": after["fit_objective"] - before["fit_objective"],
               "output_coefficient_sha256": sha(out / "fixed_support_coefficients.npz"),
               "array_hashes": {key: helper.array_hash(value) for key, value in arrays.items()},
               "provenance_sha256": sha(out / "provenance.json"),
               "original_study_complete": False, "no_query_caches_or_outcomes_read": True,
               "no_automatic_acceptance_or_recipe_change": True}
    require(sha(args.helper_path) == HELPER_SHA and sha(args.auditor_path) == AUDITOR_SHA, "frozen source changed")
    save_json(out / "fixed_support_summary.json", summary)
    return summary


def main():
    """Require explicit inputs; the root supervisor owns the60-second bound."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("helper-path", "auditor-path", "capture-summary", "capture-warning", "capture-coefficients", "raw-fit", "reference", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        report = diagnose(args)
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
