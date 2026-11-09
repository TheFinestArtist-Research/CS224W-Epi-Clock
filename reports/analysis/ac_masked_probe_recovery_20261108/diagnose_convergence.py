"""Stop-at-first-warning E16 fitting-only diagnostic; root launcher execution only.

This does not resume or repair the failed study. No validation/scoring cache,
query, truth, prediction or metric file is opened. The frozen helper is patched
in memory only so a warning can be recorded after sklearn returns coefficients.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import inspect
import json
from pathlib import Path
import sys
import time
import warnings

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

HELPER_SHA = "b5588673049a618caa13dfde69ce82221d8310149da8259cc4d79c676a34d0ed"
RUNNER_SHA = "3b76a97915b0d575d8a4cdfef6aaa3152f654619a97d5d93a2e4f5c6faafa690"
AUDITOR_SHA = "e0a9673b7f8db4d98d230af7c076e001f588a49d05d0dfc419400ec196d0aeb0"
PLAN_SHA = "d9fa3e8633430ac9b0da8444dd1cc0be5b5e591ecbac9692f28c569e39631043"


def require(condition, message):
    """Fail closed on an unbound source or fitting input."""
    if not condition:
        raise ValueError(message)


def safe_path(value):
    """Resolve explicit paths while excluding symlinks and closed components."""
    path = Path(value).expanduser().absolute()
    require(".." not in path.parts and not {p.lower() for p in path.parts} &
            {"agent", "third_party", "runs_with_test_metrics"}, "unsafe path")
    require(all(not p.is_symlink() for p in (path, *path.parents)), "symlinked path")
    return path.resolve()


def sha(path):
    """Hash only an explicitly selected source or metadata/cache file."""
    digest = hashlib.sha256()
    with safe_path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_json(path, value):
    """Create finite diagnostic evidence without replacing earlier outputs."""
    with Path(path).open("x") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def load_module(path, name, expected_sha):
    """Import a pinned first-party source without invoking its main function."""
    require(sha(path) == expected_sha, "source pin differs: " + str(path))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_numeric(path):
    """Load one explicitly permitted pickle-free fitting cache."""
    with np.load(safe_path(path), allow_pickle=False) as saved:
        return {name: saved[name] for name in saved.files}


class FirstRecordedWarning(Exception):
    """Terminate immediately after recording the first returned warned fit."""


def gram_optimality(gram, cross, y_squared_norm, coefficient, alpha, n):
    """Evaluate the Gram-form dual gap and KKT at fixed coefficients, without a solve."""
    product = gram @ coefficient
    l1, l2 = n * alpha * .5, n * alpha * .5
    dual_vector = cross - product - l2 * coefficient
    dual_norm = float(np.max(np.abs(dual_vector)))
    factor = l1 / dual_norm if dual_norm > l1 else 1.
    residual_squared_norm = float(y_squared_norm - 2. * (coefficient @ cross) + coefficient @ product)
    beta_squared_norm = float(coefficient @ coefficient)
    gap = (.5 * residual_squared_norm * (1. + factor ** 2)
           + l1 * np.sum(np.abs(coefficient))
           - factor * (y_squared_norm - coefficient @ cross)
           + .5 * l2 * (1. + factor ** 2) * beta_squared_norm) / n
    gradient = (product - cross) / n + .5 * alpha * coefficient
    nonzero = coefficient != 0.
    violation = np.maximum(np.abs(gradient) - .5 * alpha, 0.)
    violation[nonzero] = np.abs(gradient[nonzero] + .5 * alpha * np.sign(coefficient[nonzero]))
    values = {"dual_gap": float(gap), "dual_norm_unnormalized": dual_norm, "dual_scale": float(factor),
              "residual_squared_norm_by_subtraction": residual_squared_norm,
              "kkt_max_abs": float(np.max(violation)), "coefficient_squared_norm": beta_squared_norm}
    require(all(np.isfinite(value) for value in values.values()), "nonfinite Gram diagnostic")
    return values


def prepare(args):
    """Bind frozen sources, original fit-cache evidence and saved normalization."""
    run = safe_path(args.failed_run)
    require(not (run / "completion.json").exists(), "completed study is not a failed-run diagnostic input")
    require(sha(run / "config.json") == args.config_sha256, "failed config pin differs")
    require(sha(run / "inputs.json") == args.inputs_sha256, "failed input-manifest pin differs")
    require(sha(run / "masks.jsonl") == args.masks_sha256, "failed mask metadata pin differs")
    config = json.loads((run / "config.json").read_text())
    inputs = json.loads((run / "inputs.json").read_text())
    require(config["plan_sha256"] == PLAN_SHA and config["source_sha256"]["masked_probe_ac.py"] == HELPER_SHA
            and config["source_sha256"]["masked_probe_context_ac.py"] == RUNNER_SHA, "failed source provenance differs")
    require(config["scope"] == "smoke", "this diagnostic is restricted to the failed seed0/fold0 smoke")
    helper = load_module(safe_path(args.helper_path), "e16_diagnostic_frozen_helper", HELPER_SHA)
    audit = load_module(safe_path(args.auditor_path), "e16_diagnostic_independent_audit", args.auditor_sha256)
    require(helper.PLAN_SHA == PLAN_SHA and args.auditor_sha256 == AUDITOR_SHA, "diagnostic science/source pin differs")
    records = [row for row in inputs["selected_blocks"] if (row["seed"], row["fold"], row["role"]) == (0, 0, "fit")]
    require(len(records) == 1, "unique fitting input record required")
    record = records[0]
    require(record["path"] == "artifacts/s0_f0/raw_fit.npz", "unexpected fitting cache path")
    fit_path = run / record["path"]
    reference_path = run / "artifacts/s0_f0/reference.npz"
    require(sha(fit_path) == record["sha256"], "saved fitting cache differs")
    require(sha(reference_path) == args.reference_sha256, "saved reference pin differs")
    fitting, reference = load_numeric(fit_path), load_numeric(reference_path)
    require(set(fitting) == set(record["arrays"]), "fitting cache key coverage differs")
    for name, value in fitting.items():
        expected = record["arrays"][name]
        require(list(value.shape) == expected["shape"] and value.dtype.str == expected["dtype"]
                and helper.array_hash(value) == expected["sha256"], "fitting array differs: " + name)
    raw = helper.raw_beta(fitting["raw_beta_F"], "diagnostic fitting F")
    require(raw.shape[1] == 2000, "frozen F width differs")
    require(np.array_equal(reference["ref__fit_rows"], fitting["rows"])
            and np.array_equal(reference["ref__global_columns"], fitting["screen_global_columns"]), "reference fitting identities differ")
    mean, sd, constant, count = helper.observed_moments(raw)
    small = (constant.astype(bool) | (sd < helper.SD_FLOOR)).astype(np.uint8)
    for name, actual in (("mean", mean), ("sd", sd), ("constant", constant), ("small", small),
                         ("scale", np.where(small, 1., sd)), ("observed_count", count)):
        require(np.array_equal(reference["ref__" + name], actual), "saved fitting normalization differs: " + name)
    z, observed = helper.normalize(raw, reference["ref__mean"], reference["ref__scale"])
    masks = [json.loads(line) for line in (run / "masks.jsonl").read_text().splitlines()]
    selected = [p for p in masks if (p["seed"], p["fold"], p["panel"]) == (0, 0, 0)]
    require(len(selected) == 1, "unique failed panel metadata required")
    panel = selected[0]
    masked = np.random.Generator(np.random.PCG64(251000)).permutation(2000)[:200]
    require(panel["masked_positions"] == masked.tolist(), "frozen panel mask differs")
    available = np.flatnonzero(~np.isin(np.arange(2000), masked)).astype(np.int64)
    require(panel["available_positions"] == available.tolist(), "frozen available vocabulary differs")
    targets = np.asarray(panel["target_positions"], dtype=np.int64)
    require(len(targets) > 0 and len(np.unique(targets)) == len(targets) and np.isin(targets, masked).all(), "invalid masked fitting target identities")
    require(panel["target_global_columns"] == fitting["screen_global_columns"][targets].tolist(), "target global identities differ")
    bound = {"failed_run": str(run), "config_sha256": args.config_sha256, "inputs_sha256": args.inputs_sha256,
             "masks_sha256": args.masks_sha256, "fitting_cache_sha256": record["sha256"],
             "fitting_raw_array_sha256": helper.array_hash(raw), "reference_sha256": args.reference_sha256,
             "helper_sha256": HELPER_SHA, "runner_sha256": RUNNER_SHA, "auditor_sha256": args.auditor_sha256,
             "helper_path": str(safe_path(args.helper_path)), "auditor_path": str(safe_path(args.auditor_path)),
             "plan_sha256": PLAN_SHA, "input_verification": "saved fitting cache file and every array match pinned input manifest plus frozen source provenance",
             "original_source_cells_reloaded": False, "pca_refitted": False,
             "validation_or_scoring_caches_opened": False, "objective_or_solver_settings_changed": False}
    return helper, audit, helper.Reference(raw, z, observed, reference), panel, available, targets, bound


def diagnose(args):
    """Invoke the unchanged production order, stopping at its first warned fit."""
    started = time.monotonic()
    helper, audit, reference, panel, available, targets, bound = prepare(args)
    out = safe_path(args.out)
    require(not out.exists(), "fresh diagnostic output directory required")
    out.mkdir(parents=True)
    bound.update(script_sha256=sha(__file__), environment={
        "packages": {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "scikit-learn", "threadpoolctl")},
        "threadpools": threadpool_info(), "blas_threads": 4})
    save_json(out / "provenance.json", bound)
    original_class = helper.ElasticNet
    attempts = []
    warned_record = None

    class RecordingElasticNet(original_class):
        """Keep the exact estimator settings and capture its returned warning state."""

        def fit(self, X, y, *fit_args, **fit_kwargs):
            """Record caller identity, allow warning return, and stop immediately."""
            nonlocal warned_record
            caller = inspect.currentframe().f_back
            require(caller.f_code.co_name == "_fit_panel" and Path(caller.f_code.co_filename).resolve() == Path(helper.__file__).resolve(),
                    "unexpected estimator call site")
            context = caller.f_locals
            j, ci = int(context["j"]), int(context["ci"])
            target = int(targets[j])
            observed_rows = reference.observed[:, target]
            expected_y = np.ascontiguousarray(reference.z[observed_rows, target])
            ymean, expected_yc = helper.center_columns(expected_y[:, None])
            require(np.array_equal(y, expected_yc[:, 0]), "caller target vector differs from independently mapped target")
            require(np.array_equal(context["rows"], observed_rows), "caller target observation signature differs")
            require(np.array_equal(context["available"], available) and np.array_equal(context["targets"], targets), "caller panel identities differ")
            require(float(self.alpha) == float(helper.EN_FRACTIONS[ci - 1] * context["alpha_max"]), "caller alpha path differs")
            require(self.max_iter == 50000 and self.tol == 1e-8 and self.l1_ratio == .5 and self.selection == "cyclic"
                    and self.warm_start is True and self.fit_intercept is False, "solver setting changed")
            record = {"attempt": len(attempts), "target_index": j, "target_position": target,
                      "target_global_column": int(reference.arrays["ref__global_columns"][target]),
                      "target_cpg": panel["target_cpgs"][j], "group_id": int(context["group_id"]),
                      "candidate_index": ci, "fraction": float(helper.EN_FRACTIONS[ci - 1]),
                      "alpha_max": float(context["alpha_max"]), "alpha": float(self.alpha),
                      "n_observed_target": len(y), "n_sources": X.shape[1],
                      "target_observed_mask_sha256": helper.array_hash(observed_rows.astype(np.uint8)),
                      "target_y_sha256": helper.array_hash(y), "X_centered_sha256": helper.array_hash(X),
                      "warm_start_coefficient_present": hasattr(self, "coef_"),
                      "elapsed_before_fit_seconds": time.monotonic() - started}
            initial = np.asarray(self.coef_, dtype=np.float64).copy() if hasattr(self, "coef_") else np.zeros(X.shape[1])
            with (out / "attempts.jsonl").open("a") as handle:
                handle.write(json.dumps({**record, "stage": "started"}, sort_keys=True, allow_nan=False) + "\n")
                handle.flush()
            fit_started = time.monotonic()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                result = super().fit(X, y, *fit_args, **fit_kwargs)
            record.update(fit_elapsed_seconds=time.monotonic() - fit_started, iterations=int(self.n_iter_),
                          sklearn_dual_gap=float(self.dual_gap_),
                          warnings=[{"category": warning.category.__name__, "message": str(warning.message)} for warning in caught])
            attempts.append(record)
            with (out / "attempts.jsonl").open("a") as handle:
                handle.write(json.dumps({**record, "stage": "returned"}, sort_keys=True, allow_nan=False) + "\n")
            if not caught:
                return result
            # This branch runs before production en_certificate or any next fit.
            coef = np.asarray(self.coef_, dtype=np.float64).copy()
            require(np.isfinite(coef).all(), "warned fit returned nonfinite coefficients")
            optimality = audit.optimality(X, y, coef, float(self.alpha), elastic=True)
            fresh_gram = X.T @ X
            fresh_cross = X.T @ y
            y_squared = float(y @ y)
            fresh_gram_check = gram_optimality(fresh_gram, fresh_cross, y_squared, coef, float(self.alpha), len(y))
            original_gram_check = gram_optimality(np.asarray(self.precompute), fresh_cross, y_squared,
                                                   coef, float(self.alpha), len(y))
            gram_difference = fresh_gram - np.asarray(self.precompute)
            direct_residual = y - X @ coef
            matrix_diagnostics = {"fresh_gram_sha256": helper.array_hash(fresh_gram),
                                  "production_gram_sha256": helper.array_hash(np.asarray(self.precompute)),
                                  "fresh_minus_production_gram_max_abs": float(np.max(np.abs(gram_difference))),
                                  "fresh_minus_production_gram_frobenius": float(np.linalg.norm(gram_difference)),
                                  "fresh_cross_sha256": helper.array_hash(fresh_cross),
                                  "direct_residual_squared_norm": float(direct_residual @ direct_residual),
                                  "y_squared_norm": y_squared}
            upper = 1.01e-8 * float(np.mean(y * y, dtype=np.float64)) + 1e-12
            saved = {"coefficient": coef, "initial_coefficient": initial,
                     "target_observed": observed_rows.astype(np.uint8),
                     "fit_observed_rows": reference.arrays["ref__fit_rows"][observed_rows],
                     "available_positions": available, "available_global_columns": reference.arrays["ref__global_columns"][available],
                     "source_center": np.asarray(context["xmean"], dtype=np.float64),
                     "target_center": np.asarray([ymean[0]], dtype=np.float64),
                     "target_y_centered": np.asarray(y, dtype=np.float64),
                     "intercept": np.asarray([ymean[0] - context["xmean"] @ coef], dtype=np.float64)}
            with (out / "first_warning_coefficients.npz").open("xb") as handle:
                np.savez_compressed(handle, **saved)
            warned_record = {**record, "independent_optimality": optimality,
                             "fresh_gram_optimality": fresh_gram_check,
                             "production_gram_optimality_at_returned_coefficients": original_gram_check,
                             "matrix_diagnostics": matrix_diagnostics,
                             "sklearn_dual_gap_unnormalized": float(self.dual_gap_) * len(y),
                             "sklearn_warning_tolerance_unnormalized": self.tol * float(np.sum(y * y, dtype=np.float64)),
                             "declared_dual_gap_upper": upper,
                             "declared_sklearn_gap_pass": bool(-1e-12 <= self.dual_gap_ <= upper),
                             "declared_independent_gap_pass": bool(-1e-12 <= optimality["dual_gap"] <= upper),
                             "declared_kkt_pass": bool(optimality["kkt_max_abs"] <= 1e-6),
                             "declared_intercept_pass": bool(optimality["intercept_gradient_abs"] <= 1e-10),
                             "production_warnings_fatal": True,
                             "coefficient_artifact_sha256": sha(out / "first_warning_coefficients.npz"),
                             "coefficient_array_hashes": {key: helper.array_hash(value) for key, value in saved.items()}}
            save_json(out / "first_warning.json", warned_record)
            raise FirstRecordedWarning("first estimator warning recorded; no continuation")

    helper.ElasticNet = RecordingElasticNet
    try:
        reference.fit_panel(available, targets, 0, 0, 0)
        status = "no_warning_reproduced"
    except FirstRecordedWarning:
        status = "stopped_at_first_recorded_warning"
    finally:
        helper.ElasticNet = original_class
    require(sha(args.helper_path) == HELPER_SHA, "frozen helper source changed")
    summary = {"status": status, "diagnostic_only": True, "original_study_complete": False,
               "fit_calls_returned": len(attempts), "elapsed_seconds": time.monotonic() - started,
               "first_warning_target_position": warned_record["target_position"] if warned_record else None,
               "first_warning_candidate_index": warned_record["candidate_index"] if warned_record else None,
               "no_solver_continuation": True, "no_query_caches_or_outcomes_read": True, **bound}
    save_json(out / "diagnostic_summary.json", summary)
    return summary


def main():
    """Require explicit reviewed pins; the external root launcher owns the cap."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--failed-run", type=Path, required=True)
    parser.add_argument("--helper-path", type=Path, required=True)
    parser.add_argument("--auditor-path", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--inputs-sha256", required=True)
    parser.add_argument("--masks-sha256", required=True)
    parser.add_argument("--reference-sha256", required=True)
    parser.add_argument("--auditor-sha256", default=AUDITOR_SHA)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        report = diagnose(args)
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
