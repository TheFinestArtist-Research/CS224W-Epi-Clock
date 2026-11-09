"""Bounded fitting-only replay of one fixed E16 alpha path from zero.

This diagnostic uses the production revised solver. It reads only the previously
captured fitting problem, never validation/scoring caches or reconstruction loss.
The root launcher supplies the wall bound and source pins.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np
from threadpoolctl import threadpool_limits

CAPTURE_CODE_SHA = "3bfb60bba8917c5ae1cf38f75bb605a595717d37f405387786f662e9b686bc7e"


def pinned_module(path, name, expected):
    """Import one explicitly pinned source, without invoking its main function."""
    path = Path(path).resolve()
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("source pin differs: " + str(path))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def run(args):
    """Fit the four declared alphas once, starting at zero and accepting in order."""
    started = time.monotonic()
    capture_code = pinned_module(args.capture_code, "e16_hybrid_capture", CAPTURE_CODE_SHA)
    (base, audit, capture, warning, captured, reference, X, y, xmean, ymean,
     captured_coefficient, captured_alpha) = capture_code.reconstruct(args)
    helper = pinned_module(args.revised_helper, "e16_hybrid_production", args.revised_helper_sha256)
    capture_code.require(helper.PLAN_SHA == args.plan_sha256, "revised plan pin differs")
    capture_code.require(capture_code.sha(args.plan) == args.plan_sha256, "plan bytes differ")
    out = capture_code.safe_path(args.out)
    capture_code.require(not out.exists(), "fresh diagnostic directory required")
    out.mkdir(parents=True)
    gram = np.ascontiguousarray(X.T @ X)
    recomputed_alpha_max = float(np.max(np.abs(X.T @ y)) / (len(y) * .5))
    capture_code.require(np.isclose(recomputed_alpha_max, warning["alpha_max"], rtol=1e-12, atol=1e-15),
                         "captured alpha maximum differs")
    # Preserve the exact original grouped-product alpha values after checking
    # them against this independent single-target matrix product.
    alpha_max = float(warning["alpha_max"])
    coefficient = np.zeros(X.shape[1], dtype=np.float64)
    initial_hash = base.array_hash(coefficient)
    rows = []
    arrays = {"fractions": np.asarray([.9, .5, .1, .01]), "initial_coefficient": coefficient.copy()}
    for index, fraction in enumerate(arrays["fractions"]):
        alpha = float(fraction * alpha_max)
        input_hash = base.array_hash(coefficient)
        fit_started = time.monotonic()
        coefficient, certificate, evidence = helper.fit_en_alpha(X, y, gram, alpha, coefficient.copy())
        elapsed = time.monotonic() - fit_started
        independent = audit.optimality(X, y, coefficient, alpha, elastic=True)
        capture_code.require(all(np.isfinite(value) for value in independent.values()),
                             "nonfinite independent certificate")
        capture_code.require(independent["kkt_max_abs"] <= 1e-6
                             and independent["intercept_gradient_abs"] <= 1e-10
                             and -1e-12 <= independent["dual_gap"] <= independent["dual_gap_upper"],
                             "independent final certificate failed")
        arrays[f"coefficient_{index}"] = np.asarray(coefficient).copy()
        arrays[f"certificate_{index}"] = np.asarray(certificate).copy()
        capture_code.require(isinstance(evidence, dict), "numeric stage evidence missing")
        for key, value in evidence.items():
            value = np.asarray(value)
            capture_code.require(value.dtype.kind in "biufU", "unsafe stage evidence dtype")
            if value.dtype.kind in "f":
                capture_code.require(np.isfinite(value).all(), "nonfinite stage evidence")
            arrays[f"path_{index}__{key}"] = value.copy()
        rows.append({"fraction": float(fraction), "alpha": alpha, "elapsed_seconds": elapsed,
                     "input_coefficient_sha256": input_hash,
                     "coefficient_sha256": base.array_hash(coefficient),
                     "independent_final_certificate": independent,
                     "total_cd_sweeps": int(certificate[6]),
                     "stage_evidence_keys": sorted(evidence)})
    artifact = out / "path_coefficients.npz"
    with artifact.open("xb") as handle:
        np.savez_compressed(handle, **arrays)
    summary = {"status": "completed", "diagnostic_only": True,
               "started_from_exact_zero": True, "initial_coefficient_sha256": initial_hash,
               "captured_coefficient_used_for_initialization": False,
               "no_query_caches_or_outcomes_read": True, "original_E16_still_incomplete": True,
               "plan_sha256": args.plan_sha256, "revised_helper_sha256": args.revised_helper_sha256,
               "capture_code_sha256": CAPTURE_CODE_SHA, "script_sha256": capture_code.sha(__file__),
               "capture_summary_sha256": capture_code.SUMMARY_SHA,
               "raw_fit_sha256": capture["fitting_cache_sha256"],
               "reference_sha256": capture["reference_sha256"],
               "X_centered_sha256": base.array_hash(X), "y_centered_sha256": base.array_hash(y),
               "target_cpg": warning["target_cpg"], "alpha_max": alpha_max,
               "paths": rows, "coefficient_artifact_sha256": capture_code.sha(artifact),
               "elapsed_seconds": time.monotonic() - started,
               "peak_rss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
               "blas_threads": 4}
    capture_code.require(capture_code.sha(args.revised_helper) == args.revised_helper_sha256,
                         "revised helper changed during diagnostic")
    capture_code.save_json(out / "diagnostic_summary.json", summary)
    return summary


def main():
    """Require exact fitting-only input paths and a reviewed production source."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture-code", "helper-path", "auditor-path", "capture-summary", "capture-warning",
                 "capture-coefficients", "raw-fit", "reference", "revised-helper", "plan", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--revised-helper-sha256", required=True)
    parser.add_argument("--plan-sha256", required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        report = run(args)
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
