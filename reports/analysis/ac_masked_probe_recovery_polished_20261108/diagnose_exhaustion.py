"""Fitting-only EN-prefix capture for the first frozen amended-solver failure.

No ridge, graph or PCA fit, query cache, query truth or accuracy output is read.
The root supervisor must impose the reviewed420-second process bound.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import resource
import sys
import time

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

HELPER_SHA = "85ed4a8d540e0c26a855fa90a40f6f10b53a86a9f9de00b6d28078a7d6cf742d"
BASE_SHA = "b5588673049a618caa13dfde69ce82221d8310149da8259cc4d79c676a34d0ed"
AUDITOR_SHA = "e0a9673b7f8db4d98d230af7c076e001f588a49d05d0dfc419400ec196d0aeb0"
PLAN_SHA = "b69d91ccea9f230d367198d13b34a41d477c362b7126cd0bb414bb255f4d0c18"
RAW_SHA = "0fed50bfcdc03957e91e2db56fc6e5801b6c143a3fe8450eb7f68ec939638c51"
REFERENCE_SHA = "812fd9ef4d1b32f0d3c203e4119b81e206f1643b54414235d0bd9786096e22f4"
EXHAUSTED = "ElasticNet candidate uncertified after50 CD blocks"
CD_FIELDS = ("block_index", "iterations", "cumulative_iterations", "reported_dual_gap", "warning_count",
             "warning_text", "input_coefficient_sha256", "coefficient", "certificate", "pass", "polish_index", "empty_support_skipped")
POLISH_FIELDS = ("parent_cd_index", "coefficient", "certificate", "sign_preserved", "inactive_zero",
                 "objective_delta", "objective_allowance", "objective_pass", "certificate_pass", "accepted")


def require(condition, message):
    """Stop when provenance or a fitting-only boundary differs."""
    if not condition:
        raise ValueError(message)


def safe_path(value):
    """Resolve explicit paths without symlinks or prohibited components."""
    path = Path(value).expanduser().absolute()
    require(".." not in path.parts and not {p.lower() for p in path.parts} &
            {"agent", "third_party", "runs_with_test_metrics"}, "unsafe path")
    require(all(not p.is_symlink() for p in (path, *path.parents)), "symlinked path")
    return path.resolve()


def sha(path):
    """Hash only explicitly permitted source, fitting cache or metadata."""
    digest = hashlib.sha256()
    with safe_path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_file(path, expected):
    """Read one exact-bound metadata file."""
    require(sha(path) == expected, "JSON pin differs: " + str(path))
    return json.loads(safe_path(path).read_text())


def save_json(path, value):
    """Create finite diagnostic metadata without replacing artifacts."""
    with Path(path).open("x") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def load_npz(path, expected):
    """Read only an explicitly pinned pickle-free fitting archive."""
    require(sha(path) == expected, "fitting archive pin differs")
    with np.load(safe_path(path), allow_pickle=False) as saved:
        return {key: saved[key] for key in saved.files}


def load_module(path, name, expected):
    """Import pinned first-party code without invoking its main function."""
    require(sha(path) == expected, "source pin differs: " + str(path))
    spec = importlib.util.spec_from_file_location(name, safe_path(path))
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


def verify_runtime(saved):
    """Match the pinned CPU environment while permitting newly loaded pools."""
    packages = {key: importlib.metadata.version(key) for key in ("numpy", "scipy", "scikit-learn", "threadpoolctl")}
    require(packages == saved["packages"], "numerical package versions differ from failed smoke")
    require(platform.python_version() == saved["python"], "Python runtime differs from failed smoke")
    require(saved["device"] == "cpu" and saved["blas_threads"] == 4, "failed smoke CPU/thread contract differs")
    affinity = sorted(os.sched_getaffinity(0))
    require(affinity == saved["cpu_affinity"] == [0, 1, 2, 3], "CPU affinity differs from frozen runtime")
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == saved["CUDA_VISIBLE_DEVICES"] == "", "GPU visibility differs from CPU contract")
    pools = threadpool_info()
    require(bool(pools) and all(pool.get("num_threads") == 4 for pool in pools), "loaded numerical pool is not four-threaded")
    for known in saved["threadpools"]:
        require(isinstance(known.get("filepath"), str) and bool(known["filepath"]), "known numerical library path is missing")
        matches = [pool for pool in pools if pool.get("filepath") == known["filepath"]]
        require(len(matches) == 1, "known numerical library is missing or ambiguous")
        for key in ("user_api", "internal_api", "prefix", "version", "threading_layer", "architecture"):
            if key in known:
                require(matches[0].get(key) == known[key], "known numerical library differs: " + key)
    return {"python": platform.python_version(), "packages": packages, "device": "cpu", "blas_threads": 4,
            "cpu_affinity": affinity, "CUDA_VISIBLE_DEVICES": "", "threadpools": pools,
            "known_pool_entries_matched": len(saved["threadpools"]), "additional_loaded_pools_allowed": True}


def prepare(args):
    """Validate the incomplete smoke and independently rebuild fitting moments."""
    run = safe_path(args.failed_run)
    require(not (run / "completion.json").exists(), "input smoke is already complete")
    config = json_file(run / "config.json", args.config_sha256)
    failure = json_file(run / "failure.json", args.failure_sha256)
    require(config["scope"] == "smoke" and config["plan_sha256"] == PLAN_SHA, "wrong smoke scope or plan")
    sources = config["source_sha256"]
    require(sources["masked_probe_polished_ac.py"] == HELPER_SHA and sources["masked_probe_ac.py"] == BASE_SHA,
            "smoke scientific source map differs")
    require(failure["status"] == "failed" and failure["error_type"] == "FloatingPointError"
            and failure["short_structural_cause"] == EXHAUSTED, "input failure is not the declared incomplete smoke")
    require(sha(run / "masks.jsonl") == args.masks_sha256 and sha(args.plan) == PLAN_SHA, "mask or plan pin differs")
    helper = load_module(args.helper_path, "e16_exhaustion_frozen_solver", HELPER_SHA)
    audit = load_module(args.auditor_path, "e16_exhaustion_frozen_audit", AUDITOR_SHA)
    require(helper.PLAN_SHA == PLAN_SHA and helper.BASE_SHA == BASE_SHA, "imported numerical contract differs")
    runtime = verify_runtime(config["environment"])
    fitting, reference = load_npz(args.raw_fit, RAW_SHA), load_npz(args.reference, REFERENCE_SHA)
    raw = helper.base.raw_beta(fitting["raw_beta_F"], "failure-capture fitting F")
    require(raw.shape[1] == 2000 and np.array_equal(fitting["rows"], reference["ref__fit_rows"])
            and np.array_equal(fitting["screen_global_columns"], reference["ref__global_columns"]), "fitting identities differ")
    moments = audit.observed_moments(raw)
    for name, expected in (("mean", moments["mean"]), ("sd", moments["sd"]), ("scale", moments["scale"]),
                           ("constant", moments["constant"].astype(np.uint8)), ("small", moments["low"].astype(np.uint8)),
                           ("observed_count", moments["count"])):
        require(np.array_equal(reference["ref__" + name], expected), "independent fitting moments differ: " + name)
    z, observed = helper.base.normalize(raw, reference["ref__mean"], reference["ref__scale"])
    require(np.array_equal(observed, moments["observed"]), "independent observation mask differs")
    panels = [json.loads(line) for line in (run / "masks.jsonl").read_text().splitlines()]
    selected = [p for p in panels if (p["seed"], p["fold"], p["panel"]) == (0, 0, 0)]
    require(len(selected) == 1, "unique fitting panel0 required")
    panel = selected[0]
    masked = np.random.Generator(np.random.PCG64(251000)).permutation(2000)[:200]
    available = np.flatnonzero(~np.isin(np.arange(2000), masked)).astype(np.int64)
    targets = np.asarray(panel["target_positions"], dtype=np.int64)
    require(panel["masked_positions"] == masked.tolist() and panel["available_positions"] == available.tolist(), "fixed panel differs")
    require(len(targets) > 0 and len(np.unique(targets)) == len(targets) and np.isin(targets, masked).all(), "invalid masked target identities")
    require(panel["target_global_columns"] == reference["ref__global_columns"][targets].tolist(), "target columns differ")
    provenance = {"script_sha256": sha(__file__), "helper_sha256": HELPER_SHA, "original_helper_sha256": BASE_SHA,
                  "auditor_sha256": AUDITOR_SHA, "plan_sha256": PLAN_SHA, "config_sha256": args.config_sha256,
                  "failure_sha256": args.failure_sha256, "masks_sha256": args.masks_sha256,
                  "raw_fit_sha256": RAW_SHA, "reference_sha256": REFERENCE_SHA,
                  "source_sha256_from_failed_smoke": sources, "failed_smoke_command": config.get("command"),
                  "failed_smoke_run": config.get("run"), "failed_smoke_created_at": config.get("created_at"),
                  "actual_paths": {key: str(safe_path(getattr(args, key))) for key in
                                   ("failed_run", "helper_path", "auditor_path", "raw_fit", "reference", "plan")},
                  "independent_fitting_moments_verified": True, "no_PCA_ridge_or_graph_fit": True,
                  "no_query_caches_or_outcomes_read": True, "original_and_revised_smokes_incomplete": True,
                  "read_allowlist": ["config.json", "failure.json", "masks.jsonl", "raw_fit.npz", "reference.npz", "pinned source closure"],
                  "runtime_matches_failed_smoke": True, "environment": runtime,
                  "blas_threads": 4, "threadpools": runtime["threadpools"], "packages": runtime["packages"]}
    return helper, audit, raw, reference, z, observed, panel, available, targets, provenance


def allowed_records(records, fields, width):
    """Copy only explicitly named numeric/string values from stage-record locals."""
    require(isinstance(records, list), "unexpected stage-record type")
    result = {}
    string_fields = {"warning_text", "input_coefficient_sha256"}
    integer_fields = {"block_index", "iterations", "cumulative_iterations", "warning_count", "polish_index", "parent_cd_index"}
    flag_fields = {"pass", "empty_support_skipped", "sign_preserved", "inactive_zero", "objective_pass", "certificate_pass", "accepted"}
    for field in fields:
        values = [record[field] for record in records]
        if field in ("coefficient", "certificate"):
            size = width if field == "coefficient" else 8
            value = np.stack([np.asarray(v, dtype=np.float64) for v in values]) if values else np.empty((0, size))
            require(value.shape == (len(records), size), "stage vector shape differs")
        else:
            dtype = str if field in string_fields else np.int64 if field in integer_fields else np.uint8 if field in flag_fields else np.float64
            value = np.asarray(values, dtype=dtype)
            require(value.shape == (len(records),), "stage scalar shape differs")
        if value.dtype.kind == "f":
            require(np.isfinite(value).all(), "completed stage record is nonfinite")
        result[field] = value.copy()
    return result


def capture_exception(error, helper, audit, X, y, initial, alpha, identity, context_arrays):
    """Extract a strict allowlist from the verified production solver frame only."""
    frames = []
    tb = error.__traceback__
    while tb is not None:
        if tb.tb_frame.f_code is helper._fit_en_alpha.__code__:
            require(Path(tb.tb_frame.f_code.co_filename).resolve() == Path(helper.__file__).resolve(), "solver traceback filename differs")
            frames.append(tb.tb_frame)
        tb = tb.tb_next
    require(len(frames) <= 1, "ambiguous production solver frame")
    arrays = {**context_arrays, "initial_coefficient": initial.copy(), "target_y_centered": y.copy()}
    summary = {"exception_type": type(error).__name__, "exception_message": str(error),
               "verified_solver_frame_present": bool(frames), "identity": identity,
               "status": "first_exhaustion_captured" if isinstance(error, FloatingPointError) and str(error) == EXHAUSTED else "first_other_exception_captured"}
    if not frames:
        return arrays, summary
    local = frames[0].f_locals
    require(np.array_equal(local["initial"], initial) and np.array_equal(local["yc"], y)
            and helper.array_hash(local["xc"]) == helper.array_hash(X) and float(local["alpha"]) == alpha,
            "production exception-frame fitting context differs")
    cd = allowed_records(local.get("cd_records", []), CD_FIELDS, X.shape[1])
    polish = allowed_records(local.get("polish_records", []), POLISH_FIELDS, X.shape[1])
    arrays.update({"cd_" + key: value for key, value in cd.items()})
    arrays.update({"polish_" + key: value for key, value in polish.items()})
    # Retain finite or nonfinite last numeric vectors explicitly; never inspect
    # or serialize the estimator object, traceback, frame or arbitrary locals.
    last = {}
    for name in ("cd", "trial"):
        if name in local:
            value = np.asarray(local[name], dtype=np.float64)
            require(value.shape == (X.shape[1],), "unexpected last-state shape")
            arrays["last_" + name + "_coefficient"] = value.copy()
            last[name + "_finite"] = bool(np.isfinite(value).all())
            if last[name + "_finite"]:
                last[name + "_independent_certificate"] = audit.optimality(X, y, value, alpha, elastic=True)
    summary.update(last, current_block=int(local.get("block", 0)), cumulative_iterations=int(local.get("cumulative", 0)),
                   completed_cd_calls=len(cd["iterations"]), completed_polish_trials=len(polish["parent_cd_index"]),
                   full1000_sweep_calls=int(np.sum(cd["iterations"] == 1000)),
                   early_return_calls=int(np.sum(cd["iterations"] < 1000)),
                   recorded_warning_count=int(np.sum(cd["warning_count"])),
                   direct_CD_pass_count=int(np.sum(cd["pass"])),
                   polish_sign_pass_count=int(np.sum(polish["sign_preserved"])),
                   polish_certificate_pass_count=int(np.sum(polish["certificate_pass"])),
                   polish_objective_pass_count=int(np.sum(polish["objective_pass"])),
                   accepted_polish_count=int(np.sum(polish["accepted"])),
                   X_centered_sha256=helper.array_hash(X), y_centered_sha256=helper.array_hash(y),
                   gram_sha256=helper.array_hash(local["gram"]), initial_coefficient_sha256=helper.array_hash(initial),
                   traceback_serialized=False, allowlisted_record_fields={"CD": list(CD_FIELDS), "polish": list(POLISH_FIELDS)})
    if len(cd["certificate"]):
        summary["last_CD_recorded_certificate"] = cd["certificate"][-1].tolist()
        summary["last_sklearn_gap"] = float(cd["reported_dual_gap"][-1])
    if len(polish["certificate"]):
        summary["last_polish_recorded_certificate"] = polish["certificate"][-1].tolist()
    return arrays, summary


def run(args):
    """Preserve exact EN group/target/alpha order and stop after its first error."""
    started = time.monotonic()
    helper, audit, raw, reference, z, observed, panel, available, targets, provenance = prepare(args)
    out = safe_path(args.out)
    require(not out.exists(), "fresh diagnostic output required")
    out.mkdir(parents=True)
    save_json(out / "provenance.json", provenance)
    save_json(out / "smoke_incomplete.json", {"status": "incomplete", "performance_produced": False,
        "failure_sha256": args.failure_sha256, "config_sha256": args.config_sha256,
        "helper_sha256": HELPER_SHA, "plan_sha256": PLAN_SHA, "masks_sha256": args.masks_sha256,
        "raw_fit_sha256": RAW_SHA, "reference_sha256": REFERENCE_SHA,
        "source_sha256": provenance["source_sha256_from_failed_smoke"],
        "runtime_command": provenance["failed_smoke_command"], "runtime_run": provenance["failed_smoke_run"],
        "provenance_sha256": sha(out / "provenance.json"), "diagnostic_does_not_resume_smoke": True})
    groups = {}
    for j in range(len(targets)):
        groups.setdefault(observed[:, targets[j]].tobytes(), []).append(j)
    prefix = []
    failed_arrays, failure_summary = None, None
    for group_id, members_list in enumerate(groups.values()):
        members = np.asarray(members_list, dtype=np.int64)
        row_mask = observed[:, targets[members[0]]]
        x = np.ascontiguousarray(z[row_mask][:, available])
        xmean, xc = helper.base.center_columns(x)
        # Fallback members remain in this grouped matrix before the cross
        # product, exactly as in the production fitting orchestrator.
        grouped_y = np.ascontiguousarray(z[row_mask][:, targets[members]])
        ymean, yc = helper.base.center_columns(grouped_y)
        cross = xc.T @ yc
        active_local = np.flatnonzero(~reference["ref__small"][targets[members]].astype(bool))
        if not len(active_local):
            continue
        gram = np.ascontiguousarray(xc.T @ xc)
        for local in active_local:
            j, target = int(members[local]), int(targets[members[local]])
            y = np.ascontiguousarray(yc[:, local])
            alpha_max = float(np.max(np.abs(cross[:, local])) / (len(xc) * .5))
            if alpha_max == 0.:
                continue
            initial = np.zeros(len(available))
            for ci, fraction in enumerate(helper.EN_FRACTIONS, 1):
                alpha = float(fraction * alpha_max)
                identity = {"group_id": group_id, "target_index": j, "target_position": target,
                    "target_global_column": int(reference["ref__global_columns"][target]), "target_cpg": panel["target_cpgs"][j],
                    "candidate_index": ci, "fraction": float(fraction), "alpha_max": alpha_max, "alpha": alpha,
                    "n_target_observed": len(y), "n_sources": len(available),
                    "target_observed_sha256": helper.array_hash(row_mask.astype(np.uint8)),
                    "grouped_y_centered_sha256": helper.array_hash(yc), "grouped_cross_sha256": helper.array_hash(cross),
                    "input_coefficient_sha256": helper.array_hash(initial)}
                with (out / "prefix_progress.jsonl").open("a") as handle:
                    handle.write(json.dumps({**identity, "stage": "started"}, sort_keys=True, allow_nan=False) + "\n")
                    handle.flush()
                fit_started = time.monotonic()
                try:
                    coefficient, certificate, evidence = helper.fit_en_alpha(xc, y, gram, alpha, initial.copy())
                except Exception as error:
                    context = {"available_positions": available, "available_global_columns": reference["ref__global_columns"][available],
                               "target_positions": targets, "group_member_target_indices": members,
                               "target_observed": row_mask.astype(np.uint8), "fit_observed_rows": reference["ref__fit_rows"][row_mask],
                               "source_center": xmean, "target_center": np.asarray([ymean[local]])}
                    failed_arrays, failure_summary = capture_exception(error, helper, audit, xc, y, initial, alpha, identity, context)
                    failure_summary["failing_candidate_elapsed_seconds"] = time.monotonic() - fit_started
                    break
                record = {**identity, "stage": "accepted", "elapsed_seconds": time.monotonic() - fit_started,
                          "coefficient_sha256": helper.array_hash(coefficient), "route": str(evidence["acceptance_route"][0]),
                          "certificate": certificate.tolist(), "cd_calls": len(evidence["cd_iterations"]),
                          "polish_trials": len(evidence["polish_parent_cd_index"])}
                prefix.append((record, coefficient.copy()))
                with (out / "prefix_progress.jsonl").open("a") as handle:
                    handle.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
                initial = coefficient.copy()
            if failure_summary is not None:
                break
        if failure_summary is not None:
            break
    arrays = {} if failed_arrays is None else failed_arrays
    arrays.update(prefix_coefficient=np.stack([v for _, v in prefix]) if prefix else np.empty((0, len(available))),
                  prefix_target_index=np.asarray([r["target_index"] for r, _ in prefix], dtype=np.int64),
                  prefix_candidate_index=np.asarray([r["candidate_index"] for r, _ in prefix], dtype=np.int64),
                  prefix_alpha=np.asarray([r["alpha"] for r, _ in prefix], dtype=np.float64),
                  prefix_certificate=np.asarray([r["certificate"] for r, _ in prefix], dtype=np.float64).reshape(-1, 8))
    for key, value in arrays.items():
        require(np.asarray(value).dtype.kind in "biufU", "unsafe capture dtype: " + key)
    with (out / "prefix_failure_states.npz").open("xb") as handle:
        np.savez_compressed(handle, **arrays)
    summary = failure_summary or {"status": "full_EN_prefix_passed", "scope": "all nonanalytic target/alpha problems in fitting panel0"}
    summary.update(diagnostic_only=True, original_and_revised_smokes_incomplete=True,
                   no_query_caches_or_outcomes_read=True, accepted_prefix_candidates=len(prefix),
                   elapsed_seconds=time.monotonic() - started, peak_rss_kib=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
                   artifact_sha256=sha(out / "prefix_failure_states.npz"), provenance_sha256=sha(out / "provenance.json"),
                   array_hashes={key: helper.array_hash(value) for key, value in arrays.items()})
    require(sha(args.helper_path) == HELPER_SHA and sha(args.raw_fit) == RAW_SHA
            and sha(args.reference) == REFERENCE_SHA, "bound fitting source/state changed")
    save_json(out / "diagnostic_summary.json", summary)
    return summary


def main():
    """Require explicit source/metadata pins; root imposes the420-second bound."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("failed-run", "helper-path", "auditor-path", "raw-fit", "reference", "plan", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("config-sha256", "failure-sha256", "masks-sha256"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        report = run(args)
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
