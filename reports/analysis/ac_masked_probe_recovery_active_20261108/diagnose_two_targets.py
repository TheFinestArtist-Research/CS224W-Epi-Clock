"""Root-bounded, fitting-only production paths for two captured E16 targets.

The pinned prior preparation reads fitting caches and structural metadata only.
Both new paths begin at exact zero; captured coefficients are never loaded.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import resource
import sys
import time
from types import ModuleType, SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

REPO = Path(__file__).resolve().parents[3]
ENTRYPOINT = REPO / "src/diagnose_masked_probe_active_ac.py"
PLAN_SHA = "cb07f1215e479842b2b4a1e373c654c1d0bd70e78ba36af5ca83acbde20173f9"
PREPARE_SHA = "06cfce3ccda6e2661e5d3fe06cf2ed3831a0b46ea43044a1220f9ff8593302be"
OLD_HELPER_SHA = "85ed4a8d540e0c26a855fa90a40f6f10b53a86a9f9de00b6d28078a7d6cf742d"
AUDITOR_SHA = "e0a9673b7f8db4d98d230af7c076e001f588a49d05d0dfc419400ec196d0aeb0"
CONFIG_SHA = "481413ea5a472884da1af2ebe30c60f5a035377b1c3cc3f8410070741973b382"
FAILURE_SHA = "4bd678c401c9274c3f6706ff5643c5c16fa56b234647eb842936e8e5ffff56a8"
MASKS_SHA = "a619df13825f0aea8f379ef56d8256c79e03283dca59dc2f9ffa98feb831f650"
FIRST_SUMMARY_SHA = "4b0839852ec079795113eef4d4f004e96ede21fc4cacefbae0bead33815c61c0"
FIRST_WARNING_SHA = "67e6f58e575eb98514549468c602f6fcd6ccee1466ac6d501a66f47389fe9976"
EXHAUSTION_SHA = "60f5de43272cba0aafb90cee5a60e75e220b6b0486b4ce741c91993eb328ead4"
TARGET_NAMES = ("cg01097384", "cg10364115")


def require(condition, message):
    """Stop when a source, fitting identity or numerical contract differs."""
    if not condition:
        raise ValueError(message)


def safe_path(value):
    """Reject symlinks and closed lexical paths before resolution."""
    path = Path(value).expanduser().absolute()
    require(".." not in path.parts and not {p.lower() for p in path.parts} &
            {"agent", "third_party", "runs_with_test_metrics"} and
            not any(re.fullmatch(r"(?:train_log_.*\.csv|history_.*\.json|q_.*\.log)", p) for p in path.parts),
            "closed or unsafe path")
    require(all(not p.is_symlink() for p in (path, *path.parents)), "symlinked path")
    return path.resolve()


def sha(path):
    """Hash an explicitly permitted source or fitting-only artifact."""
    digest = hashlib.sha256()
    with safe_path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def mapping_hash(value):
    """Bind a portable source map with canonical finite JSON."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def save_json(path, value):
    """Create finite diagnostic metadata without replacing earlier evidence."""
    with Path(path).open("x") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def json_file(path, expected):
    """Read only exact-bound fitting metadata."""
    require(sha(path) == expected, "metadata pin differs: " + str(path))
    return json.loads(safe_path(path).read_text())


def pinned_module(path, name, expected):
    """Import pinned first-party code without invoking its main entry point."""
    require(sha(path) == expected, "source pin differs: " + str(path))
    spec = importlib.util.spec_from_file_location(name, safe_path(path))
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


def source_closure(modules):
    """Bind recursively imported first-party modules using repository-relative paths."""
    result = {str(Path(__file__).resolve().relative_to(REPO)): sha(__file__),
              str(ENTRYPOINT.relative_to(REPO)): sha(ENTRYPOINT)}
    pending, seen = list(modules), set()
    while pending:
        module = pending.pop()
        if id(module) in seen:
            continue
        seen.add(id(module))
        filename = getattr(module, "__file__", None)
        if not filename:
            continue
        path = safe_path(filename)
        if REPO not in path.parents or path.suffix != ".py":
            continue
        relative = path.relative_to(REPO)
        if relative.parts[0] != "src" and relative.parts[:2] != ("reports", "analysis"):
            continue
        result[str(relative)] = sha(path)
        pending.extend(value for value in vars(module).values() if isinstance(value, ModuleType))
    return dict(sorted(result.items()))


def load_sources(args):
    """Load the old preparation and new production helper as separate pinned modules."""
    require(sha(args.plan) == PLAN_SHA, "active plan bytes differ")
    for name in ("prepare_code", "helper_path", "auditor_path", "active_helper"):
        path = safe_path(getattr(args, name))
        require(REPO in path.parents, "scientific source must be inside the explicit snapshot: " + name)
        relative = path.relative_to(REPO)
        require(relative.parts[0] == "src" or relative.parts[:2] == ("reports", "analysis"),
                "scientific source is outside the first-party roots: " + name)
    prepare = pinned_module(args.prepare_code, "e16_active_diagnostic_prepare", PREPARE_SHA)
    old = pinned_module(args.helper_path, "e16_active_diagnostic_old_helper", OLD_HELPER_SHA)
    audit = pinned_module(args.auditor_path, "e16_active_diagnostic_old_audit", AUDITOR_SHA)
    helper = pinned_module(args.active_helper, "e16_active_diagnostic_production", args.active_helper_sha256)
    require(helper.PLAN_SHA == PLAN_SHA, "new production helper plan differs")
    sources = source_closure((prepare, old, audit, helper))
    script_key = str(Path(__file__).resolve().relative_to(REPO))
    dependencies = {k: v for k, v in sources.items() if k != script_key}
    return prepare, helper, audit, sources, mapping_hash(dependencies)


def prepare_inputs(args, prepare):
    """Verify both captures and rebuild fitting normalization through the old gate."""
    first = json_file(args.first_capture_summary, FIRST_SUMMARY_SHA)
    warning = json_file(args.first_capture_warning, FIRST_WARNING_SHA)
    exhaustion = json_file(args.exhaustion_summary, EXHAUSTION_SHA)
    require(first["diagnostic_only"] is True and first["no_query_caches_or_outcomes_read"] is True
            and first["status"] == "stopped_at_first_recorded_warning", "first capture is not completed fitting-only evidence")
    require(exhaustion["status"] == "first_exhaustion_captured" and exhaustion["diagnostic_only"] is True
            and exhaustion["no_query_caches_or_outcomes_read"] is True, "exhaustion capture is not completed fitting-only evidence")
    old_args = SimpleNamespace(failed_run=args.failed_run, helper_path=args.helper_path, auditor_path=args.auditor_path,
        raw_fit=args.raw_fit, reference=args.reference, plan=args.prior_plan,
        config_sha256=CONFIG_SHA, failure_sha256=FAILURE_SHA, masks_sha256=MASKS_SHA)
    old, audit, raw, ref, z, observed, panel, available, targets, provenance = prepare.prepare(old_args)
    require(first["fitting_cache_sha256"] == provenance["raw_fit_sha256"]
            and first["reference_sha256"] == provenance["reference_sha256"], "captures do not share exact fitting caches")
    require(warning["target_cpg"] == TARGET_NAMES[0] and exhaustion["identity"]["target_cpg"] == TARGET_NAMES[1],
            "fixed diagnostic targets differ")
    return old, audit, ref, z, observed, panel, available, targets, provenance, warning, exhaustion


def grouped_problem(base, ref, z, observed, panel, available, targets, target_name):
    """Reproduce production target groups and full multicolumn cross arithmetic."""
    matching = [j for j, name in enumerate(panel["target_cpgs"]) if name == target_name]
    require(len(matching) == 1, "diagnostic target is absent or duplicated")
    target_index = matching[0]
    groups = {}
    for j in range(len(targets)):
        groups.setdefault(observed[:, targets[j]].tobytes(), []).append(j)
    group_id, members = next((i, np.asarray(values, dtype=np.int64)) for i, values in enumerate(groups.values())
                             if target_index in values)
    local = int(np.flatnonzero(members == target_index)[0])
    row_mask = observed[:, targets[target_index]]
    x = np.ascontiguousarray(z[row_mask][:, available])
    xmean, xc = base.center_columns(x)
    # Fallback columns intentionally remain in the group, as in production.
    ygroup = np.ascontiguousarray(z[row_mask][:, targets[members]])
    ymean, yc = base.center_columns(ygroup)
    cross = xc.T @ yc
    gram = np.ascontiguousarray(xc.T @ xc)
    y = np.ascontiguousarray(yc[:, local])
    grouped_xty = np.ascontiguousarray(cross[:, local])
    alpha_max = float(np.max(np.abs(grouped_xty)) / (len(xc) * .5))
    source_ids = np.asarray(ref["ref__global_columns"][available], dtype=np.int64)
    target = int(targets[target_index])
    identity = {"target_cpg": target_name, "target_index": target_index, "target_position": target,
        "target_global_column": int(ref["ref__global_columns"][target]), "group_id": group_id,
        "group_member_target_indices": members.tolist(), "group_target_count": len(members),
        "n_observed_target": len(y), "n_sources": len(available), "alpha_max": alpha_max,
        "X_centered_sha256": base.array_hash(xc), "y_centered_sha256": base.array_hash(y),
        "target_observed_sha256": base.array_hash(row_mask.astype(np.uint8)),
        "grouped_y_centered_sha256": base.array_hash(yc), "grouped_cross_sha256": base.array_hash(cross),
        "grouped_Xty_sha256": base.array_hash(grouped_xty), "gram_sha256": base.array_hash(gram),
        "source_global_columns_sha256": base.array_hash(source_ids)}
    require(not ref["ref__small"][target] and alpha_max > 0., "captured target unexpectedly uses an analytic route")
    arrays = {"source_global_columns": source_ids, "available_positions": available,
        "group_member_target_indices": members, "fit_observed_rows": ref["ref__fit_rows"][row_mask],
        "source_center": xmean, "target_center": ymean[local:local + 1], "grouped_Xty": grouped_xty}
    return xc, y, gram, grouped_xty, source_ids, identity, arrays


def verify_capture_identity(identity, warning, exhaustion):
    """Check reconstructed objectives against the fixed captured identities."""
    if identity["target_cpg"] == TARGET_NAMES[0]:
        other = dict(warning, y_centered_sha256=warning["target_y_sha256"],
                     target_observed_sha256=warning["target_observed_mask_sha256"])
        keys = ("target_cpg", "target_index", "target_position", "target_global_column", "group_id",
                "n_observed_target", "n_sources", "alpha_max", "X_centered_sha256", "y_centered_sha256", "target_observed_sha256")
    else:
        other = dict(exhaustion["identity"], n_observed_target=exhaustion["identity"]["n_target_observed"],
                     X_centered_sha256=exhaustion["X_centered_sha256"], y_centered_sha256=exhaustion["y_centered_sha256"],
                     gram_sha256=exhaustion["gram_sha256"])
        keys = ("target_cpg", "target_index", "target_position", "target_global_column", "group_id", "n_observed_target",
                "n_sources", "alpha_max", "X_centered_sha256", "y_centered_sha256", "target_observed_sha256",
                "grouped_y_centered_sha256", "grouped_cross_sha256", "gram_sha256")
    for key in keys:
        require(identity[key] == other[key], "captured fitting objective differs: " + key)


def fit_path(helper, auditor, problem, progress):
    """Run the production four-alpha path from zero with accepted-only warm starts."""
    x, y, gram, cross, source_ids, identity, arrays = problem
    coefficient = np.zeros(x.shape[1], dtype=np.float64)
    arrays = {**arrays, "fractions": np.asarray([.9, .5, .1, .01]), "initial_coefficient": coefficient.copy()}
    records = []
    for index, fraction in enumerate(arrays["fractions"]):
        alpha = float(fraction * identity["alpha_max"])
        initial_hash = helper.array_hash(coefficient)
        progress(identity["target_cpg"], index + 1, "started")
        started = time.monotonic()
        coefficient, certificate, evidence = helper.fit_en_alpha(x, y, gram, alpha, coefficient.copy(), source_ids, cross)
        elapsed = time.monotonic() - started
        coefficient = np.asarray(coefficient, dtype=np.float64)
        require(coefficient.shape == (x.shape[1],) and np.isfinite(coefficient).all(), "invalid accepted coefficient")
        independent = auditor.optimality(x, y, coefficient, alpha, elastic=True)
        require(all(np.isfinite(v) for v in independent.values()) and independent["kkt_max_abs"] <= 1e-6
                and independent["intercept_gradient_abs"] <= 1e-10
                and -1e-12 <= independent["dual_gap"] <= independent["dual_gap_upper"], "independent final certificate failed")
        arrays[f"coefficient_{index}"] = coefficient.copy()
        arrays[f"certificate_{index}"] = np.asarray(certificate).copy()
        arrays[f"intercept_{index}"] = np.asarray([arrays["target_center"][0] - arrays["source_center"] @ coefficient])
        for key, value in evidence.items():
            value = np.asarray(value)
            require(value.dtype.kind in "biufU", "unsafe numeric stage evidence")
            require(value.dtype.kind != "f" or np.isfinite(value).all(), "nonfinite numeric stage evidence")
            arrays[f"path_{index}__{key}"] = value.copy()
        record = {"candidate_index": index + 1, "fraction": float(fraction), "alpha": alpha,
            "fit_elapsed_seconds": elapsed, "input_coefficient_sha256": initial_hash,
            "coefficient_sha256": helper.array_hash(coefficient), "independent_final_certificate": independent,
            "total_cd_sweeps": int(certificate[6]), "peak_rss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
            "stage_evidence_keys": sorted(evidence)}
        # Exact route/iteration keys are copied when supplied by production.
        for key in ("acceptance_route", "active_step_count", "accepted_cd_index", "accepted_active_index", "total_iterations"):
            if key in evidence:
                record[key] = np.asarray(evidence[key]).tolist()
        records.append(record)
        progress(identity["target_cpg"], index + 1, "accepted")
    return arrays, records


def input_pins(args):
    """Bind only the explicitly declared structural metadata and fitting caches."""
    paths = {name: safe_path(getattr(args, name)) for name in ("plan", "prior_plan", "raw_fit", "reference",
             "first_capture_summary", "first_capture_warning", "exhaustion_summary")}
    for name in ("config.json", "failure.json", "masks.jsonl"):
        paths["failed_run/" + name] = safe_path(args.failed_run) / name
    return {name: {"path": str(path), "sha256": sha(path)} for name, path in paths.items()}


def run(args):
    """Produce immutable per-target traces, with success written only after rechecks."""
    started = time.monotonic()
    prepare, helper, auditor, sources, dependencies_sha = load_sources(args)
    script_key = str(Path(__file__).resolve().relative_to(REPO))
    require(args.expected_script_sha256 == sources[script_key] and args.expected_dependencies_sha256 == dependencies_sha,
            "explicit frozen diagnostic/dependency pins required")
    out = safe_path(args.out)
    require(not out.exists(), "fresh diagnostic directory required")
    prepared = prepare_inputs(args, prepare)
    old, _, ref, z, observed, panel, available, targets, provenance, warning, exhaustion = prepared
    pins = input_pins(args)
    out.mkdir(parents=True)
    save_json(out / "provenance.json", {"plan_sha256": PLAN_SHA, "source_sha256": sources,
        "dependencies_sha256": dependencies_sha, "input_pins": pins, "fitting_preparation": provenance,
        "no_query_caches_or_outcomes_read": True, "captured_coefficients_loaded": False})
    state = {"phase": "prepared"}

    def progress(target, candidate, phase):
        """Record structural progress without query metrics or fitting losses."""
        state.update(target_cpg=target, candidate_index=candidate, phase=phase)
        with (out / "progress.jsonl").open("a") as handle:
            handle.write(json.dumps({**state, "elapsed_seconds": time.monotonic() - started}, sort_keys=True) + "\n")

    try:
        records, artifacts = [], {}
        for name in TARGET_NAMES:
            problem = grouped_problem(old.base, ref, z, observed, panel, available, targets, name)
            verify_capture_identity(problem[5], warning, exhaustion)
            arrays, paths = fit_path(helper, auditor, problem, progress)
            artifact = out / (name + "_path.npz")
            with artifact.open("xb") as handle:
                np.savez_compressed(handle, **arrays)
            artifacts[artifact.name] = {"sha256": sha(artifact), "bytes": artifact.stat().st_size,
                "array_sha256": {key: helper.array_hash(value) for key, value in arrays.items()}}
            records.append({**problem[5], "started_from_exact_zero": True, "paths": paths,
                            "initial_coefficient_sha256": helper.array_hash(arrays["initial_coefficient"])})
        require(input_pins(args) == pins, "bound fitting input changed during diagnostic")
        require(source_closure((prepare, helper, auditor)) == sources, "source closure changed during diagnostic")
        summary = {"status": "completed", "diagnostic_only": True, "plan_sha256": PLAN_SHA,
            "source_sha256": sources, "dependencies_sha256": dependencies_sha,
            "targets": records, "target_count": len(records), "path_count": sum(len(r["paths"]) for r in records),
            "artifacts": artifacts, "provenance_sha256": sha(out / "provenance.json"),
            "no_query_caches_or_outcomes_read": True, "captured_coefficients_loaded": False,
            "original_and_revised_smokes_incomplete": True, "blas_threads": 4,
            "elapsed_seconds": time.monotonic() - started,
            "peak_rss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)}
        save_json(out / "diagnostic_summary.json", summary)
        return summary
    except Exception as error:
        save_json(out / "failure.json", {"status": "incomplete", "error_type": type(error).__name__,
            "short_structural_cause": str(error)[:240], "last_progress": state,
            "elapsed_seconds": time.monotonic() - started, "no_query_caches_or_outcomes_read": True})
        raise


def build_parser():
    """Expose explicit fitting paths and source-only description for root packaging."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--describe", action="store_true")
    defaults = {"prepare-code": REPO / "reports/analysis/ac_masked_probe_recovery_polished_20261108/diagnose_exhaustion.py",
        "helper-path": REPO / "src/masked_probe_polished_ac.py",
        "active-helper": REPO / "src/masked_probe_active_ac.py",
        "auditor-path": REPO / "reports/analysis/ac_masked_probe_recovery_20261108/audit.py",
        "plan": Path(__file__).with_name("PLAN.md"),
        "prior-plan": REPO / "reports/analysis/ac_masked_probe_recovery_polished_20261108/PLAN.md"}
    for name, value in defaults.items():
        parser.add_argument("--" + name, type=Path, default=value)
    for name in ("failed-run", "raw-fit", "reference", "first-capture-summary", "first-capture-warning", "exhaustion-summary", "out"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--active-helper-sha256", required=True)
    parser.add_argument("--expected-script-sha256")
    parser.add_argument("--expected-dependencies-sha256")
    return parser


def main(argv=None):
    """Keep all production numerical work within four CPU/BLAS threads."""
    args = build_parser().parse_args(argv)
    with threadpool_limits(limits=4):
        if args.describe:
            _, _, _, sources, dependencies = load_sources(args)
            result = {"plan_sha256": PLAN_SHA, "source_sha256": sources, "dependencies_sha256": dependencies,
                      "target_cpgs": list(TARGET_NAMES), "paths_per_target": 4, "fitting_values_read": False}
        else:
            for name in ("failed_run", "raw_fit", "reference", "first_capture_summary", "first_capture_warning", "exhaustion_summary", "out"):
                require(getattr(args, name) is not None, "explicit --" + name.replace("_", "-") + " required")
            result = run(args)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return result


if __name__ == "__main__":
    main()
