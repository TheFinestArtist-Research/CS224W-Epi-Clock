#!/usr/bin/env python3
"""Independently audit completed E13 artifacts; no training imports or fitting."""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import shlex
import statistics
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
E10_AUDITOR = HERE.parent / "ac_complementary_graph_20261108/audit.py"
E10_AUDITOR_SHA = "f024f0c26a5352a6b7f3afafc371522ea2d281f12d894c865fc2b8c45bfaecd8"
if hashlib.sha256(E10_AUDITOR.read_bytes()).hexdigest() != E10_AUDITOR_SHA:
    raise RuntimeError("Frozen E10 auditor changed")
_spec = importlib.util.spec_from_file_location("e13_frozen_e10_audit", E10_AUDITOR)
e10 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(e10)
e8 = e10.e8
E8_AUDITOR, E8_AUDITOR_SHA = e10.E8_AUDITOR, e10.E8_AUDITOR_SHA
E8_RUNNER_SHA, E8_AUDIT_SHA = e10.E8_RUNNER_SHA, e10.E8_AUDIT_SHA
AuditError, require, number, integer = e10.AuditError, e10.require, e10.number, e10.integer
safe_path, sha, read_json, csv_rows, jsonl_rows = e10.safe_path, e10.sha, e10.read_json, e10.csv_rows, e10.jsonl_rows
token, rows_by_unit = e10.token, e10.rows_by_unit
close, finite_array = e10.close, e10.finite_array
e8_evidence, historical_parity, continuity_checks = e10.e8_evidence, e10.historical_parity, e10.continuity_checks
PLAN_SHA = "5518ba8ba9e374aec624d72ae815e88ee857388a35a9b87e8533d59102093d1b"
ALPHAS = (0., .02, .05, .10, .15, .20, .30, .50)
FLOOR = 1e-6
HEADS = (("mlp_S_input_backup_real", "real"), ("mlp_S_input_backup_rew0", "rew0"),
         ("mlp_S_input_backup_rew1", "rew1"), ("mlp_S_input_pca16", "pca16"),
         ("mlp_S_input_shrink", "shrink"))
KINDS = tuple(kind for _, kind in HEADS)
SQUARE, REFERENCES = e10.SQUARE, e10.REFERENCES
ARMS = REFERENCES + tuple(name + "__sel_pooled" for name, _ in HEADS)
ARM_BY_KIND = {kind: name + "__sel_pooled" for name, kind in HEADS}
PRIMARY, BASELINE = ARM_BY_KIND["real"], e10.BASELINE
COMPARATORS = (BASELINE, *(ARM_BY_KIND[k] for k in KINDS[1:]))
RUN_FILES = e10.RUN_FILES + ("alpha_path.csv",)
NOTE = ("Fixed input-denoising development screen on reused overlapping units. "
        "Exact graph/reference identities, saved weight algebra, validation choices and scoring metrics are checked independently. "
        "Unsaved prepared inputs prevent independent reconstruction of fitting correlations, transforms and neural inference. "
        "Recorded moments and input diagnostics are consistency certificates, not proof of denoising or causal noise removal.")


def write_csv(path, rows):
    """Write a new report using the ordered union of all heterogeneous row fields."""
    rows = list(rows)
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def provenance(opts):
    """Reject incomplete or unbound execution before reading any predictions."""
    run = safe_path(opts.run)
    config, config_sha = read_json(run / "config.json")
    require(config.get("status") == "complete", "Run incomplete; predictions were not read")
    status, status_sha = read_json(opts.launcher_status, opts.launcher_status_sha256)
    require(status.get("state") == "completed" and status.get("returncode") == 0
            and status.get("timed_out") is False, "Launcher did not complete successfully")
    manifest, manifest_sha = read_json(opts.source_manifest, opts.source_manifest_sha256)
    require(sha(HERE / "PLAN.md") == PLAN_SHA, "E13 plan changed")
    sources = config.get("source_sha256")
    require(isinstance(sources, dict) and sources
            and config.get("script_sha256") == opts.expected_script_sha256
            and sources.get("input_denoise_context_ac.py") == opts.expected_script_sha256
            and sources.get("graph_interaction_context_ac.py") == E8_RUNNER_SHA
            and sources.get("outside_pc_context_ac.py") == e8.E4_SHA
            and sources.get("selection_metric_ac.py") == e8.E2_SHA
            and "frozen_input_denoise_ac.py" in sources, "Frozen source lineage mismatch")
    for name, expected in sources.items():
        require(Path(name).name == name and name.endswith(".py")
                and re.fullmatch(r"[0-9a-f]{64}", expected), "Invalid source map")
        require(manifest.get("files", {}).get("src/" + name) == expected
                and sha(Path(opts.source_root) / name) == expected, "Dependency drift: " + name)
    require(sha(opts.launcher_source) == manifest["launcher_sha256"], "Launcher source drift")
    launched = [x for x in status.get("command", []) if x != "-u"]
    recorded = [x for x in shlex.split(config.get("command", "")) if x != "-u"]
    require(launched == recorded and len(launched) >= 2 and Path(launched[1]).name == "input_denoise_context_ac.py",
            "Launcher/config command mismatch")
    require("--out-tag" in launched and launched[launched.index("--out-tag") + 1] == config.get("out_tag"), "Output tag mismatch")
    require(e8.utc(status["started_at"]) <= e8.utc(config["created_at"]) <= e8.utc(config["completed_at"])
            <= e8.utc(status["finished_at"]) <= e8.utc(status["deadline"]), "Invalid completion chronology")
    require(0 <= number(status["elapsed_seconds"], "elapsed") <= 1800
            and e8.utc(status["deadline"]) <= e8.utc("2026-11-09T08:58:46+00:00"), "Execution exceeds fixed time bounds")
    seeds, folds = ([0], [0]) if opts.scope == "smoke" else ([0, 1, 2], list(range(5)))
    count = len(seeds) * len(folds)
    require(config.get("seeds") == seeds and config.get("folds") == folds, "Wrong execution axes")
    require(config.get("arms") == list(ARMS) and config.get("output_arms") == list(ARMS), "Wrong arm declarations")
    require(config.get("completed_arm_units") == count * 11 and config.get("ridge_path_rows") == count * 10
            and config.get("alpha_path_rows") == count * 40, "Incomplete arm/path completion markers")
    require(config.get("prediction_rows") == (9075 if opts.scope == "smoke" else 162789), "Wrong prediction count")
    for key, expected in (("plan_sha256", PLAN_SHA), ("e8_runner_sha256", E8_RUNNER_SHA), ("k", 2000),
                          ("blas_threads", 4), ("column_scale_floor", FLOOR), ("ridge_grid", list(e8.LAMBDAS)),
                          ("alpha_grid", list(ALPHAS)), ("pca_rank", 16),
                          ("pca_minimum_relative_singular_value", 1e-10), ("new_age_residual_fits", 0),
                          ("representation_dtype", "float64"), ("inference_input_dtype", "float32"),
                          ("e8_completed_audit_sha256", E8_AUDIT_SHA),
                          ("primary_arm", PRIMARY), ("primary_selector", "sel_pooled"), ("neural_trajectories_per_unit", 1),
                          ("rewire_seed_bases", [70000, 80000]), ("swaps_per_edge", 10),
                          ("minimum_accepted_swaps", 1), ("require_mutually_distinct_graphs", True),
                          ("ridge_path_rows_per_unit", 10), ("alpha_path_rows_per_unit", 40),
                          ("context_records_per_unit", 6), ("discovery_rows", count)):
        require(config.get(key) == expected, "Changed fixed recipe: " + key)
    dependencies = {key: value for key, value in sources.items() if key != "input_denoise_context_ac.py"}
    require(config.get("dependencies_sha256") == e8.mapping_hash(dependencies), "Dependency digest mismatch")
    require(config.get("helper_sha256") == sources["frozen_input_denoise_ac.py"], "Helper digest differs")
    require(run.name == "input_denoise_context" + config["out_tag"], "Run basename mismatch")
    require(isinstance(config.get("environment"), dict) and config["environment"], "Missing runtime environment")
    return config, {(str(s), str(f)) for s in seeds for f in folds}, {
        "config_sha256": config_sha, "launcher_status_sha256": status_sha,
        "source_manifest_sha256": manifest_sha, "source_sha256": sources,
        "launcher_sha256": manifest["launcher_sha256"], "plan_sha256": PLAN_SHA,
        "completed_before_prediction_read": True}


def mask(arrays, key, shape):
    """Require a finite explicit binary mask rather than arbitrary truthiness."""
    value = arrays[key]
    require(value.dtype == np.uint8 and value.shape == shape and np.isin(value, [0, 1]).all(), "Invalid mask: " + key)
    return value.astype(bool)


def array_close(actual, expected, label, tolerance=1e-10):
    """Compare finite numeric arrays with explicit shape and numerical allowance."""
    a, b = np.asarray(actual), np.asarray(expected)
    require(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
            and np.allclose(a, b, rtol=tolerance, atol=tolerance), label)


def digest(value, label):
    """Require a complete hexadecimal SHA-256 identity."""
    require(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value), "Invalid digest: " + label)
    return value


def backbone_checks(arrays, record, member, baseline):
    """Recompute the selected parameter hash from saved numeric state tensors."""
    names, parameters = arrays["backbone__names"], arrays["backbone__parameter_names"]
    require(names.dtype.kind == parameters.dtype.kind == "U" and names.ndim == parameters.ndim == 1
            and len(set(names)) == len(names) and len(set(parameters)) == len(parameters)
            and set(parameters).issubset(names), "Invalid saved backbone names")
    expected = {f"backbone__tensor_{i:03d}" for i in range(len(names))}
    require({key for key in arrays if key.startswith("backbone__tensor_")} == expected, "Missing/extra backbone tensors")
    state = dict(zip(names.tolist(), [arrays[f"backbone__tensor_{i:03d}"] for i in range(len(names))]))
    require(all(value.dtype.kind in "iuf" and np.isfinite(value).all() for value in state.values()), "Invalid backbone tensor")
    actual = e8.mapping_hash({name: e8.array_hash(state[name]) for name in parameters})
    require(actual == member["backbone_sha256"] == record["backbone_before_inference_sha256"]
            == record["backbone_after_inference_sha256"], "Frozen backbone parameter identity differs")
    require(sum(state[name].size for name in parameters) == integer(baseline["n_params"], "baseline params"), "Backbone parameter count differs")
    require(e8.boolean(record["selected_state_saved_as_numeric_arrays"], "saved state")
            and e8.boolean(record["all_alpha_choices_before_selected_scoring"], "selection ordering"), "Missing frozen-inference certificates")
    return actual


def inverse_age(values):
    """Replay the frozen inverse Horvath transform without importing model code."""
    values = np.asarray(values, dtype=np.float64)
    return np.where(values <= 0, 21.0 * np.exp(values) - 1.0, values * 21.0 + 20.0)


def cohort_mae(errors, cohorts):
    """Compute equal-cohort MAE on one aligned role."""
    cohorts = np.asarray(cohorts)
    return float(np.mean([np.mean(np.abs(errors[cohorts == value])) for value in np.unique(cohorts)]))


def input_certificate(record, prefix, base_hashes, role, off=False):
    """Check saved input diagnostics, marking unsaved matrices as certificates."""
    rms = number(record[prefix + "input_perturbation_rms"], "input RMS")
    maximum = number(record[prefix + "input_perturbation_max_abs"], "input maximum")
    require(0 <= rms <= maximum + 1e-12, "Invalid input perturbation magnitude")
    exact = e8.boolean(record[prefix + "input_exact_identity"], "input identity")
    cast_exact = e8.boolean(record[prefix + "input_float32_exact_identity"], "cast identity")
    raw_hash = digest(record[prefix + "input_sha256"], "input")
    cast_hash = digest(record[prefix + "input_float32_sha256"], "cast input")
    if exact:
        require(rms == maximum == 0 and cast_exact, "Exact input has a recorded perturbation")
    if raw_hash == base_hashes["baseline_input_sha256"][role]:
        require(exact, "Identical input hash has a false identity flag")
    if cast_hash == base_hashes["baseline_input_float32_sha256"][role]:
        require(cast_exact, "Identical cast input hash has a false identity flag")
    if off:
        require(exact and cast_exact and rms == maximum == 0
                and raw_hash == base_hashes["baseline_input_sha256"][role]
                and cast_hash == base_hashes["baseline_input_float32_sha256"][role], "Off changed original input")


def alpha_checks(arrays, context, path, row, baseline, score_predictions, baseline_predictions, member, discovery):
    """Recompute all validation choices and exact off/selected prediction identities."""
    kind = context["context_kind"]
    require(kind in KINDS and len(path) == 8
            and [integer(r["alpha_index"], "alpha index") for r in path] == list(range(8)), "Incomplete alpha path")
    nfit, nval, nscore = (len(member[key + "_rows"]) for key in ("fit", "validation", "scoring"))
    ages = finite_array(arrays, "validation_age", (nval,))
    off = finite_array(arrays, "validation_base_age", (nval,))
    cache = finite_array(arrays, kind + "__validation_prediction_path", (8, nval))
    fit_prediction = finite_array(arrays, kind + "__selected_fit_predictions", (nfit,))
    score = finite_array(arrays, kind + "__selected_scoring_predictions", (nscore,))
    selected_array = arrays[kind + "__selected_alpha_index"]
    require(selected_array.dtype == np.int64 and selected_array.shape == (1,), "Invalid selected index array")
    require(np.array_equal(cache[0], off), "Alpha zero validation predictions differ from cached baseline")
    metrics = np.mean(np.abs(cache - ages[None, :]), axis=1)
    selected = int(np.argmin(metrics))
    ties = int(np.count_nonzero(metrics == metrics[selected]))
    require(int(selected_array[0]) == selected, "Saved index is not the first pooled-validation minimum")
    for target in (row, context):
        require(integer(target["selected_alpha_index"], "selected alpha index") == selected
                and number(target["selected_alpha"], "selected alpha") == ALPHAS[selected]
                and integer(target["minimum_tie_count"], "ties") == ties
                and e8.boolean(target["selected_alpha_zero"], "selected off") == (selected == 0), "Wrong selected alpha metadata")
    for index, record in enumerate(path):
        require(number(record["alpha"], "alpha") == ALPHAS[index]
                and record["context_kind"] == kind and record["arm"] == ARM_BY_KIND[kind]
                and e8.boolean(record["selected"], "selected") == (index == selected)
                and integer(record["minimum_tie_count"], "ties") == ties, "Wrong alpha grid/order/choice")
        close(record["val_mae_pooled"], metrics[index], "Validation MAE mismatch", 1e-12)
        close(record["val_mae_cohort"], cohort_mae(cache[index] - ages, member["validation_cohorts"]), "Validation cohort MAE mismatch", 1e-12)
        require(record["val_prediction_sha256"] == e8.array_hash(cache[index]), "Validation path prediction digest differs")
        val_exact = bool(np.array_equal(cache[index], off))
        require(e8.boolean(record["val_prediction_exact_baseline"], "validation identity") == val_exact, "Wrong validation identity flag")
        close(record["val_prediction_change_mae_years"], np.mean(np.abs(cache[index] - off)), "Validation change mismatch", 1e-12)
        digest(record["fit_prediction_sha256"], "fitting prediction")
        require(number(record["fit_prediction_change_mae_years"], "fitting change") >= 0, "Negative fitting prediction change")
        input_certificate(record, "fit_", discovery, "fit", index == 0)
        input_certificate(record, "val_", discovery, "validation", index == 0)
        if index == 0:
            base_fit = inverse_age(finite_array(arrays, "base_transformed_fit", (nfit,)))
            require(e8.boolean(record["fit_prediction_exact_baseline"], "fitting off")
                    and record["fit_prediction_sha256"] == e8.array_hash(base_fit)
                    and number(record["fit_prediction_change_mae_years"], "off fitting change") == 0, "Off fitting prediction cache differs")
    chosen = path[selected]
    base_fit = inverse_age(arrays["base_transformed_fit"])
    fit_exact = bool(np.array_equal(fit_prediction, base_fit))
    baseline_score = np.asarray([baseline_predictions[sid] for sid in member["scoring_sample_ids"]], dtype=np.float64)
    current_score = np.asarray([score_predictions[sid] for sid in member["scoring_sample_ids"]], dtype=np.float64)
    require(np.array_equal(score, current_score), "Selected score array differs from published predictions")
    score_exact = bool(np.array_equal(score, baseline_score))
    val_exact = bool(np.array_equal(cache[selected], off))
    require(chosen["fit_prediction_sha256"] == e8.array_hash(fit_prediction)
            and e8.boolean(chosen["fit_prediction_exact_baseline"], "fitting identity") == fit_exact, "Selected fitting cache differs")
    close(chosen["fit_prediction_change_mae_years"], np.mean(np.abs(fit_prediction - base_fit)), "Selected fitting change differs", 1e-12)
    for target in (row, context):
        require(target["validation_prediction_path_sha256"] == e8.array_hash(cache)
                and target["selected_fit_predictions_sha256"] == e8.array_hash(fit_prediction)
                and target["selected_scoring_predictions_sha256"] == e8.array_hash(score), "Selected prediction digest differs")
        for field, expected in (("fit_prediction_exact_baseline", fit_exact), ("val_prediction_exact_baseline", val_exact),
                                ("score_prediction_exact_baseline", score_exact),
                                ("nonzero_alpha_exact_scoring_baseline", selected != 0 and score_exact)):
            require(e8.boolean(target[field], field) == expected, "Wrong selected engagement flag: " + field)
        require(target["representation_dtype"] == "float64" and target["inference_input_dtype"] == "float32", "Changed inference precision")
        for field, value in chosen.items():
            if field.startswith(("fit_input_", "val_input_")):
                if field.endswith("sha256"):
                    require(target[field] == value, "Selected input hash differs from path")
                elif field.endswith("identity"):
                    require(e8.boolean(target[field], field) == e8.boolean(value, field), "Selected input identity differs from path")
                else:
                    close(target[field], value, "Selected input certificate differs from path", 1e-12)
        input_certificate(target, "score_", discovery, "scoring", selected == 0)
    for field in ("val_mae", "val_mae_pooled"):
        close(row[field], metrics[selected], "Selected validation metric differs", 1e-12)
    close(row["val_mae_cohort"], chosen["val_mae_cohort"], "Selected cohort validation metric differs", 1e-12)
    close(row["score_prediction_change_mae_years"], np.mean(np.abs(score - baseline_score)), "Scoring change differs", 1e-12)
    close(row["score_prediction_change_max_abs_years"], np.max(np.abs(score - baseline_score)), "Scoring maximum change differs", 1e-12)
    close(row["val_prediction_change_mae_years"], chosen["val_prediction_change_mae_years"], "Unit validation change differs", 1e-12)
    close(row["fit_prediction_change_mae_years"], chosen["fit_prediction_change_mae_years"], "Unit fitting change differs", 1e-12)
    close(baseline["val_mae_pooled"], metrics[0], "Off differs from original baseline selection", 1e-12)
    if selected == 0:
        require(fit_exact and val_exact and score_exact, "Selected off does not reproduce all baseline roles")
    return {"context_kind": kind, "selected_alpha_index": selected, "selected_alpha": ALPHAS[selected],
            "minimum_tie_count": ties, "selected_off": selected == 0,
            "fit_prediction_exact_baseline": fit_exact, "validation_prediction_exact_baseline": val_exact,
            "scoring_prediction_exact_baseline": score_exact,
            "selected_scoring_input_perturbation_rms_certificate": number(row["score_input_perturbation_rms"], "input RMS")}


def graph_weight_checks(arrays, kind, support, panel_constant, panel_norm, fallbacks, raw_mu, raw_sd, mu, sigma):
    """Recompute edge eligibility, signed weights and effective degrees from saved arrays."""
    prefix, width = kind + "__", len(support)
    names = {"edges", "edge_target_local", "edge_correlations", "edge_defined", "edge_weights", "nominal_degree",
             "effective_nonzero_weight_degree", "correlation_abs_sum"}
    edges = arrays[prefix + "edges"]
    require(edges.dtype == np.int64 and np.array_equal(edges, arrays["edges_" + kind]), "Transform edge order differs from graph")
    lookup = {int(position): i for i, position in enumerate(support)}
    local = np.asarray([lookup[int(x)] for x in edges[:, 1]], dtype=np.int64)
    require(arrays[prefix + "edge_target_local"].dtype == np.int64
            and np.array_equal(arrays[prefix + "edge_target_local"], local), "Wrong edge target mapping")
    corr = finite_array(arrays, prefix + "edge_correlations", (len(edges),))
    defined = mask(arrays, prefix + "edge_defined", (len(edges),))
    weights = finite_array(arrays, prefix + "edge_weights", (len(edges),))
    source, target = edges.T
    expected_defined = (~panel_constant[source]) & (~panel_constant[target]) & (panel_norm[source] > 0) & (panel_norm[target] > 0)
    require(np.array_equal(defined, expected_defined) and (np.abs(corr[defined]) <= 1).all()
            and (corr[~defined] == 0).all(), "Wrong edge correlation validity")
    absolute = np.bincount(local, weights=np.abs(corr), minlength=width)
    expected_weights = np.divide(corr, absolute[local], out=np.zeros_like(corr), where=absolute[local] > 0)
    array_close(weights, expected_weights, "Signed normalized weights differ", 1e-12)
    array_close(finite_array(arrays, prefix + "correlation_abs_sum", (width,)), absolute, "Absolute correlation sum differs", 1e-12)
    nominal = np.bincount(local, minlength=width)
    effective = np.bincount(local[weights != 0], minlength=width)
    for key, expected in (("nominal_degree", nominal), ("effective_nonzero_weight_degree", effective)):
        require(arrays[prefix + key].dtype == np.int64 and np.array_equal(arrays[prefix + key], expected), "Wrong nominal/effective degree")
    require(np.array_equal(fallbacks["isolated"], nominal == 0)
            and np.array_equal(fallbacks["zero_correlation"], (nominal > 0) & (absolute == 0)), "Wrong graph fallback reason")
    copied = fallbacks["isolated"] | fallbacks["zero_correlation"]
    array_close(raw_mu[copied], mu[copied], "Graph fallback raw center differs")
    array_close(raw_sd[copied], sigma[copied], "Graph fallback raw SD differs")
    expected_mean = np.bincount(local, weights=weights * arrays["input_panel_center"][source], minlength=width)
    expected_mean[copied] = mu[copied]
    array_close(raw_mu, expected_mean, "Raw backup weighted mean differs")
    raw_covariance = np.bincount(local, weights=weights * corr * arrays["input_panel_sd"][source] * sigma[local], minlength=width)
    all_copied = mask(arrays, prefix + "backup_copy", (width,))
    normalized_covariance = sigma ** 2
    active = ~all_copied
    normalized_covariance[active] = raw_covariance[active] * sigma[active] / raw_sd[active]
    array_close(arrays[prefix + "fit_anchor_backup_covariance"], normalized_covariance,
                "Edge correlations and normalized-backup covariance disagree", 1e-9)
    return names, {"edge_count": len(edges), "defined_edges": int(defined.sum()), "undefined_edges": int((~defined).sum()),
                   "effective_nonzero_weight_edges": int(np.count_nonzero(weights))}


def pca_checks(arrays, support, nfit, mu, sigma, raw_mu, raw_sd, fallbacks):
    """Check fixed rank, signs, orthonormality and saved PCA variance consistency."""
    prefix, width = "pca16__", len(support)
    names = {"pca_center", "pca_loadings", "pca_singular_values", "pca_sign_pivots", "pca_applied_signs"}
    center = finite_array(arrays, prefix + "pca_center", (width,))
    loadings = finite_array(arrays, prefix + "pca_loadings", (width, 16))
    singular = finite_array(arrays, prefix + "pca_singular_values", (min(nfit, width),))
    pivots = arrays[prefix + "pca_sign_pivots"]
    signs = finite_array(arrays, prefix + "pca_applied_signs", (16,))
    require(len(singular) >= 16 and (singular >= 0).all() and (np.diff(singular) <= 0).all()
            and singular[15] > 1e-10 * singular[0], "PCA16 fixed rank criterion failed")
    require(pivots.dtype == np.int64 and np.array_equal(pivots, np.argmax(np.abs(loadings), axis=0))
            and (loadings[pivots, np.arange(16)] > 0).all() and np.isin(signs, [-1., 1.]).all(), "Invalid PCA sign convention")
    array_close(center, mu, "PCA center differs from fitting anchors")
    array_close(loadings.T @ loadings, np.eye(16), "PCA loadings not orthonormal")
    close(float(np.square(singular).sum()), float(nfit * np.square(sigma).sum()), "PCA total variance inconsistent", 1e-9)
    array_close(raw_mu, mu, "PCA reconstruction mean differs")
    array_close(raw_sd, np.sqrt((loadings ** 2) @ (singular[:16] ** 2) / nfit), "PCA reconstruction variance inconsistent", 1e-8)
    require(not fallbacks["isolated"].any() and not fallbacks["zero_correlation"].any(), "PCA has graph fallback flags")
    gap = float(singular[15] - singular[16]) if len(singular) > 16 else None
    return names, {"pca_components": 16, "pca_sixteenth_to_first_singular_ratio": float(singular[15] / singular[0]),
                   "pca_sixteenth_minus_seventeenth_singular_gap": gap,
                   "pca_sixteenth_minus_seventeenth_relative_gap": gap / singular[0] if gap is not None else None,
                   "pca_orthogonality_max_abs": float(np.abs(loadings.T @ loadings - np.eye(16)).max())}


def helper_diagnostics_checks(arrays, diagnostics, reports, helper_keys, member, paths):
    """Bind all helper transform bytes and independently recompute published counts."""
    for key, expected in (("n_fit", len(member["fit_rows"])), ("n_panel", len(arrays["screen_cpgs"])),
                          ("n_S", len(arrays["support_positions"])), ("alpha_grid", list(ALPHAS)),
                          ("scale_floor", FLOOR), ("pca_rank_tolerance", 1e-10), ("blas_threads", 4)):
        require(diagnostics[key] == expected, "Helper recipe metadata differs: " + key)
    digest(diagnostics["prepared_fit_sha256"], "helper prepared fit")
    require(diagnostics["arrays_sha256"] == e8.mapping_hash({key: e8.array_hash(arrays[key]) for key in helper_keys})
            and set(diagnostics["kinds"]) == set(KINDS), "Helper transform archive binding differs")
    for report in reports:
        kind = report["context_kind"]
        saved = diagnostics["kinds"][kind]
        require(saved["kind"] == kind and saved["fitting_only"] is True
                and saved["restandardizes_blends"] == (kind != "shrink"), "Helper role/normalization declaration differs")
        for key, expected in report.items():
            if key == "context_kind":
                continue
            if expected is None or isinstance(expected, str):
                require(saved[key] == expected, "Helper diagnostic differs: " + key)
            else:
                close(saved[key], expected, "Helper diagnostic differs: " + key, 1e-10)
        candidates = saved["fit_candidates"]
        require(len(candidates) == 8, "Incomplete helper fitting candidates")
        by_index = {integer(r["alpha_index"], "alpha"): r for r in paths if r["context_kind"] == kind}
        require(set(by_index) == set(range(8)), "Incomplete fitting/input candidate comparison")
        for i, item in enumerate(candidates):
            require(item["candidate_index"] == i and item["alpha"] == ALPHAS[i]
                    and integer(item["copied_columns"], "copies") == int(arrays[kind + "__blend_copy"][i].sum())
                    and integer(item["blend_small_sd_columns"], "small SD") == int(arrays[kind + "__blend_small_sd"][i].sum()), "Helper fitting candidate differs")
            close(item["fit_center_max_abs_error"], np.abs(arrays[kind + "__transformed_fit_center"][i] - arrays["input_anchor_center"]).max(), "Fit center diagnostic differs")
            close(item["fit_sd_max_abs_error"], np.abs(arrays[kind + "__transformed_fit_sd"][i] - arrays["input_anchor_sd"]).max(), "Fit SD diagnostic differs")
            path = by_index[i]
            for target, source in (("input_sha256", "fit_input_sha256"), ("input_float32_sha256", "fit_input_float32_sha256")):
                require(item[target] == path[source], "Helper and runner input hashes differ")
            close(item["perturbation_rms"], path["fit_input_perturbation_rms"], "Helper and runner input RMS differ")
            close(item["perturbation_max_abs"], path["fit_input_perturbation_max_abs"], "Helper and runner input maximum differ")
            require(e8.boolean(item["exact_input_identity"], "helper identity") == e8.boolean(path["fit_input_exact_identity"], "runner identity"), "Helper and runner input identity differs")


def transform_checks(arrays, support, nfit):
    """Independently check saved weighting, fallbacks, PCA and moment identities."""
    width = len(support)
    panel_center = finite_array(arrays, "input_panel_center")
    require(panel_center.ndim == 1, "Invalid panel center shape")
    n_panel = len(panel_center)
    panel_sd = finite_array(arrays, "input_panel_sd", (n_panel,))
    panel_constant = mask(arrays, "input_panel_constant", (n_panel,))
    panel_norm = finite_array(arrays, "input_panel_centered_l2", (n_panel,))
    mu = finite_array(arrays, "input_anchor_center", (width,))
    sigma = finite_array(arrays, "input_anchor_sd", (width,))
    constant = mask(arrays, "input_anchor_constant", (width,))
    require(arrays["input_support_positions"].dtype == np.int64
            and np.array_equal(arrays["input_support_positions"], support)
            and np.array_equal(finite_array(arrays, "input_alpha_grid", (8,)), ALPHAS), "Wrong support or alpha grid")
    require((panel_sd >= 0).all() and (sigma >= 0).all() and (panel_norm >= 0).all()
            and np.array_equal(panel_constant, panel_sd == 0)
            and np.array_equal(constant, sigma == 0), "Invalid constant/SD certificate")
    array_close(panel_norm, np.sqrt(nfit) * panel_sd, "Panel L2 and SD differ")
    array_close(mu, panel_center[support], "Anchor/panel centers differ")
    array_close(sigma, panel_sd[support], "Anchor/panel SDs differ")
    require(np.array_equal(constant, panel_constant[support]), "Anchor/panel constant masks differ")
    common_keys = {"input_" + key for key in ("support_positions", "alpha_grid", "anchor_center", "anchor_sd", "anchor_constant",
                   "panel_center", "panel_sd", "panel_constant", "panel_centered_l2")}
    helper_keys, output = set(common_keys), []
    for kind in KINDS:
        prefix = kind + "__"
        names = {"blend_center", "blend_sd", "blend_constant", "blend_copy", "blend_small_sd", "transformed_fit_center", "transformed_fit_sd"}
        bmean = finite_array(arrays, prefix + "blend_center", (8, width))
        bsd = finite_array(arrays, prefix + "blend_sd", (8, width))
        bconstant = mask(arrays, prefix + "blend_constant", (8, width))
        bcopy = mask(arrays, prefix + "blend_copy", (8, width))
        bsmall = mask(arrays, prefix + "blend_small_sd", (8, width))
        final_mean = finite_array(arrays, prefix + "transformed_fit_center", (8, width))
        final_sd = finite_array(arrays, prefix + "transformed_fit_sd", (8, width))
        require((bsd >= 0).all() and (final_sd >= 0).all()
                and np.array_equal(bconstant, bsd == 0) and np.array_equal(bsmall, bsd < FLOOR)
                and bcopy[0].all(), "Invalid blend moments or masks")
        array_close(bmean[0], mu, "Alpha zero center differs")
        array_close(bsd[0], sigma, "Alpha zero SD differs")
        report = {"context_kind": kind, "n_inputs": width}
        if kind == "shrink":
            require(not bcopy[1:].any(), "Shrink control unexpectedly copies/falls back")
            expected_sd = (1 - np.asarray(ALPHAS)[:, None]) * sigma[None, :]
            array_close(bmean, np.broadcast_to(mu, (8, width)), "Shrink center changed")
            array_close(bsd, expected_sd, "Shrink SD differs from declared amplitude change")
            array_close(final_mean, bmean, "Shrink control was recentered")
            array_close(final_sd, expected_sd, "Shrink control was restandardized")
        else:
            names |= {"backup_center", "backup_sd", "backup_constant", "backup_copy", "fallback_isolated", "fallback_zero_correlation",
                      "fallback_anchor_small_sd", "fallback_backup_small_sd", "normalized_backup_center", "normalized_backup_sd",
                      "normalized_backup_constant", "fit_anchor_backup_correlation", "fit_anchor_backup_correlation_defined", "fit_anchor_backup_covariance"}
            raw_mu = finite_array(arrays, prefix + "backup_center", (width,))
            raw_sd = finite_array(arrays, prefix + "backup_sd", (width,))
            raw_constant = mask(arrays, prefix + "backup_constant", (width,))
            copied = mask(arrays, prefix + "backup_copy", (width,))
            normalized_mean = finite_array(arrays, prefix + "normalized_backup_center", (width,))
            normalized_sd = finite_array(arrays, prefix + "normalized_backup_sd", (width,))
            normalized_constant = mask(arrays, prefix + "normalized_backup_constant", (width,))
            corr = finite_array(arrays, prefix + "fit_anchor_backup_correlation", (width,))
            defined = mask(arrays, prefix + "fit_anchor_backup_correlation_defined", (width,))
            covariance = finite_array(arrays, prefix + "fit_anchor_backup_covariance", (width,))
            fallbacks = {key: mask(arrays, prefix + "fallback_" + key, (width,)) for key in
                         ("isolated", "zero_correlation", "anchor_small_sd", "backup_small_sd")}
            require((raw_sd >= 0).all() and np.array_equal(raw_constant, raw_sd == 0)
                    and np.array_equal(fallbacks["anchor_small_sd"], sigma < FLOOR)
                    and np.array_equal(fallbacks["backup_small_sd"], raw_sd < FLOOR)
                    and np.array_equal(copied, np.logical_or.reduce(list(fallbacks.values()))), "Wrong backup fallback masks")
            array_close(normalized_mean, mu, "Normalized backup center differs")
            array_close(normalized_sd, sigma, "Normalized backup SD differs")
            require(np.array_equal(normalized_constant, constant)
                    and np.array_equal(defined, (~constant) & (~normalized_constant) & (sigma * normalized_sd > 0))
                    and (np.abs(corr[defined]) <= 1).all() and (corr[~defined] == 0).all(), "Invalid backup correlation eligibility")
            array_close(covariance, corr * sigma * normalized_sd, "Backup covariance/correlation differs")
            array_close(corr[copied & defined], np.ones(int((copied & defined).sum())), "Copied backup is not its own anchor")
            require((corr[defined] >= -1e-10).all(), "Signed-weight/PCA backup has a negative fitting correlation")
            # Graph/PCA-specific certificates are checked in separate helpers.
            if kind in ("real", "rew0", "rew1"):
                extra, details = graph_weight_checks(arrays, kind, support, panel_constant, panel_norm, fallbacks, raw_mu, raw_sd, mu, sigma)
            else:
                extra, details = pca_checks(arrays, support, nfit, mu, sigma, raw_mu, raw_sd, fallbacks)
            names |= extra
            report.update(details)
            expected_copied = np.empty((8, width), dtype=bool)
            expected_copied[0] = True
            expected_copied[1:] = copied[None, :] | (sigma < FLOOR)[None, :] | (bsd[1:] < FLOOR)
            require(np.array_equal(bcopy, expected_copied), "Blend copy/fallback mask differs")
            for i, alpha in enumerate(ALPHAS):
                expected_mean = (1 - alpha) * mu + alpha * normalized_mean
                expected_var = ((1 - alpha) ** 2 * sigma ** 2 + alpha ** 2 * normalized_sd ** 2
                                + 2 * alpha * (1 - alpha) * covariance)
                array_close(bmean[i], expected_mean, "Blend mean identity failed")
                array_close(bsd[i], np.sqrt(np.maximum(expected_var, 0)), "Blend variance identity failed", 1e-8)
            array_close(final_mean, np.broadcast_to(mu, (8, width)), "Final blend mean not restored")
            array_close(final_sd, np.broadcast_to(sigma, (8, width)), "Final blend SD not restored")
            eligible = (~copied) & defined
            report.update(backup_copy_count=int(copied.sum()), eligible_backup_columns=int((~copied).sum()),
                          anchor_backup_defined_columns=int(defined.sum()),
                          eligible_anchor_backup_defined_columns=int(eligible.sum()),
                          eligible_anchor_backup_mean_correlation=float(corr[eligible].mean()) if eligible.any() else None,
                          eligible_anchor_backup_mean_abs_correlation=float(np.abs(corr[eligible]).mean()) if eligible.any() else None,
                          **{"fallback_" + key + "_count": int(value.sum()) for key, value in fallbacks.items()})
        helper_keys.update(prefix + name for name in names)
        report["transform_sha256"] = e8.mapping_hash({name: e8.array_hash(arrays[prefix + name]) for name in names})
        output.append(report)
    return output, helper_keys


def artifact_checks(run, previous_run, members, graphs, contexts, paths, alpha_paths, discovery, units, predictions, axes):
    """Audit complete numeric artifacts, exact graph identity and every new selector."""
    mi, gi, ci, di = (rows_by_unit(members), rows_by_unit(graphs, ("graph_kind",)),
                      rows_by_unit(contexts, ("context_kind",)), rows_by_unit(discovery))
    ui = rows_by_unit(units, ("arm",))
    require(set(mi) == set(di) == axes
            and set(gi) == {(s, f, k) for s, f in axes for k in ("real", "rew0", "rew1")}
            and set(ci) == {(s, f, k) for s, f in axes for k in (*KINDS, "square")}
            and set(ui) == {(s, f, arm) for s, f in axes for arm in ARMS}, "Incomplete artifact metadata axes")
    require(len(paths) == len(axes) * 10 and len(alpha_paths) == len(axes) * 40, "Wrong total candidate-path coverage")
    bindings, graph_report, transform_report, engagement = {}, [], [], []
    for seed, fold in sorted(axes):
        member, record = mi[seed, fold], di[seed, fold]
        gs = [gi[seed, fold, kind] for kind in ("real", "rew0", "rew1")]
        cs = {kind: ci[seed, fold, kind] for kind in (*KINDS, "square")}
        rows = [ui[seed, fold, arm] for arm in ARMS]
        pred = [r for r in predictions if (token(r["seed"]), token(r["fold"])) == (seed, fold)]
        square_path = [r for r in paths if (token(r["seed"]), token(r["fold"])) == (seed, fold)]
        new_paths = [r for r in alpha_paths if (token(r["seed"]), token(r["fold"])) == (seed, fold)]
        require(len(square_path) == 10 and all(r["arm"] == SQUARE and r["context_kind"] == "square" for r in square_path)
                and len(new_paths) == 40 and {r["arm"] for r in new_paths} == set(ARM_BY_KIND.values()), "Wrong unit path coverage")
        relative = f"artifacts/unit_s{seed}_f{fold}.npz"
        path = safe_path(Path(run) / relative)
        actual, size = sha(path), path.stat().st_size
        for bound in (member, record, *gs, *cs.values(), *rows):
            require(bound["artifact_path"] == relative and bound["artifact_sha256"] == actual
                    and integer(bound["artifact_bytes"], "artifact bytes") == size, "Artifact binding mismatch")
        with np.load(path, allow_pickle=False) as archive:
            require(len(archive.files) == len(set(archive.files)), "Duplicate NPZ key")
            arrays = {key: archive[key] for key in archive.files}
        require(all(v.dtype.kind in "iufUS" and (v.dtype.kind not in "iuf" or np.isfinite(v).all())
                    for v in arrays.values()), "Unsafe or nonfinite saved array")
        support = e8.membership_checks(arrays, member, rows, pred)
        graph_report.extend(e8.graph_checks(arrays, gs, support, seed, fold))
        with np.load(safe_path(Path(previous_run) / relative), allow_pickle=False) as old:
            for kind in ("real", "rew0", "rew1"):
                for prefix in ("edges_", "source_degree_", "target_degree_"):
                    require(np.array_equal(arrays[prefix + kind], old[prefix + kind]), "Exact historical E8 graph identity differs")
        transforms, helper_keys = transform_checks(arrays, support, len(member["fit_rows"]))
        helper_diagnostics_checks(arrays, record["helper_diagnostics"], transforms, helper_keys, member, new_paths)
        transform_report.extend({"seed": seed, "fold": fold, **item} for item in transforms)
        for field in ("fit_rows_sha256", "validation_rows_sha256", "scoring_rows_sha256", "screen_sha256",
                      "cpg_sha256_S", "cpg_sha256_O", "target_mean", "target_sd", "backbone_sha256", "base_best_epoch"):
            require(record[field] == member[field], "Discovery/member provenance differs: " + field)
        for field in ("prepared_fit_sha256", "prepared_validation_sha256", "prepared_scoring_sha256", "target_fit_sha256",
                      "target_validation_sha256", "normalized_fitting_residual_sha256"):
            digest(record[field], field)
        for role in ("fit", "validation", "scoring"):
            values = finite_array(arrays, "base_transformed_" + role, (len(member[role + "_rows"]),))
            require(record["base_transformed_" + role + "_sha256"] == e8.array_hash(values), "Base transformed output hash differs")
            for key in ("baseline_input_sha256", "baseline_input_float32_sha256"):
                require(set(record[key]) == {"fit", "validation", "scoring"}, "Incomplete baseline input hashes")
                digest(record[key][role], key + role)
        require(np.array_equal(inverse_age(arrays["base_transformed_validation"]), arrays["validation_base_age"]), "Base validation age transform differs")
        baseline = ui[seed, fold, BASELINE]
        pred_index = {arm: {r["SampleID"]: number(r["pred"], "prediction") for r in pred if r["arm"] == arm} for arm in ARMS}
        require(np.array_equal(inverse_age(arrays["base_transformed_scoring"]),
                               np.asarray([pred_index[BASELINE][sid] for sid in member["scoring_sample_ids"]])), "Base scoring age transform differs")
        backbone_checks(arrays, record, member, baseline)
        require(record["initial_state_sha256"] == baseline["initial_state_sha256"]
                and integer(record["new_alpha_path_rows"], "alpha rows") == 40
                and integer(record["legacy_ridge_path_rows"], "ridge rows") == 10, "Discovery completion/backbone identity differs")
        e8.ridge_checks(arrays, cs["square"], square_path, ui[seed, fold, SQUARE], baseline,
                        pred_index[SQUARE], pred_index[BASELINE], len(support))
        for name, kind in HEADS:
            arm = name + "__sel_pooled"
            row, context = ui[seed, fold, arm], cs[kind]
            block_path = sorted([r for r in new_paths if r["arm"] == arm], key=lambda r: integer(r["alpha_index"], "alpha"))
            result = alpha_checks(arrays, context, block_path, row, baseline, pred_index[arm], pred_index[BASELINE], member, record)
            for field, expected in (("n_inputs", len(support)), ("n_params", integer(baseline["n_params"], "parameters")),
                                    ("backbone_n_params", integer(baseline["n_params"], "parameters")),
                                    ("trainable_backbone_params", 0), ("n_age_residual_correction_parameters", 0),
                                    ("q", 16 if kind == "pca16" else 0), ("source_dim", 2000)):
                require(integer(row[field], field) == expected, "Changed frozen-input capacity: " + field)
            require(row["backbone_sha256"] == member["backbone_sha256"]
                    and integer(row["base_best_epoch"], "epoch") == integer(baseline["best_epoch"], "epoch")
                    and integer(row["base_epochs_run"], "epochs") == integer(baseline["epochs_run"], "epochs"), "Frozen backbone selector differs")
            graph_kind = kind if kind in ("real", "rew0", "rew1") else "none"
            require(row["graph_kind"] == graph_kind and row["edges_sha256"] == ("none" if graph_kind == "none" else e8.array_hash(arrays["edges_" + kind])), "Head graph binding differs")
            engagement.append({"seed": seed, "fold": fold, "arm": arm, **result})
        bindings[relative] = actual
    return {"artifacts": bindings, "graph_diagnostics": graph_report, "transform_diagnostics": transform_report,
            "engagement": engagement, "limits": {
                "exact_historical_graph_arrays_and_degrees_verified": True,
                "weights_recomputed_from_saved_correlations": True,
                "frozen_parameter_hash_recomputed_from_saved_tensors": True,
                "validation_choices_and_scoring_metrics_recomputed": True,
                "fitting_correlations_moments_PCA_fit_and_neural_inference_independently_replayed": False,
                "selection_before_scoring_is_source_reviewed_order_certificate_not_execution_trace": True,
                "reason": "Prepared CpG matrices are not saved; recorded fitting/input statistics and hashes are consistency certificates."}}


def paired_checks(recomputed, reported):
    """Recompute the sole primary candidate's complete paired and seed-level summaries."""
    values = {(r["arm"], token(r["seed"]), token(r["fold"])): r for r in recomputed}
    units = sorted({key[1:] for key in values})
    saved = {(r["arm"], r["reference"], r["scale"]): r for r in reported}
    expected = {(PRIMARY, arm, metric) for arm in ARMS if arm != PRIMARY for metric in ("score_mae", "score_mae_cohort")}
    require(len(saved) == len(reported) and set(saved) == expected, "Wrong paired comparison coverage")
    effects, differences = [], []
    seeds = sorted({unit[0] for unit in units})
    for candidate, reference, metric in sorted(expected):
        row = saved[candidate, reference, metric]
        deltas = [values[candidate, *unit][metric] - values[reference, *unit][metric] for unit in units]
        require(integer(row["n_units"], "paired units") == len(units), "Wrong paired unit count")
        close(row["mean_diff"], statistics.fmean(deltas), "Paired mean mismatch", 1e-7)
        close(row["median_diff"], statistics.median(deltas), "Paired median mismatch", 1e-7)
        if len(deltas) > 1:
            close(row["sd_diff"], statistics.stdev(deltas), "Paired SD mismatch", 1e-7)
        require(integer(row["units_arm_better"], "wins") == sum(d < 0 for d in deltas)
                and integer(row["units_exact_tie"], "ties") == sum(d == 0 for d in deltas), "Paired sign count mismatch")
        seed_means = [statistics.fmean(d for unit, d in zip(units, deltas) if unit[0] == seed) for seed in seeds]
        if len(seeds) > 1:
            close(row["sd_across_seed_means"], statistics.stdev(seed_means), "Seed SD mismatch", 1e-7)
        for unit, difference in zip(units, deltas):
            differences.append({"candidate": candidate, "reference": reference, "metric": metric, "seed": unit[0], "fold": unit[1], "difference": difference})
        for seed in (None, *seeds):
            subset = [d for unit, d in zip(units, deltas) if seed is None or unit[0] == seed]
            mean = statistics.fmean(subset)
            if seed is not None:
                close(row[f"seed_{seed}_mean_diff"], mean, "Seed mean mismatch", 1e-7)
            effects.append({"candidate": candidate, "reference": reference, "metric": metric, "scope": "all" if seed is None else "fold_seed",
                            "seed": "all" if seed is None else seed, "n_units": len(subset), "mean_difference": mean,
                            "median_difference": statistics.median(subset), "sd_across_seed_means": statistics.stdev(seed_means) if len(seeds) > 1 else None,
                            "units_lower": sum(d < 0 for d in subset), "units_higher": sum(d > 0 for d in subset)})
    return effects, differences


def decision_screen(effects, scope):
    """Apply exactly five fixed comparisons on all three seeds; never select from a smoke."""
    if scope != "full":
        return []
    lookup = {(r["reference"], r["metric"], str(r["seed"])): r for r in effects if r["candidate"] == PRIMARY}
    sample = lookup[BASELINE, "score_mae", "all"]["mean_difference"]
    output = []
    for reference in COMPARATORS:
        mean = lookup[reference, "score_mae_cohort", "all"]["mean_difference"]
        seeds = [lookup[reference, "score_mae_cohort", str(seed)]["mean_difference"] for seed in range(3)]
        output.append({"candidate": PRIMARY, "reference": reference, "mean_cohort_difference": mean,
                       **{f"seed_{i}_difference": value for i, value in enumerate(seeds)},
                       "mean_lower": mean < 0, "all_three_seed_means_lower": all(value < 0 for value in seeds),
                       "mean_sample_difference_vs_MLP": sample, "sample_MAE_not_worse_vs_MLP": sample <= 0})
    passes = all(r["mean_lower"] and r["all_three_seed_means_lower"] and r["sample_MAE_not_worse_vs_MLP"] for r in output)
    for row in output:
        row["candidate_passes_fixed_development_screen"] = passes
    return output


def cohort_contributions(predictions):
    """Decompose cohort differences while retaining the equal-unit primary weighting."""
    errors, cohorts = {}, {}
    for row in predictions:
        unit = token(row["seed"]), token(row["fold"])
        cohorts.setdefault(unit, set()).add(row["cohort"])
        errors.setdefault((*unit, row["arm"], row["cohort"]), []).append(abs(number(row["pred"], "prediction") - number(row["age"], "age")))
    means = {key: statistics.fmean(value) for key, value in errors.items()}
    seed_counts = {seed: sum(unit[0] == seed for unit in cohorts) for seed, _ in cohorts}
    output = []
    for reference in ARMS:
        if reference == PRIMARY:
            continue
        for unit, labels in sorted(cohorts.items()):
            for label in sorted(labels):
                delta = means[*unit, PRIMARY, label] - means[*unit, reference, label]
                contribution = delta / len(labels)
                output.append({"candidate": PRIMARY, "reference": reference, "seed": unit[0], "fold": unit[1], "cohort": label,
                               "n_samples": len(errors[*unit, PRIMARY, label]), "n_unit_cohorts": len(labels),
                               "paired_cohort_mae_difference": delta, "unit_cohort_mae_contribution": contribution,
                               "overall_mean_unit_contribution": contribution / len(cohorts), "seed_mean_unit_contribution": contribution / seed_counts[unit[0]]})
    return output


def residual_accounting(predictions):
    """Compute descriptive exact cohort accounting; this never participates in the screen."""
    errors, labels = {}, {}
    for row in predictions:
        unit = (token(row["seed"]), token(row["fold"]))
        labels.setdefault(unit, set()).add(row["cohort"])
        errors.setdefault((*unit, row["arm"], row["cohort"]), []).append(number(row["pred"], "prediction") - number(row["age"], "age"))
    output = []
    for (seed, fold, arm, cohort), residuals in sorted(errors.items()):
        center = statistics.fmean(residuals)
        mae = statistics.fmean(abs(value) for value in residuals)
        centered = statistics.fmean(abs(value - center) for value in residuals)
        weight = 1 / len(labels[seed, fold]) / len(labels)
        output.append({"seed": seed, "fold": fold, "arm": arm, "cohort": cohort, "n_samples": len(residuals),
                       "mae": mae, "mean_centered_mae": centered, "additive_remainder": mae - centered,
                       "absolute_cohort_mean_residual": abs(center), "overall_equal_unit_cohort_weight": weight})
    return output


def execute(opts):
    """Audit only successfully completed and independently bound saved artifacts."""
    auditor_paths = [Path(__file__), E10_AUDITOR, E8_AUDITOR,
                     e8.HELPERS / "analyze_run.py", e8.HELPERS / "audit_e4.py"]
    auditor_hashes = {str(path): sha(path) for path in auditor_paths}
    output, run = safe_path(opts.output_dir), safe_path(opts.run)
    require(not output.exists() and output != run and run not in output.parents, "Audit output must be a new path outside the run")
    config, axes, evidence = provenance(opts)
    e4_manifest, previous_audit = e8.reference_evidence(opts), e8_evidence(opts)
    for name, expected in previous_audit["provenance"]["source_sha256"].items():
        require(evidence["source_sha256"].get(name) == expected, "Inherited E8 dependency differs: " + name)
    hashes = {name: sha(run / name) for name in RUN_FILES}
    require(hashes["config.json"] == evidence["config_sha256"], "Config changed after completion gate")
    tables = tuple(csv_rows(run / name) for name in ("predictions.csv.gz", "units.csv", "summary.csv"))
    metrics, recomputed, _ = e8.audit_metrics(config, tables)
    require(metrics["valid"] and len(tables[0]) == config["prediction_rows"], "Incomplete metrics or prediction coverage")
    members, graphs, contexts, discovery = (jsonl_rows(run / name) for name in ("memberships.jsonl", "graphs.jsonl", "contexts.jsonl", "discovery.jsonl"))
    paths, alpha_paths = csv_rows(run / "ridge_path.csv"), csv_rows(run / "alpha_path.csv")
    require(len(paths) == config["ridge_path_rows"] and len(alpha_paths) == config["alpha_path_rows"], "Path completion markers differ")
    saved = artifact_checks(run, opts.e8_run, members, graphs, contexts, paths, alpha_paths, discovery, tables[1], tables[0], axes)
    historical = tuple(csv_rows(Path(opts.e8_run) / name) for name in ("predictions.csv.gz", "units.csv", "summary.csv"))
    e4_tables = tuple(csv_rows(Path(opts.e4_run) / name) for name in ("predictions.csv.gz", "units.csv", "summary.csv"))
    e4_parity, parity = e8.extended_parity(tables, e4_tables), historical_parity(tables, historical)
    continuity = continuity_checks(run, opts.e8_run, members, jsonl_rows(Path(opts.e8_run) / "memberships.jsonl"), discovery,
                                   paths, csv_rows(Path(opts.e8_run) / "ridge_path.csv"), axes)
    effects, differences = paired_checks(recomputed, csv_rows(run / "paired.csv"))
    contributions, decisions = cohort_contributions(tables[0]), decision_screen(effects, opts.scope)
    for effect in effects:
        if effect["scope"] == "all" and effect["metric"] == "score_mae_cohort":
            total = math.fsum(r["overall_mean_unit_contribution"] for r in contributions if r["reference"] == effect["reference"])
            close(total, effect["mean_difference"], "Cohort decomposition changed weighting", 1e-8)
    for name, expected in {**hashes, **saved["artifacts"]}.items():
        require(sha(run / name) == expected, "Current artifact changed during audit")
    for name, expected in previous_audit["input_sha256"].items():
        require(sha(Path(opts.e8_run) / name) == expected, "E8 artifact changed during audit")
    for name, expected in e4_manifest["input_sha256"].items():
        require(sha(Path(opts.e4_run) / name) == expected, "E4 artifact changed during audit")
    for name, expected in evidence["source_sha256"].items():
        require(sha(Path(opts.source_root) / name) == expected, "Source changed during audit")
    require(sha(opts.launcher_status) == evidence["launcher_status_sha256"] and sha(opts.source_manifest) == evidence["source_manifest_sha256"]
            and sha(opts.launcher_source) == evidence["launcher_sha256"] and sha(HERE / "PLAN.md") == PLAN_SHA
            and sha(opts.e8_audit) == E8_AUDIT_SHA, "Provenance changed during audit")
    for path, expected in auditor_hashes.items():
        require(sha(path) == expected, "Auditor dependency changed during audit")
    result = {"valid": True, "scope": opts.scope, "run": str(run), "note": NOTE,
              "arm_units": len(tables[1]), "prediction_rows": len(tables[0]), "ridge_path_rows": len(paths), "alpha_path_rows": len(alpha_paths),
              "input_sha256": {**hashes, **saved["artifacts"]}, "provenance": evidence,
              "auditor_sha256": auditor_hashes[str(Path(__file__))], "auditor_dependency_sha256": auditor_hashes,
              "historical_E8_audit_sha256": E8_AUDIT_SHA, "metrics": metrics, "E4_references": e4_parity,
              "E8_references": parity, "continuity": continuity, "artifact_limits": saved["limits"],
              "fixed_screen_evaluated": opts.scope == "full",
              "execution_budget_limit": "Individual launcher duration checked; cumulative 1800-second smoke/full/retry cap requires the launcher's separate shared-budget evidence."}
    output.mkdir(parents=True)
    for name, rows in (("recomputed_units.csv", recomputed), ("paired_effects.csv", effects), ("paired_unit_differences.csv", differences),
                       ("cohort_contributions.csv", contributions), ("graph_diagnostics.csv", saved["graph_diagnostics"]),
                       ("transform_diagnostics.csv", saved["transform_diagnostics"]), ("input_engagement.csv", saved["engagement"]),
                       ("decision_screen.csv", decisions),
                       ("cohort_residual_accounting.csv", residual_accounting(tables[0]) if opts.scope == "full" else [])):
        if rows:
            write_csv(output / name, rows)
    # This is the completion marker: no success JSON exists if any CSV fails.
    serialized = json.dumps(result, indent=2, allow_nan=False) + "\n"
    with (output / "audit.json").open("x") as handle:
        handle.write(serialized)
    print(json.dumps({"valid": True, "arm_units": len(tables[1]), "prediction_rows": len(tables[0]),
                      "alpha_path_rows": len(alpha_paths), "output_dir": str(output)}))
    return result


def main(argv=None):
    """Accept explicit provenance pins and write only a new audit directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--scope", choices=("smoke", "full"), default="full")
    for name in ("launcher-status", "source-manifest", "source-root", "launcher-source", "e4-run", "e4-manifest", "e4-audit", "e8-run", "e8-audit", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("launcher-status-sha256", "source-manifest-sha256", "expected-script-sha256"):
        parser.add_argument("--" + name, required=True)
    try:
        execute(parser.parse_args(argv))
    except (AuditError, OSError, ValueError, KeyError, TypeError, csv.Error) as error:
        print(json.dumps({"valid": False, "error": str(error)}), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
