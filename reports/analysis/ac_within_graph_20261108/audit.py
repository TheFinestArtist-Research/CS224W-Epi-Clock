#!/usr/bin/env python3
"""Audit completed E9 artifacts and E8 continuity without model imports or fitting."""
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
E8_AUDITOR = HERE.parent / "ac_graph_interaction_20261108/audit.py"
E8_AUDITOR_SHA = "ce590c21bbe199f0a14f743dba8d301d8ed6d04ad0b1c4b71265b2c25da253b8"
E8_RUNNER_SHA = "cf9eaad931e25f32af504ed635d85db664d0d6602cd9120f14de3e3dd1c86849"
E8_AUDIT_SHA = "1e02710b4121c8abfd5afa8458630bb1166111ed5b64bf98942f41e50cd4cbdd"
PLAN_SHA = "f289dba51bb6952e1d64844c8cac25d8e78d644e905132491e29dc9b795367dd"
if hashlib.sha256(E8_AUDITOR.read_bytes()).hexdigest() != E8_AUDITOR_SHA:
    raise RuntimeError("Frozen E8 auditor changed")
_spec = importlib.util.spec_from_file_location("e9_frozen_e8_audit", E8_AUDITOR)
e8 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(e8)

AuditError, require, number, integer = e8.AuditError, e8.require, e8.number, e8.integer
safe_path, sha, read_json, csv_rows, jsonl_rows = e8.safe_path, e8.sha, e8.read_json, e8.csv_rows, e8.jsonl_rows
token, rows_by_unit, write_csv = e8.token, e8.rows_by_unit, e8.write_csv
HEADS = tuple((name.replace("mlp_S_ridge_", "mlp_S_wc_ridge_") if kind != "square" else name, kind)
              for name, kind in e8.HEADS)
ARMS = e8.REFERENCES + tuple(name + "__sel_pooled" for name, _ in HEADS)
CURRENT_TO_E8 = dict(zip(ARMS, e8.ARMS))
E8_TO_CURRENT = dict(zip(e8.ARMS, ARMS))
SQUARE = "mlp_S_ridge_square__sel_pooled"
CANDIDATES = ("mlp_S_wc_ridge_neigh_resid_product__sel_pooled", "mlp_S_wc_ridge_neigh_product__sel_pooled")
RUN_FILES = e8.RUN_FILES + ("centering.jsonl",)
NOTE = ("Descriptive E9 development comparisons on 15 overlapping units. Negative differences favor the candidate. "
        "Centering changes edge construction only; density may differ from E8. No independent-unit inference or universal graph claim.")


def normalize_records(records):
    """Translate only current E9 arm labels for inherited E8 consistency checks."""
    output = []
    for original in records:
        row = dict(original)
        for field in ("arm", "reference"):
            if field in row:
                require(row[field] in CURRENT_TO_E8, "Unexpected current arm label")
                row[field] = CURRENT_TO_E8[row[field]]
        if "base_model" in row:
            row["base_model"] = row["base_model"].replace("mlp_S_wc_ridge_", "mlp_S_ridge_")
        output.append(row)
    return output


def normalize_tables(tables):
    """Normalize current prediction/unit/summary labels without changing numeric values."""
    return tuple(normalize_records(table) for table in tables)


def restore_records(records):
    """Restore E9 labels in shared-auditor output tables."""
    result = []
    for original in records:
        row = dict(original)
        for field in ("arm", "reference", "candidate"):
            if field in row:
                if field != "candidate" or row[field] in E8_TO_CURRENT:
                    row[field] = E8_TO_CURRENT[row[field]]
        result.append(row)
    return result


def provenance(opts):
    """Require complete, pinned source and launcher evidence before prediction reads."""
    run = safe_path(opts.run)
    config, config_sha = read_json(run / "config.json")
    require(config.get("status") == "complete", "Run incomplete; predictions were not read")
    status, status_sha = read_json(opts.launcher_status, opts.launcher_status_sha256)
    require(status.get("state") == "completed" and status.get("returncode") == 0
            and status.get("timed_out") is False, "Launcher did not complete successfully")
    manifest, manifest_sha = read_json(opts.source_manifest, opts.source_manifest_sha256)
    require(sha(HERE / "PLAN.md") == PLAN_SHA, "E9 plan changed")
    sources = config.get("source_sha256")
    require(isinstance(sources, dict) and sources
            and config.get("script_sha256") == opts.expected_script_sha256
            and sources.get("within_graph_context_ac.py") == opts.expected_script_sha256
            and sources.get("graph_interaction_context_ac.py") == E8_RUNNER_SHA
            and sources.get("outside_pc_context_ac.py") == e8.E4_SHA
            and sources.get("selection_metric_ac.py") == e8.E2_SHA, "Frozen source lineage mismatch")
    for name, expected in sources.items():
        require(Path(name).name == name and name.endswith(".py") and re.fullmatch(r"[0-9a-f]{64}", expected), "Invalid source map")
        require(manifest.get("files", {}).get("src/" + name) == expected
                and sha(Path(opts.source_root) / name) == expected, "Dependency drift: " + name)
    require(sha(opts.launcher_source) == manifest["launcher_sha256"], "Launcher source drift")
    launched = [item for item in status.get("command", []) if item != "-u"]
    recorded = [item for item in shlex.split(config.get("command", "")) if item != "-u"]
    require(launched == recorded and len(launched) >= 2 and Path(launched[1]).name == "within_graph_context_ac.py",
            "Launcher/config command mismatch")
    require("--out-tag" in launched and launched[launched.index("--out-tag") + 1] == config.get("out_tag"), "Output tag mismatch")
    require(e8.utc(status["started_at"]) <= e8.utc(config["created_at"]) <= e8.utc(config["completed_at"])
            <= e8.utc(status["finished_at"]) <= e8.utc(status["deadline"]), "Invalid completion chronology")
    require(number(status["elapsed_seconds"], "elapsed") >= 0, "Invalid elapsed time")
    seeds, folds = ([0], [0]) if opts.scope == "smoke" else ([0, 1, 2], list(range(5)))
    require(config.get("seeds") == seeds and config.get("folds") == folds, "Wrong execution axes")
    require(config.get("arms") == list(ARMS) and config.get("output_arms") == list(ARMS), "Wrong arm declarations")
    require(config.get("completed_arm_units") == len(seeds) * len(folds) * 13, "Incomplete arm-unit coverage")
    require(config.get("centering_rows") == len(seeds) * len(folds)
            and config.get("plan_sha256") == PLAN_SHA and config.get("e8_runner_sha256") == E8_RUNNER_SHA
            and config.get("graph_construction") == "all fitting rows centered within study_groups cohorts; CPU float64; threshold0.45/max_degree10",
            "Incorrect centering recipe or lineage")
    require(config.get("prediction_rows") == (10725 if opts.scope == "smoke" else 192387), "Wrong prediction count")
    for field, expected in (("k", 2000), ("blas_threads", 4), ("column_scale_floor", 1e-6),
                            ("ridge_grid", list(e8.LAMBDAS)), ("rewire_seed_bases", [70000, 80000]),
                            ("swaps_per_edge", 10), ("minimum_accepted_swaps", 1),
                            ("require_mutually_distinct_graphs", True), ("neural_trajectories_per_unit", 1),
                            ("primary_selector", "sel_pooled"), ("primary_arm", CANDIDATES[0]), ("secondary_arm", CANDIDATES[1])):
        require(config.get(field) == expected, "Changed fixed recipe: " + field)
    dependencies = {name: value for name, value in sources.items() if name != "within_graph_context_ac.py"}
    require(config.get("dependencies_sha256") == e8.mapping_hash(dependencies), "Dependency digest mismatch")
    require(run.name == "within_graph_context" + config["out_tag"], "Run basename mismatch")
    require(isinstance(config.get("environment"), dict) and config["environment"], "Missing runtime environment")
    return config, {(str(s), str(f)) for s in seeds for f in folds}, {
        "config_sha256": config_sha, "launcher_status_sha256": status_sha,
        "source_manifest_sha256": manifest_sha, "source_sha256": sources,
        "launcher_sha256": manifest["launcher_sha256"], "plan_sha256": PLAN_SHA,
        "completed_before_prediction_read": True}


def e8_evidence(opts):
    """Bind historical E8 continuity and scores to its independently completed full audit."""
    previous, _ = read_json(opts.e8_audit, E8_AUDIT_SHA)
    require(previous.get("valid") is True and previous.get("scope") == "full" and previous.get("arm_units") == 195,
            "Historical E8 full audit is invalid")
    require(previous["provenance"]["source_sha256"]["graph_interaction_context_ac.py"] == E8_RUNNER_SHA,
            "Historical E8 source mismatch")
    expected = set(e8.RUN_FILES) | {f"artifacts/unit_s{s}_f{f}.npz" for s in range(3) for f in range(5)}
    require(set(previous["input_sha256"]) == expected, "Wrong historical E8 artifact coverage")
    for relative, expected_sha in previous["input_sha256"].items():
        require(sha(Path(opts.e8_run) / relative) == expected_sha, "Historical E8 artifact drift: " + relative)
    return previous


def historical_parity(tables, previous):
    """Check five E8 reference outputs and the unchanged square prediction/selection fields."""
    references = e8.extended_parity(normalize_tables(tables), previous)
    current_units, old_units = rows_by_unit(tables[1], ("arm",)), rows_by_unit(previous[1], ("arm",))
    current_pred = {(token(r["seed"]), token(r["fold"]), r["SampleID"]): r for r in tables[0] if r["arm"] == SQUARE}
    old_pred = {(token(r["seed"]), token(r["fold"]), r["SampleID"]): r for r in previous[0] if r["arm"] == SQUARE}
    axes = {key[:2] for key in current_units}
    old_pred = {key: value for key, value in old_pred.items() if key[:2] in axes}
    require(set(current_pred) == set(old_pred), "Square scoring sample coverage changed")
    for key, row in current_pred.items():
        old = old_pred[key]
        require(row["cohort"] == old["cohort"] and number(row["age"], "age") == number(old["age"], "age")
                and number(row["pred"], "prediction") == number(old["pred"], "prediction"), "Square prediction or metadata changed")
    ignored = {"artifact_path", "artifact_sha256", "artifact_bytes"}
    metadata = 0
    for seed, fold in sorted(axes):
        row, old = current_units[seed, fold, SQUARE], old_units[seed, fold, SQUARE]
        for name, value in old.items():
            if name in ignored:
                continue
            require(row.get(name) in (None, "") if value in (None, "") else name in row and row[name] == value,
                    "Unchanged square metadata changed: " + name)
            metadata += 1
        for arm in ("mlp_S__sel_pooled", "mlp_S__sel_cohort"):
            require(current_units[seed, fold, arm]["initial_state_sha256"] == old_units[seed, fold, arm]["initial_state_sha256"],
                    "Initial MLP parameters differ from E8")
    return {"valid": True, "five_reference_outputs": references, "square_prediction_rows": len(current_pred),
            "square_metadata_fields": metadata, "current_initial_MLP_hashes_equal_E8": True}


def centered_graph_checks(arrays, record, support):
    """Check both complete graphs, extraction, degree identities and recipe-overlap counts."""
    full_sets, bipartite = {}, {}
    for kind, prefix, degree_name, bip_name in (("raw", "raw_full", "full_degree_raw_e8", "edges_raw_e8"),
                                               ("centered", "centered_full", "full_degree_wc", "edges_real")):
        name = "full_edges_raw_e8" if kind == "raw" else "full_edges_wc"
        edges, degree = arrays[name], arrays[degree_name]
        require(edges.dtype == np.int64 and edges.ndim == 2 and edges.shape[1] == 2
                and (edges >= 0).all() and (edges < 2000).all() and (edges[:, 0] != edges[:, 1]).all(), "Invalid full graph")
        pairs = set(map(tuple, edges.tolist()))
        require(len(pairs) == len(edges) and all((v, u) in pairs for u, v in pairs), "Full graph is not simple/symmetric")
        calculated = np.bincount(edges[:, 0], minlength=2000)
        require(degree.dtype == np.int64 and np.array_equal(degree, calculated)
                and record[prefix + "_edges_sha256"] == e8.array_hash(edges)
                and record[prefix + "_degree_sha256"] == e8.array_hash(degree), "Full graph degree/hash mismatch")
        require(integer(record[prefix + "_directed_edges"], "directed edges") == len(edges)
                and integer(record[prefix + "_undirected_edges"], "undirected edges") * 2 == len(edges)
                and integer(record[prefix + "_isolated_nodes"], "isolates") == int((degree == 0).sum()), "Full graph counts mismatch")
        s = set(support.tolist())
        extracted = {(u, v) for u, v in pairs if u not in s and v in s}
        saved = set(map(tuple, arrays[bip_name].tolist()))
        require(extracted == saved, "Outside-S extraction differs from full graph")
        full_sets[kind], bipartite[kind] = pairs, extracted
    weights = arrays["full_edge_weights_wc"]
    require(weights.dtype == np.float64 and weights.shape == (len(full_sets["centered"]),)
            and np.isfinite(weights).all(), "Invalid centered graph weights")
    raw, centered = bipartite["raw"], bipartite["centered"]
    shared = len(raw & centered)
    require(integer(record["raw_e8_outside_edge_count"], "raw edge count") == len(raw)
            and integer(record["centered_outside_edge_count"], "centered edge count") == len(centered)
            and integer(record["shared_outside_edge_count"], "shared edges") == shared, "Incorrect graph overlap counts")
    for label, edges in (("raw", raw), ("centered", centered)):
        expected = shared / len(edges) if edges else 0.0
        require(abs(number(record["shared_fraction_of_" + label + "_outside"], "overlap") - expected) <= 1e-12,
                "Incorrect raw/centered overlap fraction")
    for suffix, name in (("edges", "edges_raw_e8"), ("source_degree", "source_degree_raw_e8"), ("target_degree", "target_degree_raw_e8")):
        require(record["raw_e8_" + suffix + "_sha256"] == e8.array_hash(arrays[name]), "Raw E8 graph hash mismatch")
    for label, degree_name in (("raw_e8", "target_degree_raw_e8"), ("centered", "target_degree_real")):
        require(integer(record[label + "_outside_isolated_anchors"], "anchor isolates") == int((arrays[degree_name][support] == 0).sum()),
                "Incorrect anchor isolate count")
    return {"raw_bipartite_edges": len(raw), "centered_bipartite_edges": len(centered), "shared_bipartite_edges": shared}


def centering_checks(arrays, record, member):
    """Verify saved cohort membership, mean-array dimensions and recorded centering residuals."""
    labels = np.asarray(member["fit_cohorts"], dtype=str)
    unique, index, counts = np.unique(labels, return_inverse=True, return_counts=True)
    for name, expected in (("labels", unique), ("counts", counts.astype(np.int64)), ("index", index.astype(np.int64))):
        value = arrays["centering_cohort_" + name]
        require(value.dtype == expected.dtype and np.array_equal(value, expected), "Centering cohort membership changed")
    require(record["cohort_labels"] == unique.tolist() and record["cohort_counts"] == counts.tolist()
            and integer(record["n_centered_rows"], "centered rows") == len(labels)
            and integer(record["n_centered_cohorts"], "centered cohorts") == len(unique), "Centering excluded or changed fitting rows")
    means, post = arrays["centering_cohort_means"], arrays["centering_post_means"]
    require(all(value.dtype == np.float64 and value.shape == (len(unique), 2000) and np.isfinite(value).all()
                for value in (means, post)), "Invalid cohort mean arrays")
    require(np.count_nonzero(post[counts == 1]) == 0
            and integer(record["singleton_cohorts"], "singleton cohorts") == int((counts == 1).sum())
            and integer(record["singleton_rows"], "singleton rows") == int((counts[index] == 1).sum()), "Singleton centering mismatch")
    for name, expected in (("centering_column_max_abs_cohort_mean", np.abs(post).max(axis=0)),
                           ("centering_cohort_max_abs_column_mean", np.abs(post).max(axis=1))):
        require(arrays[name].dtype == np.float64 and np.array_equal(arrays[name], expected), "Centering maxima mismatch")
    tolerance = number(record["centering_check_tolerance"], "centering tolerance")
    require(tolerance >= 1e-10 and number(record["centering_max_abs_cohort_mean"], "centering residual") == float(np.abs(post).max()) <= tolerance,
            "Recorded cohort centering check failed")
    require(0 <= number(record["centering_max_abs_global_column_mean"], "global centering residual") <= tolerance,
            "Recorded global centering check failed")
    require(record["centering_means_sha256"] == e8.array_hash(means)
            and record["centering_labels_sha256"] == e8.ordered_hash(labels)
            and record["centering_cohort_index_sha256"] == e8.array_hash(index.astype(np.int64)), "Centering hash mismatch")
    for key in ("fitting_float64_sha256", "centered_fit_sha256", "prepared_fit_sha256", "prepared_validation_sha256",
                "prepared_scoring_sha256", "target_fit_sha256", "target_validation_sha256"):
        require(re.fullmatch(r"[0-9a-f]{64}", record[key]), "Invalid prepared-input hash")
    require(record["centering_population"] == "all fitting rows; existing study_groups cohort labels"
            and record["aggregation_values"] == "original standardized values on fitting, validation and scoring rows"
            and number(record["threshold"], "threshold") == 0.45 and integer(record["max_degree_before_symmetrization"], "degree cap") == 10
            and record["graph_device"] == "cpu" and record["graph_dtype"] == "float64"
            and integer(record["graph_torch_threads"], "threads") == 4, "Changed centered graph recipe")


def continuity_checks(run, previous_run, members, previous_members, centering, axes):
    """Check exact E8 membership/backbone/raw-bipartite/square identity and E9 centering records."""
    current, old, records = rows_by_unit(members), rows_by_unit(previous_members), rows_by_unit(centering)
    require(set(current) == set(records) == axes, "Incomplete centering/membership coverage")
    results = []
    for unit in sorted(axes):
        member, previous, record = current[unit], old[unit], records[unit]
        for key, value in previous.items():
            if key not in ("artifact_path", "artifact_sha256", "artifact_bytes"):
                require(member[key] == value, "E8 membership/target/backbone continuity failed: " + key)
        for key in ("fit_rows_sha256", "validation_rows_sha256", "scoring_rows_sha256", "screen_sha256",
                    "cpg_sha256_S", "cpg_sha256_O", "target_mean", "target_sd", "backbone_sha256", "base_best_epoch"):
            require(record[key] == member[key], "Centering/member identity mismatch")
        for key in ("artifact_path", "artifact_sha256", "artifact_bytes"):
            require(record[key] == member[key], "Centering artifact binding differs")
        relative = f"artifacts/unit_s{unit[0]}_f{unit[1]}.npz"
        with np.load(safe_path(run / relative), allow_pickle=False) as saved:
            arrays = {key: saved[key] for key in saved.files}
        with np.load(safe_path(previous_run / relative), allow_pickle=False) as saved:
            previous_arrays = {key: saved[key] for key in saved.files}
        for name in ("screen_cpgs", "screen_global_columns", "support_positions", "outside_positions", "fit_rows", "validation_rows", "scoring_rows"):
            require(e8.array_hash(arrays[name]) == e8.array_hash(previous_arrays[name]), "Ordered E8 input identity changed")
        for name, historical in (("edges_raw_e8", "edges_real"), ("source_degree_raw_e8", "source_degree_real"), ("target_degree_raw_e8", "target_degree_real")):
            require(e8.array_hash(arrays[name]) == e8.array_hash(previous_arrays[historical]), "Original E8 bipartite graph changed")
        for name in previous_arrays:
            if name.startswith("square__"):
                require(e8.array_hash(arrays[name]) == e8.array_hash(previous_arrays[name]), "Unchanged square transform/path changed")
        centering_checks(arrays, record, member)
        graph = centered_graph_checks(arrays, record, arrays["support_positions"])
        results.append({"seed": unit[0], "fold": unit[1], **graph,
                        "centering_max_abs_cohort_mean": record["centering_max_abs_cohort_mean"]})
    return {"valid": True, "units": results,
            "limits": "Raw historical identity is exact for E8's saved bipartite graph; full raw graphs and prepared-input hashes were not saved in E8. Cohort means/residual checks are saved diagnostics; fitting matrices are not reloaded or reconstructed."}


def historical_effects(current_units, previous_units):
    """Calculate fixed current-minus-historical candidate contrasts with matched units."""
    current, old = rows_by_unit(current_units, ("arm",)), rows_by_unit(previous_units, ("arm",))
    axes = sorted({key[:2] for key in current})
    effects, differences = [], []
    for candidate in CANDIDATES:
        reference = CURRENT_TO_E8[candidate]
        for metric in ("score_mae_cohort", "score_mae"):
            values = [number(current[*unit, candidate][metric], metric) - number(old[*unit, reference][metric], metric) for unit in axes]
            seed_means = [statistics.fmean(value for unit, value in zip(axes, values) if unit[0] == seed)
                          for seed in sorted({unit[0] for unit in axes})]
            for unit, value in zip(axes, values):
                differences.append({"candidate": candidate, "reference": "E8:" + reference, "metric": metric,
                                    "seed": unit[0], "fold": unit[1], "difference": value})
            for seed in (None, *sorted({unit[0] for unit in axes})):
                selected = [value for unit, value in zip(axes, values) if seed is None or unit[0] == seed]
                effects.append({"candidate": candidate, "reference": "E8:" + reference, "metric": metric,
                                "scope": "all" if seed is None else "fold_seed", "seed": "all" if seed is None else seed,
                                "n_units": len(selected), "mean_difference": statistics.fmean(selected),
                                "median_difference": statistics.median(selected),
                                "sd_across_seed_means": statistics.stdev(seed_means) if len(seed_means) > 1 else None,
                                "units_lower": sum(v < 0 for v in selected), "units_higher": sum(v > 0 for v in selected)})
    return effects, differences


def decision_screen(effects, scope):
    """Apply only the predeclared full-run screen; smoke never advances a candidate."""
    if scope != "full":
        return []
    lookup = {(r["candidate"], r["reference"], r["metric"], str(r["seed"])): r for r in effects}
    output = []
    for candidate in CANDIDATES:
        prefix = candidate.removesuffix("__sel_pooled")
        references = ("mlp_S__sel_pooled", prefix + "_rew0__sel_pooled", prefix + "_rew1__sel_pooled",
                      SQUARE, "E8:" + CURRENT_TO_E8[candidate])
        sample = lookup[candidate, "mlp_S__sel_pooled", "score_mae", "all"]["mean_difference"]
        for reference in references:
            mean = lookup[candidate, reference, "score_mae_cohort", "all"]["mean_difference"]
            seeds = [lookup[candidate, reference, "score_mae_cohort", str(s)]["mean_difference"] for s in range(3)]
            output.append({"candidate": candidate, "reference": reference, "mean_cohort_difference": mean,
                           "seed_0_difference": seeds[0], "seed_1_difference": seeds[1], "seed_2_difference": seeds[2],
                           "mean_lower": mean < 0, "all_three_seed_means_lower": all(v < 0 for v in seeds),
                           "mean_sample_difference_vs_MLP": sample, "sample_MAE_not_worse_vs_MLP": sample <= 0})
        candidate_rows = output[-5:]
        passes = all(row["mean_lower"] and row["all_three_seed_means_lower"] and row["sample_MAE_not_worse_vs_MLP"] for row in candidate_rows)
        for row in candidate_rows:
            row["candidate_passes_fixed_development_screen"] = passes
    return output


def historical_contributions(current, previous):
    """Decompose historical candidate contrasts using equal cohort and unit weights."""
    rows = []
    axes = sorted({(token(r["seed"]), token(r["fold"])) for r in current})
    for candidate in CANDIDATES:
        reference = CURRENT_TO_E8[candidate]
        new = {(token(r["seed"]), token(r["fold"]), r["SampleID"]): r for r in current if r["arm"] == candidate}
        old = {(token(r["seed"]), token(r["fold"]), r["SampleID"]): r for r in previous
               if r["arm"] == reference and (token(r["seed"]), token(r["fold"])) in axes}
        require(set(new) == set(old), "Historical scoring membership differs")
        groups = {}
        for key, row in new.items():
            baseline = old[key]
            require(row["cohort"] == baseline["cohort"] and number(row["age"], "age") == number(baseline["age"], "age"), "Historical age/cohort identity mismatch")
            delta = abs(number(row["pred"], "prediction") - number(row["age"], "age")) - abs(number(baseline["pred"], "prediction") - number(baseline["age"], "age"))
            groups.setdefault((*key[:2], row["cohort"]), []).append(delta)
        for unit in axes:
            cohorts = sorted(key[2] for key in groups if key[:2] == unit)
            seed_units = sum(key[0] == unit[0] for key in axes)
            for cohort in cohorts:
                values = groups[*unit, cohort]
                difference = statistics.fmean(values)
                contribution = difference / len(cohorts)
                rows.append({"candidate": candidate, "reference": "E8:" + reference, "seed": unit[0], "fold": unit[1],
                             "cohort": cohort, "n_samples": len(values), "n_unit_cohorts": len(cohorts),
                             "paired_cohort_mae_difference": difference, "unit_cohort_mae_contribution": contribution,
                             "overall_mean_unit_contribution": contribution / len(axes), "seed_mean_unit_contribution": contribution / seed_units})
    return rows


def execute(opts):
    """Require completion, parity and graph/path gates before producing comparisons."""
    output, run = safe_path(opts.output_dir), safe_path(opts.run)
    require(not output.exists() and output != run and run not in output.parents, "Audit output must be a new path outside the run")
    config, axes, evidence = provenance(opts)
    e4_manifest = e8.reference_evidence(opts)
    previous_audit = e8_evidence(opts)
    hashes = {name: sha(run / name) for name in RUN_FILES}
    require(hashes["config.json"] == evidence["config_sha256"], "Config changed after completion check")
    tables = tuple(csv_rows(run / name) for name in ("predictions.csv.gz", "units.csv", "summary.csv"))
    metrics, recomputed, _ = e8.audit_metrics(config, tables)
    require(metrics["valid"] and set(rows_by_unit(tables[1], ("arm",))) == {(s, f, arm) for s, f in axes for arm in ARMS}, "Incomplete current output axes")
    require(len(tables[0]) == config["prediction_rows"], "Prediction completion count differs from records")
    members, graphs, contexts = (jsonl_rows(run / name) for name in ("memberships.jsonl", "graphs.jsonl", "contexts.jsonl"))
    paths, centering = csv_rows(run / "ridge_path.csv"), jsonl_rows(run / "centering.jsonl")
    require(len(paths) == config["ridge_path_rows"] == len(axes) * 80, "Incomplete ridge paths")
    normalized = normalize_tables(tables)
    saved = e8.artifact_checks(run, members, graphs, contexts, normalize_records(paths), normalized[1], normalized[0], axes)
    historical = tuple(csv_rows(Path(opts.e8_run) / name) for name in ("predictions.csv.gz", "units.csv", "summary.csv"))
    e4_tables = tuple(csv_rows(Path(opts.e4_run) / name) for name in ("predictions.csv.gz", "units.csv", "summary.csv"))
    e4_parity = e8.extended_parity(normalized, e4_tables)
    parity = historical_parity(tables, historical)
    continuity = continuity_checks(run, Path(opts.e8_run), members, jsonl_rows(Path(opts.e8_run) / "memberships.jsonl"), centering, axes)
    square_paths = [r for r in paths if r["arm"] == SQUARE]
    old_paths = [r for r in csv_rows(Path(opts.e8_run) / "ridge_path.csv") if r["arm"] == SQUARE and (token(r["seed"]), token(r["fold"])) in axes]
    path_key = lambda r: (token(r["seed"]), token(r["fold"]), integer(r["candidate_index"], "candidate"))
    require(sorted(square_paths, key=path_key) == sorted(old_paths, key=path_key), "Unchanged square ridge path differs from E8")
    # Comparisons follow every structural and parity check above.
    effects, differences = e8.paired_checks(normalize_records(recomputed), normalize_records(csv_rows(run / "paired.csv")))
    effects, differences = restore_records(effects), restore_records(differences)
    historic_effects, historic_differences = historical_effects(recomputed, historical[1])
    effects += historic_effects
    differences += historic_differences
    contributions = restore_records(e8.cohort_contributions(normalized[0])) + historical_contributions(tables[0], historical[0])
    for effect in effects:
        if effect["scope"] == "all" and effect["metric"] == "score_mae_cohort":
            total = math.fsum(r["overall_mean_unit_contribution"] for r in contributions if r["candidate"] == effect["candidate"] and r["reference"] == effect["reference"])
            require(abs(total - effect["mean_difference"]) <= 1e-8, "Cohort contribution weighting mismatch")
    decisions = decision_screen(effects, opts.scope)
    for name, expected in {**hashes, **saved["artifacts"]}.items():
        require(sha(run / name) == expected, "Current artifact changed during audit")
    for name, expected in previous_audit["input_sha256"].items():
        require(sha(Path(opts.e8_run) / name) == expected, "Historical E8 artifact changed during audit")
    for name, expected in e4_manifest["input_sha256"].items():
        require(sha(Path(opts.e4_run) / name) == expected, "E4 reference changed during audit")
    for name, expected in evidence["source_sha256"].items():
        require(sha(Path(opts.source_root) / name) == expected, "Source changed during audit")
    require(sha(opts.launcher_status) == evidence["launcher_status_sha256"] and sha(opts.source_manifest) == evidence["source_manifest_sha256"]
            and sha(opts.e8_audit) == E8_AUDIT_SHA and sha(E8_AUDITOR) == E8_AUDITOR_SHA, "Provenance changed during audit")
    result = {"valid": True, "scope": opts.scope, "run": str(run), "note": NOTE,
              "arm_units": len(tables[1]), "prediction_rows": len(tables[0]), "ridge_path_rows": len(paths),
              "input_sha256": {**hashes, **saved["artifacts"]}, "provenance": evidence,
              "auditor_sha256": sha(__file__), "inherited_auditor_sha256": E8_AUDITOR_SHA,
              "historical_E8_audit_sha256": E8_AUDIT_SHA, "historical_E8_inputs": previous_audit["input_sha256"],
              "metrics": metrics, "E4_references": e4_parity, "E8_references": parity,
              "continuity": continuity, "artifact_limits": saved["limits"], "fixed_screen_evaluated": opts.scope == "full"}
    output.mkdir(parents=True)
    (output / "audit.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for name, rows in (("recomputed_units.csv", recomputed), ("paired_effects.csv", effects), ("paired_unit_differences.csv", differences),
                       ("cohort_contributions.csv", contributions), ("graph_diagnostics.csv", saved["graph_diagnostics"]),
                       ("correction_engagement.csv", restore_records(saved["corrections"])), ("decision_screen.csv", decisions)):
        if rows:
            write_csv(output / name, rows)
    print(json.dumps({"valid": True, "arm_units": len(tables[1]), "prediction_rows": len(tables[0]), "ridge_path_rows": len(paths), "output_dir": str(output)}))
    return result


def main(argv=None):
    """Accept explicit completion/source/reference evidence for a new audit directory."""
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
