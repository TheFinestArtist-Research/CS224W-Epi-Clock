#!/usr/bin/env python3
"""Independently audit completed E12 STRING-product artifacts; no model fitting."""
import argparse
import ast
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
_spec = importlib.util.spec_from_file_location("e12_frozen_e10_audit", E10_AUDITOR)
e10 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(e10)
e8 = e10.e8
E8_AUDITOR, E8_AUDITOR_SHA = e10.E8_AUDITOR, e10.E8_AUDITOR_SHA
E8_RUNNER_SHA, E8_AUDIT_SHA = e10.E8_RUNNER_SHA, e10.E8_AUDIT_SHA
AuditError, require, number, integer = e10.AuditError, e10.require, e10.number, e10.integer
safe_path, sha, read_json, csv_rows, jsonl_rows = e10.safe_path, e10.sha, e10.read_json, e10.csv_rows, e10.jsonl_rows
token, rows_by_unit, write_csv = e10.token, e10.rows_by_unit, e10.write_csv
close, finite_array = e10.close, e10.finite_array
e8_evidence, historical_parity, continuity_checks = e10.e8_evidence, e10.historical_parity, e10.continuity_checks
PLAN_SHA = "1a7053695a9dd781c6346dc083edaf9ea029ac805943b2472b55976657846a15"
INVENTORY_SHA256 = {
    "manifest.json": "f3e7673ab39a6b0448116df1d1a268bc884e1457a82aeb1ffd8745305078b0dd",
    "units.csv": "6939f2afd4492abc2f68b2d168366fd80ddc8b52b6b44102a853d30950a971e5",
    "inventory.py": "d8982f5fd9ab9a9da5cd85ac07ac8c8b7c68c0c62e674232774f844f999ed410"}
INPUT_SHA256 = {
    "processed/cpg_gene_map.parquet": "a00d1a8af1545f26ed413f69951a27f7175e97a8a322b6d92f52f149b8206a2c",
    "processed/string_gene_edges.parquet": "67d7b315667877c7fcd3a16e401018e11ab2d668051b1ac51548a64056292fbe",
    "external/string/manifest.json": "147f1a71e1bf9fd5570d7a4286019de30377a2a079c17cbea9f0ae910dc0c53b",
    "external/infinium/manifest.json": "b0638135a19598450627e15ddb6b65cd938a9b635bd3ddc1f1f9bd166b27b332"}
SOURCE_PINS = {
    "composition_ridge_ac.py": "e42b7c6e4f01c961c5d7336162dbeef8afaf30655e1e7452f1313289f345c189",
    "gene_graph.py": "7cc026e4ccab77cae5fd6d32bdce07a67178c05dcb6746c9f5578772793676d7",
    "bipartite_gates_ac.py": "b1f23e06d2d02440349bb1b9fce0576f4e902b1258268f04a55515eee06657ac",
    "config.py": "23ecb2aa9c1d57dcdb917de11f7dc55c6a81b87b39680cb24ebf948d0ff64bf7"}
FUNCTION_PINS = {
    "knowledge_graph": "261c71359ff25ab3b2eb61bd1a2b7106a9b158f116545bcab9fa34354595fa68",
    "rewire_bipartite_outside": "1b7aafa9650432115be6d726c18d326929a7c256e59c7445124c23f5d42fa3f4"}
HEADS = (("mlp_S_string_ridge_A", "additive"), ("mlp_S_string_ridge_products", "real"),
         ("mlp_S_string_ridge_products_rew0", "rew0"), ("mlp_S_string_ridge_products_rew1", "rew1"),
         ("mlp_S_string_ridge_endpoint_squares", "endpoint_squares"), ("mlp_S_string_ridge_within_s_products", "within_s"))
KINDS = tuple(kind for _, kind in HEADS)
EXTENSIONS = KINDS[1:]
SQUARE, REFERENCES = e10.SQUARE, e10.REFERENCES
ARMS = REFERENCES + tuple(name + "__sel_pooled" for name, _ in HEADS)
ARM_BY_KIND = {kind: name + "__sel_pooled" for name, kind in HEADS}
PRIMARY, BASELINE = ARM_BY_KIND["real"], e10.BASELINE
COMPARATORS = (BASELINE, ARM_BY_KIND["additive"], ARM_BY_KIND["rew0"], ARM_BY_KIND["rew1"], ARM_BY_KIND["endpoint_squares"], ARM_BY_KIND["within_s"])
RUN_FILES = e10.RUN_FILES
NOTE = ("Fixed STRING-product screen on reused overlapping development units; no causal or unique-information claim. "
        "Graph identities are matched to the pinned prior annotation inventory; pairing and cache checks are independently replayed. "
        "Unsaved fitting matrices prevent independent reconstruction of product transforms, correlations, data losses and solver gradients.")


def provenance(opts):
    """Require successful bound completion and immutable sources before reading predictions."""
    run = safe_path(opts.run)
    config, config_sha = read_json(run / "config.json")
    require(config.get("status") == "complete", "Run incomplete; predictions were not read")
    status, status_sha = read_json(opts.launcher_status, opts.launcher_status_sha256)
    require(status.get("state") == "completed" and status.get("returncode") == 0
            and status.get("timed_out") is False, "Launcher did not complete successfully")
    manifest, manifest_sha = read_json(opts.source_manifest, opts.source_manifest_sha256)
    require(sha(HERE / "PLAN.md") == PLAN_SHA, "E12 plan changed")
    sources = config.get("source_sha256")
    require(isinstance(sources, dict) and sources
            and config.get("script_sha256") == opts.expected_script_sha256
            and sources.get("string_graph_context_ac.py") == opts.expected_script_sha256
            and sources.get("graph_interaction_context_ac.py") == E8_RUNNER_SHA
            and "string_products_ac.py" in sources
            and sources.get("outside_pc_context_ac.py") == e8.E4_SHA
            and sources.get("selection_metric_ac.py") == e8.E2_SHA, "Frozen source lineage mismatch")
    for name, expected in SOURCE_PINS.items():
        require(sources.get(name) == expected, "Pinned numerical/graph source changed: " + name)
    for name, expected in sources.items():
        require(Path(name).name == name and name.endswith(".py") and re.fullmatch(r"[0-9a-f]{64}", expected), "Invalid source map")
        require(manifest.get("files", {}).get("src/" + name) == expected
                and sha(Path(opts.source_root) / name) == expected, "Dependency drift: " + name)
    require(sha(opts.launcher_source) == manifest["launcher_sha256"], "Launcher source drift")
    launched = [item for item in status.get("command", []) if item != "-u"]
    recorded = [item for item in shlex.split(config.get("command", "")) if item != "-u"]
    require(launched == recorded and len(launched) >= 2 and Path(launched[1]).name == "string_graph_context_ac.py",
            "Launcher/config command mismatch")
    require("--out-tag" in launched and launched[launched.index("--out-tag") + 1] == config.get("out_tag"), "Output tag mismatch")
    require(e8.utc(status["started_at"]) <= e8.utc(config["created_at"]) <= e8.utc(config["completed_at"])
            <= e8.utc(status["finished_at"]) <= e8.utc(status["deadline"]), "Invalid completion chronology")
    require(0 <= number(status["elapsed_seconds"], "elapsed") <= 3600
            and e8.utc(status["deadline"]) <= e8.utc("2026-11-09T08:58:46+00:00"), "Execution exceeds frozen time bounds")
    seeds, folds = ([0], [0]) if opts.scope == "smoke" else ([0, 1, 2], list(range(5)))
    count = len(seeds) * len(folds)
    require(config.get("seeds") == seeds and config.get("folds") == folds, "Wrong execution axes")
    require(config.get("arms") == list(ARMS) and config.get("output_arms") == list(ARMS), "Wrong arm declarations")
    require(config.get("completed_arm_units") == count * 12 and config.get("ridge_path_rows") == count * 115,
            "Incomplete arm/path completion markers")
    require(config.get("prediction_rows") == (9900 if opts.scope == "smoke" else 177588), "Wrong prediction count")
    for key, expected in (("plan_sha256", PLAN_SHA), ("e8_runner_sha256", E8_RUNNER_SHA), ("k", 2000),
                          ("blas_threads", 4), ("column_scale_floor", 1e-6), ("ridge_grid", list(e8.LAMBDAS)),
                          ("primary_arm", PRIMARY), ("primary_selector", "sel_pooled"), ("neural_trajectories_per_unit", 1),
                          ("string_min_score", 700), ("string_max_degree", 10), ("string_kinds", ["string"]),
                          ("within_pair_seed_base", 99000), ("feature_output_scale", 1.0),
                          ("rewire_seed_bases", [70000, 80000]),
                          ("swaps_per_edge", 10), ("minimum_accepted_swaps", 1), ("require_mutually_distinct_graphs", True),
                          ("ridge_path_rows_per_unit", 115), ("context_records_per_unit", 7), ("discovery_rows", count)):
        require(config.get(key) == expected, "Changed fixed recipe: " + key)
    dependencies = {name: value for name, value in sources.items() if name != "string_graph_context_ac.py"}
    require(config.get("dependencies_sha256") == e8.mapping_hash(dependencies), "Dependency digest mismatch")
    require(config.get("helper_sha256") == sources["string_products_ac.py"], "Helper digest differs")
    require(run.name == "string_graph_context" + config["out_tag"], "Run basename mismatch")
    require(isinstance(config.get("environment"), dict) and config["environment"], "Missing runtime environment")
    return config, {(str(s), str(f)) for s in seeds for f in folds}, {
        "config_sha256": config_sha, "launcher_status_sha256": status_sha,
        "source_manifest_sha256": manifest_sha, "source_sha256": sources,
        "launcher_sha256": manifest["launcher_sha256"], "plan_sha256": PLAN_SHA,
        "completed_before_prediction_read": True}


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
    """Apply exactly six fixed comparisons on all three seeds; never select from a smoke."""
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


def transform_values(arrays, prefix, width):
    """Check fitted scalar transforms and constant/floor flags without fitting a model."""
    values = {name: finite_array(arrays, prefix + "__" + name, (width,))
              for name in ("column_center", "column_raw_sd", "column_scale")}
    sd = values["column_raw_sd"]
    require((sd >= 0).all() and np.array_equal(values["column_scale"], np.maximum(sd, 1e-6)), "Changed transform scale floor")
    for name, expected in (("column_constant", sd == 0), ("column_floored", sd < 1e-6)):
        values[name] = finite_array(arrays, prefix + "__" + name, (width,), np.uint8)
        require(np.array_equal(values[name], expected), "Incorrect constant/floor flags")
    return values


def hierarchy(kind):
    """Return the fixed off, shared additive and optional joint primitive order."""
    require(kind in KINDS, "Unknown context kind")
    candidates = [("off", "off", 0)] + [("additive", "additive", i) for i in range(1, 10)]
    if kind != "additive":
        candidates += [("joint", kind, i) for i in range(1, 10)]
    return candidates


def input_evidence(opts, config):
    """Bind explicit local cached annotations and the prior inventory without rebuilding them."""
    inventory = safe_path(opts.inventory_dir)
    paths = {"reports/analysis/ac_string_products_20261108/PLAN.md": HERE / "PLAN.md"}
    expected = {next(iter(paths)): PLAN_SHA}
    for name, digest in {**SOURCE_PINS, "graph_interaction_context_ac.py": E8_RUNNER_SHA}.items():
        paths["src/" + name] = safe_path(Path(opts.source_root) / name)
        expected["src/" + name] = digest
    for name, digest in INVENTORY_SHA256.items():
        key = "reports/analysis/ac_string_feasibility_20261108/" + name
        paths[key], expected[key] = inventory / name, digest
    for relative, digest in INPUT_SHA256.items():
        root, name = relative.split("/", 1)
        paths[name] = safe_path(Path(opts.processed_root if root == "processed" else opts.external_root) / name)
        expected[name] = digest
    for name, path in paths.items():
        require(sha(path) == expected[name], "Frozen annotation/inventory input differs: " + name)
    recorded = config.get("annotation_provenance", {})
    require(recorded.get("input_sha256") == expected
            and recorded.get("function_sha256") == FUNCTION_PINS
            and recorded.get("inventory_manifest_sha256") == INVENTORY_SHA256["manifest.json"]
            and recorded.get("inventory_units_sha256") == INVENTORY_SHA256["units.csv"]
            and recorded.get("plan_sha256") == PLAN_SHA and recorded.get("cached_only") is True,
            "Recorded cached-reader provenance differs")
    require(set(recorded.get("input_paths", {})) == set(expected)
            and all(isinstance(value, str) and value for value in recorded["input_paths"].values()), "Missing recorded input paths")
    for function, source in (("knowledge_graph", "gene_graph.py"), ("rewire_bipartite_outside", "bipartite_gates_ac.py")):
        text = paths["src/" + source].read_text()
        nodes = [node for node in ast.parse(text).body if isinstance(node, ast.FunctionDef) and node.name == function]
        require(len(nodes) == 1 and hashlib.sha256(ast.get_source_segment(text, nodes[0]).encode()).hexdigest() == FUNCTION_PINS[function],
                "Frozen graph function segment differs")
    manifest, _ = read_json(inventory / "manifest.json", INVENTORY_SHA256["manifest.json"])
    require(manifest.get("exact_existing_functions") == FUNCTION_PINS
            and manifest.get("output_sha256", {}).get("units.csv") == INVENTORY_SHA256["units.csv"]
            and manifest.get("units") == manifest.get("both_fixed_rewires_feasible_units") == 15, "Invalid prior feasibility manifest")
    rows = csv_rows(inventory / "units.csv")
    indexed = rows_by_unit(rows)
    require(set(indexed) == {(str(s), str(f)) for s in range(3) for f in range(5)}, "Incomplete prior inventory axes")
    historical = manifest.get("input_sha256", {})
    for seed in range(3):
        for fold in range(5):
            name = f"unit_s{seed}_f{fold}.npz"
            matches = [value for path, value in historical.items() if Path(path).name == name]
            require(len(matches) == 1 and sha(Path(opts.e8_run) / "artifacts" / name) == matches[0], "Inventory historical archive drift")
    audit_matches = [value for path, value in historical.items() if path.endswith("ac_graph_interaction_20261108/full_audit/audit.json")]
    require(audit_matches == [E8_AUDIT_SHA], "Inventory historical audit identity differs")
    return {"paths": paths, "sha256": expected, "inventory": indexed, "provenance": recorded,
            "annotation_path": paths["cpg_gene_map.parquet"]}


def inventory_checks(arrays, graphs, support, seed, fold, inventory):
    """Match exact prior graph identities and independently replay fixed within-S sampling."""
    names, size = arrays["screen_cpgs"], len(arrays["screen_cpgs"])
    require(size == 2000 and (np.diff(support) > 0).all(), "Wrong panel or inherited support order")
    require(inventory["screen_cpgs_sha256"] == e8.array_hash(names)
            and inventory["support_sha256"] == e8.array_hash(support), "Inventory panel/support identity differs")
    graph_rows = {row["graph_kind"]: row for row in graphs}
    real = arrays["edges_real"]
    used = np.unique(real[:, 0])
    source = np.bincount(real[:, 0], minlength=size)
    target = np.bincount(real[:, 1], minlength=size)
    for key, value in (("n_panel", size), ("n_S", len(support)), ("n_O", size - len(support)),
                       ("outside_to_S_edges", len(real)), ("unique_outside_sources", len(used)),
                       ("active_anchors", int(np.count_nonzero(target[support]))),
                       ("isolated_anchors", int((target[support] == 0).sum())),
                       ("max_source_degree", int(source.max())), ("max_target_degree", int(target.max())),
                       ("additive_A_width", len(support) + len(used) + 1), ("one_product_per_edge_width", len(real)),
                       ("joint_A_plus_products_width", len(support) + len(used) + 1 + len(real))):
        require(integer(inventory[key], key) == value, "Prior inventory count differs: " + key)
    for key, value in (("edges_sha256", real), ("source_degree_sha256", source), ("target_degree_sha256", target)):
        require(inventory[key] == e8.array_hash(value), "Prior inventory graph identity differs: " + key)
    for kind in ("rew0", "rew1"):
        edges, row = arrays["edges_" + kind], graph_rows[kind]
        require(np.array_equal(edges, np.unique(edges, axis=0)) and e8.array_hash(edges) == inventory[kind + "_edges_sha256"],
                "Prior inventory canonical rewire identity differs")
        for key, field in (("seed", "rewire_seed"), ("attempted_swaps", "swaps_tried"), ("accepted_swaps", "swaps_accepted")):
            require(integer(inventory[kind + "_" + key], key) == integer(row[field], field), "Prior inventory rewire certificate differs")
        close(inventory[kind + "_real_overlap_fraction"], row["real_edge_overlap_frac"], "Prior real/control overlap differs", 1e-12)
    require(np.array_equal(real, np.unique(real, axis=0)), "Real edges are not canonical unique pairs")
    close(inventory["rewire_pair_overlap_fraction"], graph_rows["real"]["rew0_rew1_overlap_frac"], "Prior control/control overlap differs", 1e-12)
    require(np.array_equal(finite_array(arrays, "selected_outside_sources", (len(used),), np.int64), used), "U is not unique ordered graph sources")
    left, right = np.triu_indices(len(support), k=1)
    require(len(real) <= len(left), "Fixed within-S pair budget is infeasible")
    pair_seed = 99000 + 1000 * int(seed) + int(fold)
    chosen = np.sort(np.random.default_rng(pair_seed).choice(len(left), size=len(real), replace=False)).astype(np.int64)
    pairs = np.column_stack((support[left[chosen]], support[right[chosen]])).astype(np.int64)
    require(np.array_equal(finite_array(arrays, "within_s_selected_pair_indices", chosen.shape, np.int64), chosen)
            and np.array_equal(finite_array(arrays, "within_s_pairs", pairs.shape, np.int64), pairs), "Within-S fixed sampling differs")
    old_pairs = set(map(tuple, arrays["edges_raw_e8"].tolist()))
    overlap = len(set(map(tuple, real.tolist())) & old_pairs)
    require(integer(inventory["overlap_raw_E8_edges"], "raw overlap") == overlap
            and integer(inventory["raw_E8_edge_count"], "raw count") == len(old_pairs), "Inventory historical-graph overlap differs")
    close(inventory["fraction_STRING_edges_in_raw_E8"], overlap / len(real), "Inventory historical overlap fraction differs", 1e-12)
    return {"seed": seed, "fold": fold, "n_S": len(support), "n_U": len(used), "edge_count": len(real),
            "active_anchors": int(np.count_nonzero(target[support])), "isolated_anchors": int((target[support] == 0).sum()),
            "additive_width": len(support) + len(used) + 1, "joint_graph_width": len(support) + len(used) + 1 + len(real),
            "joint_endpoint_square_width": 2 * (len(support) + len(used)) + 1,
            "within_s_seed": pair_seed, "within_s_pair_width": len(pairs), "fraction_STRING_edges_in_raw_E8": overlap / len(real)}


def annotation_checks(arrays, pairs_by_kind, annotation):
    """Reconstruct saved gene/chromosome diagnostics from the pinned cached annotation rows."""
    aligned = annotation.reindex(arrays["screen_cpgs"])
    gene_sets = [set(value.split(";")) - {""} if isinstance(value, str) else set() for value in aligned.genes]
    import pandas as pd
    genes = np.asarray([";".join(sorted(value)) for value in gene_sets], dtype=str)
    chromosomes = np.asarray(["" if pd.isna(value) else str(value) for value in aligned.chrom], dtype=str)
    counts = np.asarray([len(value) for value in gene_sets], np.int64)
    multiple = (counts > 1).astype(np.uint8)
    for key, expected in (("annotation_genes", genes), ("annotation_chromosomes", chromosomes),
                          ("annotation_gene_count", counts), ("annotation_multi_gene", multiple)):
        require(arrays[key].dtype.kind == expected.dtype.kind and np.array_equal(arrays[key], expected), "Cached annotation identity differs: " + key)
    result = {}
    for kind, pairs in pairs_by_kind.items():
        shared = np.asarray([";".join(sorted(gene_sets[a] & gene_sets[b])) for a, b in pairs], dtype=str)
        defined = (chromosomes[pairs[:, 0]] != "") & (chromosomes[pairs[:, 1]] != "")
        cross = defined & (chromosomes[pairs[:, 0]] != chromosomes[pairs[:, 1]])
        for key, expected in (("shared_genes", shared), ("chromosome_defined", defined.astype(np.uint8)),
                              ("cross_chromosome", cross.astype(np.uint8)), ("source_multi_gene", multiple[pairs[:, 0]]),
                              ("target_multi_gene", multiple[pairs[:, 1]])):
            actual = arrays[kind + "__" + key]
            require(actual.dtype.kind == expected.dtype.kind and np.array_equal(actual, expected), "Pair annotation differs: " + kind + "/" + key)
        result[kind] = {"pairs_with_shared_gene": int(np.count_nonzero(shared != "")),
                        "pairs_with_multigene_endpoint": int(np.count_nonzero(multiple[pairs[:, 0]] | multiple[pairs[:, 1]])),
                        "cross_chromosome_pairs": int(cross.sum()), "undefined_chromosome_pairs": int((~defined).sum())}
    return result


def feature_checks(arrays, contexts, support):
    """Check unique shared endpoints, separate raw products and unscaled fitted transforms."""
    names, used = arrays["screen_cpgs"], arrays["selected_outside_sources"]
    endpoints = np.concatenate((support, used))
    require(len(set(endpoints.tolist())) == len(endpoints), "Shared S/U inputs repeat")
    require(np.array_equal(arrays["additive__feature_positions"], np.concatenate((endpoints, [-1])).astype(np.int64))
            and np.array_equal(arrays["additive__feature_ids"], np.concatenate((names[endpoints], ["__frozen_transformed_B__"]))),
            "Shared additive columns are not S,U,B exactly once")
    require(np.array_equal(arrays["endpoint_squares__feature_positions"], endpoints)
            and np.array_equal(arrays["endpoint_squares__feature_ids"], names[endpoints]), "Endpoint squares omit or repeat a CpG")
    for kind in ("real", "rew0", "rew1", "within_s"):
        pairs = arrays["within_s_pairs"] if kind == "within_s" else arrays["edges_" + kind]
        require(np.array_equal(arrays[kind + "__feature_pairs"], pairs), "Product columns do not follow canonical separate pairs: " + kind)
    widths = {"additive": len(endpoints) + 1, "endpoint_squares": len(endpoints), "square": len(support),
              **{kind: len(arrays["edges_real"]) for kind in ("real", "rew0", "rew1", "within_s")}}
    for kind in KINDS:
        width, context = widths[kind], contexts[kind]
        values = transform_values(arrays, kind, width)
        values["output_scale"] = finite_array(arrays, kind + "__output_scale", (1,))
        require(values["output_scale"][0] == number(context["output_scale"], "output scale") == 1.0, "An extra feature/penalty scaling was applied")
        require(context["transform_sha256"] == e8.mapping_hash({key: e8.array_hash(value) for key, value in values.items()})
                and re.fullmatch(r"[0-9a-f]{64}", context["fit_features_sha256"]), "Feature transform hash differs")
        require(context["context_kind"] == kind and context["projection"] == "none"
                and integer(context["source_dim"], "source width") == width
                and integer(context["constant_columns"], "constants") == int((values["column_raw_sd"] == 0).sum())
                and integer(context["floored_columns"], "floored") == int((values["column_raw_sd"] < 1e-6).sum()), "Feature transform counts/projection differ")
        require(integer(context["n_additive_features"], "A width") == widths["additive"]
                and integer(context["n_selected_outside_sources"], "U width") == len(used), "Shared context endpoint width differs")
        require(0 <= number(context["fit_score_max_abs_mean"], "fit mean") <= 1e-6, "Invalid fitting centering certificate")
    e8.transform_checks(arrays, contexts["square"], len(support))
    return widths


def correlation_checks(arrays, records, pairs_by_kind):
    """Recompute descriptive summaries from saved eligible correlations, not raw CpGs."""
    indexed = {row["pair_block"]: row for row in records}
    require(len(records) == len(indexed) == 4 and set(indexed) == set(pairs_by_kind), "Wrong correlation diagnostic coverage")
    result = {}
    for kind, pairs in pairs_by_kind.items():
        row = indexed[kind]
        mask = finite_array(arrays, kind + "__corr_defined", (len(pairs),), np.uint8)
        require(np.isin(mask, [0, 1]).all(), "Correlation eligibility mask is not binary")
        values = finite_array(arrays, kind + "__corr_values", (int(mask.sum()),))
        require((np.abs(values) <= 1 + 1e-12).all(), "Invalid Pearson correlation certificate")
        require(integer(row["n_pairs"], "pairs") == len(pairs)
                and integer(row["defined_pairs"], "defined pairs") == len(values)
                and integer(row["undefined_pairs"], "undefined pairs") == len(pairs) - len(values)
                and row["defined_sha256"] == e8.array_hash(mask) and row["values_sha256"] == e8.array_hash(values)
                and row["rows"] == "fitting only" and row["used_for_selection"] is False
                and row["quantile_method"] == "linear", "Correlation eligibility/provenance differs")
        keys = ("mean_abs_r", "min_abs_r", "q25_abs_r", "median_abs_r", "q75_abs_r", "max_abs_r")
        if len(values):
            absolute = np.abs(values)
            expected = [float(absolute.mean()), *np.quantile(absolute, [0, .25, .5, .75, 1], method="linear").tolist()]
            for key, value in zip(keys, expected):
                close(row[key], value, "Saved correlation summary differs: " + kind + "/" + key, 1e-12)
        else:
            require(all(row[key] is None for key in keys), "Undefined correlations received numeric summaries")
        result.update({kind + "_" + key: row[key] for key in ("defined_pairs", "undefined_pairs", *keys)})
    return result


def graph_metadata_checks(arrays, record, details, inputs, seed, fold):
    """Check full-graph extraction, annotation identities and recorded descriptive certificates."""
    inventory = inputs["inventory"][seed, fold]
    support, names = arrays["support_positions"], arrays["screen_cpgs"]
    full = finite_array(arrays, "full_string_edges", dtype=np.int64)
    require(full.ndim == 2 and full.shape[1] == 2 and len(full) > 0 and full.min() >= 0 and full.max() < len(names)
            and (full[:, 0] < full[:, 1]).all() and np.array_equal(full, np.unique(full, axis=0)), "Invalid full undirected STRING graph")
    degrees = np.bincount(full.ravel(), minlength=len(names)).astype(np.int64)
    require(np.array_equal(finite_array(arrays, "full_string_degree", (len(names),), np.int64), degrees)
            and integer(inventory["full_undirected_edges"], "full edge count") == len(full), "Full STRING graph degree/count differs")
    directed = np.concatenate((full, full[:, ::-1]))
    extracted = np.unique(directed[~np.isin(directed[:, 0], support) & np.isin(directed[:, 1], support)], axis=0)
    require(np.array_equal(extracted, arrays["edges_real"]), "Outside graph is not extracted from the saved full graph")
    for field, key in (("full_string_edges_sha256", "full_string_edges"), ("full_string_degree_sha256", "full_string_degree"),
                       ("within_s_pairs_sha256", "within_s_pairs"), ("within_s_selected_pair_indices_sha256", "within_s_selected_pair_indices"),
                       ("outside_sources_sha256", "selected_outside_sources")):
        require(record[field] == e8.array_hash(arrays[key]), "Graph diagnostic digest differs: " + field)
    require(np.array_equal(arrays["string_outside_sources"], arrays["selected_outside_sources"])
            and record["selected_outside_sources"] == arrays["selected_outside_sources"].tolist()
            and integer(record["n_U"], "outside inputs") == details["n_U"]
            and integer(record["within_s_seed"], "within seed") == details["within_s_seed"]
            and integer(record["within_s_candidate_pairs"], "within candidates") == len(support) * (len(support) - 1) // 2,
            "Outside/within pair metadata differs")
    require(record["inventory_identity_verified"] is True
            and record["inventory_manifest_sha256"] == INVENTORY_SHA256["manifest.json"]
            and record["inventory_units_sha256"] == INVENTORY_SHA256["units.csv"], "Per-unit inventory pin differs")
    for key in set(inventory) & set(record):
        before, current = inventory[key], record[key]
        if key in ("seed", "fold"):
            require(integer(before, key) == integer(current, key), "Inventory unit key differs")
        elif isinstance(current, bool):
            require(e8.boolean(before, key) == current, "Inventory invariant differs: " + key)
        elif isinstance(current, (int, float)):
            close(current, before, "Inventory numeric identity differs: " + key, 1e-12)
        elif isinstance(current, str):
            require(current == before, "Inventory identity differs: " + key)
    pairs = {kind: arrays["edges_" + kind] for kind in ("real", "rew0", "rew1")}
    pairs["within_s"] = arrays["within_s_pairs"]
    import pandas as pd
    annotation = inputs.get("annotation")
    if annotation is None:
        annotation = pd.read_parquet(inputs["annotation_path"], filters=[("cpg", "in", names.tolist())])
    require(annotation.index.is_unique and annotation.columns.is_unique and {"genes", "chrom"} <= set(annotation.columns), "Malformed pinned annotation table")
    summaries = annotation_checks(arrays, pairs, annotation)
    require(record["annotation_pair_summaries"] == summaries, "Annotation summary counts differ")
    gene_sets = [set(value.split(";")) - {""} for value in arrays["annotation_genes"]]
    close(record["annotated_frac"], sum(bool(value) for value in gene_sets) / len(names), "Annotated fraction differs", 1e-12)
    require(integer(record["n_genes"], "gene count") == len(set().union(*gene_sets)), "Mapped gene count differs")
    features = record["feature_diagnostics"]
    require(integer(features["additive_width"], "A width") == details["additive_width"]
            and number(features["product_output_scale"], "product scale") == 1.0, "Feature diagnostic scaling/width differs")
    expected_widths = {kind: len(support) + details["n_U"] if kind == "endpoint_squares" else details["edge_count"] for kind in EXTENSIONS}
    require(features["extension_widths"] == expected_widths
            and features["joint_widths"] == {kind: width + details["additive_width"] for kind, width in expected_widths.items()}, "Feature diagnostic dimensions differ")
    for short, long in (("fit", "fit"), ("val", "validation"), ("score", "scoring")):
        require(re.fullmatch(r"[0-9a-f]{64}", features["prepared_" + short + "_sha256"])
                and features["backbone_" + short + "_sha256"] == record["base_transformed_" + long + "_sha256"], "Feature/backbone provenance differs")
    details.update(correlation_checks(arrays, features["pair_correlations"], pairs))
    for kind, summary in summaries.items():
        details.update({kind + "_" + key: value for key, value in summary.items()})


def nested_path_checks(arrays, context, path, row, baseline, predictions, baseline_predictions, widths, member):
    """Replay first-minimum selection and the exact independently cached primitive paths."""
    kind = context["context_kind"]
    widths = {name: widths["additive"] + (0 if name == "additive" else widths[name]) for name in KINDS}
    expected = hierarchy(kind)
    width, count = widths[kind], len(expected)
    path = sorted(path, key=lambda r: integer(r["candidate_index"], "candidate index"))
    require([integer(r["candidate_index"], "candidate index") for r in path] == list(range(count)), "Incomplete hierarchical path")
    coefficients = finite_array(arrays, kind + "__coefficient_path", (count, width))
    selected_beta = finite_array(arrays, kind + "__selected_coefficients", (width,))
    ages = finite_array(arrays, "validation_age", (len(member["validation_rows"]),))
    off = finite_array(arrays, "validation_base_age", ages.shape)
    cached = finite_array(arrays, kind + "__validation_prediction_path", (count, len(ages)))
    require(np.count_nonzero(coefficients[0]) == 0 and np.array_equal(cached[0], off), "Original-off hierarchy differs")
    for i, (_, primitive, source) in enumerate(expected[1:], 1):
        primitive_width = widths[primitive]
        primitive_coefficients = finite_array(arrays, "primitive_" + primitive + "__coefficient_path", (10, primitive_width))
        primitive_predictions = finite_array(arrays, "primitive_" + primitive + "__validation_prediction_path", (10, len(ages)))
        require(np.count_nonzero(primitive_coefficients[0]) == 0 and np.array_equal(primitive_predictions[0], off), "Primitive off differs from frozen MLP")
        require(np.array_equal(coefficients[i, :primitive_width], primitive_coefficients[source])
                and np.count_nonzero(coefficients[i, primitive_width:]) == 0
                and np.array_equal(cached[i], primitive_predictions[source]), "Hierarchical candidate does not exactly reuse cached primitive")
    losses = np.abs(cached - ages).mean(axis=1)
    selected = int(np.argmin(losses))
    require([e8.boolean(r["selected"], "selected") for r in path] == [i == selected for i in range(count)], "Hierarchy does not select first pooled validation minimum")
    require(integer(context["selected_candidate_index"], "context choice") == integer(row["ridge_candidate_index"], "unit choice") == selected
            and np.array_equal(selected_beta, coefficients[selected]), "Selected hierarchical coefficients differ")
    for key, value in (("coefficient_path_sha256", coefficients), ("selected_coefficients_sha256", selected_beta), ("validation_prediction_path_sha256", cached)):
        require(context[key] == e8.array_hash(value), "Hierarchical path hash mismatch")
    nfit = len(member["fit_rows"])
    wa = widths["additive"]
    we = width - wa
    for i, (item, (family, primitive, source)) in enumerate(zip(path, expected)):
        penalty = e8.LAMBDAS[source]
        primitive_width = widths["additive"] if not i else widths[primitive]
        mode = "off" if not i else "primal" if primitive_width <= nfit else "dual"
        candidate_name = "off" if not i else ("" if kind == "additive" else family + "_") + f"ridge_{penalty:g}"
        require(item["candidate"] == candidate_name
                and item["solver_mode"] == mode
                and integer(item["solver_dimension"], "solver dimension") == min(nfit, primitive_width)
                and integer(item["primitive_design_width"], "primitive width") == primitive_width
                and integer(item["design_width"], "containing design width") == width
                and integer(item["selected_fitted_parameters"], "candidate fitted width") == (0 if not i else primitive_width),
                "Wrong candidate name, solver rule or fitted width")
        if i:
            require(number(item["gram_min_eigenvalue"], "minimum eigenvalue") + min(e8.LAMBDAS[1:]) > 0
                    and number(item["gram_max_eigenvalue"], "maximum eigenvalue") >= number(item["gram_min_eigenvalue"], "minimum eigenvalue"),
                    "Nonpositive penalized eigenvalue or invalid spectral bounds")
        require(item["candidate_family"] == family and item["primitive_kind"] == primitive
                and integer(item["source_candidate_index"], "primitive source index") == source
                and item["stationarity_space"] == ("none" if not i else family), "Candidate family/grid/fitted subspace differs")
        require(integer(item["n_additive_features"], "additive width") == wa
                and integer(item["n_extension_features"], "extension width") == we, "Candidate containing-design widths differ")
        close(item["val_mae_pooled"], losses[i], "Cached validation MAE differs", 1e-12)
        if i == 0:
            require(item["ridge_lambda"] in (None, "") and item["stationarity_max_abs"] in (None, "")
                    and item["stationarity_relative_l2"] in (None, ""), "Off mislabeled as fitted stationary solution")
        else:
            require(number(item["ridge_lambda"], "lambda") == penalty
                    and 0 <= number(item["stationarity_relative_l2"], "stationarity") <= 1e-7
                    and number(item["stationarity_max_abs"], "stationarity maximum") >= 0, "Invalid solver certificate")
        norm = float(np.linalg.norm(coefficients[i]))
        close(item["coefficient_l2"], norm, "Coefficient norm differs")
        cost = 0 if penalty is None else penalty * float(np.square(coefficients[i]).sum()) / 2
        close(item["fit_penalty"], cost, "Ridge penalty differs from scaled-design coefficient penalty")
        data_loss = number(item["fit_data_loss"], "fitting data loss")
        require(data_loss >= 0, "Negative fitting loss")
        close(item["fit_objective"], data_loss + cost, "Fitting objective decomposition differs")
        for field in ("fit_correction_rms", "val_correction_rms"):
            require(number(item[field], field) >= 0, "Negative correction RMS")
        for field in ("gram_min_eigenvalue", "gram_max_eigenvalue", "residual_fit_mean"):
            number(item[field], field)
    close(losses[0], baseline["val_mae_pooled"], "Off validation differs from original MLP", 1e-12)
    chosen = path[selected]
    family, primitive, source = expected[selected]
    for field in ("candidate_family", "primitive_kind", "stationarity_space"):
        require(row[field] == chosen[field], "Selected family/fitted subspace differs")
    require(row["solver_mode"] == chosen["solver_mode"], "Selected solver mode differs")
    for field in ("solver_dimension", "primitive_design_width"):
        require(integer(row[field], field) == integer(chosen[field], field), "Selected solver dimension differs")
    require(integer(row["source_candidate_index"], "source index") == source
            and e8.boolean(row["correction_enabled"], "enabled") == (selected != 0)
            and integer(row["selected_fitted_parameters"], "fitted parameters") == (0 if not selected else widths[primitive]), "Selected fitted capacity differs")
    for field in ("val_mae_pooled", "fit_data_loss", "fit_penalty", "fit_objective", "coefficient_l2", "fit_correction_rms", "val_correction_rms"):
        close(row[field], chosen[field], "Selected path/unit arithmetic differs: " + field, 1e-12)
    close(row["val_mae"], losses[selected], "Validation alias differs", 1e-12)
    require(row["ridge_lambda"] in (None, "") if not selected else number(row["ridge_lambda"], "selected lambda") == e8.LAMBDAS[source], "Selected lambda differs")
    for field in ("stationarity_max_abs", "stationarity_relative_l2"):
        require(row[field] in (None, "") if not selected else number(row[field], field) == number(chosen[field], field), "Selected stationarity differs")
    grouped = {}
    for cohort, error in zip(member["validation_cohorts"], np.abs(cached[selected] - ages)):
        grouped.setdefault(cohort, []).append(float(error))
    close(row["val_mae_cohort"], statistics.fmean(statistics.fmean(v) for v in grouped.values()), "Selected validation cohort MAE differs")
    close(row["val_prediction_change_mae_years"], float(np.abs(cached[selected] - off).mean()), "Validation prediction change differs")
    changes = [abs(predictions[key] - baseline_predictions[key]) for key in baseline_predictions]
    close(row["score_prediction_change_mae_years"], statistics.fmean(changes), "Score prediction change differs")
    close(row["score_prediction_change_max_abs_years"], max(changes), "Maximum score prediction change differs")
    require(number(row["score_correction_rms"], "score correction") >= 0, "Negative score correction RMS")
    if not selected:
        require(predictions == baseline_predictions and all(number(row[key], key) == 0 for key in
                ("fit_correction_rms", "val_correction_rms", "score_correction_rms", "val_prediction_change_mae_years")), "Off output changes the original MLP")
    return {"selected_index": selected, "candidate_family": family, "primitive_kind": primitive, "source_index": source,
            "recorded_stationarity_max": max(number(item["stationarity_relative_l2"], "stationarity") for item in path[1:])}


def artifact_checks(run, members, graphs, contexts, paths, discovery, units, predictions, axes, inputs, config):
    """Audit every bound numeric archive, selection record and final prediction identity."""
    mi, gi, ci, di = (rows_by_unit(members), rows_by_unit(graphs, ("graph_kind",)),
                      rows_by_unit(contexts, ("context_kind",)), rows_by_unit(discovery))
    ui = rows_by_unit(units, ("arm",))
    require(set(mi) == set(di) == axes
            and set(gi) == {(s, f, k) for s, f in axes for k in ("real", "rew0", "rew1")}
            and set(ci) == {(s, f, k) for s, f in axes for k in (*KINDS, "square")}
            and set(ui) == {(s, f, arm) for s, f in axes for arm in ARMS}, "Incomplete artifact metadata axes")
    require(len(paths) == len(axes) * 115, "Wrong total path coverage")
    bindings, graph_report, discovery_report, corrections = {}, [], [], []
    for seed, fold in sorted(axes):
        member, record = mi[seed, fold], di[seed, fold]
        gs = [gi[seed, fold, kind] for kind in ("real", "rew0", "rew1")]
        cs = {kind: ci[seed, fold, kind] for kind in (*KINDS, "square")}
        rows = [ui[seed, fold, arm] for arm in ARMS]
        pred = [r for r in predictions if (token(r["seed"]), token(r["fold"])) == (seed, fold)]
        unit_paths = [r for r in paths if (token(r["seed"]), token(r["fold"])) == (seed, fold)]
        require(len(unit_paths) == 115 and {r["arm"] for r in unit_paths} == {SQUARE, *ARM_BY_KIND.values()}, "Wrong unit path coverage")
        relative = f"artifacts/unit_s{seed}_f{fold}.npz"
        path = safe_path(Path(run) / relative)
        actual, size = sha(path), path.stat().st_size
        for bound in (member, record, *gs, *cs.values(), *rows):
            require(bound["artifact_path"] == relative and bound["artifact_sha256"] == actual
                    and integer(bound["artifact_bytes"], "artifact bytes") == size, "Artifact binding mismatch")
        with np.load(path, allow_pickle=False) as archive:
            require(len(archive.files) == len(set(archive.files)), "Duplicate NPZ field")
            arrays = {name: archive[name] for name in archive.files}
        require(all(v.dtype.kind in "iufUS" and (v.dtype.kind not in "iuf" or np.isfinite(v).all())
                    for v in arrays.values()), "Unsafe or nonfinite saved array")
        support = e8.membership_checks(arrays, member, rows, pred)
        graph_report.extend(e8.graph_checks(arrays, gs, support, seed, fold))
        details = inventory_checks(arrays, gs, support, seed, fold, inputs["inventory"][seed, fold])
        graph_metadata_checks(arrays, record, details, inputs, seed, fold)
        discovery_report.append(details)
        widths = feature_checks(arrays, cs, support)
        for key in ("fit_rows_sha256", "validation_rows_sha256", "scoring_rows_sha256", "screen_sha256",
                    "cpg_sha256_S", "cpg_sha256_O", "target_mean", "target_sd", "backbone_sha256", "base_best_epoch"):
            require(record[key] == member[key], "Discovery/member provenance differs: " + key)
        require(record["annotation_provenance"] == config["annotation_provenance"], "Per-unit cached input provenance differs")
        for field in ("prepared_fit_sha256", "prepared_validation_sha256", "prepared_scoring_sha256", "target_fit_sha256",
                      "target_validation_sha256", "normalized_fitting_residual_sha256", "base_transformed_fit_sha256",
                      "base_transformed_validation_sha256", "base_transformed_scoring_sha256"):
            require(re.fullmatch(r"[0-9a-f]{64}", record[field]), "Missing prepared/backbone identity: " + field)
        baseline = ui[seed, fold, BASELINE]
        pred_index = {arm: {r["SampleID"]: number(r["pred"], "prediction") for r in pred if r["arm"] == arm} for arm in ARMS}
        old_square_path = [r for r in unit_paths if r["arm"] == SQUARE]
        require(all(r["context_kind"] == "square" for r in old_square_path), "Legacy square context differs")
        e8.ridge_checks(arrays, cs["square"], old_square_path, ui[seed, fold, SQUARE], baseline,
                        pred_index[SQUARE], pred_index[BASELINE], len(support))
        used, n_additive = arrays["selected_outside_sources"], widths["additive"]
        u_hash = hashlib.sha256("\n".join(arrays["screen_cpgs"][used]).encode()).hexdigest()[:16]
        require(record["cpg_sha256_U"] == u_hash, "Discovery U digest differs")
        outcomes, by_kind = {}, {}
        for name, kind in HEADS:
            arm = name + "__sel_pooled"
            row, context = ui[seed, fold, arm], cs[kind]
            block_path = sorted([r for r in unit_paths if r["arm"] == arm], key=lambda r: integer(r["candidate_index"], "candidate"))
            require(all(r["context_kind"] == kind for r in block_path), "Path context mismatch")
            by_kind[kind] = block_path
            result = nested_path_checks(arrays, context, block_path, row, baseline, pred_index[arm], pred_index[BASELINE], widths, member)
            outcomes[kind] = result
            for field in ("context_kind", "projection", "transform_sha256", "fit_features_sha256",
                          "coefficient_path_sha256", "selected_coefficients_sha256", "validation_prediction_path_sha256"):
                require(row[field] == context[field], "Unit/context identity differs: " + field)
            for field in ("source_dim", "output_scale", "constant_columns", "floored_columns"):
                require(number(row[field], field) == number(context[field], field), "Unit/context transform diagnostic differs: " + field)
            extension = 0 if kind == "additive" else widths[kind]
            total = n_additive + extension
            for field, expected in (("n_additive_features", n_additive), ("n_extension_features", extension),
                                    ("n_inputs", total), ("n_correction_features", total),
                                    ("n_U", len(used)), ("n_predictor_cpgs", len(support) + len(used)),
                                    ("trainable_backbone_params", 0), ("q", 0)):
                require(integer(row[field], field) == expected, "Selected head capacity mismatch: " + field)
            require(integer(row["n_params"], "parameter count") == integer(row["backbone_n_params"], "backbone parameters") + total
                    and integer(row["backbone_n_params"], "backbone parameters") == integer(baseline["n_params"], "baseline parameters"), "Frozen backbone capacity differs")
            require(row["backbone_sha256"] == member["backbone_sha256"] and row["cpg_sha256_U"] == u_hash
                    and row["additive_transform_sha256"] == cs["additive"]["transform_sha256"]
                    and integer(row["base_best_epoch"], "best epoch") == integer(baseline["best_epoch"], "baseline best epoch")
                    and integer(row["base_epochs_run"], "epochs") == integer(baseline["epochs_run"], "baseline epochs"), "Head backbone/shared context identity differs")
            graph_kind = {"real": "real", "rew0": "rew0", "rew1": "rew1"}.get(kind, "none")
            require(row["graph_kind"] == graph_kind and row["edges_sha256"] == ("none" if graph_kind == "none" else e8.array_hash(arrays["edges_" + graph_kind])), "Head graph binding differs")
            corrections.append({"seed": seed, "fold": fold, "arm": arm, "n_additive_features": n_additive,
                                "n_extension_features": extension, **result,
                                "score_prediction_change_mae_years": number(row["score_prediction_change_mae_years"], "change")})
        for kind in KINDS[1:]:
            # Restricted A certificates must be the cached A fit, not merely plausible numbers.
            for current, common in zip(by_kind[kind][:10], by_kind["additive"]):
                for field in ("ridge_lambda", "fit_data_loss", "fit_penalty", "fit_objective", "stationarity_max_abs", "stationarity_relative_l2",
                              "val_mae_pooled", "coefficient_l2", "fit_correction_rms", "val_correction_rms", "gram_min_eigenvalue", "gram_max_eigenvalue", "residual_fit_mean", "solver_mode", "solver_dimension", "primitive_design_width"):
                    require(current[field] == common[field], "Common candidate certificate was not reused exactly")
            if outcomes[kind]["candidate_family"] == "additive":
                require(outcomes[kind]["source_index"] == outcomes["additive"]["selected_index"]
                        and pred_index[ARM_BY_KIND[kind]] == pred_index[ARM_BY_KIND["additive"]], "A fallback differs from standalone A output")
        bindings[relative] = actual
    return {"artifacts": bindings, "graph_diagnostics": graph_report, "discovery_diagnostics": discovery_report,
            "corrections": corrections, "limits": {
                "exact_inventory_graph_hashes_and_deterministic_within_pairs_verified": True,
                "pair_annotations_independently_reconstructed_from_pinned_cache": True,
                "fitting_product_transforms_correlations_and_solver_gradients_independently_reconstructed": False,
                "reason": "Prepared fitting CpGs/backbone/residuals are not saved; numerical feature/correlation/solver quantities remain recorded certificates."}}


def execute(opts):
    """Audit only successfully completed, independently bound current and historical files."""
    auditor_hash = sha(__file__)
    output, run = safe_path(opts.output_dir), safe_path(opts.run)
    require(not output.exists() and output != run and run not in output.parents, "Audit output must be a new path outside the run")
    config, axes, evidence = provenance(opts)
    inputs = input_evidence(opts, config)
    e4_manifest, previous_audit = e8.reference_evidence(opts), e8_evidence(opts)
    hashes = {name: sha(run / name) for name in RUN_FILES}
    require(hashes["config.json"] == evidence["config_sha256"], "Config changed after completion gate")
    tables = tuple(csv_rows(run / name) for name in ("predictions.csv.gz", "units.csv", "summary.csv"))
    metrics, recomputed, _ = e8.audit_metrics(config, tables)
    require(metrics["valid"] and len(tables[0]) == config["prediction_rows"], "Incomplete metrics or prediction coverage")
    members, graphs, contexts, discovery = (jsonl_rows(run / name) for name in ("memberships.jsonl", "graphs.jsonl", "contexts.jsonl", "discovery.jsonl"))
    paths = csv_rows(run / "ridge_path.csv")
    require(len(paths) == config["ridge_path_rows"], "Path completion marker differs")
    saved = artifact_checks(run, members, graphs, contexts, paths, discovery, tables[1], tables[0], axes, inputs, config)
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
        require(sha(Path(opts.e4_run) / name) == expected, "E4 reference changed during audit")
    for name, expected in evidence["source_sha256"].items():
        require(sha(Path(opts.source_root) / name) == expected, "Source changed during audit")
    require(sha(opts.launcher_status) == evidence["launcher_status_sha256"] and sha(opts.source_manifest) == evidence["source_manifest_sha256"]
            and sha(opts.e8_audit) == E8_AUDIT_SHA and sha(E8_AUDITOR) == E8_AUDITOR_SHA, "Provenance changed during audit")
    result = {"valid": True, "scope": opts.scope, "run": str(run), "note": NOTE,
              "arm_units": len(tables[1]), "prediction_rows": len(tables[0]), "ridge_path_rows": len(paths),
              "input_sha256": {**hashes, **saved["artifacts"]}, "provenance": evidence,
              "auditor_sha256": auditor_hash, "inherited_E10_auditor_sha256": E10_AUDITOR_SHA, "inherited_auditor_sha256": E8_AUDITOR_SHA,
              "historical_E8_audit_sha256": E8_AUDIT_SHA, "metrics": metrics, "E4_references": e4_parity,
              "E8_references": parity, "continuity": continuity, "artifact_limits": saved["limits"],
              "fixed_screen_evaluated": opts.scope == "full",
              "annotation_inventory_sha256": inputs["sha256"],
              "audited_input_paths": {name: str(path) for name, path in inputs["paths"].items()},
              "execution_budget_limit": "Individual launcher duration checked; cumulative smoke/full/retry cap remains launcher responsibility."}
    for name, path in inputs["paths"].items():
        require(sha(path) == inputs["sha256"][name], "Annotation/inventory changed during audit")
    require(sha(__file__) == auditor_hash and sha(E10_AUDITOR) == E10_AUDITOR_SHA, "Auditor source changed during audit")
    output.mkdir(parents=True)
    (output / "audit.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for name, rows in (("recomputed_units.csv", recomputed), ("paired_effects.csv", effects), ("paired_unit_differences.csv", differences),
                       ("cohort_contributions.csv", contributions), ("graph_diagnostics.csv", saved["graph_diagnostics"]),
                       ("discovery_diagnostics.csv", saved["discovery_diagnostics"]), ("correction_engagement.csv", saved["corrections"]),
                       ("decision_screen.csv", decisions),
                       ("cohort_residual_accounting.csv", residual_accounting(tables[0]) if opts.scope == "full" else [])):
        if rows:
            write_csv(output / name, rows)
    print(json.dumps({"valid": True, "arm_units": len(tables[1]), "prediction_rows": len(tables[0]), "ridge_path_rows": len(paths), "output_dir": str(output)}))
    return result


def main(argv=None):
    """Accept explicit provenance pins and create only a new audit output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--scope", choices=("smoke", "full"), default="full")
    for name in ("launcher-status", "source-manifest", "source-root", "launcher-source", "e4-run", "e4-manifest", "e4-audit", "e8-run", "e8-audit", "output-dir", "processed-root", "external-root", "inventory-dir"):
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
