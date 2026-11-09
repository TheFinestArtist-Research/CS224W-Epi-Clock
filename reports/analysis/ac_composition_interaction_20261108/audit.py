#!/usr/bin/env python3
"""Independently audit completed E11 artifacts; no model imports or model fitting."""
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
_spec = importlib.util.spec_from_file_location("e11_frozen_e10_audit", E10_AUDITOR)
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
PLAN_SHA = "83d7daafd8d7e0c978b9dc55ee8406dbe9082f78d65c9eb610031258729afd01"
INPUT_SHA256 = {"cell_composition_train.parquet": "880696649a5e60ca420161fa09b82879302291db8a9eb77df748d01930d680d4",
                "train_common_samples.tsv": "295abe1506e8f10dc76aa3e99f8489a1350a1372dc73d8c8a161d6fd53ae7e83"}
SAMPLE_ORDER_SHA = "a966b357922535f55c42f03554dd1053d005990145016fbcfd7b2cf87bf0cc0c"
FRACTION_COLUMNS = tuple("reinius__" + value for value in
                         ("neutrophil", "nk_cell", "b_cell", "cd4_t_cell", "cd8_t_cell", "monocyte"))
QUALITY_COLUMNS = ("reinius__raw_sum", "reinius__rmse", "reinius__intercept_fit_offset",
                   "sample__median_beta", "sample__frac_beta_gt_0.8")
KINDS = ("A0", "Ac", "Afull", "cell_products", "cell_perm0", "cell_perm1", "pc_products")
EXTENSIONS = KINDS[3:]
HEADS = tuple(("mlp_S_context_ridge_" + kind, kind) for kind in KINDS)
SQUARE = e10.SQUARE
REFERENCES = e10.REFERENCES
ARMS = REFERENCES + tuple(name + "__sel_pooled" for name, _ in HEADS)
ARM_BY_KIND = {kind: name + "__sel_pooled" for name, kind in HEADS}
PRIMARY, BASELINE = ARM_BY_KIND["cell_products"], e10.BASELINE
COMPARATORS = (BASELINE, ARM_BY_KIND["Afull"], ARM_BY_KIND["cell_perm0"], ARM_BY_KIND["cell_perm1"], ARM_BY_KIND["pc_products"])
SECONDARIES = ((ARM_BY_KIND["Ac"], ARM_BY_KIND["A0"], "additive_composition"),
               (ARM_BY_KIND["Afull"], ARM_BY_KIND["Ac"], "additive_quality"))
RUN_FILES = tuple(name for name in e8.RUN_FILES if name != "graphs.jsonl") + ("composition.jsonl",)
NOTE = ("Fixed estimated-composition/context prediction screen on reused overlapping development units. "
        "Saved fitting-transform/PCA/solver certificates are not independent reconstruction from unsaved CpG matrices. "
        "No causal composition, cell-specific clock, technical-only correction or untouched-test claim.")


def provenance(opts):
    """Require successful bound completion and immutable sources before reading predictions."""
    run = safe_path(opts.run)
    config, config_sha = read_json(run / "config.json")
    require(config.get("status") == "complete", "Run incomplete; predictions were not read")
    status, status_sha = read_json(opts.launcher_status, opts.launcher_status_sha256)
    require(status.get("state") == "completed" and status.get("returncode") == 0
            and status.get("timed_out") is False, "Launcher did not complete successfully")
    manifest, manifest_sha = read_json(opts.source_manifest, opts.source_manifest_sha256)
    require(sha(HERE / "PLAN.md") == PLAN_SHA, "E11 plan changed")
    sources = config.get("source_sha256")
    require(isinstance(sources, dict) and sources
            and config.get("script_sha256") == opts.expected_script_sha256
            and sources.get("composition_interaction_ac.py") == opts.expected_script_sha256
            and sources.get("graph_interaction_context_ac.py") == E8_RUNNER_SHA
            and "composition_ridge_ac.py" in sources
            and sources.get("outside_pc_context_ac.py") == e8.E4_SHA
            and sources.get("selection_metric_ac.py") == e8.E2_SHA, "Frozen source lineage mismatch")
    for name, expected in sources.items():
        require(Path(name).name == name and name.endswith(".py") and re.fullmatch(r"[0-9a-f]{64}", expected), "Invalid source map")
        require(manifest.get("files", {}).get("src/" + name) == expected
                and sha(Path(opts.source_root) / name) == expected, "Dependency drift: " + name)
    require(sha(opts.launcher_source) == manifest["launcher_sha256"], "Launcher source drift")
    launched = [item for item in status.get("command", []) if item != "-u"]
    recorded = [item for item in shlex.split(config.get("command", "")) if item != "-u"]
    require(launched == recorded and len(launched) >= 2 and Path(launched[1]).name == "composition_interaction_ac.py",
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
    require(config.get("completed_arm_units") == count * 13 and config.get("ridge_path_rows") == count * 215,
            "Incomplete arm/path completion markers")
    require(config.get("prediction_rows") == (10725 if opts.scope == "smoke" else 192387), "Wrong prediction count")
    for key, expected in (("plan_sha256", PLAN_SHA), ("e8_runner_sha256", E8_RUNNER_SHA), ("k", 2000),
                          ("blas_threads", 4), ("column_scale_floor", 1e-6), ("ridge_grid", list(e8.LAMBDAS)),
                          ("primary_arm", PRIMARY), ("primary_selector", "sel_pooled"), ("neural_trajectories_per_unit", 1),
                          ("fraction_columns", list(FRACTION_COLUMNS)), ("quality_columns", list(QUALITY_COLUMNS)),
                          ("fraction_sum_tolerance", 1e-6), ("fraction_renormalization", False), ("context_imputation", False),
                          ("product_scale", 1 / np.sqrt(5)), ("permutation_seed_bases", [101000, 102000]),
                          ("pc_components", 5), ("pc_relative_rank_threshold", 1e-10),
                          ("ridge_path_rows_per_unit", 215), ("context_records_per_unit", 8), ("composition_rows", count),
                          ("context_input_sha256", INPUT_SHA256), ("context_sample_ids_sha256", SAMPLE_ORDER_SHA)):
        require(config.get(key) == expected, "Changed fixed recipe: " + key)
    dependencies = {name: value for name, value in sources.items() if name != "composition_interaction_ac.py"}
    require(config.get("dependencies_sha256") == e8.mapping_hash(dependencies), "Dependency digest mismatch")
    require(config.get("helper_sha256") == sources["composition_ridge_ac.py"], "Helper digest differs")
    require(run.name == "composition_interaction" + config["out_tag"], "Run basename mismatch")
    require(sources.get("cell_composition.py") == "d3dc44f85277a070fb0f02edeaf0b0c4cd5bc644f1bc56dc5b930d8a34b98ad4", "Context derivation source drift")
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
    families = {(PRIMARY, arm): "primary" for arm in ARMS if arm != PRIMARY}
    families.update({(candidate, reference): family for candidate, reference, family in SECONDARIES})
    expected = {(candidate, reference, metric) for candidate, reference in families for metric in ("score_mae", "score_mae_cohort")}
    require(len(saved) == len(reported) and set(saved) == expected, "Wrong paired comparison coverage")
    effects, differences = [], []
    seeds = sorted({unit[0] for unit in units})
    for candidate, reference, metric in sorted(expected):
        row = saved[candidate, reference, metric]
        require(row["family"] == families[candidate, reference], "Descriptive comparison family differs")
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
            differences.append({"candidate": candidate, "reference": reference, "family": families[candidate, reference], "metric": metric, "seed": unit[0], "fold": unit[1], "difference": difference})
        for seed in (None, *seeds):
            subset = [d for unit, d in zip(units, deltas) if seed is None or unit[0] == seed]
            mean = statistics.fmean(subset)
            if seed is not None:
                close(row[f"seed_{seed}_mean_diff"], mean, "Seed mean mismatch", 1e-7)
            effects.append({"candidate": candidate, "reference": reference, "family": families[candidate, reference], "metric": metric, "scope": "all" if seed is None else "fold_seed",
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
    comparisons = [(PRIMARY, reference, "primary") for reference in ARMS if reference != PRIMARY]
    comparisons.extend(SECONDARIES)
    for candidate, reference, family in comparisons:
        for unit, labels in sorted(cohorts.items()):
            for label in sorted(labels):
                delta = means[*unit, candidate, label] - means[*unit, reference, label]
                contribution = delta / len(labels)
                output.append({"candidate": candidate, "reference": reference, "family": family, "seed": unit[0], "fold": unit[1], "cohort": label,
                               "n_samples": len(errors[*unit, candidate, label]), "n_unit_cohorts": len(labels),
                               "paired_cohort_mae_difference": delta, "unit_cohort_mae_contribution": contribution,
                               "overall_mean_unit_contribution": contribution / len(cohorts), "seed_mean_unit_contribution": contribution / seed_counts[unit[0]]})
    return output



def aligned_context(table, sample_ids):
    """Independently align all eleven stored columns without modifying their values."""
    ids = np.asarray(sample_ids, dtype=str)
    require(len(ids) == len(set(ids)) and all(ids) and table.index.is_unique and table.columns.is_unique,
            "Duplicate or missing context/sample identity")
    require(not table.index.hasnans and set(map(str, table.index)) == set(ids), "Context/source sample sets differ")
    require(set(FRACTION_COLUMNS + QUALITY_COLUMNS) <= set(table.columns), "Missing fixed context field")
    # Label selection is deliberate: same length or positional matching does not establish alignment.
    values = table.loc[ids, list(FRACTION_COLUMNS + QUALITY_COLUMNS)].to_numpy(dtype=np.float64)
    require(values.shape == (len(ids), 11) and np.isfinite(values).all(), "Invalid context values")
    fractions, quality = values[:, :6].copy(), values[:, 6:].copy()
    require(((fractions >= 0) & (fractions <= 1)).all()
            and np.max(np.abs(fractions.sum(axis=1) - 1)) <= 1e-6, "Stored fractions violate simplex tolerance")
    return ids, fractions, quality


def input_evidence(opts, config):
    """Hash and read only the two exact pinned context inputs after the completion gate."""
    import pandas as pd
    import pyarrow.parquet as pq
    paths = {"cell_composition_train.parquet": safe_path(opts.context_input),
             "train_common_samples.tsv": safe_path(opts.samples_input)}
    for name, path in paths.items():
        require(sha(path) == INPUT_SHA256[name], "Frozen source input drift: " + name)
    schema = pq.read_schema(paths["cell_composition_train.parquet"])
    require(len(schema.names) == len(set(schema.names)), "Duplicate stored parquet fields")
    samples = pd.read_csv(paths["train_common_samples.tsv"], sep="\t", usecols=["SampleID"], dtype=str)
    require(not samples["SampleID"].isna().any(), "Missing source SampleID")
    table = pd.read_parquet(paths["cell_composition_train.parquet"], columns=list(FRACTION_COLUMNS + QUALITY_COLUMNS))
    ids, fractions, quality = aligned_context(table, samples["SampleID"].to_numpy())
    require(len(ids) == 7418 and e8.ordered_hash(ids) == SAMPLE_ORDER_SHA, "Full sample order differs from fixed digest")
    require(config["context_fractions_sha256"] == e8.array_hash(fractions)
            and config["context_quality_sha256"] == e8.array_hash(quality), "Aligned input array digests differ")
    for name, path in paths.items():
        require(sha(path) == INPUT_SHA256[name], "Input changed while reading: " + name)
    return {"ids": ids, "fractions": fractions, "quality": quality, "paths": paths}


def helmert():
    """Construct the specified fixed six-by-five contrast orientation independently."""
    result = np.zeros((6, 5), np.float64)
    for k in range(1, 6):
        result[:k, k - 1] = 1 / math.sqrt(k * (k + 1))
        result[k, k - 1] = -k / math.sqrt(k * (k + 1))
    return result


def permutation_map(global_rows, cohorts, rng):
    """Replay one role of an uninterrupted RNG stream in lexical cohort/global-row order."""
    global_rows, cohorts = np.asarray(global_rows), np.asarray(cohorts)
    mapping = np.arange(len(global_rows), dtype=np.int64)
    for cohort in sorted(set(cohorts.tolist())):
        destination = np.flatnonzero(cohorts == cohort)
        destination = destination[np.argsort(global_rows[destination], kind="stable")]
        mapping[destination] = rng.permutation(destination)
    return mapping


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
    """Audit only successfully completed, independently bound current and historical files."""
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
    members, contexts, composition = (jsonl_rows(run / name) for name in ("memberships.jsonl", "contexts.jsonl", "composition.jsonl"))
    paths = csv_rows(run / "ridge_path.csv")
    require(len(paths) == config["ridge_path_rows"], "Path completion marker differs")
    saved = artifact_checks(run, members, contexts, paths, composition, tables[1], tables[0], axes, inputs, config)
    historical = tuple(csv_rows(Path(opts.e8_run) / name) for name in ("predictions.csv.gz", "units.csv", "summary.csv"))
    e4_tables = tuple(csv_rows(Path(opts.e4_run) / name) for name in ("predictions.csv.gz", "units.csv", "summary.csv"))
    e4_parity, parity = e8.extended_parity(tables, e4_tables), historical_parity(tables, historical)
    continuity = continuity_checks(run, opts.e8_run, members, jsonl_rows(Path(opts.e8_run) / "memberships.jsonl"), composition,
                                   paths, csv_rows(Path(opts.e8_run) / "ridge_path.csv"), axes)
    effects, differences = paired_checks(recomputed, csv_rows(run / "paired.csv"))
    contributions, decisions = cohort_contributions(tables[0]), decision_screen(effects, opts.scope)
    for effect in effects:
        if effect["scope"] == "all" and effect["metric"] == "score_mae_cohort":
            total = math.fsum(r["overall_mean_unit_contribution"] for r in contributions if r["candidate"] == effect["candidate"] and r["reference"] == effect["reference"])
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
              "auditor_sha256": sha(__file__), "inherited_auditor_sha256": E8_AUDITOR_SHA,
              "historical_E8_audit_sha256": E8_AUDIT_SHA, "metrics": metrics, "E4_references": e4_parity,
              "E8_references": parity, "continuity": continuity, "artifact_limits": saved["limits"],
              "fixed_screen_evaluated": opts.scope == "full", "input_context_files_sha256": INPUT_SHA256,
              "inherited_E10_auditor_sha256": E10_AUDITOR_SHA}
    for name, path in inputs["paths"].items():
        require(sha(path) == INPUT_SHA256[name], "Context source changed during audit")
    require(sha(E10_AUDITOR) == E10_AUDITOR_SHA, "Inherited E10 auditor changed")
    output.mkdir(parents=True)
    (output / "audit.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for name, rows in (("recomputed_units.csv", recomputed), ("paired_effects.csv", effects), ("paired_unit_differences.csv", differences),
                       ("cohort_contributions.csv", contributions), ("composition_diagnostics.csv", saved["composition_diagnostics"]), ("correction_engagement.csv", saved["corrections"]),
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
    for name in ("launcher-status", "source-manifest", "source-root", "launcher-source", "e4-run", "e4-manifest", "e4-audit", "e8-run", "e8-audit", "output-dir", "context-input", "samples-input"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("launcher-status-sha256", "source-manifest-sha256", "expected-script-sha256"):
        parser.add_argument("--" + name, required=True)
    try:
        execute(parser.parse_args(argv))
    except (AuditError, OSError, ValueError, KeyError, TypeError, csv.Error) as error:
        print(json.dumps({"valid": False, "error": str(error)}), file=sys.stderr)
        return 2
    return 0



def hierarchy(kind):
    """Specify every allowed cached primitive and its fixed nested candidate order."""
    primitives = list(KINDS[:min(KINDS.index(kind) + 1, 3)])
    if kind in EXTENSIONS:
        primitives.append(kind)
    result = [("off", "off", 0)]
    for primitive in primitives:
        family = "joint" if primitive in EXTENSIONS else primitive
        result.extend((family, primitive, source) for source in range(1, 10))
    return result


def widths_for(support_size):
    """Return actual fitted-design widths, including all untruncated products."""
    return {"A0": support_size + 1, "Ac": support_size + 6, "Afull": support_size + 11,
            **{kind: 6 * support_size + 11 for kind in EXTENSIONS}}


def context_checks(arrays, record, contexts, member, support, seed, fold, inputs, config):
    """Replay context alignment and permutations; check saved shared transforms and PCA."""
    ns = len(support)
    widths = widths_for(ns)
    require(np.array_equal(arrays["context_sample_ids"], inputs["ids"])
            and arrays["context_sample_ids"].dtype.kind == "U", "Full context SampleID order mismatch")
    require(np.array_equal(arrays["fraction_column_names"], FRACTION_COLUMNS)
            and np.array_equal(arrays["quality_column_names"], QUALITY_COLUMNS), "Context column order changed")
    require(record["context_input_sha256"] == INPUT_SHA256
            and record["sample_ids_sha256"] == config["context_sample_ids_sha256"] == e8.ordered_hash(inputs["ids"])
            and record["all_fractions_sha256"] == config["context_fractions_sha256"] == e8.array_hash(inputs["fractions"])
            and record["all_quality_sha256"] == config["context_quality_sha256"] == e8.array_hash(inputs["quality"]), "Per-unit source input binding differs")
    H = finite_array(arrays, "helmert_matrix", (6, 5))
    require(np.array_equal(H, helmert()) and np.allclose(H.T @ H, np.eye(5), atol=1e-15, rtol=0)
            and np.allclose(H.sum(axis=0), 0, atol=1e-15, rtol=0), "Changed Helmert basis")
    roles = {}
    for role, member_role in (("fit", "fit"), ("val", "validation"), ("score", "scoring")):
        rows = np.asarray(member[member_role + "_rows"], np.int64)
        ids = np.asarray(member[member_role + "_sample_ids"], str)
        groups = np.asarray(member[member_role + "_cohorts"], str)
        require((rows < len(inputs["ids"])).all() and np.array_equal(ids, inputs["ids"][rows]), "Context rows do not map to inherited sample IDs")
        prefix = "context_" + role + "__"
        require(np.array_equal(finite_array(arrays, prefix + "global_rows", rows.shape, np.int64), rows)
                and np.array_equal(arrays[prefix + "cohorts"], groups), "Context role/cohort membership changed")
        fractions = finite_array(arrays, prefix + "fractions", (len(rows), 6))
        quality = finite_array(arrays, prefix + "quality", (len(rows), 5))
        require(np.array_equal(fractions, inputs["fractions"][rows]) and np.array_equal(quality, inputs["quality"][rows]),
                "Saved context is not exactly the aligned raw source values")
        roles[role] = (rows, groups, fractions, quality, fractions @ H)
    center = finite_array(arrays, "contrast_fit_center", (5,))
    fitting_contrasts = roles["fit"][4]
    expected_constant = np.all(fitting_contrasts == fitting_contrasts[0], axis=0)
    expected_center = fitting_contrasts.mean(axis=0)
    expected_center[expected_constant] = fitting_contrasts[0, expected_constant]
    require(np.allclose(center, expected_center, rtol=1e-13, atol=1e-15), "Contrast centering is not fitting-only")
    constant = finite_array(arrays, "contrast_fit_constant", (5,), np.uint8)
    require(np.array_equal(constant, expected_constant), "Constant contrast flags differ")
    for role, values in roles.items():
        expected = values[4] - center
        require(np.allclose(finite_array(arrays, "context_" + role + "__centered_contrasts", expected.shape), expected,
                            rtol=1e-13, atol=1e-15), "Product contrasts differ from original fitting-centered context")
    transforms = transform_values(arrays, "additive_full", widths["Afull"])
    raw_context = np.concatenate((roles["fit"][4], roles["fit"][3]), axis=1)
    # Repeated finite values have their exact repeated mean and zero mathematical SD.
    # Summation roundoff in np.mean/np.std must not turn those columns into varying inputs.
    expected_constant = np.all(raw_context == raw_context[0], axis=0)
    expected_center, expected_sd = raw_context.mean(axis=0), raw_context.std(axis=0, ddof=0)
    expected_center[expected_constant] = raw_context[0, expected_constant]
    expected_sd[expected_constant] = 0.0
    require(np.allclose(transforms["column_center"][-10:], expected_center, rtol=1e-12, atol=1e-14)
            and np.allclose(transforms["column_raw_sd"][-10:], expected_sd, rtol=1e-12, atol=1e-14)
            and np.array_equal(transforms["column_constant"][-10:], expected_constant),
            "Additive context transforms were not fit on fitting rows")
    require(np.array_equal(finite_array(arrays, "additive_full__output_scale", (1,)), [1.0]), "Additive output scale changed")
    for kind in KINDS:
        width = widths[kind] if kind not in EXTENSIONS else 5 * ns
        values = transform_values(arrays, kind, width)
        scale = finite_array(arrays, kind + "__output_scale", (1,))
        require(np.array_equal(scale, [1 / np.sqrt(5) if kind in EXTENSIONS else 1.0]), "Wrong product scale or duplicated relative penalty")
        values["output_scale"] = scale
        if kind not in EXTENSIONS:
            for key, value in values.items():
                expected = np.array([1.0]) if key == "output_scale" else transforms[key][:width]
                require(np.array_equal(value, expected), "Additive prefix transform was refit or changed")
        context = contexts[kind]
        require(context["context_kind"] == kind and context["projection"] == "none"
                and number(context["output_scale"], "context output scale") == float(scale[0])
                and integer(context["source_dim"], "source width") == width
                and context["transform_sha256"] == e8.mapping_hash({key: e8.array_hash(value) for key, value in values.items()}),
                "Context transform binding differs")
        require(integer(context["constant_columns"], "constant count") == int(values["column_constant"].sum())
                and integer(context["floored_columns"], "floor count") == int(values["column_floored"].sum()), "Context transform counts differ")
        require(re.fullmatch(r"[0-9a-f]{64}", context["fit_features_sha256"])
                and number(context["fit_score_max_abs_mean"], "fitting mean") >= 0, "Invalid saved feature certificate")
    diagnostics = []
    for permutation, base in enumerate((101000, 102000)):
        rng = np.random.default_rng(base + 1000 * int(seed) + int(fold))
        for role, (rows, groups, fractions, _, _) in roles.items():
            local = permutation_map(rows, groups, rng)
            prefix = f"permutation_{permutation}_{role}__"
            moved = rows[local] != rows
            changed = np.any(fractions[local] != fractions, axis=1)
            for key, expected, dtype in (("source_local", local, np.int64), ("destination_global", rows, np.int64),
                                         ("source_global", rows[local], np.int64), ("moved", moved, np.uint8), ("vector_changed", changed, np.uint8)):
                require(np.array_equal(finite_array(arrays, prefix + key, expected.shape, dtype), expected), "Whole-vector permutation mapping/count differs")
            expected = fractions[local] @ H - center
            require(np.allclose(finite_array(arrays, f"cell_perm{permutation}_{role}__centered_contrasts", expected.shape), expected,
                                rtol=1e-13, atol=1e-15), "Permuted products do not use whole fraction vectors and original fitting center")
            diagnostics.append({"seed": seed, "fold": fold, "permutation": permutation, "role": role,
                                "n_rows": len(rows), "n_cohorts": len(set(groups)), "moved_indices": int(moved.sum()),
                                "changed_vectors": int(changed.sum()), "singleton_cohorts": sum(np.count_nonzero(groups == g) == 1 for g in set(groups))})
    require(np.array_equal(arrays["context_support_positions"], support)
            and np.array_equal(arrays["product_anchor_positions"], np.repeat(support, 5))
            and np.array_equal(arrays["product_component_indices"], np.tile(np.arange(5, dtype=np.int64), ns)), "Product feature ordering differs")
    require(record["prefix_widths"] == {kind: widths[kind] for kind in KINDS[:3]}
            and integer(record["product_width"], "product width") == 5 * ns
            and integer(record["joint_width"], "joint width") == widths["cell_products"]
            and number(record["product_output_scale"], "product output scale") == 1 / np.sqrt(5)
            and integer(record["effective_product_penalty_ratio"], "relative product penalty") == 5
            and integer(record["constant_fitting_contrasts"], "constant contrasts") == int(constant.sum())
            and record["helmert_sha256"] == e8.array_hash(H)
            and record["contrast_fit_center_sha256"] == e8.array_hash(center), "Composition feature diagnostics differ")
    expected_groups = []
    for repeat, base in enumerate((101000, 102000)):
        for role, (rows, groups, _, _, _) in roles.items():
            prefix = f"permutation_{repeat}_{role}__"
            moved, changed = arrays[prefix + "moved"], arrays[prefix + "vector_changed"]
            for label in sorted(set(groups)):
                eligible = groups == label
                expected_groups.append({"repeat": repeat, "permutation_seed": base + 1000 * int(seed) + int(fold),
                                        "role": role, "cohort": str(label), "n_rows": int(eligible.sum()),
                                        "moved_indices": int(moved[eligible].sum()), "fixed_indices": int(eligible.sum() - moved[eligible].sum()),
                                        "changed_vectors": int(changed[eligible].sum())})
    require(record["permutation_groups"] == expected_groups
            and record["permutation_seeds"] == [base + 1000 * int(seed) + int(fold) for base in (101000, 102000)], "Permutation group counts or seeds differ")
    nfit = len(roles["fit"][0])
    finite_array(arrays, "pca_center", (ns,))
    loadings = finite_array(arrays, "pca_loadings", (ns, 5))
    singular = finite_array(arrays, "pca_singular_values", (min(nfit, ns),))
    pivots = finite_array(arrays, "pca_sign_pivots", (5,), np.int64)
    signs = finite_array(arrays, "pca_applied_signs", (5,))
    require(min(nfit, ns) >= 5 and (singular >= 0).all() and (np.diff(singular) <= 0).all()
            and singular[4] > 1e-10 * singular[0] and np.isin(signs, [-1.0, 1.0]).all(), "Fixed PCA rank/sign rule failed")
    require(np.array_equal(pivots, np.argmax(np.abs(loadings), axis=0)) and (loadings[pivots, np.arange(5)] > 0).all()
            and np.allclose(loadings.T @ loadings, np.eye(5), rtol=0, atol=1e-10), "PCA loading orientation/orthogonality differs")
    for role in roles:
        scores = finite_array(arrays, "pca_scores_" + role, (len(roles[role][0]), 5))
        if role == "fit":
            require(np.allclose(scores.mean(axis=0), 0, atol=1e-9, rtol=0)
                    and np.allclose(scores.T @ scores, np.diag(singular[:5] ** 2), rtol=1e-8, atol=1e-8), "Fitting PCA score certificates differ")
    require(integer(record["pca_components"], "PCA components") == 5
            and number(record["pca_rank_tolerance"], "PCA rank tolerance") == 1e-10
            and record["pca_center_sha256"] == e8.array_hash(arrays["pca_center"])
            and record["pca_loadings_sha256"] == e8.array_hash(loadings), "PCA metadata binding differs")
    close(record["pca_fifth_to_first_singular_ratio"], singular[4] / singular[0], "PCA rank ratio differs", 1e-12)
    close(record["pca_orthogonality_max_abs"], np.abs(loadings.T @ loadings - np.eye(5)).max(), "PCA orthogonality certificate differs", 1e-12)
    close(record["pca_fit_max_abs_score_mean"], np.abs(arrays["pca_scores_fit"].mean(axis=0)).max(), "PCA fitting mean certificate differs", 1e-12)
    return widths, diagnostics


def nested_path_checks(arrays, context, path, row, baseline, predictions, baseline_predictions, widths, member):
    """Replay first-minimum selection and the exact independently cached primitive paths."""
    kind = context["context_kind"]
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
    wa = widths["Afull"] if kind in EXTENSIONS else width
    we = width - wa
    for i, (item, (family, primitive, source)) in enumerate(zip(path, expected)):
        penalty = e8.LAMBDAS[source]
        primitive_width = widths["A0"] if not i else widths[primitive]
        mode = "off" if not i else "primal" if primitive_width <= nfit else "dual"
        require(item["candidate"] == ("off" if not i else primitive + f"_ridge_{penalty:g}")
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
                and item["stationarity_space"] == ("none" if not i else primitive), "Candidate family/grid/fitted subspace differs")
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


def artifact_checks(run, members, contexts, paths, composition, units, predictions, axes, inputs, config):
    """Check bound unit archives, unchanged references and all hierarchical corrections."""
    mi, ci, di = rows_by_unit(members), rows_by_unit(contexts, ("context_kind",)), rows_by_unit(composition)
    ui = rows_by_unit(units, ("arm",))
    require(set(mi) == set(di) == axes and set(ci) == {(s, f, kind) for s, f in axes for kind in (*KINDS, "square")}
            and set(ui) == {(s, f, arm) for s, f in axes for arm in ARMS}, "Incomplete artifact axes")
    require(len(paths) == len(axes) * 215, "Wrong total hierarchical path coverage")
    bindings, diagnostic_rows, corrections = {}, [], []
    certificate_fields = ("ridge_lambda", "fit_data_loss", "fit_penalty", "fit_objective", "stationarity_max_abs", "stationarity_relative_l2",
                          "val_mae_pooled", "coefficient_l2", "fit_correction_rms", "val_correction_rms", "gram_min_eigenvalue", "gram_max_eigenvalue", "residual_fit_mean", "solver_mode", "solver_dimension", "primitive_design_width")
    for seed, fold in sorted(axes):
        member, record = mi[seed, fold], di[seed, fold]
        cs = {kind: ci[seed, fold, kind] for kind in (*KINDS, "square")}
        rows = [ui[seed, fold, arm] for arm in ARMS]
        pred = [row for row in predictions if (token(row["seed"]), token(row["fold"])) == (seed, fold)]
        unit_paths = [row for row in paths if (token(row["seed"]), token(row["fold"])) == (seed, fold)]
        require(len(unit_paths) == 215 and {r["arm"] for r in unit_paths} == {SQUARE, *ARM_BY_KIND.values()}, "Unit path coverage differs")
        relative = f"artifacts/unit_s{seed}_f{fold}.npz"
        path = safe_path(Path(run) / relative)
        actual, size = sha(path), path.stat().st_size
        for bound in (member, record, *cs.values(), *rows):
            require(bound["artifact_path"] == relative and bound["artifact_sha256"] == actual
                    and integer(bound["artifact_bytes"], "artifact bytes") == size, "Artifact binding differs")
        with np.load(path, allow_pickle=False) as archive:
            require(len(archive.files) == len(set(archive.files)), "Duplicate archive field")
            arrays = {name: archive[name] for name in archive.files}
        require(all(v.dtype.kind in "iufUS" and (v.dtype.kind not in "iuf" or np.isfinite(v).all()) for v in arrays.values()), "Unsafe or nonfinite saved array")
        support = e8.membership_checks(arrays, member, rows, pred)
        widths, details = context_checks(arrays, record, cs, member, support, seed, fold, inputs, config)
        diagnostic_rows.extend(details)
        for key in ("fit_rows_sha256", "validation_rows_sha256", "scoring_rows_sha256", "screen_sha256", "cpg_sha256_S", "cpg_sha256_O",
                    "target_mean", "target_sd", "backbone_sha256", "base_best_epoch"):
            require(record[key] == member[key], "Composition/member identity differs: " + key)
        for role, long_role in (("fit", "fit"), ("val", "validation"), ("score", "scoring")):
            # Helper prepared arrays are float64 copies; runner hashes preserve the original tensor dtype.
            require(re.fullmatch(r"[0-9a-f]{64}", record["prepared_" + role + "_sha256"])
                    and re.fullmatch(r"[0-9a-f]{64}", record["prepared_" + long_role + "_sha256"])
                    and record["backbone_" + role + "_sha256"] == record["base_transformed_" + long_role + "_sha256"], "Helper/runner input identity certificates differ")
        for key in ("normalized_fitting_residual_sha256", "target_fit_sha256", "target_validation_sha256"):
            require(re.fullmatch(r"[0-9a-f]{64}", record[key]), "Missing target/residual identity")
        baseline = ui[seed, fold, BASELINE]
        pred_index = {arm: {r["SampleID"]: number(r["pred"], "prediction") for r in pred if r["arm"] == arm} for arm in ARMS}
        square_path = [row for row in unit_paths if row["arm"] == SQUARE]
        require(all(row["context_kind"] == "square" for row in square_path), "Legacy square context changed")
        e8.transform_checks(arrays, cs["square"], len(support))
        e8.ridge_checks(arrays, cs["square"], square_path, ui[seed, fold, SQUARE], baseline, pred_index[SQUARE], pred_index[BASELINE], len(support))
        outcomes, cached_certificates, cached_outputs = {}, {}, {}
        for kind in KINDS:
            arm = ARM_BY_KIND[kind]
            row, context = ui[seed, fold, arm], cs[kind]
            block_path = sorted([r for r in unit_paths if r["arm"] == arm], key=lambda r: integer(r["candidate_index"], "candidate"))
            require(all(r["context_kind"] == kind for r in block_path), "Path context differs")
            result = nested_path_checks(arrays, context, block_path, row, baseline, pred_index[arm], pred_index[BASELINE], widths, member)
            outcomes[kind] = result
            for field in ("context_kind", "source_dim", "projection", "output_scale", "constant_columns", "floored_columns",
                          "transform_sha256", "fit_features_sha256", "coefficient_path_sha256", "selected_coefficients_sha256", "validation_prediction_path_sha256"):
                if field in ("source_dim", "output_scale", "constant_columns", "floored_columns"):
                    require(number(row[field], field) == number(context[field], field), "Unit/context numeric alias differs: " + field)
                else:
                    require(row[field] == context[field], "Unit/context metadata alias differs: " + field)
            total = widths[kind]
            additive = widths["Afull"] if kind in EXTENSIONS else total
            for field, expected in (("n_additive_features", additive), ("n_extension_features", total - additive), ("n_inputs", total),
                                    ("n_correction_features", total), ("trainable_backbone_params", 0), ("q", 0)):
                require(integer(row[field], field) == expected, "Head capacity differs: " + field)
            require(integer(row["n_params"], "total parameters") == integer(baseline["n_params"], "backbone parameters") + total
                    and integer(row["backbone_n_params"], "backbone parameters") == integer(baseline["n_params"], "backbone parameters"), "Frozen backbone size differs")
            require(row["backbone_sha256"] == member["backbone_sha256"] and row["graph_kind"] == row["edges_sha256"] == "none"
                    and integer(row["base_best_epoch"], "best epoch") == integer(baseline["best_epoch"], "baseline epoch")
                    and integer(row["base_epochs_run"], "epochs") == integer(baseline["epochs_run"], "baseline epochs"), "Head backbone/graph identity differs")
            for candidate in block_path:
                cache_key = candidate["primitive_kind"], integer(candidate["source_candidate_index"], "source index")
                certificate = {field: candidate[field] for field in certificate_fields}
                if cache_key in cached_certificates:
                    require(certificate == cached_certificates[cache_key], "Hierarchical fallback certificate was recomputed or changed")
                else:
                    cached_certificates[cache_key] = certificate
            cache_key = result["primitive_kind"], result["source_index"]
            if cache_key in cached_outputs:
                require(pred_index[arm] == cached_outputs[cache_key], "Same selected primitive changes scoring predictions across outputs")
            else:
                cached_outputs[cache_key] = pred_index[arm]
            corrections.append({"seed": seed, "fold": fold, "arm": arm, "n_additive_features": additive,
                                "n_extension_features": total - additive, **result,
                                "score_prediction_change_mae_years": number(row["score_prediction_change_mae_years"], "prediction change")})
        for kind, outcome in outcomes.items():
            primitive = outcome["primitive_kind"]
            if primitive in KINDS[:3] and primitive != kind:
                require(outcomes[primitive]["primitive_kind"] == primitive and outcomes[primitive]["source_index"] == outcome["source_index"]
                        and pred_index[ARM_BY_KIND[kind]] == pred_index[ARM_BY_KIND[primitive]], "Simpler-output selected fallback differs")
        bindings[relative] = actual
    return {"artifacts": bindings, "composition_diagnostics": diagnostic_rows, "corrections": corrections,
            "limits": {"raw_context_values_independently_compared_to_pinned_inputs": True,
                       "contrast_center_and_permutation_mappings_independently_reconstructed": True,
                       "fitting_PCA_projection_product_transforms_or_solver_stationarity_independently_reconstructed": False,
                       "reason": "Prepared CpG/backbone fitting matrices are not saved; PCA, product transforms and solver stationarity remain recorded certificates."}}


if __name__ == "__main__":
    raise SystemExit(main())
