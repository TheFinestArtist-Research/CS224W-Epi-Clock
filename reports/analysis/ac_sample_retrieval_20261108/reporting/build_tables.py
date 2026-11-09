"""Report only a successfully audited, complete E14 run; never fit or select anew.

Use the repository's .venv/bin/python and an explicit completed full-audit SHA256.
Every declared run input is hash-checked before any prediction table is parsed.
Outputs are deterministic; existing files are accepted only when byte-identical.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd


PLAN_SHA256 = "b35d68385e76f005744de4943d75639f4a992e0c8073f05e1655005466a9ae8f"
AUDITOR_SHA256 = "b72e0c07530db9281b47cb8ed3f81505812d0b321c7866f23be9214c463d3768"
RUNNER_SHA256 = "2e4fcb141a04819845d3ea8f5bdf8ab070820c92865ed270e83146173a84c6fa"
HELPER_SHA256 = "3fcb31102246d81feca19ba278422ff17c24d681f44d644cd4ac3cf16bbfcf9a"
PARENT_AUDIT_SHA256 = "e503f7c9bfff0d2c08e4264a91ce349228060d998a7d83113f4749cad32420a8"
BASELINE = "mlp_S__sel_pooled"
HEADS = (
    ("mlp_S_knn32_target__sel_pooled", "target"),
    ("mlp_S_knn32_mlp_pred__sel_pooled", "mlp_pred"),
    ("mlp_S_knn32_scalar_b_target__sel_pooled", "scalar_b_target"),
    ("mlp_S_knn32_cohort_mean_target__sel_pooled", "cohort_mean_target"),
    ("mlp_S_knn32_target_perm0__sel_pooled", "perm0"),
    ("mlp_S_knn32_target_perm1__sel_pooled", "perm1"),
    ("mlp_S_global_target_mean__sel_pooled", "global_target_mean"),
)
ARMS = (
    "enet__sel_pooled_mse", "enet__sel_pooled_mae", "enet__sel_cohort_mae",
    BASELINE, "mlp_S__sel_cohort", "mlp_S_ridge_square__sel_pooled",
) + tuple(arm for arm, _ in HEADS)
PRIMARY = HEADS[0][0]
COMPARATORS = (BASELINE,) + tuple(arm for arm, _ in HEADS[1:])
ALPHAS = (0., .02, .05, .10, .15, .20, .30, .50, 1.)
SCALES = ("score_mae_cohort", "score_mae")
RESIDUAL_FIELDS = ("mae", "mean_centered_mae", "remainder", "absolute_cohort_mean_residual")
NEIGHBOR_METRICS = (
    "mean_max_fitting_cohort_share", "mean_effective_fitting_cohorts",
    "mean_represented_fitting_cohorts", "mean_selected_squared_distance",
    "mean_boundary_squared_distance", "boundary_tie_fraction",
    "crossing_boundary_tie_fraction", "mean_boundary_tie_total",
)
MESSAGE_METRICS = ("mean_target_minus_MLP_message_transformed", "rms_target_minus_MLP_message_transformed")


def require(condition: bool, message: str) -> None:
    """Fail closed on missing, changed or inconsistent completed evidence."""
    if not condition:
        raise ValueError(message)


def safe_path(path: Path) -> Path:
    """Reject lexical escapes, closed components and symlinks before resolving."""
    path = Path(path).absolute()
    require(".." not in path.parts, "Parent traversal is not permitted")
    require(not {part.lower() for part in path.parts} & {"agent", "third_party", "runs_with_test_metrics"},
            "Closed path is not permitted")
    require(all(not part.is_symlink() for part in (path, *path.parents)), "Symlinked path is not permitted")
    return path


def sha256(path: Path) -> str:
    """Hash an explicitly named regular file without modifying it."""
    path = safe_path(path)
    require(path.is_file(), "Missing regular file: " + str(path))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def put(path: Path, raw: bytes) -> None:
    """Write a new file, accepting an existing output only when identical."""
    path = safe_path(path)
    if path.exists():
        require(path.is_file() and path.read_bytes() == raw, "Refusing different existing output: " + str(path))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(raw)


def bound_full_run(report: Path, expected_audit_sha256: str):
    """Bind full completion and all 25 input files before parsing performance."""
    report = safe_path(report)
    require(bool(re.fullmatch(r"[0-9a-f]{64}", expected_audit_sha256)), "An explicit full-audit SHA256 is required")
    audit_path = report / "full_audit/audit.json"
    require(sha256(audit_path) == expected_audit_sha256, "Full-audit SHA256 differs")
    audit = json.loads(audit_path.read_text())
    require(audit.get("valid") is True and audit.get("scope") == "full"
            and audit.get("fixed_screen_evaluated") is True, "A valid completed full audit is required")
    require((audit.get("arm_units"), audit.get("prediction_rows"), audit.get("ridge_path_rows"),
             audit.get("alpha_path_rows")) == (195, 192387, 150, 945), "Audit is not the declared full E14 run")
    for key in ("metrics", "E4_references", "E8_references", "continuity"):
        require(audit.get(key, {}).get("valid") is True, "Incomplete audit component: " + key)
    provenance = audit.get("provenance", {})
    require(provenance.get("completed_before_prediction_read") is True, "Missing completion/source gate")
    require(sha256(report / "PLAN.md") == PLAN_SHA256 and provenance.get("plan_sha256") == PLAN_SHA256,
            "Reviewed plan identity differs")
    require(sha256(report / "audit.py") == AUDITOR_SHA256 == audit.get("auditor_sha256"), "Reviewed auditor identity differs")
    require(provenance.get("source_sha256", {}).get("sample_retrieval_context_ac.py") == RUNNER_SHA256
            and provenance["source_sha256"].get("sample_retrieval_ac.py") == HELPER_SHA256,
            "Reviewed runner/helper identities differ")
    require(audit.get("E13_parent_audit_sha256") == PARENT_AUDIT_SHA256, "Completed parent audit identity differs")
    run = safe_path(Path(audit["run"]))
    require(run.parent == report.parents[2] / "results" and run.name.startswith("sample_retrieval_context_ac_")
            and "smoke" not in run.name.lower(), "Audit does not name a permitted full E14 result folder")
    expected_files = {"config.json", "units.csv", "predictions.csv.gz", "summary.csv", "paired.csv",
                      "memberships.jsonl", "contexts.jsonl", "discovery.jsonl", "ridge_path.csv", "alpha_path.csv"}
    expected_files.update(f"artifacts/unit_s{seed}_f{fold}.npz" for seed in range(3) for fold in range(5))
    hashes = audit.get("input_sha256")
    require(isinstance(hashes, dict) and set(hashes) == expected_files, "Incomplete full-run input bindings")
    # In particular, no prediction CSV, unit metric, discovery record or NPZ is
    # parsed until every full-run file has matched the successful audit.
    for name, digest in hashes.items():
        require(bool(re.fullmatch(r"[0-9a-f]{64}", digest)) and sha256(run / name) == digest,
                "Audited input changed: " + name)
    config = json.loads((run / "config.json").read_text())
    require(config.get("status") == "complete" and config.get("seeds") == [0, 1, 2]
            and config.get("folds") == list(range(5)) and config.get("output_arms") == list(ARMS)
            and config.get("arms") == list(ARMS), "Bound run completion or axes differ")
    require(config.get("completed_arm_units") == 195 and config.get("prediction_rows") == 192387
            and config.get("alpha_path_rows") == 945 and config.get("ridge_path_rows") == 150,
            "Bound completion counts differ")
    require(config.get("plan_sha256") == PLAN_SHA256 and config.get("script_sha256") == RUNNER_SHA256
            and config.get("source_sha256") == provenance["source_sha256"]
            and config.get("e13_audit_sha256") == PARENT_AUDIT_SHA256,
            "Bound source/parent provenance differs")
    return run, config, audit, audit_path


def summarize_arms(units: pd.DataFrame):
    """Separate the SD of three seed means from the SD of 15 overlapping units."""
    seeds = units.groupby(["arm", "seed"], sort=True)[list(SCALES)].mean().reset_index()
    rows = []
    for arm in ARMS:
        part = units.loc[units.arm == arm]
        seed_part = seeds.loc[seeds.arm == arm].set_index("seed")
        for scale in SCALES:
            rows.append({"arm": arm, "scale": scale, "n_units": len(part), "mean": part[scale].mean(),
                         "sd_15_unit_values": part[scale].std(ddof=1), "sd_3_seed_means": seed_part[scale].std(ddof=1),
                         **{f"seed_{seed}_mean": seed_part.loc[seed, scale] for seed in range(3)}})
    return pd.DataFrame(rows), seeds


def primary_comparisons(units: pd.DataFrame):
    """Describe all 12 contrasts and apply the sole primary's seven fixed checks."""
    rows, unit_rows, fixed = [], [], []
    for scale in SCALES:
        wide = units.pivot(index=["seed", "fold"], columns="arm", values=scale)
        for reference in (arm for arm in ARMS if arm != PRIMARY):
            difference = wide[PRIMARY] - wide[reference]
            seed_means = difference.groupby(level="seed").mean()
            row = {"candidate": PRIMARY, "reference": reference, "scale": scale, "n_units": len(difference),
                   "mean_difference": difference.mean(), "median_difference": difference.median(),
                   "sd_15_unit_differences": difference.std(ddof=1), "sd_3_seed_mean_differences": seed_means.std(ddof=1),
                   "units_lower": int((difference < 0).sum()), "units_equal": int((difference == 0).sum()),
                   "units_higher": int((difference > 0).sum()),
                   **{f"seed_{seed}_difference": seed_means.loc[seed] for seed in range(3)}}
            rows.append(row)
            unit_rows.extend({"candidate": PRIMARY, "reference": reference, "scale": scale,
                              "seed": seed, "fold": fold, "difference": value}
                             for (seed, fold), value in difference.items())
            if scale == "score_mae_cohort" and reference in COMPARATORS:
                fixed.append({**row, "mean_lower": bool(difference.mean() < 0),
                              "all_three_seed_means_lower": bool((seed_means < 0).all())})
    require(len(fixed) == 7, "Missing prespecified comparator")
    sample_change = next(row["mean_difference"] for row in rows
                         if row["scale"] == "score_mae" and row["reference"] == BASELINE)
    passes = bool(sample_change <= 0 and all(row["mean_lower"] and row["all_three_seed_means_lower"] for row in fixed))
    for row in fixed:
        row.update(mean_sample_difference_vs_MLP=sample_change, sample_MAE_not_worse_vs_MLP=sample_change <= 0,
                   candidate_passes_fixed_development_screen=passes)
    return pd.DataFrame(rows), pd.DataFrame(unit_rows), pd.DataFrame(fixed), passes


def selected_retrieval(units: pd.DataFrame):
    """Describe separate selection, exact ties and prediction engagement for all arms."""
    fields = ["seed", "fold", "arm", "context_kind", "selected_alpha_index", "selected_alpha", "minimum_tie_count",
              "selected_alpha_zero", "nonzero_alpha_exact_scoring_baseline", "val_prediction_exact_baseline",
              "score_prediction_exact_baseline", "val_prediction_change_mae_years", "score_prediction_change_mae_years",
              "score_prediction_change_max_abs_years", "val_retrieved_minus_base_mean_transformed",
              "score_retrieved_minus_base_mean_transformed", "val_retrieved_minus_base_rms_transformed",
              "score_retrieved_minus_base_rms_transformed", "n_fit", "n_val", "n_score", "n_S", "n_O", "retrieval_k",
              "bank_size", "backbone_sha256", "base_best_epoch", "base_epochs_run", "n_params",
              "n_age_residual_correction_parameters"]
    selected = units.loc[units.arm.isin([arm for arm, _ in HEADS]), fields].copy().sort_values(["arm", "seed", "fold"])
    for name in ("selected_alpha_zero", "nonzero_alpha_exact_scoring_baseline", "val_prediction_exact_baseline", "score_prediction_exact_baseline"):
        require(selected[name].isin([True, False]).all(), "Invalid selection flag: " + name)
        selected[name] = selected[name].astype(bool)
    for name in ("selected_alpha_index", "minimum_tie_count"):
        require(np.isfinite(selected[name]).all() and np.array_equal(selected[name], selected[name].astype(np.int64)),
                "Nonintegral selection metadata: " + name)
        selected[name] = selected[name].astype(np.int64)
    rows = []
    for arm, part in selected.groupby("arm", sort=True):
        rows.append({"arm": arm, "n_units": len(part), "alpha_zero_units": int(part.selected_alpha_zero.sum()),
                     "nonzero_alpha_units": int((~part.selected_alpha_zero).sum()),
                     "selected_scoring_predictions_exact_baseline_units": int(part.score_prediction_exact_baseline.sum()),
                     "nonzero_alpha_exact_scoring_baseline_units": int(part.nonzero_alpha_exact_scoring_baseline.sum()),
                     "multiple_minimum_tie_units": int((part.minimum_tie_count > 1).sum()),
                     "mean_prediction_change_mae_years_equal_unit_validation": part.val_prediction_change_mae_years.mean(),
                     "mean_prediction_change_mae_years_equal_unit_scoring": part.score_prediction_change_mae_years.mean(),
                     "maximum_prediction_change_years_scoring": part.score_prediction_change_max_abs_years.max(),
                     **{f"selected_alpha_{alpha:g}_units": int((part.selected_alpha_index == index).sum())
                        for index, alpha in enumerate(ALPHAS)}})
    return selected.reset_index(drop=True), pd.DataFrame(rows)


def cohort_error_tables(predictions: pd.DataFrame):
    """Compute descriptive residual identities with equal-cohort, then unit weights."""
    rows = []
    for keys, part in predictions.groupby(["arm", "seed", "fold", "cohort"], sort=True):
        residual = part.pred.to_numpy(dtype=np.float64) - part.age.to_numpy(dtype=np.float64)
        center, mae = residual.mean(), np.abs(residual).mean()
        centered = np.abs(residual - center).mean()
        rows.append(dict(zip(["arm", "seed", "fold", "cohort"], keys)) | {
            "n_samples": len(part), "mae": mae, "mean_centered_mae": centered,
            "remainder": mae - centered, "absolute_cohort_mean_residual": abs(center)})
    cohorts = pd.DataFrame(rows)
    counts = cohorts.groupby(["arm", "seed", "fold"]).cohort.transform("size")
    unit_counts = cohorts[["arm", "seed", "fold"]].drop_duplicates().groupby("arm").size()
    cohorts["equal_unit_cohort_weight"] = 1 / counts / cohorts.arm.map(unit_counts)
    units = cohorts.groupby(["arm", "seed", "fold"], sort=True)[list(RESIDUAL_FIELDS)].mean()
    summary = units.groupby(level="arm", sort=True).mean()
    return cohorts, units.reset_index(), summary.reset_index()


def residual_differences(summary: pd.DataFrame):
    """Retain additive accounting differences and separate absolute mean residuals."""
    means = summary.set_index("arm")
    pairs = [(PRIMARY, arm) for arm in ARMS if arm != PRIMARY]
    pairs += [(arm, BASELINE) for arm, _ in HEADS[1:]]
    return pd.DataFrame([{"candidate": arm, "reference": reference,
                          **(means.loc[arm, list(RESIDUAL_FIELDS)] - means.loc[reference, list(RESIDUAL_FIELDS)]).to_dict()}
                         for arm, reference in pairs])


def cohort_contributions(cohorts: pd.DataFrame):
    """Keep every cohort's contribution without selecting subgroups."""
    primary = cohorts.loc[cohorts.arm == PRIMARY].set_index(["seed", "fold", "cohort"])
    rows = []
    for reference in (arm for arm in ARMS if arm != PRIMARY):
        other = cohorts.loc[cohorts.arm == reference].set_index(["seed", "fold", "cohort"])
        for (seed, fold, cohort), value in (primary.mae - other.mae).items():
            row = primary.loc[(seed, fold, cohort)]
            rows.append({"candidate": PRIMARY, "reference": reference, "seed": seed, "fold": fold, "cohort": cohort,
                         "n_samples": int(row.n_samples), "paired_cohort_mae_difference": value,
                         "overall_equal_unit_cohort_weight": row.equal_unit_cohort_weight,
                         "overall_mean_unit_contribution": value * row.equal_unit_cohort_weight})
    return pd.DataFrame(rows)


def diagnostic_summary(units: pd.DataFrame, groups: list[str], metrics: tuple[str, ...]):
    """Average units only after the declared within-unit query/cohort weighting."""
    rows = []
    for identity, part in units.groupby(groups, sort=True):
        identity = identity if isinstance(identity, tuple) else (identity,)
        for metric in metrics:
            seeds = part.groupby("seed", sort=True)[metric].mean()
            rows.append(dict(zip(groups, identity)) | {"metric": metric, "n_units": len(part),
                         "mean_equal_unit": part[metric].mean(), "sd_15_unit_values": part[metric].std(ddof=1),
                         "sd_3_seed_means": seeds.std(ddof=1),
                         **{f"seed_{seed}_mean": seeds.loc[seed] for seed in range(3)}})
    return pd.DataFrame(rows)


def retrieval_tables(run: Path, discoveries: list[dict]):
    """Summarize the audited fixed neighbors; never construct a scoring alpha curve."""
    unit_rows, cohort_rows, quantile_rows, messages, permutation_rows, permutation_cohorts = [], [], [], [], [], []
    for discovery in sorted(discoveries, key=lambda item: (item["seed"], item["fold"])):
        seed, fold = int(discovery["seed"]), int(discovery["fold"])
        identity = {"seed": seed, "fold": fold}
        bank = discovery["bank_diagnostics"]
        for permutation in bank["permutations"]:
            row = {**identity, "repeat": permutation["repeat"], "permutation_seed": permutation["seed"],
                   "n_fit": bank["n_fit"], "n_S": bank["n_S"], "n_fitting_cohorts": bank["n_cohorts"],
                   **{key: value for key, value in permutation.items() if key not in ("seed", "repeat", "cohorts")}}
            permutation_rows.append(row)
            permutation_cohorts.extend({**identity, "repeat": permutation["repeat"], **cohort} for cohort in permutation["cohorts"])
        with np.load(safe_path(run / discovery["artifact_path"]), allow_pickle=False) as arrays:
            for role in ("validation", "scoring"):
                prefix = role + "__"
                cohorts = arrays[prefix + "cohorts"]
                labels = np.unique(cohorts)
                message = arrays[prefix + "neighbor_target_minus_mlp_pred"]
                message_squares = message ** 2
                for weighting in ("equal_query", "equal_query_cohort"):
                    mean = message.mean() if weighting == "equal_query" else np.mean([message[cohorts == label].mean() for label in labels])
                    square_mean = message_squares.mean() if weighting == "equal_query" else np.mean([message_squares[cohorts == label].mean() for label in labels])
                    messages.append({**identity, "role": role, "geometry": "S", "weighting": weighting,
                                     "n_queries": len(cohorts), "n_query_cohorts": len(labels),
                                     MESSAGE_METRICS[0]: mean, MESSAGE_METRICS[1]: np.sqrt(square_mean)})
                for geometry in ("S", "B"):
                    gp = prefix + "neighbors_" + geometry + "__"
                    distances, boundary = arrays[gp + "squared_distance"], arrays[gp + "boundary_distance"]
                    total, selected = arrays[gp + "boundary_tie_total"], arrays[gp + "boundary_tie_selected"]
                    values = pd.DataFrame({"cohort": cohorts,
                        NEIGHBOR_METRICS[0]: arrays[gp + "max_cohort_share"],
                        NEIGHBOR_METRICS[1]: arrays[gp + "effective_cohorts"],
                        NEIGHBOR_METRICS[2]: arrays[gp + "represented_cohorts"],
                        NEIGHBOR_METRICS[3]: distances.mean(axis=1), NEIGHBOR_METRICS[4]: boundary,
                        NEIGHBOR_METRICS[5]: (total > 1).astype(np.float64),
                        NEIGHBOR_METRICS[6]: (total > selected).astype(np.float64), NEIGHBOR_METRICS[7]: total})
                    by_cohort = values.groupby("cohort", sort=True)[list(NEIGHBOR_METRICS)].mean()
                    cohort_counts = values.groupby("cohort", sort=True).size()
                    for label, row in by_cohort.iterrows():
                        cohort_rows.append({**identity, "role": role, "geometry": geometry, "query_cohort": label,
                                            "n_queries": int(cohort_counts.loc[label]), **row.to_dict()})
                    for weighting, means in (("equal_query", values[list(NEIGHBOR_METRICS)].mean()),
                                             ("equal_query_cohort", by_cohort.mean())):
                        unit_rows.append({**identity, "role": role, "geometry": geometry, "weighting": weighting,
                                          "n_queries": len(cohorts), "n_query_cohorts": len(labels), "k": distances.shape[1],
                                          "queries_with_boundary_ties": int((total > 1).sum()),
                                          "queries_with_ties_crossing_boundary": int((total > selected).sum()),
                                          "maximum_boundary_tie_count": int(total.max()), **means.to_dict()})
                    for kind, value, weighting in (("selected_squared_distance", distances, "equal_selected_edge"),
                                                   ("boundary_squared_distance", boundary, "equal_query")):
                        quantiles = np.quantile(value, [0, .25, .5, .75, 1], method="linear")
                        quantile_rows.append({**identity, "role": role, "geometry": geometry, "quantity": kind,
                                              "weighting": weighting, "n_values": value.size,
                                              **dict(zip(("minimum", "q25", "median", "q75", "maximum"), quantiles))})
    neighbor_units, message_units = pd.DataFrame(unit_rows), pd.DataFrame(messages)
    return {
        "neighbor_diagnostics_by_unit.csv": neighbor_units,
        "neighbor_diagnostics_by_cohort.csv": pd.DataFrame(cohort_rows),
        "neighbor_diagnostics_summary.csv": diagnostic_summary(neighbor_units, ["role", "geometry", "weighting"], NEIGHBOR_METRICS),
        "neighbor_distance_quantiles_by_unit.csv": pd.DataFrame(quantile_rows),
        "retrieved_messages_by_unit.csv": message_units,
        "retrieved_messages_summary.csv": diagnostic_summary(message_units, ["role", "geometry", "weighting"], MESSAGE_METRICS),
        "permutation_diagnostics_by_unit.csv": pd.DataFrame(permutation_rows),
        "permutation_diagnostics_by_cohort.csv": pd.DataFrame(permutation_cohorts),
    }


def build_tables(run: Path, units: pd.DataFrame, predictions: pd.DataFrame, discoveries: list[dict]):
    """Build descriptive outputs after the completed-evidence gate has passed."""
    expected = {(arm, seed, fold) for arm in ARMS for seed in range(3) for fold in range(5)}
    require(len(units) == len(expected) and set(units[["arm", "seed", "fold"]].itertuples(index=False, name=None)) == expected,
            "Unexpected report arm/unit coverage")
    require(len(discoveries) == 15 and {(row["seed"], row["fold"]) for row in discoveries}
            == {(seed, fold) for seed in range(3) for fold in range(5)}, "Unexpected diagnostic unit coverage")
    arms, seeds = summarize_arms(units)
    comparisons, unit_differences, fixed, passes = primary_comparisons(units)
    selected, selections = selected_retrieval(units)
    cohorts, residual_units, residual_summary = cohort_error_tables(predictions)
    original = units.set_index(["arm", "seed", "fold"]).sort_index()
    residual = residual_units.set_index(["arm", "seed", "fold"]).sort_index()
    require(original.index.equals(residual.index) and np.allclose(original.score_mae_cohort, residual.mae, rtol=0, atol=1e-10),
            "Residual reporting changed cohort-MAE weighting")
    sample_errors = predictions.assign(error=np.abs(predictions.pred - predictions.age)).groupby(["arm", "seed", "fold"], sort=True).error.mean()
    require(sample_errors.index.equals(original.index) and np.allclose(original.score_mae, sample_errors, rtol=0, atol=1e-10),
            "Sample-MAE reporting differs from the audited units")
    require(np.allclose(residual.mae, residual.mean_centered_mae + residual.remainder, rtol=0, atol=1e-12),
            "Residual accounting identity failed")
    contributions = cohort_contributions(cohorts)
    summed = contributions.groupby("reference", sort=True).overall_mean_unit_contribution.sum()
    expected_differences = comparisons.loc[comparisons.scale == "score_mae_cohort"].set_index("reference").mean_difference.sort_index()
    require(summed.index.equals(expected_differences.index) and np.allclose(summed, expected_differences, rtol=0, atol=1e-10),
            "Cohort contributions changed paired weighting")
    tables = {
        "arm_summary.csv": arms, "seed_means.csv": seeds, "primary_comparisons.csv": comparisons,
        "paired_unit_differences.csv": unit_differences, "fixed_screen.csv": fixed,
        "selected_retrieval.csv": selected, "alpha_selection_summary.csv": selections,
        "cohort_residual_accounting.csv": cohorts, "unit_residual_accounting.csv": residual_units,
        "residual_summary.csv": residual_summary, "residual_differences.csv": residual_differences(residual_summary),
        "cohort_contributions.csv": contributions,
    }
    tables.update(retrieval_tables(run, discoveries))
    return tables, passes


def interpretation_limits(audit: dict):
    """Keep the fixed estimator, weighting and evidence limits alongside tables."""
    return {
        "scope": "Repeatedly inspected overlapping development units. No independent-replicate confidence interval, p-value, equivalence, untouched-test or universal graph impossibility claim.",
        "estimator": "Fixed fitting-participant k32 retrieval on age-informed prepared S, blended with the original frozen MLP. This neither reproduces learned retrieval nor supplies new query measurements.",
        "metrics": "Cohort MAE averages samples within cohort, cohorts within unit, then 15 units. Sample MAE averages samples within unit, then 15 units. Neither pools unique people across repeated splits.",
        "standard_deviations": "Sample SD across three seed means and sample SD across 15 unit values are separate descriptive quantities, not independent-replicate uncertainty intervals.",
        "screen": "Sole primary is knn32_target. It must strictly improve cohort MAE overall and in all three seed means versus the original MLP and all six controls, with mean-unit sample MAE no worse than MLP. Controls are not promoted.",
        "separate_selection": "Each arm independently selects the first minimum pooled validation MAE on the same nine-alpha grid. Primary-control contrasts compare separately selected procedures, not a label contribution at a common alpha.",
        "value_scale": "All bank values, fitting-cohort means, global means and positive-alpha blends use Horvath-transformed age. Inverse transformation precedes year-MAE evaluation; no year-scale alternative is selected.",
        "cohort_mean_control": "The cohort_mean_target value is the expectation of within-fitting-cohort target permutations on the transformed scale. Nonlinear inversion, absolute error and separate alpha selection prevent identifying it with the expected selected year prediction or expected MAE.",
        "permutations": "Two fixed within-fitting-cohort target-assignment permutations; identity/duplicate draws are retained. These are neither degree rewires nor an estimated randomization distribution or formal permutation test.",
        "neighbor_weighting": "Each query uses exactly 32 equal edges. equal_query averages query diagnostics within each unit; equal_query_cohort first averages queries within their query cohort, then cohorts. Summary rows average the resulting 15 unit means; counts repeated across weighting rows must not be added.",
        "distance_quantiles": "Quantiles are per unit and query role, using all selected edges or all boundary distances as explicitly labelled. Distances on prepared S and scalar B have different dimensions/scales and are not directly comparable magnitudes.",
        "cohort_concentration": "Maximum neighbor cohort share, inverse sum of squared neighbor cohort shares and represented fitting cohorts describe the fixed neighborhoods. They are not proof of technical batch matching or a causal batch effect.",
        "messages": "Target-minus-MLP messages average T(j)-B(j) over S-neighbors, using original in-sample fitting predictions on the transformed scale. Reported RMS takes the square root after the declared query/cohort average of squared messages. This does not establish that earlier fitting residuals are noise dominated.",
        "engagement": "Alpha zero copies the original prediction cache exactly. Nonzero alpha can still leave predictions unchanged; selection and exact output equality are reported separately.",
        "residual_accounting": "MAE = mean-centered MAE + remainder with the same cohort/unit weights. Remainder can be negative. Absolute cohort-mean residual is separate, not an additive MAE component or a causal batch estimate.",
        "scoring_scope": "Only selected scoring blends are reported. Saved bank/query values do not authorize constructing an unselected scoring-alpha curve or choosing a new recipe.",
        "audit_artifact_limits": audit["artifact_limits"],
        "execution_budget_limit": audit["execution_budget_limit"],
    }


def write_outputs(output: Path, tables: dict[str, pd.DataFrame], limits: dict, manifest_fields: dict):
    """Write deterministic artifacts with an identical-only, last-written manifest."""
    output = safe_path(output)
    contents = {name: frame.to_csv(index=False, float_format="%.17g", lineterminator="\n").encode()
                for name, frame in tables.items()}
    contents["limits.json"] = (json.dumps(limits, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    manifest = {**manifest_fields,
                "table_rows": {name: len(frame) for name, frame in tables.items()},
                "outputs_sha256": {name: hashlib.sha256(raw).hexdigest() for name, raw in contents.items()}}
    contents["manifest.json"] = (json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    # Preflight all outputs before writing any file, including an existing
    # completion marker. A fresh failure cannot leave a success manifest.
    for name, raw in contents.items():
        path = safe_path(output / name)
        require(not path.exists() or path.is_file() and path.read_bytes() == raw,
                "Refusing different existing output: " + str(path))
    for name, raw in contents.items():
        put(output / name, raw)
    return manifest


def main(argv=None) -> None:
    """Gate completed evidence, produce tables, recheck inputs and finalize reports."""
    script = safe_path(Path(__file__))
    report = script.parents[1]
    script_sha = sha256(script)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-audit-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, default=report / "reporting")
    args = parser.parse_args(argv)
    run, config, audit, audit_path = bound_full_run(report, args.expected_audit_sha256)
    output = safe_path(args.output_dir)
    require(output != run and run not in output.parents, "Reporting output must be outside the completed run")
    units = pd.read_csv(run / "units.csv", float_precision="round_trip")
    predictions = pd.read_csv(run / "predictions.csv.gz", float_precision="round_trip", dtype={"cohort": str, "SampleID": str})
    discoveries = [json.loads(line) for line in (run / "discovery.jsonl").read_text().splitlines()]
    require(len(predictions) == 192387, "Full prediction count differs after evidence gate")
    tables, passes = build_tables(run, units, predictions, discoveries)
    limits = interpretation_limits(audit)
    require(sha256(script) == script_sha and sha256(report / "PLAN.md") == PLAN_SHA256
            and sha256(report / "audit.py") == AUDITOR_SHA256, "Reporting source/plan changed during execution")
    require(sha256(audit_path) == args.expected_audit_sha256, "Full audit changed during reporting")
    for name, digest in audit["input_sha256"].items():
        require(sha256(run / name) == digest, "Audited input changed during reporting: " + name)
    write_outputs(output, tables, limits, {
        "audit_sha256": args.expected_audit_sha256, "reporting_script_sha256": script_sha,
        "plan_sha256": PLAN_SHA256, "run": str(run), "fixed_screen_pass": passes,
        "metric_direction": "Negative paired differences favor the sole target-retrieval primary.",
        "input_sha256": audit["input_sha256"], "source_sha256": config["source_sha256"],
        "parent_E13_audit_sha256": audit["E13_parent_audit_sha256"],
    })
    print(json.dumps({"fixed_screen_pass": passes, "csv_tables": len(tables), "output_dir": str(output)}))


if __name__ == "__main__":
    main()
