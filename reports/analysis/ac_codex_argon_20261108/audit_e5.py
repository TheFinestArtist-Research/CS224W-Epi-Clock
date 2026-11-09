#!/usr/bin/env python3
"""Audit completed E5 linear-fitting diagnostics without importing model code.

Requires config.status == 'complete' before opening any score tables. Explicit
CLI pins identify reviewed E5 source and its frozen E2 helper. The generic
prediction auditor recomputes scoring metrics; five unchanged reference arms
must reproduce E2 predictions and selection metadata exactly.
The launcher's successful exit remains a separate prerequisite checked by the
caller; this result auditor does not read launcher status or logs.

Fitting objective decompositions, checkpoint diagnostics and hashes are checked
for consistency only: unsaved weights and training data prevent independent
objective recomputation. No requirement is imposed that Adam improve upon the
native solver, or that a final iterate improve upon a selected checkpoint.
All reported paired differences are candidate minus reference; units overlap.
"""

import argparse
import itertools
import json
import math
from pathlib import Path
import re
import statistics
import sys

from analyze_run import AuditError, REPO, audit, guard_path, load_inputs, number, require, token, write_csv
from audit_e2 import ENET_ARMS, EXPECTED_ARMS as E2_ARMS, indexed_predictions
from audit_e3 import common_value, exact_predictions, integer, unit_index
from audit_e4 import boolean, reference_checks as e2_reference_checks


NATIVE_ARMS = ENET_ARMS + tuple(arm.replace("enet__", "enet_S__") for arm in ENET_ARMS)
TRAJECTORIES = ("lin_adam_2000", "lin_adam_pen_2000", "lin_adam_S", "mlp_S")
EXPECTED_ARMS = NATIVE_ARMS + tuple(f"{trajectory}__sel_{selector}"
                                  for trajectory in TRAJECTORIES for selector in ("pooled", "cohort"))
OBJECTIVE_FIELDS = ("fit_data_loss", "fit_l1_pen", "fit_l2_pen", "fit_total_enet_obj")
OBJECTIVE_SCALE = "native Horvath-transformed-age ElasticNet objective / y_sd**2"
COMMON_COUNTS = ("n_fit", "n_val", "n_val_cohorts", "n_score", "n_score_cohorts", "n_S")
UNIT_HASH_LENGTHS = {"screen_cpg_sha256": 16, "S_cpg_sha256": 16, "fit_rows_sha256": 64,
                     "val_rows_sha256": 64, "score_rows_sha256": 64, "crossfit_sha256": 64,
                     "full_alpha_path_sha256": 64, "S_alpha_path_sha256": 64}
REF_NUMERIC = ("objective_alpha_ref", "objective_alpha_ref_index", "objective_ref_rel_gap", "objective_ref_iters")
VALIDATION_FIELDS = ("val_mae_pooled", "val_mae_cohort")
LIMITATIONS = [
    "This audit requires config.status=complete but does not inspect launcher status or logs. A successful launcher exit is a separate prerequisite for accepting the completed experiment.",
    "Unsaved weights and fitting data prevent independent recomputation of fitting losses, penalties or objectives. Nonnegative terms, decomposition sums, reference metadata and checkpoint equalities are consistency checks only.",
    "Membership, row, crossfit, alpha-path and initial-state hashes cannot reconstruct their unsaved arrays or independently prove fitting-only provenance. Source review and separate launcher provenance remain necessary.",
    "Recorded source hashes are compared with explicit pins. This auditor does not reconstruct executed files, installed packages, or remote before/after source verification.",
    "The exact objective correspondence is algebraic. Training uses native float32 arithmetic; linear diagnostic predictions and residual losses use float64 from stored parameters and the original transformed targets.",
    "Linear objectives use each panel's MSE-selected reference alpha, which may differ from an EN arm's selected alpha. The direct solver comparison is penalized full-panel Adam versus MSE-selected full-panel native EN at their shared reference alpha.",
    "Native convergence flags and relative gaps are retained, not upgraded to an optimality certificate. Adam has no corresponding convergence certificate here. This audit imposes no favorable ordering of selected, final or native objectives.",
    "Validation predictions, full alpha paths and epoch curves are not saved; the complete selection process cannot be recomputed from results. Final diagnostics mean the last visited iterate, not the best fitting objective over the trajectory.",
    "All comparisons concern overlapping development units, with no independent-unit confidence intervals, p-values, robustness claim or outer-test conclusion.",
]


def hash_value(value, length, label):
    """Validate recorded SHA256 strings or deliberately shortened prefixes."""
    require(isinstance(value, str) and re.fullmatch(rf"[0-9a-f]{{{length}}}", value) is not None,
            f"Invalid {label}: expected {length} lowercase hexadecimal characters.")
    return value


def load_completed_e5(path):
    """Refuse a running E5 config before reading any metric or prediction table."""
    guard_path(path)
    run = path.resolve()
    require(run.is_relative_to(REPO / "results") and "_ac" in run.name,
            "E5 input must be an AC folder under this repository's results/.")
    config_path = run / "config.json"
    guard_path(config_path)
    require(config_path.resolve().parent == run, "Config symlink outside the run refused.")
    initial = json.loads(config_path.read_text())
    require(isinstance(initial, dict) and initial.get("status") == "complete",
            "E5 config.status must be complete before any score tables are read.")
    loaded_run, config, tables = load_inputs(run)
    require(config == initial and config.get("status") == "complete", "E5 config changed during loading.")
    return loaded_run, config, tables


def source_checks(config, reference_config, expected_script, expected_selection):
    """Validate explicit source pins and the frozen helper recorded for this run."""
    hash_value(expected_script, 64, "expected E5 SHA256")
    hash_value(expected_selection, 64, "expected E2 SHA256")
    require(config.get("script_sha256") == expected_script, "Recorded E5 source differs from its reviewed pin.")
    hashes = config.get("source_sha256")
    require(isinstance(hashes, dict), "Missing E5 dependency hash map.")
    for name, value in hashes.items():
        hash_value(value, 64, f"source {name}")
    require(hashes.get("linear_opt_check_codex_ac.py") == expected_script, "E5 source hash aliases disagree.")
    require(hashes.get("selection_metric_ac.py") == expected_selection
            and reference_config.get("script_sha256") == expected_selection,
            "Recorded E5 helper and completed E2 reference must match the explicit E2 source pin.")
    required = ("gnn_models.py", "train_gnn.py", "enet_support_ac.py", "enet_gpu.py",
                "baseline_elasticnet.py", "data.py", "splits.py")
    require(set(required).issubset(hashes), "Missing core E5 dependency hashes.")
    return {"valid": True, "e5_script_sha256": expected_script,
            "selection_metric_ac_sha256": expected_selection, "recorded_source_files": len(hashes),
            "note": "Hash strings and explicit pin agreement only; executed files are not reconstructed."}


def config_checks(config):
    """Check the frozen 14-arm schema and declared training/objective settings."""
    require(config.get("status") == "complete", "E5 run is not complete.")
    arms = config.get("output_arms")
    require(isinstance(arms, list) and len(arms) == 14 and set(arms) == set(EXPECTED_ARMS),
            "E5 must declare exactly the agreed 14 outputs.")
    if "arms" in config:
        require(config["arms"] == arms, "Conflicting E5 arm declarations.")
    require(integer(config["k"], "k") == 2000, "E5 panel must contain 2000 screened CpGs.")
    settings = config["training_args"]
    for field, expected in (("k", 2000), ("epochs", 150), ("patience", 20), ("batch", 128), ("eval_batch", 512)):
        require(integer(settings[field], field) == expected, f"Unexpected frozen training setting: {field}.")
    for field, expected in (("lr", 1e-3), ("weight_decay", 1e-4), ("dropout", .2)):
        require(number(settings[field], field) == expected, f"Unexpected frozen training setting: {field}.")
    require(config.get("objective_scale") == OBJECTIVE_SCALE, "Incorrect fitting-objective scale declaration.")
    require(number(config["gradient_clip_norm"], "gradient clip") == 1, "Unexpected gradient clipping declaration.")
    for field, expected in (("design_dtype", "float32"), ("training_dtype", "float32"), ("objective_eval_dtype", "float64")):
        require(config.get(field) == expected, f"Unexpected {field}.")
    checks = config["self_check"]
    require(integer(checks["output_arms"], "self-check arms") == 14, "Incorrect self-check output count.")
    for field in ("synthetic_cpu_only", "bias_unpenalized", "native_S_recipe_matches_fit_enet",
                  "MLP_penalties_explicitly_NA", "post_fit_diagnostics_preserve_rng",
                  "explicit_penalty_trainer_finite", "initial_checkpoint_and_pooled_patience_parity"):
        require(boolean(checks[field], field), f"Recorded self-check failed: {field}.")
    require(0 <= number(checks["objective_identity_abs_error_float64"], "objective identity error") < 1e-12,
            "Recorded objective identity self-check failed its float64 tolerance.")
    parity = checks["default_trainer_exact_checkpoints_predictions_epochs_rng"]
    require(isinstance(parity, dict) and set(parity) == {"linear", "MLP"}, "Missing recorded default-trainer parity checks.")
    hash_value(config["outer_folds_sha256"], 64, "outer folds hash")
    return {"valid": True, "output_arms": 14,
            "note": "Configuration and recorded synthetic declarations checked; source self-checks are not rerun by this auditor."}


def objective_checks(row, prefix="", applicable=True):
    """Validate nonnegative diagnostic terms and their sum, or explicit nonlinear N/A."""
    data = number(row[prefix + "fit_data_loss"], "fitting data loss")
    require(data >= 0, "Negative fitting data loss.")
    names = [prefix + field for field in OBJECTIVE_FIELDS[1:]]
    if not applicable:
        require(all(row[name] == "" for name in names), "MLP penalty and total objective fields must be blank/N/A.")
        return 0.0
    l1, l2, total = [number(row[name], name) for name in names]
    require(min(l1, l2, total) >= 0, "Negative linear penalty or total objective.")
    gap = abs(total - (data + l1 + l2))
    require(math.isclose(total, data + l1 + l2, rel_tol=1e-12, abs_tol=1e-12),
            "Fitting total objective disagrees with data plus L1 plus L2 terms.")
    return gap


def equal_optional(left, right, fields, left_prefix="", right_prefix=""):
    """Compare objective fields exactly while preserving explicit N/A cells."""
    for field in fields:
        a, b = left[left_prefix + field], right[right_prefix + field]
        if a == "" or b == "":
            require(a == b == "", f"Checkpoint N/A mismatch for {field}.")
        else:
            require(number(a, field) == number(b, field), f"Shared-checkpoint diagnostic mismatch: {field}.")


def parameter_summary_checks(units, summaries):
    """Check unrounded E5 parameter summaries and per-arm labels."""
    checked = 0
    for summary in summaries:
        rows = [row for row in units if row["arm"] == summary["arm"]]
        for field in ("base_model", "panel", "selector"):
            require(summary[field] == common_value(rows, field, numeric=False), f"Summary {field} mismatch.")
        values = [integer(row["n_params"], "n_params") for row in rows]
        expected = {"n_params_mean": statistics.fmean(values), "n_params_min": min(values), "n_params_max": max(values)}
        for field, value in expected.items():
            require(math.isclose(number(summary[field], field), value, rel_tol=1e-12, abs_tol=1e-9),
                    f"Incorrect E5 parameter summary: {field}.")
            checked += 1
    return checked


def structure_checks(config, tables):
    """Check panel references, objective decomposition and selector/iterate consistency."""
    predictions, units, summaries = tables
    indexed, predicted = unit_index(units), indexed_predictions(predictions)
    unit_keys = sorted({(key[1], key[2]) for key in indexed})
    same_epoch, same_alpha, selected_last, max_sum_gap = 0, 0, 0, 0.0
    panel_details, objective_details = [], []
    for seed, fold in unit_keys:
        records = [row for (arm, s, f), row in indexed.items() if (s, f) == (seed, fold)]
        require(len(records) == 14, f"Expected 14 records in unit {(seed, fold)}.")
        counts = {field: integer(common_value(records, field), field) for field in COMMON_COUNTS}
        require(all(value > 0 for value in counts.values()), "Nonpositive sample/cohort/support count.")
        require(2 <= counts["n_S"] <= 2000, "Invalid original S dimension.")
        require(counts["n_val_cohorts"] <= counts["n_val"] and counts["n_score_cohorts"] <= counts["n_score"],
                "Cohort count exceeds sample count.")
        n_s = counts["n_S"]
        common_value(records, "y_mean")
        require(common_value(records, "y_sd") > 0, "Target standard deviation must be positive.")
        hashes = {field: hash_value(common_value(records, field, numeric=False), length, field)
                  for field, length in UNIT_HASH_LENGTHS.items()}
        require(len({hashes[field] for field in ("fit_rows_sha256", "val_rows_sha256", "score_rows_sha256")}) == 3,
                "Fitting, validation and scoring row hashes must differ.")
        if n_s == 2000:
            require(hashes["screen_cpg_sha256"] == hashes["S_cpg_sha256"], "Full-size S must match the ordered screen hash.")
        require(integer(indexed[ENET_ARMS[0], seed, fold]["n_nonzero"], "original support") == n_s,
                "Original full-panel MSE-selected EN support differs from n_S.")

        for panel, dimension, native_prefix in (("2000", 2000, "enet"), ("S", n_s, "enet_S")):
            panel_rows = [row for row in records if row["panel"] == panel]
            require(len(panel_rows) == 7, f"Expected seven arm records for panel {panel}.")
            require(all(integer(row["n_inputs"], "n_inputs") == dimension for row in panel_rows), "Panel input dimensions differ.")
            for field in REF_NUMERIC:
                common_value(panel_rows, field)
            common_value(panel_rows, "objective_ref_converged", numeric=False)
            require(common_value(panel_rows, "objective_scale", numeric=False) == OBJECTIVE_SCALE,
                    "Inconsistent objective scale metadata.")
            native = [indexed[f"{native_prefix}__{selector}", seed, fold]
                      for selector in ("sel_pooled_mse", "sel_pooled_mae", "sel_cohort_mae")]
            reference = native[0]
            for field, native_field in (("objective_alpha_ref", "alpha"), ("objective_alpha_ref_index", "best_alpha_index"),
                                        ("objective_ref_rel_gap", "chosen_rel_gap"), ("objective_ref_iters", "chosen_iters")):
                require(number(reference[field], field) == number(reference[native_field], native_field),
                        f"Panel reference {field} differs from its native MSE-selected endpoint.")
            require(boolean(reference["objective_ref_converged"], "reference convergence")
                    == boolean(reference["chosen_converged"], "native convergence"), "Reference convergence alias differs.")
            alpha_ref = number(reference["objective_alpha_ref"], "reference alpha")
            require(alpha_ref > 0, "Reference alpha must be positive.")
            for row in native:
                require((row["base_model"], row["trajectory"], row["selector"])
                        == (native_prefix, native_prefix, row["arm"].split("__")[1]), "Incorrect native arm labels.")
                for field, expected in (("n_params", dimension + 1), ("mseed", -1), ("numerical_repeat", 0)):
                    require(integer(row[field], field) == expected, f"Incorrect native {field}.")
                index = integer(row["best_alpha_index"], "alpha index")
                require(0 <= index < 40 and 0 <= integer(row["n_nonzero"], "native support") <= dimension,
                        "Invalid native alpha index or support size.")
                require(number(row["alpha"], "selected alpha") > 0 and integer(row["chosen_iters"], "chosen iterations") >= 0,
                        "Invalid selected alpha or iteration count.")
                require(boolean(row["index_changed_vs_mse"], "index_changed_vs_mse")
                        == (index != integer(reference["best_alpha_index"], "reference alpha index")), "Native changed-index flag disagrees.")
                boolean(row["chosen_converged"], "chosen convergence")
                require(number(row["chosen_rel_gap"], "chosen gap") <= number(row["path_max_rel_gap"], "maximum path gap"),
                        "Chosen native gap exceeds its path maximum.")
                for field in ("val_mse_transformed", *VALIDATION_FIELDS):
                    require(number(row[field], field) >= 0, f"Negative native validation loss: {field}.")
                require(boolean(row["objective_applicable"], "objective applicability")
                        and row["objective_status"] == "linear_reference_objective", "Native linear objective marked incorrectly.")
                max_sum_gap = max(max_sum_gap, objective_checks(row))
                require(row["last_epoch"] == "" and all(row["last_" + field] == "" for field in OBJECTIVE_FIELDS),
                        "Native solver endpoints must not declare neural last-iterate diagnostics.")
                require(row["last_iterate_status"] == "not_applicable_native_solver_endpoint", "Incorrect native last-iterate status.")
            require(0 <= integer(common_value(native, "path_not_converged"), "unconverged alphas") <= 40,
                    "Invalid native path convergence count.")
            common_value(native, "path_max_rel_gap")
            for chosen, metric in zip(native, ("val_mse_transformed", *VALIDATION_FIELDS)):
                require(number(chosen[metric], metric) <= min(number(row[metric], metric) for row in native),
                        f"Saved native alpha choices disagree with the {metric} selector.")
            for left, right in itertools.combinations(native, 2):
                if token(left["best_alpha_index"]) == token(right["best_alpha_index"]):
                    same_alpha += 1
                    exact_predictions(predicted, (left["arm"], seed, fold), (right["arm"], seed, fold))
                    equal_optional(left, right, (*OBJECTIVE_FIELDS, "alpha", "n_nonzero", "chosen_iters", "chosen_rel_gap",
                                                 "val_mse_transformed", *VALIDATION_FIELDS))
                    require(boolean(left["chosen_converged"], "convergence") == boolean(right["chosen_converged"], "convergence"),
                            "Same-alpha native convergence differs.")
            panel_details.append({"seed": seed, "fold": fold, "panel": panel, "n_inputs": dimension,
                                  "objective_alpha_ref": alpha_ref,
                                  "objective_alpha_ref_index": integer(reference["best_alpha_index"], "alpha index"),
                                  "objective_ref_converged": boolean(reference["objective_ref_converged"], "convergence"),
                                  "objective_ref_rel_gap": number(reference["objective_ref_rel_gap"], "reference gap"),
                                  "objective_ref_iters": integer(reference["objective_ref_iters"], "iterations"),
                                  "native_reference_fit_total_enet_obj": number(reference["fit_total_enet_obj"], "reference objective"),
                                  **hashes})

        init_hashes, neural_seeds = {}, set()
        for trajectory in TRAJECTORIES:
            keys = [(f"{trajectory}__sel_{selector}", seed, fold) for selector in ("pooled", "cohort")]
            pooled, cohort = [indexed[key] for key in keys]
            rows = [pooled, cohort]
            panel = "2000" if trajectory.endswith("2000") else "S"
            dimension = 2000 if panel == "2000" else n_s
            linear = trajectory != "mlp_S"
            penalized = trajectory == "lin_adam_pen_2000"
            for row, selector in zip(rows, ("sel_pooled", "sel_cohort")):
                require((row["base_model"], row["trajectory"], row["selector"], row["panel"])
                        == (trajectory, trajectory, selector, panel), "Incorrect neural arm labels.")
                require(integer(row["n_params"], "n_params") == (dimension + 1 if linear else 257 * n_s + 16770),
                        "Incorrect neural parameter count.")
                require(integer(row["numerical_repeat"], "repeat") == 0, "E5 has no numerical repeat arms.")
                require(boolean(row["objective_applicable"], "objective applicability") == linear,
                        "Neural objective applicability is inconsistent.")
                status = "linear_reference_objective" if linear else "N/A_nonlinear_MLP_data_loss_only"
                require(row["objective_status"] == status, "Incorrect neural objective status.")
                require(row["training_loss"] == ("explicit_normalized_enet" if penalized else "MSE"), "Incorrect neural training loss.")
                require(number(row["optimizer_weight_decay"], "weight decay") == (0 if penalized else 1e-4),
                        "Explicit EN penalty requires zero AdamW decay; default procedure retains 1e-4.")
                if penalized:
                    require(number(row["training_penalty_alpha"], "training alpha") == number(row["objective_alpha_ref"], "reference alpha"),
                            "Explicit training alpha differs from the original full-panel native reference.")
                else:
                    require(row["training_penalty_alpha"] == "", "Default training procedure must not declare an explicit penalty alpha.")
                max_sum_gap = max(max_sum_gap, objective_checks(row, applicable=linear),
                                  objective_checks(row, prefix="last_", applicable=linear))
                require(row["last_iterate_status"] == "final_visited_neural_epoch", "Incorrect neural final-iterate status.")
                for field in ("val_mae", *VALIDATION_FIELDS):
                    require(number(row[field], field) >= 0, f"Negative neural validation loss: {field}.")
                selected_metric = "val_mae_" + selector.removeprefix("sel_")
                selected_epoch = "best_epoch_" + selector.removeprefix("sel_")
                require(number(row["val_mae"], "selected loss") == number(row[selected_metric], selected_metric)
                        and token(row["best_epoch"]) == token(row[selected_epoch]), "Selected epoch/loss aliases disagree.")
                if token(row["best_epoch"]) == token(row["last_epoch"]):
                    equal_optional(row, row, OBJECTIVE_FIELDS, right_prefix="last_")
                    selected_last += 1
                objective_details.append({"seed": seed, "fold": fold, "arm": row["arm"], "panel": panel,
                    "objective_applicable": linear, "objective_alpha_ref": number(row["objective_alpha_ref"], "reference alpha"),
                    "best_epoch": integer(row["best_epoch"], "selected epoch"), "last_epoch": integer(row["last_epoch"], "last epoch"),
                    **{field: None if row[field] == "" else number(row[field], field)
                       for field in (*OBJECTIVE_FIELDS, *("last_" + field for field in OBJECTIVE_FIELDS))},
                    "selected_minus_last_fit_total_enet_obj": (number(row["fit_total_enet_obj"], "selected objective")
                        - number(row["last_fit_total_enet_obj"], "last objective")) if linear else None})
            for field in ("mseed", "epochs_run", "best_epoch_pooled", "best_epoch_cohort", "last_epoch", "fit_s"):
                common_value(rows, field)
            equal_optional(pooled, cohort, OBJECTIVE_FIELDS, left_prefix="last_", right_prefix="last_")
            init_hashes[trajectory] = hash_value(common_value(rows, "initial_state_sha256", numeric=False), 64, "initial state")
            neural_seeds.add(integer(pooled["mseed"], "mseed"))
            epochs = integer(pooled["epochs_run"], "epochs run")
            require(1 <= epochs <= 150 and integer(pooled["last_epoch"], "last epoch") == epochs - 1,
                    "Invalid neural last epoch or trajectory length.")
            for field in ("best_epoch_pooled", "best_epoch_cohort"):
                require(-1 <= integer(pooled[field], field) < epochs, "Selected epoch is outside its trajectory.")
            changed = token(pooled["best_epoch"]) != token(cohort["best_epoch"])
            require(all(boolean(row["epoch_changed"], "epoch_changed") == changed for row in rows), "Incorrect epoch_changed flag.")
            require(counts["n_val_cohorts"] != 1 or not changed, "Single-cohort validation must retain identical selectors.")
            for left, right, metric in ((pooled, cohort, "val_mae_pooled"), (cohort, pooled, "val_mae_cohort")):
                require(number(left[metric], metric) <= number(right[metric], metric) + 1.000001e-4,
                        "Selected loss violates the frozen 1e-4 improvement rule.")
            if not changed:
                same_epoch += 1
                exact_predictions(predicted, *keys)
                equal_optional(pooled, cohort, (*OBJECTIVE_FIELDS, *VALIDATION_FIELDS))
        require(len(neural_seeds) == 1 and min(neural_seeds) >= 0, "Neural initialization seeds differ.")
        require(init_hashes["lin_adam_2000"] == init_hashes["lin_adam_pen_2000"],
                "Default and explicitly penalized full-panel linear models must share initialization.")
    return {"valid": True, "units_checked": len(unit_keys), "panel_rows": panel_details,
            "objective_rows": objective_details, "max_objective_decomposition_abs_difference": max_sum_gap,
            "same_epoch_pairs_with_exact_predictions_and_diagnostics": same_epoch,
            "same_alpha_pairs_with_exact_predictions_and_diagnostics": same_alpha,
            "selected_final_epoch_matches_checked": selected_last,
            "unconverged_native_panel_references": sum(not row["objective_ref_converged"] for row in panel_details),
            "parameter_summary_fields_checked": parameter_summary_checks(units, summaries), "limitations": LIMITATIONS}


def reference_checks(tables, reference_tables):
    """Reuse exact five-arm E2 parity and relabel the current-run metadata column."""
    parity = e2_reference_checks(tables, reference_tables)
    for row in parity["metadata"]:
        row["e5_value"] = row.pop("e4_value")
    return parity


def main():
    """Check completed runs and write a new, separate audit report directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--e2-run", type=Path, required=True)
    parser.add_argument("--expected-script-sha256", required=True)
    parser.add_argument("--expected-selection-metric-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        guard_path(args.output_dir)
        require(not args.output_dir.exists() and not args.output_dir.resolve().is_relative_to(REPO / "results"),
                "Choose a new audit directory outside results/.")
        run, config, tables = load_completed_e5(args.run)
        ref_run, ref_config, ref_tables = load_inputs(args.e2_run)
        hashes = source_checks(config, ref_config, args.expected_script_sha256, args.expected_selection_metric_sha256)
        configuration = config_checks(config)
        ref_report, _, _ = audit(ref_config, ref_tables, overrides={"arms": list(E2_ARMS)})
        report, recomputed, pairs = audit(config, tables, overrides={"arms": list(EXPECTED_ARMS)},
                                         references=[*NATIVE_ARMS, "mlp_S__sel_pooled", "mlp_S__sel_cohort"])
        structure = structure_checks(config, tables)
        parity = reference_checks(tables, ref_tables)
        report.update(run=str(run), e2_run=str(ref_run), source_hash_checks=hashes, configuration_checks=configuration,
                      structure_checks=structure, e2_reference_checks=parity, valid=report["valid"] and parity["valid"],
                      e2_reference_validation={"valid": ref_report["valid"], "prediction_rows": ref_report["prediction_rows"],
                                               "validated_arm_units": ref_report["validated_arm_units"]})
    except (AuditError, OSError, ValueError, KeyError, TypeError) as exc:
        print(json.dumps({"valid": False, "error": str(exc)}), file=sys.stderr)
        return 2
    args.output_dir.mkdir(parents=True, exist_ok=False)
    with (args.output_dir / "audit.json").open("x") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    for name, rows in (("recomputed_units", recomputed), ("paired", pairs), ("panel_checks", structure["panel_rows"]),
                       ("objective_checks", structure["objective_rows"]), ("e2_prediction_parity", parity["predictions"]),
                       ("e2_unit_parity", parity["metadata"])):
        write_csv(args.output_dir / (name + ".csv"), rows)
    print(json.dumps({"valid": report["valid"], "prediction_rows": report["prediction_rows"],
                      "validated_arm_units": report["validated_arm_units"], "e2_exact_parity": parity["valid"],
                      "native_unconverged_references": structure["unconverged_native_panel_references"],
                      "output_dir": str(args.output_dir.resolve())}))
    return 0 if report["valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
