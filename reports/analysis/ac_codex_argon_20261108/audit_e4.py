#!/usr/bin/env python3
"""Audit a completed E4 smoke/full run against an explicit completed E2 run.

Pin the reviewed E4 source and its selection_metric_ac dependency separately
on the command line. This stdlib-only auditor reuses the generic prediction
auditor and reads only its four permitted completed-run files. It never imports
model code, fits models, changes results, or reads pending/partial runs.

Recorded transform hashes and diagnostics permit consistency checks; the bases
and fitting statistics are not saved and cannot be independently reconstructed
from these outputs. All paired differences are candidate minus reference
(negative favors candidate), descriptive, and concern development scoring rows.
"""

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import re
import statistics
import sys

from analyze_run import AuditError, REPO, audit, guard_path, load_inputs, number, require, token, write_csv
from audit_e2 import ENET_ARMS, EXPECTED_ARMS as E2_ARMS, indexed_predictions
from audit_e3 import common_value, exact_predictions, integer, parameter_summary_checks, unit_index


SPECS = (("mlp_S", "none"), ("mlp_S_pc_out", "pc_out"),
         ("mlp_S_pc_in", "pc_in"), ("mlp_S_rp_out", "rp_out"))
EXPECTED_ARMS = ENET_ARMS + tuple(f"{trajectory}__sel_{selector}"
                                for trajectory, _ in SPECS for selector in ("pooled", "cohort"))
REFERENCE_ARMS = ENET_ARMS + ("mlp_S__sel_pooled", "mlp_S__sel_cohort")
Q, EXTRA_PARAMS, PANEL_SIZE = 16, 4112, 2000
DIAGNOSTIC_LIMITS = {"basis_ortho_max_err": 1e-10, "fit_score_max_abs_mean": 1e-10,
                     "fit_score_max_abs_sd_err": 1e-6}
COMMON_COUNTS = ("n_fit", "n_val", "n_val_cohorts", "n_score", "n_score_cohorts", "n_S", "n_O", "rp_seed")
EN_NUMERIC_FIELDS = ("best_alpha_index", "alpha", "n_nonzero", "chosen_rel_gap", "chosen_iters",
                     "path_not_converged", "path_max_rel_gap", "val_mse_transformed")
NEURAL_EPOCH_FIELDS = ("epochs_run", "best_epoch_pooled", "best_epoch_cohort", "best_epoch")
VALIDATION_FIELDS = ("val_mae_pooled", "val_mae_cohort")
WEIGHT_FIELDS = ("cov_in_fro_norm", "cov_skip_l2_norm")
LIMITATIONS = [
    "The unsaved CpG membership lists, projection bases, fitted centers/scales and context matrices are not reconstructed. Hashes and diagnostics establish recorded consistency only.",
    "Orthonormality and fitting-score standardization bounds describe runner-reported float64 diagnostics before the float32 context cast; this auditor does not recompute them from bases or data.",
    "The completed config records E4 and selection_metric_ac source hashes. A separate reviewed source manifest and launcher verification provide the broader frozen-source provenance, including the CpG-hash helper and MLP implementation. This result auditor can check manifest entries but does not repeat remote before/after source verification or reconstruct the runtime environment.",
    "Matching parameter counts/seeds and synthetic self-check declarations do not independently verify unsaved initial weights, fitting-row provenance, or absence of leakage. Those require source/run provenance review.",
    "Validation predictions and complete epoch/alpha curves are not saved; selected metadata can be checked for consistency and E2 parity, but the entire selection procedure cannot be recomputed.",
    "Units overlap. Comparisons are descriptive development results, with no independent-unit confidence intervals, p-values, robustness claim, or outer-test conclusion.",
]


def boolean(value, context):
    """Read JSON/CSV booleans without treating nonempty 'False' as true."""
    normalized = str(value).lower()
    require(normalized in ("true", "false"), f"Invalid boolean {context}: {value!r}")
    return normalized == "true"


def hash_prefix(value, context):
    """Validate the runner's 16-hex-character SHA256 prefix format."""
    require(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{16}", value) is not None,
            f"Invalid recorded hash prefix for {context}.")
    return value


def source_checks(config, reference_config, expected_script, expected_selection):
    """Compare recorded provenance with two independent CLI launch pins."""
    for name, value in (("E4", expected_script), ("selection_metric_ac", expected_selection)):
        require(re.fullmatch(r"[0-9a-f]{64}", value) is not None,
                f"Expected {name} SHA256 must contain 64 lowercase hex digits.")
    require(config.get("script_sha256") == expected_script, "Recorded E4 source differs from its reviewed launch pin.")
    require(config.get("selection_metric_ac_sha256") == expected_selection,
            "Recorded E4 selection dependency differs from its reviewed launch pin.")
    require(reference_config.get("script_sha256") == expected_selection,
            "E2 reference source differs from the pinned E4 selection dependency.")
    return {"valid": True, "e4_script_sha256": expected_script, "selection_metric_ac_sha256": expected_selection,
            "scope": "Recorded hashes match explicit CLI pins and the completed E2 reference. No source or unsaved bases are reconstructed."}


def manifest_checks(path, expected_script, expected_selection):
    """Optionally tie the two launch pins to the separate frozen-source manifest."""
    if path is None:
        return {"checked": False, "note": "The separate source manifest was not supplied to this result audit. This does not assess the launcher's broader source verification."}
    guard_path(path)
    raw = path.read_bytes()
    manifest = json.loads(raw)
    files = manifest["files"]
    require(isinstance(files, dict), "Source manifest files must be a path-to-SHA256 map.")
    require(all(isinstance(name, str) and isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value)
                for name, value in files.items()), "Invalid source-manifest SHA256 entry.")
    for name, expected in (("src/outside_pc_context_ac.py", expected_script),
                           ("src/selection_metric_ac.py", expected_selection)):
        require(files.get(name) == expected, f"Source manifest disagrees with the explicit launch pin for {name}.")
    dependency_names = ("src/gcn_subset_controls_ac.py", "src/gnn_models.py")
    require(all(name in files for name in dependency_names), "Source manifest lacks the CpG-hash helper or MLP source.")
    return {"checked": True, "valid": True, "path": str(path.resolve()),
            "manifest_sha256": hashlib.sha256(raw).hexdigest(), "recorded_source_files": len(files),
            "e4_and_e2_entries_match_cli_pins": True,
            "additional_recorded_dependencies": {name: files[name] for name in dependency_names},
            "base_commit": manifest.get("base_commit"), "launcher_sha256": manifest.get("launcher_sha256"),
            "note": "This validates manifest structure and its E4/E2 pin agreement. The launcher, separately, verifies all frozen source files before/after execution; this auditor does not reread those source files or reconstruct installed packages."}


def diagnostic_checks(row, label):
    """Validate finite, nonnegative recorded errors against frozen source bounds."""
    for field, bound in DIAGNOSTIC_LIMITS.items():
        value = number(row[field], f"{label} {field}")
        require(0 <= value < bound, f"{label} {field} is outside the frozen diagnostic bound {bound}.")


def config_checks(config):
    """Check the fixed panel/rank and the recorded synthetic self-check schema."""
    for field, expected in (("k", PANEL_SIZE), ("rank_q", Q), ("svd_blas_threads", 4), ("rp_seed_base", 60000)):
        require(integer(config[field], field) == expected, f"Unexpected E4 {field}; this auditor is for the frozen E4 recipe.")
    require(config.get("design_dtype") == "float32", "Unexpected E4 design dtype.")
    for declaration in ("arms", "output_arms"):
        require(isinstance(config.get(declaration), list) and len(config[declaration]) == 11
                and set(config[declaration]) == set(EXPECTED_ARMS), f"Incorrect E4 {declaration} declaration.")
    checks = config.get("self_check")
    require(isinstance(checks, dict), "Missing recorded E4 synthetic self-check.")
    for field, expected in (("n_output_arms", 11), ("rank_q", Q), ("extra_params_count", EXTRA_PARAMS)):
        require(integer(checks[field], field) == expected, f"Incorrect self-check {field}.")
    for field in ("fitting_only_invariance_exact", "initial_forward_exact_match"):
        require(boolean(checks[field], field), f"Recorded self-check failed: {field}.")
    diagnostic_checks(checks, "self-check")
    require(0 <= number(checks["pre_clipping_shared_grad_max_diff"], "initial gradient difference") <= 1e-7,
            "Recorded shared initial-gradient difference exceeds its source tolerance.")
    for field in ("step0_cov_in_grad_max", "step0_cov_skip_grad_max"):
        require(number(checks[field], field) > 1e-4, f"Recorded initial context gradient failed: {field}.")
    return {"valid": True, "rank_q": Q, "context_parameter_increment": EXTRA_PARAMS,
            "note": "Synthetic self-check results are recorded declarations, not tests rerun by this auditor."}


def summary_checks(units, summaries):
    """Recompute parameter, context variance and context-weight norm summaries."""
    checked = parameter_summary_checks(units, summaries)
    for summary in summaries:
        records = [row for row in units if row["arm"] == summary["arm"]]
        for field in ("base_model", "trajectory", "context_kind", "selector"):
            require(summary[field] == common_value(records, field, numeric=False), f"Summary {field} mismatch.")
        for field in ("q", "numerical_repeat"):
            require(number(summary[field], field) == common_value(records, field), f"Summary {field} mismatch.")
        for field in ("var_explained_frac", *WEIGHT_FIELDS):
            if summary["arm"] in ENET_ARMS and field == "var_explained_frac":
                require(summary[field + "_mean"] == summary[field + "_std"] == "",
                        "ElasticNet has no context variance; its summary must be blank.")
                checked += 2
                continue
            values = [number(row[field], field) for row in records]
            require(abs(number(summary[field + "_mean"], field) - statistics.fmean(values)) <= 5.1e-5,
                    f"Summary mean mismatch: {summary['arm']} {field}.")
            if len(values) > 1:
                require(abs(number(summary[field + "_std"], field) - statistics.stdev(values)) <= 5.1e-5,
                        f"Summary SD mismatch: {summary['arm']} {field}.")
            else:
                require(summary[field + "_std"] == "", "A single-unit context summary must have a blank sample SD.")
            checked += 2
    return checked


def structure_checks(config, tables):
    """Check matched input/capacity metadata, transforms and checkpoint reuse."""
    predictions, units, summaries = tables
    indexed, predicted = unit_index(units), indexed_predictions(predictions)
    unit_keys = sorted({(key[1], key[2]) for key in indexed})
    details, same_epoch, same_alpha = [], 0, 0
    for seed, fold in unit_keys:
        records = [row for (arm, s, f), row in indexed.items() if (s, f) == (seed, fold)]
        require(len(records) == 11, f"Expected exactly 11 arm records for {(seed, fold)}.")
        counts = {field: integer(common_value(records, field), field) for field in COMMON_COUNTS}
        require(all(counts[field] > 0 for field in COMMON_COUNTS), "Nonpositive E4 count/seed metadata.")
        require(counts["n_val_cohorts"] <= counts["n_val"] and counts["n_score_cohorts"] <= counts["n_score"],
                "Cohort counts exceed sample counts.")
        n_s, n_o = counts["n_S"], counts["n_O"]
        require(n_s + n_o == PANEL_SIZE and min(n_s, n_o, counts["n_fit"] - 1) >= Q,
                "S/O dimensions must sum to 2000 and support a nondegenerate rank-16 fitting projection.")
        require(counts["rp_seed"] == 60000 + 1000 * integer(seed, "seed") + integer(fold, "fold"),
                "Random-projection seed differs from the fixed unit seed rule.")
        hashes = {part: hash_prefix(common_value(records, "cpg_sha256_" + part, numeric=False), part)
                  for part in ("S", "O")}
        variances = {kind: common_value(records, kind + "_var_explained_frac")
                     for kind in ("pc_out", "pc_in", "rp_out")}
        require(all(0 <= value <= 1 for value in variances.values()), "Explained variance lies outside [0,1].")
        require(variances["pc_out"] + 1.000001e-6 >= variances["rp_out"],
                "Outside rank-16 PCA explains less fitting variance than outside rank-16 RP beyond six-decimal rounding.")
        full = [indexed[arm, seed, fold] for arm in ENET_ARMS]
        original_index = integer(full[0]["best_alpha_index"], "original EN alpha index")
        for row, arm in zip(full, ENET_ARMS):
            require((row["base_model"], row["trajectory"], row["selector"], row["context_kind"])
                    == ("enet", "enet", arm.split("__")[1], "full_enet"), "Incorrect ElasticNet labels.")
            for field, expected in (("q", 0), ("source_dim", PANEL_SIZE), ("n_inputs", PANEL_SIZE),
                                    ("n_params", PANEL_SIZE + 1), ("mseed", -1), ("numerical_repeat", 0)):
                require(integer(row[field], field) == expected, f"Incorrect ElasticNet {field}.")
            require(row["basis_sha256"] == row["transform_sha256"] == "none", "ElasticNet must not declare a context hash.")
            require(all(row[field] == "" for field in ("var_explained_frac", *DIAGNOSTIC_LIMITS)),
                    "ElasticNet context variance/diagnostics must be blank.")
            require(all(number(row[field], field) == 0 for field in WEIGHT_FIELDS), "ElasticNet has no context weights.")
            alpha_index = integer(row["best_alpha_index"], "alpha index")
            require(0 <= alpha_index < 40 and 0 <= integer(row["n_nonzero"], "support") <= PANEL_SIZE,
                    "Invalid ElasticNet alpha index or support size.")
            require(number(row["alpha"], "alpha") > 0 and integer(row["chosen_iters"], "chosen iterations") >= 0,
                    "Invalid ElasticNet alpha or iteration metadata.")
            require(boolean(row["index_changed_vs_mse"], "index_changed_vs_mse") == (alpha_index != original_index),
                    "ElasticNet changed-index flag disagrees with the original selector.")
            boolean(row["chosen_converged"], "chosen_converged")
            require(number(row["chosen_rel_gap"], "chosen gap") <= number(row["path_max_rel_gap"], "path maximum gap"),
                    "Selected EN gap exceeds the reported path maximum.")
            for field in ("val_mse_transformed", *VALIDATION_FIELDS):
                require(number(row[field], field) >= 0, f"Negative ElasticNet validation loss: {field}.")
        require(integer(full[0]["n_nonzero"], "original EN support") == n_s, "Original EN support differs from S.")
        require(0 <= integer(common_value(full, "path_not_converged"), "unconverged alphas") <= 40,
                "Invalid number of unconverged alphas.")
        common_value(full, "path_max_rel_gap")
        for selected, metric in zip(full, ("val_mse_transformed", *VALIDATION_FIELDS)):
            require(number(selected[metric], metric) <= min(number(row[metric], metric) for row in full),
                    f"ElasticNet selected loss is inconsistent among saved alpha choices: {metric}.")
        for left, right in itertools.combinations(ENET_ARMS, 2):
            pair = [(arm, seed, fold) for arm in (left, right)]
            if token(indexed[pair[0]]["best_alpha_index"]) == token(indexed[pair[1]]["best_alpha_index"]):
                same_alpha += 1
                exact_predictions(predicted, *pair)
                for field in ("alpha", "n_nonzero", "chosen_rel_gap", "chosen_iters", "val_mse_transformed", *VALIDATION_FIELDS):
                    common_value([indexed[key] for key in pair], field)
                common_value([indexed[key] for key in pair], "chosen_converged", numeric=False)

        neural_seeds = set()
        for trajectory, kind in SPECS:
            keys = [(trajectory + "__sel_" + selector, seed, fold) for selector in ("pooled", "cohort")]
            paired = [indexed[key] for key in keys]
            pooled, cohort = paired
            q = 0 if kind == "none" else Q
            source_dim = 0 if kind == "none" else n_s if kind == "pc_in" else n_o
            base_params = 257 * n_s + 16770
            for row, selector in zip(paired, ("sel_pooled", "sel_cohort")):
                require((row["base_model"], row["trajectory"], row["context_kind"], row["selector"])
                        == (trajectory, trajectory, kind, selector), "Incorrect neural arm labels.")
                for field, expected in (("q", q), ("source_dim", source_dim), ("n_inputs", n_s + q),
                                        ("n_params", base_params + (EXTRA_PARAMS if q else 0)), ("numerical_repeat", 0)):
                    require(integer(row[field], field) == expected, f"Incorrect {trajectory} {field}.")
                for field in (*VALIDATION_FIELDS, "val_mae", *WEIGHT_FIELDS):
                    require(number(row[field], field) >= 0, f"Negative neural validation loss or weight norm: {field}.")
                require(number(row["val_mae"], "selected validation MAE")
                        == number(row["val_mae_" + selector.removeprefix("sel_")], "selected-scale validation MAE"),
                        "Selected validation MAE alias disagrees with its selector.")
                require(token(row["best_epoch"]) == token(row["best_epoch_" + selector.removeprefix("sel_")]),
                        "Selected epoch alias disagrees with its selector.")
            for field in ("mseed", "epochs_run", "best_epoch_pooled", "best_epoch_cohort", "fit_s", "var_explained_frac", *DIAGNOSTIC_LIMITS):
                common_value(paired, field)
            neural_seeds.add(integer(pooled["mseed"], "mseed"))
            epochs = integer(pooled["epochs_run"], "epochs run")
            require(1 <= epochs <= 150, "Epoch count is outside the frozen trajectory cap.")
            for field in ("best_epoch_pooled", "best_epoch_cohort"):
                require(-1 <= integer(pooled[field], field) < epochs, "Selected epoch is outside the recorded trajectory.")
            changed = token(pooled["best_epoch"]) != token(cohort["best_epoch"])
            require(all(boolean(row["epoch_changed"], "epoch_changed") == changed for row in paired),
                    "Inconsistent epoch_changed flag.")
            require(counts["n_val_cohorts"] != 1 or not changed, "Single-cohort validation must select the same checkpoint.")
            for row, other, metric in ((pooled, cohort, "val_mae_pooled"), (cohort, pooled, "val_mae_cohort")):
                require(number(row[metric], metric) <= number(other[metric], metric) + 1.000001e-4,
                        "Selected checkpoint loss disagrees with the helper's 1e-4 improvement rule.")
            if not changed:
                same_epoch += 1
                exact_predictions(predicted, *keys)
                for field in (*VALIDATION_FIELDS, *WEIGHT_FIELDS):
                    common_value(paired, field)
            basis_hash = common_value(paired, "basis_sha256", numeric=False)
            transform_hash = common_value(paired, "transform_sha256", numeric=False)
            variance = number(pooled["var_explained_frac"], "context variance")
            if kind == "none":
                require(basis_hash == transform_hash == "none" and variance == 0, "Baseline MLP must have no context basis or variance.")
                require(all(number(row[field], field) == 0 for row in paired for field in (*WEIGHT_FIELDS, *DIAGNOSTIC_LIMITS)),
                        "Baseline MLP must have zero context norms and diagnostics.")
            else:
                hash_prefix(basis_hash, kind + " basis")
                hash_prefix(transform_hash, kind + " transform")
                diagnostic_checks(pooled, kind)
                require(variance == variances[kind], "Per-context and common explained-variance fields disagree.")
                for row in paired:
                    if integer(row["best_epoch"], "selected epoch") == -1:
                        require(all(number(row[field], field) == 0 for field in WEIGHT_FIELDS),
                                "An epoch -1 context checkpoint must retain zero initial context weights.")
            details.append({"seed": seed, "fold": fold, "trajectory": trajectory, "context_kind": kind,
                            "n_S": n_s, "n_O": n_o, "q": q, "source_dim": source_dim,
                            "n_inputs": n_s + q, "n_params": integer(pooled["n_params"], "n_params"),
                            "context_parameter_increment": EXTRA_PARAMS if q else 0,
                            "cpg_sha256_S": hashes["S"], "cpg_sha256_O": hashes["O"],
                            "basis_sha256": basis_hash, "transform_sha256": transform_hash,
                            "var_explained_frac": variance, "rp_seed": counts["rp_seed"],
                            **{field: number(pooled[field], field) for field in DIAGNOSTIC_LIMITS},
                            "epochs_run": epochs, "best_epoch_pooled": integer(pooled["best_epoch"], "epoch"),
                            "best_epoch_cohort": integer(cohort["best_epoch"], "epoch"), "epoch_changed": changed})
        require(len(neural_seeds) == 1 and min(neural_seeds) >= 0, "Four neural trajectories must share their initialization seed.")
    return {"valid": True, "units_checked": len(unit_keys), "context_rows": details,
            "same_epoch_pairs_with_exact_predictions": same_epoch, "same_alpha_pairs_with_exact_predictions": same_alpha,
            "summary_fields_checked": summary_checks(units, summaries), "limitations": LIMITATIONS}


def reference_checks(tables, reference_tables):
    """Compare predictions and every applicable shared selector metadata field."""
    current, previous = indexed_predictions(tables[0]), indexed_predictions(reference_tables[0])
    new_units, old_units = unit_index(tables[1]), unit_index(reference_tables[1])
    unit_keys = sorted({(key[1], key[2]) for key in new_units})
    predictions, metadata = [], []
    for arm in REFERENCE_ARMS:
        for seed, fold in unit_keys:
            key = (arm, seed, fold)
            require(key in previous and key in old_units, f"Missing E2 reference arm/unit: {key}.")
            left, right = current[key], previous[key]
            common = set(left) & set(right)
            missing, extra = set(right) - set(left), set(left) - set(right)
            differences = [abs(float(left[s]["pred"]) - float(right[s]["pred"])) for s in common]
            errors = sum(left[s]["cohort"] != right[s]["cohort"] or float(left[s]["age"]) != float(right[s]["age"]) for s in common)
            predictions.append({"arm": arm, "seed": seed, "fold": fold, "matched_rows": len(common),
                                "missing_rows": len(missing), "extra_rows": len(extra), "sample_metadata_errors": errors,
                                "different_predictions": sum(d != 0 for d in differences),
                                "max_absolute_difference": max(differences, default=None),
                                "exact_match": bool(common) and not missing and not extra and not errors and all(d == 0 for d in differences)})
            new, old = new_units[key], old_units[key]
            numeric_fields = ("n_fit", "n_val", "n_val_cohorts", "n_score", "n_score_cohorts", "n_S",
                              "mseed", "numerical_repeat", *VALIDATION_FIELDS, "score_mae", "score_mae_cohort")
            numeric_fields += EN_NUMERIC_FIELDS if arm in ENET_ARMS else (*NEURAL_EPOCH_FIELDS, "val_mae")
            bool_fields = ("chosen_converged", "index_changed_vs_mse") if arm in ENET_ARMS else ("epoch_changed",)
            text_fields = ("base_model", "trajectory", "selector")
            for field in (*numeric_fields, *bool_fields, *text_fields):
                if field in numeric_fields:
                    new_value, old_value = number(new[field], field), number(old[field], field)
                    delta = abs(new_value - old_value)
                elif field in bool_fields:
                    new_value, old_value = boolean(new[field], field), boolean(old[field], field)
                    delta = None
                else:
                    new_value, old_value, delta = new[field], old[field], None
                metadata.append({"arm": arm, "seed": seed, "fold": fold, "field": field,
                                 "e4_value": new[field], "e2_value": old[field], "absolute_difference": delta,
                                 "exact_match": new_value == old_value})
    return {"valid": all(row["exact_match"] for row in predictions + metadata),
            "predictions": predictions, "metadata": metadata,
            "note": "Five deterministic E2 reference arms, including both MLP selectors, must have exact numeric prediction and shared selector metadata parity. Fit wall-clock time is intentionally excluded."}


def main():
    """Validate completed inputs, then create a new audit report directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--e2-run", type=Path, required=True)
    parser.add_argument("--expected-script-sha256", required=True)
    parser.add_argument("--expected-selection-metric-sha256", required=True)
    parser.add_argument("--source-manifest", type=Path,
                        help="Optional separate frozen-source manifest; only the manifest itself is read.")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        guard_path(args.output_dir)
        require(not args.output_dir.exists() and not args.output_dir.resolve().is_relative_to(REPO / "results"),
                "Choose a new audit directory outside results/.")
        run, config, tables = load_inputs(args.run)
        ref_run, ref_config, ref_tables = load_inputs(args.e2_run)
        hashes = source_checks(config, ref_config, args.expected_script_sha256, args.expected_selection_metric_sha256)
        provenance = manifest_checks(args.source_manifest, args.expected_script_sha256, args.expected_selection_metric_sha256)
        configuration = config_checks(config)
        ref_report, _, _ = audit(ref_config, ref_tables, overrides={"arms": list(E2_ARMS)})
        report, recomputed, pairs = audit(config, tables, overrides={"arms": list(EXPECTED_ARMS)},
                                         references=[ENET_ARMS[0], "mlp_S__sel_pooled", "mlp_S__sel_cohort",
                                                     "mlp_S_pc_in__sel_pooled", "mlp_S_pc_in__sel_cohort",
                                                     "mlp_S_rp_out__sel_pooled", "mlp_S_rp_out__sel_cohort"])
        structure = structure_checks(config, tables)
        parity = reference_checks(tables, ref_tables)
        report.update(run=str(run), e2_run=str(ref_run), source_hash_checks=hashes, source_manifest_checks=provenance,
                      configuration_checks=configuration,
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
    for name, rows in (("recomputed_units", recomputed), ("paired", pairs), ("context_checks", structure["context_rows"]),
                       ("e2_prediction_parity", parity["predictions"]), ("e2_unit_parity", parity["metadata"])):
        write_csv(args.output_dir / (name + ".csv"), rows)
    print(json.dumps({"valid": report["valid"], "prediction_rows": report["prediction_rows"],
                      "validated_arm_units": report["validated_arm_units"], "e2_exact_parity": parity["valid"],
                      "same_epoch_pairs": structure["same_epoch_pairs_with_exact_predictions"],
                      "output_dir": str(args.output_dir.resolve())}))
    return 0 if report["valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
