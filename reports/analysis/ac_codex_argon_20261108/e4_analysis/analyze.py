#!/usr/bin/env python3
"""Analyze completed, audited 15-unit E4 results under the frozen C021 rule.

Require the full configuration and a passing e4_audit before opening score
tables. Refuse smoke runs. Differences are candidate minus reference (negative
is better); means, SDs and seed breakdowns describe overlapping development
units. No best-score selection, inferential confidence interval or p-value.

Usage after the full run and audit finish:
  python analyze.py RESULTS --audit-dir E4_AUDIT --output-dir NEW_REPORT_DIR
The script directory is the default output, provided report files do not exist.
"""

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import statistics
import sys

SESSION = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SESSION))
from analyze_run import AuditError, INPUT_NAMES, REPO, audit, guard_path, load_inputs, number, require, token, write_csv
from audit_e2 import indexed_predictions
from audit_e3 import integer, unit_index
from audit_e4 import EXPECTED_ARMS, config_checks, structure_checks

E4_SHA = "4fbf81be6f7afd4e4e28cb8dde183c9e99ce150b6c17e1315522f8fbca62d786"
E2_SHA = "acb5263090eb0cac9fddf38533075c5c8542fe8e67a50f58de0235a5aaf4c8cd"
ORIGINAL_MLP_DISPLAY = 3.603146
ORIGINAL_MLP = "mlp_S__sel_pooled"
SELECTORS = ("cohort", "pooled")
SCALES = ("score_mae_cohort", "score_mae")
TRAJECTORIES = ("mlp_S", "mlp_S_pc_out", "mlp_S_pc_in", "mlp_S_rp_out")
CANDIDATES = ("pc_out", "rp_out")
REPORT_NAMES = ("README.md", "decision.json", "arm_summary.csv", "paired_units.csv", "paired_summary.csv",
                "paired_seed_means.csv", "context_units.csv", "context_summary.csv", "transform_summary.csv",
                "checkpoint_pairs.csv", "coverage.csv", "manifest.json")


def digest(path):
    """Hash one explicitly allowed input or analysis source."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def full_grid(config):
    """Refuse partial/smoke configurations before loading performance."""
    require(isinstance(config, dict), "E4 config must be an object.")
    require(config.get("script_sha256") == E4_SHA and config.get("selection_metric_ac_sha256") == E2_SHA,
            "Analysis is fixed to the reviewed E4 source and frozen E2 helper.")
    for field, expected in (("seeds", {"0", "1", "2"}), ("folds", {"0", "1", "2", "3", "4"})):
        actual = config.get(field)
        require(isinstance(actual, list) and len(actual) == len(expected) and {token(v) for v in actual} == expected,
                "E4 analysis requires all 15 predefined units; partial/smoke results are refused.")
    config_checks(config)


def load_full_audited_run(run_path, audit_dir):
    """Require full completion and its passing audit before opening score tables."""
    guard_path(run_path)
    run = run_path.resolve()
    require(run.is_relative_to(REPO / "results") and "_ac" in run.name and "smoke" not in run.name.lower(),
            "Use the completed full AC E4 folder, never a smoke folder.")
    config_path = run / "config.json"
    guard_path(config_path)
    require(config_path.resolve().parent == run, "External config symlink refused.")
    # The frozen E4 runner writes config.json after all final result tables.
    initial_config = json.loads(config_path.read_text())
    full_grid(initial_config)
    guard_path(audit_dir)
    require("smoke" not in str(audit_dir).lower(), "A smoke audit cannot authorize this analysis.")
    audit_path = audit_dir.resolve() / "audit.json"
    guard_path(audit_path)
    require(audit_path.resolve().parent == audit_dir.resolve(), "External audit symlink refused.")
    approved = json.loads(audit_path.read_text())
    require(approved.get("valid") is True and approved.get("run") == str(run), "A passing audit for this exact run is required.")
    require(approved.get("expected_units") == 15 and approved.get("validated_arm_units") == 165
            and len(approved.get("arms", [])) == 11 and set(approved["arms"]) == set(EXPECTED_ARMS),
            "The required audit must cover all 15 units and 165 arm-unit results.")
    require(approved.get("e2_reference_checks", {}).get("valid") is True
            and approved.get("structure_checks", {}).get("valid") is True,
            "All structural checks and five exact E2 references must pass.")
    require(approved.get("source_hash_checks", {}).get("e4_script_sha256") == E4_SHA
            and approved.get("source_hash_checks", {}).get("selection_metric_ac_sha256") == E2_SHA,
            "Audit source pins differ from the frozen specification.")
    loaded_run, config, tables = load_inputs(run)
    require(config == initial_config, "Config changed during loading.")
    current, _, _ = audit(config, tables, overrides={"arms": list(EXPECTED_ARMS)})
    structural = structure_checks(config, tables)
    require(current["expected_units"] == 15 and current["validated_arm_units"] == 165
            and current["prediction_rows"] == approved["prediction_rows"] and structural["units_checked"] == 15,
            "Current completeness differs from the passing full audit.")
    return loaded_run, config, tables, audit_path


def stats(values):
    """Return descriptive mean/sample SD/range, without inferential uncertainty."""
    return {"mean": statistics.fmean(values), "sd": statistics.stdev(values) if len(values) > 1 else None,
            "min": min(values), "max": max(values)}


def arm_summaries(predictions, units):
    """Separate equal-unit means from sample-occurrence weighted pooled MAE."""
    output = []
    for arm in EXPECTED_ARMS:
        rows = [row for row in units if row["arm"] == arm]
        require(len(rows) == 15, f"Incomplete arm: {arm}.")
        pred_rows = [row for row in predictions if row["arm"] == arm]
        counts = [integer(row["n_score"], "scoring samples") for row in rows]
        result = {"arm": arm, "base_model": rows[0]["base_model"], "selector": rows[0]["selector"],
                  "n_units": len(rows), "sample_unit_occurrences": sum(counts),
                  "distinct_sample_ids": len({row["SampleID"] for row in pred_rows}),
                  "distinct_scoring_cohorts": len({row["cohort"] for row in pred_rows}),
                  "mean_n_params": statistics.fmean(number(row["n_params"], "parameters") for row in rows)}
        for scale in SCALES:
            result.update({f"{scale}_unit_{name}": value
                           for name, value in stats([number(row[scale], scale) for row in rows]).items()})
        result["score_mae_sample_occurrence_weighted"] = sum(
            number(row["score_mae"], "pooled MAE") * count for row, count in zip(rows, counts)
        ) / sum(counts)
        output.append(result)
    return output


def contrast_specs():
    """Define all comparisons before observing values; preserve both candidates."""
    specs = []
    for selector in SELECTORS:
        suffix = "__sel_" + selector
        matched_en = "enet__sel_cohort_mae" if selector == "cohort" else "enet__sel_pooled_mae"
        for candidate in CANDIDATES:
            arm = "mlp_S_" + candidate + suffix
            specs.extend(((candidate + "_vs_matched_MLP", selector, arm, "mlp_S" + suffix),
                          (candidate + "_vs_inside_PC", selector, arm, "mlp_S_pc_in" + suffix)))
        specs.extend((("outside_PC_vs_outside_RP", selector, "mlp_S_pc_out" + suffix, "mlp_S_rp_out" + suffix),
                      ("inside_PC_vs_matched_MLP", selector, "mlp_S_pc_in" + suffix, "mlp_S" + suffix)))
        for trajectory in TRAJECTORIES:
            specs.extend(((trajectory + "_vs_matched_EN", selector, trajectory + suffix, matched_en),
                          (trajectory + "_vs_original_EN", selector, trajectory + suffix, "enet__sel_pooled_mse")))
        if selector == "cohort":
            for candidate in CANDIDATES:
                specs.append((candidate + "_vs_original_pooled_MLP", selector,
                              "mlp_S_" + candidate + suffix, ORIGINAL_MLP))
    for trajectory in TRAJECTORIES:
        specs.append((trajectory + "_selector_change", "cohort_minus_pooled",
                      trajectory + "__sel_cohort", trajectory + "__sel_pooled"))
    specs.extend((("EN_pooled_MAE_vs_original_MSE", "EN_selection", "enet__sel_pooled_mae", "enet__sel_pooled_mse"),
                  ("EN_cohort_MAE_vs_original_MSE", "EN_selection", "enet__sel_cohort_mae", "enet__sel_pooled_mse"),
                  ("EN_cohort_MAE_vs_pooled_MAE", "EN_selection", "enet__sel_cohort_mae", "enet__sel_pooled_mae")))
    return specs


def paired_tables(units):
    """Compute matched differences for 15 units and each fixed seed's five folds."""
    indexed = unit_index(units)
    pairs, summaries, seed_means = [], [], []
    for contrast, selector, arm, reference in contrast_specs():
        for scale in SCALES:
            common = dict(contrast=contrast, selector=selector, scale=scale, arm=arm, reference=reference)
            rows = []
            for seed in ("0", "1", "2"):
                for fold in ("0", "1", "2", "3", "4"):
                    a, b = indexed[arm, seed, fold], indexed[reference, seed, fold]
                    left, right = number(a[scale], scale), number(b[scale], scale)
                    rows.append(dict(common, seed=seed, fold=fold, candidate_mae=left, reference_mae=right,
                                     difference_candidate_minus_reference=left - right))
            pairs.extend(rows)
            deltas = [row["difference_candidate_minus_reference"] for row in rows]
            summaries.append(dict(common, n_units=15,
                **{"difference_" + key: value for key, value in stats(deltas).items()},
                candidate_lower_units=sum(d < 0 for d in deltas), exact_tie_units=sum(d == 0 for d in deltas),
                candidate_higher_units=sum(d > 0 for d in deltas)))
            for seed in ("0", "1", "2"):
                values = [row["difference_candidate_minus_reference"] for row in rows if row["seed"] == seed]
                seed_means.append(dict(common, seed=seed, n_units=5,
                    **{"difference_" + key: value for key, value in stats(values).items()},
                    candidate_lower_units=sum(d < 0 for d in values), exact_tie_units=sum(d == 0 for d in values)))
    return pairs, summaries, seed_means


def decide(arm_rows):
    """Apply strict unrounded C021 inequalities; retain both if both qualify."""
    indexed = {row["arm"]: row for row in arm_rows}
    metric = "score_mae_cohort_unit_mean"
    original = indexed[ORIGINAL_MLP][metric]
    require(abs(original - ORIGINAL_MLP_DISPLAY) <= 5.1e-7,
            "Original pooled MLP does not reproduce the documented 3.603146 cohort-MAE reference.")
    primary, sensitivity = [], []
    for selector, target in (("cohort", primary), ("pooled", sensitivity)):
        suffix = "__sel_" + selector
        mlp, inside = indexed["mlp_S" + suffix][metric], indexed["mlp_S_pc_in" + suffix][metric]
        for candidate in CANDIDATES:
            score = indexed["mlp_S_" + candidate + suffix][metric]
            target.append({"candidate": candidate, "selector": selector, "mean_unit_cohort_mae": score,
                "difference_vs_matched_MLP": score - mlp, "difference_vs_inside_PC": score - inside,
                "lower_than_matched_MLP": score < mlp, "lower_than_inside_PC": score < inside,
                "below_both": score < mlp and score < inside,
                "difference_vs_original_pooled_MLP": score - original,
                "lower_than_original_pooled_MLP": score < original})
    retained = [row["candidate"] for row in primary if row["below_both"]]
    pc, rp = (indexed["mlp_S_" + candidate + "__sel_cohort"][metric] for candidate in CANDIDATES)
    return {"rule": "C021: cohort-selected candidate mean unit cohort-MAE strictly below both matched MLP-S and inside-PC control",
            "scale": "equal mean across 15 units of each unit's equal-cohort MAE, in years",
            "difference_sign": "candidate minus reference; negative favors candidate",
            "primary_candidates": primary, "retained_candidates_in_prespecified_order": retained,
            "branch": "eligible_to_propose_frozen_rotation_check" if retained else "stop_fixed_rank_branch",
            "both_candidates_retained_if_both_qualify": True,
            "pc_out_minus_rp_out": pc - rp, "pc_out_below_rp_out": pc < rp,
            "PCA_specific_development_criterion_met": primary[0]["below_both"] and pc < rp,
            "pooled_selector_sensitivity_not_used_for_advancement": sensitivity,
            "original_pooled_MLP_mean_unit_cohort_mae": original,
            "original_pooled_MLP_is_additional_reference_not_new_advancement_rule": True,
            "scope": "Overlapping reused development units. Advancement inequalities are not statistical significance or confirmation of generalization.",
            "next_step_requires_separate_agreement": True}


def context_tables(predictions, units):
    """Report checkpoint, engagement and transform diagnostics without causal claims."""
    numeric = ("n_S", "n_O", "q", "source_dim", "n_inputs", "n_params", "epochs_run", "best_epoch",
               "best_epoch_pooled", "best_epoch_cohort", "var_explained_frac", "cov_in_fro_norm", "cov_skip_l2_norm",
               "basis_ortho_max_err", "fit_score_max_abs_mean", "fit_score_max_abs_sd_err",
               "val_mae_pooled", "val_mae_cohort", "n_val_cohorts", "n_score_cohorts")
    contexts = []
    for row in units:
        if row["trajectory"] not in TRAJECTORIES:
            continue
        contexts.append({**{key: row[key] for key in ("arm", "trajectory", "selector", "context_kind", "basis_sha256", "transform_sha256")},
            "seed": token(row["seed"]), "fold": token(row["fold"]),
            "epoch_changed": str(row["epoch_changed"]).lower() == "true",
            **{field: number(row[field], field) for field in numeric}})
    summaries = []
    for trajectory in TRAJECTORIES:
        for selector in SELECTORS:
            arm = trajectory + "__sel_" + selector
            rows = [row for row in contexts if row["arm"] == arm]
            result = {"arm": arm, "trajectory": trajectory, "selector": selector, "n_units": len(rows),
                "selected_epoch_minus_one_units": sum(row["best_epoch"] == -1 for row in rows),
                "selector_epoch_changed_units": sum(row["epoch_changed"] for row in rows),
                "epochs_reached_cap_units": sum(row["epochs_run"] == 150 for row in rows),
                "both_reported_context_norms_zero_units": sum(row["cov_in_fro_norm"] == row["cov_skip_l2_norm"] == 0 for row in rows)}
            for field in ("best_epoch", "epochs_run", "cov_in_fro_norm", "cov_skip_l2_norm", "var_explained_frac"):
                result.update({field + "_" + name: value for name, value in stats([row[field] for row in rows]).items()})
            summaries.append(result)
    transforms = []
    for kind in ("pc_out", "pc_in", "rp_out"):
        rows = [row for row in contexts if row["context_kind"] == kind and row["selector"] == "sel_cohort"]
        result = {"context_kind": kind, "n_units": len(rows), "rank_q": 16}
        for field in ("n_S", "n_O", "source_dim", "var_explained_frac"):
            result.update({field + "_" + name: value for name, value in stats([row[field] for row in rows]).items()})
        for field in ("basis_ortho_max_err", "fit_score_max_abs_mean", "fit_score_max_abs_sd_err"):
            result[field + "_maximum"] = max(row[field] for row in rows)
        transforms.append(result)
    pred_index, meta = indexed_predictions(predictions), unit_index(units)
    checkpoints = []
    for trajectory in TRAJECTORIES:
        for seed in ("0", "1", "2"):
            for fold in ("0", "1", "2", "3", "4"):
                pkey, ckey = (trajectory + "__sel_pooled", seed, fold), (trajectory + "__sel_cohort", seed, fold)
                pooled, cohort = meta[pkey], meta[ckey]
                differences = [abs(float(pred_index[ckey][sid]["pred"]) - float(pred_index[pkey][sid]["pred"]))
                               for sid in pred_index[pkey]]
                checkpoints.append({"trajectory": trajectory, "seed": seed, "fold": fold,
                    "best_epoch_pooled": integer(pooled["best_epoch"], "pooled epoch"),
                    "best_epoch_cohort": integer(cohort["best_epoch"], "cohort epoch"),
                    "epochs_run": integer(pooled["epochs_run"], "epochs run"),
                    "epoch_changed": token(pooled["best_epoch"]) != token(cohort["best_epoch"]),
                    "mean_absolute_prediction_difference": statistics.fmean(differences),
                    "max_absolute_prediction_difference": max(differences),
                    "cohort_selected_minus_pooled_selected_score_cohort_mae": number(cohort["score_mae_cohort"], "MAE") - number(pooled["score_mae_cohort"], "MAE")})
    return contexts, summaries, transforms, checkpoints


def coverage_table(units):
    """Describe validation/scoring cohort counts once per unit."""
    rows = [row for row in units if row["arm"] == ORIGINAL_MLP]
    return [{"seed": token(row["seed"]), "fold": token(row["fold"]),
             **{field: integer(row[field], field) for field in
                ("n_fit", "n_val", "n_val_cohorts", "n_score", "n_score_cohorts", "n_S", "n_O")}}
            for row in sorted(rows, key=lambda row: (int(float(row["seed"])), int(float(row["fold"]))))]


def render_report(decision, arm_rows, pairs, seed_rows, contexts, transforms, coverage):
    """Render the fixed decision, paired evidence, diagnostics and interpretation limits."""
    retained = decision["retained_candidates_in_prespecified_order"]
    outcome = ("Eligible to propose a separately agreed frozen rotation check: " + ", ".join(retained) + ".") if retained else (
        "Neither outside summary satisfies C021; stop this fixed-rank branch.")
    lines = ["# E4: fixed 16-dimensional outside-context analysis", "", outcome, "",
        "The primary rule compares each cohort-selected outside candidate with both cohort-selected MLP-S and the matched-capacity inside-PC control, using mean unit cohort-MAE. Both qualifying candidates are retained. Decisions use unrounded values; displayed values are rounded. No candidate is chosen by having the lowest score.", "",
        "| Candidate | Cohort MAE | Δ vs matched MLP | Δ vs inside PC | Below both | Δ vs original pooled MLP |",
        "|---|---:|---:|---:|:---:|---:|"]
    for row in decision["primary_candidates"]:
        lines.append(f"| {row['candidate']} | {row['mean_unit_cohort_mae']:.6f} | {row['difference_vs_matched_MLP']:+.6f} | {row['difference_vs_inside_PC']:+.6f} | {row['below_both']} | {row['difference_vs_original_pooled_MLP']:+.6f} |")
    lines += ["", "Differences are candidate minus reference; negative favors the candidate. The additional original pooled-selected MLP reference has mean unit cohort-MAE "
              f"{decision['original_pooled_MLP_mean_unit_cohort_mae']:.6f}; it does not replace the frozen advancement rule.", "",
              f"Cohort-selected outside PC minus outside RP: {decision['pc_out_minus_rp_out']:+.6f} years. PCA-specific development criterion met: {decision['PCA_specific_development_criterion_met']}. This additionally requires outside PC to pass both primary controls.", "",
              "All 11 arms and both scoring scales are reported below. ‘Unit pooled’ averages the 15 within-unit sample-weighted MAEs equally; it differs from pooling all sample occurrences. Sample-occurrence weighted results are in arm_summary.csv. CSV SDs describe overlapping units and are not inferential uncertainty estimates.", "",
              "| Arm | Mean unit cohort MAE | Mean unit pooled MAE |", "|---|---:|---:|"]
    for row in arm_rows:
        lines.append(f"| {row['arm']} | {row['score_mae_cohort_unit_mean']:.6f} | {row['score_mae_unit_mean']:.6f} |")
    lines += ["", "Pooled-selector sensitivity does not change advancement:", "",
              "| Candidate | Δ vs pooled-selected MLP | Δ vs pooled-selected inside PC | Below both |",
              "|---|---:|---:|:---:|"]
    for row in decision["pooled_selector_sensitivity_not_used_for_advancement"]:
        lines.append(f"| {row['candidate']} | {row['difference_vs_matched_MLP']:+.6f} | {row['difference_vs_inside_PC']:+.6f} | {row['below_both']} |")
    lines += ["", "Primary paired differences by seed (five folds per seed):", "",
              "| Contrast | Seed 0 | Seed 1 | Seed 2 | All 15 units |", "|---|---:|---:|---:|---:|"]
    chosen = ("pc_out_vs_matched_MLP", "pc_out_vs_inside_PC", "rp_out_vs_matched_MLP", "rp_out_vs_inside_PC", "outside_PC_vs_outside_RP")
    for contrast in chosen:
        rows = [row for row in seed_rows if row["contrast"] == contrast and row["selector"] == "cohort" and row["scale"] == "score_mae_cohort"]
        overall = next(row for row in pairs if row["contrast"] == contrast and row["selector"] == "cohort" and row["scale"] == "score_mae_cohort")
        values = [next(row["difference_mean"] for row in rows if row["seed"] == seed) for seed in ("0", "1", "2")]
        lines.append(f"| {contrast} | {values[0]:+.6f} | {values[1]:+.6f} | {values[2]:+.6f} | {overall['difference_mean']:+.6f} |")
    lines += ["", "Context engagement and selected checkpoints:", "",
              "| Arm | Epoch −1 selections / 15 | Mean selected epoch | Mean input-weight norm | Mean skip-weight norm |",
              "|---|---:|---:|---:|---:|"]
    for row in contexts:
        lines.append(f"| {row['arm']} | {row['selected_epoch_minus_one_units']} | {row['best_epoch_mean']:.2f} | {row['cov_in_fro_norm_mean']:.6f} | {row['cov_skip_l2_norm_mean']:.6f} |")
    lines += ["", "Fitting variance captured before context-score standardization:", "",
              "| Context | Mean fraction | Minimum | Maximum |", "|---|---:|---:|---:|"]
    for row in transforms:
        lines.append(f"| {row['context_kind']} | {row['var_explained_frac_mean']:.6f} | {row['var_explained_frac_min']:.6f} | {row['var_explained_frac_max']:.6f} |")
    lines += ["", f"Coverage: 15 units, 165 arm-unit results; validation cohort counts range {min(r['n_val_cohorts'] for r in coverage)}–{max(r['n_val_cohorts'] for r in coverage)} and scoring cohort counts {min(r['n_score_cohorts'] for r in coverage)}–{max(r['n_score_cohorts'] for r in coverage)}. All paired contrasts retain every unit.", "",
        "Weight norms indicate engagement, not a predictive mechanism. Norms are recorded to six decimals, so a reported zero after training need not be exactly zero. Hashes and numerical bounds do not reconstruct unsaved bases. Capturing more fitting variance does not itself establish age relevance or study robustness.", "",
        "These are reused development splits with overlapping samples and cohorts. No independent-unit CI, p-value, equivalence claim, or final outer-test conclusion is supplied. Failure concerns these fixed rank-16 summaries and this fitting procedure; it does not establish that all excluded CpGs lack useful information. Any later rotation study needs separate agreement and must refit preprocessing, screening, original support, transforms and models on each rotation's fitting rows.", ""]
    return "\n".join(lines)


def main():
    """Validate full audited inputs and write new artifacts for fixed comparisons."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--audit-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    try:
        guard_path(args.output_dir)
        require(not args.output_dir.resolve().is_relative_to(REPO / "results"), "Analysis outputs must be outside results/.")
        require(all(not (args.output_dir / name).exists() for name in REPORT_NAMES), "Report files already exist; choose a new directory.")
        run, config, tables, audit_path = load_full_audited_run(args.run, args.audit_dir)
        predictions, units, _ = tables
        arms = arm_summaries(predictions, units)
        paired_units, paired_summary, seeds = paired_tables(units)
        decision = decide(arms)
        context_units, context_summary, transforms, checkpoints = context_tables(predictions, units)
        coverage = coverage_table(units)
        report = render_report(decision, arms, paired_summary, seeds, context_summary, transforms, coverage)
        manifest = {"run": str(run), "audit": str(audit_path), "audit_sha256": digest(audit_path),
                    "input_sha256": {name: digest(run / name) for name in INPUT_NAMES},
                    "analysis_sha256": digest(Path(__file__).resolve()), "source_sha256": E4_SHA,
                    "selection_metric_sha256": E2_SHA, "generated_at_UTC": dt.datetime.now(dt.timezone.utc).isoformat(),
                    "units": 15, "arm_units": 165, "prediction_rows": len(predictions),
                    "decision_rule": "C021", "no_smoke_performance_read": True,
                    "passing_e4_audit_required": True, "current_metrics_recomputed": True,
                    "note": "Hashes bind this analysis to completed inputs. The existing audit stored no input hashes; current completeness, metric and structural checks were repeated here."}
    except (AuditError, OSError, ValueError, KeyError, TypeError, StopIteration) as exc:
        print(json.dumps({"valid": False, "error": str(exc)}), file=sys.stderr)
        return 2
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("arm_summary", arms), ("paired_units", paired_units), ("paired_summary", paired_summary),
                       ("paired_seed_means", seeds), ("context_units", context_units), ("context_summary", context_summary),
                       ("transform_summary", transforms), ("checkpoint_pairs", checkpoints), ("coverage", coverage)):
        write_csv(args.output_dir / (name + ".csv"), rows)
    for name, value in (("decision", decision), ("manifest", manifest)):
        with (args.output_dir / (name + ".json")).open("x") as handle:
            json.dump(value, handle, indent=2, allow_nan=False)
            handle.write("\n")
    with (args.output_dir / "README.md").open("x") as handle:
        handle.write(report)
    print(json.dumps({"valid": True, "units": 15, "arm_units": 165,
                      "retained_candidates": decision["retained_candidates_in_prespecified_order"],
                      "branch": decision["branch"], "output_dir": str(args.output_dir.resolve())}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
