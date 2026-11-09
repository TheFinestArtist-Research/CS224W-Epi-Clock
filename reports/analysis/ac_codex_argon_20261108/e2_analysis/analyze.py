#!/usr/bin/env python3
"""Recompute and describe the completed, frozen E2 comparison without fitting.

All score vectors contain one value per reused seed/fold unit. Numerical GCN
repeats are shown individually and as a mean of execution errors within each
unit, never as extra independent units or a prediction ensemble. No CIs or
p-values are calculated. Existing analysis files are never overwritten.
"""

import argparse
import csv
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from analyze_run import REPO, audit, guard_path, load_inputs, number, require, token
from audit_e2 import ENET_ARMS, EXPECTED_ARMS, TRAJECTORIES


SOURCE_SHA256 = "acb5263090eb0cac9fddf38533075c5c8542fe8e67a50f58de0235a5aaf4c8cd"
SCALES = ("score_mae", "score_mae_cohort")
TIE_TOLERANCE = 1e-7


def as_int(value):
    """Read integer-valued CSV metadata."""
    parsed = number(value, "integer metadata")
    require(parsed.is_integer(), f"Not an integer: {value}")
    return int(parsed)


def flag(value):
    """Read a serialized boolean without treating 'False' as truthy."""
    require(str(value).lower() in ("true", "false"), f"Invalid boolean: {value}")
    return str(value).lower() == "true"


def vector_summary(values, seeds):
    """Summarize a paired vector descriptively, with each fold seed explicit."""
    out = {"n_units": len(values), "mean": statistics.fmean(values.values()),
           "negative_units": sum(v < -TIE_TOLERANCE for v in values.values()),
           "positive_units": sum(v > TIE_TOLERANCE for v in values.values()),
           "near_zero_units": sum(abs(v) <= TIE_TOLERANCE for v in values.values())}
    for seed in seeds:
        out[f"seed_{seed}_mean"] = statistics.fmean(v for u, v in values.items() if u[0] == seed)
    return out


def write_table(path, rows):
    """Write one new table with full float precision and a stable column union."""
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def analyze(config, tables):
    """Recompute prediction errors, then build matched descriptive contrasts."""
    require(config.get("script_sha256") == SOURCE_SHA256, "This analysis describes the frozen E2 source, not another recipe.")
    verified, recomputed, _ = audit(config, tables, overrides={"arms": list(EXPECTED_ARMS)})
    raw = {(token(r["seed"]), token(r["fold"]), r["arm"]): r for r in tables[1]}
    metrics = {(r["seed"], r["fold"], r["arm"]): r for r in recomputed}
    units = sorted({(r["seed"], r["fold"]) for r in recomputed})
    seeds = sorted({u[0] for u in units})
    require(len(units) == 15 and seeds == ["0", "1", "2"], "Expected the full 15-unit E2 run.")
    vectors = {(arm, scale): {u: metrics[*u, arm][scale] for u in units}
               for arm in EXPECTED_ARMS for scale in SCALES}

    derived = []
    for model in ("gcn_S", "gcn_rewired_S"):
        for selector in ("sel_pooled", "sel_cohort"):
            label = model + "_execution_mean__" + selector
            for scale in SCALES:
                values = {u: statistics.fmean(vectors[f"{model}_rep{rep}__{selector}", scale][u]
                                               for rep in (0, 1)) for u in units}
                vectors[label, scale] = values
                derived.append({"derived_model": label, "scale": scale,
                                "aggregation": "mean of two execution errors within each unit; not a prediction ensemble",
                                **vector_summary(values, seeds)})

    def pair(arm, reference, category):
        """Return paired arm-minus-reference differences on both distinct scales."""
        return [{"category": category, "arm": arm, "reference": reference, "scale": scale,
                 **vector_summary({u: vectors[arm, scale][u] - vectors[reference, scale][u] for u in units}, seeds)}
                for scale in SCALES]

    arm_means = []
    for arm in EXPECTED_ARMS:
        for scale in SCALES:
            values = vector_summary(vectors[arm, scale], seeds)
            arm_means.append({"arm": arm, "scale": scale,
                              **{k: v for k, v in values.items() if not k.endswith("_units") or k == "n_units"}})
    selector_effects = []
    for trajectory in TRAJECTORIES:
        selector_effects += pair(trajectory + "__sel_cohort", trajectory + "__sel_pooled", "neural_same_trajectory_selector")
    for arm, reference in ((ENET_ARMS[1], ENET_ARMS[0]), (ENET_ARMS[2], ENET_ARMS[0]), (ENET_ARMS[2], ENET_ARMS[1])):
        selector_effects += pair(arm, reference, "elasticnet_same_path_selector")

    comparison_models = list(TRAJECTORIES) + ["gcn_S_execution_mean", "gcn_rewired_S_execution_mean"]
    matched, graph_controls, repeat_differences = [], [], []
    for selector in ("sel_pooled", "sel_cohort"):
        mlp = "mlp_S__" + selector
        enet = ENET_ARMS[1] if selector == "sel_pooled" else ENET_ARMS[2]
        matched += pair(enet, mlp, "same_validation_MAE_definition")
        for model in comparison_models:
            arm = model + "__" + selector
            if arm != mlp:
                matched += pair(arm, mlp, "same_validation_MAE_definition")
            matched += pair(arm, enet, "same_validation_MAE_definition")
        graph_controls += pair("gate_out_S__" + selector, "gate_out_rewired_S__" + selector, "outside_graph_control")
        for rep in (0, 1):
            real = f"gcn_S_rep{rep}__{selector}"
            graph_controls += pair(real, f"gcn_rewired_S_rep{rep}__{selector}", "GCN_same_numerical_repeat")
            graph_controls += pair(real, "gcn_empty_S__" + selector, "GCN_empty_control")
        graph_controls += pair("gcn_S_execution_mean__" + selector, "gcn_rewired_S_execution_mean__" + selector,
                               "GCN_mean_of_execution_errors")
        graph_controls += pair("gcn_S_execution_mean__" + selector, "gcn_empty_S__" + selector,
                               "GCN_mean_of_execution_errors")
        for model in ("gcn_S", "gcn_rewired_S"):
            repeat_differences += pair(f"{model}_rep1__{selector}", f"{model}_rep0__{selector}",
                                       "same_seed_settings_different_numerical_execution")

    gap_did = []
    for model in comparison_models:
        if not model.startswith("gcn"):
            continue
        for scale in SCALES:
            gaps = {selector: {u: vectors[model + "__" + selector, scale][u]
                                  - vectors["mlp_S__" + selector, scale][u] for u in units}
                    for selector in ("sel_pooled", "sel_cohort")}
            delta = {u: gaps["sel_cohort"][u] - gaps["sel_pooled"][u] for u in units}
            gap_did.append({"model": model, "scale": scale,
                            "gap_under_pooled_selection": statistics.fmean(gaps["sel_pooled"].values()),
                            "gap_under_cohort_selection": statistics.fmean(gaps["sel_cohort"].values()),
                            "definition": "(GCN_cohort-MLP_cohort)-(GCN_pooled-MLP_pooled); negative narrows the GCN gap",
                            **vector_summary(delta, seeds)})

    epoch_changes = []
    for trajectory in TRAJECTORIES:
        for group in ["all", *seeds]:
            selected = [u for u in units if group == "all" or u[0] == group]
            pooled = [raw[*u, trajectory + "__sel_pooled"] for u in selected]
            cohort = [raw[*u, trajectory + "__sel_cohort"] for u in selected]
            changes = [as_int(c["best_epoch"]) - as_int(p["best_epoch"]) for p, c in zip(pooled, cohort)]
            require(all(flag(c["epoch_changed"]) == (d != 0) for c, d in zip(cohort, changes)), "Epoch-change flag disagrees.")
            epoch_changes.append({"trajectory": trajectory, "fold_seed": group, "n_units": len(selected),
                                  "selected_epoch_changed": sum(d != 0 for d in changes),
                                  "cohort_selector_earlier": sum(d < 0 for d in changes),
                                  "cohort_selector_later": sum(d > 0 for d in changes),
                                  "same_epoch": sum(d == 0 for d in changes),
                                  "pooled_initial_checkpoint": sum(as_int(p["best_epoch"]) == -1 for p in pooled),
                                  "cohort_initial_checkpoint": sum(as_int(c["best_epoch"]) == -1 for c in cohort),
                                  "epochs_run_mean": statistics.fmean(as_int(p["epochs_run"]) for p in pooled),
                                  "trajectories_reaching_150_epoch_cap": sum(as_int(p["epochs_run"]) == 150 for p in pooled)})

    alpha_choices, alpha_summary = [], []
    for arm in ENET_ARMS:
        for u in units:
            row, original = raw[*u, arm], raw[*u, ENET_ARMS[0]]
            alpha_choices.append({"arm": arm, "seed": u[0], "fold": u[1],
                                  "best_alpha_index": as_int(row["best_alpha_index"]), "alpha": float(row["alpha"]),
                                  "index_changed_vs_mse": as_int(row["best_alpha_index"]) != as_int(original["best_alpha_index"]),
                                  "n_nonzero": as_int(row["n_nonzero"]), "neural_support_n_S": as_int(row["n_S"]),
                                  "chosen_converged": flag(row["chosen_converged"]),
                                  "chosen_rel_gap": float(row["chosen_rel_gap"]), "chosen_iters": as_int(row["chosen_iters"]),
                                  "path_not_converged": as_int(row["path_not_converged"]),
                                  "path_max_rel_gap": float(row["path_max_rel_gap"])})
        for group in ["all", *seeds]:
            selected = [r for r in alpha_choices if r["arm"] == arm and (group == "all" or r["seed"] == group)]
            alpha_summary.append({"arm": arm, "fold_seed": group, "n_units": len(selected),
                                  "alpha_index_changed_vs_mse": sum(r["index_changed_vs_mse"] for r in selected),
                                  "selected_not_converged": sum(not r["chosen_converged"] for r in selected),
                                  "selected_index_0": sum(r["best_alpha_index"] == 0 for r in selected),
                                  "selected_index_39": sum(r["best_alpha_index"] == 39 for r in selected),
                                  "mean_n_nonzero": statistics.fmean(r["n_nonzero"] for r in selected),
                                  "max_selected_rel_gap": max(r["chosen_rel_gap"] for r in selected)})
    paths = [r for r in alpha_choices if r["arm"] == ENET_ARMS[0]]
    for u in units:
        for field in ("path_not_converged", "path_max_rel_gap"):
            require(len({raw[*u, arm][field] for arm in ENET_ARMS}) == 1, "Shared alpha-path diagnostics disagree.")
        require(as_int(raw[*u, ENET_ARMS[0]]["n_nonzero"]) == as_int(raw[*u, ENET_ARMS[0]]["n_S"]),
                "Neural support is not the original EN support size.")
    convergence = {"distinct_full_fit_alpha_paths": len(paths), "alpha_values_per_path": 40,
                   "total_full_fit_alpha_solutions": len(paths) * 40,
                   "unconverged_full_fit_alpha_solutions": sum(r["path_not_converged"] for r in paths),
                   "paths_with_any_unconverged_solution": sum(r["path_not_converged"] > 0 for r in paths),
                   "selector_outputs_with_unconverged_chosen_alpha": sum(not r["chosen_converged"] for r in alpha_choices),
                   "max_chosen_relative_gap": max(r["chosen_rel_gap"] for r in alpha_choices),
                   "max_any_path_relative_gap": max(r["path_max_rel_gap"] for r in paths)}
    verification = {key: verified[key] for key in ("valid", "prediction_rows", "validated_arm_units", "expected_units",
                                                   "max_unit_metric_difference", "max_summary_metric_difference")}
    verification.update(source_sha256=config["script_sha256"], runtime_min=config["runtime_min"],
                        output_arms=19, neural_trajectories_per_unit=8, neural_trajectories_total=8 * len(units),
                        fold_seeds=seeds, tie_tolerance_years=TIE_TOLERANCE,
                        scope="Reused inner cohort-disjoint development rows; overlapping units; descriptive only; no independent-unit CIs.")
    outputs = {"recomputed_unit_metrics.csv": recomputed, "arm_means.csv": arm_means,
               "repeat_mean_model_metrics.csv": derived, "selector_effects.csv": selector_effects,
               "matched_model_comparisons.csv": matched, "graph_controls.csv": graph_controls,
               "gcn_gap_did.csv": gap_did, "numerical_repeat_differences.csv": repeat_differences,
               "neural_epoch_changes.csv": epoch_changes, "enet_selector_choices.csv": alpha_choices,
               "enet_selector_summary.csv": alpha_summary}
    return outputs, convergence, verification, vectors


def readme(run, outputs, convergence, verification, vectors):
    """Write the completed E2 interpretation with precise scale and scope labels."""
    def mean(arm):
        """Return mean unit cohort-MAE for one original or derived label."""
        return statistics.fmean(vectors[arm, "score_mae_cohort"].values())
    mlp_p, mlp_c = mean("mlp_S__sel_pooled"), mean("mlp_S__sel_cohort")
    real_p, real_c = mean("gcn_S_execution_mean__sel_pooled"), mean("gcn_S_execution_mean__sel_cohort")
    did = (real_c - mlp_c) - (real_p - mlp_p)
    global_epochs = [row for row in outputs["neural_epoch_changes.csv"] if row["fold_seed"] == "all"]
    changed_epochs = sum(row["selected_epoch_changed"] for row in global_epochs)
    capped = sum(row["trajectories_reaching_150_epoch_cap"] for row in global_epochs)
    alpha_counts = {row["arm"]: row["alpha_index_changed_vs_mse"]
                    for row in outputs["enet_selector_summary.csv"] if row["fold_seed"] == "all"}
    lines = ["# E2: validation-selector alignment on reused inner cohorts", "",
             "Changing the checkpoint selector did not consistently close the GCN-to-MLP gap in this fixed experiment. "
             f"The real GCN's mean of two execution errors was {real_p:.6f} years under pooled-MAE selection and {real_c:.6f} under cohort-MAE selection. "
             f"Matched MLP errors were {mlp_p:.6f} and {mlp_c:.6f}; the GCN gap changed from {real_p-mlp_p:.6f} to {real_c-mlp_c:.6f} years (difference-in-differences {did:+.6f}).", "",
             "All headline values are means of the 15 units' equal-cohort MAEs. Each unit averages errors within cohorts, then weights its scoring cohorts equally. "
             "The separate `score_mae` tables average each unit's sample MAE; neither scale is a single globally pooled test MAE.", "",
             "| Neural model | Pooled-MAE-selected | Cohort-MAE-selected | Change |", "|---|---:|---:|---:|"]
    for model, label in (("mlp_S", "MLP-S"), ("gate_out_S", "Outside-real gate"), ("gate_out_rewired_S", "Outside-rewired gate"),
                         ("gcn_S_execution_mean", "Real GCN, mean of executions"), ("gcn_rewired_S_execution_mean", "Rewired GCN, mean of executions"),
                         ("gcn_empty_S", "Empty GCN")):
        pooled, cohort = mean(model + "__sel_pooled"), mean(model + "__sel_cohort")
        lines.append(f"| {label} | {pooled:.6f} | {cohort:.6f} | {cohort-pooled:+.6f} |")
    lines += ["", "ElasticNet uses one captured 40-alpha path per unit. Its original selector minimizes pooled MSE in transformed age; the alternatives minimize pooled or equal-cohort MAE in years. "
              f"Cohort errors are {mean(ENET_ARMS[0]):.6f}, {mean(ENET_ARMS[1]):.6f}, and {mean(ENET_ARMS[2]):.6f}, respectively. "
              f"Pooled-MAE selection changes the original EN result by {mean(ENET_ARMS[1])-mean(ENET_ARMS[0]):+.6f} years; cohort-MAE selection changes it by {mean(ENET_ARMS[2])-mean(ENET_ARMS[0]):+.6f}.", "",
              f"Under matching validation-MAE definitions, the real GCN's mean execution error exceeds EN by {real_p-mean(ENET_ARMS[1]):.6f} years with pooled selection and {real_c-mean(ENET_ARMS[2]):.6f} with cohort selection. "
              f"Real-minus-rewired GCN differences are {real_p-mean('gcn_rewired_S_execution_mean__sel_pooled'):+.6f} and {real_c-mean('gcn_rewired_S_execution_mean__sel_cohort'):+.6f} years, respectively; these are descriptive control contrasts.", "",
              "`selector_effects.csv` gives every trajectory separately, its paired changes, and all three fold-seed means. "
              f"The real GCN executions have selector effects of {mean('gcn_S_rep0__sel_cohort')-mean('gcn_S_rep0__sel_pooled'):+.6f} and {mean('gcn_S_rep1__sel_cohort')-mean('gcn_S_rep1__sel_pooled'):+.6f} years; "
              "their average is a mean of separately scored execution errors, not a prediction ensemble. "
              "`numerical_repeat_differences.csv` describes same-seed execution variation. No execution is selected as the headline winner.", "",
              "The neural learning objective and pooled-validation stopping trajectory were unchanged; the cohort selector chooses a different saved checkpoint on that same trajectory. "
              "This does not test cohort-weighted training, a different stopping rule, or a newly tuned architecture. Neural support S remains fixed from the original MSE-selected EN.", "",
              f"The checkpoint changes in {changed_epochs} of 120 neural trajectories; {capped} trajectories reach the 150-epoch cap. "
              f"EN's alpha index changes in {alpha_counts[ENET_ARMS[1]]}/15 units for pooled-MAE selection and {alpha_counts[ENET_ARMS[2]]}/15 for cohort-MAE selection, relative to original MSE selection.", "",
              f"Convergence: {convergence['selector_outputs_with_unconverged_chosen_alpha']} selector outputs use an alpha flagged unconverged. "
              f"{convergence['unconverged_full_fit_alpha_solutions']} of {convergence['total_full_fit_alpha_solutions']} full-fit alpha-path solutions "
              f"were flagged unconverged across {convergence['paths_with_any_unconverged_solution']} of {convergence['distinct_full_fit_alpha_paths']} paths. "
              "Selector choices and convergence diagnostics are in `enet_selector_choices.csv` and `enet_selector_summary.csv`; `neural_epoch_changes.csv` records chosen-epoch changes and cap counts.", "",
              "There are **19 output arms**, comprising three EN selectors and two saved selectors for each of **eight neural trajectories** per unit. "
              "The 15 units use three fold seeds and five folds; they overlap. Real and rewired GCNs each have two numerical executions with identical training seeds/settings. "
              "These executions are not additional independent seeds, and the selectors are not additional training trajectories. Results are exploratory on repeatedly reused inner cohorts; no independent-unit confidence intervals or formal graph-effect claim is made.", "",
              "Tables: `arm_means.csv` reports the original 19 outputs; `repeat_mean_model_metrics.csv` marks derived execution averages; "
              "`matched_model_comparisons.csv` compares models under the same validation-MAE definition (pooled in years or equal-cohort in years); "
              "`graph_controls.csv` retains the real/rewired/empty contrasts; `gcn_gap_did.csv` isolates how changing the selector changes each GCN's gap to the correspondingly selected MLP.", "",
              f"Source run: `{run}`. Frozen source SHA256: `{verification['source_sha256']}`. Runtime: {verification['runtime_min']} minutes. "
              f"Prediction-level recomputation validated {verification['prediction_rows']:,} predictions and {verification['validated_arm_units']} arm/unit records. "
              f"Maximum discrepancy from unit errors was {verification['max_unit_metric_difference']:.3g}; from rounded summaries, {verification['max_summary_metric_difference']:.3g}. "
              "All tables retain full numerical precision. Wins/losses use a 1e-7-year tie tolerance.", "",
              "Reproduce in a new output directory:", "", "```bash",
              "python reports/analysis/ac_codex_argon_20261108/e2_analysis/analyze.py \\",
              "  --run results/selection_metric_ac_argon_codex_e2_20261108 \\",
              "  --output-dir /tmp/e2-analysis-new", "```", ""]
    return "\n".join(lines)


def main():
    """Analyze only the completed frozen E2 run and write new report files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    guard_path(args.output_dir)
    require(not args.output_dir.resolve().is_relative_to(REPO / "results"), "Write analysis outside results/.")
    run, config, tables = load_inputs(args.run)
    outputs, convergence, verification, vectors = analyze(config, tables)
    additional = ("README.md", "verification.json", "convergence.json")
    require(all(not (args.output_dir / name).exists() for name in (*outputs, *additional)), "Analysis files already exist; choose a new output directory.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in outputs.items():
        write_table(args.output_dir / name, rows)
    for name, payload in (("verification.json", verification), ("convergence.json", convergence)):
        with (args.output_dir / name).open("x") as handle:
            json.dump(payload, handle, indent=2, allow_nan=False)
            handle.write("\n")
    with (args.output_dir / "README.md").open("x") as handle:
        handle.write(readme(str(run), outputs, convergence, verification, vectors))
    print(json.dumps({"valid": verification["valid"], "prediction_rows": verification["prediction_rows"],
                      "tables_written": len(outputs), "output_dir": str(args.output_dir.resolve())}))


if __name__ == "__main__":
    main()
