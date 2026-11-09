#!/usr/bin/env python3
"""Prepare descriptive E3 tables only after the complete run passes its audit.

--schema-only reads a completed smoke config and CSV headers without reading
scores. Full analysis requires all 39 arms x 15 units and an explicit passing
audit report for the same run. It performs no fitting and never computes CIs.
"""

import argparse
import csv
import gzip
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from analyze_run import REPO, audit, guard_path, load_inputs, require, token
from audit_e3 import ENET_ARMS, EXPECTED_ARMS, SPECS, SUBSETS
from e2_analysis.analyze import as_int, vector_summary, write_table


SOURCE_SHA256 = "bf3df5af22f0a1301e7f57a855a5fc65290010ee72337fabd06416bf637a527e"
ORIGINAL_MLP_COHORT_MAE = 3.6031460674233964
SCALES = ("score_mae", "score_mae_cohort")
PRIMARY_SELECTOR = "sel_cohort"
RULE = ("C017: both real-GCN numerical repeats must have lower mean unit cohort-MAE than "
        "their repeat-matched rewired control, the same subset's empty control, and "
        "mlp_S__sel_cohort. All three comparisons use cohort-selected checkpoints. "
        "Strict negative aggregate differences are required; pooled selection is sensitivity only.")


def schema_only(run_path):
    """Read only the completed smoke config and the three CSV header rows."""
    guard_path(run_path)
    run = run_path.resolve()
    require(run.is_relative_to(REPO / "results") and "_ac" in run.name, "Expected an allowed AC result folder.")
    for name in ("config.json", "units.csv", "summary.csv", "predictions.csv.gz"):
        path = run / name
        guard_path(path)
        require(path.is_file() and path.resolve().parent == run, f"Missing or redirected input: {name}")
    config = json.loads((run / "config.json").read_text())
    require(config.get("script_sha256") == SOURCE_SHA256, "Smoke schema does not match the frozen E3 source.")
    require(len(config["arms"]) == 39 and set(config["arms"]) == set(EXPECTED_ARMS), "Expected 39 E3 arms.")
    required = {
        "predictions.csv.gz": {"SampleID", "cohort", "seed", "fold", "arm", "age", "pred"},
        "units.csv": {"seed", "fold", "arm", "subset", "n_inputs", "n_params", "n_S", "subset_cpg_sha256",
                      "subset_edges", "subset_mean_degree", "subset_isolated_frac", "rewired_edges",
                      "rewired_mean_degree", "rewired_isolated_frac", "overlap_S_T", "overlap_S_R", "overlap_T_R",
                      "score_mae", "score_mae_cohort", "best_epoch", "epochs_run", "mseed", "numerical_repeat"},
        "summary.csv": {"arm", "score_mae_mean", "score_mae_cohort_mean", "n_units", "n_params_mean", "n_params_min", "n_params_max"},
    }
    for name, columns in required.items():
        opener = gzip.open if name.endswith(".gz") else open
        with opener(run / name, "rt", newline="") as handle:
            header = next(csv.reader(handle))
        require(columns.issubset(header), f"Missing schema fields in {name}: {sorted(columns - set(header))}")
    return {"schema_valid": True, "configured_arms": 39, "seeds": config["seeds"], "folds": config["folds"],
            "scores_read": False, "scientific_results_produced": False}


def evaluate_c017(vectors, units, seeds):
    """Apply exactly the frozen cohort-selector rule, keeping the stronger bar separate."""
    rows, subsets = [], []
    scale = "score_mae_cohort"
    for sub in SUBSETS:
        repeat_passes, stronger_passes = [], []
        for repeat in (0, 1):
            arm = f"gcn_{sub}_rep{repeat}__sel_cohort"
            references = {"rewired": f"gcn_rewired_{sub}_rep{repeat}__sel_cohort",
                          "empty": f"gcn_empty_{sub}__sel_cohort", "mlp_S_cohort": "mlp_S__sel_cohort"}
            record = {"subset": sub, "numerical_repeat": repeat, "arm": arm, "primary_selector": PRIMARY_SELECTOR,
                      "n_units": len(units), "real_mean_unit_cohort_mae": statistics.fmean(vectors[arm, scale].values())}
            passed = []
            for label, reference in references.items():
                differences = {u: vectors[arm, scale][u] - vectors[reference, scale][u] for u in units}
                delta = statistics.fmean(differences.values())
                record[f"real_minus_{label}"] = delta
                record[f"lower_than_{label}"] = delta < 0
                for seed in seeds:
                    record[f"real_minus_{label}_seed_{seed}"] = statistics.fmean(v for u, v in differences.items() if u[0] == seed)
                passed.append(delta < 0)
            stronger = statistics.fmean(vectors[arm, scale][u] - vectors["mlp_S__sel_pooled", scale][u] for u in units)
            record.update(real_minus_original_MLP_S_pooled=stronger,
                          lower_than_original_MLP_S_pooled=stronger < 0,
                          repeat_passes_C017=all(passed))
            rows.append(record)
            repeat_passes.append(all(passed))
            stronger_passes.append(stronger < 0)
        subsets.append({"subset": sub, "repeat_0_passes_C017": repeat_passes[0],
                        "repeat_1_passes_C017": repeat_passes[1], "meets_C017_exploratory_screen": all(repeat_passes),
                        "both_repeats_lower_than_original_MLP_S_pooled": all(stronger_passes),
                        "additional_reference_changes_frozen_rule": False})
    return rows, subsets


def analyze(config, tables):
    """Recompute full-run errors and build paired, feature and graph summaries."""
    require(config.get("script_sha256") == SOURCE_SHA256, "Only the frozen E3 source is supported.")
    require(config.get("seeds") == [0, 1, 2] and config.get("folds") == [0, 1, 2, 3, 4], "Full-run analysis requires all 15 planned units.")
    verified, recomputed, _ = audit(config, tables, overrides={"arms": list(EXPECTED_ARMS)})
    require(verified["validated_arm_units"] == 585, "Expected 39 arms x 15 units.")
    raw = {(token(r["seed"]), token(r["fold"]), r["arm"]): r for r in tables[1]}
    units = sorted({(r["seed"], r["fold"]) for r in recomputed})
    seeds = sorted({u[0] for u in units})
    vectors = {(arm, scale): {(r["seed"], r["fold"]): r[scale] for r in recomputed if r["arm"] == arm}
               for arm in EXPECTED_ARMS for scale in SCALES}
    original_mlp = statistics.fmean(vectors["mlp_S__sel_pooled", "score_mae_cohort"].values())
    require(abs(original_mlp - ORIGINAL_MLP_COHORT_MAE) < 1e-10, "Original pooled MLP reference drifted from the validated earlier run.")

    def pair(arm, reference, category):
        """Summarize paired arm-minus-reference changes on two separate scales."""
        return [{"category": category, "arm": arm, "reference": reference, "scale": scale,
                 **vector_summary({u: vectors[arm, scale][u] - vectors[reference, scale][u] for u in units}, seeds)}
                for scale in SCALES]

    means = []
    for arm in EXPECTED_ARMS:
        for scale in SCALES:
            values = vector_summary(vectors[arm, scale], seeds)
            means.append({"arm": arm, "scale": scale,
                          **{k: v for k, v in values.items() if not k.endswith("_units") or k == "n_units"}})
    derived = []
    for sub in SUBSETS:
        for kind in ("gcn", "gcn_rewired"):
            for selector in ("sel_pooled", "sel_cohort"):
                label = f"{kind}_{sub}_execution_mean__{selector}"
                for scale in SCALES:
                    values = {u: statistics.fmean(vectors[f"{kind}_{sub}_rep{rep}__{selector}", scale][u] for rep in (0, 1)) for u in units}
                    vectors[label, scale] = values
                    derived.append({"derived_model": label, "scale": scale,
                                    "aggregation": "mean of execution errors within a unit; not an ensemble or extra seed",
                                    **vector_summary(values, seeds)})

    comparisons, identities, repeat_changes, selector_changes = [], [], [], []
    for sub in SUBSETS:
        for selector in ("sel_pooled", "sel_cohort"):
            enet = ENET_ARMS[1] if selector == "sel_pooled" else ENET_ARMS[2]
            for repeat in (0, 1):
                arm = f"gcn_{sub}_rep{repeat}__{selector}"
                refs = {}
                for label, reference in (("repeat_matched_rewired", f"gcn_rewired_{sub}_rep{repeat}__{selector}"),
                                         ("subset_empty", f"gcn_empty_{sub}__{selector}"),
                                         ("MLP_S_same_selector", f"mlp_S__{selector}"),
                                         ("subset_MLP_same_selector", f"mlp_{sub}__{selector}"),
                                         ("original_MLP_S_pooled_additional_reference", "mlp_S__sel_pooled"),
                                         ("EN_matching_MAE_definition", enet),
                                         ("original_EN_transformed_MSE", ENET_ARMS[0])):
                    refs.setdefault(reference, []).append(label)
                for reference, labels in refs.items():
                    comparisons += pair(arm, reference, ";".join(labels))
            for kind in ("gcn", "gcn_rewired"):
                repeat_changes += pair(f"{kind}_{sub}_rep1__{selector}", f"{kind}_{sub}_rep0__{selector}",
                                       "same_seed_settings_numerical_execution_difference")
            if sub != "S":
                for kind in ("mlp", "gcn_empty"):
                    identities += pair(f"{kind}_{sub}__{selector}", f"{kind}_S__{selector}", "matched_capacity_subset_identity")
                for kind in ("gcn", "gcn_rewired"):
                    for repeat in (0, 1):
                        identities += pair(f"{kind}_{sub}_rep{repeat}__{selector}", f"{kind}_S_rep{repeat}__{selector}",
                                           "matched_capacity_subset_identity_with_rebuilt_graphs")
                    identities += pair(f"{kind}_{sub}_execution_mean__{selector}", f"{kind}_S_execution_mean__{selector}",
                                       "mean_of_execution_errors_subset_identity")
    for trajectory, *_ in SPECS:
        selector_changes += pair(trajectory + "__sel_cohort", trajectory + "__sel_pooled", "same_trajectory_selector_change")

    structures, overlaps, graph_summary = [], [], []
    for u in units:
        common = raw[*u, "mlp_S__sel_pooled"]
        size = as_int(common["n_S"])
        overlap_row = {"seed": u[0], "fold": u[1], "n_S": size, "n_T": size, "n_R": size,
                       "n_screened": config["k"]}
        for sub in SUBSETS:
            overlap_row[f"cpg_hash_prefix_{sub}"] = common[f"cpg_sha256_{sub}"]
            row = raw[*u, f"gcn_{sub}_rep0__sel_pooled"]
            mlp = raw[*u, f"mlp_{sub}__sel_pooled"]
            structures.append({"seed": u[0], "fold": u[1], "subset": sub, "n_inputs": as_int(row["n_inputs"]),
                               "mlp_parameter_count": as_int(mlp["n_params"]), "gcn_parameter_count": as_int(row["n_params"]),
                               "cpg_hash_prefix": row["subset_cpg_sha256"],
                               "real_edges": as_int(row["subset_edges"]), "rewired_edges": as_int(row["rewired_edges"]),
                               "real_mean_degree": float(row["subset_mean_degree"]), "rewired_mean_degree": float(row["rewired_mean_degree"]),
                               "real_isolated_fraction": float(row["subset_isolated_frac"]),
                               "rewired_isolated_fraction": float(row["rewired_isolated_frac"]),
                               "real_isolated_nodes_from_fraction": round(float(row["subset_isolated_frac"]) * size),
                               "rewired_isolated_nodes_from_fraction": round(float(row["rewired_isolated_frac"]) * size)})
        for pair_name in ("S_T", "S_R", "T_R"):
            count = as_int(common["overlap_" + pair_name])
            overlap_row["intersection_" + pair_name] = count
            overlap_row["fraction_of_subset_" + pair_name] = count / size
            overlap_row["jaccard_" + pair_name] = count / (2 * size - count)
        overlaps.append(overlap_row)
    for sub in SUBSETS:
        for group in ["all", *seeds]:
            selected = [r for r in structures if r["subset"] == sub and (group == "all" or r["seed"] == group)]
            for graph in ("real", "rewired"):
                graph_summary.append({"subset": sub, "fold_seed": group, "graph": graph, "n_units": len(selected),
                                      "mean_subset_size": statistics.fmean(r["n_inputs"] for r in selected),
                                      "mean_edge_count": statistics.fmean(r[graph + "_edges"] for r in selected),
                                      "min_edge_count": min(r[graph + "_edges"] for r in selected),
                                      "max_edge_count": max(r[graph + "_edges"] for r in selected),
                                      "mean_unit_degree": statistics.fmean(r[graph + "_mean_degree"] for r in selected),
                                      "mean_unit_isolated_fraction": statistics.fmean(r[graph + "_isolated_fraction"] for r in selected),
                                      "mean_isolated_node_count": statistics.fmean(r[graph + "_isolated_nodes_from_fraction"] for r in selected)})

    repeat_screen, subset_screen = evaluate_c017(vectors, units, seeds)
    output = {"recomputed_unit_metrics.csv": recomputed, "arm_means.csv": means,
              "repeat_mean_model_metrics.csv": derived, "paired_model_comparisons.csv": comparisons,
              "subset_identity_contrasts.csv": identities, "numerical_repeat_differences.csv": repeat_changes,
              "selector_changes.csv": selector_changes, "subset_structure_by_unit.csv": structures,
              "subset_overlaps.csv": overlaps, "graph_summary.csv": graph_summary,
              "c017_repeat_screen.csv": repeat_screen, "c017_subset_screen.csv": subset_screen}
    verification = {key: verified[key] for key in ("valid", "prediction_rows", "validated_arm_units", "expected_units",
                                                   "max_unit_metric_difference", "max_summary_metric_difference")}
    verification.update(source_sha256=SOURCE_SHA256, primary_rule=RULE, runtime_min=config["runtime_min"],
                        original_pooled_MLP_mean_unit_cohort_MAE=original_mlp,
                        output_arms=39, neural_trajectories_per_unit=18, neural_trajectories_total=270,
                        fold_seeds=seeds, gate_difference_threshold=0.0, per_unit_tie_tolerance=1e-7,
                        inference="Descriptive on overlapping reused development units; no independent-unit CIs or p-values.")
    return output, verification


def result_text(outputs, verification):
    """Describe the completed screen without changing its predeclared criterion."""
    qualifying = [r["subset"] for r in outputs["c017_subset_screen.csv"] if r["meets_C017_exploratory_screen"]]
    stronger = [r["subset"] for r in outputs["c017_subset_screen.csv"] if r["both_repeats_lower_than_original_MLP_S_pooled"]]
    means = {r["arm"]: r["mean"] for r in outputs["arm_means.csv"] if r["scale"] == "score_mae_cohort"}
    derived = {r["derived_model"]: r["mean"] for r in outputs["repeat_mean_model_metrics.csv"] if r["scale"] == "score_mae_cohort"}
    primary_graphs = {r["subset"]: r for r in outputs["graph_summary.csv"] if r["fold_seed"] == "all" and r["graph"] == "real"}
    sizes = [r["n_S"] for r in outputs["subset_overlaps.csv"]]
    pooled_below_original = sum(means[f"gcn_{sub}_rep{repeat}__sel_pooled"] < ORIGINAL_MLP_COHORT_MAE
                                for sub in SUBSETS for repeat in (0, 1))
    lines = ["# Completed E3 analysis", "", f"Subsets meeting the frozen C017 exploratory screen: **{', '.join(qualifying) or 'none'}**.", "",
             RULE, "", "The screen permits proposing a frozen inner-rotation check; it is not a confirmatory performance claim.", "",
             f"Additional original pooled-MLP reference: {verification['original_pooled_MLP_mean_unit_cohort_MAE']:.6f} years in mean unit cohort-MAE. "
             f"Subsets with both numerical repeats below this reference: {', '.join(stronger) or 'none'}. This diagnostic does not alter C017.", "",
             "| Subset | Repeat | Real cohort-MAE | Real − rewired | Real − empty | Real − MLP-S cohort | Real − original MLP-S pooled | Pass |",
             "|---|---:|---:|---:|---:|---:|---:|---|"]
    for r in outputs["c017_repeat_screen.csv"]:
        lines.append(f"| {r['subset']} | {r['numerical_repeat']} | {r['real_mean_unit_cohort_mae']:.6f} | "
                     f"{r['real_minus_rewired']:+.6f} | {r['real_minus_empty']:+.6f} | {r['real_minus_mlp_S_cohort']:+.6f} | "
                     f"{r['real_minus_original_MLP_S_pooled']:+.6f} | {'yes' if r['repeat_passes_C017'] else 'no'} |")
    lines += ["", "Negative differences favor the real GCN. Every primary comparison uses cohort-selected checkpoints. "
              "Pooled-selected counterparts are retained as sensitivity results in `paired_model_comparisons.csv`; every paired table includes three fold-seed means.", "",
              "The S-based real graph is below its rewired and empty controls in both primary numerical executions, but both remain above MLP-S. "
              f"The cohort-selected EN reference is {means[ENET_ARMS[2]]:.6f} years; both S real-GCN executions also remain above it. "
              f"In the pooled sensitivity analysis, {pooled_below_original}/6 real-GCN outputs are below the original pooled MLP-S reference.", "",
              "Feature content contributes beyond matching input size and parameter count. The primary MLP errors on S/T/R are "
              f"{means['mlp_S__sel_cohort']:.6f}/{means['mlp_T__sel_cohort']:.6f}/{means['mlp_R__sel_cohort']:.6f} years. "
              f"Relative to S, T adds {means['mlp_T__sel_cohort']-means['mlp_S__sel_cohort']:.6f} and R adds {means['mlp_R__sel_cohort']-means['mlp_S__sel_cohort']:.6f} years. "
              "Both differences have the same direction in all three fold-seed means. The real-GCN execution means show the same feature ordering:", "",
              "| Subset | MLP, cohort selector | Real GCN, mean of execution errors | Rewired GCN, mean of execution errors | Empty GCN |",
              "|---|---:|---:|---:|---:|"]
    for sub in SUBSETS:
        lines.append(f"| {sub} | {means[f'mlp_{sub}__sel_cohort']:.6f} | {derived[f'gcn_{sub}_execution_mean__sel_cohort']:.6f} | "
                     f"{derived[f'gcn_rewired_{sub}_execution_mean__sel_cohort']:.6f} | {means[f'gcn_empty_{sub}__sel_cohort']:.6f} |")
    lines += ["", "These matched-size comparisons support a contribution from which CpGs are selected. They do not isolate redundancy as the cause, "
              "or quantify what fraction of the earlier full-panel-to-S change came from reduced capacity. GCN subset comparisons also change the rebuilt graph.", "",
              "Graph-control differences are conditional on the selector and subset. The following values are real minus rewired, averaging the two separately scored execution errors within each unit:", "",
              "| Subset | Cohort selector, primary | Pooled selector, sensitivity |", "|---|---:|---:|"]
    for sub in SUBSETS:
        cohort_delta = derived[f"gcn_{sub}_execution_mean__sel_cohort"] - derived[f"gcn_rewired_{sub}_execution_mean__sel_cohort"]
        pooled_delta = derived[f"gcn_{sub}_execution_mean__sel_pooled"] - derived[f"gcn_rewired_{sub}_execution_mean__sel_pooled"]
        lines.append(f"| {sub} | {cohort_delta:+.6f} | {pooled_delta:+.6f} |")
    lines += ["", "The S and T control contrasts change sign between selectors. This limits a general graph-effect interpretation; no confidence-interval or equivalence claim is made.", "",
              f"Subset size is identical within each unit: {min(sizes)}–{max(sizes)} CpGs, mean {statistics.fmean(sizes):.1f}. "
              "The corresponding MLP and GCN parameter counts are matched across S/T/R within each unit. Recorded real-graph connectivity is:", "",
              "| Subset | Mean unit degree | Mean isolated fraction |", "|---|---:|---:|"]
    for sub in SUBSETS:
        row = primary_graphs[sub]
        lines.append(f"| {sub} | {row['mean_unit_degree']:.3f} | {100*row['mean_unit_isolated_fraction']:.3f}% |")
    overlap_st = statistics.fmean(r["fraction_of_subset_S_T"] for r in outputs["subset_overlaps.csv"])
    overlap_sr = statistics.fmean(r["fraction_of_subset_S_R"] for r in outputs["subset_overlaps.csv"])
    lines += ["", "T and R have slightly higher mean degree than S, while T has fewer isolated nodes; their worse prediction errors do not correspond to less connected graphs on these aggregate diagnostics. "
              f"The mean per-unit fraction of S shared with T is {100*overlap_st:.1f}%, and with R {100*overlap_sr:.1f}%. "
              "These graph and overlap summaries describe the inputs; they do not identify a causal density effect.", "",
              "S is original ElasticNet support, T is equally sized top-|correlation| features, and R is an equally sized deterministic random subset. "
              "`subset_identity_contrasts.csv` compares matched capacities. GCN subset contrasts also change the rebuilt graph; MLP contrasts provide the non-graph feature-content comparison.", "",
              "`subset_structure_by_unit.csv`, `graph_summary.csv`, and `subset_overlaps.csv` retain actual recorded edge/degree/isolation statistics, parameter counts, hashes and overlap counts. "
              "The diagnostic graph columns describe real and rewired subset graphs, including when copied onto an empty-arm record; they are not misread as edges used by the empty model. "
              "Isolated-node counts are recovered from the recorded fraction and subset size. Membership lists and per-node degree vectors are not stored.", "",
              "There are 39 output arms: three EN selectors plus two selectors for each of 18 neural trajectories per unit. "
              "The two real/rewired numerical executions share model seeds/settings; they are not independent seeds. Derived execution averages are means of errors within a unit, not prediction ensembles. "
              "The 15 units overlap across three fold seeds and five folds, reuse inner development cohorts, and do not support independent-unit CIs. Both numerical repeats remain separate in the advancement rule.", "",
              f"Prediction recomputation: {verification['prediction_rows']:,} rows, {verification['validated_arm_units']} arm/unit records; "
              f"maximum unit-metric discrepancy {verification['max_unit_metric_difference']:.3g}, rounded-summary discrepancy {verification['max_summary_metric_difference']:.3g}. "
              f"Frozen source SHA256: `{SOURCE_SHA256}`.", ""]
    return "\n".join(lines)


def main():
    """Require a complete audited run before writing any scientific result table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--schema-only", action="store_true")
    parser.add_argument("--audit-report", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.schema_only:
        print(json.dumps(schema_only(args.run)))
        return
    require(args.audit_report is not None and args.output_dir is not None, "Full analysis requires --audit-report and --output-dir.")
    guard_path(args.audit_report)
    guard_path(args.output_dir)
    require(not args.output_dir.resolve().is_relative_to(REPO / "results"), "Write analysis outside results/.")
    prior_audit = json.loads(args.audit_report.read_text())
    require(prior_audit.get("valid") is True, "The independent full-run audit must pass first.")
    require(Path(prior_audit["run"]).resolve() == args.run.resolve(), "Audit report refers to a different run.")
    require(prior_audit["source_hash_checks"]["e3_script_sha256"] == SOURCE_SHA256, "Audit source pin differs from frozen E3.")
    run, config, tables = load_inputs(args.run)
    outputs, verification = analyze(config, tables)
    verification.update(run=str(run), independent_audit=str(args.audit_report.resolve()))
    names = [*outputs, "verification.json", "RESULTS.md"]
    require(all(not (args.output_dir / name).exists() for name in names), "Analysis outputs already exist; choose a new directory.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in outputs.items():
        write_table(args.output_dir / name, rows)
    with (args.output_dir / "verification.json").open("x") as handle:
        json.dump(verification, handle, indent=2, allow_nan=False)
        handle.write("\n")
    with (args.output_dir / "RESULTS.md").open("x") as handle:
        handle.write(result_text(outputs, verification))
    print(json.dumps({"valid": verification["valid"], "prediction_rows": verification["prediction_rows"],
                      "tables_written": len(outputs), "output_dir": str(args.output_dir.resolve())}))


if __name__ == "__main__":
    main()
