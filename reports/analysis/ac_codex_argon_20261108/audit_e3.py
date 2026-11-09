#!/usr/bin/env python3
"""Audit completed E3 smoke/full results against an explicit completed E2 run.

Use --expected-script-sha256 with the reviewed E3 launch pin. No model modules
are imported and no training or result-file changes occur. Membership hashes
and graph aggregates permit consistency checks, not reconstruction of missing
CpG lists or node degree vectors. All comparisons remain descriptive.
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


SUBSETS = ("S", "T", "R")
SPECS = tuple(spec for sub in SUBSETS for spec in (
    (f"mlp_{sub}", sub, f"mlp_{sub}", "mlp", 0),
    (f"gcn_empty_{sub}", sub, f"gcn_empty_{sub}", "empty", 0),
    (f"gcn_{sub}_rep0", sub, f"gcn_{sub}", "comethyl", 0),
    (f"gcn_{sub}_rep1", sub, f"gcn_{sub}", "comethyl", 1),
    (f"gcn_rewired_{sub}_rep0", sub, f"gcn_rewired_{sub}", "rewired", 0),
    (f"gcn_rewired_{sub}_rep1", sub, f"gcn_rewired_{sub}", "rewired", 1),
))
EXPECTED_ARMS = ENET_ARMS + tuple(f"{traj}__sel_{sel}" for traj, *_ in SPECS for sel in ("pooled", "cohort"))
REFERENCE_ARMS = ENET_ARMS + ("mlp_S__sel_pooled", "mlp_S__sel_cohort",
                              "gcn_empty_S__sel_pooled", "gcn_empty_S__sel_cohort")
COMMON_FIELDS = ("n_fit", "n_val", "n_val_cohorts", "n_score", "n_score_cohorts", "n_S",
                 "overlap_S_T", "overlap_S_R", "overlap_T_R")
GRAPH_FIELDS = ("subset_edges", "subset_mean_degree", "subset_isolated_frac",
                "rewired_edges", "rewired_mean_degree", "rewired_isolated_frac")


def integer(value, context):
    """Read an exact integer-valued numeric metadata field."""
    numeric = number(value, context)
    require(numeric.is_integer(), f"Non-integer {context}: {value}")
    return int(numeric)


def unit_index(rows):
    """Require unique arm/seed/fold unit records."""
    indexed = {}
    for row in rows:
        key = (row["arm"], token(row["seed"]), token(row["fold"]))
        require(key not in indexed, f"Duplicate metadata row: {key}")
        indexed[key] = row
    return indexed


def common_value(rows, field, numeric=True):
    """Require a field to agree across the supplied records."""
    values = [number(row[field], field) if numeric else row[field] for row in rows]
    require(len(set(values)) == 1, f"Inconsistent {field} across shared unit/subset records.")
    return values[0]


def exact_predictions(indexed, first, second):
    """Require two labels that reuse one checkpoint to have identical outputs."""
    left, right = indexed[first], indexed[second]
    require(set(left) == set(right), f"Sample keys differ: {first} versus {second}")
    require(all(float(left[s]["pred"]) == float(right[s]["pred"]) for s in left),
            f"Shared-checkpoint predictions differ: {first} versus {second}")


def source_checks(config, reference_config, expected_hash):
    """Check the recorded launch pin and selection-code dependency provenance."""
    require(re.fullmatch(r"[0-9a-f]{64}", expected_hash) is not None, "Expected E3 SHA256 must have 64 lowercase hex digits.")
    require(config.get("script_sha256") == expected_hash, "Recorded E3 source hash differs from the reviewed launch pin.")
    dependency = config.get("selection_metric_ac_sha256")
    require(isinstance(dependency, str) and re.fullmatch(r"[0-9a-f]{64}", dependency) is not None,
            "Missing or invalid selection_metric_ac dependency SHA256.")
    require(dependency == reference_config.get("script_sha256"), "E3 selection dependency differs from the E2 reference source.")
    return {"valid": True, "e3_script_sha256": expected_hash, "selection_metric_ac_sha256": dependency,
            "note": "Recorded hashes are compared with the approved pin/reference. Executed source files are not reconstructed from results."}


def parameter_summary_checks(units, summaries):
    """Check the pinned E3 format: one-decimal mean, exact integer min/max."""
    checked = 0
    for summary in summaries:
        values = [integer(r["n_params"], "n_params") for r in units if r["arm"] == summary["arm"]]
        require(bool(values), f"No unit parameter counts for {summary['arm']}.")
        require({"n_params_mean", "n_params_min", "n_params_max"}.issubset(summary),
                "Pinned E3 summary must report parameter-count mean/min/max.")
        # The frozen runner rounds p_stats to one decimal; MAE summaries retain
        # the independent generic validator's four-decimal tolerance.
        require(abs(statistics.fmean(values) - number(summary["n_params_mean"], "n_params_mean")) <= 0.0500001,
                "Parameter-count summary mean mismatch.")
        checked += 1
        for field, expected in (("n_params_min", min(values)), ("n_params_max", max(values))):
            require(integer(summary[field], field) == expected, f"Parameter-count summary {field} mismatch.")
            checked += 1
        if "n_params_std" in summary and len(values) > 1:
            require(abs(statistics.stdev(values) - number(summary["n_params_std"], "n_params_std")) <= 5.1e-5,
                    "Parameter-count summary SD mismatch.")
            checked += 1
        if "n_params" in summary:
            require(len(set(values)) == 1, "Scalar summary n_params hides varying per-unit model sizes.")
    return checked


def structure_checks(config, tables):
    """Validate subset identity metadata, matched capacities, controls and selectors."""
    predictions, units, summaries = tables
    indexed, predicted = unit_index(units), indexed_predictions(predictions)
    unit_keys = sorted({(key[1], key[2]) for key in indexed})
    details, same_epoch_pairs, same_alpha_pairs = [], 0, 0
    for seed, fold in unit_keys:
        records = [r for (arm, s, f), r in indexed.items() if (s, f) == (seed, fold)]
        for field in COMMON_FIELDS:
            value = common_value(records, field)
            require(value.is_integer() and value >= 0, f"Invalid count {field} in {(seed, fold)}")
        n_s = integer(records[0]["n_S"], "n_S")
        require(n_s >= 2, "Subset must contain at least two features.")
        full = [indexed[arm, seed, fold] for arm in ENET_ARMS]
        n_full = integer(common_value(full, "n_inputs"), "full input count")
        require(n_full == integer(config["k"], "configured k") and n_s <= n_full, "Subset/full-panel cardinality mismatch.")
        require(all(r["subset"] == "full" for r in full), "ElasticNet must retain the full screened panel.")
        require(all(integer(r["n_params"], "ElasticNet n_params") == n_full + 1 for r in full),
                "Incorrect full-panel ElasticNet parameter count.")
        require(integer(full[0]["n_nonzero"], "original EN support") == n_s, "Original EN support differs from n_S.")
        full_hash = common_value(full, "subset_cpg_sha256", numeric=False)
        require(re.fullmatch(r"[0-9a-f]{16}", full_hash) is not None, "Invalid full-panel CpG hash prefix.")
        hashes = {}
        for sub in SUBSETS:
            hashes[sub] = common_value(records, "cpg_sha256_" + sub, numeric=False)
            require(re.fullmatch(r"[0-9a-f]{16}", hashes[sub]) is not None, f"Invalid subset {sub} CpG hash prefix.")
        overlaps = {pair: integer(records[0]["overlap_" + "_".join(pair)], "overlap")
                    for pair in itertools.combinations(SUBSETS, 2)}
        for (left, right), overlap in overlaps.items():
            require(max(0, 2 * n_s - n_full) <= overlap <= n_s, "Impossible pairwise subset overlap.")
            require((hashes[left] == hashes[right]) == (overlap == n_s), "Subset hashes disagree with complete/partial overlap.")
        a, b, c = overlaps["S", "T"], overlaps["S", "R"], overlaps["T", "R"]
        lower = max(0, a + b - n_s, a + c - n_s, b + c - n_s)
        upper = min(a, b, c, n_full - 3 * n_s + a + b + c)
        require(lower <= upper, "Pairwise overlap counts cannot form three subsets of this panel.")
        if n_s == n_full:
            require(all(value == full_hash for value in hashes.values()), "Full-size subsets must match the full panel hash.")

        parameters, seeds = {"mlp": set(), "gcn": set()}, {"mlp": set(), "gcn": set()}
        for sub in SUBSETS:
            subset_rows = [r for r in records if r["subset"] == sub]
            require(len(subset_rows) == 12, f"Expected 12 neural arm rows for subset {sub}.")
            require(all(integer(r["n_inputs"], "subset inputs") == n_s for r in subset_rows), "S/T/R cardinalities differ.")
            require(common_value(subset_rows, "subset_cpg_sha256", numeric=False) == hashes[sub], "Subset hash aliases differ.")
            graph = {name: common_value(subset_rows, name) for name in GRAPH_FIELDS}
            isolated_counts = []
            for edge_field, degree_field, isolated_field in (
                ("subset_edges", "subset_mean_degree", "subset_isolated_frac"),
                ("rewired_edges", "rewired_mean_degree", "rewired_isolated_frac"),
            ):
                edges = integer(graph[edge_field], edge_field)
                require(0 <= edges <= n_s * (n_s - 1) // 2, "Invalid undirected graph edge count.")
                require(math.isclose(graph[degree_field], 2 * edges / n_s, rel_tol=1e-6, abs_tol=1e-6),
                        "Mean degree disagrees with edge count and subset size.")
                fraction = graph[isolated_field]
                require(0 <= fraction <= 1, "Invalid isolated fraction.")
                isolated = round(fraction * n_s)
                require(abs(fraction - isolated / n_s) <= 1e-7, "Isolated fraction cannot represent an integer node count.")
                require((isolated == n_s) == (edges == 0), "Empty/nonempty graph isolation mismatch.")
                isolated_counts.append(isolated)
            require(graph["subset_edges"] == graph["rewired_edges"]
                    and graph["subset_mean_degree"] == graph["rewired_mean_degree"]
                    and isolated_counts[0] == isolated_counts[1], "Real/rewired graph aggregates are not degree-preserving.")
            details.append({"seed": seed, "fold": fold, "subset": sub, "n_inputs": n_s,
                            "cpg_hash_prefix": hashes[sub], **graph, "isolated_nodes": isolated_counts[0]})

        for trajectory, sub, base, kind, repeat in SPECS:
            keys = [(trajectory + "__sel_" + selector, seed, fold) for selector in ("pooled", "cohort")]
            pooled, cohort = (indexed[key] for key in keys)
            for row, selector in ((pooled, "sel_pooled"), (cohort, "sel_cohort")):
                require((row["subset"], row["base_model"], row["trajectory"], row["arch_kind"], row["selector"])
                        == (sub, base, trajectory, kind, selector), "Neural arm labels/metadata disagree.")
                require(integer(row["numerical_repeat"], "numerical repeat") == repeat, "Incorrect repeat label.")
            for field in ("mseed", "n_params", "epochs_run", "best_epoch_pooled", "best_epoch_cohort"):
                common_value([pooled, cohort], field)
            require(token(pooled["best_epoch"]) == token(pooled["best_epoch_pooled"])
                    and token(cohort["best_epoch"]) == token(cohort["best_epoch_cohort"]), "Selected epoch aliases disagree.")
            changed = token(pooled["best_epoch"]) != token(cohort["best_epoch"])
            require(all(str(r["epoch_changed"]).lower() == str(changed).lower() for r in (pooled, cohort)),
                    "epoch_changed flag is inconsistent.")
            if not changed:
                same_epoch_pairs += 1
                exact_predictions(predicted, *keys)
            architecture = "mlp" if kind == "mlp" else "gcn"
            parameters[architecture].add(integer(pooled["n_params"], "n_params"))
            seeds[architecture].add(integer(pooled["mseed"], "mseed"))
        for architecture in parameters:
            require(len(parameters[architecture]) == 1 and min(parameters[architecture]) > 0,
                    f"Parameter counts differ across matched subsets/controls for {architecture}.")
            require(len(seeds[architecture]) == 1, f"Initialization/repeat seeds differ for {architecture}.")
        for left, right in itertools.combinations(ENET_ARMS, 2):
            if token(indexed[left, seed, fold]["best_alpha_index"]) == token(indexed[right, seed, fold]["best_alpha_index"]):
                same_alpha_pairs += 1
                exact_predictions(predicted, (left, seed, fold), (right, seed, fold))

    parameter_summary_fields = parameter_summary_checks(units, summaries)
    return {"valid": True, "units_checked": len(unit_keys), "subset_rows": details,
            "same_epoch_pairs_with_exact_predictions": same_epoch_pairs,
            "same_alpha_pairs_with_exact_predictions": same_alpha_pairs,
            "parameter_summary_fields_checked": parameter_summary_fields,
            "limitations": ["Subset hash prefixes and overlaps are checked for consistency; saved outputs do not contain the membership lists.",
                            "Real/rewired edge counts, mean degree and isolated-node counts agree; per-node degree vectors are not stored.",
                            "Parameter counts and model seeds agree across matched subsets; initial weight tensors are not stored."]}


def reference_checks(tables, reference_tables):
    """Require exact prediction and selected-checkpoint parity for seven E2 arms."""
    predictions, units, _ = tables
    old_predictions, old_units, _ = reference_tables
    current, previous = indexed_predictions(predictions), indexed_predictions(old_predictions)
    current_units, previous_units = unit_index(units), unit_index(old_units)
    unit_keys = sorted({(key[1], key[2]) for key in current_units})
    checks, metadata = [], []
    for arm in REFERENCE_ARMS:
        for seed, fold in unit_keys:
            key = (arm, seed, fold)
            require(key in previous and key in previous_units, f"Missing E2 reference arm/unit: {key}")
            left, right = current[key], previous[key]
            missing, extra = set(right) - set(left), set(left) - set(right)
            common = set(left) & set(right)
            differences = [abs(float(left[s]["pred"]) - float(right[s]["pred"])) for s in common]
            row_errors = sum(left[s]["cohort"] != right[s]["cohort"] or float(left[s]["age"]) != float(right[s]["age"]) for s in common)
            checks.append({"arm": arm, "seed": seed, "fold": fold, "matched_rows": len(common),
                           "missing_rows": len(missing), "extra_rows": len(extra), "sample_metadata_errors": row_errors,
                           "different_predictions": sum(d != 0 for d in differences),
                           "max_absolute_difference": max(differences, default=None),
                           "exact_match": bool(common) and not missing and not extra and not row_errors and all(d == 0 for d in differences)})
            new, old = current_units[key], previous_units[key]
            fields = [(name, name) for name in ("n_fit", "n_val", "n_val_cohorts", "n_score", "n_score_cohorts", "n_S", "mseed")]
            if arm in ENET_ARMS:
                fields += [(name, name) for name in ("best_alpha_index", "n_nonzero", "alpha")]
            else:
                fields += [(name, name) for name in ("best_epoch", "epochs_run", "best_epoch_pooled", "best_epoch_cohort", "val_mae")]
                fields.append(("subset_edges", "S_edges"))
            for field, old_field in fields:
                difference = abs(number(new[field], field) - number(old[old_field], old_field))
                metadata.append({"arm": arm, "seed": seed, "fold": fold, "e3_field": field, "e2_field": old_field,
                                 "e3_value": new[field], "e2_value": old[old_field],
                                 "absolute_difference": difference, "exact_match": difference == 0})
    return {"valid": all(r["exact_match"] for r in checks + metadata), "predictions": checks, "metadata": metadata,
            "note": "Seven deterministic arms only; GCN scatter-based real/rewired trajectories are not required to reproduce another run bit-for-bit."}


def main():
    """Write new audit reports after validating a completed E3 run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--e2-run", type=Path, required=True)
    parser.add_argument("--expected-script-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        guard_path(args.output_dir)
        require(not args.output_dir.exists() and not args.output_dir.resolve().is_relative_to(REPO / "results"),
                "Choose a new audit directory outside results/.")
        run, config, tables = load_inputs(args.run)
        ref_run, ref_config, ref_tables = load_inputs(args.e2_run)
        for declaration in ("arms", "output_arms"):
            if declaration in config:
                require(len(config[declaration]) == 39 and set(config[declaration]) == set(EXPECTED_ARMS), "Incorrect E3 arm declaration.")
        require("arms" in config or "output_arms" in config, "E3 must declare its 39 output arms.")
        hashes = source_checks(config, ref_config, args.expected_script_sha256)
        ref_report, _, _ = audit(ref_config, ref_tables, overrides={"arms": list(E2_ARMS)})
        report, recomputed, pairs = audit(config, tables, overrides={"arms": list(EXPECTED_ARMS)},
                                         references=[ENET_ARMS[0], "mlp_S__sel_pooled", "mlp_S__sel_cohort"])
        structure = structure_checks(config, tables)
        parity = reference_checks(tables, ref_tables)
        report.update(run=str(run), e2_run=str(ref_run), source_hash_checks=hashes, structure_checks=structure,
                      e2_reference_checks=parity, valid=report["valid"] and parity["valid"],
                      e2_reference_validation={"valid": ref_report["valid"], "prediction_rows": ref_report["prediction_rows"],
                                               "validated_arm_units": ref_report["validated_arm_units"]})
    except (AuditError, OSError, ValueError, KeyError) as exc:
        print(json.dumps({"valid": False, "error": str(exc)}), file=sys.stderr)
        return 2
    args.output_dir.mkdir(parents=True, exist_ok=False)
    with (args.output_dir / "audit.json").open("x") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    for name, rows in (("recomputed_units", recomputed), ("paired", pairs), ("subset_checks", structure["subset_rows"]),
                       ("e2_prediction_parity", parity["predictions"]), ("e2_unit_parity", parity["metadata"])):
        write_csv(args.output_dir / (name + ".csv"), rows)
    print(json.dumps({"valid": report["valid"], "prediction_rows": report["prediction_rows"],
                      "validated_arm_units": report["validated_arm_units"], "e2_exact_parity": parity["valid"],
                      "output_dir": str(args.output_dir.resolve())}))
    return 0 if report["valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
