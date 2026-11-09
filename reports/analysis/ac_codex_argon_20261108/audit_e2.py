#!/usr/bin/env python3
"""Audit a completed E2 smoke/full run and its original-selector parity with E1.

Pass both result folders explicitly and choose a new --output-dir. This wrapper
adapts output_arms metadata in memory. It never imports model code or changes
result files. It inherits analyze_run.py's closed-path and AC-folder guards.
"""

import argparse
import json
from pathlib import Path
import sys

from analyze_run import AuditError, REPO, audit, guard_path, load_inputs, number, require, token, write_csv


ENET_ARMS = ("enet__sel_pooled_mse", "enet__sel_pooled_mae", "enet__sel_cohort_mae")
TRAJECTORIES = ("mlp_S", "gate_out_S", "gate_out_rewired_S", "gcn_empty_S",
                "gcn_S_rep0", "gcn_S_rep1", "gcn_rewired_S_rep0", "gcn_rewired_S_rep1")
EXPECTED_ARMS = ENET_ARMS + tuple(f"{trajectory}__sel_{selector}"
                                for trajectory in TRAJECTORIES for selector in ("pooled", "cohort"))
E1_MAPPING = {"enet__sel_pooled_mse": "enet", "mlp_S__sel_pooled": "mlp_S",
              "gate_out_S__sel_pooled": "gate_out_S",
              "gate_out_rewired_S__sel_pooled": "gate_out_rewired_S"}
COMMON_UNIT_FIELDS = ("n_fit", "n_val", "n_val_cohorts", "n_score", "n_score_cohorts", "n_S", "S_edges")
E1_COMMON_FIELDS = ("n_fit", "n_val", "n_score", "n_score_cohorts", "n_S", "mseed")
E1_GRAPH_FIELDS = ("out_edges", "swaps_tried", "swaps_accepted", "real_edge_overlap_frac", "in_edges")
E1_GATE_FIELDS = ("n_active_anchors", "isolated_frac", "mean_degree")


def indexed_predictions(rows):
    """Index unique, finite sample predictions by arm and seed/fold."""
    indexed = {}
    for row in rows:
        key = (row["arm"], token(row["seed"]), token(row["fold"]))
        samples = indexed.setdefault(key, {})
        require(bool(row["SampleID"].strip()) and bool(row["cohort"].strip()), f"Empty sample/cohort in {key}.")
        require(row["SampleID"] not in samples, f"Duplicate prediction in {key}.")
        number(row["pred"], f"{key} prediction")
        number(row["age"], f"{key} age")
        samples[row["SampleID"]] = row
    return indexed


def selector_checks(tables):
    """Check unit/trajectory metadata and exact reuse for same-epoch selectors."""
    predictions, units, _ = tables
    indexed = indexed_predictions(predictions)
    unit_rows = {}
    for row in units:
        key = (row["arm"], token(row["seed"]), token(row["fold"]))
        require(key not in unit_rows, f"Duplicate unit metadata row: {key}")
        unit_rows[key] = row
    unit_keys = sorted({(key[1], key[2]) for key in unit_rows})
    checked, same_epoch = 0, 0
    for seed, fold in unit_keys:
        same_unit = [row for (arm, s, f), row in unit_rows.items() if (s, f) == (seed, fold)]
        for field in COMMON_UNIT_FIELDS:
            values = [number(row[field], f"{(seed, fold)} {field}") for row in same_unit]
            require(len(set(values)) == 1, f"Unit metadata varies across arms: {(seed, fold)} {field}")
        for trajectory in TRAJECTORIES:
            pkey = (trajectory + "__sel_pooled", seed, fold)
            ckey = (trajectory + "__sel_cohort", seed, fold)
            pooled, cohort = unit_rows[pkey], unit_rows[ckey]
            for field in ("epochs_run", "best_epoch_pooled", "best_epoch_cohort", "mseed", "numerical_repeat"):
                require(token(pooled[field]) == token(cohort[field]), f"Selector metadata differs: {pkey} {field}")
            require(pooled["trajectory"] == cohort["trajectory"] == trajectory,
                    f"Incorrect trajectory metadata: {pkey}")
            require(pooled["selector"] == "sel_pooled" and cohort["selector"] == "sel_cohort",
                    f"Incorrect selector metadata: {pkey}")
            require(token(pooled["best_epoch"]) == token(pooled["best_epoch_pooled"])
                    and token(cohort["best_epoch"]) == token(cohort["best_epoch_cohort"]),
                    f"Selected-epoch metadata disagrees: {pkey}")
            checked += 1
            if token(pooled["best_epoch"]) == token(cohort["best_epoch"]):
                same_epoch += 1
                require(set(indexed[pkey]) == set(indexed[ckey]), f"Same-epoch sample mismatch: {pkey}")
                require(all(float(indexed[pkey][sid]["pred"]) == float(indexed[ckey][sid]["pred"])
                            for sid in indexed[pkey]), f"Same-epoch predictions differ: {pkey}")
        for base in ("gcn_S", "gcn_rewired_S"):
            left = unit_rows[base + "_rep0__sel_pooled", seed, fold]
            right = unit_rows[base + "_rep1__sel_pooled", seed, fold]
            require(token(left["mseed"]) == token(right["mseed"]),
                    f"Numerical repeats use different seeds: {base}, {(seed, fold)}")
            require(token(left["numerical_repeat"]) == "0" and token(right["numerical_repeat"]) == "1",
                    f"Incorrect numerical-repeat labels: {base}, {(seed, fold)}")
    return {"valid": True, "trajectory_pairs_checked": checked,
            "same_epoch_pairs_with_exact_prediction_identity": same_epoch,
            "note": "GCN numerical repeats are encoded as arms, not independent fold seeds."}


def compare_e1(e2_rows, e1_rows):
    """Measure exact E1 parity for the four unchanged original-selector arms."""
    current, previous = indexed_predictions(e2_rows), indexed_predictions(e1_rows)
    units = sorted({(key[1], key[2]) for key in current})
    comparisons = []
    for e2_arm, e1_arm in E1_MAPPING.items():
        for seed, fold in units:
            key, old_key = (e2_arm, seed, fold), (e1_arm, seed, fold)
            require(old_key in previous, f"E1 reference unit absent: {old_key}")
            new, old = current[key], previous[old_key]
            missing, extra = set(old) - set(new), set(new) - set(old)
            common = set(new) & set(old)
            metadata_errors = sum(new[s]["cohort"] != old[s]["cohort"]
                                  or float(new[s]["age"]) != float(old[s]["age"]) for s in common)
            differences = [abs(float(new[s]["pred"]) - float(old[s]["pred"])) for s in common]
            comparisons.append({"e2_arm": e2_arm, "e1_arm": e1_arm, "seed": seed, "fold": fold,
                                "matched_rows": len(common), "missing_rows": len(missing), "extra_rows": len(extra),
                                "metadata_mismatch_rows": metadata_errors,
                                "different_predictions": sum(value != 0 for value in differences),
                                "max_absolute_difference": max(differences, default=None),
                                "exact_match": bool(common) and not missing and not extra and not metadata_errors
                                and all(value == 0 for value in differences)})
    return {"valid": all(row["exact_match"] for row in comparisons), "comparisons": comparisons,
            "note": "E1 parity checks original selectors only. Cohort-selected predictions may intentionally differ."}


def compare_e1_units(e2_units, e1_units):
    """Compare shared metadata; disclose unavailable E1 alpha-index provenance."""
    def index(rows):
        """Require one metadata row per arm and seed/fold."""
        indexed = {}
        for row in rows:
            key = (row["arm"], token(row["seed"]), token(row["fold"]))
            require(key not in indexed, f"Duplicate metadata row: {key}")
            indexed[key] = row
        return indexed

    current, previous = index(e2_units), index(e1_units)
    units = sorted({(key[1], key[2]) for key in current})
    comparisons = []
    for e2_arm, e1_arm in E1_MAPPING.items():
        for seed, fold in units:
            new = current[e2_arm, seed, fold]
            require((e1_arm, seed, fold) in previous, f"E1 metadata unit absent: {(e1_arm, seed, fold)}")
            old = previous[e1_arm, seed, fold]
            fields = [(name, name, 0.0, False) for name in E1_COMMON_FIELDS]
            # E2's rebuilt S_edges has no equivalent E1 column. Shared in_edges
            # still counts the full-panel graph filtered to S in both runs.
            fields += [(name, name, 0.0, False) for name in E1_GRAPH_FIELDS if name in old or name in new]
            if e1_arm == "enet":
                fields.append(("best_alpha_index", "best_alpha_index", 0.0, True))
                # E1 stores the original ElasticNet nonzero support size as n_S.
                source = "n_nonzero" if old.get("n_nonzero", "") != "" else "n_S"
                fields.append(("n_nonzero", source, 0.0, False))
            else:
                fields += [("best_epoch", "best_epoch", 0.0, False),
                           ("epochs_run", "epochs_run", 0.0, False),
                           ("val_mae", "val_mae", 0.0, False)]
            if e1_arm.startswith("gate_out"):
                fields += [(name, name, 0.0, False) for name in E1_GATE_FIELDS if name in old or name in new]
            for field, old_field, tolerance, allow_missing_old in fields:
                record = {"e2_arm": e2_arm, "e1_arm": e1_arm, "seed": seed, "fold": fold,
                          "e2_field": field, "e1_field": old_field, "e2_value": new.get(field),
                          "e1_value": old.get(old_field), "absolute_difference": None,
                          "absolute_tolerance": tolerance, "status": "match"}
                if field not in new or new[field] == "":
                    record["status"] = "missing_e2_field"
                else:
                    try:
                        new_value = number(new[field], f"E2 {field}")
                        if old_field not in old or old[old_field] == "":
                            record["status"] = "unavailable_in_e1" if allow_missing_old else "missing_e1_field"
                        else:
                            difference = abs(new_value - number(old[old_field], f"E1 {old_field}"))
                            record["absolute_difference"] = difference
                            record["status"] = "match" if difference <= tolerance else "mismatch"
                    except AuditError:
                        record["status"] = "invalid_numeric_value"
                comparisons.append(record)
    unavailable = sum(row["status"] == "unavailable_in_e1" for row in comparisons)
    failed = sum(row["status"] not in ("match", "unavailable_in_e1") for row in comparisons)
    missing = sum(row["status"].startswith("missing_") for row in comparisons)
    return {"valid": failed == 0, "coverage_complete": unavailable == 0 and missing == 0,
            "checked_fields": sum(row["status"] == "match" for row in comparisons),
            "failed_fields": failed, "unavailable_fields": unavailable, "comparisons": comparisons,
            "notes": ["E1 does not record best_alpha_index; an unavailable index is disclosed, not inferred from equal predictions.",
                      "For original ElasticNet only, missing E1 n_nonzero is compared through n_S, its original nonzero support size.",
                      "S_edges is never compared across E1/E2: E2 rebuilds the GCN graph on S. Shared in_edges denotes the same full-panel graph filtered to S in both runs.",
                      "valid requires every verifiable field comparison to pass; coverage_complete additionally requires E1 alpha-index metadata."]}


def main():
    """Write a new independent audit directory for a completed E2 run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--e1-run", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        guard_path(args.output_dir)
        require(not args.output_dir.exists(), "Choose a new output directory.")
        require(not args.output_dir.resolve().is_relative_to(REPO / "results"),
                "Audit reports must be outside results/.")
        run, config, tables = load_inputs(args.run)
        declared = config.get("output_arms", config.get("arms"))
        require(isinstance(declared, list) and len(declared) == 19 and set(declared) == set(EXPECTED_ARMS),
                "E2 config must declare exactly the agreed 19 output arms.")
        report, recomputed, pairs = audit(config, tables, overrides={"arms": list(EXPECTED_ARMS)},
                                         references=[ENET_ARMS[0], "mlp_S__sel_pooled", "mlp_S__sel_cohort"])
        selectors = selector_checks(tables)
        e1_run, _, e1_tables = load_inputs(args.e1_run)
        parity = compare_e1(tables[0], e1_tables[0])
        unit_parity = compare_e1_units(tables[1], e1_tables[1])
        report.update(run=str(run), e1_run=str(e1_run), selector_checks=selectors,
                      e1_original_selector_parity=parity, e1_unit_parity=unit_parity,
                      valid=report["valid"] and parity["valid"] and unit_parity["valid"],
                      config_script_sha256=config.get("script_sha256"))
    except (AuditError, OSError, ValueError, KeyError) as exc:
        print(json.dumps({"valid": False, "error": str(exc)}), file=sys.stderr)
        return 2
    args.output_dir.mkdir(parents=True, exist_ok=False)
    with (args.output_dir / "audit.json").open("x") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    write_csv(args.output_dir / "recomputed_units.csv", recomputed)
    write_csv(args.output_dir / "paired.csv", pairs)
    write_csv(args.output_dir / "e1_parity.csv", parity["comparisons"])
    write_csv(args.output_dir / "e1_unit_parity.csv", unit_parity["comparisons"])
    print(json.dumps({"valid": report["valid"], "prediction_rows": report["prediction_rows"],
                      "validated_arm_units": report["validated_arm_units"],
                      "same_epoch_pairs": selectors["same_epoch_pairs_with_exact_prediction_identity"],
                      "e1_exact_parity": parity["valid"], "e1_unit_parity": unit_parity["valid"],
                      "e1_metadata_coverage_complete": unit_parity["coverage_complete"],
                      "output_dir": str(args.output_dir.resolve())}))
    return 0 if report["valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
