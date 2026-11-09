#!/usr/bin/env python3
"""Independently audit a completed AC run without fitting or importing a model.

Usage: python reports/analysis/ac_codex_argon_20261108/analyze_run.py \
    results/gnn_mlphead_ac --output-dir /tmp/gnn_mlphead_audit

Reads only config.json, predictions.csv.gz, units.csv and summary.csv, from an
AC folder under this repository's results/. Inputs must use the existing AC
schema: SampleID/cohort/age/pred, arm, seed/fold (optionally rotation), and
score_mae/score_mae_cohort. Config must declare all expected arms and axis
values, or the corresponding --expected-* options must provide them.

Differences are arm minus reference: negative favors the arm. A unit is one
seed/fold/rotation combination, not an independent observation. No CI, p-value
or equivalence claim is computed. Summary SDs are descriptive sample SDs.
"""

import argparse
import csv
import gzip
import itertools
import json
import math
from pathlib import Path
import statistics
import sys


REPO = Path(__file__).resolve().parents[3]
INPUT_NAMES = ("config.json", "predictions.csv.gz", "units.csv", "summary.csv")
AXIS_CONFIG = {
    "seed": "seeds", "fold_seed": "fold_seeds", "model_seed": "model_seeds",
    "fold": "folds", "rotation": "rotations", "inner_rotation": "inner_rotations",
}
NOTE = ("Descriptive mean of paired unit cohort-MAE differences; negative favors "
        "the arm. Units overlap and are not independent. No inferential CI, "
        "p-value, equivalence claim, or outer-test conclusion is supplied.")


class AuditError(ValueError):
    """An input fails a completeness, consistency, or path check."""


def require(condition, message):
    """Stop immediately on an invalid input instead of reporting partial pairs."""
    if not condition:
        raise AuditError(message)


def guard_path(path):
    """Reject closed paths before opening or inspecting their contents."""
    for candidate in (path.absolute(), path.resolve()):
        for part in candidate.parts:
            lower = part.lower()
            require(lower not in {"third_party", "runs_with_test_metrics", "agent"}
                    and not lower.startswith(("third_party_runs", "train_log_", "history_", "q_"))
                    and not lower.endswith(".log"), f"Closed path refused: {path}")


def load_inputs(run_path):
    """Read just the four allowed files and detect inputs changing during reads."""
    guard_path(run_path)
    run = run_path.resolve()
    require(run.is_relative_to(REPO / "results"), "Input must be inside this repository's results/.")
    require("_ac" in run.name, "Input must be an AC experiment folder (name contains _ac).")
    files = [run / name for name in INPUT_NAMES]
    for path in files:
        guard_path(path)
        require(path.resolve().parent == run, f"Input symlink outside the run refused: {path}")
        require(path.is_file(), f"Missing required file: {path.name}")
    before = [(p.stat().st_size, p.stat().st_mtime_ns) for p in files]
    config = json.loads(files[0].read_text())
    rows = []
    for path in files[1:]:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", newline="") as handle:
            reader = csv.DictReader(handle)
            require(reader.fieldnames is not None and len(set(reader.fieldnames)) == len(reader.fieldnames),
                    f"Missing or duplicate header in {path.name}")
            table = list(reader)
        require(bool(table), f"Empty file: {path.name}")
        require(all(None not in row and all(v is not None for v in row.values()) for row in table),
                f"Malformed CSV row in {path.name}")
        rows.append(table)
    require(before == [(p.stat().st_size, p.stat().st_mtime_ns) for p in files],
            "Inputs changed during reading; use a completed, stable run.")
    return run, config, rows


def number(value, context):
    """Parse a finite number, naming its location on failure."""
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise AuditError(f"Invalid number in {context}: {value!r}") from exc
    require(math.isfinite(result), f"Non-finite number in {context}: {value!r}")
    return result


def token(value):
    """Normalize integer-valued axis labels from JSON and CSV."""
    text = str(value)
    try:
        numeric = float(text)
        if math.isfinite(numeric) and numeric.is_integer():
            return str(int(numeric))
    except ValueError:
        pass
    return text


def same_set(actual, expected, label):
    """Require an exact set, with bounded diagnostics for absent/extra entries."""
    missing, extra = expected - actual, actual - expected
    require(not missing and not extra,
            f"{label}: missing={sorted(missing)[:8]}, unexpected={sorted(extra)[:8]}")


def assert_metric(actual, reported, tolerance, label, discrepancies):
    """Check an independently recomputed metric using explicit absolute tolerance."""
    gap = abs(actual - number(reported, label))
    discrepancies.append(gap)
    require(gap <= tolerance, f"{label}: recomputed={actual:.12g}, reported={reported}, "
            f"absolute difference={gap:.6g} exceeds tolerance={tolerance:g}")


def audit(config, tables, overrides=None, references=None, unit_atol=1e-7, summary_atol=5.1e-5):
    """Validate rows and metrics, then build descriptive paired comparisons."""
    predictions, units, summaries = tables
    overrides = overrides or {}
    require(isinstance(config, dict), "config.json must contain an object.")
    require(all(tables), "Predictions, units and summary must all have rows.")
    axes = [name for name in AXIS_CONFIG if name in units[0]]
    require("fold" in axes and ("seed" in axes or "fold_seed" in axes),
            "units.csv must have fold and seed (or fold_seed).")
    require(not {"rotation", "inner_rotation"}.issubset(axes), "Ambiguous duplicate rotation axes.")
    require([name for name in AXIS_CONFIG if name in predictions[0]] == axes,
            "Predictions and units use different seed/fold/rotation columns.")
    for axis, config_key in AXIS_CONFIG.items():
        if config_key in config or axis in overrides:
            require(axis in axes, f"Configured {axis} axis is missing from the input tables.")
    for table, required, label in (
        (predictions, {*axes, "SampleID", "cohort", "age", "pred", "arm"}, "predictions"),
        (units, {*axes, "arm", "score_mae", "score_mae_cohort"}, "units"),
        (summaries, {"arm", "score_mae_mean", "score_mae_cohort_mean", "n_units"}, "summary"),
    ):
        require(required.issubset(table[0]), f"{label} lacks columns: {sorted(required - table[0].keys())}")
    arms_raw = overrides.get("arms", config.get("arms"))
    require(isinstance(arms_raw, list) and bool(arms_raw),
            "Expected arms must be declared in config.json or --expected-arms.")
    arms = [str(arm) for arm in arms_raw]
    require(len(arms) >= 2 and all(arm.strip() for arm in arms),
            "Paired comparisons require at least two nonempty expected arms.")
    require(len(set(arms)) == len(arms), "Duplicate expected arms.")
    axis_values = {}
    for axis in axes:
        values = overrides.get(axis, config.get(AXIS_CONFIG[axis]))
        require(isinstance(values, list) and bool(values),
                f"Expected {axis} values must be declared in config or --expected-{axis.replace('_', '-')}s.")
        axis_values[axis] = [token(value) for value in values]
        require(all(value.strip() for value in axis_values[axis]), f"Empty expected {axis} value.")
        require(len(set(axis_values[axis])) == len(values), f"Duplicate expected {axis} values.")
    expected_units = set(itertools.product(*(axis_values[axis] for axis in axes)))
    expected_keys = {(unit, arm) for unit in expected_units for arm in arms}

    def unit_key(row):
        """Return this row's complete unit identity."""
        return tuple(token(row[axis]) for axis in axes)

    grouped = {}
    for index, row in enumerate(predictions, 2):
        key = (unit_key(row), row["arm"])
        samples = grouped.setdefault(key, {})
        sample, cohort = row["SampleID"], row["cohort"]
        require(bool(sample.strip()) and bool(cohort.strip()), f"Empty SampleID/cohort at prediction row {index}.")
        require(sample not in samples, f"Duplicate prediction SampleID {sample!r} in {key}.")
        samples[sample] = (cohort, number(row["age"], f"age row {index}"),
                           number(row["pred"], f"prediction row {index}"))
    same_set(set(grouped), expected_keys, "Prediction arm/unit coverage")
    reported_units = {}
    for row in units:
        key = (unit_key(row), row["arm"])
        require(key not in reported_units, f"Duplicate units.csv key: {key}")
        reported_units[key] = row
    same_set(set(reported_units), expected_keys, "units.csv arm/unit coverage")
    reported_summaries = {}
    for row in summaries:
        require(row["arm"] not in reported_summaries, f"Duplicate summary arm: {row['arm']}")
        reported_summaries[row["arm"]] = row
    same_set(set(reported_summaries), set(arms), "Summary arm coverage")

    metrics, recomputed, unit_gaps, summary_gaps = {}, [], [], []
    for unit in sorted(expected_units):
        reference_rows = grouped[unit, arms[0]]
        for arm in arms:
            key = (unit, arm)
            samples = grouped[key]
            same_set(set(samples), set(reference_rows), f"SampleID coverage for {key}")
            by_cohort = {}
            errors = []
            for sample, (cohort, age, prediction) in samples.items():
                ref_cohort, ref_age, _ = reference_rows[sample]
                require(cohort == ref_cohort and abs(age - ref_age) <= 1e-9,
                        f"Cohort/age mismatch across arms for {key}, SampleID={sample}")
                error = abs(age - prediction)
                errors.append(error)
                by_cohort.setdefault(cohort, []).append(error)
            values = {"score_mae": statistics.fmean(errors),
                      "score_mae_cohort": statistics.fmean(statistics.fmean(e) for e in by_cohort.values())}
            reported = reported_units[key]
            for name, value in values.items():
                assert_metric(value, reported[name], unit_atol, f"{key} {name}", unit_gaps)
            for name, count in (("n_score", len(samples)), ("n_score_cohorts", len(by_cohort))):
                if name in reported:
                    require(number(reported[name], f"{key} {name}") == count, f"Incorrect {name} for {key}.")
            metrics[key] = values
            recomputed.append(dict(zip(axes, unit), arm=arm, n_score=len(samples),
                                   n_score_cohorts=len(by_cohort), **values))
    for arm in arms:
        reported = reported_summaries[arm]
        require(number(reported["n_units"], f"{arm} n_units") == len(expected_units),
                f"Incorrect summary n_units for {arm}.")
        for name in ("score_mae", "score_mae_cohort"):
            values = [metrics[unit, arm][name] for unit in sorted(expected_units)]
            assert_metric(statistics.fmean(values), reported[name + "_mean"], summary_atol,
                          f"summary {arm} {name}_mean", summary_gaps)
            std_name = name + "_std"
            if std_name in reported:
                if len(values) == 1 and reported[std_name] in ("", "nan", "NaN"):
                    continue
                deviation = statistics.stdev(values) if len(values) > 1 else 0.0
                assert_metric(deviation, reported[std_name], summary_atol,
                              f"summary {arm} {std_name}", summary_gaps)

    if references is None:
        configured_references = config.get("references", [])
        require(isinstance(configured_references, list), "config references must be a list.")
        references = list(dict.fromkeys((["enet"] if "enet" in arms else []) + configured_references))
        references = references or [arms[0]]
    require(bool(references) and set(references).issubset(arms), "Unknown or empty comparison references.")
    groups = [("all", {}, sorted(expected_units))]
    breakdown_axes = [axis for axis in axes if axis != "fold"]
    for axis in breakdown_axes:
        position = axes.index(axis)
        for value in axis_values[axis]:
            groups.append((axis, {axis: value}, sorted(u for u in expected_units if u[position] == value)))
    # Joint seed/rotation rows preserve both axes when several model/fold seeds exist.
    if len(breakdown_axes) > 1:
        for values in itertools.product(*(axis_values[axis] for axis in breakdown_axes)):
            selection = dict(zip(breakdown_axes, values))
            subset = sorted(u for u in expected_units if all(u[axes.index(a)] == v for a, v in selection.items()))
            groups.append(("joint", selection, subset))
    pairs = []
    for scope, selection, subset in groups:
        for reference in references:
            for arm in arms:
                if arm == reference:
                    continue
                deltas = [metrics[u, arm]["score_mae_cohort"] - metrics[u, reference]["score_mae_cohort"] for u in subset]
                wins = sum(d < -unit_atol for d in deltas)
                losses = sum(d > unit_atol for d in deltas)
                pairs.append({"scope": scope, "group": json.dumps(selection, sort_keys=True),
                              "arm": arm, "reference": reference, "n_units": len(subset),
                              "mean_cohort_mae_difference": statistics.fmean(deltas),
                              "arm_wins": wins, "reference_wins": losses,
                              "ties": len(deltas) - wins - losses})
    report = {"valid": True, "note": NOTE, "axes": axis_values, "arms": arms,
              "references": references, "expected_units": len(expected_units),
              "validated_arm_units": len(metrics), "prediction_rows": len(predictions),
              "checks": {"unique_predictions": True, "finite_ages_and_predictions": True,
                         "complete_configured_coverage": True, "matched_sample_cohort_age_rows": True,
                         "unit_and_summary_mae_agree": True},
              "unit_atol": unit_atol, "summary_atol": summary_atol,
              "max_unit_metric_difference": max(unit_gaps),
              "max_summary_metric_difference": max(summary_gaps),
              "paired_comparisons": pairs}
    return report, recomputed, pairs


def write_csv(path, rows):
    """Write a new CSV without replacing an existing report."""
    with path.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    """Run the audit and write JSON plus descriptive pair/unit CSV reports."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--references", nargs="+", help="Default: enet plus config references, or first arm.")
    parser.add_argument("--expected-arms", nargs="+")
    for axis in AXIS_CONFIG:
        parser.add_argument("--expected-" + axis.replace("_", "-") + "s", nargs="+")
    parser.add_argument("--unit-atol", type=float, default=1e-7)
    parser.add_argument("--summary-atol", type=float, default=5.1e-5, help="Default accommodates 4-decimal summaries.")
    args = parser.parse_args()
    output = args.output_dir
    try:
        guard_path(output)
        require(not output.resolve().is_relative_to((REPO / "results").resolve()),
                "Write audit reports outside results/ to keep experiment outputs unchanged.")
        require(all(math.isfinite(v) and v >= 0 for v in (args.unit_atol, args.summary_atol)),
                "Tolerances must be finite and nonnegative.")
        require(not output.exists(), "Output directory already exists; choose a new audit directory.")
        overrides = {"arms": args.expected_arms} if args.expected_arms else {}
        for axis in AXIS_CONFIG:
            value = getattr(args, "expected_" + axis + "s")
            if value is not None:
                overrides[axis] = value
        run, config, tables = load_inputs(args.run)
        report, units, pairs = audit(config, tables, overrides, args.references, args.unit_atol, args.summary_atol)
        report["run"] = str(run)
        report["config_commit"] = config.get("commit")
    except (AuditError, OSError, ValueError, KeyError, csv.Error) as exc:
        print(json.dumps({"valid": False, "error": str(exc), "note": NOTE}), file=sys.stderr)
        return 2
    output.mkdir(parents=True, exist_ok=False)
    with (output / "audit.json").open("x") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    write_csv(output / "paired.csv", pairs)
    write_csv(output / "recomputed_units.csv", units)
    print(json.dumps({"valid": True, "prediction_rows": report["prediction_rows"],
                      "validated_arm_units": report["validated_arm_units"], "output_dir": str(output.resolve())}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
