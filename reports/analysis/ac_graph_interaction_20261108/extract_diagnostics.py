"""Reproduce E8 diagnostics from audited saved artifacts, without fitting models.

Run from any directory with the project Python environment. Only the adjacent
diagnostics_summary.json is written. Input hashes must match full_audit/audit.json.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path
import statistics
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUN = ROOT / "results/graph_interaction_context_ac_codex_e8_20261108"
AUDIT = HERE / "full_audit/audit.json"
OUTPUT = HERE / "diagnostics_summary.json"
AXES = {(seed, fold) for seed in range(3) for fold in range(5)}
KINDS = ("out_linear", "out_product", "out_resid_product", "out_product_rew0",
         "out_product_rew1", "out_resid_product_rew0", "out_resid_product_rew1", "square")
PRODUCT_KINDS = ("out_product", "out_product_rew0", "out_product_rew1")
RESIDUAL_KINDS = ("out_resid_product", "out_resid_product_rew0", "out_resid_product_rew1")
CSV_NAMES = {"config.json", "units.csv", "predictions.csv.gz", "summary.csv", "paired.csv",
             "memberships.jsonl", "graphs.jsonl", "contexts.jsonl", "ridge_path.csv"}
NPZ_NAMES = {f"artifacts/unit_s{s}_f{f}.npz" for s, f in AXES}


def digest(content):
    """Hash bytes read from one allowlisted artifact."""
    return hashlib.sha256(content).hexdigest()


def read_bound_inputs():
    """Require a successful full audit and verify exactly its allowlisted artifacts."""
    audit_bytes = AUDIT.read_bytes()
    audit = json.loads(audit_bytes)
    if (audit.get("valid") is not True or audit.get("scope") != "full"
            or audit.get("arm_units") != 195 or audit.get("prediction_rows") != 192387
            or audit.get("ridge_path_rows") != 1200 or Path(audit["run"]).resolve() != RUN.resolve()):
        raise ValueError("a passing full E8 audit is required before result inspection")
    hashes = audit["input_sha256"]
    if set(hashes) != CSV_NAMES | NPZ_NAMES:
        raise ValueError("unexpected or incomplete audited artifact allowlist")
    inputs = {}
    for relative in sorted(hashes):
        path = RUN / relative
        if path.is_symlink() or path.parent.is_symlink():
            raise ValueError("symlinked result artifact")
        content = path.read_bytes()
        if digest(content) != hashes[relative]:
            raise ValueError(f"artifact changed since audit: {relative}")
        inputs[relative] = content
    return audit, audit_bytes, hashes, inputs


def csv_rows(content):
    """Parse saved CSV bytes without importing any model code."""
    return list(csv.DictReader(io.StringIO(content.decode())))


def unit_key(record):
    """Return the fixed seed/fold identity of one saved row."""
    return int(record["seed"]), int(record["fold"])


def strict_flag(value):
    """Parse an explicitly saved Boolean without treating strings as truth values."""
    if value not in ("True", "False"):
        raise ValueError(f"invalid Boolean {value!r}")
    return value == "True"


def main():
    """Verify inputs, calculate descriptive summaries and write one reproducible JSON."""
    script_bytes = Path(__file__).read_bytes()
    audit, audit_bytes, hashes, inputs = read_bound_inputs()
    config = json.loads(inputs["config.json"])
    if (config.get("status") != "complete" or config.get("completed_arm_units") != 195
            or config.get("prediction_rows") != 192387 or config.get("ridge_path_rows") != 1200
            or config.get("seeds") != [0, 1, 2] or config.get("folds") != [0, 1, 2, 3, 4]):
        raise ValueError("full completed config required")
    units = csv_rows(inputs["units.csv"])
    contexts = [json.loads(line) for line in inputs["contexts.jsonl"].decode().splitlines()]
    ridge = csv_rows(inputs["ridge_path.csv"])
    if len(units) != 195 or len(contexts) != 120 or len(ridge) != 1200:
        raise ValueError("incomplete saved tables")
    ui = {(*unit_key(r), r["arm"]): r for r in units}
    ci = {(*unit_key(r), r["context_kind"]): r for r in contexts}
    if (len(ui) != 195 or set(ui) != {(s, f, a) for s, f in AXES for a in config["arms"]}
            or len(ci) != 120 or set(ci) != {(s, f, k) for s, f in AXES for k in KINDS}):
        raise ValueError("duplicate or missing axes")
    baseline = {key: ui[(*key, "mlp_S__sel_pooled")] for key in AXES}
    correlation_values = {kind: [] for kind in PRODUCT_KINDS}
    correlation_units = {kind: [] for kind in PRODUCT_KINDS}
    isolation = []
    for seed, fold in sorted(AXES):
        relative = f"artifacts/unit_s{seed}_f{fold}.npz"
        with np.load(io.BytesIO(inputs[relative]), allow_pickle=False) as arrays:
            support = arrays["support_positions"]
            isolates = arrays["target_degree_real"][support] == 0
            n_s = len(support)
            if n_s != int(baseline[seed, fold]["n_S"]):
                raise ValueError("support count mismatch")
            for kind in KINDS:
                record = ci[seed, fold, kind]
                if (record["artifact_path"] != relative or record["artifact_sha256"] != hashes[relative]
                        or record["source_dim"] != n_s):
                    raise ValueError("context artifact binding mismatch")
                constant = arrays[kind + "__column_constant"].astype(bool)
                floored = arrays[kind + "__column_floored"].astype(bool)
                raw_sd = arrays[kind + "__column_raw_sd"]
                if (not np.array_equal(constant, raw_sd == 0)
                        or not np.array_equal(floored, raw_sd < 1e-6)
                        or int(constant.sum()) != record["constant_columns"]
                        or int(floored.sum()) != record["floored_columns"]):
                    raise ValueError("saved column flags/counts disagree")
                expected_constant = np.zeros_like(isolates) if kind == "square" else isolates
                if not np.array_equal(constant, expected_constant) or not np.array_equal(floored, constant):
                    raise ValueError("observed isolation/constant-column finding no longer holds")
            isolation.append({"seed": seed, "fold": fold, "n_support": n_s,
                              "isolated_anchors": int(isolates.sum()), "isolate_fraction": float(isolates.mean())})
            for kind in PRODUCT_KINDS:
                record = ci[seed, fold, kind]
                values = arrays[kind + "__raw_product_square_corr"]
                valid_raw = arrays[kind + "__raw_product_square_corr_valid"]
                if not np.isin(valid_raw, [0, 1]).all():
                    raise ValueError("invalid saved correlation mask")
                valid = valid_raw.astype(bool)
                if values.shape != (n_s,) or valid.shape != (n_s,) or not np.isfinite(values).all():
                    raise ValueError("invalid per-anchor correlation array")
                counterpart = kind.replace("out_product", "out_resid_product")
                if (not np.array_equal(values, arrays[counterpart + "__raw_product_square_corr"])
                        or not np.array_equal(valid_raw, arrays[counterpart + "__raw_product_square_corr_valid"])):
                    raise ValueError("raw/residual copies of raw diagnostic disagree")
                v = values[valid]
                if len(v) == 0 or (np.abs(v) > 1 + 1e-12).any():
                    raise ValueError("no eligible anchors or invalid correlation")
                mean_abs = float(np.abs(v).mean())
                if (len(v) != record["raw_product_square_valid_columns"]
                        or abs(mean_abs - record["raw_product_square_mean_abs_corr"]) > 1e-12):
                    raise ValueError("saved mean correlation does not match masked array")
                correlation_values[kind].extend(v.tolist())
                correlation_units[kind].append({"seed": seed, "fold": fold, "total_anchors": n_s,
                                                "eligible_anchors": len(v), "mean_absolute_correlation": mean_abs,
                                                "mean_signed_correlation": float(v.mean()),
                                                "mean_empirical_per_anchor_r_squared": float(np.square(v).mean())})

    correlations = {}
    for kind in PRODUCT_KINDS:
        rows, v = correlation_units[kind], np.array(correlation_values[kind])
        equal_means = [row["mean_absolute_correlation"] for row in rows]
        seeds = [statistics.mean(row["mean_absolute_correlation"] for row in rows if row["seed"] == seed) for seed in range(3)]
        correlations[kind] = {
            "eligible_anchor_unit_occurrences": len(v), "total_anchor_unit_occurrences": sum(r["total_anchors"] for r in rows),
            "eligible_per_unit_range": [min(r["eligible_anchors"] for r in rows), max(r["eligible_anchors"] for r in rows)],
            "equal_unit_mean_absolute_correlation": statistics.mean(equal_means),
            "sd_across_unit_means": statistics.stdev(equal_means), "seed_mean_absolute_correlations": seeds,
            "sd_across_three_seed_means": statistics.stdev(seeds),
            "anchor_occurrence_weighted_mean_absolute_correlation": float(np.abs(v).mean()),
            "anchor_occurrence_weighted_mean_signed_correlation": float(v.mean()),
            "negative_correlation_occurrences": int((v < 0).sum()),
            "absolute_correlation_quantiles_0_25_50_75_100": np.quantile(np.abs(v), [0, .25, .5, .75, 1]).tolist(),
            "unit_mean_absolute_correlation_range": [min(equal_means), max(equal_means)],
            "equal_unit_mean_empirical_per_anchor_r_squared": statistics.mean(r["mean_empirical_per_anchor_r_squared"] for r in rows),
            "anchor_occurrence_weighted_mean_r_squared": float(np.square(v).mean()), "per_unit": rows,
        }
    columns, projection = {}, {}
    for kind in KINDS:
        rows = [ci[s, f, kind] for s, f in sorted(AXES)]
        columns[kind] = {"constant_anchor_occurrences": sum(r["constant_columns"] for r in rows),
                         "constant_per_unit_range": [min(r["constant_columns"] for r in rows), max(r["constant_columns"] for r in rows)],
                         "floored_anchor_occurrences": sum(r["floored_columns"] for r in rows),
                         "max_recorded_abs_standardized_fit_mean": max(r["fit_score_max_abs_mean"] for r in rows)}
        if kind in RESIDUAL_KINDS:
            projection[kind] = {"max_recorded_abs_own_square_correlation": max(r["projection_max_abs_square_corr"] for r in rows),
                                "max_recorded_abs_residual_mean": max(r["projection_max_abs_residual_mean"] for r in rows),
                                "constant_square_anchor_occurrences": sum(r["projection_constant_square_columns"] for r in rows),
                                "eligible_anchor_occurrences": sum(r["projection_valid_correlation_columns"] for r in rows)}

    engagement = {}
    for kind in KINDS:
        rows = sorted((r for r in units if r["context_kind"] == kind), key=unit_key)
        if len(rows) != 15 or {unit_key(r) for r in rows} != AXES:
            raise ValueError("incomplete correction engagement records")
        active = [r for r in rows if strict_flag(r["correction_enabled"])]
        counts = {}
        for row in rows:
            enabled = strict_flag(row["correction_enabled"])
            if enabled != (int(float(row["ridge_candidate_index"])) != 0):
                raise ValueError("engagement flag differs from selected candidate")
            label = format(float(row["ridge_lambda"]), "g") if enabled else "off"
            counts[label] = counts.get(label, 0) + 1
        shifts = [float(r["score_prediction_change_mae_years"]) for r in rows]
        val_differences = [float(r["val_mae_pooled"]) - float(baseline[unit_key(r)]["val_mae_pooled"]) for r in rows]
        engagement[kind] = {"nonoff_units": len(active), "off_units": 15 - len(active),
                            "nonoff_by_seed": [sum(int(r["seed"]) == s for r in active) for s in range(3)],
                            "lambda_counts": counts, "equal_unit_mean_absolute_prediction_shift_years": statistics.mean(shifts),
                            "median_unit_absolute_prediction_shift_years": statistics.median(shifts),
                            "maximum_unit_mean_absolute_prediction_shift_years": max(shifts),
                            "mean_among_active_units_absolute_prediction_shift_years": statistics.mean(float(r["score_prediction_change_mae_years"]) for r in active) if active else 0.0,
                            "largest_sample_prediction_shift_years": max(float(r["score_prediction_change_max_abs_years"]) for r in rows),
                            "mean_unit_cohort_mae": statistics.mean(float(r["score_mae_cohort"]) for r in rows),
                            "mean_unit_sample_mae": statistics.mean(float(r["score_mae"]) for r in rows),
                            "mean_validation_pooled_mae_difference_from_baseline": statistics.mean(val_differences)}
        for role in ("fit", "val", "score"):
            engagement[kind][f"equal_unit_mean_{role}_correction_rms_normalized"] = statistics.mean(float(r[f"{role}_correction_rms"]) for r in rows)
    solved = [row for row in ridge if int(row["candidate_index"]) != 0]
    if len(solved) != 1080:
        raise ValueError("incomplete positive-penalty ridge path")
    result = {
        "schema": "e8-saved-diagnostics-v1", "run": str(RUN), "audit": str(AUDIT),
        "script_sha256": digest(script_bytes), "python": sys.version, "numpy": np.__version__,
        "audit_sha256": digest(audit_bytes), "input_sha256": hashes,
        "definitions": {
            "eligibility": "Use saved raw_product_square_corr_valid==1, generated from fitting-row centered product/square norm product >1e-12. No eligibility is inferred from age, score or correlation sign.",
            "equal_unit_correlation": "Within each of 15 units, average absolute saved Pearson correlations over its eligible anchors; then average those 15 means equally.",
            "anchor_weighted_correlation": "Average all eligible anchor-unit occurrences equally. Repeated CpGs and overlapping fitting samples remain repeated; these are not unique or independent probes.",
            "r_squared": "Square each measured per-anchor product/square correlation before averaging. Not squared mean correlation, not a Gaussian approximation, not a pooled variance share or age-information estimate.",
            "projection": "Projection summaries are recorded fitting-row checks from the completed run. No raw training matrix is loaded and no regression is refitted here.",
            "prediction_shift": "Mean absolute change from fixed pooled-selected MLP age predictions, first within unit then equally across 15 units including off heads. This is not error improvement.",
            "stationarity": "Summarize recorded source-checked certificates; do not independently recompute Z, residual targets or gradients.",
        },
        "correlations": correlations, "projection_recorded_checks": projection, "columns": columns,
        "isolation": {"all_seven_graph_context_constant_masks_equal_isolates": True,
                      "no_nonconstant_column_floored": True, "units_with_isolates": sum(r["isolated_anchors"] > 0 for r in isolation),
                      "isolated_anchor_occurrences": sum(r["isolated_anchors"] for r in isolation),
                      "total_anchor_occurrences": sum(r["n_support"] for r in isolation),
                      "equal_unit_isolate_fraction": statistics.mean(r["isolate_fraction"] for r in isolation),
                      "anchor_occurrence_weighted_isolate_fraction": sum(r["isolated_anchors"] for r in isolation) / sum(r["n_support"] for r in isolation),
                      "per_unit": isolation},
        "engagement": engagement,
        "ridge_recorded_checks": {"candidate_rows": len(ridge), "positive_penalty_solutions": len(solved),
                                  "max_relative_stationarity": max(float(r["stationarity_relative_l2"]) for r in solved),
                                  "max_absolute_stationarity": max(float(r["stationarity_max_abs"]) for r in solved)},
        "limitations": ["Descriptive analysis of 15 overlapping, repeatedly inspected development units; no independent-unit inference.",
                        "Own-square orthogonality is a fitting-row property, not demonstrated on scoring rows or against all within-S functions.",
                        "Correlations and correction engagement do not establish denoising, conditional-information bounds or universal graph failure."],
    }
    for relative, expected in hashes.items():
        if digest((RUN / relative).read_bytes()) != expected:
            raise ValueError(f"input changed during extraction: {relative}")
    if AUDIT.read_bytes() != audit_bytes or Path(__file__).read_bytes() != script_bytes:
        raise ValueError("audit or extraction source changed during execution")
    OUTPUT.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({"output": str(OUTPUT), "sha256": digest(OUTPUT.read_bytes()),
                      "script_sha256": digest(script_bytes), "verified_input_files": len(hashes)}))


if __name__ == "__main__":
    main()
