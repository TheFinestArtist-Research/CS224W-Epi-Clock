"""Report a successfully audited full E13 run; never inspect partial or smoke runs.

Run with the repository's .venv/bin/python and the expected completed full-audit
SHA-256. This script makes no model fits or outcome-dependent selection changes.
Existing identical reporting files are accepted; changed bytes are refused.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd


PLAN_SHA256 = "5518ba8ba9e374aec624d72ae815e88ee857388a35a9b87e8533d59102093d1b"
BASELINE = "mlp_S__sel_pooled"
HEADS = (
    ("mlp_S_input_backup_real__sel_pooled", "real"),
    ("mlp_S_input_backup_rew0__sel_pooled", "rew0"),
    ("mlp_S_input_backup_rew1__sel_pooled", "rew1"),
    ("mlp_S_input_pca16__sel_pooled", "pca16"),
    ("mlp_S_input_shrink__sel_pooled", "shrink"),
)
ARMS = (
    "enet__sel_pooled_mse", "enet__sel_pooled_mae", "enet__sel_cohort_mae",
    BASELINE, "mlp_S__sel_cohort", "mlp_S_ridge_square__sel_pooled",
) + tuple(arm for arm, _ in HEADS)
PRIMARY = HEADS[0][0]
COMPARATORS = (BASELINE,) + tuple(arm for arm, _ in HEADS[1:])
SCALES = ("score_mae_cohort", "score_mae")
RESIDUAL_FIELDS = ("mae", "mean_centered_mae", "remainder", "absolute_cohort_mean_residual")


def require(condition: bool, message: str) -> None:
    """Reject incomplete or inconsistent evidence with an explicit error."""
    if not condition:
        raise ValueError(message)


def sha256(path: Path) -> str:
    """Hash an existing local file without changing it."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def put(path: Path, content: str) -> None:
    """Create output bytes, or accept only an identical existing output."""
    raw = content.encode()
    if path.exists():
        require(path.is_file() and not path.is_symlink() and path.read_bytes() == raw,
                f"Refusing to replace different or non-regular output: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(raw)


def bound_full_run(report: Path, expected_audit_sha256: str):
    """Verify the completed full audit and every bound input before parsing predictions."""
    require(bool(re.fullmatch(r"[0-9a-f]{64}", expected_audit_sha256)), "An explicit full-audit SHA-256 is required")
    repo = report.parents[2]
    audit_path = report / "full_audit/audit.json"
    require(audit_path.is_file() and not audit_path.is_symlink(), "Completed full audit is missing")
    require(sha256(audit_path) == expected_audit_sha256, "Full-audit SHA-256 differs")
    audit = json.loads(audit_path.read_text())
    require(audit.get("valid") is True and audit.get("scope") == "full"
            and audit.get("fixed_screen_evaluated") is True, "A valid completed full audit is required")
    require((audit.get("arm_units"), audit.get("prediction_rows"), audit.get("ridge_path_rows"),
             audit.get("alpha_path_rows")) == (165, 162789, 150, 600), "Audit is not the declared full E13 run")
    for key in ("metrics", "E4_references", "E8_references", "continuity"):
        require(audit.get(key, {}).get("valid") is True, "Incomplete audit component: " + key)
    require(audit.get("provenance", {}).get("completed_before_prediction_read") is True,
            "Missing successful completion/provenance gate")
    require(sha256(report / "PLAN.md") == PLAN_SHA256
            and audit["provenance"].get("plan_sha256") == PLAN_SHA256, "Plan identity differs")
    require(sha256(report / "audit.py") == audit.get("auditor_sha256"), "Auditor identity differs")
    run = Path(audit["run"]).resolve()
    require(run.parent == (repo / "results").resolve()
            and run.name.startswith("input_denoise_context_ac_") and "smoke" not in run.name,
            "Audit does not name a permitted full E13 result folder")
    hashes = audit.get("input_sha256")
    require(isinstance(hashes, dict), "Missing audited input bindings")
    expected_files = {"config.json", "units.csv", "predictions.csv.gz", "summary.csv", "paired.csv",
                      "memberships.jsonl", "graphs.jsonl", "contexts.jsonl", "discovery.jsonl",
                      "ridge_path.csv", "alpha_path.csv"}
    expected_files.update(f"artifacts/unit_s{seed}_f{fold}.npz" for seed in range(3) for fold in range(5))
    require(set(hashes) == expected_files, "Incomplete or unexpected full-run input bindings")
    # No prediction table, unit metric, graph record or NPZ is parsed before all
    # its bytes have been verified against the successful full-audit manifest.
    for name, digest in hashes.items():
        path = run / name
        require(path.is_file() and not path.is_symlink() and run in path.resolve().parents,
                "Unsafe or missing audited artifact: " + name)
        require(sha256(path) == digest, "Audited input changed: " + name)
    config = json.loads((run / "config.json").read_text())
    require(config.get("status") == "complete" and config.get("seeds") == [0, 1, 2]
            and config.get("folds") == list(range(5)) and config.get("output_arms") == list(ARMS),
            "Bound run completion or axes differ")
    require(config.get("completed_arm_units") == 165 and config.get("prediction_rows") == 162789
            and config.get("alpha_path_rows") == 600 and config.get("ridge_path_rows") == 150,
            "Bound run completion counts differ")
    return run, config, audit, audit_path


def summarize_arms(units: pd.DataFrame):
    """Keep seed SD, unit SD and metric weighting explicitly distinct."""
    seeds = units.groupby(["arm", "seed"], sort=True)[list(SCALES)].mean().reset_index()
    rows = []
    for arm in ARMS:
        part = units.loc[units.arm == arm]
        seed_part = seeds.loc[seeds.arm == arm].set_index("seed")
        for scale in SCALES:
            rows.append({"arm": arm, "scale": scale, "n_units": len(part),
                         "mean": part[scale].mean(), "sd_15_unit_values": part[scale].std(ddof=1),
                         "sd_3_seed_means": seed_part[scale].std(ddof=1),
                         **{f"seed_{seed}_mean": seed_part.loc[seed, scale] for seed in range(3)}})
    return pd.DataFrame(rows), seeds


def primary_comparisons(units: pd.DataFrame):
    """Describe every primary contrast and apply only the five prespecified comparisons."""
    rows, unit_rows, fixed = [], [], []
    for scale in SCALES:
        wide = units.pivot(index=["seed", "fold"], columns="arm", values=scale)
        for reference in (arm for arm in ARMS if arm != PRIMARY):
            difference = wide[PRIMARY] - wide[reference]
            seed_means = difference.groupby(level="seed").mean()
            row = {"candidate": PRIMARY, "reference": reference, "scale": scale,
                   "n_units": len(difference), "mean_difference": difference.mean(),
                   "median_difference": difference.median(), "sd_15_unit_differences": difference.std(ddof=1),
                   "sd_3_seed_mean_differences": seed_means.std(ddof=1),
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
    sample_change = next(row["mean_difference"] for row in rows
                         if row["scale"] == "score_mae" and row["reference"] == BASELINE)
    passes = bool(sample_change <= 0 and all(row["mean_lower"] and row["all_three_seed_means_lower"] for row in fixed))
    for row in fixed:
        row.update({"mean_sample_difference_vs_MLP": sample_change, "sample_MAE_not_worse_vs_MLP": sample_change <= 0,
                    "candidate_passes_fixed_development_screen": passes})
    return pd.DataFrame(rows), pd.DataFrame(unit_rows), pd.DataFrame(fixed), passes


def selected_transforms(units: pd.DataFrame):
    """Separate selected alpha, changed inputs and changed predictions."""
    selected = units.loc[units.arm.isin([arm for arm, _ in HEADS])].copy()
    common = ["seed", "fold", "arm", "context_kind", "selected_alpha_index", "selected_alpha",
              "minimum_tie_count", "selected_alpha_zero", "nonzero_alpha_exact_scoring_baseline",
              "fit_prediction_exact_baseline", "val_prediction_exact_baseline", "score_prediction_exact_baseline",
              "fit_prediction_change_mae_years", "val_prediction_change_mae_years",
              "score_prediction_change_mae_years", "score_prediction_change_max_abs_years",
              "n_fit", "n_val", "n_score", "n_S", "n_O", "backbone_sha256",
              "base_best_epoch", "base_epochs_run", "n_params", "n_age_residual_correction_parameters"]
    common += [name for name in selected.columns if name.startswith(("fit_input_", "val_input_", "score_input_"))]
    selected = selected[common].sort_values(["arm", "seed", "fold"]).reset_index(drop=True)
    flags = [name for name in selected if name.endswith(("exact_identity", "exact_baseline"))]
    flags += ["selected_alpha_zero", "nonzero_alpha_exact_scoring_baseline"]
    for name in dict.fromkeys(flags):
        require(selected[name].isin([True, False]).all(), "Invalid saved selection flag: " + name)
        selected[name] = selected[name].astype(bool)
    summaries = []
    for arm, part in selected.groupby("arm", sort=True):
        row = {"arm": arm, "n_units": len(part), "alpha_zero_units": int(part.selected_alpha_zero.sum()),
               "nonzero_alpha_units": int((~part.selected_alpha_zero).sum()),
               "selected_scoring_predictions_exact_baseline_units": int(part.score_prediction_exact_baseline.sum()),
               "nonzero_alpha_exact_scoring_baseline_units": int(part.nonzero_alpha_exact_scoring_baseline.sum()),
               "changed_float32_scoring_input_units": int((~part.score_input_float32_exact_identity).sum()),
               "multiple_minimum_tie_units": int((part.minimum_tie_count > 1).sum()),
               **{f"selected_alpha_index_{index}_units": int((part.selected_alpha_index == index).sum()) for index in range(8)}}
        for role in ("fit", "val", "score"):
            row[f"mean_selected_{role}_input_perturbation_rms"] = part[f"{role}_input_perturbation_rms"].mean()
            row[f"mean_selected_{role}_prediction_change_mae_years"] = part[f"{role}_prediction_change_mae_years"].mean()
        summaries.append(row)
    return selected, pd.DataFrame(summaries)


def cohort_error_tables(predictions: pd.DataFrame):
    """Compute residual identities with equal-cohort, then equal-unit weighting."""
    rows = []
    for keys, part in predictions.groupby(["arm", "seed", "fold", "cohort"], sort=True):
        residual = part.pred.to_numpy(dtype=np.float64) - part.age.to_numpy(dtype=np.float64)
        mean_residual = residual.mean()
        mae = np.abs(residual).mean()
        centered = np.abs(residual - mean_residual).mean()
        rows.append(dict(zip(["arm", "seed", "fold", "cohort"], keys)) | {
            "n_samples": len(part), "mae": mae, "mean_centered_mae": centered,
            "remainder": mae - centered, "absolute_cohort_mean_residual": abs(mean_residual),
        })
    cohorts = pd.DataFrame(rows)
    counts = cohorts.groupby(["arm", "seed", "fold"]).cohort.transform("size")
    unit_counts = cohorts[["arm", "seed", "fold"]].drop_duplicates().groupby("arm").size()
    cohorts["equal_unit_cohort_weight"] = 1 / counts / cohorts.arm.map(unit_counts)
    units = cohorts.groupby(["arm", "seed", "fold"], sort=True)[list(RESIDUAL_FIELDS)].mean()
    summary = units.groupby(level="arm", sort=True).mean()
    return cohorts, units.reset_index(), summary.reset_index()


def residual_differences(summary: pd.DataFrame):
    """Report the additive accounting and separate absolute mean residual for paired arms."""
    means = summary.set_index("arm")
    pairs = [(PRIMARY, arm) for arm in ARMS if arm != PRIMARY]
    pairs += [(arm, BASELINE) for arm, _ in HEADS[1:]]
    return pd.DataFrame([{"candidate": arm, "reference": reference,
                          **(means.loc[arm, list(RESIDUAL_FIELDS)] - means.loc[reference, list(RESIDUAL_FIELDS)]).to_dict()}
                         for arm, reference in pairs])


def cohort_contributions(cohorts: pd.DataFrame):
    """Keep every cohort's contribution to the overall paired cohort-MAE difference."""
    base = cohorts.loc[cohorts.arm == PRIMARY].set_index(["seed", "fold", "cohort"])
    rows = []
    for reference in (arm for arm in ARMS if arm != PRIMARY):
        other = cohorts.loc[cohorts.arm == reference].set_index(["seed", "fold", "cohort"])
        difference = base.mae - other.mae
        for (seed, fold, cohort), value in difference.items():
            identity = (seed, fold, cohort)
            rows.append({"candidate": PRIMARY, "reference": reference, "seed": seed, "fold": fold,
                         "cohort": cohort, "n_samples": int(base.loc[identity, "n_samples"]),
                         "paired_cohort_mae_difference": value,
                         "overall_equal_unit_cohort_weight": base.loc[identity, "equal_unit_cohort_weight"],
                         "overall_mean_unit_contribution": value * base.loc[identity, "equal_unit_cohort_weight"]})
    return pd.DataFrame(rows)


def transform_tables(run: Path, units: pd.DataFrame, discoveries: list[dict], graphs: list[dict]):
    """Expose already audited transform certificates, fallback counts and graph degrees."""
    lookup = units.set_index(["arm", "seed", "fold"])
    fallback_rows, candidate_rows, graph_rows = [], [], []
    for discovery in discoveries:
        seed, fold = discovery["seed"], discovery["fold"]
        diagnostics = discovery["helper_diagnostics"]
        for arm, kind in HEADS:
            selected = lookup.loc[(arm, seed, fold)]
            record = diagnostics["kinds"][kind]
            row = {"seed": seed, "fold": fold, "arm": arm, "kind": kind,
                   "selected_alpha_index": int(selected.selected_alpha_index),
                   "n_fit": diagnostics["n_fit"], "n_S": diagnostics["n_S"],
                   **{key: value for key, value in record.items() if not isinstance(value, (list, dict))}}
            fallback_rows.append(row)
            for candidate in record["fit_candidates"]:
                # These records are fitting-statistic certificates: the prepared
                # inputs needed to independently reproduce them were not saved.
                candidate_rows.append({"seed": seed, "fold": fold, "arm": arm, "kind": kind,
                                       "selected": candidate["candidate_index"] == int(selected.selected_alpha_index),
                                       **candidate})
        archive_path = run / discovery["artifact_path"]
        with np.load(archive_path, allow_pickle=False) as arrays:
            for graph in (row for row in graphs if row["seed"] == seed and row["fold"] == fold):
                kind = graph["graph_kind"]
                row = {key: value for key, value in graph.items()
                       if key not in ("artifact_path", "artifact_sha256", "artifact_bytes")}
                row["n_S"] = diagnostics["n_S"]
                row["isolated_anchor_fraction"] = row["isolated_anchors"] / diagnostics["n_S"]
                for role in ("source", "target"):
                    active = arrays[f"{role}_degree_{kind}"]
                    active = active[active > 0]
                    row[f"active_{role}_count"] = len(active)
                    for label, value in (("min", active.min()), ("median", np.median(active)),
                                         ("mean", active.mean()), ("max", active.max())):
                        row[f"active_{role}_degree_{label}"] = value
                graph_rows.append(row)
    return pd.DataFrame(fallback_rows), pd.DataFrame(candidate_rows), pd.DataFrame(graph_rows)


def main() -> None:
    """Refuse uncompleted evidence, then write only deterministic descriptive reports."""
    report = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-audit-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, default=report / "reporting")
    args = parser.parse_args()
    run, config, audit, audit_path = bound_full_run(report, args.expected_audit_sha256)
    output = args.output_dir.resolve()
    require(output != run and run not in output.parents, "Reporting output must be outside the completed run")
    units = pd.read_csv(run / "units.csv")
    predictions = pd.read_csv(run / "predictions.csv.gz")
    discoveries = [json.loads(line) for line in (run / "discovery.jsonl").read_text().splitlines()]
    graphs = [json.loads(line) for line in (run / "graphs.jsonl").read_text().splitlines()]
    outputs = {}

    def save_table(name: str, frame: pd.DataFrame) -> None:
        """Register one deterministic reporting table without replacing previous bytes."""
        content = frame.to_csv(index=False, float_format="%.17g")
        put(output / name, content)
        outputs[name] = hashlib.sha256(content.encode()).hexdigest()

    arms, seeds = summarize_arms(units)
    contrasts, unit_contrasts, fixed, screen_pass = primary_comparisons(units)
    selected, selection_summary = selected_transforms(units)
    residual_cohorts, residual_units, residual_summary = cohort_error_tables(predictions)
    fallbacks, fit_candidates, graph_summary = transform_tables(run, units, discoveries, graphs)
    for name, frame in (
        ("arm_summary.csv", arms), ("seed_means.csv", seeds),
        ("primary_comparisons.csv", contrasts), ("paired_unit_differences.csv", unit_contrasts),
        ("fixed_screen.csv", fixed), ("selected_transforms.csv", selected),
        ("alpha_selection_summary.csv", selection_summary),
        ("transform_fallbacks_by_unit.csv", fallbacks), ("fitting_transform_candidates.csv", fit_candidates),
        ("graph_diagnostics_by_unit.csv", graph_summary),
        ("cohort_residual_accounting.csv", residual_cohorts), ("unit_residual_accounting.csv", residual_units),
        ("residual_summary.csv", residual_summary), ("residual_differences.csv", residual_differences(residual_summary)),
        ("cohort_contributions.csv", cohort_contributions(residual_cohorts)),
    ):
        save_table(name, frame)
    limits = {
        "scope": "Repeatedly inspected overlapping development units; no independent-unit inference or untouched-test claim.",
        "metrics": "Cohort MAE averages samples within cohort, cohorts within unit, then 15 units; sample MAE averages samples within unit, then 15 units. Neither pools unique people.",
        "standard_deviations": "Sample SD across 3 seed means and sample SD across 15 unit values are separately labelled; neither is an independent-replicate uncertainty interval.",
        "residual_accounting": "MAE equals mean-centered MAE plus remainder with the same weights; remainder can be negative. Absolute cohort-mean residual is separate, not an additive component or causal estimate.",
        "engagement": "A nonzero selected alpha need not change predictions. Input perturbation and exact output equality are separate records; alpha 0 takes the original cache.",
        "transform_certificates": "Unsaved prepared inputs prevent independent reconstruction of fitting correlations, marginal transforms, input perturbations and neural inference. Reporting uses audited recorded certificates for these quantities.",
        "backup_correlation": "Fitting anchor/backup correlations partly reflect graph construction on the same rows; they are not evidence of independent probe noise or transferable denoising.",
        "pca": "PCA16 reconstructs all support inputs including each anchor itself; it is not leave-one-out prediction. Fitting marginal normalization does not equalize covariance or held-out distribution shift.",
        "shrinkage": "Backup fallback and backup-correlation statistics are not defined for the amplitude-only shrinkage control; absent entries are not zero evidence.",
        "scoring_curve": "Only the selected scoring input candidate exists; unselected scoring alpha curves cannot be reported or reconstructed from saved artifacts.",
        "audit_artifact_limits": audit["artifact_limits"],
    }
    limit_content = json.dumps(limits, indent=2, sort_keys=True) + "\n"
    put(output / "limits.json", limit_content)
    outputs["limits.json"] = hashlib.sha256(limit_content.encode()).hexdigest()
    # Recheck bindings before the report completion marker. A changed input can
    # leave incomplete tables, but never a successful reporting manifest.
    require(sha256(audit_path) == args.expected_audit_sha256, "Full audit changed during reporting")
    for name, digest in audit["input_sha256"].items():
        require(sha256(run / name) == digest, "Input changed during reporting: " + name)
    manifest = {
        "audit_sha256": args.expected_audit_sha256, "reporting_script_sha256": sha256(Path(__file__)),
        "plan_sha256": PLAN_SHA256, "run": str(run), "fixed_screen_pass": screen_pass,
        "metric_direction": "Negative paired differences favor the sole real-graph primary.",
        "input_sha256": audit["input_sha256"], "source_sha256": config["source_sha256"],
        "outputs_sha256": outputs,
    }
    put(output / "manifest.json", json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"fixed_screen_pass": screen_pass, "csv_tables": len(outputs) - 1,
                      "output_dir": str(output)}))


if __name__ == "__main__":
    main()
