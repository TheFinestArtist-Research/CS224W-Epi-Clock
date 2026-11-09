"""Recompute descriptive E12 reporting tables from completed, audited artifacts.

Run with the repository's .venv/bin/python. No data fitting or selection occurs.
Existing identical tables are accepted; changed outputs are never overwritten.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


AUDIT_SHA256 = "8700ac7f9ec677cd1f296419e1da952f1c8a2fbf83e40226d6584221e053b4c3"
MLP = "mlp_S__sel_pooled"
PREFIX = "mlp_S_string_ridge_"
PRIMARY = PREFIX + "products__sel_pooled"
COMPARATORS = [
    MLP,
    PREFIX + "A__sel_pooled",
    PREFIX + "products_rew0__sel_pooled",
    PREFIX + "products_rew1__sel_pooled",
    PREFIX + "endpoint_squares__sel_pooled",
    PREFIX + "within_s_products__sel_pooled",
]


def sha256(path: Path) -> str:
    """Hash a local artifact without changing it."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def put(path: Path, content: str) -> None:
    """Create an output or verify that its existing bytes are identical."""
    raw = content.encode()
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f"Refusing to change existing output: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(raw)


def table(path: Path, frame: pd.DataFrame) -> None:
    """Save a deterministic, full-precision CSV table."""
    put(path, frame.to_csv(index=False, float_format="%.17g"))


def main() -> None:
    """Verify provenance, recompute descriptive summaries, and save tables."""
    report = Path(__file__).resolve().parents[1]
    repo = report.parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=report / "reporting")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    run = repo / "results/string_graph_context_ac_codex_e12_20261108"
    audit_path = report / "full_audit/audit.json"
    assert sha256(audit_path) == AUDIT_SHA256
    audit = json.loads(audit_path.read_text())
    assert audit["valid"] and audit["scope"] == "full"
    for name, digest in audit["input_sha256"].items():
        assert sha256(run / name) == digest, name

    units = pd.read_csv(run / "units.csv")
    predictions = pd.read_csv(run / "predictions.csv.gz")
    discovery = [json.loads(line) for line in (run / "discovery.jsonl").read_text().splitlines()]
    arms = json.loads((run / "config.json").read_text())["output_arms"]
    assert len(units) == 180 and len(predictions) == 177588
    scales = ["score_mae_cohort", "score_mae"]
    seeds = units.groupby(["arm", "seed"], sort=True)[scales].mean().reset_index()
    rows = []
    for arm in arms:
        part = units.loc[units.arm == arm]
        seed_part = seeds.loc[seeds.arm == arm].set_index("seed")
        for scale in scales:
            rows.append({
                "arm": arm, "scale": scale, "mean": part[scale].mean(),
                "sd_15_unit_values": part[scale].std(ddof=1),
                "sd_3_seed_means": seed_part[scale].std(ddof=1),
                **{f"seed_{seed}_mean": seed_part.loc[seed, scale] for seed in range(3)},
            })
    table(output / "arm_summary.csv", pd.DataFrame(rows))
    table(output / "seed_means.csv", seeds)

    comparisons = []
    fixed = []
    for scale in scales:
        wide = units.pivot(index=["seed", "fold"], columns="arm", values=scale)
        for reference in [arm for arm in arms if arm != PRIMARY]:
            diff = wide[PRIMARY] - wide[reference]
            seed_diff = diff.groupby(level="seed").mean()
            record = {
                "arm": PRIMARY, "reference": reference, "scale": scale,
                "mean_difference": diff.mean(), "median_difference": diff.median(),
                "sd_15_unit_differences": diff.std(ddof=1),
                "sd_3_seed_mean_differences": seed_diff.std(ddof=1),
                "units_better": int((diff < 0).sum()), "units_equal": int((diff == 0).sum()),
                "units_worse": int((diff > 0).sum()),
                **{f"seed_{seed}_difference": seed_diff.loc[seed] for seed in range(3)},
            }
            comparisons.append(record)
            if scale == "score_mae_cohort" and reference in COMPARATORS:
                fixed.append({**record, "overall_lower": bool(diff.mean() < 0),
                              "all_seed_means_lower": bool((seed_diff < 0).all())})
    fixed_frame = pd.DataFrame(fixed)
    sample_diff = next(row["mean_difference"] for row in comparisons
                       if row["scale"] == "score_mae" and row["reference"] == MLP)
    screen_pass = bool(fixed_frame.overall_lower.all()
                       and fixed_frame.all_seed_means_lower.all() and sample_diff <= 0)
    fixed_frame["mean_sample_difference_vs_MLP"] = sample_diff
    fixed_frame["fixed_screen_pass"] = screen_pass
    assert not screen_pass
    table(output / "primary_comparisons.csv", pd.DataFrame(comparisons))
    table(output / "fixed_screen.csv", fixed_frame)

    engagement_columns = ["seed", "fold", "arm", "candidate_family", "primitive_kind",
                          "ridge_lambda", "selected_candidate_index", "selected_fitted_parameters",
                          "n_additive_features", "n_extension_features",
                          "score_prediction_change_mae_years", "score_correction_rms"]
    engagement = units.loc[units.arm.str.startswith(PREFIX), engagement_columns]
    table(output / "selected_corrections.csv", engagement)
    modes = engagement.groupby(["arm", "candidate_family"], sort=True).size().unstack(fill_value=0)
    table(output / "correction_modes.csv", modes.reindex(columns=["off", "additive", "joint"], fill_value=0).reset_index())

    # The decomposition is an arithmetic identity, not a causal attribution.
    residual_rows = []
    for keys, part in predictions.groupby(["arm", "seed", "fold", "cohort"], sort=True):
        residual = part.pred.to_numpy() - part.age.to_numpy()
        mae = np.abs(residual).mean()
        centered = np.abs(residual - residual.mean()).mean()
        residual_rows.append(dict(zip(["arm", "seed", "fold", "cohort"], keys)) | {
            "n_samples": len(part), "mae": mae, "mean_centered_mae": centered,
            "remainder": mae - centered, "absolute_cohort_mean_residual": abs(residual.mean()),
        })
    residual_cohorts = pd.DataFrame(residual_rows)
    n_cohorts = residual_cohorts.groupby(["arm", "seed", "fold"]).cohort.transform("size")
    residual_cohorts["equal_unit_cohort_weight"] = 1 / (15 * n_cohorts)
    residual_fields = ["mae", "mean_centered_mae", "remainder", "absolute_cohort_mean_residual"]
    residual_units = residual_cohorts.groupby(["arm", "seed", "fold"])[residual_fields].mean()
    for key, row in residual_units.iterrows():
        matched = units[(units.arm == key[0]) & (units.seed == key[1]) & (units.fold == key[2])]
        assert np.isclose(row.mae, matched.score_mae_cohort.iloc[0], rtol=0, atol=1e-12)
    residual_summary = residual_units.groupby(level="arm").mean()
    residual_diff = []
    residual_pairs = [(PRIMARY, reference) for reference in COMPARATORS]
    residual_pairs += [(reference, MLP) for reference in COMPARATORS[1:]]
    for arm, reference in residual_pairs:
        row = residual_summary.loc[arm] - residual_summary.loc[reference]
        assert np.isclose(row.mae, row.mean_centered_mae + row.remainder, rtol=0, atol=1e-12)
        residual_diff.append({"arm": arm, "reference": reference, **row.to_dict()})
    table(output / "cohort_residual_accounting.csv", residual_cohorts)
    table(output / "unit_residual_accounting.csv", residual_units.reset_index())
    table(output / "residual_summary.csv", residual_summary.reset_index())
    table(output / "residual_differences.csv", pd.DataFrame(residual_diff))

    # Preserve each unit's recorded fitting-only correlations, rather than
    # treating pooled edge records from overlapping units as independent data.
    correlations, annotation_rows, graph_rows = [], [], []
    for item in discovery:
        identity = {"seed": item["seed"], "fold": item["fold"]}
        edge_count = item["outside_to_S_edges"]
        for corr in item["feature_diagnostics"]["pair_correlations"]:
            correlations.append(identity | corr)
        for block, annotation in item["annotation_pair_summaries"].items():
            annotation_rows.append(identity | {"pair_block": block, "edge_count": edge_count} | annotation | {
                key + "_fraction": value / edge_count for key, value in annotation.items()
            })
        row = identity | {key: item[key] for key in [
            "n_S", "n_U", "active_anchors", "isolated_anchors", "outside_to_S_edges",
            "additive_A_width", "joint_A_plus_products_width", "annotated_frac", "n_genes",
            "rew0_real_overlap_fraction", "rew1_real_overlap_fraction", "rewire_pair_overlap_fraction",
            "rew0_accepted_swaps", "rew1_accepted_swaps",
        ]}
        row["isolated_anchor_fraction"] = item["isolated_anchors"] / item["n_S"]
        row["joint_endpoint_square_width"] = item["feature_diagnostics"]["joint_widths"]["endpoint_squares"]
        with np.load(run / item["artifact_path"], allow_pickle=False) as archive:
            real_edges = {tuple(pair) for pair in archive["edges_real"]}
            raw_edges = {tuple(pair) for pair in archive["edges_raw_e8"]}
            row["fraction_STRING_edges_in_raw_E8"] = len(real_edges & raw_edges) / len(real_edges)
            for role in ["source", "target"]:
                degrees = archive[role + "_degree_real"]
                active = degrees[degrees > 0]
                for statistic, value in [("min", active.min()), ("median", np.median(active)),
                                         ("mean", active.mean()), ("max", active.max())]:
                    row[f"active_{role}_degree_{statistic}"] = value
        graph_rows.append(row)
    correlation_frame = pd.DataFrame(correlations)
    correlation_fields = ["mean_abs_r", "min_abs_r", "q25_abs_r", "median_abs_r", "q75_abs_r", "max_abs_r"]
    corr_summary = []
    for block, part in correlation_frame.groupby("pair_block", sort=True):
        corr_summary.append({"pair_block": block, "undefined_pair_records": int(part.undefined_pairs.sum()),
                             **{key + "_equal_unit_mean": part[key].mean() for key in correlation_fields},
                             "mean_abs_r_min_unit": part.mean_abs_r.min(),
                             "mean_abs_r_max_unit": part.mean_abs_r.max()})
    table(output / "pair_correlations_by_unit.csv", correlation_frame)
    table(output / "pair_correlation_summary.csv", pd.DataFrame(corr_summary))
    table(output / "pair_annotations_by_unit.csv", pd.DataFrame(annotation_rows))
    table(output / "graph_summary_by_unit.csv", pd.DataFrame(graph_rows))

    manifest = {
        "audit_sha256": AUDIT_SHA256, "reporting_script_sha256": sha256(Path(__file__)),
        "run": str(run.relative_to(repo)), "fixed_screen_pass": screen_pass,
        "mean_sample_difference_vs_MLP": sample_diff,
        "interpretation": "Descriptive reused development units; no independent-unit inference.",
        "input_sha256": audit["input_sha256"],
        "outputs_sha256": {path.name: sha256(path) for path in sorted(output.glob("*.csv"))},
    }
    put(output / "manifest.json", json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"fixed_screen_pass": screen_pass, "tables": len(manifest["outputs_sha256"]),
                      "output_dir": str(output)}))


if __name__ == "__main__":
    main()
