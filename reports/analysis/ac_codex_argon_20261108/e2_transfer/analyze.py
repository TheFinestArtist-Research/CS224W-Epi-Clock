"""Describe E2 validation-to-scoring transfer using completed result tables only."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "results/selection_metric_ac_argon_codex_e2_20261108"
OUTPUT = Path(__file__).resolve().parent
SIGN_TOL = 1e-10
MODELS = (
    ("enet", "primary", 0),
    ("gate_out_S", "primary", 0),
    ("gate_out_rewired_S", "primary", 0),
    ("gcn_empty_S", "primary", 0),
    ("gcn_S_rep0", "primary", 0),
    ("gcn_rewired_S_rep0", "primary", 0),
    ("gcn_S_rep1", "numerical_repeat_sensitivity", 1),
    ("gcn_rewired_S_rep1", "numerical_repeat_sensitivity", 1),
)
GROUP_KEYS = ["selector", "mae_scale", "model", "repeat_role", "numerical_repeat"]


def sign(value: pd.Series) -> np.ndarray:
    """Classify differences in years, treating numerical differences <=1e-10 as ties."""
    return np.where(value > SIGN_TOL, 1, np.where(value < -SIGN_TOL, -1, 0))


def aggregate(g: pd.DataFrame, include_rho: bool = True) -> dict:
    """Summarize paired gains without inferential tests or confidence intervals."""
    v, s = g.validation_gain, g.scoring_gain
    vs, ss = g.validation_sign, g.scoring_sign
    wins = int((vs == 1).sum())
    reversal = int(((vs == 1) & (ss == -1)).sum())
    out = {
        "n_units": len(g),
        "mean_validation_difference_candidate_minus_mlp": -v.mean(),
        "mean_scoring_difference_candidate_minus_mlp": -s.mean(),
        "mean_validation_gain": v.mean(),
        "median_validation_gain": v.median(),
        "mean_scoring_gain": s.mean(),
        "median_scoring_gain": s.median(),
        "mean_scoring_minus_validation_gain": (s - v).mean(),
        "validation_win_units": wins,
        "scoring_win_units": int((ss == 1).sum()),
        "validation_win_scoring_win": int(((vs == 1) & (ss == 1)).sum()),
        "validation_win_scoring_loss": reversal,
        "validation_win_scoring_tie": int(((vs == 1) & (ss == 0)).sum()),
        "validation_loss_scoring_win": int(((vs == -1) & (ss == 1)).sum()),
        "validation_loss_scoring_loss": int(((vs == -1) & (ss == -1)).sum()),
        "validation_tie_units": int((vs == 0).sum()),
        "scoring_tie_units": int((ss == 0).sum()),
        "any_sign_flip_units": int(((vs * ss) == -1).sum()),
        "both_non_tie_units": int(((vs != 0) & (ss != 0)).sum()),
        "validation_win_reversal_fraction": reversal / wins if wins else np.nan,
        "n_val_cohorts_min": g.n_val_cohorts.min(),
        "n_val_cohorts_max": g.n_val_cohorts.max(),
        "n_score_cohorts_min": g.n_score_cohorts.min(),
        "n_score_cohorts_max": g.n_score_cohorts.max(),
    }
    if include_rho:
        out["spearman_rho_descriptive"] = (
            v.rank(method="average").corr(s.rank(method="average"))
            if v.nunique() > 1 and s.nunique() > 1 else np.nan
        )
    return out


def grouped_summary(frame: pd.DataFrame, keys: list[str], include_rho: bool = True) -> pd.DataFrame:
    """Retain group identities explicitly when summarizing paired rows."""
    rows = []
    for values, group in frame.groupby(keys, sort=False):
        rows.append({**dict(zip(keys, values)), **aggregate(group, include_rho)})
    return pd.DataFrame(rows)


def markdown_table(frame: pd.DataFrame, columns: list[tuple[str, str]]) -> str:
    """Render the small report tables without an optional formatting dependency."""
    lines = ["| " + " | ".join(title for _, title in columns) + " |",
             "| " + " | ".join("---" for _ in columns) + " |"]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(str(row[key]) for key, _ in columns) + " |")
    return "\n".join(lines)


def display_transfer(summary: pd.DataFrame, selector: str, scale: str) -> str:
    """Format one selector/measurement-scale combination, with repeats separate."""
    d = summary[(summary.selector == selector) & (summary.mae_scale == scale)].copy()
    for col in ("mean_validation_gain", "mean_scoring_gain", "spearman_rho_descriptive"):
        d[col] = d[col].map(lambda x: f"{x:+.4f}")
    d["win_reversals"] = d.validation_win_scoring_loss.astype(str) + "/" + d.validation_win_units.astype(str)
    d["all_flips"] = d.any_sign_flip_units.astype(str) + "/" + d.both_non_tie_units.astype(str)
    d["model_label"] = d.model + np.where(d.repeat_role == "primary", "", " (sensitivity)")
    return markdown_table(d, [
        ("model_label", "Model versus MLP-S"),
        ("mean_validation_gain", "Mean validation gain"),
        ("mean_scoring_gain", "Mean scoring gain"),
        ("win_reversals", "Validation wins reversing"),
        ("all_flips", "All sign flips"),
        ("spearman_rho_descriptive", "Descriptive Spearman rho"),
    ])


def main() -> None:
    """Validate completed E2 inputs and write descriptive transfer artifacts."""
    config = json.loads((SOURCE / "config.json").read_text())
    units = pd.read_csv(SOURCE / "units.csv")
    keys = ["seed", "fold"]
    assert len(units) == 285 and units.arm.nunique() == 19
    assert not units.duplicated(keys + ["arm"]).any()
    assert set(units.arm) == set(config["output_arms"])
    assert np.isfinite(units[["val_mae_pooled", "val_mae_cohort", "score_mae", "score_mae_cohort"]]).all().all()
    counts_cols = ["n_fit", "n_val", "n_val_cohorts", "n_score", "n_score_cohorts", "n_S"]
    assert (units.groupby(keys)[counts_cols].nunique() == 1).all().all()
    counts = units.drop_duplicates(keys)[keys + counts_cols].sort_values(keys)
    assert len(counts) == 15

    # The completed prediction table supplies scoring-cohort overlap only, not validation identities.
    predictions = pd.read_csv(SOURCE / "predictions.csv.gz", usecols=["SampleID", "cohort", "seed", "fold", "arm"])
    assert len(predictions) == int(units.n_score.sum())
    assert not predictions.duplicated(keys + ["arm", "SampleID"]).any()
    occurrences = predictions.drop_duplicates(keys + ["SampleID"])
    actual_counts = occurrences.groupby(keys).agg(n_score=("SampleID", "size"), n_score_cohorts=("cohort", "nunique"))
    assert actual_counts.equals(counts.set_index(keys)[["n_score", "n_score_cohorts"]])
    coverage = occurrences.groupby("cohort").agg(
        distinct_samples=("SampleID", "nunique"), sample_occurrences=("SampleID", "size")
    )
    coverage["n_scoring_units"] = occurrences.drop_duplicates(keys + ["cohort"]).groupby("cohort").size()
    coverage = coverage.reset_index().sort_values("cohort")

    paired = []
    for selector in ("sel_cohort", "sel_pooled"):
        reference = f"mlp_S__{selector}"
        ref = units[units.arm == reference].set_index(keys)
        enet_arm = "enet__sel_cohort_mae" if selector == "sel_cohort" else "enet__sel_pooled_mae"
        for model, role, repeat in MODELS:
            arm = enet_arm if model == "enet" else f"{model}__{selector}"
            candidate = units[units.arm == arm].set_index(keys)
            assert candidate.index.equals(ref.index)
            for scale, val_col, score_col in (
                ("cohort_mean", "val_mae_cohort", "score_mae_cohort"),
                ("sample_pooled_within_unit", "val_mae_pooled", "score_mae"),
            ):
                d = ref[counts_cols].copy()
                d["selector"], d["mae_scale"] = selector, scale
                d["model"], d["arm"], d["reference"] = model, arm, reference
                d["repeat_role"], d["numerical_repeat"] = role, repeat
                d["validation_model_mae"], d["validation_reference_mae"] = candidate[val_col], ref[val_col]
                d["scoring_model_mae"], d["scoring_reference_mae"] = candidate[score_col], ref[score_col]
                d["validation_gain"] = ref[val_col] - candidate[val_col]
                d["scoring_gain"] = ref[score_col] - candidate[score_col]
                d["validation_difference_candidate_minus_mlp"] = candidate[val_col] - ref[val_col]
                d["scoring_difference_candidate_minus_mlp"] = candidate[score_col] - ref[score_col]
                d["validation_sign"], d["scoring_sign"] = sign(d.validation_gain), sign(d.scoring_gain)
                d["sign_flip"] = d.validation_sign * d.scoring_sign == -1
                d["validation_win_reverses"] = (d.validation_sign == 1) & (d.scoring_sign == -1)
                paired.append(d.reset_index())
    paired = pd.concat(paired, ignore_index=True)
    assert len(paired) == 480
    summary = grouped_summary(paired, GROUP_KEYS)
    by_seed = grouped_summary(paired, GROUP_KEYS + ["seed"], include_rho=False)
    assert len(summary) == 32 and len(by_seed) == 96
    # Match the project's candidate-minus-reference difference convention explicitly;
    # also label all opposite-sign gain columns so they cannot be silently merged as differences.
    gain_names = {
        "validation_gain": "validation_gain_mlp_minus_candidate",
        "scoring_gain": "scoring_gain_mlp_minus_candidate",
        "mean_validation_gain": "mean_validation_gain_mlp_minus_candidate",
        "median_validation_gain": "median_validation_gain_mlp_minus_candidate",
        "mean_scoring_gain": "mean_scoring_gain_mlp_minus_candidate",
        "median_scoring_gain": "median_scoring_gain_mlp_minus_candidate",
        "mean_scoring_minus_validation_gain": "mean_scoring_minus_validation_gain_mlp_minus_candidate",
        "validation_sign": "validation_gain_sign",
        "scoring_sign": "scoring_gain_sign",
    }
    paired.rename(columns=gain_names).to_csv(OUTPUT / "paired_unit_gains.csv", index=False)
    summary.rename(columns=gain_names).to_csv(OUTPUT / "summary.csv", index=False)
    by_seed.rename(columns=gain_names).to_csv(OUTPUT / "by_seed.csv", index=False)
    counts.to_csv(OUTPUT / "unit_counts.csv", index=False)
    coverage.to_csv(OUTPUT / "scoring_cohort_coverage.csv", index=False)

    count_table = markdown_table(counts, [(key, key) for key in counts.columns])
    unique_samples = occurrences.SampleID.nunique()
    cohort_occurrences = int(counts.n_score_cohorts.sum())
    readme = f"""# E2 validation-to-scoring transfer

Analysis dated 2026-11-08. Inputs are completed E2 outputs from
`results/selection_metric_ac_argon_codex_e2_20261108/`; model source SHA-256
`{config['script_sha256']}`. No E3 smoke output, raw methylation matrix, closed log, or outer-test score was read.

## Reading the tables

Saved `*_difference_candidate_minus_mlp` columns follow the project's usual convention:
**candidate MAE minus MLP-S MAE**, so positive means the candidate is worse.
The tables below express the opposite sign as gains: **MLP-S MAE minus candidate MAE**, in
years, so positive favors the candidate. Continuous gain-valued columns explicitly end in
`mlp_minus_candidate`; its sign must not be combined with a candidate-minus-MLP difference.
Each candidate is compared with MLP-S under the same validation selector. ElasticNet uses
MAE in years for both matched comparisons; the original transformed-age MSE selector is not
substituted for pooled-MAE selection. GCN repeat 0 is the primary descriptive run and repeat 1
is a separately reported numerical-repeat sensitivity, never a best-repeat choice.

`summary.csv` reports both MAE scales under each selector, including the crossed combinations.
The two tables below show the criterion-matched combinations. The sample-pooled scale averages
samples **within each unit**; all reported mean gains then average the 15 units equally.
It is not a pooled error over all sample occurrences. Cohort-mean MAE averages cohort MAEs
equally within a unit and then averages units equally; it is not one mean over unique cohorts.

A validation-win reversal means positive validation gain and negative scoring gain.
Its denominator is the number of validation-winning units, not all 15. All sign flips include
the opposite direction too, and exclude ties. Differences with absolute magnitude <={SIGN_TOL:g}
years are numerical ties. Spearman rho is the Pearson correlation of average ranks of the two
paired gain vectors; it is descriptive only. No p-values or independent-unit confidence
intervals are calculated.

## Primary: cohort-selected checkpoints, cohort-mean MAE

{display_transfer(summary, 'sel_cohort', 'cohort_mean')}

Real GCN repeat 0 improves validation MAE by about 0.040 years on average but worsens scoring
MAE by about 0.119 years; six of its eight validation-winning units reverse. Repeat 1 also has
a positive mean validation gain but a larger negative scoring gain. This supports a descriptive
statement that the small selected validation advantages did not transfer reliably in these runs.
It does not isolate domain shift, topology, optimization, or any one biological mechanism.

ElasticNet also shows many sign reversals against MLP-S, so reversals are not specific to GCNs.
The outside-real gate has nearly zero mean validation and scoring differences; its sign-flip
count should not be read as a large practical loss. The rewired outside gate's scoring gain is
retained in the table; no model is promoted or selected by this transfer analysis.

## Sensitivity: pooled-selected checkpoints, sample-pooled MAE within units

{display_transfer(summary, 'sel_pooled', 'sample_pooled_within_unit')}

## Cohort and sample coverage

There are 15 overlapping fitting/scoring units, with validation cohort counts ranging from
{counts.n_val_cohorts.min()} to {counts.n_val_cohorts.max()} and scoring cohort counts from
{counts.n_score_cohorts.min()} to {counts.n_score_cohorts.max()}. The scoring table contains
{len(coverage)} unique cohorts across {cohort_occurrences} unit/cohort occurrences and
{unique_samples:,} unique samples across {len(occurrences):,} sample/unit occurrences.
The completed files do not contain validation cohort identities, so no distinct-validation-cohort
count is inferred. A single validation cohort makes pooled and cohort validation MAE identical;
a single scoring cohort makes the two scoring scales identical within that unit.

{count_table}

## What this analysis can and cannot establish

- Scoring cohorts are disjoint from fitting and validation cohorts within each unit. The paired
  tables therefore describe transfer of model differences to different cohorts in this specific
  development design.
- Validation gains are measured at validation-selected checkpoints or alpha values. Their
  selection optimism, finite cohort/sample variation, different age mixtures, and model fitting
  variability can all contribute to reversals. These tables do not identify domain shift as the
  cause or measure its causal contribution.
- The numerical GCN repeats share seeds, splits and graph. They are not independent model seeds.
  Their different scoring outcomes show sensitivity of this training procedure, without proving
  why particular validation gains reverse.
- Units share fitting rows and scoring cohorts, and these development scoring cohorts have been
  examined adaptively across earlier experiments. Counts are descriptive and cannot be treated
  as 15 independent replications or an unbiased final generalization estimate.
- This is a fixed-contrast analysis: no per-unit best model, best repeat, scoring-selected epoch,
  leave-one-unit-out oracle, or new recipe is constructed. A stability check would require a
  frozen recipe with all preprocessing, support selection and graph construction refit inside
  each rotation; it would still be exploratory if it reuses these scoring cohorts.

## Artifacts

- `paired_unit_gains.csv`: all 480 unit-level fixed contrasts, with both selectors/scales and counts.
- `summary.csv`: 32 descriptive aggregate contrasts.
- `by_seed.csv`: the same contrasts separately over each five-unit fold-seed group.
- `unit_counts.csv`: validation/scoring sample and cohort counts for all 15 units.
- `scoring_cohort_coverage.csv`: repeated scoring-cohort coverage, without predictions or ages.
- `manifest.json`: input and analysis hashes, conventions and scope.
- `analyze.py`: regeneration from the three completed result files only.
"""
    (OUTPUT / "README.md").write_text(readme)
    sources = [SOURCE / name for name in ("config.json", "units.csv", "predictions.csv.gz")]
    manifest = {
        "analysis_date_utc": "2026-11-08",
        "scope": "Exploratory fixed-contrast transfer analysis of completed E2; no new training or recipe selection",
        "source_experiment_sha256": config["script_sha256"],
        "source_files": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        "analysis_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "gain_definition": "MLP-S MAE minus candidate MAE; positive favors candidate",
        "difference_definition": "candidate MAE minus MLP-S MAE; positive means candidate worse",
        "sign_tolerance_years": SIGN_TOL,
        "gcn_primary_numerical_repeat": 0,
        "gcn_sensitivity_numerical_repeat": 1,
        "n_overlapping_units": 15,
        "n_unit_contrasts": len(paired),
        "n_summary_contrasts": len(summary),
        "no_inferential_tests_or_ci": True,
        "no_oracle_selection": True,
    }
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"output": str(OUTPUT), "unit_contrasts": len(paired), "summary_contrasts": len(summary),
                      "unique_scoring_cohorts": len(coverage), "unique_scoring_samples": int(unique_samples),
                      "scoring_sample_occurrences": len(occurrences)}, indent=2))


if __name__ == "__main__":
    main()
