# E2 validation-to-scoring transfer

Analysis dated 2026-11-08. Inputs are completed E2 outputs from
`results/selection_metric_ac_argon_codex_e2_20261108/`; model source SHA-256
`acb5263090eb0cac9fddf38533075c5c8542fe8e67a50f58de0235a5aaf4c8cd`. No E3 smoke output, raw methylation matrix, closed log, or outer-test score was read.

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
the opposite direction too, and exclude ties. Differences with absolute magnitude <=1e-10
years are numerical ties. Spearman rho is the Pearson correlation of average ranks of the two
paired gain vectors; it is descriptive only. No p-values or independent-unit confidence
intervals are calculated.

## Primary: cohort-selected checkpoints, cohort-mean MAE

| Model versus MLP-S | Mean validation gain | Mean scoring gain | Validation wins reversing | All sign flips | Descriptive Spearman rho |
| --- | --- | --- | --- | --- | --- |
| enet | -0.0323 | -0.0349 | 7/8 | 12/15 | -0.3179 |
| gate_out_S | +0.0043 | -0.0022 | 2/7 | 5/15 | +0.3857 |
| gate_out_rewired_S | +0.0006 | +0.0947 | 2/6 | 7/15 | -0.0821 |
| gcn_empty_S | -0.0363 | -0.4365 | 2/4 | 4/15 | +0.1571 |
| gcn_S_rep0 | +0.0398 | -0.1187 | 6/8 | 9/15 | +0.1714 |
| gcn_rewired_S_rep0 | -0.0199 | -0.4431 | 5/7 | 6/15 | +0.4179 |
| gcn_S_rep1 (sensitivity) | +0.0537 | -0.5331 | 4/7 | 6/15 | +0.1250 |
| gcn_rewired_S_rep1 (sensitivity) | -0.0291 | -0.7119 | 3/4 | 4/15 | +0.3357 |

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

| Model versus MLP-S | Mean validation gain | Mean scoring gain | Validation wins reversing | All sign flips | Descriptive Spearman rho |
| --- | --- | --- | --- | --- | --- |
| enet | -0.0709 | +0.0249 | 3/6 | 7/15 | +0.3571 |
| gate_out_S | -0.0299 | -0.0434 | 2/5 | 5/15 | +0.2071 |
| gate_out_rewired_S | -0.0176 | -0.0939 | 1/5 | 3/15 | +0.5286 |
| gcn_empty_S | -0.1268 | -0.4792 | 1/2 | 2/15 | +0.2857 |
| gcn_S_rep0 | +0.0034 | -0.1412 | 5/8 | 6/15 | +0.2571 |
| gcn_rewired_S_rep0 | -0.0769 | -0.6132 | 3/4 | 4/15 | +0.7000 |
| gcn_S_rep1 (sensitivity) | +0.0015 | -0.2795 | 3/6 | 5/15 | +0.3143 |
| gcn_rewired_S_rep1 (sensitivity) | -0.0588 | -0.5390 | 3/4 | 3/15 | +0.0679 |

## Cohort and sample coverage

There are 15 overlapping fitting/scoring units, with validation cohort counts ranging from
1 to 10 and scoring cohort counts from
1 to 9. The scoring table contains
38 unique cohorts across 74 unit/cohort occurrences and
7,002 unique samples across 14,799 sample/unit occurrences.
The completed files do not contain validation cohort identities, so no distinct-validation-cohort
count is inferred. A single validation cohort makes pooled and cohort validation MAE identical;
a single scoring cohort makes the two scoring scales identical within that unit.

| seed | fold | n_fit | n_val | n_val_cohorts | n_score | n_score_cohorts | n_S |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0 | 4051 | 1027 | 10 | 825 | 8 | 877 |
| 0 | 1 | 3901 | 1209 | 4 | 880 | 4 | 309 |
| 0 | 2 | 3883 | 1136 | 3 | 929 | 4 | 348 |
| 0 | 3 | 3799 | 1184 | 5 | 997 | 8 | 559 |
| 0 | 4 | 4009 | 836 | 7 | 1006 | 5 | 255 |
| 1 | 0 | 3868 | 1231 | 4 | 856 | 8 | 707 |
| 1 | 1 | 4049 | 1015 | 6 | 1088 | 4 | 820 |
| 1 | 2 | 3889 | 939 | 10 | 1184 | 2 | 54 |
| 1 | 3 | 4036 | 924 | 2 | 1024 | 1 | 322 |
| 1 | 4 | 3692 | 815 | 2 | 1062 | 2 | 691 |
| 2 | 0 | 3854 | 1021 | 7 | 870 | 5 | 620 |
| 2 | 1 | 3974 | 1024 | 1 | 1207 | 5 | 113 |
| 2 | 2 | 3813 | 957 | 10 | 1024 | 1 | 297 |
| 2 | 3 | 3932 | 1191 | 2 | 769 | 8 | 320 |
| 2 | 4 | 3971 | 987 | 4 | 1078 | 9 | 482 |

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
