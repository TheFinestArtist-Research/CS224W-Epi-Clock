# Do tuning and ElasticNet blends reveal a graph advantage?

<!-- T3N01 -->
Track 3 completed all 15 predefined inner units: three fold seeds × five folds. Each unit excludes its designated outer-test fold and separates fitting, validation and scoring cohorts inside the remaining data. The support MLP and four GCN graph arms received the same four learning-rate/weight-decay configurations and three model repetitions. Checkpoints and configuration choices used validation cohort-mean MAE. ElasticNet and Ridge retained their different linear searches; the historical pooled-selector MLP is a separate one-repetition reference. These are exploratory development comparisons on previously used cohorts.

<!-- T3N02 -->
The tuned support MLP gave a mean of within-unit cohort-mean age MAEs of 3.549 years, compared with 3.759 for the in-run ElasticNet, 3.749 for Ridge, and 3.753 for the real support GCN. The MLP-minus-ElasticNet paired difference was -0.210 years, with lower error in 12/15 units. The historical MLP gave 3.635 years. Its comparison with the tuned ensemble changes both selection and fitting budget, so it does not isolate the validation metric.

<!-- T3N03 -->
The real GCN’s paired differences against rewired, ER and empty-edge GCNs were -0.060, -0.030 and -0.328 years, with lower error in 6/15, 9/15 and 9/15 units. Differences are arm minus reference, so negative favors the arm. Against the tuned MLP, the real GCN’s difference was +0.204 years, with higher error in 11/15 units. The MLP is an alternative architecture; the within-GCN controls are the direct graph comparisons.

<!-- T3N04 -->
Validation-weight EN+MLP and EN+real-GCN blends gave 3.497 and 3.625 years. Their fixed 50/50 counterparts gave 3.527 and 3.611 years. The GCN-blend-minus-MLP-blend differences were +0.128 and +0.084 years, respectively, with the GCN blend higher in 12/15 units in each mode. The validation-weight EN+MLP blend’s difference from ElasticNet was -0.262 years, with lower error in 13/15 units.

<!-- T3N05 -->
The fixed-weight rewired-GCN blend also had lower mean error than ElasticNet: 3.612 years, with a paired difference of -0.147 years. The real-GCN-minus-rewired-GCN blend differences were -0.077 years with validation weights and -0.001 with fixed 50/50 weights. The latter is a small descriptive mean difference, not an equivalence result. Both modes, every graph control, and the Ridge blends remain in the figures and complete tables.

<!-- T3N06 -->
Mean validation-selected component weights were 0.720 for MLP and 0.673 for the real GCN; each had 0/15 zero-weight units. The companion retains all 180 unit/component/mode weight records. An independent replay also verified all 180 distinct Pearson/Spearman validation-error coefficients; their two blend-mode copies gave 360 passing comparisons, with none undefined. These are correlations of validation residuals, not scoring-row correlations. Nonzero weights and correlated errors do not by themselves establish graph-specific or biological complementarity, and the arithmetic audit does not certify weight optimality.

<!-- T3N07 -->
The separate mean of within-unit pooled MAEs was 3.250 years for ElasticNet, 3.129 for the tuned MLP, and 3.298 for the real GCN. This is not a global pooled-sample estimate. The tables retain the original descriptive SD across 15 units, all three five-fold seed means and their separate SD, plus all 45 fixed paired contrasts on both scales. Overlapping units do not support independent-replicate confidence intervals or equivalence claims. Within this search space, the tuned MLP and its ElasticNet blends had lower mean errors than the corresponding real-GCN models; unselected candidate scores and the separately run five-rotation block supply no findings in this section.

![Track 3 selected standalone clocks, cohort-mean age MAE](track3_verified_ac_20261208/figures/track3_standalone_cohort.png)

*Every selected standalone clock, with the historical one-repetition pooled-selector MLP separated. Points show the three five-fold seed means; bars show their descriptive sample SD, not confidence intervals.*

![Track 3 validation-weight and fixed-weight ElasticNet blends](track3_verified_ac_20261208/figures/track3_blends_cohort.png)

*All six components appear under both blend modes in fixed order. Predictions are combined in transformed-age space before inversion. The shared horizontal scale makes the two modes directly comparable.*

**Complete cohort-mean table.** All values are years. The equal mean across the 15 unit values is also the mean of the three seed means. Unit SD and seed-mean SD describe different dispersion.

## Within-unit cohort-mean age MAE

All values below use the cohort-mean scale. The companion retains the separate pooled-scale tables.

### Selected standalone clocks

| Method | Mean ± unit SD | Seed 0 mean | Seed 1 mean | Seed 2 mean | Seed-mean SD |
|---|---:|---:|---:|---:|---:|
| In-run ElasticNet | 3.759 ± 1.074 | 4.698 | 3.323 | 3.257 | 0.813 |
| Ridge | 3.749 ± 1.039 | 4.581 | 3.248 | 3.416 | 0.726 |
| Tuned support MLP | 3.549 ± 0.979 | 4.350 | 3.197 | 3.100 | 0.695 |
| Real support GCN | 3.753 ± 1.045 | 4.457 | 3.456 | 3.347 | 0.612 |
| Rewired support GCN | 3.813 ± 0.969 | 4.312 | 3.415 | 3.713 | 0.457 |
| ER support GCN | 3.783 ± 1.103 | 4.544 | 3.439 | 3.364 | 0.661 |
| Empty-edge support GCN | 4.081 ± 0.915 | 4.327 | 3.932 | 3.986 | 0.214 |

### Separate historical reference

| Method | Mean ± unit SD | Seed 0 mean | Seed 1 mean | Seed 2 mean | Seed-mean SD |
|---|---:|---:|---:|---:|---:|
| Historical pooled-selector MLP (one repetition) | 3.635 ± 0.927 | 4.269 | 3.403 | 3.233 | 0.556 |

### Validation-selected component weights

| Method | Mean ± unit SD | Seed 0 mean | Seed 1 mean | Seed 2 mean | Seed-mean SD |
|---|---:|---:|---:|---:|---:|
| Validation-weight EN + Ridge | 3.731 ± 1.053 | 4.625 | 3.235 | 3.333 | 0.776 |
| Validation-weight EN + Tuned support MLP | 3.497 ± 1.000 | 4.346 | 3.080 | 3.067 | 0.735 |
| Validation-weight EN + Real support GCN | 3.625 ± 0.984 | 4.364 | 3.257 | 3.253 | 0.640 |
| Validation-weight EN + Rewired support GCN | 3.702 ± 1.003 | 4.311 | 3.126 | 3.668 | 0.593 |
| Validation-weight EN + ER support GCN | 3.650 ± 1.120 | 4.522 | 3.154 | 3.275 | 0.757 |
| Validation-weight EN + Empty-edge support GCN | 3.857 ± 0.946 | 4.305 | 3.397 | 3.870 | 0.454 |

### Fixed 50/50 blends

| Method | Mean ± unit SD | Seed 0 mean | Seed 1 mean | Seed 2 mean | Seed-mean SD |
|---|---:|---:|---:|---:|---:|
| 50/50 EN + Ridge | 3.676 ± 1.062 | 4.574 | 3.206 | 3.248 | 0.778 |
| 50/50 EN + Tuned support MLP | 3.527 ± 1.054 | 4.433 | 3.086 | 3.061 | 0.785 |
| 50/50 EN + Real support GCN | 3.611 ± 1.039 | 4.450 | 3.187 | 3.195 | 0.727 |
| 50/50 EN + Rewired support GCN | 3.612 ± 0.987 | 4.379 | 3.210 | 3.246 | 0.665 |
| 50/50 EN + ER support GCN | 3.622 ± 1.122 | 4.505 | 3.181 | 3.180 | 0.765 |
| 50/50 EN + Empty-edge support GCN | 3.764 ± 0.858 | 4.374 | 3.484 | 3.435 | 0.529 |

The [complete companion tables](track3_results_tables_ac_20261208.md) retain both MAE scales, every fixed contrast, blend-weight metadata and all validation-error correlations.
