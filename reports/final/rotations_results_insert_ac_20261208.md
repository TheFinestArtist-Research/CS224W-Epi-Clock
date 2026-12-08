# Five-rotation extension: complete development results

In the completed five-rotation development extension, the matched rotated MLP had lower descriptive equal-cohort MAE (3.234 years) than rotated ElasticNet (3.475) and the rotated real-graph GCN (3.419). The real GCN minus ElasticNet difference was -0.056 years, while real GCN minus matched MLP was +0.185. With fixed 50/50 ElasticNet blends, the real-GCN blend scored 3.368 versus 3.275 for the matched MLP blend (paired difference +0.093).

The within-GCN topology controls did not yield a consistently lower error for the real graph. On equal-cohort MAE, standalone real-minus-rewired, real-minus-Erdős–Rényi, and real-minus-empty differences were +0.071, -0.028, -0.049 years, respectively. In the fixed 50/50 ElasticNet blends, the corresponding differences were +0.024, -0.035, -0.033. These descriptive directions do not establish equivalence or a general absence of graph information.

On the separate mean within-unit sample-pooled MAE scale, rotated ElasticNet, matched MLP, and real GCN scored 2.938, 2.717, and 2.891 years. Their fixed ElasticNet–MLP and ElasticNet–real-GCN blends scored 2.745 and 2.831, respectively. Standalone real-minus-rewired/ER/empty differences were +0.038/+0.074/-0.034 years; the blend differences were +0.006/+0.013/-0.032. This scale weights samples within a unit and then averages unit MAEs; it is not a global pooled-sample MAE.

Each of the 15 units is one of three fold seeds × five outer-fold contexts. Within each unit, the scoring dataset is fixed at group 1 while validation rotates over groups 0, 2, 3, 4, and 5; each fit uses the other four nonscoring groups. The designated outer-test group is excluded. The five component fits overlap in data and are correlated; they do not create five independent evaluation replicates. The units themselves also share cohorts across seeds.

The neural setting is fixed at `cfg0_lr1e-3_wd1e-4`, repetition 0. Linear regularization is chosen on each rotation's validation rows. Each arm first averages its five transformed-age predictions and then inverts to years. Each fixed 50/50 blend averages the rotated ElasticNet and the named rotated arm in transformed-age space before inversion; no blend weight is selected in this extension.

These are descriptive development comparisons on the existing cohorts. No new outer-test confirmation, inferential graph-effect or equivalence reading follows. Primary Track 3 used a tuned configuration and three repetitions, whereas this extension fixes cfg0 and repetition 0 and changes fitting/selection; the between-track difference is not an estimate of improvement caused by rotation.

## All 13 arms, both MAE scales

Every mean and SD is in years. Mean is the equal-weight average of 15 unit scores. SD units is the sample SD of those 15 scores; SD seed means is the sample SD of three five-fold seed averages. These are different descriptive dispersions, neither a confidence interval. Their means coincide because every seed has five units. Both SDs use denominator n−1.

| Arm | Equal-cohort mean | SD units | SD seed means | Mean within-unit pooled | SD units | SD seed means |
|---|---:|---:|---:|---:|---:|---:|
| Rotated ElasticNet | 3.475 | 1.115 | 0.929 | 2.938 | 0.675 | 0.343 |
| Rotated Ridge | 3.506 | 1.021 | 0.767 | 2.988 | 0.676 | 0.289 |
| Rotated MLP | 3.234 | 0.881 | 0.708 | 2.717 | 0.623 | 0.273 |
| Rotated GCN real | 3.419 | 1.014 | 0.878 | 2.891 | 0.540 | 0.229 |
| Rotated GCN rewired | 3.348 | 1.044 | 0.881 | 2.853 | 0.663 | 0.369 |
| Rotated GCN Erdős–Rényi | 3.447 | 1.194 | 0.957 | 2.817 | 0.675 | 0.294 |
| Rotated GCN empty | 3.468 | 0.939 | 0.770 | 2.925 | 0.592 | 0.190 |
| 50/50 EN + Ridge | 3.445 | 1.057 | 0.841 | 2.915 | 0.663 | 0.305 |
| 50/50 EN + MLP | 3.275 | 1.030 | 0.852 | 2.745 | 0.672 | 0.356 |
| 50/50 EN + GCN real | 3.368 | 1.073 | 0.933 | 2.831 | 0.618 | 0.311 |
| 50/50 EN + GCN rewired | 3.345 | 1.091 | 0.929 | 2.825 | 0.688 | 0.391 |
| 50/50 EN + GCN Erdős–Rényi | 3.403 | 1.148 | 0.953 | 2.818 | 0.675 | 0.340 |
| 50/50 EN + GCN empty | 3.401 | 1.010 | 0.864 | 2.862 | 0.592 | 0.274 |

## All 29 fixed comparisons, both MAE scales

Deltas are arm minus reference; negative means lower MAE for the arm. Each SD is computed from the paired differences at the indicated level, not from separate-arm SDs. The [full tables](rotations_results_tables_ac_20261208.md) additionally show all three seed means, both grand means, and lower/equal/higher unit counts for every fixed contrast.

### Each remaining arm minus rotated ElasticNet

| Arm − reference | Equal-cohort delta | SD units | SD seed means | Mean within-unit pooled delta | SD units | SD seed means |
|---|---:|---:|---:|---:|---:|---:|
| Rotated Ridge − Rotated ElasticNet | +0.032 | 0.280 | 0.210 | +0.050 | 0.214 | 0.122 |
| Rotated MLP − Rotated ElasticNet | -0.240 | 0.300 | 0.226 | -0.221 | 0.240 | 0.190 |
| Rotated GCN real − Rotated ElasticNet | -0.056 | 0.375 | 0.052 | -0.047 | 0.297 | 0.125 |
| Rotated GCN rewired − Rotated ElasticNet | -0.127 | 0.231 | 0.116 | -0.085 | 0.147 | 0.068 |
| Rotated GCN Erdős–Rényi − Rotated ElasticNet | -0.028 | 0.297 | 0.084 | -0.121 | 0.211 | 0.111 |
| Rotated GCN empty − Rotated ElasticNet | -0.007 | 0.418 | 0.173 | -0.013 | 0.394 | 0.162 |
| 50/50 EN + Ridge − Rotated ElasticNet | -0.030 | 0.139 | 0.106 | -0.023 | 0.110 | 0.061 |
| 50/50 EN + MLP − Rotated ElasticNet | -0.199 | 0.151 | 0.108 | -0.192 | 0.127 | 0.094 |
| 50/50 EN + GCN real − Rotated ElasticNet | -0.106 | 0.175 | 0.006 | -0.107 | 0.142 | 0.033 |
| 50/50 EN + GCN rewired − Rotated ElasticNet | -0.130 | 0.117 | 0.051 | -0.113 | 0.077 | 0.053 |
| 50/50 EN + GCN Erdős–Rényi − Rotated ElasticNet | -0.072 | 0.144 | 0.061 | -0.120 | 0.106 | 0.055 |
| 50/50 EN + GCN empty − Rotated ElasticNet | -0.073 | 0.197 | 0.066 | -0.076 | 0.184 | 0.074 |

### Each other standalone arm minus the matched rotated MLP

| Arm − reference | Equal-cohort delta | SD units | SD seed means | Mean within-unit pooled delta | SD units | SD seed means |
|---|---:|---:|---:|---:|---:|---:|
| Rotated ElasticNet − Rotated MLP | +0.240 | 0.300 | 0.226 | +0.221 | 0.240 | 0.190 |
| Rotated Ridge − Rotated MLP | +0.272 | 0.287 | 0.093 | +0.271 | 0.264 | 0.068 |
| Rotated GCN real − Rotated MLP | +0.185 | 0.342 | 0.180 | +0.173 | 0.272 | 0.111 |
| Rotated GCN rewired − Rotated MLP | +0.113 | 0.267 | 0.178 | +0.136 | 0.292 | 0.160 |
| Rotated GCN Erdős–Rényi − Rotated MLP | +0.212 | 0.406 | 0.250 | +0.100 | 0.242 | 0.079 |
| Rotated GCN empty − Rotated MLP | +0.234 | 0.308 | 0.123 | +0.208 | 0.347 | 0.121 |

### Each other fixed 50/50 blend minus the matched ElasticNet–MLP blend

| Arm − reference | Equal-cohort delta | SD units | SD seed means | Mean within-unit pooled delta | SD units | SD seed means |
|---|---:|---:|---:|---:|---:|---:|
| 50/50 EN + Ridge − 50/50 EN + MLP | +0.169 | 0.169 | 0.020 | +0.170 | 0.176 | 0.065 |
| 50/50 EN + GCN real − 50/50 EN + MLP | +0.093 | 0.193 | 0.114 | +0.085 | 0.168 | 0.095 |
| 50/50 EN + GCN rewired − 50/50 EN + MLP | +0.069 | 0.116 | 0.082 | +0.079 | 0.118 | 0.085 |
| 50/50 EN + GCN Erdős–Rényi − 50/50 EN + MLP | +0.128 | 0.181 | 0.104 | +0.073 | 0.103 | 0.040 |
| 50/50 EN + GCN empty − 50/50 EN + MLP | +0.126 | 0.207 | 0.086 | +0.117 | 0.219 | 0.101 |

### Within-GCN real graph minus each topology control

| Arm − reference | Equal-cohort delta | SD units | SD seed means | Mean within-unit pooled delta | SD units | SD seed means |
|---|---:|---:|---:|---:|---:|---:|
| Rotated GCN real − Rotated GCN rewired | +0.071 | 0.328 | 0.112 | +0.038 | 0.296 | 0.140 |
| Rotated GCN real − Rotated GCN Erdős–Rényi | -0.028 | 0.383 | 0.118 | +0.074 | 0.341 | 0.074 |
| Rotated GCN real − Rotated GCN empty | -0.049 | 0.273 | 0.123 | -0.034 | 0.179 | 0.039 |
| 50/50 EN + GCN real − 50/50 EN + GCN rewired | +0.024 | 0.141 | 0.055 | +0.006 | 0.143 | 0.081 |
| 50/50 EN + GCN real − 50/50 EN + GCN Erdős–Rényi | -0.035 | 0.179 | 0.063 | +0.013 | 0.184 | 0.056 |
| 50/50 EN + GCN real − 50/50 EN + GCN empty | -0.033 | 0.124 | 0.070 | -0.032 | 0.084 | 0.042 |

## Figures and verification

[Equal-cohort figure](rotations_verified_ac_20261208/score_cohort_mae.svg) · [within-unit pooled figure](rotations_verified_ac_20261208/score_pooled_mae.svg). Each file has standalone arms above and fixed 50/50 ElasticNet blends below, in fixed method order. Colored points are five-fold means for seeds 0, 1, and 2; black diamonds show their mean and bars show the sample SD across the three seed means. The bars are descriptive SDs, not confidence intervals. Axes use years; the two panels have separately determined horizontal limits. The full tables retain the distinct SD over 15 units.

Both actual PNGs were inspected at 700×525 pixels. Titles, arm labels, axes, and plotted points fit without overlap or clipping. The legend is small at that size, so its point/bar definitions are repeated here. The close method differences should be read from the numeric tables. The plots do not encode significance or rank methods.

The complete report replayed 390 MAEs, covering 13 ensembles × 15 units × two scales, and retained all 29 fixed contrasts on each scale. Arithmetic matched the saved six-decimal MAEs within 5.1×10⁻⁷ years. This validates saved-prediction arithmetic and declared provenance consistency; it does not independently refit the models or prove every fitting, selection, or raw-data preprocessing step. This full-block interpretation includes all 15 predefined units.

The approved [complete report receipt](rotations_verified_ac_20261208/report_receipt.json) has SHA-256 `de81efb7d49659af8781357f9d8fb515d42c26bc51ff3cf478919ebcba84a80a`. The exact numeric ledger for this insertion and the reader paragraph is `agent_exchange/reviews/rotation_final_reporting_20261208/inserts_numeric_provenance.json`; the full-table cell ledger is `agent_exchange/reviews/rotation_final_reporting_20261208/fulltables_numeric_provenance.json`.
