# E4: fixed 16-dimensional outside-context analysis

Eligible to propose a separately agreed frozen rotation check: pc_out.

The primary rule compares each cohort-selected outside candidate with both cohort-selected MLP-S and the matched-capacity inside-PC control, using mean unit cohort-MAE. Both qualifying candidates are retained. Decisions use unrounded values; displayed values are rounded. No candidate is chosen by having the lowest score.

| Candidate | Cohort MAE | Δ vs matched MLP | Δ vs inside PC | Below both | Δ vs original pooled MLP |
|---|---:|---:|---:|:---:|---:|
| pc_out | 3.657348 | -0.071046 | -0.005026 | True | +0.054202 |
| rp_out | 3.851859 | +0.123465 | +0.189485 | False | +0.248713 |

Differences are candidate minus reference; negative favors the candidate. The additional original pooled-selected MLP reference has mean unit cohort-MAE 3.603146; it does not replace the frozen advancement rule.

Cohort-selected outside PC minus outside RP: -0.194511 years. PCA-specific development criterion met: True. This additionally requires outside PC to pass both primary controls.

All 11 arms and both scoring scales are reported below. ‘Unit pooled’ averages the 15 within-unit sample-weighted MAEs equally; it differs from pooling all sample occurrences. Sample-occurrence weighted results are in arm_summary.csv. CSV SDs describe overlapping units and are not inferential uncertainty estimates.

| Arm | Mean unit cohort MAE | Mean unit pooled MAE |
|---|---:|---:|
| enet__sel_pooled_mse | 3.759176 | 3.250118 |
| enet__sel_pooled_mae | 3.693893 | 3.191163 |
| enet__sel_cohort_mae | 3.763312 | 3.255526 |
| mlp_S__sel_pooled | 3.603146 | 3.216079 |
| mlp_S__sel_cohort | 3.728394 | 3.256016 |
| mlp_S_pc_out__sel_pooled | 3.716811 | 3.366563 |
| mlp_S_pc_out__sel_cohort | 3.657348 | 3.213142 |
| mlp_S_pc_in__sel_pooled | 3.650479 | 3.191211 |
| mlp_S_pc_in__sel_cohort | 3.662374 | 3.194638 |
| mlp_S_rp_out__sel_pooled | 3.910532 | 3.359766 |
| mlp_S_rp_out__sel_cohort | 3.851859 | 3.320091 |

Pooled-selector sensitivity does not change advancement:

| Candidate | Δ vs pooled-selected MLP | Δ vs pooled-selected inside PC | Below both |
|---|---:|---:|:---:|
| pc_out | +0.113665 | +0.066332 | False |
| rp_out | +0.307386 | +0.260054 | False |

Primary paired differences by seed (five folds per seed):

| Contrast | Seed 0 | Seed 1 | Seed 2 | All 15 units |
|---|---:|---:|---:|---:|
| pc_out_vs_matched_MLP | +0.092852 | -0.013310 | -0.292681 | -0.071046 |
| pc_out_vs_inside_PC | +0.204953 | -0.091520 | -0.128512 | -0.005026 |
| rp_out_vs_matched_MLP | +0.235178 | +0.166970 | -0.031753 | +0.123465 |
| rp_out_vs_inside_PC | +0.347279 | +0.088759 | +0.132416 | +0.189485 |
| outside_PC_vs_outside_RP | -0.142326 | -0.180279 | -0.260928 | -0.194511 |

Context engagement and selected checkpoints:

| Arm | Epoch −1 selections / 15 | Mean selected epoch | Mean input-weight norm | Mean skip-weight norm |
|---|---:|---:|---:|---:|
| mlp_S__sel_cohort | 0 | 31.07 | 0.000000 | 0.000000 |
| mlp_S__sel_pooled | 0 | 30.00 | 0.000000 | 0.000000 |
| mlp_S_pc_out__sel_cohort | 0 | 30.60 | 1.408291 | 0.037110 |
| mlp_S_pc_out__sel_pooled | 0 | 30.87 | 1.433629 | 0.037569 |
| mlp_S_pc_in__sel_cohort | 0 | 32.67 | 1.342294 | 0.065867 |
| mlp_S_pc_in__sel_pooled | 0 | 34.27 | 1.390101 | 0.066659 |
| mlp_S_rp_out__sel_cohort | 0 | 30.60 | 1.297007 | 0.023544 |
| mlp_S_rp_out__sel_pooled | 0 | 30.53 | 1.288680 | 0.023622 |

Fitting variance captured before context-score standardization:

| Context | Mean fraction | Minimum | Maximum |
|---|---:|---:|---:|
| pc_out | 0.781589 | 0.722774 | 0.837543 |
| pc_in | 0.745161 | 0.690292 | 0.785782 |
| rp_out | 0.010941 | 0.007719 | 0.016115 |

Coverage: 15 units, 165 arm-unit results; validation cohort counts range 1–10 and scoring cohort counts 1–9. All paired contrasts retain every unit.

Weight norms indicate engagement, not a predictive mechanism. Norms are recorded to six decimals, so a reported zero after training need not be exactly zero. Hashes and numerical bounds do not reconstruct unsaved bases. Capturing more fitting variance does not itself establish age relevance or study robustness.

These are reused development splits with overlapping samples and cohorts. No independent-unit CI, p-value, equivalence claim, or final outer-test conclusion is supplied. Failure concerns these fixed rank-16 summaries and this fitting procedure; it does not establish that all excluded CpGs lack useful information. Any later rotation study needs separate agreement and must refit preprocessing, screening, original support, transforms and models on each rotation's fitting rows.
