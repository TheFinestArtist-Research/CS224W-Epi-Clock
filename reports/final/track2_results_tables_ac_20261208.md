# Track 2 companion tables: all scoring age endpoints

All 22 methods and 41 predefined contrasts are retained. Each result uses 15 overlapping inner units (three fold seeds × five folds). These exploratory development summaries exclude the designated outer-test fold within each unit.

**Table C-S1. Mean of within-unit pooled sample MAEs.** Samples have equal weight within a unit, then units have equal weight in this table. This is not a global pooled-sample estimate. Unit SD and seed-mean SD use the separate definitions in Table C.

| Method | Mean ± unit SD | Seed 0 mean | Seed 1 mean | Seed 2 mean | Seed-mean SD |
|---|---:|---:|---:|---:|---:|
| In-run ElasticNet | 3.250 ± 0.696 | 3.496 | 2.978 | 3.277 | 0.260 |
| In-run ElasticNet + reference features | 3.279 ± 0.678 | 3.470 | 3.082 | 3.284 | 0.194 |
| MLP (raw) | 3.076 ± 0.665 | 3.251 | 2.812 | 3.165 | 0.232 |
| MLP (reference) | 3.189 ± 0.640 | 3.296 | 2.888 | 3.384 | 0.265 |
| MLP (penalty) | 3.073 ± 0.757 | 3.306 | 2.702 | 3.212 | 0.325 |
| MLP (reference + penalty) | 3.201 ± 0.647 | 3.270 | 3.054 | 3.279 | 0.127 |
| Real modules (raw) | 3.265 ± 0.728 | 3.252 | 3.026 | 3.517 | 0.246 |
| Real modules (reference) | 3.283 ± 0.666 | 3.213 | 3.098 | 3.537 | 0.228 |
| Real modules (penalty) | 3.314 ± 0.746 | 3.208 | 2.980 | 3.752 | 0.396 |
| Real modules (reference + penalty) | 3.458 ± 0.895 | 3.142 | 3.614 | 3.619 | 0.274 |
| Rewire 1 (raw) | 3.299 ± 0.707 | 3.279 | 3.071 | 3.547 | 0.238 |
| Rewire 1 (reference) | 3.420 ± 0.759 | 3.297 | 3.119 | 3.844 | 0.378 |
| Rewire 1 (penalty) | 3.294 ± 0.700 | 3.301 | 3.090 | 3.491 | 0.201 |
| Rewire 1 (reference + penalty) | 3.292 ± 0.641 | 3.205 | 3.040 | 3.630 | 0.305 |
| Rewire 2 (raw) | 3.347 ± 0.787 | 3.293 | 3.280 | 3.468 | 0.105 |
| Rewire 2 (reference) | 3.363 ± 0.646 | 3.344 | 3.206 | 3.539 | 0.167 |
| Rewire 2 (penalty) | 3.344 ± 0.693 | 3.384 | 3.196 | 3.451 | 0.132 |
| Rewire 2 (reference + penalty) | 3.501 ± 0.829 | 3.239 | 3.245 | 4.019 | 0.449 |
| Empty edges (raw) | 3.307 ± 0.712 | 3.211 | 3.196 | 3.513 | 0.179 |
| Empty edges (reference) | 3.209 ± 0.625 | 3.115 | 3.162 | 3.350 | 0.125 |
| Empty edges (penalty) | 3.298 ± 0.736 | 3.159 | 3.368 | 3.366 | 0.120 |
| Empty edges (reference + penalty) | 3.270 ± 0.626 | 3.091 | 3.152 | 3.566 | 0.259 |

**Paired-table definitions.** Δ = MAE(arm) − MAE(reference), in years; negative favors the arm. Every comparison has 15 paired units and three five-fold seed means. The first SD describes the 15 differences; the last describes the three seed means. W/T/L counts negative/exactly zero/positive differences at exported precision before display rounding. Counts do not represent independent replications or hypothesis tests. In-run ElasticNet anchors are reused across penalty comparisons without the added cohort penalty; their L1/L2 regularization remains.

**Table C-S2. Paired cohort-mean MAE differences.**

| Arm − reference | Mean Δ ± unit SD | Seed 0 Δ | Seed 1 Δ | Seed 2 Δ | Seed-mean SD | W/T/L |
|---|---:|---:|---:|---:|---:|---:|
| Real modules (raw) − Rewire 1 (raw) | -0.083 ± 0.197 | -0.115 | -0.041 | -0.092 | 0.038 | 10/0/5 |
| Real modules (raw) − Rewire 2 (raw) | -0.138 ± 0.549 | -0.124 | -0.279 | -0.010 | 0.135 | 8/0/7 |
| Real modules (raw) − Empty edges (raw) | -0.010 ± 0.407 | +0.082 | +0.029 | -0.140 | 0.116 | 7/0/8 |
| Real modules (raw) − MLP (raw) | +0.205 ± 0.374 | +0.061 | +0.254 | +0.300 | 0.127 | 3/0/12 |
| Real modules (raw) − In-run ElasticNet | -0.030 ± 0.448 | -0.319 | +0.079 | +0.152 | 0.254 | 8/0/7 |
| Real modules (reference) − Rewire 1 (reference) | -0.111 ± 0.291 | -0.113 | +0.051 | -0.271 | 0.161 | 9/0/6 |
| Real modules (reference) − Rewire 2 (reference) | -0.056 ± 0.323 | -0.175 | -0.014 | +0.019 | 0.104 | 9/0/6 |
| Real modules (reference) − Empty edges (reference) | -0.013 ± 0.458 | +0.108 | -0.294 | +0.148 | 0.244 | 7/0/8 |
| Real modules (reference) − MLP (reference) | +0.185 ± 0.421 | +0.031 | +0.336 | +0.189 | 0.152 | 4/0/11 |
| Real modules (reference) − In-run ElasticNet + reference features | -0.002 ± 0.567 | -0.369 | +0.151 | +0.212 | 0.319 | 8/0/7 |
| Real modules (penalty) − Rewire 1 (penalty) | -0.011 ± 0.464 | -0.046 | -0.220 | +0.234 | 0.229 | 11/0/4 |
| Real modules (penalty) − Rewire 2 (penalty) | -0.010 ± 0.524 | -0.178 | -0.133 | +0.282 | 0.253 | 9/0/6 |
| Real modules (penalty) − Empty edges (penalty) | +0.043 ± 0.614 | +0.126 | -0.359 | +0.362 | 0.368 | 7/0/8 |
| Real modules (penalty) − MLP (penalty) | +0.247 ± 0.493 | -0.034 | +0.200 | +0.574 | 0.307 | 4/0/11 |
| Real modules (penalty) − In-run ElasticNet | +0.068 ± 0.588 | -0.327 | +0.086 | +0.445 | 0.386 | 7/0/8 |
| Real modules (reference + penalty) − Rewire 1 (reference + penalty) | +0.145 ± 0.716 | -0.118 | +0.600 | -0.048 | 0.396 | 7/0/8 |
| Real modules (reference + penalty) − Rewire 2 (reference + penalty) | -0.023 ± 0.874 | -0.071 | +0.382 | -0.381 | 0.384 | 10/0/5 |
| Real modules (reference + penalty) − Empty edges (reference + penalty) | +0.158 ± 0.752 | -0.016 | +0.490 | -0.000 | 0.287 | 6/0/9 |
| Real modules (reference + penalty) − MLP (reference + penalty) | +0.235 ± 0.966 | -0.198 | +0.570 | +0.333 | 0.393 | 7/0/8 |
| Real modules (reference + penalty) − In-run ElasticNet + reference features | +0.158 ± 0.986 | -0.424 | +0.625 | +0.274 | 0.534 | 8/0/7 |
| MLP (reference) − MLP (raw) | +0.084 ± 0.269 | -0.042 | +0.092 | +0.201 | 0.122 | 3/0/12 |
| MLP (reference + penalty) − MLP (penalty) | +0.139 ± 0.253 | +0.045 | +0.272 | +0.100 | 0.118 | 6/0/9 |
| MLP (penalty) − MLP (raw) | +0.056 ± 0.218 | +0.087 | +0.061 | +0.019 | 0.034 | 5/0/10 |
| MLP (reference + penalty) − MLP (reference) | +0.111 ± 0.342 | +0.174 | +0.241 | -0.082 | 0.170 | 8/0/7 |
| Real modules (reference) − Real modules (raw) | +0.064 ± 0.293 | -0.071 | +0.175 | +0.090 | 0.125 | 8/0/7 |
| Real modules (reference + penalty) − Real modules (penalty) | +0.127 ± 0.907 | -0.118 | +0.642 | -0.141 | 0.445 | 11/0/4 |
| Real modules (penalty) − Real modules (raw) | +0.097 ± 0.413 | -0.008 | +0.007 | +0.293 | 0.169 | 6/0/9 |
| Real modules (reference + penalty) − Real modules (reference) | +0.161 ± 0.652 | -0.055 | +0.474 | +0.062 | 0.278 | 7/0/8 |
| Rewire 1 (reference) − Rewire 1 (raw) | +0.092 ± 0.469 | -0.074 | +0.082 | +0.269 | 0.172 | 8/0/7 |
| Rewire 1 (reference + penalty) − Rewire 1 (penalty) | -0.028 ± 0.281 | -0.046 | -0.179 | +0.141 | 0.161 | 12/0/3 |
| Rewire 1 (penalty) − Rewire 1 (raw) | +0.025 ± 0.268 | -0.078 | +0.186 | -0.033 | 0.141 | 4/0/11 |
| Rewire 1 (reference + penalty) − Rewire 1 (reference) | -0.095 ± 0.261 | -0.050 | -0.074 | -0.161 | 0.058 | 9/0/6 |
| Rewire 2 (reference) − Rewire 2 (raw) | -0.017 ± 0.301 | -0.021 | -0.091 | +0.060 | 0.075 | 7/0/8 |
| Rewire 2 (reference + penalty) − Rewire 2 (penalty) | +0.141 ± 0.732 | -0.225 | +0.126 | +0.522 | 0.374 | 8/0/7 |
| Rewire 2 (penalty) − Rewire 2 (raw) | -0.031 ± 0.343 | +0.046 | -0.138 | +0.000 | 0.096 | 6/0/9 |
| Rewire 2 (reference + penalty) − Rewire 2 (reference) | +0.128 ± 0.687 | -0.158 | +0.078 | +0.463 | 0.313 | 7/0/8 |
| Empty edges (reference) − Empty edges (raw) | +0.068 ± 0.455 | -0.097 | +0.498 | -0.198 | 0.376 | 8/0/7 |
| Empty edges (reference + penalty) − Empty edges (penalty) | +0.013 ± 0.315 | +0.024 | -0.207 | +0.222 | 0.215 | 6/0/9 |
| Empty edges (penalty) − Empty edges (raw) | +0.045 ± 0.408 | -0.052 | +0.395 | -0.209 | 0.314 | 8/0/7 |
| Empty edges (reference + penalty) − Empty edges (reference) | -0.010 ± 0.399 | +0.069 | -0.309 | +0.210 | 0.269 | 7/0/8 |
| In-run ElasticNet + reference features − In-run ElasticNet | +0.037 ± 0.094 | -0.022 | +0.102 | +0.030 | 0.062 | 5/0/10 |

**Table C-S3. Paired within-unit pooled MAE differences.**

| Arm − reference | Mean Δ ± unit SD | Seed 0 Δ | Seed 1 Δ | Seed 2 Δ | Seed-mean SD | W/T/L |
|---|---:|---:|---:|---:|---:|---:|
| Real modules (raw) − Rewire 1 (raw) | -0.034 ± 0.211 | -0.027 | -0.045 | -0.029 | 0.010 | 9/0/6 |
| Real modules (raw) − Rewire 2 (raw) | -0.082 ± 0.559 | -0.041 | -0.254 | +0.050 | 0.156 | 9/0/6 |
| Real modules (raw) − Empty edges (raw) | -0.042 ± 0.391 | +0.041 | -0.170 | +0.004 | 0.112 | 7/0/8 |
| Real modules (raw) − MLP (raw) | +0.189 ± 0.422 | +0.001 | +0.214 | +0.353 | 0.177 | 4/0/11 |
| Real modules (raw) − In-run ElasticNet | +0.015 ± 0.411 | -0.244 | +0.049 | +0.241 | 0.244 | 5/0/10 |
| Real modules (reference) − Rewire 1 (reference) | -0.137 ± 0.246 | -0.084 | -0.021 | -0.306 | 0.150 | 12/0/3 |
| Real modules (reference) − Rewire 2 (reference) | -0.080 ± 0.264 | -0.131 | -0.108 | -0.001 | 0.069 | 12/0/3 |
| Real modules (reference) − Empty edges (reference) | +0.074 ± 0.367 | +0.098 | -0.064 | +0.187 | 0.127 | 7/0/8 |
| Real modules (reference) − MLP (reference) | +0.093 ± 0.407 | -0.083 | +0.210 | +0.154 | 0.156 | 5/0/10 |
| Real modules (reference) − In-run ElasticNet + reference features | +0.004 ± 0.546 | -0.257 | +0.016 | +0.253 | 0.255 | 6/0/9 |
| Real modules (penalty) − Rewire 1 (penalty) | +0.020 ± 0.404 | -0.092 | -0.110 | +0.261 | 0.209 | 10/0/5 |
| Real modules (penalty) − Rewire 2 (penalty) | -0.030 ± 0.477 | -0.176 | -0.215 | +0.301 | 0.287 | 10/0/5 |
| Real modules (penalty) − Empty edges (penalty) | +0.016 ± 0.589 | +0.049 | -0.388 | +0.386 | 0.388 | 5/0/10 |
| Real modules (penalty) − MLP (penalty) | +0.240 ± 0.522 | -0.097 | +0.279 | +0.540 | 0.320 | 3/0/12 |
| Real modules (penalty) − In-run ElasticNet | +0.063 ± 0.567 | -0.288 | +0.003 | +0.475 | 0.385 | 5/0/10 |
| Real modules (reference + penalty) − Rewire 1 (reference + penalty) | +0.166 ± 0.702 | -0.063 | +0.574 | -0.012 | 0.354 | 8/0/7 |
| Real modules (reference + penalty) − Rewire 2 (reference + penalty) | -0.043 ± 0.876 | -0.097 | +0.368 | -0.401 | 0.387 | 12/0/3 |
| Real modules (reference + penalty) − Empty edges (reference + penalty) | +0.188 ± 0.743 | +0.051 | +0.462 | +0.052 | 0.237 | 5/0/10 |
| Real modules (reference + penalty) − MLP (reference + penalty) | +0.257 ± 0.969 | -0.128 | +0.559 | +0.339 | 0.351 | 7/0/8 |
| Real modules (reference + penalty) − In-run ElasticNet + reference features | +0.180 ± 0.954 | -0.328 | +0.532 | +0.334 | 0.450 | 6/0/9 |
| MLP (reference) − MLP (raw) | +0.113 ± 0.283 | +0.046 | +0.076 | +0.219 | 0.093 | 4/0/11 |
| MLP (reference + penalty) − MLP (penalty) | +0.128 ± 0.329 | -0.036 | +0.353 | +0.067 | 0.201 | 5/0/10 |
| MLP (penalty) − MLP (raw) | -0.003 ± 0.168 | +0.055 | -0.111 | +0.048 | 0.094 | 4/0/11 |
| MLP (reference + penalty) − MLP (reference) | +0.012 ± 0.373 | -0.026 | +0.166 | -0.104 | 0.139 | 11/0/4 |
| Real modules (reference) − Real modules (raw) | +0.018 ± 0.334 | -0.039 | +0.071 | +0.020 | 0.055 | 8/0/7 |
| Real modules (reference + penalty) − Real modules (penalty) | +0.145 ± 0.863 | -0.066 | +0.633 | -0.133 | 0.425 | 10/0/5 |
| Real modules (penalty) − Real modules (raw) | +0.048 ± 0.372 | -0.043 | -0.046 | +0.235 | 0.161 | 6/0/9 |
| Real modules (reference + penalty) − Real modules (reference) | +0.175 ± 0.655 | -0.071 | +0.516 | +0.081 | 0.304 | 8/0/7 |
| Rewire 1 (reference) − Rewire 1 (raw) | +0.121 ± 0.457 | +0.018 | +0.048 | +0.297 | 0.153 | 5/0/10 |
| Rewire 1 (reference + penalty) − Rewire 1 (penalty) | -0.002 ± 0.265 | -0.096 | -0.050 | +0.139 | 0.125 | 9/0/6 |
| Rewire 1 (penalty) − Rewire 1 (raw) | -0.005 ± 0.276 | +0.022 | +0.019 | -0.055 | 0.044 | 6/0/9 |
| Rewire 1 (reference + penalty) − Rewire 1 (reference) | -0.128 ± 0.240 | -0.092 | -0.080 | -0.213 | 0.074 | 11/0/4 |
| Rewire 2 (reference) − Rewire 2 (raw) | +0.016 ± 0.260 | +0.051 | -0.074 | +0.071 | 0.079 | 5/0/10 |
| Rewire 2 (reference + penalty) − Rewire 2 (penalty) | +0.157 ± 0.715 | -0.145 | +0.049 | +0.568 | 0.369 | 8/0/7 |
| Rewire 2 (penalty) − Rewire 2 (raw) | -0.003 ± 0.348 | +0.091 | -0.084 | -0.017 | 0.089 | 7/0/8 |
| Rewire 2 (reference + penalty) − Rewire 2 (reference) | +0.138 ± 0.671 | -0.106 | +0.039 | +0.480 | 0.305 | 8/0/7 |
| Empty edges (reference) − Empty edges (raw) | -0.098 ± 0.426 | -0.096 | -0.034 | -0.163 | 0.064 | 10/0/5 |
| Empty edges (reference + penalty) − Empty edges (penalty) | -0.028 ± 0.533 | -0.068 | -0.216 | +0.201 | 0.211 | 6/0/9 |
| Empty edges (penalty) − Empty edges (raw) | -0.009 ± 0.509 | -0.052 | +0.172 | -0.148 | 0.164 | 8/0/7 |
| Empty edges (reference + penalty) − Empty edges (reference) | +0.061 ± 0.341 | -0.024 | -0.010 | +0.216 | 0.135 | 7/0/8 |
| In-run ElasticNet + reference features − In-run ElasticNet | +0.028 ± 0.078 | -0.026 | +0.104 | +0.008 | 0.068 | 5/0/10 |

Sources: [fixed comparison plan](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track2_verified_ac_20261208/paired/comparison_plan.json), [paired summary](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track2_verified_ac_20261208/paired/paired_summary.csv), [method summary](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track2_verified_ac_20261208/summary/units_summary.csv), [numeric provenance ledger](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track2_results_insert_provenance_ac_20261208.json). No new estimators or comparisons were introduced.
