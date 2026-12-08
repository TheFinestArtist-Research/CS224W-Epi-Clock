# Complete five-rotation extension: fixed arm and contrast tables

All values are years. Every row uses 15 evaluation units (three fold seeds × five outer-fold contexts). The five validation-rotation components within a unit share data and are correlated fits, not five additional evaluation replicates. The scoring group remains 1; validation groups are 0, 2, 3, 4, and 5. The designated outer-test group is excluded from this development comparison.

The neural configuration is frozen at `cfg0_lr1e-3_wd1e-4`, model repetition 0. Linear regularization is selected on each rotation's validation rows. Each rotated prediction averages five component predictions in transformed-age space before inversion to years. Every blend uses fixed weights 0.5/0.5 for the rotated ElasticNet and the named rotated model, also before inversion. EN means this matched rotated ElasticNet.

Mean 15 and SD 15 describe the 15 unit scores or paired differences. Seed 0–2 are each the average over that seed's five folds. Mean seeds and SD seeds describe those three seed averages. Both SDs use denominator n−1; neither is a confidence interval. The equal number of folds makes Mean 15 and Mean seeds equal apart from numerical rounding. Units share subjects/cohorts across seeds, so these summaries do not imply independent replicates.

Equal-cohort MAE weights cohorts equally within each scoring unit, then weights the 15 units equally. The sample-pooled scale first weights scoring samples equally within each unit and then averages the 15 unit MAEs; it is not a single global pooled-sample MAE. Fixed method order is retained. Values use the audited six-decimal exported endpoints, rounded here to three decimals.

Comparisons are descriptive development results. They do not establish equivalence, a new outer-test result, or an improvement over primary Track 3, whose fitting and selection protocol differs. The audit checks saved-prediction arithmetic and declared provenance, rather than independently refitting the models or proving the full training procedure.

## Equal-cohort MAE

### All 13 ensemble arms

| Arm | Mean 15 | SD 15 | Seed 0 | Seed 1 | Seed 2 | Mean seeds | SD seeds |
|---|---:|---:|---:|---:|---:|---:|---:|
| Rotated ElasticNet | 3.475 | 1.115 | 4.547 | 2.953 | 2.923 | 3.475 | 0.929 |
| Rotated Ridge | 3.506 | 1.021 | 4.383 | 2.959 | 3.177 | 3.506 | 0.767 |
| Rotated MLP | 3.234 | 0.881 | 4.051 | 2.794 | 2.858 | 3.234 | 0.708 |
| Rotated GCN real | 3.419 | 1.014 | 4.433 | 2.936 | 2.888 | 3.419 | 0.878 |
| Rotated GCN rewired | 3.348 | 1.044 | 4.360 | 2.754 | 2.930 | 3.348 | 0.881 |
| Rotated GCN Erdős–Rényi | 3.447 | 1.194 | 4.549 | 2.831 | 2.960 | 3.447 | 0.957 |
| Rotated GCN empty | 3.468 | 0.939 | 4.353 | 3.101 | 2.949 | 3.468 | 0.770 |
| 50/50 EN + Ridge | 3.445 | 1.057 | 4.414 | 2.917 | 3.002 | 3.445 | 0.841 |
| 50/50 EN + MLP | 3.275 | 1.030 | 4.257 | 2.725 | 2.844 | 3.275 | 0.852 |
| 50/50 EN + GCN real | 3.368 | 1.073 | 4.446 | 2.848 | 2.811 | 3.368 | 0.933 |
| 50/50 EN + GCN rewired | 3.345 | 1.091 | 4.417 | 2.772 | 2.845 | 3.345 | 0.929 |
| 50/50 EN + GCN Erdős–Rényi | 3.403 | 1.148 | 4.503 | 2.812 | 2.895 | 3.403 | 0.953 |
| 50/50 EN + GCN empty | 3.401 | 1.010 | 4.398 | 2.928 | 2.878 | 3.401 | 0.864 |

### All 29 fixed directed contrasts

Each delta is arm minus reference: a negative value favors the arm. Lower/equal/higher counts use the unrounded-for-display, six-decimal exported unit MAEs. They are descriptive counts across correlated units.

#### Each remaining arm minus rotated ElasticNet

| Arm − reference | Mean 15 | SD 15 | Seed 0 | Seed 1 | Seed 2 | Mean seeds | SD seeds | Lower | Equal | Higher |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Rotated Ridge − Rotated ElasticNet | +0.032 | 0.280 | -0.164 | +0.006 | +0.254 | +0.032 | 0.210 | 9 | 0 | 6 |
| Rotated MLP − Rotated ElasticNet | -0.240 | 0.300 | -0.496 | -0.159 | -0.066 | -0.240 | 0.226 | 12 | 0 | 3 |
| Rotated GCN real − Rotated ElasticNet | -0.056 | 0.375 | -0.115 | -0.017 | -0.036 | -0.056 | 0.052 | 10 | 0 | 5 |
| Rotated GCN rewired − Rotated ElasticNet | -0.127 | 0.231 | -0.188 | -0.199 | +0.006 | -0.127 | 0.116 | 10 | 0 | 5 |
| Rotated GCN Erdős–Rényi − Rotated ElasticNet | -0.028 | 0.297 | +0.002 | -0.123 | +0.037 | -0.028 | 0.084 | 9 | 0 | 6 |
| Rotated GCN empty − Rotated ElasticNet | -0.007 | 0.418 | -0.194 | +0.148 | +0.026 | -0.007 | 0.173 | 9 | 0 | 6 |
| 50/50 EN + Ridge − Rotated ElasticNet | -0.030 | 0.139 | -0.133 | -0.036 | +0.079 | -0.030 | 0.106 | 9 | 0 | 6 |
| 50/50 EN + MLP − Rotated ElasticNet | -0.199 | 0.151 | -0.290 | -0.228 | -0.079 | -0.199 | 0.108 | 14 | 0 | 1 |
| 50/50 EN + GCN real − Rotated ElasticNet | -0.106 | 0.175 | -0.101 | -0.105 | -0.112 | -0.106 | 0.006 | 11 | 0 | 4 |
| 50/50 EN + GCN rewired − Rotated ElasticNet | -0.130 | 0.117 | -0.130 | -0.181 | -0.079 | -0.130 | 0.051 | 13 | 0 | 2 |
| 50/50 EN + GCN Erdős–Rényi − Rotated ElasticNet | -0.072 | 0.144 | -0.045 | -0.141 | -0.029 | -0.072 | 0.061 | 12 | 0 | 3 |
| 50/50 EN + GCN empty − Rotated ElasticNet | -0.073 | 0.197 | -0.149 | -0.025 | -0.046 | -0.073 | 0.066 | 13 | 0 | 2 |

#### Each other standalone arm minus the matched rotated MLP

| Arm − reference | Mean 15 | SD 15 | Seed 0 | Seed 1 | Seed 2 | Mean seeds | SD seeds | Lower | Equal | Higher |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Rotated ElasticNet − Rotated MLP | +0.240 | 0.300 | +0.496 | +0.159 | +0.066 | +0.240 | 0.226 | 3 | 0 | 12 |
| Rotated Ridge − Rotated MLP | +0.272 | 0.287 | +0.332 | +0.165 | +0.319 | +0.272 | 0.093 | 2 | 0 | 13 |
| Rotated GCN real − Rotated MLP | +0.185 | 0.342 | +0.382 | +0.142 | +0.030 | +0.185 | 0.180 | 5 | 0 | 10 |
| Rotated GCN rewired − Rotated MLP | +0.113 | 0.267 | +0.308 | -0.040 | +0.072 | +0.113 | 0.178 | 4 | 0 | 11 |
| Rotated GCN Erdős–Rényi − Rotated MLP | +0.212 | 0.406 | +0.498 | +0.036 | +0.102 | +0.212 | 0.250 | 4 | 0 | 11 |
| Rotated GCN empty − Rotated MLP | +0.234 | 0.308 | +0.302 | +0.307 | +0.092 | +0.234 | 0.123 | 2 | 0 | 13 |

#### Each other fixed 50/50 blend minus the matched ElasticNet–MLP blend

| Arm − reference | Mean 15 | SD 15 | Seed 0 | Seed 1 | Seed 2 | Mean seeds | SD seeds | Lower | Equal | Higher |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 50/50 EN + Ridge − 50/50 EN + MLP | +0.169 | 0.169 | +0.157 | +0.193 | +0.158 | +0.169 | 0.020 | 2 | 0 | 13 |
| 50/50 EN + GCN real − 50/50 EN + MLP | +0.093 | 0.193 | +0.189 | +0.123 | -0.033 | +0.093 | 0.114 | 6 | 0 | 9 |
| 50/50 EN + GCN rewired − 50/50 EN + MLP | +0.069 | 0.116 | +0.159 | +0.047 | +0.001 | +0.069 | 0.082 | 3 | 0 | 12 |
| 50/50 EN + GCN Erdős–Rényi − 50/50 EN + MLP | +0.128 | 0.181 | +0.245 | +0.087 | +0.050 | +0.128 | 0.104 | 4 | 0 | 11 |
| 50/50 EN + GCN empty − 50/50 EN + MLP | +0.126 | 0.207 | +0.141 | +0.203 | +0.034 | +0.126 | 0.086 | 5 | 0 | 10 |

#### Within-GCN real graph minus each topology control

| Arm − reference | Mean 15 | SD 15 | Seed 0 | Seed 1 | Seed 2 | Mean seeds | SD seeds | Lower | Equal | Higher |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Rotated GCN real − Rotated GCN rewired | +0.071 | 0.328 | +0.073 | +0.182 | -0.042 | +0.071 | 0.112 | 7 | 0 | 8 |
| Rotated GCN real − Rotated GCN Erdős–Rényi | -0.028 | 0.383 | -0.116 | +0.106 | -0.072 | -0.028 | 0.118 | 9 | 0 | 6 |
| Rotated GCN real − Rotated GCN empty | -0.049 | 0.273 | +0.079 | -0.165 | -0.062 | -0.049 | 0.123 | 7 | 0 | 8 |
| 50/50 EN + GCN real − 50/50 EN + GCN rewired | +0.024 | 0.141 | +0.029 | +0.076 | -0.033 | +0.024 | 0.055 | 7 | 0 | 8 |
| 50/50 EN + GCN real − 50/50 EN + GCN Erdős–Rényi | -0.035 | 0.179 | -0.057 | +0.036 | -0.083 | -0.035 | 0.063 | 10 | 0 | 5 |
| 50/50 EN + GCN real − 50/50 EN + GCN empty | -0.033 | 0.124 | +0.048 | -0.080 | -0.066 | -0.033 | 0.070 | 8 | 0 | 7 |

## Mean of within-unit sample-pooled MAEs

### All 13 ensemble arms

| Arm | Mean 15 | SD 15 | Seed 0 | Seed 1 | Seed 2 | Mean seeds | SD seeds |
|---|---:|---:|---:|---:|---:|---:|---:|
| Rotated ElasticNet | 2.938 | 0.675 | 3.245 | 2.567 | 3.002 | 2.938 | 0.343 |
| Rotated Ridge | 2.988 | 0.676 | 3.158 | 2.654 | 3.151 | 2.988 | 0.289 |
| Rotated MLP | 2.717 | 0.623 | 2.810 | 2.410 | 2.932 | 2.717 | 0.273 |
| Rotated GCN real | 2.891 | 0.540 | 3.062 | 2.631 | 2.978 | 2.891 | 0.229 |
| Rotated GCN rewired | 2.853 | 0.663 | 3.130 | 2.434 | 2.995 | 2.853 | 0.369 |
| Rotated GCN Erdős–Rényi | 2.817 | 0.675 | 3.000 | 2.478 | 2.972 | 2.817 | 0.294 |
| Rotated GCN empty | 2.925 | 0.592 | 3.064 | 2.709 | 3.002 | 2.925 | 0.190 |
| 50/50 EN + Ridge | 2.915 | 0.663 | 3.153 | 2.571 | 3.022 | 2.915 | 0.305 |
| 50/50 EN + MLP | 2.745 | 0.672 | 2.983 | 2.336 | 2.917 | 2.745 | 0.356 |
| 50/50 EN + GCN real | 2.831 | 0.618 | 3.106 | 2.493 | 2.894 | 2.831 | 0.311 |
| 50/50 EN + GCN rewired | 2.825 | 0.688 | 3.156 | 2.394 | 2.924 | 2.825 | 0.391 |
| 50/50 EN + GCN Erdős–Rényi | 2.818 | 0.675 | 3.078 | 2.434 | 2.943 | 2.818 | 0.340 |
| 50/50 EN + GCN empty | 2.862 | 0.592 | 3.091 | 2.559 | 2.938 | 2.862 | 0.274 |

### All 29 fixed directed contrasts

Each delta is arm minus reference: a negative value favors the arm. Lower/equal/higher counts use the unrounded-for-display, six-decimal exported unit MAEs. They are descriptive counts across correlated units.

#### Each remaining arm minus rotated ElasticNet

| Arm − reference | Mean 15 | SD 15 | Seed 0 | Seed 1 | Seed 2 | Mean seeds | SD seeds | Lower | Equal | Higher |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Rotated Ridge − Rotated ElasticNet | +0.050 | 0.214 | -0.087 | +0.087 | +0.149 | +0.050 | 0.122 | 6 | 0 | 9 |
| Rotated MLP − Rotated ElasticNet | -0.221 | 0.240 | -0.435 | -0.158 | -0.070 | -0.221 | 0.190 | 11 | 0 | 4 |
| Rotated GCN real − Rotated ElasticNet | -0.047 | 0.297 | -0.183 | +0.064 | -0.023 | -0.047 | 0.125 | 10 | 0 | 5 |
| Rotated GCN rewired − Rotated ElasticNet | -0.085 | 0.147 | -0.115 | -0.133 | -0.007 | -0.085 | 0.068 | 11 | 0 | 4 |
| Rotated GCN Erdős–Rényi − Rotated ElasticNet | -0.121 | 0.211 | -0.245 | -0.089 | -0.029 | -0.121 | 0.111 | 13 | 0 | 2 |
| Rotated GCN empty − Rotated ElasticNet | -0.013 | 0.394 | -0.181 | +0.142 | +0.000 | -0.013 | 0.162 | 9 | 0 | 6 |
| 50/50 EN + Ridge − Rotated ElasticNet | -0.023 | 0.110 | -0.092 | +0.004 | +0.020 | -0.023 | 0.061 | 9 | 0 | 6 |
| 50/50 EN + MLP − Rotated ElasticNet | -0.192 | 0.127 | -0.262 | -0.231 | -0.085 | -0.192 | 0.094 | 14 | 0 | 1 |
| 50/50 EN + GCN real − Rotated ElasticNet | -0.107 | 0.142 | -0.139 | -0.074 | -0.108 | -0.107 | 0.033 | 13 | 0 | 2 |
| 50/50 EN + GCN rewired − Rotated ElasticNet | -0.113 | 0.077 | -0.089 | -0.173 | -0.077 | -0.113 | 0.053 | 14 | 0 | 1 |
| 50/50 EN + GCN Erdős–Rényi − Rotated ElasticNet | -0.120 | 0.106 | -0.167 | -0.134 | -0.059 | -0.120 | 0.055 | 14 | 0 | 1 |
| 50/50 EN + GCN empty − Rotated ElasticNet | -0.076 | 0.184 | -0.154 | -0.009 | -0.064 | -0.076 | 0.074 | 11 | 0 | 4 |

#### Each other standalone arm minus the matched rotated MLP

| Arm − reference | Mean 15 | SD 15 | Seed 0 | Seed 1 | Seed 2 | Mean seeds | SD seeds | Lower | Equal | Higher |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Rotated ElasticNet − Rotated MLP | +0.221 | 0.240 | +0.435 | +0.158 | +0.070 | +0.221 | 0.190 | 4 | 0 | 11 |
| Rotated Ridge − Rotated MLP | +0.271 | 0.264 | +0.348 | +0.244 | +0.219 | +0.271 | 0.068 | 2 | 0 | 13 |
| Rotated GCN real − Rotated MLP | +0.173 | 0.272 | +0.252 | +0.221 | +0.047 | +0.173 | 0.111 | 3 | 0 | 12 |
| Rotated GCN rewired − Rotated MLP | +0.136 | 0.292 | +0.319 | +0.024 | +0.063 | +0.136 | 0.160 | 4 | 0 | 11 |
| Rotated GCN Erdős–Rényi − Rotated MLP | +0.100 | 0.242 | +0.190 | +0.068 | +0.041 | +0.100 | 0.079 | 5 | 0 | 10 |
| Rotated GCN empty − Rotated MLP | +0.208 | 0.347 | +0.254 | +0.299 | +0.070 | +0.208 | 0.121 | 3 | 0 | 12 |

#### Each other fixed 50/50 blend minus the matched ElasticNet–MLP blend

| Arm − reference | Mean 15 | SD 15 | Seed 0 | Seed 1 | Seed 2 | Mean seeds | SD seeds | Lower | Equal | Higher |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 50/50 EN + Ridge − 50/50 EN + MLP | +0.170 | 0.176 | +0.170 | +0.235 | +0.105 | +0.170 | 0.065 | 3 | 0 | 12 |
| 50/50 EN + GCN real − 50/50 EN + MLP | +0.085 | 0.168 | +0.122 | +0.157 | -0.023 | +0.085 | 0.095 | 3 | 0 | 12 |
| 50/50 EN + GCN rewired − 50/50 EN + MLP | +0.079 | 0.118 | +0.173 | +0.057 | +0.008 | +0.079 | 0.085 | 3 | 0 | 12 |
| 50/50 EN + GCN Erdős–Rényi − 50/50 EN + MLP | +0.073 | 0.103 | +0.095 | +0.097 | +0.026 | +0.073 | 0.040 | 4 | 0 | 11 |
| 50/50 EN + GCN empty − 50/50 EN + MLP | +0.117 | 0.219 | +0.107 | +0.222 | +0.021 | +0.117 | 0.101 | 4 | 0 | 11 |

#### Within-GCN real graph minus each topology control

| Arm − reference | Mean 15 | SD 15 | Seed 0 | Seed 1 | Seed 2 | Mean seeds | SD seeds | Lower | Equal | Higher |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Rotated GCN real − Rotated GCN rewired | +0.038 | 0.296 | -0.067 | +0.197 | -0.016 | +0.038 | 0.140 | 6 | 0 | 9 |
| Rotated GCN real − Rotated GCN Erdős–Rényi | +0.074 | 0.341 | +0.062 | +0.153 | +0.006 | +0.074 | 0.074 | 8 | 0 | 7 |
| Rotated GCN real − Rotated GCN empty | -0.034 | 0.179 | -0.002 | -0.078 | -0.023 | -0.034 | 0.039 | 9 | 0 | 6 |
| 50/50 EN + GCN real − 50/50 EN + GCN rewired | +0.006 | 0.143 | -0.051 | +0.099 | -0.031 | +0.006 | 0.081 | 7 | 0 | 8 |
| 50/50 EN + GCN real − 50/50 EN + GCN Erdős–Rényi | +0.013 | 0.184 | +0.028 | +0.060 | -0.049 | +0.013 | 0.056 | 10 | 0 | 5 |
| 50/50 EN + GCN real − 50/50 EN + GCN empty | -0.032 | 0.084 | +0.015 | -0.066 | -0.044 | -0.032 | 0.042 | 11 | 0 | 4 |

## Exact numeric provenance

The externally supplied complete-report receipt is `/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/rotations_verified_ac_20261208/report_receipt.json` with SHA-256 `de81efb7d49659af8781357f9d8fb515d42c26bc51ff3cf478919ebcba84a80a`. Every report output hash was checked before reading either summary CSV. The cell ledger records exact source strings, source hashes, record keys, and displayed values.

Cell ledger: `/home/anna_intercellular_ai/DBDS/agent_exchange/reviews/rotation_final_reporting_20261208/fulltables_numeric_provenance.json`.
