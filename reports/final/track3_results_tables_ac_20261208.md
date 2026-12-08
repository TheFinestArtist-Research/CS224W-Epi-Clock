# Track 3: complete descriptive tables

All scoring summaries use the same 15 predefined inner development units: three fold seeds × five folds. Each unit excludes its designated outer-test fold. Results concern overlapping development cohorts, not new outer-test predictions. The mean is the equal average of unit MAEs; unit SD is the sample SD of those 15 values. Each seed mean averages its five units; seed-mean SD is the sample SD of the three seed means. Both SDs are descriptive, not confidence intervals. All methods and contrasts remain in their fixed inventory order.

Neural checkpoints and four-configuration choices use validation cohort-mean MAE of three-repetition ensembles. The historical MLP has pooled-validation checkpoint selection and one repetition; it remains separate. Linear tuning budgets differ. Blend weights multiply the component in Horvath transformed-age space before inversion; a zero weight is the in-run ElasticNet prediction.

## Within-unit cohort-mean age MAE

All values are years. The second scale is a mean of within-unit pooled MAEs, not a global pooled-sample estimate.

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

### Every fixed paired contrast

Difference = arm MAE − reference MAE, so negative favors the arm. Win/tie/loss counts compare exported values exactly; 15 overlapping units do not form independent replications.

| Arm − reference | Mean difference ± unit SD | Seed 0 mean | Seed 1 mean | Seed 2 mean | Seed-mean SD | Win/tie/loss |
|---|---:|---:|---:|---:|---:|---:|
| Ridge − In-run ElasticNet | -0.010 ± 0.373 | -0.116 | -0.075 | +0.159 | 0.149 | 9/0/6 |
| Historical pooled-selector MLP (one repetition) − In-run ElasticNet | -0.124 ± 0.519 | -0.429 | +0.080 | -0.024 | 0.269 | 9/0/6 |
| Tuned support MLP − In-run ElasticNet | -0.210 ± 0.323 | -0.348 | -0.126 | -0.157 | 0.120 | 12/0/3 |
| Real support GCN − In-run ElasticNet | -0.006 ± 0.559 | -0.241 | +0.133 | +0.090 | 0.205 | 7/0/8 |
| Rewired support GCN − In-run ElasticNet | +0.054 ± 0.785 | -0.386 | +0.092 | +0.456 | 0.422 | 9/0/6 |
| ER support GCN − In-run ElasticNet | +0.023 ± 0.492 | -0.153 | +0.116 | +0.108 | 0.153 | 7/0/8 |
| Empty-edge support GCN − In-run ElasticNet | +0.322 ± 1.028 | -0.371 | +0.609 | +0.729 | 0.603 | 6/0/9 |
| Real support GCN − Rewired support GCN | -0.060 ± 0.745 | +0.145 | +0.041 | -0.366 | 0.270 | 6/0/9 |
| Real support GCN − ER support GCN | -0.030 ± 0.526 | -0.088 | +0.017 | -0.018 | 0.053 | 9/0/6 |
| Real support GCN − Empty-edge support GCN | -0.328 ± 0.924 | +0.130 | -0.476 | -0.639 | 0.405 | 9/0/6 |
| Real support GCN − Tuned support MLP | +0.204 ± 0.320 | +0.107 | +0.259 | +0.246 | 0.085 | 4/0/11 |
| Validation-weight EN + Ridge − In-run ElasticNet | -0.028 ± 0.150 | -0.072 | -0.089 | +0.076 | 0.091 | 9/1/5 |
| Validation-weight EN + Ridge − Validation-weight EN + Tuned support MLP | +0.233 ± 0.222 | +0.279 | +0.155 | +0.266 | 0.068 | 2/0/13 |
| Validation-weight EN + Tuned support MLP − In-run ElasticNet | -0.262 ± 0.235 | -0.352 | -0.243 | -0.190 | 0.082 | 13/0/2 |
| Validation-weight EN + Real support GCN − In-run ElasticNet | -0.134 ± 0.386 | -0.333 | -0.066 | -0.004 | 0.175 | 10/0/5 |
| Validation-weight EN + Real support GCN − Validation-weight EN + Tuned support MLP | +0.128 ± 0.215 | +0.018 | +0.178 | +0.187 | 0.095 | 3/0/12 |
| Validation-weight EN + Rewired support GCN − In-run ElasticNet | -0.057 ± 0.743 | -0.386 | -0.197 | +0.412 | 0.417 | 10/0/5 |
| Validation-weight EN + Rewired support GCN − Validation-weight EN + Tuned support MLP | +0.205 ± 0.683 | -0.035 | +0.047 | +0.602 | 0.346 | 6/0/9 |
| Validation-weight EN + ER support GCN − In-run ElasticNet | -0.109 ± 0.415 | -0.176 | -0.169 | +0.018 | 0.110 | 8/0/7 |
| Validation-weight EN + ER support GCN − Validation-weight EN + Tuned support MLP | +0.153 ± 0.351 | +0.176 | +0.075 | +0.208 | 0.070 | 6/0/9 |
| Validation-weight EN + Empty-edge support GCN − In-run ElasticNet | +0.098 ± 0.933 | -0.392 | +0.074 | +0.613 | 0.503 | 8/0/7 |
| Validation-weight EN + Empty-edge support GCN − Validation-weight EN + Tuned support MLP | +0.360 ± 0.874 | -0.041 | +0.318 | +0.803 | 0.424 | 5/0/10 |
| Validation-weight EN + Real support GCN − Validation-weight EN + Rewired support GCN | -0.077 ± 0.642 | +0.053 | +0.131 | -0.415 | 0.295 | 8/0/7 |
| Validation-weight EN + Real support GCN − Validation-weight EN + ER support GCN | -0.025 ± 0.344 | -0.157 | +0.103 | -0.022 | 0.130 | 9/0/6 |
| Validation-weight EN + Real support GCN − Validation-weight EN + Empty-edge support GCN | -0.232 ± 0.833 | +0.059 | -0.140 | -0.617 | 0.347 | 6/0/9 |
| 50/50 EN + Ridge − In-run ElasticNet | -0.083 ± 0.226 | -0.124 | -0.117 | -0.009 | 0.064 | 9/0/6 |
| 50/50 EN + Ridge − 50/50 EN + Tuned support MLP | +0.149 ± 0.244 | +0.141 | +0.120 | +0.186 | 0.034 | 4/0/11 |
| 50/50 EN + Tuned support MLP − In-run ElasticNet | -0.232 ± 0.170 | -0.265 | -0.237 | -0.196 | 0.035 | 13/0/2 |
| 50/50 EN + Real support GCN − In-run ElasticNet | -0.148 ± 0.326 | -0.248 | -0.136 | -0.062 | 0.094 | 12/0/3 |
| 50/50 EN + Real support GCN − 50/50 EN + Tuned support MLP | +0.084 ± 0.207 | +0.017 | +0.101 | +0.134 | 0.061 | 3/0/12 |
| 50/50 EN + Rewired support GCN − In-run ElasticNet | -0.147 ± 0.332 | -0.318 | -0.113 | -0.010 | 0.157 | 11/0/4 |
| 50/50 EN + Rewired support GCN − 50/50 EN + Tuned support MLP | +0.085 ± 0.290 | -0.054 | +0.124 | +0.185 | 0.124 | 4/0/11 |
| 50/50 EN + ER support GCN − In-run ElasticNet | -0.137 ± 0.324 | -0.192 | -0.142 | -0.077 | 0.058 | 10/0/5 |
| 50/50 EN + ER support GCN − 50/50 EN + Tuned support MLP | +0.095 ± 0.277 | +0.072 | +0.095 | +0.119 | 0.023 | 6/0/9 |
| 50/50 EN + Empty-edge support GCN − In-run ElasticNet | +0.005 ± 0.488 | -0.323 | +0.161 | +0.178 | 0.285 | 8/0/7 |
| 50/50 EN + Empty-edge support GCN − 50/50 EN + Tuned support MLP | +0.238 ± 0.460 | -0.059 | +0.398 | +0.374 | 0.257 | 4/0/11 |
| 50/50 EN + Real support GCN − 50/50 EN + Rewired support GCN | -0.001 ± 0.231 | +0.070 | -0.023 | -0.051 | 0.064 | 7/0/8 |
| 50/50 EN + Real support GCN − 50/50 EN + ER support GCN | -0.011 ± 0.248 | -0.056 | +0.006 | +0.015 | 0.039 | 9/0/6 |
| 50/50 EN + Real support GCN − 50/50 EN + Empty-edge support GCN | -0.153 ± 0.394 | +0.076 | -0.297 | -0.240 | 0.201 | 9/0/6 |
| Validation-weight EN + Ridge − 50/50 EN + Ridge | +0.055 ± 0.123 | +0.052 | +0.028 | +0.085 | 0.029 | 6/1/8 |
| Validation-weight EN + Tuned support MLP − 50/50 EN + Tuned support MLP | -0.029 ± 0.095 | -0.087 | -0.006 | +0.006 | 0.050 | 6/4/5 |
| Validation-weight EN + Real support GCN − 50/50 EN + Real support GCN | +0.014 ± 0.096 | -0.085 | +0.070 | +0.058 | 0.086 | 3/1/11 |
| Validation-weight EN + Rewired support GCN − 50/50 EN + Rewired support GCN | +0.090 ± 0.528 | -0.068 | -0.084 | +0.422 | 0.288 | 7/2/6 |
| Validation-weight EN + ER support GCN − 50/50 EN + ER support GCN | +0.028 ± 0.147 | +0.016 | -0.027 | +0.095 | 0.062 | 7/1/7 |
| Validation-weight EN + Empty-edge support GCN − 50/50 EN + Empty-edge support GCN | +0.093 ± 0.535 | -0.069 | -0.087 | +0.435 | 0.296 | 8/1/6 |

## Within-unit pooled age MAE

All values are years. The second scale is a mean of within-unit pooled MAEs, not a global pooled-sample estimate.

### Selected standalone clocks

| Method | Mean ± unit SD | Seed 0 mean | Seed 1 mean | Seed 2 mean | Seed-mean SD |
|---|---:|---:|---:|---:|---:|
| In-run ElasticNet | 3.250 ± 0.696 | 3.496 | 2.978 | 3.277 | 0.260 |
| Ridge | 3.265 ± 0.684 | 3.446 | 2.973 | 3.377 | 0.256 |
| Tuned support MLP | 3.129 ± 0.666 | 3.154 | 3.006 | 3.225 | 0.112 |
| Real support GCN | 3.298 ± 0.839 | 3.284 | 3.222 | 3.388 | 0.084 |
| Rewired support GCN | 3.332 ± 0.841 | 3.161 | 3.022 | 3.814 | 0.423 |
| ER support GCN | 3.209 ± 0.698 | 3.304 | 2.954 | 3.369 | 0.224 |
| Empty-edge support GCN | 3.529 ± 0.862 | 3.250 | 3.348 | 3.989 | 0.401 |

### Separate historical reference

| Method | Mean ± unit SD | Seed 0 mean | Seed 1 mean | Seed 2 mean | Seed-mean SD |
|---|---:|---:|---:|---:|---:|
| Historical pooled-selector MLP (one repetition) | 3.215 ± 0.652 | 3.303 | 2.983 | 3.359 | 0.203 |

### Validation-selected component weights

| Method | Mean ± unit SD | Seed 0 mean | Seed 1 mean | Seed 2 mean | Seed-mean SD |
|---|---:|---:|---:|---:|---:|
| Validation-weight EN + Ridge | 3.226 ± 0.683 | 3.450 | 2.926 | 3.302 | 0.270 |
| Validation-weight EN + Tuned support MLP | 3.025 ± 0.670 | 3.156 | 2.736 | 3.182 | 0.251 |
| Validation-weight EN + Real support GCN | 3.149 ± 0.675 | 3.207 | 2.953 | 3.288 | 0.175 |
| Validation-weight EN + Rewired support GCN | 3.228 ± 0.827 | 3.165 | 2.756 | 3.765 | 0.508 |
| Validation-weight EN + ER support GCN | 3.118 ± 0.709 | 3.275 | 2.775 | 3.306 | 0.298 |
| Validation-weight EN + Empty-edge support GCN | 3.363 ± 0.874 | 3.231 | 2.984 | 3.873 | 0.459 |

### Fixed 50/50 blends

| Method | Mean ± unit SD | Seed 0 mean | Seed 1 mean | Seed 2 mean | Seed-mean SD |
|---|---:|---:|---:|---:|---:|
| 50/50 EN + Ridge | 3.180 ± 0.677 | 3.406 | 2.896 | 3.239 | 0.260 |
| 50/50 EN + Tuned support MLP | 3.035 ± 0.680 | 3.227 | 2.743 | 3.134 | 0.257 |
| 50/50 EN + Real support GCN | 3.093 ± 0.700 | 3.239 | 2.826 | 3.214 | 0.232 |
| 50/50 EN + Rewired support GCN | 3.117 ± 0.681 | 3.197 | 2.845 | 3.309 | 0.242 |
| 50/50 EN + ER support GCN | 3.069 ± 0.710 | 3.255 | 2.753 | 3.198 | 0.275 |
| 50/50 EN + Empty-edge support GCN | 3.224 ± 0.603 | 3.211 | 3.032 | 3.431 | 0.200 |

### Every fixed paired contrast

Difference = arm MAE − reference MAE, so negative favors the arm. Win/tie/loss counts compare exported values exactly; 15 overlapping units do not form independent replications.

| Arm − reference | Mean difference ± unit SD | Seed 0 mean | Seed 1 mean | Seed 2 mean | Seed-mean SD | Win/tie/loss |
|---|---:|---:|---:|---:|---:|---:|
| Ridge − In-run ElasticNet | +0.015 ± 0.364 | -0.050 | -0.005 | +0.100 | 0.077 | 5/0/10 |
| Historical pooled-selector MLP (one repetition) − In-run ElasticNet | -0.035 ± 0.476 | -0.193 | +0.005 | +0.082 | 0.142 | 6/0/9 |
| Tuned support MLP − In-run ElasticNet | -0.121 ± 0.506 | -0.342 | +0.029 | -0.051 | 0.195 | 8/0/7 |
| Real support GCN − In-run ElasticNet | +0.048 ± 0.678 | -0.213 | +0.245 | +0.112 | 0.235 | 7/0/8 |
| Rewired support GCN − In-run ElasticNet | +0.082 ± 0.777 | -0.335 | +0.044 | +0.537 | 0.438 | 7/0/8 |
| ER support GCN − In-run ElasticNet | -0.041 ± 0.437 | -0.192 | -0.024 | +0.092 | 0.143 | 7/0/8 |
| Empty-edge support GCN − In-run ElasticNet | +0.279 ± 0.941 | -0.246 | +0.371 | +0.712 | 0.486 | 7/0/8 |
| Real support GCN − Rewired support GCN | -0.034 ± 0.896 | +0.123 | +0.201 | -0.426 | 0.341 | 7/0/8 |
| Real support GCN − ER support GCN | +0.089 ± 0.517 | -0.021 | +0.269 | +0.019 | 0.157 | 8/0/7 |
| Real support GCN − Empty-edge support GCN | -0.231 ± 1.069 | +0.034 | -0.126 | -0.600 | 0.330 | 8/0/7 |
| Real support GCN − Tuned support MLP | +0.169 ± 0.304 | +0.130 | +0.216 | +0.163 | 0.044 | 5/0/10 |
| Validation-weight EN + Ridge − In-run ElasticNet | -0.024 ± 0.145 | -0.046 | -0.052 | +0.026 | 0.043 | 10/1/4 |
| Validation-weight EN + Ridge − Validation-weight EN + Tuned support MLP | +0.201 ± 0.288 | +0.293 | +0.190 | +0.120 | 0.087 | 4/0/11 |
| Validation-weight EN + Tuned support MLP − In-run ElasticNet | -0.225 ± 0.285 | -0.340 | -0.242 | -0.094 | 0.124 | 11/0/4 |
| Validation-weight EN + Real support GCN − In-run ElasticNet | -0.101 ± 0.373 | -0.289 | -0.025 | +0.011 | 0.164 | 10/0/5 |
| Validation-weight EN + Real support GCN − Validation-weight EN + Tuned support MLP | +0.125 ± 0.238 | +0.051 | +0.217 | +0.105 | 0.085 | 4/0/11 |
| Validation-weight EN + Rewired support GCN − In-run ElasticNet | -0.022 ± 0.739 | -0.331 | -0.222 | +0.488 | 0.445 | 10/0/5 |
| Validation-weight EN + Rewired support GCN − Validation-weight EN + Tuned support MLP | +0.204 ± 0.709 | +0.009 | +0.020 | +0.582 | 0.328 | 6/0/9 |
| Validation-weight EN + ER support GCN − In-run ElasticNet | -0.132 ± 0.375 | -0.221 | -0.203 | +0.029 | 0.139 | 9/0/6 |
| Validation-weight EN + ER support GCN − Validation-weight EN + Tuned support MLP | +0.094 ± 0.306 | +0.119 | +0.039 | +0.123 | 0.047 | 5/0/10 |
| Validation-weight EN + Empty-edge support GCN − In-run ElasticNet | +0.112 ± 0.895 | -0.266 | +0.006 | +0.596 | 0.441 | 8/0/7 |
| Validation-weight EN + Empty-edge support GCN − Validation-weight EN + Tuned support MLP | +0.338 ± 0.894 | +0.074 | +0.249 | +0.691 | 0.318 | 5/0/10 |
| Validation-weight EN + Real support GCN − Validation-weight EN + Rewired support GCN | -0.079 ± 0.665 | +0.042 | +0.198 | -0.477 | 0.353 | 6/0/9 |
| Validation-weight EN + Real support GCN − Validation-weight EN + ER support GCN | +0.031 ± 0.261 | -0.068 | +0.178 | -0.018 | 0.130 | 8/0/7 |
| Validation-weight EN + Real support GCN − Validation-weight EN + Empty-edge support GCN | -0.213 ± 0.858 | -0.023 | -0.031 | -0.585 | 0.322 | 7/0/8 |
| 50/50 EN + Ridge − In-run ElasticNet | -0.070 ± 0.220 | -0.090 | -0.082 | -0.038 | 0.028 | 10/0/5 |
| 50/50 EN + Ridge − 50/50 EN + Tuned support MLP | +0.146 ± 0.312 | +0.180 | +0.153 | +0.105 | 0.038 | 5/0/10 |
| 50/50 EN + Tuned support MLP − In-run ElasticNet | -0.216 ± 0.239 | -0.270 | -0.235 | -0.143 | 0.066 | 13/0/2 |
| 50/50 EN + Real support GCN − In-run ElasticNet | -0.157 ± 0.319 | -0.257 | -0.152 | -0.062 | 0.097 | 12/0/3 |
| 50/50 EN + Real support GCN − 50/50 EN + Tuned support MLP | +0.059 ± 0.177 | +0.013 | +0.083 | +0.080 | 0.040 | 4/0/11 |
| 50/50 EN + Rewired support GCN − In-run ElasticNet | -0.133 ± 0.329 | -0.299 | -0.133 | +0.032 | 0.166 | 10/0/5 |
| 50/50 EN + Rewired support GCN − 50/50 EN + Tuned support MLP | +0.082 ± 0.337 | -0.029 | +0.102 | +0.175 | 0.103 | 6/0/9 |
| 50/50 EN + ER support GCN − In-run ElasticNet | -0.181 ± 0.287 | -0.241 | -0.224 | -0.078 | 0.090 | 10/0/5 |
| 50/50 EN + ER support GCN − 50/50 EN + Tuned support MLP | +0.034 ± 0.229 | +0.028 | +0.010 | +0.064 | 0.027 | 5/0/10 |
| 50/50 EN + Empty-edge support GCN − In-run ElasticNet | -0.026 ± 0.441 | -0.285 | +0.054 | +0.154 | 0.230 | 8/0/7 |
| 50/50 EN + Empty-edge support GCN − 50/50 EN + Tuned support MLP | +0.190 ± 0.479 | -0.016 | +0.289 | +0.297 | 0.178 | 7/0/8 |
| 50/50 EN + Real support GCN − 50/50 EN + Rewired support GCN | -0.024 ± 0.289 | +0.042 | -0.018 | -0.095 | 0.069 | 9/0/6 |
| 50/50 EN + Real support GCN − 50/50 EN + ER support GCN | +0.024 ± 0.180 | -0.015 | +0.073 | +0.016 | 0.045 | 8/0/7 |
| 50/50 EN + Real support GCN − 50/50 EN + Empty-edge support GCN | -0.131 ± 0.433 | +0.029 | -0.206 | -0.216 | 0.138 | 6/0/9 |
| Validation-weight EN + Ridge − 50/50 EN + Ridge | +0.046 ± 0.104 | +0.043 | +0.030 | +0.064 | 0.017 | 5/1/9 |
| Validation-weight EN + Tuned support MLP − 50/50 EN + Tuned support MLP | -0.010 ± 0.092 | -0.070 | -0.007 | +0.048 | 0.059 | 7/4/4 |
| Validation-weight EN + Real support GCN − 50/50 EN + Real support GCN | +0.056 ± 0.123 | -0.032 | +0.127 | +0.074 | 0.081 | 3/1/11 |
| Validation-weight EN + Rewired support GCN − 50/50 EN + Rewired support GCN | +0.112 ± 0.523 | -0.032 | -0.089 | +0.456 | 0.300 | 6/2/7 |
| Validation-weight EN + ER support GCN − 50/50 EN + ER support GCN | +0.050 ± 0.127 | +0.020 | +0.021 | +0.107 | 0.050 | 5/1/9 |
| Validation-weight EN + Empty-edge support GCN − 50/50 EN + Empty-edge support GCN | +0.138 ± 0.515 | +0.020 | -0.048 | +0.442 | 0.266 | 7/1/7 |

## Blend-weight metadata

All 180 unit/component/mode records remain in [blend_metadata_units.csv](track3_verified_ac_20261208/paired/blend_metadata_units.csv). Weights and zero flags are validated source metadata; this is not an independent check that the selected weight is optimal. The original metadata files retain their pre-audit correlation-status labels. The separate successful correlation audit verifies the finite correlations below.

| Mode | Component | Mean weight ± unit SD | Seed 0 mean | Seed 1 mean | Seed 2 mean | Seed-mean SD | Zero weights / 15 | Defined / undefined correlations |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| val_selected | Ridge | 0.320 ± 0.190 | 0.280 | 0.300 | 0.380 | 0.053 | 1/15 | 15/0 |
| val_selected | Tuned support MLP | 0.720 ± 0.208 | 0.680 | 0.580 | 0.900 | 0.164 | 0/15 | 15/0 |
| val_selected | Real support GCN | 0.673 ± 0.263 | 0.660 | 0.560 | 0.800 | 0.121 | 0/15 | 15/0 |
| val_selected | Rewired support GCN | 0.667 ± 0.287 | 0.640 | 0.460 | 0.900 | 0.221 | 0/15 | 15/0 |
| val_selected | ER support GCN | 0.680 ± 0.278 | 0.680 | 0.500 | 0.860 | 0.180 | 0/15 | 15/0 |
| val_selected | Empty-edge support GCN | 0.620 ± 0.273 | 0.560 | 0.520 | 0.780 | 0.140 | 0/15 | 15/0 |
| fixed_50_50 | Ridge | 0.500 ± 0.000 | 0.500 | 0.500 | 0.500 | 0.000 | 0/15 | 15/0 |
| fixed_50_50 | Tuned support MLP | 0.500 ± 0.000 | 0.500 | 0.500 | 0.500 | 0.000 | 0/15 | 15/0 |
| fixed_50_50 | Real support GCN | 0.500 ± 0.000 | 0.500 | 0.500 | 0.500 | 0.000 | 0/15 | 15/0 |
| fixed_50_50 | Rewired support GCN | 0.500 ± 0.000 | 0.500 | 0.500 | 0.500 | 0.000 | 0/15 | 15/0 |
| fixed_50_50 | ER support GCN | 0.500 ± 0.000 | 0.500 | 0.500 | 0.500 | 0.000 | 0/15 | 15/0 |
| fixed_50_50 | Empty-edge support GCN | 0.500 ± 0.000 | 0.500 | 0.500 | 0.500 | 0.000 | 0/15 | 15/0 |

## Independently replayed validation-error correlations

The independent audit recomputed Pearson and average-rank Spearman correlations of validation residuals (predicted years − age) between in-run ElasticNet and each selected standalone component. There are 90 distinct unit/component pairs and 180 coefficients. Both blend-mode copies were checked, giving 360 comparisons. The table shows each coefficient once, with no across-unit hypothesis test or confidence interval. These are validation residuals, not correlations on the scoring rows; their values do not alone establish useful complementarity.

| Fold seed | Fold | Component | Validation samples | Pearson | Spearman |
|---:|---:|---|---:|---:|---:|
| 0 | 0 | Ridge | 1027 | 0.9546 | 0.9258 |
| 0 | 0 | Tuned support MLP | 1027 | 0.9467 | 0.9068 |
| 0 | 0 | Real support GCN | 1027 | 0.9419 | 0.9119 |
| 0 | 0 | Rewired support GCN | 1027 | 0.9272 | 0.8832 |
| 0 | 0 | ER support GCN | 1027 | 0.9428 | 0.9030 |
| 0 | 0 | Empty-edge support GCN | 1027 | 0.9285 | 0.8834 |
| 0 | 1 | Ridge | 1209 | 0.9173 | 0.8541 |
| 0 | 1 | Tuned support MLP | 1209 | 0.9252 | 0.8455 |
| 0 | 1 | Real support GCN | 1209 | 0.9347 | 0.8564 |
| 0 | 1 | Rewired support GCN | 1209 | 0.9285 | 0.8599 |
| 0 | 1 | ER support GCN | 1209 | 0.9323 | 0.8709 |
| 0 | 1 | Empty-edge support GCN | 1209 | 0.9005 | 0.8067 |
| 0 | 2 | Ridge | 1136 | 0.9068 | 0.8557 |
| 0 | 2 | Tuned support MLP | 1136 | 0.8980 | 0.8386 |
| 0 | 2 | Real support GCN | 1136 | 0.8934 | 0.8455 |
| 0 | 2 | Rewired support GCN | 1136 | 0.8929 | 0.8381 |
| 0 | 2 | ER support GCN | 1136 | 0.8887 | 0.8299 |
| 0 | 2 | Empty-edge support GCN | 1136 | 0.8853 | 0.8410 |
| 0 | 3 | Ridge | 1184 | 0.9358 | 0.9044 |
| 0 | 3 | Tuned support MLP | 1184 | 0.9182 | 0.8654 |
| 0 | 3 | Real support GCN | 1184 | 0.9291 | 0.8925 |
| 0 | 3 | Rewired support GCN | 1184 | 0.9431 | 0.9145 |
| 0 | 3 | ER support GCN | 1184 | 0.9136 | 0.8711 |
| 0 | 3 | Empty-edge support GCN | 1184 | 0.9052 | 0.8587 |
| 0 | 4 | Ridge | 836 | 0.9191 | 0.8878 |
| 0 | 4 | Tuned support MLP | 836 | 0.9179 | 0.8830 |
| 0 | 4 | Real support GCN | 836 | 0.8936 | 0.8511 |
| 0 | 4 | Rewired support GCN | 836 | 0.9071 | 0.8697 |
| 0 | 4 | ER support GCN | 836 | 0.9009 | 0.8599 |
| 0 | 4 | Empty-edge support GCN | 836 | 0.8462 | 0.7769 |
| 1 | 0 | Ridge | 1231 | 0.9432 | 0.9050 |
| 1 | 0 | Tuned support MLP | 1231 | 0.9016 | 0.8303 |
| 1 | 0 | Real support GCN | 1231 | 0.8988 | 0.8329 |
| 1 | 0 | Rewired support GCN | 1231 | 0.9210 | 0.8754 |
| 1 | 0 | ER support GCN | 1231 | 0.9266 | 0.8845 |
| 1 | 0 | Empty-edge support GCN | 1231 | 0.8939 | 0.8364 |
| 1 | 1 | Ridge | 1015 | 0.9535 | 0.9336 |
| 1 | 1 | Tuned support MLP | 1015 | 0.8984 | 0.8484 |
| 1 | 1 | Real support GCN | 1015 | 0.9195 | 0.8806 |
| 1 | 1 | Rewired support GCN | 1015 | 0.9164 | 0.8813 |
| 1 | 1 | ER support GCN | 1015 | 0.9147 | 0.8816 |
| 1 | 1 | Empty-edge support GCN | 1015 | 0.8944 | 0.8374 |
| 1 | 2 | Ridge | 939 | 0.6907 | 0.6735 |
| 1 | 2 | Tuned support MLP | 939 | 0.8439 | 0.8199 |
| 1 | 2 | Real support GCN | 939 | 0.8336 | 0.8153 |
| 1 | 2 | Rewired support GCN | 939 | 0.8131 | 0.7967 |
| 1 | 2 | ER support GCN | 939 | 0.8424 | 0.8319 |
| 1 | 2 | Empty-edge support GCN | 939 | 0.8321 | 0.8185 |
| 1 | 3 | Ridge | 924 | 0.9406 | 0.8957 |
| 1 | 3 | Tuned support MLP | 924 | 0.9031 | 0.8476 |
| 1 | 3 | Real support GCN | 924 | 0.9070 | 0.8308 |
| 1 | 3 | Rewired support GCN | 924 | 0.9017 | 0.8430 |
| 1 | 3 | ER support GCN | 924 | 0.9303 | 0.8863 |
| 1 | 3 | Empty-edge support GCN | 924 | 0.8915 | 0.8221 |
| 1 | 4 | Ridge | 815 | 0.9299 | 0.9107 |
| 1 | 4 | Tuned support MLP | 815 | 0.8949 | 0.8522 |
| 1 | 4 | Real support GCN | 815 | 0.9037 | 0.8803 |
| 1 | 4 | Rewired support GCN | 815 | 0.9190 | 0.8936 |
| 1 | 4 | ER support GCN | 815 | 0.9187 | 0.8970 |
| 1 | 4 | Empty-edge support GCN | 815 | 0.8840 | 0.8451 |
| 2 | 0 | Ridge | 1021 | 0.9438 | 0.9325 |
| 2 | 0 | Tuned support MLP | 1021 | 0.9119 | 0.8920 |
| 2 | 0 | Real support GCN | 1021 | 0.8975 | 0.8769 |
| 2 | 0 | Rewired support GCN | 1021 | 0.9091 | 0.8859 |
| 2 | 0 | ER support GCN | 1021 | 0.9001 | 0.8809 |
| 2 | 0 | Empty-edge support GCN | 1021 | 0.8697 | 0.8277 |
| 2 | 1 | Ridge | 1024 | 0.8222 | 0.7973 |
| 2 | 1 | Tuned support MLP | 1024 | 0.8757 | 0.8538 |
| 2 | 1 | Real support GCN | 1024 | 0.9035 | 0.8822 |
| 2 | 1 | Rewired support GCN | 1024 | 0.9378 | 0.9236 |
| 2 | 1 | ER support GCN | 1024 | 0.9217 | 0.9020 |
| 2 | 1 | Empty-edge support GCN | 1024 | 0.8919 | 0.8718 |
| 2 | 2 | Ridge | 957 | 0.9178 | 0.8850 |
| 2 | 2 | Tuned support MLP | 957 | 0.8832 | 0.8310 |
| 2 | 2 | Real support GCN | 957 | 0.9054 | 0.8456 |
| 2 | 2 | Rewired support GCN | 957 | 0.9417 | 0.9181 |
| 2 | 2 | ER support GCN | 957 | 0.9272 | 0.9055 |
| 2 | 2 | Empty-edge support GCN | 957 | 0.8844 | 0.8259 |
| 2 | 3 | Ridge | 1191 | 0.9325 | 0.8989 |
| 2 | 3 | Tuned support MLP | 1191 | 0.7693 | 0.7721 |
| 2 | 3 | Real support GCN | 1191 | 0.8007 | 0.8105 |
| 2 | 3 | Rewired support GCN | 1191 | 0.8289 | 0.8373 |
| 2 | 3 | ER support GCN | 1191 | 0.8251 | 0.8420 |
| 2 | 3 | Empty-edge support GCN | 1191 | 0.7124 | 0.7458 |
| 2 | 4 | Ridge | 987 | 0.9618 | 0.9202 |
| 2 | 4 | Tuned support MLP | 987 | 0.8700 | 0.8240 |
| 2 | 4 | Real support GCN | 987 | 0.8645 | 0.7967 |
| 2 | 4 | Rewired support GCN | 987 | 0.8976 | 0.8469 |
| 2 | 4 | ER support GCN | 987 | 0.9072 | 0.8539 |
| 2 | 4 | Empty-edge support GCN | 987 | 0.8963 | 0.8390 |

Only independently replayed selected-clock and blend age endpoints support the findings here. Unselected candidate configurations are retained in separate source summaries and do not supply outcome-based selection or claims. Five-rotation results belong to a separate completed-block report.
