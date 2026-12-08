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
