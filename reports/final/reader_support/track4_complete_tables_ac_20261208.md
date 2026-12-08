# Track 4: complete audited descriptive tables

All values are means ± sample SD across three fit seeds. The same external samples are reused; SD is not a confidence interval. Prior P9 benchmark exposure remains disclosed. Native 27K HC results have only two studies.

## Final clocks: 2,830 HC samples, 40 studies

| Clock | Study-equal MAE (years) | Pooled-sample MAE (years) |
|---|---:|---:|
| ElasticNet | 5.786 ± 0.304 | 5.273 ± 0.285 |
| Ridge | 5.885 ± 0.104 | 5.535 ± 0.242 |
| MLP(S) | 5.865 ± 0.204 | 5.508 ± 0.411 |
| GCN(S), real | 6.339 ± 0.139 | 6.006 ± 0.405 |
| GCN(S), rewired | 6.197 ± 0.046 | 5.906 ± 0.114 |
| GCN(S), ER | 6.430 ± 0.169 | 6.048 ± 0.411 |
| GCN(S), empty | 6.392 ± 0.225 | 6.056 ± 0.495 |
| EN + Ridge (validation weight) | 5.782 ± 0.281 | 5.295 ± 0.267 |
| EN + Ridge (fixed 50/50) | 5.785 ± 0.196 | 5.362 ± 0.210 |
| EN + MLP(S) (validation weight) | 5.865 ± 0.204 | 5.508 ± 0.411 |
| EN + MLP(S) (fixed 50/50) | 5.724 ± 0.184 | 5.249 ± 0.145 |
| EN + GCN(S), real (validation weight) | 6.339 ± 0.139 | 6.006 ± 0.405 |
| EN + GCN(S), real (fixed 50/50) | 5.944 ± 0.097 | 5.495 ± 0.094 |
| EN + GCN(S), rewired (validation weight) | 6.165 ± 0.099 | 5.863 ± 0.104 |
| EN + GCN(S), rewired (fixed 50/50) | 5.874 ± 0.170 | 5.450 ± 0.122 |
| EN + GCN(S), ER (validation weight) | 6.392 ± 0.194 | 5.997 ± 0.393 |
| EN + GCN(S), ER (fixed 50/50) | 5.985 ± 0.102 | 5.504 ± 0.048 |
| EN + GCN(S), empty (validation weight) | 6.344 ± 0.144 | 5.991 ± 0.404 |
| EN + GCN(S), empty (fixed 50/50) | 5.956 ± 0.143 | 5.508 ± 0.151 |

## Native 27K: support MLP clock, 103 HC samples, two studies

| Imputer → frozen MLP(S) clock | Study-equal MAE (years) | Pooled-sample MAE (years) |
|---|---:|---:|
| Mean | 13.698 ± 0.087 | 13.474 ± 0.225 |
| Dense Ledoit–Wolf | 7.507 ± 1.437 | 7.468 ± 1.537 |
| Panel Ridge | 7.487 ± 1.439 | 7.443 ± 1.542 |
| Co-methylation diffusion, real | 8.964 ± 1.858 | 8.880 ± 2.044 |
| Diffusion, rewired | 12.191 ± 0.328 | 11.868 ± 0.330 |
| Diffusion, ER | 12.416 ± 0.226 | 12.128 ± 0.176 |
| Sparse GMRF, real | 12.244 ± 0.434 | 11.758 ± 0.337 |
| Sparse GMRF, rewired | 12.460 ± 0.412 | 11.956 ± 0.378 |
| Mask-aware MLP | 7.106 ± 0.424 | 7.221 ± 0.531 |
| Mask-aware GNN, real | 8.265 ± 0.909 | 8.388 ± 1.128 |
| Mask-aware GNN, rewired | 12.746 ± 1.408 | 12.494 ± 1.921 |
| Mask-aware GNN, ER | 14.004 ± 1.253 | 13.929 ± 1.677 |
| Mask-aware GNN, empty | 14.106 ± 0.792 | 14.107 ± 1.458 |

The full CSV also retains all native ElasticNet and fixed-blend endpoints: [/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track4_verified_ac_20261208/native_summary.csv](../track4_verified_ac_20261208/native_summary.csv).

## AA1/AA2 and composite: all 19 clocks

Counts below are means ± SD of significant-task counts across fitting seeds, out of the indicated fixed denominator for every seed. Composite is dimensionless. One of 66 declared tasks is skipped by fixed eligibility rules.

| Clock | AA1 significant / 24 tasks | AA2 significant / 41 tasks | Composite |
|---|---:|---:|---:|
| ElasticNet | 12.333 ± 2.887 | 5.333 ± 1.155 | 12.641 ± 2.923 |
| Ridge | 12.000 ± 2.646 | 5.000 ± 2.000 | 11.900 ± 3.724 |
| MLP(S) | 12.000 ± 1.000 | 4.333 ± 1.528 | 10.284 ± 1.316 |
| GCN(S), real | 13.667 ± 4.163 | 4.333 ± 2.082 | 9.471 ± 1.821 |
| GCN(S), rewired | 14.000 ± 2.646 | 4.333 ± 3.786 | 9.874 ± 1.277 |
| GCN(S), ER | 14.000 ± 5.292 | 3.667 ± 0.577 | 7.993 ± 3.146 |
| GCN(S), empty | 13.333 ± 5.033 | 4.333 ± 1.528 | 9.197 ± 1.707 |
| EN + Ridge (validation weight) | 12.000 ± 3.464 | 5.667 ± 0.577 | 12.730 ± 2.730 |
| EN + Ridge (fixed 50/50) | 12.000 ± 3.464 | 6.000 ± 1.000 | 13.073 ± 3.112 |
| EN + MLP(S) (validation weight) | 12.000 ± 1.000 | 4.333 ± 1.528 | 10.284 ± 1.316 |
| EN + MLP(S) (fixed 50/50) | 11.333 ± 2.082 | 4.667 ± 0.577 | 10.854 ± 0.803 |
| EN + GCN(S), real (validation weight) | 13.667 ± 4.163 | 4.333 ± 2.082 | 9.471 ± 1.821 |
| EN + GCN(S), real (fixed 50/50) | 13.000 ± 1.000 | 5.000 ± 1.000 | 11.198 ± 2.613 |
| EN + GCN(S), rewired (validation weight) | 14.000 ± 2.646 | 3.667 ± 3.512 | 9.264 ± 1.611 |
| EN + GCN(S), rewired (fixed 50/50) | 13.000 ± 1.732 | 4.333 ± 1.528 | 10.580 ± 2.128 |
| EN + GCN(S), ER (validation weight) | 13.667 ± 5.132 | 3.667 ± 0.577 | 8.063 ± 3.115 |
| EN + GCN(S), ER (fixed 50/50) | 13.333 ± 2.517 | 4.667 ± 1.155 | 10.549 ± 1.831 |
| EN + GCN(S), empty (validation weight) | 13.333 ± 5.033 | 4.333 ± 1.528 | 9.363 ± 1.418 |
| EN + GCN(S), empty (fixed 50/50) | 13.333 ± 0.577 | 4.667 ± 1.155 | 11.309 ± 2.529 |


---
Browser copy: only link destinations and the presentation of retained audit-file references differ from the [original companion](../track4_complete_tables_ac_20261208.md). Scientific text and tables are unchanged.
