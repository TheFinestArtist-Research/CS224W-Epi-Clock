# Track 1 companion tables: primary-mask age endpoints

Every table is restricted to the audited primary GPL8490/27K mask and frozen `mlp_S` age endpoints. There are 15 overlapping inner units (three fold seeds × five folds); these are descriptive development summaries. Secondary masks and reconstruction MSE are excluded.

**Table B-S1. Mean of within-unit pooled sample MAEs.** Within a unit, samples receive equal weight; the displayed mean then weights units equally. It is not the error obtained by globally pooling all scoring predictions or unique people. Unit SD and seed-mean SD retain the separate definitions in Table B.

**Unmasked reference (not a deployable imputer)**

| Method | Mean ± unit SD | Seed 0 mean | Seed 1 mean | Seed 2 mean | Seed-mean SD |
|---|---:|---:|---:|---:|---:|
| Unmasked reference | 3.461 ± 0.890 | 3.225 | 3.145 | 4.012 | 0.479 |

**All 14 imputation methods**

| Method | Mean ± unit SD | Seed 0 mean | Seed 1 mean | Seed 2 mean | Seed-mean SD |
|---|---:|---:|---:|---:|---:|
| Mean imputation | 15.877 ± 5.677 | 18.455 | 13.839 | 15.337 | 2.355 |
| Dense Ledoit–Wolf | 5.472 ± 1.608 | 6.320 | 5.388 | 4.708 | 0.809 |
| Panel Ridge | 5.453 ± 1.623 | 6.332 | 5.382 | 4.644 | 0.847 |
| Co-methylation diffusion | 11.695 ± 5.551 | 11.384 | 15.398 | 8.301 | 3.559 |
| Rewired diffusion | 16.656 ± 5.426 | 16.796 | 20.075 | 13.096 | 3.492 |
| Rewired + permuted weights | 15.376 ± 5.577 | 17.433 | 14.081 | 14.614 | 1.801 |
| ER diffusion | 16.534 ± 5.161 | 16.610 | 19.890 | 13.102 | 3.394 |
| Sparse GMRF | 17.763 ± 7.397 | 16.206 | 24.910 | 12.172 | 6.510 |
| Rewired sparse GMRF | 18.672 ± 9.116 | 15.741 | 28.001 | 12.273 | 8.264 |
| Mask-aware MLP | 8.144 ± 3.795 | 9.388 | 8.024 | 7.020 | 1.188 |
| Mask-aware GNN | 9.867 ± 5.197 | 11.253 | 10.695 | 7.654 | 1.937 |
| Rewired mask GNN | 14.962 ± 4.543 | 17.438 | 14.490 | 12.957 | 2.277 |
| ER mask GNN | 15.124 ± 4.380 | 17.224 | 14.820 | 13.327 | 1.967 |
| Empty-edge mask GNN | 15.645 ± 4.535 | 17.315 | 13.672 | 15.947 | 1.840 |

**Paired-table definitions.** All 28 contrasts retain the frozen comparison-plan order. Δ = MAE(arm) − MAE(reference), in years; negative favors the arm. Every comparison has 15 paired units and three five-fold seed means. The mean ± unit SD uses all 15 within-unit differences. The final SD describes the three seed means. W/T/L counts units with negative/exactly zero/positive exported differences; ties are evaluated before display rounding. The counts are not independent replications or a hypothesis test. The unmasked-reference contrast remains a reference, not an available sparse-platform imputer.

**Table B-S2. Paired cohort-mean MAE differences.**

| Arm − reference | Mean Δ ± unit SD | Seed 0 Δ | Seed 1 Δ | Seed 2 Δ | Seed-mean SD | W/T/L |
|---|---:|---:|---:|---:|---:|---:|
| Dense Ledoit–Wolf − Mean imputation | -10.615 ± 3.437 | -11.151 | -10.386 | -10.307 | 0.466 | 15/0/0 |
| Panel Ridge − Mean imputation | -10.627 ± 3.451 | -11.151 | -10.391 | -10.341 | 0.454 | 15/0/0 |
| Co-methylation diffusion − Mean imputation | -5.128 ± 4.773 | -6.312 | -1.873 | -7.199 | 2.853 | 14/0/1 |
| Rewired diffusion − Mean imputation | -0.286 ± 5.732 | -1.738 | +3.452 | -2.573 | 3.264 | 12/0/3 |
| Rewired + permuted weights − Mean imputation | -0.625 ± 1.494 | -0.804 | -0.402 | -0.669 | 0.205 | 11/0/4 |
| ER diffusion − Mean imputation | -0.320 ± 5.777 | -1.844 | +3.464 | -2.580 | 3.298 | 12/0/3 |
| Sparse GMRF − Mean imputation | +0.002 ± 7.914 | -2.371 | +5.553 | -3.177 | 4.824 | 12/0/3 |
| Rewired sparse GMRF − Mean imputation | +0.647 ± 9.488 | -2.765 | +7.831 | -3.126 | 6.224 | 12/0/3 |
| Mask-aware MLP − Mean imputation | -8.235 ± 3.711 | -8.901 | -8.004 | -7.800 | 0.586 | 15/0/0 |
| Mask-aware GNN − Mean imputation | -6.452 ± 4.005 | -6.957 | -5.020 | -7.379 | 1.258 | 14/0/1 |
| Rewired mask GNN − Mean imputation | -1.925 ± 2.965 | -2.613 | -1.067 | -2.096 | 0.787 | 10/0/5 |
| ER mask GNN − Mean imputation | -1.765 ± 2.551 | -2.123 | -1.225 | -1.947 | 0.476 | 12/0/3 |
| Empty-edge mask GNN − Mean imputation | -0.193 ± 2.272 | -1.276 | +0.292 | +0.404 | 0.940 | 8/0/7 |
| Unmasked reference − Mean imputation | -12.124 ± 4.531 | -13.050 | -12.306 | -11.015 | 1.030 | 15/0/0 |
| Co-methylation diffusion − Rewired diffusion | -4.842 ± 3.292 | -4.574 | -5.325 | -4.626 | 0.420 | 15/0/0 |
| Co-methylation diffusion − Rewired + permuted weights | -4.503 ± 5.409 | -5.507 | -1.471 | -6.529 | 2.674 | 14/0/1 |
| Co-methylation diffusion − ER diffusion | -4.808 ± 3.205 | -4.467 | -5.337 | -4.619 | 0.465 | 15/0/0 |
| Sparse GMRF − Rewired sparse GMRF | -0.645 ± 1.800 | +0.394 | -2.278 | -0.051 | 1.432 | 9/0/6 |
| Mask-aware GNN − Rewired mask GNN | -4.527 ± 2.868 | -4.344 | -3.953 | -5.283 | 0.683 | 14/0/1 |
| Mask-aware GNN − ER mask GNN | -4.687 ± 3.844 | -4.833 | -3.795 | -5.432 | 0.828 | 13/0/2 |
| Mask-aware GNN − Empty-edge mask GNN | -6.259 ± 4.398 | -5.680 | -5.312 | -7.784 | 1.334 | 14/0/1 |
| Mask-aware GNN − Mask-aware MLP | +1.783 ± 2.705 | +1.945 | +2.984 | +0.421 | 1.289 | 2/0/13 |
| Co-methylation diffusion − Dense Ledoit–Wolf | +5.487 ± 4.506 | +4.839 | +8.513 | +3.109 | 2.760 | 1/0/14 |
| Co-methylation diffusion − Panel Ridge | +5.500 ± 4.499 | +4.839 | +8.518 | +3.142 | 2.748 | 1/0/14 |
| Sparse GMRF − Dense Ledoit–Wolf | +10.616 ± 7.067 | +8.780 | +15.939 | +7.131 | 4.682 | 0/0/15 |
| Sparse GMRF − Panel Ridge | +10.629 ± 7.064 | +8.780 | +15.944 | +7.164 | 4.673 | 0/0/15 |
| Mask-aware GNN − Dense Ledoit–Wolf | +4.163 ± 3.809 | +4.194 | +5.366 | +2.928 | 1.219 | 0/0/15 |
| Mask-aware GNN − Panel Ridge | +4.175 ± 3.806 | +4.194 | +5.371 | +2.962 | 1.205 | 0/0/15 |

**Table B-S3. Paired within-unit pooled MAE differences.**

| Arm − reference | Mean Δ ± unit SD | Seed 0 Δ | Seed 1 Δ | Seed 2 Δ | Seed-mean SD | W/T/L |
|---|---:|---:|---:|---:|---:|---:|
| Dense Ledoit–Wolf − Mean imputation | -10.405 ± 4.708 | -12.134 | -8.451 | -10.629 | 1.852 | 15/0/0 |
| Panel Ridge − Mean imputation | -10.424 ± 4.713 | -12.122 | -8.457 | -10.693 | 1.848 | 15/0/0 |
| Co-methylation diffusion − Mean imputation | -4.182 ± 6.144 | -7.070 | +1.559 | -7.036 | 4.972 | 12/0/3 |
| Rewired diffusion − Mean imputation | +0.779 ± 6.380 | -1.658 | +6.236 | -2.241 | 4.735 | 12/0/3 |
| Rewired + permuted weights − Mean imputation | -0.501 ± 2.129 | -1.022 | +0.242 | -0.723 | 0.661 | 9/0/6 |
| ER diffusion − Mean imputation | +0.657 ± 6.306 | -1.845 | +6.051 | -2.234 | 4.675 | 12/0/3 |
| Sparse GMRF − Mean imputation | +1.886 ± 9.890 | -2.248 | +11.071 | -3.165 | 7.968 | 12/0/3 |
| Rewired sparse GMRF − Mean imputation | +2.795 ± 11.999 | -2.714 | +14.162 | -3.064 | 9.846 | 12/0/3 |
| Mask-aware MLP − Mean imputation | -7.733 ± 5.090 | -9.067 | -5.815 | -8.316 | 1.703 | 14/0/1 |
| Mask-aware GNN − Mean imputation | -6.010 ± 4.492 | -7.202 | -3.144 | -7.683 | 2.493 | 13/0/2 |
| Rewired mask GNN − Mean imputation | -0.915 ± 3.887 | -1.016 | +0.651 | -2.380 | 1.518 | 8/0/7 |
| ER mask GNN − Mean imputation | -0.753 ± 4.406 | -1.230 | +0.981 | -2.010 | 1.552 | 9/0/6 |
| Empty-edge mask GNN − Mean imputation | -0.232 ± 1.982 | -1.140 | -0.167 | +0.610 | 0.877 | 7/0/8 |
| Unmasked reference − Mean imputation | -12.416 ± 5.871 | -15.229 | -10.694 | -11.325 | 2.457 | 15/0/0 |
| Co-methylation diffusion − Rewired diffusion | -4.961 ± 3.584 | -5.412 | -4.677 | -4.795 | 0.395 | 15/0/0 |
| Co-methylation diffusion − Rewired + permuted weights | -3.681 ± 6.330 | -6.048 | +1.317 | -6.313 | 4.331 | 11/0/4 |
| Co-methylation diffusion − ER diffusion | -4.839 ± 3.548 | -5.225 | -4.491 | -4.802 | 0.368 | 14/0/1 |
| Sparse GMRF − Rewired sparse GMRF | -0.909 ± 2.451 | +0.465 | -3.091 | -0.101 | 1.911 | 10/0/5 |
| Mask-aware GNN − Rewired mask GNN | -5.095 ± 2.918 | -6.185 | -3.795 | -5.304 | 1.209 | 14/0/1 |
| Mask-aware GNN − ER mask GNN | -5.256 ± 4.541 | -5.971 | -4.125 | -5.673 | 0.991 | 13/0/2 |
| Mask-aware GNN − Empty-edge mask GNN | -5.777 ± 5.059 | -6.062 | -2.977 | -8.293 | 2.670 | 13/0/2 |
| Mask-aware GNN − Mask-aware MLP | +1.723 ± 2.723 | +1.865 | +2.671 | +0.633 | 1.026 | 3/0/12 |
| Co-methylation diffusion − Dense Ledoit–Wolf | +6.223 ± 4.582 | +5.064 | +10.011 | +3.593 | 3.362 | 1/0/14 |
| Co-methylation diffusion − Panel Ridge | +6.242 ± 4.560 | +5.052 | +10.016 | +3.657 | 3.342 | 1/0/14 |
| Sparse GMRF − Dense Ledoit–Wolf | +12.290 ± 7.419 | +9.886 | +19.522 | +7.464 | 6.379 | 0/0/15 |
| Sparse GMRF − Panel Ridge | +12.310 ± 7.411 | +9.874 | +19.527 | +7.528 | 6.360 | 0/0/15 |
| Mask-aware GNN − Dense Ledoit–Wolf | +4.395 ± 3.932 | +4.933 | +5.307 | +2.946 | 1.269 | 0/0/15 |
| Mask-aware GNN − Panel Ridge | +4.414 ± 3.912 | +4.920 | +5.313 | +3.010 | 1.232 | 0/0/15 |

Source: [fixed comparison plan](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track1_verified_ac_20261208/paired/comparison_plan.json), [paired summary](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track1_verified_ac_20261208/paired/paired_summary.csv), [method summary](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track1_verified_ac_20261208/summary/units_summary.csv), [numeric provenance ledger](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track1_results_insert_provenance_ac_20261208.json). No new estimators or comparisons were calculated for these tables.
