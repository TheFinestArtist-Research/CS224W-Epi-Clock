# Do biological modules add predictive information?

<!-- T2N01 -->
Track 2 tested whether annotated modules help age prediction beyond matched graph controls. All 15 predefined inner units completed: three fold seeds and five folds per seed, with each designated outer-test fold excluded. Within the remaining data, fitting, validation and scoring cohorts are disjoint. The units overlap with one another and reuse previously examined development cohorts; these are exploratory inner-scoring results. Each neural arm averages three model repetitions in transformed-age space before conversion to years.

<!-- T2N02 -->
The bipartite graphs connect support CpGs to CpG-island/promoter annotations, curated aging/senescence sets and STRING communities. Two rewires preserve both CpG degrees and module sizes; the empty-edge model retains its self-update path. The four settings cross reference-feature access with a validation-selected age-residualized cohort-mean activation penalty. Reference features are additional measurements selected outside the screened CpG panel using fitting-only missingness and low age correlation, and supplied equally to all reference-enabled comparators. The in-run ElasticNet anchors use the screened panel; neural clocks use its ElasticNet support. The same ElasticNet anchor, fitted without the added cohort penalty, is reused across penalty settings. The graph-control differences below are real minus control, so negative favors the real-module clock.

<!-- T2N03 -->
**No reference features or cohort penalty.** The real-module clock gave cohort-mean MAE 3.730 years, compared with 3.525 for the access- and penalty-matched MLP and 3.759 for this run’s access-matched ElasticNet anchor. Its paired differences against rewire 1, rewire 2 and empty edges were -0.083, -0.138, -0.010 years, with lower error in 10/15, 8/15, 7/15 units, respectively.

<!-- T2N04 -->
**Reference features only.** The real-module clock gave cohort-mean MAE 3.794 years, compared with 3.608 for the access- and penalty-matched MLP and 3.796 for this run’s access-matched ElasticNet anchor. Its paired differences against rewire 1, rewire 2 and empty edges were -0.111, -0.056, -0.013 years, with lower error in 9/15, 9/15, 7/15 units, respectively.

<!-- T2N05 -->
**Cohort penalty only.** The real-module clock gave cohort-mean MAE 3.827 years, compared with 3.580 for the access- and penalty-matched MLP and 3.759 for this run’s access-matched ElasticNet anchor. Its paired differences against rewire 1, rewire 2 and empty edges were -0.011, -0.010, +0.043 years, with lower error in 11/15, 9/15, 7/15 units, respectively.

<!-- T2N06 -->
**Reference features and cohort penalty.** The real-module clock gave cohort-mean MAE 3.954 years, compared with 3.720 for the access- and penalty-matched MLP and 3.796 for this run’s access-matched ElasticNet anchor. Its paired differences against rewire 1, rewire 2 and empty edges were +0.145, -0.023, +0.158 years, with lower error in 7/15, 10/15, 6/15 units, respectively.

<!-- T2N07 -->
For the real-module clock, adding reference features changed cohort-mean MAE by +0.064 years without the penalty and +0.127 with it. Adding the penalty changed it by +0.097 years without reference features and +0.161 with them. These on-minus-off comparisons describe the implemented recipe; they do not identify causal deconfounding. The penalty called `coral` in the code acts on age-residualized cohort-mean activations and is not a general covariance-alignment procedure.

<!-- T2N08 -->
Table C retains all 22 arms, the original mean and descriptive SD across 15 units, all three five-fold seed means, and their separate SD. The companion retains all 41 fixed paired contrasts on both scales, including reference-feature and penalty comparisons for every neural graph control and the MLP. Pooled values are means of within-unit sample-pooled MAEs, not a global pooled-sample estimate. Overlapping units and shared cohorts preclude interpreting these SDs or win counts as independent replications, confidence intervals or equivalence tests. Only scoring age endpoints were independently replayed; no validation-outcome findings are claimed.

**Table C. Biological modules and matched comparator access.** Values are years. Each unit first averages its scoring-cohort MAEs equally; the displayed mean then weights all 15 units equally. Unit SD is the sample SD of those 15 values. Each seed mean averages five units, and seed-mean SD is the sample SD of the three seed means. The complete balanced design gives the same grand mean under either summary, with different descriptive dispersion. Neither SD is a confidence interval. “Reference” denotes extra low-fitting-age-correlation measurements; “penalty” denotes the age-residualized cohort-mean activation penalty. ElasticNet has no penalty variant. All 22 arms are shown in fixed inventory order.

| Method | Mean ± unit SD | Seed 0 mean | Seed 1 mean | Seed 2 mean | Seed-mean SD |
|---|---:|---:|---:|---:|---:|
| In-run ElasticNet | 3.759 ± 1.074 | 4.698 | 3.323 | 3.257 | 0.813 |
| In-run ElasticNet + reference features | 3.796 ± 1.051 | 4.676 | 3.426 | 3.287 | 0.765 |
| MLP (raw) | 3.525 ± 1.025 | 4.318 | 3.148 | 3.109 | 0.687 |
| MLP (reference) | 3.608 ± 0.877 | 4.275 | 3.240 | 3.310 | 0.579 |
| MLP (penalty) | 3.580 ± 1.133 | 4.404 | 3.210 | 3.127 | 0.715 |
| MLP (reference + penalty) | 3.720 ± 1.071 | 4.450 | 3.481 | 3.228 | 0.645 |
| Real modules (raw) | 3.730 ± 0.980 | 4.378 | 3.402 | 3.409 | 0.562 |
| Real modules (reference) | 3.794 ± 0.893 | 4.307 | 3.576 | 3.498 | 0.446 |
| Real modules (penalty) | 3.827 ± 1.007 | 4.371 | 3.409 | 3.701 | 0.493 |
| Real modules (reference + penalty) | 3.954 ± 0.947 | 4.252 | 4.051 | 3.561 | 0.356 |
| Rewire 1 (raw) | 3.813 ± 1.040 | 4.494 | 3.443 | 3.501 | 0.591 |
| Rewire 1 (reference) | 3.905 ± 0.976 | 4.420 | 3.525 | 3.770 | 0.462 |
| Rewire 1 (penalty) | 3.838 ± 0.979 | 4.416 | 3.630 | 3.468 | 0.507 |
| Rewire 1 (reference + penalty) | 3.810 ± 0.913 | 4.370 | 3.451 | 3.609 | 0.491 |
| Rewire 2 (raw) | 3.867 ± 1.017 | 4.502 | 3.681 | 3.419 | 0.565 |
| Rewire 2 (reference) | 3.850 ± 0.976 | 4.481 | 3.590 | 3.479 | 0.549 |
| Rewire 2 (penalty) | 3.837 ± 1.024 | 4.548 | 3.542 | 3.420 | 0.619 |
| Rewire 2 (reference + penalty) | 3.978 ± 0.999 | 4.323 | 3.669 | 3.942 | 0.329 |
| Empty edges (raw) | 3.739 ± 0.866 | 4.296 | 3.373 | 3.548 | 0.490 |
| Empty edges (reference) | 3.807 ± 0.865 | 4.199 | 3.871 | 3.351 | 0.428 |
| Empty edges (penalty) | 3.784 ± 0.871 | 4.244 | 3.768 | 3.340 | 0.453 |
| Empty edges (reference + penalty) | 3.797 ± 0.771 | 4.268 | 3.561 | 3.561 | 0.408 |

**Figure 3b. Biological-module factorial comparison.** [Complete cohort panel](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track2_verified_ac_20261208/figures/track2_cohort.png) shows the four reference-feature × penalty settings, each with real modules, two margin-preserving rewires, empty edges, the matched MLP and the corresponding ElasticNet anchor without the added cohort penalty. The same ElasticNet row is reused in both panels with the same reference access. In the figure, “unpenalized” means no added cohort penalty; ElasticNet retains its L1/L2 regularization. Seed dots show five-fold means; diamonds and bars show their mean ± sample SD across three seeds. All panels share the same axis. The original 15-unit SD remains in Table C.

[Complete pooled and paired tables](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track2_results_tables_ac_20261208.md) retain all 41 fixed contrasts on both scales. [Numeric provenance ledger](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track2_results_insert_provenance_ac_20261208.json) binds every numerical cell to its source export. The [frozen methods companion](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/overnight_methods_ac_20261208.md) records implementation and prior exposure.
