# Can a graph recover useful information when probes are missing?

<!-- T1N01 -->
Track 1 compared reconstruction methods using the frozen support-MLP clock (`mlp_S`) under the primary GPL8490/27K mask. All 15 predefined inner units completed: three fold seeds, each with five folds. Each unit excludes its designated outer-test fold, then separates fitting, validation and scoring cohorts inside the remaining data. Clocks were fitted and selected on unmasked data before imputer comparison; the mask itself participates in imputer validation selection. This is therefore an exploratory comparison on previously used development cohorts, not an unseen-mask experiment or a new outer-test evaluation.

<!-- T1N02 -->
Dense Ledoit–Wolf and panel Ridge gave primary cohort-mean age MAEs of 5.508 and 5.495 years, respectively, compared with 16.122 for mean imputation. Each had lower error than mean imputation in 15/15 paired units. The unmasked reference gave 3.999 years. It provides a comparison with available measurements, not a deployable imputer on the sparse platform. Table B retains every method in the fixed inventory, with the reference separated from the imputers.

<!-- T1N03 -->
Real co-methylation diffusion gave 10.995 years. Its mean paired differences against rewired, rewired-plus-permuted-weight and ER diffusion were -4.842, -4.503 and -4.808 years, respectively; it had lower error in 15/15, 14/15 and 15/15 units. Here and below, differences are arm minus reference, so negative favors the arm. Real diffusion had lower descriptive downstream age error than these randomized controls within this setting, while both dense non-graph imputers had lower mean error.

<!-- T1N04 -->
The real mask-aware GNN gave 9.670 years, with paired differences of -4.527, -4.687 and -6.259 years against its rewired, ER and empty-edge controls. It nevertheless had higher error than the mask-aware MLP (7.887 years): the paired difference was +1.783 years, with the GNN higher in 13/15 units. Its differences against dense Ledoit–Wolf and panel Ridge were +4.163 and +4.175 years; it was higher in all 15 units against each. The mask-aware MLP has a different architecture, so that comparison does not isolate the graph alone.

<!-- T1N05 -->
The sparse GMRF result was less consistent: its primary mean was 16.124 years, and its real-minus-rewired difference was -0.645 years, with lower error in 9/15 units. Its variation across units was large. This does not support treating every sparse graph construction as interchangeable, or inferring equivalence from a small average control difference.

<!-- T1N06 -->
Table B reports the original mean ± descriptive SD across 15 units, then the three five-fold seed means and their separate SD. Figure 3a displays the latter dispersion. These overlapping units reuse people and cohorts; neither SD is a confidence interval. The separate mean of within-unit pooled MAEs was 5.472 for dense Ledoit–Wolf, 5.453 for panel Ridge and 9.867 for the real mask-aware GNN. This estimator is not a global pooled-sample MAE. The companion tables retain all 28 predefined paired contrasts on both scales, including unit win/tie/loss counts.

<!-- T1N07 -->
These results support a narrow conclusion: real diffusion and the real mask-aware GNN had lower mean downstream age errors than their listed randomized or empty controls, while dense Ledoit–Wolf, panel Ridge and the mask-aware MLP had lower mean errors than those real-graph methods. The separate native-27K transfer analysis concerns only two healthy-control studies; it cannot turn this development comparison into a general claim about graphs or platforms. All findings here use independently replayed primary-mask age endpoints. Secondary masks and reconstruction MSE require separate certification and supply no findings in this section.

**Table B. Primary GPL8490/27K masking, frozen support-MLP clock.** All values are years. Each unit first averages scoring-cohort MAEs equally; the table then averages all 15 unit values equally. “Unit SD” is the sample SD across those 15 values. Each seed mean averages that seed’s five units; “Seed-mean SD” is the sample SD across the three seed means. Because every seed has five units, both summaries share the same grand mean. The two SDs describe different dispersion and are not inferential uncertainty. Methods remain in the fixed inventory order. GMRF denotes Gaussian Markov random field; ER denotes Erdős–Rényi.

**Unmasked reference (not a deployable imputer)**

| Method | Mean ± unit SD | Seed 0 mean | Seed 1 mean | Seed 2 mean | Seed-mean SD |
|---|---:|---:|---:|---:|---:|
| Unmasked reference | 3.999 ± 1.082 | 4.552 | 3.600 | 3.844 | 0.495 |

**All 14 imputation methods**

| Method | Mean ± unit SD | Seed 0 mean | Seed 1 mean | Seed 2 mean | Seed-mean SD |
|---|---:|---:|---:|---:|---:|
| Mean imputation | 16.122 ± 4.408 | 17.602 | 15.906 | 14.859 | 1.384 |
| Dense Ledoit–Wolf | 5.508 ± 1.388 | 6.452 | 5.520 | 4.551 | 0.950 |
| Panel Ridge | 5.495 ± 1.395 | 6.451 | 5.515 | 4.518 | 0.967 |
| Co-methylation diffusion | 10.995 ± 5.261 | 11.290 | 14.033 | 7.660 | 3.197 |
| Rewired diffusion | 15.836 ± 5.607 | 15.864 | 19.358 | 12.286 | 3.536 |
| Rewired + permuted weights | 15.497 ± 5.040 | 16.798 | 15.504 | 14.189 | 1.304 |
| ER diffusion | 15.802 ± 5.404 | 15.758 | 19.370 | 12.279 | 3.546 |
| Sparse GMRF | 16.124 ± 7.139 | 15.231 | 21.459 | 11.682 | 4.949 |
| Rewired sparse GMRF | 16.769 ± 8.404 | 14.837 | 23.737 | 11.733 | 6.231 |
| Mask-aware MLP | 7.887 ± 2.568 | 8.701 | 7.902 | 7.059 | 0.821 |
| Mask-aware GNN | 9.670 ± 4.631 | 10.645 | 10.886 | 7.480 | 1.901 |
| Rewired mask GNN | 14.197 ± 4.075 | 14.989 | 14.839 | 12.763 | 1.244 |
| ER mask GNN | 14.357 ± 3.954 | 15.479 | 14.681 | 12.912 | 1.314 |
| Empty-edge mask GNN | 15.929 ± 3.683 | 16.326 | 16.198 | 15.263 | 0.580 |

**Figure 3a. Primary-mask downstream age error.** [Complete cohort panel](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track1_verified_ac_20261208/figures/track1_cohort.png) shows all 14 imputers and the separately shaded unmasked reference. Points show each seed’s five-fold mean; diamonds and bars show the mean ± sample SD across those three seed means. The original 15-unit SD is retained in Table B. These are descriptive inner-scoring results with prior development exposure; no outer-test performance is displayed.

[Complete pooled and paired tables](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track1_results_tables_ac_20261208.md) retain the second scale and all 28 contrasts. [Numeric source and SHA256 ledger](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track1_results_insert_provenance_ac_20261208.json) records the primary-only filter, exact CSV row keys, original values and rounded displays. Frozen implementation and exposure details remain in the [methods companion](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/overnight_methods_ac_20261208.md).
