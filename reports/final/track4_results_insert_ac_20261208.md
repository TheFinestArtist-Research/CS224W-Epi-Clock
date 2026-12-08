## External transfer: complete benchmark results

Track 4 completed all three final fitting seeds, saved every clock and all 13 imputers, and passed source, artifact-hash and reload checks before benchmark scoring. The scoring phase performed inference without fitting or reselection. Two independent audits then reconstructed the age and AA/composite endpoints from the exported predictions. Prior P9 exposure to this benchmark remains a limitation: this is an exploratory transfer comparison, not a previously unseen confirmatory dataset.

The chronological-age endpoint contains **2,830 unique healthy-control samples from 40 studies**, restricted to the declared Blood/Saliva/Buccal tissues and finite age. Study-equal MAE gives each study equal weight after sample-weighting any platform cells within it. Pooled MAE gives each eligible sample equal weight. The three fitting seeds use the same external samples. Every ± below is the sample SD across those three seeds, not a confidence interval or variation over independent benchmark datasets.

Among the seven standalone clocks, this run's ElasticNet had the lowest mean error on both scales: **5.786 ± 0.304 years study-equal**, compared with **5.865 ± 0.204** for MLP(S) and **6.339 ± 0.139** for the real-graph GCN(S). The GCN-minus-ElasticNet paired study-equal difference was 0.553 ± 0.431 years; the GCN had lower three-seed mean error in 7 of 40 studies. This is a descriptive comparison, not a new significance or equivalence test.

The graph controls did not show a consistent advantage for the real topology. The real GCN's mean study-equal error was higher than the rewired GCN's 6.197 ± 0.046 years and lower than the ER and empty controls' 6.430 ± 0.169 and 6.392 ± 0.225. The validation-selected EN–MLP blend averaged 5.865 ± 0.204 years study-equal MAE, compared with 5.782 ± 0.281 for the validation-selected EN–Ridge blend. The fixed 50/50 EN–MLP blend reached 5.724 ± 0.184 years. Its paired difference from EN was -0.062 ± 0.183 years, with lower error in 19 of 40 studies. The corresponding real-GCN blend averaged 5.944 ± 0.097 years. All selected-weight and fixed-weight blends remain visible in Table D1; the external results were not used to choose their weights.

**Table D1. Complete final-clock benchmark block.** All 19 clocks, three fit seeds, 2,830 HC samples and 40 studies. EN denotes this Track 4 ElasticNet, fitted on the screened panel; S is its nonzero support. Lower MAE is better.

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

![Standalone final clocks on the study-equal healthy-control endpoint](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track4_publication_panels_ac_20261208/hc_study_equal_mae_standalone.png)

**Figure 4a. Standalone clocks.** Dots show each fit seed; diamonds and bars show their mean and descriptive SD. The [validation-selected blends](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track4_publication_panels_ac_20261208/hc_study_equal_mae_validation_blends.png) and [fixed 50/50 blends](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track4_publication_panels_ac_20261208/hc_study_equal_mae_fixed_blends.png) use the same axis scale; all 19 methods appear in Table D1. The [pooled figure](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track4_verified_ac_20261208/hc_pooled_sample_mae.png), [full seed values](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track4_verified_ac_20261208/hc_per_seed.csv) and [27 predeclared paired comparisons on both scales](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track4_verified_ac_20261208/hc_paired_summary.csv) retain the alternative weighting and comparison details.

### Native 27K transfer: age-error comparisons on two studies

The native GPL8490 age endpoint is much smaller: **103 unique eligible HC samples from only two studies**. The benchmark has 145 GPL8490 samples in total, but they are not all eligible healthy controls. The three seeds do not increase the number of studies. These counts limit how broadly this transfer result can be generalized.

For the frozen support MLP clock, mean imputation gave 13.698 ± 0.087 years study-equal MAE. Real co-methylation diffusion gave 8.964 ± 1.858, versus 12.191 ± 0.328 and 12.416 ± 0.226 for its rewired and ER controls. The real mask-aware GNN imputer gave 8.265 ± 0.909, while its rewired, ER and empty controls had means of 12.746, 14.004 and 14.106 years. On these two studies, real-graph diffusion and the real-graph mask-aware GNN had lower mean downstream age errors than their listed randomized or empty counterparts. The mask-aware MLP, panel Ridge and dense Ledoit–Wolf imputers nevertheless had lower mean errors than those two real-graph methods: the mask-aware MLP imputer gave 7.106 ± 0.424, panel Ridge 7.487 ± 1.439, and dense Ledoit–Wolf 7.507 ± 1.437 years. These are downstream age errors; they are not an independent reconstruction-MSE audit.

**Table D2. All 13 imputers applied to the frozen support MLP clock.** Each result uses the same 103 HC samples from two native-27K studies and three fit seeds. All corresponding ElasticNet and fixed 50/50 clock-blend endpoints are retained in the [complete native table](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track4_verified_ac_20261208/native_summary.csv); this table shows the support-MLP endpoint.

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

![Native-27K imputation with the frozen support MLP clock](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track4_publication_panels_ac_20261208/native_study_equal_mae_mlp_S.png)

**Figure 4b. All 13 imputers on the support-MLP endpoint.** Counts are unique eligible HC samples and studies; the three fitting seeds reuse the same two studies. Separate [ElasticNet](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track4_publication_panels_ac_20261208/native_study_equal_mae_enet.png) and [fixed-blend](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track4_publication_panels_ac_20261208/native_study_equal_mae_blend50.png) panels retain the other clock endpoints with the same axis scale. Pooled endpoints and all seed values remain in the [complete native table](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track4_verified_ac_20261208/native_summary.csv).

### AA endpoints remain distinct from age accuracy

The independent benchmark audit evaluated 24 AA1 and 41 AA2 tasks per clock and fit seed; one of 66 declared tasks was skipped by the fixed eligibility rules. AA1 tests whether mean case prediction-minus-age is greater than zero using a one-sided one-sample t test. AA2 uses a one-sided Welch test of whether case prediction-minus-age is greater than the corresponding HC mean. Benjamini–Hochberg correction is applied separately within each clock, seed and task type, with adjusted p < 0.05 counted as significant. Ordinary AA tasks use ages 18–90 inclusive; the frozen PGS exception removes both age bounds for cases and controls in the whole task. These definitions differ from the healthy-control age endpoint.

The dimensionless composite is `AA2 + AA1 × (1 − max(0, HC median signed error) / HC median absolute error)`. ElasticNet averaged 12.641 ± 2.923 and the real GCN 9.471 ± 1.821; neither is measured in years. The [full AA table](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/final/track4_complete_tables_ac_20261208.md) retains all 19 clocks, significant-task counts, task denominators and seed SDs. These exploratory scores do not establish biological-aging or clinical validity.

Integrated Gradients and enrichment files were produced during fitting, but ranking, gene-universe and annotation checks are still separate from the completed prediction audits. No new enrichment claim is made here.
