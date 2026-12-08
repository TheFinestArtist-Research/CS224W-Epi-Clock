# Complete historical comparison tables

These tables render the independently reviewed Carbon provenance, without rerunning its helper or reading additional outcomes. Primary and sensitivity analyses remain separate. All MAE contrasts and intervals are in years. Values are rounded only for display.

## P2/P7 architecture controls and recorded sensitivities

Positive differences favor the real graph. Cohorts receive equal weight. The three primary controls are Holm-corrected within each architecture and scope. Relation shuffling is secondary and its p-value is unadjusted. Sensitivities do not replace the all-cohort, three-seed primary reading.

| Family | Scope | Seeds | Cohorts | Seed–fold units | df | Family reading |
|---|---|---:|---:|---:|---:|---|
| PNA | all | 3 | 44 | 15 | 14 | inconclusive |
| PNA | without GSE147740 | 3 | 43 | 15 | 14 | inconclusive |
| GAT | all | 3 | 44 | 15 | 14 | inconclusive |
| GAT | without GSE147740 | 3 | 43 | 15 | 14 | inconclusive |
| GIN | all | 3 | 44 | 15 | 14 | inconclusive |
| GIN | without GSE147740 | 3 | 43 | 15 | 14 | inconclusive |
| GraphSAGE | all | 3 | 44 | 15 | 14 | inconclusive |
| GraphSAGE | without GSE147740 | 3 | 43 | 15 | 14 | inconclusive |
| RGCN | all | 3 | 44 | 15 | 14 | inconclusive |
| RGCN | without GSE147740 | 3 | 43 | 15 | 14 | inconclusive |
| RGCN seeds 1–2 sensitivity | all | 2 | 44 | 10 | 9 | inconclusive |
| RGCN seeds 1–2 sensitivity | without GSE147740 | 2 | 43 | 10 | 9 | inconclusive |

### Every architecture-control contrast

| Family | Scope | Control | Cohort-equal control − real | 90% CI | 95% CI | p (Holm unless shuffled) |
|---|---|---|---:|---|---|---:|
| PNA | all | pna_rewired | -0.300 | [-0.7467, 0.1471] | [-0.8440, 0.2444] | 0.5140 |
| PNA | all | pna_er | -0.122 | [-0.5732, 0.3294] | [-0.6714, 0.4276] | 0.6415 |
| PNA | all | pna_empty | -0.312 | [-0.6290, 0.0050] | [-0.6980, 0.0740] | 0.3150 |
| PNA | without GSE147740 | pna_rewired | -0.288 | [-0.7559, 0.1807] | [-0.8579, 0.2827] | 0.5953 |
| PNA | without GSE147740 | pna_er | -0.137 | [-0.5946, 0.3199] | [-0.6941, 0.4195] | 0.6051 |
| PNA | without GSE147740 | pna_empty | -0.313 | [-0.6347, 0.0091] | [-0.7048, 0.0792] | 0.3272 |
| GAT | all | gat_rewired | 0.370 | [-0.1124, 0.8528] | [-0.2175, 0.9579] | 0.5944 |
| GAT | all | gat_er | -0.003 | [-0.3934, 0.3872] | [-0.4784, 0.4722] | 1.0000 |
| GAT | all | gat_empty | -0.144 | [-0.6249, 0.3365] | [-0.7295, 0.4412] | 1.0000 |
| GAT | without GSE147740 | gat_rewired | 0.430 | [-0.0320, 0.8928] | [-0.1326, 0.9934] | 0.3701 |
| GAT | without GSE147740 | gat_er | -0.015 | [-0.4082, 0.3786] | [-0.4938, 0.4642] | 1.0000 |
| GAT | without GSE147740 | gat_empty | -0.142 | [-0.6223, 0.3382] | [-0.7269, 0.4428] | 1.0000 |
| GIN | all | gin_rewired | 0.093 | [-0.1408, 0.3258] | [-0.1916, 0.3766] | 0.7546 |
| GIN | all | gin_er | -0.260 | [-0.7625, 0.2423] | [-0.8718, 0.3517] | 0.7546 |
| GIN | all | gin_empty | -0.576 | [-0.9642, -0.1869] | [-1.0488, -0.1023] | 0.0619 |
| GIN | without GSE147740 | gin_rewired | -0.016 | [-0.1154, 0.0836] | [-0.1371, 0.1053] | 0.7829 |
| GIN | without GSE147740 | gin_er | -0.342 | [-0.8242, 0.1397] | [-0.9292, 0.2447] | 0.4631 |
| GIN | without GSE147740 | gin_empty | -0.615 | [-1.0022, -0.2278] | [-1.0865, -0.1435] | 0.0427 |
| GraphSAGE | all | sage_rewired | -0.342 | [-0.5785, -0.1053] | [-0.6300, -0.0538] | 0.0700 |
| GraphSAGE | all | sage_er | -0.212 | [-0.3915, -0.0322] | [-0.4306, 0.0070] | 0.1135 |
| GraphSAGE | all | sage_empty | -0.142 | [-0.3277, 0.0429] | [-0.3680, 0.0833] | 0.1974 |
| GraphSAGE | without GSE147740 | sage_rewired | -0.302 | [-0.5300, -0.0750] | [-0.5795, -0.0255] | 0.1034 |
| GraphSAGE | without GSE147740 | sage_er | -0.158 | [-0.3205, 0.0042] | [-0.3559, 0.0395] | 0.2165 |
| GraphSAGE | without GSE147740 | sage_empty | -0.112 | [-0.2884, 0.0650] | [-0.3268, 0.1035] | 0.2845 |
| RGCN | all | rgcn_typed_rewired | 0.206 | [0.0105, 0.4005] | [-0.0319, 0.4429] | 0.2537 |
| RGCN | all | rgcn_typed_er | -0.016 | [-0.4160, 0.3847] | [-0.5031, 0.4718] | 1.0000 |
| RGCN | all | rgcn_typed_empty | -0.046 | [-0.2453, 0.1524] | [-0.2886, 0.1957] | 1.0000 |
| RGCN | all | rgcn_typed_shuffled | -0.026 | [-0.4818, 0.4307] | [-0.5812, 0.5300] | 0.9227 |
| RGCN | without GSE147740 | rgcn_typed_rewired | 0.226 | [0.0451, 0.4077] | [0.0056, 0.4472] | 0.1355 |
| RGCN | without GSE147740 | rgcn_typed_er | -0.017 | [-0.4248, 0.3913] | [-0.5136, 0.4802] | 1.0000 |
| RGCN | without GSE147740 | rgcn_typed_empty | -0.032 | [-0.2044, 0.1405] | [-0.2420, 0.1780] | 1.0000 |
| RGCN | without GSE147740 | rgcn_typed_shuffled | -0.015 | [-0.4735, 0.4439] | [-0.5734, 0.5437] | 0.9554 |
| RGCN seeds 1–2 sensitivity | all | rgcn_typed_rewired | -0.014 | [-0.3561, 0.3287] | [-0.4362, 0.4088] | 1.0000 |
| RGCN seeds 1–2 sensitivity | all | rgcn_typed_er | 0.089 | [-0.4948, 0.6728] | [-0.6314, 0.8095] | 1.0000 |
| RGCN seeds 1–2 sensitivity | all | rgcn_typed_empty | -0.096 | [-0.4044, 0.2128] | [-0.4766, 0.2851] | 1.0000 |
| RGCN seeds 1–2 sensitivity | all | rgcn_typed_shuffled | 0.096 | [-0.5820, 0.7738] | [-0.7407, 0.9325] | 0.8012 |
| RGCN seeds 1–2 sensitivity | without GSE147740 | rgcn_typed_rewired | 0.002 | [-0.3332, 0.3370] | [-0.4116, 0.4154] | 1.0000 |
| RGCN seeds 1–2 sensitivity | without GSE147740 | rgcn_typed_er | 0.104 | [-0.4916, 0.6991] | [-0.6309, 0.8384] | 1.0000 |
| RGCN seeds 1–2 sensitivity | without GSE147740 | rgcn_typed_empty | -0.093 | [-0.3598, 0.1740] | [-0.4222, 0.2364] | 1.0000 |
| RGCN seeds 1–2 sensitivity | without GSE147740 | rgcn_typed_shuffled | 0.135 | [-0.5373, 0.8064] | [-0.6945, 0.9636] | 0.7220 |

## Secondary GCN construction sweep

Threshold/cap refers to the absolute correlation threshold and the cap before symmetrization. The baseline (0.45, 10) is P1 and is not rerun here. Each new cell retains its within-cell three-control Holm rule, with no adjustment across cells. The full cohort set determines its reading; excluding GSE147740 is a separate sensitivity.

| Cell | Scope | Seeds | Cohorts | Seed–fold units | df | Family reading |
|---|---|---:|---:|---:|---:|---|
| (0.45, 3) | all | 10 | 44 | 50 | 43 | inconclusive |
| (0.45, 3) | without GSE147740 | 10 | 43 | 50 | 42 | inconclusive |
| (0.45, 30) | all | 10 | 44 | 50 | 43 | inconclusive |
| (0.45, 30) | without GSE147740 | 10 | 43 | 50 | 42 | inconclusive |
| (0.80, 10) | all | 10 | 44 | 50 | 43 | no useful graph effect |
| (0.80, 10) | without GSE147740 | 10 | 43 | 50 | 42 | inconclusive |

### Every sweep-control contrast

| Family | Scope | Control | Cohort-equal control − real | 90% CI | 95% CI | p (Holm unless shuffled) |
|---|---|---|---:|---|---|---:|
| (0.45, 3) | all | gcn_rewired | 0.008 | [-0.2790, 0.2954] | [-0.3363, 0.3527] | 1.0000 |
| (0.45, 3) | all | gcn_er | -0.147 | [-0.4203, 0.1259] | [-0.4749, 0.1804] | 1.0000 |
| (0.45, 3) | all | gcn_empty | -0.105 | [-0.3901, 0.1796] | [-0.4470, 0.2365] | 1.0000 |
| (0.45, 3) | without GSE147740 | gcn_rewired | -0.023 | [-0.3123, 0.2660] | [-0.3701, 0.3238] | 1.0000 |
| (0.45, 3) | without GSE147740 | gcn_er | -0.189 | [-0.4611, 0.0837] | [-0.5155, 0.1381] | 0.7515 |
| (0.45, 3) | without GSE147740 | gcn_empty | -0.115 | [-0.4095, 0.1785] | [-0.4682, 0.2373] | 1.0000 |
| (0.45, 30) | all | gcn_rewired | 0.325 | [0.1230, 0.5268] | [0.0826, 0.5671] | 0.0293 |
| (0.45, 30) | all | gcn_er | 0.305 | [0.0238, 0.5863] | [-0.0324, 0.6425] | 0.1505 |
| (0.45, 30) | all | gcn_empty | 0.041 | [-0.1594, 0.2407] | [-0.1993, 0.2807] | 0.7341 |
| (0.45, 30) | without GSE147740 | gcn_rewired | 0.321 | [0.1154, 0.5262] | [0.0744, 0.5672] | 0.0359 |
| (0.45, 30) | without GSE147740 | gcn_er | 0.340 | [0.0679, 0.6119] | [0.0135, 0.6662] | 0.0833 |
| (0.45, 30) | without GSE147740 | gcn_empty | 0.072 | [-0.1282, 0.2713] | [-0.1681, 0.3112] | 0.5501 |
| (0.80, 10) | all | gcn_rewired | -0.034 | [-0.2390, 0.1705] | [-0.2798, 0.2114] | 1.0000 |
| (0.80, 10) | all | gcn_er | -0.011 | [-0.2209, 0.1992] | [-0.2628, 0.2412] | 1.0000 |
| (0.80, 10) | all | gcn_empty | -0.102 | [-0.2995, 0.0963] | [-0.3390, 0.1359] | 1.0000 |
| (0.80, 10) | without GSE147740 | gcn_rewired | -0.015 | [-0.2204, 0.1894] | [-0.2613, 0.2303] | 1.0000 |
| (0.80, 10) | without GSE147740 | gcn_er | -0.037 | [-0.2463, 0.1715] | [-0.2881, 0.2132] | 1.0000 |
| (0.80, 10) | without GSE147740 | gcn_empty | -0.100 | [-0.3019, 0.1012] | [-0.3421, 0.1415] | 1.0000 |

## Descriptive first-party comparisons with same-run ElasticNet

These are cohort-equal contrasts using the same cluster-based uncertainty estimate. Positive differences favor the real-graph neural model. They are secondary comparisons, not the graph-control family reading. Seeds and scopes are defined above; no sensitivity replaces its primary result.

| Family | Scope | Cohort-equal ElasticNet − real graph | 95% CI |
|---|---|---:|---|
| PNA | all | -1.155 | [-1.7162, -0.5931] |
| PNA | without GSE147740 | -1.117 | [-1.7007, -0.5333] |
| GAT | all | -1.183 | [-1.7417, -0.6238] |
| GAT | without GSE147740 | -1.114 | [-1.7002, -0.5283] |
| GIN | all | -1.200 | [-1.7239, -0.6753] |
| GIN | without GSE147740 | -1.187 | [-1.7281, -0.6454] |
| GraphSAGE | all | -1.067 | [-1.4465, -0.6882] |
| GraphSAGE | without GSE147740 | -0.982 | [-1.3432, -0.6201] |
| RGCN | all | -0.975 | [-1.3661, -0.5835] |
| RGCN | without GSE147740 | -0.919 | [-1.3024, -0.5357] |
| RGCN seeds 1–2 sensitivity | all | -1.029 | [-1.5010, -0.5573] |
| RGCN seeds 1–2 sensitivity | without GSE147740 | -0.958 | [-1.4052, -0.5117] |
| (0.45, 3) | all | -1.073 | [-1.3935, -0.7524] |
| (0.45, 3) | without GSE147740 | -1.052 | [-1.3783, -0.7255] |
| (0.45, 30) | all | -0.927 | [-1.2321, -0.6218] |
| (0.45, 30) | without GSE147740 | -0.865 | [-1.1458, -0.5840] |
| (0.80, 10) | all | -1.069 | [-1.3801, -0.7584] |
| (0.80, 10) | without GSE147740 | -1.037 | [-1.3468, -0.7267] |

## Published-model comparisons on Kaggle

Every computed pair uses 37 studies, 3,707 samples, and five completed outer folds; the interval uses fold clustering with four degrees of freedom. Published models have one run per arm, so no across-seed SD is available. Positive reference-minus-model differences favor the model named on the left. Readings require both the study-equal 95% CI and the >0.35-year pooled-gap rule; they are descriptive and unadjusted for multiplicity.

P6 ElasticNet means the shared inner-train/validation-selected baseline. Refit ElasticNet means outer-train rows, inner five-fold CV, then refit. MLP ensemble means the source-reported AltumAge-style MLP seed ensemble. These identities are preserved below.

| Model arm | Reference | Study-equal reference − model | 95% CI | Pooled reference − model | Fixed reading |
|---|---|---:|---|---:|---|
| GraphAge (real graph) | GraphAge (rewired graph) | 0.423 | [-0.720, 1.565] | 0.182 | no clear difference |
| GraphAge (real graph) | GraphAge (no edges) | — | — | — | not computed: GraphAge (no edges) has no finished run |
| GraphAge (real graph) | P6 ElasticNet | -0.042 | [-1.034, 0.949] | -0.805 | no clear difference |
| GraphAge (rewired graph) | P6 ElasticNet | -0.465 | [-2.531, 1.601] | -0.987 | no clear difference |
| GraphAge (no edges) | P6 ElasticNet | — | — | — | not computed: GraphAge (no edges) has no finished run |
| GraphAge (real graph) | LightGBM | 0.883 | [-0.302, 2.068] | -0.045 | no clear difference |
| GraphAge (real graph) | MLP ensemble | 1.455 | [-0.810, 3.719] | 0.612 | no clear difference |
| GraphAge (real graph) | Refit ElasticNet | 1.167 | [-2.969, 5.303] | 0.045 | no clear difference |
| RelAge-GNN (real graph) | RelAge-GNN (no edges) | 4.656 | [2.362, 6.950] | 5.169 | model better |
| RelAge-GNN (real graph) | P6 ElasticNet | -0.807 | [-2.418, 0.804] | -0.740 | no clear difference |
| RelAge-GNN (no edges) | P6 ElasticNet | -5.463 | [-6.749, -4.177] | -5.909 | model worse |
| RelAge-GNN (real graph) | LightGBM | 0.118 | [-2.824, 3.060] | 0.020 | no clear difference |
| RelAge-GNN (real graph) | MLP ensemble | 0.690 | [-1.751, 3.132] | 0.676 | no clear difference |
| RelAge-GNN (real graph) | Refit ElasticNet | 0.403 | [-5.090, 5.895] | 0.110 | no clear difference |
| graphage-seq (real graph) | graphage-seq (no edges) | 3.151 | [1.098, 5.205] | 4.297 | model better |
| graphage-seq (real graph) | P6 ElasticNet | -0.787 | [-1.552, -0.022] | -0.356 | model worse |
| graphage-seq (no edges) | P6 ElasticNet | -3.938 | [-5.980, -1.897] | -4.654 | model worse |
| graphage-seq (real graph) | LightGBM | 0.138 | [-1.925, 2.201] | 0.403 | no clear difference |
| graphage-seq (real graph) | MLP ensemble | 0.710 | [-1.514, 2.933] | 1.060 | no clear difference |
| graphage-seq (real graph) | Refit ElasticNet | 0.422 | [-4.381, 5.225] | 0.493 | no clear difference |

### Model-level MAE scales

Pooled MAE weights samples; study-equal MAE weights studies. Baseline rows shared by the three analyses are displayed once. A single reported aggregate is not an across-seed mean ± SD.

| Model | Pooled MAE (years) | Study-equal MAE (years) |
|---|---:|---:|
| MLP ensemble | 6.812 | 7.262 |
| P6 ElasticNet | 5.396 | 5.765 |
| Refit ElasticNet | 6.246 | 6.974 |
| GraphAge (real graph) | 6.201 | 5.807 |
| GraphAge (rewired graph) | 6.383 | 6.229 |
| LightGBM | 6.156 | 6.690 |
| RelAge-GNN (no edges) | 11.305 | 11.227 |
| RelAge-GNN (real graph) | 6.136 | 6.571 |
| graphage-seq (no edges) | 10.050 | 9.703 |
| graphage-seq (real graph) | 5.753 | 6.552 |

### Recorded incomplete and potentially capped runs

These statuses are source-reported from the permitted final analysis tables, not regenerated from training logs. No completed cap-200 sensitivity is established by this record.

| Published model | Arm | Fold | Status / original chosen epoch | Original epochs run |
|---|---|---:|---|---:|
| GraphAge | none | 0 | not trained (stall rule) | — |
| GraphAge | none | 1 | not trained (stall rule) | — |
| GraphAge | none | 2 | not trained (stall rule) | — |
| GraphAge | none | 3 | not trained (stall rule) | — |
| GraphAge | none | 4 | not trained (stall rule) | — |
| RelAge-GNN | none | 0 | Possibly capped; chosen epoch 99 | 100 |
| RelAge-GNN | real | 1 | Possibly capped; chosen epoch 95 | 100 |
| graphage-seq | real | 0 | Possibly capped; chosen epoch 100 | 100 |
| graphage-seq | none | 4 | Possibly capped; chosen epoch 97 | 100 |

## Audit scope

Numerical source: [carbon_historical_breadth_provenance_20261208.json](../carbon_historical_breadth_provenance_20261208.json), SHA256 `a9f791895167fbb0004341fc31f3b766d61b2d7e4ac27dceb71febd1a9f7118b`. The insert and this table file have a separate claim ledger in `codex_historical_breadth_insert_provenance_20261208.json`.

The original independent review and its focused follow-up verified the underlying arithmetic and input hashes. This rendering adds no model fitting, preprocessing, outcome queries, or revised decision rule. P9 attributions and enrichment inputs retain the source-reported limitations described in the insert. All 15 RGCN GNNExplainer failures remain disclosed. Laplacian/E2G variability describes correlated inner-validation units only.


---
Browser copy: only link destinations and the presentation of retained audit-file references differ from the [original companion](../codex_historical_breadth_tables_20261208.md). Scientific text and tables are unchanged.
