# Do Graphs Help Epigenetic Clocks? Milestone results draft

Authors: Anna Chukaeva, Taehwan (Leonardo) Kim, Zhiyun Ren.

Prepared by zr from repository snapshot `e18514d9a3620bd8386a676ef008e9225b750066`. Draft for team review; Leonardo review pending. This is a results-section draft, not a submitted or approved report.

## Research question and current answer

We test whether graph neural networks predict age from DNA methylation more accurately than strong nongraph baselines when entire studies are held out, and whether their performance depends on the biological or co-methylation edges. Completed experiments include our GCN, PNA, GAT, GIN, GraphSAGE and typed RGCN controls (P1, P2, P7), plus published GraphAge, RelAge-GNN and graphage-seq implementations on their own data under leave-study-out evaluation (P3-P5), next to matched baselines (P6).

The default GCN experiment supports no useful graph effect within its prespecified equivalence margin and setting. The other architecture families are inconclusive under the same family-level rule. RelAge-GNN and graphage-seq perform better with their real graphs than without edges under their tested released settings, but this does not establish that their real edges beat randomized edges, or that they beat ElasticNet. GraphAge real versus rewired gives no clear difference. These conclusions apply to the evaluated settings; they are not a general statement about graph learning or aging biology.

## Evaluation and reading rules

ComputAgeBench uses 7,418 training samples from 46 studies grouped into 44 cohorts after donor-overlap checks. Five outer folds hold out whole cohorts. Per fold, CpG selection (2,000 features), imputation, standardization and co-methylation graphs use inner-training rows only. Whole-cohort validation selects the epoch or baseline hyperparameter. P1 uses 10 split/model seeds; P2 and P7 architectures use 3. The real, degree-preserving rewired, Erdos-Renyi and empty graphs share model seeds within each architecture. RGCN applies controls separately to its co-methylation, same-gene and STRING relations; relation-label shuffling is secondary.

P3-P6 use the fixed seed-0 five-fold study split of Kaggle all-organs4 (3,707 samples, 37 studies). Each published-model arm has one run per fold, with whole-study inner validation. This reused dataset is third-party-imputed, includes disease cases, and overlaps ComputAgeBench by 618 samples; it is not a healthy-only or independent external test. Dataset counts and limitations: [project guide](../../../docs/PROJECT.md), sections 4 and 7; split and model rules: [protocol](../../plan/protocol_p1.md), sections 1-6 and dated amendments in section 8.

**Keep scales separate.** Pooled MAE weights samples equally; cohort-mean MAE weights held-out cohorts equally. Table A reports pooled MAE, averaged over seeds with SD. Tables B-C use cohort-mean differences for inference. For our GNNs, d = MAE(control) - MAE(real), so positive favors the real graph. The primary test uses two-way clustering by cohort and (seed, fold), with Holm correction across the three controls in each family. A family helps/hurts only when all three corrected tests support that direction. Otherwise all three 90% CIs must lie within +/-0.3 years to support no useful graph effect; all remaining cases are inconclusive. Three-seed families have limited power. Baseline comparisons are descriptive, without a multiplicity claim.

For P3-P5, d = MAE(reference) - MAE(model). The study-mean 95% CI uses outer-fold-clustered uncertainty, with five clusters and four degrees of freedom. A directional reading also requires a pooled-MAE difference strictly greater than 0.35 years in the same direction. Otherwise report no clear difference, never equivalence. These comparisons are descriptive and not multiplicity-corrected. See protocol section 8, 2026-10-15 13:14 amendment. All tables round to three decimals; decisions use unrounded source values.

## A. Our models: descriptive pooled MAE

ComputAgeBench; all five LSO folds; years, mean +/- SD across the named seeds. Each architecture is compared with the ElasticNet from its own run. P1's baseline is repeated for context, not an independent run for every row.

| Step / model | Seeds | Real graph | Rewired | ER | No edges | Same-run ElasticNet | Source records |
|---|---:|---:|---:|---:|---:|---:|---|
| P1 / GCN | 10 | 4.416 +/- 0.349 | 4.455 +/- 0.449 | 4.552 +/- 0.470 | 4.576 +/- 0.714 | 3.353 +/- 0.120 | [metrics_summary.csv record 2](../../../results/gnn_pilot_p1/metrics_summary.csv); [metrics_summary.csv record 5](../../../results/gnn_pilot_p1/metrics_summary.csv); [metrics_summary.csv record 4](../../../results/gnn_pilot_p1/metrics_summary.csv); [metrics_summary.csv record 3](../../../results/gnn_pilot_p1/metrics_summary.csv); [metrics_summary.csv record 1](../../../results/gnn_pilot_p1/metrics_summary.csv) |
| P2 / PNA | 3 | 4.724 +/- 0.071 | 4.450 +/- 0.316 | 4.706 +/- 0.359 | 4.338 +/- 0.459 | 3.419 +/- 0.173 | [metrics_summary.csv record 2](../../../results/gnn_pilot_p2/metrics_summary.csv); [metrics_summary.csv record 5](../../../results/gnn_pilot_p2/metrics_summary.csv); [metrics_summary.csv record 4](../../../results/gnn_pilot_p2/metrics_summary.csv); [metrics_summary.csv record 3](../../../results/gnn_pilot_p2/metrics_summary.csv); [metrics_summary.csv record 1](../../../results/gnn_pilot_p2/metrics_summary.csv) |
| P7 / GAT | 3 | 4.913 +/- 0.502 | 4.866 +/- 0.387 | 4.983 +/- 0.744 | 4.883 +/- 0.578 | 3.419 +/- 0.173 | [metrics_summary.csv record 2](../../../results/gnn_pilot_p7/metrics_summary.csv); [metrics_summary.csv record 5](../../../results/gnn_pilot_p7/metrics_summary.csv); [metrics_summary.csv record 4](../../../results/gnn_pilot_p7/metrics_summary.csv); [metrics_summary.csv record 3](../../../results/gnn_pilot_p7/metrics_summary.csv); [metrics_summary.csv record 1](../../../results/gnn_pilot_p7/metrics_summary.csv) |
| P7 / GIN | 3 | 4.566 +/- 0.085 | 5.245 +/- 0.803 | 4.974 +/- 0.360 | 4.351 +/- 0.222 | 3.419 +/- 0.173 | [metrics_summary.csv record 6](../../../results/gnn_pilot_p7/metrics_summary.csv); [metrics_summary.csv record 9](../../../results/gnn_pilot_p7/metrics_summary.csv); [metrics_summary.csv record 8](../../../results/gnn_pilot_p7/metrics_summary.csv); [metrics_summary.csv record 7](../../../results/gnn_pilot_p7/metrics_summary.csv); [metrics_summary.csv record 1](../../../results/gnn_pilot_p7/metrics_summary.csv) |
| P7 / SAGE | 3 | 4.754 +/- 0.562 | 4.396 +/- 0.417 | 4.454 +/- 0.143 | 4.718 +/- 0.392 | 3.419 +/- 0.173 | [metrics_summary.csv record 10](../../../results/gnn_pilot_p7/metrics_summary.csv); [metrics_summary.csv record 13](../../../results/gnn_pilot_p7/metrics_summary.csv); [metrics_summary.csv record 12](../../../results/gnn_pilot_p7/metrics_summary.csv); [metrics_summary.csv record 11](../../../results/gnn_pilot_p7/metrics_summary.csv); [metrics_summary.csv record 1](../../../results/gnn_pilot_p7/metrics_summary.csv) |
| P7 / RGCN | 3 | 4.625 +/- 0.561 | 4.673 +/- 0.389 | 4.685 +/- 0.569 | 4.583 +/- 0.494 | 3.419 +/- 0.173 | [metrics_summary.csv record 2](../../../results/gnn_pilot_lk_p7_rgcn/metrics_summary.csv); [metrics_summary.csv record 5](../../../results/gnn_pilot_lk_p7_rgcn/metrics_summary.csv); [metrics_summary.csv record 4](../../../results/gnn_pilot_lk_p7_rgcn/metrics_summary.csv); [metrics_summary.csv record 3](../../../results/gnn_pilot_lk_p7_rgcn/metrics_summary.csv); [metrics_summary.csv record 1](../../../results/gnn_pilot_lk_p7_rgcn/metrics_summary.csv) |

These pooled values do not substitute for the cohort-level family tests below. The real-graph models have higher pooled MAE than their same-run ElasticNet baselines in these runs; uncertainty and formal comparisons must be read on their specified scale.

## B. Primary graph-control tests

ComputAgeBench LSO, all 44 cohorts, seeds as Table A. Differences and intervals are cohort-mean years. Each row includes the cluster-robust 95% CI and the 90% equivalence CI; p is Holm-adjusted within architecture. The family reading is repeated for all its controls.

| Model | Control | d | 95% CI | 90% CI | Holm p | Within margin? | Family reading | Source |
|---|---|---:|---|---|---:|---|---|---|
| GCN | gcn_empty | -0.029 | [-0.210, 0.151] | [-0.180, 0.121] | 1.000 | True | no useful graph effect (within this run) | [paired_controls_cohort_p1.csv record 2](../../../results/paired_controls_cohort_p1.csv) |
| GCN | gcn_er | 0.110 | [-0.069, 0.289] | [-0.039, 0.259] | 0.666 | True | no useful graph effect (within this run) | [paired_controls_cohort_p1.csv record 4](../../../results/paired_controls_cohort_p1.csv) |
| GCN | gcn_rewired | 0.041 | [-0.184, 0.266] | [-0.146, 0.229] | 1.000 | True | no useful graph effect (within this run) | [paired_controls_cohort_p1.csv record 6](../../../results/paired_controls_cohort_p1.csv) |
| PNA | pna_empty | -0.312 | [-0.698, 0.074] | [-0.629, 0.005] | 0.315 | False | inconclusive | [paired_controls_cohort_p2.csv record 2](../../../results/paired_controls_cohort_p2.csv) |
| PNA | pna_er | -0.122 | [-0.671, 0.428] | [-0.573, 0.329] | 0.642 | False | inconclusive | [paired_controls_cohort_p2.csv record 4](../../../results/paired_controls_cohort_p2.csv) |
| PNA | pna_rewired | -0.300 | [-0.844, 0.244] | [-0.747, 0.147] | 0.514 | False | inconclusive | [paired_controls_cohort_p2.csv record 6](../../../results/paired_controls_cohort_p2.csv) |
| GAT | gat_empty | -0.144 | [-0.730, 0.441] | [-0.625, 0.337] | 1.000 | False | inconclusive | [paired_controls_cohort_p7.csv record 2](../../../results/paired_controls_cohort_p7.csv) |
| GAT | gat_er | -0.003 | [-0.478, 0.472] | [-0.393, 0.387] | 1.000 | False | inconclusive | [paired_controls_cohort_p7.csv record 4](../../../results/paired_controls_cohort_p7.csv) |
| GAT | gat_rewired | 0.370 | [-0.218, 0.958] | [-0.112, 0.853] | 0.594 | False | inconclusive | [paired_controls_cohort_p7.csv record 6](../../../results/paired_controls_cohort_p7.csv) |
| GIN | gin_empty | -0.576 | [-1.049, -0.102] | [-0.964, -0.187] | 0.062 | False | inconclusive | [paired_controls_cohort_p7.csv record 9](../../../results/paired_controls_cohort_p7.csv) |
| GIN | gin_er | -0.260 | [-0.872, 0.352] | [-0.762, 0.242] | 0.755 | False | inconclusive | [paired_controls_cohort_p7.csv record 11](../../../results/paired_controls_cohort_p7.csv) |
| GIN | gin_rewired | 0.093 | [-0.192, 0.377] | [-0.141, 0.326] | 0.755 | False | inconclusive | [paired_controls_cohort_p7.csv record 13](../../../results/paired_controls_cohort_p7.csv) |
| SAGE | sage_empty | -0.142 | [-0.368, 0.083] | [-0.328, 0.043] | 0.197 | False | inconclusive | [paired_controls_cohort_p7.csv record 16](../../../results/paired_controls_cohort_p7.csv) |
| SAGE | sage_er | -0.212 | [-0.431, 0.007] | [-0.391, -0.032] | 0.113 | False | inconclusive | [paired_controls_cohort_p7.csv record 18](../../../results/paired_controls_cohort_p7.csv) |
| SAGE | sage_rewired | -0.342 | [-0.630, -0.054] | [-0.578, -0.105] | 0.070 | False | inconclusive | [paired_controls_cohort_p7.csv record 20](../../../results/paired_controls_cohort_p7.csv) |
| RGCN | rgcn_typed_empty | -0.046 | [-0.289, 0.196] | [-0.245, 0.152] | 1.000 | True | inconclusive | [paired_controls_cohort_lk_p7_rgcn.csv record 2](../../../results/paired_controls_cohort_lk_p7_rgcn.csv) |
| RGCN | rgcn_typed_er | -0.016 | [-0.503, 0.472] | [-0.416, 0.385] | 1.000 | False | inconclusive | [paired_controls_cohort_lk_p7_rgcn.csv record 4](../../../results/paired_controls_cohort_lk_p7_rgcn.csv) |
| RGCN | rgcn_typed_rewired | 0.206 | [-0.032, 0.443] | [0.011, 0.400] | 0.254 | False | inconclusive | [paired_controls_cohort_lk_p7_rgcn.csv record 6](../../../results/paired_controls_cohort_lk_p7_rgcn.csv) |

P1 supports equivalence only for this default GCN, selected features, graph construction, dataset and LSO design. No other architecture family meets the full equivalence rule. RGCN's relation-shuffled arm is secondary and does not establish that relation labels carry no information.

### Sensitivity: omit GSE147740

The following secondary readings use 43 cohorts, with the same seed counts as the primary analysis. They do not replace or change any all-cohort conclusion:

- GCN: no useful graph effect (within this run); [paired_controls_cohort_p1.csv record 17](../../../results/paired_controls_cohort_p1.csv); [paired_controls_cohort_p1.csv record 19](../../../results/paired_controls_cohort_p1.csv); [paired_controls_cohort_p1.csv record 21](../../../results/paired_controls_cohort_p1.csv).
- PNA: inconclusive; [paired_controls_cohort_p2.csv record 9](../../../results/paired_controls_cohort_p2.csv); [paired_controls_cohort_p2.csv record 11](../../../results/paired_controls_cohort_p2.csv); [paired_controls_cohort_p2.csv record 13](../../../results/paired_controls_cohort_p2.csv).
- GAT: inconclusive; [paired_controls_cohort_p7.csv record 23](../../../results/paired_controls_cohort_p7.csv); [paired_controls_cohort_p7.csv record 25](../../../results/paired_controls_cohort_p7.csv); [paired_controls_cohort_p7.csv record 27](../../../results/paired_controls_cohort_p7.csv).
- GIN: inconclusive; [paired_controls_cohort_p7.csv record 30](../../../results/paired_controls_cohort_p7.csv); [paired_controls_cohort_p7.csv record 32](../../../results/paired_controls_cohort_p7.csv); [paired_controls_cohort_p7.csv record 34](../../../results/paired_controls_cohort_p7.csv).
- SAGE: inconclusive; [paired_controls_cohort_p7.csv record 37](../../../results/paired_controls_cohort_p7.csv); [paired_controls_cohort_p7.csv record 39](../../../results/paired_controls_cohort_p7.csv); [paired_controls_cohort_p7.csv record 41](../../../results/paired_controls_cohort_p7.csv).
- RGCN: inconclusive; [paired_controls_cohort_lk_p7_rgcn.csv record 11](../../../results/paired_controls_cohort_lk_p7_rgcn.csv); [paired_controls_cohort_lk_p7_rgcn.csv record 13](../../../results/paired_controls_cohort_lk_p7_rgcn.csv); [paired_controls_cohort_lk_p7_rgcn.csv record 15](../../../results/paired_controls_cohort_lk_p7_rgcn.csv).

## C. GCN graph-construction sweep

ComputAgeBench LSO, 10 seeds and five folds per cell. P1 (threshold 0.45, partner cap 10) is the existing reference, not a rerun. Each cell compares real GCN against its own controls. The cap applies before symmetrization, so it is not a strict maximum final degree. No multiplicity correction is made across sweep cells. The sweep design was recorded before its runs but remained pending Leonardo review in the protocol snapshot.

| Threshold / cap | Cohorts | Control | d (cohort-mean years) | 90% CI | Holm p | Cell reading | Source |
|---|---|---|---:|---|---:|---|---|
| 0.45 / 10 | all | gcn_empty | -0.029 | [-0.180, 0.121] | 1.000 | no useful graph effect | [sweep_lk_p7_sweep.csv record 2](../../../results/sweep_lk_p7_sweep.csv) |
| 0.45 / 10 | all | gcn_er | 0.110 | [-0.039, 0.259] | 0.666 | no useful graph effect | [sweep_lk_p7_sweep.csv record 3](../../../results/sweep_lk_p7_sweep.csv) |
| 0.45 / 10 | all | gcn_rewired | 0.041 | [-0.146, 0.229] | 1.000 | no useful graph effect | [sweep_lk_p7_sweep.csv record 4](../../../results/sweep_lk_p7_sweep.csv) |
| 0.45 / 10 | without GSE147740 | gcn_empty | -0.041 | [-0.195, 0.113] | 1.000 | no useful graph effect | [sweep_lk_p7_sweep.csv record 6](../../../results/sweep_lk_p7_sweep.csv) |
| 0.45 / 10 | without GSE147740 | gcn_er | 0.120 | [-0.028, 0.269] | 0.541 | no useful graph effect | [sweep_lk_p7_sweep.csv record 7](../../../results/sweep_lk_p7_sweep.csv) |
| 0.45 / 10 | without GSE147740 | gcn_rewired | 0.058 | [-0.126, 0.242] | 1.000 | no useful graph effect | [sweep_lk_p7_sweep.csv record 8](../../../results/sweep_lk_p7_sweep.csv) |
| 0.45 / 3 | all | gcn_empty | -0.105 | [-0.390, 0.180] | 1.000 | inconclusive | [sweep_lk_p7_sweep.csv record 10](../../../results/sweep_lk_p7_sweep.csv) |
| 0.45 / 3 | all | gcn_er | -0.147 | [-0.420, 0.126] | 1.000 | inconclusive | [sweep_lk_p7_sweep.csv record 11](../../../results/sweep_lk_p7_sweep.csv) |
| 0.45 / 3 | all | gcn_rewired | 0.008 | [-0.279, 0.295] | 1.000 | inconclusive | [sweep_lk_p7_sweep.csv record 12](../../../results/sweep_lk_p7_sweep.csv) |
| 0.45 / 3 | without GSE147740 | gcn_empty | -0.115 | [-0.409, 0.179] | 1.000 | inconclusive | [sweep_lk_p7_sweep.csv record 14](../../../results/sweep_lk_p7_sweep.csv) |
| 0.45 / 3 | without GSE147740 | gcn_er | -0.189 | [-0.461, 0.084] | 0.751 | inconclusive | [sweep_lk_p7_sweep.csv record 15](../../../results/sweep_lk_p7_sweep.csv) |
| 0.45 / 3 | without GSE147740 | gcn_rewired | -0.023 | [-0.312, 0.266] | 1.000 | inconclusive | [sweep_lk_p7_sweep.csv record 16](../../../results/sweep_lk_p7_sweep.csv) |
| 0.8 / 10 | all | gcn_empty | -0.102 | [-0.300, 0.096] | 1.000 | no useful graph effect | [sweep_lk_p7_sweep.csv record 18](../../../results/sweep_lk_p7_sweep.csv) |
| 0.8 / 10 | all | gcn_er | -0.011 | [-0.221, 0.199] | 1.000 | no useful graph effect | [sweep_lk_p7_sweep.csv record 19](../../../results/sweep_lk_p7_sweep.csv) |
| 0.8 / 10 | all | gcn_rewired | -0.034 | [-0.239, 0.171] | 1.000 | no useful graph effect | [sweep_lk_p7_sweep.csv record 20](../../../results/sweep_lk_p7_sweep.csv) |
| 0.8 / 10 | without GSE147740 | gcn_empty | -0.100 | [-0.302, 0.101] | 1.000 | inconclusive | [sweep_lk_p7_sweep.csv record 22](../../../results/sweep_lk_p7_sweep.csv) |
| 0.8 / 10 | without GSE147740 | gcn_er | -0.037 | [-0.246, 0.171] | 1.000 | inconclusive | [sweep_lk_p7_sweep.csv record 23](../../../results/sweep_lk_p7_sweep.csv) |
| 0.8 / 10 | without GSE147740 | gcn_rewired | -0.015 | [-0.220, 0.189] | 1.000 | inconclusive | [sweep_lk_p7_sweep.csv record 24](../../../results/sweep_lk_p7_sweep.csv) |
| 0.45 / 30 | all | gcn_empty | 0.041 | [-0.159, 0.241] | 0.734 | inconclusive | [sweep_lk_p7_sweep.csv record 26](../../../results/sweep_lk_p7_sweep.csv) |
| 0.45 / 30 | all | gcn_er | 0.305 | [0.024, 0.586] | 0.150 | inconclusive | [sweep_lk_p7_sweep.csv record 27](../../../results/sweep_lk_p7_sweep.csv) |
| 0.45 / 30 | all | gcn_rewired | 0.325 | [0.123, 0.527] | 0.029 | inconclusive | [sweep_lk_p7_sweep.csv record 28](../../../results/sweep_lk_p7_sweep.csv) |
| 0.45 / 30 | without GSE147740 | gcn_empty | 0.072 | [-0.128, 0.271] | 0.550 | inconclusive | [sweep_lk_p7_sweep.csv record 30](../../../results/sweep_lk_p7_sweep.csv) |
| 0.45 / 30 | without GSE147740 | gcn_er | 0.340 | [0.068, 0.612] | 0.083 | inconclusive | [sweep_lk_p7_sweep.csv record 31](../../../results/sweep_lk_p7_sweep.csv) |
| 0.45 / 30 | without GSE147740 | gcn_rewired | 0.321 | [0.115, 0.526] | 0.036 | inconclusive | [sweep_lk_p7_sweep.csv record 32](../../../results/sweep_lk_p7_sweep.csv) |

The sparse (0.45, 3) and dense (0.45, 30) cells are inconclusive. The strong-correlation (0.8, 10) cell meets equivalence in the primary analysis at the edge of the margin: its no-edge 90% lower bound is -0.299531 years, near -0.3. That cell is inconclusive without GSE147740. The dense cell has one significant rewired comparison, but the family does not meet the rule that all controls agree. The sweep therefore cannot establish that P1's equivalence conclusion holds across the tested graph constructions. See protocol section 8, 2026-10-24 00:33, 06:46 and 12:08.

## D. Published models under LSO and matched baselines

Kaggle all-organs4, 3,707 samples and 37 studies; fixed seed-0 five-fold LSO; one run per published-model arm/fold. Values below are pooled MAE in years, with no across-seed SD. They must not be compared numerically with Table A as if the datasets and splits were the same.

| Step / model | Pooled MAE | Finished folds | Source |
|---|---:|---:|---|
| P3 / GraphAge (real graph) | 6.201 | 5 | [metrics.csv record 1](../../../results/third_party/graphage_lso/analysis/metrics.csv) |
| P3 / GraphAge (rewired graph) | 6.383 | 5 | [metrics.csv record 2](../../../results/third_party/graphage_lso/analysis/metrics.csv) |
| P4 / RelAge-GNN (real graph) | 6.136 | 5 | [metrics.csv record 1](../../../results/third_party/relage_lso/analysis/metrics.csv) |
| P4 / RelAge-GNN (no edges) | 11.305 | 5 | [metrics.csv record 2](../../../results/third_party/relage_lso/analysis/metrics.csv) |
| P5 / graphage-seq (real graph) | 5.753 | 5 | [metrics.csv record 1](../../../results/third_party/graphage_seq_lso/analysis/metrics.csv) |
| P5 / graphage-seq (no edges) | 10.050 | 5 | [metrics.csv record 2](../../../results/third_party/graphage_seq_lso/analysis/metrics.csv) |
| P6 / AltumAge-style MLP (fit seed 0) | 6.550 | 5 | [metrics.csv record 1](../../../results/graphage_lso_baselines/metrics.csv) |
| P6 / AltumAge-style MLP (fit seed 1) | 7.487 | 5 | [metrics.csv record 2](../../../results/graphage_lso_baselines/metrics.csv) |
| P6 / AltumAge-style MLP (fit seed 2) | 6.947 | 5 | [metrics.csv record 3](../../../results/graphage_lso_baselines/metrics.csv) |
| P6 / AltumAge-style MLP, seed ensemble (fit seed -1) | 6.812 | 5 | [metrics.csv record 4](../../../results/graphage_lso_baselines/metrics.csv) |
| P6 / ElasticNet (fit seed 0) | 5.396 | 5 | [metrics.csv record 5](../../../results/graphage_lso_baselines/metrics.csv) |
| P6 / ElasticNet (outer-train rows, inner 5-fold CV, refit) (fit seed 0) | 6.246 | 5 | [metrics.csv record 6](../../../results/graphage_lso_baselines/metrics.csv) |
| P6 / LightGBM (fit seed 0) | 6.156 | 5 | [metrics.csv record 7](../../../results/graphage_lso_baselines/metrics.csv) |

P6's ordinary ElasticNet and LightGBM use the matched inner-training/validation rows. The separately labeled outer-training refit ElasticNet uses inner cross-validation and refits on outer-training rows; it is not the same fitting regime. MLP fit seeds 0-2 share one outer split; seed -1 denotes the prediction ensemble, not another fit or outer split.

### Fixed-rule paired comparisons

Same Kaggle scope as above. Positive d favors the named model. Pooled d and study-mean d are separate scales. CI is for the study-mean d, clustered by outer fold. Every available comparison fixed in the protocol is included, without ranking or choosing the best control.

| Model | Reference | Folds / samples | Pooled d (years) | Study-mean d (years) | Study-mean 95% CI | Fixed-rule reading | Source |
|---|---|---|---:|---:|---|---|---|
| GraphAge (real graph) | GraphAge (rewired graph) | 5 / 3707 | 0.182 | 0.423 | [-0.720, 1.565] | no clear difference | [paired.csv record 1](../../../results/third_party/graphage_lso/analysis/paired.csv) |
| GraphAge (real graph) | GraphAge (no edges) | 0 / 0 | unavailable | unavailable | unavailable | not computed: GraphAge (no edges) has no finished run | [paired.csv record 2](../../../results/third_party/graphage_lso/analysis/paired.csv) |
| GraphAge (real graph) | ElasticNet | 5 / 3707 | -0.805 | -0.042 | [-1.034, 0.949] | no clear difference | [paired.csv record 3](../../../results/third_party/graphage_lso/analysis/paired.csv) |
| GraphAge (rewired graph) | ElasticNet | 5 / 3707 | -0.987 | -0.465 | [-2.531, 1.601] | no clear difference | [paired.csv record 4](../../../results/third_party/graphage_lso/analysis/paired.csv) |
| GraphAge (no edges) | ElasticNet | 0 / 0 | unavailable | unavailable | unavailable | not computed: GraphAge (no edges) has no finished run | [paired.csv record 5](../../../results/third_party/graphage_lso/analysis/paired.csv) |
| GraphAge (real graph) | LightGBM | 5 / 3707 | -0.045 | 0.883 | [-0.302, 2.068] | no clear difference | [paired.csv record 6](../../../results/third_party/graphage_lso/analysis/paired.csv) |
| GraphAge (real graph) | AltumAge-style MLP, seed ensemble | 5 / 3707 | 0.612 | 1.455 | [-0.810, 3.719] | no clear difference | [paired.csv record 7](../../../results/third_party/graphage_lso/analysis/paired.csv) |
| GraphAge (real graph) | ElasticNet (outer-train rows, inner 5-fold CV, refit) | 5 / 3707 | 0.045 | 1.167 | [-2.969, 5.303] | no clear difference | [paired.csv record 8](../../../results/third_party/graphage_lso/analysis/paired.csv) |
| RelAge-GNN (real graph) | RelAge-GNN (no edges) | 5 / 3707 | 5.169 | 4.656 | [2.362, 6.950] | model better | [paired.csv record 1](../../../results/third_party/relage_lso/analysis/paired.csv) |
| RelAge-GNN (real graph) | ElasticNet | 5 / 3707 | -0.740 | -0.807 | [-2.418, 0.804] | no clear difference | [paired.csv record 2](../../../results/third_party/relage_lso/analysis/paired.csv) |
| RelAge-GNN (no edges) | ElasticNet | 5 / 3707 | -5.909 | -5.463 | [-6.749, -4.177] | model worse | [paired.csv record 3](../../../results/third_party/relage_lso/analysis/paired.csv) |
| RelAge-GNN (real graph) | LightGBM | 5 / 3707 | 0.020 | 0.118 | [-2.824, 3.060] | no clear difference | [paired.csv record 4](../../../results/third_party/relage_lso/analysis/paired.csv) |
| RelAge-GNN (real graph) | AltumAge-style MLP, seed ensemble | 5 / 3707 | 0.676 | 0.690 | [-1.751, 3.132] | no clear difference | [paired.csv record 5](../../../results/third_party/relage_lso/analysis/paired.csv) |
| RelAge-GNN (real graph) | ElasticNet (outer-train rows, inner 5-fold CV, refit) | 5 / 3707 | 0.110 | 0.403 | [-5.090, 5.895] | no clear difference | [paired.csv record 6](../../../results/third_party/relage_lso/analysis/paired.csv) |
| graphage-seq (real graph) | graphage-seq (no edges) | 5 / 3707 | 4.297 | 3.151 | [1.098, 5.205] | model better | [paired.csv record 1](../../../results/third_party/graphage_seq_lso/analysis/paired.csv) |
| graphage-seq (real graph) | ElasticNet | 5 / 3707 | -0.356 | -0.787 | [-1.552, -0.022] | model worse | [paired.csv record 2](../../../results/third_party/graphage_seq_lso/analysis/paired.csv) |
| graphage-seq (no edges) | ElasticNet | 5 / 3707 | -4.654 | -3.938 | [-5.980, -1.897] | model worse | [paired.csv record 3](../../../results/third_party/graphage_seq_lso/analysis/paired.csv) |
| graphage-seq (real graph) | LightGBM | 5 / 3707 | 0.403 | 0.138 | [-1.925, 2.201] | no clear difference | [paired.csv record 4](../../../results/third_party/graphage_seq_lso/analysis/paired.csv) |
| graphage-seq (real graph) | AltumAge-style MLP, seed ensemble | 5 / 3707 | 1.060 | 0.710 | [-1.514, 2.933] | no clear difference | [paired.csv record 5](../../../results/third_party/graphage_seq_lso/analysis/paired.csv) |
| graphage-seq (real graph) | ElasticNet (outer-train rows, inner 5-fold CV, refit) | 5 / 3707 | 0.493 | 0.422 | [-4.381, 5.225] | no clear difference | [paired.csv record 6](../../../results/third_party/graphage_seq_lso/analysis/paired.csv) |

GraphAge's no-edge arm has no finished run under the fixed stall rules, so the absent comparison is not evidence that edges help. RelAge-GNN and graphage-seq real-versus-empty comparisons support their real arms under the tested model/training settings. Randomized-edge controls for those two models are not established by these comparisons. Real-versus-ElasticNet reads no clear difference for GraphAge and RelAge-GNN; graphage-seq reads model worse. The graphage-seq pooled deficit versus ElasticNet is only just above the fixed 0.35-year gate; use the unrounded source. None of these one-run comparisons supports equivalence. P4's training-start/stall/selection amendments and the capped-run limitations remain part of the protocol; these are implementations under documented settings, not claims to reproduce an identical original environment.

## Figures for the report

All figures below already exist; this draft links them without regenerating or changing results.

![Pipeline: inner-training feature selection and graph construction, whole-cohort validation, and held-out LSO evaluation.](../../../figures/fig_pipeline_zr.png)

Pipeline: inner-training feature selection and graph construction, whole-cohort validation, and held-out LSO evaluation.

![P1 primary cohort-level graph-control comparisons, 10 seeds; distinguish equivalence CIs from significance CIs.](../../../figures/fig_graph_controls_cohort_p1.png)

P1 primary cohort-level graph-control comparisons, 10 seeds; distinguish equivalence CIs from significance CIs.

![P2 PNA controls, 3 seeds; inconclusive family reading.](../../../figures/fig_graph_controls_cohort_p2.png)

P2 PNA controls, 3 seeds; inconclusive family reading.

![P7 GAT, GIN and GraphSAGE controls, 3 seeds per architecture; families read separately.](../../../figures/fig_graph_controls_cohort_p7.png)

P7 GAT, GIN and GraphSAGE controls, 3 seeds per architecture; families read separately.

![Typed RGCN controls, 3 seeds; relation-shuffled secondary control is separate from the primary family.](../../../figures/fig_graph_controls_cohort_lk_p7_rgcn.png)

Typed RGCN controls, 3 seeds; relation-shuffled secondary control is separate from the primary family.

![GCN construction sweep with P1 reference; exploratory across cells and pending design review.](../../../figures/fig_sweep_lk_p7_sweep.png)

GCN construction sweep with P1 reference; exploratory across cells and pending design review.

![Age-group pooled MAE per seed averaged over seeds for the five architectures in the subgroup source tables; descriptive, no uncertainty or significance claim.](../../../figures/fig_subsets_zr_age_group.png)

Age-group pooled MAE per seed averaged over seeds for the five architectures in the subgroup source tables; descriptive, no uncertainty or significance claim.

![Platform subgroup errors, same scope and metric as the age plot.](../../../figures/fig_subsets_zr_platform.png)

Platform subgroup errors, same scope and metric as the age plot.

![Cell-type subgroup errors, same scope and metric; no RGCN panel in these inputs.](../../../figures/fig_subsets_zr_celltype.png)

Cell-type subgroup errors, same scope and metric; no RGCN panel in these inputs.

Subgroup captions, input scope and reproducibility details: [zr captions](../../../figures/captions_subsets_zr.md). These subgroup means do not supply per-seed uncertainty or participant counts, so they cannot establish a subgroup-specific effect.

## Limitations, remaining work and review

The evaluated GNNs use default settings rather than a matched tuning budget, so the results do not settle the best attainable performance of each model class. Matched tuning and edge-type ablations remain outstanding. P8 model-head experiments, P9 benchmark AA1/AA2 and explanations, and optional P10 robustness runs are not completed evidence in this draft. Existing within-study reproductions are distinct from these LSO results and were not read for this task.

Before submission, Leonardo should review the result wording, the pending sweep design, the limited P3-P5 fold-cluster uncertainty and cap-related limitations, and the balance of main-text versus appendix tables. The team must confirm the course submission format and assemble the rest of the report. This draft is not a substitute for that review. No new experiment, model selection, protocol change or shared-Drive write was performed.

## Reproduction and provenance

Run `py -3.11 -B reports/milestone/zr/build_milestone_zr.py --check` from the repository root to recompute the draft and validate the saved snapshot. Initial generation refuses to overwrite existing report/audit files. `sources_zr.json` contains SHA-256 source hashes and exact 1-based CSV data-record citations (header excluded). The builder reads fixed aggregate paths only, never predictions, per-epoch logs, watcher logs, weights or authors' code. No ripgrep runtime dependency is needed for this draft builder.
