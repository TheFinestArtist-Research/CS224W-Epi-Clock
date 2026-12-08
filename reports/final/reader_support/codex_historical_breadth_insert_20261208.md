# What the broader historical experiments add

Beyond the P1 GCN experiment discussed above, P2/P7 asked whether the result changed with PNA, GAT, GIN, GraphSAGE, or a relational GCN. These experiments used the ComputAgeBench training data, the same cohort-held-out partitions, and three seeds (0–2), retaining all 44 cohorts. Within each outer fold, screening selected 2,000 CpGs using inner-training data; preprocessing and co-methylation graphs also used only those rows. Validation MAE selected the neural checkpoint. These were fixed-setting architecture comparisons, rather than a completed nested architecture search.

The table reports **pooled sample MAE in years, mean ± sample SD across three seeds**. The reading in the last column instead follows the original **cohort-equal** graph-control test. ElasticNet fitted in the same runs achieved 3.42 ± 0.17 pooled MAE.

| Architecture | Real graph | Rewired | ER | No edges | Primary graph-control reading |
|---|---:|---:|---:|---:|---|
| PNA | 4.72 ± 0.07 | 4.45 ± 0.32 | 4.71 ± 0.36 | 4.34 ± 0.46 | Inconclusive |
| GAT | 4.91 ± 0.50 | 4.87 ± 0.39 | 4.98 ± 0.74 | 4.88 ± 0.58 | Inconclusive |
| GIN | 4.57 ± 0.09 | 5.25 ± 0.80 | 4.97 ± 0.36 | 4.35 ± 0.22 | Inconclusive |
| GraphSAGE | 4.75 ± 0.56 | 4.40 ± 0.42 | 4.45 ± 0.14 | 4.72 ± 0.39 | Inconclusive |
| RGCN | 4.63 ± 0.56 | 4.67 ± 0.39 | 4.68 ± 0.57 | 4.58 ± 0.49 | Inconclusive |

For each architecture, the primary contrast was control MAE minus real-graph MAE, averaged equally across cohorts and seeds. The uncertainty estimate clustered by both seed–fold and cohort; Holm correction covered the three controls within that architecture. The fixed rule required a positive difference and Holm p < 0.05 against every control to conclude that the graph helped. Equivalence required every control's 90% interval to lie inside ±0.3 years. All five architecture families were inconclusive: the experiments established neither the required consistent advantage nor equivalence. The low power of these three-seed comparisons is part of that conclusion. The [complete tables](codex_historical_breadth_tables_20261208.md) retain every control contrast and the sensitivity excluding GSE147740.

RGCN added co-methylation, same-gene/same-chromosome, and STRING relations. Its rewired and ER controls acted separately within each relation. The full three-seed result remains primary; seed 0 real/rewired outcomes had already been seen in the pilot, so we also report the separate seeds 1–2 sensitivity. That sensitivity was inconclusive. Relation-label shuffling kept the CpG pairs and was a secondary comparison outside the three-control Holm family.

The secondary GCN graph-construction sweep used ten seeds per cell. The correlation-threshold/partner-cap settings (0.45, 3) and (0.45, 30) were inconclusive. Only (0.80, 10) met the original ±0.3-year equivalence rule on the full cohort set. Its no-edge 90% interval, [-0.2995, 0.0963] years, was just inside the boundary, and the sensitivity excluding GSE147740 was inconclusive. The cap applies before symmetrization, so it is not a maximum final degree. There was no correction across sweep cells. This is a scoped result for one construction and estimator, not evidence that all graph choices are equivalent.

We also evaluated [GraphAge](https://academic.oup.com/pnasnexus/article/4/6/pgaf177/8156039), [RelAge-GNN](https://arxiv.org/abs/2605.07175), and [Li et al.'s graphage-seq](https://arxiv.org/abs/2605.10541) on the separate Kaggle collection: 37 studies and 3,707 samples, with five leave-study-out folds and one published-model run per arm. Whole studies formed the inner validation set. Validation MAE selected the epoch, with patience 20 and an original cap of 100 epochs. These results therefore have no across-seed SD for the published models.

The fixed published-model rule used the study-equal reference-minus-model MAE difference, with a 95% interval clustered over the five outer folds (four degrees of freedom). “Model better/worse” required that interval to exclude zero and a pooled-MAE gap greater than 0.35 years in the same direction. All pairs were descriptive, without multiplicity correction; “no clear difference” does not establish equivalence.

| Published model, real graph | Pooled MAE (years) | Study-equal MAE (years) | Graph-control reading | Versus P6 ElasticNet | Versus refit ElasticNet |
|---|---:|---:|---|---|---|
| GraphAge | 6.20 | 5.81 | Rewired: no clear difference; no edges: unavailable | no clear difference | no clear difference |
| RelAge-GNN | 6.14 | 6.57 | No edges: model better | no clear difference | no clear difference |
| graphage-seq | 5.75 | 6.55 | No edges: model better | model worse | no clear difference |

The ElasticNet versions are distinct: P6 selected its penalty using the published models' inner-training/validation split; the refit version selected it by inner five-fold CV on all outer-training rows, then refit. For graphage-seq versus P6 ElasticNet, the pooled reference-minus-model gap was -0.356 years and the study-equal 95% interval was [-1.552, -0.022], producing “model worse.” The comparison with refit ElasticNet produced “no clear difference.” All real-graph comparisons with LightGBM and the MLP seed ensemble likewise gave no clear difference. The linked tables include every planned pair, including control arms versus P6 ElasticNet.

RelAge and graphage-seq improved over their empty-edge versions under the fixed rule; this tests removing all edges, not superiority to degree-matched rewiring. GraphAge's no-edge arm had no completed folds because of the recorded stall rule, so that contrast is unavailable. All its completed planned comparisons gave no clear difference. Some original RelAge and graphage-seq runs reached the epoch cap. The audited artifacts do not verify completion of the proposed cap-200 sensitivity; the original outcomes remain the reported results.

Finally, the historical interpretability and graph-prior analyses are exploratory. P9 attribution summaries aggregate source-reported explanations; they do not regenerate checkpoints or rankings. All 15 RGCN GNNExplainer attempts failed and cannot support interpretation. Enrichment calculations were checked from reported counts, while gene rankings, annotations, and universe membership remained source inputs. Laplacian and E2G diagnostics summarize 15 correlated inner-validation units: their SDs are neither SDs across three seed means nor outer-test confidence intervals. These diagnostics can motivate later experiments, but do not supply independent biological validation or confirmatory test-set evidence.


---
Browser copy: only link destinations and the presentation of retained audit-file references differ from the [original companion](../codex_historical_breadth_insert_20261208.md). Scientific text and tables are unchanged.
