# Why the graph clocks have not reliably beaten ElasticNet

Review of the local DBDS project, November 7, 2026. This covers the original P1–P7 results, the local AC P1 replication, the November 4–7 inner-data investigations, the protocol and amendments, and the relevant training/model code. The checkout is at `803b7d9`, with additional uncommitted AC experiments. Older status documents and the October 25 index omit some of this work.

**Main assessment:** the strongest explanatory evidence concerns useful feature selection and regularization. The current neural pipelines struggle to recover the advantage of ElasticNet's compact, jointly selected feature set and stable weight fitting. The tested graphs have not supplied enough reliable additional benefit to compensate. Generalization across studies and unstable validation compound the problem. This does not establish that age prediction is intrinsically linear or that all graph architectures will fail.

## 1. The baseline gap is robust; the graph-equivalence result is less robust

Pooled MAE in years, mean ± SD over ten fold seeds, ComputAgeBench LSO. Models share the 2,000-CpG screen and fitting/validation rows:

| Model | Original P1 | Local AC P1 replication |
|---|---:|---:|
| Matched ElasticNet | 3.353 ± 0.120 | 3.354 ± 0.120 |
| Graph-regularized ElasticNet | 3.351 ± 0.127 | 3.351 ± 0.127 |
| MLP | 4.158 ± 0.404 | 4.239 ± 0.320 |
| GCN with no inter-CpG edges | 4.576 ± 0.714 | 4.599 ± 0.418 |
| GCN with real graph | 4.416 ± 0.349 | 4.562 ± 0.619 |
| GCN with rewired graph | 4.455 ± 0.449 | 4.953 ± 1.153 |

Sources: [original P1](../../../results/gnn_pilot_p1/metrics_summary.csv), [original Graph-EN](../../../results/gnn_pilot_p1_linear/metrics_summary.csv), [AC replication](../../../results/gnn_pilot_ac_p1/metrics_summary.csv).

The AC run is complete: 50 seed/fold units, nine models, 667,620 finite predictions without duplicate model/seed/sample keys. Its first three seeds exactly match `gnn_pilot_ac_p1_s012`; those folders are not independent replications. The full ten-seed extension has no separate session log in this checkout. The recorded settings and row counts match P1; the review does not assume that code/hardware/environment are identical.

On the **cohort-mean** scale, original P1 has ElasticNet 3.945, MLP 4.577, no-edge GCN 4.913 and real GCN 4.942. The AC replication has 3.945, 4.706, 4.959 and 5.221. Almost the entire original one-year GCN deficit remains without inter-CpG message passing. In the replication, the no-edge deficit is still 1.014 years and the real-graph deficit 1.276 years. Real GCN trails ElasticNet in 40/44 cohorts in original P1 and 43/44 in the replication, after averaging over seeds. The problem is broader than one difficult cohort.

Sources: [original cohort comparisons](../../../results/paired_controls_cohort_p1.csv), [replication comparisons](../../../results/paired_controls_cohort_ac_p1.csv). Pooled and cohort-mean errors weight studies differently; their graph-effect point estimates can have different signs.

**Important correction to the overall interpretation:** original P1 meets the protocol's graph-control equivalence criterion within ±0.3 cohort-mean years. The AC replication is **inconclusive**, with these 90% CIs for control minus real: rewired −0.354 to +0.637; ER −0.695 to +0.196; empty −0.676 to +0.153. The original equivalence result remains valid for its run, but it did not reproduce in this additional run. The baseline deficit is substantially more consistent than the estimated graph benefit.

Other completed architectures also have higher pooled error than their matched ElasticNet: PNA 4.724 ± 0.071, GAT 4.913 ± 0.502, GIN 4.566 ± 0.085, GraphSAGE 4.754 ± 0.562 and typed RGCN 4.625 ± 0.561, versus ElasticNet 3.419 ± 0.173 (three fold seeds). Their graph-effect readings are inconclusive, not equivalence. See [P2](../../../results/gnn_pilot_p2/metrics_summary.csv), [P7](../../../results/gnn_pilot_p7/metrics_summary.csv), and [RGCN](../../../results/gnn_pilot_lk_p7_rgcn/metrics_summary.csv).

## 2. The strongest intervention: giving neural models ElasticNet's selected CpGs

November 6 GPU experiment: **mean ± SD of per-unit cohort-mean MAE**, 15 inner scoring units, not the primary outer-LSO metric:

| Arm | MAE, years |
|---|---:|
| ElasticNet, 2,000 screened CpGs | 3.759 ± 1.074 |
| GCN, 2,000 screened CpGs | 4.947 ± 0.890 |
| GCN on ElasticNet's support S | 3.880 ± 1.001 |
| Rewired GCN on S | 4.088 ± 1.010 |
| No-edge GCN on S | 4.175 ± 1.013 |
| MLP on S | 3.603 ± 0.928 |

Restricting the GCN to S removes **89.9% of its observed gap** to ElasticNet: `(4.9473 − 3.8798) / (4.9473 − 3.7592)`. The resulting GCN remains 0.277 years behind the MLP on the same S, winning in only 4/15 units. This strongly suggests that the use of inputs is a major bottleneck before graph reasoning becomes decisive.

The earlier CPU MLP experiment has a valuable control: MLP-S scores 3.713 versus 4.100 for the full MLP, while equally small top-age-correlation and random subsets score 4.120 and 4.342. Thus **which CpGs are retained** matters beyond merely reducing that MLP's input count. ElasticNet's joint selection is more useful than ranking CpGs by their individual age correlation.

Limits: the GCN experiment lacks its own size-matched random/top-correlation controls. Its improvement changes feature identity, graph topology, parameter count and optimization together. The 89.9% is descriptive gap closure, not an identified causal percentage. The 15 units overlap: 38 distinct scored cohorts overall, 1–9 per unit. Their SD is descriptive spread, not independent-replication uncertainty. Compare CPU and GPU models within their own runs.

Sources: [GCN support summary](../../../results/gnn_support_ac/summary.csv), [November 6 log](../../../log/2026-11-06_ac_gnn_support.md), [MLP controls](../../../results/enet_support_ac/summary.csv), [November 4 design](../../../log/2026-11-04_ac_enet_support.md).

## 3. Correlated measurements are not necessarily additional predictive information

Every person has the same training-derived co-methylation topology. A new person supplies their methylation values, not a new graph observation. The graph can help through regularization, denoising or organizing nonlinear interactions, but correlation alone guarantees none of those benefits.

For a simplified linear graph model with fixed propagation matrix P, `prediction = cᵀ P^L x = ((P^L)ᵀ c)ᵀ x`: still a linear predictor. An advantage must come from more suitable restrictions or useful nonlinearities. Gene/STRING graphs add external information, but biological adjacency does not automatically identify interactions useful for predicting chronological age.

The redundancy analysis fits this concern. Across five seed-0 fitting subsets, mean pairwise absolute correlation is 0.343 in S, versus 0.432 in equally sized top-correlation subsets and 0.411 in random subsets. Top-correlation CpGs excluded by ElasticNet often have a close substitute in S: median maximum correlation 0.807, with about 54% at least 0.8. Selecting complementary measurements differs from repeatedly aggregating their strongest correlates.

However, the early explanation that P1 mainly duplicates age signal is incomplete. Removing each CpG's linear age trend leaves 84.5% of residual-graph edges already in P1 (mean Jaccard 0.707, five seed-0 units). P1 edges show substantial co-movement of age-residual study means. They therefore mix shared age signal with other shared variation.

A plausible explanatory model is `CpG value = age component + shared study/cell/technical component + individual noise`. Correlation neighborhoods can share both of the first two components. Averaging neighbors can strengthen useful signal and study-dependent signal together. This is an interpretation consistent with the diagnostics, not an identified causal decomposition.

The existing within/between diagnostic illustrates the mixture. Across five fitting subsets, original CpGs have mean absolute age correlation 0.397 and study-membership variance share 0.543; P1 neighbor means have 0.459 and 0.691. A within-study-centered graph changes topology substantially but yields 0.451 and 0.641. These are fitting-row statistics. Study-membership variance includes actual differences in age distributions, not just unwanted batch effects. No downstream prediction test establishes that the within-study graph helps.

Sources: [redundancy](../../../results/cpg_redundancy_ac/sets.csv), [coverage](../../../results/cpg_redundancy_ac/coverage.csv), [residual-graph correction](../../../log/2026-11-05_ac_residual_graph.md), [within/between graphs](../../../results/within_between_ac/graphs.csv), [reference node statistics](../../../results/within_between_ac/units.csv).

## 4. Subtracting the shared component removes useful information too

The November 7 experiment replaces a selected node's value with its value minus its real-neighbor mean. MLP inner cohort MAE rises from 3.713 to 5.662, a paired increase of 1.949 ± 1.289 years over 15 overlapping units; all units worsen. Rewired-neighbor subtraction scores 3.795, close to the raw-input model. ElasticNet shows the same direction.

This is evidence against treating shared variation as disposable nuisance. The tested operation uses a fixed subtraction coefficient of one, unsigned averaging, and discards the raw feature. It does not test learned gates, keeping raw and neighbor channels together, or a constrained correction that preserves a strong baseline. Nor does it prove the removed component is purely biological age signal: destroying the original representation can hurt for multiple reasons.

The stability work rules out another easy explanation. S does not have consistently higher probe reliability (Zhang ICC is virtually identical), and S-minus-top-correlation probes have more age-adjusted study-offset variance than the reverse set difference. Stability alone does not explain MLP-S's advantage.

Sources: [neighbor experiment](../../../log/2026-11-07_ac_neighbor_resid.md), [paired results](../../../results/neighbor_resid_ac/paired.csv), [stability results](../../../log/2026-11-05_ac_cpg_robustness.md).

## 5. A linear skip is not the fitted ElasticNet

The ordinary GCN has a randomly initialized linear skip, trained jointly with the neural branch using AdamW and squared error. It neither starts at the fitted ElasticNet nor applies its L1 sparsity penalty. Dropout, weight decay and early stopping are different regularization. Representing a linear predictor does not guarantee recovering the sparsely regularized ElasticNet solution.

The default 2,000-node GCN has 132,273 trainable parameters; 128,000 are node embeddings and the node-specific readout. The matched linear model has 2,001 coefficients/intercept, and original P1 ElasticNet retains a mean 562 nonzero CpGs. P1 fitting subsets contain roughly 4,600–5,400 samples from fewer than 44 cohort contexts. Parameter count alone does not establish overfitting; the support-selection intervention is the stronger evidence for an estimation/regularization problem.

The code preserves node identity, uses a node-specific readout, includes residual message updates, and retains raw inputs through the skip. Consequently, global mean pooling erasing CpG identity and smoothing necessarily destroying all raw signal are not accurate explanations of this implementation.

ElasticNet also predicts **Horvath-transformed age**, logarithmic in childhood and linear above age 20, followed by an inverse transform. It already incorporates this particular developmental nonlinearity. "Linear model" does not mean every aspect of the final age prediction is linear.

Sources: [model](../../../src/gnn_models.py), [training](../../../src/train_gnn.py), [age transformation](../../../src/data.py).

**New secondary check:** GNN graph construction discards correlation weights/signs and passes connectivity alone. But rebuilding P1 graphs on the five existing seed-0 inner fitting subsets found only 0.24–2.47% negative edges (mean 1.35%). Sign cancellation is therefore a weak leading explanation by prevalence, although individual edge importance need not follow edge counts. Signed Graph-EN already gave negligible point improvements. This new audit trained/scored no model and loaded no held-out methylation rows; its method and output are saved alongside this review.

## 6. Study shift and validation amplify an existing learning problem

The original three-seed pilot already trails ElasticNet under random donor splits: pooled MAE approximately 2.76 for ElasticNet, 3.26 for MLP and 3.44 for GCN. LSO raises them to 3.42, 4.23 and 4.89. Study shift amplifies the deficit but cannot be its sole cause.

P1 validation contains only 1–10 cohorts. In three units it is GSE147740 alone. A model selected on one unusual cohort can fail on different unseen cohorts. The neural fitting loss weights samples and transformed-age squared error, early stopping weights samples and MAE in years, and the main scientific comparison weights cohorts equally. These are related but different objectives. ElasticNet also has a training/selection/evaluation mismatch, so this fact alone cannot explain its advantage.

Training trajectories are sensitive. Historical same-setting GCN fits differed by 0.16 ± 0.32 pooled years across three seeds, with up to 3.2 years difference in one fold. The AC replication changes the selected epoch in 245/250 comparable neural fits, including MLPs. Therefore, do not attribute all differences to GCN scatter order: environment, numerical and code-path effects are not isolated. The stable ElasticNet results and variable neural outcomes reinforce the need for reliable validation and ensembling.

Raising the epoch cap alone is not supported for the completed in-house runs: P1/P2/P7/RGCN all stopped before the 150-epoch limit. Better stopping and optimizer settings may help, but these fits were not truncated by that cap. Published models' capped fits are a separate issue.

Quantile normalization, cell-composition inputs, probe reliability, gene/STRING priors, graph thresholds/degrees, Graph-EN and modest nested neural tuning have already been explored. None established a reliable GNN win over matched ElasticNet. Normalization helps some LSO point estimates, but was selected after outer results were seen and can also change CpG selection; it remains secondary.

Sources: [pilot](../../../results/gnn_pilot/metrics_summary.csv), [protocol](../../plan/protocol_p1.md), [input comparisons](../../../results/input_ideas/comparisons.csv), [historical log](../../../LOG.md).

## 7. Published graph models answer a different, qualified question

On Kaggle, fixed study-held-out folds and one run per arm, pooled MAE is 5.396 for P6 ElasticNet, 6.201 for GraphAge, 6.136 for RelAge-GNN and 5.753 for graphage-seq. Under the prespecified study-mean CI plus pooled-gap rule, GraphAge and RelAge versus P6 ElasticNet read **no clear difference**. Graphage-seq reads worse, but only narrowly exceeds the 0.35-year pooled threshold and is sensitive to leaving out folds.

RelAge-GNN and graphage-seq perform much better than their own no-edge variants: pooled improvements of 5.169 and 4.297 years. Message passing can matter within a released architecture while the complete model still does not beat strong ElasticNet. Those comparisons alone do not isolate the importance of real edge content. GraphAge's no-edge arm did not train and cannot supply that inference.

A second, refit ElasticNet on those folds scores 6.246. All three real GNNs have lower pooled errors than that version, although no clear advantage under the reading rule. "No graph ever beats a linear model" is too broad: the question is a reliable advantage over the specified strong baseline.

Sources: permitted analysis tables for [GraphAge](../../../results/third_party/graphage_lso/analysis/metrics.csv), [RelAge](../../../results/third_party/relage_lso/analysis/metrics.csv), [graphage-seq](../../../results/third_party/graphage_seq_lso/analysis/metrics.csv), and their adjacent `paired.csv` files. No closed per-epoch logs were used. No P10 rewiring/cap-200 analysis outputs are present locally, so this review does not assert their completion elsewhere.

## 8. Three discriminating next experiments

These are proposals, not protocol changes or jobs launched by this review. New model selection should follow the approved nested plan, without choosing settings on the outer results reviewed here.

1. **Linear optimization sanity check.** Fit a plain linear layer through the neural optimizer/stopping path, alongside ElasticNet and a fit with the same ElasticNet penalized objective. Use identical inputs and target transformations. This asks whether the neural fitting procedure already loses before nonlinear layers or graph edges are added. It is a cheap way to separate regularization/optimization from graph representation.
2. **GCN support content versus reduced capacity.** Add equally sized top-correlation and random subsets alongside S, with empty and real graph arms, the same settings and paired model seeds. If only S helps, useful joint feature selection is implicated; if all subsets help, reducing node-specific parameters or improving conditioning may suffice. Existing MLP controls cannot fully answer this for GCN.
3. **Validation transfer.** Freeze a small model set—ElasticNet, MLP-S, GCN-S-real and GCN-S-empty—and compare model selection from one cohort group against the planned multiple inner cohort rotations, using a separate internal scoring group. Record how often validation improvements reverse on scoring cohorts. This directly probes the failures already seen.

Once the sparse neural baseline is competitive, test whether real edges improve it beyond rewired and empty controls. A small, regularized graph correction that preserves the sparse baseline is reasonable, but **frozen ElasticNet plus a GCN residual is not new**: the original pilot chose zero correction in 13/15 LSO fits, and its two nonzero corrections harmed outer performance. An informative new attempt must change input selection, capacity and validation; it should also fully cross-fit screening/scaling when forming residual targets, not just coefficients. Match an MLP correction or MLP–ElasticNet blend to any GNN correction/blend.

The broader matched search is planned rather than completed in this checkout: several push knobs and sealed push execution remain unimplemented. The small completed tuning studies do not exhaust possible optimization choices.

There is no basis to conclude biological linearity. As context, the primary AltumAge paper reports held-dataset-out MAE 3.194 for its network and 3.204 for its ElasticNet, with 2.934 after averaging predictions. This supports testing complementary errors, but uses a different pan-tissue dataset and does not establish our graph's value. [AltumAge paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC9158789/).

The evidence gives the highest priority to supervised feature selection, regularization and validation transfer. It gives less support to another unrestricted architecture sweep, a larger epoch cap, or discarding all graph-shared signal.
