# External methods that would change the experiment

Literature follow-up, November 7, 2026. This complements [the local audit](review.md). It distinguishes a new modeling mechanism from another configuration of work already completed. These are research proposals, not results on our data or amendments to the analysis protocol.

## Assessment

The literature does not establish that a different off-the-shelf graph clock will beat our matched ElasticNet under leave-study-out evaluation. It does identify distinct mechanisms worth considering: compact nonlinear regression, task-learned feature connectivity, graph-conditioned parameter fitting, and learned methylation representations. The most direct methylation evidence concerns the first and fourth categories; the clearest new graph mechanism is the second.

Existing work already covers multiple message-passing architectures, graph priors, degree/threshold choices, normalization, reliability gates, cell-composition inputs, sparse ElasticNet support, and frozen ElasticNet plus a neural residual. Those should not be presented as newly discovered directions.

## 1. GP-age: compact nonlinear regression on complementary CpGs

GP-age uses age association, methylation range and clustering to select a compact panel, followed by Gaussian-process regression. With the same 80 CpGs, reported median absolute error was 1.89 years versus approximately 2.5 for ElasticNet on a random test split. Separate held-study tests also exist; the headline matched-ElasticNet comparison is not a matched leave-study-out result. The paper additionally evaluates additive splines. [Primary paper, Cell Reports Methods 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10545910/). [Official code, MIT](https://github.com/mirivar/GP-age).

**Project implication:** compare a regularized additive spline model and a compact kernel model with ElasticNet on identical internally selected CpGs. This asks whether useful nonlinearity is primarily within each CpG or in combinations across CpGs. It is different from the neural residual and support-subset experiments already run. It can guide the graph question without requiring a GNN to solve feature selection, nonlinear approximation and optimization simultaneously.

This is not a proposal to replace our MAE endpoint with median error or to use released pretrained predictions as a fair refit baseline. A compact-panel result must be compared with both panel-matched ElasticNet and the existing strong full-panel ElasticNet. A poor kernel result would be limited to its selected panel and tuning budget, not evidence that all nonlinear signal is absent.

## 2. T2G-Former: learn connectivity from the prediction task

T2G-Former learns candidate feature connectivity, combines it with sample-dependent edge weights, and uses column-specific value embeddings. Its four regression benchmarks are ordinary tabular datasets with at most 90 numerical features. XGBoost has lower numerical RMSE on three of the four; this establishes a distinct method, not general superiority. [Primary paper, AAAI 2023](https://arxiv.org/html/2211.16887v2). [Official implementation, MIT](https://github.com/jyansir/t2g-former).

**Project implication:** this is the most distinct next graph architecture. Our GAT already computes sample-dependent attention, but only on supplied edges. The novel question is whether learning which pairs may communicate helps beyond the precomputed co-methylation neighborhood. A small version on the existing support panel is a reasonable scope; the dense attention implementation makes the full 2,000-CpG version substantially more expensive.

Use a matched feature-tokenized predictor without learned graph restrictions and fixed/rewired connectivity controls. Otherwise a gain could come from feature embeddings, additional capacity or tuning rather than learned connections. Model selection must remain within training cohorts.

**Screening limitation:** an interaction model on ElasticNet support can discover interactions only among retained CpGs. For independent centered variables with target `y = x1*x2`, all three pairwise correlations can be zero despite perfect joint predictability. Thus marginal screening can remove interacting features before any model sees them. This mathematical example does not establish that such signals exist in our methylation data. A broader screen would be a separate hypothesis and computational budget.

## 3. GCondNet: use graphs to guide parameter fitting

GCondNet builds one training-sample graph per feature and uses a GNN to condition the predictor's first-layer weights. Its contribution fades during training; inference uses the ordinary predictor. The main experiments cover 12 small, high-dimensional classification datasets, not methylation-age regression or held-study transfer. Improvements with randomized edges also motivate a regularization interpretation. [Primary paper, TMLR 2024](https://arxiv.org/html/2211.06302v4). [Official code](https://github.com/andreimargeloiu/GCondNet).

**Project implication:** this targets how the neural predictor is fitted rather than requiring biological neighbors to exchange methylation values at inference. It is distinct from our graph-Laplacian ElasticNet penalty and graph-smoothed inputs. It is a secondary candidate: the published sample-size regime differs considerably from ours, and a direct port needs a resource assessment. A win over MLP would still need real-versus-random graph controls before attributing it to meaningful relationships.

## 4. Explicit interactions and joint nonlinear feature selection

Hierarchical interaction regression fits sparse main effects and pairwise products, with constraints linking interaction inclusion to main effects. The maintained `hierNet` implementation supports regression; its documentation recommends moderate problems around 100–200 variables. [Primary paper, Annals of Statistics 2013](https://pmc.ncbi.nlm.nih.gov/articles/PMC4527358/). [Author documentation](https://jacobbien.r-universe.dev/hierNet/doc/manual.html).

**Project implication:** a small-panel interaction model can directly test whether pairwise nonadditivity improves transfer. Nonzero interaction coefficients define a predictive interaction network. This is different from connecting CpGs because they correlate. Compare it against an additive model on exactly the same panel. Treat it as a restricted diagnostic, not an exhaustive interaction search.

LassoNet jointly selects variables and fits a nonlinear predictor, using a hierarchy constraint tying each feature's nonlinear weights to its linear skip coefficient. [Primary paper, JMLR 2021](https://jmlr.org/papers/v22/20-848.html). [Official code, MIT](https://github.com/lasso-net/lassonet).

**Novelty qualification:** L1/group sparsity already appears in our proposed work. LassoNet supplies a more principled implementation because a nonlinear branch cannot freely bypass the feature-selection constraint. It is not a wholly new research question, and should rank below mechanisms that have not already been considered.

## 5. GT-Mamba: the most directly relevant newer graph-clock paper

GT-Mamba combines a graph transformer with a global Mamba module on 198 selected CpGs. Five external blood cohorts give sample-weighted MAE 4.434 years; its graph-only and Mamba-only variants give 9.026 and 5.710. Comparators include released clocks, not a freshly matched ElasticNet, and no rewired-graph comparison was identified. These numbers cannot be compared with our benchmark errors. [Primary paper, Bioinformatics 2026](https://pmc.ncbi.nlm.nih.gov/articles/PMC13394493/). [Official code](https://github.com/NENUBioCompute/GT-Mamba).

**Project implication:** this is worth reading before another published-clock reproduction. The new question is whether local graph processing and global cross-CpG processing are complementary. A parameter-matched global-only model and real/rewired local graphs would make that test informative. The existing graphage-seq model supplies DNA-sequence information; that is not the same mechanism as global processing across selected CpGs. The compact panel and biological selection also differ, so an end-to-end gain alone would not isolate the architecture.

The existing related-work document already lists this paper. This review verifies its methods and evaluation rather than claiming it was newly discovered. Use the published table: its AltumAge EPIC entry differs from an older repository README table.

## 6. XAI-AGE: hierarchical biological aggregation

XAI-AGE connects CpGs to genes and Reactome pathways in a constrained hierarchy, aggregating predictions from multiple levels. On a 75%/25% pan-tissue split it reports median absolute error 2.83 versus 3.00 for a same-dataset ElasticNet; a fully connected network performs better than both. The main methods do not establish study-disjoint splitting. [Primary paper, Scientific Reports 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC10789766/). [Official code](https://github.com/Paureel/XAI-AGE).

**Project implication:** constructing compact biological units before higher-level prediction differs from adding gene/STRING edges between individual CpGs. It offers a parameter-constrained representation, not a demonstrated advantage under our evaluation. A matched random grouping hierarchy is necessary to separate useful biology from the regularization provided by sparse connections. This paper is already listed in related work; the mechanism has not been identified as a completed local experiment.

## 7. Candidates that need careful interpretation

PC clocks use principal components followed by ElasticNet to improve measurement reliability. This is different from filtering or gating probes by ICC. Their central evidence concerns repeatability, not beating a matched refitted ElasticNet on unseen studies. [Primary paper, Nature Aging 2022](https://www.nature.com/articles/s43587-022-00248-2). [Official code](https://github.com/MorganLevineLab/PC-Clocks).

Learned methylation representations and foundation models warrant separate assessment of training-data scale, CpG coverage and pretraining overlap. Any access to our held-out cohorts during pretraining changes the evaluation claim even without age labels. Pretraining from scratch on each training fold and using externally pretrained weights answer different questions.

For example, the reviewed MethylGPT preprint uses masked methylation pretraining on 154,063 methylomes and 49,156 CpGs, followed by age fine-tuning on 11,453 multi-tissue samples. Its reported validation median error and missing-data robustness do not establish study-disjoint age performance or nonoverlap with our benchmark. Current checkpoint suitability was not verified. [Primary preprint](https://pmc.ncbi.nlm.nih.gov/articles/PMC11580859/).

GenNet's multi-omics visible networks provide a cohort-wise example of CpG-to-gene aggregation, but the strongest setting includes paired RNA measurements unavailable in our project. That makes it a representation reference rather than an immediate reproduction target. [Primary paper, npj Systems Biology and Applications 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11297229/).

Several generic graph-tabular papers are less direct fits. INCE uses expressive vector-valued feature-pair messages, but dense pair construction is expensive; Table2Graph's real applications are primarily classification/recommendation; TabGSL learns a graph of samples and evaluates classification; GOGGLE is a generative model. Their existence is not evidence that they improve this age-regression problem. [INCE primary paper](https://doi.org/10.1016/j.neunet.2024.106180), [Table2Graph](https://ijcai.org/proceedings/2022/336), [TabGSL](https://arxiv.org/html/2305.15843v1), [GOGGLE official repository](https://github.com/tennisonliu/GOGGLE).

A synthetic benchmark of graph-tabular methods found that predictive training need not recover the generating interactions. Consequently, a useful learned graph should not automatically be interpreted as a biological network. [Primary study, 2025 version](https://arxiv.org/html/2510.04543v1).

Two bibliography leads were not fully verified: the primary full text of [A Network Approach to DNA Methylation Clocks](https://doi.org/10.64898/2026.06.18.733218) was inaccessible, and the methods/performance of [DL-XAI/agingXAI](https://doi.org/10.1038/s41598-025-89646-1) could not be checked because of publisher/PMC access barriers. They are not used as evidence for a matched-baseline advantage here.

## Recommended order

1. **Most informative small experiment:** additive splines versus a compact kernel or explicit-interaction model, with panel-matched ElasticNet and the existing strong ElasticNet as references. This separates per-CpG nonlinearity from additional value in cross-CpG combinations.
2. **Most distinct graph experiment:** a small T2G-Former-style predictor with task-learned connectivity and feature-specific embeddings. Use the approved internal cohort splits and matched controls; do not select a configuration on the outer results already reviewed.
3. **Published graph-clock extension:** GT-Mamba-style local/global processing, with a matched global-only model and ElasticNet. Graph-conditioned weight fitting is another secondary direction after checking computational fit.
4. **Larger research extension:** methylation representation pretraining, contingent on coverage and overlap assessment. Do not equate a pretrained model with a model trained only on our available cohorts.

The novelty check covered the local model code, plans, session logs and earlier audit; absence here means no completed local experiment found, not proof that no teammate has tried it elsewhere. No model jobs were launched, no third-party code was executed, and no protocol rules were changed.
