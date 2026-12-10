# One Week Research Plan for More Accurate Epigenetic Age Prediction

Prepared for Zhiyun Ren and the CS224W Epi Clock team. Draft for team review, November 30, 2026.

## Research idea register

Research ideas have stable identifiers `RI-01` through `RI-17`. They are independent of document section numbers: moving a paragraph or section does not change an idea ID. Use these IDs in code comments, run registries, result tables, daily updates, and the final report. Configuration IDs use `CFG-A` through `CFG-F` (and the explicit fallback `CFG-FB-D`); source citations use `L` or `R`; days and workflow stages retain their own labels. A configuration can implement several ideas, and a control is not automatically a separate research idea.

| Idea ID | Research idea | Status and purpose | Main location |
|---|---|---|---|
| RI-01 | Tuned ElasticNet on matched training rows | Mandatory reference; establishes the accuracy bar | Section 5.1 |
| RI-02 | Compact MLP with matched training choices | Mandatory non-graph reference | Sections 5.1 and 5.3 |
| RI-03 | Compact standalone GNN with factorized readout | Mandatory capacity-controlled graph candidate | Section 5.2 |
| RI-04 | Separate positive and negative message passing | Core candidate; unsigned fallback if implementation fails timing/correctness checks | Sections 5.2 and 5.3 |
| RI-05 | Huber loss in original age units | Core paired training intervention | Section 5.3 |
| RI-06 | Cohort-balanced training weights | Core paired training intervention | Section 5.3 |
| RI-07 | ElasticNet and MLP prediction averaging | Co-primary accuracy comparison | Section 4.4 |
| RI-08 | ElasticNet and GNN prediction averaging | Co-primary accuracy comparison; distinct from correction learning | Section 4.4 |
| RI-09 | Complete frozen MLP plus gated GNN correction | Mandatory test of adding a graph branch without replacing the original NN | Section 5.5 |
| RI-10 | Complete frozen MLP plus gated MLP correction | Mandatory non-graph capacity control for RI-09 | Section 5.5 |
| RI-11 | Frozen tuned ElasticNet plus GNN correction | Mandatory anchored accuracy experiment | Section 5.5 |
| RI-12 | Frozen tuned ElasticNet plus MLP correction | Mandatory non-graph control for RI-11 | Section 5.5 |
| RI-13 | ElasticNet support restriction and CpG stability | Optional; prioritize reuse/audit of the existing mlp_S experiments | Section 10 |
| RI-14 | Biological-prior graph using existing mappings | Optional; audit existing STRING/context tests first | Section 10 |
| RI-15 | Small CPU LightGBM comparison | Optional secondary reference | Section 5.1 |
| RI-16 | Cohort-rotation prediction ensemble | Optional prior Milestone proposal; retain multiple trained models, not just their OOF predictions | Section 10 |
| RI-17 | Graph-based missing-probe reconstruction before a frozen clock | Deferred to a separate platform-transfer study; not funded by the core week | Section 10 |

RI-09 and RI-11 are related to previous Milestone work, not claims of first introducing anchored prediction. Their exact relationship to earlier methods must be checked before new training. Required graph controls belong to the corresponding idea ID and receive an `arm` field, such as `real`, `rewired`, `er`, or `empty`.

## 1. Objective and decision

Use seven days and at most 84 GPU device-hours on Zhiyun's NVIDIA GeForce RTX 4070 with 12 GB VRAM to find a reproducible reduction in chronological-age prediction error from DNA methylation. The daily GPU window is at most 12 hours. CPU preparation and analysis can run outside that window if the computer remains available; CPU work must not make the computer unusable or delay the GPU queue.

The primary objective is accuracy on unseen study cohorts. A separate objective is to determine whether a genuine biological or co-methylation graph contributes beyond a strong non-graph predictor. An ensemble can succeed at the first objective without succeeding at the second. Neither outcome, by itself, establishes improved biological-age measurement or disease prediction.

Prioritize a small, completed comparison over a large unfinished search. The core study compares a tuned ElasticNet, a compact MLP, a compact GNN, and ElasticNet blends of each neural model. The selected standalone GNN and a frozen-MLP GNN correction receive final graph controls. Mandatory anchored experiments retain a complete frozen MLP or ElasticNet and add a separately trained correction. Additional biological graphs and feature engineering are optional. Section 5.5 distinguishes these anchored models from ordinary prediction averaging.

This is a proposed accuracy study, not an amendment already in force. The existing protocol and test-blindness rules remain binding. Before execution, Leonardo must resolve the departure from the existing GNN-push plan's designated machine, December 1 training freeze, search design, metrics, and analysis. Preparing this draft does not authorize those changes. No experiment, result folder, or frozen input is changed by this document.

## 2. Starting evidence and hypotheses

The current complete ComputAgeBench LSO experiments show a substantial gap between default neural models and their same-run ElasticNet. P1's pooled MAE averaged over ten seeds is 3.353 years for ElasticNet and 4.416 for GCN. P2 and P7 use three seeds: ElasticNet is about 3.419, while the real-graph PNA, GAT, GIN, GraphSAGE, and RGCN models range from about 4.566 to 4.913 years. These are sample-pooled summaries, not the cohort-mean statistic used for primary graph interpretation [L1-L4].

The P1 graph controls support a limited equivalence conclusion under the existing margin: one GCN recipe, the default co-methylation graph, and this dataset and evaluation. Other results are often inconclusive. RelAge-GNN and graphage-seq improve on their own no-edge versions on the Kaggle LSO data, but their real-graph pooled MAEs are still above the P6 ElasticNet's. This leaves room for graph-dependent representations without establishing a competitive clock [L5].

The checkout inspected for this draft still declares several GNN-push training options pending, and its grid is provisional. Do not budget a week as though those options already work. The implementation scope below is deliberately smaller than the earlier 150-220 GPU-hour plan [L6].

The hypotheses, in priority order, are:

**RI-02, RI-07, RI-08: A smaller nonlinear model has complementary errors to ElasticNet.** A blend may lower MAE even when its neural component is weaker on its own. This is consistent with the project's exploratory validation results and the AltumAge leave-dataset-out ensemble result [L7, R1].
**RI-03: A compact GNN can learn useful local interactions without paying the variance cost of the current large node-specific readout.** Capacity control, rather than another expensive architecture, is the first GNN intervention.
**RI-04: Signed message passing preserves useful distinctions that the default absolute-correlation adjacency discards.** This is a testable candidate, not a claim that negative edges caused the current failures.
**RI-05, RI-06: Optimizing a robust error in years and balancing studies may improve transfer.** These interventions receive matched non-graph controls. Improvements cannot automatically be credited to the graph.

Sequence and multi-relation papers motivate possible priors, but their reported errors under different splits are not numerical targets for our LSO study [R2, R3].

### Previous Proposal and Milestone coverage

The final Proposal, page 2 and Figure 1, preserves a jointly learned linear skip inside GNNClock and describes MLPClock as a separate baseline. Its layer-level residual connections preserve hidden states within the GNN. Neither mechanism explicitly preserves a complete pretrained frozen MLP or provides a selectable zero-gate return to that saved MLP. Do not describe the Proposal's linear skip as the frozen-NN experiment [L9].

The Milestone, page 2, already describes fitting exact Ridge regression over neighbor features on top of a **frozen mlp_S**. Its reported inner-LSO cohort-equal MAEs are about 3.60 years for mlp_S and 3.60-3.61 for those graph-context additions, with rewired results around 3.59-3.61. It also discusses gated messages into the restricted CpG set. This is direct prior work on retaining a nonlinear baseline while adding graph-derived context. It is narrower than the proposed trainable, cross-fitted, gated GNN correction; the text alone does not establish whether it used all the proposed safeguards [L10].

The Milestone, page 3, explicitly discusses an **ElasticNet-anchored GNN with one shared correction function**, among ideas that AI reviewers did not retain. That passage is an assessment of proposed directions, not documentation that this exact candidate was trained and rejected experimentally. AI review is not an empirical no-go result. The same page proposes matched tuning, GNN-ElasticNet averaging, and cohort-rotation ensembling; those are related but distinct ideas [L10].

Before spending new GPU time on RI-09 through RI-14, inspect the existing artifacts and code cited in the Milestone, especially `src/enet_support_ac.py`, `src/bipartite_gates_ac.py`, `src/graph_interaction_context_ac.py`, and the other `src/*_context_ac.py` scripts. Check accessible branches or ask the team for the relevant commit when a cited file is absent from this checkout. Record which baseline was frozen, training and validation cohorts, feature selection, residual construction, graph/control definitions, target units, and whether the original baseline is an explicit candidate. Inspect only open files; do not bypass test-blindness restrictions. Reuse verified predictions or code when equivalent. If an earlier completed experiment already matches a proposed arm, replace redundant training with a provenance/verification task and keep the released time as reserve.

## 3. Data, comparison units, and scope

Use the current public ComputAgeBench training data and the project's existing exclusions: 7,418 samples, 46 studies grouped into 44 cohorts because of shared donors, and the existing common-CpG universe. Preserve the frozen cohort memberships and the `lso_s0` column of `results/splits/outer_folds.csv`. All five outer folds must finish for every final comparator. Seeds for fitting are distinct from seeds defining folds.

Use `src/config.py` for data paths and respect `CS224W_DATA`. Do not rebuild, alter, move, or overwrite shared processed data. New personal caches belong outside cloud synchronization, with manifests and checksums, and must not be committed. Reading a matrix for indexing is different from estimating statistics: all fitted preprocessing below uses only the explicitly authorized training rows.

Do not develop against the benchmark disease/healthy-control set this week. Do not use Kaggle as an independent external test: it overlaps with ComputAgeBench and its outcomes have already been studied. Do not inspect closed per-epoch test logs, watcher logs, or checkpoint filenames in closed folders. Use only the permitted summary and analysis files if historical context is needed.

The repeated use of these cohorts and previously inspected test aggregates means this is a follow-up development study, even with correct nested fitting. It is not a fresh prospective validation. A stronger generalization claim ultimately requires untouched study cohorts with donor and dataset overlap checked. Finding and collecting a new external cohort is outside the core week's budget.

## 4. Evaluation design and leakage prevention

### 4.1 Outer and inner folds

For each of the five fixed outer LSO folds, use only that fold's outer-training cohorts for model development. Construct three fixed inner cohort groups, balanced by sample count, without splitting donors or merged cohorts. Inner rotations hold out one group at a time. Freeze their manifests before scoring candidates.

Every inner fit rebuilds missingness eligibility, age-based CpG screening, imputation, centering, scaling, and graph edges using only its inner-training rows. Validation labels can select hyperparameters and epochs, but cannot fit preprocessing or graph edges. No fold's outer labels or predictions may guide its model selection.

Candidate selection must be independent for each outer fold. Do not pool inner results across outer folds to select a global winner and then call evaluation on those same folds fully nested: the outer-test cohort of one fold appears in the training set of another. The common candidate grid and resource rules are fixed before development. Within-fold ranking is permitted; cross-fold outcome-based elimination is not part of the primary analysis.

Stage A uses the first two fixed inner rotations. Stage B evaluates the best two candidates in each neural family on all three rotations and two model seeds. Choose one MLP and one GNN recipe per outer fold using Stage B scores. Keep the Stage A-to-B selection procedure fixed; this is an adaptive search inside an outer fold, not a new test exposure.

### 4.2 Metrics and selection

For this proposed accuracy study, select models on the sample-weighted pooled MAE in years across inner validation predictions. Report cohort-mean MAE alongside it, and record whether a pooled gain is concentrated in a few large cohorts. This differs from the earlier GNN-push plan's selection metric and requires an explicit approved protocol entry; do not silently replace that plan.

Report outer pooled MAE, cohort-mean MAE, median absolute error, RMSE, median signed error, and Pearson correlation. Summarize MAE by predeclared age groups, platform, and cell type descriptively. No subgroup-specific recipe is selected from outer results. Do not use correlation as a substitute for a lower error.

### 4.3 Final fitting and seeds

For each outer fold and selected recipe, estimate the training duration from that recipe's inner best epochs using their median, capped at the original epoch ceiling. Rebuild preprocessing on all outer-training rows and train for that fixed duration. No outer-fold early stopping is allowed. Each final neural recipe uses model seeds 0, 1, and 2, and averages its three predictions. Report seed sensitivity, but do not count the three fits as independent cohorts.

ElasticNet selects its regularization from the inner rotations and refits on all outer-training rows. If a feature subset changes between inner and outer fitting, use the same screening rule, not a copied inner feature list. Record sample counts so that a model never gains an advantage from an undocumented difference in available training rows.

Keep legacy results separate: a recipe trained on all outer-training rows is not directly the same experiment as the older pipeline that retained an inner validation holdout without refitting. The week's primary comparisons use newly matched training rows and procedures throughout.

### 4.4 Ensemble construction for RI-07 and RI-08

For each outer fold, obtain cross-fitted inner predictions for the chosen ElasticNet, MLP, and GNN. Each prediction must be made by a model trained without that prediction's validation cohort. Fit one blend weight from `w in {0, 0.25, 0.5, 0.75, 1}`:

`prediction = (1 - w) * ElasticNet + w * neural_model`.

Minimize inner pooled MAE; ties choose the smaller neural weight. Fit the weight on predictions in years, after inverting the age transform. Keep it fixed for the outer fold. The selected neural recipe and blend weight share inner data, so their inner scores are optimistic; the outer comparison is the assessment. A zero weight is a valid outcome, not a failed run.

The core blend uses separately fitted clocks. Do not describe it as residual learning. A residual extension would require fully cross-fitted baseline residual targets with feature selection and preprocessing repeated inside the residual folds; fitting a baseline once on all rows and training on its in-sample residuals is not the approved extension.

## 5. Candidate models and fixed search spaces

### 5.1 Non-graph references

**Legacy anchor.** Retain the historical same-run 2,000-CpG ElasticNet as context only. The primary reference is the newly matched tuned ElasticNet, not whichever historical baseline happens to look weakest.

**RI-01: Tuned ElasticNet.** Search `k in {1000, 2000, 5000}` and `l1_ratio in {0.1, 0.5, 0.9}`. Evaluate a fixed 30-value alpha path on each inner rotation. Treat the full alpha-by-feature grid as a declared baseline budget rather than pretending that one analytic path is one neural configuration. Use an alpha grid in the solver's normalized objective units, fixed before scores; a numerically justified training-only alpha-max scaling is permissible if identically specified for every fit. Start with float64 and check convergence. An unfinished alpha solution is not a usable comparator.

**RI-02: Compact MLP.** Use a linear skip and a two-layer or one-layer nonlinear branch with the same CpGs, losses, target transform, dropout, stopping, and sample weights as its paired GNN candidate. The exact widths are fixed in the mirrored table below. Match useful non-graph training choices; disclose parameter counts and wall time instead of claiming exact equality of capacity.

**RI-15: Optional LightGBM.** Four fixed shallow settings on the same training-only features can run on CPU if baseline preparation is on schedule. It is secondary and cannot displace core GNN controls or final seeds.

### 5.2 Compact GNN for RI-03 and RI-04

Use one or two layers of GraphSAGE as the core convolution, with hidden width 16 or 32. Retain the raw-feature linear skip. Replace the unrestricted node-by-channel readout with a factorized readout `W = U V`, rank 4, where `U` is node-by-rank and `V` is rank-by-hidden. Retain a small learned node identity embedding; report its parameter count, since low-rank readout alone does not remove all node-specific capacity. Use residual layer updates and normalization. Include the existing implementation as a reproduction anchor rather than silently changing its behavior.

The signed variant uses separate normalized positive and negative neighbor aggregates, with separate trainable transforms plus a self term. Normalize by relation-specific degree. Build relations using the same training-only Pearson correlations and the existing absolute threshold and partner cap. Do not pass arbitrary negative weights into an unsigned GCN normalization. Define self-loops once and test them explicitly.

The primary graph is the existing `|r| >= 0.45`, partner cap 10 graph. There is no threshold sweep this week. A no-edge arm keeps all node, skip, readout, and self-update parameters so that removing edges does not accidentally remove most of the model.

### 5.3 Neural configurations for RI-02 through RI-06

Defaults unless overridden: AdamW, batch 64, 100-epoch ceiling, patience 15, gradient clipping 1, hidden width 16, one message-passing layer, factorized readout rank 4, dropout 0.2, weight decay 0.001, learning rate 0.001, no input noise, and no schedule. Initialize the nonlinear output near zero. Fit the linear skip from the declared initialization; do not initialize it with outer-test-derived coefficients.

| Configuration ID | GNN configuration | Mirrored MLP branch | Shared change |
|---|---|---|---|
| CFG-A | Unsigned GraphSAGE, width 16, one layer | Width 64, one layer | k=1000, MSE on standardized transformed age |
| CFG-B | Unsigned GraphSAGE, width 16, one layer | Width 64, one layer | k=2000, otherwise CFG-A |
| CFG-C | Unsigned GraphSAGE, width 32, two layers | Widths 128 and 32 | k=2000, dropout 0.4, weight decay 0.01 |
| CFG-D | Signed relation model, width 16, one layer | Width 64, one layer | k=2000, otherwise CFG-B |
| CFG-E | Signed relation model, width 16, one layer | Width 64, one layer | k=2000, Huber loss in years, delta 3 years |
| CFG-F | Signed relation model, width 16, one layer | Width 64, one layer | CFG-E plus inverse-square-root cohort-size training weights |

MLP configurations CFG-B and CFG-D would otherwise be duplicates. Replace mirrored MLP CFG-D with width 64, one layer, k=2000, learning rate 0.0003; keep its own ID and disclose this departure from a strict pair. MLP CFG-E and CFG-F retain those configurations' respective losses and weights. This creates six distinct MLP candidates without claiming identical search geometry.

For Huber in years, differentiably invert transformed age before computing the loss; stabilize extreme outputs and fail on non-finite values. The 3-year threshold is a predeclared design choice, not a result. Use training-only cohort weights `1/sqrt(n_cohort)`, rescaled to average one. This is a candidate intervention, not a change to evaluation weights.

The six recipes are a compact search, not a claim of exhaustive optimization. Do not add an attractive candidate after seeing outer results. Record source code and grid hashes before Stage A.

### 5.4 Implementation scope and fallback

Keep new code in separate modules such as `src/accuracy_week_zr.py` and `src/accuracy_models_zr.py`; reuse existing data and graph helpers where correct. Add targeted tests for fold isolation, signed aggregation, factorized dimensions, inverse-transform gradients, weighting, graph changes, restart behavior, and prediction provenance. Preserve the six protected third-party modules, frozen inputs, existing result folders, and legacy model outputs.

If the signed model or robust loss is not implemented and verified by the end of Day 1, use the predeclared fallback: four unsigned recipes and four mirrored MLPs. They are CFG-A, CFG-B, CFG-C, and CFG-B with learning rate 0.0003 (fallback configuration CFG-FB-D). Freeze that choice before candidate scores are read. Do not spend Days 2-4 implementing an elaborate framework.

### 5.5 Mandatory anchored experiments for RI-09 through RI-12

The standalone GNN replaces the MLP's nonlinear branch. It therefore does not directly test whether adding graph information to an already effective NN helps. Add the following mandatory experiment to preserve the complete baseline predictor:

`prediction(x) = B(x) + alpha * g(x, G)`.

For RI-09, `B` is a complete, independently trained MLP, including its nonlinear layers and linear skip, saved before correction training. Freeze every baseline parameter and buffer, keep it in evaluation mode, disable its dropout, and detach its output from the correction optimizer. The GNN is a new branch; it does not replace a baseline layer or receive permission to fine-tune it. Its output is a correction in years. Set its final output layer exactly to zero at initialization, while leaving upstream layers trainable; do not initialize every layer to zero. Thus the combined model reproduces the saved baseline exactly before training and whenever `alpha=0`.

A gate initialized to zero while all branch outputs are also zero can prevent learning. Train the correction branch with coefficient one, then select `alpha in {0, 0.25, 0.5, 0.75, 1}` from inner validation predictions. Include the untouched baseline as a first-class candidate and retain its checkpoint. Zero is a legitimate selected weight. These choices guarantee that the original function remains available, not that finite-validation selection cannot worsen outer error.

For each outer fold, use the MLP recipe selected in Stage B as `B`, and that fold's selected compact GNN recipe as the correction architecture. Architecture choice is complete before correction evaluation; there is no additional correction-grid search. The GNN may use its own training-only feature selection, while `B` retains its original features and preprocessing. Record both input maps. RI-10 matches a small MLP correction to the GNN correction's feature set, loss, stopping rule, and training rows to separate added nonlinear capacity from graph information.

RI-11 uses an equally important ElasticNet-anchored version, `B=the tuned ElasticNet`, with a GNN correction and its RI-12 MLP-correction comparator. This implements the earlier high-priority recommendation to preserve the strongest linear predictor while learning an additional component. It is mandatory rather than an optional substitute for simple averaging. Frozen-MLP and ElasticNet anchors answer different questions; retain both.

**Cross-fitting the correction targets.** For an inner validation rotation with training cohorts T and validation cohorts V, construct three cohort-based cross-fitting parts inside T. Fit the frozen-parent recipe separately on two parts and predict the held-out third, repeating preprocessing and feature selection. Train the correction on these out-of-fold residuals in years, not the parent's in-sample residuals. Fit a parent on all T, freeze it, and evaluate parent plus correction on V. Existing Stage B MLP fits can supply the all-T parent; the internal cross-fitting models are additional fits. Validation V must never enter their training or residual targets. Repeat for all three inner rotations with correction seed 0, choose the gate and epoch from inner results, and retain the baseline-only candidate. Cross-fitting the ElasticNet follows the same boundaries on CPU.

For final outer fitting, reuse the selected MLP's cross-fitted inner predictions over the outer-training cohorts to form residual targets. Every row's parent prediction must exclude its cohort from fitting; verify complete coverage. Average repeated parent predictions only when all contributors exclude that row's cohort. Train the correction on all outer-training rows against these residuals. Combine it with each already frozen full-outer-training parent. Record the possible distribution difference between cross-fitted parent errors and the final parent's errors; outer evaluation measures whether the correction survives that difference.

Final frozen-MLP arms are baseline only, plus real-graph GNN correction, rewired correction, ER correction, no-edge correction, and MLP correction. The parent-only prediction is reused, so there are five additional trainable arms, each with five folds and three seeds. All controls share the real arm's correction settings, epochs, gate, and initial seeds; compare with separately fitted controls, not only inference-time edge deletion. The MLP correction has its own inner-selected gate.

Final ElasticNet-anchored arms add GNN and MLP corrections, each with five folds and three seeds. They are accuracy comparisons, with no separate graph-topology claim from this anchor alone; the frozen-MLP experiment supplies the full correction controls. Keep each anchored parent's training predictions and checksum immutable.

Additional implementation checks must show that correction training leaves baseline parameters, buffers, and baseline-only predictions unchanged; `alpha=0` recovers the parent within numerical tolerance; the initial zero-output correction recovers it; and the baseline receives no gradients. Every report must distinguish standalone GNN, ElasticNet averaging, frozen-MLP correction, and ElasticNet correction. Neither "linear skip" nor "no-edge GNN" means preservation of the original full NN.

**Analysis.** The two original blend-versus-ElasticNet co-primary comparisons remain unchanged. Treat anchored results as a mandatory secondary family of seven paired comparisons: frozen-MLP plus real-graph correction versus its frozen parent, rewired correction, ER correction, no-edge correction, and MLP correction; ElasticNet plus GNN correction versus ElasticNet and versus ElasticNet plus MLP correction. Report 95% cohort-bootstrap intervals and simultaneous intervals at `1 - 0.05/7` for this family. The frozen-parent comparison isolates whether adding the branch helps; the non-graph correction comparison addresses generic capacity; the graph controls address topology. Report all gates, including zeros, and all outer losses. This seven-comparison family is separate from the four standalone/blend graph comparisons in section 9; do not switch families after observing significance or claim a global family-wide discovery rate across both.

## 6. Fit counts and compute feasibility

The standalone and blend comparison contains 315 neural fits. The mandatory anchored experiments add 210 fits, giving 525 fits in the updated full plan:

| Stage | Calculation | Neural fits | At 8 minutes per fit |
|---|---|---:|---:|
| A screening | 5 outer folds x 2 families x 6 recipes x 2 inner rotations x 1 seed | 120 | 16 h |
| B refinement | 5 outer folds x 2 families x 2 recipes x 3 inner rotations x 2 seeds | 120 | 16 h |
| Final prediction and controls | 5 outer folds x 3 seeds x 5 neural arms | 75 | 10 h |
| Total | Excludes CPU ElasticNet and optional work | 315 | 42 h |

The five standalone final neural arms are MLP, real-graph GNN, rewired GNN, ER GNN, and no-edge GNN. Blending their predictions adds no neural fits. Stage B's count conservatively includes rerunning fits whose exact checkpoints might otherwise be reusable.

The anchored extension adds 45 cross-fitting parent-MLP fits, 30 inner correction fits for the frozen MLP, 30 inner correction fits for ElasticNet, 75 final correction fits for the frozen MLP, and 30 final correction fits for ElasticNet: 210 additional neural fits, or 28 GPU-hours at eight minutes. The updated total is 525 fits and 70 training GPU-hours. Allow a further six planned hours for smoke runs, GPU-side preparation, and verification; eight hours remain for contingency. Fully cross-fitted ElasticNet parents run on CPU and their wall time is measured separately.

Eight minutes is a planning allowance, not a measured runtime for these new models. The existing RTX 4070 GAT final-fit smoke took about 6.7 minutes wall time, but it is a different architecture, graph size, and stopping trajectory [L8]. Day 1 must measure preprocessing and epoch times on this actual implementation. Predict the 100-epoch ceiling conservatively; include evaluation, loading, and checkpoint writing. If the estimate cannot fit the reserved final workload, reduce the candidate grid before viewing accuracy.

The fallback standalone grid has 80 Stage A fits, 120 Stage B fits, and 75 final fits, totaling 275 fits. With the 210 anchored fits, it has 485 fits, about 64.7 training hours at eight minutes. Refinement still keeps two candidates per family and does not shrink final controls or seeds. If even that exceeds the budget, use the minimum design below.

**Minimum design:** three fixed MLP recipes, three fixed unsigned GNN recipes, all five outer folds and two inner rotations; select once per outer fold with no Stage B. This uses 60 screening fits and 75 final standalone fits, before the anchored extension. Recompute its anchored parent cross-fitting count because Stage B checkpoints are unavailable; do not reuse the full-design total blindly. Its smaller search is disclosed. Do not reduce completed outer folds, final seeds, or graph controls to make a stronger-looking claim.

At the end of each GPU window, reserve enough time for all remaining final fits using `1.25 x conservative measured fit time x remaining fits`. Use the slower of recent successful runs or the timing projection when estimating. Jobs exceeding their resource allowance are censored resource failures, not evidence of poor accuracy; any hard runtime cap is declared in the grid manifest. If failures differ by model family, report that limitation.

The updated total weekly envelope, including the mandatory anchored experiments in section 5.5, is 76 planned GPU device-hours plus 8 contingency hours. Failed fits, smoke runs, reruns, and optional experiments all count. A single GPU running two processes for one hour consumes one device-hour, but concurrent training is not planned because it risks out-of-memory failures and unpredictable timing. Use a single queue. Keep the total under 12 hours each day and 84 hours overall.

## 7. Seven day execution schedule

The schedule starts on the first authorized execution day; it does not assume that seven days have already been approved. If it starts November 30, it ends December 6, before the recorded December 10 course deadline, but crosses the existing December 1 training freeze. Resolve that conflict first. If approval arrives later, keep seven relative days and reassess reporting time.

| Day | Planned GPU hours | Reserved hours within the daily window | Work and required output |
|---|---:|---:|---|
| 1 | 8 | 4 | Confirm decisions, implement and verify the core and frozen-parent correction, measure timing without development scores, freeze grid and folds, and begin Stage A. Start CPU ElasticNet cross-fitting. |
| 2 | 12 | 0 | Stage A across all outer folds, including paired MLPs. Write checkpoints and registry after every fit. Read inner scores only. |
| 3 | 12 | 0 | Finish Stage A and run Stage B independently within each outer fold. Begin eligible parent cross-fitting as soon as the corresponding fold's selection is fixed. |
| 4 | 12 | 0 | Stage B, cross-fitted parent predictions, and inner MLP/GNN corrections. Choose blend and correction weights from inner predictions only. |
| 5 | 12 | 0 | Up to eight hours to finish inner anchored experiments and freeze all settings; then about four hours of final fits. No outer scores are released. |
| 6 | 12 | 0 | Final standalone and anchored fits, three seeds, with graph controls; sealed outer predictions. |
| 7 | 8 | 4 | Complete the remaining final fits and resource retries, verify the prediction manifest, release final scores once, and produce statistics and the report. |
| Total | 76 | 8 | Maximum 84 GPU device-hours; maximum 12 per day. |

Days 5-7 are protected completion windows, not an obligation to run unnecessary jobs. Unused device-hours remain unused or support predeclared optional work before the final freeze; they do not justify post-result search. CPU final analysis does not consume the Day 7 GPU allowance.

## 8. Selection and continuation rules

**Before development scores:** select full, fallback, or minimum design using correctness, memory, and timing only. Freeze the selected design and explain the choice.

**Within each outer fold:** rank candidates by inner pooled MAE, break ties within 0.02 years in favor of fewer parameters, then lower measured training time, then recipe ID. Take the top two candidates per family to Stage B. Use the same ranking after Stage B. There is no significance claim from these validation ranks.

**At the selection freeze, by Day 5 before any final fit:** save per-fold ElasticNet settings, chosen MLP/GNN recipes, model seeds, blend weights, epoch counts, graph seeds, and analysis code hashes. All five standalone final arms and the seven final anchored correction arms in section 5.5 must remain affordable. If not, revert to the smaller predeclared design and repeat selection consistently; do not selectively discard difficult folds. Keep both the abandoned and completed search records.

**After final outcomes are opened:** no additional tuning, subgroup selection, graph changes, extra seeds, or normalization changes this week. Later ideas receive a separate protocol and are reported as a later study. An outer loss is not a reason to try another candidate on the same fold and report only that candidate.

## 9. What counts as an improvement

Define `delta = MAE(reference) - MAE(candidate)` so positive means improvement. The new study's primary accuracy endpoint is pooled MAE across the complete out-of-fold predictions, with each sample counted once. Each cohort remains the uncertainty/resampling unit.

There are two co-primary comparisons against the newly tuned ElasticNet: ElasticNet-MLP blend and ElasticNet-GNN blend. Use a paired cohort bootstrap with 10,000 resamples, retaining each selected cohort's complete sample predictions and recomputing the sample-pooled MAE ratio from sampled error totals and sample counts. Preserve tissue/platform composition only if a stratified procedure was fixed before scoring and strata are sufficiently populated; otherwise use the simple cohort bootstrap. Report 95% intervals and apply Bonferroni simultaneous 97.5% intervals for the two co-primary comparisons. A positive lower simultaneous bound is the statistical success criterion. Do not bootstrap individual samples as independent observations.

Report the existing protocol's cohort-level analysis as a companion wherever applicable; the proposed pooled endpoint does not overwrite earlier P1-P7 readings. Intervals conditional on these fitted models do not capture all training-set and model-selection uncertainty. Five overlapping training folds are not five independent replication studies, and adding model seeds does not solve that problem.

Distinguish practical and statistical success. Predeclare a 0.15-year pooled-MAE reduction as the project's practical target, with 0.30 years as a stretch target. These are proposed engineering targets, not established biological thresholds and not replacements for the P3-P5 0.35-year rule. A smaller supported gain is reported as smaller than target. A point estimate above 0.15 with an interval crossing zero is promising but inconclusive.

Graph attribution has four secondary comparisons: real-graph versus rewired, ER, and no-edge versions of the GNN blend, and real-graph GNN blend versus MLP blend. Keep real-arm hyperparameters, epochs, and blend weight fixed for structural controls; do not separately tune the controls. Average controls over the same three model seeds with one predeclared graph realization per outer fold. Use simultaneous 98.75% paired cohort-bootstrap intervals for these four comparisons. If the real graph does not reliably beat the controls, describe any accuracy gain as an ensemble/neural gain rather than evidence for the graph. The graph comparison concerns the selected recipe, not the best achievable control model.

Also report standalone MLP and GNN, all control arms, per-fold and per-cohort error differences, prediction scatterplots, age bias, training time, convergence, and failures. Do not remove a difficult cohort from the primary analysis. Any predefined sensitivity without GSE147740 appears next to the all-cohort result.

## 10. Optional work only after the core is secured

Optional work must be selected and frozen before final scores are revealed, consume at most two of the remaining contingency GPU-hours, and leave the final-fit reserve intact. It produces labeled exploratory outputs, not a replacement primary winner.

**RI-13: Feature stability and reduced CpG sets.** Evaluate the existing ElasticNet support-selection idea using inner-training data only. It can reduce neural input size and variance. Match the MLP and GNN feature sets and report how often CpGs recur across training cohorts.
**RI-14: A biological-prior graph.** Reuse existing same-gene/STRING mappings with verified provenance. Compare with degree-preserving rewiring on a fixed compact GNN. Do not download or construct a large new foundation-model feature store this week.
**RI-09 through RI-12: Additional anchored configurations.** Section 5.5 already mandates frozen-baseline correction. Further residual architectures or tuning are optional and cannot replace the mandatory baseline-preservation test. Reuse existing `enet+` code only if its cross-fitting and target units match the declared design.


**RI-16: Cohort-rotation ensemble.** The Milestone proposed averaging clocks stopped on different held-out cohort groups. Cross-fitted predictions used to select a blend are not themselves a deployed rotation ensemble. For this optional idea, retain the actual selected inner-rotation models, predict the outer cohort with each, and average in years. Apply the same construction to ElasticNet and MLP, and freeze it before outer scores are opened. Reuse existing Stage B models when their input maps and provenance are complete. Report its reduced per-model training size and correlated errors; no fresh training is budgeted for this optional extension.

**RI-17: Missing-probe reconstruction.** The Milestone's graph reconstruction result motivates a separate study of platform-specific missing blocks before a frozen age predictor. Its probe-reconstruction MSE is not an age-MAE improvement. This week records the idea and its existing evidence but does not introduce artificial missingness into the primary accuracy endpoint. A later protocol must compare graph imputation, non-graph imputation, and an appropriately trained missingness-aware baseline on the same missing-probe patterns.

No new transformer, whole-genome GNN, sample-transductive graph, or large hyperparameter sweep belongs in this week's core. A sample graph changes the deployment assumption by using other samples from the test cohort and needs a separate design. Missing optional experiments do not weaken completion of the core.

## 11. Quality checks, storage, and reproducibility

Before real training, use synthetic data to verify that changing outer-test ages or methylation values cannot change any inner model, chosen hyperparameter, preprocessing statistic, graph, or blend weight. Outer predictions may legitimately change when test features change; selection must not. Check donor/group disjointness, row order, and train-only feature selection separately.

Compare the legacy anchor against its known behavior on permitted toy or validation data. Confirm that signed edges have the intended relation semantics; the no-edge model still computes self updates; changing graphs invalidates caches; and CPU/GPU prediction differences on a fixed checkpoint are within a declared numerical tolerance. Keep all compared training arms on the same device and precision. Use float64 for computations where the project requires it; do not silently change precision to gain speed. Neural precision follows the inspected pipeline unless an approved validation demonstrates equivalence.

Do not assume every parsed CLI option is implemented. Reject unsupported options before allocating GPU time. Every fit records the actual effective settings, not just the requested arguments. Run targeted synthetic tests and the required CI subset before final training; passing tests do not replace convergence checks or validation of the final prediction tables.

Write each new run into a new folder with a unique approved tag; never overwrite historical outputs. Keep stage-specific folders, for example `results/accuracy_week_zr_<run_id>/screen/`, `refine/`, `final/`, and `analysis/`, if this layout is approved and the results index supports it. Preserve the primary split files unchanged.

The manifest includes source commit, code hashes, dataset revision, input checksums, cohort/split IDs, CpG rule, fitted preprocessing hashes, all seeds, effective model parameters, optimizer/loss, chosen epoch, software versions, GPU/driver, start/end time, wall time, peak VRAM/RAM, exit status, and continuation history. Each artifact identifies its prediction role: inner validation, sealed outer prediction, or exploratory output.

Record every attempted configuration, including crashes and out-of-memory failures, in an append-only registry. Each row has `idea_ids` (one or more RI identifiers), `config_id` (CFG identifier plus an immutable settings hash), `arm`, `outer_fold`, `inner_rotation`, `model_seed`, and `artifact_id`. Do not use section numbers or CFG IDs as substitutes for research idea IDs. Keep large checkpoints and caches outside git; respect the project's existing checkpoint exceptions rather than creating a new exception. Store only small permitted tables and reproducibility metadata in the repository. Add new result types to the index and verify it after outputs are committed so that the earlier index-related CI failure does not recur.

Retain three-seed final prediction tables, frozen per-fold recipe and blend manifests, plots, the run registry, and a concise English report. A Colab or script should reproduce one fold on public data without access to team-internal third-party code; reproducing the entire week's budget is optional for the demonstration but all reported tables must have an explicit regeneration path.

## 12. Week end deliverables and decisions

The week ends with one complete comparison table, paired uncertainty intervals, graph controls, an honest account of the search budget, and executable reproduction instructions. The report answers:

- Did any method reduce error relative to the newly tuned ElasticNet?
- Did the gain reach the practical target, and did cohort-mean error move in the same direction?
- Did the GNN blend outperform the MLP blend and graph controls?
- Did adding a correction to a complete frozen NN improve on that exact NN, and did it beat a non-graph correction?
- Did an ElasticNet-anchored correction improve on the tuned ElasticNet, and when did the selected gate fall back to zero?
- Did smaller capacity, signed edges, robust loss, or weighting explain the selected recipes?
- Which claims remain uncertain because of limited cohorts, reused development data, or resource failures?

If only the MLP blend wins, deploy it as the accuracy result and report the GNN outcome. If the GNN blend wins but controls match it, report a competitive neural ensemble without attributing the gain to graph topology. If neither wins, retain the tuned ElasticNet and publish the scoped comparison within the course deliverables after the required review. No improvement is a valid research outcome; an incomplete control study is not an acceptable substitute.

Before launching Day 1, record team decisions on: the seven-day window and December 1 freeze, use of Zhiyun's GPU, pooled-MAE selection and uncertainty procedure, final training on all outer-training rows, the exact candidate grid, and the output/registry location. Resolve these together once rather than interrupting every routine run.

## 13. Recommended document location

The project copy belongs at `reports/plan/plan_accuracy_week_zr.md`, beside `plan_gnn_push.md` and `protocol_p1.md`. Keep it as a distinct proposal so the earlier approved plan and its historical decisions remain intact. If adopted, add a short approved, dated entry to protocol section 8 that points to this plan and identifies every departure. Experimental logs belong in `log/`, results in new `results/` folders, and the completed assessment in `reports/`; the plan itself should not live in `.claude/`, a temporary directory, or the shared Data folder.

## 14. Sources

Local sources are relative to the CS224W Epi Clock repository, not this chat workspace.

- **L1:** `results/gnn_pilot_p1/metrics_summary.csv`, `config.json`, and `results/paired_controls_cohort_p1.csv`.
- **L2:** `results/gnn_pilot_p2/metrics_summary.csv`.
- **L3:** `results/gnn_pilot_p7/metrics_summary.csv`.
- **L4:** `results/gnn_pilot_lk_p7_rgcn/metrics_summary.csv`.
- **L5:** Permitted `analysis/paired.csv` tables under `results/third_party/{graphage_lso,relage_lso,graphage_seq_lso}/`; their readings follow the existing protocol.
- **L6:** `reports/plan/plan_gnn_push.md`, `src/push_grid.py`, `src/train_gnn.py` pending options, and `reports/plan/protocol_p1.md` section 8.
- **L7:** `log/2026-11-11_zr_laplacian_check.md`; the blend result is exploratory validation, with dependent repeated splits.
- **L8:** `log/2026-11-29_zr_p9_start.md`; RTX 4070 timing and memory are from a single GAT smoke fit, not the proposed models.
- **L9:** Final Proposal: `../Proposal/2026-10-20 Final Version/CS224W Proposal - Do Graphs Help Epigenetic Clocks_.pdf`, page 2 and Figure 1; sibling path relative to the repository. Earlier inspected drafts and the one-pager did not provide an explicit complete frozen-NN correction specification.
- **L10:** `../Milestone/CS224W_Milestone_Report_AC.pdf`, pages 2-3; sibling path relative to the repository. Page 2 reports frozen-mlp_S graph-context Ridge additions; page 3 discusses an anchored GNN proposal and future ensemble directions. These report statements need artifact-level verification before reuse as experimental evidence.
- **R1:** de Lima Camillo et al. A pan-tissue DNA-methylation epigenetic clock based on deep learning. npj Aging, 2022. https://www.nature.com/articles/s41514-022-00085-y . Its leave-dataset-out blend motivates testing complementary errors; it does not establish a GNN advantage.
- **R2:** Li et al. Bridging Sequence and Graph Structure for Epigenetic Age Prediction, 2026 preprint. https://arxiv.org/abs/2605.10541 . Its within-study held-out setup differs from the proposed LSO evaluation.
- **R3:** Qing et al. Learning Multi-Relational Graph Representations for DNA Methylation-Based Biological Age Estimation, 2026 preprint. https://arxiv.org/abs/2605.07175 . Architectural motivation is separate from proof of lower LSO MAE.
