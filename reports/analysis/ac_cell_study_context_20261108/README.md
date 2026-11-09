# Cell composition and study context

Prepared 2026-11-08 10:23:32 PST. This is a metadata audit and proposed development comparison, not a fitted model or a change to the fixed primary protocol. The earlier ten-hour session remains closed.

## What the project already has

The processed training matrix has 7,418 samples from 46 study IDs. All are labeled blood; tissue alone therefore supplies no variation. There are 13 cell-type labels and three array generations (450K, EPIC, EPICv2). Six estimated fractions are available for every sample: neutrophils, NK cells, B cells, CD4 T cells, CD8 T cells and monocytes. They are inferred from methylation, not measured blood counts.

The new [inventory](metadata_inventory.json) verifies complete sample alignment and records source hashes. [Study context summaries](study_context_inventory.csv) contain only metadata and existing estimate-quality/distribution features, with no ages, predictions or fitting. Reinius estimates pass the existing quality flag in 5,846/7,418 samples. The available marker counts are 216–222 for Reinius and 109–113 for Salas.

GSE147740 has 0/1,024 samples passing the existing Reinius quality flag. Its median raw fraction sum is 0.8114 and the reference-fit intercept offset is −0.0389. This indicates reference mismatch or distribution shift; it does not prove that cell composition or batch caused its age-prediction error. The historical marker-contrast analysis is inconsistent with a simple PBMC-versus-whole-blood explanation. Keep every cohort in evaluation.

The loader currently supplies only the six normalized fractions to the age models. Stored raw sums, reference-fit RMSE, intercept offsets, sample median beta and high-beta fractions are not passed through that feature path. These diagnostics are available for a new comparison, but they can reflect biology as well as technical variation.

## What was already tried

Adding the same fractions again would duplicate prior work. `MLPClock` already allows fractions to shift its first hidden layer and linear skip; `GNNClock` adds a sample-specific hidden shift to every CpG plus a linear term. ElasticNet receives additive fraction columns. `cell=skip` limits the neural addition to a linear term. The corrected v2 experiments used matched initialization and clipped standardized covariates at three SDs.

Historical leave-study-out results below are **means ± SD across three seeds of sample-pooled MAE**, in years. They are not the recent session's mean-unit cohort-MAE and should not be compared numerically with that scale.

| Historical cell-v2 model | Without fractions | With fractions |
|---|---:|---:|
| Native full-panel ElasticNet | 3.419 ± 0.173 | 3.428 ± 0.159 |
| Full-panel MLP | 4.134 ± 0.347 | 4.323 ± 0.473 |
| Full-panel GCN, hidden shift plus skip | 4.902 ± 1.239 | 5.130 ± 0.829 |
| Full-panel GCN, skip only | same reference | 4.898 ± 0.446 |

Changing the six-type reference to Salas also did not establish a benefit. Numerical GCN variability limits small comparisons. These observations do not establish that all composition models fail or that fractions contain no useful information.

Study-related input variation has a stronger historical signal: full quantile normalization gave native EN 3.106 ± 0.027, and normalizing values while keeping the original selected CpGs gave 3.090 ± 0.044, versus 3.419 ± 0.173 raw. The follow-up attributed most of the historical LSO gain to changed values, rather than CpG selection. However, the separate benchmark comparison did not clearly confirm the EN improvement. These were exploratory, already-inspected results, not a new discovery or a reason to make normalization universal.

[Copied historical comparisons](prior_comparisons.csv) retain exact values and source paths. Their summary means were checked against the three seed-pooled rows; no predictions or models were refitted. See also `LOG.md` lines 450–488, 643–695 and 823–877.

## Biological information the six-type representation misses

Current metadata mapping merges naïve and memory CD4 cells into one component; CD8 naïve cells also map to the broad CD8 component. Salas et al. developed a 12-subtype reference that separates naïve and memory B/CD4/CD8 populations and additional leukocyte types, validating estimates against artificial mixtures and flow cytometry. This supports a finer-composition hypothesis, not a claim of improved age prediction. [Salas et al., 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC8828780/)

A separate study found substantial differences in clock estimates between naïve and memory CD8 cells from the same donors, while also observing age-related change within a cell population. This supports retaining both composition-associated and within-cell signals when the objective is chronological-age prediction. Removing all composition-associated variation would answer a different question about intrinsic aging. [Tomusiak et al., 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11297166/)

Before computing finer fractions, audit marker coverage in the shared 180,335-CpG matrix, reference conditioning, cross-platform compatibility and overlap with project donors. A reduced marker set must retain validation of the subtype estimates. The Salas paper specifies an access/license process for its extended reference library; no library was downloaded or agreement accepted here. No finer fractions or measured blood counts are currently established by this audit.

## Recommended first modeling comparison

Test whether a CpG's age association depends on the sample's composition, using explicit interactions and a convergent regularized linear solver. Preserve the selected support S and the existing fitting/validation/scoring units.

For standardized selected CpGs x, five fixed independent contrasts c of the six proportions, and context diagnostics q, fit

\[
\widehat{y_z}=b+\beta^\top x+\gamma^\top c+\delta^\top q
  +\sum_{j\in S}\sum_{k=1}^{5}\theta_{jk}x_jc_k.
\]

This makes each CpG slope depend on composition. It is a prediction model for bulk measurements, not recovery of cell-specific methylomes or proof of cell-intrinsic causation. With about 450 selected CpGs it adds about 2,250 interaction columns. The hypothesis is an explicit interaction structure and regularization: an existing sufficiently trained conditional MLP could approximate these interactions too.

Use the native EN solver initially so the new test does not inherit the linear Adam fitting deficit found in E5. Preserve all main effects. Use a small predeclared penalty grid, stronger regularization for the interaction block, and an interactions-off option. Scaling the blocks changes the penalty and must be recorded explicitly. Check convergence for every selected fit; do not compare a poorly solved interaction model with converged EN.

Proposed matched arms:

| Arm | Question |
|---|---|
| Native full-panel EN and original MLP-S references | Does a candidate improve over the existing strong baselines? |
| Native EN-S | Matched selected-input baseline |
| EN-S + composition contrasts | Does additive composition help in this exact setup? |
| EN-S + context diagnostics | Does measurement/distribution context explain the gain? |
| EN-S + both additive blocks | Baseline for attributing an interaction gain |
| EN-S + both blocks + CpG × composition terms | Do composition-dependent CpG slopes help? |
| Same interaction model with scrambled composition in the interaction block | Does correct individual composition matter beyond block size and study composition? |

The proposed context block contains existing raw sum, reference-fit RMSE, intercept offset, median beta and fraction of beta values above 0.8. No age or prediction-error summaries enter it. The historical binary quality flag is descriptive; it does not select samples or automatically switch a model off.

For a scrambled diagnostic control, fix the randomization before fitting and permute composition only within each cohort and data role, never across fitting/validation/scoring boundaries. Keep additive inputs unchanged. This preserves study-level composition while disrupting its individual matching. Because this control uses group membership and other rows' context, it is a diagnostic rather than the single-sample deployment algorithm. Its precise construction, penalty grid and primary validation selector must be frozen before any run; this document is not a launch authorization.

Every learned transform, missing-value estimate and interaction scaling uses fitting rows only. Use fixed composition contrasts, avoiding log ratios that are undefined for the zero fractions common in sorted cells. Keep the original age transform and report errors in years. Select penalties inside the training cohorts, keep the same scoring cohorts and report all seeds and both relevant aggregate scales. Existing development units have been repeatedly inspected; a gain here requires subsequent independent confirmation.

## How study context and graphs fit into this

Predict using observable properties that a new study can supply: composition estimates, their reliability/distribution diagnostics, and potentially array metadata in a separately controlled comparison. A learned study-ID coefficient cannot supply a calibrated offset for a previously unseen study. Estimating an offset from its true ages is invalid for prediction. Normalizing with all of a new study's unlabeled samples is a separate cohort-level deployment setting and should be evaluated explicitly.

If context conditioning helps, a later graph comparison can build correlations after fitting composition/context effects on fitting rows, while preserving the raw CpG and composition prediction paths. This tests whether edges between residual CpG signals transfer better. It needs matched real, rewired and empty graphs with identical context information. It should not be combined with the first interaction test, because then any gain would have several competing explanations.

## Completed work and remaining uncertainty

Completed: code/history audit, metadata alignment and quality inventory, checked historical metric extraction, and primary-source review. No new age model, cell-fraction estimator or GPU experiment was run. Shared data, existing results, frozen folds and the primary protocol were unchanged.

The immediate empirical question is whether the explicit interaction model beats the additive/context controls and the strong references on held-out cohorts. The biological extension is whether validated finer immune fractions add useful information. Neither outcome is established yet.
