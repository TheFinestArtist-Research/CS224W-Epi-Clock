# Evidence and choice of the next graph comparison

Prepared 2026-11-08 after the user supplied Grok's suggestions. The selected experiment is specified in [PLAN.md](PLAN.md); this note does not alter its criteria.

## What the completed runs support

E8 raw graph products improved mean-unit cohort MAE from 3.603146 to 3.582916. They nevertheless lost to both matched rewires and worsened against MLP at two of three split-seed means. The projected primary also failed its screen. Therefore, “no aggregate improvement at all” is incorrect; the supported result is failure to establish a robust advantage specific to these real edges. [E8 report](../ac_graph_interaction_20261108/README.md)

E2's rewired-minus-real GCN cohort-MAE differences were 0.325162 and 0.167114 under pooled selection, and 0.324486 and 0.178818 under cohort selection. Real GCN still lost to the corresponding MLP in each case. These are descriptive differences in overlapping development units, not an established transferable signal. E3's S-panel pooled real-minus-rewired differences, +0.122092 and -0.040477, further limit a general claim. [E2 table](../ac_codex_argon_20261108/e2_analysis/arm_means.csv) · [E3 report](../ac_codex_argon_20261108/e3_analysis/RESULTS.md)

The existing within-cohort graph analysis did not fit a predictive model. Across its five seed-0 units, average neighbor cohort eta-squared was 0.691136 for P1 and 0.640940 for the within graph; the self-value reference was 0.543461. Neighbor absolute age correlation was 0.458662 and 0.451242. These are fitting-row descriptive averages for that analysis's eligible cohorts and full screened panel, not prediction errors, causal batch effects, or E9's new outside-S graph results. Its cohort-size filter differs from E9's use of all fitting rows. [Descriptive source](../../../src/within_between_ac.py) · [Completed graph table](../../../results/within_between_ac/graphs.csv)

Joint GCN initialization from native EN coefficients is unimplemented in the inspected training path. However, EN residual GCNs, E1 pretrained-MLP warm starts, and E8 frozen-MLP corrections already address distinct versions of the concern that a graph model must relearn its baseline. Native EN initialization therefore remains a separate optimization hypothesis, not the explanation of every graph failure. [Prior inventory](../ac_codex_argon_20261108/prior_optimizer_inventory.md)

## Why centered edges come first

The deferred common/local experiment is mathematically valid but changes coefficient flexibility and ridge geometry on the same graph. Centering changes the construction of the edges while preserving E8's prediction machinery. It directly tests a different choice of partners without a new supervised search over many pairs. Original standardized CpG values are retained at prediction time; no new cohort means or true ages are needed.

Centering does not isolate technical noise. Differences in mean age, cell composition or biology can also contribute to cohort means. The real-versus-own-rewire comparisons are essential, and the original-versus-centered comparison includes consequences for density and isolated anchors.

## Complementary edges need a separate specification

A partner that adds information beyond one anchor may simply duplicate another member of S. A product that adds beyond its two main effects can likewise reproduce information already available to the all-S MLP. A stronger discovery target is incremental prediction beyond an all-S reference, preferably using cohort-cross-fitted discovery residuals inside the fitting partition. Such residuals describe the chosen predictor's errors; they do not identify population conditional information.

Fitting-only supervised edge selection is not inherently leakage. It is vulnerable to adaptive overfitting across many candidate pairs. A future comparison needs one fixed residual target and edge-search algorithm, untouched validation/scoring labels during discovery, matched rewires, and a comparably tuned supervised non-graph interaction-selection control.

Argon's proposed difference between partial and marginal correlations is not zero in general when the two CpGs are uncorrelated. For r_ij=0, partial r_(i,y|j)=r_iy/sqrt(1-r_jy^2). With r_iy=0.3 and r_jy=0.4, this is 0.327327, giving a nonzero difference despite an ordinary additive relationship. That score cannot be interpreted as an interaction or removal of cell-mixture noise on the proposed argument.

## Relation to published graph clocks

Published GraphAge tested on a held-out 20% from each constituent dataset. That differs from this project's exclusion of entire cohorts; its reported accuracy does not establish performance on our leave-study-out task. This evaluation difference is a reason to preserve the project's cohort-held-out controls, not evidence that the published model would fail here. [GraphAge, experimental setup](https://pmc.ncbi.nlm.nih.gov/articles/PMC12203532/)
