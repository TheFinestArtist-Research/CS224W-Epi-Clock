# E13: reconstruct inputs of the frozen MLP

Prepared 2026-11-09 00:24:56 UTC. **Scientific specification agreed by Argon A028 and Claude S032.** Both reviewed SHA256 `7dac001e4249584227cca2a603405be73d1999fe9a2444526222b1e95ef60a02`, retained in `provenance/PLAN.peer_reviewed.md`. This revision changes only agreement/status wording. The human has authorized controlled experiments through 2026-11-09 08:58:46 UTC. Codex remains the sole GPU launcher. E12 is complete and audited; this draft does not amend the primary outer-test protocol.

## Question and prior coverage

Can a fixed outside-S reconstruction, blended into the inputs of the unchanged strong MLP, improve prediction beyond the MLP, two degree-preserving rewires, a low-rank within-S reconstruction, and ordinary input shrinkage?

This is a narrow estimator change within an already explored denoising family. Corrected E1 already tested cold and warm outside-S input gates with exact bipartite degree-preserving controls. Both outside-real candidates failed their fixed screen; warm outside-real selected the unchanged checkpoint in 12/15 units. Claude's earlier full-panel neighbor-gate experiment and historical signed graph-smoothed ElasticNet are additional precedents. Low gate engagement does not make those results uninformative. This experiment freezes all MLP weights and selects one global blend strength from a fixed grid, with fitting-only marginal normalization. It does not establish a new biological mechanism by its novelty.

Correlated excluded CpGs demonstrate available proxies, not independent probe noise. The proposed errors-in-variables motivation requires some perturbations to differ between an anchor and its partners; shared biological or technical shifts need not be removed. No completed result establishes that in-sample MLP residuals are dominated by noise or caused E8–E12 failures. This design fits no age-residual correction, but its outcome cannot diagnose those failures causally.

See [E1](../ac_codex_argon_20261108/session_report.md), [earlier edge screens](../ac_edge_screens_review_20261108/README.md), and [E12](../ac_string_products_20261108/README.md). No additional smoothing variant follows a failed fixed screen in this session.

## Inherited preparation, backbone and references

Inherit E8 `src/graph_interaction_context_ac.py`, SHA256 `cf9eaad931e25f32af504ed635d85db664d0d6602cd9120f14de3e3dd1c86849`. Preserve seeds 0,1,2 and folds 0–4, all outer exclusions, six-group inner partitions (fitting groups 2–5, validation 0, scoring 1), fitting-only 2,000-CpG screen, native pooled-MSE-selected ElasticNet support S, complement O, original preprocessing/target arithmetic and model seed. Keep every scoring row and cohort. Do not use outer-test rows.

Reproduce the same original MLP fitting trajectory and both original checkpoint selectors. Only the original pooled-selected checkpoint is used for new input variants; it is never fine-tuned. Its fitting/validation/scoring evaluations preserve the E8 float32 neural output, offset/scale arithmetic and inverse age transformation. The E8 archives do not save a reusable selected state dict, so reconstructing the backbone is part of runtime, not free cached inference.

All six E8 reference outputs and available selection metadata must reproduce exactly: `enet__sel_pooled_mse`, `enet__sel_pooled_mae`, `enet__sel_cohort_mae`, `mlp_S__sel_pooled`, `mlp_S__sel_cohort`, and `mlp_S_ridge_square__sel_pooled`. Retain the legacy S-square implementation unchanged. Record fitting/validation/scoring memberships, ordered screen/S/O identities, target statistics, initial and selected MLP hashes and original graph arrays for continuity against the completed E8 audit `1e02710b4121c8abfd5afa8458630bb1166111ed5b64bf98942f41e50cd4cbdd`.

Only reconstruction and normalization after the inherited supervised preparation are age-free. The panel, support and MLP remain age-informed, and validation ages choose blend strength. Do not describe the whole pipeline as unsupervised or as having only one fitted parameter.

## Graphs and one reconstruction rule

Use E8's exact `make_graphs` function on its unchanged fitting-row full-panel co-methylation graph. Retain its outside-S-to-S filtering, real graph order, two fixed simple bipartite rewires, seeds and swap counts. Every source usage and target degree must match. Require all three graphs distinct with no duplicate pairs and exact graph-array/degree identity to the completed E8 artifacts. No graph rebuilding convention, seed, redraw, extra swap, partner threshold or new graph is selected after results.

Choose **signed fitting-correlation-weighted neighbor means only**. Do not also try unsigned means or ridge reconstruction. For anchor i and its outside neighbors j, estimate Pearson correlations on the prepared fitting CpG values, centering each endpoint and dividing its centered inner product by the product of centered L2 norms. Exactly constant endpoints have undefined correlation and get zero reconstruction weight, with explicit counts. Clip finite correlations to [-1,1] only after a numerical tolerance check; values beyond 1 by more than 1e-12 fail.

Set `w_ij = r_ij / sum_j |r_ij|`, and raw backup `h_i(x) = sum_j w_ij x_j`. Use the same rule separately for real and both rewired neighborhoods. Save every weight and defined/undefined flag in edge order. Isolated anchors or zero total absolute correlation retain their own input in every role. No age, validation row or scoring row contributes to these weights.

Let mu_i and sigma_i be the actual population fitting mean and SD of the prepared anchor column, calculated in float64. Let m_i and s_i be the fitting mean and population SD of the raw backup. If either sigma_i or s_i is below 1e-6, copy the anchor for every role and report that fallback. Otherwise form

`h'_i(x) = mu_i + sigma_i * (h_i(x) - m_i) / s_i`.

These fitting quantities are fixed when transforming validation and scoring rows. Exactly constant and small-SD cases are declared numerical fallbacks, not grounds to drop a unit or change the recipe.

## Blend normalization and two non-graph controls

Use the fixed increasing grid `alpha = [0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50]`. For each positive alpha, form `b_i(x) = (1-alpha)*x_i + alpha*h'_i(x)`. Compute its fitting mean c_i(alpha) and population SD d_i(alpha), then use

`z_i(x,alpha) = mu_i + sigma_i * (b_i(x) - c_i(alpha)) / d_i(alpha)`.

If sigma_i or d_i(alpha) is below 1e-6, copy the original anchor column across all roles and record the fallback. Already copied-backup columns remain exact original inputs rather than round-tripping through normalization. The alpha=0 candidate bypasses all reconstruction arithmetic and copies original MLP age predictions exactly.

This removes marginal mean/variance differences on fitting rows. It does not equalize joint covariance, higher moments, or the distribution-shift magnitude entering the frozen network. Do not claim real and rewired arms differ only in denoising quality.

The first non-graph control reconstructs S from **exactly 16 centered fitting-row principal components**, then uses the identical backup and blend normalization above. Fit an ordinary float64 SVD of centered prepared S with four BLAS threads, no whitening. Require the sixteenth singular value to exceed 1e-10 times the first; failure leaves the fixed recipe incomplete, with no smaller-rank substitution. For deterministic signs, make each loading's largest-magnitude entry positive, using the first index in a tie. Apply the fixed fitting center/loadings to other roles and reconstruct `mu + scores @ loadings.T`. This includes each anchor's own input; it is low-rank reconstruction, not leave-one-out prediction. Rank 16 is fixed, not tuned against graph performance.

The second non-graph control is mean-preserving uniform shrinkage: `z_i = mu_i + (1-alpha)*(x_i-mu_i)`, with the same grid and original alpha=0 cache. **Do not restandardize this control**, which would undo its amplitude change. It tests amplitude adjustment toward the fitting mean; it is not asserted to match graph covariance or marginal variance after graph normalization.

All representation arithmetic is float64. Cast each final nonzero-alpha input to the inherited neural input dtype, float32, immediately before unchanged batched MLP prediction. Preserve column order, device, evaluation mode and evaluation batch size. No neural gradient steps occur after the original MLP training.

## Outputs and selection

The five new outputs are:

| Arm before `__sel_pooled` | Role |
|---|---|
| `mlp_S_input_backup_real` | Sole primary, real outside graph |
| `mlp_S_input_backup_rew0` | First exact degree-preserving rewire |
| `mlp_S_input_backup_rew1` | Second exact degree-preserving rewire |
| `mlp_S_input_pca16` | Fixed within-S low-rank reconstruction |
| `mlp_S_input_shrink` | Uniform input shrinkage |

Together with six historical references, this yields 11 outputs per unit, 165 full outputs and 162,789 full prediction rows; smoke has 11 outputs and 9,075 predictions. There are 40 new validation candidates per unit (600 full), plus the separate unchanged ten-candidate historical square path (150 full).

Choose alpha separately for each new output by the first minimum pooled validation MAE in years. Grid order gives alpha=0 priority in exact ties, then the smallest positive alpha. Save the full validation prediction paths, validation metrics, chosen index and count of candidates exactly tied for the minimum. Explicitly record selected alpha=0 and any nonzero-alpha candidate whose predictions still exactly equal the baseline; do not infer engagement merely from its name or alpha.

Fix every new choice before computing any new scoring prediction. Compute only selected scoring candidates, not a scoring alpha curve. Original-off must copy cached original predictions bitwise. Recheck selected MLP parameter hashes after all inference. No scoring age or diagnostic changes graph, reconstruction, rank, grid, normalization or selection.

## Fixed development screen and reporting

Primary metric remains equal-unit mean cohort MAE: samples within cohort, cohorts within unit, then the 15 units. The sole primary advances only if it is strictly lower overall and in each of three seed means than original pooled-selected MLP, both rewires, PCA16 and shrinkage; mean-unit sample MAE must also be no worse than original MLP. No alternative primary, easier rewire, changed threshold, additional seeds or cohort exclusion follows results.

Report every output, paired unit differences, medians/sign counts, three seed means and descriptive seed SD, selected alpha and exact ties, graph/degree/overlap diagnostics, reconstruction eligibility and every fallback. Report fitting/validation and selected-scoring input perturbation RMS and prediction changes. Input perturbation should be distinguished from whether the selected output differs from baseline. Include fitting anchor/backup correlations descriptively; they partly reflect graph selection on those same rows. Retain all cohorts and the existing descriptive residual accounting after audit only.

These are heavily reused, overlapping development units. No independent-unit confidence interval, p-value, equivalence, causal noise diagnosis or universal impossibility claim is permitted. A failure concerns this fixed validation-selected estimator, not all errors-in-variables models, graph learning, or input denoising. A pass requires independent confirmation. This test closes the current input-smoothing follow-up if it fails.

## Verification and bounded execution

Before project-data fitting, exact peer review, generated mathematical/runner tests and an independent completed-artifact auditor must be ready. Tests cover signed weights, undefined correlations, isolated/degenerate fallbacks, fitting-only transformations, actual anchor mean/SD recovery, deterministic PCA reconstruction/signs, float32 inference and exact alpha=0 caching, all selection modes/ties, no scoring-label influence, graph identity, and unchanged six references. Mock the complete unit with independently generated inputs; no smoke outcome changes the recipe.

Freeze new source, dependencies, plan and exclusive bounded launcher in a fresh snapshot. Use a separate seed0/fold0 smoke, audit completed smoke artifacts, and use only its correctness, memory and runtime to decide feasibility. Then run all 15 unchanged units with a new tag. Smoke/full/retries share a 1,800-second execution cap and the absolute 08:58:46 UTC deadline. Runtime includes backbone reconstruction and PCA; no sub-30-second claim. Check competing work and use the existing GPU lock. No installations, new instances, downloads, author code, closed logs or Data writes.

The completed-artifact auditor verifies successful bound execution/source/config completion, coverage, finite aligned predictions, all six references, memberships/targets/backbone and exact E8 graph continuity, full validation path choices and cached off predictions, transform dimensions and declared fallback identities, frozen weights and recomputed metrics. Save sparse weights/correlations, PCA center/loadings/singular values, every backup/blend fitting statistic, validation paths and selected input hashes/diagnostics. Unsaved fitting matrices limit independent replay of fitting transforms; state any quantities that remain recorded certificates. Interpret the fixed screen only after all required gates pass.
