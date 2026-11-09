# E14: inductive participant retrieval around the frozen MLP

Prepared 2026-11-09 00:52:08 UTC. **Scientific specification agreed by Argon A030.** The exact reviewed draft SHA256 `3544b6f2218fa86921b8dd8b9c9cbe4288158c17c9ea65e2f186d4cba04dda1b` is retained in `provenance/PLAN.peer_reviewed.md`; this revision changes only title and status wording. The human authorized continued controlled experiments through 2026-11-09 08:58:46 UTC. Codex is the sole GPU launcher. E13 is running; its performance has not informed this specification. E14 may start only after E13 completes, its audit passes, and generated checks and source review are complete. The primary outer-test protocol is unchanged.

## Question and scope

Does a fixed graph from a new participant to fitting participants improve the original MLP by retrieving their known ages, beyond smoothing its own predictions, one-dimensional calibration, global age shrinkage, and retrieved fitting-cohort composition?

This is a nearest-neighbor estimator combined with a frozen model, not a new biological CpG network. The retained CpG support is age-informed. Retrieval changes how stored training information is used; it supplies no new query measurements. It differs from the already tested CpG graphs and context corrections. The scoped first-party source review found no completed implementation of this particular predictor. [Design review](../ac_graph_failure_synthesis_20261108/direct_retrieval_design_review.md)

Direct targets avoid the limiting case where an interpolating model has an all-zero fitting-residual bank. They also smooth its prediction field: on one common scale, `(1-a)B(q)+a mean(T_j) = B(q)+a mean(T_j-B(j))+a(mean(B(j))-B(q))`. This motivates a same-neighbor prediction control. It does not establish that actual fitting residuals are negligible or explain earlier failures causally.

TabR learns its retrieval machinery; GP-age fits Gaussian-process covariance weights. This fixed raw-S neighbor mean reproduces neither method. A failure closes this specified comparison, not sample graphs, learned metrics, kernels, or all graph models. Missing-probe robustness remains a separate question; no corruption or platform mask enters this experiment.

## Inherited fitting and reference outputs

Use unchanged E8 preparation and fitting from `src/graph_interaction_context_ac.py`, SHA256 `cf9eaad931e25f32af504ed635d85db664d0d6602cd9120f14de3e3dd1c86849`. Preserve seeds 0,1,2, folds 0–4, outer exclusions, six-group inner split (fitting groups 2–5, validation 0, scoring 1), original full 2,000-CpG screen, native pooled-MSE-selected ElasticNet support S, target transformation, preprocessing, model seed and training trajectory. Preserve both original MLP selectors and the legacy S-square ridge path. New arms use only the original pooled-selected MLP, with no further neural fitting.

All six historical references must reproduce exactly against completed E8: `enet__sel_pooled_mse`, `enet__sel_pooled_mae`, `enet__sel_cohort_mae`, `mlp_S__sel_pooled`, `mlp_S__sel_cohort`, and `mlp_S_ridge_square__sel_pooled`. E8 audit SHA256 is `1e02710b4121c8abfd5afa8458630bb1166111ed5b64bf98942f41e50cd4cbdd`. Retain fitting/validation/scoring row and cohort identities, full screen/S/O order, target statistics, initial/selected backbone hashes and reference selection metadata. No CpG graph is needed by the new retrieval method; do not substitute sample-graph degrees for historical CpG-graph continuity.

Reconstruct the original backbone rather than assuming inference is free. Preserve inherited float32 neural inference, multiplication by target SD and float64 offset, followed by the original inverse age transform. The neural loss uses transformed age; the pooled checkpoint selector and all new selectors use pooled validation MAE in years.

After E13 has completed and passed its independent audit, also require the new fitting/validation/scoring S-input hashes and all three transformed baseline prediction arrays to match the completed E13 originals exactly. Bind that completed audit and its input identities in provenance before source freeze. This uses only common baseline artifacts, not E13 candidate performance or selection.

## Fixed bank and two query graphs

The bank is the ordered original fitting rows only. Save its row/sample/cohort identities, original ages and transformed ages `T_j` from the unchanged fitting target arithmetic. Validation and scoring rows never enter it. Require at least 32 fitting rows, disjoint row and cohort memberships, finite inputs and unique bank row identities. A failure stops the fixed recipe; there is no smaller-k fallback.

The primary graph retrieves exactly **k=32** bank rows using squared Euclidean distance on the inherited prepared, fitting-standardized S columns. Convert those already prepared values to float64 without refitting any transformation. For each query, subtract its vector from every fitting vector, square the differences and sum in the fixed S-column order with NumPy float64 arithmetic. Use direct differences, not the norm-minus-dot-product identity. Processing one query at a time avoids a query-by-bank-by-feature allocation. Fix the runtime environment and four BLAS threads; the distance formula needs no fitted covariance, whitening, PCA, hidden embedding or learned metric.

Sort by the computed float64 distance, then by inherited global fitting-row index, and take the first 32. Do not use an unstable partial selection at a tied boundary. Uniform weights are exactly 1/32. Save selected bank positions, global row indices, squared distances and weights for validation and scoring. No query-to-query edges, query-batch statistics or held-cohort normalization are allowed.

The scalar control uses the same procedure on the frozen transformed MLP prediction B, with distance `(B(q)-B(j))**2`. Its bank predictions are in-sample predictions of the original model; this calibration control does not claim cross-fitted errors. No fitting-query accuracy is needed or reported. A future learned retrieval loss would require separately specified whole-cohort exclusion and is outside this experiment.

## Values, permutations and seven fixed outputs

Use one consistent **Horvath-transformed age scale** for all bank values, cohort/global means and blends. For positive alpha, form `(1-alpha)*B(q)+alpha*V(q)` in float64 and apply the inherited inverse transform. Alpha zero bypasses this arithmetic and copies the original MLP year predictions bitwise. Do not try a second year-scale version.

| Arm before `__sel_pooled` | V(q) | Role |
|---|---|---|
| `mlp_S_knn32_target` | Mean fitting T over the 32 S-nearest rows | Sole primary |
| `mlp_S_knn32_mlp_pred` | Mean fitting B over those exact same rows | Prediction smoothing |
| `mlp_S_knn32_scalar_b_target` | Mean fitting T over the 32 scalar-B-nearest rows | One-dimensional calibration |
| `mlp_S_knn32_cohort_mean_target` | Replace each S-neighbor T by its fitting-cohort mean T, then average | Retrieved cohort composition |
| `mlp_S_knn32_target_perm0` | Mean permuted T over the same S-neighbors | First assignment control |
| `mlp_S_knn32_target_perm1` | Mean permuted T over the same S-neighbors | Second assignment control |
| `mlp_S_global_target_mean` | Sample-weighted mean T of the whole fitting bank | Global shrinkage |

Construct each permutation once globally within every fitting cohort, before any query prediction. Use independent `np.random.Generator(np.random.PCG64(seed))` streams with seeds `91000+1000*seed+fold` and `92000+1000*seed+fold`. Iterate fitting-cohort string identifiers in sorted order; within each cohort, permute bank positions in their existing order. Save the complete bank-to-bank index maps and require bijections that preserve cohort membership. Do not redraw an identity or duplicate permutation. Single-member cohorts remain unchanged.

These are target-assignment controls, not degree-preserving graph rewires or a formal permutation test. The deterministic cohort-mean value is the expectation of within-cohort permuted values on the transformed scale. It is not generally the expected year prediction after nonlinear inversion, expected absolute error, or expected validation-selected procedure. Two draws do not estimate a randomization distribution. Controls address their stated contrasts; they do not remove every source of cohort confounding or identify a causal biological mechanism.

## Selection and saved evidence

Use the same fixed increasing nine-point grid for all seven outputs: **`[0,.02,.05,.10,.15,.20,.30,.50,1]`**. The endpoint 1 includes pure retrieval. Small weights are an engineering choice made before results, not a finding that raw kNN is inaccurate. Neither k nor the metric, scale, grid, permutations or arm set changes after scoring.

Select separately by the first minimum pooled validation MAE in years. Grid order favors off in exact ties, then the smaller positive alpha. Save full validation paths, metrics, chosen index and exact tie count. Fix all seven choices before any new selected scoring prediction. Compute only the selected scoring candidates; do not calculate or inspect a scoring alpha curve. Separately selected strengths mean primary-versus-control differences compare complete selected procedures, not an algebraic label contribution at a common alpha.

There are 13 outputs per unit: six references and seven new outputs. The full run has 195 arm-unit rows, 192,387 prediction rows, 945 new validation-path rows and 150 separate legacy square-path rows. The seed0/fold0 smoke has 13 arm-unit rows, 10,725 prediction rows, 63 new validation-path rows and 10 legacy square-path rows.

Save the prepared S bank, validation and scoring matrices losslessly as numeric arrays, preserving the original prepared dtype and column order; never pickle. Also save baseline transformed prediction arrays, bank targets, cohort-value assignments, permutation maps, neighbor indices/distances/weights, per-query retrieved values and validation paths. This allows an independent auditor to recompute all neighbor choices and blend arithmetic rather than relying only on certificates. Keep these derived matrices and model arrays as internal untracked run artifacts; never commit data, model arrays or files over 10 MB.

Save numeric selected-backbone state arrays and their parameter hashes; require no mutation after inference. Saved prepared inputs support exact retrieval replay, but do not independently prove that upstream feature selection and preparation used only fitting rows. Historical continuity, pinned source, generated independence checks and source review provide the separate evidence for that claim.

## Fixed development screen and interpretation

The sole primary advances only if its equal-unit mean cohort MAE is strictly lower overall and in each of three seed means than the original pooled-selected MLP and **all six controls**. Mean-unit sample MAE must also be no worse than MLP. Keep all scoring rows and cohorts. No alternate primary, easier control, extra seeds or post-hoc subgroup selection replaces this rule.

Report all arms, paired unit differences, median/sign counts, three seed means and descriptive seed SD, selected alphas/ties, exact baseline equality, and prediction-change magnitude. For both neighbor geometries, describe the maximum fitting-cohort share and inverse sum of squared cohort shares for each query, distance quantiles and boundary-tie counts. Summarize them with clearly labeled weighting, without using them to redefine the graph. A concentrated neighborhood is a descriptive association, not proof of technical batch matching. Report transformed mean target-minus-B messages descriptively; no claim that earlier fitting residuals are noise-dominated follows.

After the completed-artifact audit, retain the existing descriptive cohort residual accounting, with MAE = mean-centered MAE + remainder and absolute cohort-mean residual reported separately. None is a causal batch estimate. The 15 overlapping units have been repeatedly inspected. No independent-unit confidence interval, p-value, equivalence, untouched-test claim or universal impossibility conclusion is permitted. A pass motivates confirmation under a frozen recipe; a failed screen concerns this fixed validation-selected estimator.

## Verification and execution limits

Before project-data fitting, freeze the exact reviewed plan, source and dependencies in a new snapshot. Generated tests must cover direct distances, ties at the 32nd neighbor, bank permutation bijections, constant/degenerate scalar predictions, transformed-age inversion, cohort/global means, exact off/tie selection, no query-batch dependence, no validation/scoring ages entering retrieval, all choices before selected scoring, historical baseline parity and immutable outputs.

Prepare an independent completed-artifact auditor before fitting. It must verify bound successful launcher/config completion and source identities before parsing performance; full coverage and all reference/parent continuity; exact saved distances, sorted nearest indices and uniform weights; cohort assignment maps and both deterministic permutations; validation paths, first-minimum choices and exact off predictions; selected scoring blend arithmetic; frozen model hashes; and all metrics/screen comparisons. Explicitly distinguish upstream fitting certificates from independent replay on saved prepared inputs.

Use a separate seed0/fold0 smoke, inspect only completed audited artifacts, and use correctness, memory and runtime rather than smoke performance to decide feasibility. Then run the unchanged 15 units under a new tag. Smoke, full and retries share a **2,400-second execution cap**, with an absolute stop at 08:58:46 UTC. Check existing GPU work and use the exclusive bounded launcher. No installs, new resources, downloads, author code, closed logs, Data writes or protocol edits are authorized by this draft.
