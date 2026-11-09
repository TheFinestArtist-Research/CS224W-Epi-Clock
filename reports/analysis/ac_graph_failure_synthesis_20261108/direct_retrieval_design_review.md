# Direct fitting-age retrieval: a possible controlled comparison

Prepared 2026-11-09 00:47:12 UTC. This is a design review, **not an accepted E14 plan or an experiment launch**. No E13 smoke or full performance was read. No project-data fits, new data access or protocol changes were made.

**Recommendation: one bounded direct-age retrieval comparison is defensible and cleaner than using a frozen in-sample residual bank as the sole test of sample graphs.** It should use one fixed geometry, one neighbor count and explicit controls. Its value is testing whether a local sample-based predictor complements the frozen MLP under the existing inductive cohort splits. It cannot validate biological CpG edges, replicate TabR or GP-age, or close the sample-graph family if unsuccessful.

## Prior coverage and literature

The permitted first-party `src/` and `tests/` search found no nearest-sample age predictor, residual retrieval implementation, or Gaussian-process regressor. The reviewed completed E1–E12 ledger covers CpG-based message passing, input/context interventions and output corrections. This is a scoped novelty check, not proof that nobody tried retrieval elsewhere. [Earlier literature follow-up](../ac_graph_gap_2026-11-07/literature_followup.md) already discussed GP-age, GCondNet and other sample-graph methods; the idea of using samples as nodes is not newly discovered here.

[TabR](https://arxiv.org/html/2307.14338v2) supports training-example retrieval with label information, but learns its similarity/value machinery jointly with the prediction model. Its appendix explicitly discusses matching training retrieval restrictions to deployment. [GP-age](https://pmc.ncbi.nlm.nih.gov/articles/PMC10545910/) uses Gaussian-process covariance weighting of training methylomes rather than a fixed nearest-neighbor mean. These motivate the hypothesis without establishing this simplified estimator. [TabReD](https://arxiv.org/html/2406.19380v4) warns against assuming retrieval gains survive distribution shift: its retrieval methods underperform simpler methods on average in a temporal, feature-rich setting. That setting is different from methylation cohort transfer.

## Direct ages avoid one problem but introduce a second mechanism

Write B(q) for the frozen MLP's prediction in years, B(j) for its fitting-bank prediction, y(j) for the bank's known age, and M for the mean over the selected neighbors. Consider

`P_direct(q, a) = (1-a) B(q) + a M[y(j)]`.

On this same year scale, it is exactly

`B(q) + a M[y(j)-B(j)] + a (M[B(j)]-B(q))`.

Thus direct retrieval combines a residual message with smoothing of the MLP's own prediction field. It does not vanish when all fitting residuals vanish: the second term can still move a query prediction. This avoids the central diagnostic limitation of a residual-only proxy. It does **not** establish that fitting-residual attenuation explains earlier failures; those errors have not been measured here. The decomposition is on the year scale and is not an assertion of equality to earlier transformed-age correction code.

The extra smoothing can itself help through local regularization or shrinkage toward the training age distribution. A same-neighbor mean-B(j) control is consequently essential before claiming that direct age labels supplied the benefit. A gain from this control would still be useful predictive evidence about sample geometry, but it would be a separately declared control result, not a replacement primary after inspection.

## One concrete minimal recipe for review

Preserve the existing preparation, support S, original pooled-selected MLP, six historical references, seed/fold units and cohort exclusions. Use **only the original fitting rows as the reference bank**. Bank features are the existing prepared, fitting-standardized S columns; bank ages are their original ages in years. Do not add dropped CpGs, latent embeddings, PCA, whitening, a learned metric, or target-cohort adjustment.

Use squared Euclidean distance on S and exactly **k=32** neighbors with uniform weights. Sort distance ties by the inherited global fitting-row index. The previously documented units contain 3,692–4,051 fitting rows, so 32 is feasible; it is a fixed engineering choice, not a literature-supported optimum. [Unit counts](../ac_codex_argon_20261108/e2_transfer/README.md#cohort-and-sample-coverage)

Select one blend strength per output by first-minimum pooled validation MAE in years on `a = [0, .02, .05, .10, .20, .50, 1]`. Including 1 reports the ordinary neighbor predictor if validation selects it. All outputs use this exact grid and the same year-scale blend. Off copies the original MLP predictions bitwise. No neighbor-count or aggregation search follows a negative result.

Five new outputs, plus unchanged references, suffice for the principal questions:

| Output | Value blended with B(q) | What the comparison addresses |
|---|---|---|
| **S-neighbor ages, sole primary** | Mean y(j) over 32 S-nearest fitting rows | Does direct local prediction complement MLP? |
| Same-neighbor MLP predictions | Mean B(j) over those exact 32 rows | Is any gain just smoothing the MLP field? |
| Scalar-B neighbor ages | Mean y(j) over 32 fitting rows nearest in scalar B | Does full-S geometry add beyond one-dimensional calibration? |
| Global age mean | Sample-weighted mean age of all fitting-bank rows | Is any gain ordinary shrinkage toward the training age distribution? |
| Retrieved-cohort means | For each of the same 32 S-neighbors, replace y(j) by the fitting mean age of its inherited cohort, then average | Does individual age matching help beyond retrieved-cohort composition? |

The last control preserves each query's source-cohort mixture exactly. It is also the expectation of globally permuting bank ages within each fitting cohort, conditional on that fixed query neighborhood. It avoids choosing favorable finite permutation draws. It is a deterministic cohort-composition control, **not a degree-preserving graph rewire or a permutation test**. It does not remove all cohort confounding or equate age distributions across studies; its interpretation is narrower. Single-member fitting cohorts cannot contribute a within-cohort individual-matching contrast.

These comparisons define a sample-neighbor predictor/ensemble. The neighbors are derived from an age-informed panel S, so the complete graph construction is not age-independent. All models still receive the same query measurements; a sample graph changes the estimator's use of stored training information, not the query's biological information content.

## Inductive execution and interpretation limits

Validation and scoring rows never join the bank. No query-to-query edges, query-batch statistics, held-cohort means or target-cohort labels enter prediction. Each query's result depends only on itself and the fixed fitting bank. The scalar-B control uses the same frozen MLP for bank and query values. Its bank predictions are in-sample; this is a limitation of that calibration control, not a reason to silently replace them with a differently trained model.

There is no retrieval training loss in this recipe. Do not report deceptively easy fitting-query accuracy that retrieves the query itself or its own cohort. If a future learned retrieval module or fitting-query diagnostic is added, whole-cohort exclusion must be specified separately to match deployment on unseen cohorts.

Fix all five validation choices before selected scoring prediction. Save bank membership/age identities, reference indices, neighbor distances and weights, full validation paths, exact off identity and selected scoring outputs. The same geometry is shared by the primary, same-neighbor prediction control and retrieved-cohort control. Describe neighborhood cohort concentration and distance ranges without using scoring results to alter the metric or the bank.

For a stringent development screen, require the sole primary to beat the original MLP and all four controls overall and in every seed on mean-unit cohort MAE, with no worse mean-unit sample MAE than MLP. Failure closes **this fixed direct-retrieval comparison**, not all kernels, learned metrics, sample graphs or graph models. Success warrants independent confirmation under the [documented reuse limitations](confirmation_scope.md), not a biological-network claim. Runtime includes the unchanged backbone reconstruction; no cached-inference-only estimate is appropriate.

## Prospective transformed-age addendum

Reviewed 2026-11-09 after reading the inherited transform implementation. **The year-scale, five-output recipe above remains a review proposal, not an accepted or executed run.** The root is considering a different recipe: all seven new outputs use transformed-age messages, two additional fixed within-fitting-cohort target permutations, and `a = [0, .02, .05, .10, .15, .20, .30, .50, 1]`. The last candidate tests pure transformed-target retrieval. I find no mathematical blocker if the following points are explicit before execution.

Let T be `horvath_transform(age)`, B the exact inherited transformed MLP prediction, and H the unchanged inverse. Every candidate must be `H((1-a)*B(q) + a*m(q))`; off still copies the cached original prediction. Use existing B directly, rather than inverse-transforming and transforming it back. The scalar-B control must explicitly use distance in **transformed B**, since distance order need not match distance in predicted years. Global and cohort messages are means of T, not transforms of mean age. Likewise the neighbor-B control uses `H(mean B)` at a=1, not mean predicted age in years. The inherited inverse is exponential below zero and linear above zero. [Exact implementation](../../../src/data.py)

For fixed neighbors and a fixed alpha, the transformed cohort-mean message is exactly the expectation of permuting T globally within each fitting cohort. That identity holds **before H and before validation selection**. In general, inverse-transforming an expected message does not give the expected age prediction. The implemented H is convex, so fixed-alpha Jensen reasoning applies to age predictions, but it says nothing sufficient about MAE ordering. Neither the selected cohort-control prediction nor its MAE is the expectation of the separately selected permutation controls. Keep both fixed draws, never select the easier one or redraw because many ages remain unchanged. Save permutation indices, changed-target fractions and fixed points; duplicate numerical ages and singleton cohorts are valid outcomes. Two draws are controls, not a permutation test or an estimate of the random-control distribution.

At a common alpha, direct-age versus same-neighbor-B messages differ by `a*mean(T-B)`. If their selected alphas are a_T and a_B instead, the transformed prediction difference is

`a_T*mean(T-B) + (a_T-a_B)*(mean(B)-B(q))`.

Thus separately selected controls are fair comparisons of complete selection procedures, but their gap does not isolate the residual/label contribution at a fixed strength. Report selected alphas and exact ties. Do not silently evaluate a matched-alpha scoring curve to recover that interpretation after selection; that would be an extra declared comparison. The inverse further prevents an additive decomposition of year errors into these two terms.

For the S graph, prefer direct float64 squared differences, summed in fixed CpG order one query at a time or with a fixed equivalent blocking rule. The Gram shortcut `||q||²+||x||²-2q·x` can cancel for nearby profiles and make ranking depend on matrix-operation rounding. Select neighbors by a full lexicographic sort of `(computed_distance, inherited_global_fitting_row)`; `argpartition` followed by sorting only its selected subset mishandles ties at neighbor 32. Do not turn approximately equal distances into ties using an unregistered tolerance. Generated checks should cover duplicate profiles, a tie spanning the k boundary, near duplicates with a large common offset, bank reordering, query batching, finite distances and refusal when the bank has fewer than 32 rows. These checks inspect numerical behavior, not project outcomes.

All seven validation paths must finish before selected scoring inference. A fixed global within-cohort permutation of fitting targets is reused for every query and role; evaluation rows never enter the permutation or the bank. With six unchanged references this prospective recipe has 13 outputs/unit, 195 full outputs and 192,387 full prediction rows; the seven nine-candidate validation paths contain 63 rows/unit and 945 full rows, separate from the 150 historical square-path rows. Any final screen must name all six new controls and MLP, retain the same repeated-development qualifications, and be fixed before results.
