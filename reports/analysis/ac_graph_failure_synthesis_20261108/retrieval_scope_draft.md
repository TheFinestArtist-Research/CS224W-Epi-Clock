# Inductive sample retrieval: scope review, not an accepted experiment

Prepared 2026-11-09 00:22:56 UTC. No fits, new data access, or evaluation were performed for this note. It does not amend the existing protocol or designate another experiment.

**Recommendation: retain sample retrieval as a distinct hypothesis, but do not treat a cheap frozen-MLP residual-neighbor screen as a decisive test of it.** Such a screen can answer a narrow engineering question and is feasible within the existing inductive development design. I would place it behind the already-reviewed input-denoising question, and would not use its failure to close the sample-graph family. A stronger retrieval study needs a separately designed treatment of held-cohort prediction errors and fitting-time retrieval.

## What the primary literature supports

[TabR](https://arxiv.org/html/2307.14338v2) combines a feed-forward model with retrieval from training examples, using their features and labels. Its useful similarity and value modules are learned; it is not a frozen MLP plus averages of that MLP's fitting residuals. Appendix B explicitly cautions that training retrieval should resemble deployment, including restrictions on retrieving related objects. That supports excluding the query's whole cohort when learning a retrieval module for leave-study-out prediction. It does not establish that frozen residual neighbors transfer between methylation studies.

[TabReD](https://arxiv.org/html/2406.19380v4), Table 3, provides relevant counterevidence: TabR has worse RMSE than plain MLP on four of its five regression datasets, with Weather the exception. The authors discuss temporal shift and feature complexity as possible explanations, not established causal mechanisms. This is industrial temporal-shift evidence, not a methylation leave-study-out experiment.

[GP-age](https://pmc.ncbi.nlm.nih.gov/articles/PMC10545910/) demonstrates a methylation predictor based on similarities to training samples through Gaussian-process regression. Its 30-CpG model reports **median** absolute error 2.24 years and RMSE 3.61 on the held-out GSE84727 study, with 665 samples. The headline 80-CpG GP-versus-ElasticNet comparison belongs to its separate held-out-sample evaluation. These results motivate sample-similarity models; they do not compare a residual-neighbor correction against our MLP or establish a biological graph effect. Their metrics and splits differ from ours.

## Why the frozen proxy has limited diagnostic power

Let B be the frozen MLP on the inherited transformed-age scale, and let the bank contain fitting rows only. A simple correction is

`B_new(x) = B(x) + alpha * mean_j[T_j - B(x_j)]`,

where j runs over a fixed number of nearby fitting samples. The inherited inverse transformation gives predicted years. This defines a query-to-training-sample graph or, equivalently, a local residual smoother.

The bank errors are in-sample residuals of the same model that supplies B. They are legitimate training quantities, but need not resemble errors on a new cohort. A flexible model can absorb fitting-cohort offsets or local patterns that remain unpredictable on held-out cohorts. In the interpolation limit the entire residual bank is zero, so this correction is identically zero regardless of whether direct label retrieval could work. This establishes a limitation of the proxy; it does **not** show that the actual current residuals are dominated by noise or quantify their attenuation.

Cross-fitting is not a drop-in repair. Cohort-held-out bank residuals come from models trained on less data and possibly different supports. Combining them with a final full-fit MLP creates a residual-definition mismatch. Properly assessing that alternative requires an agreed complete fitting and selection procedure; a negative cheap proxy cannot stand in for it.

Distances present another unresolved assumption. Raw standardized S distances can reflect correlated features, age and study structure. The existing 64-dimensional MLP hidden state was optimized for prediction, not neighbor quality, and the clock also has a direct linear skip. Hidden distance alone can therefore omit information carried by that skip. With ReLU units, positive channel rescalings and reciprocal output-weight changes can preserve predictions while changing Euclidean hidden distances. Fitting-only channel standardization fixes that particular scaling issue, but does not validate the geometry. These are reasons to avoid casually trying multiple latent layers, normalizations and distance functions on the already reused units.

## Minimal defensible proxy if the root chooses to run one

Use one prespecified raw-S metric: squared Euclidean distance on the existing fitting-standardized S values, with deterministic sample-index tie-breaking. Keep one fixed neighbor count, for example 32, and a short nonnegative correction grid such as `alpha = {0, 0.25, 0.5, 1}`. These are proposed fixed choices, not values supported as optimal by the papers. Off must copy the original MLP prediction exactly. Keep the original validation selector, scoring cohorts and all three seeds. No learned metric or further residual fit is necessary.

Required comparisons should answer separate questions:

- Original MLP: does the complete correction help?
- Neighbors using only scalar B distance, with the same count and alpha grid: does full-S geometry help beyond local age-prediction calibration?
- Global fitting-bank mean residual, with the same alpha grid: is the gain merely an intercept adjustment?
- Two fixed global within-cohort permutations of bank residual values, preserving each query's neighbor identities and weights: does individual residual matching help beyond the retrieved cohort composition?

The last control preserves the cohort contribution and weight profile of each query, and the residual distribution within each fitting cohort. It is a **residual-assignment control**, not a degree-preserving graph rewiring or a formal permutation test. A global bank permutation is fixed before any query arrives, so predictions remain independent of what other evaluation queries happen to be batched with them.

Neither validation nor scoring rows enter the bank. There are no query-to-query edges, held-cohort normalization, or target-cohort aggregates. Validation ages choose alpha; scoring ages are read only after all choices are frozen. If retrieval parameters are later learned using fitting queries, exclusion of each query's entire fitting cohort becomes necessary to match the intended deployment setting; that learned alternative is outside this proxy.

A convincing development result would require the primary to beat the MLP and all fixed controls overall and in each seed on the declared cohort metric, without worse mean-unit sample MAE. Report correction selection, neighbor-cohort concentration and out-of-bank distances descriptively; do not use them to redefine the graph after scoring. Failure establishes only non-advancement of this fixed in-sample-residual smoother. Success motivates separate confirmation, given the [documented development reuse](confirmation_scope.md). Neither outcome proves or disproves useful biological CpG edges, TabR, GP-age, or sample graphs generally.
