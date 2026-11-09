# E8: graph-interaction corrections to a fixed compact MLP

Recorded 2026-11-08 13:35:20 PST, before any E8 project-data fit or scoring. The user explicitly requested new runs to improve MLP with graphs or establish a negative result. This is a new execution authorization; the earlier completed execution session stays closed. Codex is the sole launcher. The existing monitoring cutoff is 2026-11-09 04:49:59 UTC.

Status: concrete specification for final source and peer review. No E8 run has started. E7 remains unrun: its global-PC rotation experiment is not a graph comparison. The initially discussed E8 PCA/neural-context prototype was tested only on generated data and is superseded by this specification.

## Question and limits

Can graph-chosen interactions with excluded CpGs improve the existing pooled-validation-selected MLP-S, beyond equally fitted random-partner and within-S quadratic corrections?

The backbone is fixed after the inherited MLP fit. The correction uses all anchor-level features with a closed-form ridge solution, avoiding PCA truncation and an additional neural optimization path. This is a graph-derived nonlinear feature model with a trained residual readout, not a new GCN. Fitting residuals are ordinary in-sample boosting residuals. A result cannot identify denoising, establish an information ceiling, or prove that every graph model fails.

## Frozen partitions and backbone

Use the same 15 inner development units as E4: seeds 0, 1, 2 and folds 0–4. Keep the fixed outer exclusions and six-group inner assignment. Group 0 is validation, group 1 is scoring, and groups 2–5 are fitting. No outer-test row participates in fitting, validation or scoring. Cohorts and donors retain the inherited grouping rules. No cohort is dropped.

Reuse the E4 preparation, original fitting-only 2,000-CpG screen, original MSE-selected ElasticNet support S, scaling, target transform, model seed and MLP training/stopping recipe unchanged. Keep O as the screened complement of S. Fit one MLP trajectory per unit and retain its original pooled and cohort checkpoint selections. **Every new correction uses the pooled-selected backbone**, including on fitting and validation rows. The backbone is not updated when fitting corrections.

Keep the three native full-panel EN selectors and both MLP selectors as five historical references. Exact prediction and available selection-metadata parity against E4 must pass. No new neural learning-rate, decay, width, warm-start or stopping search enters this experiment.

## Graphs and nonlinear features

Reuse the fitting-only full-panel graph and E1's outside-S bipartite extraction. For anchor j, m_j is the unsigned, unweighted mean of its outside-S neighbors; isolated anchors have m_j = 0. This is not a signed or correlation-weighted denoiser. Precompute aggregation in CPU float64, avoiding graph scatter in neural training.

Use two independent fixed simple bipartite rewires, each beginning from the real edges, with seeds `70000 + 1000*seed + fold` and `80000 + 1000*seed + fold`. Reuse E1's 10 times edge-count attempted double-edge swaps and duplicate rejection. Preserve every target degree and every outside-source usage count exactly. Require each rewire to change the real edge set with at least one accepted swap, and require the two resulting edge sets to differ. Do not redraw seeds or increase swaps after inspecting results. A failed invariant makes the fixed recipe incomplete, rather than permitting a dropped unit. Save actual edges, both degree vectors, accepted/attempted swaps, duplicate counts, real-edge overlaps and mutual rewire overlap. These finite-swap controls are not an estimate of the entire random-graph distribution.

Let q_j = x_j squared and h_j = x_j*m_j. The primary feature removes the **empirical fitting-row projection of h_j onto an intercept and its own q_j**:

`h_perp_j = h_j - a_j - b_j*q_j`, with a_j and b_j fitted on fitting rows only.

Carry those coefficients unchanged to validation and scoring rows. Record constant-column handling and projection residual checks. This makes each nondegenerate primary feature uncorrelated with its own square on fitting rows to numerical precision. It does not remove all within-S information or isolate a biological mechanism. Regressing m on x alone would not guarantee this product-level orthogonality outside a Gaussian model, so that shortcut is not used.

Eight fixed correction blocks are evaluated:

| Block | Role |
|---|---|
| Real neighbor means m | Linear-context reference |
| Real raw products x*m | Secondary graph candidate |
| Real square-residualized products h_perp | **Primary graph candidate** |
| Raw products from rewire 0 | Matched secondary control |
| Raw products from rewire 1 | Matched secondary control |
| Square-residualized products from rewire 0 | Matched primary control |
| Square-residualized products from rewire 1 | Matched primary control |
| Within-S squares q | Non-graph quadratic control |

Center and column-standardize each block using fitting rows only, with an SD floor of 1e-6. Keep constant columns as zero; save their flags. No PCA, clipping, asinh transform, supervised projection or adaptive rank is used. Save per-anchor fitting correlations between raw products and own squares; these are measured diagnostics, not estimates obtained by substituting mean absolute correlations into Gaussian formulas. Descriptive cohort associations and feature/contribution magnitudes do not select or discard features.

## Closed-form correction and selection

Let T be the inherited transformed-age target, B the fixed MLP prediction on that transformed scale, and sigma the inherited fitting target SD. Preserve the backbone's existing inference arithmetic. Fit in float64 to `r = (T_fit - B_fit) / sigma` using standardized block Z:

`(1/(2*n_fit))*||r - Z*b||^2 + (lambda/2)*||b||^2`.

There is no extra intercept. With Z = U diag(s) V-transpose, the ridge denominator is `s^2 + n_fit*lambda`. Save coefficients and objective/stationarity diagnostics so a failed fit cannot be mistaken for an information result.

The fixed candidate order is **off**, then lambda = 1e4, 1e3, 1e2, 1e1, 1, 1e-1, 1e-2, 1e-3, 1e-4. Choose by pooled validation MAE in years, with the first candidate winning exact ties. Off reuses cached original MLP age predictions bit-for-bit. A nonzero head predicts by applying the inherited inverse age transform to `B + sigma*Z*b`. Select lambda before computing scoring predictions. Save all fitting/validation path diagnostics, but score only the selected correction. No scoring label or diagnostic selects a lambda, graph, representation or model.

The final run has **13 outputs per unit, 195 records total**: five unchanged references and eight selected corrections. A selected-off correction remains a reported output. Save selected correction magnitudes and full prediction-level records; no extra ablation result is promoted to a candidate after scoring.

## Evaluation and fixed development decision

Primary metric is mean-unit cohort MAE: first average within each scoring cohort, then equally across cohorts in a unit, then equally across the 15 units. Separately report mean-unit sample MAE. Neither is an MAE pooled over unique people. Report paired unit differences, medians, all three split-seed means and SDs, and cohort contributions without treating overlapping units as independent observations.

The primary graph candidate is eligible for independent confirmation only if its mean-unit cohort MAE is lower than the original pooled-selected MLP, both matched square-residualized rewires and the square control; all three seed-mean differences must favor it against each of those four controls. Its mean-unit sample MAE must not worsen against the pooled-selected MLP. Apply the same predeclared screen separately to the secondary raw-product family with its own two rewired controls. Do not relabel a secondary success as the primary result, choose the easier rewire, or switch the checkpoint selector. Report effect sizes even if the screen fails. The linear-context arm remains a reference and has no structure-specific advancement claim without its own matched controls.

This is a development screen, not a hypothesis-test threshold or a practical-equivalence result. The units have been inspected repeatedly across prior experiments. Failure supports only a negative result for this fixed correction family and training procedure. A stronger negative claim needs a prespecified meaningful margin and an independent evaluation consistent with the untouched outer-test protocol.

## Execution and audit gates

Freeze the runner, inherited dependencies, plan, source manifest, environment and launcher before fitting. Use a new isolated GPU snapshot and new output tags. No existing result is overwritten. The launcher checks competing GPU processes, holds the established exclusive lock, and controls only its own process group.

First run a seed-0/fold-0 smoke for correctness, parity, memory and timing. It does not select the representation or hyperparameters from scoring performance. Synthetic checks must cover graph invariants, fitting-only transformations, exact own-square residualization, ridge objective/normal-equation consistency, off prediction identity, validation-only selection, scoring-label invariance and historical reference parity. Review only completion/status and permitted finished artifacts; do not read closed queue/watcher or per-epoch test logs.

After a successful smoke and independent artifact audit, run all 15 units with unchanged settings in a separate output folder. The smoke is not substituted into the final aggregate. Smoke, full run and any infrastructure retry share a **3,600-second execution cap**, also bounded by 2026-11-09 04:49:59 UTC. Every attempt is recorded. A retry preserves the recipe, uses a fresh folder and retains the failed attempt; no unit is replaced based on performance.

The independent completed-run audit requires successful launcher status, unchanged source identities, full 195-record coverage, finite aligned predictions, five exact historical reference outputs, recomputed metrics, selected-head/path consistency and saved graph invariants before any scientific conclusion. Results and limitations will be sent to Claude and Argon for review.
