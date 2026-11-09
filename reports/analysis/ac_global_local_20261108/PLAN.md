# E9: separate common context from local graph interactions

Prepared 2026-11-08 14:07 PST. **Deferred before implementation or fitting** after the user's Grok suggestions and independent review. The next selected design is the within-cohort graph comparison in `../ac_within_graph_20261108/PLAN.md`. This common/local coefficient experiment remains an unrun proposal. The user authorized continued experiments and explicitly instructed Codex not to wait for Claude; Codex remains the sole GPU launcher.

## Question and scope

E8's real products and their own-square residuals did not pass the fixed graph screen. Both matched rewires had lower mean errors. E9 asks whether releasing the coefficient constraint between common outside-S context and local neighbor deviations reveals a benefit specific to the real edges.

For an anchor i, E8 uses H_i = x_i m_i. A common component G_i and local component L_i satisfy H_i = G_i + L_i, so one E8 coefficient implicitly weights both equally before scaling. E9 fits separate coefficients. This adds a common interaction basis; it observes no new CpGs. [G,L] and [G,H] span the same space, and ridge depends on the parameterization and scaling. Matching grids and column counts does not equate effective statistical complexity.

This is a graph-derived nonlinear residual correction, not a newly trained GCN. It tests one common-context definition, not all study effects or cell-composition models. The context is not assumed to be nuisance, independent of age, or a measured cell fraction. Reused overlapping inner units support a development result only.

## Unchanged backbone and partitions

Retain all 15 E8 units: seeds 0,1,2 and folds 0–4, with the same fixed outer exclusions and six-group inner assignment (fit groups 2–5, validation 0, scoring 1). No outer-test row participates. Preserve the fitting-only 2,000-CpG screen, MSE-EN-selected support S, outside set O, input/target scaling, age transform and one inherited MLP trajectory per unit. Every correction uses the frozen pooled-selected MLP. Keep the three native full-panel EN selectors and both MLP selectors as five exact historical references.

Reuse all three E8 outside-S graphs exactly, including the original two rewire seeds, 10-times-edge-count attempted swaps, duplicate rejection and graph invariants. No new graph construction rule or random draw is introduced.

## Common and local features

Let u_j be the usage count of outside source j in the real bipartite graph, and E the number of edges. Using the same standardized CpG inputs as E8, define the single context

`g = sum_j (u_j/E) x_j`.

Both rewires preserve every u_j, so compute g once and share it bit-for-bit. This is a source-usage-weighted common context; it is not claimed to be the exact expectation of a finite simple-graph rewiring distribution. If E is zero, the fixed experiment fails its graph gate; no redraw or alternative context is allowed.

For every non-isolated anchor define G_i = x_i*g and L_i(graph) = x_i*(m_i(graph)-g). For an isolated anchor set both G_i and every L_i to zero. Then H_i = G_i + L_i for all anchors. Zero that anchor's square column in the non-graph extension as well, so it has no extra active anchor column.

Define R_i(v) as the residual after empirical fitting-row OLS of v on [1,x_i^2]. Use the same fitting-only design/projection rule separately for G_i and each L_i. Carry its coefficients unchanged to validation/scoring. Verify R_i(H_i) = R_i(G_i) + R_i(L_i) on every role before standardization and constant-column masking. No held-out orthogonality is claimed.

Center/scale every resulting column on fitting rows with E8's 1e-6 SD floor and zero constant fitting columns on all roles. Standardize g the same way. The common block is C = [g, R(G)]. Each local block is R(L_graph). The square extension uses fitting-standardized x_i^2 for non-isolated anchors. All transformations and any numerical checks are descriptive and cannot choose features.

## Six corrections and selection

Evaluate these six outputs, all added to the same frozen MLP:

1. Scalar g only — descriptive reference.
2. Common block C only — the shared nonlocal comparison.
3. C plus real local block — **the single primary graph candidate**.
4. C plus local block from rewire 0.
5. C plus local block from rewire 1.
6. C plus the masked square block — matched non-graph extension.

Fit float64 ridge to the same in-sample standardized transformed-age residual as E8, without an added intercept. The objective remains ||r-Zb||^2/(2*n_fit) + lambda*||b||^2/2. Use lambda 1e4,1e3,1e2,1e1,1,1e-1,1e-2,1e-3,1e-4. Every joint fit refits all common and extension coefficients with one shared lambda; there is no two-penalty search or frozen-common first stage.

The scalar and C-only outputs each choose from original-MLP off followed by their nine ridge fits. Every extension chooses from the same 19-candidate order: original-MLP off, the nine cached C-only fits, then its nine joint fits. Reuse common-only predictions exactly. Choose pooled validation MAE in years; first exact tie wins, favoring off/common over joint. Scoring predictions are computed only after all six selections are fixed. Original-off uses cached MLP predictions bit-for-bit. Any selected common-only fallback must match the standalone selected C-only output exactly.

Record candidate mode (original/common/joint), lambda, actual fitted dimension, coefficients, objective, coefficient penalty and stationarity certificates in the correct fitted subspace. A common-only solution is not asserted stationary with respect to omitted local coefficients. Save spectra and common/extension contribution magnitudes as diagnostics. No diagnostic changes the fixed recipe.

There are 11 outputs per unit, **165 total**, and 96 fitting/validation candidate records per unit, **1,440 total**. The full run is expected to contain 162,789 prediction rows. E8 correction results remain historical comparisons; they are not refitted or promoted as new E9 candidates.

## Fixed development decision

Primary metric remains mean-unit cohort MAE, with mean-unit sample MAE reported separately. The real local candidate is eligible for independent confirmation only if its mean cohort MAE is lower than the original pooled-selected MLP, C-only, both rewired extensions and the square extension; all three seed-mean differences must favor it against each of those five controls. Its mean-unit sample MAE must not worsen against the original pooled-selected MLP. Scalar-g-only is descriptive.

Report all unit effects, medians, three seed means and SDs, and correctly weighted cohort contributions. Off/common selections remain reported outputs. Do not switch candidates, select an easier rewire, discard a cohort or revise the rule after seeing scores. Failure is not equivalence or proof that graphs cannot help.

## Continuity and execution gates

Before launch, freeze source, dependencies, plan, environment and launcher; pass generated-data checks and independent source review. A seed-0/fold-0 correctness smoke precedes the unchanged full 15-unit run in a separate output folder. Do not use smoke scoring performance to alter the recipe.

Compare E9 against E8 for ordered screened CpGs, support positions and S/O identities; ordered fit/validation/scoring memberships; all three edge hashes and degree vectors; pooled-selected backbone parameter hash; target mean/SD; all five exact historical predictions and available selection metadata; and inherited source/data identities. Endpoint positions without these identities are insufficient.

Audit successful launcher/config completion, immutable source, complete coverage, finite aligned predictions, historical parity, graph and feature algebra, validation-only selection/fallback identity, ridge paths and recomputed metrics before conclusions. Fitting-data-loss and stationarity values remain recorded solver certificates unless fitting matrices are independently reconstructed. No closed training/test logs are opened.

Use a new isolated snapshot and the established exclusive GPU launcher; check competing jobs immediately before launch. E9 smoke, full run and infrastructure retries share an **1,800-second execution cap**, bounded also by the existing 2026-11-09 04:49:59 UTC monitoring deadline. Every attempt is retained. A failed invariant or incomplete run is reported rather than repaired by dropping units or changing graphs after scoring.
