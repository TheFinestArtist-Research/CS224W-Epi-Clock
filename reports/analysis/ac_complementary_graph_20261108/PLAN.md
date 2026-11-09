# E10: supervised complementary products around the frozen MLP

Prepared 2026-11-08 before E10 fitting. The user authorized continued graph experiments and asked not to wait for Claude. E8 and E9 have completed and failed their fixed development screens. Their results motivated this different pairing procedure; the same development units are reused. Codex is the sole GPU launcher.

## Question and scope

Can a bounded search for predictive CpG products improve the frozen MLP beyond the selected inputs used additively, nonlinear additive features, products among existing inputs, and two randomized pairings?

This is a supervised product-feature recipe, not a test of an independent biological network. Fitting scores are optimistic after selection. The selected outside-source set is supervised; rewires condition on that set rather than randomizing the entire discovery procedure. A success would warrant independent confirmation. It would not identify causal interactions, conditional information, or an improvement on untouched outer tests. A failure cannot prove that graphs are universally unhelpful.

## Frozen preparation and backbone

Inherit E8's runner SHA `cf9eaad931e25f32af504ed635d85db664d0d6602cd9120f14de3e3dd1c86849` and its plan. Keep seeds 0,1,2 and folds 0–4; outer exclusions; six-group inner split (fit 2–5, validation 0, scoring 1); 2,000-CpG fitting screen; native MSE-ElasticNet-selected support S and complement O; preprocessing; transformed age; and one original MLP trajectory with its two selectors. Each correction uses the frozen pooled-selected checkpoint. No cohort or scoring row is dropped.

The three native ElasticNet references, two MLP references, and unchanged E8 S-square correction must match E8 exactly. Support and backbone checkpoint inherit validation selection. Discovery below uses fitting rows only, but the complete pipeline is not validation-independent or cross-fitted. No new neural training recipe, broader CpG panel, cell-composition model or cohort centering is added.

## Bounded discovery

Use original prepared standardized CpG values. Write B for the frozen MLP prediction on the transformed-age scale, T for transformed age, and r=(T-B)/y_sd on fitting rows.

For each S anchor i, sample 32 distinct O candidates without replacement, or all O if fewer than 32 exist. Candidate populations are ordered by canonical CpG identifier; anchors are traversed in S order. Use one NumPy default_rng stream with seed 91000+1000*seed+fold. Sampling uses no age or score. Do not redraw pools or alter their size after seeing results.

For every candidate j, set h=x_i*x_j and D_ij=[1,X_S,B,x_j]. Compute z=(I-P_D)h and

    G_ij = (z.T @ r)^2 / (2*n_fit*(z.T @ z)).

G is incremental fitting half-MSE reduction, not partial R-squared. Including B controls error from a nonlinear backbone even when an outside probe duplicates an existing input. Conditioning on all S also controls linear signal represented by another retained CpG. Linear conditioning does not exclude every nonlinear additive explanation.

Use float64 projections. For D0=[1,X_S,B], center each nonintercept column, divide nonzero columns by their L2 norms, use a unit-norm intercept, and retain SVD singular vectors whose singular value exceeds 1e-10 times the largest singular value. An outside source adds a rank-one direction only when norm((I-P_D0)x_j)>1e-10*norm(x_j). A product is valid only when norm(h)>0 and norm(z)>1e-10*norm(h). Invalid products cannot win; do not replace small denominators with a floor. Save rank, singular values, source-direction diagnostics, raw/residual product norms, gains and validity for every candidate. Process products in batches of at most 256, reusing the base factorization. Never construct a full sample-by-anchor-by-outside tensor or a sample-by-sample projector.

Choose the largest valid G per anchor, breaking exact ties by canonical source CpG identifier. An anchor without any valid candidate has no edge and a zero product column. No gain threshold or source cap is tuned. Record maximum source usage and the entire source-degree distribution.

Use an equally bounded within-S search as a comparator: same score with D0 (the partner is already in S), 32 candidates or all available, exclude self, and independent fixed stream 92000+1000*seed+fold. After selection, canonicalize each pair as an unordered pair of screened positions and deduplicate identical monomials. Record both directed selections and the resulting feature width. Search budgets match where possible; effective widths need not match.

## Rewired controls and shared inputs

The primary graph has selected outside sources directed into S anchors, at most one edge per anchor. Create two simple bipartite rewires using inherited E8 seeds 70000+1000*seed+fold and 80000+1000*seed+fold, 10*edge_count attempted swaps and duplicate rejection. Preserve every source usage count and target degree. Require at least one accepted swap for each, each graph different from the selected graph, and the controls different from each other. Record overlap; there is no post-result overlap target, redraw or topology adjustment. An infeasible graph makes the fixed recipe incomplete rather than triggering a replacement.

Let U be the unique selected outside sources in canonical CpG-identifier order. Every new correction receives the identical additive block A=[X_S,X_U,B]. Include each outside source once, regardless of graph degree. All feature centering/scaling uses fitting rows only, with E8's scale floor 1e-6 and constant-column handling. No held-cohort mean or cohort label enters prediction. Raw products are fitted jointly with A: replacing them with OLS residuals would change the ridge penalty and is not an equivalent specification.

The six new outputs are:

1. A only.
2. A plus selected outside products, one column per anchor, isolated anchors zero (**primary**).
3. A plus products from rewire 0, same anchor order.
4. A plus products from rewire 1, same anchor order.
5. A plus endpoint squares [X_S^2,X_U^2], a richer nonlinear additive comparator.
6. A plus deduplicated selected within-S products.

Retain the five EN/MLP references and unchanged E8 S-square correction, giving **12 outputs per unit and 180 full outputs**. No other candidate is promoted to primary if the specified primary fails.

## Ridge fitting and selection

Use E8's float64 objective ||r-Zb||^2/(2*n_fit)+lambda*||b||^2/2, no extra intercept, the same nine lambdas 1e4 through 1e-4, and pooled validation MAE in years. Use one common lambda for all columns of a joint design. Reuse each eigendecomposition over the grid.

The A-only path is original-off followed by nine A fits. Each expanded path is original-off, the same nine cached A-only fits, then nine joint fits, in that order. First exact validation-MAE tie wins. Cache common predictions so choosing A reproduces the standalone corresponding candidate exactly; original-off reproduces original MLP predictions bitwise. Pad coefficients only for bookkeeping, and identify the fitted subspace: a common-only coefficient is not stationary with respect to omitted product directions.

The unchanged S-square path retains its ten E8 candidates and exact arithmetic. There are **115 path rows per unit and 1,725 full path rows**. All correction choices are fixed using fitting and validation rows before correction scoring predictions or metrics. Save full paths, coefficients, fitted-mode tags, transforms, feature widths and contributions. No scoring label can change discovery, fitting or selection.

## Fixed development screen

Primary metric is equal-unit mean cohort MAE; report equal-unit mean sample MAE separately. The primary is eligible for independent confirmation only if its mean cohort MAE is lower than each of: original pooled-selected MLP, A only, both rewired product controls, endpoint-square control, and within-S product control. All three seed-mean differences must favor the primary against every one of those comparisons. Its mean-unit sample MAE must not worsen against the original MLP.

Report every output, all paired unit differences, means, medians, seed means and SDs, selected modes, and cohort contributions even on failure. No independent-unit confidence interval, p-value or equivalence conclusion is made. Do not change selectors, drop units, add seeds, choose an easier rewire, or reinterpret a comparator win as primary success.

## Verification and execution

Generated checks must compare batched projection/gains with direct small-matrix projections; cover additive-target and duplicate-input/backbone counterexamples, genuine products of independent inputs, signal represented elsewhere in S, numerical rank/degeneracy, deterministic sampling/ties, within-S deduplication, rewiring invariants, raw joint ridge, exact off/common fallback, and scoring-label invariance. A mocked complete unit must reproduce all six unchanged E8 references and the output/path schema. These checks load no project data.

Independent source review precedes fitting. Freeze runner, helper, dependencies, plan, environment and existing exclusive launcher in a new isolated snapshot. Use new output tags. Audit completed smoke and full artifacts for source/launcher completion, coverage, historical reference identity, membership/support/target/backbone continuity, discovery selection, topology, full paths and recomputed metrics. Fitting loss and stationarity are recorded certificates unless fitting matrices are independently reconstructed.

Smoke is seed 0/fold 0 and evaluates correctness, timing, memory and artifact audit, not recipe choices from scoring performance. Full execution is all 15 unchanged units in a separate folder. Smoke, full execution and infrastructure retries share a **3,600-second cap**, also bounded by 2026-11-09 04:49:59 UTC. Estimate runtime from the smoke before full launch; no unmeasured millisecond timing claim is accepted. Preserve every attempt. Check competing GPU work immediately before launch and use the existing exclusive lock. No shared Data changes, closed logs, external model code, installations or new instances.
