# E9: fitting-cohort-centered edges with the E8 predictor unchanged

Prepared 2026-11-08. The user authorized continued graph experiments, asked not to wait for Claude, and supplied Grok's suggestions to change the partners rather than repeat the existing graph. Independent mathematical and history reviews prioritize this comparison. The preceding common/local-coefficient draft is deferred before implementation or fitting. Codex is the sole GPU launcher. No E9 fitting has started.

## Fixed question and limits

Does constructing edges from within-fitting-cohort variation improve the E8 graph correction beyond the original MLP and matched rewires? Change graph construction only. Preserve E8's input panel, support, backbone, feature definitions, solver and selection.

The existing `within_between_ac.py` computed descriptive within-cohort graphs on seed 0 but did not train a clock. Its analysis retained cohorts with at least 20 fitting samples. **This predictive test uses all fitting rows**, matching E8's raw graph input population and avoiding a second change from filtering small cohorts. Center by the existing `study_groups` labels, including merged donor-sharing cohorts; do not substitute DatasetID or describe the operation as removing every possible study/batch effect.

Centering removes cohort means from edge construction, including mean differences related to real age or biology. It does not identify technical noise, remove all composition effects, or establish biological meaning for retained edges. The threshold can yield different density, source usage and isolates. Real-versus-own-rewire contrasts control those quantities; original-versus-centered contrasts compare complete construction recipes. These reused development units cannot establish universal graph failure or confirm generalization on untouched outer tests.

## Inherited E8 recipe

Use `../ac_graph_interaction_20261108/PLAN.md` and runner SHA `cf9eaad931e25f32af504ed635d85db664d0d6602cd9120f14de3e3dd1c86849` as the frozen inherited specification. Retain seeds 0,1,2 and folds 0–4; outer exclusions; six-group inner split (fit 2–5, validation 0, scoring 1); the 2,000-CpG fitting screen; native MSE-EN-selected S and complement O; all preprocessing and target arithmetic; and one original MLP trajectory with its two selectors. Every correction uses its frozen pooled-selected checkpoint.

No cohort or scoring row is dropped. All model fitting rows remain unchanged. The three EN and two MLP reference outputs must match E8/E4 exactly. The square-only ridge correction is also unchanged and must match E8 exactly.

## Centered graph construction

After the unchanged preparation, take a float64 CPU copy of `prep.A_tr`, never a validation/scoring matrix. For each fitting cohort c and screened CpG j, compute mu_cj using only that cohort's fitting rows and set W_ij = X_ij - mu_cj for i in c. Keep every row; singleton-cohort residual rows become zero. Record ordered cohort labels/counts, all fitting row identities, cohort mean vectors, singleton counts and per-column/per-cohort centering checks.

Apply the same `CorrelationGraph` threshold 0.45 and max_degree 10 to W, with the inherited symmetrization/rules unchanged. No threshold adjustment, new top-k rule, age-based edge selection or alternate graph is allowed after results. Extract outside-S-to-S edges using E8's helper. Save the full centered graph and extracted bipartite edges, and the original E8 graph/degree identities for continuity and density/overlap comparison.

Create two independent simple bipartite rewires from the centered real graph using E8's fixed seed formulas (70000+1000*seed+fold and 80000+1000*seed+fold), 10*edge_count attempted swaps and duplicate rejection. Preserve every centered target degree and source usage count. Require each to change the real graph and the two to differ. Fewer than two edges, no accepted swap or a failed invariant makes the fixed recipe incomplete; no redraw or dropped unit.

**For aggregation and prediction, use the original standardized CpG values on every role.** Centering is used only to select edges. Do not center held-out inputs, use held-out cohort means, estimate a test-cohort offset, or require other samples from a new cohort. Graph feature prediction remains available for one sample at a time.

## Same eight ridge outputs

Use E8's unsigned unweighted neighbor means m, raw products x_i*m_i, and the empirical fitting-only residual of each product on [1,x_i^2]. Preserve isolated-anchor zero means, fit-only centering/scaling with the 1e-6 floor, constant-column handling, and off prediction identity.

The eight correction outputs are: centered real neighbor means (reference); centered real raw products (secondary); centered real square-residualized products (**primary**); raw products for each of the two centered rewires; square-residualized products for each centered rewire; and the unchanged S-square correction. Use distinct `mlp_S_wc_ridge_*` names for the seven changed outputs; retain the original `mlp_S_ridge_square__sel_pooled` identity for the unchanged control.

Ridge objective and arithmetic are exactly E8's: float64 standardized transformed-age fitting residual, no extra intercept, objective ||r-Zb||^2/(2*n_fit)+lambda*||b||^2/2, fixed candidates off then 1e4 through 1e-4, pooled validation MAE in years, first exact tie wins. All eight choices are fixed before any correction scoring predictions. Record the same full paths, coefficients, feature transforms, validation diagnostics and contribution magnitudes. No PCA or extra neural training is introduced.

There are **13 outputs/unit, 195 full outputs, 1,200 full ridge-path rows**, and 192,387 expected full prediction rows. The smoke has 13 outputs and 80 path rows. E8's original-graph correction outputs are historical references, not newly fitted arms.

## Fixed development screen

Primary metric is mean-unit cohort MAE; report mean-unit sample MAE separately. The centered primary candidate is eligible for independent confirmation only if it has lower mean cohort MAE than all five comparisons: original pooled-selected MLP, both matching centered residualized rewires, unchanged square correction, and historical E8 real residualized-product correction. All three seed-mean differences must favor it against every comparison. Its mean-unit sample MAE must not worsen against the original MLP.

Apply that same screen separately to the centered raw-product secondary and its corresponding two centered raw rewires and E8 raw-product reference. Do not relabel a secondary success as primary, pick the easier rewire, switch selectors, drop units or alter thresholds. Report means, medians, all seed means/SDs and weighted cohort contributions even on failure. No independent-unit confidence interval, p-value or equivalence claim is made.

## Continuity, review and execution

Freeze the new runner, inherited dependencies, source/plan manifest, environment and existing exclusive launcher before fitting. Generated-data checks must cover fitting-only centering, invariance to arbitrary fitting-cohort offsets for edge construction, no use of validation/scoring labels or cohort means, singleton handling, raw-input aggregation, graph invariants, unchanged own-square projection/ridge/off selection, scoring-label invariance and exact reference parity. Independent source review precedes fitting.

The smoke is seed 0/fold 0 and checks correctness, timing, memory and artifact audit; it cannot select recipe choices from scoring performance. Full execution uses all 15 unchanged units in a separate new output folder. Audit successful launcher/config completion, pinned source, all coverage, metrics and graph/selection invariants before scientific interpretation.

Continuity with E8 requires ordered screened CpGs; support positions and S/O identities; fit/validation/scoring memberships; target mean/SD; pooled-selected backbone parameter hash; original raw-graph edge/degree hashes; and the six unchanged prediction references with available selection metadata. Fitting-data-loss and stationarity remain recorded certificates unless fitting matrices are independently reconstructed.

E9 smoke, full execution and infrastructure retries share an **1,800-second cap**, also bounded by the monitoring cutoff 2026-11-09 04:49:59 UTC. Preserve every attempt. Use a new isolated snapshot, new tags and the existing GPU lock; check for competing jobs immediately before launch. No shared Data changes, closed logs or external model code execution.
