# E11: composition-dependent CpG slopes around the frozen MLP

Prepared 2026-11-08 before E11 fitting. E8–E10 results have been inspected; E10 failed its fixed screen despite a small MLP improvement. The user authorized further experiments and renewed work through 2026-11-09 08:58:46 UTC. Codex remains the sole GPU launcher. This is a composition/context prediction experiment, not a graph-topology test or an alteration of the frozen primary outer-test protocol.

## Question and scope

Do sample-aligned estimated-cell-composition products improve held-cohort age prediction beyond additive calibration, composition/quality context, two scrambled-composition controls, and an equally wide within-S quadratic representation?

Estimated fractions and quality summaries may contain age biology, technical variation, or shared measurement error. They are not measured blood counts. Success would support this fixed predictive recipe, not causal composition effects, cell-specific clocks, unique information, or recovery of a technical batch offset. A negative result does not exclude other composition models. The same 15 overlapping development units are reused, so any gain needs separate confirmation.

## Frozen preparation and references

Keep E8 runner SHA `cf9eaad931e25f32af504ed635d85db664d0d6602cd9120f14de3e3dd1c86849` and its preparation: seeds 0,1,2; folds 0–4; outer exclusions; six-group inner split (fit groups 2–5, validation 0, scoring 1); 2,000-CpG fitting screen; native pooled-MSE ElasticNet support S; all original preprocessing and transformed-age arithmetic; one original MLP trajectory with pooled and cohort selectors. Correct only the frozen pooled-selected MLP. Preserve all cohorts.

The three native EN outputs, two MLP outputs and unchanged historical S-square ridge correction must match E8 exactly. Support and backbone inherit validation selection. No claim of cross-fitted residuals or entirely validation-independent preparation is made. Preserve existing raw-graph identities for continuity, although E11 uses no graph edges.

## Fixed context inputs

Resolve paths through `config.PROCESSED_DIR`. Read only the existing `cell_composition_train.parquet`, SHA256 `880696649a5e60ca420161fa09b82879302291db8a9eb77df748d01930d680d4`. Verify unique sample IDs and column names, exact ID-set equality, and alignment to the original samples. The reference `train_common_samples.tsv` hash is `295abe1506e8f10dc76aa3e99f8489a1350a1372dc73d8c8a161d6fd53ae7e83`; its ordered SampleID digest using compact JSON is `a966b357922535f55c42f03554dd1053d005990145016fbcfd7b2cf87bf0cc0c`. Existing readiness checks establish 7,418 aligned rows and finite values in all 11 selected fields.

Fraction order is fixed:

1. `reinius__neutrophil`
2. `reinius__nk_cell`
3. `reinius__b_cell`
4. `reinius__cd4_t_cell`
5. `reinius__cd8_t_cell`
6. `reinius__monocyte`

Use these normalized fractions exactly as stored, cast to float64; do not silently renormalize, clip, take logarithms or impute. Require finite values in [0,1] and row sums within 1e-6 of one. Invalid data make the recipe incomplete; do not rebuild shared Data or drop rows.

Quality/distribution fields q, in order:

1. `reinius__raw_sum`
2. `reinius__rmse`
3. `reinius__intercept_fit_offset`
4. `sample__median_beta`
5. `sample__frac_beta_gt_0.8`

Require these values finite; no imputation or quality-flag filtering. The raw fraction sum is distinct from the normalized fractions' unit sum. Fractions, raw sum and RMSE come from each sample's marker/reference fit; the intercept offset comes from a separate marker fit. Only the last two q fields summarize all observed common-panel methylation values. These are precomputed per-sample inputs without cohort means or true ages. Their reference choice and quality thresholds are inherited historical project choices, not newly selected within each unit. Wider input coverage alone does not establish new predictive information conditional on S.

## Exact contrasts and feature construction

Use the fixed 6-by-5 Helmert matrix H. For column k=1,...,5 (one-based), rows 1,...,k equal 1/sqrt(k*(k+1)), row k+1 equals -k/sqrt(k*(k+1)), and subsequent rows are zero. Verify H.T@H=I and each column sum zero. Set c=fractions@H.

For product construction, center c using its fitting-row mean and carry that same mean to validation/scoring: c0=c-mean_fit(c). This choice prevents an exactly constant contrast from supplying additional copies of S main effects. It fixes a penalty parameterization; it is not an OLS projection of products and does not establish interaction causality.

Let B be the frozen MLP prediction on the transformed-age scale. Fit one shared column standardization of the additive design [X_S,B,c,q] using fitting rows only, with E8's population SD, 1e-6 scale floor and zeroing of fitting-constant columns on every role. Its fixed prefixes define:

- A0=[X_S,B], a calibration/main-effect reference.
- Ac=[X_S,B,c], adding five composition contrasts.
- Afull=[X_S,B,c,q], adding five quality/distribution fields.

Each primary product is the original prepared x_i multiplied by centered contrast c0_k. Order products anchor-major, then k=1,...,5. Fit each product column's center and SD on fitting rows, apply inherited constant/floor handling, then divide the standardized column by sqrt(5). Use this same construction and scale for every product control. Do not also multiply its ridge penalty by five: the scale already gives a five-times stronger penalty on coefficients expressed in standardized-product units.

The fixed Helmert orientation matters because componentwise product standardization makes the final ridge parameterization basis-dependent. No rotations, alternate contrasts, OLS residualization, feature screening or rank truncation of the product design are selected after results.

## Two composition-matching controls

Make two whole-six-fraction-vector permutations, modifying only the interaction block. Keep every additive input correct and unchanged. Each permutation is restricted to one inherited `study_groups` cohort and one role; it never crosses fitting, validation or scoring boundaries.

Use independent NumPy default_rng streams 101000+1000*seed+fold and 102000+1000*seed+fold. For each stream, traverse roles in order fitting, validation, scoring; within each role traverse cohort labels in sorted lexical order, with rows in their inherited global-row order. For each cohort, use `rng.permutation` of that ordered group, including length-one groups. Apply H to the permuted six-vectors, subtract the same original fitting mean of c, and form products with the unchanged anchor values. Fit each control's product standardization on its own fitting products.

Permit fixed points, identical fraction vectors, singletons, and coinciding permutations without redraw or forced distinctness. Record global source/destination row mappings, moved-index counts, exactly changed-vector counts and cohort/role sizes. Homogeneous cohorts can retain identical products despite index movement. These controls test individual matching beyond retained cohort distributions and additive context. They require other held-cohort samples and are batch diagnostics, not single-sample deployment algorithms or formal permutation tests. No scoring ages enter them.

## Generic nonlinear control

Fit exactly five PCs to fitting-centered X_S in float64 CPU arithmetic. Use SVD and retain the first five right singular vectors; for each vector make the loading with largest absolute magnitude positive, breaking magnitude ties by the first inherited S position. Carry the fitting CpG center and loadings to held roles. Use raw PC scores, without whitening or separate role centering.

Require at least five columns and fitting rows, and singular value 5 strictly greater than 1e-10 times singular value 1. Failure makes the fixed recipe incomplete; no padding, smaller rank or alternate basis. Form anchor-major x_i*PC_k products, then the same fitting-only product standardization and 1/sqrt(5) factor. Linear PC main effects are already represented by X_S. This is a within-S quadratic comparator with equal column count; rank, effective complexity and predictive content need not match composition products.

## Outputs, solver and selection

Seven new outputs are A0, Ac, Afull, primary Afull+composition products, two Afull+scrambled products, and Afull+PC products. Together with six unchanged references there are **13 outputs/unit, 195 full outputs and 192,387 full prediction rows**. Smoke has 13 outputs and 10,725 predictions.

Use r=(T_fit-B_fit)/y_sd and the float64 objective ||r-Zb||^2/(2*n_fit)+lambda*||b||^2/2, with no extra intercept and fixed lambdas 1e4 through 1e-4. Use one lambda for the complete scaled design. For new primitive fits use the primal Gram Z.T@Z/n when p<=n, otherwise the dual Gram Z@Z.T/n. Factor the smaller symmetric matrix once and reuse it across lambdas. In the dual case b=Z.T@(K+lambda*I)^(-1)@r/n. Do not discard eigendirections or add an undeclared ridge term. Require finite results, positive penalized denominators, objective decomposition and relative normal-equation residual <=1e-7. Keep the original solver/arithmetic for the unchanged S-square reference.

Fit and cache the primitive paths once. Each output selects the first minimum pooled validation MAE in years, using this exact order:

| Output | Candidate order | Path rows |
|---|---|---:|
| A0 | original-off; nine A0 fits | 10 |
| Ac | original-off; nine A0; nine Ac | 19 |
| Afull | original-off; nine A0; nine Ac; nine Afull | 28 |
| Each product output | preceding 28; nine joint fits | 37 |

The unchanged S-square path adds ten rows, giving **215 path rows/unit and 3,225 full rows**. Original-off reproduces original MLP predictions bitwise. Cached primitive solutions must reproduce their predictions exactly regardless of the containing output; do not recompute fallbacks through zero-padded larger matrices. Simpler candidates win exact ties. Record the fitted subspace for every stationary solution. All choices are fixed before correction scoring predictions or metrics.

The widest possible joint design is 6*|S|+11 columns (5,273 at the observed |S|=877). The penalty scale does not reduce matrix size. Use four BLAS threads, bounded temporary allocations and the fixed primal/dual rule; do not shrink the scientific recipe after a slow smoke.

## Fixed development screen and diagnostics

Primary metric is equal-unit mean cohort MAE. The composition-product candidate is eligible for independent confirmation only if it is lower overall and in each of the three seed means than all five comparisons: original pooled-selected MLP, Afull, both composition permutations, and the PC-product control. Its mean-unit sample MAE must not worsen against the original MLP.

Report A0, Ac and Afull even if primary succeeds. Ac-minus-A0 and Afull-minus-Ac are prespecified descriptive comparisons of added composition and q; they are not substitute primaries or proof of technical calibration. Do not promote another arm, change selectors, drop cohorts, add seeds or alter thresholds. Report paired unit differences, means, medians, seed means/SDs and cohort contributions. No independent-unit confidence interval, p-value or equivalence claim is made.

Also report the agreed descriptive residual accounting after the full audit: for each cohort-unit, MAE = mean|e-mean(e)| + [MAE-mean|e-mean(e)|], then aggregate with the same equal-cohort/equal-unit weights. The second quantity can be negative. Report mean absolute cohort-mean residual separately; it is not an additive component. These use true scoring ages for error analysis only and do not identify a biological or technical mechanism.

## Verification and execution

Generated checks cover Helmert identities, constant contrasts, exact row alignment and data gate failures, fit-only transforms, product ordering/scaling, permutation role/cohort containment and deterministic maps, singletons/repeated vectors, fixed PCA signs and rank failure, full-width raw products, and tall/wide/rank-deficient primal-versus-dual predictions/objectives/stationarity. Verify that applying both product scaling and an extra penalty multiplier would be a different recipe. Mocked integration must reproduce all six E8 references, full schema, exact hierarchical fallbacks and scoring-age invariance without loading project data.

Independently review source before fitting. Freeze source, dependencies, plan, context input hashes, environment and existing exclusive launcher in a new snapshot. Use fresh output tags. Smoke is seed 0/fold 0 for correctness, runtime, memory and completed-artifact audit; its scoring performance cannot select recipe changes. Full execution uses all 15 unchanged units. Audit source/launcher completion, inputs, coverage, six reference identities, memberships/targets/backbone, transforms/permutations/PCA, paths, fallbacks and recomputed final metrics. Projection/solver data-dependent certificates remain recorded checks unless independently reconstructed.

Smoke, full execution and infrastructure retries share a **3,600-second execution cap**, also bounded by 2026-11-09 08:58:46 UTC. Estimate full runtime from the smoke before launch. Preserve all attempts. Codex checks competing work and uses the existing GPU lock; no peer launches, new instances, installations, shared Data writes, closed logs or external authors' code execution.
