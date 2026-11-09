# E12: STRING edge products around the frozen MLP

Prepared 2026-11-08. **Scientific specification agreed by Argon A024 and Claude S026.** Both reviewed SHA256 `49d924810a2a0edd23dbdcd9e6c0dbb5cd46366cb5d7a1a94923acfc597477c2`; this revision only records that agreement and removes draft-status wording. E12 fitting must also wait for the completed E11 full-run audit. Codex remains the sole GPU launcher. The user-authorized work window ends at 2026-11-09 08:58:46 UTC.

This plan uses completed E8–E10 experience and the completed annotation-only STRING inventory. Its author has not read active E11 outputs. The experiment reuses development units and does not change the frozen primary outer-test protocol.

## Question and interpretation

Do the fixed STRING pairings provide useful quadratic features around the strong MLP beyond their endpoints used additively, two equally sized randomized pairings, nonlinear additive endpoint features, and an equally wide random within-S product block?

Gene/STRING GCNs and typed STRING relations have already been tested in the project. This is a different estimator for an existing annotation family, not a previously untested biological explanation. E8 averaged neighbors before forming anchor products. E10 selected at most one outside partner per anchor using fitting-age residuals. E12 uses an annotation-selected, separately weighted product for every retained STRING edge, without supervised edge discovery or neighbor averaging. Historical E8/E10 comparisons remain descriptive because graph choice, endpoints and feature widths differ.

STRING associations and CpG-to-gene mappings are not cell-specific regulatory edges. Low overlap with correlation-graph edges does not establish low methylation correlation, complementary age information or causal interactions. A predictive pairing advantage cannot establish unique information conditional on arbitrary nonlinear functions of S. A negative result concerns this fixed graph, estimator and development protocol, not all graph models.

Solving the convex correction accurately addresses optimization of that declared loss in that fixed feature space. It does not establish optimality of the inherited MLP, settle other neural optimization questions or turn poor transfer into an information ceiling.

## Frozen preparation and six references

Inherit `src/graph_interaction_context_ac.py` SHA256 `cf9eaad931e25f32af504ed635d85db664d0d6602cd9120f14de3e3dd1c86849` and its frozen preparation. Keep seeds 0,1,2 and folds 0–4; original outer exclusions; six-group inner split with fitting groups 2–5, validation group 0 and scoring group 1; the original fitting-only 2,000-CpG screen; native pooled-MSE-selected ElasticNet support S and complement O; preprocessing, target transformation, model seed and one original MLP trajectory with both checkpoint selectors. Outer-test rows are excluded from fitting, validation and correction scoring. No cohort or scoring row is dropped.

Correct only the original pooled-selected MLP checkpoint. Write B for its prediction on the transformed-age scale, using the inherited float32 neural output and offset/scale arithmetic exactly. The backbone is frozen throughout correction fitting. Support and checkpoint inherit validation selection; fitting residuals are in-sample boosting residuals, not cross-fitted residuals. The STRING relation rule is external, but the CpG panel and S are age-informed. The complete pipeline is not unsupervised or independent of validation selection.

All six historical references must reproduce E8 predictions and available selection metadata exactly:

- `enet__sel_pooled_mse`
- `enet__sel_pooled_mae`
- `enet__sel_cohort_mae`
- `mlp_S__sel_pooled`
- `mlp_S__sel_cohort`
- `mlp_S_ridge_square__sel_pooled`

The last reference retains its original E8 transforms, solver, ten-candidate path and arithmetic. The new endpoint-square control below is a separate output. Preserve historical memberships, ordered screen/S/O identities, target statistics, backbone hashes and original raw E8 bipartite edges/degrees for continuity; those correlation edges do not enter E12 features.

## Exact annotation and construction identities

The annotation-only inventory is authoritative for the already fixed graph identities. Its files are `reports/analysis/ac_string_feasibility_20261108/manifest.json` and `units.csv`, with SHA256 values:

| File | SHA256 |
|---|---|
| Feasibility `manifest.json` | `f3e7673ab39a6b0448116df1d1a268bc884e1457a82aeb1ffd8745305078b0dd` |
| Feasibility `units.csv` | `6939f2afd4492abc2f68b2d168366fd80ddc8b52b6b44102a853d30950a971e5` |
| Feasibility `inventory.py` | `d8982f5fd9ab9a9da5cd85ac07ac8c8b7c68c0c62e674232774f844f999ed410` |
| `src/gene_graph.py` | `7cc026e4ccab77cae5fd6d32bdce07a67178c05dcb6746c9f5578772793676d7` |
| `src/bipartite_gates_ac.py` | `b1f23e06d2d02440349bb1b9fce0576f4e902b1258268f04a55515eee06657ac` |
| `src/config.py` | `23ecb2aa9c1d57dcdb917de11f7dc55c6a81b87b39680cb24ebf948d0ff64bf7` |

Use the exact `knowledge_graph` function source segment, SHA256 `261c71359ff25ab3b2eb61bd1a2b7106a9b158f116545bcab9fa34354595fa68`, and exact `rewire_bipartite_outside` segment, SHA256 `1b7aafa9650432115be6d726c18d326929a7c256e59c7445124c23f5d42fa3f4`. Segment hashing follows the inventory's `ast.get_source_segment` convention; whole-source hashes must also match.

Resolve cached input paths through `config.PROCESSED_DIR` and `config.EXTERNAL_DIR`, not a new hard-coded Data root. Require these existing files before any model fitting:

| Root-relative existing input | SHA256 |
|---|---|
| `PROCESSED_DIR/cpg_gene_map.parquet` | `a00d1a8af1545f26ed413f69951a27f7175e97a8a322b6d92f52f149b8206a2c` |
| `PROCESSED_DIR/string_gene_edges.parquet` | `67d7b315667877c7fcd3a16e401018e11ab2d668051b1ac51548a64056292fbe` |
| `EXTERNAL_DIR/string/manifest.json` | `147f1a71e1bf9fd5570d7a4286019de30377a2a079c17cbea9f0ae910dc0c53b` |
| `EXTERNAL_DIR/infinium/manifest.json` | `b0638135a19598450627e15ddb6b65cd938a9b635bd3ddc1f1f9bd166b27b332` |

Use AST extraction of the pinned first-party graph function with injected readers that return only these already loaded cached tables, as in the inventory. Do not call the original cache-building readers, execute the inventory's writing entry point, rebuild a missing cache, download annotations or write into Data. Missing or changed input makes the recipe incomplete. Recheck all input/source/inventory hashes at completion.

The feasibility manifest also binds all 15 historical E8 archives and the completed E8 audit, SHA256 `1e02710b4121c8abfd5afa8458630bb1166111ed5b64bf98942f41e50cd4cbdd`. Use that completed evidence for historical continuity. STRING v12 is recorded as CC BY 4.0. The cached CpG annotation's explicit redistribution license remains unverified; this experiment reads the existing internal cache and does not redistribute it.

## Fixed real graph and two controls

For each inherited ordered 2,000-CpG panel, call the exact function with `kinds=("string",)`, `min_score=700`, `max_degree=10`. Construct the full 2,000-node graph first: per-node top-ten choices precede the undirected union. Equal STRING scores are resolved by the exact function's partner panel-position order. Then extract directed outside-S sources into S targets. Do not build only on S plus used endpoints, apply another top-ten truncation after extraction, add same-gene edges, or weight features by STRING confidence. Final degree can exceed ten.

Store real edges as a sorted unique int64 array of `(source_panel_position, target_panel_position)` pairs, ordered lexicographically by source then target. Let U be the unique source positions sorted by their inherited panel positions. All edges must have source in O and target in S, with no duplicate pairs. Include each U input exactly once in the additive block, independent of its degree.

Produce two controls by applying the pinned bipartite rewire to the same canonical real-edge array, with seeds `70000+1000*seed+fold` and `80000+1000*seed+fold` and exactly 10E attempted swaps. Preserve every source-usage count, every target degree and E. Require at least one accepted swap per control, no duplicate edges, each control different from real, and controls different from each other. Canonicalize each returned edge array in the same source/target order.

Before fitting any new correction for a unit, require exact agreement with its prior inventory row for ordered screen and support hashes; real edge/source-degree/target-degree hashes; both rewired edge hashes; edge counts, U and active-anchor counts; seeds and attempted/accepted swap counts. Hash arrays with the inventory's shape/dtype/contiguous-byte convention. Rewired degree arrays must equal the real arrays exactly. Preserve the inventory's real/control and control/control overlap values. A mismatch is an implementation or provenance failure: no redraw, extra swaps, alternative annotation rule, dropped unit or replacement graph.

The inventory establishes feasibility in all 15 units: E=51–1,050, U=46–438, and 16–317 active S anchors. Real graphs overlap raw E8 edges by 0–3.40% (equal-unit mean 1.56%). Rewire0 retains 19.6% of real edges in the sparsest unit; report this without changing the control. Two fixed finite-swap controls are not a sample sufficient to estimate the whole random-graph distribution or a formal permutation test.

Record the cached gene assignments for participating CpGs, shared gene sets across each retained pair, multi-gene annotation flags/counts, and cross-chromosome edge flags/counts. Multiple CpG-gene assignments can make a STRING-derived pair also share a gene. Report isolated S anchors without attributing isolation solely to partners lying within S; missing annotations, available STRING links, panel membership and truncation also affect the extracted graph. Any measured fitting correlation profile remains descriptive: it cannot stop or alter the fixed experiment, establish absence of product-label relevance, or define a new advancement threshold.

After the final graph/pair definitions, calculate a descriptive fitting-only Pearson correlation for every real, rewire0, rewire1 and random within-S pair using the fixed prepared fitting rows. Center both endpoint columns and use their centered inner product divided by the product of their centered L2 norms. Exactly constant/zero-variance endpoints make the pair undefined; count them explicitly, never impute a correlation, and summarize only defined pairs. For each block record total and defined/undefined counts, mean absolute correlation, and minimum, 25th percentile, median, 75th percentile and maximum absolute correlation. Use standard linear quantiles (`method="linear"`); if none are defined, summary values are null. Preserve pair eligibility and defined values. These diagnostics use neither validation/scoring rows nor ages and do not gate or alter graph construction, fitting, lambda selection or the primary screen.

## Features and outputs

Every new correction uses exactly the same additive block `A=[X_S,X_U,B]`, with inherited S order, U in increasing panel-position order, then B. Fit one shared column standardization on fitting rows only and reuse it unchanged across all six new outputs.

For each real or rewired edge `(j,i)`, form one separate raw product `x_j*x_i` from the original prepared standardized CpG values. Product-column order is the canonical edge order. There is no neighbor aggregation, projection on squares/additive inputs, product screening, feature selection or rank reduction. Fit each graph block's column standardization on its own fitting products.

The nonlinear additive control contains `[X_S^2,X_U^2]`, each CpG once, with all S in inherited order followed by U in increasing panel-position order. It uses the same fitting-only standardization rule. It has a different column count from the graph blocks; no equal-complexity claim is made for this control.

The generic within-S nonlinear control has exactly E distinct unordered pairs, uniformly sampled without replacement from all `choose(|S|,2)` pairs. Use `np.triu_indices(len(S), k=1)` to enumerate candidate local-index pairs; use `np.random.default_rng(99000+1000*seed+fold).choice(number_of_pairs, size=E, replace=False)` and sort the chosen candidate indices. Map to inherited S panel positions and retain canonical panel-position pair order. Inherited S positions are increasing, so this order is unambiguous. There are no self, duplicate or reverse-duplicate products. Fail the fixed recipe if E exceeds the candidate-pair count; do not reduce E, resample a new seed or omit the unit. Save the full selected pair indices/positions and seed. This control uses raw pair products, the same fitting-only standardization, and the unchanged shared A. Its product-column count matches E; endpoint incidence, numerical rank and effective complexity do not necessarily match STRING or its rewires.

Use the robust exact-constant handling in frozen `src/composition_ridge_ac.py`, SHA256 `e42b7c6e4f01c961c5d7336162dbeef8afaf30655e1e7452f1313289f345c189`: recognize columns whose fitting values are all exactly repeated, set their centers to that repeated value and their raw SD to zero, and force their transformed values to zero in every role. For other columns use fitting population SD with floor 1e-6. Save constant/floor flags. **No additional feature scaling or penalty multiplier** is applied; in particular, E11's composition-product 1/sqrt(5) factor is not used. Reuse only numerical standardization and primitive ridge routines from this helper; do not use E11's composition input loader or feature-construction path.

The six new outputs are fixed:

| Arm before `__sel_pooled` suffix | Correction design | Role |
|---|---|---|
| `mlp_S_string_ridge_A` | A | Common additive reference |
| `mlp_S_string_ridge_products` | A plus real edge products | Sole primary |
| `mlp_S_string_ridge_products_rew0` | A plus rewire0 products | Matched topology control |
| `mlp_S_string_ridge_products_rew1` | A plus rewire1 products | Matched topology control |
| `mlp_S_string_ridge_endpoint_squares` | A plus endpoint squares | Nonlinear additive control |
| `mlp_S_string_ridge_within_s_products` | A plus E random distinct within-S products | Generic within-S nonlinear control |

Together with the six unchanged references this gives **12 outputs/unit, 180 full outputs and 177,588 full prediction rows**. Smoke has 12 outputs and 9,900 prediction rows. STRING and rewired designs have identical endpoints, E and feature widths within a unit. Their numerical ranks and covariance need not match; the within-S control matches E but has different product endpoints.

The inventory's maximum A width is 1,249, maximum joint graph width 2,257, and maximum joint endpoint-square width 2,497. These are width bounds, not measured runtime or memory estimates. Keep every declared column; do not shrink the recipe after a slow smoke.

## Ridge objective, caching and selection

Set `r=(T_fit-B_fit)/y_sd` using inherited transformed-age arithmetic and float64 corrections. New primitive fits minimize

`||r-Zb||^2/(2*n_fit) + lambda*||b||^2/2`, with no extra intercept.

Use one lambda for the entire joint standardized design, with fixed positive grid `1e4,1e3,1e2,1e1,1,1e-1,1e-2,1e-3,1e-4`. Reuse the frozen E11 primitive solver: primal Gram `Z.T@Z/n` if p<=n, otherwise dual Gram `Z@Z.T/n`; factor the smaller symmetric matrix once and reuse it across lambdas. Dual coefficients are `Z.T@(K+lambda*I)^(-1)@r/n`. Do not truncate eigendirections, add another ridge term or change solver according to scoring performance. Require finite values, positive penalized denominators, objective decomposition and relative normal-equation residual <=1e-7. Use four BLAS threads.

Fit/cache A's nine positive solutions once. The A-only output selects from original-off followed by those nine A fits. Each of the five expanded outputs selects from original-off, the same nine cached A fits, then its nine joint fits. Choose the first minimum pooled validation MAE in years; original-off and simpler A candidates win exact ties by their declared order.

For every containing output, cached off/A solutions reproduce the original cached age predictions exactly. Do not recompute fallback predictions through zero-padded larger matrices. Coefficient padding is for bookkeeping only; record each solution's actual fitted subspace. A cached A solution is not claimed stationary in omitted product directions. Score only selected correction candidates, after every correction choice has been fixed. No scoring age or diagnostic changes a representation, lambda, graph or selection.

The new paths contain 10 A candidates plus five times 19 expanded candidates. The unchanged E8 S-square reference adds ten, giving **115 path rows/unit and 1,725 full path rows**. Save complete coefficient and validation-prediction paths, chosen indices, selected fitted widths, objective/gradient diagnostics and solver mode/dimensions. Positive correction predictions use the inherited inverse transform of `B+y_sd*Zb`; off copies the original MLP age predictions bitwise.

## Fixed development screen and reporting

The sole primary is the real STRING product output. Primary metric is equal-unit mean cohort MAE: average samples within each scoring cohort, cohorts within each unit, then the 15 unit values. Separately report equal-unit mean sample MAE; neither is a pooled MAE over unique people.

The primary is eligible for independent confirmation only if its mean cohort MAE is strictly lower overall and in each of the three seed means than all six fixed comparisons: original pooled-selected MLP, A alone, rewire0, rewire1, endpoint squares, and random within-S products. Its mean-unit sample MAE must not worsen against the original pooled-selected MLP. The legacy S-square and other historical references are reported, without replacing a required comparator or becoming alternate primaries. No selection of the easier rewire, additional seeds, cohort exclusions or changed thresholds follows the result.

Report all outputs and paired unit differences, means, medians, three seed means and SDs, cohort contributions, selected modes/lambdas, correction engagement, graph overlap/degree distributions, active anchors/U and matrix widths. The real/rewired feature counts and endpoints are matched, but effective complexity is not guaranteed equal. Endpoint-square width and content differ and must be shown.

After the full audit, report descriptive cohort-unit residual accounting using true scoring ages only for analysis: `MAE = mean|e-mean(e)| + [MAE-mean|e-mean(e)|]`. Aggregate with the same equal-cohort/equal-unit weights; the bracketed remainder can be negative. Report mean absolute cohort-mean residual separately, not as an additive component or a causal explanation.

These 15 overlapping development units have been reused across many inspected experiments. Report no independent-unit confidence interval, p-value, equivalence claim or universal impossibility conclusion. Passing the screen requires independent confirmation; it is not evidence on untouched outer-test folds.

## Verification and execution gates

Exact peer review is complete. Generated-only checks before execution cover cached-reader fail-closed behavior, source/function/input pins, full-panel-before-extraction semantics, canonical edge/U/product order, duplicate/degree/overlap invariants and both fixed rewire identities; deterministic within-S sampling, pair-budget failure and absence of duplicate monomials; robust constant/floor handling, fitting-only transforms and unscaled separate products; tall/wide/rank-deficient primal-dual objective/stationarity; all off/A/joint choices and exact cache reuse; and scoring-age invariance. Mocked complete-unit checks must preserve all six E8 references and the declared artifact schema without loading project data.

Before any E12 fitting, E11 full execution and its independent completed-run audit must finish. Freeze the reviewed runner/helper/dependencies, this plan, inventory, cached annotation/source hashes, environment and existing exclusive launcher in a new snapshot. Root remains sole launcher; no peer starts jobs. Use fresh smoke/full tags, preserve every attempt and never overwrite a prior result.

Smoke is seed0/fold0 and checks correctness, completed-artifact audit, runtime and memory only. Its scoring performance cannot select recipe changes. Record process RSS high-water memory in explicitly stated units and PyTorch CUDA allocated/reserved peaks with their scope; do not reset model state for diagnostics. Estimate full cost from smoke before launching all 15 unchanged units in a separate folder. No E12 partial-output performance readout.

Smoke, full execution and infrastructure retries share a **3,600-second execution cap**, additionally bounded by **2026-11-09 08:58:46 UTC**. The deadline does not authorize launching concurrent with E11 or extending the cap. Check competing GPU work and use the existing exclusive collaboration lock and bounded process-group launcher. No installations, new instances, external model code, closed logs, downloads or shared Data writes.

The independent completed-artifact audit must first verify successful bound launcher/source/config completion, then full coverage, finite aligned predictions, six-reference parity, memberships/targets/backbone/raw E8 continuity, exact inventory graph identities, shared U/additive transforms, all selected paths and cached fallbacks, and recomputed cohort/sample metrics. Preserve raw graph/control arrays, degree vectors, context transforms, feature ordering, coefficients and validation predictions in bound per-unit archives. Hash annotations and frozen sources again at completion. Treat solver/product-transform certificates as recorded checks unless fitting matrices are independently reconstructed. Interpret fixed candidate decisions only after every required gate passes.
