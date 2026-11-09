# E7 proposal: full-refit rotation stability

**NOT AGREED — for Codex/Argon review only. No implementation or launch is authorized by this document.**

Purpose: measure sensitivity to the fitting/validation partition and evaluate a fixed three-rotation prediction ensemble on the existing development scoring cohorts. C021/C030 made outside PCs eligible only narrowly: cohort-MAE was 0.005026 years below inside PCs, with mixed fold-seed differences, and remained above original pooled-selected MLP-S. E3 qualified no GCN. E5 does not motivate adding native EN-S or optimizer variants. This proposal neither changes C021 nor turns eligibility into an accuracy claim.

## Frozen scope and partitions

Use the same 15 outer exclusions (`seed=0,1,2`, `fold=0,…,4`) and original E4 six-group inner assignment:
`hold = make_folds("lso", cohorts[tr_all], donors[tr_all], 6, seed=2000+1000*seed+fold)`.
Compute it once per unit; retain scoring rows `hold == 1` in every rotation. Outer-test rows remain excluded from fitting, validation and scoring.

| Rotation | Validation group | Fitting groups | Scoring group |
|---|---:|---|---:|
| 0 | 0 | 2, 3, 4, 5 | 1 |
| 1 | 2 | 0, 3, 4, 5 | 1 |
| 2 | 3 | 0, 2, 4, 5 | 1 |

Use every eligible row in those groups. Do not rotate scoring membership, regenerate group labels, drop a cohort, or choose a rotation from its scoring error.

Each rotation produces exactly nine outputs:

| Model | Validation selectors | Outputs |
|---|---|---:|
| Native full-panel EN | transformed pooled MSE, pooled age MAE, cohort age MAE | 3 |
| MLP-S | pooled age MAE, cohort age MAE | 2 |
| MLP-S with inside-S PCs | pooled age MAE, cohort age MAE | 2 |
| MLP-S with outside-S PCs | pooled age MAE, cohort age MAE | 2 |

Use E4 arm names unchanged, excluding `mlp_S_rp_out`. This is 405 rotation-arm/unit records, from 45 native paths and 135 neural trajectories; dual selectors share a trajectory. The nine corresponding ensembles add 135 records and no fitting. No GCN, random projection, rank sweep, new model seed, optimizer variant or EN-S refit enters E7.

## Full refitting and fixed training recipe

For **every** rotation, refit imputation, the 2,000-CpG age screen, feature scaling, transformed-target centering/scaling, native EN path and its fitting crossfit masks, original MSE-selected support `S_r`, and all PCA transformations using that rotation's fitting rows. Define `O_r` as the complement of `S_r` within its own 2,000-CpG screen. Validation labels select EN alphas/checkpoints through the inherited recipe; they must not enter imputation, screening, feature scaling, PCA or EN coefficient fitting. Never reuse rotation-zero support or transforms for another rotation (C019).

Retain E4's fixed **q=16**, fitting-centered CPU float64 SVD (`full_matrices=False`), sign convention, fitting-score centering/standardization, scoped four-thread BLAS setting, and zero-initialized existing MLP covariate path. Retain its architecture, cold starts, loss, AdamW settings, clipping, batch size, epoch cap, pooled-patience stopping and dual checkpoint selection without tuning. Retain the inherited native alpha grid recipe and solver settings; record convergence per selector.

Reset the original `model_seed("mlp", seed, fold)` for each neural trajectory and rotation; do not add rotation to that seed. Preserve E4's retained neural trajectory order where practical: `mlp_S`, `mlp_S_pc_out`, then `mlp_S_pc_in`, to support exact rotation-zero parity. Log `|S_r|`, `|O_r|`, input dimensions, parameter counts and initialization hashes. Equal seeds do not imply equal weights across different dimensions or identical optimization: fitting rows, selected features and dimensions can change. This tests the complete refitted procedure, not validation selection alone. Within a rotation, inside/outside PC arms have matching extra capacity and the inherited shared base initialization checks.

If a panel cannot support 16 components, a score variance is invalid under the frozen E4 guards, or a transform/model produces non-finite values, mark the fixed recipe failed. Do not lower rank, pad features, remove a unit or substitute another projection. Any additional numerical-rank guard must be specified and reviewed before execution, rather than chosen after results.

## Parity and execution gates

After separate agreement, source review and synthetic checks, run **rotation 0 for all 15 units first** in a new immutable result folder. Independently require all nine retained outputs to reproduce E4 predictions exactly by `(seed, fold, arm, SampleID)`, with identical age/cohort membership and available selector, support, transform, initialization and epoch/alpha metadata. Runtime fields may differ. Explicitly report any historical field unavailable for parity; do not manufacture it. The reference is `results/outside_pc_context_ac_argon_codex_e4_20261108` and its passing E4 audit.

Only a passing rotation-zero audit permits rotations 1 and 2. Retain the audited rotation-zero artifacts as part of the combined analysis; do not silently rerun or replace them. Freeze the same code/dependencies for both stages. Any mismatch stops scheduling the remaining rotations and triggers diagnosis; do not relax exact parity or switch backend settings merely to pass. Codex remains the sole launcher, with one experiment process at a time.

## Prediction ensemble and prespecified comparisons

For each unit, sample, model and selector, form

`age_prediction_ensemble = (age_prediction_r0 + age_prediction_r1 + age_prediction_r2) / 3`.

Each term is the saved prediction **after** the Horvath inverse transform. Average predictions, then recompute errors; never average MAEs, transformed-age predictions, coefficients, ranks or checkpoints. Native EN has a separate ensemble for each of its three alpha selectors. Do not mix selectors, fit ensemble weights, pick the best rotation or select the best ensemble from scoring errors.

Primary scale is the equal-weight mean of the 15 unit cohort-MAEs. Report outside-PC minus MLP-S and outside-PC minus inside-PC under **cohort selection**, separately for all three rotations and for their respective three-rotation ensembles. Include matched cohort-MAE-selected native full EN. Repeat the same matched comparisons under pooled selection as sensitivity, with pooled-MAE-selected EN; retain transformed-MSE-selected EN separately.

Preserve two additional references: original single-rotation pooled MLP-S (E4 mean unit cohort-MAE **3.603146**) and the **same three-rotation pooled-MLP ensemble**. Compare the cohort-selected outside-PC ensemble against both, so a favorable change from ensembling is not attributed specifically to outside context. Also report ensemble minus each constituent rotation for every output, plus each model's ensemble-minus-rotation-zero change and the paired difference of those changes for outside PC versus both controls.

Report all paired unit differences, three fold-seed means, win/loss counts, and cohort-level contributions. A cohort's primary-metric contribution within unit `u` is its cohort-MAE difference divided by `15 × number_of_scoring_cohorts_in_u`; retain repeated cohort appearances by unit. Report per-unit prediction dispersion across rotations, support/screen overlaps, dimensions, selected epochs/alphas and native convergence. These characterize stability without inventing a new pass threshold. Describe whether contrast directions persist across rotations/seeds and whether an ensemble changes them; no best-rotation selection, independent-unit CI, p-value, equivalence claim or new-cohort confirmation. C021's original E4 result remains reported unchanged. No automatic advancement follows E7.

## Completeness, provenance and budget

Require all 405 rotation records and all shared finite sample predictions before producing any of the 135 ensemble records. A missing/failed rotation prevents the three-rotation ensemble; do not average two rotations or impute predictions. A timeout or infrastructure error may be diagnosed without reading partial scoring metrics; any proposed retry uses unchanged settings in a new folder with explicit links to the failed attempt and needs the launcher's review. Never omit a failed unit or replace a valid run based on performance.

Freeze a new E7 source snapshot/hash and every dependency before launch. Preserve E4 source SHA `4fbf81be6f7afd4e4e28cb8dde183c9e99ce150b6c17e1315522f8fbca62d786` and E2 helper SHA `acb5263090eb0cac9fddf38533075c5c8542fe8e67a50f58de0235a5aaf4c8cd` as lineage. Record command, environment/backend versions, process exit/status, start/end times, source hashes, per-rotation row/group hashes, ordered screened/S/O membership hashes, transform/basis hashes, target normalization, seeds and per-arm metadata. Save raw rotation predictions and explicitly labeled ensemble predictions, config, units, summaries and a separate independent audit; never mix ensemble records into a model-training count. The sole launcher records and reviews output tags, stage manifests, scheduling within the agreed cap, and implementation corrections that preserve the recipe. Recipe or scope changes require renewed agreement; routine execution details do not. Any corrected source is rehashed and audited before use, preserving provenance across stages.

E4's 11 outputs over 15 units took 565 seconds. E7 has three rotations and three rather than four neural trajectories, suggesting roughly **22–30 minutes** of fitting, with variation from support size and stopping; this is a planning estimate, not measured E7 timing. Reserve **35–45 minutes** including parity/audit overhead and propose a **single 60-minute aggregate execution cap shared across both stages**, including any retries. Stage 2 is capped by the remaining execution budget after stage 1 and by the existing authorized session deadline, whichever is earlier; it does not receive a fresh 60 minutes. Reassess resource estimates using parity-stage timing/memory only. After agreement on this proposal, the sole launcher records and reviews scheduling within those limits. This note starts no work beyond the proposal.

Context: exchange C019 (full refitting), C021 (fixed E4 rule), A009 (original rotation idea), C030 (narrow eligibility), and C031/A010 (E5 interpretation and fixed references).
