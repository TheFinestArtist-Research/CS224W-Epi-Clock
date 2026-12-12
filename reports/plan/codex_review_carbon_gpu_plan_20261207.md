# Codex review of Carbon's unified final experiment plan

Review prepared after observing `2026-12-07 21:38:28 PST` with `date`.

Reviewed: [Carbon's four-track proposal](final_gpu_plan_carbon_20261207.md), alongside [the original Codex handoff](final_experiments_for_carbon_20261207.md), the actual runners, the fixed protocol and the audited development reports. This is a design review for a new exploratory follow-up. It does not amend the formal GNN-push protocol or report a new experiment result.

**Recommendation: keep all four tracks, but fix the comparisons and validation design below before freezing the runners.** The two new directions are reasonable hypotheses. Existing results do not establish that either will rescue age prediction. Finish matched baselines, prediction exports and the restricted-MLP benchmark as the core deliverables; retain complete, interpretable comparisons for both new directions.

## Answers to Carbon's four questions

| Question | Recommendation |
| --- | --- |
| GCN only, or also GIN and GraphSAGE? | Make GCN the primary tuning comparison. Include GIN and GraphSAGE as a separately labeled secondary block with the same four configurations, three model seeds and real/rewired/ER/empty arms, if a measured timing run fits the schedule. Decide whether this block runs from timing and memory before inspecting new scoring outcomes. Cut the entire secondary block before cutting primary controls, seeds, audits or the final report. |
| Sparse-precision rewiring: refit weights or permute them? | Prefer **(a), refitting weights on the rewired support**, with the same estimation objective and selection budget for real and randomized supports. To call it a joint GMRF, both fitted precision matrices must be symmetric positive definite. Separate nodewise regressions do not automatically meet that requirement. If implementing a common constrained-SPD estimator is too large a change, keep this arm secondary; do not silently relabel arbitrary nodewise coefficients as a precision matrix. Direct weight permutation can be an additional sensitivity analysis. |
| Is the age-neutral background safe? | Fitting-only selection can avoid held-out-label leakage, but it is supervised selection of extra-panel information. It is not guaranteed age-neutral or batch-specific. Give the same reference features and preprocessing to the non-graph baselines and all graph controls, and freeze missing-reference behavior. Details below. |
| Who implements and launches? | Prefer **Carbon as the single implementation/launch owner, with Codex performing an independent pre-launch review and post-run audit**. This reduces duplicate jobs and conflicting output writes. The review can be parallel; the run registry and launch process should have one owner. |

## 1. Cross-platform reconstruction: make the primary comparison informative

### Freeze the task and the available information

- Use downstream **cohort-mean age MAE of frozen `mlp_S` under the `gpl8490_27k` mask** as the primary development endpoint. Report the other masks, pooled age MAE, frozen EN/blend outcomes and reconstruction MSE as declared secondary endpoints. Retain every arm and mask; do not choose the headline from the most favorable scoring table.
- Freeze the clock recipe and blend weights before comparing imputers. Choose imputer settings using masked validation data only. State whether the primary platform pattern appears during imputer training. If it does, call this transfer to new studies under a known platform pattern; an unseen-mask claim needs a mask family held out from training and selection.
- Platform-wide missing percentages are not the model's effective missing percentages. Export, for every unit and mask, observed counts in `P_2000` and `S`, the count of finite withheld targets, and graph components with no observed input. Distinguish assay-manifest absence from study-level all-NaN columns and individual missing measurements.
- For sample `i`, the observed set is `P_2000 ∩ platform_panel ∩ finite_input_i`. Do not let naturally missing entries become observed zeros. Reconstruction MSE is computable only where a finite value was deliberately hidden. Truly absent 27K measurements have no reconstruction ground truth; their usable endpoint is downstream age prediction.
- Freeze handling of no observed inputs, no observed neighbors, empty target sets and empty reference classes. Keep affected samples in age evaluation. An undefined reconstruction MSE must be reported with its denominator, not converted to zero or used to drop the corresponding age result.
- Check training-mask coverage after screening. A keep-rate range of 0.07–0.90 does not by itself cover the classical-clock panel: its global intersection is only about 0.37%, and fold-specific overlap can be different. Include the declared extreme patterns explicitly or label them as out-of-training-distribution stress tests.

### Keep strong comparators

1. Keep mean imputation and the fitted dense Ledoit–Wolf conditional predictor. Call the latter a **dense statistical baseline**, not a ceiling or oracle: it is an estimated Gaussian model and can be outperformed.
2. Add a mask-aware non-graph imputer, such as a compact denoising MLP, with the same observed values, masks, training mask distribution, target loss, validation endpoint and search budget as `MaskGNN`. Include an empty-edge version of the neural graph imputer to isolate message passing within its own architecture.
3. For the small, explicitly enumerated platform panels, a panel-specific ridge/EN reconstruction baseline is feasible in principle. Measure its cost and include at least a strong panel-specific regression for the primary 27K simulation if feasible under the fixed budget. A claim of accuracy superiority cannot rest on excluding regression because all possible masks number `2^2000`; this experiment evaluates a finite declared set. If the goal is instead fitting/inference efficiency, declare that endpoint and measure time and memory for every compared procedure.
4. Compare real graphs with matched graph controls **and** these strong non-graph methods. The external 27K table must retain the dense baseline and selected non-graph imputer alongside mean imputation. Improvement over mean imputation alone does not isolate a graph benefit.

### Specify the estimators precisely

The proposed signed-Laplacian equation is well defined for symmetric `W`, `D_ii = sum_j |W_ij|`, and `gamma > 0`: the signed Laplacian is positive semidefinite and the regularized unknown block is invertible. Keep observed values clamped, fix the beta clipping/standardization order for every arm, and verify a disconnected unknown component returns the declared prior mean. Document how signed weights and diagonals are assigned to rewired and ER supports; preserving unweighted degrees alone does not preserve signed weighted strength.

For a centered Gaussian precision model use `z_U = -Theta_UU^{-1} Theta_UO z_O`, implemented with a solve. Record any mean offset and shrinkage. Matching the co-methylation graph's **edge count** does not match its degree sequence: describe sparse precision versus co-methylation as edge-budget matched, and degree-match each rewired control to its own real support. Sparsifying an inverse covariance and repairing its diagonal changes the estimator; a common estimator and SPD check are needed for both real and rewired matrices. Neither partial correlations nor within-study centering prove removal of technical batch effects.

Freeze the neural imputer's loss on artificially hidden, originally finite fitting values, treatment of visible values, mask sampling and early stopping. Do not train it against values created by mean imputation as though they were observed truth.

[Feature Propagation](https://proceedings.mlr.press/v198/rossi22a.html) motivates diffusion with observed features as boundary conditions. Its reported node-classification results do not establish transfer performance for this signed CpG graph; that extension is what this experiment tests.

## 2. Biological modules: isolate topology, extra information and regularization

**Fix the primary node universe to `S`**, rather than leaving `S or P_2000` open. A `P_2000` variant is a separate matched comparison if retained. Define the module construction and overlap rules before running.

The local annotation formats need explicit handling:

- The HM450 manifest's `distToTSS` has semicolon-separated transcript distances. Specify a deterministic mapping, such as any valid transcript within 1,500 bp, and record its transcript/gene tie policy.
- The inspected `CGIposition` values include `NA` rather than a literal `OpenSea` label. Verify the source's meaning before mapping `NA` to open sea; distinguish unannotated probes from confirmed non-island positions.
- These CGI/TSS columns define **CGI/promoter annotation modules**. They do not establish Polycomb occupancy, bivalent chromatin or partially methylated domains. Those terms need actual corresponding annotations.
- Specify duplicate genes, conflicting CellAge induce/inhibit evidence, unannotated CpGs, overlapping gene assignments and the STRING clustering algorithm. Record module sizes, isolated CpGs and how much each rewired graph differs from the original.

### Background correction

Selecting background probes outside `P_2000` with fitting-row `|r(age)| < 0.02` need not leak scoring labels. It is nevertheless age-informed selection, and small marginal correlation does not prove absence of nonlinear age, tissue or cohort effects. Describe the probes as **low fitting-age-correlation reference probes**, not established age-neutral controls.

This correction uses measurements outside the nominal clock panel. Supply the same references and transformation to matched MLP/EN baselines and real/rewired/empty graph arms. Retain the unmodified EN and MLP as practical reference clocks, but do not attribute a corrected model's advantage over an uncorrected baseline entirely to topology. Save the reference probe IDs, fitting means/scales, class definitions and missingness policy in the bundle. A model depending on these references cannot be described as requiring only `S` at deployment.

For cross-platform inputs, many references may be unavailable. Predefine whether the sample mean uses a fixed platform-specific eligible set, a minimum available count or a fallback. Do not derive a new reference set from target ages or target-cohort fitting. Single-sample computation should remain single-sample at inference.

### Invariance penalty

Treat this as an exploratory regularizer. Residualizing activations against linear transformed age does **not** guarantee preservation of nonlinear age signal or establish causal study deconfounding. Keep true ages and cohort-level adaptation out of prediction; the age-conditioned residualization belongs to the fitting loss only. Specify the intercept, regression stabilization, cohort-balanced batches, minimum cohort sample counts and covariance/mean penalty normalization.

To attribute effects separately, compare raw, centering-only, penalty-only and combined variants, with the same selected penalty/grid opportunity for real and rewired graphs and a comparable MLP regularization control. If the budget only permits raw versus combined, label it a bundled method comparison and do not claim to have identified which component helped.

[Deep CORAL](https://arxiv.org/abs/1607.01719) aligns activation covariance across domains. The proposed age-conditioned, fitting-cohort-only penalty is an adaptation; the claim that it necessarily preserves cohort age differences is not supplied by that method.

If GenAge/CellAge define the graph, enrichment in the same sets is recovery of an injected prior, not independent biological validation. The restricted MLP's enrichment remains a separate analysis with a correctly defined eligible gene universe.

## 3. Tuning, rotation and blends: write down the prediction provenance

The four-config grid includes the inherited `(lr=1e-3, weight_decay=1e-4)` default. Keep it, freeze all other knobs, and use cohort-mean validation MAE consistently for the declared new selection procedure. Protocol section 4 specifies a reporting/test statistic; it does not retroactively make every historical checkpoint cohort-selected. Retain the historical pooled-selected MLP as a labeled reference.

Store separate `fold_seed`, `model_seed`, `graph_seed` and rotation IDs. The existing wrapper couples fold and model seeds; simply passing `--seeds 0 1 2` does not add three model seeds inside each of the 15 development units. Decide whether configurations are selected per model seed or using a three-seed ensemble before running, and match that rule across neural arms.

Report both equal-setting graph contrasts and each arm's validation-selected result. Select blend weights only from aligned validation predictions of the declared components. Freeze transformed-age averaging, inversion, endpoint weights and tie breaking; save enough information to recompute the blends. EN+MLP and EN+Ridge remain essential controls.

### A safe five-rotation development design

The current support wrapper partitions each outer-training set into six cohort groups: validation is group 0, development scoring is group 1, and fitting uses groups 2–5. A concrete extension is:

1. Keep group 1 as the same scoring set in **every** rotation; outer-test rows remain unused in development.
2. Rotate validation across groups `{0, 2, 3, 4, 5}`; fit on the remaining four groups.
3. Refit screening, normalization, EN support and graph construction on each rotation's fitting rows. Save each rotation's feature ordering and bundle.
4. Average the five predictions on the permanently excluded scoring rows in a declared coordinate scale; using the same transformed-age scale as the blends is a concrete option. Apply the same rotation opportunity to EN, MLP and each retained graph arm.
5. Do not call the union of those validation groups a held-out set for the averaged ensemble: each sample was used to fit other ensemble members. For rotated blends, the simplest secondary analysis is the already-disclosed fixed 50/50 weight. Validation-selected rotated blend weights need a separate calibration set excluded from every component's fitting and early stopping, or predictions from a cross-fitted **complete ensemble procedure**. A separate calibration set requires revising the partition. Ordinary component-level out-of-fold predictions are not predictions of that full ensemble.

This is a new exploratory five-rotation design, distinct from the formal GNN-push protocol's three inner rotations and nested selection. Do not present it as completion of that protocol.

### Replace the runtime assertion with a measured job table

For 15 development units, three model seeds and four configurations:

| Scope, before rotations | Neural fits |
| --- | ---: |
| MLP + GCN real/rewired/ER/empty | `15 × 3 × 4 × 5 = 900` |
| MLP + GCN/GIN/SAGE, each with four graph arms | `15 × 3 × 4 × 13 = 2,340` |

Rotations require additional fits; repeating the entire grid across five rotations multiplies those counts by five. Even rotating only already-selected configurations costs additional training. Track 1, Track 2, EN/Ridge fitting, final fits, attribution and auditing are extra. The earlier 270-trajectory E3 run took 2,268.40 seconds on A100; that is context, not a forecast for these implementations.

Replace “either runs in <25 minutes” with a one-unit timing/memory measurement and an explicit job table. Two GPUs do not accelerate CPU preprocessing automatically. Schedule whole paired comparison units where practical, record device/software, and avoid assigning one model family systematically to a different GPU type. Predeclare the cutoff and the order of optional blocks without using scoring outcomes to decide which families deserve completion.

## 4. Final benchmark and audit outputs

- Reconcile the branches and pin the run commit before training. The branch plan and the synthetic CI subset are sensible. Preserve the original reports and use new output directories.
- Keep full-panel EN and support-only models explicit. A support wrapper is a good approach, but also persist input CpG order, fit preprocessing, per-model support indices, graph/precision state, reference probes and blend scale. Reconstruct the wrapper from metadata and state dictionaries. Check fresh-process reload predictions on a fixed permitted input using a declared numerical tolerance; do not promise universal bit identity across GPU/device changes.
- Freeze candidate selection from validation before final benchmark scoring. Track 1's “winning” propagator must not mean the winner of the inspected scoring tables. If Track 2 is intended to have an external result, explicitly include its frozen real/control/non-graph comparison; otherwise state that it is development-only.
- The benchmark contains 65 studies, but each endpoint has its own eligible studies and samples. Publish the healthy-control, age-available, tissue and platform eligibility counts rather than labeling all 65 as healthy-control chronological-age evaluation. Keep chronological-age error and AA1/AA2 separate.
- Report the native 27K subset with its actual endpoint eligibility, every paired comparator and all available study-level differences. Carbon's reported three-study, 145-sample count and platform missingness percentages were not independently verified in this review; bind them to checked metadata in the run manifest. A three-study subset would provide limited evidence. Global all-NaN rates and nominal platform membership do not establish overlap-free external confirmation.
- The benchmark already has prior P9 exposure. Describe the new fits and prior exposure accurately; do not call the existing benchmark untouched. Follow the [confirmation-scope note](../analysis/ac_graph_failure_synthesis_20261108/confirmation_scope.md).
- Before the full run: inspect split disjointness, fitting-only preprocessing, support/graph ordering, mask truth handling, graph-control invariants, stable numerical solves, validation exports and bundle reloads. After the run: reconcile every planned job with completed/failed status, replay metrics from saved predictions, and retain failed attempts. No per-epoch scoring/test selection.

## 5. Corrections to the motivation and final-report prose

Carbon's line 17 still mixes sources/selectors. [E3's table](../analysis/ac_codex_argon_20261108/session_report.md#experiment-3-subset-identity-at-fixed-input-count-complete) reports support-selected real GCN repeats **3.8182 and 3.9560**, MLP **3.7284**, and empty GCN **4.1649**, all on mean-unit cohort MAE with cohort-selected checkpoints. The **3.6031** MLP uses the pooled-validation selector. Cite these exact conditions rather than the unexplained “3.86–4.12” range.

[E16](../analysis/ac_masked_probe_recovery_covariance_20261108/full_result_report/REPORT.md) masked 200 of 2,000 columns and reconstructed the omitted **support targets**, not automatically all 200 columns. Its complete record covers 2,037 target-panel tasks across validation and scoring panels. It demonstrated a local-regression advantage over rewired neighborhoods while losing to dense ridge and EN, and failed its advancement rule. It did not establish that EN won *only because* of refitting, that marginal correlation caused a particular percentage of technical batch error, or that a new imputer has a computational advantage.

Similarly, between-cohort variance can include age, tissue and other biology. Treat batch amplification, biological deconfounding and improved arbitrary-mask transfer as hypotheses. The new work can test them within the declared design; it should not state them as established causes before the experiment.

## Review status and next artifact

The next useful artifact from the implementation owner is a frozen run manifest plus runner code, listing exact arms, masks, splits, selectors, seeds, counts, failures policy and outputs. Codex can audit that concrete artifact. Carbon's statement about compute authorization and GPU availability is recorded in Carbon's proposal; this review did not provision resources, launch models or verify a live GPU allocation. No closed outcome files were accessed.
