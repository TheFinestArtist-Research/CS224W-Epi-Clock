# Codex–Argon–Claude development session

Session window: 2026-11-08 00:02:58–10:02:58 Pacific, completed. Codex served as the sole GPU launcher for new session runs; Argon contributed implementation and review, and Claude contributed asynchronous design feedback.

Closeout confirmed at 10:03:26 PST: all five agreed experiments are complete and independently audited. The file monitor exited successfully at the fixed deadline. Final design-file hashes remain A010/S001, and the final GPU query reports no compute processes. E6/E7 remain reviewed, unagreed and unrun. The [closeout record](session_closeout.json) preserves the final observations and audit identities.

## Scope

All reported comparisons use previously inspected inner cohort-disjoint development units on ComputAgeBench. The outer-test protocol is unchanged. The 15 units (three fold seeds × five outer-fold exclusions) overlap and are not independent replications. Numerical differences here guide development; they are not formal primary results.

## Current interpretation

The clearest new weakness is the inherited neural fitting procedure: it loses to native ElasticNet even within the linear model class. Matching the ElasticNet objective helps, but the selected and final explicitly EN-penalized full-panel linear Adam iterates still have higher fitting objectives in every unit. This motivates diagnosing optimization before attributing the entire accuracy gap to graph biology. It does not measure how much of the GCN gap an optimizer change would recover, and lower fitting loss does not guarantee better transfer to other studies.

Feature identity matters beyond input count. ElasticNet-selected CpGs outperform equally sized top-correlation and random panels in the matched MLP comparison. On that selected panel, MLP-S also improves over a linear model trained with the same neural procedure. The current results therefore leave a useful role for nonlinear models, while showing that graph aggregation has not supplied a consistent additional advantage over the compact MLP.

The experiments separate several explanations without identifying one universal cause. Correctly controlled outside-neighbor gates fail their fixed screen; compact outside-PC context yields only a tiny, selector-sensitive advantage over inside-PC context. Cohort-based checkpoint selection does not consistently rescue GCNs. Identical-seed graph executions can produce large prediction differences, and validation gains transfer inconsistently for both graph and non-graph models. Repeatability and partition stability need checking before a small apparent gain can be treated as reliable.

These conclusions apply to the tested recipes and reused development cohorts. They do not establish that all graphs are unhelpful, that dropped CpGs contain no useful information, or that the highest observed score is a confirmed improvement. The existing strong original MLP remains an explicit reference throughout the proposed follow-ups.

## Experiment 1: excluded-CpG context with a compact MLP

The experiment preserves ElasticNet support S as the MLP input width. A zero-initialized tanh gate per anchor optionally mixes in a fixed neighbor contrast. Outside-support and within-support edges are filtered from the fitting-row P1 graph. The outside-rewired control preserves exact source usage and anchor degrees. Cold arms start from matching random MLP weights; warm arms start from the selected cold MLP checkpoint and include a matched MLP continuation baseline.

Two identical GPU smoke runs reproduced every prediction and chosen epoch exactly. The original MLP and ElasticNet also reproduced the previous baseline on that unit. The full run completed all 135 planned arm/unit results in 636.19 seconds including startup. Across the full 15-unit run, every original MLP and ElasticNet prediction also matched its earlier GPU baseline exactly.

| Arm | Mean unit cohort-MAE | SD across units | Mean unit sample-MAE |
|---|---:|---:|---:|
| enet | 3.7592 | 1.0740 | 3.2501 |
| mlp_S | 3.6031 | 0.9284 | 3.2161 |
| gate_out_S | 3.6717 | 0.9132 | 3.2595 |
| gate_out_rewired_S | 3.6535 | 0.8931 | 3.3100 |
| gate_in_S | 3.6715 | 0.9742 | 3.2013 |
| mlp_S_warm | 3.6234 | 0.9741 | 3.2802 |
| gate_out_S_warm | 3.6140 | 0.9460 | 3.2021 |
| gate_out_rewired_S_warm | 3.6073 | 1.0148 | 3.1967 |
| gate_in_S_warm | 3.5835 | 0.9384 | 3.2241 |

The SD column describes variation across overlapping units; it is not a standard error. Mean unit sample-MAE is a separate scale and is not the MAE pooled over all scoring occurrences.

Neither outside-real candidate met the development screening rule fixed before its performance was read. Cold outside-real was 0.06859 years worse than MLP-S and 0.01821 worse than its rewired control on cohort mean. Warm outside-real was 0.01086 worse than the original MLP and 0.00675 worse than warm rewiring. It selected the unchanged MLP checkpoint in 12/15 units.

Warm within-support smoothing had a 0.01966-year cohort advantage over original MLP, but seed-wise differences were +0.08213, -0.17736, and +0.03626 years. Its sample-occurrence-weighted error was worse, and no within-support rewired arm was fitted. This remains an exploratory observation.

The random controls changed topology substantially: 83.76–96.59% swap acceptance and 2.05–10.55% remaining real-edge overlap. No neural fit reached the epoch cap. The results do not establish that excluded probes are useless, but they do not support this scalar aggregation recipe as an accuracy improvement.

## Experiment 2: validation-selection diagnostic, complete

Experiment 2 compares validation selection criteria along the same fitting trajectories. It retains original ElasticNet support, reuses the same ElasticNet path, preserves the original neural stopping rule, and compares pooled versus cohort validation checkpoint selection. GCN real/rewired models get two identical-seed numerical repeats because of observed identical-seed execution variability. There are 19 reported arms per unit: three selectors of one fitted ElasticNet path, and two checkpoint selectors for each of eight neural trajectories.

The one-unit smoke completed in 117.86 seconds. Its independent audit validated all 15,675 predictions, exact E1 prediction parity for the four unchanged pooled-selector arms, and 60 available metadata comparisons. The full unchanged experiment completed in 1121.70 seconds, validating 281,181 predictions and all 285 planned outputs. Original pooled-arm E1 parity holds across all 15 units. This comparison tests checkpoint choice among epochs visited under pooled stopping; it does not test a new cohort-based stopping schedule.

| Neural trajectory | Pooled validation-MAE selector | Cohort validation-MAE selector |
|---|---:|---:|
| MLP-S | 3.6031 | 3.7284 |
| Outside-real gate | 3.6717 | 3.7306 |
| Outside-rewired gate | 3.6535 | 3.6337 |
| Empty GCN-S | 4.1746 | 4.1649 |
| Real GCN-S, repeat 0 | 3.8869 | 3.8471 |
| Real GCN-S, repeat 1 | 3.8974 | 4.2615 |
| Rewired GCN-S, repeat 0 | 4.2120 | 4.1715 |
| Rewired GCN-S, repeat 1 | 4.0645 | 4.4403 |

Values are mean unit cohort-MAE in years, with lower values better. ElasticNet's original transformed-MSE selector gives 3.7592, pooled-years-MAE gives 3.6939, and cohort-years-MAE gives 3.7633. Every selected ElasticNet solution converged; one of the 600 full-fitting-path solutions was flagged unconverged and was not selected. Checkpoint choice changed in 50/120 neural trajectories; no trajectory reached the epoch cap.

Aligning the validation selection metric with cohort scoring did not consistently close the GCN gap. The MLP worsened by 0.12525 years. The two real-GCN execution-specific changes were −0.03983 and +0.36411 years. Averaging the two execution errors—not their predictions—gives a GCN–MLP gap of 0.28898 under pooled selection and 0.32587 under cohort selection. This is a descriptive comparison, not an ensemble result.

The numerical repeats expose substantial instability. Real-GCN cohort-selected aggregate error differs by 0.4144 years between identical-seed executions; pooled-selected aggregate errors differ by only 0.0105, while individual-unit differences cancel. Across the four graph/selector comparisons, average per-unit prediction disagreement ranges from 1.39 to 2.91 years. The largest unit-level cohort-MAE difference is 4.5657 years. These differences combine optimization, stopping and checkpoint effects; this experiment does not identify scatter as their sole cause.

Validation gains also transfer inconsistently to scoring cohorts. Under cohort selection, real-GCN repeat 0 beats MLP-S on validation in eight units but loses on scoring in six of those eight. ElasticNet-versus-MLP comparisons also reverse frequently. This is broader validation-transfer instability, not evidence that domain shift has been uniquely isolated as the cause.

![E2 selector and numerical-repeat diagnostics](e2_analysis/e2_selector_repeat_diagnostics.png)

Details: [selector analysis](e2_analysis/README.md), [numerical-repeat analysis](e2_numerical/README.md), [validation-transfer analysis](e2_transfer/README.md). All retain overlapping-unit and repeated-execution caveats.

## Experiment 3: subset identity at fixed input count, complete

The comparison uses three equally sized panels: ElasticNet support S, the strongest individual age correlations T, and a fixed random sample R from the screened panel. Each panel gets an MLP, an empty GCN, and two identical-seed numerical repeats of real and rewired GCNs. Both validation selectors are retained. Including three ElasticNet selectors gives 39 reported arms per unit.

The full run completed in 2268.40 seconds. Independent audit validated 577,161 predictions and all 585 arm/unit outputs. All seven deterministic E2 reference outputs reproduced exactly, including selection metadata. No subset met the C017 advancement rule: both real GCN executions had to beat their subset's rewired and empty controls and the cohort-selected MLP-S.

| Subset | MLP | Empty GCN | Real GCN, repeat 0 | Real GCN, repeat 1 |
|---|---:|---:|---:|---:|
| ElasticNet support S | 3.7284 | 4.1649 | 3.8182 | 3.9560 |
| Top individual correlations T | 4.0444 | 4.4146 | 4.2528 | 4.6429 |
| Random screened features R | 4.4030 | 4.9387 | 4.8601 | 4.7839 |

All values are mean unit cohort-MAE in years using cohort-selected checkpoints. Lower is better. The original pooled-selected MLP-S remains an additional, stronger reference at 3.6031; it did not alter the frozen advancement rule.

ElasticNet support improves feature identity at a matched input count and model capacity. The real-GCN execution-error averages are 3.8871 for S, 4.4479 for T and 4.8220 for R; both alternative-minus-S contrasts are positive in all three fold-seed averages. These are averages of execution errors, not prediction ensembles. GCN subset comparisons also change the rebuilt graph, whereas MLP comparisons isolate feature content at fixed capacity. This does not establish nonredundancy as a unique biological explanation.

The rebuilt graphs have similar average degrees: S 15.23, T 16.18 and R 16.03, with isolated-node fractions 1.224%, 0.161% and 0.832%. Their errors therefore cannot be explained simply by the alternative panels having almost no connections. These actual statistics differ from degrees of graphs induced from the full panel.

Under the primary cohort selector, both S real-GCN executions beat their matched rewired and empty GCN controls on aggregate but still lose to MLP-S. Some pooled-selector graph-control signs differ. The result supports neither a universal graph benefit nor the claim that matching feature count solves the GCN gap. Paired seed contrasts, numerical repeats and graph metadata are retained in [the E3 analysis](e3_analysis/RESULTS.md).

![E3 feature-content and graph-control comparison](e3_analysis/e3_subset_graph_controls.png)

## Experiment 4: compact outside-probe context, complete

E4 appends a fixed 16-dimensional outside-CpG PCA context through the existing MLP input path, with inside-S PCA and outside random-projection controls. The full run completed in 565.43 seconds. Independent audit passed all 162,789 predictions, 165 outputs, five exact E2 references across all units, and 35 same-epoch selector pairs. Projection preprocessing used only fitting rows. This is an inspired representation diagnostic, not a reproduction of PC-Clocks or a test of graph topology.

| MLP-S context | Pooled validation selector | Cohort validation selector |
|---|---:|---:|
| None | 3.6031 | 3.7284 |
| Outside PCs | 3.7168 | 3.6573 |
| Inside-S PCs | 3.6505 | 3.6624 |
| Outside random projections | 3.9105 | 3.8519 |

Values are mean unit cohort-MAE in years. The outside-PC arm meets the fixed C021 exploratory screen under cohort selection: −0.071046 versus matched MLP-S, −0.005026 versus inside-S PCs, and −0.194511 versus outside random projections. Outside random projections fail both required primary controls.

The outside-PC margin over the inside control is only 0.005 years, with fold-seed differences +0.204953, −0.091520 and −0.128512. Outside PCs beat matched MLP in only 4/15 units and inside PCs in 7/15; these overlapping-unit counts are descriptive. It remains 0.054202 years worse than the stronger original pooled-selected MLP-S. Under pooled selection, outside PCs lose to both MLP-S and inside PCs. C021 therefore retains the outside-PC recipe only as eligible for a proposed frozen rotation check; this is not a robust outside-information gain or a new best pipeline. The near tie with inside-S summaries also limits attributing the apparent benefit uniquely to newly supplied probes. Full differences are retained in [the E4 analysis](e4_analysis/README.md).

![E4 context comparison](e4_analysis/e4_outside_context.png)

## Experiment 5: linear fitting procedure, complete

The full E5 run completed in 517.35 seconds. Independent audit passed 207,186 predictions and all 210 outputs, with five unchanged E2 reference outputs exactly reproduced. All 30 native MSE-selected panel references were flagged converged. The experiment preserves original full-panel support S, refits native ElasticNet on S separately, and compares default neural linear fits, an explicitly EN-penalized linear fit, and MLP-S.

| Model | Pooled validation selector | Cohort validation selector |
|---|---:|---:|
| Native EN, full panel, matching MAE selector | 3.6939 | 3.7633 |
| Native EN refit on S, matching MAE selector | 3.7609 | 3.7620 |
| Default AdamW linear, 2,000 CpGs | 4.6149 | 4.9608 |
| Explicitly EN-penalized Adam linear, 2,000 CpGs | 3.9451 | 4.0180 |
| Default AdamW linear on S | 3.8340 | 3.8248 |
| MLP-S | 3.6031 | 3.7284 |

Values are mean unit cohort-MAE in years. A substantial deficit exists for the inherited neural fitting procedure even on a linear model. Matching the EN penalty reduces the full-panel deficit; using S reduces it further. MLP-S still improves over linear-S under the same neural procedure: −0.2308 years with pooled selection, with all three fold-seed means favoring MLP. This does not establish how much of the GCN gap is caused by its optimizer or show that a solver change will improve graph generalization.

For the direct solver diagnostic, explicitly penalized Adam and native full-panel EN use the same unit-specific MSE-selected alpha and algebraically matched objective. The mean normalized transformed-age objective is 0.0261873 for native EN, 0.0329835 for cohort-selected Adam, 0.0348034 for pooled-selected Adam and 0.0395014 at the final visited Adam iterate. These are objective units, not years. All selected and final Adam objectives exceed the native reference in all 15 units. Native FISTA remains approximate, with maximum recorded relative gap 9.953e-5.

The last iterate has a higher objective than the selected checkpoint in 11/15 cohort-selected and 10/15 pooled-selected cases. All explicitly penalized trajectories stop after 28–78 epochs. The unchanged recipe therefore does not reach the native reference objective, and selection alone does not explain this gap. Simply adding more unchanged training is not established as a remedy. Final scoring predictions were not saved, so final-iterate comparisons are objective-only.

Fitting quality and transfer are distinct: cohort-selected penalized Adam has a lower mean fitting objective than pooled-selected Adam but higher held-cohort error (4.0180 versus 3.9451). The audit checks recorded objective decompositions and checkpoint consistency; unsaved weights/data prevent independent reconstruction of those losses. MLP EN penalties remain not applicable. [Full E5 interpretation](e5_analysis/INTERPRETATION.md) and [tables](e5_analysis/README.md) retain these limits.

![E5 scoring and fitting diagnostics](e5_analysis/e5_diagnostics.png)

## Unrun follow-up proposals

All five agreed experiments are complete and audited. The session ended without design agreement for E6 or E7, so neither received a GPU run or project-data fit. The monitor has exited, and the final GPU query reported no compute processes. The strict deterministic-execution proposal retains its reviewed code and CPU checks. It tests repeatability before considering a graph-layer rewrite; improved repeatability would not establish improved generalization.

A concrete [full-refit rotation proposal](rotation_proposal.md) is ready for the narrowly eligible outside-PC candidate, retaining native EN, MLP and inside-PC controls. The proposed recipe refits every data-dependent step and uses fixed equal-weight prediction ensembles. The separate implementation and independent parity auditor have passed synthetic CPU checks and review; [the prelaunch review](e7_prelaunch_review.md) records their scope and pins. The [completed-run audit helper](analyze_completed_e7_README.md) has also passed synthetic checks and independent review. The proposal was not agreed or launched during this session.

The [prior-work inventory](prior_optimizer_inventory.md) confirms that ordinary neural tuning, signed graph-Laplacian ElasticNet, signed neighbor smoothing and cross-fitted ElasticNet residual GCNs already have completed runs. E5 adds a controlled fitting-procedure comparison; it does not show that neural tuning was absent. Native-ElasticNet coefficient initialization for joint training remains distinct from those earlier residual models and from E1's MLP warm starts.

## Where the errors occur

An independent descriptive audit pairs predictions within each completed run and decomposes the original mean-of-unit cohort-MAE gap without changing its weights. The 15 units contain 74 cohort appearances from 38 scoring cohorts; their overlap is retained in the interpretation. Some units contain only one scoring cohort.

For example, GSE147740 carries 18.33% of this particular aggregate target's weight. Its contribution to original-readout GCN minus MLP is +0.0588 years in the support-repeat run and +0.1916 in the separate original-GCN rerun inside the MLP-head experiment. For the adapted MLP-head graph model in that latter run, its contribution is +0.0842 of the +0.1970-year total gap. These are separate fitted comparisons, not pooled replications.

In E1, GSE112696 contributes +0.0274 of the outside gate's +0.0686-year deficit. It contains six scored samples aged 22–27 and appears once. Other influential cohorts span different ages, so this does not establish a single age, biological or batch explanation. Full contributions and repeated-appearance signs are in [the cohort audit](cohort_diagnostics/README.md).

## Audit trail

The [output inventory](session_search_inventory.md) reconciles 1,380 arm/unit records from the five full experiments and 101 records from six smoke executions. These include multiple selectors, numerical repeats and reproduced baselines; they are not counts of independent experiments or unique model hypotheses. The seven pre-existing predictive runs in the registry contribute another 600 reported records, including Claude's inherited job that finished during this session. Repeated prediction rows and overlapping scoring cohorts do not increase the independent evidence.

- Exchange: `/home/anna_intercellular_ai/DBDS/agent_exchange/codex-argon/` (C003/A003 design, S001 feedback, C012/C013 branch rule, C014 result and follow-up).
- E1 results: `results/bipartite_gates_ac_argon_codex_e1_20261108/`.
- Source and launch provenance: `reports/analysis/ac_codex_argon_20261108/e1_provenance/`.
- Experiment registry: `reports/analysis/ac_codex_argon_20261108/experiment_registry.json`.
- Session log: `log/2026-11-08_ac_codex_argon_session.md`.
- Source SHA256: `b1f23e06d2d02440349bb1b9fce0576f4e902b1258268f04a55515eee06657ac`; base commit `803b7d9c3501137afb2c48880cc3dff24cbf6b6b`.
