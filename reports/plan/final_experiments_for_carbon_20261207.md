# Final project experiments: handoff for Carbon

Prepared for Anna Chukaeva by Codex, 2026-12-07.

Anna asked to save the three experiment ideas discussed in the project-status chat so Carbon can read them. This document records that proposed scope. It is not a report of completed experiments, a replacement for the fixed protocol, or a request to restart the old November monitoring session.

## Context and priority

Project: **Do Graphs Help Epigenetic Clocks?**, Stanford CS224W, Fall 2026. The milestone proposes improving GNNs through fair tuning and ensembles, completing benchmarks/explanations, and delivering a reproducible final report. The project guide lists December 10 as the final deadline; the proposed scope below assumes that deadline still applies.

| Priority | Experiment | Main question | Final-report output |
| --- | --- | --- | --- |
| 1 | Small, matched tuning study of a support-restricted GCN | Does better fitting improve a compact GCN beyond its graph controls and a same-input MLP? | Accuracy and graph-control comparison figure |
| 2 | Matched ElasticNet blends | Does a GNN contribute complementary predictive information beyond ordinary averaging? | Ensemble table and validation-error correlation plot |
| 3 | Restricted-MLP benchmark completion | Do the compact MLP and declared blends transfer to the benchmark studies? | Study-level benchmark and subgroup figures |

Experiment 2 should reuse the predictions exported by experiment 1. Preparation for experiment 3 can proceed alongside experiment 1. Actual platform-transfer reconstruction and a new pathway/module architecture are deferred from this short plan.

## Repository state to understand before implementation

- Project directory on anna-vm: /home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock.
- The checkout is on ac/enet-support at 70dc496abc33ba9e29fee2c414103f7ae654f3f6, containing Anna's exploration through November 9.
- Shared main was checked on GitHub and fetched during this review. Its observed head is 466b19cd7cb03f9e912e935a1e6d3a9843d0c780, dated November 30. The zr branch has that same head.
- At that comparison, Anna's branch has six unique commits and lacks 32 commits from main. The branches have not been merged by this handoff. Reconcile the needed code and evidence deliberately; avoid losing either contribution.
- Main contains Zhiyun's later benchmark, subgroup, explanation and enrichment work. The older project status page still says P9 is unrun, so use the [November 30 completion log](https://github.com/TheFinestArtist-Research/CS224W-Epi-Clock/blob/466b19cd7cb03f9e912e935a1e6d3a9843d0c780/log/2026-11-30_zr_p9_finish.md) for that status.
- The restricted MLP, mlp_S, is absent from those P9 runs. An ordinary full-panel MLP is not the same model.
- The larger GNN-push framework still has explicit unfinished paths. A small dedicated runner can reuse the existing support-experiment code without pretending to complete that whole framework.

Read [AGENTS.md](../../AGENTS.md) and [protocol_p1.md](protocol_p1.md), especially section 8, before implementation or result interpretation. Keep the closed outcome files closed. The November ten-hour execution/monitoring authorization ended then and is not a current run schedule.

## Experiment 1: a focused, fair GCN tuning study

### Question and novelty

Does a modest, fixed improvement in fitting change the conclusion for a GCN on ElasticNet-selected CpGs?

Support-restricted GCNs were already run in gnn_support_ac and E2/E3. Repeating those default runs alone adds little. The new contribution is a matched tuning comparison with explicit graph controls and a strong MLP comparator.

### Arms and fitting

Within each training fold, obtain the ElasticNet-selected support S and use those same input CpGs for the MLP and GCN arms. Refit all learned preprocessing and graph construction inside the permitted training rows. Retain the existing co-methylation rule rather than searching graph definitions.

Compare:

1. The named, established full-panel ElasticNet baseline on the screened CpGs.
2. Restricted MLP on S.
3. GCN on S with real edges.
4. GCN on S with degree-preserving rewired edges.
5. GCN on S with the existing Erdos-Renyi control.
6. GCN on S with empty edges.

Give every neural arm the same four configurations: two learning rates crossed with two weight-decay values. Include the inherited default configuration. Keep architecture, dropout, graph definition, input-selection rule and training limits fixed. Preserve ElasticNet's established tuning procedure; do not weaken it to manufacture a neural win.

The exact two values for each knob are still to be fixed and recorded. Use a timing/memory-only smoke run to check feasibility, then freeze the grid before evaluating new performance. Use at least three training seeds for reported neural results, unless the adopted protocol specifies otherwise; distinguish model-initialization seeds from seeds that assign cohorts to folds.

Select each arm's configuration using the same declared inner-validation metric and budget. Report both:

- Paired graph comparisons at identical training settings, to isolate the graph intervention.
- Each arm's validation-selected result, to compare equally tuned procedures.

Keep the original default results visible. Do not choose a favorable setting, model seed, graph draw or scoring subset after inspecting scoring performance.

### Required comparisons and outputs

The central comparisons are real GCN versus each graph control, versus restricted MLP, and versus the named ElasticNet baseline. A gain over the old untuned GCN alone does not establish a useful graph effect.

Export per-sample validation predictions for every candidate and scoring predictions for the selected procedures, with sample IDs, cohort IDs, role labels, fold/model seeds, graph arm, config, feature/support identities and source provenance. Save selected model states and all configuration-selection records. These outputs make experiment 2 possible without another tuning run.

Produce a model-comparison figure showing both error and paired graph-control differences. Keep cohort-mean MAE and pooled/sample-weighted MAE on separately labeled scales. Freeze the primary reporting metric and selection metric before evaluation; do not switch between them after seeing results.

## Experiment 2: does the graph add value to a blend?

Use the same fitting, validation and scoring rows and the same baseline version as experiment 1. Compare standalone models with:

- ElasticNet + restricted MLP.
- ElasticNet + real-graph GCN.
- ElasticNet + each rewired, ER and empty-graph GCN.
- ElasticNet + a second linear baseline as an averaging control. Fix that baseline in advance; it must supply predictions on the same rows under the same training boundaries.

Choose blend weights on inner-validation predictions only, using the same frozen candidate grid and selection rule for every pair. Include zero and one so standalone components remain available. Fix whether averaging occurs in years or transformed-age coordinates; those are different procedures. A fixed 50/50 blend may be reported as a declared reference, with its prior exploration disclosed.

The decisive question is whether the real-GCN blend improves on both the MLP blend and matched graph-control blends. A gain shared by non-graph or randomized-graph blends is an ensemble result rather than evidence for real topology.

Measure component-error correlation on validation rows and report selected weights, including how often the GNN receives zero weight. The final-report output is a blend comparison table and a validation-error correlation plot.

Blend arithmetic needs no additional neural training once the component predictions exist. Existing scoring-only files support fixed-weight descriptive analyses, but cannot justify weights selected as if validation predictions had been saved. Do not optimize weights on those inspected scoring rows.

Motivation: Zhiyun's [November 11 exploratory blends](https://github.com/TheFinestArtist-Research/CS224W-Epi-Clock/blob/466b19cd7cb03f9e912e935a1e6d3a9843d0c780/log/2026-11-11_zr_laplacian_check.md#L99) already found promising non-graph averages. The [AltumAge paper](https://www.nature.com/articles/s41514-022-00085-y) also reports benefits from averaging neural and linear predictions in its own evaluation. Neither establishes a future GNN-specific gain here.

## Experiment 3: complete the restricted-MLP benchmark

Freeze the fitting recipes and candidate list before reading new benchmark scores. Fit the declared ElasticNet, restricted MLP, GCN/control candidates and blends using a matched final-fit procedure and the same hardware where practical. Fit feature selection and preprocessing on the training side; no benchmark tuning or benchmark-derived normalization.

Report separately:

- Healthy-control chronological-age MAE and bias, including paired study-level differences.
- AA1/AA2 age-acceleration scores using the existing benchmark implementation.
- Performance by study, age group and platform, with adequate group-size context.

The restricted MLP is the missing P9 link. Reuse the existing P9 evidence without presenting models fitted under different procedures or on different hardware as a newly matched comparison. Record benchmark overlap and prior exposure; the presence of a benchmark folder does not establish an untouched confirmation set.

Save the selected CpG lists, preprocessing, reloadable model states, prediction tables and provenance. Check that reloaded bundles reproduce exported predictions. Restricted-MLP integrated gradients and seed-wise gene enrichment are secondary analyses if the main evaluation finishes in time. The existing P9 GNN explainer skips MLPs, so it does not complete this task automatically.

## Implementation starting points and known traps

| Need | Starting point |
| --- | --- |
| Cohort-disjoint support-GCN experiment | [src/gnn_support_ac.py](../../src/gnn_support_ac.py) |
| Support selection and restricted design | [src/enet_support_ac.py](../../src/enet_support_ac.py), especially subset_prep |
| Shared fitting and final-fit code | [src/train_gnn.py](../../src/train_gnn.py), especially prepare_fold, fit_one and run_final |
| Network and graph implementations | [src/gnn_models.py](../../src/gnn_models.py), [src/graphs.py](../../src/graphs.py) |
| Benchmark scores | [src/benchmark_eval.py](../../src/benchmark_eval.py) |
| Existing MLP attribution path | [src/explain.py](../../src/explain.py), adapted to a new output folder |
| Original broader plan | [plan_gnn_push.md](plan_gnn_push.md) |

The minimum new runner needs a candidate loop, explicit validation-prediction export, selected-model export and an audit table. Current support wrappers mainly save scoring predictions. Reuse their fitting logic rather than bypassing the unfinished GNN-push guards.

The support-subsetting helper retains the parent's full-panel ElasticNet predictor. Existing final bundles generally assume one shared CpG list. Do not store a full-panel ElasticNet and a support-sized MLP under one shared-width schema without explicit per-model feature indices. Separate bundles with a shared split/provenance record are a simple option.

Use new output folders with Anna's initials and a distinct topic. Verify row separation, fitting-only transformations, identical paired inputs, finite predictions, configuration selection from validation only, and bundle reload identity. Use the relevant synthetic/CPU checks; do not run the authors' third-party scripts.

Historical timing is only an anchor: the prior six-arm support-GCN experiment took 38 minutes on an A100 while another job was present, whereas one CPU timing unit took 57 minutes ([timing log](../../log/2026-11-06_ac_gnn_support.md)). Current GPU availability and the new runtime have not been verified. Choose the execution budget from a timing-only run rather than promising those historical runtimes.

## Evaluation scope and decisions still to record

The existing research repeatedly inspected overlapping development cohorts and prior outer-LSO and benchmark results. A new seed or partition does not turn those people into independent confirmation. See [confirmation_scope.md](../analysis/ac_graph_failure_synthesis_20261108/confirmation_scope.md).

- For the formal project evaluation, preserve the approved nested protocol and its reading rules. This short proposal does not replace that protocol or amend it silently.
- A smaller follow-up on existing development scoring units should be labeled exploratory, with exposure history and all attempted configurations reported.
- Before implementation is treated as a locked experiment, record the exact grids, selectors, seeds, fold scope, blend scale/weights, second linear comparator, candidate list, runtime cap, analysis rule and responsible launcher. Resolve any changes to the formal protocol through the existing project process.
- No new significance or equivalence claim follows from treating the 15 overlapping development units as independent replicates. Failed runs and the original comparisons remain in the record.

Suggested sequence: confirm scope and source snapshot; implement the small runner and benchmark exporter; verify on synthetic data; measure one fitting-only unit; freeze the run specification; run experiment 1 and prepare experiment 3; derive experiment 2 from matched predictions; perform the locked benchmark evaluation; assemble the three report figures and reproducible notebook.

## Evidence to carry into the final report accurately

- [Detailed E1-E5 report](../analysis/ac_codex_argon_20261108/session_report.md): support-restricted GCN already exists, and the approximately 4.17-year value is an empty-graph arm, not the real-graph GCN.
- [Graph-experiment synthesis](../analysis/ac_graph_failure_synthesis_20261108/README.md): distinguishes completed experiments, proposals and interpretation limits. Study-associated variance is not proof of a unique technical-batch mechanism.
- [Frozen E16 result](../analysis/ac_masked_probe_recovery_covariance_20261108/full_result_report/REPORT.md): graph-local ridge reconstruction beat rewires but lost to strong regression and failed its advancement screen. This is not a GNN age-prediction result or a completed platform-transfer experiment.
- The supplied milestone contains source/arm-label and inferential-wording errors. Use the detailed sources above when assembling the final, rather than copying the compressed claims unchanged.

