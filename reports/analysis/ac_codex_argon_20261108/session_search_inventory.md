# Session output inventory reconciliation

This is a count of recorded outputs and repeated executions, not unique scientific arms, independent experiments or untouched evaluations. It reconciles the [session registry](experiment_registry.json) with named completed audits and the seven pre-existing predictive runs listed in the registry. No fitting, new prediction audit, restricted result access or registry edit was performed for this note. Registry version read: SHA256 `60054ed7e3993070831bcccb62b3cf2af56766527665d3f55f1ab15d620ee686`.

## Five completed full experiments

Every full run contains the same 15 overlapping inner development units: three fold seeds × five folds. Counts below come directly from passing `audit.json` files.

| Full run | Reported outputs per unit | Arm/unit output records | Prediction occurrences | Evidence |
|---|---:|---:|---:|---|
| E1 | 9 | 135 | 133,191 | [Audit](e1_audit/audit.json) |
| E2 | 19 | 285 | 281,181 | [Audit](e2_audit/audit.json) |
| E3 | 39 | 585 | 577,161 | [Audit](e3_audit/audit.json) |
| E4 | 11 | 165 | 162,789 | [Audit](e4_audit/audit.json) |
| E5 | 14 | 210 | 207,186 | [Audit](e5_audit/audit.json) |
| **Total** | **92 output labels summed across run folders** | **1,380** | **1,361,508** | |

E1 has one EN output and eight neural trajectories per unit. E2/E3/E4 each save three selectors from one native EN path, plus two checkpoint selectors from respectively eight/eighteen/four neural trajectories. E5 saves three selectors from each of two native EN paths, plus two selectors from four neural trajectories. Selector outputs are not extra training trajectories; identical selected checkpoints can yield duplicated predictions. E2/E3 real and rewired GCN numerical repetitions reuse seeds and are not independent model-seed replications. Some baseline outputs recur exactly across experiments, as the parity sections of the linked audits document; their recorded occurrences remain included in these totals.

## Six smoke executions

Each smoke uses seed 0/fold 0 and the same 825 scoring samples. The two E1 executions checked reproducibility; the later smokes checked correctness, parity, timing and resources. Recorded purpose was not performance-based recipe selection.

| Smoke execution | Output records | Prediction occurrences | Evidence |
|---|---:|---:|---|
| E1 smoke 1 | 9 | 7,425 | Registry `E1-smoke1`; session log below |
| E1 smoke 2 | 9 | 7,425 | Registry `E1-smoke2`; session log below |
| E2 smoke | 19 | 15,675 | [Audit](e2_smoke_audit/audit.json) |
| E3 smoke | 39 | 32,175 | [Audit](e3_smoke_audit/audit.json) |
| E4 smoke | 11 | 9,075 | [Audit](e4_smoke_audit/audit.json) |
| E5 smoke | 14 | 11,550 | [Audit](e5_smoke_audit/audit.json) |
| **Total** | **101** | **83,325** | |

Evidence qualification: the E1 smoke result folders are not copied into this local checkout. Their counts and exact duplicate-prediction agreement are explicitly recorded at lines 59–60 of the [session log](../../../log/2026-11-08_ac_codex_argon_session.md), which refers to the frozen GPU snapshot's `smoke_comparison.json`. This pass did not open that remote artifact. E2–E5 counts were directly checked in their local passing audits. Full runs plus smoke executions total **1,481 recorded outputs / 1,444,833 prediction occurrences**, with extensive repeated data and references.

## Seven pre-existing predictive runs listed in the registry

Each named `config.json` declares seeds 0/1/2 and folds 0–4. Each summary row reports 15 completed units. The following are **summary-reported** counts, not seven new prediction-level audits.

| Existing run | Summary labels | Reported output records | Evidence |
|---|---:|---:|---|
| enet_support_ac | 6 | 90 | [Summary](../../../results/enet_support_ac/summary.csv) |
| gnn_support_ac | 6 | 90 | [Summary](../../../results/gnn_support_ac/summary.csv) |
| neighbor_resid_ac | 7 | 105 | [Summary](../../../results/neighbor_resid_ac/summary.csv) |
| gnn_diff_ac | 6 | 90 | [Summary](../../../results/gnn_diff_ac/summary.csv) |
| gnn_support_ac_rep2 | 5 | 75 | [Summary](../../../results/gnn_support_ac_rep2/summary.csv) |
| gnn_mlphead_ac | 6 | 90 | [Summary](../../../results/gnn_mlphead_ac/summary.csv) |
| gnn_bipartite_ac | 4 | 60 | [Summary](../../../results/gnn_bipartite_ac/summary.csv) |
| **Total** | **40 labels summed across folders** | **600** | |

**Timing correction:** six runs were completed before the session (**540 records**); Claude's already-started `gnn_bipartite_ac` completed during the session (**60 records**). Thus “seven pre-session completed runs / 600 records” would be inaccurate. The registry distinguishes these timings and attributes existing independent prediction audits for MLP-head and bipartite runs. The additional allowlisted `within_between_ac`, `cpg_redundancy_ac` and `residual_graph_ac` are descriptive analyses, not part of the 600 predictive records.

## Interpretation limits

These counts document recorded looks within the stated inventory, not the project's complete search history or an exact number of unique model/hyperparameter hypotheses. Repeated arm names can represent reused baselines, changed implementations or repeated execution. Prediction occurrences are rows indexed by output and unit, not unique people. Fold seeds, units and prior/session experiments reuse scoring cohorts and samples; neither summed records nor numerical repetitions supply independent sample sizes. No independent-unit confidence intervals, multiplicity-adjusted claims, equivalence result or outer-test confirmation follows from this inventory. Proposed/unlaunched work and synthetic checks are not counted as completed predictive runs.
