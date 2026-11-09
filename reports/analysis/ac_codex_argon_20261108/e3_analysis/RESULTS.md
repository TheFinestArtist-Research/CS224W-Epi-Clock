# Completed E3 analysis

Subsets meeting the frozen C017 exploratory screen: **none**.

C017: both real-GCN numerical repeats must have lower mean unit cohort-MAE than their repeat-matched rewired control, the same subset's empty control, and mlp_S__sel_cohort. All three comparisons use cohort-selected checkpoints. Strict negative aggregate differences are required; pooled selection is sensitivity only.

The screen permits proposing a frozen inner-rotation check; it is not a confirmatory performance claim.

Additional original pooled-MLP reference: 3.603146 years in mean unit cohort-MAE. Subsets with both numerical repeats below this reference: none. This diagnostic does not alter C017.

| Subset | Repeat | Real cohort-MAE | Real − rewired | Real − empty | Real − MLP-S cohort | Real − original MLP-S pooled | Pass |
|---|---:|---:|---:|---:|---:|---:|---|
| S | 0 | 3.818184 | -0.299804 | -0.346673 | +0.089790 | +0.215038 | no |
| S | 1 | 3.956021 | -0.064627 | -0.208836 | +0.227627 | +0.352875 | no |
| T | 0 | 4.252847 | -0.155036 | -0.161717 | +0.524453 | +0.649701 | no |
| T | 1 | 4.642879 | +0.214024 | +0.228314 | +0.914485 | +1.039733 | no |
| R | 0 | 4.860129 | +0.212569 | -0.078581 | +1.131735 | +1.256983 | no |
| R | 1 | 4.783898 | -0.021293 | -0.154813 | +1.055504 | +1.180752 | no |

Negative differences favor the real GCN. Every primary comparison uses cohort-selected checkpoints. Pooled-selected counterparts are retained as sensitivity results in `paired_model_comparisons.csv`; every paired table includes three fold-seed means.

The S-based real graph is below its rewired and empty controls in both primary numerical executions, but both remain above MLP-S. The cohort-selected EN reference is 3.763312 years; both S real-GCN executions also remain above it. In the pooled sensitivity analysis, 0/6 real-GCN outputs are below the original pooled MLP-S reference.

Feature content contributes beyond matching input size and parameter count. The primary MLP errors on S/T/R are 3.728394/4.044401/4.403021 years. Relative to S, T adds 0.316007 and R adds 0.674627 years. Both differences have the same direction in all three fold-seed means. The real-GCN execution means show the same feature ordering:

| Subset | MLP, cohort selector | Real GCN, mean of execution errors | Rewired GCN, mean of execution errors | Empty GCN |
|---|---:|---:|---:|---:|
| S | 3.728394 | 3.887103 | 4.069318 | 4.164857 |
| T | 4.044401 | 4.447863 | 4.418369 | 4.414564 |
| R | 4.403021 | 4.822014 | 4.726375 | 4.938710 |

These matched-size comparisons support a contribution from which CpGs are selected. They do not isolate redundancy as the cause, or quantify what fraction of the earlier full-panel-to-S change came from reduced capacity. GCN subset comparisons also change the rebuilt graph.

Graph-control differences are conditional on the selector and subset. The following values are real minus rewired, averaging the two separately scored execution errors within each unit:

| Subset | Cohort selector, primary | Pooled selector, sensitivity |
|---|---:|---:|
| S | -0.182216 | +0.040807 |
| T | +0.029494 | -0.295249 |
| R | +0.095638 | +0.023983 |

The S and T control contrasts change sign between selectors. This limits a general graph-effect interpretation; no confidence-interval or equivalence claim is made.

Subset size is identical within each unit: 54–877 CpGs, mean 451.6. The corresponding MLP and GCN parameter counts are matched across S/T/R within each unit. Recorded real-graph connectivity is:

| Subset | Mean unit degree | Mean isolated fraction |
|---|---:|---:|
| S | 15.230 | 1.224% |
| T | 16.183 | 0.161% |
| R | 16.034 | 0.832% |

T and R have slightly higher mean degree than S, while T has fewer isolated nodes; their worse prediction errors do not correspond to less connected graphs on these aggregate diagnostics. The mean per-unit fraction of S shared with T is 32.7%, and with R 22.8%. These graph and overlap summaries describe the inputs; they do not identify a causal density effect.

S is original ElasticNet support, T is equally sized top-|correlation| features, and R is an equally sized deterministic random subset. `subset_identity_contrasts.csv` compares matched capacities. GCN subset contrasts also change the rebuilt graph; MLP contrasts provide the non-graph feature-content comparison.

`subset_structure_by_unit.csv`, `graph_summary.csv`, and `subset_overlaps.csv` retain actual recorded edge/degree/isolation statistics, parameter counts, hashes and overlap counts. The diagnostic graph columns describe real and rewired subset graphs, including when copied onto an empty-arm record; they are not misread as edges used by the empty model. Isolated-node counts are recovered from the recorded fraction and subset size. Membership lists and per-node degree vectors are not stored.

There are 39 output arms: three EN selectors plus two selectors for each of 18 neural trajectories per unit. The two real/rewired numerical executions share model seeds/settings; they are not independent seeds. Derived execution averages are means of errors within a unit, not prediction ensembles. The 15 units overlap across three fold seeds and five folds, reuse inner development cohorts, and do not support independent-unit CIs. Both numerical repeats remain separate in the advancement rule.

Prediction recomputation: 577,161 rows, 585 arm/unit records; maximum unit-metric discrepancy 3.55e-15, rounded-summary discrepancy 4.98e-05. Frozen source SHA256: `bf3df5af22f0a1301e7f57a855a5fc65290010ee72337fabd06416bf637a527e`.
