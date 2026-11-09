# E16: cross-study recovery of missing clock probes

**Status: the complete 15-unit comparison passed the amended independent full audit at 2026-11-09 07:32:56 UTC. The prespecified graph advancement screen failed.** See the [complete result report](full_result_report/REPORT.md), [six fixed comparisons](full_result_report/fixed_comparisons.csv) and [all paired-unit differences](full_result_report/paired_unit_differences.csv).

The question is whether fitting-derived CpG neighborhoods recover missing clock measurements across held-out studies better than dense ridge, ElasticNet, PCA, fitting means and two degree-matched randomized graphs. The graph procedure is local ridge regression. This tests missing-measurement reconstruction, not GNN superiority or improved age prediction.

The complete run contains 45 synthetic masks, 2,037 target-panel tasks, 105 validation selections and 8,949,640 scoring prediction values. All validation choices were fixed before scoring. The experiment completed in 5,539.84 seconds with return code 0 and no timeout. Its original independent audit stopped after 374.41 seconds on a PCA covariance check; that failure and the complete model run are preserved.

The primary endpoint is clipped beta-value MSE, with equal weighting of eligible cohorts within targets, targets within panels, two scoring panels within units, and all 15 units. Lower is better. SD is across the three seed means, not across 15 independent replicates.

| Procedure | Primary MSE | SD of three seed means | Real graph's strict wins against procedure |
| --- | --- | --- | --- |
| Real graph local ridge | 0.0016946178 | 0.000152362 | — |
| Rewired graph 0 | 0.0026858131 | 0.000392307 | 15/15 |
| Rewired graph 1 | 0.0026808832 | 0.000352023 | 15/15 |
| Dense ridge | 0.0014505377 | 0.000214953 | 2/15 |
| ElasticNet | 0.0013311579 | 0.000168788 | 0/15 |
| Conditional PCA16 | 0.0017957656 | 0.000245801 | 9/15 |
| Fitting mean | 0.0091163502 | 0.00251899 | 15/15 |

Real graph local ridge had **27.3% higher MSE than ElasticNet and 16.8% higher MSE than dense ridge**, losing to both in every seed mean. It reduced MSE by 36.9% and 36.8% against the two rewired controls, with wins in all 15 units for each. Its 5.63% reduction against PCA16 passed the overall and seed conditions but won only 9/15 units. Thus real edges helped this local model relative to randomized edges, while the stronger non-graph reconstruction models performed better. These comparisons apply to the prespecified candidate grids.

The real neighborhoods select up to 16 sources by fitting-row target correlation. The rewire comparison therefore supports the predictive value of correlation-based source selection in these held-out development studies; it does not establish a separate benefit of representing those selected predictors as a graph. Rewiring does not preserve target-source correlation and does not guarantee uncorrelated sources. The observed transfer is not guaranteed by the fitting correlations, but the stronger tests of a competitive advantage are the dense ridge and ElasticNet comparisons, which the graph-local procedure lost. This result does not support the proposed locality advantage for this recipe; it does not refute every possible locality mechanism.

A bounded diagnostic of all 15 fitting blocks found three off-diagonal discrepancies above the original absolute threshold, but only about 10^-15 relative to PCA spectral energy. Higher-precision calculations showed that the residual mainly reflects the finite saved SVD approximation. Exact fitting moments and centers matched, with similarly small orthogonality and eigen-equation residuals. The mathematical rule for the [audit amendment](AUDIT_AMENDMENT.md) was specified before inspecting those diagnostic values. It replaces the unscaled covariance check with a dimensionless check while retaining the original diagonal, spectrum, orthogonality and eigen-equation checks. No model, prediction, validation choice or scientific success criterion changed.

Root, independent mathematical/source review, Claude and Argon reviewed the correction and fitting-only evidence before outcome inspection. All ten generated check groups passed. The amended full audit replayed every unit from the beginning, running from 2026-11-09 06:51:23 to 07:32:56 UTC in 2,492.02 seconds with return code 0 and no timeout. It retained every other source, input, numerical and scientific check. The [successful audit](full_audit/audit.json) has SHA256 `4da335556ec1fe09881745c100c5d7ae4306cea07e64c96ca6eaab05b4ea1945`; the [report manifest](full_result_report/report_manifest.json) binds the rendered tables and evidence. The original failed audit remains preserved, and no model output or scientific threshold changed.

The fixed advancement rule requires at least 2% lower cohort-balanced reconstruction MSE against every one of the six controls, lower error in all three seed means, and strict wins in at least 12 of 15 paired units. Dense ridge, ElasticNet and PCA16 comparisons failed that rule. This is the complete audited comparison, not a completed-unit subset. The units reuse overlapping development participants, and missingness is synthetic 10% column loss. The result does not establish independent confirmation, natural-missingness or platform-transfer performance, GNN superiority, improved age prediction, equivalence or impossibility.

[Scientific plan](../ac_masked_probe_recovery_20261108/PLAN.md) · [Complete run and resource history](../ac_masked_probe_recovery_budget_20261108/README.md) · [Earlier age-prediction evidence](../ac_graph_failure_synthesis_20261108/README.md)
