# Missing-probe reconstruction: fixed E16 comparison

The fixed advancement screen was not met. This conclusion is limited to the specified development reconstruction experiment.

The first full audit stopped at the PCA fitting covariance check. Before inspecting reconstruction outcomes, a separately reviewed amendment changed the off-diagonal covariance certificate to use the leading spectral scale, while retaining the original diagonal, full-spectrum, orthogonality and eigen-equation checks. The complete model run, predictions, validation choices and scientific success rule are unchanged. The failed original audit is preserved; this report requires a successful amended replay of all 15 units.

Evidence: [adopted audit amendment](/home/anna_intercellular_ai/DBDS/agent_runs/codex_e16_covariance_audit_20261108/reports/analysis/ac_masked_probe_recovery_covariance_20261108/AUDIT_AMENDMENT.md), [amendment manifest](/home/anna_intercellular_ai/DBDS/agent_runs/codex_e16_covariance_audit_20261108/reports/analysis/ac_masked_probe_recovery_covariance_20261108/provenance/amendment_manifest.json), [preserved failed original audit status](/home/anna_intercellular_ai/DBDS/agent_runs/codex_argon_e16_budget_20261108/job_status/e16_budget_full_audit/status.json), [successful amended auditor status](/home/anna_intercellular_ai/DBDS/agent_runs/codex_e16_covariance_audit_20261108/job_status/e16_covariance_full_audit/status.json), and [complete amended audit](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/analysis/ac_masked_probe_recovery_covariance_20261108/full_audit/audit.json).

The experiment removes 200 of 2,000 CpG columns per synthetic panel and reconstructs the omitted ElasticNet-support CpGs from the remaining columns. It covers 15 development units (three seeds × five folds), 45 panels and 2,037 target-panel tasks, including validation. All validation choices precede scoring; each unit contributes two equally weighted scoring panels.

The primary measure is **clipped beta-value MSE**, averaging eligible cohorts within each target, targets within each panel, two scoring panels within each unit, and all 15 units equally. Lower is better. The SD below is across the three seed means; it is descriptive, not a confidence interval.

| Procedure | Primary MSE | SD of 3 seed means | Seed 0 | Seed 1 | Seed 2 |
| --- | --- | --- | --- | --- | --- |
| Real graph local ridge | 0.0016946178 | 0.000152362 | 0.0017983074 | 0.0015196858 | 0.0017658601 |
| Rewired graph 0 | 0.0026858131 | 0.000392307 | 0.0030030647 | 0.0022471543 | 0.0028072204 |
| Rewired graph 1 | 0.0026808832 | 0.000352023 | 0.0030265123 | 0.0023227968 | 0.0026933404 |
| Dense ridge | 0.0014505377 | 0.000214953 | 0.0016419746 | 0.0012180033 | 0.0014916351 |
| ElasticNet | 0.0013311579 | 0.000168788 | 0.0014868883 | 0.0011518024 | 0.001354783 |
| Conditional PCA16 | 0.0017957656 | 0.000245801 | 0.0020269605 | 0.0015375853 | 0.0018227509 |
| Fitting mean | 0.0091163502 | 0.00251899 | 0.0063888171 | 0.011355188 | 0.0096050453 |

Results apply to the prespecified candidate grids and do not establish superiority over every possible tuning of each procedure.

The fixed advancement rule requires the real graph to beat **all six controls**: strictly lower overall MSE with at least 2% relative reduction, strictly lower MSE in each seed, and strict wins in at least 12 of 15 paired units. Positive differences below mean the real graph has larger error.

| Control | Real − control MSE | Relative reduction | Seed 0 Δ | Seed 1 Δ | Seed 2 Δ | Strict unit wins | Fixed screen |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Rewired graph 0 | -0.00099119532 | +36.905% | -0.0012047572 | -0.00072746848 | -0.0010413603 | 15/15 | Pass |
| Rewired graph 1 | -0.00098626535 | +36.789% | -0.0012282049 | -0.00080311099 | -0.00092748021 | 15/15 | Pass |
| Dense ridge | +0.00024408013 | -16.827% | +0.00015633283 | +0.00030168253 | +0.00027422504 | 2/15 | Fail |
| ElasticNet | +0.00036345989 | -27.304% | +0.00031141913 | +0.00036788341 | +0.00041107713 | 0/15 | Fail |
| Conditional PCA16 | -0.00010114775 | +5.633% | -0.00022865305 | -1.789947e-05 | -5.6890727e-05 | 9/15 | Fail |
| Fitting mean | -0.0074217324 | +81.411% | -0.0045905097 | -0.0098355025 | -0.0078391852 | 15/15 | Pass |

All 15 paired-unit differences are retained in [paired_unit_differences.csv](paired_unit_differences.csv). [method_summary.csv](method_summary.csv) also includes descriptive unit SD and secondary measures. The sample-weighted secondary measure is still averaged equally over scoring panels and units; it is not one globally pooled MSE.

These are reused, overlapping development units. The experiment tests synthetic 10% column loss and does not establish performance under natural missingness or platform transfer. The graph procedure is **graph-local ridge regression, not a GNN**. Reconstruction performance does not establish improved chronological-age prediction, a causal biological relationship, equivalence, or impossibility. No independent-replicate confidence intervals or significance claims are made.

The original and fixed-support attempts remain incomplete and are preserved. Numerical and resource amendments retained the scientific comparison; both resource amendments and the cumulative accounting are documented separately. This report uses the complete audited comparison, never a completed-unit subset.

Completed run: [masked_probe_budget_context_ac_codex_e16_full_20261108](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/results/masked_probe_budget_context_ac_codex_e16_full_20261108). Independent full audit: [audit.json](/home/anna_intercellular_ai/DBDS/CS224W-Epi-Clock/reports/analysis/ac_masked_probe_recovery_covariance_20261108/full_audit/audit.json), SHA256 `4da335556ec1fe09881745c100c5d7ae4306cea07e64c96ca6eaab05b4ea1945`. Original model source manifest [source_manifest.json](/home/anna_intercellular_ai/DBDS/agent_runs/codex_argon_e16_budget_20261108/source_manifest.json), SHA256 `18aba20051392ae40342ac7a64173100a5824f8bccf950c98820d9491e01ede4`. Amended auditor snapshot [source_manifest.json](/home/anna_intercellular_ai/DBDS/agent_runs/codex_e16_covariance_audit_20261108/source_manifest.json), SHA256 `c213b1d415b69d4f106659d123b629e646a7edd5147bb2896176f31f97bc3622`. Auditor process status SHA256 `607ffba57c57fda97fe111013eac03193d4b200a2337d7ef874baf3c4fddea69`. Runner internal elapsed time: 5535.17 seconds; audit internal elapsed time: 2491.53 seconds. Shared launcher accounting is documented separately and is not reconstructed by this renderer. The renderer checks the three recomputed reporting tables against their bound run tables; it does not repeat numerical or raw-matrix auditing.
