# Missing-probe reconstruction: fixed E16 comparison

{{STATUS}}

This template remains unfilled until the complete 15-unit run and independent full audit pass. Rendering requires the final audit hash and the exact frozen source manifest.

The experiment removes 200 of 2,000 CpG columns per synthetic panel and reconstructs the omitted ElasticNet-support CpGs from the remaining columns. It covers 15 development units (three seeds × five folds), 45 panels and 2,037 target-panel tasks, including validation. All validation choices precede scoring; each unit contributes two equally weighted scoring panels.

The primary measure is **clipped beta-value MSE**, averaging eligible cohorts within each target, targets within each panel, two scoring panels within each unit, and all 15 units equally. Lower is better. The SD below is across the three seed means; it is descriptive, not a confidence interval.

{{METHOD_TABLE}}

Results apply to the prespecified candidate grids and do not establish superiority over every possible tuning of each procedure.

The fixed advancement rule requires the real graph to beat **all six controls**: strictly lower overall MSE with at least 2% relative reduction, strictly lower MSE in each seed, and strict wins in at least 12 of 15 paired units. Positive differences below mean the real graph has larger error.

{{CONTRAST_TABLE}}

All 15 paired-unit differences are retained in [paired_unit_differences.csv](paired_unit_differences.csv). [method_summary.csv](method_summary.csv) also includes descriptive unit SD and secondary measures. The sample-weighted secondary measure is still averaged equally over scoring panels and units; it is not one globally pooled MSE.

These are reused, overlapping development units. The experiment tests synthetic 10% column loss and does not establish performance under natural missingness or platform transfer. The graph procedure is **graph-local ridge regression, not a GNN**. Reconstruction performance does not establish improved chronological-age prediction, a causal biological relationship, equivalence, or impossibility. No independent-replicate confidence intervals or significance claims are made.

The original and fixed-support attempts remain incomplete and are preserved. Numerical and resource amendments retained the scientific comparison; both resource amendments and the cumulative accounting are documented separately. This report uses the complete audited comparison, never a completed-unit subset.

{{PROVENANCE}}
