# zr: GenAge/CellAge enrichment of cached final-fit GCN attributions

## Scope and result

This is an exploratory extension of saved ComputAgeBench final-fit explanations, not a new training run or an LSO performance analysis. All three fitted seeds (0, 1, 2) are included for GCN real, degree-preserving rewired and no-edge arms. Existing top-100 results were already known; the new top-N sweep must not be described as preregistered.

Across the complete 120-test family (three arms, three individual seeds plus one aggregate, five top-N cutoffs, two gene sets), the minimum raw one-sided p-value is 0.093767 and every BH-adjusted value is 1.000. There is no detected enrichment in these tested rankings. This does not establish absence of aging biology, equivalence between graph arms, or causal gene importance. Enrichment p-values do not directly test whether one model is better than another.

## Method

The fixed cutoffs are 25, 50, 100, 200 and 500 genes. Per seed, gene importance is the maximum importance over its selected CpGs. For the aggregate, sum CpG importance across seeds and divide by three, counting missing CpGs as zero, then take the gene maximum. Averaging genes first would be a different analysis. Ties use gene-symbol alphabetical order.

The universe for each seed is every gene mapped to that seed's selected CpGs, common across arms. The aggregate universe is the union across seeds. GenAge/CellAge symbols are matched exactly using the existing parser; no extra alias resolution was introduced. Each row records universe size, target genes in that universe, requested and effective N, observed and expected hits, boundary score, p and global BH adjustment. Hypergeometric upper tails condition on these universes; top-N cutoffs, seeds and arms are dependent. Treat the adjusted values as exploratory summaries, not confirmatory guarantees under arbitrary dependence.

## Aggregate top-100 check

The aggregate universe contains 2,904 mapped genes, including 32 GenAge and 99 CellAge genes. Expected hits among 100 genes are 1.102 and 3.409 respectively. Each number below is from the three-seed aggregate final-fit ranking; the final column is the raw one-sided enrichment p-value. These are not predictive MAEs or held-out gene-validation scores.

| Arm | Gene set | Hits / 100 | Expected hits | Raw p |
|---|---|---:|---:|---:|
| gcn | genage | 0 | 1.102 | 1.000000 |
| gcn | cellage | 1 | 3.409 | 0.970700 |
| gcn_rewired | genage | 2 | 1.102 | 0.302439 |
| gcn_rewired | cellage | 2 | 3.409 | 0.863503 |
| gcn_empty | genage | 3 | 1.102 | 0.095710 |
| gcn_empty | cellage | 0 | 3.409 | 1.000000 |

Source: [complete enrichment sweep](../../results/explain_zr_enrichment/enrichment_zr.csv). All six aggregate top-100 hit counts, universes, expected counts, p-values and hit-gene sets reproduce the original [top-100 output](../../results/explain/gene_enrichment.csv); original files were not changed.

## Across-seed overlap

Jaccard compares the top-gene sets for every seed pair. At N=100, mean +/- sample SD over the three dependent seed pairs is:

| Arm | Mean Jaccard | SD over seed pairs | Min | Max |
|---|---:|---:|---:|---:|
| gcn | 0.163 | 0.031 | 0.136 | 0.198 |
| gcn_empty | 0.152 | 0.010 | 0.143 | 0.163 |
| gcn_rewired | 0.118 | 0.023 | 0.099 | 0.143 |

These are descriptive pair summaries, not independent replications or confidence intervals. Seed-specific feature selection changes the eligible gene sets, so overlap reflects both screening and attribution ranking. It is not an isolated estimate of training randomness. See [all 45 seed comparisons](../../results/explain_zr_enrichment/seed_overlap_zr.csv) and [all 60 cross-arm comparisons](../../results/explain_zr_enrichment/arm_overlap_zr.csv). Per-seed enrichment mean/SD is recorded in [seed summaries](../../results/explain_zr_enrichment/seed_summary_zr.csv).

## Figure

![Enrichment sweep and seed stability](../../figures/fig_enrichment_zr_enrichment.png)

Left and middle: observed/expected GenAge and CellAge hits for aggregate gene rankings, using the shared aggregate universe. The dotted line is expected enrichment of one; curves are descriptive, with no pairwise superiority test. Right: mean top-N Jaccard over the three seed pairs for each arm; shading spans the minimum and maximum, not a confidence interval. All cutoffs and arms are shown. Editable [SVG](../../figures/fig_enrichment_zr_enrichment.svg).

## Provenance and limits

The analysis reuses results/explain/cpg_importance.csv.gz. It does not rerun integrated gradients. The original generation command, sample count and exact checkpoint hash are absent from that cache; the documentation describes integrated gradients over training samples with a zero standardized baseline, but this task cannot independently recover its exact settings. Current saved checkpoints contain the expected models and matching selected CpG sets in every seed; that does not prove they generated the cached scores. The manifest records both current checkpoint hashes and cached-score hashes so the distinction is visible.

These are explanations of final fitted models, not aggregated held-out-fold explanations of P1/P2/P7. Results cover GCN only, without ER or other architectures. Feature annotation and curated gene-set coverage constrain the analysis. A failure to detect enrichment does not invalidate a predictive model or show absence of aging-related signal. No additional cutoff, gene-set version, seed, model, alias map or importance estimator was selected after reading this sweep.

## Files and reproduction

Run from the repository root with CS224W_DATA set to the existing shared Data folder:

```powershell
py -3.11 -B src/explain_enrichment_zr.py --out-tag _zr_enrichment
```

The command refuses existing destinations. To reproduce into new outputs use another tag, for example _zr_enrichment_rebuild. Inputs are read-only; all new outputs contain zr. The existing src/explain.py remains unchanged. Frozen settings and the exact session command are in [the zr log](../../log/2026-10-30_zr_enrichment.md). [Manifest](../../results/explain_zr_enrichment/manifest_zr.json) and [independent verification](../../results/explain_zr_enrichment/verification_zr.json) record the inputs and checks.

The results index was extended to cover the new folder. Its previous metadata snapshot is preserved byte-for-byte beside this report as index_before_enrichment_zr.md, catalog_before_enrichment_zr.json and verification_before_enrichment_zr.json. No existing experiment output was overwritten. Team review remains pending.
