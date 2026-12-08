# 2026-10-30 zr: GenAge/CellAge enrichment extension

- Author: Zhiyun Ren (zr), with Codex
- Branch: zr
- Input commit: 193ec1fc4e460224562a23627f6d9db856c40427
- Analysis settings recorded at 23:39:12 PDT from a standalone Get-Date command, before reading the new sweep results.

## Fixed scope before the sweep

The user authorized starting this task. The existing saved final models cover GCN real, rewired and no-edge arms for seeds 0, 1 and 2. results/explain/cpg_importance.csv.gz already contains 2,000 CpG scores per model/seed. Reuse those scores rather than rerun integrated gradients on CPU. This analyzes cached attributions of final fits, not LSO held-out performance or newly trained models. Original LOG.md already reports the existing top-100 result; the existing gene_enrichment.csv was read during preflight. The additional sweep is exploratory, not a new preregistered confirmatory test.

- Models: gcn, gcn_rewired, gcn_empty; no additional arms selected from results.
- Seeds: 0, 1, 2. Every model must cover the same CpGs within each seed and match the saved bundle's selected CpGs.
- Top N: 25, 50, 100, 200, 500; report every cutoff.
- Gene sets: human GenAge and CellAge, using the existing parser and gene symbols without new alias matching.
- Per-seed importance: maximum importance among a gene's selected CpGs.
- Aggregate: mean CpG importance across all three seeds, absent CpGs counted as zero; then maximum per gene. This preserves the existing explanation aggregation order.
- Universe: all genes mapped from the selected CpGs of each seed; aggregate uses the union across seeds, common across the three model arms.
- Rank ties: alphabetical gene symbol; effective top N and zero-score boundary recorded.
- Enrichment: one-sided hypergeometric, with observed/expected enrichment. BH adjustment over all 120 model x scope x N x gene-set tests together; comparisons and seed scopes are dependent, so q-values are descriptive and not evidence that one arm beats another.
- Stability: all three seed-pair Jaccards per arm/cutoff, plus cross-arm Jaccards per scope/cutoff. Native selected-gene universes are retained; stability reflects feature selection as well as ranking.
- Outputs: new results/explain_zr_enrichment/ and figures/fig_enrichment_zr.{png,svg}; refusal on collisions. New entrypoint src/explain_enrichment_zr.py has --out-tag; original src/explain.py and results/explain/ remain unchanged to satisfy zr-path preference.
- Original attribution-generation command, IG sample count and exact source checkpoint hash were not recorded in the cached tables; matching CpG sets cannot prove checkpoint identity. Record cached-score and current-checkpoint hashes, and disclose this provenance limitation.

## Completed analysis and verification (23:41 onward)

- src/explain_enrichment_zr.py: new safe entrypoint with --out-tag, fixed three-arm/three-seed scope, explicit universes, top-N sweep, global 120-test BH family, native-universe seed/cross-arm stability, and provenance guards. Original src/explain.py unchanged.
- results/explain_zr_enrichment/: enrichment_zr.csv (120 rows), seed_summary_zr.csv, gene_rankings_zr.csv.gz, seed_overlap_zr.csv (45 rows), arm_overlap_zr.csv (60 rows), manifest_zr.json and verification_zr.json.
- figures/fig_enrichment_zr_enrichment.png and .svg: two aggregate enrichment panels and a seed-overlap panel. Shading is min-max over seed pairs, not a CI. PNG visually inspected.
- reports/enrichment_zr/summary_zr.md: scope, methods, complete top-100 check, limitations, figure and reproduction instructions. Old index/audit metadata preserved byte-for-byte in the same report folder before explicitly extending the current index to cover the new result folder.
- tests/test_explain_enrichment_zr.py: eight synthetic tests passed (1.27 s), including an exact combinatorial hypergeometric tail, known BH values, deterministic ties, correct aggregation order and collision guards.

Exact run (CS224W_DATA set only in this command session to the user's existing shared Data path; MPLCONFIGDIR under TEMP/zr_enrichment_mpl):
`py -3.11 -B src/explain_enrichment_zr.py --out-tag _zr_enrichment`

Independent checks used exact math.comb upper tails, not scipy, for every one of the 120 rows; all expected counts and fold enrichments match. Explicit sorted-suffix BH checks and every 45 seed/60 arm overlap also match. Six aggregate top-100 checks reproduce original outputs, including hit genes. Original explanation artifacts' hashes are unchanged.

Results: for final-fit GCN real/rewired/no-edge arms, seeds 0-2, all five top-N cutoffs and both sets, minimum raw enrichment p = 0.0937666223 and all q = 1.000. No enrichment detected under this analysis; no claim of equivalence, model superiority or biological absence. Aggregate top-100 universe is 2,904 mapped genes (32 GenAge, 99 CellAge). Top-100 seed-pair mean +/- sample SD Jaccard: real 0.163 +/- 0.031, rewired 0.118 +/- 0.023, no edges 0.152 +/- 0.010, from seed_overlap_zr.csv. These are dependent pair summaries, not confidence intervals or predictive metrics.

No new training, LSO test evaluation, integrated-gradient recomputation, closed-file read, shared-Drive write, original experiment overwrite, remote push or publication. Team review and the cached-attribution provenance limitation remain outstanding. Full CI will be run after the new result directory is committed so Git-tree coverage checks see the folder.

## Final checks

Full no-data CI subset: 322 passed, 42 deselected, 2 warnings, 8 subtests passed in 273.90 seconds (4m33s), exit 0. Warnings were the known torch.jit.script deprecation and non-writable NumPy tensor warning in the existing memmap test. The test data path was a new empty TEMP/zr_enrichment_ci_* folder, not the shared Data folder.

A committed-byte check caught Windows CSV line-ending normalization. The new writer and task text artifacts now use LF; no scientific value changed. The index source hash was refreshed, and the manifest retains both the original generation-script hash and the final writer hash with a post-run note. After that change, the focused enrichment/index suite passed 18 tests and 8 subtests in 1.75 seconds. The full suite completed successfully with the corrected index present. Future Linux checkout bytes now match the audited CSV hash.

Results-index validation: 61 directories, 19 root CSVs, 271 citations and 104 source hashes; all checks passed. The report's relative links and implementation hash also passed. Local implementation/results commit: 8807361; a follow-up commit records the portability fix and these checks. No push.
