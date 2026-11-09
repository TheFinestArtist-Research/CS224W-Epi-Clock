# 2026-11-07 ac: diagnosis of the graph-versus-ElasticNet gap

- Requested by: Anna Chukaeva (ac)
- Agent: Codex, with three independent read-only audits
- Surrounding commit: 803b7d9; existing untracked AC results/code included in the review
- Time checked with `date`: 18:36, 18:38 and 18:42 PST
- No commit or push made in this session.

## Work

- Added `reports/analysis/ac_graph_gap_2026-11-07/review.md`: evidence, competing explanations,
  limitations, and proposed discriminating experiments. No existing training/model source changed.
- Audited original P1–P7, the local complete AC P1 replication, and the November inner-data
  support, robustness, redundancy, residual-graph, within/between and subtraction analyses.
- Read the protocol and amendments before interpreting results. Used only permitted
  published-model aggregate analysis tables. No closed per-epoch logs or restricted Data
  directories were opened.

## Findings

- Original P1 and the AC replication both show a large matched 2,000-CpG ElasticNet advantage.
  Pooled MAE over ten fold seeds: original EN 3.353 ± 0.120 vs GCN 4.416 ± 0.349;
  AC EN 3.354 ± 0.120 vs GCN 4.562 ± 0.619.
- Original P1 graph-control equivalence is run-specific. The AC ten-seed replication is
  inconclusive under the same ±0.3-year cohort-mean equivalence criterion. Its first three
  seeds exactly match the `_ac_p1_s012` folder, so these are not independent replications.
- November 6 GCN support restriction closes 89.9% of the observed inner cohort-MAE gap to EN,
  descriptively. MLP on S still has lower mean error. This does not isolate feature identity
  from changed capacity/topology for the GCN; its size-matched subset controls are absent.
- Existing EN+GCN residual training was already tested, so the report does not propose it as new.

## New descriptive check

- Rebuilt P1 graphs using existing recorded CpG selections and only the five seed-0 fitting
  subsets of `enet_support_ac`. No model trained or scored; no held-out methylation rows loaded.
- Initial computation ran inline with `.venv/bin/python` on anna-vm CPU, with temporary output
  `/tmp/dbds_graph_audit_signs.json`. Reproducible command at 18:42 PST:

  `.venv/bin/python reports/analysis/ac_graph_gap_2026-11-07/audit_edge_signs.py > reports/analysis/ac_graph_gap_2026-11-07/edge_sign_audit.json`

- Edge counts match the existing residual-graph diagnostic: 16,905; 18,367; 17,723; 18,825; 17,471.
  Negative-edge fractions: 2.473%, 0.599%, 1.253%, 0.244%, 2.169%; mean 1.348%.
  Thus discarded signs are a limitation but have weak support as the leading explanation.
- Default 2,000-CpG parameter counts: GCN 132,273; MLP 530,770.

## Scope

- Analysis and documentation only. No protocol edits, training jobs, external messages, or changes
  to existing data/results. No primary comparison was redefined. The source review did not
  identify an obvious implementation error explaining the full pattern.
