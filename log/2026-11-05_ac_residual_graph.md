# 2026-11-05 ac: does an age-residual graph differ from the P1 co-methylation graph?

- Author: Anna Chukaeva (ac)
- Agent: Cursor, Claude Opus 5.5
- Branch: ac/enet-support (local, not pushed)
- Commits: the commit that adds this file, `src/residual_graph_ac.py` and
  results/residual_graph_ac/
- Time: 22:45-23:05 PST (from `date`)

## Question
The P1 graph links CpGs whose beta values correlate. Idea: remove each CpG's linear age trend
first, so the graph links CpGs that deviate from their age trend together (shared study shifts,
cell mix). Such a graph could let a model subtract a shift instead of averaging it in. Cheap
check before building any model: is that graph different from the P1 graph?

## What changed
- `src/residual_graph_ac.py` (new): on the fitting rows of each unit of `enet_support_ac.py`,
  builds the P1 graph (|r| >= 0.45, at most 10 partners) and the same graph on age residuals
  (each standardized CpG minus its least-squares fit on Horvath-transformed age, one pooled slope),
  plus top-10-partner versions without a threshold, and compares them.

## Checks
- Synthetic data: residuals have zero dot product with centered age; `edge_set` counts each
  undirected edge once.
- Fold 0 recomputed with numpy (own correlation and top-10 code, not `CorrelationGraph`):
  same edge counts (16,905 and 16,016), Jaccard 0.713, 85.5% of residual edges in P1. Residuals
  have |corr| with age below 1e-14.

## Runs
- results/residual_graph_ac: commit of this log (script committed with it),
  `python -u src/residual_graph_ac.py --seeds 0 --out-tag _ac`, run by ac on anna-vm (CPU),
  2026-11-05 22:49-23:02 PST, 12.0 min.

## Results
Exploratory and descriptive. ComputAgeBench, fold seed 0, 5 units, fitting rows only (cohort
groups 2-5 of the outer-training rows), 2,000 screened CpGs per unit. Means over the 5 units.

| Graph | Edges | Jaccard vs P1 | Share of edges also in P1 | Study co-movement | Strong-weak share |
|---|---|---|---|---|---|
| P1 (raw betas) | 17,858 | 1 | 1 | 0.911 | 0.403 |
| Age residuals | 17,141 | 0.707 | 0.845 | 0.925 | 0.457 |
| Random pairs | | | | 0.547 | 0.503 |

The top-10 versions without a threshold give the same picture (Jaccard 0.710).

- The residual graph is mostly the P1 graph: about 85% of its edges are P1 edges (range 81-87%
  over units).
- Why: age explains little of each screened CpG's variance on these rows (fold 0: median r^2
  0.107, 90th percentile 0.181). Most of what makes two CpGs correlate is already non-age
  variation, so removing age changes few edges.
- P1 edges already join CpGs whose study means move together (0.911 vs 0.547 for random pairs).
  So the P1 graph is already mostly a "shared-deviation" graph, not mainly a "shared age signal"
  graph. That corrects the reading of the 2026-11-05 robustness log, where P1's clustering
  around T was read as redundant age signal.
- The residual graph links a strong-age CpG to a weak-age one a little more often (0.457 vs
  0.403), but the change is small.

Reading: under this test, an age-residual graph adds little that P1 does not have. If GNNs fail to
use shared deviations here, the reason is not that P1 lacks those edges.

## Not done
- No model trained on the residual graph. Only fold seed 0.
- Nothing pushed.
