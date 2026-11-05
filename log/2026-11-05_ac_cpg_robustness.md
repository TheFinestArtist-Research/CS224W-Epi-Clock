# 2026-11-05 ac: are ElasticNet's CpGs more stable across studies?

- Author: Anna Chukaeva (ac)
- Agent: Cursor, Claude Opus 5.5
- Branch: ac/enet-support (local, not pushed)
- Commits: the commit that adds this file, `src/cpg_robustness_ac.py` and
  results/cpg_robustness_ac/
- Time: 11:38-12:17 PST (from `date`)

## What changed
- `src/cpg_robustness_ac.py` (new): per-CpG study-stability scores on the fitting rows of each
  unit of `enet_support_ac.py`, and comparisons between S (non-zero ElasticNet weights), the other
  screened CpGs, and T (the |S| CpGs with the largest |r| with age).

## Checks
- Synthetic data (8 studies): a CpG with study offsets gets study_share 0.79, a CpG whose slope
  flips sign between studies gets slope_i2 1.00 and sign_agree 0.5, a clean CpG about 0 on both.
- Every unit reproduces the S of results/enet_support_ac (same |S| in all 15 units).
- The contrasts below were recomputed from `per_cpg.csv.gz` with separate code.

## Runs
- results/cpg_robustness_ac: commit of this log (script committed with it),
  `python -u src/cpg_robustness_ac.py --seeds 0 1 2 --out-tag _ac`, run by ac on anna-vm (CPU),
  2026-11-05 11:41-12:16 PST, 36.1 min.

## Results
Exploratory and descriptive. ComputAgeBench, the 15 units of results/enet_support_ac (fold seeds
0-2 x 5 folds), fitting rows only (cohort groups 2-5 of the outer-training rows), 2,000 screened
CpGs per unit. Scores are defined in the script's docstring. "n/15" counts units.

- Published probe reliability (Zhang ICC) does not differ: median 0.752 in S and in the other
  screened CpGs (S higher in 7/15); S-T vs T-S: 6/15.
- S against the other screened CpGs: less variance from study offsets (study_share median 0.35 vs
  0.42; lower in 15/15) and an age slope that holds more within studies (within_vs_pooled 0.84 vs
  0.77; higher in 13/15). Beyond |r| (logistic regression), study_share predicts selection with a
  negative coefficient in 14/15 units and within_vs_pooled with a positive one in 13/15.
- S against T, on the CpGs where the two sets differ (S-T vs T-S, 294 CpGs each on average):
  - within_vs_pooled slightly higher in S-T (+0.04; 10/15);
  - study_share higher in S-T (+0.03; 12/15), the opposite of a stability explanation;
  - slope_i2 lower and sign_agree lower in S-T (14/15 and 15/15), but S-T has a much weaker
    single-CpG age signal (|r| lower by 0.10 in 15/15), and both scores depend on signal strength,
    so these two do not separate stability from strength.
- Reading: ElasticNet does lean toward study-stable CpGs compared with the rest of the screen, but
  these scores do not explain why an MLP on S did better than an MLP on T (results/enet_support_ac).
  The clearest S-vs-T difference is that ElasticNet swaps many top-|r| CpGs for weaker ones,
  which fits a preference for CpGs that add information the others do not have (less
  redundancy), not for more stable ones. Not tested yet.

## Next steps
- Measure redundancy directly: mean pairwise |r| among the CpGs of S and of T on the fitting
  rows. If S is much less redundant, a co-methylation graph (which links correlated CpGs) encodes
  exactly what ElasticNet avoids.

## Protocol notes
- No outer-test rows were loaded or scored, and no closed file was opened, listed or searched.

## Continued (14:52-15:07 PST): redundancy of the kept set

- `src/cpg_redundancy_ac.py` (new): within-set correlation, effective number of independent
  signals (participation ratio of the set's correlation matrix, as a share of its size), and the
  P1 co-methylation graph (|r| >= 0.45, at most 10 partners) restricted to each set. Synthetic
  check: 10 near-copies of one signal give mean |r| 0.96 and 0.11 of 10 independent signals; 10
  independent columns give 0.04 and 0.98.
- Run: results/cpg_redundancy_ac, commit of this section,
  `python -u src/cpg_redundancy_ac.py --seeds 0 --out-tag _ac`, ac on anna-vm (CPU),
  2026-11-05 14:54-15:07 PST, 13.0 min. Fold seed 0 only (5 units), fitting rows only.
- Results (mean over the 5 units; S = non-zero ElasticNet weights, T = the |S| top-|r| CpGs,
  R = |S| random screened CpGs):

  | Set | Mean pairwise abs r | Independent signals (share of set) | Graph neighbors inside set | No neighbor inside set |
  |---|---|---|---|---|
  | S | 0.34 | 0.018 | 3.9 | 14% |
  | T | 0.43 | 0.012 | 9.6 | 1% |
  | R | 0.41 | 0.013 | 4.3 | 7% |

  - S has the lowest mean |r| in 5/5 units (below T and below R) and the most independent
    signals in 5/5. On the CpGs where S and T differ: mean |r| 0.35 (S-T) vs 0.47 (T-S), 5/5.
  - In the co-methylation graph, T's CpGs have almost 10 neighbors inside T (the cap is 10);
    S's have 3.9 (fewer than T in 5/5, fewer than R in 3/5), and 14% of S has no neighbor in S.
  - The top-|r| CpGs that ElasticNet dropped are well covered by kept ones: median largest |r|
    with a kept CpG 0.81, and 54% at |r| >= 0.8.
- Reading: the kept set is the least redundant of the three, as an L1 penalty is expected to make
  it. The P1 graph is densest exactly among the redundant top-|r| CpGs, so its edges mostly link
  CpGs that carry the same information. This fits, but does not prove, the idea that the P1 graph
  gives a GCN little new information. One fold seed only.
