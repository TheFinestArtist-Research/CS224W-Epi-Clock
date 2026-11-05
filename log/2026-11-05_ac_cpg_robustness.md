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
