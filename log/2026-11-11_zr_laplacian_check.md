# 2026-11-11 zr: go/no-go check for neighbour-difference (Laplacian) features

- Author: Zhiyun Ren (zr)
- Agent: Claude Code, Opus 5.5
- Branch: zr
- Commits: this commit (local only, not pushed yet)
- Time: about 19:30-20:40 PST (end from `date`)

## Why

A teammate's analysis (branch `ac/enet-support`, not read in this session) reports that 65-73% of
the variance of co-methylation neighbour averages is between-study offset. Idea: pass
differences `d_i = x_i - mean(neighbours of i)` instead of averages, which should cancel an offset
shared by neighbouring CpGs. This script checks that cheaply before any GNN run. It also covers
the "within-study edges" idea: the same graph rule on values centred inside each cohort.

## What changed

- New `src/laplacian_check_zr.py`. Per outer LSO fold (ComputAgeBench, `outer_folds.csv`), from
  the rows outside that fold only:
  - inner-train and validation rows as in `train_gnn.run_fold` (whole cohorts, `make_folds(...,
    6, seed=2000 + 1000 * seed + fold)`);
  - k = 2000 CpGs, imputation and scaling as in `train_gnn.prepare_fold`;
  - four graphs: `comethyl` (|r| >= 0.45, 10 partners, as in the pilot), `rewired`
    (degree-preserving), `within` (same rule after centring inside each inner-train cohort),
    `within_rewired`;
  - batch share: per feature, eta squared by cohort on inner-train rows, for x, the neighbour
    means and the differences (median and quartiles over features; isolated nodes left out);
  - age signal: ElasticNet (l1_ratio 0.5, alpha by 5-fold cohort-grouped CV on inner-train rows)
    on x and on x plus each graph's differences, MAE in years on the validation rows.
  - It never reads, scores or prints the outer test fold. Outputs:
    `results/laplacian_check_zr<tag>/batch_share.csv`, `val_mae.csv`, `config.json`.
- New `tests/test_laplacian_check_zr.py` (6 tests, toy data, no data folder): eta squared against
  a hand value; neighbour means on a path graph; the difference removes an offset shared by two
  connected CpGs (mean keeps > 0.8 of it, difference < 0.1); within-cohort centring; the outer
  test fold is never read (test rows set to inf and ages to NaN give identical outputs); an
  existing output folder stops the run.

## Checks

- `py -3.11 -m pytest tests/test_laplacian_check_zr.py -q`: 6 passed.
- Full CI subset on Zhiyun's PC (Windows, Python 3.11.9, `MKL_CBWR=COMPATIBLE`, empty
  `CS224W_DATA`): 2 failed, 508 passed, 1 skipped, 42 deselected, 8 subtests passed, in 270 s.
  The 2 failures are the two `test_results_index_zr.py` tests that need `rg`, which this PC does
  not have (CI installs it).

## Runs

- None on real data: the Data folder is not on this machine. Not run on the GPU machine either.

## Next steps

- Leonardo: OK the protocol entry below (or change it) before anyone reads the results.
- Then run on a machine with the data, for example
  `python src/laplacian_check_zr.py --out-tag _seed0 --seeds 0` (then seeds 1 and 2). Runtime is
  not measured yet: 25 ElasticNetCV fits (5 folds x 5 feature sets) on up to 4,000 columns.

## Protocol notes

Draft entry for `reports/plan/protocol_p1.md` section 8, for Leonardo to approve or change
(not added to the protocol):

> Neighbour-difference check (zr, `src/laplacian_check_zr.py`). Diagnostic on validation rows
> inside the training studies of ComputAgeBench LSO folds; no test fold is read or scored.
> Seeds 0, 1, 2; all 5 outer folds; k = 2000, |r| >= 0.45, 10 partners. Fixed before any run:
> GO for a GNN with difference messages if both hold: (a) the median batch share of `diff` on
> `comethyl` is at most 0.40 in at least 4 of 5 folds for every seed, and (b) the validation MAE
> of `x+diff_comethyl` is lower than both `x` and `x+diff_rewired`, averaged over the 15
> seed-fold cells, and MAE(`x+diff_rewired`) - MAE(`x+diff_comethyl`) > 0 in at least 10 of the
> 15 cells. The same rule applies to `within` against `within_rewired`. Otherwise NO-GO, reported
> as "no clear gain" for this diagnostic only. Nothing seen yet: no run on real data.
