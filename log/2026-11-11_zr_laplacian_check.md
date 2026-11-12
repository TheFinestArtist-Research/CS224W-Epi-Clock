# 2026-11-11 zr: go/no-go check for neighbour-difference (Laplacian) features

- Author: Zhiyun Ren (zr)
- Agent: Claude Code, Opus 5.5
- Branch: zr
- Commits: `a4390c6` (script, tests, draft rule), then the results commit (local only, not
  pushed yet)
- Time: about 19:30-21:30 PST (from `date`)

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

All on Zhiyun's PC (Windows, Intel i9-14900F, CPU only, Python 3.11.9, scikit-learn 1.7.2,
`MKL_CBWR=COMPATIBLE`), with `CS224W_DATA` set to the shared Drive Data folder (streamed), run by
zr through Claude Code. The draft rule below was committed in `a4390c6` (20:37 PST) before both
runs. Leonardo has not approved it yet.

- `results/laplacian_check_zr_smoke_s0f0/` (not committed; same numbers as seed 0 fold 0 of the
  full run): commit `a4390c6`,
  `py -3.11 src/laplacian_check_zr.py --out-tag _smoke_s0f0 --seeds 0 --folds 0 --jobs 8`,
  2026-11-11 about 20:45 PST, 2.3 min.
- `results/laplacian_check_zr_s012/`: commit `a4390c6`,
  `py -3.11 src/laplacian_check_zr.py --out-tag _s012 --seeds 0 1 2 --jobs 8`,
  2026-11-11 20:51-21:27 PST, 35.6 min. The log shows 64 ElasticNet `ConvergenceWarning`s
  (`max_iter` 2000); not investigated.

## Results

ComputAgeBench, LSO folds of `outer_folds.csv` (seeds 0, 1, 2; 5 outer folds each; 15 cells),
k = 2000, |r| >= 0.45, 10 partners. Validation rows inside the training studies only; no test
fold was read or scored.

- Batch share (median over features of the between-cohort variance share, inner-train rows;
  mean over the 15 cells, [min, max]):
  - CpGs themselves: 0.562 [0.456, 0.640].
  - Co-methylation graph: neighbour mean 0.706 [0.606, 0.779]; difference 0.084 [0.061, 0.100].
  - Rewired control: mean 0.708; difference 0.443 [0.233, 0.583].
  - Within-cohort graph: mean 0.661; difference 0.151 [0.101, 0.208]. Its rewired control:
    mean 0.675; difference 0.437.
  - Independent recheck (numpy/pandas only, all rows outside outer fold 0, seed 0): CpGs 0.604,
    co-methylation mean 0.752 / difference 0.094, within-cohort mean 0.712 / difference 0.168
    (script, inner-train rows: 0.640, 0.778 / 0.086, 0.745 / 0.160).
- Validation MAE, years (ElasticNet on `x` and on `x` plus each graph's differences; mean over
  the 15 cells): `x` 3.274; `x+diff_comethyl` 3.272; `x+diff_rewired` 3.269; `x+diff_within`
  3.277; `x+diff_within_rewired` 3.287.
  - Co-methylation: MAE(rewired) - MAE(real) > 0 in 8/15 cells, mean -0.003 years (SD 0.104).
  - Within-cohort: 9/15 cells, mean +0.010 years (SD 0.083).
- Reading with the draft rule: (a) holds for both graphs (difference share <= 0.40 in 5/5 folds
  for every seed). (b) fails for both: `x+diff_comethyl` is not lower than `x+diff_rewired`
  (3.272 vs 3.269) and wins in 8/15 cells (rule: 10); `x+diff_within` is not lower than `x`
  (3.277 vs 3.274). So NO-GO under the draft rule: the differences remove most of the
  between-cohort offset, but add no clear age signal on validation rows, for this diagnostic
  (one ElasticNet, k = 2000, these graphs, 3 seeds).

## Next steps

- Leonardo: approve the draft rule (or change it, reporting this result under the draft too).
- If approved, the reading above stands: no GNN run with difference messages on these graphs.
- Open: the rewired graph's differences also lower the batch share (0.44 vs 0.56 for the CpGs),
  so part of the drop is generic averaging over 10 partners, not graph structure.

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

(Written and committed in `a4390c6` before any run. The runs above were made before Leonardo saw
it; nothing in it has been changed since.)
