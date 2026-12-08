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

## Continued (2026-11-11, about 21:30-21:40 PST): ElasticNet + mlp_S average, exploratory

- Read Anna's branch `ac/enet-support` (commit `70dc496`, not merged): `src/enet_support_ac.py`
  and `results/enet_support_ac/` (run at `98c8983`, seeds 0-2, 5 folds = 15 units). Its
  predictions file holds every arm's predictions on "scoring rows": cohort group 1 of the
  outer-training rows (held-out cohorts inside the training studies). Outer-test rows are never
  loaded there. The ElasticNet arm `enet` is `train_gnn`'s in-run ElasticNet on the k = 2000
  screened CpGs; `mlp_S` is the P1 MLP on ElasticNet's non-zero CpGs (451 on average).
- Reproduced their summary from the predictions file: `enet` pooled 3.2615 / cohort-mean 3.7702,
  `mlp_S` 3.3297 / 3.7132 (same as their `summary.csv`). So `mlp_S` beats `enet` on the
  cohort-mean scale but not on the pooled scale.
- New numbers (computed in this session from that file, nothing rerun; exploratory, no protocol
  rule applies). Scoring rows, 15 units, mean over units:

  | Arm | Pooled MAE | Cohort-mean MAE |
  |---|---|---|
  | `enet` | 3.262 | 3.770 |
  | `mlp_S` | 3.330 | 3.713 |
  | 0.5 `enet` + 0.5 `mlp_S` (fixed, no tuning) | 3.077 | 3.545 |
  | weight from the other 14 units (grid 0-1, step 0.1; chose 0.5 or 0.6) | 3.096 | 3.565 |

  Fixed 50/50 average minus each arm, per unit (positive = average better; t interval over 15
  units): pooled vs `enet` +0.185 [+0.046, +0.325], 12/15 units; pooled vs `mlp_S` +0.253
  [+0.092, +0.414], 13/15; cohort-mean vs `enet` +0.225 [+0.093, +0.357], 13/15; cohort-mean vs
  `mlp_S` +0.168 [+0.016, +0.320], 10/15.
- Limits: the 15 units are not independent (the 3 seeds re-split the same cohorts), so these
  intervals are too narrow. Scoring rows are not the outer test folds. The gains are under the
  0.35-year bar that P3-P5 use. A real test needs a protocol entry first: weight chosen on
  validation rows, outer test fold scored once.

## Continued (2026-11-11, about 21:50-22:10 PST): CI failure and results-index rebuild

- Zhiyun pushed `2a3022f`. GitHub Actions run #37 (run 43163173037) failed: 3 failed, 507
  passed, 1 skipped.
  - `test_results_index_zr.py::test_zr_all_tracked_directories_are_covered_once` and
    `::test_zr_snapshot_validates`: caused by `a7fc37e`, which added
    `results/laplacian_check_zr_s012/` without rebuilding the zr results index. My earlier local
    run (508 passed) was made before that commit, and the `rg`-based index tests were failing
    locally only for lack of `rg`, which hid this.
  - `test_relage_lso.py::test_main_stops_and_logs_when_the_file_order_hook_is_off`: "DID NOT
    RAISE RuntimeError". Not from these commits (the test and `third_party/` are unchanged since
    run #34 passed); its captured output shows the unhooked file order matched the requested one
    on that runner. Cause not verified (the run notes an `ubuntu-latest` migration to Ubuntu 26).
    It passes on Zhiyun's PC. Leonardo's test: not edited; to report to him.
- Fix:
  - Installed ripgrep 15.2.0 on Zhiyun's PC (`winget install BurntSushi.ripgrep.MSVC`).
  - `src/build_results_index_zr.py`: new rule for `laplacian_check_zr*` folders (exploratory
    diagnostic, validation rows only; headline = record count of `val_mae.csv`, no MAE).
  - Moved the untracked `results/laplacian_check_zr_smoke_s0f0/` out of the repo (to the session
    scratchpad), so the local inventory matches CI's checkout.
  - Deleted and rebuilt `results/INDEX_zr.md`, `results/index_audit_zr/catalog_zr.json` and
    `verification_zr.json` (snapshot commit `193ec1f` -> `2a3022f`). Compared with the old
    snapshot: 1 folder added, 0 entries changed, 2 sources added (`config.json`, `val_mae.csv`
    of the new folder), 0 hashes changed, 1 claim added (record count 75), root tables equal.
  - Found during the check: `src/laplacian_check_zr.py` wrote `config.json` with CRLF on
    Windows, so the working copy hashed differently from the committed (LF) file. The script now
    writes `\n`; the working copy was converted to LF (content unchanged in git) before the final
    rebuild. The catalog hash now equals the committed file's.
- Checks (Zhiyun's PC, `rg` on PATH, `MKL_CBWR=COMPATIBLE`, empty `CS224W_DATA`):
  `tests/test_results_index_zr.py tests/test_laplacian_check_zr.py`: 16 passed. Full CI subset:
  510 passed, 1 skipped, 42 deselected, 8 subtests passed, in 262 s (no failures).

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

Second draft entry, for the ElasticNet + `mlp_S` average (written 2026-11-11 about 21:45 PST,
before any code or outer-test run exists; for Leonardo and Anna to approve or change):

> **Ensemble test (zr; proposed 2026-11-11).** Does a fixed average of ElasticNet and an MLP on
> ElasticNet's CpGs beat ElasticNet under LSO?
>
> - What had been seen: only the exploratory numbers in `log/2026-11-11_zr_laplacian_check.md`
>   ("Continued" section), computed from `results/enet_support_ac/` on branch `ac/enet-support`:
>   predictions on scoring rows (held-out cohorts inside the training studies) of seeds 0-2. The
>   same cohorts are outer-test cohorts in other folds, but no outer-test prediction of these
>   arms has been made or seen. The 0.5 weight was picked after seeing those scoring-row numbers
>   (the weight chosen there was 0.5 or 0.6).
> - Data, folds, CpGs: as sections 1-2. Seeds 0-9 (`lso_s0` to `lso_s9`), LSO only. Inner-train
>   and validation rows as `train_gnn.run_fold` (group 0 of 6 = validation).
> - Arms, all on the same rows:
>   - `enet`: `train_gnn`'s in-run ElasticNet on the k = 2,000 screened CpGs (section 3), the
>     ElasticNet version for every comparison here.
>   - `mlp_S`: the P1 `MLPClock` (section 3 settings) on S, the CpGs with non-zero `enet`
>     weights in that fold, epoch chosen on validation rows (as `src/enet_support_ac.py`).
>   - `ens`: 0.5 x `enet` + 0.5 x `mlp_S`, on the transformed-age scale, then mapped back to
>     years. The weight is fixed at 0.5 now; it is not tuned.
> - Primary test: `ens` vs `enet` with the section 4 statistic: d_sc = MAE_sc(`enet`) -
>   MAE_sc(`ens`) per (seed, cohort) cell, mean over cells, two-way cluster-robust SE (50 (seed,
>   fold) units, 44 cohorts), t with 43 df (`analyze_controls.py --cohort`). One comparison, so
>   no Holm correction.
> - Reading: **the average helps** if p < 0.05 and mean d > 0; **it hurts** if p < 0.05 and mean
>   d < 0; **no useful difference** if neither holds and the 90% CI of mean d lies inside +-0.3
>   years; otherwise **inconclusive**. Checked in that order, as in section 4.
> - Secondary, reported, not used to decide: `ens` vs `mlp_S` and `mlp_S` vs `enet` (same
>   statistic); pooled MAE (mean and SD over 10 seeds); the weight chosen on validation rows from
>   the grid 0, 0.1, ..., 1 instead of 0.5; the same test without GSE147740.
> - Each outer test fold is scored once, with the models chosen on validation rows. No
>   per-epoch test metric is computed, printed or saved.
> - Code: does not exist yet. It must reuse `train_gnn.prepare_fold` and `fit_one` (as
>   `enet_support_ac.py` does), write `results/ensemble_zr<tag>/` in the `train_gnn`
>   predictions format, and be reviewed before the run. Runs on CPU (no GNN).
