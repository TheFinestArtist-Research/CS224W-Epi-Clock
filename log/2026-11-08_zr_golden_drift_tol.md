# 2026-11-08 zr: golden test signed-error tolerance from the run's own drift

- Author: Zhiyun Ren (zr)
- Agent: Claude (Cowork), then Claude Code; Opus 5.5
- Branch: zr
- Commits: `e1234a1` (the new rule, on top of `1c100d9`; pushed, CI passed), then the drift
  report commit (local only, not pushed yet)
- Time: about 00:30 PST (Cowork, from the handoff note) and 21:10-21:30 PST (Claude Code, from
  `date`)

## What changed

- `tests/golden_c0.py` `check_run`: replaces the signed-error tolerance of `1c100d9` (see
  `log/2026-11-07_zr_ci_bias_tol.md`). That rule gave `bias`, `mean_error` and `bias_mean` in the
  `/metrics_` tables atol = ATOL + RTOL * max |golden pred| = 1e-4 + 1e-3 * 91.525 = 0.0916 years
  for main_pilot. That is 160% of the smallest stored study bias (0.057) and 211% of the smallest
  pooled bias (0.043): too loose.
- New rule, on machines other than the fixture's only: `drift` = the largest |current - golden|
  over the run's `pred` and `age` arrays (same shape only), and
  `signed_atol = ATOL + max(drift)`. Signed errors are compared with
  `np.allclose(a, b, RTOL, signed_atol)`. If a run has no `pred`/`age` arrays, `signed_atol` is
  `None` and the normal tolerance applies. The bitwise check on the fixture's machine, the fixture
  and all other tolerances are unchanged. The comment above `SIGNED_ERRORS` now says this.
- Why it holds: `train_gnn.summarize` computes every metric from the `pred` table that is saved
  as `predictions.csv.gz` (read back with `float_precision="round_trip"`). A median or mean of
  pred - age therefore moves by at most max |delta pred| + max |delta age| of the same run. We use
  the max, not max/sqrt(n): the drift is shared across a model's predictions (measured in the
  sandbox: study-bias drift / prediction drift = 0.83-0.91).
- Limit of the rule: it bounds the bias by the run's own prediction drift, not by a fixed number.
  A change that moves predictions within their own allowance (rtol 1e-3, atol 1e-4) may move the
  bias by the same amount and still pass. A bias change beyond the prediction change fails.

## Checks

- Linux sandbox (Cowork; Intel i9-14900F, torch cpu_capability AVX2, Python 3.10.12, torch 2.14.1
  CUDA wheel on CPU, `MKL_CBWR=COMPATIBLE`):
  - Actual main_pilot drift against the fixture: max |delta pred| 2.5e-5, so signed_atol 1.25e-4.
    Worst case 0.32% of the smallest study bias and 0.39% of the smallest pooled bias (versus
    160% and 211% under `1c100d9`).
  - Injected changes on the real run: bias +5e-5 passes; +1e-3, +1e-2 and +5e-2 fail. With
    predictions moved by half their own allowance (max 0.0458), a bias shift of the same size or
    less passes, and a bias shift 2e-4 beyond it fails.
  - Full suite: all 8 golden tests passed, but the run as a whole was invalid (the sandbox disk
    filled; 41 errors and 3 failures, all OSError or write errors in unrelated tests).
- Windows, Zhiyun's PC (Intel i9-14900F, torch 2.14.1+cpu, cpu_capability AVX2, Python 3.11.9,
  numpy 2.4.6, scipy 1.17.1, pandas 2.3.3, scikit-learn 1.7.2), `MKL_CBWR=COMPATIBLE`, empty
  `CS224W_DATA`, 2026-11-08 about 21:13-21:20 PST:
  `py -3.11 -m pytest -m "not thirdparty and not needs_data and not gpu" -q -p no:cacheprovider -rA`:
  2 failed, 502 passed, 1 skipped (`test_push_rotations.py:364`), 42 deselected, 8 subtests
  passed, in 387 s. All 8 golden tests passed. The 2 failures are
  `test_results_index_zr.py::test_zr_snapshot_validates` and
  `::test_zr_tampered_numeric_citation_fails`: `src/build_results_index_zr.py` calls `rg`, which
  is not installed on this PC (`FileNotFoundError: [WinError 2]`). CI installs ripgrep
  (`.github/workflows/tests.yml`, step "Install ripgrep"), so these two do not depend on this
  change and are expected to pass there.
- GitHub's actual drift is still unknown: its logs show only pass or fail. We know only that it is
  above 1e-4 + 0.1% * |b| for some study bias (runs #29-#31 failed) and below 0.0917 (`1c100d9`
  passed, run #32).

## Continued (2026-11-08, about 22:00-22:40 PST, Claude Code)

- Zhiyun pushed `e1234a1` to `origin/zr` and reports that GitHub CI passed on it. The golden test
  printed nothing on a pass, so GitHub's actual drift is still unknown.
- Added a drift report (printed, never asserted):
  - `tests/golden_c0.py`: new `report_drift` and `DRIFT_REPORT`; `check_run` takes
    `report=False`. With `report=True`, on machines other than the fixture's, each run gets one
    line (max |change| of pred/age, signed-error atol), and each signed-error column gets: max
    change in years, max change as % of the stored value, and the allowed change at the smallest
    stored |value| in years and %.
  - `tests/test_golden_c0.py`: only the real comparison
    (`test_current_code_matches_the_golden_fixture`) passes `report=True`, not the tests of the
    comparison itself.
  - `tests/conftest.py`: `pytest_terminal_summary` prints `DRIFT_REPORT` in its own section. CI
    runs `pytest -q` without `-rA` (`.github/workflows/tests.yml`), which hides the output of
    passing tests, so the report goes to the terminal summary instead. The workflow is unchanged.
- Golden tests, Windows, Zhiyun's PC (same machine and versions as above), `MKL_CBWR=COMPATIBLE`,
  `py -3.11 -m pytest tests/test_golden_c0.py -m "not thirdparty and not needs_data and not gpu" -q`:
  8 passed. Reported drift (years):
  - max |change| of pred/age: fold_plain 1.35e-3, fold_feats 2.75e-5, fold_qnorm 7.51e-6,
    main_pilot 2.25e-5, main_final 1.25e-5 (only main_pilot has signed-error columns);
  - main_pilot signed_atol 1.23e-4. Largest signed-error change 2.0e-5 (`metrics_by_study.csv/bias`,
    0.89 of the prediction drift). Allowed change at the smallest stored value: study bias 0.0575
    -> 0.31%; pooled bias 0.0435 -> 0.38%; `metrics_pooled.csv/mean_error` 0.0218 -> 0.66%;
    by platform 0.31%, by cell type 0.16%, by age group 0.13%.
- Full CI subset, same PC and command as above (without `-rA`): 2 failed, 502 passed, 1 skipped,
  42 deselected, 8 subtests passed, in 383 s. The 2 failures are the same two
  `test_results_index_zr.py` tests (no `rg` on this PC). The drift section is printed.

## Next steps

- Push, then read the "golden_c0 signed-error drift" section of the GitHub Actions log for
  GitHub's real drift.
- The OneDrive conflict copies `tests/golden_c0-MSI.py` and `log/2026-11-07_zr_mkl_ci-MSI.md` are
  untracked and left alone. The stale branch `zr-stale-09bfafc` and `zr-MSI` (= `1c100d9`) are
  kept.
