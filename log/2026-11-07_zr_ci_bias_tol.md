# 2026-11-07 zr: CI golden bias tolerance

- Author: Zhiyun Ren (zr)
- Agent: Claude (Cowork), Opus 5.5
- Branch: zr
- Commits: this commit (local only, not pushed yet)
- Time: 22:48-23:20 PST (from `date`)

## What changed

- CI runs #29 (no env override), #30 (`ATEN_CPU_CAPABILITY: default`) and #31
  (`MKL_CBWR: COMPATIBLE`) fail the same single check:
  `test_current_code_matches_the_golden_fixture[main_pilot]`, array
  `main_pilot/metrics_by_study.csv/bias` (#29: 1 failed, 503 passed). Neither env setting
  fixes that check. `MKL_CBWR: COMPATIBLE` stays in `.github/workflows/tests.yml` anyway: it
  fixes a different failure, `fold_plain`, on AVX2 machines (see Checks). The MKL
  investigation is in `log/2026-11-07_zr_mkl_ci.md`.
- Cause: on a machine other than the fixture's, every float array is compared with
  rtol 1e-3, atol 1e-4. Predictions (up to ~92 years) may then move by ~0.09 years each,
  but `bias` (median of pred - age per study) has golden values as small as 0.057, so it
  gets only ~1.6e-4. The bias check is far tighter than the predictions it comes from.
- Fix in `tests/golden_c0.py` `check_run`: on other machines only, the signed-error columns
  of the `metrics_*` tables (`bias`, `mean_error`, `bias_mean`) get absolute
  tolerance ATOL + RTOL * max |pred| of the run (0.0916 years for main_pilot). A median or
  mean of pred - age cannot move more than the largest prediction does. The bitwise check on
  the fixture's machine, the fixture itself and all other tolerances are unchanged.

## Checks

- With torch stubbed (comparison code only): every run's fixture still matches itself; a
  5e-3 shift of the study bias now passes; a 0.5 shift of it and a 0.05 shift of study MAE
  still fail.
- Full CI subset (`-m "not thirdparty and not needs_data and not gpu"`, empty CS224W_DATA)
  in a Linux sandbox on an Intel i9-14900F (torch cpu_capability AVX2; Python 3.10.12,
  torch 2.14.1 CUDA wheel run on CPU, numpy 2.2.6, scipy 1.15.3, matplotlib 3.10.9; pandas,
  scikit-learn, lightgbm, torch-geometric, pytest as pinned):
  - this commit without `MKL_CBWR`: 1 failed (`fold_plain`, array
    `fold_plain/lso_s1_f3/pred/pred`), 503 passed, 1 skipped, 42 deselected;
  - this commit with `MKL_CBWR=COMPATIBLE`: 504 passed, 1 skipped, 42 deselected.
- That sandbox does not reproduce the CI `main_pilot` bias failure (the old `golden_c0.py`
  also passes all 8 golden tests there with MKL), so only a CI run can confirm the bias fix.
