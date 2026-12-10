# RI confirmation runs (zr, exploratory): ComputAgeBench LSO and Kaggle leave-one-study-out

Rules: `reports/plan/plan_ri_confirm_cab_zr_20261210.md`. It was registered at 14db76a
(2026-12-10 02:12 PST), before any fit. Runner code: `scripts/ri_cab_lso_zr.py` (be6b581) and
`scripts/ri_kaggle_loso_zr.py` (4c517f3). Reading code: `scripts/analyze_ri_cab_lso_zr.py` (b821636)
and `ri_kaggle_loso_zr.py --read` (4c517f3). All of this code was committed before the full runs.
These are zr's exploratory registrations. They do not change `protocol_p1.md`, and Leonardo has
not yet reviewed them.

## 1. Kaggle leave-one-study-out (plan section 7, secondary)

Run and reading: 2026-12-10, zr's agent. Outputs: `results/ri_kaggle_loso_zr/`
(`predictions.csv.gz`, `reading.json`, `replay_audit.json`).

### Scope

- **Data:** the Kaggle GraphAge blood data on exactly P6's rows (3707 samples, 37 studies). Each
  study is the test fold once (37 folds).
- **Model:** C2, the RI18F raw-year Huber (delta 3) PLE-TabM, with no graph. It is an ensemble of 3
  replicas over 5 rotations. Each rotation fits its own preprocessing on four fifths of the
  training studies: the top 2000 CpGs, scaling, and the in-run ElasticNet support. It chooses
  the learning rate and epochs on the remaining fifth. Nothing is chosen on the test study.
- **Comparator:** the in-run ElasticNet of the same runner, on the same rows and CpGs, averaged
  over the 5 rotations. This is not P6's ElasticNet, and it is not the main ComputAgeBench
  ElasticNet.
- **Statistics:**
  - d per study = MAE(in-run ElasticNet) − MAE(C2), so a positive d means C2 is better.
  - The mean is taken over the 37 studies, with SE = SD/√37 and df 36.
  - Rule: C2 is better if the 95% CI is above 0 and the pooled gap is over 0.35 years.

### Run checks

- All 185 rotations finished.
- **Crash:** the run crashed once, at 04:22 PST, with a CUDA illegal-memory-access error. This
  happened while the ElasticNet run was being restarted on the same GPU. The retry loop resumed
  the run from its checkpoints.
- **Replay:** a replay of all 185 rotations from the saved members matched the saved test
  predictions exactly (max |difference| 0). The test MAE was read only after that.

### Result

| Model | Pooled MAE (years) |
|---|---:|
| C2 (RI18F PLE-TabM) | 4.632 |
| In-run ElasticNet | 4.972 |

- **d (study-mean scale):** 0.325 years.
  - SE 0.272.
  - 95% CI −0.227 to 0.877.
  - p = 0.24.
- **Studies where C2 has the lower MAE:** 23 of 37.
- **Pooled gap:** 0.340 years.

Reading: **no clear difference**. The CI includes 0, and the pooled gap is below 0.35 years.

**Check.** I recomputed the pooled MAEs, d, SE, CI, p and the count of 23 of 37 from
`predictions.csv.gz` without the repo code, and every value matches. Each study is exactly
one fold.

**How this fits with the 5-fold Kaggle LSO comparison** (`ri_kaggle_lso_zr_20261210.md`): there,
C2's pooled MAE was 4.646, against 5.085 for the P8 substitute's in-run ElasticNet. That is a
different ElasticNet, on different folds. Here, with 37 test units instead of 5 folds, the
point estimate still favors C2, but the CI includes 0. This is one model, one ensemble of 3
replicas and one dataset. It does not show that C2 and ElasticNet are equivalent.

## 2. ComputAgeBench LSO (plan sections 1-6, primary)

Pending: the run is still going (183 of 250 rotations at 10:26 PST). The ElasticNet seeds 2-9
comparator finished at 10:03 PST. Its test numbers have not been read.
