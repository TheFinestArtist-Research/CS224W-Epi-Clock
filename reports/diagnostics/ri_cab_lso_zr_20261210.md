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

Run and reading: 2026-12-10, zr's agent. Scored once at 11:36 PST. Outputs:
- `results/ri_cab_lso_zr/`: `predictions.csv.gz` (ensemble rows only; the file with every clock is
  `Data/team/zr/ri_cab_lso_zr_20261210/`, with a manifest), `config.json`, `replay_audit.json`, and
  `analysis/{metrics,paired,cohort_mae}.csv` and `en_seed2_check.json`.
- `results/elasticnet_zr_s2_9/`: the comparator's seeds 2-9.

### Scope

- **Data and folds:** ComputAgeBench, 7418 samples, 44 cohorts. The frozen LSO outer folds are
  `lso_s0`-`lso_s9` (10 fold seeds x 5 folds = 50 units).
- **Models (non-graph):**
  - C2 = RI18F raw-year Huber PLE-TabM.
  - C1 = RI16 HuberMLP.
  - Blend = 0.5 C1 + 0.5 C2.

  Each model is a 3-replica, 5-rotation ensemble. Each rotation fits its own preprocessing on
  four of five cohort groups of the outer-training cohorts. It chooses the learning rate and
  epochs on the fifth group. Nothing is chosen on the test fold.
- **Primary comparator:** the main ElasticNet (`src/baseline_elasticnet.py`, top 10k CpGs).
  - Seeds 0-2 come from `results/elasticnet`; seeds 3-9 are the new run.
  - The new run used `--x-device cpu` (commit 6be2008). It copies the same values to the GPU.
  - Seed-2 rerun check: pooled MAE 3.2268 existing vs 3.2267 rerun, a difference of 0.00009
    years (allowed: 0.01). It passed, so the reading uses seeds 0-9.
- **Descriptive comparators:** the P1 in-run ElasticNet and MLP (`results/gnn_pilot_p1`).
  These are a different ElasticNet version.
- **Statistics:** as registered (plan section 6), on the cohort-mean scale.
  - d = MAE(reference) − MAE(model) per (seed, cohort).
  - Two-way cluster-robust SE (50 units, 44 cohorts), df 43.
  - Rule: the model is better if the 95% CI is above 0 and the pooled gap is over 0.35 years.

### Run checks

- All 250 rotations finished: 3000 fits, in 6 shards between 02:18 and 11:32 PST.
- The shards were paused once with the STOP file (03:27-04:30), so the ElasticNet run could use
  the GPU. They resumed from their checkpoints.
- Replay: all 250 rotations were replayed from the saved members, and they matched the saved test
  predictions exactly (max |difference| 0). The test MAE was read only after that.

### Result

Pooled MAE in years, mean (SD) over the 10 fold seeds:

| Model | Pooled MAE | Cohort-mean MAE |
|---|---:|---:|
| Blend C1+C2 | 2.922 (0.036) | 3.440 |
| C1 HuberMLP | 2.952 (0.030) | 3.502 |
| C2 PLE-TabM | 3.005 (0.033) | 3.483 |
| Main ElasticNet | 3.104 (0.057) | 3.685 |
| P1 in-run ElasticNet | 3.353 (0.120) | 3.945 |
| P1 in-run MLP | 4.158 (0.404) | 4.577 |

The main ElasticNet's pooled MAE is 3.164 over seeds 0-2 and 3.078 over seeds 3-9. So the
seed-0-2 value of 3.164 used in the plan is a little above its 10-seed mean.

Paired tests, cohort-mean scale (d > 0 means the model is better):

| Row | Model vs reference | d | 95% CI | p | Pooled gap | Cohorts won | Reading |
|---|---|---:|---|---:|---:|---:|---|
| **Primary** | C2 vs main ElasticNet, seeds 0-9 | 0.202 | 0.007 to 0.397 | 0.043 | 0.099 | 28/44 | **no clear difference** |
| Sensitivity | same, without GSE147740 | 0.201 | 0.001 to 0.401 | 0.049 | 0.099 | 27/43 | no clear difference |
| Sensitivity | same, seeds 0-2 only | 0.202 | 0.020 to 0.384 | 0.032 | 0.135 | 30/44 | no clear difference |
| Secondary | C1 vs main ElasticNet | 0.183 | 0.098 to 0.267 | <0.001 | 0.152 | 35/44 | no clear difference |
| Secondary | Blend vs main ElasticNet | 0.245 | 0.118 to 0.372 | <0.001 | 0.182 | 34/44 | no clear difference |
| Secondary | C2 vs P1 in-run ElasticNet | 0.462 | 0.243 to 0.680 | <0.001 | 0.348 | 36/44 | no clear difference |
| Secondary | C1 vs P1 in-run ElasticNet | 0.443 | 0.331 to 0.554 | <0.001 | 0.401 | 40/44 | C better |
| Secondary | C2 vs P1 in-run MLP | 1.094 | 0.866 to 1.322 | <0.001 | 1.153 | 41/44 | C better |
| Secondary | C1 vs P1 in-run MLP | 1.075 | 0.883 to 1.267 | <0.001 | 1.206 | 42/44 | C better |

For the primary row, the 90% CI is 0.039 to 0.364. It is not inside ±0.3 years, so this is not
an equivalence result either. The sign-flip test over units gives p < 0.001.

### Reading

**Primary: no clear difference** between C2 and the main ElasticNet, under the registered rule.

- The 95% CI of d is above 0, but only just (lower end 0.007; 0.001 without GSE147740).
- The pooled gap is 0.10 years, well below the 0.35-year threshold.
- So C2's lower error is statistically detectable on these folds, but the gain is about 0.1 years
  of pooled MAE. That is smaller than the 0.35-year size the rule asks for.

**Secondary (descriptive; not part of the primary reading):**

- C1 and the blend also have CIs above 0 against the main ElasticNet, with pooled gaps of 0.15 and
  0.18 years. Both are below the threshold.
- Against the P1 in-run ElasticNet (a weaker ElasticNet version, 3.353), C1 passes both parts of
  the rule (gap 0.40). C2 misses the threshold by 0.002 (gap 0.348).
- Against the P1 MLP, both candidates are better by more than 1 year.

**Scope:** non-graph RI models (C1, C2, their blend), one ensemble of 3 replicas per fold seed,
10 fold seeds, ComputAgeBench LSO, main ElasticNet (top 10k CpGs) as the reference. These are
zr's exploratory registrations, and Leonardo has not yet reviewed them.

**Check.** An independent script, using no repo code, recomputed:
- the pooled MAE of every model;
- the seed-2 check;
- the primary row, the without-GSE147740 row, and the C1 and blend rows (d, SE, df, 95% CI, p,
  pooled gap).

Every value matches the registered reading script. It uses the Cameron-Gelbach-Miller two-way
cluster formula.
