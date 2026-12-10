# Draft: does a non-graph neural clock beat ElasticNet under ComputAgeBench LSO?

**Status: registered 2026-12-10 02:12 PST, before any fit.** Zhiyun approved running it on
2026-12-10 ("直接开始分析", start the analysis now). It runs as a zr exploratory study without
waiting for Leonardo's review; Leonardo is told at the same time. This plan changes nothing in
`protocol_p1.md`. If Leonardo later asks for other rules, both readings are reported. Drafted
01:58 PST by zr's agent; after the draft, only the model-seed formula in section 4 was corrected
(the first version gave overlapping seeds).

## 1. Question and why a new run

The RI studies and the RI Kaggle comparison (`reports/diagnostics/ri_kaggle_lso_zr_20261210.md`)
found non-graph neural clocks with lower error than ElasticNet. Neither run settled it:

- On Kaggle, C2 vs P6 ElasticNet had a pooled gap of 0.75 years, but the 95% CI of the
  per-study difference was −0.55 to 1.74. The fold-clustered SE had only 4 degrees of freedom
  (5 outer folds).
- The RI results on ComputAgeBench came from internal scoring groups inside the outer-training
  folds, with no formal test and several candidates.

Question: under ComputAgeBench LSO, the project's main protocol, does one fixed non-graph neural
clock have a lower cohort-level error than the project's main ElasticNet?

This design is more precise for three reasons:

- 44 cohorts instead of 37 studies.
- 10 fold seeds instead of 1, so 50 (seed, fold) units instead of 5.
- The two-way cluster-robust test of protocol section 4, with 43 degrees of freedom instead of 4.

It also has one primary pair, so no Holm correction weakens it.

## 2. Exposure (what has been seen)

- All RI results on ComputAgeBench. They used the outer-training rows of fold seeds 0-2 only and
  never scored an outer test fold. But every ComputAgeBench sample lies in some outer-training
  fold, so the candidate choice used the same samples this test scores. This run is a new
  evaluation of the same data, not new data.
- The RI Kaggle comparison: all results.
- The published ComputAgeBench LSO aggregates, among them `results/elasticnet/metrics_summary.csv`
  (main ElasticNet, pooled LSO MAE 3.164 years, seeds 0-2) and
  `results/gnn_pilot_p1/metrics_summary.csv` (in-run ElasticNet 3.353, MLP 4.158; seeds 0-9).
  The stronger one, the main ElasticNet, is the primary comparator.

## 3. Candidate (one, fixed now)

**Primary: C2, raw-year Huber PLE-TabM** (RI18F `year_huber3`). The recipe is unchanged from
the RI Kaggle comparison (plan_ri_vs_published_gnn_zr_20261210.md section 12, items 4, 6, 7):

- 5 rotations of validation cohort groups.
- In each rotation: top 2000 CpGs, scaling and in-run ElasticNet support, all fitted on that
  rotation's fitting rows.
- Learning rates {1e-3, 3e-4}, 3 replicas, up to 500 epochs, patience 40.
- Learning rate and epoch chosen on validation cohort-mean MAE.
- The mean over the 5 rotations, in transformed age.

C2 is chosen over the blend for two reasons. It is one model, not two. And on Kaggle its CIs
against the comparators were the narrowest of the candidates.

**Secondary, descriptive:** C1 HuberMLP (same recipe as on Kaggle) and the blend 0.5 C1 + 0.5 C2.

## 4. Rows and rotations

- Outer folds: `results/splits/outer_folds.csv`, columns `lso_s0` to `lso_s9` (10 seeds x 5
  folds = 50 units; 44 cohorts; each cohort is in the test fold once per seed).
- Inside each unit: the outer-training cohorts are split into 5 cohort groups with
  `splits.make_folds("lso", cohorts, donors, 5, seed=4000 + 1000 * seed + fold)`. Merged
  cohorts stay whole, so no donor crosses groups. Rotation r uses group r for validation and
  the other 4 for fitting.
- The outer test fold is predicted once per rotation, after its fits, and never enters any
  choice.
- Model seeds: 100000 + 10 * (5 * (5 * seed + fold) + r) + replica for C2, and 200000 + the same
  for C1. Each (unit, rotation, replica) has its own seed, 750 per candidate, and no seed is shared
  between the candidates. As in the Kaggle run, the two learning rates share a seed.

## 5. Comparators

- **Primary: the main ElasticNet** (`src/baseline_elasticnet.py`, top 10,000 CpGs, l1 ratio
  0.5, inner 5-fold CV).
  - Seeds 0-2: the existing `results/elasticnet/predictions.csv.gz`.
  - Seeds 3-9: a new run with the same script and defaults,
    `--protocols lso --seeds 2 3 4 5 6 7 8 9 --out-tag _zr_s2_9`.
  - Seed 2 is rerun only as a check: its pooled LSO MAE must match the existing run within
    0.01 years. If it does not, the reading uses seeds 0-2 only and says why.
- **Descriptive:** the P1 in-run ElasticNet and MLP (`results/gnn_pilot_p1`, seeds 0-9), and
  the main ElasticNet averaged with C2 (fixed 0.5 weight).

## 6. Reading rule (fixed before the run)

Scale: cohort-mean MAE, as protocol section 4.

- d_sc = MAE_sc(main ElasticNet) − MAE_sc(C2) for seed s and cohort c. Positive = C2 better.
- Statistic: mean d over all (seed, cohort) cells, with the two-way cluster-robust SE
  (clusters: the 50 units and the 44 cohorts; `analyze_controls.cohort_stats`) and t with 43
  df.
- Gap: pooled MAE(main ElasticNet) − pooled MAE(C2), averaged over the 10 seeds.
- **C2 better** if the 95% CI is above 0 and the gap is over 0.35 years.
- **C2 worse** if the 95% CI is below 0 and the gap is under −0.35 years.
- **No clear difference** otherwise. It is not equivalence.
- Also reported, not deciding:
  - The 90% CI against ±0.3 years.
  - The sign-flip test over units and the number of cohorts won.
  - The same test without GSE147740, as a sensitivity analysis.
  - The seeds 0-2 only result.
  - Pooled MAE per seed, mean and SD.
  - The secondary models.
- Power: protocol section 4 projects an SE of about 0.2 years for 10 seeds of two GCN fits. If
  that holds here, the 95% CI half-width is about 0.4 years, so a true gain of about 0.5 years
  or more would likely be detected. A smaller gain would likely read "no clear difference".

## 7. Second piece of evidence (optional, if time allows)

Kaggle leave-one-study-out (37 folds, so 37 independent units): C2 vs the in-run ElasticNet of
the same runner, on the same 2000 CpGs, same rule, SE clustered by study (df 36). This needs no
published-model runs. It is labeled as secondary and is the same data as the RI Kaggle
comparison.

## 8. Compute and checkpoints

Estimate (to be confirmed in a sealed smoke run of one unit and one rotation):

- C2 and C1: 50 units x 5 rotations x 12 fits = 3000 fits, at 2-5 s each, plus preprocessing of
  about 0.5-1 min per rotation on the 180k-CpG matrix. That is about 3-5 hours on zr's RTX 4070.
- ElasticNet seeds 2-9: about 1.5-2.5 hours on the GPU.

Both run under one supervisor. Each fit checkpoints every epoch, each rotation publishes its
selection atomically, and a STOP file ends the run at the next epoch boundary. A replay of all
250 rotations must pass before the test MAE is read once.

## 9. Steps

1. Zhiyun approves this text. Register it: a dated status line here, committed before any fit.
2. Extend `scripts/ri_kaggle_lso_zr.py` with a ComputAgeBench mode, or add a sibling script,
   with tests (rows, rotations, seeds).
3. Commit the reading script before the full run.
4. Smoke run (sealed, time and memory only), then the full run with the ElasticNet run.
5. Replay, export, score once, independent recompute, report, CI, push, and promote main.

## 10. What we will not do

- Change the candidate, comparator, rule or seeds after seeing any result.
- Drop cohorts from the primary analysis.
- Read any outer-test number before the replay passes.
