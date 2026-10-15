# Analysis protocol, fixed before the runs (P0)

Written 2026-10-15 at about 02:40 PDT (commit 0c7cd0e), before any P1 run started. It fixes the settings and the tests for
P1 (GCN graph controls with 10 seeds) and the rules that later steps (P2-P6 in
`plan_real_question.md`) reuse. The settings are the defaults proposed to Leonardo on 2026-10-14;
he has not reviewed them yet. Any change goes in section 8 with its date and reason. A change
made after P1 results exist is reported as a change, and the result under the original rule is
reported too.

## 1. Data and input

- ComputAgeBench training set as in the pilot: 7,418 samples, 46 studies, 44 cohorts (studies that
  share people are merged: GSE116378+GSE77445, GSE125105+GSE128235). The cohort is the LSO unit.
- Raw beta values on the common-CpG matrix. Quantile normalization stays a secondary analysis,
  because it was chosen after seeing LSO test folds (LOG.md, session 5).
- Per outer fold, using inner-train rows only: top 2,000 CpGs by |Pearson r| with transformed age
  among CpGs with at most 10% missing values; imputation and standardization; graphs.

## 2. Folds

- Outer folds: `results/splits/outer_folds.csv`, columns `lso_s0` to `lso_s9`. Seeds 0-2 are the
  pilot's folds. Seeds 3-9 were added with `src/extend_folds.py`, which uses the same rule
  (`splits.make_folds`) and first checks that it reproduces seeds 0-2 exactly.
- Inner validation: 1/6 of the outer-training cohorts (`train_gnn.run_fold`), as in the pilot.
- Every model sees the same outer folds, inner-train rows, validation rows and CpGs.

## 3. Models and settings (P1)

All settings are the `train_gnn.py` defaults that the pilot used. Nothing is tuned for P1 beyond
what each model tunes on validation rows inside the fold.

| Model | Graph | Chosen on validation rows |
|---|---|---|
| ElasticNet (`enet`) | none | alpha (40-value path, l1_ratio 0.5) |
| LightGBM (`lgbm`) | none | boosting round (up to 3,000) |
| MLP (`mlp`) | none | epoch |
| Graph-EN (`genet`, `genet_rewired`) | co-methylation; rewired | graph-penalty strength and alpha |
| GCN (`gcn`) | co-methylation: \|r\| >= 0.45 on inner-train rows, 10 strongest partners per CpG | epoch |
| GCN controls (`gcn_rewired`, `gcn_er`, `gcn_empty`) | degree-preserving rewiring; Erdos-Renyi with the same edge count; no edges | epoch |

- Neural models: hidden 32, 2 layers, dropout 0.2, AdamW lr 1e-3, weight decay 1e-4, batch 128,
  up to 150 epochs, patience 20, gradient clipping 1.0. The epoch with the lowest validation MAE is
  kept (the untrained state counts as a candidate). No refit on validation rows.
- Pairing: the four GCN arms share the model seed (initial weights and batch order), so they
  differ only in the edges. Control graphs are drawn again for each seed and fold.
- Seeds 0-9. LSO only. The random-split protocol and the LSO - random gap keep the pilot's
  3 seeds.
- GPU kernels are not deterministic, so a rerun can differ slightly. We report the run as it is.

## 4. Primary test: does the co-methylation graph help the GCN?

For each cohort c (44) and model m, MAE_c(m) is the mean absolute error on that cohort's samples
when it is in the test fold, averaged over the 10 seeds. For each control k in {rewired, ER,
empty}:

- d_c = MAE_c(GCN on control k) - MAE_c(GCN on the real graph). Positive means the real graph
  helps.
- Test: two-sided Wilcoxon signed-rank test over the 44 cohorts. The three p-values are corrected
  with Holm's method.
- Also reported: mean d with a t-based 95% CI and a cohort-bootstrap 95% CI (10,000 resamples),
  the number of cohorts where the real graph wins, and the sample-weighted mean d.

Reading the result:

- **The graph helps** only if all three corrected p-values are below 0.05 and all three mean
  differences are positive.
- **No useful graph effect** if, for all three controls, the 90% CI of mean d lies inside
  +-0.3 years (equivalence, TOST at 0.05). 0.3 years is about the refit noise of one GCN run.
- **The graph hurts** if all three corrected p-values are below 0.05 and all three mean
  differences are negative.
- Otherwise **inconclusive**. The three per-control results are reported either way.

Sensitivity analyses (reported, not used to decide): the same test without GSE147740 (43 cohorts;
it dominates the LSO error); the sample-weighted mean instead of the cohort mean; per-fold pairs
as in the pilot (`analyze_controls.py`).

## 5. Secondary comparisons (descriptive, no multiplicity claim)

- GCN (real graph) vs ElasticNet, MLP and LightGBM; MLP vs ElasticNet; Graph-EN vs ElasticNet and
  vs `genet_rewired`. Same cohort-level statistics as section 4.
- Pooled sample-level MAE, median absolute error, bias and Pearson r: mean and SD over the 10 seeds.
- Per-study table and age-group, platform and cell-type subsets (`train_gnn.summarize`).

## 6. Rules for later steps

- **P2 and P7 (other GNNs):** 3 seeds (0-2), the same four graph arms, the same test as section 4.
  With 3 seeds these tests have low power, and we will say so.
- **P3-P5 (published code on the Kaggle data, leave-study-out):** one run per arm. The epoch is
  chosen on validation rows only, with patience 20 and a cap of 100 epochs, the same for every arm.
  The authors' rule (validation improves and test MAE < 5.5) is not used. Outer folds: the seed-0
  LSO folds that ElasticNet and LightGBM used (`results/graphage_split/predictions_cv.csv.gz`,
  protocol `lso`, seed 0; 688-782 samples per fold). Results are reported per study. With one run per arm, only differences far above the refit noise count.
- **Baselines for P3-P5 (P6):** fitted on the same inner-train rows and chosen on the same
  validation rows as the published model.

## 7. What we will not do

- Choose k, the threshold, the degree cap, hyperparameters or normalization by looking at test
  folds.
- Drop studies or cohorts from the primary analysis.
- Add seeds to P1 after seeing the result. If more seeds are run later, both results are reported.

## 8. Changes

- 2026-10-15 02:45 PDT, while P1 was running but before any P1 result was read: added the "graph hurts" outcome to section 4. The
  first version had no outcome for a significantly worse real graph. This came up when the new
  cohort-level code (`analyze_controls.py --cohort`) was tested on the pilot runs, whose results
  were already known (`results/paired_controls_cohort_pilot.csv`; 3 seeds, unpaired initial
  weights; the pilot's seeds 0-2 use the same outer folds as P1's seeds 0-2).
