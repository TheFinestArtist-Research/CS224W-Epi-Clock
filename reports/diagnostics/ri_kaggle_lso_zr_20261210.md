# RI Kaggle comparison (zr, exploratory): RI candidates vs the published GNN clocks

Run and reading: 2026-12-10, zr's agent. Rules: `reports/plan/plan_ri_vs_published_gnn_zr_20261210.md`
section 12. That section was committed in 0da6956 before any RI model was fitted on the Kaggle
data, and the reading script was committed in fbe7159 before the full run. Outputs:
`results/ri_kaggle_lso_zr/` (predictions, fits, config; `analysis/` tables).

## Scope

- **Data and rows:** the Kaggle GraphAge blood data on exactly P6's rows. Seed-0 LSO outer folds
  (5 folds, 37 test studies, 3707 test samples), the same rows as the GraphAge, RelAge-GNN and
  graphage-seq LSO runs (P3-P5) and as the P8 substitute.
- **Candidates (non-graph):**
  - C1 = RI16 HuberMLP.
  - C2 = RI18F raw-year Huber (delta 3) PLE-TabM.
  - Blend = 0.5 C1 + 0.5 C2 (secondary).

  Each is a 3-replica, 5-rotation ensemble. Every rotation fits its own preprocessing (top 2000
  CpGs, scaling, in-run ElasticNet support of about 150 CpGs) on 4 of P6's 5 study groups of the
  outer-training studies, and chooses its learning rate and epochs on the fifth group. Nothing
  is chosen on the test fold.
- **Comparators (existing single runs, not rerun):**
  - P6 ElasticNet (all 20,318 CpGs).
  - GraphAge, RelAge-GNN and graphage-seq: real-graph arms, original P3-P5 analysis tables.
  - Descriptive: the P8 substitute's in-run ElasticNet, GCN and Graph-EN, each averaged over
    its 3 seeds per study.
- **Statistics:** the P8 substitute's code (`src/analyze_p8_kaggle_lk.py`).
  - d per study = MAE(reference) − MAE(candidate), so positive means the candidate is better.
  - The SE is clustered by outer fold (df 4).
  - pooled_gap = pooled MAE(reference) − pooled MAE(candidate).
- **Run:** 300 fits on zr's RTX 4070, all finished. The replay of all 25 rotations reloaded every
  best-epoch model and reproduced each selection and prediction exactly (maximum difference 0).
  The test MAE was read once, after the replay.

## Pooled test MAE (years)

| Model | Pooled MAE | Study-macro MAE | Replica clocks, pooled (mean ± SD, n = 3) |
|---|---:|---:|---:|
| Blend (C1 + C2) | 4.577 | 5.142 | |
| C2 raw-year Huber PLE-TabM | 4.646 | 5.170 | 4.666 ± 0.066 |
| C1 HuberMLP | 4.653 | 5.229 | 4.770 ± 0.065 |
| P8 substitute Graph-EN (3-seed mean) | 5.012 | 5.583 | |
| P8 substitute in-run ElasticNet (2000 CpGs) | 5.085 | 5.569 | |
| P6 ElasticNet (20,318 CpGs) | 5.396 | 5.765 | |
| graphage-seq | 5.753 | 6.552 | |
| RelAge-GNN | 6.136 | 6.571 | |
| GraphAge | 6.201 | 5.807 | |
| P8 substitute GCN (3-seed mean) | 8.929 | 9.709 | |

## Primary family (8 pairs, Holm)

d is the mean over the 37 studies of the per-study MAE difference (years); the gap is in pooled
MAE (years).

| Candidate | Reference | d | 95% CI | Holm p | Pooled gap | Studies better | Family pass | Unadjusted P3-P5 reading |
|---|---|---:|---|---:|---:|---:|---|---|
| C1 | P6 ElasticNet | 0.535 | −1.046 to 2.116 | 0.890 | 0.743 | 24/37 | no | no clear difference |
| C1 | GraphAge | 0.577 | −1.572 to 2.726 | 0.890 | 1.548 | 26/37 | no | no clear difference |
| C1 | RelAge-GNN | 1.342 | 0.248 to 2.435 | 0.190 | 1.483 | 27/37 | no | candidate better |
| C1 | graphage-seq | 1.323 | −0.056 to 2.701 | 0.292 | 1.100 | 26/37 | no | no clear difference |
| C2 | P6 ElasticNet | 0.595 | −0.549 to 1.739 | 0.890 | 0.751 | 24/37 | no | no clear difference |
| C2 | GraphAge | 0.637 | −0.810 to 2.084 | 0.890 | 1.555 | 24/37 | no | no clear difference |
| C2 | RelAge-GNN | 1.401 | 0.014 to 2.789 | 0.292 | 1.491 | 27/37 | no | candidate better |
| C2 | graphage-seq | 1.382 | 0.390 to 2.374 | 0.144 | 1.107 | 27/37 | no | candidate better |

## Reading

- **Registered family rule:** no pair passes. With Holm over 8 pairs and 4 degrees of freedom,
  the smallest adjusted p is 0.144.
- **Unadjusted P3-P5 rule:**
  - C1 is better than RelAge-GNN.
  - C2 is better than RelAge-GNN and graphage-seq.
  - Every other family pair is "no clear difference". This includes both candidates against P6
    ElasticNet and against GraphAge, although their pooled MAE is 0.74-0.75 and about 1.55
    years lower. The study-level differences vary too much across the 5 folds.
- **Secondary, descriptive:**
  - The blend reads "better" than RelAge-GNN and graphage-seq.
  - C1 vs C2: no clear difference (pooled gap −0.007 years).
  - Against the P8 substitute's in-run ElasticNet and Graph-EN, both candidates have 0.36-0.44
    years lower pooled MAE, but the CIs include 0, so "no clear difference".
  - Both candidates are better than the P8 substitute's GCN.
- "No clear difference" means we could not tell. It is not equivalence.

## What this does and does not show

- On these Kaggle LSO rows, two non-graph neural recipes from the RI studies have the lowest
  pooled MAE of every model run so far, below the three published GNN clocks and both named
  ElasticNet versions. Under the registered family rule, none of these differences is
  established.
- The candidates use no graph, so this says nothing about whether graphs help. It only compares
  these recipes with the published clocks as they ran in P3-P5.
- **Exposure:**
  - The candidates were chosen after the internal ComputAgeBench RI results were known.
  - The P3-P6 Kaggle aggregates were also known.
  - The run is the candidates' first contact with the Kaggle data, but not a prospective
    confirmation.
  - The 369 ComputAgeBench training samples that are also in the Kaggle data did not enter the
    Kaggle training rows. They are in the internal results that guided the choice.
- **Limits:**
  - One fold set; comparators are single runs.
  - C1's rotation 0 uses the RI16 learning-rate grid, as do its other rotations. In the
    internal RI16 run, rotation 0 reused an RI05 parent.
  - Leonardo has not yet reviewed the registration.
- **Deviation:** a bug in the reading script (replica index read from the unfiltered table) made
  the first scoring call stop before any metric was computed. It was fixed and rerun; no rule
  changed.

## Checks

- Recomputed without the repo code from `predictions.csv.gz`:
  - Pooled and study-macro MAE of C1, C2 and the blend.
  - The Horvath inverse (maximum difference 2.5e-6 years, float storage).
  - The blend (3e-7).
  - C2 vs graphage-seq: d = 1.382, 27/37 studies.

  All match the tables. The comparator pooled MAEs match the P3-P6 values listed in protocol
  section 8 (5.40, 6.20, 6.14, 5.75).
- No closed file was opened. Only the permitted `analysis/metrics_by_study.csv` tables of P3-P5
  were read.
