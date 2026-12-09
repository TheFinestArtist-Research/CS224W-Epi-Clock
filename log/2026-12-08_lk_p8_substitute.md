# 2026-12-08 lk: P8 substitute (our P1 models on the Kaggle LSO rows of P3-P6)

- Author: Taehwan (Leonardo) Kim (lk)
- Agent: Claude Code, Claude Opus 5.5
- Branch: `lk/p8-kaggle` (from `lk/p10-results`, c996c03)
- Commits: be62b4c (rules and code, pushed before the run); the commit that adds this file
- Time: 21:42-22:45 PST (from `date`)

## Why
- Leonardo asked whether our graph models beat the published GNN clocks, then: "같은 데이터를
  써서 비교해봐줘" ("compare on the same data"). Our models had never run on the Kaggle data
  where GraphAge, RelAge-GNN and graphage-seq were tested under LSO (P3-P5).

## What changed
- `reports/plan/protocol_p1.md` section 8: entry "2026-12-08 21:45 PST, P8 substitute",
  committed and pushed (be62b4c) before any test prediction existed.
- `src/p8_kaggle_lk.py`: runs `train_gnn.fit_models` with the P1 settings on P6's exact rows.
- `src/analyze_p8_kaggle_lk.py`: the reading fixed in the entry.
- `results/p8_kaggle_lk/`: predictions (test rows only), fits, settings, config, analysis tables.

## Checks
- Before the run: a dry run on validation rows only (rows equal P6's `splits.csv`; about 100 s
  per unit) and a 2-agent review (wf_a6f52e46-f77). Its blocking finding was fixed before the
  commit: the seeds share the rows, so the reading clusters by outer fold (df 4), as P3-P5,
  not by seed-fold units as P1. Also fixed: Holm from `analyze_controls` (statsmodels is not
  installed), atomic checkpoints, a settings check on resume, more row checks.
- The analysis was run end to end on synthetic predictions first (outside `results/`).
- After the run: independent recomputation and integrity check (wf_2dabc532-190; see below).

## Runs
- `results/p8_kaggle_lk`: commit be62b4c, `python src/p8_kaggle_lk.py` from the worktree root,
  run by Claude Code for lk on Leonardo's PC (RTX 5070 Ti), 2026-12-08 22:04-22:26 PST,
  21.5 min. 15 units (seeds 0-2 x folds 0-4), all finished, exit 0.
- `python src/analyze_p8_kaggle_lk.py` after all 15 units.

## Results (pooled test MAE in years over the 3,707 Kaggle test samples, 37 studies, seed-0 LSO
## folds; our models: mean over 3 seeds; comparators: one run each, from P3-P6)

| model | pooled MAE | study-macro MAE |
|---|---|---|
| Graph-EN, co-methylation graph (ours) | 5.012 | 5.583 |
| Graph-EN, rewired graph (ours) | 5.045 | 5.570 |
| in-run ElasticNet, same 2000 CpGs (ours) | 5.085 | 5.569 |
| P6 ElasticNet (all 20,318 CpGs) | 5.396 | 5.765 |
| graphage-seq | 5.753 | 6.552 |
| RelAge-GNN | 6.136 | 6.571 |
| GraphAge | 6.201 | 5.807 |
| GCN, co-methylation graph (ours) | 8.929 (SD 1.285) | 9.709 |
| GCN, rewired graph (ours) | 10.205 (SD 2.236) | 10.792 |
| GCN, no edges (ours) | 14.383 (SD 3.713) | 15.860 |

- Primary reading (family of 8, Holm): no pass. Graph-EN has the lower pooled MAE against all
  four comparators (gap 0.39, 1.19, 1.13 and 0.74 years against P6 ElasticNet, GraphAge,
  RelAge-GNN and graphage-seq), but the study-level differences are small and spread out:
  d = +0.18 (95% CI -0.98 to 1.34), +0.22 (-1.32 to 1.77), +0.99 (-0.44 to 2.41) and +0.97
  (-0.11 to 2.04); Holm p 1.0, 1.0, 0.38, 0.30. Each pair reads "no clear difference".
- GCN against the comparators: worse. d = -3.94 (P6 ElasticNet), -3.90 (GraphAge), -3.16
  (graphage-seq): "model worse"; against RelAge-GNN -3.14 (CI -6.50 to 0.22): no clear
  difference.
- Graph readings (secondary): Graph-EN real vs rewired d = -0.014 (CI -0.051 to 0.023); Graph-EN
  vs the in-run ElasticNet -0.014 (CI -0.075 to 0.047); GCN real vs rewired +1.08 (CI -2.58 to
  4.74), vs no edges +6.15 (CI -0.90 to 13.20). All "no clear difference".
- GCN fits are unstable on these rows (about 2,400 inner-train rows per fold): 8 of 45 GCN fits
  kept the untrained state (epoch -1: gcn 1, rewired 2, no edges 5), 9 have a validation MAE
  above 12 years, and the largest single prediction is 375.5 years. These runs are kept, as the
  entry says.
- Graph-EN chose a graph strength above 0 only in folds 1 (0.01) and 3 (0.10); in folds 0, 2 and
  4 it is a plain ElasticNet on the same CpGs, with its penalty searched again near the in-run
  ElasticNet's choice. So most of its 0.07-year lead over the in-run ElasticNet does not come from
  the graph.

## Verification (wf_2dabc532-190, 2 agents)
- An independent recomputation without repo code matches every number in `analysis/metrics.csv`
  and `analysis/paired.csv` to 1e-6 (SE: fold-clustered CR1, 5 clusters, df 4). The comparator
  pooled MAE recomputed from the per-study tables equals P3-P6's `metrics.csv`.
- Integrity: 18 (seed, model) groups of exactly P6's 3,707 test samples, folds and studies; 90
  fit rows; sizes, k and all P1 settings as the entry says.
- Two corrections to the entry's wording (no reading changes): the in-run ElasticNet's
  predictions are the same across seeds only to within 7.3e-5 years (GPU solver rounding), not
  bit for bit (Graph-EN is bit-identical); and the GCN's validation MAE in fold 0, seed 0 was
  not the dry run's (8.09 vs 5.72; rewired 9.25 vs 7.82; no edges 6.74 in both), so GPU
  nondeterminism in message passing changes these unstable GCN fits from run to run.

## Reading in plain words
- On the published models' own data under LSO, our Graph-EN had the lowest pooled error of all
  models, but not by a margin the pre-set rule can call clear. Its graph adds almost nothing:
  the rewired graph and the plain ElasticNet on the same CpGs are within 0.07 years.
- Our GCN with the frozen P1 settings does not work well on this smaller data set.
- This is the published models' data used again under LSO, not an external test, and the
  substitute models are not the planned P8 clocks.

## Protocol notes
- No per-epoch test number exists for these runs; the runner computes no test metric. No closed
  file was opened. The P3-P5 per-study tables read are the `analysis/` tables.
