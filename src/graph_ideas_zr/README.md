# Exploratory graph checks (zr, 2026-11-19)

Scripts behind `log/2026-11-19_zr_graph_limits.md` and `reports/theory_zr/graph_limits_zr.md`.
Exploratory: validation rows only (whole held-out cohorts inside the training studies of each
ComputAgeBench LSO fold, as in `train_gnn.run_fold`). No script reads or scores an outer test
fold. Outputs are in `results/graph_ideas_zr/`.

Run from the repo root with `CS224W_DATA` set. `<cache>` is a folder outside the repo and outside
Drive (about 1.5 GB). Each `exp*.py` takes `<repo> <cache> <out.csv>`.

| Step | Script | What it does |
|---|---|---|
| 1 | `build_cache.py <repo> <cache>` | Per (seed 0-2, fold 0-4): inner-train / validation rows, top-5000 CpGs by inner-train abs(r), imputed and scaled on inner-train rows |
| 2 | `build_ctrl.py <repo> <cache>` | 4000 random "control" CpGs with abs(r) < 0.03 per fold (for exp2) |
| 3 | `exp1.py` | ElasticNet baseline, error split into cohort offset and within-cohort error, anchor regression (cohort as anchor) |
| 4 | `exp2.py` | RUV-style control-CpG factors; linear cohort-context model (transductive) |
| 5 | `exp3.py` | GNN on a sample graph inside each cohort, stacked on ElasticNet; stopped after 2 of 15 folds |
| 6 | `exp4.py` | More CpGs, ridge, MLP, SGC+MLP (co-methylation smoothing) vs rewired, blends, sample-kNN prediction smoothing |
| 7 | `exp5.py` | Dirichlet energy of clock weights on the real graph vs 20 rewirings |
| 8 | `exp6.py` | Genomic-window (hg38) regional features vs random; stopped after 1 of 15 folds |
| 9 | `exp7.py` | SGC+MLP with 1 or 2 hops, rewired and ER controls; ElasticNet on smoothed CpGs |
| 10 | `exp8.py` | Equal-weight averages of ElasticNet (2k, 5k CpGs) and MLPs; saves predictions |
| - | `summarize.py <csv> <reference arm>` | Mean over the 15 (seed, fold) units and paired differences |

`common.py` is shared code that the scripts load with `exec`; it is not a module. `exp7.py` and
`exp8.py` take `smooth()` and `fit_mlp()` from `exp4.py` the same way.
