# Dev-only graph checks, 2026-12-04 to 2026-12-06 (lk)

Exploratory checks of graph ideas on development rows only. Outer-test rows are dropped right
after the data matrix is read and are never used. The session log is
`log/2026-12-04_lk_dev_graph_checks.md` (rows, settings, numbers, readings).

## Rows and settings (shared by every script)

- 15 units = 3 split seeds (0-2) x 5 ComputAgeBench LSO folds.
- In each unit, inner-train and validation rows lie inside the outer-training studies
  (validation = group 0 of `make_folds("lso", ..., 6, seed=2000+1000*seed+fold)`, as in
  `train_gnn.run_fold`).
- Input: top 2000 CpGs by inner-train |r| with age, mean-imputed and standardized on inner-train
  rows (`pathprod/build_cache.py`). More CpGs (log item 3) uses a top-16000 cache
  (`pathprod/build_cache_big.py`).
- "enet" = ElasticNetCVGPU (l1_ratio 0.5, 20 alphas, tol 1e-3, max_iter 3000), 5-fold
  cohort-grouped inner CV on all inner-train rows, target = Horvath-transformed age. This is the
  native 2,000-CpG ElasticNet (4000-16000 CpGs in `more_cpgs.py`), not the main 10,000-CpG
  baseline.
- MAE in years on the validation rows: `pooled` (all rows) and `cohort_mean` (mean of the
  per-cohort MAE).
- Script docstrings use the review's item numbers: 0 = log item 3, 1-3 = log item 2,
  4 = log item 4.

## Files

| Script | Writes | What it checks (log item) |
|---|---|---|
| `pathprod/build_cache.py` | cache `s{seed}_f{fold}.npz` (not committed, 683 MB) | input cache |
| `pathprod/build_cache_big.py` | top-K cache (not committed) | input cache (3) |
| `pathprod/path_product.py` | `pathprod/full.csv` | path-product terms (1) |
| `pathprod/formulas.py` | `pathprod/formulas*.csv` | disorder, logit contrast, discordance (2) |
| `pathprod/more_cpgs.py` | `pathprod/more_cpgs.csv` | plain enet with 2k-16k CpGs (3) |
| `pathprod/repair.py` | `pathprod/repair.csv` | repair of off-partner values (4) |
| `pathprod/analyze2.py` | printout `pathprod/analyze2_out.txt` | paired summaries (2, 3) |
| `vn/vn.py` | `vn/vn.csv`, `vn/vn2.csv` | virtual node on the GCN clock (5) |
| `vn/nmgraph.py` | `vn/nm.csv`, `vn/nm_graphs.csv` | gene, region, sequence, E2G graphs (6) |
| `vn/mergegraph.py` | `vn/mg.csv` | merged close CpGs; within-cohort graph (7) |
| `vn/proximity_check.py` | printout `vn/proximity_check_out.txt` | where graph edges sit (8) |
| `vn/analyze_vn.py` | printout `vn/analyze_vn_out.txt` | paired summaries (5-7) |
| `extra_contrasts.py` | `extra_contrasts_out.txt` | other log numbers (1, 3, 4, 6, 7) |

- `<repo>` is a clone of this repo; the scripts import `src/` modules (code at bb61bcf; the
  modules used are the same on main 466b19c).
- `vn/vn.csv` was written by an earlier copy of `vn.py` with the first ten arms only; a second run
  of the arms `vnbn_*` and `vnattread_*` wrote `vn/vn2.csv`. The committed `vn.py` has all arms.
- `analyze_vn.py` reads the enet rows from `pathprod/repair.csv` (same units and rows).

## Rerun

Run from this folder; `<cache>` and `<cache16k>` are any empty folders.

```bash
python pathprod/build_cache.py <repo> <cache>
python pathprod/build_cache_big.py <repo> <cache16k> 16000
python pathprod/path_product.py <repo> <cache> pathprod/full.csv
python pathprod/more_cpgs.py <repo> <cache16k> pathprod/more_cpgs.csv
python pathprod/formulas.py <repo> <cache> pathprod/formulas
python pathprod/repair.py <repo> <cache> pathprod/repair.csv
python vn/vn.py <repo> <cache> vn/vn.csv
python vn/nmgraph.py <repo> <cache> vn/nm
python vn/mergegraph.py <repo> <cache> vn/mg
python vn/proximity_check.py <repo> <cache>
python pathprod/analyze2.py
python vn/analyze_vn.py vn.csv nm.csv mg.csv
python extra_contrasts.py
```

- With the committed `vn.py`, all virtual-node arms go to `vn/vn.csv`; pass `vn.csv vn2.csv` to
  `analyze_vn.py` only for the committed tables.
- Check each script's usage line before a rerun; output names follow the docstrings.

Run time on one RTX 5070 Ti (sum of the per-unit times in the run printouts, not committed):
`vn.py` 79 min (first ten arms) + 53 min (`vn2.csv` arms), `nmgraph.py` 93 min,
`mergegraph.py` 47 min, `formulas.py` 25 min, `repair.py` 7 min.
