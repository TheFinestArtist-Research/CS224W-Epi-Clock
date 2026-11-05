# 2026-11-04 ac: MLP on the CpGs that ElasticNet keeps (VM setup and an inner-rows experiment)

- Author: Anna Chukaeva (ac)
- Agent: Cursor, Claude Opus 5.5
- Branch: ac/enet-support (local, not pushed)
- Commits: 98c8983 (script); the commit that adds this file and results/enet_support_ac/
- Time: 16:32-23:02 PST (from `date`)

## What changed
- New VM setup (anna-vm, Linux, 8 CPUs, no GPU): `.venv` with Python 3.11.2, torch 2.14.1+cpu and
  `requirements.txt`; no compiled PyG extensions.
- Local copy of the Drive Data folder in `~/DBDS/Data` with rclone (read-only Drive scope):
  `processed/`, `external/` without `code/`, `results_extra/`, `checkpoints/`, the top-level
  `README.md`, and the four small files of `raw/computage_bench/` (two meta TSVs, README,
  manifest). Not copied: the rest of `raw/`, `runs_with_test_metrics/`, `external/code/`,
  `team/`, and the `Agent/` archive (excluded by an rclone filter, so never listed). 249 files,
  checksums match Drive (`rclone check`).
- `src/enet_support_ac.py` (new): for each LSO unit, an MLP on the CpGs with non-zero ElasticNet
  weights, against the full 2,000-CpG MLP, ElasticNet and two size-matched MLP controls. It
  imports `train_gnn.py`'s fold preparation, ElasticNet and MLP training; `train_gnn.py` is not
  changed.

## Checks
- `python -m pytest -m "not thirdparty and not needs_data and not gpu" -q` (before any change):
  495 passed, 1 failed, 1 skipped, 42 deselected. The failure is
  `tests/test_golden_c0.py::test_current_code_matches_the_golden_fixture[fold_plain]`: the
  `fold_plain/lso_s1_f3/pred/pred` array is outside the cross-machine tolerance (rtol 1e-3, atol
  1e-4) on this Linux machine. GitHub CI also failed on bc688c2 (run 41227899997); its log could
  not be downloaded, so it is not confirmed to be the same test.
- `python -m pytest -m "needs_data and not thirdparty and not gpu" -q`: 10 passed, 1 skipped.
- The run's key numbers were recomputed from `predictions.csv.gz` with separate code; they match
  `summary.csv` and `paired.csv`.

## Runs
- results/enet_support_ac: commit 98c8983,
  `python src/enet_support_ac.py --seeds 0 1 2 --out-tag _ac`, run by ac on anna-vm (CPU),
  2026-11-04 22:19-23:01 PST, 42.4 min, peak RSS about 5 GB (from the 1-unit timing run).
- results/enet_support_ac_timing (not committed): the same script, seed 0, fold 0, to measure time
  and memory.

## Design
- No outer-test row is loaded. For fold seed s (column `lso_s{s}`) and outer fold f, the
  outer-training rows are split by cohort into 6 groups with `train_gnn.run_fold`'s call: group 0
  validation (ElasticNet alpha, MLP epoch), group 1 scoring rows, groups 2-5 fitting rows (CpG
  screen, scaling, weights). Scoring cohorts are never in the fitting rows (asserted).
- `prepare_fold` gets protocol "random" for its 5 cross-fit parts only: they feed `enet+` models,
  which this script does not fit, and 5 cohort-balanced parts did not exist on 4 of 6 groups.
- Arms: enet (2,000 CpGs), mlp (2,000), enet_S (ElasticNet refit on S), mlp_S (S = CpGs with
  non-zero ElasticNet weights), mlp_topcorr (the |S| CpGs with the largest |r| with age on the
  fitting rows), mlp_random (|S| random CpGs from the 2,000). All MLP arms share the model seed.
- |S| ranged from 49 to 877 (mean 451) across the 15 units.

## Results
Exploratory, inner rows only, not a protocol test. ComputAgeBench, 3 fold seeds x 5 folds = 15
units, scoring rows = one cohort group inside each fold's training studies. Mean over units:

| Arm | Pooled MAE | Cohort-mean MAE |
|---|---|---|
| enet (2,000 CpGs) | 3.26 | 3.77 |
| mlp (2,000) | 3.65 | 4.10 |
| enet_S | 3.26 | 3.77 |
| mlp_S | 3.33 | 3.71 |
| mlp_topcorr | 3.84 | 4.12 |
| mlp_random | 4.08 | 4.34 |

- Cohort-mean MAE, mlp_S - mlp: -0.39 years (SD 0.41 over units; mlp_S lower in 11 of 15 units).
- Cohort-mean MAE, mlp_S - enet: -0.06 (SD 0.44; 10 of 15). Pooled MAE: +0.07 (SD 0.45; 6 of 15).
- Size-matched controls did not help the MLP: cohort-mean mlp_topcorr - mlp +0.02, mlp_random - mlp
  +0.24.
- Reading: in this run, restricting the MLP to ElasticNet's CpGs closed most of its gap to
  ElasticNet, and fewer CpGs alone (top-|r| or random) did not. The units are not independent
  (a cohort can be scored in several folds of one fold seed; seed 1 scores only 14 distinct
  cohorts), so no p-value is given. The one-unit timing run had suggested the opposite (random
  CpGs best); the 15 units do not support that.

## Open questions
- Is this worth a node-sparsity family in the GNN push before F1b (Nov 6)? For Leonardo.
- The golden-fixture test failure above: for Leonardo (he made the fixture).

## Next steps
- Add GCN arms on S (real, rewired, no-edge graphs) and report the edge count on S.
- Try an L1 or group-lasso penalty on the MLP's first layer, as a learned version of S.

## Protocol notes
- No outer-test rows were loaded or scored, and no closed file was opened, listed or searched.
  The Drive copy was made with a filter that excludes `runs_with_test_metrics/` and `Agent/`.
