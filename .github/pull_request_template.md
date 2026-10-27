## What and why

<!-- One or two sentences. Link the Issue if there is one. -->

## Results

<!-- Main numbers (mean and SD over seeds). Fill in every line, or write "no results" if the PR has none. -->

- Numbers:
- MAE scale (pooled or cohort-mean; one scale per statement):
- Protocol (random or LSO, with the fixed folds in `results/splits/outer_folds.csv`; P3-P6 on the Kaggle data: the seed-0 LSO folds in `results/graphage_split/predictions_cv.csv.gz`):
- Seeds (at least 3, unless the protocol fixes fewer):
- Scope (model, graph, data, and which baseline version, for example which ElasticNet):
- Results folder:

## Checklist

- [ ] My branch is named `<initials>/<topic>` (`lk`, `ac`, `zr`), and this PR merges into `main`. (PRs are optional: everyone may push to `main`; see "Git" in `AGENTS.md`.)
- [ ] The six hashed modules are untouched: `third_party/run_graphage.py`, `run_relage.py`, `run_graphage_seq.py`, `local_patches.py`, `relage_patches.py`, `run_graphage_seq_lso.py` (and nothing under `Data/external/code/` changed).
- [ ] Leakage rules kept: feature selection, imputation, scaling and graph edges are fit on training rows only, and no threshold or hyperparameter is chosen on a test fold.
- [ ] No per-epoch test MAE was read (`results/third_party/**/train_log_*.csv`, `history_*.json`, `q_*.log`, or anything in the Drive folder `Data/runs_with_test_metrics/` except its `README.md`). If it happened by accident, I say so here.
- [ ] New outputs are only in a new results folder of my own (see "Results" in `AGENTS.md`); no existing folder was overwritten.
- [ ] A log file is added: `log/YYYY-MM-DD_<initials>_<topic>.md`.
- [ ] No data files and no file over 10 MB.
- [ ] If a protocol or evaluation rule changed, the change is dated and noted in the protocol and in my log file.
- [ ] `python -m pytest -m "not thirdparty"` passes on my machine (or I list what failed and why).
