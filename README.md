# Do Graphs Help Epigenetic Clocks?

Stanford CS224W (Fall 2026) project. We test whether graph neural network (GNN) epigenetic
clocks beat strong non-graph baselines under leave-study-out evaluation, and whether any gain
survives when the graph is randomized. `CLAUDE.md` has the full plan, deadlines, and rules.
`LOG.md` records what was done in each work session, with numbers.

## Setup (Windows; similar on Linux or macOS)

```bash
py -3.11 -m venv C:\venvs\cs224w            # keep the venv OUTSIDE the Google Drive folder
C:\venvs\cs224w\Scripts\python.exe -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
C:\venvs\cs224w\Scripts\python.exe -m pip install -r requirements.txt
C:\venvs\cs224w\Scripts\python.exe src/check_env.py   # versions, GPU, tiny GCN forward/backward
```

RTX 50-series GPUs need a CUDA 12.8+ PyTorch build. On Windows 11 with Smart App Control on,
the newest pandas and scikit-learn wheels may be blocked ("An Application Control policy has
blocked this file"); `requirements.txt` pins versions that load.

## Data

Data lives in `../Data` (next to this repo, never in git):

```
Data/raw/computage_bench/      ComputAgeBench files from Hugging Face (CC BY-SA 4.0)
Data/processed/                compact derived files (see below)
Data/external/                 STRING, Illumina manifests, GenAge, ... (later)
```

```bash
python src/download_computage.py --meta                 # two meta TSVs + README (1 MB)
python src/download_computage.py --split train          # 46 training studies (18.65 GB)
python src/download_computage.py --split benchmark      # 65 benchmark studies (20.0 GB), later
```

The downloader verifies every file against the SHA-256 that Hugging Face reports and resumes
interrupted downloads. Parquet layout: rows are probes, columns are GEO sample IDs, values are
beta values in [0, 1], NaN means missing.

## Pipeline (run from this folder with the venv Python)

| Step | Command | Main outputs |
|---|---|---|
| Environment check | `src/check_env.py` | printed versions and GPU test |
| Meta summary | `src/meta_summary.py` | `results/meta/`, `figures/fig_meta_overview.png` |
| Common CpGs + missing values | `src/build_common_cpgs.py` (about 5 min) | `../Data/processed/train_common_*`, `results/cpg/`, `figures/fig_cpg_missingness.png` |
| ElasticNet baseline | `src/baseline_elasticnet.py` | `results/elasticnet/`, `results/splits/outer_folds.csv`, `figures/fig_elasticnet_baseline.png` |

Processed data (`../Data/processed/`):

- `train_common_betas.npy`: float32 matrix, 7,418 samples x 193,571 CpGs (5.7 GB), NaN = missing.
  Load it with `build_common_cpgs.load_common_matrix()`, which also returns the CpG names and
  the sample meta table in row order.
- `train_common_nan_by_study.parquet`, `train_cpg_presence.parquet`: missing-value and
  presence tables used in the report.

## Conventions

- One sample is excluded: GSM2126406 (age 891 in the meta file). See `src/config.py`.
- EPICv2 replicate probes (for example `cg00001229_TC11`) are collapsed to the `cg` name; the
  plain row wins when it exists, otherwise replicates are averaged (`src/data.py`).
- Evaluation protocols: `random` (5-fold over samples) and `lso` (leave-study-out: 5 folds of
  whole studies, balanced by sample count). Fold IDs for seeds 0-2 are saved in
  `results/splits/outer_folds.csv`; every model should reuse them.
- Leakage rules: feature selection, imputation, scaling, and graph edges are fit on the
  training rows of each fold only; hyperparameters are tuned by inner CV inside the training
  rows, using the same protocol as the outer split.
- Errors are `prediction - true age`; bias is the median signed error.
