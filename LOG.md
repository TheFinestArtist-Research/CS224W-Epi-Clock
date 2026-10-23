> Frozen on 2026-10-23. This file is kept as history and gets no new entries.
> New session logs go to `log/`, one file per session; see `log/README.md`.

# Work log

Newest session at the bottom. Each entry: what changed, results (with numbers), open
questions, next steps.

---

## 2026-10-06 (session 1): environment, data, common CpGs, ElasticNet baseline

### What changed

**Environment (step 1)**
- Created the venv `C:\venvs\cs224w` (Python 3.11.9), outside the Drive folder.
- Installed `torch 2.14.1+cu130` (CUDA 13.0 build; the driver supports CUDA 13.3) and
  `torch_geometric 2.8.0.post1`, plus numpy, pandas, pyarrow, scipy, scikit-learn,
  matplotlib, seaborn, lightgbm, jupyter. Pins are in `requirements.txt`.
- `src/check_env.py` passes: CUDA available, RTX 5070 Ti (sm_120, 15.9 GiB). A GPU matmul
  matches the CPU result, and a GCNConv forward and backward pass runs on `cuda:0`.
- Problem found: Windows 11 **Smart App Control** (on, enforce mode) blocked compiled modules
  of the newest releases: `pandas 3.0.6` (`_libs/tslibs/base.pyd`) and `scikit-learn 1.9.1`
  (`utils/_seq_dataset.pyd`). Error: "An Application Control policy has blocked this file".
  Fix: pinned `pandas 2.3.3` and `scikit-learn 1.7.2`. An import walk over every submodule of
  pandas, sklearn, numpy, scipy, pyarrow, lightgbm, seaborn, torch_geometric, and the Jupyter
  stack shows no blocked file. I did not change the Windows setting (turning Smart App
  Control off cannot be undone without reinstalling Windows).

**Folders and git (step 2)**
- Created `src/ notebooks/ results/ figures/ reports/proposal/ reports/blog/` and
  `../Data/raw ../Data/processed ../Data/external`.
- `git init -b main` with a repo-local author identity, `.gitignore` (data, venvs, caches,
  checkpoints, secrets, Drive shortcuts), and `.gitattributes` (LF line endings).
  No remote yet.

**Data (steps 3-4)**
- `src/download_computage.py`: standard-library downloader that resumes and checks every
  file against the SHA-256 (LFS) or git-blob SHA-1 from the Hugging Face API. It writes no
  Hugging Face cache into the synced folder.
- Downloaded both meta TSVs and all 46 training parquet files: **18.65 GB** (not 3.9 GB as
  in older notes), 46/46 hashes OK, about 5 minutes at about 65 MB/s.
  Location: `../Data/raw/computage_bench/`.

### Results

#### Step 3: meta summary (`src/meta_summary.py`)

Tables: `results/meta/overview.md`, `studies_train.csv`, `studies_benchmark.csv`,
`benchmark_conditions.csv`. Figure: `figures/fig_meta_overview.png`.

| Attribute | Train | Benchmark |
|---|---|---|
| Samples | 7,418 | 10,404 |
| Studies | 46 | 65 |
| Platform 27K / 450K / EPIC / EPICv2, samples (studies) | 0 / 4,133 (31) / 2,989 (15) / 296 (1) | 145 (3) / 8,004 (43) / 2,193 (20) / 62 (1) |
| Tissue | blood only | blood 10,145, saliva 259 (1 study) |
| Bulk blood (whole blood, PBMC, PBL, buffy coat) | 7,057 | 7,178 |
| Sorted cell populations | 361 (9 types) | 2,622 (11 types); 604 with no cell type |
| Age, median [IQR] (range) | 45 [29-59] (0.02-102) | 53 [43-65] (0.00-99) |
| Age < 18 / >= 65 | 9.9% / 17.0% | 0.8% / 26.4% |
| Sex F / M / unknown | 3,733 / 3,555 / 130 | 3,473 / 5,565 / 1,366 |
| Healthy controls / AAC | 7,418 / 0 | 2,830 / 7,574 |

- The 7 benchmark AAC classes: immune (3,512 samples), neurodegenerative (1,606),
  cardiovascular (1,242), musculoskeletal (979), metabolic (135), respiratory (57), and
  progeroid (43). These cover 20 conditions; HIV is the largest (3,102).
- Train and benchmark share no samples and no studies.
- The benchmark meta lists 6 samples (GSM3330597-GSM3330602) under two studies (GSE118468 and
  GSE118469). `load_meta` keeps one row per sample, so the benchmark has 10,404 unique samples
  (the raw file has 10,410 rows). Cell-type spellings are normalized ("CD4+ T-cells",
  "CD4 +T cells" -> "CD4+ T cells").
- One study mixes platforms: GSE142512 in train (450K + EPIC). In the benchmark,
  GSE203399 (450K + EPICv2) and GSE175364 (450K + EPIC).

#### Step 4: common CpGs and missing values (`src/build_common_cpgs.py`)

Report: `results/cpg/missing_report.md`, `summary.json`, `missing_by_study.csv`,
`missing_by_sample.csv`. Figure: `figures/fig_cpg_missingness.png`.

- Only `cg` probes are used (no `ch`, `rs`, or control probes).
- A CpG counts for a study only if the file has a row for it AND every platform in the study
  measured it (at least one non-NaN value). This matters for the mixed 450K+EPIC study
  GSE142512, where most EPIC-only rows are NaN for its 450K samples (see code review below).
- CpGs measured in any training study: 899,647. Array-level intersection
  (450K ∩ EPIC ∩ EPICv2): 450,161.
- **Strict common set (measured in all 46 studies): 180,335 CpGs.** (A CpG row in every file:
  193,571.) Measured in >= 45 studies: 309,681; >= 44: 361,820; >= 40: 397,313.
- The strict set is limited by studies that removed probes before deposition, not by the array
  design. Studies of the same 450K platform keep between 381,689 and 482,421 CpGs. Four studies
  each remove 22,000-35,000 CpGs that every other study has: GSE147740 (EPIC, 1,024 samples;
  35,119), GSE51388 (26,368), GSE142512 (25,240), and GSE59065 (22,435).
- Processed matrix: `../Data/processed/train_common_betas.npy`, 7,418 x 180,335, float32,
  5.35 GB. Built in 11.7 minutes (two passes over the 18.65 GB of parquet).
- Missing values inside the common set: 0.094% of all values. 86,052 CpGs have no NaN; 4,409
  have > 1% NaN; 1 has > 5%; none has > 10%. No CpG is all-NaN in any study. Missing values
  cluster in a few studies: GSE51057 (2.5%), GSE51388 (2.0%), GSE120307 (0.75%). 26 of 46
  studies have no NaN.
- Samples: 211 have > 1% NaN, 9 have > 5%; the worst has 6.9%.
- No values outside [0, 1] and no infinite values.
- EPICv2 (GSE167202): 7,811 suffixed replicate rows. Plain names win; replicate-only CpGs are
  averaged. None of the common CpGs depend on this collapse.

#### Duplicate-person QC (`src/find_duplicates.py`)

Report: `results/qc/` (`duplicate_links.csv`, `donor_groups.csv`, `study_links.csv`,
`cohorts.json`, `summary.json`). Figure: `figures/fig_duplicate_qc.png`.

- Fingerprint: 24,000 CpGs, study-centered and scaled; Pearson r between all sample pairs (GPU).
- Link rule: mutual best match, r > 0.3, and a lead of > 0.10 over the second-best match.
  The lead carries the signal. Links are 96-100% same-sex in every r bin (random pairs are about
  50%), with median age difference 1 year. A plain r threshold failed: at r >= 0.6 it gave
  28,568 links, 45% of them between a man and a woman (composition-driven similarity).
- 414 links: 174 within a study, 240 across studies, 1 sex conflict.
  - GSE125105 and GSE128235 share 196 people (median r 0.84, ages 1 year apart): repeat visits
    deposited as two GEO series.
  - GSE116378 and GSE77445 share 44 people (median r 0.82, same ages).
  - GSE174422 has 95 within-study pairs (replicates); a few pairs in GSE142512 (15),
    GSE123914 (13), GSE61151 (13), and others.
- Donor groups: 1,302 samples in 477 groups (fingerprint links plus the (study, age, sex) proxy
  in the 3 multi-cell-type studies). The random protocol keeps each group in one fold.
- Cohorts: the two study pairs above are merged for leave-study-out, so LSO has 44 groups.
- Limitation: twins and siblings are only found when their fingerprints are close enough; the
  twin cohort GSE56105 gave 4 links.

#### Code review and fixes (multi-agent workflow)

A review workflow ran four independent reviewers (leakage, data handling, statistics,
numerics), each followed by a skeptical verifier who tried to refute the findings with small
tests. The reviewers read and tested the code; they did not edit it. Findings and what I changed:

| ID | Severity | Finding | Fix |
|---|---|---|---|
| LEAK-1 | high | Two pairs of GEO series contain the same people: GSE125105/GSE128235 (about 193 pairs, ages about 1 year apart) and GSE116378/GSE77445 (44 pairs, same ages). Leave-study-out put the partners in different folds, so held-out error for these studies was too low. | New `src/find_duplicates.py` (residual-profile fingerprint) merges such studies into one cohort for LSO. |
| LEAK-2, STAT-2 | medium | The random split separated samples of the same person: 3 multi-cell-type studies (GSE110554, GSE184269, GSE59065) and replicate pairs (74 in GSE174422). | Random protocol now splits by donor group (QC links plus a (study, age, sex) proxy in multi-cell-type studies). |
| DATA-1 | medium | In the mixed 450K+EPIC study GSE142512, 13,236 "common" CpGs were all-NaN for one platform. The report wrongly said no common CpG is all-NaN in any study. | A CpG now counts only if every platform in the study measured it. Common set: 180,335 CpGs (was 193,571). |
| STAT-3, PROTO-3 | medium | Top-k screening used all outer-training rows before the inner CV, so inner validation labels helped pick features and alpha was biased low (the outer test fold stayed clean). | Screening is nested: each inner fold uses CpGs screened on its own training rows (per-fold feature masks in the GPU solver). |
| STAT-1, CRASH-5, STAT-4 | medium/low | Single-protocol runs and seeds outside (0, 1, 2) crashed. | Fixed. |
| STAT-5, REPRO-4 | low | Every run overwrote `results/splits/outer_folds.csv`. | Only the canonical 5-fold setup writes it; other runs save their folds next to their results. |
| STAT-6 | low | "Median study bias" was described as a pure batch effect. | Reworded: it also reflects regression to the mean and small-study noise. |
| STAT-7, DATA-2 | low | 6 benchmark sample IDs appear under two studies (GSE118468 and GSE118469). | `load_meta` keeps one row (known sex first) and warns. Benchmark: 10,404 unique samples. |
| DATA-3 | low | The cached matrix ignored later changes to `EXCLUDED_SAMPLES`. | `load_common_matrix` checks the samples; the build reruns when they differ. |
| DATA-4 | low | The downloader used the moving `main` branch. | Pinned commit `3cf5268` (`config.HF_REVISION`) and `manifest.json`; all 49 files re-verified. |
| DATA-5, DATA-6, DATA-7 | low | Female share counted unknown sex; the CD4 T-cell label had two spellings; the age histogram dropped ages over 100. | Fixed (`pct_female_known`, `n_sex_unknown`, label normalization, bins to 105). |
| ENET-MEM-1 | medium | After the GPU port, `prepare_design` gathered whole rows (all 180k CpGs) before picking columns: about 4.3 GB of extra GPU memory per fold (out-of-memory risk). | Columns are gathered first. |
| ENET-CONV-2 | low | In float32, some FISTA fits stall just above the tolerance (a precision floor; more iterations do not help), and the non-converged count included fits the model never uses. | Once a fit's gap is within 5x of the tolerance, it stops after 30 gap checks (300 iterations) without a new minimum. (A first version applied this rule at any gap and stopped fits at 22x the tolerance, because FISTA's gap plateaus and then drops; I caught it on the first fold and restricted the rule.) The count now covers the CV fits plus the final fit at the chosen alpha, and `folds.csv` records the largest gap among non-converged fits. |

Verification: the skeptical verifiers confirmed every DATA, STAT, and LEAK finding (impact on
results rated none or minor overall; LEAK-1 matters for the 4 studies involved). The numerics
reviewer confirmed that the screening statistics, imputation, standardization, alpha grid,
duality gap, and the batched/masked solver match float64 or scikit-learn references, and that
final-model test predictions are within 0.1 years of a tightly converged float64 fit.
Design note from that review: a CpG that is missing in a test sample is imputed with the
training mean and so contributes nothing to that prediction. `predictions.csv.gz` now records,
per test sample, the fraction of the model's CpGs that were imputed.

**ElasticNet solver.** scikit-learn's `ElasticNetCV` took more than 15 minutes for a single
outer fold on 5,934 x 10,000 data (and often hit its iteration limit), so 30 folds would take
many hours. `src/enet_gpu.py` solves the same problem (same objective, alpha grid, CV choice,
and duality-gap stopping rule) with batched FISTA on the GPU: all inner CV folds and the final
model are solved together, about 1 to 2.5 minutes per outer fold (57 minutes for all 30). Checks: unit tests against
scikit-learn (tight tolerance, also with feature masks); a real-data check on 3,000 samples x
3,000 CpGs, where both solvers chose the same alpha (index 32 of 40), the CV error curves agreed
within 0.22%, and predictions differed by 0.009 transformed-age units on average (about 0.2
years), the expected spread at tolerance 1e-4 (`results/solver_check/`).

#### Step 5: ElasticNet baseline (`src/baseline_elasticnet.py`)

Setup (all choices fixed before looking at test folds):
- Data: 7,418 samples x 180,335 common CpGs. Target: Horvath's transformed age F(age)
  (log below 20 years, linear above), mapped back to years for all metrics.
- Outer CV: 5 folds x 3 seeds (0, 1, 2) for each protocol, saved in
  `results/splits/outer_folds.csv`.
  - `random`: folds over donors (a person's samples stay together; 7,418 samples in about 6,600
    donor groups).
  - `lso`: folds over study cohorts (46 studies, 44 cohorts after merging the two pairs that
    share people), balanced by sample count (largest fold at most 1.25x the mean).
- Per outer fold, using training rows only: drop CpGs with > 10% missing, then keep the top
  10,000 by |Pearson r| with F(age). This screening is repeated inside each inner training fold
  (nested). Missing values are imputed with the training mean, and the data are standardized.
- Model: ElasticNet, l1_ratio 0.5 (Horvath 2013). The penalty is picked from a 40-value grid
  (alpha_min = 0.001 alpha_max) by inner 5-fold CV with the same protocol as the outer split,
  then the model is refit on all outer-training rows.
- Metrics on pooled out-of-fold predictions, per seed, reported as mean ± SD over seeds. Error
  = prediction - age; bias = median error.

Results (`results/elasticnet/`: `metrics_summary.csv`, `metrics_pooled.csv`, `metrics_by_*.csv`,
`folds.csv`, `predictions.csv.gz`; figure `figures/fig_elasticnet_baseline.png`; 57 min on the GPU):

| Protocol | MAE | Median AE | Bias | Pearson r | Study-macro MAE | Median abs study bias |
|---|---|---|---|---|---|---|
| Random split (by donor) | 2.55 ± 0.01 | 1.83 ± 0.02 | +0.02 ± 0.02 | 0.982 | 3.02 ± 0.02 | 0.62 ± 0.07 |
| Leave-study-out | 3.16 ± 0.06 | 2.29 ± 0.08 | +0.66 ± 0.18 | 0.974 | 3.67 ± 0.01 | 1.35 ± 0.08 |
| LSO − random | +0.61 ± 0.05 | +0.46 ± 0.07 | +0.63 ± 0.19 | −0.008 | +0.65 ± 0.02 | +0.73 ± 0.14 |

(years; mean ± SD over 3 seeds of the pooled out-of-fold metrics; the gap SD is over paired seeds)

- **Leave-study-out costs 0.61 years of MAE (+24%)** and adds a systematic over-prediction of
  +0.66 years. The median per-study bias doubles (0.62 -> 1.35 years): each unseen study gets
  its own offset.
- By age group (MAE random -> LSO; bias random -> LSO): < 20 (n=840) 1.20 -> 1.41
  (-0.21 -> +0.34); 20-40 (2,159) 2.35 -> 2.95 (+0.76 -> +1.51); 40-60 (2,603) 2.38 -> 2.89
  (+0.19 -> +1.11); 60+ (1,816) 3.68 -> 4.63 (-1.37 -> -1.67). The oldest group is hardest and
  is under-predicted (regression to the mean).
- By platform: 450K 2.69 -> 3.29; EPIC 2.32 -> 2.94; EPICv2 (1 study, 296 samples)
  3.04 -> 3.72, with an LSO bias of +2.24 (a platform/study offset).
- By cell group: bulk blood (7,057) 2.50 -> 3.07; sorted cells (361) 3.54 -> 5.06.
- Per study: median LSO/random MAE ratio 1.17. One study more than doubles: GSE130748
  (37 samples) 4.1 -> 10.9. A few studies are hard under both protocols (GSE77445, GSE96879:
  about 7.5 years each).
- Feature stability: the CpGs screened on inner-training subsets overlap the outer screening
  by 96% under random splits but only 72% under leave-study-out (median union 11,474 vs
  21,116 CpGs). The CpGs that look most age-associated depend on which studies are in training.
- Model size: median 1,034 non-zero CpGs (random) vs 906 (LSO); chosen alpha index 32-37 of
  0-39 (never at the grid edge).
- Solver health: final models' relative duality gap median 1.0e-4 (random) and 1.2e-4 (LSO),
  max 3.5e-4 (13 of 30 stopped slightly above 1e-4 at the float32 floor). Some inner-CV fits
  stopped at the 2,000-iteration cap (largest gap 1.2e-3); they only affect the alpha choice.
  Imputed CpGs in test samples: at most 0.15% of a model's CpGs.

Notes:
- The random split here is stricter than "random by sample": it keeps a person's samples
  together. A sample-level random split would leak donors and look better.
- Within-protocol SDs are small because seeds only change fold assignment; the LSO SD is larger
  because which studies share a test fold matters.

### Open questions

1. **GitHub remote.** The repo has several local commits and no remote. `gh` is not installed, and
   creating a private GitHub repo is an outward action, so I need Leonardo's go-ahead (and repo
   name/account) before pushing.
2. **Age coverage in leave-study-out folds.** In every LSO seed, the fold that holds out
   GSE142512 leaves only 37 training samples under age 10 (of 206; random folds keep >= 151),
   and the fold that holds out GSE56105 leaves 334-366 training samples under 20 (of 840). So
   part of the LSO error in the < 20 group is age extrapolation, not only study shift. Options:
   keep pure LSO (current), or balance children across folds (stratified group folds). The
   per-age-group table shows the size of the effect.
3. **Strict common set vs. coverage.** 180,335 CpGs are measured in all 46 studies; 309,681 in
   >= 45. A relaxed set plus imputation would give more CpGs (and graph nodes) at the cost of
   more imputed values. Decide before building graphs.
4. **Twins and families.** The fingerprint QC finds replicates and repeat visits well, but only
   a few twin pairs in GSE56105 (4 links). Some family structure may remain in the random split.
5. **Top-k = 10,000 and the 40-value alpha grid** were fixed a priori. A sensitivity check
   (k in {2k, 5k, 20k}) would be cheap now that a fold takes 1-3 minutes.
6. **Sorted cell types in training** (361 samples, 9 types). They are kept; per-cell-group
   metrics are in `metrics_by_celltype.csv`. Should the main analysis use bulk blood only?

### Next steps

- Draft the proposal (LaTeX, NeurIPS'22, due Oct 20) with these preliminary results.
- Download the benchmark parquets (20 GB, within the 100 GB budget) and run the ComputAgeBench
  AA1/AA2 tasks for the ElasticNet baseline.
- Get STRING v12 links and the Illumina manifests (CpG -> gene) into `../Data/external`.
- Build the first graph (co-methylation edges fit on training folds only) and a GCN on the same
  folds (`results/splits/outer_folds.csv`), then add the MLP and LightGBM baselines.

## Session 2 - 2026-10-06: GNN pilot, benchmark (AA1/AA2), more models

### What changed

- **GNN pilot finished** (`src/train_gnn.py`, 3 seeds x 2 protocols x 5 folds, 124 min). Every model
  sees the same 2,000 CpGs screened on inner-training rows, the same validation rows, and the same
  co-methylation graph (|r| >= 0.45, at most 10 partners per CpG, about 17.5k edges).
- **Benchmark data**: `src/build_bench_matrix.py` stores the 10,404 benchmark samples on the
  180,335 training CpGs (`../Data/processed/bench_common_betas.npy`, 7.5 GB, 3 min). Train and
  benchmark share no study and no sample. Three 27K-array studies (GSE49909, GSE56606, GSE62867)
  miss 92% of the CpGs; they are imputed with training means. GSE42861 names its probe column
  `ID_REF` instead of `index` (loader fixed). Data folder total: about 48 GB.
- **AA1/AA2 evaluation**: `src/benchmark_eval.py` re-implements the ComputAgeBench protocol
  (BSB task table: 41 AA2 + 24 AA1 tasks; Welch / one-sample t-tests; BH per clock; MedAE and
  median error on healthy controls; total score). `src/reference_clocks.py` scores four published
  clocks with coefficients from the computage 0.1.7 wheel (CC BY-SA 4.0; added to
  `download_external.py`; the package is not installed). statsmodels is not installed, so BH uses
  `scipy.stats.false_discovery_control` (same adjustment).
- **New models** (all tested): graph-penalized ElasticNet (`src/graph_linear.py`, signed normalized
  Laplacian penalty with its own strength tuned on validation; tested against scikit-learn and an
  augmented lasso), LightGBM, and `GNNClock` with GCN / GraphSAGE / GIN / GraphConv / GAT / PNA /
  RGCN (batched output equals one sample at a time for all seven). New graphs: gene/STRING prior,
  typed edges (co-methylation, same gene, STRING), and rewired versions.
- **Model names** `[enet+]<arch>[_<graph>][@settings]`. Models with the same architecture share the
  seed (initial weights and batch order), so a model and its graph control differ only in edges.
  The pilot itself used index-based seeds (commit 310e7f4).
- `--final` trains on all training samples (validation = 1/6 of cohorts), predicts the benchmark,
  and saves the fitted models (`results/gnn_final/models_s*.pt`, 5.6 MB each, not in git).
- Analysis scripts: `analyze_controls.py` (paired real-vs-control differences per fold),
  `select_configs.py` (nested tuning: the setting with the lowest inner-validation MAE per fold),
  `explain.py` (|coef| or integrated gradients -> genes -> GenAge/CellAge hypergeometric test).
- Proposal: `reports/proposal/pilot_numbers.tex` filled from the pilot.

### Results

**Pilot, same 2,000 CpGs** (MAE in years, mean +- SD over 3 seeds; gap = LSO - random):

| Model | Random | LSO | Gap | LSO bias |
|---|---|---|---|---|
| ElasticNet | 2.76 +- 0.02 | 3.42 +- 0.17 | +0.66 | +0.57 |
| MLP | 3.26 +- 0.03 | 4.23 +- 0.15 | +0.97 | +1.20 |
| GCN, co-methylation graph | 3.44 +- 0.04 | 4.89 +- 0.45 | +1.45 | -0.06 |
| GCN, rewired | 3.50 +- 0.06 | 4.64 +- 0.54 | +1.14 | +0.92 |
| GCN, Erdos-Renyi | 3.53 +- 0.07 | 4.31 +- 0.23 | +0.78 | +0.48 |
| GCN, no edges | 3.46 +- 0.07 | 4.61 +- 0.12 | +1.15 | +0.63 |
| ElasticNet + MLP correction | 2.74 +- 0.03 | 3.50 +- 0.18 | +0.76 | +0.46 |
| ElasticNet + GCN correction | 2.76 +- 0.02 | 3.84 +- 0.86 | +1.08 | +0.57 |

- No neural model beats ElasticNet on the same CpGs. The GCN loses the most under study shift.
- Paired per-fold differences, control minus real graph (15 folds per protocol): random split
  +0.03 (no edges), +0.07 (rewired), +0.09 (ER), all 95% CIs include 0; LSO -0.31, -0.26, -0.57
  (the real graph is worse; CIs include 0; the real graph wins 5-7 of 15 folds).
- The ElasticNet + GCN correction picked "no correction" (epoch -1) in 28 of 30 folds. In the
  other two (LSO, seed 2, folds 0 and 1) the correction chosen on validation cohorts hurt the test
  studies: 3.18 -> 5.21 and 3.66 -> 8.61.
- Breakdowns (`results/gnn_pilot/metrics_by_*.csv`): under LSO the GCN is worst on EPIC (5.34 vs
  ElasticNet 3.29) and on sorted cell types (e.g. CD19+ B cells 11.7 vs 3.8).

**ComputAgeBench benchmark** (`--final`: fit on about 5/6 of the training cohorts, 6,003-6,152 samples, with the
other 1/6 as validation and no refit; corrected in session 7, the entry first said "trained on all 7,418"; ours mean +- SD over 3 seeds;
score = #AA2 + #AA1 x (1 - max(0, bias) / MedAE); MedAE and bias on healthy controls):

| Clock | Score | AA2 (of 41) | AA1 (of 24) | MedAE | Bias |
|---|---|---|---|---|---|
| PhenoAge 2018 (published) | 16.00 | 9 | 7 | 8.01 | -4.19 |
| LightGBM, 2k CpGs | 15.91 +- 1.76 | 7.7 | 12.3 | 3.28 | +1.12 |
| Horvath 2013 (published) | 15.00 | 3 | 12 | 5.33 | -0.04 |
| Horvath skin & blood (published) | 13.66 | 5 | 12 | 4.16 | +1.16 |
| ElasticNet, 10k CpGs | 13.41 +- 1.10 | 6.3 | 11.7 | 3.27 | +1.29 |
| Graph-EN, co-methylation | 13.22 +- 1.84 | 5.7 | 13.0 | 3.70 | +1.57 |
| ElasticNet, 2k CpGs | 12.64 +- 2.92 | 5.3 | 12.3 | 3.46 | +1.42 |
| Graph-EN, rewired | 12.37 +- 2.60 | 5.3 | 12.0 | 3.58 | +1.49 |
| GCN, rewired | 11.22 +- 4.22 | 6.7 | 12.7 | 4.92 | +2.07 |
| MLP | 10.97 +- 3.69 | 4.7 | 14.0 | 4.16 | +2.34 |
| GCN, no edges | 6.88 +- 2.33 | 4.3 | 13.3 | 5.09 | +3.98 |
| GCN, co-methylation | 6.64 +- 2.18 | 3.3 | 15.0 | 4.84 | +3.80 |
| Hannum 2013 (published) | 3.23 | 1 | 16 | 7.51 | +6.46 |

- Our linear models and LightGBM are the most accurate on healthy controls of new studies
  (MedAE 3.3-3.7 vs 4.2-8.0 for published clocks), but they over-predict healthy controls by
  1.1-1.6 years, which costs AA1 credit. The GCN over-predicts by 3.8 years.
- Graph-EN picks a graph strength > 0 in every seed (0.01-1), but the rewired graph picks the same
  strength and gives nearly the same fit: the extra smoothing helps regardless of which edges.
- The ElasticNet + GCN correction picked "no correction" in all 3 seeds (same as ElasticNet).
- Published-clock scores come from our re-implementation; not yet checked against the paper's
  tables (bioRxiv returned HTTP 429 when I tried).

**Explanations** (`results/explain/`): no model's top 100 genes are enriched in GenAge or CellAge
(universe = genes of the screened CpGs; all p > 0.09; the real-graph GCN has 0 GenAge hits, its
controls 2-3). The screened CpGs as a whole are mildly enriched in CellAge vs all genes
(99 vs 81.6 expected, p = 0.025).

### Interrupted: background queue stopped for low memory

At 12:39 Claude Code stopped all background shells because the system was low on memory. Done
before that: pilot, `--final` (3 seeds), `--final --k 10000`. Not run yet (run from `Agent/`):

    python src/train_gnn.py --models enet genet genet_rewired genet_er genet_empty genet_prior genet_prior_rewired lgbm --out-tag _linear
    python src/train_gnn.py --models enet mlp@lr=<3e-4|1e-3|3e-3>,weight_decay=<1e-4|1e-2|1e-1>,dropout=<0.2|0.5> (18 settings) --out-tag _tune_mlp
    python src/train_gnn.py --seeds 0 --models enet gcn gcn_prior gcn_prior_rewired rgcn rgcn_typed_rewired --out-tag _prior
    python src/train_gnn.py --seeds 0 --models enet gat gat_rewired gin gin_rewired sage sage_rewired --out-tag _archs
    python src/train_gnn.py --seeds 0 --models enet gcn@lr=<1e-3|3e-3>,weight_decay=<1e-4|1e-2>,layers=<1|2> (8 settings) --out-tag _tune_gcn
    python src/train_gnn.py --seeds 0 --threshold 0.3 --models enet gcn gcn_rewired genet genet_rewired --out-tag _thr03

Likely cause: each training process put the whole 5.4 GB matrix on the 16 GB GPU, and PyTorch's
cache filled the card (15.7 GB used). On Windows the overflow spills into system RAM (the process
showed a 13 GB working set and 29 GB committed). Fix (tested; results identical to the old path):
`train_gnn.py` now keeps X memory-mapped on the CPU, copies only column blocks and the selected
CpGs to the GPU, and empties the CUDA cache after each fold. The old `results/gnn_pilot_linear/`
holds 4 folds from the first graph-EN version (graph term tied to the ridge weight, which made
every graph give the same fit) and will be overwritten.

### Open questions

1. Restart the remaining queue (about 6-7 GPU hours) with the memory fix? Waiting for Leonardo.
2. GitHub remote, the proposal's author email, and TeX vs Overleaf are still open (session 1).
3. All our clocks over-predict healthy controls of new studies by 1-2 years. AA tasks do not
   allow per-study recalibration, but it is worth reporting as a study-shift effect.
4. GNN tuning has not run, so the GCN numbers are still from default settings.

### Next steps

- Run the remaining queue; then `select_configs.py` on the tuning runs and `analyze_controls.py`
  on all runs.
- Add Graph-EN and LightGBM rows to the proposal table; compile on Overleaf; check the length.
- Check the published-clock scores against the ComputAgeBench paper.

## Session 3 - 2026-10-07: remaining queue, tuning, more GNNs, related work

### What changed

- The queue was restarted twice. The second low-memory stop happened while another project's
  Python jobs (about 5 GB) ran on the same machine. `train_gnn.py --resume` now skips outer folds
  that a stopped run finished (tested on a real 2-fold run); the queue skips finished jobs.
- All remaining jobs finished: Graph-EN + LightGBM (3 seeds), MLP tuning (18 settings, 3 seeds),
  gene/STRING and typed-edge GNNs, GAT/GIN/GraphSAGE, GCN tuning (8 settings), threshold 0.3
  (the last four on seed 0 only, 5 folds per protocol). Free RAM stayed at 15-16 GB.
- `reports/related_work.md`: the three GNN-clock papers (GraphAge, RelAge-GNN, Li et al.) checked
  by a multi-agent search with an independent fact-check, plus 6 other graph or knowledge-guided
  clocks. All three main papers use the same Kaggle data (37 blood studies), a within-study random
  split, one fold, and one seed; none holds out studies or randomizes the graph; their code has no
  license.

### Results (MAE in years; random / LSO)

| Model | Random | LSO | Seeds |
|---|---|---|---|
| ElasticNet, 2k CpGs | 2.76 | 3.42 | 3 |
| Graph-EN, co-methylation | 2.71 | 3.41 | 3 |
| Graph-EN, no edges (same tuning) | 2.72 | 3.42 | 3 |
| Graph-EN, gene/STRING | 2.74 | 3.40 | 3 |
| LightGBM | 2.81 | 4.06 | 3 |
| MLP, tuned (nested, per fold) | 2.96 | 3.91 | 3 |
| GCN, tuned (nested, per fold) | 3.39 | 4.87 | 1 |
| GraphSAGE / GAT / GIN | 3.34 / 3.42 / 3.51 | 4.54 / 4.37 / 4.96 | 1 |
| RGCN, typed edges | 3.37 | 4.74 | 1 |
| GCN, gene/STRING graph | 3.50 | 5.42 | 1 |
| GCN, threshold 0.3 | 3.56 | 4.14 | 1 |

(Seed-0 ElasticNet for comparison: 2.74 / 3.23.)

- Tuning helps the MLP by about 0.3 years but not enough to reach ElasticNet; the GCN does not
  improve with tuning (the validation choice is noisy under LSO).
- Graph-EN: the real graph beats its controls by 0.004-0.011 years (2-4 days), consistently under
  random splits (10-12 of 15 folds; some CIs exclude 0) but negligible. Most of the gain over
  ElasticNet comes from the extra smoothing, which an empty graph gives too. The gene/STRING graph
  is slightly worse than its rewired version under random splits (-0.017, CI excludes 0).
- GNN graph controls: under random splits every real-vs-rewired difference is between -0.01 and
  +0.12 with CIs that include 0. Under LSO the differences swing by about +-1 year in both
  directions (n = 5 folds), so no architecture shows a reliable graph effect.
- Why LSO swings so much: in LSO fold 1 (seed 0) the GNNs fail on one study, GSE147740 (EPIC,
  PBMC, 1,024 samples). ElasticNet: MAE 2.21, median error -0.2. GCN on the gene/STRING graph:
  MAE 12.6, median error -12.7 (the whole study is predicted 12.7 years too young); GCN 8.8,
  RGCN 8.2. Hypothesis: a study-level shift in beta values that the linear model averages out but
  the GNNs amplify. Per-sample normalization is a candidate fix to test.
- LightGBM is worst under LSO (4.06) but best on the benchmark score. Trees cannot extrapolate
  past the training age range; LSO folds that hold out child-heavy studies hurt them, while the
  benchmark is mostly adults.

### Open questions

1. Reproduce GraphAge (reimplementation on its own split with several seeds, then under LSO)?
   Waiting for Leonardo. Using GraphAge's released weights (license unknown) also needs a decision.
2. GNN runs beyond the GCN used seed 0 only; LSO comparisons need 3 seeds to say more.
3. Is the GSE147740 failure a normalization issue (e.g., per-sample centering or quantile
   normalization) or a cell-type issue (PBMC vs whole blood)?

### Next steps

- Check GSE147740: beta-value distribution vs training studies; try per-sample normalization.
- Run the best GNNs (GraphSAGE, GAT, RGCN) on seeds 1-2.
- Update the proposal table (Graph-EN, LightGBM, tuned MLP and GCN).

## Session 4 - 2026-10-10: teammate ideas (cell mix, probe reliability), authors' code, GraphAge split

### What changed

- Teammate ideas (Anna): `src/cell_composition.py` (Houseman-style NNLS deconvolution, Reinius 450K
  and Salas EPIC references from the computage wheel; 6 cell types), `src/probe_reliability.py`
  (per-probe ICC from Sugden 2020, Zhang 2024, Bose 2014; pinned downloads with sha256 checks).
- `train_gnn.py`: per-model input settings `@cell=1` (cell proportions as covariates; GNNs get them
  as a sample-level shift of node states plus a linear term) and `@icc=real|shuffled` (reliability
  percentile: column weights r^gamma for ElasticNet, neighbor mixing for the new graph-smoothed
  ElasticNet `senet`, a per-layer reliability gate in `GNNClock`); `--sample-norm quantile`
  (`src/sample_quantiles.py`: each sample mapped through its own beta distribution onto the mean
  distribution of the inner-train rows). New optional parts start at zero, so with them a model has
  the same initial weights as without. (Correction, session 5: true for GNNClock, not for the MLP
  in this run; `mlp@cell=1` widened the first layer and drew other weights. Fixed in 33df5e6.)
- Authors' code (permission by email, 2026-10-10): clones in `../Data/external/code/`, runners and
  provenance in `third_party/`. `--mode train` runs their training loops unchanged, plus a
  per-epoch val/test log and `--resume`.
- GraphAge's data and split rebuilt (`src/kaggle_altumage.py`, `src/baselines_graphage_split.py`),
  with our baselines on it. `src/clock_consistency.py`: prediction agreement on same-person pairs.
- Each work package was checked by a separate reviewer agent; review fixes are committed.

### Results

- Cell composition: GSE147740 is labeled PBMC but is granulocyte-rich like whole blood (neutrophil
  about 0.7-0.8 by three fits; PBMC studies 0.01-0.04), so "PBMC vs whole blood" does not explain the
  GNN failure. Its whole beta distribution is shifted (NNLS raw sum 0.81; 11% of betas > 0.8 vs
  16-49% in other bulk studies), so its absolute cell estimates are unreliable.
- Cell proportions as covariates (3 seeds; MAE, random / LSO; change = with - without):
  ElasticNet 2.760 / 3.432 (+0.003 / +0.013), LightGBM 2.802 / 4.067 (-0.007 / +0.010),
  MLP 3.269 / 4.367 (+0.004 / +0.233), GCN 3.611 / 4.880 (+0.220 / +0.613). No model improves.
  (Session 5 review: the MLP pair was not init-paired, and the GCN loss sits mostly on sorted-cell
  samples whose standardized proportions reach 13.6 SD; rerun as v2 with clipping, see session 5.)
- Rerun noise: the same GCN (same settings and seeds) in the pilot run and in this run differs by
  0.62 +- 0.29 years under LSO (0.05 random); MLP 0.10 +- 0.21. ElasticNet is identical. So GCN
  LSO differences below about 0.6 years are within run-to-run noise. To check: a duplicate model
  inside one run, to separate GPU nondeterminism from code changes since the pilot.
- Probe reliability (descriptive): the 2,000 age-screened CpGs are mostly reliable (Zhang ICC
  median 0.78 vs 0.34 for all CpGs; 96% >= 0.4), mostly because they vary more within studies.
  After adjusting for age-effect strength, ICC barely relates to cross-study agreement of the age
  effect (partial rho 0.02-0.20; none inside the screened set).
- Authors' code: graphage-seq's released test predictions reproduce 3.149 (epoch with the lowest
  test MAE) and 3.192 (lowest validation MAE). GraphAge's released checkpoint gives 3.43-4.35 across
  5 study-file orders, not 3.207; the training graph depends on the Kaggle file order. A search
  over orders finds planted orders but not the published graph (10 printed edges, 4,558,878 edges),
  so the graph probably cannot be rebuilt from the public files. Our run in Li et al.'s file order
  gives 3.8450 / MSE 35.035 / R2 0.9491, the same as their table's "PNA-GNN" row.
- GraphAge split (756 test samples): ElasticNet 3.420, MLP 3-seed ensemble 3.156, pretrained
  AltumAge 3.710 (it saw about 59% of the test samples in training). On GraphAge's training size
  (80% subsets): ElasticNet 3.564 +- 0.045, MLP ensemble 3.305 +- 0.083 (GraphAge reports 3.207).
  Paired bootstrap SE between model families 0.09-0.11. Leave-study-out on the same data:
  ElasticNet 3.42 -> 5.82 (+2.4 years). At least 60 test samples have a related sample (twin or
  repeat) in training.
- Clock test-retest (189 replicate pairs): mean |pred A - pred B| for same-study replicates,
  random / LSO: ElasticNet 10k 1.31 / 1.38, LightGBM 1.60 / 1.60, MLP 1.95 / 1.94, GCN 1.98 / 2.12;
  rewired, random and empty graphs are no less consistent than the real graph.

### Interrupted: background queues stopped for low memory

- 04:53: the harness stopped all three queues. The cell run had finished; the next job
  (`--final` benchmark run with cell covariates) reached a 14.3 GB working set (training and
  benchmark matrices both memory-mapped) and free RAM fell to 3.6 GB. I stopped the leftover
  processes. Not run yet: cell_final, icc_linear, icc_gcn, cell_salas, qnorm, prior_s12, and the
  authors' training runs (GraphAge about 9 h, graphage-seq about 14 h). Restart only when asked.

### Open questions

1. Restart order: the cross-validation jobs first, the benchmark (`--final`) job last or alone.
2. Before publishing anything with the authors' code (Colab, blog), confirm that the permission
   covers redistribution.
3. Relabel GSE147740 and GSE96879 as granulocyte-containing in cell-type subset analyses?

### Next steps

- Probe-reliability runs (linear and GCN), Salas sensitivity, quantile normalization runs.
- A duplicate-model run to measure GPU nondeterminism directly.
- The authors' training runs, then report their selection rule vs validation-only selection.

## Session 5 - 2026-10-11: memory fix, code review of the input ideas, queue restart

### What changed

- Memory: reading column blocks of the memory-mapped matrices kept every touched page in the
  process working set (training 5.4 GB, benchmark 7.5 GB; the `--final` job held both and was
  stopped). `src/memmap_pages.py` drops the pages after each block (VirtualUnlock); `train_gnn.py`
  keeps X as a numpy memmap so this applies. A training job now peaks at about 2.3 GB (was 7 GB).
- Code review (workflow: 5 reviewers - leakage, linear models, GNN inputs, quantile normalization,
  analysis - and one verifier per finding). Confirmed and fixed (33df5e6):
  - `mlp@cell=1` was not init-paired with `mlp` (wider first layer, other random weights).
    MLPClock now takes covariates through zero-initialized weights, like GNNClock.
  - GCN with cells lost most on sorted-cell samples (standardized proportions up to 13.6 SD; random
    split, |z| > 5: GCN 4.33 -> 6.14 vs MLP 4.20 -> 4.42). New `--cov-clip` (SDs) and `@cell=skip`
    (covariates only in the linear skip).
  - Benchmark quantile normalization would distort samples that miss many CpGs (27K arrays: 92%
    absent; beta 0.05 -> about 0.6). `--final --sample-norm quantile` now refuses them.
  - `compare_inputs.py`: ties (|fold difference| <= 1e-4 y) counted apart from wins; a within-run
    duplicate (`gcn@lr=1e-3` = `gcn`) as noise floor; cell v2 rows; v1 rows kept in the table.
  - Refuted by the verifiers: Salas-reference leakage, the senet alpha range, and the qnorm
    reference-run choice. Minor, noted only: non-random missing values shift a sample's quantile
    map slightly (GSE51057, about -0.1 years).
- Queue (`queue10.sh`, scratchpad): icc_linear (running) -> icc_gcn (with the duplicate GCN) ->
  cell_v2 (`--cov-clip 3`; enet, lgbm, mlp, gcn with and without cells, `gcn@cell=skip`, one run)
  -> qnorm -> prior_s12 -> cell_salas -> cell_final (benchmark) -> the authors' GraphAge and
  graphage-seq training (wait for 12 GB free RAM).

### Results (added as jobs finish)

- Probe reliability, linear models (`gnn_pilot_icc_linear`, 3 seeds x 5 folds, 142 min; MAE
  random / LSO): ElasticNet 2.758 / 3.419; EN + reliability weights 2.773 / 3.404; EN + shuffled
  reliability 2.762 / 3.420; graph-smoothed EN (`senet`) 2.742 / 3.448; `senet` on the rewired
  graph 2.762 / 3.431; `senet` + reliability 2.750 / 3.415.
  - Reliability weights: validation kept gamma = 0 (plain ElasticNet) in 11 of 15 LSO folds and
    12 of 15 random folds, so the model equals ElasticNet in most folds. Change vs ElasticNet
    (positive = lower MAE): -0.016 +- 0.015 random (0 of 15 folds won, 4 lost), +0.015 LSO (1
    fold won, 11 tied; the whole LSO gain comes from one fold, seed 2 fold 2). Real vs shuffled
    reliability: -0.011 / +0.016. No useful effect. (The interim seed-0 reading, about 0.03
    worse in the random split, shrank to 0.016 worse over 3 seeds.)
  - Graph smoothing: helps a little in the random split (+0.016 vs EN, 10 of 15 folds; real graph
    vs rewired +0.021, 10 of 15) and is slightly worse under LSO (-0.029 +- 0.031 over seeds; 4
    folds won, 4 tied, 7 lost); under LSO the real graph is no better than the rewired one
    (-0.016 +- 0.026; 6 won, 6 lost). Validation chose smoothing (lambda > 0) on the real graph
    in 15/15 random and 11/15 LSO folds, on the rewired graph in 6/15 and 5/15. So held-out training studies favor the real
    graph, but that does not carry over to the test studies.
  - Under LSO, smoothing lowers MAE in 29 of 46 studies and raises it in 17. Three studies
    together exceed the net pooled loss (0.031 vs 0.029): GSE147740 (n = 1,024, +0.13 y per
    sample; 0.018 alone), GSE152026 (n = 519) and GSE184269 (n = 167, +0.28 y per sample). By
    age, smoothing helps only the < 20 group (-0.05 y).
- Queue reordered at 04:11 (Leonardo asked for the authors' trainings first): `queue11.sh` runs
  GraphAge training, then graphage-seq training, then icc_gcn (stopped at 12 of 30 outer folds;
  resumes), cell_v2, qnorm, prior_s12, cell_salas, cell_final. During GraphAge training free RAM
  fell to about 2.4 GB (Chrome 8.5 GB, League client 2.6 GB); no stop happened.
- GraphAge, full training with the authors' code (Spartan order graph, 150 epochs, one run, 7.95 h,
  peak RAM 9.5 GB): test MAE 3.258 at the epoch chosen by validation (epoch 50; the authors' rule
  picks the same epoch), 3.139 at the lowest-test epoch (88, reference only), 3.141 at the last
  epoch. Paper 3.207. One run on a different fold-2 split and graph comes close to the paper's
  value. On the same graph the released checkpoint gave 3.845, so the checkpoint-graph pairing is
  the most likely reason for the 3.43-4.35 range (a direct check needs the authors' graph). Same
  test set: MLP 3-seed ensemble 3.156 (all rows) / 3.305 +- 0.083 (GraphAge's training size),
  single MLP seeds 3.384 / 3.434, ElasticNet 3.420 / 3.564; one GraphAge run is within about 1-2
  paired SE of the MLP. Details in `third_party/README.md`.
- Claim check (workflow, 2 verifiers recomputing from the raw files): 22 of 31 claims confirmed;
  1 wrong (the learning-rate epoch) and 8 worded too strongly. All fixed above, in
  `third_party/README.md` and in `reports/related_work.md`.
- Queue change at 13:38: after Leonardo closed other apps (about 15 GB free), `queue12.sh` runs our
  jobs (icc_gcn, cell_v2, qnorm, prior_s12, cell_salas, cell_final; one at a time, each waits for
  6 GB free RAM) next to the graphage-seq training. Sharing the machine slows both (nvidia-smi spot
  checks showed the GPU at 98-100%, so probably GPU contention): graphage-seq epochs take about
  555-630 s instead of 314-360 s. Paused 15:47-19:30 at Leonardo's request (both
  processes suspended and resumed in place); the 13,480 s fold time of `gcn@lr=1e-3` (LSO, seed 2,
  fold 4) includes the pause.
- Probe reliability, GCN (`gnn_pilot_icc_gcn`, 3 seeds x 5 folds; MAE random / LSO): ElasticNet
  2.758 / 3.419; GCN 3.452 / 5.145; the same GCN fitted a second time in the run (`gcn@lr=1e-3`,
  same settings and initial weights) 3.482 / 4.983; GCN + reliability gate 3.480 / 4.776; GCN +
  shuffled reliability 3.455 / 4.708.
  - Re-fit noise under LSO is large. The duplicate GCN differs from the first fit by 0.162 +- 0.319
    (seed SD) in pooled MAE, and single folds differ by up to 3.2 years (seed 2 fold 1: 8.38 vs
    5.22). Across runs, plain GCN under LSO gave 4.267 (`gnn_pilot_cell`), 4.889 (`gnn_pilot`),
    4.983 and 5.145 (this run): a range of 0.88 years for the same settings. In the random split the
    four fits span 3.392-3.482.
  - Reliability gate vs plain GCN: LSO +0.369 +- 0.839 (8 of 15 folds won), random -0.028 +- 0.086.
    Real vs shuffled reliability: LSO -0.068 +- 0.247 (real wins 9 of 15 folds), random -0.025 +-
    0.058. The reliability scores have no detectable effect (real is no better than shuffled). The
    LSO gain of the gate itself comes from seed 2 only (per seed -0.17, -0.05, +1.34; in seed 2
    both gated fits beat both plain fits by more than 1 year), so 3 seeds cannot tell whether the
    gate helps under LSO.
  - Where the LSO noise comes from: per-study MAE of near-identical GCN fits disagrees most on
    GSE147740 (n = 1,024; seed 0: 7.19, 5.27, 11.08, 6.97 for the four GCN variants vs ElasticNet
    2.21) and on small studies such as GSE130748 (n = 37). In 92 of 138 study-seed cells every GCN
    variant has a higher MAE than ElasticNet.
  - Consequence: under LSO, a same-run duplicate differs by 0.16 +- 0.32 (up to 0.41 per seed), and
    plain GCN fits from three runs (different code versions) span 0.88 years. With 3 seeds, GCN
    differences below about 0.4 years are within the measured re-fit noise, and differences up to
    about 0.9 years need the same sign in every seed before they mean anything. In the random split
    the floor is about 0.1 years. Earlier LSO readings: plain GCN vs no-edge GCN in the pilot (GCN
    worse by 0.28 +- 0.45, mixed signs) is within the noise. GCN + cells v1 (-0.613 +- 0.301) is
    worse in all 3 seeds and also in the random split (-0.22, beyond the 0.1 floor), so it is likely
    a real loss (the unclipped covariates found in the code review).
  - Claim check (workflow, 2 verifiers recomputing from the raw files): all numbers confirmed; the
    free-RAM figure (14 -> 15 GB) was wrong, the GPU-bottleneck claim had no logged evidence, and
    three conclusions were worded too strongly. Fixed above.
- Low-memory stop (between 19:45 and 20:43; free RAM 3.9 GB at 20:43, with about 10 GB held by
  another project's Python jobs): Claude Code stopped its background tasks for `queue12.sh` and the
  waiters. Only the task wrappers stopped: the `queue12.sh` bash process and the Python jobs kept
  running (I first reported the queue as stopped; that was wrong). The queue finished cell_v2
  (23:37), qnorm (02:19), prior_s12 (02:56) and cell_salas (04:04) and started cell_final at 04:04.
- Cell proportions on the benchmark (`gnn_final_cell`, `--final`, 3 seeds, 10.8 min; queue12 done
  04:15; ComputAgeBench score, mean +- SD over seeds): ElasticNet 12.64 +- 2.92 -> with cells
  12.30 +- 2.87 (per seed -1.11, 0.00, +0.07); LightGBM 15.91 +- 1.76 -> 15.44 +- 1.83 (+0.04,
  -1.19, -0.26). Healthy-control MedAE barely moves (ElasticNet 3.46 -> 3.46, LightGBM 3.28 ->
  3.37). The plain models in this run reproduce `gnn_final` exactly. Cells do not raise the score.
  `results/benchmark/` and `fig_benchmark.png` now also list the `[cell]` rows.
- Overnight runs analyzed by a workflow (one analyst per idea, one verifier per analyst
  recomputing every claim from the raw files; 4 numbers or labels were wrong and 6 claims too
  strong; all fixed below). MAE in
  years, 3 seeds x 5 folds, change = reference - model (positive = helps).
- Determinism (new): ElasticNet, LightGBM and the MLP give bit-identical predictions within one
  code version (the MLP in `gnn_pilot_cell` and `gnn_pilot_cell_v2` is identical). Only the GCN
  varies between fits (v1 vs v2 plain GCN: 3.3 years per sample under LSO). So the 0.095 "MLP in
  two runs" floor measures code changes since the pilot, not GPU noise. `compare_inputs.py` now
  uses the same-code cell v2 run as the MLP and GCN reference for normalization.
- Cell proportions v2 (`gnn_pilot_cell_v2`, clipped at 3 SD, init-paired, 243 min) and Salas
  reference (`gnn_pilot_cell_salas`, 68 min), random / LSO:
  - ElasticNet -0.001 / -0.009 and LightGBM +0.006 / -0.011: a precise null (deterministic).
    ElasticNet + cells is slightly worse in 8 of 9 non-tied LSO folds.
  - MLP -0.019 / -0.189 +- 0.322 (LSO per seed +0.108, -0.532, -0.143). Because the MLP is
    deterministic, its per-study losses are input effects: GSE56105 (n = 614) and GSE130748 get
    worse in all 6 seed comparisons (v1 and v2).
  - GCN, node shift + skip: +0.027 / -0.228 +- 0.517 (mixed signs). Skip only: +0.073 / +0.004
    +- 0.841; the random gain is mostly a weak v2 plain GCN (vs the mean of 5 plain fits: +0.031).
  - v1 -> v2: the random-split GCN loss (-0.220) is gone (+0.027). But 59% of the v1 loss was on
    bulk samples with |z| <= 3, whose test inputs clipping does not change, so the fix (one fit
    each) acts through training or is re-fit noise.
  - Correction to the session-5 review: per-fold standardized proportions reach |z| 15.2 (random)
    and 30.8 (LSO); the 13.6 SD figure came from standardizing over all 7,418 rows.
  - Salas vs Reinius: differences <= 0.025. Every GCN variant loses to ElasticNet in 15/15 folds in
    both protocols. Bottom line: drop cell proportions as a model input (precise null for the
    linear and tree models; for MLP and GCN only effects above about 0.5-0.9 years are ruled out).
- Quantile normalization (`gnn_pilot_qnorm`, 162 min):
  - Leakage audit (both agents, code read and re-run of the project's selection code): the target
    distribution is the mean quantile function of inner-train rows; CpG screen, imputation and
    scaling are fit on normalized inner-train rows; each test sample uses only its own quantiles.
    No test statistic enters. Two label-free caveats: the common CpG set is defined by presence in
    all 46 studies (shared by all runs), and the idea came from LSO test-fold failures, so this is
    exploratory until checked on held-out data.
  - ElasticNet 2.758 / 3.419 -> 2.616 / 3.106: +0.142 +- 0.021 random (15/15 folds), +0.313 +-
    0.147 LSO (per seed +0.151, +0.351, +0.437; 13/15). LightGBM 2.809 / 4.057 -> 2.747 / 3.628:
    +0.062 / +0.429 +- 0.166 (13/15). Both references are deterministic, so these are exact.
  - MLP (same-code reference): -0.139 random (all seeds worse), +0.287 LSO (per seed -0.002,
    +0.299, +0.565). GCN: -0.057 / +0.765 +- 1.025 vs the same-code run; the normalized GCN is lower
    than every unnormalized fit in each LSO seed, but only by 0.07-0.14 against the best one.
  - The random-vs-LSO gap shrinks: ElasticNet 0.661 -> 0.490 (seed 0 barely changes), LightGBM
    1.248 -> 0.881.
  - Ranking inside the run: ElasticNet, LightGBM and MLP are 1st-3rd in every protocol and seed;
    GCN and gene/STRING GCN swap places; rewired GCN is last in 5 of 6. LSO: 3.106, 3.628, 3.847,
    4.137, 4.136, 4.450. Under LSO GCN beats its rewired graph by 0.313 +- 0.172 (same sign in all
    seeds), but same-run duplicate fits differ more per fold
    (0.72) than GCN and rewired do (0.47), and the sparse gene/STRING graph beats rewired by the
    same margin, so "a shuffled dense graph hurts" fits as well as "the real graph helps".
  - Where the ElasticNet LSO gain comes from: 34 of 46 studies improve; 5 studies give 71%;
    GSE130748 (n = 37, ages 70-83) alone gives 0.052 (bias +15.4 -> +1.5). 0.240 of the 0.313 is
    within-study error.
  - GSE147740: ElasticNet gets worse (2.67 -> 3.03, bias +1.42 -> +2.63), LightGBM better (2.91 ->
    2.51). The normalized GCN (3.71) is inside the range of unnormalized GCN fits (3.54-6.79), so
    this does not show that the beta shift caused the GNN failure. But none of 9 normalized GCN-type
    fits exceeds MAE 5.14 on this study, while 9 of 20 unnormalized real-graph GCN/RGCN fits exceed
    7: fewer failures, cause not proven.
  - Normalization changes about 946 of the 2,000 selected CpGs, so the effect mixes rescaled inputs
    with a different CpG set.
- Gene/STRING prior GCN, 3 seeds (`gnn_pilot_prior` seed 0 + `gnn_pilot_prior_s12` seeds 1-2, 38
  min): random 3.486 +- 0.037, LSO 4.983 +- 0.639 (5.422, 5.278, 4.250). Worse than ElasticNet and
  LightGBM in every seed (LSO +0.69 to +2.20 vs ElasticNet; 1/15 folds won). Against plain GCN the
  sign changes across seeds; the init-paired seed-0 comparison is 5.422 vs 5.265 (within noise).
  GSE147740 gives most of the gap in seeds 0-1 (study MAE 12.62, 10.96, 2.57; bias -12.7, +10.9,
  +0.5); validation did not flag those folds (val 3.35 vs test 9.91). This failure is shared by the
  GCN family, not specific to the prior. The rewired prior exists for seed 0 only (4.322 vs 5.422,
  driven by the GSE147740 fold). The prior graph is sparse: 2,353-3,344 edges per fold and 34-41%
  of CpGs without edges. Under normalization it equals the plain GCN (4.136 vs 4.137) and is
  worse than MLP, LightGBM and ElasticNet in every seed. No prior-specific effect is shown.

- Benchmark check of normalization (started 04:42): `train_gnn.py --bench-drop-low-coverage`
  leaves out benchmark samples with < 95% of the common CpGs observed (380 samples in 5 studies:
  the three 27K studies plus GSE156994 (450K) and GSE214297 (EPIC); corrected in session 6) instead of stopping; `benchmark_eval.py --samples-from <run> --out-tag <tag>` scores
  every clock on the same samples (default output unchanged, checked). The run
  (`gnn_final_qnorm`: enet, lgbm, mlp, gcn) finished seed 0 and was stopped at 04:47 by Claude
  Code's low-memory stop during seed 1 (this time the Python job itself ended; graphage-seq kept
  running). Not restarted. Interim, seed 0 only, 2,613 healthy controls, raw -> normalized:
  healthy-control MedAE ElasticNet 3.49 -> 3.25, LightGBM 3.57 -> 2.70, MLP 3.93 -> 3.76, GCN
  3.80 -> 4.10; total score ElasticNet 12.85 -> 10.85 (AA1 14 -> 11), LightGBM 12.58 -> 13.82,
  MLP 9.84 -> 8.26, GCN 6.51 -> 10.48. One seed; wait for seeds 1-2. (Seeds 1-2 ran in session
  6; the 3-seed results in `results/benchmark_qnorm/` replace the interim files.)

### Open questions

1. Make quantile normalization the default? It is the largest input effect so far, but it was
   chosen after looking at LSO test folds. Confirm on held-out data first: the benchmark (needs
   450K/EPIC-only scoring, since 27K samples are refused) or new outer seeds.
2. Separate the two parts of the normalization effect: raw selection with normalized values, and
   normalized selection with raw values.
3. GCN re-fit noise under LSO: more seeds, or ensembles of re-fits, before any GCN-variant claim.

### Next steps

- graphage-seq training (epoch 90 of 150 at 04:10): summarize its selection rules when it ends.
- Proposal: update the numbers (input ideas mostly null; normalization as an exploratory finding).

## Session 6 - 2026-10-12: normalization on the benchmark (3 seeds), graphage-seq rerun, normalization parts

### What changed

- Standing rule from Leonardo (about 15:00): after a low-memory stop, wait about 10 minutes, check
  which jobs survived, and resume them without waiting for a reply. Queue scripts gate each step on
  free RAM (checked every 10 minutes) and retry a killed step after 10 minutes.
- `gnn_final_qnorm` seeds 1-2 ran at 15:00 (one process per seed, 2.2 min each) and were merged
  with seed 0 (04:42); `config.json` records the merge.
- New `src/benchmark_paired.py`: two runs compared on the same benchmark healthy controls
  (per-sample error averaged over seeds; 95% interval from a bootstrap over studies; per seed; per
  study) -> `results/benchmark_qnorm/paired_hc*.csv`.
- `train_gnn.py --qnorm-part {both,selection,values}`: normalize for the CpG screen only (models
  see raw values) or for the model inputs only (raw screen). Default unchanged: one LSO fold of
  ElasticNet, LightGBM and MLP with `--qnorm-part both` is bit-identical to `gnn_pilot_qnorm`.
  `compare_inputs.py` has rows for the two parts. Runs: `gnn_pilot_qnorm_sel`, `gnn_pilot_qnorm_val`
  (LSO and random), `gnn_final_qnorm_sel`, `gnn_final_qnorm_val` (benchmark; scored in
  `results/benchmark_qnorm_parts/`, `benchmark_paired.py --suffix`), and `gnn_final_raw_now` (raw MLP
  and GCN final fits with the current code, as a reference check; `benchmark_paired.py --samples-from`).
- `third_party/run_graphage_seq.py --mode infer`: per-sample predictions of a finished training
  run's checkpoints, made by the authors' own evaluation function; it reproduces the logged
  validation and test MAE of all four checkpoints to within 6e-7 years. `--tag` names a further
  run without overwriting the first one's files. New `third_party/graphage_seq_retrain_compare.py`
  and `figures/fig_graphage_seq_retrain.png`.
- `results/benchmark_qnorm_partial/` and `figures/fig_benchmark_qnorm_partial.png` (seed-0 interim)
  removed; replaced by `results/benchmark_qnorm/` and `figures/fig_benchmark_qnorm.png`.

### Results

- Benchmark check of quantile normalization, 3 seeds (`benchmark_eval.py --runs gnn_final
  gnn_final_qnorm --samples-from gnn_final_qnorm --out-tag _qnorm`): 10,024 benchmark samples
  (the 380 samples with < 95% of the common CpGs observed are left out for every clock: all 145
  27K-array samples (GSE49909, GSE56606, GSE62867), the 219 450K samples of GSE156994 and the 16
  EPIC samples of GSE214297; this also removes 217 healthy controls and 5 tasks, 4 AA2 and 1 AA1),
  2,613 healthy controls in 36 studies.
  Raw -> normalized, mean (SD) over seeds:

  | Model | Total score | AA2 (of 37) | AA1 (of 23) | HC MedAE | HC bias |
  |---|---|---|---|---|---|
  | ElasticNet | 12.33 (2.21) -> 12.60 (1.59) | 5.67 -> 6.67 | 12.33 -> 11.00 | 3.28 -> 3.24 | 1.51 -> 1.49 |
  | LightGBM | 14.93 (2.26) -> 14.31 (1.03) | 7.33 -> 7.00 | 12.33 -> 10.33 | 3.07 -> 2.66 | 1.21 -> 0.77 |
  | MLP | 10.34 (3.63) -> 8.16 (0.15) | 4.67 -> 4.00 | 14.00 -> 11.67 | 4.04 -> 3.58 | 2.46 -> 2.26 |
  | GCN | 7.17 (3.54) -> 9.93 (0.50) | 4.33 -> 6.33 | 15.33 -> 13.33 | 4.72 -> 4.31 | 3.90 -> 3.10 |

  Published clocks on the same samples: PhenoAge 16.00, Horvath 2013 15.00, Horvath skin & blood
  13.44, Hannum 2.62.
  - Healthy-control MAE, paired (`benchmark_paired.py`; each sample's absolute error averaged over
    the 3 seeds; 95% interval from 2,000 bootstraps over the 36 studies; differences are
    normalized minus raw, so negative = better):
    LightGBM 4.71 -> 4.04, -0.66 [-1.26, -0.20], lower in every seed (-1.03, -0.59, -0.38), 23 of
    36 studies better (MedAE -0.45 [-1.15, -0.02]). ElasticNet 4.93 -> 4.90, -0.03 [-0.37, +0.19]
    (seeds -0.21, -0.01, +0.13). MLP 5.81 -> 5.89, +0.08 [-0.95, +1.15] (seeds +0.90, -1.68,
    +1.02). GCN 6.97 -> 6.64, -0.34 [-0.86, +0.09] (seeds -1.09, -1.00, +1.08).
  - So on held-out benchmark studies only LightGBM's MAE gain is confirmed (its interval excludes 0;
    its LSO gain was 0.43 years). For ElasticNet the benchmark change is near zero (-0.03 [-0.37,
    +0.19]); the interval just reaches an LSO-sized gain (0.31), so the benchmark neither confirms
    nor rules out its LSO gain. MLP and GCN are mixed. LightGBM's total score does not improve
    (14.93 -> 14.31).
  - Total score: no model improves in every seed (per seed: ElasticNet -2.0, +3.1, -0.3;
    LightGBM +1.2, -1.5, -1.6; MLP -1.6, +1.0, -6.0; GCN +4.0, +5.5, -1.2). The seed-to-seed SD of
    the score is smaller after normalization for all four models (3 seeds only).
  - AA1 hits (one-sample test that a condition group's mean age acceleration is above 0; no
    controls) drop in 9 of 12 model-seed pairs. Over the 12 pairs, 43 task hits are lost and 20
    gained. The losses are mostly rheumatoid arthritis (GSE137593, GSE137594, GSE138653,
    GSE176168, GSE228104; 28 losses) and multiple sclerosis (GSE103929, GSE112596, GSE43976; 9
    losses) groups, whose mean acceleration mostly moves from positive to near zero or negative.
    Some HIV tasks (GSE185390, GSE53841, GSE185389) are gained. Without controls an AA1 task
    cannot separate a disease effect from a study-level offset, and normalization removes some
    study-level offsets, so these flips do not show whether normalization loses biology. AA2
    (condition vs controls of the same study), mean change in tasks passed: ElasticNet +1.0, GCN
    +2.0, LightGBM -0.33, MLP -0.67.
  - The table's HC MedAE is the mean over seeds of each seed's MedAE (`benchmark_eval.py`); the
    paired numbers use seed-averaged errors, so the two differ slightly.
  - `enet+gcn` equals `enet` exactly in the benchmark tables: validation picked "no correction"
    (epoch -1) in all 3 seeds of `gnn_final`.
- graphage-seq: one full retraining with the authors' script, on their split, graph and seed
  (150 epochs, 21.9 h including a 3.7 h pause during epoch 30; peak RAM 9.5 GB). Details in
  `third_party/README.md`. Test MAE 3.471 at the epoch chosen by validation (the authors' rule
  picks the same epoch, 37), 3.300 at the lowest-test epoch (54), 3.305 at the last epoch; the
  authors' run gives 3.192, 3.149 and 3.152. The two runs start almost the same (epoch-1 training
  loss: ours 788.606, theirs 788.553) and drift apart; the learning-rate scheduler, driven by the noisy
  validation MAE, first cut the rate at epoch 31 in our run vs 54 in theirs, and our final
  training MAE is 2.87 vs 1.85. Per sample (last epoch vs their released predictions): +0.157 MAE
  (paired SE 0.061 over rows, 0.077 over studies), predictions differ by 1.32 years on average.
  On the same test rows our AltumAge-style MLP gives 3.156 as a 3-seed ensemble and 3.384 as a
  single seed (mean of 3), trained on all 2,951 training rows; at about graphage-seq's training
  size (80% subsets, 2,360-2,361 rows) the ensemble gives 3.305 +- 0.083. One run per side cannot
  show how typical either number is.
- Normalization split into its two parts (`--qnorm-part`; `gnn_pilot_qnorm_sel`: CpG screen on
  normalized values, models see raw values, i.e. the normalized run's CpG set; `gnn_pilot_qnorm_val`:
  raw screen, i.e. the raw run's CpG set, with normalized values; ElasticNet, LightGBM, MLP; 3 seeds x
  5 folds x 2 protocols; 15 and 13 min). Gain in MAE (reference - model, years), LSO / random, with
  the same references as the full comparison (`compare_inputs.py`):

  | Model | Full normalization | Screen only | Inputs only |
  |---|---|---|---|
  | ElasticNet | +0.313 / +0.142 | +0.062 / +0.015 | +0.328 / +0.109 |
  | LightGBM | +0.429 / +0.062 | +0.049 / +0.020 | +0.215 / +0.022 |
  | MLP | +0.287 / -0.139 | -0.427 / +0.068 | +0.218 / -0.067 |

  - ElasticNet: normalized values alone give the whole LSO gain, in every seed (inputs only
    +0.166, +0.402, +0.417 vs full +0.151, +0.351, +0.437; 14 of 15 folds). The changed CpG set adds
    little (+0.062, 7 of 15 folds).
  - LightGBM: neither part alone gives the full gain. Per LSO seed: full +0.456, +0.581, +0.252;
    inputs only +0.332, +0.342, -0.029; screen only +0.089, +0.008, +0.049. So in seeds 1-2 the
    two parts together give about 0.23 more than their sum.
  - MLP: normalized inputs help under LSO (+0.218 +- 0.227); the normalized CpG set with raw values
    hurts in LSO seeds 1-2 (-0.369, -0.907), mostly through GSE147740 (study MAE 7.52 +- 5.51 vs
    3.47 for the raw run).
- The two parts on the benchmark (`gnn_final_qnorm_sel`, `gnn_final_qnorm_val`: final fits, 3
  seeds, ElasticNet, LightGBM, MLP; same 10,024 samples; `results/benchmark_qnorm_parts/`).
  Healthy-control MAE vs raw, paired as above (normalized minus raw; negative = better):

  | Model | Full normalization | Screen only | Inputs only |
  |---|---|---|---|
  | ElasticNet | -0.03 [-0.37, +0.19] | -0.36 [-1.16, +0.06] (-0.52, -0.29, -0.28) | +0.17 [-0.20, +0.53] (+0.27, +0.06, +0.18) |
  | LightGBM | -0.66 [-1.26, -0.20] | -0.24 [-0.45, -0.08] (-0.47, -0.03, -0.21) | -0.41 [-0.94, -0.06] (-0.60, -0.31, -0.33) |
  | MLP | +0.08 [-0.95, +1.15] | -0.89 [-1.56, -0.42] (-0.66, -2.15, +0.14) | +0.04 [-0.91, +1.02] (+0.46, -0.59, +0.26) |

  (per seed in parentheses after the interval). The intervals resample studies on seed-averaged
  errors, so they leave out fit-to-fit variation, which is large for the neural nets. Total scores
  stay within seed noise (ElasticNet 12.33 raw, 12.77 screen only, 12.44 inputs only; LightGBM
  14.93, 14.98, 14.29; MLP 10.34, 11.14, 10.22).
  - Reference check (`gnn_final_raw_now`: raw MLP and GCN final fits with today's code): the MLP
    is bit-identical to the `gnn_final` MLP (all 3 seeds, 31,212 predictions), so the raw MLP
    reference is same-code. The GCN is not reproducible between fits: the refit changes
    healthy-control MAE by -0.34, -0.29, +0.67 per seed (mean +0.015 [-0.38, +0.34];
    `paired_hc_refit_noise.csv`). The normalized GCN's change (-0.34; per seed -1.09, -1.00,
    +1.08) is within this refit noise.
  - LightGBM is the one consistent case in MAE: under LSO and on the benchmark healthy controls both
    parts lower the MAE on average (under LSO the screen only slightly, +0.049, and inputs only
    +0.332, +0.342, -0.029 per seed, 9 of 15 folds), and the full normalization lowers it most. Its
    benchmark total score does not improve (14.93 -> 14.31; AA1 12.33 -> 10.33).
  - ElasticNet: under LSO the normalized inputs give the gain and the CpG set adds little; on the
    benchmark the pattern is the other way round (inputs only slightly worse in all 3 seeds, screen
    only better in all 3), and neither interval excludes 0.
  - MLP: the normalized CpG set with raw values hurts under LSO (GSE147740). On the benchmark
    controls it is lower on average (-0.89) but not in every seed (-0.66, -2.15, +0.14); most of
    that comes from seed 1, where the raw MLP fit is poor (HC MAE 7.06 vs 5.54 and 4.82; bias
    +3.92). Without seed 1 it is -0.26 [-0.64, +0.18].
  - These are 9 exploratory comparisons chosen after the LSO results; with 95% intervals one could
    exclude 0 by chance. What holds up in both evaluations is the lower MAE of LightGBM with full
    normalization (LSO MAE and benchmark healthy-control MAE; not the benchmark score).

### Open questions

1. Normalization: keep it as an option for LightGBM-type models rather than the default for all?
   For ElasticNet the LSO and benchmark results disagree on which part matters; for the MLP the
   benchmark comparison is too noisy to tell (one poor raw fit drives it).
2. graphage-seq: how large is the run-to-run spread of the authors' script? A second rerun
   (`--tag _r2`) started at 15:40 (about 18 h).
3. Do the AA1 changes under normalization reflect study offsets or biology? AA1 tasks have no
   controls, so they cannot tell; AA2 tasks compare with controls of the same study and are less
   exposed to study offsets.

### Next steps

- When the graphage-seq rerun `_r2` ends: `run_graphage_seq.py --mode infer --tag _r2` (queued) and
  `graphage_seq_retrain_compare.py --tag _r2`; report the spread of the three runs.
- Proposal (due Oct 20): input ideas mostly null; normalization lowers LightGBM's MAE under LSO
  (+0.43 years) and on the benchmark healthy controls (-0.66 [-1.26, -0.20]) but not its benchmark
  score (14.93 -> 14.31); other models inconsistent; still exploratory (the idea came from LSO test
  folds, and LightGBM is 1 of 4 models checked); graph question unchanged (GCN family below
  ElasticNet and LightGBM under LSO).

## Session 7 - 2026-10-12 (evening): team update page, graphage-seq MIT copy and checkpoint

### What changed

- Team update for new teammates: first drafted as a PDF, then (at Leonardo's request) published as a
  web page with charts and diagrams: https://claude.ai/artifact/68s1HRxtY8ozrDRiE44W9H (private until
  shared; source `reports/team_update/team_site.html`, see the README there).
- Claim check of the update (workflow: 4 section checkers recomputing from `results/`, one skeptic
  per section, one new-teammate critique): 481 numeric claims checked, 34 confirmed problems, all
  fixed in the page. Most were wording; the substantive ones: `--final` benchmark models are fit on
  about 5/6 of the training cohorts (6,003-6,152 samples) with the other 1/6 as validation and no
  refit (LOG session 2 said "trained on all 7,418"; corrected there); the cross-validation MLP is
  `MLPClock` (256-64, ReLU), not AltumAge-style (that one is only used on GraphAge's split); the
  co-methylation graph keeps 10 partners per CpG before symmetrization (mean degree about 17.7);
  the 3-seed GCN pilot used one seed per model, so a GCN and its controls were not init-paired
  there; the tuned MLP's LSO MAE is 3.91 (3.9146), not 3.92 (corrected in session 3's table); the
  test-retest numbers are for the 119 same-study replicate pairs.
- graphage-seq: Yao Li (author) added an MIT license to a cleaned-up copy of the code,
  github.com/anonymous-26-coder/seq-graph-aging (commit f3b3f1c, cloned to
  `../Data/external/code/seq-graph-aging`), and shared the authors' trained checkpoint by email.
  The checkpoint now lives in `../Data/external/graphage_seq_authors_checkpoint/` with a
  `manifest.json`; the 260 MB epoch-150 file was reduced to 87 MB by dropping the Adam state (the
  rule: no checkpoint over 100 MB in the synced folder); two GraphAge files in the shared folder
  were byte-identical to the Kaggle checkpoint and were not kept; macOS metadata dropped.
- `third_party/make_local_copies.py` also writes `seq-graph-aging_local/` (same 4 path edits);
  `run_graphage_seq.py --source seq-graph-aging` runs it (`--mode infer` only); the final call is
  now found with a regex and dedented. The default path is unchanged (same local copy sha256, same
  cut point, same final-call text).
- Queue `run_seq_checks.sh` (scratchpad; starts after the r2 queue): `--mode infer --tag _mitcode
  --source seq-graph-aging` on the first run's checkpoints, and `--mode infer --tag _authorsckpt` on
  a staged copy of the authors' checkpoint (`third_party_runs/graphage_seq_authors_release`).
- A Gmail reply draft to Yao (not sent) in Leonardo's thefinestartist.com mailbox: may we use the
  weights publicly; is the paper's PNA-GNN 3.845 row the GraphAge checkpoint evaluated or
  retrained; RelAge-GNN license; and the history-list bug below.

### Results

- MIT copy vs the code we ran (workflow: static AST diff of all 16 shared files, a run of both
  versions on synthetic data, one skeptic per part; both skeptics agreed): the same computations
  (split, features, graph, model, loss, optimizer, scheduler, checkpoint rules and files; byte-
  identical metrics CSV and state_dicts on synthetic data from the same random state). Two
  differences: (1) the original runs module-level shape checks between seeding and building the
  model, the copy does not, so the same seed gives other initial weights (parameter hashes differ);
  (2) `train_losses = val_maes = test_maes = []` makes one shared history list (results and weights
  unaffected). None of our reported numbers changes.
- The authors' checkpoint loads with `weights_only=True`, matches our model (21,690,373
  parameters), and its stored degree histogram equals the one of our rebuilt graph: our rerun used
  the authors' graph. Its metrics CSVs equal the copies in commit 7dd72fe.
- Second rerun (r2), interim at epoch 85 of 150: validation picks epoch 41 (test MAE 3.416; first
  run 3.471 at epoch 37; authors 3.192 at epoch 56); first learning-rate cut at epoch 30 (first run
  31, authors 54); epoch-1 training loss 788.637 (first run 788.606, authors 788.553).

### Open questions

1. GraphAge permission: resolved. The connected Gmail showed only Prof. Rahman's holding reply of
   2026-10-12, but Leonardo confirmed (2026-10-12, late evening) that both author groups gave
   permission.
2. May we redistribute the graphage-seq weights (Colab, blog)? Asked in the draft.

### Next steps

- After r2 (about 05:00 on 13 Oct): `graphage_seq_retrain_compare.py --tag _r2`, the two inference
  checks, then the spread over three runs in `third_party/README.md`, `related_work.md` and the
  team page.
- Proposal update (due 20 Oct).

## Session 8 - 2026-10-13: proposal draft as a Google Doc

### What changed

- First full draft of the proposal, as a Google Doc in Drive > CS224W > Projects:
  "CS224W Proposal - Do Graphs Help Epigenetic Clocks? (draft)",
  https://docs.google.com/document/d/1JoEhqKJzDvQaFCihtO_0ZBNw9o6pjeH9Hh8HEeI3SK4/edit.
  Team line: Anna (achukaev@), Taehwan (taehwan@), Zhiyun (zr92@), alphabetical by first name.
  Sections: application and question; data, task and metrics; graphs and models (Figure 1: split
  protocols + GNNClock, Eqs. 1-3 from `src/gnn_models.py`); preliminary results (Table 1); plan to
  Nov 10 and Dec 10; 30 references. NeurIPS page geometry (Letter, 5.5 in text width, Times 10 pt).
- Build files in `reports/proposal/gdoc_build/` (text in `content.py`, figure script, .docx builder,
  verification results; see its README). `references.bib`: "Sparsity is all you need" updated to the
  journal version (Brief Bioinform 27(4):bbag425, 2026; checked on the OUP page) and 6 new entries
  (erdos1959, hamilton2017graphsage, levine2018phenoage, sundararajan2017ig, ying2019gnnexplainer,
  kokhlikyan2020captum).
- Course format check: the project description (4.1) asks for "the NeurIPS'22 style file", about 2
  pages without references, no abstract; it never says LaTeX, but that style file exists only as a
  LaTeX package (the NeurIPS page says "You must use the NeurIPS 2022 LaTeX style file").

### Verification

- Round 1 (workflow, 8 section checkers + one skeptic per finding, 45 agents): 357 claims checked as
  correct, 37 findings, 33 confirmed or partly. Main fixes: the published GNN clocks do not use
  gene-interaction (STRING) edges (now "co-methylation, genomic position or shared genes"); split
  citations ([6, 7] GNNs vs simpler models, [6, 8] randomized priors); AA1/AA2 pass rule; figure
  "same seed" vs the pilot's unpaired seeds (note c); probe reliability was never an input feature;
  the GCN refit-noise rule applies to the GCN only; integrated gradients and the GenAge/CellAge test
  already ran (null, all p > 0.09) and IG now has its method citation; the signed Laplacian is our
  variant of Li and Li; length (table cut from 17 to 11 rows, text trimmed).
- Round 2 (3 checkers + skeptics, 12 agents): 171 claims correct, 9 findings, all applied ("best of
  the four published clocks we scored", the 0.9-year same-sign rule, BH p < 0.05, low-power caveat,
  Graph-EN range is for the co-methylation graph, signed Laplacian marked as ours, bib entries).
- Body: 1,177 words without the 3 display equations (1,208 with them), 1 figure, 1 table, 30
  references. Rendered in Google Docs the body runs about 2.6 pages (4 pages with references);
  "aim for 2 pages" would need about 700 words or a smaller table/figure. Left to the team.

### Problems on the way

- Upload with the Drive connector (`create_file`, base64 .docx, about 104k characters) failed
  ("not a valid base64 string"); no file was created. Drive for desktop did not sync new local files
  within about 35 minutes (the Drive copy of `references.bib` was still the Oct 10 version), so the
  .docx was uploaded through the Drive web page (Chrome extension: file input + drop event), opened in
  Docs and converted with File > Save as Google Docs. The intermediate .docx is still in the Projects
  folder (id 1c1Rh_xcPGiUd6ZJCdvyanbANeEvIBw0v); not deleted.
- The .docx column widths did not survive the import; set by hand in Docs (1.9 + 4 x 0.9 in) and the
  header row pinned (the table breaks across pages 2-3).
- Sharing: nothing was shared, but the Projects folder is shared, so the doc inherits edit access
  for achukaev@stanford.edu, zr92@stanford.edu and leonardokim@google.com.

### Open questions

1. Final format: submit a PDF from the Google Doc, or port to `proposal.tex` (neurips_2022) at the end?
2. Length: keep about 2.6 pages, or cut to 2 (about 700 words, or drop Table 1 rows / shrink Figure 1)?
3. Full names for the author line (only first names were given).
4. Trash the intermediate .docx in the Projects folder?

### Next steps

- Team review of the draft; then port to LaTeX or export the PDF, and submit by Oct 20, 11:59pm PT.
- graphage-seq r2 rerun and the two checkpoint checks (paused/queued from session 7) when resumed.

## Session 9 - 2026-10-14/15: readiness plan, second reruns, P0 protocol, P1 started

### What changed

- Readiness workflow (wf_f667e56f-130, 9 agents): `reports/plan/plan_real_question.md` and
  `readiness_surveys_2026-10-14.json`. Answer: the real question can be answered with the data on
  disk (55.7 of 100 GB); the limits are code and GPU time. Priority list P0-P10 (P1-P9 about
  145-185 GPU-h). Decisions for Leonardo listed there; the defaults are in use until he answers.
- Per Leonardo (2026-10-14): use the related papers' public code (including RelAge-GNN) without
  waiting for author replies (memory note). RelAge-GNN's 7 non-LFS files downloaded to
  `../Data/external/code/RelAge-GNN/` with a manifest; provenance in `third_party/README.md`.
  Correction: the Git LFS files (data, 42.5 MB checkpoint) are retrievable through the file API.
- graphage-seq rerun #2 (ended 2026-10-13 08:20), its inference, and the two checks;
  new `third_party/graphage_seq_runs_paired.py` (runs compared at the same checkpoint rule).
- GraphAge rerun #2: stopped by a reboot after epoch 86, resumed with `--resume` (model,
  optimizer, scheduler and RNG restored) at epoch 87 on 2026-10-14 23:14, ended 2026-10-15 02:39.
- P0: `reports/plan/protocol_p1.md` committed before P1 started (0c7cd0e, 02:43); amendments in
  its section 8, all made before any P1 result was read. `src/extend_folds.py` adds outer folds
  for seeds 3-9 after checking that it reproduces seeds 0-2. `analyze_controls.py --cohort`:
  the primary test is a two-way cluster-robust t test on mean d over (seed, cohort) cells
  (clusters: (seed, fold) units and cohorts), Holm over the three controls, TOST at +-0.3.
- `train_gnn.py`: PNA controls take the degree histogram of the graph they are made from (the
  empty graph gave NaN; test added); `--eval-batch`.
- P1 started 02:43: `--out-tag _p1` (enet, mlp, gcn x 4 graphs) and `_p1_linear` (enet, lgbm,
  genet, genet_rewired), LSO, seeds 0-9.
- A forked agent is writing the P3 runner (`run_graphage.py --mode lso`, `tests/test_graphage_lso.py`).

### Results

- graphage-seq (test MAE; validation-chosen / lowest test / last epoch): authors 3.192 / 3.149 /
  3.152; our run 1 3.471 / 3.300 / 3.305; run 2 3.416 / 3.323 / 3.333. Run 2 - run 1: -0.056,
  +0.022, +0.028 (SE over rows 0.025-0.028); error correlation 0.99. Each run vs the authors'
  checkpoint at the same rule: +0.15 to +0.28, error correlation 0.90-0.92.
  Checks: our checkpoints through the MIT code give 3.471 / 3.300 / 3.305; the authors'
  checkpoint through our code gives 3.192 / 3.149 / 3.152 and matches their released test
  predictions (max difference 2e-5 years). So the gap is in training, not evaluation.
  Interpretation (corrected by the verification workflow): all three runs share the seed, and our
  two runs converge only after both cut the learning rate at epochs 31 and 30; the authors' run
  missed that cut by 0.011 years of validation MAE and cut first at epoch 54. A setup difference
  cannot be told apart from chance yet. (In chat on 2026-10-14 I called the gap systematic; that
  was too strong.)
- GraphAge (validation-chosen / last epoch): run 1 3.258 / 3.141, run 2 3.083 / 3.080; paper
  3.207. First learning-rate cut at epoch 48 vs 35.
- Pilot re-analysed with the new cohort-level test (`results/paired_controls_cohort_pilot.csv`,
  3 seeds): GCN real vs rewired / ER / empty mean d -0.41 / -0.60 / -0.55 (cluster SE 0.40-0.57,
  Holm p 0.70 each): inconclusive. Graph-EN vs its controls: |d| <= 0.002, equivalent. The old
  cohort Wilcoxon had given p = 0.005 for GCN vs ER.
- A/A check (`results/paired_controls_cohort_aa_check.csv`): two identical GCN fits differ by
  mean d 0.42 on the cohort scale (cluster SE 0.40, p 0.32). So the GCN refit noise on this scale
  is about 0.6 per seed; with 10 seeds the equivalence outcome (+-0.3) may be out of reach.

### Verification

- Workflow wf_51c3af7c-22b (5 checkers + a skeptic per finding, 40 agents): 35 findings, 20
  confirmed. Applied: primary test (cohorts are not independent units), symmetric reading rules,
  margin justification, the graphage-seq interpretation above, SE and range wording, RelAge paths
  and file list, the RelAge-GNN G2 definition (paper vs code), the permission wording, protocol
  wording (MLP architecture, degree cap, ER edge count, inner validation, rerun noise).

### Problems on the way

- I wrote guessed clock times into the protocol three times; each was corrected from `date`.
- The two P1 runs together use about 12-15 GB of the 16 GB GPU memory.

### Open questions

1. Leonardo: confirm or change the defaults in `plan_real_question.md` section 5.
2. Leonardo: keep question 1 (public use of the weights) in the unsent Gmail draft to Yao Li?
3. Leonardo: copy the 2.2 GB of rerun checkpoints out of the session temp folder (Storage Sense
   may delete it)? Target outside Projects needs permission.

### Next steps

- When P1 ends (about 07:00): run the analysis exactly as in `protocol_p1.md`, then report.
- P2 (PNA x 4 graphs x 3 seeds) after P1; P3 smoke test after the runner is reviewed.

## Session 10 - 2026-10-15 (04:38-06:40): P1 stop and resume, P1 result, P6 and P4 code, new queue

### What changed

- P1 stop: both Python processes ended at 04:38:38 without a traceback (most likely the
  low-memory stop; the wrapper logged "exit 127", i.e. `wait` lost its children). The checkpoints
  were intact (26 and 31 of 50 folds). I stopped the post-P1 queue so it would not start P3/P2 on
  an incomplete P1, and resumed both runs at 04:48 with `--resume` (RAM-gated retries). The GCN run
  ended 06:26, the linear run 05:55. Protocol section 8 discloses that while diagnosing I saw the
  per-fold test MAEs of about 7 folds in the log tails. Each run's `config.json` was written by
  the resumed call (`resume: true`; `runtime_min` covers only the resumed part); the original
  command was the same except `--resume`.
- P6: `src/baselines_graphage_lso.py` (ElasticNet, LightGBM, AltumAge-style MLP on the inner-train
  and validation rows of the P3 runs; no refit on validation rows) and 6 tests. Running on CPU
  since 04:47.
- P4: rules written into protocol section 8 at 05:15, before any code. Design workflow
  (wf_b4f188ce-f44, 3 agents), implementation by a subagent: `third_party/run_relage.py`,
  `third_party/relage_patches.py`, `make_local_copies.py --only relage` (working copy in
  `../Data/external/code/RelAge-GNN_local/`, sha256-checked), `tests/test_relage_lso.py` (22).
  The P3 files (`run_graphage.py`, `local_patches.py`, their tests) were not touched.
- `analyze_controls.py`: `--tag` also names the per-fold outputs (the P1 run would have
  overwritten the pilot's `paired_controls.csv`); new cohort-level figure
  `figures/fig_graph_controls_cohort_p1.png`.
- `train_gnn.py --resume` reads saved predictions with `float_precision="round_trip"` (the plain
  read changed some floats by one ulp).
- `plan_real_question.md`: status line; the matched ElasticNet reference for P3 is 6.246 (seed-0
  folds); the 5.815 often quoted is the mean over three fold seeds.
- New queue `run_queue2.sh` (06:27): P3 smoke x 3 (all passed; real graph on fold 0 inner-train
  rows: 2,893,292 directed edges), P4 smoke x 3 (real passed; 0.044 s per training sample, about
  2.2 min per epoch, 3.6 h at the 100-epoch cap), then P2 next to the P3 full queue, then the 10
  P4 runs one at a time.

### Results: P1 (protocol_p1.md section 4, pre-registered)

- Primary test, GCN real graph vs control (mean d over 440 seed x cohort cells, d = MAE(control)
  - MAE(real), two-way cluster SE, t with 43 df, Holm over 3):
  rewired +0.041 (SE 0.112, Holm p 1.0, 90% CI -0.15..+0.23), Erdos-Renyi +0.110 (0.089, 0.67,
  -0.04..+0.26), empty -0.029 (0.090, 1.0, -0.18..+0.12). All three 90% CIs lie inside +-0.3:
  **no useful graph effect**. Without GSE147740: +0.058 / +0.120 / -0.041, same verdict. The real
  graph had the lower MAE in 24 / 30 / 20 of 44 cohorts.
- Secondary, cohort-mean MAE: ElasticNet 3.945, Graph-EN 3.942 (equivalent to ElasticNet and to
  its rewired control, d +0.004), LightGBM 4.437, MLP 4.577, GCN with no edges 4.913, GCN 4.942.
  GCN vs ElasticNet -1.00 years (95% CI -1.28..-0.72); the GCN with no edges is as far behind
  (-0.97), so the gap is not caused by the graph. GCN vs MLP -0.36 (p 0.005).
- Pooled sample MAE, mean +- SD over 10 seeds: ElasticNet 3.353 +- 0.120, Graph-EN 3.351 +- 0.127,
  Graph-EN rewired 3.357, LightGBM 4.080 +- 0.138, MLP 4.158 +- 0.404, GCN 4.416 +- 0.349, rewired
  4.455 +- 0.449, ER 4.552 +- 0.470, empty 4.576 +- 0.714.
- Sensitivity (reported, not used to decide): per-fold pairs (`results/paired_controls_p1.csv`,
  sample-weighted fold MAE) +0.03 / +0.15 / +0.14 with 95% CIs of about +-0.3, so no equivalence
  on that scale. A post-hoc sample-weighted cohort mean gives +0.04 / +0.14 / +0.16 (90% CI of the
  empty control 0.00..+0.32). Reading: equivalent for the average cohort; when large cohorts get
  more weight the estimates lean toward the real graph, and a benefit of about 0.3 years is not
  excluded; nothing is significant.
- Fragility: here the two-way SE is below the one-way (seed, fold) SE. With the larger SE the ER
  upper bound is 0.286 (0.295 without GSE147740), still inside; a seed-level SE (9 df) puts the
  rewired CI just outside (-0.24..+0.32).
- The SE (about 0.1) came out half the projected 0.2. Not because of paired initial weights (the
  A/A check shared them too): the 3-seed projection was dominated by one unit (seed 2 fold 1,
  whose validation set is GSE147740 alone).
- Scope: one GCN (hidden 32, 2 layers, default settings), one graph (|r| >= 0.45, 10 partners,
  2,000 CpGs), LSO on the ComputAgeBench training cohorts. It does not say that graphs never help,
  and it says nothing about published GNN clocks (P3-P5 test those under this protocol).

### Results: P6 (baselines on the P3 rows; `results/graphage_lso_baselines/`, CPU, 04:47-07:08)

- Pooled LSO test MAE over the 3,707 Kaggle samples (seed-0 folds; inner-train rows, choices on
  the validation group, no refit): ElasticNet 5.396 (study-macro 5.765), LightGBM 6.156,
  AltumAge-style MLP 6.550 / 7.487 / 6.947 for seeds 0-2 (seed ensemble 6.812). These are the
  numbers P3 (GraphAge) and P4 (RelAge-GNN) will be compared with.
- The earlier ElasticNet on the same folds (all outer-train rows, penalty by inner 5-fold LSO CV,
  refit) has 6.246. Per fold, the penalty choice moves the test MAE a lot: fold 1 9.66 (smallest
  penalty on the grid, 1,765 CpGs) vs 3.91 here (index 23, 143 CpGs); fold 3 4.95 vs 6.33 (here
  the grid edge). So under LSO the ElasticNet result depends on how the penalty is tuned by up to
  about 1 year pooled; both numbers will be reported.
- LightGBM stopped early in every fold (best round 150-683 of 4,000). The run used the code before
  the review fixes, so `fits.csv` has the old `rounds_at_cap` column (False everywhere, and the new
  `cap_may_bind` would also be False) and there is no `settings.json`; the tables were rebuilt
  with the fixed code (`--steps tables`; no duplicate rows). The P3 rows are compared once P3
  predictions exist (`p3_rows_checked.json` is empty now).

### Verification

- P1 analysis: wf_9a86d8b5-814 (3 agents). An independent recomputation (no import from src/)
  matches every number (d within 1e-4, SE within 0.01%). Integrity: 300 + 200 fold rows, every
  (seed, fold, model) once, no duplicate or NaN predictions, folds equal `outer_folds.csv`,
  ElasticNet identical in both runs (max 3.6e-15 years), real and rewired edge counts equal in
  all 50 folds, stopping rule held in all 250 neural fits. The interpretation review gave the
  caveats above.
- P6 code: wf_ca66d6f4-3d5 (4 agents): no leakage or protocol findings; resume robustness fixes
  (atomic checkpoints, finished-fit filter, settings check), LightGBM RAM wait, P3 row check.
- P4 code: wf_b136ef83-4c9 (5 agents): no protocol, leakage or fidelity findings; 11 robustness
  fixes (restart guard and lock, finished-run handling, start RAM gate, best/last checkpoint
  consistency, copy sha256, file-order check, stderr to log, CUDA check, more tests).

### Problems on the way

- The low-memory stop at 04:38 (above).
- The old queue had already started a P3 smoke run at 06:27:14 when I replaced it. MSYS `kill`
  did not stop the Windows child of the venv launcher; `Stop-Process` did. The new queue reran it.
- I again wrote a guessed time (06:20) into the protocol; corrected to 06:06 from `date` at once.
- LightGBM hit its 3,000-round cap in one P1 fold (seed 5 fold 2).
- The GCN arms and the MLP sometimes predict above 105 years for GSE130748 (ages 76-81): 50-68
  predictions per GCN arm, 27 for the MLP, 6 for ElasticNet.

### P3 first run did not learn; fixed (07:08-08:02)

- The first full P3 run (fold 0, real graph, started 06:35) stayed at the mean age: training R2
  -0.11 to -0.04 for 6 epochs (within-study runs: 0.16 after epoch 1, 0.78 after epoch 2). I
  stopped the queue and the P3 run (P2 kept running).
- Diagnosis (scripts in the session scratchpad, `diag_p3/`): the loaders were correct (node
  feature 0 equals the beta rows, labels aligned, no NaN; a ridge on those betas gives R2 0.95-0.97).
  The same stall happened with no edges and with seed 43, so it was not the graph. Hooks on the
  model showed the difference: within-study, every node's PNA output starts negative (mean -0.24)
  and about half turn positive during epoch 1; in the LSO run they all started positive and nearly
  constant (mean 0.93-1.06, spread across samples 0.003), so the MLP head only learned the mean.
- Cause: our stand-in for `compute_max_in_degree_and_histogram` skipped the loader pass that the
  authors' function starts; that pass draws from the torch RNG, so the model got other initial
  weights. Fixed (the stand-in makes the same draw; test added). The initial parameter sum then
  equals the within-study run's (-43.4447741620) and fold 0 learns in epoch 1 (training R2 0.18).
  Committed as a05f7b1; protocol section 8 records it, with a stall rule (training R2 <= 0 in each
  of the first 5 epochs: stop and report).
- So GraphAge's training outcome depends on its initial weights: with an unlucky start it does not
  learn at all. Worth a sentence in the write-up (neutral: a property of the released settings).
- RelAge check (P4 code, fold 0, one full epoch): training MSE 1,575 (R2 -1.45), i.e. still
  climbing from 0 toward the mean at its constant lr 3.2e-5; 4.5 min per epoch with P2 sharing the
  GPU (7.5 h at the 100-epoch cap). The stall rule will catch a P4 run that never learns.
- New queue `run_queue3.sh` (08:02): the 15 P3 runs, then the 10 P4 runs, one at a time, with the
  stall check every 2 minutes and the P6 row check after each P3 run. P2 keeps running on its own
  (first fold took 41 min next to the GPU-sharing runs, so about 10 h for 15 folds).

### Later on 15 Oct (08:30-08:55)

- P7 waiter (`run_p7.sh`): GAT, GIN, GraphSAGE x 4 graph arms, 3 seeds, LSO, starts when P2 ends;
  scope fixed in protocol section 8 (08:30) before any P7 run. RGCN controls to be fixed later.
- P5 design workflow (wf_718654fd-a29, 3 agents): new file `run_graphage_seq_lso.py`, initial-weight
  equality against a within-study GPU reference, 10-epoch stall rule. Finding: graphage-seq's
  healthy within-study runs have training R2 <= 0 in epochs 1-4, so the 5-epoch rule would misfire;
  protocol section 8 (08:51) now uses 5 epochs for P3 and 10 for P4 and P5, plus the P5 rules.
  (I first wrote 09:10 for that entry; corrected from `date`. New memory note: always run `date`
  in its own call first.)
- Queue swap: `run_queue4.sh` replaces queue3 (per-model stall epochs). Mistake: killing queue3's
  child processes also killed the running P3 fold-0 real run at epoch 10; queue4 resumed it with
  `--resume` at 08:52 (epochs 1-9 replayed from `ours_last.pth`).
- Team page republished (version 3) with the P1 result; it is shared as "anyone with the link"
  (sharing unchanged).
- P5 runner (`third_party/run_graphage_seq_lso.py`, 22 tests): implemented by a subagent from the
  design; review wf_8dba9d31-f2c (6 agents) found no protocol, leakage or RNG issues; fixes applied
  (the authors' loop catches Ctrl+C, which could have produced a finished-looking result; pins with
  normalized line endings; version check; staged best checkpoint; exit codes 3/4/5; stale lock).
  Protocol section 8 note at 10:04. Committed 5592713.
- Schedule now (all queued, one heavy job at a time): `run_queue4.sh` runs P3 (15 runs, up to ~8 h
  each) then P4 (10 runs, up to ~7.5 h each); `run_p5_after_p4.sh` then writes the P5 init reference,
  runs the P5 smoke runs and the 10 P5 runs; P2 (PNA, ~15-20 h at the current pace) then
  `run_p7.sh` (GAT/GIN/GraphSAGE) run next to them on the GPU.

### Open questions

1-3 as in session 9 (plan defaults, Gmail draft question 1, copying the rerun checkpoints).
4. The proposal (due Oct 20) should state the P1 result with its scope and caveats.

### Next steps

- P2 and the P3 full queue run now; P4 full runs after P3. After each P3 run: `baselines_graphage_lso.py --steps tables` to check the P3 rows.
- P5 (graphage-seq LSO hooks) code; Graph-EN for P6 once P3 graph edge lists exist.
- Add the P1 result to the proposal draft (local first).

## Session 10, continued - 2026-10-15 (13:07-13:32): first P3 run, P3-P5 analysis code

### What changed

- P3 fold 0 real (GraphAge, LSO) finished at 13:06 (exit 0). Committed 3128f35. The P6 row check
  passed (`p3_rows_checked.json` lists the file). Fold 0 rewired started at 13:07.
- Protocol section 8, 13:14 entry (committed 6ff92cf before any control-arm result): the P3-P5
  reading rule. Per test study d = MAE(reference) - MAE(model); the mean over studies with the SE
  clustered by outer fold (t, 4 df). A difference counts only if the 95% CI excludes 0 and the
  pooled-MAE difference is larger than 0.35 years in the same direction (twice the gap between our
  two same-seed within-study GraphAge retrains, 3.258 vs 3.083). Otherwise "no clear difference";
  no equivalence claims.
- New `src/analyze_third_party_lso.py` (16 tests) for P3, P4 and P5: run statuses (finished,
  not trained by the stall rule, started with no summary, missing), row, finiteness and
  summary-MAE checks against P6, pooled and per-study metrics, the paired table with the reading,
  and `figures/fig_<run>.png`. `--fold-tag F=TAG` reads a rerun fold. Review wf_0866efd3-4dc
  (7 agents): no wrong numbers; an independent recomputation matched to 1e-14. Fixes: stalled
  runs were listed as "missing", no NaN or summary checks, figure labels. Commits 9c70681, d94988f.

### Results

- P3 fold 0 real: the validation MAE chose epoch 38 of 58 (stopped after 20 epochs without
  improvement); validation MAE 2.514, test MAE 6.703. About 303 s per epoch; peak RAM 10.1 GB, GPU
  1.6 GB. One fold only, so no reading yet. On fold 0, the pooled test MAE difference vs P6's
  ElasticNet is -0.10 years (GraphAge slightly worse), and the mean over the fold's studies is -0.85.
- P2 (PNA) is slow: outer fold 0 took 41 min, but fold 1 had not finished after 6 h. The P2
  process holds 13.2 GB of dedicated GPU memory plus 2.5 GB of shared (system) memory, so part of
  its GPU memory spilled into system RAM. Free RAM is about 6 GB, with 94% of the commit limit in use.

### Open questions

1. P2: let it run, or restart it at a fold boundary under less memory pressure? Waiting for fold 1's
   per-model times first.
2-5 as before: proposal edits (due Oct 20), plan defaults, Gmail draft question 1, copying the
   rerun checkpoints, RGCN controls for P7.

### Next steps

- After each P3 run: check the summary and the P6 row check; rerun `analyze_third_party_lso.py`
  when all arms of a fold exist.
- Decide on P2 when fold 1 ends.

## Session 10, continued - 2026-10-15 (19:20-19:47): P3 fold 0 done, none arm stalled, P2 restarted

### What changed

- P3 fold 0 rewired finished at 19:19 (commit d177e6a). The next run, fold 0 none (no edges),
  hit the stall rule at 19:27, and queue4 stopped as designed.
- Checked that this is not the 08:01 initialization bug: a diagnostic stopped both arms at the
  start of epoch 1. The none and real arms had the same initial parameters (sum -43.4447741620,
  as in the within-study run), the same parameter hash and the same RNG states.
- Protocol section 8, 19:44 entry: a none-arm stall (P3, P4 or P5) is reported as not trained
  and the queue goes on. A real or rewired stall still stops the queue. No reruns with other
  settings.
- `third_party/mark_stalled.py` (with tests) writes `stalled_<name>.json` for P3 and P4 runs that
  the queue stops. `stalled_f0_none.json` is committed (9185917).
- P2: stopped at 19:24 after 12 h in outer fold 1 with no output. Restarted at 19:40 with
  `--resume` (fold 0 kept) and the new `train_gnn.py --gpu-mem-fraction 0.75` (b1b8147).
  The P7 waiter was replaced by `run_p7b.sh`, which uses the same cap.
- `run_queue5.sh` replaces queue4 and the P5 waiter. It runs P3 (folds 1-4), then P4, then P5,
  and skips runs that already have a summary or a stall record. It started at 19:45 with P3
  fold 1 real.

### Results

- P3 fold 0 rewired: the validation MAE chose epoch 51 of 71 (validation MAE 2.572, test MAE
  6.752); 312 s per epoch; peak RAM 9.9 GB. Rewiring kept every degree, and 9.4% of the
  1,446,646 undirected pairs stayed in place.
- P3 fold 0 none: training R2 -0.151, -0.021, -0.015, -0.017 and -0.021 in epochs 1-5;
  validation MAE about 21 years (close to predicting the mean age). Not trained.
- Fold 0 only (no reading until all 5 folds): real vs rewired, pooled MAE difference +0.05
  years (real slightly better); real vs P6 ElasticNet -0.10 (real slightly worse).
- P2 memory, from 3-epoch probes on outer fold 1:
  - PNA: peak 8.1 GiB allocated and 10.2 GiB reserved, about 10 s per epoch. The slowdown came
    from the allocator cache growing to 13 GB and spilling into system RAM, not from the model.
  - GAT: 4.2 / 4.7 GiB. GIN and GraphSAGE: 1.0 / 2.3 GiB.
- `train_gnn.py` is not bit-reproducible on this GPU: two uncapped probes of the same model
  already differed after epoch 1 (GPU scatter atomics). PNA's early epochs swing widely, so a
  3-epoch probe ended at the initial state in one run and at a trained state in another. The
  cap adds no difference beyond this. P1, P2 and P7 use 3 seeds, which covers this variation.

### Open questions

1-5 as before: proposal edits (due Oct 20), plan defaults, Gmail draft question 1, copying the
rerun checkpoints, RGCN controls for P7.

### Next steps

- After each P3 run, check the summary and the P6 row check.
- P2 should take about 10 h (14 outer folds at about 41 min each) if the cap holds. Check the
  time of fold 1.
- P3 folds 1-4 should take about 46 h (real about 5 h, rewired about 6 h, none under 1 h).

## Session 10, continued - 2026-10-15 (19:47-20:05): review fixes (wf_2c76f263-0cf)

### What changed

- A review workflow (8 agents) checked the queue, `mark_stalled.py`, the 19:44 protocol entry
  and the GPU cap. Four findings held up under adversarial checks; all are fixed:
  1. The stall check counted log lines, not epochs. An epoch that reruns after a killed try is
     printed twice (it happened once, for fold 0 real epoch 10). Now one line per epoch.
  2. The P5 init check and smoke runs refuse to run twice, so a restarted queue would stop at
     P5. `run_queue6.sh` skips them when they already ran.
  3. The GPU cap 0.75 could still overflow the card: the P3 process holds 3.55 GiB, not
     1.9 GiB. P2 moves to 0.62 at its next fold boundary (`swap_p2_at_boundary.sh`), and the
     P7 waiter was replaced (`run_p7c.sh`, 0.62).
  4. A failed stall record now stops the queue, and the P2/P7 runners log the real exit code.
- `run_queue6.sh` replaced queue5 at 20:02. It first watches the P3 fold 1 real run that queue5
  started (same stall rule), then goes on as before.
- Protocol section 8, 20:03 entry: these mechanics, plus a wording fix (below).

### Results

- Correction to the 19:20-19:47 entry: the none run's validation MAE (about 21 years) is close
  to a constant prediction, but below what the inner-train mean age gives (22.9 years).

## Session 10, continued - 2026-10-15/16 (20:05-00:08): low-memory reaper, status check

### What changed

- At some point before 23:54 the Claude Code low-memory reaper stopped the five background
  task shells (the queue6, P2 swap and P7 launchers and two watchers). The queue scripts
  themselves (`run_queue6.sh`, `run_p2c.sh`, `run_p7c.sh`) and both training processes kept
  running, so nothing was restarted. Free RAM was 3.7-4.1 GB at 23:55: the two training jobs
  held about 7 GB resident; Chrome held about 10 GB. Free RAM was 11.1 GB at 00:07.
- One new watcher (`watch_all.sh` in the scratchpad) replaces the two stopped watchers.

### Results

- P2: 6 of 15 outer folds done at 23:55 (seed 0 all folds, seed 1 fold 0). Recent folds took
  45-57 min. No shared-memory (spill) GPU use; P2 holds 9.6 GiB, P3 3.55 GiB.
- P3 fold 1 real: epoch 30 at 23:55, about 520 s per epoch, RAM peak 10.2 GB (flat since
  epoch 1). Validation MAE went from about 20 to 8.4 years by epoch 27.

### Next steps

- P2 should end around 07:30-08:30 on Oct 16, then P7 starts on its own.
- Queue6 starts the next P3 run only when free RAM is at least 12 GB.

## Session 10, continued - 2026-10-16 (00:08-06:10): P2 done, P3 fold 1 done, P7 started

### What changed

- P2 (PNA, 3 seeds, LSO) finished at 05:55. `analyze_controls.py --runs gnn_pilot_p2 --cohort
  --tag _p2` (primary, protocol section 4 via section 6) and the per-fold version (`--tag _p2`).
- A verification workflow (wf_a7dc09b3-394, 4 agents) recomputed every number from
  `predictions.csv.gz` with its own code (exact match), checked the reading rule, the run
  integrity after the restarts (75 fold rows, 7,418 samples per seed and model, folds equal to
  `outer_folds.csv`) and `train_gnn.py`. No problem changes the result. Low-severity notes:
  - `train_gnn.py` wrote `folds.csv` before `predictions_partial.csv.gz`; a kill between the two
    would make `--resume` skip a fold. Fixed (3cb0833): predictions are written first, and
    `--resume` keeps a fold only if its predictions were saved. P2 did not hit this.
  - `results/gnn_pilot_p2/config.json` keeps only the last call: cap 0.62 and its runtime.
    Seed 0 fold 0 ran with no cap and fold 1 with 0.75 (protocol section 8, 19:44 and 20:03).
  - `pna_er` and `pna_empty` use the real graph's degree histogram for the PNA scalers (fixed in
    the code before P2 started). The write-up should say so.
- P7 (GAT, GIN, GraphSAGE x 4 graph arms, enet) started on its own at 05:57.

### Results

- P2 primary test (mean d over 132 seed x cohort cells, d = MAE(control) - MAE(real), so
  positive = the real graph helps; 15 (seed, fold) units, 44 cohorts, df 14):

  | Control | Mean d (years) | 90% CI | Holm p |
  |---|---|---|---|
  | No edges | -0.31 | -0.63 to 0.01 | 0.32 |
  | Erdos-Renyi | -0.12 | -0.57 to 0.33 | 0.64 |
  | Rewired | -0.30 | -0.75 to 0.15 | 0.51 |

  Reading: **inconclusive** (also without GSE147740). The point estimates favor the controls.
  With 3 seeds the test has low power: the 90% CIs are 0.32-0.45 years wide on each side, more
  than the 0.3 margin, so "no useful graph effect" could not be reached.
- PNA vs ElasticNet: -1.15 years in cohort-mean MAE (p = 0.0006).
- Pooled MAE, mean +- SD over 3 seeds: ElasticNet 3.42 +- 0.17, PNA 4.72 +- 0.07, no edges
  4.34 +- 0.46, ER 4.71 +- 0.36, rewired 4.45 +- 0.32.
- Per-fold sensitivity (rough guide; folds share training rows): the real graph beat no edges
  in 3 of 15 folds (mean -0.39, 95% CI -0.76 to -0.02), ER in 7, rewired in 5.
- P3 fold 1: real stopped at epoch 31 (chose 11; val 7.93, test 4.22); rewired at epoch 29
  (chose 9; val 7.43, test 5.75); none was not trained (stall rule; training R2 -0.195, -0.012,
  -0.032, -0.022, -0.019). In fold 1 the rewired graph kept 29.3% of the real pairs (fold 0:
  9.4%); this fold's real graph is denser (3.07 M pairs vs 1.45 M). Interim, folds 0-1 only
  (descriptive, no reading): real vs rewired +0.81 years pooled, real vs P6 ElasticNet -0.20.
- P3 fold 2 real started at 04:31, about 470-520 s per epoch, RAM peak 9.1 GB.

### Open questions

- None new. The five pending decisions for Leonardo are unchanged (proposal edits first).

### Next steps

- P7: 13 models x 15 folds; then `analyze_controls.py --runs gnn_pilot_p7 --cohort --tag _p7`
  (one test per GNN family, as in protocol section 8, 08:30 entry).
- P3 folds 2-4, then P4 and P5 (queue6).

## Session 10, continued - 2026-10-16 (06:10-11:17): stopped for a RAM upgrade

- Leonardo asked to stop everything for a RAM upgrade and a reboot. At 11:17 the queue scripts
  (`run_queue6.sh`, `run_p7c.sh`), the watcher, the P3 run and the P7 run were stopped.
- P3 fold 2 real: the checkpoint `ours_last.pth` (scratchpad, `third_party_runs/
  graphage_lso_f2_real/`) holds epoch 48 and loads; best validation epoch so far is 44. Epoch 49
  was lost. Checkpoints are written atomically (temp file, then replace).
- P7: 9 of 15 outer folds done (folds.csv and predictions_partial.csv.gz agree); the 10th
  fold (seed 1, fold 4, started 11:09) was lost.
- To resume after the reboot: `run_queue6.sh` (it skips finished and stalled runs and resumes
  P3 fold 2 real with `--resume`) and `run_p7c.sh` (P2 is done, so P7 starts at once with
  `--resume`).

## Session 10, continued - 2026-10-16 (11:41-11:50): RAM upgrade, resume, P4 in parallel

- RAM is now 64 GB (4 x 16 GB DDR5-6000; 41.7 GB free after boot). The scratchpad and its
  checkpoints survived the reboot.
- Resumed at 11:42: P3 fold 2 real (replayed epochs 1-48 from `ours_last.pth`) and P7
  (`resume: 9 outer folds already done`).
- P4 and P5 no longer wait for P3. `run_queue6.sh` was stopped (the P3 run kept going) and split
  into `run_queue7.sh` (P3 only) and `run_queue8.sh` (P4, then the P5 init check, smoke runs and
  runs). The only code change: a stall kill now matches the script name too, so a P4 stall cannot
  kill a P3 run with the same fold and arm (checked on the live processes). P4 fold 0 real
  started at 11:45 (P4 smoke: RAM peak 8.8 GB, GPU 2.1 GB reserved). Protocol section 8, 11:45
  entry.
- New watcher `watch_all3.sh` (queue7, queue8, P7).

## Session 10, continued - 2026-10-16 (13:35-15:12): P4 fold 0 real stalled; diagnosis

- P4 (RelAge-GNN) fold 0 real hit the 10-epoch stall rule at 13:35: training R2 -1.45, -1.00,
  -0.55, -0.24, -0.09, -0.03, -0.02, -0.01, -0.03, -0.03. `run_queue8.sh` stopped as planned
  (P5 waits behind it). Record: `results/third_party/relage_lso/stalled_f0_real.json`.
- Diagnosis (inner-train rows only; `third_party/diag_relage_init.py`, output
  `diag_f0_real_init.json`): the output was the same for every sample. The training MAE per age
  group was |age - c|, with c rising from about 3 to 33 years. In eval mode the prediction SD
  across 48 rows was 0.004 years at initialization and 0.00004 at epoch 9 (age SD 27.1). The
  start is not dead (22% of the node values entering the MLP are nonzero at init, 87% at epoch 9),
  and 20 other initial weights also start almost constant (SD 0.001-0.011). The inputs are right:
  beta varies across samples (SD 0.064); the 9 annotation features are constant and in [0, 1].
  So no bug was found. The model has to amplify a small beta signal through a 1-unit merge layer,
  at the constant lr 3.2e-5.
- Within-study check (`third_party/diag_relage_within.py`, started 13:58, 40 epochs, about 5-7 h):
  the same code path on the authors' own split; only its training R2 per epoch is read, and only
  after it ends. It starts from the same initial weights as LSO fold 0 (sum 904.9629099650774).
  The rule for using it was fixed beforehand: protocol section 8, 13:56 and 15:12 entries.
  - No epoch with training R2 > 0 in 40 epochs: P4 ends with a neutral note; its GPU time goes to
    P5.
  - E <= 40: P4 continues with a stall window of max(40, E + 20), selection and patience only from
    the run's first epoch with training R2 > 0, and an initial-weight check. Code changes and tests
    come first; fold 0 real resumes from epoch 9.
- Review wf_6b62ee4b-ab5 (11 agents): every number checked out. Main point: rule (2) needs code.
  Resuming with today's runner would pick the epoch-1 model (val MAE 18.89 at epoch 1, rising
  after), so nothing in P4 resumes until the code change. Wording and rule details went into the
  15:12 entry.
- Watcher fix: `watch_all3.sh` counted "0\n0" when a log had no match (grep -c || echo 0), so the
  queue8 check errored every loop. `watch_all4.sh` fixes this and takes `QUEUES` (now "7").
- What I saw that I should not rely on: the epoch 9 test MAE line of the stalled P4 run (log tail),
  and the last 9 lines of the P7 log (seed 2, fold 1 test MAEs). Nothing depends on them.
- Next: wait for the within-study check, then apply the branch. P3 fold 2 real and P7 keep
  running. Open decisions for Leonardo are unchanged (proposal edits for Oct 20 first).

## Session 10, continued - 2026-10-16 (15:46-16:01): P7 done (GAT, GIN, GraphSAGE)

### What changed

- P7 finished at 15:46: GAT, GIN and GraphSAGE, each with the real co-methylation graph and the
  rewired, Erdos-Renyi and empty controls, plus ElasticNet; LSO, seeds 0-2 (15 units x 13 models).
  It ran in two parts: 05:57-11:17 (9 units) and 11:42-15:46 (6 units), about 9.4 h in total.
  `config.json` holds only the second call. Units s0 f0-f4 and s1 f0-f3 ran on `train_gnn.py`
  from before 3cb0833 (checkpoint order only); ElasticNet's predictions equal P2's in all 15 units.
- Analyses as fixed in protocol section 8 (08:30): `analyze_controls.py --runs gnn_pilot_p7
  --cohort --tag _p7` (primary, one test per GNN family, Holm over its 3 controls) and the
  per-fold version (`--tag _p7`).
- Verification wf_ed3bcc56-ad9 (3 agents): every number in `paired_controls_cohort_p7.csv`
  (42 rows), `paired_controls_p7.csv` and `metrics_summary.csv` recomputed with independent code
  (match to about 1e-15; the sign-flip p is a 100k-draw estimate, within 0.004 of exact). Run
  integrity is fine across the stop and resume. Only low-severity notes (below).

### Results (cohort-level primary test; d = MAE(control) - MAE(real), positive = graph helps)

| Family | Control | Mean d | 90% CI | Holm p |
|---|---|---|---|---|
| GAT | no edges | -0.14 | -0.63 to 0.34 | 1.00 |
| GAT | Erdos-Renyi | -0.00 | -0.39 to 0.39 | 1.00 |
| GAT | rewired | 0.37 | -0.11 to 0.85 | 0.59 |
| GIN | no edges | -0.58 | -0.96 to -0.19 | 0.06 |
| GIN | Erdos-Renyi | -0.26 | -0.76 to 0.24 | 0.75 |
| GIN | rewired | 0.09 | -0.14 to 0.33 | 0.75 |
| GraphSAGE | no edges | -0.14 | -0.33 to 0.04 | 0.20 |
| GraphSAGE | Erdos-Renyi | -0.21 | -0.39 to -0.03 | 0.11 |
| GraphSAGE | rewired | -0.34 | -0.58 to -0.11 | 0.07 |

- Reading (section 4 rule): **inconclusive** for all three families, with all cohorts and
  without GSE147740. No family has all three Holm p < 0.05, and none has all three 90% CIs inside
  +-0.3 years.
- Sensitivity only: without GSE147740, GIN vs no edges has Holm p = 0.043 (real graph worse by
  0.62 years); with a one-way (seed, fold) SE it would be 0.081. GIN's other two controls are not
  significant, so the reading stays inconclusive.
- Every GNN is behind ElasticNet (cohort-level, real graph): GAT -1.18, GIN -1.20, GraphSAGE -1.07
  years (all p < 0.001).
- Pooled MAE, mean +- SD over 3 seeds: ElasticNet 3.42 +- 0.17; GAT 4.91 +- 0.50 (no edges 4.88,
  ER 4.98, rewired 4.87); GIN 4.57 +- 0.09 (no edges 4.35, ER 4.97, rewired 5.25); GraphSAGE
  4.75 +- 0.56 (no edges 4.72, ER 4.45, rewired 4.40).
- Together with P1 (GCN: no useful graph effect) and P2 (PNA: inconclusive, point estimates
  favour the controls): no GNN family shows a graph benefit under LSO, and all trail ElasticNet by
  about 1-1.5 years.

### Notes from the verification (low severity)

- The per-fold table weights samples (large cohorts dominate), so its signs can differ from the
  primary test (GIN vs ER: +0.38 per fold, -0.26 cohort-level). Use the cohort-level table for
  directions.
- `fig_gnn_pilot_p7.png` has an empty right half (LSO only) and overlapping tick labels;
  `fig_graph_controls_p7.png` has one wins label on a CI cap. Fix before the blog figures.
- `analyze_controls.py` prints the verdicts but does not save them; they are recorded here.

### Next

- P4 waits for the within-study check (results after it ends). P5 (queue10) started at 15:49.
  P3 continues (fold 2 real).

## Session 10, continued - 2026-10-16 (15:49-16:58): P5 started; P4 fit-rule code prepared; queue6 fix

- P5 (graphage-seq LSO) runs now (`run_queue10.sh`, protocol section 8, 15:49): init check
  15:49-15:51 (the reference pins `run_relage.py` as committed, sha256 prefix aec1490ea37d), the
  three smoke runs 15:51-15:58, fold 0 real from 15:58.
- Correction to the 11:41-11:50 entry: "`run_queue6.sh` was stopped" was wrong. Only its task
  wrapper was killed at 11:44; the script itself (bash pid 1484) kept waiting for the P3 fold 2
  real run it had started. Once that run ended, it would have started P3 runs next to
  `run_queue7.sh`, and later its old 10-epoch P4 part. Found by review wf_b02cf27c-891. Stopped at
  16:53 with `kill 1484` (the bash only); the P3 python (Windows pid 32108) still runs, and
  `run_queue7.sh` watches it. No duplicate run had started.
- P4 fit-rule code (for the E <= 40 branch only) is written and tested in a scratch copy, not in
  the repo, because P5 pins `run_relage.py`:
  `FitRuleHooks` (selection and patience from the first epoch with training R2 > 0; stall window
  W = max(40, E + 20), read from the check's JSON; the initial parameter sum must be
  904.9629099650774; `--drop-stored-best` for fold 0 real; W and the dropped best kept in
  `ours_last.pth`); the runner writes the stall record and exits with 3, and fatal fit-rule
  checks exit with 5; `mark_stalled.py` never overwrites a record. Tests in the scratch copy:
  35 RelAge and mark_stalled tests, 53 P3/P5 tests, all pass. Reviewed by wf_b02cf27c-891
  (9 agents); its points are in the second version.
- If E <= 40: commit that code, regenerate P5's reference at P5's next run start (exit 4, as the
  15:49 entry says), rename the 10-epoch record, then start the new P4 queue. If not: P4 ends and
  the scratch code is dropped.
- Watchers: `watch_all4.sh` with `QUEUES=10` never fired (no start count for queue 10);
  `watch_all5.sh` replaces it.

## Session 10, continued - 2026-10-16 (18:02-18:03): paused at Leonardo's request

- Leonardo asked to pause. At 18:02 the queue scripts (`run_queue7.sh`, `run_queue10.sh`) and the
  watcher were stopped, then the three Python jobs. Nothing of ours runs now.
- Resume points (`ours_last.pth` in the scratchpad's `third_party_runs/`):
  - P3 fold 2 real: epoch 84 saved (`graphage_lso_f2_real`).
  - P5 fold 0 real: epoch 14 saved (`graphage_seq_lso_f0_real`).
  - P4 within-study check: epoch 26 of 40 saved (`relage_ws_diag`). Its output was not read.
    As the 15:12 entry says, it is resumed with `--resume` and E is read only after 40 epochs.
- To resume: start `run_queue7.sh` (it resumes P3 fold 2 real) and `run_queue10.sh` (P5 reference
  and smoke runs exist, so it resumes fold 0 real), and rerun the within-study command with
  `--resume`. The repo's `run_relage.py` is unchanged, so P5's pin still holds.

## Session 10, continued - 2026-10-16 (18:39-18:42): resumed after the pause

- Leonardo asked to continue. Restarted with `--resume`: `run_queue7.sh` (P3 fold 2 real,
  continuing with epoch 85), the within-study check (continuing with epoch 27 of 40; its output
  still unread) and `run_queue10.sh` (P5 fold 0 real, replayed epochs 1-14; the pin check
  passed). Free RAM 51 GB at the start. Watcher: `watch_all5.sh` (queues 7 and 10).

## Session 10, continued - 2026-10-16 (19:32-20:41): within-study check done (E = 16); paused again

- P3 fold 2 real finished at 19:32: chosen epoch 69 of 89, validation MAE 4.40 (committed
  8b24f47). Fold 2 rewired started at 19:32.
- The P4 within-study check finished at 20:32 after 40 epochs. E = 16: training R2 was -0.027 in
  epoch 15, 0.056 in epoch 16 and 0.88 in epoch 40. So the E <= 40 branch of the 13:56 entry
  applies, with W = max(40, 16 + 20) = 40. The JSON is not committed yet; it goes in with the
  fit-rule code.
- The fit-rule code was copied from the scratch copy into the repo working tree (not committed):
  `run_relage.py`, `mark_stalled.py`, `diag_relage_within.py` and both test files, without the
  scratch-only path changes. Tests: 35 RelAge and mark_stalled tests and 67 P3, P5 and analysis
  tests pass. P5 uses only `run_relage.py` functions that did not change, but P5's pin on that
  file now fails (new LF sha256 prefix 42795b790b5f21f8). So P5's reference must be regenerated
  before P5 resumes.
- `run_queue11.sh` (P4 under the fit rule) was written from the reviewed draft; exit code 5 now
  also stops it. The verification workflow wf_f70159da-2fa (6 agents) started at 20:37 and was
  stopped by the pause before it reported.
- Paused at 20:39 at Leonardo's request. The watcher, the workflow, the queue scripts and then the
  Python jobs were stopped. Nothing of ours runs now.
- Resume points (`ours_last.pth` in the scratchpad's `third_party_runs/`):
  - P3 fold 2 rewired: epoch 6 saved.
  - P5 fold 0 real: epoch 28 saved.
- To resume:
  1. Restart `run_queue7.sh`; it resumes P3 fold 2 rewired.
  2. Rerun the verification workflow and fix what it finds. Then commit the fit-rule code with
     the check JSON, rename `stalled_f0_real.json` (kept as history) and write the protocol entry.
  3. Regenerate the P5 reference: move `init_reference.json` aside, run `--init-check within`,
     check that the INIT_KEYS are equal, and record it in the protocol. Then restart
     `run_queue10.sh`. If it is restarted before this step, P5 exits 4 at the pin check and
     writes nothing.
  4. Start `run_queue11.sh` (P4).

## Session 11 - 2026-10-17 (02:57-03:36): resumed; P4 fit rule committed; P4 started

- Leonardo asked to continue. At 02:58, `run_queue7.sh` was restarted; it resumes P3 fold 2
  rewired.
- Review wf_f70159da-2fa (6 agents) of the fit-rule code and the P4 queue. No protocol or
  leakage problem was found. Fixed:
  - A repeated `--drop-stored-best` after a kill keeps the moved-file record and never
    overwrites the kept file.
  - A NaN training R2 counts as not fitted in the stall window.
  - `--drop-stored-best` without `ours_last.pth` exits 5.
  - Queue: the check for the old 10-epoch record now reads its content, `git diff HEAD` is used,
    and more fatal messages are matched.
  - Its adversarial tests became `tests/test_relage_fit_rule.py` (40 tests). 142 related tests
    pass. Commit edd142e.
- The old 10-epoch record is now `history_f0_real_stalled_10epoch.json`.
- The P5 reference was regenerated because `run_relage.py`'s hash changed. All INIT_KEYS are
  equal to the old reference. Protocol entry 2026-10-17 03:27, commit 0fc51a3.
- Running now:
  - `run_queue7.sh`: P3 fold 2 rewired.
  - `run_queue10.sh`: P5 fold 0 real, continuing with epoch 29. The init check equals the new
    reference.
  - `run_queue11.sh`: P4 under the fit rule, W = 40. Fold 0 real resumed at epoch 10.
    Training-age variance 643.926 (2,419 rows). The initial parameter sum equals
    904.9629099650774. The stored best (epoch 1) was moved to
    `ours_best_val_dropped_epoch1.pth`.
  - Watcher: `watch_all5.sh` with queues 7, 10 and 11.
- Free RAM was 19.6 GB with the three jobs running; GPU memory used was 9.8 GB.

## Session 11, continued - 2026-10-17 (11:07-11:34): P4 fold 0 real done; paused at Leonardo's request

- P4 fold 0 real finished at 11:07 under the fit rule (commit da5f43f). F = 20 (training R2 >
  0 from epoch 20), chosen epoch 45 of 65 (no improvement for 20 epochs), validation MAE 4.56,
  test MAE 7.97, training R2 0.92 in epoch 65. The epoch-1 best was dropped as planned. The
  initial parameter sum matched. Fold 0 none started at 11:07.
- Leonardo asked to pause. At about 11:31 the watcher, the queue scripts (`run_queue7.sh`,
  `run_queue10.sh`, `run_queue11.sh`) and then the three Python jobs were stopped. Nothing of
  ours runs now.
- Resume points (`ours_last.pth` in the scratchpad's `third_party_runs/`):
  - P3 fold 2 rewired: epoch 66 saved.
  - P5 fold 0 real: epoch 91 saved (cap 100).
  - P4 fold 0 none: epoch 5 saved.
- To resume, restart the three queue scripts and `watch_all5.sh` with `QUEUES="7 10 11"`. Each
  queue resumes its current run with `--resume`. The P5 reference and the committed
  `run_relage.py` match, so P5's pin check passes. `run_queue11.sh` keeps W = 40 (stored in
  `p4_fit_W`).

## Session 12 - 2026-10-18 (04:38-04:47): resumed after the pause

- Leonardo asked to continue. Free RAM was 50 GB at the start. The queues were restarted a
  minute or two apart, each with `--resume`:
  - `run_queue7.sh`: P3 fold 2 rewired, continuing with epoch 67.
  - `run_queue10.sh`: P5 fold 0 real, continuing with epoch 92. The init check equals the
    reference.
  - `run_queue11.sh`: P4 fold 0 none, continuing with epoch 6. W = 40, and the initial
    parameter sum matched.
- Watcher: `watch_all5.sh` with queues 7, 10 and 11. With all three running, free RAM is
  26.7 GB and GPU memory used is 8.5 GB.

## Session 12, continued - 2026-10-18 (05:38-05:45): P3 fold 2 complete, P5 fold 0 real done

- P3 fold 2 rewired finished at 05:38: chosen epoch 53 of 73, validation MAE 4.48, test MAE
  2.57 (12dcbdf). P6's row check covers it.
- P5 fold 0 real finished at 05:41 at the epoch cap: chosen epoch 100 of 100, so it is flagged
  `possibly_capped`; validation MAE 3.15, test MAE 7.60 (39f2010). The cap stays 100, as
  fixed. P5 fold 0 none started.
- P3 fold 2 none hit the stall rule (training R2 <= 0 in epochs 1-5, as in folds 0 and 1) and
  is recorded as not trained (5fd7a4e). Fold 3 real started at 05:43.
- Interim P3 analysis over folds 0-2 (`analyze_third_party_lso.py --run graphage_lso
  --no-figure`; output not committed): real vs rewired graph, pooled difference 0.47 years,
  95% CI -2.16 to 3.40, "no clear difference". Real graph vs ElasticNet: 0.02, "no clear
  difference". The no-edges arm has not trained in any fold.
- Running: P3 fold 3 real, P5 fold 0 none, P4 fold 0 none.

## Session 12, continued - 2026-10-18 (07:36-20:49): fold-0 none arms done, P3 fold 3 real, proposal handoff

- P5 fold 0 none finished at 07:35: chosen epoch 68 of 88, validation MAE 4.30, test MAE 8.70
  (200a4da). P5 fold 1 real started at 07:35.
- P4 fold 0 none finished at 08:11 under the fit rule: F = 16, chosen epoch 99 of the 100 cap
  (`possibly_capped`), validation MAE 5.59, test MAE 8.32 (216d2e4). P4 fold 1 real started at
  08:11.
- P3 fold 3 real finished at 13:15: chosen epoch 25 of 45, validation MAE 4.14, test MAE 10.88
  (e878e2c, with P6's row check). Fold 3 rewired started at 13:15.
- Slower epochs since about 08:00 (P3 about 735 s, P4 about 730 s, P5 about 945 s): fold 1's
  real graph has 6.14 M directed edges vs 2.89 M in fold 0 (P5), and P4's G1 has 6.08 M. No GPU
  throttling, and 9-13.5 GB of 16 GB GPU memory used. The queues and the watcher are normal.
- What I saw that I should not rely on: the epoch-45 line of the P3 fold 3 real log tail, which
  shows that epoch's test MAE. The chosen epoch (25) was already fixed by validation MAE.
  Nothing depends on it.
- Leonardo will open a separate session for the proposal (Korean page, status, scope, rewrite).
  Handoff note: `reports/proposal/handoff_2026-10-18.md`, checked by wf_6d642324-76a (4 agents,
  44 findings, all applied). Main corrections:
  - `revision_2026-10-15.md` adds about +100 words, not +40.
  - The page count depends on what counts: 2.6 pages with Figure 1 and Table 1, about 2.0 for
    the text alone.
  - GraphAge's reproductions used Li et al.'s file order.
  - P3-P5's rule cannot show equivalence.
- Running: P3 fold 3 rewired, P4 fold 1 real, P5 fold 1 real. Rough finish of all R1 runs: about
  Oct 22-23.

## Session 12, continued - 2026-10-18 (21:30-22:09): P3 fold 3 complete, P5 fold 1 real; paused

- P3 fold 3 rewired finished at 21:29: chosen epoch 20 of 40, validation MAE 3.85, test MAE 9.27
  (ea657b9). Fold 3 none hit the stall rule (training R2 <= 0 in epochs 1-5) and is recorded as
  not trained (c4130f0). The none arm has not trained in any of folds 0-3.
- Interim P3 analysis over folds 0-3 (`analyze_third_party_lso.py --run graphage_lso
  --no-figure`; output not committed). d = MAE(reference) - MAE(GraphAge real):
  - vs rewired: study mean +0.48 (95% CI -1.35 to 2.30), pooled -0.07;
  - vs P6 ElasticNet: study mean +0.04 (95% CI -1.55 to 1.62), pooled -1.16, mostly from fold 3
    (test MAE 10.88).
  Both read "no clear difference".
- P5 fold 1 real finished at 22:02: chosen epoch 35 of 55 (patience), validation MAE 6.19, test
  MAE 4.22, init check equal (ef09f51). P5 fold 1 none started at 22:02.
- Leonardo asked to pause. At about 22:07, the watcher, the three queue scripts and then the
  three Python jobs were stopped. Nothing of ours runs now.
- Resume points (`ours_last.pth` in the scratchpad's `third_party_runs/`):
  - P3 fold 4 real: 3 epochs logged.
  - P4 fold 1 real: 67 epochs logged (W = 40; it fitted, since it ran past epoch 40).
  - P5 fold 1 none: 2 epochs logged; `ours_last.pth` was written at 22:08, so it may hold
    epoch 3.
- To resume, restart `run_queue7.sh`, `run_queue10.sh` and `run_queue11.sh` a minute or two
  apart, then `watch_all5.sh` with `QUEUES="7 10 11"`. Each queue resumes its current run with
  `--resume`.

## Session 13 (proposal session) - 2026-10-18 (20:50-22:39): Korean and English pages, scope, concise rewrite

This session worked only on the proposal. It did not touch any job, queue, watcher or run log.

- Read the handoff note, the live Doc, the course project doc (sections 1.3 and 4.1) and the
  rubric. The live Doc had not changed since Oct 13 and had no comments.
- Scope decided with Leonardo:
  - Figures and tables do not count toward the 2 pages; shorter is better.
  - Preliminary results: a short paragraph and a small table. P1 replaces the 3-seed pilot.
  - P3-P5: one plan item without numbers, plus one data sentence on the Kaggle dataset.
  - Cut: "Other inputs", the benchmark results paragraph and AA1/AA2 detail, the refit-noise and
    screen-overlap numbers. Keep Eqs. (1)-(3).
  - For the milestone: P2/P7 numbers, P3-P6, reproductions, RGCN controls, the PR draft.
- Rewrite v4: `reports/proposal/gdoc_build/content_v4.py` (same markup as `content.py`) and
  `proposal_v4_text.md`. Body 1,176 words, the same as the Oct 13 draft by the same count: v4 cut the benchmark,
  "Other inputs" and pilot text but added P1, its caveats and symbol definitions. Estimate
  (`estimate_pages.py`): text only 1.91 (LaTeX) to 1.98 (Docs) pages;
  with Figure 1 and Table 1, 2.41-2.48. Table 1 now has 6 rows and 3 columns. 28 references
  (PhenoAge and Sugden dropped with the cut text; the Kaggle URL added to the GraphAge entry).
- Verification, three workflows of at most 10 agents each (checkers, then a skeptic per top
  finding): wf_7fbd15aa-1c7 (first Korean page, 28 findings), wf_e86963e5-a40 (v3 and page v2,
  48 findings), wf_3dc759be-2ad (v4 and both pages, 15 findings). Applied: P1 scope and the
  size-weighted and seed-level-SE caveats, "rules fixed before any result of this test"
  (not "before the run"), symbol definitions, Graph-EN definition, bias = median, the
  cohort-mean scale note, "randomized prior graphs or pathways" for [8], Captum as a
  cross-check, a Korean mistranslation in the plan (P4/P5 have only real vs none).
- Pages (private by default; the English page is shared by link):
  - Korean: https://claude.ai/artifact/NsiDkcGpocyywQYRsTFaUo (source in the session scratchpad).
  - English: https://claude.ai/artifact/N6zxmYVMxdf43rv62ba5Mv
  - Both: Part A = the proposal v4, Part B = current status (as of 22:36, R1 paused).
- Not done yet: the Google Doc update. Leonardo approved it, but this session has only the
  Drive connector; the Google Docs tools did not load after Leonardo connected them. Next
  session (after `claude --continue`): edit the Doc in place to v4 (changed paragraphs, Table 1,
  references), keep its id, table widths and pinned header, then export a PDF and count pages.
- Open: full author names; PDF from the Doc vs a LaTeX port (no TeX installed).

## Session 13, continued - 2026-10-18 (22:40-22:51): team Doc updated to proposal v4

- After `claude --continue` the Google Docs tools loaded. Leonardo had approved the update.
- One guarded batch (164 requests, revision-checked) edited the existing Doc in place: the
  changed body paragraphs, Eqs. (1) and (3) (bold h), Table 1 (rows reordered, 4 rows and the
  Benchmark column deleted), the table caption and note, the two results paragraphs (two old
  ones deleted), the Plan (now two paragraphs), and the references ([3] gets the Kaggle URL;
  [26]-[28] are IG, Captum, GNNExplainer; old [29]-[30] removed). Same Doc id and link; title,
  author lines, headings, Figure 1 and Eq. (2) untouched. The old text is in the Doc's version
  history.
- Check after the edit (read_doc): all 17 body blocks match v4 in text and in bold, italic,
  sub/superscript and code runs; Table 1 is 7 x 4 with the pinned header kept (column widths
  unchanged: 136.8 + 3 x 64.8 pt); caption 9 pt, note 8 pt; 28 references; the 4 resolved
  section-assignment comments are still there.
- PDF export (Drive), rendered with PyMuPDF in the scratchpad: 4 pages. The body ends on page 3,
  where the references start. Layout notes for Leonardo, not changed:
  - Figure 1 does not fit at the bottom of page 1, so page 1 has about a quarter page empty.
  - Table 1 breaks across pages 2-3 (the header row repeats).
  - The person chips that Leonardo added next to the headings (Leonardo, Anna Chukaeva, Zhiyun
    Ren) print in the PDF; remove them before exporting a submission PDF.
- The chips give the full names Anna Chukaeva and Zhiyun Ren; the author line still has first
  names only (Leonardo's call).

## Session 12, continued - 2026-10-19 (01:12-08:19): P5 fold 1 none, P4 fold 1 real, P3 fold 4 real; paused

- Resumed at 01:12-01:15 (queues 7, 10, 11 a minute or two apart; watcher after 4 minutes).
  Resume lines checked: P3 fold 4 real continued with epoch 4, P5 fold 1 none with epoch 3 (init
  check equal), P4 fold 1 real with epoch 68 (initial parameter sum 904.9629099650774, as
  expected).
- P5 fold 1 none finished at 04:13: chosen epoch 71 of 91 (patience), validation MAE 6.94, test
  MAE 6.21 (d7ece5e). Same samples, studies and initial weights as the real arm. P5 fold 1 is
  complete (real test MAE 4.22). P5 fold 2 real started at 04:13.
- P4 fold 1 real finished at 06:38: fit rule F = 12, chosen epoch 95 of the 100 cap (possibly
  capped), validation MAE 7.37, test MAE 4.19 (7b6d4a4). P4 fold 1 none started at 06:38.
- P3 fold 4 real finished at 06:41: chosen epoch 32 of 52 (patience), validation MAE 1.93, test
  MAE 6.35 (ea09780; `p3_rows_checked.json` updated). Its test studies do not overlap folds 0-3.
  P3 fold 4 rewired started at 06:41.
- Disclosure: the check of the P4 fold 1 real summary printed the whole nested `selection`
  block. That block stores, by design, the test MAE at the authors' rule epoch (72), at the last
  epoch (100) and at the validation-only best. The chosen epoch was already fixed by the fit
  rule on validation MAE, so nothing depends on these numbers. Later checks print named fields
  only.
- Leonardo asked to pause. At about 08:18, the watcher, the three queue scripts and then the
  three Python jobs were stopped. Nothing of ours runs now.
- Resume points (`ours_last.pth` in the scratchpad's `third_party_runs/`):
  - P3 fold 4 rewired: 14 epochs logged; `ours_last.pth` written at 08:13.
  - P5 fold 2 real: 17 epochs logged; `ours_last.pth` written at 08:11.
  - P4 fold 1 none: 23 epochs logged; `ours_last.pth` written at 08:15. It has not reached
    W = 40 yet, so the fit-rule outcome is still open.
- To resume: the same steps as on 2026-10-18 (restart `run_queue7.sh`, `run_queue10.sh` and
  `run_queue11.sh` a minute or two apart, then `watch_all5.sh` with `QUEUES="7 10 11"`). After
  P3 fold 4 rewired and none, P3 is complete and the final P3 analysis can run.

## Session 12, continued - 2026-10-19 (09:40-14:47): P3 complete and analyzed; P4 fold 1 none

- Resumed at 09:40-09:43. Resume lines checked: P3 fold 4 rewired continued with epoch 15, P5
  fold 2 real with epoch 18 (init check equal), P4 fold 1 none with epoch 24 (initial parameter
  sum as expected).
- P4 fold 1 none finished at 13:01: fit rule F = 16, chosen epoch 49 of 69 (patience),
  validation MAE 6.60, test MAE 8.86 (d13c58d). P4 folds 0-1 are complete. P4 fold 2 real
  started at 13:01.
- P3 fold 4 rewired finished at 13:57: chosen epoch 32 of 52, validation MAE 5.83, test MAE 7.64
  (373da6f). Fold 4 none hit the stall rule at 14:09 (training R2 -0.184, -0.024, -0.016, -0.022,
  -0.019; b71ee84). P3 is complete: real and rewired finished in all 5 folds; none did not train
  in any fold. Queue 7 ended; the watcher now watches queues 10 and 11 only.
- While checking the stall record, `head` on its train_log printed the epoch-1 row, which
  includes that epoch's test MAE (25.3; an untrained model). Nothing depends on it.
- P3 final analysis (`analyze_third_party_lso.py --run graphage_lso`; 742cbf9). Pooled test MAE
  over 3,707 samples, 37 test studies: GraphAge real 6.20, rewired 6.38, ElasticNet 5.40,
  LightGBM 6.16, MLP ensemble 6.81, refit ElasticNet 6.25. d = MAE(reference) - MAE(real), study
  mean with 95% CI (df 4) and pooled difference:
  - vs rewired: +0.42 (-0.72 to 1.57), pooled +0.18, folds won 3 of 5;
  - vs ElasticNet: -0.04 (-1.03 to 0.95), pooled -0.80, folds won 2;
  - rewired vs ElasticNet: -0.46 (-2.53 to 1.60), pooled -0.99;
  - vs LightGBM: +0.88 (-0.30 to 2.07), pooled -0.04;
  - vs MLP ensemble: +1.45 (-0.81 to 3.72), pooled +0.61;
  - vs refit ElasticNet: +1.17 (-2.97 to 5.30), pooled +0.05.
  Every pair reads "no clear difference" (no CI excludes 0). Real vs none and none vs
  ElasticNet are "not computed": per protocol 19:44, GraphAge did not train without edges under
  the authors' settings, and we draw no conclusion about the graph's value from that.
- Verification: wf_9baddc1c-36a (8 agents: independent recomputation, protocol, run integrity,
  figure, each with a skeptic) and wf_2e12c289-a50 (4 agents, on the fixes). The recomputation
  without repo code matches every number to 1e-15. Fixed: pairs with no finished fold kept as
  "not computed" rows (they were dropped silently); the pair list now has each arm vs
  ElasticNet (protocol 13:14); runs.csv gets train_r2_epochs (the f3 and f4 stall records say
  epochs_run 4 because `mark_stalled.py` counts epochs with a validation pass, while the rule saw
  5 training R2 values); the figure was redrawn (stacked panels, larger text, CI on the study-mean
  dot, pooled as a separate diamond, full reading rule and "not equal" in the legend, no-edges
  status, per-pair fold counts). New test for an all-stalled none arm (17 tests pass).
- Notes for the write-up (descriptive, not changes to the analysis):
  - The negative pooled differences vs the baselines come mostly from one study, GSE41037 (fold
    3, 719 samples, 19% of the test set): GraphAge real MAE 11.32 there vs ElasticNet 5.95. Any
    number without it is post hoc (section 7 forbids dropping studies).
  - The rewired control keeps 27-35% of the real undirected pairs in folds 1-3 (9-11% in folds
    0 and 4), although all target swaps were accepted.
  - Validation studies per fold: 8, 3, 1, 10, 4, so epoch choice is noisier in some folds (the
    same rows for every arm, so pairs stay fair).
  - The sign-flip p over 5 fold units cannot go below 0.0625; it is not part of the reading rule.
- Running now: P5 fold 2 real and P4 fold 2 real.

## Session 13, continued - 2026-10-20 (17:53-18:12): one intro edit in the team Doc
- Leonardo edited the Doc's intro paragraph directly: CpG spelled out, "Recent GNN clocks report lower
  error than non-graph baselines when tested on held-out samples from the same studies they were
  trained on", and "In gene expression and other omics data, ... a randomized graph or pathway map
  often works as well as the real one". With Leonardo's approval I changed "We ask:" to "This raises two
  questions:" (one replaceAllText, guarded by revision; text and bold question checked after).
- The Doc is now ahead of `reports/proposal/gdoc_build/content_v4.py`. The English and Korean pages
  stay at v4, as Leonardo asked.
- Open: check that all three GNN-clock papers compare against non-graph baselines, as the new
  sentence says. "GNN" is no longer spelled out in the body (only in the title).
- 18:12-18:26, more Doc edits approved by Leonardo (each checked after by reading the Doc back):
  - Checked the three GNN-clock papers (workflow: one agent per paper, a logic reviewer, two
    skeptics). All three test on samples from their training studies. GraphAge (3.207 vs
    AltumAge 3.296) and Li et al. (3.149 vs DeepMAge 3.222) report lower MAE than every non-graph
    baseline; RelAge-GNN does not (3.43 vs AltumAge 3.30; MSE 29.46 vs 28.31) and claims only
    "competitive accuracy and stronger correlation". So the intro now says "report errors
    comparable to or lower than those of non-graph baselines".
  - "Cytosine–phosphate–Guanine" lowercased. "GNN" stays unexpanded in the body (Leonardo: the
    course is about GNNs).
  - Data paragraph rewritten shorter (121 to 111 words, one line less): one opening sentence for
    ComputAgeBench, "array types", Why-this-dataset before the Kaggle sentence, prior knowledge last.
  - Task paragraph rewritten shorter (91 to 82 words, one line less): "all samples share one CpG
    graph", "5-fold random splits by donor with 5-fold LSO by cohort", the validation sentence
    split in two, and *F*(age) instead of "transformed age". Same numbers and leakage rules.
  - Metrics paragraph: first sentence given a verb ("We report ..., the standard clock metrics"),
    "will also report" to "also report", "built from tasks that test" to "which checks". Same
    length and numbers.
- 18:45-19:00, Doc review (PDF export, 4 pages; body text about 1.8 pages without Figure 1 and
  Table 1; Figure 1 ends "Graphs and models" on page 2, Table 1 whole on page 2, heading chips
  gone). Someone else had edited several paragraphs in the meantime. Fixed with Leonardo's
  approval: "median absolute error (MAE)" to "mean absolute error (MAE)"; "although none of the
  differences is significantly different from zero" to "and none differs significantly from
  zero"; bold "Why graphs." added before the "Co-regulated CpGs ..." sentence.
- 19:05-19:30, full review of the team Doc (no Doc edits): a workflow with five lenses
  (requirements, rubric, TA, facts, format) plus an AI-policy check, then two skeptics.
  - All section 1.3 items and the 4.1 rules are covered; the public-data rule is met.
  - Must fix before submitting: export the PDF again (the review PDF predates the 18:45-19:00
    fixes); "at most 10 partners ... (mean degree about 17.7)" contradicts itself since today's
    edit (v4 had "its 10 strongest partners ... once undirected").
  - Should fix: the main dataset has no sample count; "Prior links ... Typed keeps ..." read as
    broken sentences; an AI-use note. Course pages (home, info, projects, FAQ) have no AI
    policy (Canvas and Ed not checked); Stanford's default guidance (OCS, Feb 16 2023) asks
    students to acknowledge non-incidental generative-AI use and does not permit AI to
    substantially complete an assignment unless the instructor allows it.
  - NeurIPS'22 format check on the PDF: US Letter, 1.5 in left margin, 5.5 in text width, Times
    10 pt, 17 pt title between rules, 12 pt headings, 5.5 pt paragraph gaps all match. Differs:
    no page numbers, 11.5 pt line pitch (style: 11 pt), no bottom rule in Table 1, top title
    rule 3 pt (style: 4 pt), not produced from the style file.
- 19:35-19:47, Doc edits approved by Leonardo (no AI-use line, by request):
  - Graphs: "The *co-methylation* graph links each CpG to at most its 10 strongest partners ...
    (mean degree about 17.7 once undirected). The *prior* graph links ... The *typed* graph keeps ...".
  - Data: "We use 7,418 healthy blood samples from the training part of ComputAgeBench".
  - Format: line spacing 96% on every paragraph but the title (line pitch now 11.0 pt, as in
    NeurIPS), top title rule 4 pt, bottom rule (1.5 pt) under Table 1. Page numbers could not be
    added: the Docs API has no page-number field and the Chrome extension was not connected.
  - Fresh PDF export checked: 4 pages; all fixed phrases present, no "median absolute error",
    "although" or "AI use"; the results now end on page 2 and Plan starts page 3, References
    follow on page 3.
- Checked Leonardo's submission PDF export (4 pages): page numbers 1-4 centered at the bottom; the
  text matches the 19:47 export except for the page numbers; every fixed phrase is present; the
  layout did not move (Plan starts page 3, References [1]-[28] follow).
- Checked the second submission export (Doc renamed without "(draft)"): same text as the first,
  page numbers 1-4, and the "Why graphs." and "Graphs." paragraphs are now justified.
- Updated Part A of both web pages to the final proposal text (English page version 3, Korean page
  version 5; same links). English Part A matches the final Doc word for word (token diff: only
  spacing around table cells and equation numbers). The Korean translation was checked by two
  reviewers (fidelity, Korean quality): no meaning errors; 22 wording and terminology fixes
  applied. Header chips, the Part A lead, the author line (full names) and the page footer now
  say "final proposal (Oct 20)". Part B (run status as of Oct 18) is unchanged.

## Session 12, continued - 2026-10-19 14:47 to 2026-10-20 23:00: P4 and P5 complete and analyzed
- All R1 queues are done (P5 22:34, P4 22:52 on 10-20). No training process is left.
- Runs finished (chosen epoch of epochs run, validation MAE, test MAE; F = first epoch with
  training R2 > 0 for P4):
  - P4 f2 real: F 16, 50 of 70, 6.13, 4.64 (7afc077). f2 none: F 16, 29 of 49, 5.84, 8.32 (a81dc0e).
  - P4 f3 real: 84 of 100 (cap), 4.81, 6.90 (366e767). f3 none: F 18, 18 of 38, 13.73, 16.01 (c75ab35).
  - P4 f4 real: F 15, 69 of 89, 2.57, 7.15 (94121a4). f4 none: F 14, 24 of 44, 2.63, 15.08 (7cdeb8d).
  - P5 f2 real: 71 of 91, 5.09, 3.88 (c9d6a02). f2 none: 76 of 96, 6.16, 8.18 (a8a7707).
  - P5 f3 real: 21 of 41, 6.13, 6.60 (ffacea0). f3 none: 8 of 28, 9.95, 16.06 (aa48a9e).
  - P5 f4 real: 52 of 72, 2.00, 6.63 (be21e3a). f4 none: 97 of 100 (cap), 1.90, 10.92 (18c1831).
  - No run stalled. In fold 3, both none arms had their lowest validation MAE right after
    training started to fit (P5 epoch 8, P4 epoch 18 = F); after that, validation MAE rose while
    the training fit kept improving, and patience 20 stopped them. Recorded as is.
- P5 final analysis (46be68b). Pooled test MAE over 3,707 samples, 37 studies: graphage-seq real
  5.75, no edges 10.05, ElasticNet 5.40, LightGBM 6.16, MLP ensemble 6.81, refit ElasticNet 6.25.
  Study mean with 95% CI (df 4) and pooled difference:
  - real vs none: +3.15 (1.10 to 5.20), pooled +4.30, 5 of 5 folds: model better;
  - real vs ElasticNet: -0.79 (-1.55 to -0.02), pooled -0.356: model worse, but only 0.0065
    years past the 0.35 rule and 0.022 below 0 for the CI;
  - none vs ElasticNet: -3.94 (-5.98 to -1.90), pooled -4.65: model worse;
  - vs LightGBM +0.14 (-1.92 to 2.20), vs MLP ensemble +0.71 (-1.51 to 2.93), vs refit
    ElasticNet +0.42 (-4.38 to 5.23): no clear difference.
- P4 final analysis (8509458). Pooled test MAE: RelAge-GNN real 6.14, no edges 11.31 (baselines
  as above).
  - real vs none: +4.66 (2.36 to 6.95), pooled +5.17, 5 of 5 folds: model better;
  - real vs ElasticNet: -0.81 (-2.42 to 0.80), pooled -0.74, real behind in all 5 folds by
    pooled MAE (1 of 5 by the study mean): no clear difference;
  - none vs ElasticNet: -5.46 (-6.75 to -4.18), pooled -5.91: model worse;
  - vs LightGBM +0.12 (-2.82 to 3.06), vs MLP ensemble +0.69 (-1.75 to 3.13), vs refit
    ElasticNet +0.40 (-5.09 to 5.90): no clear difference.
- Verification: wf_bb476a5f-fd0 (P5) and wf_7baa8f55-cb6 (P4), 5 agents each: two independent
  recomputations (one without pandas or repo code), data integrity (rows vs P6, epoch choice
  replayed from validation columns, P4 fit rule and init sum 904.9629099650774 in all 10 runs),
  protocol and figure, and a skeptic. Every number matches to 1e-14. The baseline rows are
  identical across P3, P4 and P5.
- Figure fix (46be68b): a possibly capped run (chosen epoch >= 90 of 100; protocol 08:51) is a
  hollow dot with a note under panel a, and panel b says "first model better/worse". Capped
  runs: P5 f0 real (100), P5 f4 none (97), P4 f0 none (99), P4 f1 real (95). P4 f3 real also
  reached the cap but chose epoch 84. P3 numbers did not change. 17 tests pass.
- Notes for the write-up (descriptive sensitivity checks; they do not change any reading):
  - Real vs none is a no-message-passing ablation, not a test of the graph's content: P4 and
    P5 have no rewired arm, and P3's rewired control read "no clear difference". Word it as
    "without edges, the released model had much higher error on unseen studies".
  - The none arms fail by collapsing or shifting whole studies (prediction SD below 0.3 x age
    SD on GSE41037, GSE20236, E-GEOD-51388, E-MTAB-2372; infants predicted about 40-50 years
    old in E-GEOD-67444 and E-GEOD-62219). P4 and P5 fail on mostly the same studies. A few
    studies give most of the gain: median study gain 0.69 (P4) and 0.13 (P5) years; real wins
    24 and 20 of 37 studies. P4: dropping E-GEOD-67444 alone makes the CI include 0. The
    direction holds in every leave-one-fold-out.
  - Validation did not warn of these failures: in fold 4 the none arm had validation MAE close
    to or below the real arm (P4 2.63 vs 2.57; P5 1.90 vs 2.00) but test MAE 15.08 and 10.92.
  - P5 "worse than ElasticNet" is fragile: it reads "no clear difference" after dropping any
    one of folds 0, 1, 2 or 4, or GSE41037, and it reverses against the refit ElasticNet. The
    two ElasticNet versions differ by 0.85 years pooled, so name the version in every sentence.
  - P4 vs ElasticNet: "no clear difference" holds under every leave-one-out, but the point
    estimate favors ElasticNet in all 5 folds.
  - The three real-graph GNNs cannot be told apart: P4 vs P5 pooled -0.38 (CI -1.23 to 1.19),
    P4 vs P3 +0.06, P5 vs P3 +0.45, all no clear difference. All three have higher pooled MAE
    than the P6 ElasticNet (by 0.74, 0.36 and 0.80 years).
  - With 5 folds the sign-flip p cannot go below 0.0625. The sample-weighted mean equals the
    pooled difference with one run, so paired.csv leaves it out; say so once.
- Next: update Part B of the team pages (run status as of Oct 18) with P3-P5; fix the P7
  figure layout in the new style; the open decisions for Leonardo (plan section 5 defaults,
  Gmail draft question 1, the 2.2 GB of scratchpad checkpoints, the P7 RGCN control).
