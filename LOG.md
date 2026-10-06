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
