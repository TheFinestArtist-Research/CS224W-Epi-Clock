# Draft: RI candidates vs the published GNN clocks on the Kaggle LSO folds

**Status (2026-12-10 00:40 PST): registered as a zr exploratory comparison; see section 12,
which fixes every open choice before any RI model is fitted on the Kaggle data.** Zhiyun asked
for the run on 2026-12-10 ("研究包括你说的对比", the research includes this comparison); the idea
is Leonardo's. Leonardo has not yet reviewed the specifics. This plan changes nothing in
`protocol_p1.md`; if Leonardo later changes a rule, both readings are reported. Drafted
2026-12-10 by zr's agent.

## 1. Question

Leonardo's idea, relayed by Zhiyun on 2026-12-10: compare our models with the existing GNN clocks, not
only with ElasticNet. The RI studies (`reports/plan/ri_continuous_zr_20261209.md`) found
non-graph neural recipes with lower cohort-mean MAE than the run's legacy ElasticNet on 15
internal ComputAgeBench units. They never included GraphAge, RelAge-GNN or graphage-seq, which
ran only in P3-P5 on the Kaggle data. The two sets of numbers come from different data and folds
and cannot be compared directly.

Question: on the Kaggle seed-0 LSO folds of P3-P6, does a fixed RI candidate have a lower error
than each published GNN clock, and than ElasticNet?

ElasticNet stays in the comparison. If the published clocks are weaker than ElasticNet under
LSO, beating them alone would not show progress.

## 2. Relation to P8

The F1a entry of `protocol_p1.md` section 8 (2026-10-31 07:33) defines P8: the GNN-push clocks
R\* and H\* on the same Kaggle folds, against P6's ElasticNet and the three published clocks,
with fixed pass marks. As of this draft, `main` shows no S0-S5 results of the push and P8 is
listed as "not run" in `docs/PROJECT.md` (the same question is open in
`log/2026-11-29_zr_p9_start.md`). This plan does not change P8 or its pass marks. It adds the RI
candidates as a separately labeled comparison and reuses P8's comparators, data and reading
rule.

## 3. What has been seen before this plan (exposure)

- All complete RI results on the ComputAgeBench internal units
  (`reports/diagnostics/ri*_zr_20261209.md` and the private run summary).
- The P3-P6 Kaggle test aggregates that the F1a entry lists as seen, among them the pooled MAEs
  used for the P8 pass marks: P6 ElasticNet 5.40, GraphAge 6.20, RelAge-GNN 6.14,
  graphage-seq 5.75 years.
- While drafting, the agent also read `results/graphage_lso_baselines/metrics.csv` (P6 pooled
  and study-macro MAE: ElasticNet 5.396; refit ElasticNet 6.246; LightGBM 6.156; AltumAge-style
  MLP seed ensemble 6.812 years).
- No RI model has been fitted or scored on the Kaggle data. No P3-P5 per-epoch file has been
  opened.

The candidates in section 4 are fixed here from the ComputAgeBench internal results only, before
any RI model sees Kaggle data. The Kaggle aggregates above did not influence that choice, but
they were known.

## 4. Candidates (fixed now)

Primary (one recipe each, no further choice after this plan):

- **C1, HuberMLP five-rotation** (RI16 recipe): the Huber MLP with its five-rotation ensemble,
  with the RI16 architecture, loss, learning-rate grid (2 rates), 3 replicas and epoch rule
  unchanged. Each rotation rebuilds its own fitting-row screening, preprocessing and ElasticNet
  support, and the five rotation predictions are averaged in transformed age.
- **C2, raw-year Huber PLE-TabM five-rotation** (RI18F `year_huber3`): official PLE-TabM with
  the individual-member raw-year Huber loss, delta 3 years. The architecture, bins, learning
  rates, replicas and epoch rule are as in RI18F.

Secondary, labeled:

- **C2+C1 fixed half blend** (RI18F `year_huber3_fixed_half_HuberMLP`): the 0.5/0.5
  transformed-prediction blend of C2 with C1. The weight is fixed; there is no weight search.
  It was chosen after earlier internal outcomes, and the write-up says so.
- **C3, our signed GNN with raw-year Huber** (RI05E `signed`), with its same-recipe MLP
  (RI05E `mlp`). This answers "our GNN vs theirs". Include only if Leonardo agrees (section 10).

All candidates were picked after the internal RI results were known, so the Kaggle run is their
first test on new data, but not a prospective confirmation of the recipe search.

## 5. Data, folds and validation rows

- Kaggle data on the P6 rows: 3707 samples, 37 studies. Outer folds: the seed-0 LSO folds in
  `results/graphage_split/predictions_cv.csv.gz` (protocol `lso`, seed 0; 5 folds, 688-782 test
  samples per fold), as fixed in section 6.
- Inside each outer fold, the training studies are split into 5 study groups with
  `splits.group_folds` (seed 0), as in section 6. Group 2 is the P3-P5 validation set, so
  rotation 0 of C1 and C2 uses group 2 for validation. Rotations 1-4 use each other group once.
  All five rotations fit only on outer-training rows.
- Every transform is fitted on each rotation's fitting rows only: CpG screening, imputation
  statistics, scaling, PLE bins and the ElasticNet support used by the RI recipes. For C3, the
  graph edges are also fitted on those rows. Epochs, learning rates and any ElasticNet gate are
  chosen on that rotation's validation rows.
- The outer test fold is never seen during fitting or selection (sealed mode: no test
  predictions are built during development, and a new test checks this; the F1a entry planned
  the same check for `train_gnn.py`).
- The 369 ComputAgeBench training samples that are also in the Kaggle data: the candidates are
  trained on Kaggle rows only, so these samples cannot leak through training. The candidate
  choice used ComputAgeBench results that include them; the write-up says so.

## 6. Comparators (existing runs, not rerun)

- P3 GraphAge, P4 RelAge-GNN and P5 graphage-seq, real-graph arms, primary versions (the
  `analysis/` tables in `results/third_party/{graphage_lso,relage_lso,graphage_seq_lso}/`).
  The P10 cap-200 versions are a sensitivity analysis only, as in the 2026-10-31 08:53 entry.
- P6 ElasticNet (seed 0) and the refit ElasticNet (`results/graphage_lso_baselines/`). They
  differ by 0.85 years in pooled MAE, so every statement names the version.
- P6 LightGBM, descriptive.

Each comparison uses only the folds that every compared model finished. A stalled or missing
fold is listed and left out.

## 7. Seeds and runs

- Outer folds: the single seed-0 fold set fixed by section 6.
- Model seeds: 3 replicas per configuration, as in the RI recipes (`AGENTS.md`: at least 3
  seeds). The comparators are single runs (section 6).

## 8. Reading rule

The P3-P5 rule (section 6 and the 2026-10-15 13:14 entry), unchanged:

- For each test study, d = MAE(comparator) - MAE(candidate) (positive = candidate better). Use
  the mean over studies, with the SE clustered by outer fold (5 folds, t with 4 df), via
  `src/analyze_third_party_lso.py` or a script that reproduces its `cohort_stats`.
- A difference counts only if the 95% CI excludes 0 and the pooled-MAE difference is larger than
  0.35 years in the same direction. Otherwise the reading is "no clear difference", which is not
  equivalence.
- Primary family: C1 and C2 against GraphAge, RelAge-GNN, graphage-seq and P6 ElasticNet
  (8 pairs), with Holm as in P8. Each pair's unadjusted reading is also reported. The refit
  ElasticNet, LightGBM, the blend and C3 are descriptive.
- Also reported: the pooled-MAE and study-mean MAE of every model, per-fold differences and
  folds won. Name the MAE scale in every statement.
- Stated in advance: with df 4, a "counts" reading is unlikely even for a real gain of about
  0.3 years.

## 9. Compute and steps

Estimate from the RI runs on the 12 GB GPU of zr's machine, scaled to 5 units of about
0.75 times the rows: C1 about 0.4-0.75 GPU-hours, C2 about 0.4-0.85, C3 with its MLP about
0.4-0.75, plus about 20% for the independent replay. Total about 1-2.5 GPU-hours. Most of the
time is code work, about 1-2 days.

1. Leonardo approves this plan, or changes it. A dated section-8 entry records the approval
   and the exposure in section 3, before any code.
2. Code in a new script (for example `src/ri_kaggle_lso_zr.py`) that maps the Kaggle folds into
   RI units, reuses the RI model code unchanged, and has sealed mode, tests and docstrings. Run
   the full CI.
3. Smoke run on one fold that measures only time and memory. It reads no test metric.
4. Open a `gpu-run` Issue with the commit, the exact command
   (`--out-tag _zr_ri_kaggle_lso`), peak RAM and VRAM and the GPU-hours.
5. Full run, then an independent replay of predictions and selections.
6. Score the test folds once with the analysis script committed before step 5. Write a report
   with every candidate and comparator and the scope of each claim.

## 10. Open questions for Leonardo

1. Is P8 (S6 of the GNN push) still in scope, and should this comparison sit inside P8 or next
   to it?
2. Include C3 (our signed GNN and its MLP), or only C1, C2 and the blend?
3. Holm over the 8-pair family as in P8, or the unadjusted P3-P5 reading only?
4. Run on zr's 12 GB GPU or on Leonardo's machine through a `gpu-run` Issue?
5. The P3-P5 test-blindness rule: this plan needs only the `analysis/` tables (allowed for
   teammates). Confirm that no closed file is needed.

## 11. What we will not do

- Choose any setting, candidate, weight or epoch on the Kaggle test folds.
- Add candidates or seeds after seeing a Kaggle result without reporting both.
- Rerun or change the published models or the six hashed `third_party/` modules.
- Drop studies from the primary analysis.

## 12. Registration (2026-12-10 00:40 PST, before any Kaggle fit of an RI model)

Written after the merge of Leonardo's `lk/p8-kaggle` branch. That branch holds the **P8
substitute** (`protocol_p1.md` section 8, entry "2026-12-08 21:45 PST, P8 substitute"): the
frozen P1 models (in-run ElasticNet, GCN and controls, Graph-EN) on exactly P6's Kaggle rows,
read with the P8 rule. This comparison sits next to it, uses the same rows, comparators and
statistics code, and is labeled "RI Kaggle comparison (zr, exploratory)" in every output.

Seen before this registration, in addition to section 3: the commit subject of the P8
substitute results ("Graph-EN lowest pooled MAE, no pair passes the pre-set rule"), its
`settings.json`, and its protocol entry with the dry-run validation MAEs it lists. The agent
did not open `results/p8_kaggle_lk/analysis/` or its predictions. Loading check (00:37 PST,
Drive copy of the Kaggle data, read-only): 3707 x 20318 matrix, 37 files, rows equal
`results/graphage_lso_baselines/splits.csv`; only row counts per fold and study group were
printed.

Choices fixed now (they answer section 10 for this run):

1. **Placement:** next to the P8 substitute, not inside P8. P8's own R\*/H\* clocks do not exist.
2. **Candidates:** C1 and C2 primary, the fixed half blend secondary. **C3 is not run** (the P8
   substitute already compares our P1 GCN with the published clocks on these rows).
3. **Rows:** `p8_kaggle_lk.load` and `check_rows` (stop unless the rows equal P6's
   `splits.csv`). Outer fold f: test = P6's test rows. The outer-training studies are split into
   P6's 5 study groups (`splits.group_folds`, 5 groups, seed 0). Rotation order of validation
   groups: 2, 0, 1, 3, 4 (rotation 0 = P6's validation group). Each rotation fits on the other 4
   groups.
4. **Preprocessing per rotation** (fitting rows only, as `final_push_common_ac.prepare_inner_unit`
   through `train_gnn.prepare_fold` with the P1 defaults): top 2000 CpGs by |r| with age (at most
   10% missing), mean imputation, standardization, in-run ElasticNet (penalty by validation MSE);
   the neural input is that ElasticNet's nonzero support. Cohorts = Kaggle studies; donors = sample
   IDs (no donor IDs in the Kaggle data). PLE bins for C2: 16 quantile bins of the fitting rows.
5. **C1 (RI16 HuberMLP):** `gnn_models.MLPClock`, Huber loss (delta 1) on the standardized Horvath
   target, AdamW, wd 1e-4, batch 128, clip 10, learning rates {1e-3, 3e-4}, 3 replicas, up to 500
   epochs, patience 40, best epoch by validation cohort-mean MAE (`ri_continuous_zr.fit_candidate`,
   unchanged). Seeds 61000 + 100 f + 1000 r + replica (r = rotation index 0-4).
6. **C2 (RI18F year_huber3):** official TabM (width 128, k 8, 2 blocks, dropout 0.2) with PLE
   (version B, width 8, no activation), raw-year Huber loss (delta 3 years) on each member, same
   optimizer, grid, replicas and epoch rule (`ri18f_year_ple_zr.fit`, unchanged). Seeds 71000 +
   100 f + 1000 r + replica.
7. **Selection and aggregation:** in each rotation and for each candidate, the learning rate with
   the lowest validation cohort-mean MAE of the 3-replica mean prediction. The candidate's
   prediction = mean over the 5 rotations of that 3-replica mean, in transformed age, then the
   Horvath inverse (years). Blend = 0.5 x C1 + 0.5 x C2 in transformed age (fixed weight). The
   test rows are predicted once per rotation, after training; nothing is chosen on them.
8. **Seeds layer:** the primary comparison uses that ensemble prediction (one layer, as the
   comparators' single runs). Descriptive: three replica clocks (replica i of the chosen learning
   rate, averaged over rotations), pooled MAE mean and SD over i = 0, 1, 2.
9. **Reading:** exactly the P8 substitute's statistics code (`src/analyze_p8_kaggle_lk.py`:
   `load_comparators`, `pair_row`, `unadjusted`; `analyze_controls.holm`). Family = C1 and C2 vs
   P6 ElasticNet, GraphAge, RelAge-GNN, graphage-seq (8 pairs): pass if Holm p < 0.05, d > 0 and
   pooled_gap > 0.35 years. Every pair also gets the unadjusted P3-P5 reading. Secondary,
   descriptive: blend vs the 4 comparators; C1 vs C2; C1 and C2 vs the P8 substitute's in-run
   ElasticNet, gcn and genet (seed-averaged MAE per study). Scale: pooled MAE (years) and the
   mean over 37 studies of the per-study MAE difference; never mixed.
10. **Compute:** zr's RTX 4070 (12 GB), private run folder outside git and Drive, checkpoints
    every epoch (resume restores model, optimizer and RNG state). 5 folds x 5 rotations x 2
    candidates x 2 rates x 3 replicas = 300 fits. A one-rotation sealed smoke run (no test design
    built) measures only time and memory first.
11. **Missing units:** nothing is dropped or rerun after a result is seen. A crashed fit resumes
    from its checkpoint; the test MAE is read only after all 25 rotations finish and an
    independent replay of the selections and predictions passes.

Code: `scripts/ri_kaggle_lso_zr.py` (run) and `scripts/analyze_ri_kaggle_lso_zr.py` (reading),
both committed before the full run starts. Outputs: `results/ri_kaggle_lso_zr/`.

