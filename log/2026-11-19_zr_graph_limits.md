# 2026-11-19 zr: can any graph improve the LSO clock? Checks on validation rows, and a proof sketch

- Author: Zhiyun Ren (zr)
- Agent: Claude Code, Opus 5.5
- Branch: zr
- Commits: `b5389d0` (scripts, results, report, log), then the index commit
- Time: about 00:00-02:20 PST on 2026-11-19 (`date` readings 00:47, 01:31, 02:17)

## Why

Zhiyun asked for a real way to improve age prediction under LSO, preferably with a graph network,
and, if no graph helps, a mathematical reason. Starting point: P1/P2/P7 show no clear graph
effect; the GCN trails ElasticNet by about 1 year cohort-mean (P1); the neighbour-difference check
(`log/2026-11-11_zr_laplacian_check.md`) was NO-GO.

## What changed

- `reports/theory_zr/graph_limits_zr.md` (new): three propositions with proofs or proof sketches,
  a synthetic check and the empirical summary below.
- `src/graph_limits_sim_zr.py` (new) and `tests/test_graph_limits_sim_zr.py` (new, 4 tests,
  synthetic data only): the synthetic check of the bounds.
- `src/graph_ideas_zr/` (new): the exploratory scripts of this session, run as they are (see its
  `README.md`). `results/graph_ideas_zr/` (new): their outputs (`exp1.csv` ... `exp8.csv`,
  `exp8_pred.csv.gz`, 2.3 MB, validation-row predictions only).
- `src/build_results_index_zr.py`: rule for `graph_ideas_zr*` folders (exploratory, validation rows
  only, record-count headline). `results/INDEX_zr.md`, `index_audit_zr/catalog_zr.json` and
  `verification_zr.json` rebuilt (snapshot `2a3022f` -> `b5389d0`): 1 folder, 1 source and 1
  count claim added, nothing else changed.

## Checks

- `py -3.11 -m pytest tests/test_graph_limits_sim_zr.py -q` (`MKL_CBWR=COMPATIBLE`): 4 passed.
- CI subset (`-m "not thirdparty and not needs_data and not gpu"`, empty `CS224W_DATA`,
  `MKL_CBWR=COMPATIBLE`): 513 passed, 1 failed, 1 skipped, 42 deselected, in 502 s. The failure is
  `test_results_index_zr.py::test_zr_snapshot_validates` ("Directory coverage is incomplete"),
  caused by the new untracked `results/graph_ideas_zr/`: with that folder moved out,
  `tests/test_results_index_zr.py` gives 10 passed. After the index rebuild the CI subset gives
  514 passed, 1 skipped, 42 deselected, in 498 s.
- Independent recheck of the exp8 headline from `exp8_pred.csv.gz` with plain numpy/pandas (not
  `common.metrics`): ElasticNet-2k pooled 3.2730 / cohort-mean 3.4611, 4-way average 3.0847 /
  3.2806, the same as the run's own table. Averaging in years instead of the transformed scale
  gives 3.0843 / 3.2802.
- ElasticNet-2k gives the same validation numbers in exp1, exp2, exp4 and exp7 (pooled 3.273,
  cohort-mean 3.461), and is close to the 3.274 of `laplacian_check_zr_s012`.
- Found in passing: `src/laplacian_check_zr.py` line 110 has a comment in the middle of the
  `ElasticNetCV(...)` call (`# int: path length max_iter=args.max_iter,`), so `max_iter` is not
  passed and scikit-learn's default (1000) was used, not the 2000 in its `config.json`. Not
  fixed here; that run's 64 convergence warnings may come from it.

## Runs

All on Zhiyun's PC (Windows, Intel i9-14900F, CPU only, Python 3.11.9, scikit-learn 1.7.2,
torch 2.14.1+cpu), run by zr through Claude Code, at commit `e152af7` plus the untracked scripts,
2026-11-19 about 00:10-02:16 PST. `CS224W_DATA` = the shared Drive Data folder. The scripts were
run from the session scratch folder; the copies in `src/graph_ideas_zr/` differ only in added
docstrings. Command form: `py -3.11 <script> <repo> <cache> <out.csv>`, cache in the session
scratch folder (not in the repo or Drive).

Rows: per (seed 0-2, outer LSO fold 0-4 of `outer_folds.csv`), the outer-training rows only,
split into inner-train and validation rows exactly as `train_gnn.run_fold` (validation = group 0
of `make_folds("lso", ..., 6, seed=2000 + 1000 * seed + fold)`). CpG screen, imputation and
scaling from inner-train rows as `train_gnn.prepare_fold`. No outer test fold was read, scored or
printed. Nothing test-related was seen.

The CPU was shared with another job of Zhiyun's (CS230), so run times are not representative.
exp3 was stopped after 2 of 15 folds and exp6 after 1 of 15 (too slow at this load, and both were
negative so far). MLP results change by about 0.05 years with the torch thread count (exp4 used 8
threads, exp8 12; `mlpS` 3.380 vs 3.330 pooled), a measure of their run-to-run noise.

## Results

Scope of every number: ComputAgeBench, LSO, validation rows inside the training studies, 3 seeds
x 5 folds = 15 units, MAE in years, mean over units. Reference: ElasticNet (l1_ratio 0.5, 20
alphas by cohort-grouped 5-fold CV on inner-train rows) on the top 2,000 CpGs, called EN-2k here;
it is not P1's in-run ElasticNet (`train_gnn.fit_enet`, 40-value alpha path), so name it when
comparing.
"Diff" = MAE(EN-2k) - MAE(arm), positive = better than EN-2k; t intervals over the 15 units are
too narrow (seeds re-split the same cohorts). Exploratory: no rule was fixed before these runs.

EN-2k: pooled 3.273, cohort-mean 3.461.

1. Error split (exp1). Mean absolute cohort offset 1.517 years; MAE after removing each
   cohort's offset 2.913 years pooled. An oracle for study offsets could gain at most about
   0.36 years pooled.
2. Study-shift methods (exp1, exp2), pooled diff: anchor regression gamma 0.5 +0.012, others
   worse (gamma 0 -0.47, 20 -0.37); RUV-style factors of 4,000 age-unrelated CpGs (5, 20, 50 PCs)
   -0.04 to -0.07; linear cohort-context model (transductive: deviation model on cohort-centred
   values + EN-2k cohort mean) +0.021 pooled, +0.014 cohort-mean.
3. Weight smoothness (exp5), normalised Dirichlet energy on the pilot co-methylation graph
   (|r| >= 0.45, 10 partners) vs 20 degree-preserving rewirings, mean over 15 units: ElasticNet
   1.83 vs 2.00, ridge 1.53 vs 2.00, marginal age correlation 0.09 vs 1.62 (2 = neighbour values
   uncorrelated). The clock weights are only slightly smoother on the real graph.
4. SGC+MLP (exp4, exp7): `MLPClock` on ElasticNet's non-zero CpGs after (x + neighbour mean)/2 on
   the co-methylation graph, 3 inits averaged. Real graph minus control, pooled / cohort-mean:
   - alone, 1 hop: vs rewired +0.069 / +0.003, vs ER +0.019 / -0.039, vs no graph +0.001 / -0.060;
   - blended 50/50 with EN-2k, 1 hop: vs rewired +0.019 / +0.004, vs ER +0.007 / +0.001, vs the
     no-graph blend +0.016 / -0.003;
   - blended, 2 hops: vs rewired +0.059 / +0.054, vs ER +0.069 / +0.063, vs the no-graph blend
     +0.032 / -0.002. Random-graph smoothing hurts; real-graph smoothing does about as well as no
     smoothing.
   - ElasticNet on all 2,000 smoothed CpGs: real vs rewired +0.010 / +0.013, vs EN-2k -0.022 / -0.013.
   - The first fold alone showed a large real-graph gain (4.04 vs 4.48 rewired vs 4.53 EN-2k);
     it did not hold over 15 units.
5. Sample graphs: GNN inside each cohort stacked on ElasticNet (exp3, 2 units, kNN / complete /
   cross-cohort / none): no unit better than EN-2k (epoch choice fell back to "no correction" or
   epoch 0). kNN smoothing of predictions inside each validation cohort (exp4): lambda 0.25
   -0.062 pooled, lambda 0.5 -0.411.
6. Genomic-window regional features (exp6, 1 unit only, W = 500 / 1,500 bp, hg38): EN on regional
   means 4.99 / 5.20 vs 4.53 raw; raw + regional 4.64 / 4.61. Not pursued.
7. Non-graph levers (exp4, exp8), pooled / cohort-mean diff, units better on pooled:
   - EN on 5,000 CpGs: +0.042 / +0.059, 11/15;
   - avg(EN-2k, EN-5k): +0.077 / +0.086, 14/15;
   - avg(EN-2k, MLP on EN-2k's CpGs): +0.101 / +0.079, 12/15;
   - avg(EN-2k, EN-5k, MLP-2k, MLP-5k): pooled 3.085, cohort-mean 3.281; +0.188 / +0.180,
     13/15; per seed +0.14, +0.20, +0.22 (pooled). The gain is within-cohort error (2.91 to 2.74).
   All are below the 0.35-year bar that P3-P5 use, and all are on validation rows.

Reading: on these validation rows no graph variant gave a clear gain over its non-graph or
random-graph control (all differences within about 0.07 years on both scales; for one model
family, seeds 0-2). This is "no clear difference", not equivalence. The theory note gives a
reason: under a linear-Gaussian batch model, no per-sample predictor (any CpG-graph GNN) can beat
the best linear clock, and a co-methylation graph adds no information beyond the training
covariance. Only cohort context (a graph over a study's samples) can lower the attainable error,
and here at most by about 0.36 years even with an oracle.

## Next steps

- Leonardo / team: decide whether the 4-way average (or EN on more CpGs) becomes a protocol entry
  with a test-fold run, like the ensemble test drafted in `log/2026-11-11_zr_laplacian_check.md`.
  It fits plan_gnn_push's H_MLP comparison; it is not a graph result.
- Cohort-context (transductive) methods use the test study's unlabelled samples. They need a
  protocol decision before any test-fold use; the oracle bound above says the gain is small.
- Fix the `max_iter` comment bug in `src/laplacian_check_zr.py` (and say so in a log) if that
  script is rerun.

## Protocol notes

- No protocol change. Every number here is exploratory and on validation rows. No per-epoch or
  test-fold metric was computed or seen.
