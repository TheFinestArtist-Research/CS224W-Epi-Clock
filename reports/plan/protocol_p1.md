# Analysis protocol, fixed before the runs (P0)

Written 2026-10-15 at about 02:40 PDT (commit 0c7cd0e), before any P1 run started. It fixes the settings and the tests for
P1 (GCN graph controls with 10 seeds) and the rules that later steps (P2-P6 in
`plan_real_question.md`) reuse. The settings are the defaults proposed to Leonardo on 2026-10-14.
On 2026-10-23 he accepted sections 1-7 and the section 8 entries as written, after a summary in
chat (section 8, 23:25 entry). Any change goes in section 8 with its date and reason. A change
made after P1 results exist is reported as a change, and the result under the original rule is
reported too.

## 1. Data and input

- ComputAgeBench training set as in the pilot: 7,418 samples, 46 studies, 44 cohorts (studies that
  share people are merged: GSE116378+GSE77445, GSE125105+GSE128235). The cohort is the LSO unit.
- Raw beta values on the common-CpG matrix. Quantile normalization stays a secondary analysis,
  because it was chosen after seeing LSO test folds (LOG.md, session 5).
- Per outer fold, using inner-train rows only: top 2,000 CpGs by |Pearson r| with transformed age
  among CpGs with at most 10% missing values; imputation and standardization; graphs.

## 2. Folds

- Outer folds: `results/splits/outer_folds.csv`, columns `lso_s0` to `lso_s9`. Seeds 0-2 are the
  pilot's folds. Seeds 3-9 were added with `src/extend_folds.py`, which uses the same rule
  (`splits.make_folds`) and first checks that it reproduces seeds 0-2 exactly.
- Inner validation (`train_gnn.run_fold`), as in the pilot: the outer-training cohorts are split
  into 6 groups of whole cohorts with `splits.group_folds` (seed 2000 + 1000 x seed + fold),
  balanced by samples, not by number of cohorts; group 0 is the validation set. Across the 50 P1
  folds it holds 13-21% of the outer-training samples and 1-10 cohorts. In 3 folds (seed 2 fold 1,
  seed 6 fold 2, seed 7 fold 3) it is GSE147740 alone.
- Every model sees the same outer folds, inner-train rows, validation rows and CpGs.

## 3. Models and settings (P1)

All settings are the `train_gnn.py` defaults that the pilot used. Nothing is tuned for P1 beyond
what each model tunes on validation rows inside the fold.

| Model | Graph | Chosen on validation rows |
|---|---|---|
| ElasticNet (`enet`) | none | alpha (40-value path, l1_ratio 0.5) |
| LightGBM (`lgbm`) | none | boosting round (up to 3,000) |
| MLP (`mlp`) | none | epoch |
| Graph-EN (`genet`, `genet_rewired`) | co-methylation; rewired | graph-penalty strength and alpha |
| GCN (`gcn`) | co-methylation: \|r\| >= 0.45 on inner-train rows; each CpG keeps at most its 10 strongest partners, then the graph is made undirected, so degrees can exceed 10 (pilot LSO folds: mean degree 17-18.5) | epoch |
| GCN controls (`gcn_rewired`, `gcn_er`, `gcn_empty`) | degree-preserving rewiring (same degrees and edge count); Erdos-Renyi G(n, p) with the same expected edge count; no edges | epoch |

- Neural models: the GCN arms use hidden 32 and 2 message-passing layers. The MLP is `MLPClock`
  with fixed hidden layers of 256 and 64 units plus a linear skip (`--hidden`/`--layers` do not
  apply to it). Both use dropout 0.2, AdamW lr 1e-3, weight decay 1e-4, batch 128, up to 150
  epochs, patience 20 and gradient clipping 1.0. The epoch with the lowest validation MAE is kept
  (the untrained state counts as a candidate). No refit on validation rows.
- Pairing: the four GCN arms share the model seed (initial weights and batch order), so they
  differ only in the edges. Control graphs are drawn again for each seed and fold.
- Seeds 0-9. LSO only. The random-split protocol and the LSO - random gap keep the pilot's
  3 seeds.
- Rerun noise: ElasticNet, LightGBM and the MLP give identical predictions on a rerun of the
  same code. The GCN does not (GPU scatter-add order), and under LSO the difference is large: the
  same GCN fitted twice in one run (`gnn_pilot_icc_gcn`, `gcn` vs `gcn@lr=1e-3`, same settings
  and initial weights) differed by 0.16 +- 0.32 years in pooled MAE (SD over 3 seeds) and by up
  to 3.2 years in one fold. Every GCN arm carries this noise; pairing by seed does not remove it.
  We report the run as it is and do not rerun.

## 4. Primary test: does the co-methylation graph help the GCN?

For each seed s and cohort c (44), MAE_sc(m) is the mean absolute error of model m on that
cohort's samples in seed s (each cohort is in the test fold once per seed). For each control k in
{rewired, ER, empty}:

- d_sc = MAE_sc(GCN on control k) - MAE_sc(GCN on the real graph). Positive means the real graph
  helps. The statistic is mean d over all (seed, cohort) cells, which equals the mean over the 44
  cohorts of the seed-averaged difference.
- The cells are not independent: in one seed, the cohorts of an outer test fold share one fitted
  model pair and one control-graph draw, and each cohort recurs in every seed. The test therefore
  uses a two-way cluster-robust SE (clusters: the 50 (seed, fold) units and the 44 cohorts;
  Cameron, Gelbach and Miller 2011) and a t distribution with min(50, 44) - 1 = 43 degrees of
  freedom; two-sided p-values, Holm-corrected across the three controls.
- Also reported (not used to decide): a sign-flip test that flips whole (seed, fold) units; the
  Wilcoxon signed-rank test and a bootstrap over the 44 seed-averaged cohort differences (these
  treat cohorts as independent and are anti-conservative); the number of cohorts where the real
  graph wins; the sample-weighted mean d.

Reading the result:

- **The graph helps** if all three corrected p-values are below 0.05 and all three mean
  differences are positive.
- **The graph hurts** if all three corrected p-values are below 0.05 and all three mean
  differences are negative.
- **No useful graph effect** if neither of the above holds and, for all three controls, the 90%
  CI of mean d (cluster-robust) lies inside +-0.3 years (equivalence, TOST at 0.05).
- Otherwise **inconclusive**. The three per-control results are reported either way.
- The rules are checked in this order. If "helps" or "hurts" holds and all three 90% CIs also lie
  inside +-0.3 years, the result is reported in that direction, marked as smaller than the margin.
- The margin: 0.3 years is the SD over seeds of the pooled-MAE difference between two identical
  GCN fits (0.16 +- 0.32, above). On the cohort-mean scale used here the same two fits differ
  more (per seed +0.26, -0.10, +1.10; SD 0.61), and with 3 seeds their mean d is 0.42 with a
  cluster-robust SE of 0.40 (`results/paired_controls_cohort_aa_check.csv`). With 10 seeds the SE
  should be roughly 0.2 (a projection), so a 90% CI half-width is about 0.35 and the equivalence
  outcome may be out of reach: with this design, "inconclusive" is a likely result when the true
  effect is small. The margin is kept as written.

Sensitivity analyses (reported, not used to decide): the same test without GSE147740 (43 cohorts;
the largest cohort, 1,024 samples, and the one ElasticNet misses most under LSO); the
sample-weighted mean instead of the cohort mean; per-fold pairs as in the pilot
(`analyze_controls.py`).

## 5. Secondary comparisons (descriptive, no multiplicity claim)

- GCN (real graph) vs ElasticNet, MLP and LightGBM; MLP vs ElasticNet; Graph-EN vs ElasticNet and
  vs `genet_rewired`. Same cohort-level statistics as section 4.
- Pooled sample-level MAE, median absolute error, bias and Pearson r: mean and SD over the 10 seeds.
- Per-study table and age-group, platform and cell-type subsets (`train_gnn.summarize`).

## 6. Rules for later steps

- **P2 and P7 (other GNNs):** 3 seeds (0-2), the same four graph arms, the same test as section 4.
  With 3 seeds these tests have low power, and we will say so.
- **P3-P5 (published code on the Kaggle data, leave-study-out):** one run per arm. The epoch is
  chosen on validation rows only, with patience 20 and a cap of 100 epochs, the same for every arm.
  The authors' rule (validation improves and test MAE < 5.5) is not used. Outer folds: the seed-0
  LSO folds that ElasticNet and LightGBM used (`results/graphage_split/predictions_cv.csv.gz`,
  protocol `lso`, seed 0; 688-782 samples per fold). Results are reported per study. With one run per arm, only differences far above the refit noise count.
- **Validation rows in P3-P5:** whole studies, not random rows: the training studies of each
  outer fold are split into 5 study groups with `splits.group_folds` (seed 0) and group 2 is the
  validation set, mirroring the authors' "fold 2 of 5" on rows. The same rows serve every arm.
- **Graph arms in P3-P5:** *real* = the authors' graph built on inner-train rows. *Rewired* =
  degree-preserving double-edge swaps of the real graph's undirected pairs (10 swaps per edge,
  seed 0), both directions kept; each new pair takes the attribute row (r, same chromosome, same
  gene) of a random real pair, so attributes keep their distribution but carry no pair
  information. *No edges* = an empty edge list. PNA layers in every arm use the real graph's
  degree histogram, so the arms share the scaler constants (with no edges the authors' degree
  function fails, and an all-zero histogram gives NaN).
- **Baselines for P3-P5 (P6):** fitted on the same inner-train rows and chosen on the same
  validation rows as the published model.

## 7. What we will not do

- Choose k, the threshold, the degree cap, hyperparameters or normalization by looking at test
  folds.
- Drop studies or cohorts from the primary analysis.
- Add seeds to P1 after seeing the result. If more seeds are run later, both results are reported.

## 8. Changes

- 2026-10-15 02:45 PDT, while P1 was running but before any P1 result was read: added the "graph hurts" outcome to section 4. The
  first version had no outcome for a significantly worse real graph. This came up when the new
  cohort-level code (`analyze_controls.py --cohort`) was tested on the pilot runs, whose results
  were already known (`results/paired_controls_cohort_pilot.csv`; 3 seeds, unpaired initial
  weights; the pilot's seeds 0-2 use the same outer folds as P1's seeds 0-2).
- 2026-10-15 02:55 PDT, before any P3-P5 code or run existed: added the validation-row rule and
  the graph-arm definitions for P3-P5 to section 6 (the readiness plan named permuted control
  attributes as a decision to fix in advance).
- 2026-10-15 03:07 PDT, while P1 was running and before any P1 result was read (changes from a
  verification workflow, 40 agents):
  - Section 4, primary test: the Wilcoxon test over 44 cohorts treated the cohorts as independent.
    In the pilot, gcn vs gcn_er gave p = 0.005 with it but p = 0.21 when whole (seed, fold) units
    were flipped, and two identical GCN fits gave a cohort-level 90% t CI of 0.04-0.80. The
    primary test is now the two-way cluster-robust t test on the same statistic (mean d); for the
    identical fits it gives p = 0.32. The Wilcoxon test is still reported.
  - Section 4, reading rules: they could overlap (a small significant effect can also pass the
    equivalence test), and the code checked "helps", then equivalence, then "hurts", so a small
    harm read as "no effect". Now both directions of significance are checked first.
  - Section 4, margin: the justification cited the pooled-MAE refit noise; it now also gives the
    cohort-scale numbers. The margin is unchanged.
  - Wording only (no change to code or runs): inner validation (section 2), MLP architecture,
    degree cap, Erdos-Renyi edge count and rerun noise (section 3), GSE147740 (section 4).
- 2026-10-15 04:38 PDT, during the run (not a change to the plan): both P1 Python processes ended
  at 04:38:38 without a traceback, most likely the harness's low-memory stop. The checkpoints were
  intact: 26 of 50 outer folds of `gnn_pilot_p1` and 31 of 50 of `gnn_pilot_p1_linear` were
  complete. Both runs were restarted at about 04:48 with `--resume`, which keeps the finished
  folds and reruns the rest. Every fold is seeded by (seed, fold), so the resumed folds are the
  same jobs as in an uninterrupted run (up to the GPU nondeterminism of section 3). While
  diagnosing the stop I read the last lines of both logs. They showed the per-fold test MAEs of
  4 outer folds of the GCN run (seed 4 folds 2-4, seed 5 fold 0) and about 3 of the linear run
  (seed 5 folds 2-4, seed 6 fold 0). Nothing in sections 1-7 was changed after that.
- 2026-10-15 05:15 PDT, before any P4 code or run existed: the RelAge-GNN rules for P4 (from a
  3-agent design workflow, wf_b4f188ce-f44; cell numbers are 0-based indices into the released
  notebook's 279 cells). They add to section 6 and change nothing there.
  - Model: the released gated `MultiGraphNet` (cell 116), trained from scratch. The released
    checkpoint (no gate) is not used.
  - Graphs, as in the released code (cell 59), not the paper: G1 = \|r\| > 0.70; G2 = same
    chromosome AND \|r\| > 0.7; G3 = same gene symbol (a missing symbol never matches). No
    self-loops, both directions, edge attributes r / 1 / 1, correlations from the inner-train rows
    only. Built with a row-blocked copy of the authors' function that is tested equal to it.
  - PNA degree constants: per outer fold, the authors' degree function (the commented-out path in
    cell 189) applied to the real G1, G2 and G3 on the inner-train rows; conv k gets G_k; the same
    constants in every arm. `deg/deg.pt` is not loaded: its rows include our LSO test studies, it
    comes from an older graph definition, and it feeds the branches in another order. Its
    constants are reported for reference.
  - Arms: real and none (empty edge lists for all three relations); 5 folds x 2 arms = 10 runs,
    one run each. A rewired arm (each relation rewired on its own, as in section 6) is optional
    and runs only if GPU time allows (P10). No Erdos-Renyi arm.
  - Rows, order, selection: the same outer folds, validation rows (group 2 of 5) and Kaggle 94-file
    data as P3 and P6 (this overrides the code's `desired_fold` of 4); the Spartan file order;
    validation MAE only, patience 20, cap 100 epochs (the code runs 200). The constant learning
    rate of 3.2e-5 stays as released (the scheduler is never stepped). The authors' test-based
    save rule is logged, not used. A fold whose best epoch is 90 or later is reported as possibly
    capped; the cap is not raised after seeing results.
  - Run-only changes: DataLoader `num_workers=0`, `pin_memory=False` (Windows, RAM); figures
    closed; cells that only display, need missing inputs, or run inference at top level are
    skipped, so the random sequence is seed 42, then cell 189's shuffle. Batch size 1 and 4-step
    gradient accumulation are kept.
  - Smoke and timing runs inform scheduling only. Reporting as section 6: per study, and the
    cohort-level real - none differences, descriptive only.
- 2026-10-15 06:06 PDT, wording only (from the P4 code review, wf_b136ef83-4c9; no P4 run yet):
  the run-only loader changes also include `prefetch_factor=None`, which torch requires without
  workers. The skipped cells are 158, 167, 169, 170, 182, 183 and 185; cells 167 and 185 build
  data and a graph at top level and take NumPy draws, so skipping them makes cell 189's shuffle
  the first draw after seed 42. The authors' own cell execution order is unknown and is not
  reproduced.
- 2026-10-15 08:01 PDT, P3 fix before any valid P3 result: the first full P3 run (fold 0, real
  graph) did not learn. Its training R2 stayed between -0.11 and -0.04 for 6 epochs (validation
  MAE 20.2-20.6, test MAE 34-36; I saw these numbers while diagnosing). Cause: our stand-in for the
  authors' degree function did not start a pass over the training loader. The authors' function
  does, and starting a DataLoader iterator draws from the torch RNG, so the model created next got
  other initial weights than in the authors' code path. With those weights every node's PNA output
  started positive and almost constant, and training stalled at the mean age (also with seed 43,
  and with no edges, in diagnostic runs). The stand-in now makes the same draw (test added). The
  initial parameter sum then equals that of the within-study training run (-43.4447741620), and
  fold 0 learns in epoch 1 (training R2 0.18; within-study 0.16). The failed run was moved out of
  the results and fold 0 restarts from scratch. Diagnostic runs (smoke settings, outputs in their
  run folders) are not results. Added rule: if a P3 or P4 run's training R2 is 0 or below in each
  of its first 5 epochs, the queue is stopped and the run is reported as not trained; any rerun
  would apply to every arm of that fold and be recorded here.
- 2026-10-15 08:30 PDT, before any P7 run: P7 covers GAT, GIN and GraphSAGE, each with the real
  co-methylation graph and the rewired, Erdos-Renyi and empty controls (paired initial weights per
  architecture, as in P1), LSO, seeds 0-2, default settings (hidden 32, 2 layers), analysed with
  the section 4 test per architecture (Holm over its 3 controls). RGCN uses typed edges, so the
  four arms do not carry over; its controls will be fixed in a later entry before it runs.
  Matched tuning, edge-type ablations and the degree-cap sweep are later, separate steps.
- 2026-10-15 08:51 PDT, before any P4 or P5 run and before any P5 code (from a 3-agent P5 design
  workflow, wf_718654fd-a29):
  - Stall rule, per model: P3 (GraphAge) keeps 5 epochs, since its healthy runs have training R2
    above 0 from epoch 1. P4 (RelAge-GNN) and P5 (graphage-seq) use 10 epochs: graphage-seq's two
    healthy within-study runs had training R2 <= 0 in epochs 1-4 and turned positive at epoch 5,
    and RelAge starts slowly at its constant learning rate (training R2 -1.45 after epoch 1 on
    fold 0, in a check run).
  - P5 rules (graphage-seq, `graphagewithseq_no_cnn.py` at yaoli2022/graphage-seq@f65fb8c):
    - Model: the authors' `HierarchicalNet`, trained from scratch; no released checkpoint; the
      MIT copy is not used for training (it changes the random stream).
    - Graph as released: |r| > 0.70, or same chromosome and (|r| > 0.68 or (|MapInfo
      difference| < 1e5 and |r| > 0.66)); both directions, no self-loops; attributes r, same
      chromosome, same gene; correlations from each fold's inner-train rows (row-blocked copy,
      tested equal). This is P3's rule, so the real graphs should equal P3's per fold.
    - Arms: real and none, 5 folds x 2 = 10 runs, one run each. Rewired (section 6 definition)
      only if it can finish by Nov 25. No Erdos-Renyi arm.
    - Degree constants: the authors' degree function on the real graph of the inner-train rows,
      in every arm (P3's stand-in, including its loader-pass RNG draw).
    - Rows and order: the same outer folds, validation rows (group 2 of 5) and data as P3, P4
      and P6; the Spartan file order; the authors' shuffle of the inner-train rows.
    - Selection: validation MAE only, first minimum, patience 20, cap 100 (the code runs 150);
      the authors' ReduceLROnPlateau on validation MAE as released; the authors' rule (validation
      improves and test < 5.5) is logged, not used; their lowest-test checkpoint is not written. A
      best epoch of 90 or later is reported as possibly capped.
    - Initial weights: the torch RNG state at model creation must equal the authors' path (one
      loader draw after the prefix), and the parameter sum and hash must equal a within-study
      reference recorded on this GPU before any P5 run; a mismatch stops the run before training.
    - Run-only changes: file-order hook, blocked graph, figures to files, `weights_only` loads,
      checkpoints outside Drive, our resume file (with RNG state) instead of the authors'
      `cv_fold2_checkpoint.pth`, unused within-study frames deleted; CUDA required; batch size 1.
  - Wording fix for section 6: an all-zero degree histogram makes PNA raise ZeroDivisionError at
    construction (it does not give NaN).
- 2026-10-15 10:04 PDT, wording and run mechanics only (P5 code review, wf_8dba9d31-f2c, 6 agents;
  no P5 run yet): the P5 runner pins the authors' copy, its own code and the P3/P4 modules it
  reuses (sha256 with line endings normalized) and the torch / PyG / CUDA versions to the
  within-study initial-weight reference; any difference stops a protocol run before training
  (exit code 4), and regenerating the reference is recorded here. A run that hits the stall rule
  is not resumed (exit code 3; a rerun needs a new tag and an entry here). Conditions a retry
  cannot fix exit with code 5, and the queue stops on 3, 4 and 5. The authors' loop catches
  Ctrl+C; the runner then writes no result and the run continues with --resume.
- 2026-10-15 13:14 PDT, before any P3 control-arm result (fold 0 rewired was running) and before any
  P4 or P5 result: the reading rule for P3-P5. Section 6 says only differences far above the refit
  noise count; this makes it concrete. By then I had seen the P6 results and the fold 0 real-graph
  run's summary (validation MAE 2.51, test MAE 6.70).
  - Statistic: for each test study, d = MAE(reference) - MAE(model) (positive = the model is
    better); the mean over studies, with the SE clustered by outer fold (5 folds, t with 4 df;
    `analyze_controls.cohort_stats` with one seed). Also reported: the difference in pooled MAE
    over all test samples, the per-fold differences, folds won and the sample-weighted mean.
  - Rule: a difference counts ("model better" or "model worse") only if the 95% CI excludes 0 and
    the pooled-MAE difference is larger than 0.35 years in the same direction. 0.35 is twice the
    gap between our two within-study GraphAge retrains with the same seed (validation-chosen test
    MAE 3.258 vs 3.083). Otherwise the reading is "no clear difference". One run per arm cannot
    show equivalence, and we will not claim it.
  - Pairs: real vs each control arm (P3: rewired and none; P4 and P5: none); each arm vs P6's
    ElasticNet; the real arm vs LightGBM, the MLP seed ensemble and the refit ElasticNet. All
    descriptive, with no multiplicity correction.
  - Each comparison uses the folds that every compared model finished. A stalled or missing fold
    is listed and left out.
  - Code: `src/analyze_third_party_lso.py`.
- 2026-10-15 19:44 PDT, after the P3 fold 0 none run hit the stall rule, before any other P3 run
  and before any P4 or P5 run. By then I had seen the fold 0 rewired summary (validation-chosen
  epoch 51 of 71, test MAE 6.75) and the none run's epoch 1 line of its log.
  - P3 fold 0, arm none (no edges): training R2 -0.151, -0.021, -0.015, -0.017 and -0.021 in
    epochs 1-5 (-0.017 and -0.012 in epochs 6-7, before the queue stopped it); validation MAE
    20.9-21.5, about what the mean age gives. Reported as not trained (`stalled_f0_none.json`,
    written by `third_party/mark_stalled.py`); not resumed.
  - Not the 08:01 initialization bug: a diagnostic that stops at the start of epoch 1 found the
    same initial parameters in the none and real arms of fold 0 (sum -43.4447741620, as in the
    within-study run; same parameter hash and the same torch CPU and CUDA RNG states). The arms
    differ only in the graph.
  - Rule change: a stall in a none-arm run (P3, P4 or P5) is reported as not trained, and the
    queue goes on with the next run. A stall in a real or rewired run still stops the queue (both
    learned on fold 0, so a stall there would point to a bug). No rerun with other settings. If
    the none arm stalls on every fold, the real-vs-none comparison has no folds; we then report
    that the model did not train without edges under the authors' settings, and we draw no
    conclusion about the graph's value from it. The real-vs-rewired comparison is not affected.
  - Run mechanics only: P2 was stopped in outer fold 1 after 12 h without output (fold 0 took
    41 min; its allocator cache had grown to 13 GB and spilled into system RAM next to a P3 run).
    It restarted with `--resume` (fold 0 kept, fold 1 from the start) and `--gpu-mem-fraction
    0.75`; P7 gets the same cap. In 3-epoch probes, two uncapped runs of the same PNA model
    already differed after epoch 1 (GPU scatter atomics), so `train_gnn.py` runs are not
    bit-reproducible on this GPU; the cap adds no difference beyond that.
- 2026-10-15 20:03 PDT, wording and run mechanics only (review wf_2c76f263-0cf, 8 agents; no P3,
  P4 or P5 result since 19:44):
  - Wording fix for the 19:44 entry: the none run's validation MAE (20.9-21.5) is close to a
    constant prediction, but below what the inner-train mean age gives (22.9; the median gives
    22.7). Its training MSE (about 655) against the inner-train age variance (643.9) matches the
    training R2 of about -0.02.
  - The stall rule counts epochs, not log lines. The authors print the epoch line before
    validation and before our checkpoint, so a try killed in between reruns that epoch on
    `--resume` and prints it again. The queue and `mark_stalled.py` now keep one line per epoch
    (the last one, as in the run's history). This happened once so far (fold 0 real, epoch 10,
    after the first 5 epochs, so the rule was not affected).
  - If writing a stall record fails, the queue stops (a stalled run without a record would be
    resumed later).
  - GPU cap 0.62 (9.9 GiB) instead of 0.75 for P2 (from its next outer fold) and P7: a P3 run
    holds 3.55 GiB of GPU memory with its CUDA context, not the 1.9 GiB its allocator reports.
- 2026-10-16 11:45 PDT, run mechanics only (no P4 or P5 result exists yet): after a RAM upgrade
  (32 to 64 GB) P4 and then P5 run next to P3 instead of after it (`run_queue8.sh` next to
  `run_queue7.sh`; P7 also runs). The rules do not change: one run per arm, epoch chosen on
  validation rows, the same stall rules (5 epochs for P3, 10 for P4 and P5), the same order
  within each queue. A stall now stops only the run with the matching script, fold and arm.
  Sharing the GPU changes only speed and the usual non-bit-reproducible GPU sums. Jobs were
  stopped at 11:17 for the upgrade and resumed with `--resume` (P3 fold 2 real from epoch 48;
  P7 from its 10th outer fold).
- 2026-10-16 13:56 PDT, after the P4 fold 0 real run hit the stall rule (13:35), before any other
  P4 run and before the within-study check below. What I had seen of P4: this run's training R2,
  training MSE and training MAE per age group in each epoch, its validation MAE per epoch (18.9 in
  epoch 1, then rising to 22.9 in epoch 9), and, in the log tail, its epoch 9 test MAE line.
  - Record: `stalled_f0_real.json` (training R2 -1.45, -1.00, -0.55, -0.24, -0.09, -0.03, -0.02,
    -0.01, -0.03, -0.03 in epochs 1-10). `run_queue8.sh` stopped, as the rule says.
  - Diagnosis (inner-train rows only; `third_party/diag_relage_init.py`, output in
    `results/third_party/relage_lso/diag_f0_real_init.json`; diagnostic runs, not results):
    - The output was almost the same for every sample in every epoch. The training MAE per age
      group was \|age - c\| for one value c, which rose from about 3 years (epoch 1) to 33 (epoch
      10). On 48 inner-train rows in eval mode, the prediction SD across samples was 0.004 years at
      initialization and 0.00004 years at epoch 9 (age SD 27.1). That tiny variation already
      correlated with age at epoch 9 (r = 0.68).
    - Not a dead start and not the kind of bug found in P3 (08:01): at initialization 22% of the
      node values that enter the MLP are nonzero (87% at epoch 9). With 20 other initial weights
      (torch seeds 0-19) the prediction SD at initialization was 0.001-0.011 years every time, so
      a near-constant start is a property of the released model on these inputs.
    - The inputs are as expected: the beta value varies across samples (SD 0.064, mean over
      nodes); the nine annotation features are the same for every sample and lie in [0, 1]. The
      PNA constants differ from `deg/deg.pt`'s by less than 0.9%.
  - So no bug was found. The 10-epoch window came from one epoch of a check run (08:51), so it may
    be too short for this model. Check before deciding: `third_party/diag_relage_within.py` runs
    P4's code path on the authors' own split (cell 77 as released, cell 189's KFold fold index 4
    of 5), arm real, 40 epochs, no early stop; validation and test scoring use only 100 rows each
    and are not read. Only its training R2 per epoch is used. It is a diagnostic, not a result.
  - Rule, fixed now. E = the first epoch with training R2 > 0 in that check.
    - No such epoch in 40: P4 ends. Report: with the released settings RelAge-GNN did not start to
      fit its training rows within 40 epochs in our environment, on the authors' split or on LSO
      fold 0, so P4 gives no reading on the graph. No other settings are tried in P4. Its GPU time
      goes to P5.
    - E <= 40: P4 goes on, with three changes for every P4 run: (1) the stall window is 40 epochs
      (training R2 <= 0 in each of epochs 1-40); (2) only epochs from the run's first epoch with
      training R2 > 0 on can be chosen, and the patience of 20 epochs counts from that epoch; (3)
      a stall in any arm is reported as not trained and the queue goes on (the code path has now
      been checked). The cap stays 100 epochs. Fold 0 real resumes from its epoch 9 checkpoint
      (the stall rule only stopped it; resuming gives the run it would have been) and keeps its
      10-epoch stall record as history.
  - While fixing a watcher script I also saw the last 9 lines of the P7 log (per-model test MAEs of
    seed 2, outer fold 1). P7's settings were fixed at 08:30 and nothing depends on them.
- 2026-10-16 15:12 PDT, wording and rule details for the 13:56 entry (review wf_6b62ee4b-ab5,
  11 agents). Written while the within-study check runs; I have not read any of its output. The
  decision branches are unchanged; this fixes how they are applied.
  - Diagnosis, wording: the eval-mode prediction SD fell about 110-fold from initialization to
    epoch 9, while the across-sample SD of the MLP input rose about 19-fold. So the input
    dependence shrank overall, and the r = 0.68 sits on an amplitude of about 2e-5 years. In
    training mode, dropout gives the predictions an SD of about 3.3 years (age group 0: MSE - MAE^2
    = 10.3-11.4 in epochs 6-10), so a constant prediction at the mean has training R2 of about
    -0.017; R2 > 0 needs an input-driven part larger than this noise. The seed sweep used 16 rows
    per seed.
  - "Not the P3 kind of bug" rests on the code path, not on the seed sweep: in the released path
    and in ours there is no torch RNG draw between cell 131's seed and cell 189's model (deg.pt is
    a file; our degree function iterates no loader), and parameter shapes do not depend on the
    data. Checked: the within-study path starts from the same initial weights as LSO fold 0
    (10,628,899 parameters, sum 904.9629099650774, sha256 prefix 59880b88bd6e71f9).
  - The within-study rows come from all 37 studies, so rows of the LSO test studies are among its
    training rows. Only whether and when its training R2 turns positive is read; no prediction on
    any LSO test row is used.
  - The no-fit report sentence becomes: the released RelAge-GNN code (gated MultiGraphNet trained
    from scratch with the released optimizer settings; PNA constants from the inner-train real
    graphs instead of deg/deg.pt, within 0.9%) did not reach training R2 > 0 within 40 epochs on
    the authors' within-study split, or within 10 epochs on LSO fold 0, in our environment (torch
    2.14.1, PyG 2.8.0; the authors' environment file lists torch 2.9.1 and PyG 2.7.0). The authors'
    loop runs 200 epochs; we did not test beyond 40. P4 then gives no reading on the graph.
  - If the check stops early it is resumed with `--resume` (the last line per epoch counts), and E
    is read only from its JSON after 40 epochs.
  - Rule details for the E <= 40 branch, for every P4 run:
    - Training R2 is the R2 the authors print for the epoch (1 - training MSE / variance of the
      inner-train ages). F is the run's first epoch with training R2 > 0; later epochs with R2
      <= 0 do not change F.
    - Stall window W = max(40, E + 20) epochs (margin for runs that start later than the check):
      a run stalls if its training R2 is <= 0 in each of epochs 1 to W.
    - The chosen epoch is the first minimum of validation MAE over epochs F to the last. No
      patience stop before F; after F, the run stops before epoch e if (e - 1) - (best epoch
      among epochs >= F) >= 20. The cap stays 100 epochs.
    - Before any P4 run starts or resumes: `run_relage.py` gets these rules in P4-only code (P3's
      and P5's shared functions stay as they are), with tests (a resumed run equals an
      uninterrupted one; no patience stop before F; fold 0's epoch 1 can never be chosen); every
      P4 run checks that its initial parameter sum is 904.9629099650774 and stops otherwise; the
      resumed fold 0 real run drops its stored best (epoch 1) and its epoch-1 `ours_best_val.pth`;
      the 10-epoch stall record is renamed (kept as history) so that queues and the analysis do not
      treat it as live; `mark_stalled.py` refuses to overwrite a record. P5 pins `run_relage.py`,
      so P5's initial-weight reference is written only after this change.
  - P5 keeps its own rules (10-epoch stall window, selection and patience as in the 08:51 entry).
- 2026-10-16 15:49 PDT, run mechanics only (no P5 run or P5 result exists yet; P7 finished at
  15:46): P5 starts now (`run_queue10.sh`, the P5 part of `run_queue8.sh` unchanged) instead of
  after P4, which waits for its within-study check. P5's rules do not change. P5 pins
  `run_relage.py`; if the E <= 40 branch changes that file, P5 runs after the change fail the pin
  check (exit code 4) and the P5 initial-weight reference is regenerated and recorded here.
- 2026-10-17 03:27 PDT, the within-study check and how the 13:56 and 15:12 rules are applied.
  No P4 run has started or resumed under them yet. Of P5 I have seen only fold 0 real's log
  lines up to epoch 28 (training loss, training R2 and validation MAE per epoch).
  - Within-study check (`diag_within_train_r2.json`, finished 2026-10-16 20:32): 40 epochs run.
    Training R2 was <= 0 in epochs 1-15 (-0.027 in epoch 15) and > 0 from epoch 16 (0.056; 0.88
    in epoch 40). So E = 16 and the E <= 40 branch applies: W = max(40, 16 + 20) = 40. I read
    only its JSON, which has the training MSE and R2 per epoch and the setup; it has no
    validation or test numbers.
  - Code: commit edd142e (the version reviewed in wf_b02cf27c-891, plus the fixes from review
    wf_f70159da-2fa, 6 agents). The fixes:
    - A repeated `--drop-stored-best` after a kill keeps the record of the moved file. The drop
      never overwrites a kept file and never moves a file that `ours_last.pth` did not record.
    - A NaN training R2 counts as "not fitted" in the stall window, as it already did for F.
    - `--drop-stored-best` stops with exit code 5 if `ours_last.pth` is missing (a wrong run
      dir would otherwise start fold 0 real at epoch 1).
    - The review checked the authors' printed R2 against 1 - MSE / population variance of the
      inner-train ages. They match within 2e-7 in all 40 check epochs.
    - P3's and P5's code paths are unchanged: an AST comparison found no change in any
      `run_relage.py` function or constant that P5 uses.
    - Tests: 142 related tests pass, including 40 new ones in `tests/test_relage_fit_rule.py`
      (resume at every epoch boundary equals an uninterrupted run, and the result matches the
      protocol text applied by brute force).
  - The 10-epoch record is renamed to `history_f0_real_stalled_10epoch.json`; its content is
    unchanged.
  - P5 reference regenerated, as the 15:49 entry says. P5 pins `run_relage.py`; its LF sha256
    changed from aec1490ea37d93be to bbc677c79c852f2d. The old reference is kept as
    `init_reference_superseded_2026-10-16.json`. The new one (`--init-check within`, 03:27) has
    the same INIT_KEYS: parameter sum -12.044750325381756, parameter sha256 298d41d58ef7, 21,690,371
    parameters, CPU and CUDA RNG states, device cuda. Only the module hash, the time and the run
    dir differ. P5 fold 0 real resumes from its epoch 28 checkpoint under the new reference.
  - Queue: `run_queue11.sh` (P4, folds 0-4, arms real then none, W from the JSON, fold 0 real
    with `--drop-stored-best`; exit code 3 = stall record, not trained, queue goes on; exit code 5
    or a fatal message = queue stops). It runs next to `run_queue7.sh` (P3) and `run_queue10.sh`
    (P5).
- 2026-10-23 about 16:30 PDT, after all P3-P5 runs were done and analyzed (exposure record, no
  rule change): the run folders were copied to the shared Drive folder
  `Data/runs_with_test_metrics/`. The first version of its `manifest.csv` was outside the closed
  part and listed, per run, the checkpoints that the authors' code saves only while test MAE <
  5.5 (`best_model*thre*.pth`, `cv_fold*_best_model.pth`). So it showed whether each run's test
  MAE ever went under 5.5. A review agent read those 26 file names (names only, no numbers); the
  copy script wrote them; the session that wrote this entry saw only totals by file kind. Nothing
  was decided with it. The list is now inside the closed part (`third_party_runs/manifest.csv`).
  The rule itself is "Test blindness" in `AGENTS.md`.
- 2026-10-23 17:17 PDT, exposure records from the final review before inviting teammates (no rule
  change):
  - Correction to the entry above: the session that wrote it did see more than totals. When it
    removed the six `cv_fold2_best_model.pth` copies from `Data/checkpoints/` (about 14:30 PDT),
    its tool output named the three P5 real-arm folds that had this file. That file is saved only
    while test MAE < 5.5, so the session knows in which P5 real folds the test MAE went under 5.5
    at some epoch (not when, and no numbers). After the removal, the three empty `checkpoint/`
    folders stayed in `Data/checkpoints/` and showed the same thing; a review agent saw the count
    (3 of 5, fold IDs masked) at about 16:49 PDT. The empty folders were deleted at about 17:05 PDT.
    Nothing was decided with this.
  - A review agent's repo-wide search printed test MAE at named epochs from open files of the
    within-study reproduction of the authors' published results (the authors' own split, not the
    P3-P5 LSO folds): `reports/plan/readiness_surveys_2026-10-14.json`,
    `results/third_party/graphage_seq/epoch_selection.csv` and `retrain_vs_authors_epochs*.csv`,
    and `Data/external/graphage_seq_authors_checkpoint/manifest.json`. These files are not closed
    (see "Test blindness" in `AGENTS.md`); this note only records the look.
  - Leonardo has not yet decided when the P3-P5 rule ends. Open decisions on those test folds:
    rerunning the four runs that hit the epoch cap, a shuffled-graph control for P4 and P5, more
    seeds. Anyone who takes part in them should know the above.
- 2026-10-23 23:25 PDT, Leonardo's approval, and the RGCN controls for P7. Written before the code
  for the new controls, and before any RGCN run under this protocol. Corrected before its first
  commit and before the run (see the 23:46 entry).
  - On 2026-10-23, in chat, Leonardo accepted the plan recommended to him ("그냥 추천대로 갈게",
    "I'll go with the recommendations"). It had three parts: (1) accept sections 1-7 and the
    section 8 entries above as written, after a summary of their contents in chat; (2) the RGCN
    controls below, as proposed to him in chat before this entry; (3) D12 (`docs/PROJECT.md`
    section 9). Nothing in sections 1-7 or in the entries above changes.
  - RGCN (`rgcn`) uses the typed graph: three relations over the same selected CpGs, built per
    outer fold. Relation 0 is the co-methylation graph of section 3 (inner-train rows). Relation 1
    links CpGs annotated to the same gene on the same chromosome (nearest first). Relation 2 links
    CpGs whose genes are linked in STRING v12 (score >= 700; highest score first). In relations 1
    and 2 each CpG keeps at most 10 partners before the graph is made undirected, and they use no
    methylation data. Every relation stores both directions of each edge.
  - Arms, with the same model seed (paired initial weights and batch order), as in P1 and P7:
    - *real*: `rgcn` (the typed graph);
    - *rewired*: `rgcn_typed_rewired`, each relation rewired on its own with degree-preserving
      double-edge swaps (10 per edge, seed = graph seed + relation index), so every node keeps
      its degree in every relation;
    - *Erdos-Renyi*: `rgcn_typed_er`, each relation replaced by G(n, p) with the same expected
      number of edges as that relation (seed = graph seed + 1,000,000 x relation index, so no
      two draws share a seed; relation 0 is the `gcn_er` graph);
    - *no edges*: `rgcn_typed_empty`, all three relations empty;
    - *relations shuffled* (secondary): `rgcn_typed_shuffled`, the same CpG pairs as the real
      graph, but the set of relations of each pair is moved to another pair by a random
      permutation (seed = graph seed). The pairs, the edge count per relation and the overlap
      between relations stay the same; only which pair has which relation changes. Relation 0
      holds most pairs, so by construction most of them keep their set: on seed 0 fold 0
      (17,898 / 553 / 1,851 pairs in relations 0 / 1 / 2) a relation keeps about 88%, 3% and 9%
      of its pairs. So this arm mainly tests the same-gene and STRING labels given the same pairs;
      a small difference does not show that relation types carry no information.
    The graph seed is the one every control uses (10,000 x seed + fold). Controls are drawn again
    for each seed and fold. In the rewired and ER arms each relation is drawn on its own, so the
    real overlap between relations is not kept: there, pairs share a relation only by chance.
  - Settings and data as in P7: LSO, seeds 0-2, the same outer folds, inner-train and validation
    rows and CpGs, default settings (hidden 32, 2 layers), epoch chosen on validation rows, and
    ElasticNet in the same run. One difference: the evaluation batch is the default 512, as in P1
    and the pilot (P7 used 128). It affects memory only. Run: `src/train_gnn.py --protocols lso
    --seeds 0 1 2 --models enet rgcn rgcn_typed_rewired rgcn_typed_er rgcn_typed_empty
    rgcn_typed_shuffled --gpu-mem-fraction 0.62 --out-tag _lk_p7_rgcn`. A stopped run is resumed
    with `--resume` (a fold is kept only if every arm finished it). The analysis runs only when
    all 15 (seed, fold) units have all six models; a non-finite prediction stops the run and is
    recorded here.
  - Analysis: the section 4 test. The RGCN family is the three pairs `rgcn` vs
    `rgcn_typed_rewired`, `rgcn_typed_er` and `rgcn_typed_empty`, with Holm over these three. The
    reading uses all cohorts, by the section 4 rule. The same test without GSE147740 is a
    sensitivity analysis, as in section 4: it is reported and does not change the reading. The
    relations-shuffled arm gets the same statistics, but it is descriptive: not in the Holm
    family and not in the reading. Also as in P7: RGCN vs ElasticNet (cohort level) and pooled MAE
    per arm. Code: `analyze_controls.py --runs gnn_pilot_lk_p7_rgcn --cohort --tag _lk_p7_rgcn`,
    and the per-fold version.
  - Seen before this entry:
    - The pilot run `results/gnn_pilot_prior/` (seed 0, random and LSO, 2026-10-07) used the same
      code path, CpGs, typed and rewired graphs, model seeds and batch order as seed 0 here. So
      this run's seed-0 `rgcn` and `rgcn_typed_rewired` fits repeat those fits and differ only by
      the GPU nondeterminism of section 3. Their seed-0 results were seen: pooled LSO MAE 4.74 for
      `rgcn` and 4.39 for `rgcn_typed_rewired` (ElasticNet 3.23), and the per-fold
      (`results/paired_controls.csv`) and per-study results (`metrics_by_study.csv`). LOG.md
      session 3 lists RGCN at 8.2 MAE on GSE147740 in LSO fold 1.
    - Also known: the gene/STRING GCN results (`gnn_pilot_prior`, `gnn_pilot_prior_s12`; LOG.md
      sessions 3 and 5) and the P1, P2 and P7 control results on the co-methylation graph.
    - Because seed 0 of the rewired pair was seen, two descriptive checks are added: the rewired
      comparison on seeds 1-2 only (sensitivity), and the gap between this run's seed-0 `rgcn`
      and `rgcn_typed_rewired` fits and the pilot's (a rerun-noise check).
    - No ER, no-edge or shuffled RGCN arm had been run when this entry was written.
- 2026-10-23 23:46 PDT, before the RGCN run (run mechanics and disclosure; no rule in the 23:25
  entry changed after it was written, except the fixes listed here).
  - After the 23:25 entry I wrote the code for the new arms and its tests
    (`tests/test_typed_controls.py`), then ran two smoke runs on the real data, LSO seed 0 outer
    fold 0: `--epochs 3` with all six models (out-tag `_lk_p7_rgcn_smoke`) and `--epochs 1` with
    `rgcn`, `rgcn_typed_er` and `rgcn_typed_shuffled` (`_lk_p7_rgcn_smoke2`, to print the edge
    count per relation). Their output printed each model's test MAE on that fold and a pooled
    summary, and I (the agent) saw it. In both runs every RGCN arm kept its untrained state
    (epoch -1, no validation gain within 1-3 epochs), so all RGCN arms gave the same test MAE: the
    numbers say nothing about the arms. The ElasticNet number is the seed-0 fold-0 value already
    in P1 and P7. The smoke outputs were deleted. Fold 0 of seed 0 stays in the run as planned.
  - A review (wf_3c8bb393-0a9, 3 agents, synthetic data only) found no error in the code. Fixed
    after it: the ER seeds (graph seed + relation index let a fold's draw repeat a neighboring
    fold's draw of another relation, nested in node-index space), the pilot disclosure (it wrongly
    said the pilot had other initial weights), the approval wording, the family and subset
    wording, the evaluation batch, the run rules, and two missing tests. The figures now mark the
    secondary arm. `analyze_controls.py` gets `--seeds` for the seeds 1-2 check.
- 2026-10-24 00:33 PDT, the graph-construction sweep for the GCN (part of P7). This is the agent's
  design, written under Leonardo's instruction to continue the research with the recommendations
  (2026-10-23); it has not been shown to him yet. It replaces an uncommitted draft (23:54) that a
  review (wf_d6dd410a-3db, 2 agents) found flawed: with 3 seeds a cell reads "inconclusive" even
  on the P1 graph (119 of the 120 three-seed subsets of P1 do), and most of its 9 cells were near
  copies of each other. A second review (wf_0f208f54-830, 1 agent) of this entry led to the fixes
  listed in the 00:50 entry. No sweep run has started. The RGCN run of the 23:25 entry is running,
  and none of its results has been read.
  - Question: is P1's reading for the GCN ("no useful graph effect", 10 seeds) specific to the one
    co-methylation graph we built (|r| >= 0.45, at most 10 partners per CpG)?
  - A graph-only pass chose the grid. It ran `train_gnn.py`'s own fold preparation (inner-train
    rows, CpG selection, scaling) with ElasticNet only, whose test MAEs are known from P1, and
    built candidate graphs for |r| >= 0.3 to 0.8 and caps of 3 to 50 on the 5 LSO folds of seed 0
    (script `graph_pass.py` in the session scratchpad; no test rows enter a graph). Each CpG keeps
    its top-K partners before the threshold, and the 2,000 selected CpGs are strongly correlated,
    so the cap sets the density and the threshold barely matters up to 0.6: at a cap of 10, the
    |r| >= 0.3 and 0.6 graphs share 99% and 92-93% of their edges with the P1 graph. Only a high
    threshold removes many edges.
  - Cells: three new graphs, each far from P1's (Jaccard overlap of edges with the P1 graph on the
    5 folds; mean degree; isolated CpGs out of 2,000):
    - (0.45, 3), sparse: overlap 0.30-0.31, mean degree 5.4-5.6, 1-7 isolated;
    - (0.8, 10), strong correlations only: overlap 0.37-0.59, mean degree 6.7-10.6, 635-969
      isolated;
    - (0.45, 30), dense: overlap 0.35, mean degree 49-54, 1-7 isolated.
    The (0.45, 10) cell is P1 itself; it is not run again. All four graphs come from the same top-K
    |r| ranking: (0.45, 3) and (0.8, 10) are subgraphs of P1's graph and (0.45, 30) contains it.
    So the answer covers sparser and denser co-methylation graphs built by this rule, not other
    ways to build a graph.
  - Seeds: P1's 10, not the 3 of section 6, because with 3 seeds a cell almost never reaches the
    equivalence reading (see above). Rough GPU time, from P1's 3.1 GPU-h for its four GCN arms over
    50 units: 2-3 h each for (0.45, 3) and (0.8, 10), and 6-9 h for (0.45, 30), which has about 3
    times the edges. The plan lists the degree-cap sweep second in its cut order; it runs now
    because the GPU is free, and it can be stopped after any cell.
  - Each cell is one run with P1's GCN arms and settings and P1's 10 seeds: `enet gcn gcn_rewired
    gcn_er gcn_empty`, LSO, seeds 0-9, the same outer folds, rows and CpGs, hidden 32, 2 layers,
    epoch chosen on validation rows. The no-edge arm does not depend on the graph (it repeats P1's
    no-edge fits up to GPU nondeterminism); each run has its own, so that every pair comes from
    one run. Command for threshold T and cap K: `src/train_gnn.py --protocols lso --seeds 0 1 2 3
    4 5 6 7 8 9 --threshold T --max-degree K --models enet gcn gcn_rewired gcn_er gcn_empty
    --gpu-mem-fraction 0.7 --eval-batch E --out-tag _lk_p7_sweep_tTTT_kKK` (for example
    `_lk_p7_sweep_t045_k03`), with E = 512 as in P1, and 128 in the (0.45, 30) cell (memory only).
    The sweep starts after the RGCN run ends, so it has the GPU alone.
  - Run rules, carried out by the queue script `run_p7_sweep.sh` (session scratchpad) with the
    exit codes of `train_gnn.py`: run order (0.45, 3), (0.8, 10), (0.45, 30). A non-finite test-row
    prediction of a chosen model stops the run and the queue (exit 3; recorded here). A failed
    rewiring in any unit makes the cell "not testable" (exit 4), and training out of GPU memory
    makes it "not run" (exit 5); no training setting changes, and the queue goes on to the next
    cell. If evaluation runs out of GPU memory (exit 6), the cell resumes with half the
    `--eval-batch` (memory only; recorded here). Any other stop resumes with `--resume`, up to 6
    tries. The queue refuses to start if `src/` has uncommitted changes, and logs the commit. A
    cell is analyzed only when all 50 units have all five models (`summarize_sweep.py` checks this
    and the cell's settings in its `config.json`); if the sweep is cut, the finished cells are
    reported as a partial grid.
  - Analysis per cell: `analyze_controls.py --runs gnn_pilot_lk_p7_sweep_tTTT_kKK --cohort --tag
    _lk_p7_sweep_tTTT_kKK` (never with `--merge`) and the per-fold version with the same tag: the
    section 4 test and reading with Holm over the cell's 3 controls, all cohorts; the subset
    without GSE147740 is a sensitivity analysis. Across cells, `src/summarize_sweep.py` puts each
    cell's mean d with 90% and 95% CIs, Holm p, reading, GCN vs ElasticNet and graph sizes (real
    and control arms, from `folds.csv`) next to P1, in one table and one forest plot. There is no
    correction across the 3 cells x 3 controls.
  - How the answer is read: P1's reading holds over these graphs if every new cell reads "no useful
    graph effect", or reads "helps" or "hurts" marked "smaller than the equivalence margin" (all
    three 90% CIs inside +-0.3 years; such a cell is also reported in its direction). A cell that
    reads "the graph helps" or "the graph hurts" without that mark is reported as that cell ("n of
    3 cells, uncorrected"), and a single control with Holm p < 0.05 as "n of 9 control tests in 3
    cells, uncorrected"; neither is a general graph effect. If a cell reads "inconclusive", we say
    that the sweep cannot tell for that graph and give its CIs.
  - Graph notes reported per cell: in the (0.8, 10) cell a third to a half of the CpGs are
    isolated. The rewired control keeps them isolated, while the ER control connects nearly all of
    them (about 0-3 of 2,000 stay isolated at that mean degree), so there real vs ER mostly
    compares "a third to a half of the CpGs without neighbors" with "every CpG has about 7-11
    neighbors". `summarize_sweep.py` reports each arm's isolated count.
  - Seen before this entry: P1 (the (0.45, 10) cell, 10 seeds), P2 and P7; the pilot
    `results/gnn_pilot_thr03/` (|r| >= 0.3, 10 partners, seed 0, the same model seeds; its graph
    shares about 99% of edges with P1's) with its LSO pooled, per-fold and per-study results and
    its random-split and Graph-EN results; and the graph sizes of the pass above. No GCN has been
    run on the three new graphs.
- 2026-10-24 00:50 PDT, run mechanics and checks (no reading rule changes; no RGCN or sweep result
  has been read).
  - `train_gnn.py`: a non-finite test-row prediction of a chosen model now raises (exit code 3),
    and the exit codes 4 (rewiring failed), 5 (training out of GPU memory) and 6 (evaluation out of
    GPU memory) let queue scripts follow the run rules. A non-finite validation MAE is not caught:
    as in P1, such an epoch is never chosen.
  - `analyze_controls.py` now stops on a non-finite prediction or test MAE instead of dropping it.
  - The RGCN run (23:25 entry) started at 23:54 from commit b8ef358, before these checks. Its
    queue (`run_p7_rgcn.sh`) retries any stop with `--resume`; a retry would import the code then
    committed. The analysis-side check covers the rule that a non-finite prediction stops the run.
- 2026-10-24 02:48 PDT, after the RGCN run (23:25 entry). No rule changes; the result is read by
  the 23:25 rule and recorded in `log/2026-10-23_lk_rgcn_controls.md`.
  - The run (`results/gnn_pilot_lk_p7_rgcn`) ended at 02:26:40 in one try from commit b8ef358,
    with no retry, so no later code came in through `--resume`. Its queue logged the commit but
    did not check that `src/` was clean; the run started 8 s after that commit, and the only later
    changes to `src/train_gnn.py` are the checks of the 00:50 entry. All 15 units have all six
    models, and every prediction is finite.
  - During the run the agent only counted finished model-folds and errors in its log. The results
    were first read just after 02:26:47 (the last `date` before the analysis).
  - Analysis as fixed: `analyze_controls.py --runs gnn_pilot_lk_p7_rgcn --cohort --tag
    _lk_p7_rgcn`, the per-fold version, and the seeds 1-2 check (`--seeds 1 2 --tag
    _lk_p7_rgcn_s12`); the rerun-noise check with the session script `rgcn_rerun_check.py`.
  - A verification workflow (wf_e2ebd426-cb5, 5 agents) recomputed every number from the
    predictions with its own code and found no error in the results. Its wording and figure
    findings were applied before the result was recorded. The figure code of `analyze_controls.py`
    changed after it (labels, legend, scope line; no number changes; the CSVs are byte-identical).
- 2026-10-24 03:41 PDT, sweep run mechanics (no rule changes; no sweep result has been read).
  - The first cell, `_lk_p7_sweep_t045_k03`, started at 02:30 from commit c2a5f33. At 02:59
    Leonardo asked in chat to pause. The agent stopped the queue task and the training process,
    with 13 of 50 units done. On Windows, stopping the task did not end the queue script itself.
    It took the stop as a failed try and, after its 10-minute wait, resumed the run at 03:09
    with `--resume`. So the run went on during the pause, from 03:09 to about 03:40, and the
    agent noticed it only after it had started the new queue below.
  - At 03:39, after Leonardo said to go on, the agent started a new queue (commit f611d9c; from
    c2a5f33 only `analyze_controls.py` changed, which `train_gnn.py` does not import). It found
    27 units done and continues from there. Both queues ran for about one minute; the old queue
    and its training process were stopped at 03:40. The 27 units were each fitted once by one
    process. `folds.csv` has 135 rows (27 units x 5 models) and no duplicate rows.
  - Both queues appended to the same queue log, so some lines near 03:39 were overwritten there,
    among them the new queue's commit line. The facts above come from the process list (start
    times, command lines) and from the run's files.
- 2026-10-24 06:46 PDT, sweep cells 1-2 read (no rule changes; results in
  `log/2026-10-23_lk_rgcn_controls.md`). Cell (0.45, 30) is running, and none of its results has
  been read.
  - Cells (0.45, 3) and (0.8, 10) ended at 04:24:15 and 06:21:28 with all 50 units. They were
    analyzed as the 00:33 entry fixes. The analyses were first read just after 04:25:17 (cell 1)
    and at or just after 06:22:53 (cell 2). Before that, the queue log was on screen at least
    twice: near 03:39 (the overlap of the 03:41 entry; it may have shown per-unit test MAEs of a
    few cell-1 units) and at 06:22 (the last lines of cell 2: per-unit test MAEs of seed 9 fold
    4 and the pooled MAE per arm). The agent's notes do not show whether the end of cell 1 (its
    pooled MAE table) was also on screen at about 04:25. Neither read stopped or changed the
    sweep; cell 3 started at 06:21:29, before the cell-2 read.
  - Readings by the section 4 rule, all cohorts: (0.45, 3) inconclusive; (0.8, 10) "no useful
    graph effect", with the no-edge 90% CI 0.0005 years inside the margin. Without GSE147740
    (sensitivity) both are inconclusive. The sweep is read when cell 3 is done.
  - Correction to the 00:33 entry: the no-edge and ElasticNet arms do not repeat P1's fits "up
    to GPU nondeterminism". Their predictions are bitwise identical in the two cells and equal
    P1's to 1.4e-14. So in every cell these arms repeat fits whose results were seen in P1, and
    the vs-no-edge d differs between cells only through the real-graph arm.
  - Seeds: the 00:33 entry uses P1's 10 seeds, not the 3 that section 6 gives other GNNs (P2 and
    P7), because with 3 seeds a cell almost never reaches the equivalence reading. This was fixed
    before any run; it is noted here so that Leonardo sees it with the design.
  - After the read, only figure code and one test changed (`analyze_controls.py`: the graph in
    the scope line, each control's 90% CI and whether it is inside the margin, the sensitivity
    reading; the per-fold figure says it is not the primary test and puts its unit counts
    outside the axes). The CSVs are byte-identical. `train_gnn.py`
    does not change while cell 3 runs.
  - A verification workflow (wf_250d65fb-bf1, 5 agents) recomputed every number from the
    predictions with its own code and found no error in the results; its wording and disclosure
    findings are applied in the log.
- 2026-10-24 12:08 PDT, sweep cell 3 and the sweep read (no rule changes; results in
  `log/2026-10-23_lk_rgcn_controls.md`).
  - Cell (0.45, 30) ran in one try in the queue started at 03:39 (commit f611d9c), from 06:21:29
    to 11:44:10, with eval batch 128 as the 00:33 entry fixes. One process and no `--resume`;
    `train_gnn.py` and the modules it imports did not change during the run. The only `src/`
    commit during the run (ed24de5, 07:03) changed figure code in `analyze_controls.py`, which
    `train_gnn.py` does not import. All 50 units have all five models, and every prediction is
    finite.
  - What was seen: by the agent's session record, it found the end of cell 3 with a grep of the
    queue log for the try and DONE lines, so the pooled MAE table above DONE was not on screen.
    No cell-3 MAE existed before about 06:29, so the 06:22 look (06:46 entry) could not show one.
    Completeness checks without MAEs at 11:44:30; the analyses were first read at or just after
    11:44:43. The sweep had ended at 11:44:10, so no read could change it.
  - Seen before: the ElasticNet predictions are bitwise identical to cells 1-2's and equal P1's
    to 1.4e-14. The no-edge arm chose the same epochs as in cells 1-2 and P1 in all 50 units, and
    its predictions differ by at most 1.0e-5 years. Correction to the 00:33 entry: the eval batch
    is not "memory only". It is also used on the validation rows that choose the epoch, so it
    changes float rounding; here it changed no chosen epoch.
  - Reading by the section 4 rule, all cohorts: (0.45, 30) inconclusive (vs rewired d = +0.32,
    Holm p = 0.029; vs ER 90% CI up to +0.59; vs no edges 90% CI -0.16 to +0.24). Without
    GSE147740 (sensitivity) also inconclusive.
  - The sweep, by the 00:33 rule: the condition for "P1's reading holds over these graphs" is not
    met. The sweep cannot tell for (0.45, 3) and (0.45, 30); (0.8, 10) reads "no useful graph
    effect" at the edge of the margin. 0 of 3 cells read "helps" or "hurts"; 1 of 9 control tests
    in 3 cells has Holm p < 0.05, uncorrected ((0.45, 30) vs rewired); it is not a general graph
    effect.
  - The design (00:33 entry, 10 seeds) is the agent's and has not been shown to Leonardo. No rule
    changed after any sweep result.
  - Verification: wf_d22b2fb5-78f (5 agents) recomputed every number and found no error in the
    results; its wording and disclosure findings are applied in the log. After the read only
    figure and label code changed (`train_gnn.py`: "Erdos-Renyi" label, pilot figure layout and
    scope line, `--eval-batch` help; `summarize_sweep.py`: the sweep figure and a
    `reading_subset` column; `analyze_controls.py`: a neutral axis label). The control CSVs are
    byte-identical after re-rendering.
- 2026-10-31 07:33 PDT, F1a: rules for the GNN push, approved by Leonardo. Written before any code
  or run of the push. Nothing has run under it, and no new test result has been seen since the
  plan was drafted (2026-10-30). Details and reasons: `reports/plan/plan_gnn_push.md`; where the
  two differ, this entry wins. Sections 1-7 and the entries above do not change.
  - Approval: on 2026-10-31, in chat, after a summary in Korean of the plan and its decisions,
    Leonardo answered "1. 승인 2. 주 결과로 침 3. 적용 4. 고르는 후보에서 제외 5. 뺌 6. 그냥 우리
    컴퓨터에서 돌려" (approve; count the blend as a main result; apply Holm; exclude cap 30 from
    the candidates; leave the shared samples out; just run it on our computer). On item 7 they
    first asked what the P3-P5 decisions are; after an explanation in chat they answered "너
    추천데로 갈게" ("I'll go with your recommendations"), before 07:38 PDT. This entry was
    amended at 07:38 PDT, before its first commit, to record item 7 (the last bullet).
  - Two clocks. R\* is one tuned GNN recipe (GCN, GIN or GraphSAGE family, with its linear skip);
    if it comes from the ElasticNet-offset family or uses the skip that starts at the ElasticNet
    weights, it is called an "ElasticNet-anchored GNN". H\* is R\* blended with the matched
    ElasticNet at a weight w chosen on inner predictions only. H\* is co-primary with R\*. It is
    always called a "GNN-ElasticNet blend", never "our GNN clock", and it is compared with H_MLP
    (the tuned MLP blended with the matched ElasticNet in the same way).
  - ComputAgeBench (44 cohorts, LSO), primary test: fully nested on lso_s0. Each outer fold picks
    its own winner from the full grid on its own inner scores only and scores its test cohorts
    once. Every clock is a 3-model-seed ensemble; the matched ElasticNet and the MLP go through
    the same procedure.
    - Bars: the 10k-CpG ElasticNet and the matched ElasticNet.
    - d = MAE(ElasticNet) - MAE(clock), cohort-mean MAE; the two-way cluster-robust t test of
      section 4; Holm over the 4 (bar, clock) pairs (R\* and H\* against the two bars).
    - "Beats" means Holm p < 0.05, d > 0 and a lower pooled MAE. Otherwise we do not say "beats".
    - Also reported, not used to decide: the section 5 comparison for every clock (mean d, CI,
      unadjusted p); H\* vs H_MLP; the frozen R\* on lso_s0-s9 (50 units, descriptive, because
      R\* is chosen on inner scores pooled across folds).
  - Kaggle data under LSO (P8): seed-0 folds, on the P6 rows. It is the published models' own
    data, used again under LSO, not an external test.
    - Pass marks (pooled MAE): at most 5.05 vs the P6 ElasticNet on the Kaggle folds (5.40),
      5.85 vs GraphAge (6.20), 5.79 vs RelAge-GNN (6.14), 5.40 vs graphage-seq (5.75).
    - A pass needs the 95% CI from the fold-clustered test to exclude 0 after Holm over the
      family, and a pooled gap over 0.35 years in the same direction. The family is R\* and H\*
      against the 4 comparators (8 pairs). Each pair's unadjusted reading under the P3-P5 rule
      (section 6 and the 2026-10-15 13:14 entry) is also reported.
    - Stated in advance: with df 4 a pass is unlikely even for a real 0.3-year gain, and the
      comparators are single runs with their released code.
  - Sealed mode: development runs use `src/train_gnn.py --val-only`, which never builds outer-test
    predictions; `tests/test_sealed_mode.py` checks it. Test folds are scored once, after F2,
    with scripts written before F2.
  - Inner LSO CV: 3 rotations over the existing cohort groups; CpG screening and graph edges are
    rebuilt on each rotation's training rows.
  - Matched budget: the ElasticNet, the MLP and the GNN get the same inner splits, rule and
    metric, the same number of configs, and the same reseeding and ensembling. The MLP gets every
    non-graph knob of the GNN (loss, cohort weights, schedule, skip start, noise, k, width and
    depth).
  - Registry: `results/dev_lk_push/registry.csv` logs every config tried (inner score, GPU
    minutes, crashes). It is committed before F2, and every config is reported.
  - Graph controls: every final run has four arms (real, rewired, ER, empty) with shared model
    seeds. The primary graph is fixed now: the P1 default (|r| >= 0.45, at most 10 partners per
    CpG). Signed and age-adjusted graphs are a secondary family, labeled "chosen on inner graph
    effect". Degree cap 30 is never selectable, because it was informed by test results (the
    2026-10-24 12:08 entry); it can only be a labeled secondary arm. Laplacian encodings use each
    arm's own graph; the empty arm gets zeros.
  - Shared samples: the 369 ComputAgeBench training samples that are also in the Kaggle data are
    left out of fitting and scoring in every inner rotation. The cohort groups are formed before
    they are dropped. Their ID list goes in `results/dev_lk_push/`, not in the frozen inputs. The
    deployed models do not change.
  - Seen before F1a: the P1-P7 test aggregates and the P7 sweep; the lso_s0 tuning tables
    (LOG.md:405-419); per-study, per-platform and per-cell-type test errors; the P3-P6 Kaggle
    aggregates. Grid ranges come from literature defaults or round grids, not from pilot winners.
    No new test result is made during development; the 10k-CpG ElasticNet on fold seeds 3-9 runs
    in S5, after F2.
  - Freezes: F1b (target Nov 6) fixes the exact grids, after the code is merged and a smoke test
    that measures only time and memory. F2 (Nov 20) fixes R\*, w and the commit hash, with only
    inner scores seen. F3 (Dec 1): no new training.
  - S2 gate: a model family goes on only if its best inner cohort-mean MAE is within 0.3 years of
    the matched ElasticNet's. If none passes, the accuracy push stops; P8 and the controls still
    run.
  - Cut order if late: the Laplacian variant, then G2 down to 6 configs, then LightGBM, then S4
    down to 2 seeds. Final seeds and control arms are never cut.
  - Wording: name the MAE scale and the ElasticNet version in every comparison. If we lose, write
    "within this search space and budget" and report every config, the gaps with CIs, the graph
    readings for R\* and H\*, and whether the tuned MLP closed the gap. A blend win without a gap
    to the graph controls does not show that the graph helps.
  - Open, for Leonardo to decide before F1b and before any S2 result (found in the review of this
    entry; the rules above stand until then):
    - The primary test's power. With one fold seed, the two-way cluster-robust test has only 5
      unit clusters (df 4), the same weakness as P8.
    - The rule and the run for the graph reading of R\* and H\*. The plan reports it, but does
      not fix which rule or which run.
  - Compute: all GPU work runs on Leonardo's RTX 5070 Ti; no other machine and no paid cloud.
  - Item 7, the open P3-P5 items of the 2026-10-23 17:17 entry and the P7 sweep design:
    - (a) The four runs that reached the epoch cap (P5 fold 0 real, P4 fold 1 real, P4 fold 0
      none, P5 fold 4 none) are rerun with cap 200, with the same patience and settings, as a
      labeled sensitivity analysis. The primary P3-P5 readings do not change. For each P8
      comparator, the pass mark uses the lower pooled MAE of the original and the version with
      the rerun folds swapped in (conservative for us).
    - (b) P4 and P5 get a rewired arm (degree-preserving): 5 folds each, with the same model
      seeds, cap 100 and patience 20 as their real arms. It is read by the same rule as P3's
      real vs rewired.
    - (b) runs first, then (a), on the 5070 Ti while the S0 code is written. Anything not done by
      Nov 6 goes to the exam-week queue. All must finish before S6.
    - (c) No more seeds.
    - (d) The P3-P5 test-blindness rule stays until F3 (Dec 1). After that it is lifted only if
      the final report needs it.
    - (e) The P7 graph-construction sweep (2026-10-24 00:33 entry) is accepted as a secondary
      analysis. It is reported as designed by the agent and reviewed twice (wf_d6dd410a-3db,
      wf_0f208f54-830).
    - The exact run rules for (a) and (b) get their own section-8 entry after a code check and
      before any run. No result of (a) or (b) exists yet.
- 2026-10-31 08:02 PDT, the two open items of the F1a entry, decided by Leonardo. Written before
  any S0 code, S1-S6 run or new test result. Nothing else in the F1a entry changes.
  - Approval: in chat, after a summary in Korean of the problem and the recommendation, Leonardo
    answered "df 추천대로" ("df as recommended").
  - Primary test (ComputAgeBench). The nested test runs on fold seeds lso_s0 and lso_s1: 10 outer
    folds (units), df = min(10, 44) - 1 = 9 in the two-way cluster-robust test of section 4.
    Each outer fold of each fold seed picks its own winner from the grid of the families that
    pass the S2 gate, on its own inner scores only, and scores its test cohorts once. The S1 and
    S2 inner screening therefore runs on the inner rotations of both fold seeds, and the S2 gate
    uses the inner scores of both. Bars, Holm family, the "beats" rule, the 3-model-seed
    ensembles and the matched ElasticNet and MLP are as in the F1a entry. lso_s1 is never cut.
  - Graph reading for R\* and H\*: on the same nested runs (10 units), each per-fold winner runs
    with four arms (real, rewired, ER, empty) and 3 model seeds; H\* uses each fold's own w. The
    reading is the section 4 rule (as in P1). The per-fold winner is chosen on the real arm's
    inner scores, which can favor the real graph; the write-up says so. The frozen R\* on
    lso_s0-s9 stays descriptive.
  - Cost: about 50-80 more GPU-hours (estimate; S2 and the nested part of S5 double), so S1-S6
    take about 150-220 GPU-hours. S2 moves to Nov 7-14. Paid cloud is still not used.
- 2026-10-31 08:53 PDT, P10 run rules: a rewired arm for P4 and P5, and cap-200 reruns of the
  four capped runs (item 7 (a) and (b) of the F1a entry). Written after a code check, two smoke
  runs that measured only time and memory (07:45-07:49, fold 0 rewired; their console logs stay
  closed and only the timing line was read), and the P10 code (4c75d1f, reviewed by
  wf_6a173b37-331). No P10 protocol run has started.
  - (b) Rewired arms, run first. `third_party/run_relage.py --arm rewired` and
    `third_party/run_graphage_seq_lso.py --arm rewired`, outer folds 0-4, one run each: 10 runs.
    - Everything else is as in their real arms: the seed-0 outer folds, the validation rows
      (study group 2 of 5), the Spartan order, the blocked graph builder, the model seeds and
      initial weights (init checks), the PNA degree constants of the real graph, cap 100,
      patience 20, the P4 fit rule with the stored stall window (W = 40), and the P5 stall rule.
    - Rewiring as the runners already do it, unchanged since P4 and P5: RelAge rewires each
      relation on its own (degree-preserving double-edge swaps, 10 per edge, seed 0, attribute
      rows permuted); graphage-seq uses P3's double-edge swap.
  - (a) Cap-200 reruns. P4 fold 0 none, P4 fold 1 real, P5 fold 0 real and P5 fold 4 none, from
    epoch 1 under the tag `_cap200`, with cap 200. Every other setting is as above.
    - They run only through `third_party/run_cap200.py`, which accepts only these four runs. The
      six hashed modules do not change. In its own process it sets the cap to 200, reports a
      chosen epoch of 190 or later as possibly capped, and gives the authors' training loop 201
      epochs, so that the cap stop ends the run as it does at cap 100. The released loops have
      200 epochs (RelAge) and 150 (graphage-seq), and `num_epochs` only sets the loop range. So
      a P5 rerun may train past the authors' own 150 epochs; this is part of "cap 200".
    - They are new runs, not resumed: the old run folders are in the closed archive. GPU training
      is not bit-reproducible here, so the first 100 epochs need not repeat the original run.
      A rerun whose chosen epoch is 190 or later is reported as possibly capped; there is no
      further rerun.
  - Mechanics. The queue runs from a detached git worktree at the commit that adds this entry,
    so later code work in the clone cannot change a running job. Two lanes, one run at a time
    each: lane A runs P4 rewired folds 0-4, then P4 fold 0 none and fold 1 real at cap 200, then
    P5 fold 4 none at cap 200; lane B runs P5 rewired folds 0-4, then P5 fold 0 real at cap 200.
    Each run waits for 12 GB of free RAM. A crash is resumed with `--resume`, at most 3 tries. A
    stalled run is recorded as not trained and is not rerun. Smoke timing alone on the GPU: P4
    about 2.0 min per epoch (3.3 h at cap 100), P5 about 3.6 min (6.0 h), about 7 GB of RAM each.
  - Closed files. The new run folders go to a new runs root (`third_party_runs_p10` in the
    session scratchpad). It holds per-epoch test numbers and is closed like
    `Data/runs_with_test_metrics/`; so are the queue logs in it. The agent reads only exit codes,
    which files exist, and the analysis outputs once a part is complete.
  - Readings.
    - (b): `src/analyze_third_party_lso.py --run relage_lso_p10` and `--run
      graphage_seq_lso_p10` (outputs in `analysis_p10/`). The P10 reading is real vs rewired by
      the P3-P5 rule (the 95% CI over the 5 outer folds excludes 0 and the pooled-MAE gap is over
      0.35 years). The other pairs are as in P3. The P4 and P5 primary readings (`analysis/`) do
      not change.
    - (a): `--run relage_lso` and `--run graphage_seq_lso` with `--arm-tag F:ARM=_cap200` for
      their reruns and `--out-suffix cap200` (outputs in `analysis_cap200/`): the P4 and P5
      comparisons with the reruns swapped in, labeled as a sensitivity analysis, next to a table
      of each original run and its rerun (chosen epoch, validation MAE, test MAE).
    - P8 pass marks: for RelAge-GNN and graphage-seq, the comparator's pooled MAE is the lower of
      the original real arm and the version with the real-arm rerun swapped in (P4 fold 1, P5
      fold 0); the pass mark is that value minus 0.35. If a rerun stalls or fails, the original
      stands. The GraphAge and P6 ElasticNet marks do not change.
- 2026-12-08 21:45 PST, P8 substitute: our P1 models on the Kaggle LSO rows of P3-P6. Leonardo
  asked for it in chat on 2026-12-08 ("같은 데이터를 써서 비교해봐줘", "compare on the same data").
  Written before any test prediction of these models exists.
  - Seen before this entry: the P3-P6 test results (pooled test MAE: GraphAge 6.20, RelAge-GNN
    6.14, graphage-seq 5.75, P6 ElasticNet 5.40), all ComputAgeBench results, and the validation
    MAE of a dry run (fold 0, seed 0; validation rows only, no test rows built): GCN 5.72,
    rewired 7.82, no edges 6.74.
  - Why a substitute. plan_gnn_push.md section 3B planned P8 with R\* and H\*. S1-S5 never ran,
    so those clocks do not exist. This entry runs the frozen P1 models instead, with no tuning on
    the Kaggle data. Every output and text calls it "P8 substitute".
  - Rows: P6's rows (`baselines_graphage_lso.split_rows`): the seed-0 LSO outer folds of the
    Kaggle data, 3,707 test samples in 37 studies; validation = study group 2 of 5 of the
    outer-training studies; inner-train = the other outer-training rows. The runner stops unless
    its rows equal `results/graphage_lso_baselines/splits.csv`.
  - Models, all with the P1 settings (the `train_gnn.py` defaults, as in `results/gnn_pilot_p1`
    and `results/gnn_pilot_p1_linear`; top 2000 CpGs by inner-train |r|, at most 10% missing;
    co-methylation graph |r| >= 0.45 with 10 partners): enet (in-run ElasticNet on the same
    CpGs), gcn, gcn_rewired, gcn_empty, genet (Graph-EN), genet_rewired. Seeds 0, 1, 2 (model and
    control-graph seeds only; the rows stay the same). Fitted on inner-train rows; penalty,
    Graph-EN strength and epoch chosen on validation rows; no refit.
  - One change from the P1 code path: the in-run ElasticNet's out-of-fold split (read only by
    "enet+" models, which do not run here) is by sample, because a study-grouped 5-way split of
    these inner-train studies fails the size-balance rule. No prediction here depends on it.
  - Code: `src/p8_kaggle_lk.py` (run) and `src/analyze_p8_kaggle_lk.py` (reading), at the commit
    that adds this entry. Outputs: `results/p8_kaggle_lk/`.
  - Statistics (as P3-P5, not as P1: here the seeds share the rows and folds, so the outer fold
    is the independent unit): for a pair (model, reference), d per test study = MAE(reference) -
    MAE(model), with the model's MAE averaged over the 3 seeds first; positive = model better.
    Mean over the 37 studies with the SE and 95% CI of `analyze_controls.cohort_stats` on that one
    seed-averaged layer, which clusters by outer fold (df 4), as `analyze_third_party_lso`.
    Holm: `analyze_controls.holm`. pooled_gap = pooled MAE(reference) - pooled MAE(model),
    averaged over seeds. Comparator per-study MAE: the original P3-P5
    `analysis/metrics_by_study.csv` (real-graph arms and P6 ElasticNet; not the cap-200 versions).
  - Primary reading (the P8 rule of plan section 3B with the substitute models). Family: gcn and
    genet against P6 ElasticNet, GraphAge, RelAge-GNN and graphage-seq (8 pairs). A pass needs
    Holm-adjusted p < 0.05 over the 8 pairs, d > 0 and pooled_gap > 0.35 years. Pass marks
    (pooled MAE at most, rounded; the gap rule decides): 5.05, 5.85, 5.79, 5.40.
  - Also for every pair, unadjusted (P3-P5 rule): "model better" if the 95% CI is above 0 and
    pooled_gap > 0.35; "model worse" if the CI is below 0 and pooled_gap < -0.35; otherwise "no
    clear difference".
  - Secondary pairs, same statistics and rule: gcn vs gcn_rewired, gcn vs gcn_empty, genet vs
    genet_rewired, gcn vs enet, genet vs enet, enet vs P6 ElasticNet. Descriptive: pooled MAE
    (mean and SD over seeds), the 3-seed ensemble's pooled MAE, study-macro MAE.
  - Stated in advance: on ComputAgeBench LSO our GCN was about 1 year behind ElasticNet and
    Graph-EN tied it, so a pass against ElasticNet is not expected. This is the published models'
    own data used again under LSO, not an external test. Our models use 2000 CpGs; P6's
    ElasticNet used all 20,318. With 5 folds, a pass is unlikely even for a real 0.3-year gain.
  - Nothing is dropped or rerun after results are seen. A crashed unit is rerun once from the
    start; a unit that does not finish is reported as missing, and then the reading waits for a
    dated entry on how to handle it (the analysis stops on a missing unit). Test MAE is read only
    after all 15 units (3 seeds x 5 folds) have finished. Note: enet and genet do not depend on
    the seed (same rows, no random parts they use), so their 3 seeds give the same predictions.
