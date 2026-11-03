# 2026-10-31 lk: GNN push plan and its F1a freeze

- Author: Leonardo (Taehwan) Kim (lk)
- Agent: Claude Code, Claude Opus 5.5
- Branch: main
- Commits: the commit that adds this file
- Time: plan drafted on 2026-10-30; F1a written 07:33-07:38 PDT on 2026-10-31 (from `date`)

## Decision
- Leonardo's goal (chat, 2026-10-30): push our GNNs as far as we can, and try to beat the linear
  clocks and the published GNN clocks.
- A 10-agent workflow (wf_ffb58ee9-107) drafted the plan: five read-only investigators, three
  candidate plans, a judge and an adversarial critic. The critic's four high-severity fixes are
  in the plan (nested selection is primary; the P1 default graph is the primary graph; degree
  cap 30 is never selectable; the baselines get the same tuning budget).
- Leonardo approved it in chat on 2026-10-31 (decisions 1-6 and 8 first, then decision 7 "as
  recommended"). The decisions are in section 8 of the plan and in the new section-8 entry of
  the protocol.

## What changed
- `reports/plan/plan_gnn_push.md` (new): the approved plan. Two clocks (R\*, a tuned GNN; H\*, a
  GNN-ElasticNet blend, co-primary), the "beat" rules for ComputAgeBench and Kaggle P8, the
  validity rules, the freezes F1b/F2/F3, stages S0-S6, the calendar and the decisions.
- `reports/plan/protocol_p1.md` section 8: the entry "2026-10-31 07:33 PDT, F1a" with the
  binding rules, amended at 07:38 (before its first commit) with decision 7.

## Checks
- `python -I -m pytest -m "not thirdparty and not needs_data and not gpu" -q`: 312 passed, 2
  failed, 42 deselected. Both failures are in `tests/test_results_index_zr.py`: the index
  builder calls `rg` (ripgrep), which is not installed on this machine (CI installs it). The
  failures do not involve the files changed here.

## Runs
- None. Nothing has run under the plan, and no new test result has been seen.

## Results
- None new. The starting numbers in section 1 of the plan are from P1 (LOG.md:1144-1147).

## Next steps
- S0 code (sealed mode, registry, matched ElasticNet, MLP knobs, new GNN options) and a smoke
  test that measures only time and memory; then F1b (grids, target Nov 6).
- Decision 7: a code check of the P4 and P5 runners, then a section-8 entry with the exact run
  rules, then the rewired arms for P4 and P5, then the four cap-200 reruns.

## Protocol notes
- New protocol entry: "2026-10-31 07:33 PDT, F1a" (Leonardo's OK in chat). No test-related
  numbers were seen by accident.

## Later on 2026-10-31 (08:02 PDT): the two open F1a items
- Leonardo answered "df 추천대로" ("df as recommended"). New protocol entry (08:02): the primary
  nested test runs on lso_s0 and lso_s1 (10 units, df 9), and the graph reading for R\* and H\*
  uses the same nested runs with the section 4 rule. About 50-80 more GPU-hours; S2 moves to
  Nov 7-14. The plan's sections 3A, 6, 7 and 8 are updated.
- Leonardo asked for ripgrep: installed with winget (BurntSushi.ripgrep.MSVC 15.2.0, user PATH).
  The index test then failed on `results/gnn_pilot_lk_p7_rgcn/config.json`: 18 working files
  had CRLF endings although `.gitattributes` says `eol=lf` (checked out before that rule). They
  were checked out again; `tests/test_results_index_zr.py` now passes (10 of 10).
- `origin/zr` has two commits that are not on main (8807361, e34d70a: an exploratory enrichment
  sweep). Zhiyun merges their own work, so they were not merged here.

## Later on 2026-10-31 (07:45-08:53 PDT): P10 code and run rules
- Smoke runs (fold 0, rewired; timing only): P4 about 2.0 min per epoch, P5 about 3.6 min; about
  7 GB of RAM each. Their console logs stay in the closed runs root.
- P10 code (4c75d1f), from a workflow in a worktree (wf_6a173b37-331: implement, two reviews,
  fix): `third_party/run_cap200.py` for the cap-200 reruns, which leaves the six hashed modules
  as they are; the analysis keys `relage_lso_p10` and `graphage_seq_lso_p10`; `--arm-tag` with
  `--out-suffix`. 330 tests pass in the CI subset.
- The reviews found that a first version edited two hashed modules; it was moved into the new
  script before anything reached main. They also found that the authors' loops end before a cap
  of 200 (RelAge 200 epochs, graphage-seq 150); the script gives the loop 201 epochs.
- New protocol entry: "P10 run rules" (08:53). The queue starts after this commit.

## Continued (2026-10-31 09:00 PDT to 2026-11-02 20:20 PST): S0 code of the GNN push
- Built from the S0 spec of `reports/plan/plan_gnn_push.md` by workflows, each component in its
  own worktree with an implement step and a review step. Then an integration workflow
  (wf_980c8327-dba) aligned eight interfaces (one F2 freeze format, one S5 commit rule, eval
  batch out of `config_id`, integer knobs, gate fallback, ...), added an end-to-end test on the
  toy world (grid, sealed inner runs, selection, freeze, S5, scoring, queue), and fixed 21 of
  24 findings of three reviews (leakage, protocol, robustness). A last workflow
  (wf_74d4f17a-e49) added `push_select.py --write-fold-models s4|s5`.
- On main: C0, C2, C3 and C9 (up to bc688c2). On the local branch `s0-int` (414be6d), not pushed
  yet: C1, C4-C8, C10-C13, the integration fixes and the fold-models command.
- CI subset on `s0-int`: 1078 passed, 1 skipped, 2 failed. The two failures are
  `tests/test_results_index_zr.py`, which fails on any new results folder (here
  `results/dev_lk_push/`). The golden tests show that pilot and `--final` runs give bitwise the
  same results on the CPU. Guards: ok.
- Waiting on Leonardo (asked in chat): the S0 choices that the code follows by default (24
  configs per clock type, per-unit gate, P1-style epoch and alpha choice, drop the shared samples
  in the S5 refit, 413 shared samples, controls redrawn per seed, averages in years, winner by
  one seed and w by a 3-seed ensemble, cosine rules, the widened cross-fit at lso_s1 f4 r2); where
  the S1-S4 outputs go (about 60-70 MB, over the 50 MB git line); the gate fallback when no GNN
  family passes at a fold unit (code default `no_winner`, recommended `all_families`); the index
  tests; and running the S0 smoke test before the cap-200 reruns.
- Protocol notes: the C1 implementer loaded the `pred` column of
  `results/graphage_split/predictions_cv.csv.gz` (within-study Kaggle predictions, not CAB test
  and not P3-P5 leave-study-out) although its task said to read only `sample` and `dataset`.
  Nothing from it was printed or used. No test numbers were seen.

## Continued (2026-11-02 20:20 PST): P10 rewired arms done and read
- Runs: `run_queue_p10.sh` from a detached worktree at 035c38c, on Leonardo's RTX 5070 Ti, two
  lanes. All 10 rewired runs ended with exit 0, and none stalled. P4 folds 0-4: 2026-10-31 08:57
  PDT to 2026-11-02 15:31 PST. P5 folds 0-4: 2026-10-31 09:02 PDT to 2026-11-02 20:12 PST. One
  run took 4-19 hours with two runs sharing the GPU. The cap-200 reruns started after them.
- `predictions_f{0-4}_rewired.csv.gz` and `summary_f{0-4}_rewired.json` of each model were copied
  (not opened) into `results/third_party/{relage_lso,graphage_seq_lso}/`. The per-epoch logs stay
  in the closed runs root.
- Readings: `src/analyze_third_party_lso.py --run relage_lso_p10` and `--run
  graphage_seq_lso_p10` (outputs in `analysis_p10/`, figures `figures/fig_<key>.png`). Seed-0
  Kaggle leave-study-out folds, 5 outer folds, 37 test studies, 3,707 test samples, one run per
  arm. Study-mean difference with 95% CI (df 4), then the pooled-MAE difference, by the P3-P5
  rule. The ElasticNet is P6's.
  - P4 RelAge-GNN, pooled test MAE: real 6.14, rewired 6.72, none 11.31 (P6 ElasticNet 5.40).
    Real vs rewired: +0.75 (-1.61 to 3.12), pooled +0.58, real better in 3 of 5 folds by pooled
    MAE: no clear difference. Rewired vs ElasticNet: -1.56 (-3.34 to 0.22), pooled -1.32: no
    clear difference.
  - P5 graphage-seq, pooled test MAE: real 5.75, rewired 5.81, none 10.05. Real vs rewired:
    -0.06 (-1.03 to 0.92), pooled +0.06, real better in 4 of 5 folds by pooled MAE: no clear
    difference. Rewired vs ElasticNet: -0.73 (-1.99 to 0.53), pooled -0.41: no clear difference.
  - The other pairs equal the P4 and P5 readings. `analysis/` did not change.
- Possibly capped (chosen epoch 90 or later of 100): P4 rewired folds 0, 2, 3 and 4 (epochs 91,
  94, 93, 97); no P5 rewired run. The P10 entry fixes cap 100 for the rewired arms and allows
  cap-200 reruns only for the four named runs, so these runs are not rerun.
- Verification: wf_d876fc73-219 (5 agents). Two independent recomputations (one without pandas
  or repo code) match every analysis output to 4e-15. The rows of every fold equal P6's. The
  capped flags and both figures are right. The val and test MAE in `runs.csv` come from the
  summaries (float32) and differ from the recomputation by at most 9e-7, inside the script's
  1e-5 check.
- Notes for the write-up (descriptive; they change no reading):
  - Rewired vs none (not a planned pair): pooled +4.59 (P4) and +4.24 (P5). So most of the
    real-vs-none gap is there with the rewired graph too. The released models need edges with the
    real degree structure; our data do not show that they need the real CpG pairs. "No clear
    difference" is not equivalence: the CI half-width is about 2.4 years (P4) and 1.0 (P5).
  - P4 real vs rewired rests on two studies. Without E-GEOD-62219 (60 children aged 0-5; rewired
    median error +19.9 years) the pooled gap is +0.24 and the study mean +0.19; without it and
    GSE19711 the pooled gap is -0.15. The cap hit the rewired arm in 4 folds and the real arm in
    1, so if capped runs were undertrained, +0.58 overstates the real graph's edge. We cannot
    measure this.
  - P5 real vs rewired: the pooled and study-mean gaps have opposite signs. We read no direction.
  - P3, P4 and P5 real vs rewired are not three replications: they share folds and studies, and
    their per-study gaps do not agree (Spearman -0.36 to +0.03).
  - P4 rewired vs P6 ElasticNet is at the edge (CI upper end +0.22; 2 of 37 leave-one-study-out
    subsets read "model worse"), the mirror of P5 real vs P6 ElasticNet (0.0065 years past 0.35).
- Protocol notes: no per-epoch test numbers were seen. `git status` in the clone printed the names
  (not the content) of the ten new summary files; none was opened.

## Continued (2026-11-03 09:26 PST): P10 cap-200 reruns done and read
- Runs: the same P10 queue. The four possibly capped runs (chosen epoch 90 or later at cap 100)
  ran again from epoch 1 with cap 200, through `third_party/run_cap200.py`, tag `_cap200`. All
  ended with exit 0 on the first try, and none stalled. The queue ended at 09:09 PST.
  - P4 fold 0 none: 2026-11-02 15:31 to 19:48 PST. P4 fold 1 real: 19:48 to 03:16.
  - P5 fold 4 none: 2026-11-03 03:16 to 05:47. P5 fold 0 real: 2026-11-02 20:12 to 09:09.
  - P4 fold 3 real also stopped at the cap of 100, but it chose epoch 84, so it is not possibly
    capped and was not rerun. "The four runs that reached the epoch cap" (F1a entry, item 7 (a))
    means these four flagged runs.
- The 4 prediction and 4 summary files were copied (not opened) into
  `results/third_party/{relage_lso,graphage_seq_lso}/`, and each copy equals its run output byte
  for byte.
- Readings, as the P10 entry names them (outputs in `analysis_cap200/`, figures
  `figures/fig_<run>_cap200.png`). Only the tagged arm of each fold is swapped in:
  - `--run relage_lso --arm-tag 0:none=_cap200 --arm-tag 1:real=_cap200 --out-suffix cap200`
  - `--run graphage_seq_lso --arm-tag 0:real=_cap200 --arm-tag 4:none=_cap200 --out-suffix cap200`
- Each original run and its rerun (from `analysis/runs.csv` and `analysis_cap200/runs.csv`; MAE
  in years; every rerun stopped by patience 20, and none chose epoch 190 or later):

  | Run | Original: chosen epoch, val MAE, test MAE | Rerun: chosen (run), val MAE, test MAE |
  |---|---|---|
  | P4 fold 0 none | 99 of 100, 5.587, 8.324 | 127 (147), 5.070, 8.044 |
  | P4 fold 1 real | 95 of 100, 7.372, 4.187 | 41 (61), 8.560, 7.083 |
  | P5 fold 0 real | 100 of 100, 3.152, 7.597 | 144 (164), 3.191, 7.787 |
  | P5 fold 4 none | 97 of 100, 1.900, 10.921 | 118 (138), 1.892, 10.934 |

- Sensitivity readings (study-mean difference with 95% CI, then the pooled difference; the
  primary reading in brackets). No reading changes in either model (6 pairs each).
  - P4 RelAge-GNN, pooled test MAE: real 6.73 [6.14], none 11.25 [11.31]. Real vs none: +3.66
    (0.90 to 6.41), pooled +4.52: model better [+4.66 (2.36 to 6.95), +5.17]. Real vs P6
    ElasticNet: -1.70 (-3.76 to 0.37), pooled -1.33: no clear difference [-0.81 (-2.42 to 0.80),
    -0.74]. The other pairs keep their readings.
  - P5 graphage-seq, pooled test MAE: real 5.79 [5.75], none 10.05 [10.05]. Real vs none: +3.13
    (1.07 to 5.19), pooled +4.26: model better [+3.15 (1.10 to 5.20), +4.30]. Real vs P6
    ElasticNet: -0.79 (-1.548 to -0.024), pooled -0.39: model worse [-0.79 (-1.552 to -0.022),
    -0.36]. The other pairs keep their readings.
  - The primary readings in `analysis/` (and `analysis_p10/`) did not change.
- P8 pass marks (protocol lines 914-917): the comparator is the lower pooled MAE of the original
  real arm and the version with the real-arm rerun swapped in. That is the original in both
  cases, so the marks stay: 5.79 for RelAge-GNN (6.1365 - 0.35 = 5.7865) and 5.40 for
  graphage-seq (5.7529 - 0.35 = 5.4029). The GraphAge and P6 ElasticNet marks do not change.
- Code: `src/analyze_third_party_lso.py`. A figure of a reading with `--arm-tag` now says
  "sensitivity analysis, not the primary reading" (the P10 entry asks for that label), and the
  docstring says to run it from the repo root, not `Agent/`. Both readings were run again: the
  four tables are byte-identical. `tests/test_analyze_third_party_lso.py`: 25 passed.
- Verification: wf_ec93ce11-01a (5 agents). Two independent recomputations (one without pandas
  or repo code) match every `analysis_cap200` table computed from the predictions to 2e-15. The
  val and test MAE in `runs.csv` come from the summaries (float32) and differ by at most 9e-7.
  Rows, ages and splits equal the original runs' and P6's in every fold; all predictions are
  finite. The six hashed modules equal main. Fixed after the check: the figure label, the
  docstring, the missing table of original and rerun, and this log entry (all above). The
  skeptic's points are in the notes below.
- Notes for the write-up (descriptive; they change no reading):
  - The largest change is not a cap effect. The P4 fold 1 real rerun stopped by patience at
    epoch 61, so cap 100 would have stopped it at the same point. Its validation MAE was worse
    (8.56 vs 7.37), its test MAE rose by 2.90 years, and its predictions correlate with the
    original's at only 0.83. This is run-to-run variation with the same seeds and initial
    weights (GPU training is not bit-reproducible here).
  - That one rerun moved the P4 real pooled MAE by 0.59 years, 1.7 times the 0.35-year margin.
    So for RelAge-GNN under leave-study-out the margin likely understates run-to-run noise. The
    four reruns were chosen for being near the cap, so they show that large swings occur, not how
    large they usually are.
  - Three test studies carry about 87% of the fold 1 increase: E-GEOD-62219 (MAE 4.6 to 20.6),
    GSE36642 (0.3 to 6.6) and E-GEOD-57484 (6.5 to 14.6). The validation studies moved the same
    way, so validation would also have preferred the original run.
  - The other three reruns trained past epoch 100 (127, 144, 118) but moved test MAE by at most
    0.28 years (predictions correlate at 0.996 or more with the originals).
  - P4 real vs ElasticNet is "no clear difference" only because the CI upper end is +0.37. The
    pooled gap is -1.33, and the ElasticNet is better in all 5 folds. It is not "on par".
  - P5 real vs ElasticNet "model worse" is borderline in both versions: 0.006 and 0.043 years
    past the margin, CI upper end -0.022 and -0.024. It is within the size of one rerun's change.
  - The P5 fold 0 real rerun trained 164 epochs, past the authors' 150-epoch loop. The P10 entry
    counts this as part of "cap 200".
  - Quote the study-mean difference with its CI apart from the pooled difference. For example,
    P4 real vs the MLP ensemble under cap 200: pooled +0.09, study mean -0.20 (-1.10 to 0.71).
  - P10 (b): P5 fold 2 rewired also stopped at the cap of 100 (chosen epoch 81, not flagged).
  - The protocol does not say which version's predictions the P8 paired test uses. There is no
    conflict now, because the original real arm is the lower one for both models. The P8 script
    should state "the original runs".
- Protocol notes: no per-epoch test numbers were seen. `git status` printed the names (not the
  content) of the four new summary files. After the P10 rewired commit (edf0b08), a line-ending
  check ran `grep -c $'\r'` over its 18 csv and json files, including the 10 summary files. It
  printed only counts, never file content. The analysis printed each run's chosen epoch and its
  validation and test MAE, as it always does.

## Next steps (2026-11-03)
- The S0 smoke test (s0_spec.md section 7, 15 jobs, time and memory only) started at 09:10 PST
  from a detached worktree at s0-int 7e48c04 (`src/push_queue.py`, one lane, GPU cap 0.75). Then
  F1b (grids, target Nov 6).
- Push `p10-results` and `s0-int` once Leonardo answers on Zhiyun's index tests (they fail on the
  new `analysis_p10/` and `analysis_cap200/` folders).

## Continued (2026-11-03 10:23 PST): S0 smoke test (C14)
- Runs: `src/push_queue.py`, one lane, from a detached worktree at s0-int 7e48c04, on the 5070 Ti
  alone (the queue waited for P10 to end). Round 1 (queue `smoke_s0`, the ladder of s0_spec.md
  section 7 plus 5 cheap extras): 15 jobs, 09:10-09:53 PST. Round 2 (`smoke_s0b`, the k 5000
  corners that might fit): 8 jobs, 09:54-10:20. Every job ended with exit 0. Fits that ran out
  of GPU memory are recorded inside their run as exit 5 or 6, and the queue does not retry them.
- Settings: `--smoke` (fold seed 0, fold 0, rotation 0, rep 0), `--epochs 3` with patience equal
  to epochs, `--eval-batch 128`, GPU cap 0.75 of the card (12 GiB = 12.9 GB). Outputs (smoke.csv
  and config.json only; time and memory, no prediction, no score) are committed on s0-int
  05dad01 under `results/dev_lk_push/smoke/` and `queue/smoke_s0*/`.
- Memory (peak reserved GB, 1 GB = 1e9 bytes) and time (s per epoch, train plus validation):

  | k, hidden, layers, batch | GIN | SAGE | GCN |
  |---|---|---|---|
  | 5000, 128, 3, 128 | 12.66, 8.9 | out of memory (5) | out of memory (6) |
  | 5000, 128, 3, 64 | 12.66, 8.6 | 8.01, 8.8 | out of memory (6) |
  | 5000, 128, 2, 128 | - | out of memory (5) | out of memory (6) |
  | 5000, 64, 3, 128 | 6.52, 4.4 | 6.85, 4.1 | 10.34, 9.5 |
  | 2000, 128, 3, 128 | 5.26, 3.5 | 5.52, 3.3 | 8.27, 4.7 |

  - GIN with the full readout at the corner: 12.66, 8.7 (the readout does not change memory).
  - GIN on the signed graph (2 relations), k 2000, hidden 128, 3 layers: 7.54, 4.3.
  - The P1 setting (GCN, k 2000, hidden 32, 2 layers): 2.27, 0.92 s per epoch, so about 50 s
    for P1's median of 56 epochs (P1: about 55 s per fit).
  - MLP, k 5000, width 1024, depth 3: 0.39, 0.11. Matched ElasticNet, k 10000, 40 alphas:
    2.59 GB, 20 s (l1_ratio 0.1) and 32 s (0.99) per fit.
  - enet+ GIN and GIN with skip_init 1 (k 2000, hidden 128, 3 layers): the same time and memory
    as plain GIN.
  - Graphs: 45,578 edges at k 5000 and 17,935 at k 2000 (co-methylation); the age-adjusted graph
    has 17,026 at k 2000, so it is not near empty and F1b need not lower its threshold. The
    rewired graph at k 5000 adds no visible prep time (34 s; prep is 20-37 s in every job).
  - RAM peaked at 2.3-2.6 GB per process.
- For F1b (Leonardo's decision; nothing is changed yet):
  - As drawn, the draft grid has one row that cannot run (G1 GCN, k 5000, hidden 128, 3 layers)
    and GIN rows at k 5000 with hidden 128 sit at the cap. Two lanes (7 GiB each) do not fit
    GCN at k 5000, so S2 runs in one lane.
  - Options: (A) no row with k 5000 and hidden 128 (the grid is redrawn until none is left, as
    for repeated rows); (B) hidden only 32 and 64; (C) k only 1000 and 2000; (D) keep the draft.
    Recommended: (A), because every arch then fits with at least 2.5 GB to spare and both axes
    keep their range.
  - S2 GPU-hours (24 GNN configs x 30 inner fits; s per epoch scaled from the smoke points in
    k x hidden x layers; 25 s prep per fit; typical epochs 56 or 76 by patience, cosine rows run
    all their epochs; worst case 150): draft grid 54 typical, 93 worst; (A) about 44 and 75;
    (B) 39 and 66.
  - The eval batch stays 128 for every push run.
- Protocol notes: the smoke reads only smoke.csv and config.json (time and memory). No test row
  was predicted and no score was seen. The two-round design (23 jobs instead of the spec's 8
  lines) only adds time and memory points.
