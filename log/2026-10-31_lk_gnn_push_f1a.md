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
