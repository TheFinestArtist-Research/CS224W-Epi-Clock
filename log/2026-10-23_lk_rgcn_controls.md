# 2026-10-23 lk: decisions, RGCN controls and a GCN graph sweep (P7)

- Author: Taehwan (Leonardo) Kim (lk)
- Agent: Claude Code, Opus 5.5
- Branch: main (Leonardo commits to main directly)
- Commits: see `git log` for this file
- Time: 2026-10-23 23:23 PDT to (open; last update 2026-10-24 03:41) (from `date`)

## What changed
- Leonardo's decisions (in chat, "그냥 추천대로 갈게"): the P0 protocol is accepted as written;
  the RGCN controls as proposed; D12 (public code and data for graders). Recorded in
  `reports/plan/protocol_p1.md` (header and section 8, 23:25 and 23:46 entries) and
  `docs/PROJECT.md` sections 7 and 9; `plan_real_question.md` and `github_migration_plan.md`
  point there.
- `src/graphs.py`: `shuffle_relations` (keeps the CpG pairs of a typed graph, moves their
  relation sets between pairs).
- `src/train_gnn.py`: three new typed graphs, `typed_er` (each relation Erdos-Renyi with its
  expected edge count; seeds graph seed + 1,000,000 x relation), `typed_empty` and
  `typed_shuffled`; `typed` and `typed_rewired` are unchanged.
- `src/analyze_controls.py`: the new controls; `typed_shuffled` is a secondary control
  (`control_secondary`: outside the Holm family and the reading rule; marked in the figures);
  `--seeds` for sensitivity checks on a subset of seeds.
- `tests/test_typed_controls.py` (new, 12 tests).
- A TA question draft (PyG PR scope and the D12 Colab plan) for Leonardo, not sent; it is in the
  session scratchpad.
- Protocol section 8, 2026-10-24 00:33 and 00:50 entries: the GCN graph-construction sweep, the
  agent's design (not yet shown to Leonardo). Three new graphs, each with P1's arms and 10 seeds:
  (|r| >= 0.45, 3 partners), (0.8, 10) and (0.45, 30). A first draft (3 seeds, a 3 x 3 grid of
  thresholds 0.3-0.6 and caps 5-20) was dropped before any run (see Checks).
- `src/summarize_sweep.py` (new): the sweep's cells next to P1 in one table and one forest plot;
  it checks each cell's `config.json` and that all 50 units have all five models.
- `src/train_gnn.py`: a non-finite test-row prediction raises; exit codes 3 (non-finite), 4
  (rewiring failed), 5 (training out of GPU memory) and 6 (evaluation out of GPU memory) for queue
  scripts. `src/analyze_controls.py` stops on non-finite inputs instead of dropping them.
- `tests/test_run_guards.py` (new, 9 tests).
- After the RGCN run, `src/analyze_controls.py` figures only (no number changes): a scope line and
  the reading above the cohort panels (`cohort_note`; with `--seeds` it says "a sensitivity
  check, not the reading"), the Holm p per control, the legend below the panels, the secondary
  arm grey in both panels, and the per-fold title. Protocol section 8, 02:48 entry.

## Checks
- `pytest -m "not thirdparty and not needs_data and not gpu"` with CUDA hidden: 271 passed, 42
  deselected.
- `analyze_controls.py --runs gnn_pilot_p7 --cohort` gives a CSV identical to the tracked
  `results/paired_controls_cohort_p7.csv` before and after the change.
- Review workflow wf_3c8bb393-0a9 (3 agents: code, protocol, skeptic; synthetic data only): no
  error in the code. Its protocol findings (one BLOCKER: the pilot disclosure said the pilot had
  other initial weights, but it used the same seeds; one HIGH: the smoke runs were not recorded)
  and the LOW code findings (ER seeds of neighboring folds nested; missing tests) are fixed; see
  the protocol's 23:46 entry.
- Two smoke runs (LSO seed 0 fold 0, 3 epochs and 1 epoch): every RGCN arm kept its untrained
  state, as expected with so few epochs; about 2.3 s per epoch per RGCN arm. Outputs deleted.
  On seed 0 fold 0 the typed graph has 17,898 / 553 / 1,851 undirected pairs in relations 0 / 1
  / 2.
- Review wf_d6dd410a-3db (2 agents) of the first sweep draft: with 3 seeds, 119 of the 120
  three-seed subsets of P1 read "inconclusive", so such a cell cannot tell; and because each CpG
  keeps its top-K partners before the threshold, thresholds 0.3 and 0.45 give the same graph within
  about 1% at a cap of 10. The draft was replaced.
- A graph-only pass on the 5 LSO folds of seed 0 (inner-train rows, `train_gnn.py`'s own fold
  preparation with ElasticNet only; script `graph_pass.py` in the session scratchpad): the threshold
  barely changes the graph up to 0.6, and the cap sets the density. The numbers are in the 00:33
  entry. It was stopped after seed 0 to leave the CPU to the RGCN run.
- Review wf_0f208f54-830 (1 agent) of the new entry: the queue retried every stop the same way,
  which broke the non-finite rule, and there was no analysis-side check; fixed (00:50 entry), with
  smaller wording fixes.
- `pytest -m "not thirdparty and not needs_data and not gpu"`: 280 passed, 42 deselected. The P7
  cohort CSV is unchanged, and the per-fold analysis runs on gnn_pilot, P1, P2, P7, gnn_pilot_prior
  and gnn_pilot_thr03 with the new checks.
- After the figure change of `analyze_controls.py` (2026-10-24): `pytest -m "not thirdparty and
  not needs_data and not gpu"` with CUDA hidden: 280 passed, 42 deselected; the three RGCN CSVs
  are byte-identical before and after.

## Runs
- results/gnn_pilot_lk_p7_rgcn: commit b8ef358, `src/train_gnn.py --protocols lso --seeds 0 1 2
  --models enet rgcn rgcn_typed_rewired rgcn_typed_er rgcn_typed_empty rgcn_typed_shuffled
  --gpu-mem-fraction 0.62 --out-tag _lk_p7_rgcn` (queue `run_p7_rgcn.sh` in the session
  scratchpad), run by lk's agent on Leonardo's GPU (RTX 5070 Ti), started 2026-10-23 23:54 PDT,
  ended 2026-10-24 02:26 in one try (152.5 min).
- The sweep (`run_p7_sweep.sh`, three runs `_lk_p7_sweep_t045_k03`, `_lk_p7_sweep_t080_k10`,
  `_lk_p7_sweep_t045_k30`): started 2026-10-24 02:30 PDT from commit c2a5f33. Leonardo asked to
  pause at 02:59; the agent's stop missed the queue script, which resumed the run at 03:09. The
  agent found and stopped it at 03:40, after it had started a new queue at 03:39 (commit f611d9c)
  when Leonardo said to go on. Details in protocol section 8, 03:41 entry. Running.

## Results
P7 RGCN with its controls (`results/gnn_pilot_lk_p7_rgcn`; protocol section 8, 23:25 rule and
02:48 entry). Scope: one RGCN at default settings (hidden 32, 2 layers), the typed graph
(co-methylation, same gene, STRING), ComputAgeBench LSO, seeds 0-2, 5 outer folds (15 units), 44
cohorts, 7,418 samples. All 15 units have all six models, all predictions are finite, and every
RGCN arm chose an epoch of 20 or later in every unit.

- Seen before: seed 0 of `rgcn` and `rgcn_typed_rewired` repeats the pilot fits in
  `results/gnn_pilot_prior`, whose results were seen before the controls were fixed (23:25
  entry). The ER, no-edge and shuffled arms and seeds 1-2 had not been run before.
- Primary test (section 4, RGCN family; cohort-mean MAE, all 44 cohorts, 3 seeds; t with 14 df;
  d = MAE(control) - MAE(rgcn), so d > 0 means rgcn has the lower error):
  - vs rewired: d = +0.21 (95% CI -0.03 to +0.44; 90% CI +0.01 to +0.40; Holm p = 0.25);
  - vs Erdos-Renyi: d = -0.02 (95% CI -0.50 to +0.47; 90% CI -0.42 to +0.38; Holm p = 1.0);
  - vs no edges: d = -0.05 (95% CI -0.29 to +0.20; 90% CI -0.25 to +0.15; Holm p = 1.0).
- **Reading: inconclusive.** No control has Holm p < 0.05, so neither "helps" nor "hurts" holds.
  The 90% CIs vs rewired and vs ER reach past +-0.3 years, so "no useful graph effect" does not
  hold. Only the no-edge control, on its own, is inside +-0.3 years.
- Also reported, not used to decide (all cohorts; rewired, ER, no edges): cohorts where rgcn has
  the lower error 25, 21 and 22 of 44; sign-flip p 0.29, 0.95 and 0.74; Wilcoxon p 0.20, 0.60
  and 0.86 (treats cohorts as independent).
- Sensitivity analyses (reported; they do not change the reading):
  - Sample-weighted mean d: +0.05 (rewired), +0.06 (ER), -0.04 (no edges).
  - Without GSE147740 (43 cohorts): also inconclusive. vs rewired d = +0.23 (95% CI +0.01 to
    +0.45; Holm p = 0.14, not significant); vs ER -0.02; vs no edges -0.03 (90% CI -0.20 to
    +0.14).
  - Per fold (15 units; mean of fold MAEs; a rough guide): d = +0.07 vs rewired (95% t CI -0.48
    to +0.62; rgcn better in 9 of 15), +0.03 vs ER (5 of 15), +0.00 vs no edges (8 of 15).
  - Seeds 1-2 only (seed 0 repeats seen fits): vs rewired d = -0.01 (95% CI -0.44 to +0.41).
    Per seed, d vs rewired is +0.64, -0.28 and +0.25, so most of the +0.21 comes from seed 0.
    One (seed, cohort) cell carries much of it: GSE130748 (37 samples, where every model has an
    MAE of about 10-26 years) has d = +15.4 in seed 0 and -10.5 in seed 2. Without that one
    cell the mean d is +0.09.
- Relations shuffled (secondary; not in the Holm family or the reading): d = -0.03 (95% CI -0.58
  to +0.53). Most pairs keep their relation set in this arm (23:25 entry), so a small difference
  does not show that relation types carry no information.
- RGCN vs ElasticNet (secondary, descriptive; the ElasticNet of this run, whose predictions are
  bitwise identical to P7's; cohort-mean MAE, all cohorts): rgcn is worse by 0.97 years (95% CI
  0.58 to 1.37). It has the lower error in 5 of 44 cohorts and in 0 of 15 folds. The other RGCN
  arms are worse by 0.93-1.18 years.
- Pooled MAE, mean +- SD over 3 seeds (`metrics_summary.csv`): ElasticNet 3.42 +- 0.17, rgcn
  4.63 +- 0.56, rewired 4.67 +- 0.39, ER 4.68 +- 0.57, no edges 4.58 +- 0.49, shuffled 4.62 +-
  0.59. Median absolute error, bias and Pearson r per arm, and the per-study and subset tables:
  `results/gnn_pilot_lk_p7_rgcn/metrics_*.csv`.
- Rerun check (descriptive, seed 0 only): the seed-0 `rgcn` and `rgcn_typed_rewired` fits have
  the pilot's outer folds, rows and per-fold edge counts, and ElasticNet's seed-0 predictions are
  identical. The refits chose other epochs in all 5 folds. Pooled MAE, pilot vs now: rgcn 4.74 vs
  4.38, rewired 4.39 vs 4.51. Fold MAE changed by up to 2.97 years (rgcn, fold 1); prediction r
  0.985 and 0.972. On pooled MAE the pilot had rewired ahead and the refit has rgcn ahead. On the
  cohort-mean scale of the test, seed-0 d vs rewired is +0.10 with the pilot fits and +0.64 with
  the refits. A review of the code between the pilot (07b7ec9) and b8ef358 found no change on the
  rgcn path: on the CPU both versions give the same initial weights and outputs, and the batch
  order, graphs and evaluation batch are the same. So the likely cause is GPU nondeterminism
  (section 3); no same-code rerun isolated it.
- For the write-up (the scope above): the test cannot tell whether the typed graph helps. It shows
  no benefit, and with 3 seeds it has low power (section 6); it does not show "no effect" either.
  RGCN trails the same-run ElasticNet by about 1 year (cohort-mean MAE). One same-seed refit
  moved the seed-0 d vs rewired by 0.55 years, more than the +-0.3 margin, so 3 seeds are few for
  this model.
- Files in `results/`: `paired_controls_cohort_lk_p7_rgcn.csv` (primary),
  `paired_controls_lk_p7_rgcn.csv` (per fold) and `paired_controls_cohort_lk_p7_rgcn_s12.csv`
  (seeds 1-2). Figures in `figures/`: `fig_graph_controls_cohort_lk_p7_rgcn.png`,
  `fig_graph_controls_lk_p7_rgcn.png`, `fig_graph_controls_cohort_lk_p7_rgcn_s12.png` and
  `fig_gnn_pilot_lk_p7_rgcn.png`.
- Verification: workflow wf_e2ebd426-cb5 (5 agents: recomputation, integrity, protocol and
  wording, figures, skeptic). Every number matched an independent recomputation from the
  predictions (largest gap 9e-16). The skeptic could not change the reading (also not with 43 df
  instead of 14). Its wording findings are applied above. Its figure findings led to the
  `analyze_controls.py` figure changes (scope line and reading above the panels; Holm p per
  control; legend below the panels; "sensitivity" on the subset marker; the secondary arm grey in
  both panels; per-fold title names (seed, fold) units). Not yet changed, because `train_gnn.py`
  stays as it is while the sweep runs: the "random ER" label (should be "Erdos-Renyi"), and the
  overlapping labels and empty right half of `fig_gnn_pilot_lk_p7_rgcn.png`.

## Open questions
- Leonardo: send the TA question (who sends it, and where: Ed, office hours or email).

## Next steps
- The sweep: analyze each cell and run `summarize_sweep.py`, verify, and record the result here.
- After the sweep: the `train_gnn.py` figure fixes listed under Results (verification).
- Show Leonardo the sweep design (00:33 entry) and the RGCN result.
