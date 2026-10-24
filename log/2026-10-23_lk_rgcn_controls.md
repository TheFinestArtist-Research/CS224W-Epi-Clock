# 2026-10-23 lk: decisions, RGCN controls and a GCN graph sweep (P7)

- Author: Taehwan (Leonardo) Kim (lk)
- Agent: Claude Code, Opus 5.5
- Branch: main (Leonardo commits to main directly)
- Commits: see `git log` for this file
- Time: 2026-10-23 23:23 PDT to (open; last update 2026-10-24 12:08) (from `date`)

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
- After sweep cells 1-2, `src/analyze_controls.py` figures only (no number changes): the graph
  (threshold and partners per CpG, from `config.json`) in the scope lines, each control's 90% CI
  and whether it is inside the margin, the sensitivity reading above the cohort panels, the
  per-fold title says it is not the primary test, and its unit counts sit outside the axes. One
  new test. Protocol section 8, 06:46 entry.
- After the sweep (figures and labels only; no number changes): `src/train_gnn.py` labels the ER
  control "Erdos-Renyi" (was "random ER"); its pilot figure names the run and graph, says that
  the bars are pooled MAE (mean and SD over seeds; descriptive), has one centered bar per model
  and no empty panel when only LSO ran, and wraps long labels; `graph_desc` gives the graph line
  for both scripts. The `--eval-batch` help now says it also changes float rounding.
  `src/summarize_sweep.py`: the sweep figure shows each cell's graph, size, reading and GCN vs
  ElasticNet, each control's Holm p and 90% CI with inside/not inside the margin, a legend, and
  the scope and "no correction across cells" in its title, with the no-edge panel first; the CSV
  gets a `reading_subset` column. The control figures' axis label says "> 0: the real graph has
  the lower error" (was "real graph helps"). Protocol section 8, 12:08 entry. After a final
  recheck: labels with settings wrap without breaking words, the pilot figure names a graph only
  when a model uses one and says "1 seed, no SD" for one seed, Holm p near 0.05 gets 3 digits,
  and the sweep figure gives the mean isolated count with one decimal. `tests/test_run_guards.py`
  checks `reading_subset` and draws the sweep figure.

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
- After the second figure change of `analyze_controls.py` (sweep cells 1-2): the same pytest
  subset with CUDA hidden: 281 passed, 42 deselected (with the new test). The four cell 1-2 CSVs
  are byte-identical before and after.
- After the figure changes at the end of the sweep: the same pytest subset with CUDA hidden: 281
  passed, 42 deselected. All nine RGCN and sweep control CSVs are byte-identical before and after
  re-rendering; `sweep_lk_p7_sweep.csv` gains the `reading_subset` column and its other columns
  are unchanged. Re-rendered: the control and pilot figures of the RGCN run and of the three
  sweep cells, and the sweep figure.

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
  when Leonardo said to go on. Details in protocol section 8, 03:41 entry. Cell (0.45, 3) ended
  at 04:24:15 and cell (0.8, 10) at 06:21:28 (117.1 min, one try); cell (0.45, 30) ran from
  06:21:29 to 11:44:10 (322.6 min, one try).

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
  both panels; per-fold title names (seed, fold) units). Deferred until the sweep ended (done
  after it; see What changed): the "random ER" label (now "Erdos-Renyi"), and the overlapping
  labels and empty right half of `fig_gnn_pilot_lk_p7_rgcn.png`.

P7 GCN graph-construction sweep, cells 1-2 of 3 (recorded at 06:46 while cell 3 ran; cell 3 and
the sweep reading follow below).
Protocol section 8, 00:33 entry (the agent's design, not yet shown to Leonardo) and 06:46 entry.
A cell (T, K) is the co-methylation graph with |r| >= T on inner-train rows, where each CpG keeps
at most its K strongest partners before the graph is made undirected, so degrees can exceed K.
Scope of each cell: one GCN at P1's settings (hidden 32, 2 layers), the ComputAgeBench training
set (7,418 samples, 44 cohorts), LSO, seeds 0-9, 5 outer folds (50 (seed, fold) units). Seeds:
10, not the 3 that section 6 gives other GNNs; the 00:33 entry chose this before any run,
because with 3 seeds a cell almost never reaches the equivalence reading. Leonardo has not seen
it yet. Primary scale: cohort-mean MAE (section 4); d = MAE(control) - MAE(gcn), so d > 0 means
the real graph has the lower error; t with 43 df (42 without GSE147740). Holm within each cell;
no correction across cells.

- Runs:
  - (0.45, 3), `results/gnn_pilot_lk_p7_sweep_t045_k03`: three tries (03:41 entry). Try 1
    (queue from c2a5f33) fitted 13 units from 02:30 to 02:59, when Leonardo asked to pause. The
    old queue's retry fitted 14 more units from 03:09 to about 03:40, during the pause. The new
    queue (f611d9c, started 03:39 after he said to go on) fitted the last 23 with `--resume` and
    ended at 04:24:15. All tries ran the same training code: from c2a5f33 to f611d9c only
    `analyze_controls.py` changed, and `train_gnn.py` does not import it.
  - (0.8, 10), `results/gnn_pilot_lk_p7_sweep_t080_k10`: one try in the same queue, 04:24:16 to
    06:21:28 (117.1 min). `src/` had no commit after f611d9c and was clean.
  - Both cells: 50 units x 5 models, no duplicate rows, all predictions finite. Every fold MAE in
    `folds.csv` equals the one recomputed from the predictions, and each unit's 5 arms come from
    one fit pass. The real and rewired graphs have the same edge count in every unit. Every GCN
    arm chose an epoch of 13 or later.
- Seen before: P1, and the seed-0 graph sizes of the 00:33 graph pass. The `gcn_empty` and `enet`
  arms do not use the graph. Their predictions are bitwise identical in the two cells and equal
  P1's to 1.4e-14, with the same chosen epochs, so their results were known from P1. The no-edge
  control is thus one fixed set of fits in P1 and in every cell, and its d changes between cells
  only through the real-graph arm. (The 00:33 entry expected a match only "up to GPU
  nondeterminism".) The real, rewired and ER arms had not been run on these graphs.
- What was seen during the runs: the queue log prints each model's test MAE per unit and, at the
  end of a cell, the pooled MAE per arm. It was on screen at least twice: near 03:39 (the
  overwritten lines; they may have shown test MAEs of a few cell-1 units) and at 06:22, when the
  agent checked that cell 2 had ended (the last lines: seed 9 fold 4 and the pooled MAE table of
  cell 2). The agent's notes do not show whether the end of cell 1 (its pooled MAE table) was
  also on screen at about 04:25. The analyses were first read just after 04:25:17 (cell 1;
  cohort CSV written 04:25:44) and at or just after 06:22:53 (cell 2, when its cohort CSV was
  written). Neither stopped or changed the sweep; cell 3 started at 06:21:29, before the cell-2
  read.
- Graph sizes per unit (`folds.csv`; min-max over 50 units; 2,000 CpGs):
  - (0.45, 3): mean degree 5.4-5.7 (real, rewired) and 5.3-5.8 (ER); isolated CpGs 0-16 (real,
    rewired; mean 4.8) and 3-15 (ER; mean 8.1). About 31% of P1's edge count in every unit.
  - (0.8, 10): mean degree 2.9-15.5 (real, rewired) and 2.9-15.6 (ER). Isolated CpGs: 264-1,288
    (13-64%; mean 729) in the real and rewired graphs, which have the same count in every unit,
    and 0-104 (at most 5.2%; mean 9.7) in the ER graph. The graph has 17-84% of P1's edge count
    (median 55%), so in some units it is close to P1's graph. The 00:33 entry used seed 0 only
    (mean degree 6.7-10.6, 635-969 isolated, overlap 0.37-0.59); over 50 units the spread is
    wider. As that entry says, real vs ER here mostly compares a graph where many CpGs have no
    neighbors with one where almost every CpG has neighbors.
- Cell (0.45, 3), sparse. **Reading: inconclusive**, so the sweep cannot tell for this graph.
  All cohorts:
  - vs rewired: d = +0.01 (95% CI -0.34 to +0.35; 90% CI -0.28 to +0.295; Holm p = 1.0);
  - vs Erdos-Renyi: d = -0.15 (95% CI -0.47 to +0.18; 90% CI -0.42 to +0.13; Holm p = 1.0);
  - vs no edges: d = -0.11 (95% CI -0.45 to +0.24; 90% CI -0.39 to +0.18; Holm p = 1.0).
  - No control has Holm p < 0.05. The ER and no-edge 90% CIs reach -0.42 and -0.39, so "no
    useful graph effect" does not hold. The rewired CI is inside +-0.3, but only just (+0.295).
  - Without GSE147740 (sensitivity; it does not change the reading): also inconclusive. d =
    -0.02 vs rewired, -0.19 vs ER (Holm p = 0.75) and -0.12 vs no edges.
  - One unit causes most of the negative ER and no-edge d. In seed 6 fold 2 (11 cohorts, 1,284
    samples) the real-graph GCN has a test MAE of 10.60 at a normal validation MAE (2.74); the
    rewired, ER and no-edge arms have 4.82, 4.63 and 5.83. Without that unit's 11 (seed, cohort)
    cells, d is -0.03 vs ER and -0.01 vs no edges; without all of seed 6 it is +0.18, +0.02 and
    +0.05 (cohort-mean d; descriptive). The reading stays inconclusive when any one seed or any
    one cohort is left out.
  - Also reported, not used to decide (rewired, ER, no edges; all cohorts): cohorts where gcn has
    the lower error 21, 16 and 19 of 44; sign-flip p over units 0.96, 0.43 and 0.57; Wilcoxon p
    0.70, 0.010 and 0.25; bootstrap 95% CI over cohorts -0.18 to +0.22, -0.29 to +0.01 and
    -0.27 to +0.06. The Wilcoxon test and the bootstrap treat cohorts as independent, so they
    are anti-conservative (section 4). The ER Wilcoxon p is below 0.05 in the direction of the
    ER graph having the lower error. It comes from the 11 cohorts that the seed 6 fold 2 fit
    moves together: the same statistic with whole (seed, fold) units flipped gives p = 0.21.
    Without GSE147740 the ER Wilcoxon p is 0.003 and the bootstrap CI -0.32 to -0.06, with the
    same cause.
  - Sample-weighted mean d (all cohorts): +0.32 (rewired), +0.11 (ER), +0.08 (no edges).
  - Per fold (50 units; mean of fold MAEs; a rough guide): d = +0.31 vs rewired (95% t CI -0.09
    to +0.71; gcn better in 35 of 50), +0.09 vs ER (-0.33 to +0.52; 25 of 50), +0.05 vs no
    edges (-0.36 to +0.45; 28 of 50).
  - The per-fold and sample-weighted scales give large cohorts more weight. The real graph's
    advantage over rewired sits in large cohorts (seed-averaged cohort d: GSE147740, 1,024
    samples, +1.36; GSE196696, 570 samples, +0.98), while many small cohorts favor rewired. On
    the primary cohort-mean scale the difference is +0.01, and without GSE147740 the
    sample-weighted d is +0.15. These scales do not decide.
  - GCN vs ElasticNet (descriptive; the same-run ElasticNet, the same fits as P1's; cohort-mean
    MAE, all cohorts): worse by 1.07 years (95% CI 0.75 to 1.39). gcn has the lower error in 4 of 44
    cohorts, and in 1 of 50 units per fold.
  - Pooled MAE, mean +- SD over 10 seeds: ElasticNet 3.35 +- 0.12, gcn 4.50 +- 0.44, rewired
    4.82 +- 0.60, ER 4.61 +- 0.39, no edges 4.58 +- 0.71.
- Cell (0.8, 10), strong correlations only. **Reading: no useful graph effect** (for this graph
  only, in the scope above). All cohorts:
  - vs rewired: d = -0.03 (95% CI -0.28 to +0.21; 90% CI -0.24 to +0.17; Holm p = 1.0);
  - vs Erdos-Renyi: d = -0.01 (95% CI -0.26 to +0.24; 90% CI -0.22 to +0.20; Holm p = 1.0);
  - vs no edges: d = -0.10 (95% CI -0.34 to +0.14; 90% CI -0.2995 to +0.10; Holm p = 1.0).
  - All three 90% CIs are inside +-0.3 years, so by the section 4 rule the cell reads "no useful
    graph effect". The no-edge bound passes by only 0.0005 years. That is far less than the
    GCN's rerun noise (section 3), so a rerun of the same code could read "inconclusive". We
    report the run as it is and do not rerun (section 3).
  - How fragile (descriptive, not part of the rule): leaving out one cohort gives "inconclusive"
    in 26 of 44 cases, and leaving out one seed in 6 of 10, each time through the no-edge bound.
    The mean d vs no edges stays between -0.12 and -0.06 in the cohort leave-outs. The two-way
    SE is smaller than the SE clustered on (seed, fold) units alone (no edges 0.118 vs 0.138);
    with unit-only clustering the no-edge 90% CI would be -0.33 to +0.13.
  - Without GSE147740 (sensitivity; it does not change the reading): inconclusive, because the
    no-edge 90% CI is -0.302 to +0.10 (0.002 outside). d = -0.02 vs rewired and -0.04 vs ER.
  - Also reported, not used to decide (rewired, ER, no edges; all cohorts): cohorts where gcn has
    the lower error 18, 19 and 17 of 44; sign-flip p over units 0.84, 0.94 and 0.47; Wilcoxon p
    0.29, 0.62 and 0.10; bootstrap 95% CI over cohorts -0.19 to +0.13, -0.15 to +0.13 and -0.22
    to +0.01.
  - Sample-weighted mean d (all cohorts): -0.18 (rewired), +0.10 (ER), -0.05 (no edges).
  - Per fold (50 units; mean of fold MAEs; a rough guide): d = -0.18 vs rewired (95% t CI -0.44
    to +0.09; gcn better in 20 of 50), +0.09 vs ER (-0.20 to +0.38; 21 of 50), -0.06 vs no edges
    (-0.43 to +0.31; 24 of 50).
  - GCN vs ElasticNet (descriptive; the same-run ElasticNet, the same fits as P1's; cohort-mean
    MAE, all cohorts): worse by 1.07 years (95% CI 0.76 to 1.38). gcn has the lower error in 4 of 44
    cohorts, and in 1 of 50 units per fold.
  - Pooled MAE, mean +- SD over 10 seeds: ElasticNet 3.35 +- 0.12, gcn 4.62 +- 0.52, rewired
    4.45 +- 0.27, ER 4.73 +- 0.45, no edges 4.58 +- 0.71.
- Both cells: median absolute error, bias and Pearson r per arm, and the per-study and subset
  tables are in `results/gnn_pilot_lk_p7_sweep_{t045_k03,t080_k10}/metrics_*.csv` (section 5).
- Interim at 06:46, 2 of 3 cells (kept as written; the sweep reading below replaces it; a
  partial grid; the sweep is read when cell 3 is done, with `summarize_sweep.py`):
  - The (0.8, 10) cell reads "no useful graph effect", by 0.0005 years on the no-edge bound.
    For the (0.45, 3) graph the sweep cannot tell (inconclusive; CIs above).
  - Because one cell is inconclusive, the 00:33 condition for "P1's reading holds over these
    graphs" can no longer be met, whatever cell 3 gives.
  - No control has Holm p < 0.05 in either cell: 0 of 6 control tests in 2 cells (Holm within
    each cell, no correction across cells; all cohorts; the smallest unadjusted p is 0.37, and
    0.25 without GSE147740).
  - In both cells the GCN trails the same-run ElasticNet by 1.07 years (cohort-mean MAE, all
    cohorts, 10 seeds; P1: 1.00).
- Files in `results/`: `paired_controls_cohort_lk_p7_sweep_t045_k03.csv` and
  `..._t080_k10.csv` (primary), `paired_controls_lk_p7_sweep_t045_k03.csv` and `..._t080_k10.csv`
  (per fold). Figures in `figures/`: `fig_graph_controls_cohort_lk_p7_sweep_*.png`,
  `fig_graph_controls_lk_p7_sweep_*.png` and `fig_gnn_pilot_lk_p7_sweep_*.png`.
- Verification: workflow wf_250d65fb-bf1 (5 agents: recomputation, integrity, protocol and
  wording, figures, skeptic). Every cohort-level and per-fold number matched an independent
  recomputation from the predictions (largest gap 9e-16); the figures it checked, drawn before
  the figure change, redraw pixel-identical from the CSVs. No agent could change a reading. Fixed
  after it: one per-fold number (+0.10 vs ER, rounded twice; now +0.09), the missing bootstrap
  CIs, the disclosures above (no-edge and ElasticNet arms seen before, the queue log, the pause
  tries), the fragility of cell 2 and the seed 6 fold 2 fit (the agent checked the leave-one-out
  counts and the unit-flip p with its own script). The `analyze_controls.py` figures now name
  the graph, give each control's 90% CI and whether it is inside the margin, show the
  sensitivity reading, mark the per-fold figure as not the primary test and put its unit counts
  outside the axes; the CSVs are byte-identical. Deferred until the sweep ended (`train_gnn.py`;
  done after it, see the next block): `fig_gnn_pilot_*` did not name the run or say what its bars
  are (pooled MAE, SD over seeds), its bars sat left of their labels, and the "random ER" label.
  A one-agent recheck of this text (wf_01d6ae20-1a2) found no wrong number, checked the new
  figure labels against the CSVs, and led to the wording fixes now applied.

P7 GCN graph-construction sweep, cell 3 and the sweep reading (recorded 2026-10-24 12:08; protocol
section 8, 12:08 entry). Same scope, scale and conventions as the cells 1-2 block above.

- Run: (0.45, 30), `results/gnn_pilot_lk_p7_sweep_t045_k30`, one try in the queue started at
  03:39 (f611d9c), 06:21:29 to 11:44:10 (322.6 min), eval batch 128 as the 00:33 entry fixes. One
  process and no `--resume`. During the run, `train_gnn.py` and every module it imports were as
  in c2a5f33 (`train_gnn.py` changed after it; see What changed). The only `src/` commit during
  the run (ed24de5, 07:03) changed figure code in `analyze_controls.py`, which `train_gnn.py`
  does not import. 50 units x 5 models, no duplicate rows, all predictions finite, every fold MAE
  in `folds.csv` equal to the one recomputed from the predictions, real and rewired graphs with
  the same edge count in every unit, every GCN arm chose an epoch of 11 or later.
- What was seen: by the agent's session record, it found the end of cell 3 with a grep of the
  queue log for the try and DONE lines, so the pooled MAE table printed just above DONE was not
  on screen. Its notes say only that it read the try and DONE lines.
  No cell-3 MAE existed before about 06:29, so the 06:22 look at the end of cell 2 could not show
  one. Completeness checks without MAEs at 11:44:30; the analyses were first read at or just after
  11:44:43, when the cohort CSV was written. The sweep had ended at 11:44:10. File times cannot
  show reads.
- Seen before: P1; cells 1-2 (read while cell 3 was queued or running; its settings were fixed at
  00:33); the seed-0 graph sizes of the 00:33 pass. The `enet` predictions are bitwise identical
  to cells 1-2's and equal P1's to 1.4e-14. The `gcn_empty` arm chose the same epoch as in cells
  1-2 and P1 in all 50 units; its predictions differ from theirs by at most 1.0e-5 years (447 of
  74,180 differ from cells 1-2's) and its validation MAEs by at most 3e-8. The eval batch enters
  validation as well as prediction, so it changes float rounding, not only memory; here it
  changed no chosen epoch.
- Graph sizes (`folds.csv`; min-max over 50 units; 2,000 CpGs): mean degree 48.2-54.2 (real,
  rewired; mean 50.3) and 48.0-53.9 (ER); isolated CpGs 0-16 (real, rewired; mean 4.8, the same
  count as P1's graph in every unit) and 0 (ER). 2.8-2.9 times P1's edge count in every unit. By
  construction P1's graph is a subgraph of this one (same |r| ranking, top 10 within top 30);
  edge lists are not saved, so this was checked by counts only.
- Cell (0.45, 30), dense. **Reading: inconclusive**, so the sweep cannot tell for this graph.
  All cohorts:
  - vs rewired: d = +0.32 (95% CI +0.08 to +0.57; 90% CI +0.12 to +0.53; Holm p = 0.029);
  - vs Erdos-Renyi: d = +0.31 (95% CI -0.03 to +0.64; 90% CI +0.02 to +0.59; Holm p = 0.15);
  - vs no edges: d = +0.04 (95% CI -0.20 to +0.28; 90% CI -0.16 to +0.24; Holm p = 0.73).
  - gcn has a lower cohort-mean MAE than its rewired control (Holm p = 0.029), but not all three
    controls have Holm p < 0.05, so "the graph helps" does not hold. The rewired and ER 90% CIs
    reach +0.53 and +0.59, so "no useful graph effect" does not hold. Only the no-edge control is
    inside +-0.3.
  - Without GSE147740 (sensitivity; it does not change the reading): also inconclusive. d =
    +0.32 vs rewired (Holm p = 0.036), +0.34 vs ER (Holm p = 0.083), +0.07 vs no edges (90% CI
    -0.13 to +0.27). In this subset the Wilcoxon p vs no edges is 0.029 (anti-conservative; the
    sign-flip p over units is 0.55).
  - Also reported, not used to decide (rewired, ER, no edges; all cohorts): cohorts where gcn has
    the lower error 37, 35 and 25 of 44; sign-flip p over units 0.014, 0.070 and 0.73; Wilcoxon p
    < 0.001, < 0.001 and 0.064; bootstrap 95% CI over cohorts +0.20 to +0.46, +0.08 to +0.49 and
    -0.15 to +0.21. The Wilcoxon test and the bootstrap treat cohorts as independent, so they are
    anti-conservative (section 4); vs ER they exclude 0 while the primary test does not.
  - How fragile the rewired result is (descriptive, not part of the rule): Holm p stays below
    0.05 in 43 of 44 cohort leave-outs (the other gives 0.051) and in 46 of 50 unit leave-outs,
    but only in 5 of 10 seed leave-outs (seed 7 out gives 0.17). Without the two units that add
    the most to d (s7 f3 and s6 f2; GSE147740 is their whole validation set) d is +0.21 with
    Holm p = 0.12. The reading stays inconclusive in every leave-out.
  - Cohort-mean MAE (all cohorts; descriptive): gcn 4.87, no edges 4.91, rewired 5.20, ER 5.18.
    The rewired and ER arms are 0.28 and 0.26 years above the no-edge arm (post hoc, same
    two-way SE: 95% CI +0.02 to +0.55 and -0.12 to +0.65; not a protocol test). So 0.28 of the
    +0.32 d vs rewired is the rewired arm's excess over no edges. Much of the ER excess comes from
    one unit (s2 f1: ER test MAE 12.24 at a normal validation MAE of 2.58).
  - Sample-weighted mean d (all cohorts): +0.37 (rewired), +0.14 (ER), -0.01 (no edges).
  - Per fold (50 units; mean of fold MAEs; a rough guide): d = +0.38 vs rewired (95% t CI -0.05
    to +0.81; gcn better in 30 of 50), +0.18 vs ER (-0.42 to +0.78; 33 of 50), -0.02 vs no edges
    (-0.47 to +0.42; 26 of 50).
  - GCN vs ElasticNet (descriptive; the same-run ElasticNet, the same fits as P1's; cohort-mean
    MAE, all cohorts): worse by 0.93 years (95% CI 0.62 to 1.23). gcn has the lower error in 2 of
    44 cohorts, and in 2 of 50 units per fold.
  - Pooled MAE, mean +- SD over 10 seeds: ElasticNet 3.35 +- 0.12, gcn 4.59 +- 0.58, rewired
    4.96 +- 0.62, ER 4.73 +- 0.67, no edges 4.58 +- 0.71. Median absolute error, bias, Pearson r
    and the per-study and subset tables: `results/gnn_pilot_lk_p7_sweep_t045_k30/metrics_*.csv`.
- The sweep (00:33 rule; `summarize_sweep.py`: `results/sweep_lk_p7_sweep.csv`,
  `figures/fig_sweep_lk_p7_sweep.png`; Holm within each cell, no correction across cells). The
  design is the agent's (00:33 entry; 10 seeds, not section 6's 3), and Leonardo has not seen it.
  - The 00:33 condition for "P1's reading holds over these graphs" is not met. The sweep cannot
    tell for the sparse (0.45, 3) and the dense (0.45, 30) graphs (inconclusive; CIs above). The
    (0.8, 10) graph reads "no useful graph effect", by 0.0005 years on the no-edge bound (and is
    inconclusive without GSE147740). This is not evidence against P1's reading, and it does not
    show that the graph matters for any of these graphs.
  - 0 of 3 cells read "the graph helps" or "the graph hurts". 1 of 9 control tests in 3 cells
    has Holm p < 0.05, uncorrected across cells (all cohorts; also 1 of 9 without GSE147740): in
    the dense cell gcn has a lower cohort-mean MAE than its rewired control (d = +0.32; Holm p =
    0.029; seed-sensitive, see above). By the 00:33 rule this is not a general graph effect. In
    the same cell gcn is within +-0.3 years of no edges (d = +0.04; 90% CI -0.16 to +0.24), and
    0.28 years of the +0.32 is the rewired arm's excess over no edges.
  - In all four graphs (with P1) gcn trails the same-run ElasticNet, the same fits in every
    cell, by 0.93-1.07 years (cohort-mean MAE, all cohorts, 10 seeds; every 95% CI excludes 0).
  - For the write-up (one GCN at P1's settings, hidden 32 and 2 layers; ComputAgeBench training
    set, LSO, 44 cohorts; 10 seeds; cohort-mean MAE; the agent's design, pending Leonardo's
    review): over four co-methylation graphs from one rule (|r| >= 0.45 with 3, 10 or 30
    partners per CpG, and |r| >= 0.8 with 10), no graph gave the GCN a clearly lower error than
    the same GCN with no edges (mean d -0.11 to +0.04 years; every 95% CI includes 0; every Holm
    p 0.73 or more). Against no edges alone, the real graph is within +-0.3 years for three of
    the four graphs (all but (0.45, 3)). Two graphs, P1's and (0.8, 10), read "no useful graph
    effect": the real graph is within +-0.3 years of all three controls ((0.8, 10) only just).
    For (0.45, 3) and (0.45, 30) the test cannot tell. The densest graph was not clearly better
    than no edges (d = +0.04; 90% CI -0.16 to +0.24). Its rewired and ER controls had higher
    errors than no edges, by 0.28 and 0.26 years (post hoc, not a protocol test; 95% CI +0.02 to
    +0.55 and -0.12 to +0.65, so the ER gap is not clear).
- Files in `results/`: `paired_controls_cohort_lk_p7_sweep_t045_k30.csv` (primary),
  `paired_controls_lk_p7_sweep_t045_k30.csv` (per fold) and `sweep_lk_p7_sweep.csv` (the sweep).
  Figures in `figures/`: `fig_graph_controls_cohort_lk_p7_sweep_t045_k30.png`,
  `fig_graph_controls_lk_p7_sweep_t045_k30.png`, `fig_gnn_pilot_lk_p7_sweep_t045_k30.png` and
  `fig_sweep_lk_p7_sweep.png`.
- Verification: workflow wf_d22b2fb5-78f (5 agents: recomputation, integrity, protocol and
  wording, figures, skeptic). Every cell-3 CSV value and every row of the sweep table matched an
  independent recomputation (largest gap 8.9e-16), and no agent could change a reading (the
  skeptic tried 104 leave-outs and a rewiring-artifact check: the rewired graphs keep the degree
  sequence exactly). Fixed after it: two numbers rounded twice (per-fold d vs no edges, -0.03 ->
  -0.02; bootstrap low end vs no edges, -0.16 -> -0.15), "ElasticNet equals P1's exactly" (it
  equals P1's to 1.4e-14), the write-up's "two of four graphs are equivalent to no graph" (three
  of four are within +-0.3 of no edges; two read "no useful graph effect"), the "does not hold"
  wording, the fragility and outlier notes, and the disclosures. The agent checked the
  leave-one-out counts and the post-hoc CIs with its own script. Code changed after the read
  (figures and labels only; see What changed).

## Open questions
- Leonardo: send the TA question (who sends it, and where: Ed, office hours or email).

## Next steps
- Show Leonardo the sweep design (00:33 entry; 10 seeds, not section 6's 3), the sweep's reading
  and the RGCN result; ask whether the design and the 10 seeds are OK.
- Optional later: `summarize_sweep.py` checks only some config keys (threshold, cap, seeds,
  protocols, models); the other settings were compared by hand (verification).
