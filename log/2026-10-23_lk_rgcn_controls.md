# 2026-10-23 lk: decisions, RGCN controls and a GCN graph sweep (P7)

- Author: Taehwan (Leonardo) Kim (lk)
- Agent: Claude Code, Opus 5.5
- Branch: main (Leonardo commits to main directly)
- Commits: see `git log` for this file
- Time: 2026-10-23 23:23 PDT to (open) (from `date`)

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

## Runs
- results/gnn_pilot_lk_p7_rgcn: commit b8ef358, `src/train_gnn.py --protocols lso --seeds 0 1 2
  --models enet rgcn rgcn_typed_rewired rgcn_typed_er rgcn_typed_empty rgcn_typed_shuffled
  --gpu-mem-fraction 0.62 --out-tag _lk_p7_rgcn` (queue `run_p7_rgcn.sh` in the session
  scratchpad), run by lk's agent on Leonardo's GPU (RTX 5070 Ti), started 2026-10-23 23:54 PDT.
  Running.
- Queued after it: the sweep (`run_p7_sweep.sh`, three runs `_lk_p7_sweep_t045_k03`,
  `_lk_p7_sweep_t080_k10`, `_lk_p7_sweep_t045_k30`).

## Results
- (pending)

## Open questions
- Leonardo: send the TA question (who sends it, and where: Ed, office hours or email).

## Next steps
- Run P7 RGCN, analyze it as the protocol says, verify, and record the result here.
- Then the sweep, analyzed per cell and with `summarize_sweep.py`, and verified.
- Show Leonardo the sweep design (00:33 entry).
