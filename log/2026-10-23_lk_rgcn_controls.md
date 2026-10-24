# 2026-10-23 lk: decisions, RGCN controls (P7)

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

## Runs
- (pending) results/gnn_pilot_lk_p7_rgcn

## Results
- (pending)

## Open questions
- Leonardo: send the TA question (who sends it, and where: Ed, office hours or email).

## Next steps
- Run P7 RGCN, analyze it as the protocol says, verify, and record the result here.
- A graph-construction sweep for the GCN (threshold x degree cap), with its own protocol entry
  before it runs.
