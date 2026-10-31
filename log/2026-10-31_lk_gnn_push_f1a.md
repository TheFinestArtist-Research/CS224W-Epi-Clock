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
