# 2026-10-25 zr: results index

- Author: Zhiyun Ren (zr)
- Agent: Codex, GPT-6
- Branch: zr (user-requested branch name)
- Source commit: 63840b45eb0d0d725a2d26f135b8d9fecb7c379b
- Time: 2026-10-25 10:53:37-11:07:11 -07:00 (standalone Get-Date commands; end marks completed generation and verification)
- Working repository: E:\OneDrive\!美国工作生活\!Stanford\2026-2027 Stanford 课程\2026-09~12 CS224W Machine Learning with Graphs\Project\CS224W-Epi-Clock
- Runtime: existing global Python 3.15.1 at E:\Program Files\Python315\python.exe; standard library only.

## What changed
- results/INDEX_zr.md: one row for every result directory, with P-step or pilot/support role, generator, scope and sourced numerical headlines where appropriate.
- results/index_audit_zr/catalog_zr.json: complete entry metadata, exact CSV record/field citations, and SHA-256 hashes of consumed sources.
- results/index_audit_zr/verification_zr.json: coverage, link, source and citation checks.
- src/build_results_index_zr.py: reproducible aggregate-only catalog builder; --check validates an existing snapshot without writing; ordinary builds refuse existing outputs.
- tests/test_results_index_zr.py: ten standard-library validation tests.
- This session log.
- All six new files have zr in their path or filename. No new clone or worktree was created.

## Scope and reading rules
- The index is navigation, not a ranking or a new experiment.
- Separates P1/P2/P7 from exploratory pilots, final-fit artifacts and within-study reproductions.
- Reports run-level headline MAE on the pooled-sample scale, explicitly mean/SD over the configured seeds when available; primary cohort-mean graph decisions remain governed by protocol_p1.md sections 4, 6 and 8.
- P3/P4/P5 headlines come only from permitted analysis/metrics.csv tables, with one run per arm/fold; their paired.csv files remain the source for fixed-rule comparisons.
- P6 ElasticNet, outer-train refit ElasticNet, earlier Kaggle baselines and ComputAgeBench ElasticNet versions are distinguished.
- Earlier Kaggle CV scope names model-specific split seeds (ElasticNet differs from LightGBM).
- Nested tuning headlines include the per-fold validation-tuned model and baseline; the global mean-validation best_fixed reference is omitted rather than described as nested.
- Benchmark headlines are healthy-control pooled MAE, mean/SD over available fit seeds, not LSO or AA success scores.
- Typed RGCN relations and prior-knowledge graphs are named so a generic config threshold is not mistaken for every relation's definition.
- Supporting-table record counts are not presented as predictive MAE or participant counts.
- The zr onboarding smoke is indexed without copying any smoke MAE.
- No settings, models or extra seeds were chosen from the indexed metrics.

## Safe inventory
- Ran ripgrep from the repo root with exclusions after positive globs.
- Non-third-party inventory excluded results/third_party entirely.
- Third-party inventory admitted only summary_*.json, stalled_*.json and CSVs in the three permitted LSO analysis/ folders; all .log files and the closed train/history patterns were excluded.
- Git directory-only tree queries covered result folders with no permitted readable artifacts, such as third_party/file_orders; files in that folder were not opened or listed.
- No raw predictions, weights, closed files, watcher/queue logs or shared Drive data were loaded.
- Source loading has a second independent path guard before opening an allowed aggregate CSV or config JSON.

## Commands
- Generate:
  & 'E:\Program Files\Python315\python.exe' -B src/build_results_index_zr.py
- Verify without writing:
  & 'E:\Program Files\Python315\python.exe' -B src/build_results_index_zr.py --check
- Focused tests:
  & 'E:\Program Files\Python315\python.exe' -B -m unittest discover -s tests -p test_results_index_zr.py -q
- Independent folder coverage:
  git ls-tree -r -d --name-only HEAD -- results
- Development corrections affected only these new task files: validate planned audit links before initial creation; clarify seed, tuning and graph scopes. No existing result was regenerated or overwritten.
- No package installation, training, third-party execution or data download.

## Checks
- 60 indexed directories: all 59 tracked result directories plus the new index_audit_zr support directory; each appears once.
- 19 root-level CSV analysis tables listed separately.
- 270 numeric/text/count CSV citations checked against their raw record/field; 103 consumed source files hashed.
- Every generated Markdown link resolves; index matches its audited rendering.
- Ten focused tests passed; final run 0.333 seconds.
- Tests cover closed-file denial before I/O, permitted aggregates, raw-value formatting, nonfinite rejection, independent Git-tree coverage, smoke-value omission, unknown-folder failure, tampered citations and overwrite protection.
- git diff --check passed before staging; final staged whitespace/naming/size checks follow.

## Existing working-tree state
- Five files were already flagged modified at task start and were not written or staged:
  figures/captions_subsets_zr.md;
  results/gnn_pilot_zr_smoke/config.json;
  results/gnn_pilot_zr_smoke/folds.csv;
  results/subsets_zr/manifest_zr.json;
  results/subsets_zr/verification_zr.json.
- The initial staging area was empty. Stage only the six new task files by name.
- No reset, checkout, merge, repair, remote push or unrelated commit was performed.

## Results
- Catalog completed with linked provenance and explicit metric scopes; no new experimental result or inferential claim.

## Open questions
- The folder-specific solver profile and restricted within-study/file-order artifacts have no permitted aggregate CSV headline; the index states that limitation instead of opening them.
- The index is a snapshot; future result folders require an updated explicitly classified catalog.
- No team chat message was sent by the agent.

## Next steps
- Review results/INDEX_zr.md with the team.
- Ask the user before pushing branch zr or opening a PR through a remote push.

## Protocol notes
- No closed file or per-epoch test metric file was opened, searched or listed.
- No protocol or result-reading rule changed.
