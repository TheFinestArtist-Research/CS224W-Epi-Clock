# 2026-10-23 lk: move team work to GitHub

- Author: Taehwan (Leonardo) Kim (lk)
- Agent: Claude Code, Opus 5.5
- Branches: lk/team-setup, lk/test-metrics-folder, lk/final-review-fixes, lk/agent-archive-stays
  (all merged into main)
- Commits: see `git log 1ed3004..main`
- Time: 2026-10-22 to 2026-10-23 23:00 PDT (from `date`)

## What changed
- The repo is on GitHub: `TheFinestArtist-Research/CS224W-Epi-Clock` (private). `main` was pushed
  at `1ed3004`, the last commit made in the Drive folder.
- Leonardo's working copy is now `C:\Users\Leonardo\Documents\CS224W-Epi-Clock`. The Drive folder
  `Projects/Agent` is an archive; nobody works there.
- Two places only: code and small results in git; data and checkpoints in the shared Drive folder
  `Projects/Data`, and the team Google Docs in `Projects`.
- Code: `src/config.py` reads the data folder from `CS224W_DATA` (absolute path; quotes are
  stripped) and has `default_device()` (CUDA if available, else CPU; never MPS;
  `CS224W_REQUIRE_CUDA=1` makes it an error). `train_gnn.py`, `baseline_elasticnet.py`,
  `sample_quantiles.py`, `enet_gpu.py` use it. `check_env.py` warns on CPU instead of failing.
- Guards: `train_gnn.py` stops before overwriting an earlier run's outputs (`--overwrite`; a
  stopped run continues with `--resume`). `baseline_elasticnet.py` writes
  `results/splits/outer_folds.csv` only when it is missing and otherwise checks its folds
  against it. The two download scripts stop if `CS224W_DATA` is unset and `../Data` does not
  exist.
- Tests: `pytest.ini` and `tests/conftest.py` add the markers `thirdparty`, `needs_data`, `gpu`.
  New `tests/test_device_and_guards.py`.
- CI: `.github/workflows/tests.yml` runs the CPU test subset on every push and PR; on PRs a guard
  job blocks changes to the six hashed third-party modules, changes or deletions of existing
  train logs, and files over 10 MB.
- Agent rules: `AGENTS.md` (team rules, tracked) and `CLAUDE.md` (imports it). Personal settings
  go in a gitignored `CLAUDE.local.md`. `LOG.md` is frozen; new logs go in `log/`.
- Test blindness: `.ignore`, `.gitattributes` (`-diff`) and `.claude/settings.json` deny rules
  for `train_log_*.csv`, `history_*.json`, `q_*.log`. These hide the files only from plain
  searches; `AGENTS.md` says how to exclude them in every search.
- The 21 `results/gnn_final*/models_s*.pt` files (under 6 MB each) are now tracked, because
  `src/explain.py` loads them.
- `requirements.txt` no longer pins torch (install it per platform first); new
  `requirements-dev.txt` (notebooks) and `requirements-colab.txt`.

## Data folder (Drive, not git)
- `Data/checkpoints/`: 59 checkpoint files (4.1 GiB) of the third-party runs, each the epoch
  with the lowest validation MAE (weights only), with `README.md` and `manifest.csv` (sha256).
  35 are the P3-P5 LSO runs; the rest are smoke, diagnostic and within-study runs.
- Six `cv_fold2_best_model.pth` files were copied first and then removed again: the
  graphage-seq code saves that file only while test MAE < 5.5, so it was picked with test data.
- Not shared, still on Leonardo's machine: resume files (`ours_last.pth`,
  `cv_fold*_checkpoint.pth`, which store the per-epoch history including test MAE),
  checkpoints picked with test data, run logs and learning-curve images (about 13.5 GiB).
- `Data/results_extra/gnn_pilot_tune_{mlp,gcn}/predictions.csv.gz` (16 MiB): read by
  `select_configs.py` and `clock_consistency.py`; copy into `results/` to use them.
- `Data/README.md` describes every folder, what each role needs, and what is team-internal.
- `CS224W_DATA` is set as a user environment variable on Leonardo's machine.

## Checks
- Without torch: all changed Python files compile; `config` resolves the data folder with the
  variable set, quoted, blank and relative; both download scripts print help under `python -I`
  and stop when the data folder is missing. pytest: 38 passed; 13 test files could not be
  collected because torch does not import (below).
- Two review workflows checked the changes (code, CI, docs, personal items in tracked files).
- Not yet run: every test that imports torch, `check_env.py`, and the GitHub Actions run.

## Problems
- **Windows Smart App Control blocks PyTorch** since 2026-10-23 14:00 PDT (`torch\lib\shm.dll`,
  WinError 4551; 146 blocks in the Code Integrity log). Nothing that imports torch runs on
  Leonardo's machine until he turns Smart App Control off or moves Python work to WSL2.
- An agent ran `python -I src/download_external.py --help` while testing. The script had no
  argument parser then, so it downloaded the external files (about 265 MB) into a new folder
  `C:\Users\Leonardo\Documents\Data`. Nothing in the repo or the shared Data folder changed. The
  folder was deleted, and the script now parses `--help` and stops when the data folder is missing.

## Open questions
- Smart App Control: turn it off, or use WSL2 (Leonardo).
- Where to keep the files with per-epoch test metrics (a Drive folder outside `Projects`, not
  shared, was proposed).
- Merge `lk/team-setup` into `main` after the torch tests pass, then invite Anna and Zhiyun.
- Leonardo's personal Codex rules (the old untracked `AGENTS.md`) are backed up in the session
  scratchpad; they could go to `~/.codex/AGENTS.md`.

## Next steps
- Run the full test suite once torch imports again, then merge.
- Archive the Drive `Projects/Agent` folder.

## Continued (2026-10-23 16:25-16:40 PDT): files with per-epoch test metrics
- This replaces the "Not shared, still on Leonardo's machine" bullet and answers the open question
  about where to keep these files.
- Leonardo chose to keep these files in the shared Drive folder, clearly marked, instead of a
  non-shared folder. Reason: the same per-epoch test MAE is already in git
  (`results/third_party/**/train_log_*.csv`), so a non-shared folder would not hide it. The
  protection is the rule plus the search guards (repo only; the Drive folder has only the rule and
  its README).
- New Drive folder `Data/runs_with_test_metrics/` (44 runs, 2,522 files, about 10.1 GiB): the run
  folders of the 35 P3-P5 LSO runs and the 9 within-study / authors' release runs, without the
  validation-chosen weights (in `Data/checkpoints/`). Smoke and diagnostic runs and the failed run
  `graphage_lso_f0_real_failed_rng_2026-10-15` were not kept (temporary). Its `README.md` says
  "do not open yet", why, what to use instead and what to do after an accidental look. The file
  list with sha256 (`third_party_runs/manifest.csv`) is inside the closed part, because file names
  can give test information away (some files are saved only while test MAE is low).
- Copy check: every file in the list exists with the right size; 12 random files match their
  sha256.
- `AGENTS.md` (test blindness, folder map, how to skip the folder in searches), `README.md`,
  `Data/README.md` and `Data/checkpoints/README.md` now name this folder. The rule is "Test
  blindness" in `AGENTS.md` (`protocol_p1.md` section 7 forbids choices made by looking at test
  folds). Leonardo lifts it for P3-P5 when every decision on those test folds is made (about
  early December).
- Smart App Control: Leonardo turned it off. torch imports again; `check_env.py --require-cuda`
  passes on the RTX 5070 Ti; the full test suite passes on Leonardo's machine (289 passed, 0
  skipped).

## Protocol notes
- 2026-10-23 about 16:30 PDT: the first version of the folder's `manifest.csv` was outside the
  closed part and listed the checkpoints that the authors' code saves only while test MAE < 5.5.
  So it showed, for each run, whether its test MAE ever went under 5.5. A review agent read those
  file names (names only, no numbers), and the copy script wrote them. No one used them for any
  decision. The list was moved inside the closed part. Entry added to `protocol_p1.md` section 8.

## Continued (2026-10-23 16:40-20:33 PDT): final review before inviting teammates
- Commits so far on main: 923eeb2, 74d370c, ccc59cf, dbc84ad (setup), a157038 (closed folder docs).
  These went to main directly as a one-time bootstrap. The two commits of this section's
  branch `lk/final-review-fixes` went to main the same way (fast-forward), before any teammate
  was invited. From now on everything goes through PRs.
- Smart App Control is off; the full suite then passed (289 tests at that point), and CI passed
  for every push.
- A 7-agent review (fresh clone as a teammate, rules and leakage, privacy and licensing, Drive
  layout, completeness, then a draft and a dry run of the teammate message and agent prompt) found
  no BLOCKER. Fixed after it:
  - `.ignore` patterns now start with `**/`, so a search started inside `results/` no longer
    reaches the train logs (it did before). More deny rules in `.claude/settings.json`.
    `AGENTS.md` and `CLAUDE.md` list what still gets past the guards (Glob tool, `git grep -a`,
    `git show`, github.com) and give full Drive search commands. `Data/runs_with_test_metrics/`
    has its own `.ignore`.
  - Test-blindness scope written down: it covers the P3-P5 LSO folds; the within-study
    reproduction files are open but never used for LSO decisions.
  - `Data/checkpoints/`: smoke, diagnostic and failed-run weights and the three empty
    `checkpoint/` folders removed (40 files, 2.8 GiB now). Exposure records in protocol section 8.
  - The Drive `Agent` archive has `ARCHIVED.md` and pointer files instead of its old guides.
  - `tests/conftest.py`: a needs_data test errors (not skips) when the data folder has no
    `processed/`; one test that loads a closed history file is now `thirdparty`.
  - `baseline_elasticnet.py` has an output guard (`--overwrite`), like `train_gnn.py`.
  - `explain.py` and `probe_reliability.py` load the tracked `models_s*.pt` with
    `weights_only=True` (all 21 files load the same as before).
  - README: a "First day" section, expected test counts, setup notes (Smart App Control and torch,
    older GPUs, macOS 14+, Colab cell fixes). `docs/PROJECT.md`: section 8 open tasks and
    section 9 pending decisions. Issue template `gpu-run`; labels created; merge commits only.
- Smoke timing (17:53-20:21, GPU hidden with `CUDA_VISIBLE_DEVICES=-1`): one LSO fold, one seed,
  all 8 default models took 140 min on the CPU, too long for a first day. The README first-day
  step now uses `--models enet mlp gcn --epochs 3`: 7 min, most of it loading the data from Drive.
  Both timing outputs (`--out-tag _zz_smoketime`, `_zz_smoketime2`) were deleted.
- Drive: created the empty folders `Data/team/ac`, `Data/team/lk` and `Data/team/zr`, so each can
  get its own sharing role.
- A 2-agent check of the teammate message and agent prompt (a consistency check against the docs
  and a dry run of the prompt) found no blocker in the docs. Fixed after it: `AGENTS.md` (log what
  kind of test numbers were seen, never the values; PowerShell search tools do not read
  `.ignore`; the pytest subsets import `third_party/` modules on toy data, and plain pytest is for
  Leonardo only), `CLAUDE.md` (Glob tool only on fixed folders), `log/README.md` (a Checks
  section and the run time in the template), the README pytest line and the `.gitignore` venv
  comment.
- Final counts on this branch, with the data: `python -m pytest` 301 passed;
  `-m "not thirdparty"` 270 passed, 31 deselected; the CI subset 259 passed, 42 deselected.
- Left for Leonardo: Drive sharing roles (teammates are Editors on all of `Projects`), moving the
  `Agent` archive out of `Projects` after this session, the team chat channel and sync, and the
  decisions in `docs/PROJECT.md` section 9.

## Continued (2026-10-23 21:15-21:33 PDT): teammates onboarded; Drive decisions
- Branch: lk/agent-archive-stays. The GitHub and secret checks below ran shortly before 21:15
  (the first `date` of this part).
- This answers the "Left for Leonardo" bullet above. Leonardo's decisions: teammates stay Editors
  on the whole shared `Projects` folder (no per-folder roles for `Data/team/`), and the `Agent`
  archive stays in `Projects` (it is not moved out). The team chat is in use. Still open: a
  weekly sync and `docs/PROJECT.md` section 9.
- Leonardo sent the GitHub invites and posted the onboarding message and the agent prompt in the
  team chat. GitHub check (API): both teammates are outside collaborators with Write access and
  have accepted; forking is off; only merge commits are allowed; no branches, PRs or Issues from
  teammates yet.
- A one-time owner check of `Projects` for secret files (kaggle.json, .env, keys, tokens,
  settings.local.json, CLAUDE.local.md) matched file names only and printed only matches: none.
  No file content was read. It walked the archive, its closed folder included, by name only, and
  skipped `runs_with_test_metrics/`. The archive's git remote has no credentials in it.
- Guards, since teammates can open the archive:
  - `Projects/.ignore` (new): the three closed patterns at any depth, `Agent/results/third_party/`
    and `Data/runs_with_test_metrics/third_party_runs/`.
  - `Agent/.ignore` and `Data/runs_with_test_metrics/.ignore`: `*` plus `!/ARCHIVED.md` or
    `!/README.md`, so they hide the whole folder, also when a search starts inside it.
  - `.claude/settings.json` (repo) and `Agent/.claude/settings.json`: Read deny rules with
    absolute `//**/` paths for the three closed patterns, and (repo only) for `Projects/Agent/`.
  - `Agent/ARCHIVED.md` and its three pointer files (`CLAUDE.md`, `AGENTS.md`, `README.md`) now
    say the same thing: closed, stays in `Projects`, read only this file.
- Tests, on fake copies of the layout in a temporary folder (no real closed file read):
  - The Grep tool (ripgrep) from `Projects/`, `Agent/`, `Data/` and from inside both closed
    folders showed only the open files. With a positive glob that cannot match a folder name
    (`*.csv`), the closed folders stayed hidden; a fake closed-name file outside them showed (the
    known gap). A glob that matches a folder name (for example `*`) would open the folders.
  - A fresh headless Claude Code run with the absolute deny rules refused Read on a fake
    `train_log_*.csv` and on a fake file under `Projects/Agent/` on this Windows machine.
- Docs: `AGENTS.md` (the archive in the closed list; ownership and edit access; Drive `.ignore`
  files and their gaps; Drive search box and connectors do not read `.ignore`; scripts that write
  into the shared Data folder are Leonardo's to run there), `CLAUDE.md` (deny rules), `README.md`
  (closed list, Drive search), `third_party/README.md` (commands run from the clone, not the
  archive), the superseded plan's top box, and on Drive the Data folder's `README.md` and
  `runs_with_test_metrics/README.md` (searches start at `Data/`, never at `Projects/`).
- A 2-agent check (consistency, and guards and risks) of the first version of these changes found
  one HIGH item (the closed folder's README said to start searches "at `Data/` or above") and
  several MEDIUM items; all are fixed above.
- For Leonardo: the Drive folder also lists a second Google account of Leonardo's as an Editor.
  Confirm that this account should keep access to the team-internal files.

## Continued (2026-10-23 22:57-23:00 PDT): Leonardo commits to main directly
- Leonardo's decision: he and his agent commit to `main` directly, with no branch or PR.
  Teammates still work on branches and open PRs that another person reviews. `AGENTS.md` (Git)
  and `README.md` (section 6) now say so.
- `lk/agent-archive-stays` (41ce736) went into `main` by fast-forward; the branch was deleted.
- Leonardo's second Google account keeps its Editor access on `Projects`. This answers the last
  bullet of the section above.
- `pytest -m "not thirdparty and not needs_data and not gpu"` with CUDA hidden: 259 passed, 42
  deselected.
