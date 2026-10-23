# 2026-10-23 lk: move team work to GitHub

- Author: Taehwan (Leonardo) Kim (lk)
- Agent: Claude Code, Opus 5.5
- Branch: lk/team-setup
- Commits: see `git log origin/main..lk/team-setup`
- Time: 2026-10-22 to 2026-10-23 15:28 PDT (from `date`)

## What changed
- The repo is on GitHub: `TheFinestArtist-Research/CS224W-Epi-Clock` (private). `main` was pushed
  at `1ed3004`, the last commit made in the Drive folder.
- Leonardo's working copy is now `C:\Users\Leonardo\Documents\CS224W-Epi-Clock`. The Drive folder
  `Projects/Agent` is an archive; nobody works there.
- Two places only: code and small results in git; data, checkpoints and Google Docs in the shared
  Drive folder `Projects/Data`.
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
