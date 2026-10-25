# Plan: moving team work from Google Drive to GitHub

Status: superseded on 2026-10-23 by a simpler setup that Leonardo chose. Kept for the record.
On 2026-10-25 Leonardo also dropped the PR rule (D2, D8 and the "Branches and PRs" rules below):
everyone commits to `main`, with a pre-push hook and CI checks (see "Git" in `AGENTS.md`).

> **What we did instead (2026-10-23).** Two places only: code and small results in the GitHub
> repo `TheFinestArtist-Research/CS224W-Epi-Clock`; data and checkpoints in the shared Drive folder
> `Projects/Data`, and the team Google Docs in `Projects`. Leonardo's working copy is a clone in his Documents folder (not
> synced). Each person sets `CS224W_DATA` to the Drive data folder. There is no second data share,
> no `CS224W_RUNS`, no `C:\dev` or `C:\backup`. See `README.md`, `AGENTS.md` and
> `log/2026-10-23_lk_github_setup.md`. Teammates stay Editors on all of `Projects` (no D6 change),
> and the `Agent` archive stays in `Projects` under its name (Phase 7 not done; see `AGENTS.md`).

Original status: draft for Leonardo's decisions, 2026-10-22.
Sources: five read-only inventories, one drafted plan and two critiques (a risk review and a dry run
as a new teammate on a Mac with Colab). Line numbers refer to the repo at commit `1e0e248`.

## 1. Why, and the target setup

Today the git repo and all data live in a Google Drive for desktop folder. This causes three problems:

- **Drive damages the repo.** Drive writes `desktop.ini` files into `.git`. There are now 146 of them, including
  `refs/desktop.ini`, so `git fsck` reports errors and `git rev-list --all` fails. The git FAQ says not to keep
  a repo in a cloud-synced folder.
- **Teammates cannot work in parallel.** Two people, or two agents, editing one synced folder overwrite each other.
- **Teammates' agents get wrong or no rules.** A fresh copy gives Claude Code an out-of-date `CLAUDE.md`
  ("Team: forming now", Windows-only paths). It gives Codex no rules at all, because `AGENTS.md` is untracked.

Target setup:

| What | Where |
|---|---|
| Code, tests, small results (CSV, JSON; 88 MB now), figures, reports | One private GitHub repo. Each person works in a clone outside any synced folder (Leonardo: `C:\dev\cs224w-epiclock`). |
| Raw data (36 GB) | Not shared. Anyone can download it again from the public ComputAgeBench Hugging Face repo with `src/download_computage.py`. |
| Processed data (13 GB) | Leonardo's master copy stays at `Projects\Data`. Teammates get a view-only Drive folder in two tiers (core 5.4 GB, bench 7.2 GB) and copy it to a local disk. |
| Data path | Every script finds data through one environment variable, `CS224W_DATA`. |
| Checkpoints and run folders | Outside git and Drive (`CS224W_RUNS`; Leonardo uses `C:\cs224w_runs`). |
| Agent rules | A tracked `AGENTS.md` holds the team rules (Codex reads it). A tracked `CLAUDE.md` contains `@AGENTS.md` (Claude Code imports it). Personal settings go in a gitignored `CLAUDE.local.md` or `~/.codex/AGENTS.md`. |
| Session log | `LOG.md` is frozen as history. Each session adds one file, `log/YYYY-MM-DD_<initials>_<topic>.md`. |
| Tasks and open questions | GitHub Issues. |

## 2. Decisions for Leonardo

| # | Decision | Recommended default |
|---|---|---|
| D1 | Repo owner, name and visibility | Leonardo's personal account, private, named `cs224w-epiclock`. Keep it private. A separate public copy for graders is decided under D12. |
| D2 | Branch protection | Use a PR workflow by agreement now. Protected branches on a private repo need GitHub Pro. Pro is free through the Student Developer Pack, but NDO eligibility is unclear and review takes days. Turn protection on later if Pro is granted. |
| D3 | New folders outside Projects | Approve `C:\dev\cs224w-epiclock` (clone), `C:\backup` (git bundle and scratchpad backup) and `C:\cs224w_runs` (run folders). C: has about 384 GB free. |
| D4 | Agent rules files | `AGENTS.md` becomes the tracked team file, and `CLAUDE.md` becomes a thin wrapper. This ends the rule "never commit AGENTS.md". The current untracked `AGENTS.md` is Leonardo's personal Codex copy, so it moves to `~/.codex/AGENTS.md`. |
| D5 | How teammates get data | A view-only Drive folder outside `Projects`, in tiers (section 6). Fallback: rebuild from Hugging Face (36 GB download and about 15 min of processing). |
| D6 | The existing share | Today the whole `Projects` folder is shared with Anna, Zhiyun and one more Google account, with edit access. That exposes `Data/`, including items we may not redistribute, and lets anyone edit the master copy. Share the team Google Docs directly, then remove edit access to `Projects`. |
| D7 | Log format | Freeze `LOG.md`, then use one file per session. One shared file would cause a merge conflict on almost every PR. |
| D8 | Standing approval for agent pushes | Yes, but only to the person's own branches (`lk/*`, `ac/*`, `zr/*`). Never to `main`. Each person opens or approves PRs. |
| D9 | The 21 `results/gnn_final*/models_s*.pt` files (67 MB, ignored now) | Allow them into git, because `src/explain.py:112` needs them. Record their sha256 values, and switch `explain.py:125` to `weights_only=True` if the files allow it. |
| D10 | Personal lines in history (an employer email at `LOG.md:1014`, Gmail draft text) | Do not rewrite history; 47 commit hashes are cited in LOG.md. Teammates already see this text through Drive. Keep the repo private, and leave these lines out of any public copy (D12). |
| D11 | Merge method | Merge commits only, no squash, so the commit hashes cited in logs stay valid. |
| D12 | Public code and data for graders | Decided by Leonardo on 2026-10-23: see `docs/PROJECT.md` section 9. Options were: a curated public repo plus a public data subset, or a Colab notebook that rebuilds from public Hugging Face data. Unlicensed third-party adaptations (`third_party/local_patches.py`, `relage_patches.py`), the test files `tests/test_relage_lso.py` and `tests/test_graphage_lso.py` (their fixtures hold excerpts of the authors' notebook code) and the CC BY-NC probe-reliability source cannot go public. |

## 3. Calendar

| Day | Work |
|---|---|
| Thu Oct 22 | Leonardo makes the decisions in section 2. |
| Fri Oct 23 | Phase 1 (freeze and back up) and Phase 2 (clean clone). Phase 3 starts. |
| Sat Oct 24 | Phase 3 finishes, Leonardo reviews it, then Phase 4 (push and invite). |
| Sun Oct 25 | Phase 5 (data share upload). Phase 6 (onboarding) starts. |
| Mon Oct 26 to Tue Oct 27 | Teammates' first PRs. Phase 7 (retire the Drive copy). |
| By Sun Nov 1 | Phase 8 (docs, Colab bootstrap, D12). |
| Tue Nov 10 | Milestone. |
| Nov 16-18 | Exam week: no setup changes. |

Effort: Claude about 7-9 h, Leonardo about 2-3 h of decisions, review and web-UI steps, and each teammate about 2 h plus the data download.
Until their invite arrives, teammates can read results and figures but must not edit anything in `Projects\Agent`.

## 4. Phases

### Phase 1. Freeze and back up

- **Who:** Claude. Leonardo approves `C:\backup`.
- **Time:** 30 min, plus the copy time for the run folders.

Steps:
1. Stop every agent session that works in `Projects\Agent`, including Claude Code sessions, Codex and this experiment session. Tell Anna and Zhiyun not to edit `Projects\Agent` from now on.
2. Check that no job is running: no `python.exe`, and both queues end in "queue done".
3. Make a git bundle of `main`, then verify it:
   ```
   git -C "<Drive>\Projects\Agent" bundle create C:\backup\cs224w-main.bundle main
   git bundle verify C:\backup\cs224w-main.bundle
   ```
   Bundle only `main`. The `desktop.ini` refs are broken.
4. Back up session-only files. These exist only in this session's temporary folder, and Windows may clean `%TEMP%`:
   - the run folders, `scratchpad\third_party_runs` (19 GB), go to `C:\cs224w_runs\archive_session_69d62b77\`;
   - the 49 queue and watcher `.sh` files, the `check_*`/`verify_*` scripts and the logs go to `C:\backup\scratchpad_69d62b77\`.
5. Note the ignored files that are still needed:
   - the 21 `models_s*.pt` files (D9);
   - `results/gnn_pilot_tune_mlp/predictions.csv.gz` (14 MB) and `results/gnn_pilot_tune_gcn/predictions.csv.gz` (2.2 MB), which `src/select_configs.py:35` and `src/clock_consistency.py:67,75` read. They go in the data share (section 6), because the MLP file is over the 10 MB limit.

**Done-check:** the bundle verifies, `main` is at the expected hash, and the backups exist.

### Phase 2. Clean clone outside Drive

- **Who:** Claude. Leonardo approves `C:\dev`.
- **Time:** 20 min.

Steps:
```
git clone -b main C:\backup\cs224w-main.bundle C:\dev\cs224w-epiclock
git -C C:\dev\cs224w-epiclock remote remove origin
git -C C:\dev\cs224w-epiclock fsck --full
```
- Use `-b main`, because a bundle with only `main` has no HEAD.
- Copy the 21 `models_s*.pt` files into the same paths.
- Set the user variable `CS224W_DATA` to `...\Projects\Data` now, not later. In the new folder the old fallback `../Data` points to `C:\dev\Data`, which does not exist.
- Restart the shells and agent sessions so they see the variable.

**Done-check:** `fsck` reports no errors, HEAD matches the bundle, and `git status` is clean.

### Phase 3. Changes needed before the first push

- **Who:** Claude writes them as local commits in the new clone. Leonardo reviews `git diff <bundle hash>`.
- **Approval:** installing anything new in the venv (for example `pre-commit`). The CI-only approach below needs no install.
- **Time:** about 4-5 h, plus about 45 min of review.

Each item fixes something that would break or mislead a teammate on day one.

1. **Data and run paths.**
   - `src/config.py:13-15` reads `CS224W_DATA` first, falls back to `../Data`, and reads `CS224W_RUNS` for run folders.
   - Six files build their own paths and must use the config: `src/download_computage.py:42`, `src/download_external.py:28`, `third_party/scan_graphage_pickles.py:28`, `tests/test_graphage_lso.py:26`, `tests/test_relage_lso.py:53` and `tests/test_third_party_graph.py:31`.
   - Remove the docstring advice at `config.py:3-4` to edit the file.
   - Old third-party runs are resumed only with an explicit `--run-dir`. Changing `CS224W_RUNS` moves the default resume paths away from the old checkpoints.
2. **CPU fallback.**
   - The device default becomes "cuda if available, else cpu" in `src/train_gnn.py:776`, `src/baseline_elasticnet.py:435`, `src/sample_quantiles.py:61,139` and `src/enet_gpu.py:260`.
   - `src/check_env.py:22-23` warns instead of failing, unless `--require-cuda` is given.
   - Never choose Apple MPS by default, because `baseline_elasticnet.py:98` needs float64.
3. **Requirements files.**
   - `requirements.txt` loses the torch pin (line 12) and jupyter, and lists `psutil` and `networkx` explicitly.
   - New `requirements-dev.txt`: pytest.
   - New `constraints-windows.txt`: the pandas and scikit-learn pins needed by Windows Smart App Control.
   - The README gives one torch install line for each platform: Windows CUDA, CPU, Apple Silicon and Colab, where Colab keeps its own torch.
4. **Test markers.**
   - Register the markers `thirdparty`, `needs_data` and `gpu` in `pytest.ini`.
   - Teammates and CI run `pytest -m "not thirdparty"`.
   - Tests that exec the authors' code (`tests/test_third_party_graph.py:58,84-101`) run only on Leonardo's machine.
5. **Guard against reading test MAE by accident.** The repo tracks 41 `train_log_*.csv` files with per-epoch test MAE. A teammate's agent that searches the repo would read them.
   - Add a root `.ignore` file with `results/third_party/**/train_log_*.csv` and `history_*.json`. Claude Code and Codex search with ripgrep, which honors this file.
   - In `.gitattributes`, mark the same paths `-diff` so diffs hide them.
   - Add a tracked `.claude/settings.json` that denies Read on those paths.
   - The rule itself is stated in `AGENTS.md`. Today it lives only in `reports/proposal/handoff_2026-10-18.md:78-89`.
6. **Guard shared results against overwrites.**
   - `src/train_gnn.py:795-797` writes to `results/gnn_pilot{out_tag}`. The default empty tag would overwrite Leonardo's tracked `results/gnn_pilot/`.
   - Scripts refuse to write into an existing results folder unless `--resume` or `--overwrite` is given.
   - `src/baseline_elasticnet.py:476-477` rewrites the frozen `results/splits/outer_folds.csv`. It now writes a temporary file and stops if the two differ.
7. **Agent rules.**
   - `AGENTS.md` (tracked, under 32 KiB, about 150 lines): the project, the team, a map of where things are, and the team rules:
     - leakage;
     - never reading per-epoch test MAE, and how to report it if it happens;
     - the LSO reading rule;
     - neutral wording;
     - untrusted-code handling;
     - the "do not edit" list;
     - git and PR rules;
     - logs;
     - what needs a human's OK.
   - `CLAUDE.md` (tracked): `@AGENTS.md` plus notes for Claude only, such as checker workflows.
   - `CLAUDE.local.md` (gitignored), Leonardo's personal file:
     - chat in Korean;
     - autonomy and queue preferences;
     - the memory-budget restart rule;
     - the machine (64 GB RAM, not the 32 GB in `CLAUDE.md`) and the venv path;
     - his ask-first items.
   - The "do not edit" list: the six modules hashed at `third_party/run_graphage_seq_lso.py:132-134`, the `COPY_SHA256` pin at `:126`, and every `*_local` copy. Editing them makes the runners stop at their drift check.
8. **README rewrite.**
   - A quick start for Windows, Mac (Apple Silicon; `brew install libomp` for LightGBM) and Colab.
   - How to set up `CS224W_DATA`.
   - The data tiers.
   - Which tests to run.
   - Fix stale lines: `README.md:28` says external data comes "(later)", and `README.md:51` says "13 tests" when there are 199.
9. **`.gitignore` and `.gitattributes`.**
   - Ignore `CLAUDE.local.md`, `.claude/settings.local.json`, `AGENTS.override.md`, `kaggle.json`, `.env.*`, `credentials*.json`, `token.json`, `.tmp.drive*`, `wandb/` and `runs/`.
   - Allow-list `results/gnn_final*/models_s*.pt` after the `*.pt` line.
   - Mark binary types, `*.sh eol=lf` and `*.ps1 eol=crlf`.
10. **CI.** A GitHub Actions job on Ubuntu with CPU only, for every PR:
    - `pytest -m "not thirdparty and not needs_data"`;
    - no file over 10 MB;
    - the six hashed modules are unchanged;
    - no tracked `train_log_*.csv` is changed.

    Mac runs are checked by hand, because macOS minutes cost more on private repos.

**Done-check:**
- On Leonardo's machine the full test suite passes as before.
- With `CUDA_VISIBLE_DEVICES=""`, `check_env` warns and the CPU path works.
- `git diff` shows none of the six hashed modules.
- `git grep` finds no `C:\venvs` or `My Drive` in `AGENTS.md`, `CLAUDE.md` or `README.md`.

Later, in Phase 8: the 75 docstring lines that say `C:\venvs\cs224w\Scripts\python.exe`, and the thread defaults (`train_gnn.py:756` uses 6 LightGBM jobs; Colab has 2 vCPUs).

### Phase 4. Create the repo, push and invite

- **Who:** Leonardo uses the GitHub web UI. Claude adds the remote and pushes after Leonardo says yes.
- **Time:** 30 min.
- **Approval:** each step.

Steps:
1. Leonardo checks the GitHub setting "Block command line pushes that expose my email". All commits use the same address, so the push fails if the setting blocks it.
2. Leonardo creates an empty private repo, with no README, license or `.gitignore`. In Settings, allow merge commits only (D11).
3. Claude pushes:
   ```
   git remote add origin https://github.com/<owner>/cs224w-epiclock.git
   git push -u origin main
   ```
   Never use `--all` or `--mirror`. No LFS is needed: the pack is 92.5 MiB and the largest blob is 6.8 MB.
4. Claude checks that `git ls-remote origin main` equals the local HEAD, and that a fresh clone from GitHub passes `fsck`.
5. Leonardo invites Anna and Zhiyun. On a personal account every collaborator can push, so the PR rule is by agreement until D2 changes.
6. Leonardo adds the labels `gpu-run`, `protocol`, `data` and `blog`.

### Phase 5. Share data

- **Who:** Claude writes `src/make_data_manifest.py` (sha256 of each file, plus a `--verify` mode; skips `desktop.ini`). Leonardo creates and shares the Drive folder.
- **Time:** 1 h, plus the upload.
- **Approval:** creating the folder, sharing it, and changing the `Projects` share (D6).

Steps:
1. Create `CS224W_shared_data_v1` in Leonardo's My Drive, outside `Projects`, so it does not inherit edit access. Its layout mirrors `Data/`, so `CS224W_DATA` can point straight at a local copy.
2. Fill it in tiers (section 6), with a manifest and an `ATTRIBUTION.md` that lists each source's license.
3. Share it as Viewer with Anna and Zhiyun.
4. Share the team Google Docs with them directly, then remove their edit access to `Projects` (D6).

**Done-check:** a teammate's `make_data_manifest.py --verify` passes on their copy.

### Phase 6. Teammate onboarding

- **Who:** each teammate. Leonardo reviews the first PR.
- **Time:** about 2 h each, plus the download.

Steps:
1. Sign in to GitHub on the laptop (`gh auth login` or an SSH key) and clone into a folder that no cloud service syncs.
2. Create a Python 3.11 environment and install torch for the platform, then `requirements.txt` and `requirements-dev.txt`.
3. Copy the core data tier to a local disk, set `CS224W_DATA`, and run the manifest check.
4. Create a personal `CLAUDE.local.md` (Claude Code) or `~/.codex/AGENTS.md` (Codex). Never put personal rules into the shared `AGENTS.md`.
5. **First PR on a branch `<initials>/onboarding`.** It proves the setup works:
   - the output of `pytest -m "not thirdparty"`;
   - one small CPU or Colab run with `--out-tag _<initials>_smoke`;
   - a log file in `log/`.

**Colab:**
- Add the shared folder to My Drive with "Add shortcut to Drive", mount Drive, and copy the core tier to `/content/data`.
- Store a fine-grained, read-only GitHub token for this one repo in Colab Secrets, and clone with it.
- Install the requirements without torch.
- Phase 8 turns this into one tested bootstrap cell. Whether Stanford Google accounts can use Colab is to check.

### Phase 7. Retire the Drive copy

- **Who:** Leonardo, with Claude.
- **When:** after Phase 4 is verified and both teammates can clone.

Steps:
1. Check that nothing new landed in the Drive repo:
   - `git rev-parse main` there must equal the bundle hash;
   - `git status` must show only `AGENTS.md`.

   If not, bundle the extra commits (`git bundle create delta.bundle <hash>..main`) and merge them into the clone first.
2. Rename `Projects\Agent` to `Projects\Agent_archive_2026-10-27`, and add an `ARCHIVED.md` that points to the GitHub repo. No agent or git command runs there again.
3. `Projects\Data` stays where it is as the data master.
4. Copy the six Claude memory files to the memory folder of the new clone path. Update the stale ones (the open-decisions note from 2026-10-06).
5. Keep the archive until grading is done after Dec 10.

### Phase 8. Follow-up, by Nov 1

- Split the long docs into `docs/`:
  - `STATUS.md`: P0-P10 status, owners and next steps;
  - `SETUP.md`;
  - `DATA.md`;
  - `COMPUTE.md`: RAM and GPU footprints, and the GPU-run process;
  - `CONTRIBUTING.md`;
  - `EVALUATION_RULES.md`.
- Add `results/INDEX.md`: each results folder with its script, command, owner and status.
- Ship one tested Colab bootstrap cell.
- Decide D12, the public code and data for graders.
- After the milestone, split the results folders that several scripts write: `results/benchmark/`, and the `paired_controls*.csv` files at the top of `results/`.

## 5. Team workflow after the move

**Branches and PRs**
- Nobody pushes to `main`, human or agent. Work happens on `<initials>/<topic>` branches with small PRs.
- A human other than the author approves each PR. An agent's review helps, but it is not an approval.
- Use merge commits. To update a branch, merge `origin/main`; do not rebase shared branches.
- Stage files by name. Never use `git add -A` or `git add .`.
- Two agents on one machine each use their own worktree, so their edits do not mix:
  ```
  git worktree add ..\cs224w-wt-<topic> -b lk/<topic>
  ```
- The PR template checks:
  - the leakage rules;
  - no test peeking;
  - outputs in the author's own results folder;
  - a log file;
  - no file over 10 MB;
  - a dated protocol entry if a rule changed.

**Logs**
- One file per session: `log/YYYY-MM-DD_<initials>_<topic>.md`.
- Each file lists who wrote it, which agent was used, the branch and the commits. Then: what changed, results with numbers, open questions and next steps.
- Open questions also become Issues.
- Agents read `docs/STATUS.md` and the recent log files, not the 2,052-line `LOG.md`.

**Results**
- Each new run writes `results/<initials>_<tag>/` with a `config.json` (commit, command, author, date).
- Existing folders keep their names, and Leonardo owns them.
- These frozen inputs change only through a PR that Leonardo approves: `results/splits/`, `results/qc/`, `results/cpg/` and `results/meta/`.
- `results/third_party/` belongs to Leonardo. Teammates read only its summary files.

**GPU**
- Only Leonardo's machine has a GPU (RTX 5070 Ti, 16 GB; 64 GB RAM).
- Teammates use CPU for analysis and baselines, and Colab for short GNN runs.
- For a full run, a teammate opens an Issue labeled `gpu-run` with the branch, commit, command, and expected time and RAM. Leonardo's agent runs it from a worktree and commits the results folder to that branch.
- The third-party P3-P5 runs stay on Leonardo's machine. They need CUDA and the exact versions recorded at init.
- Paid cloud still needs Leonardo's OK.

## 6. Data share contents

| Tier | Contents | Size | Who needs it |
|---|---|---|---|
| core | `processed/train_common_betas.npy` and the small `processed/` files (sample lists, CpG lists, NaN reports, gene map, STRING edges, cell composition, sample quantiles for train, probe reliability); the meta TSVs; `external/{string, infinium, genage, cellage, computage, altumage, probe_reliability}` | about 5.4 GB | everyone who trains or runs baselines |
| bench | `processed/bench_common_betas.npy`, `processed/sample_quantiles_bench.npy` | about 7.2 GB | `--final` and benchmark (AA1/AA2) runs |
| extras | the two tuning prediction files from Phase 1 | 16 MB | `select_configs.py`, `clock_consistency.py` |
| third-party inputs | `external/kaggle_all_organs4/all_organs` (without the duplicate zip) | 1.3 GB | only if a teammate takes over P3-P5. Default: not shared. |
| never | the authors' graphage-seq checkpoint (ask the authors first), `external/code/` and every `*_local` copy (no license), the GraphAge Kaggle checkpoint (license unknown), `graph-age-images` | | |

Licenses for `ATTRIBUTION.md`:
- ComputAgeBench is CC BY-SA 4.0, so derived files keep that license, with credit and a note of changes.
- STRING is CC BY 4.0.
- Probe reliability mixes CC BY 4.0, CC BY 2.0 and one CC BY-NC 4.0 source, so it is not for a public bundle.
- AltumAge is MIT.
- GenAge and CellAge: to check.

Colab has about 12.7 GB of RAM, so it can load the core matrix but not both matrices at once.

## 7. Rollback

Nothing is deleted, so every step can be undone:
- `C:\backup\cs224w-main.bundle` holds `main` from before the migration.
- `Projects\Agent_archive_*` holds the old working folder.
- `Projects\Data` never moves.

To go back:
1. Bundle the new `main`.
2. Rename the archive back to `Agent`.
3. Delete the `desktop.ini` files in its `.git`.
4. Pull the bundle (a fast-forward). The new `config.py` still falls back to `../Data`.

After teammates start pushing, GitHub is the source of truth, and rollback means cloning from GitHub.

## 8. Still to check

1. Teammates' GitHub usernames, laptop OS, RAM and disk space, and whether they have a GPU.
2. Whether Leonardo can get GitHub Pro through the Student Developer Pack as an NDO student.
3. Which Google account backs `G:\My Drive`, and whether Drive can narrow access on a subfolder of a shared folder.
4. Leonardo's upload speed for about 13 GB.
5. Whether Stanford Google accounts can use Colab, and which Python version Colab runs now.
6. The licenses of GenAge, CellAge and the Zhou-lab annotation.
7. Whether LightGBM on Apple Silicon needs `libomp`, and whether the README shell helpers work with macOS bash 3.2.
8. Whether `models_s*.pt` load with `weights_only=True`.
