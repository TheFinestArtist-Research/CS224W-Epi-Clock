# Do Graphs Help Epigenetic Clocks?

Stanford CS224W (Fall 2026) project. We test whether graph neural network (GNN) epigenetic
clocks beat strong non-graph baselines under leave-study-out evaluation, and whether any gain
survives when the graph is randomized. Data: ComputAgeBench (public, CC BY-SA 4.0).

- `AGENTS.md`: the team rules for people and coding agents. **Read it before your first change.**
- `docs/PROJECT.md`: course requirements, deadlines, the research plan, the current status, open
  tasks and the decisions still pending.
- `log/`: one file per work session (what changed, numbers, open questions). `LOG.md` is the
  older log, kept as history.

Everything shared lives in two places:

| What | Where |
|---|---|
| Code, tests, small results (CSV, JSON), figures, reports | this GitHub repo (`TheFinestArtist-Research/CS224W-Epi-Clock`, private) |
| Data (raw downloads, processed matrices, external resources), checkpoints of the third-party runs, large result files | the shared Google Drive folder `Projects/Data` |

Your clone and your virtual environment are only local working copies. Work that is not pushed
to GitHub (or, for data, put in the Drive folder) is not shared with the team.

**Questions: Leonardo, in the team chat.** Also tell him there at once if you see per-epoch test
numbers by accident (see "Test blindness" in `AGENTS.md`).

## 0. First day

1. Accept the GitHub invite and the Drive share.
2. Clone the repo into a folder that no cloud service syncs (not inside Google Drive, OneDrive,
   iCloud or Dropbox) and set up the environment (section 1).
3. In the clone, set the name and email for your commits (a first commit fails without them):
   ```
   git config user.name "Your Name"
   git config user.email "<your GitHub noreply email>"
   git config core.hooksPath .githooks
   ```
   The last line turns on the pre-push hook, which checks each push (section 6).
4. Add the Drive shortcut, make `processed/` available offline, and set `CS224W_DATA` (section 2).
5. Run the checks (section 3): `python src/check_env.py`, then
   `python -m pytest -m "not thirdparty"`. Expected: 305 passed, 31 deselected, 0 skipped. Any skipped test means
   `CS224W_DATA` is wrong.
6. Read `AGENTS.md` (team rules) and `docs/PROJECT.md` sections 7-9 (status, open tasks, pending
   decisions).
7. Push your first commit to `main` (section 6). It adds your session log
   `log/YYYY-MM-DD_<initials>_onboarding.md` (template in `log/README.md`) with the check results,
   and one CPU smoke run:
   ```
   python src/train_gnn.py --seeds 0 --folds 0 --protocols lso --models enet mlp gcn --epochs 3 --out-tag _<initials>_smoke
   ```
   It took 7 minutes on Leonardo's machine with the GPU hidden, most of it loading the data from
   Drive. (Without `--models` and `--epochs`, the same fold trains all 8 default models fully: 140
   minutes on that CPU.) It writes `results/gnn_pilot_<initials>_smoke/` and
   `figures/fig_gnn_pilot_<initials>_smoke.png` (both small). In the log, write the command, the
   commit, the run time and the machine. It is a one-fold, one-seed, 3-epoch check, so the GCN
   error is large; do not quote its numbers as results.

## 1. Setup

You need Python 3.11, git, and access to the private GitHub repo
`https://github.com/TheFinestArtist-Research/CS224W-Epi-Clock` (it belongs to the GitHub
organization TheFinestArtist-Research; ask Leonardo for an invite). Clone it into a folder that
no cloud service syncs (not inside Google Drive, OneDrive or iCloud). The paths below are
examples.

Skip the optional compiled PyG extensions (pyg-lib, torch-scatter, torch-sparse). The code does
not need them, and they can change results. If a model needs one, say so in your log.

### Windows (NVIDIA GPU or CPU only)

1. Install Python 3.11 from python.org (it adds the `py` launcher) and git.
2. Clone and make a virtual environment:
   ```
   git clone https://github.com/TheFinestArtist-Research/CS224W-Epi-Clock.git C:\code\cs224w
   cd C:\code\cs224w
   py -3.11 -m venv .venv
   .venv\Scripts\activate
   ```
   If PowerShell refuses to run the activate script, run
   `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.
3. Install PyTorch. With an NVIDIA GPU (this is the CUDA 13.0 build; RTX 50-series GPUs need
   CUDA 12.8 or newer and a recent NVIDIA driver):
   ```
   python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
   ```
   The cu130 build supports only RTX 20-series and newer GPUs. For an older NVIDIA GPU, use
   `--index-url https://download.pytorch.org/whl/cu126` instead.
   Without an NVIDIA GPU:
   ```
   python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
   ```
4. Install the rest: `python -m pip install -r requirements.txt`. For notebooks, use
   `python -m pip install -r requirements-dev.txt` instead (it adds Jupyter).

Windows 11 with Smart App Control on may block files of installed packages ("An Application
Control policy has blocked this file", WinError 4551). `requirements.txt` pins pandas and
scikit-learn versions that load, but Smart App Control can also block PyTorch itself (for example
`torch\lib\shm.dll`). If `import torch` fails with WinError 4551, turn Smart App Control off
(Windows Security > App & browser control) or use WSL2.

### Mac (Apple Silicon, macOS 14 or newer)

The torch 2.14.1 wheels for Mac need macOS 14 or newer on Apple Silicon. There is no wheel for
Intel Macs: on an Intel Mac, use Colab.

1. Install the Xcode command line tools, which include git (`xcode-select --install`), and then
   Homebrew (https://brew.sh).
2. Install Python 3.11 and the OpenMP library that LightGBM needs:
   ```
   brew install python@3.11 libomp
   ```
3. Clone and make a virtual environment:
   ```
   git clone https://github.com/TheFinestArtist-Research/CS224W-Epi-Clock.git ~/code/cs224w
   cd ~/code/cs224w
   python3.11 -m venv .venv
   source .venv/bin/activate
   ```
4. Install PyTorch (the plain build; Macs have no CUDA) and the rest:
   ```
   python -m pip install torch==2.14.1
   python -m pip install -r requirements.txt
   ```
   For notebooks, install `requirements-dev.txt` instead of `requirements.txt` (it adds Jupyter).

With uv instead of Homebrew Python: `uv venv --python 3.11 .venv`, `source .venv/bin/activate`,
then `uv pip install torch==2.14.1` and `uv pip install -r requirements.txt` (still run
`brew install libomp`). The code runs on the CPU on a Mac. It never uses Apple's MPS GPU,
because parts of it need float64.

### Google Colab

Colab keeps its own PyTorch. It runs Python 3.12, while our pins were tested on Python 3.11
(locally and in CI). If something behaves differently on Colab, note it in your log.

First add the Drive shortcut (section 2, step 1). Then make a GitHub token, once:

- If you are a member of the TheFinestArtist-Research organization: a fine-grained token with
  **Resource owner** set to TheFinestArtist-Research, access to `CS224W-Epi-Clock` only, and
  **Contents** read (read and write if you will push from Colab). The organization must allow
  fine-grained tokens, and an owner may have to approve the token.
- Otherwise (an outside collaborator on the repo): a classic token with the `repo` scope.

Save the token in Colab Secrets (the key icon) as `GITHUB_TOKEN`. Never paste it into a
notebook cell, print it or commit it. Each session, run this cell first (set your name and
email):

```python
import os, shutil, subprocess
from pathlib import Path
from google.colab import drive, userdata

drive.mount("/content/drive")
GH_REPO = "TheFinestArtist-Research/CS224W-Epi-Clock"
GIT_NAME, GIT_EMAIL = "Your Name", "you@example.com"
REPO = Path("/content/cs224w")
DRIVE_DATA = Path("/content/drive/MyDrive/Projects/Data")  # the shortcut to the shared folder
LOCAL_DATA = Path("/content/Data")                          # Colab's local disk

def git(*args):
    """Run a git command in the clone and stop on an error."""
    subprocess.run(["git", "-C", str(REPO), *args], check=True)

# 1) Clone. The token is kept out of the output and out of .git/config.
token = userdata.get("GITHUB_TOKEN")
assert token, "Add GITHUB_TOKEN in Colab Secrets (the key icon) and allow this notebook to use it"
if not REPO.exists():
    r = subprocess.run(["git", "clone", "-q", f"https://{token}@github.com/{GH_REPO}.git", str(REPO)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr.replace(token, "***")
    git("remote", "set-url", "origin", f"https://github.com/{GH_REPO}.git")
    git("config", "user.name", GIT_NAME)
    git("config", "user.email", GIT_EMAIL)
    git("config", "core.hooksPath", ".githooks")  # the pre-push checks (README section 6)

# 2) Data. Reading the large matrices through the Drive mount is slow, so copy them to local
#    disk; link everything else. Add "bench_common_betas.npy" (7.0 GiB) for --final and benchmark runs.
#    The links point into the shared master copy: never write through them (see below).
COPY = ["train_common_betas.npy"]  # 5.0 GiB, a few minutes
(LOCAL_DATA / "processed").mkdir(parents=True, exist_ok=True)
for sub in ["raw", "external"]:
    if not (LOCAL_DATA / sub).exists():
        (LOCAL_DATA / sub).symlink_to(DRIVE_DATA / sub)
for f in (DRIVE_DATA / "processed").iterdir():
    dst = LOCAL_DATA / "processed" / f.name
    if dst.exists():
        continue
    if f.name in COPY:
        part = dst.with_name(dst.name + ".part")  # an interrupted copy stays a .part file
        shutil.copy(f, part)
        part.rename(dst)                          # so dst exists only when the copy is complete
    else:
        dst.symlink_to(f)
os.environ["CS224W_DATA"] = str(LOCAL_DATA)  # set before the first "import config"

# 3) Install what Colab lacks, then check.
os.chdir(REPO)
!pip install -q -r requirements-colab.txt
!python src/check_env.py
# Optional (about 2.5 min): run the no-data tests (what CI runs) on Colab's own package versions.
# !python -m pytest -m "not thirdparty and not needs_data and not gpu" -q
```

`/content/Data/raw/`, `/content/Data/external/` and every `processed/` file that is not in `COPY`
are links to the shared master copy in Drive. Never let a script write, change or delete anything
there. Write outputs to the repo's `results/` or elsewhere under `/content`.

Everything under `/content` (the clone, your results, the copied data) is lost when the runtime
ends or disconnects. Before that, commit your work and push it to `main` (the token needs write
access), or copy your results folder to your own Drive. To pull and push without printing the
token:

```python
import base64
git("add", "log/2026-10-24_ac_my_topic.md", "results/gnn_pilot_ac_my_topic")  # by name; no file over 10 MB
git("commit", "-m", "Short summary of the result")
# The token goes only into a request header, through environment variables: never into a URL,
# .git/config or git's logs.
auth = base64.b64encode(f"x-access-token:{token}".encode()).decode()
env = {**os.environ, "GIT_CONFIG_COUNT": "1",
       "GIT_CONFIG_KEY_0": "http.https://github.com/.extraheader",
       "GIT_CONFIG_VALUE_0": f"AUTHORIZATION: basic {auth}"}
for cmd in (["pull", "--no-rebase", "origin", "main"], ["push", "origin", "HEAD:main"]):
    r = subprocess.run(["git", "-C", str(REPO), *cmd], env=env, capture_output=True, text=True)
    print(cmd[0], r.returncode, (r.stdout + r.stderr).replace(token, "***").replace(auth, "***"))
    if r.returncode != 0:
        break  # a conflict in the pull, or the pre-push hook refused: fix it before you push
```

Colab has about 12.7 GB of RAM: enough for the training matrix, not for both matrices at once.
Use a GPU runtime for GNN training.

## 2. Data

The data is in the shared Google Drive folder `Projects/Data` (about 65 GiB in all, mostly raw
files you will not need):

```
Data/
  raw/computage_bench/  ComputAgeBench files from Hugging Face (36 GiB, CC BY-SA 4.0)
  processed/            compact derived files (12 GiB): train_common_betas.npy (5.0 GiB),
                        bench_common_betas.npy (7.0 GiB) and small tables
  external/             STRING, CpG-to-gene annotation, GenAge, CellAge, published-clock
                        coefficients, probe reliability, files for the third-party runs
  external/code/        the authors' code of published GNN clocks: no license. Do not run
                        or copy it (Leonardo's third-party runs only).
  checkpoints/          40 weight files chosen on validation rows (2.8 GiB): the 35 P3-P5 LSO
                        runs and 5 within-study / authors' release runs. Team-internal (trained
                        with the unlicensed code); see its README.md and manifest.csv
  runs_with_test_metrics/  run folders of the P3-P5 LSO and within-study / authors' release
                        runs (about 10 GiB): logs, learning curves, resume files.
                        They hold per-epoch test MAE: DO NOT OPEN until Leonardo lifts the
                        test-blindness rule (AGENTS.md). Its README.md is fine to read.
  results_extra/        result files too large for git (16 MiB): gnn_pilot_tune_{mlp,gcn}/
                        predictions.csv.gz, read by src/select_configs.py and
                        src/clock_consistency.py. Copy them into results/ to use them.
  team/<initials>/      new data from teammates (create your own folder)
```

Treat the folder as read-only, except your own `team/<initials>/`: it is the one master copy for
the whole team. Ask Leonardo before any script writes into it.

1. Add a shortcut: open drive.google.com, go to **Shared with me**, right-click `Projects`,
   then **Organize > Add shortcut > My Drive**.
2. Windows and Mac: install Google Drive for desktop. Then right-click `Projects/Data/processed`
   and choose **Offline access > Available offline**. Otherwise every run streams gigabytes from
   Drive.
3. Point the code at the folder with the environment variable `CS224W_DATA`. It must be an
   absolute path; the code stops on a relative one. Examples (your drive letter or email may
   differ):
   - Windows: `setx CS224W_DATA "G:\My Drive\Projects\Data"`, then open a new terminal and
     restart your coding agent.
   - Mac: add this line to `~/.zshrc`, then open a new terminal:
     `export CS224W_DATA="$HOME/Library/CloudStorage/GoogleDrive-<email>/My Drive/Projects/Data"`
     Apps started from the Dock or Finder (a desktop agent app, an IDE) do not read `~/.zshrc`.
     Start your agent from a terminal, or also run
     `launchctl setenv CS224W_DATA "$HOME/Library/CloudStorage/GoogleDrive-<email>/My Drive/Projects/Data"`
     (it lasts until the next restart) and then restart the app.
   - Colab: the cell above sets it.
4. Check: `python -c "import sys; sys.path.insert(0, 'src'); import config; print(config.DATA_DIR, config.DATA_DIR.exists())"`

If `CS224W_DATA` is not set, the code uses `../Data` next to the repo. That fits only the old
Drive layout (the closed `Agent` archive next to `Data`), so set the variable.

The data can also be rebuilt from public sources. `src/download_computage.py` takes files from
a pinned ComputAgeBench commit (`config.HF_REVISION`), checks each file's SHA-256, resumes
interrupted downloads and writes `manifest.json`. `src/download_external.py` does the same for
the external resources. Parquet layout: rows are probes, columns are GEO sample IDs, values are
beta values in [0, 1], NaN means missing.

## 3. Checks

Run everything from the repo root, with the environment active.

```
python src/check_env.py                                            # versions, GPU, a tiny GCN
python -m pytest -m "not thirdparty and not needs_data and not gpu"   # no data needed (what CI runs)
python -m pytest -m "not thirdparty"                                # with the data folder
python -m pytest                                                    # everything: Leonardo only (runs the authors' code)
```

Expected: the CI subset (second line) gives 294 passed, 42 deselected; `-m "not thirdparty"` with the
data folder gives 305 passed, 31 deselected. A data folder without `processed/` gives 11 errors
at setup. Any skipped test means `CS224W_DATA` is wrong. If the folder has no
`processed/`, the tests that need the data fail with a message; if it points at a folder where
some files are missing, some tests skip instead, and the run can still end without an error.

Without an NVIDIA GPU, `check_env.py` prints a warning and runs on the CPU; that is fine.
Test markers (`pytest.ini`, `tests/conftest.py`): `thirdparty` needs the authors' code copies
(Leonardo's machine only), `needs_data` needs the data folder, `gpu` needs CUDA. There are
about 220 test functions (more test cases, because some are parametrized).
Many docstrings still say "run from `Agent/`": that is the repo root (its old folder name).

## 4. Folder map

```
AGENTS.md         team rules (people and agents)
CLAUDE.md         imports AGENTS.md, plus notes for Claude Code only
docs/PROJECT.md   course requirements, deadlines, research plan, status, open tasks
src/              pipeline code (scripts and shared modules)
tests/            pytest tests
third_party/      runners for the published GNN clocks (see third_party/README.md). They are
                  Leonardo's: do not run them. Six of these files are hashed: never edit them.
results/          small result tables, one folder per run. splits/, qc/, cpg/ and meta/ are
                  frozen inputs that every model reuses. third_party/ is Leonardo's.
figures/          figures (PNG)
reports/          proposal/, plan/ (protocols), team_update/; blog/ and milestone/ (created later)
notebooks/        the Colab notebook for the final submission (created later)
log/              one file per work session
LOG.md            the old session log (history; do not add to it)
.github/          CI workflow, guard script (guards.sh), PR template, Issue template for GPU runs
.githooks/        the pre-push hook (turn it on with git config core.hooksPath .githooks)
```

Main pipeline (outputs under `results/` and `figures/`, data under `CS224W_DATA`). Give every
new run its own folder with `--out-tag _<initials>_<topic>`; without it the scripts target
folders that are already in git.

| Step | Command | Main outputs |
|---|---|---|
| Environment check | `src/check_env.py` | printed versions and GPU test |
| Meta summary | `src/meta_summary.py` | `results/meta/`, `figures/fig_meta_overview.png` |
| Common CpGs + missing values | `src/build_common_cpgs.py` (about 11 min) | `processed/train_common_*`, `results/cpg/`, `figures/fig_cpg_missingness.png` |
| Duplicate-person QC | `src/find_duplicates.py` (about 2 min) | `results/qc/` (donor groups, study cohorts), `figures/fig_duplicate_qc.png` |
| ElasticNet baseline | `src/baseline_elasticnet.py` (about 1 h on the GPU; much slower on a CPU) | `results/elasticnet<tag>/`, `figures/fig_elasticnet_baseline<tag>.png`; checks its folds against `results/splits/outer_folds.csv` |
| GNN and baseline clocks | `src/train_gnn.py` | `results/gnn_pilot<tag>/` (`results/gnn_final<tag>/` with `--final`) |
| Benchmark (AA1/AA2) | `src/build_bench_matrix.py`, `src/benchmark_eval.py` | `processed/bench_common_*`, `results/benchmark<tag>/` |
| Explanations | `src/explain.py` | `results/explain/` |

On a CPU (a Mac, a PC without an NVIDIA GPU, or Colab without a GPU), full runs take much longer
than the times above. Start small, for example
`src/baseline_elasticnet.py --quick --out-tag _<initials>_<topic>` (one fold)
or `src/train_gnn.py --seeds 0 --folds 0 --protocols lso --out-tag _<initials>_<topic>` (one fold,
all 8 default models: about 140 minutes on Leonardo's CPU; pass `--models` to train fewer). For a
full run, open a `gpu-run` Issue (section 6).

Processed data (`processed/` in the data folder):

- `train_common_betas.npy`: float32 matrix, 7,418 samples x 180,335 CpGs (5.0 GiB), NaN = missing.
  A CpG is included if every training study measured it (a row exists and every platform in the
  study has at least one non-NaN value). Load it with `build_common_cpgs.load_common_matrix()`,
  which also returns the CpG names and the sample meta table in row order.
- `train_common_nan_by_study.parquet`, `train_cpg_presence.parquet`: missing-value and
  presence tables used in the report.

## 5. Conventions

- One sample is excluded: GSM2126406 (age 891 in the meta file). See `src/config.py`.
- EPICv2 replicate probes (for example `cg00001229_TC11`) are collapsed to the `cg` name; the
  plain row wins when it exists, otherwise replicates are averaged (`src/data.py`).
- Evaluation protocols: `random` (5 folds over people: samples from the same person stay
  together) and `lso` (leave-study-out: 5 folds of whole studies, balanced by sample count;
  studies that share people are merged into one cohort). Donor groups and cohorts come from
  `src/find_duplicates.py`. Fold IDs are saved in `results/splits/outer_folds.csv`; every model
  reuses them.
- Leakage rules: feature selection, imputation, scaling, and graph edges are fit on the
  training rows of each fold only. Hyperparameters, epochs and thresholds are chosen on
  validation rows inside the training studies, never on the test fold.
  `src/train_gnn.py` holds out one of 6 groups of the outer-training rows as its validation set
  (whole cohorts under `lso`, whole donors under `random`; protocol section 2).
  `src/baseline_elasticnet.py` uses inner CV that follows the outer protocol, and repeats its
  label-based feature screening inside each inner training fold (nested), so the inner CV score
  is honest.
- Test blindness (full rule: "Test blindness" in `AGENTS.md`). Never open the per-epoch test
  metrics of the P3-P5 LSO runs: `results/third_party/**/train_log_*.csv`, `history_*.json`,
  queue logs (`q_*.log`), anything in the Drive folder `Data/runs_with_test_metrics/` except its
  README.md, and anything in the old Drive archive `Projects/Agent/` except its ARCHIVED.md (it
  has copies of these files). In `results/third_party/`, teammates read only `summary_*.json`,
  `stalled_*.json` and the `analysis/` tables of `graphage_lso/`, `relage_lso/` and
  `graphage_seq_lso/`. Teammates do not run the scripts in `third_party/` (they are Leonardo's;
  some print test metrics).
- The files from the finished within-study reproduction of the authors' published results
  (`results/third_party/graphage/`, `results/third_party/graphage_seq/`,
  `figures/fig_graphage_seq_retrain*.png`, `reports/plan/readiness_surveys_2026-10-14.json`,
  `Data/external/graphage_seq_authors_checkpoint/`) show test MAE on the authors' own
  within-study split. They are not closed, but never use them for any decision about the LSO
  folds.
- Search guards are partial. `.ignore` hides the repo files above from plain ripgrep searches,
  `.ignore` files on Drive hide the two closed Drive folders from ripgrep, and the
  deny rules in `.claude/settings.json` cover only Claude Code's Read tool and the simple read
  commands it recognizes. Start searches at the repo root, never inside `results/`. With a glob
  (`rg -g`, the Grep tool's `glob`), `--no-ignore` or `-u`, add
  `-g '!**/train_log_*.csv' -g '!**/history_*.json' -g '!**/q_*.log'` after any positive glob.
  With grep, use base names, after any `--include`:
  `--exclude='train_log_*.csv' --exclude='history_*.json' --exclude='q_*.log'`.
  Start Drive searches at `Data/`, never at `Projects/`, and skip `runs_with_test_metrics/` in
  every search, listing or glob over `Data/`. Never full-text search the shared folder in Drive's
  search box or with a Drive connector. Never use Claude
  Code's Glob tool on `results/` or on the Drive folder: it ignores `.ignore`. The exact forms
  are in `AGENTS.md`.
- Errors are `prediction - true age`; bias is the median signed error.

## 6. How we work together

- **Commit to `main`.** Everyone, people and agents, commits to `main` and pushes it
  (Leonardo's decision, 2026-10-25). A branch `<initials>/<topic>` and a pull request are
  optional, for work you want someone to see first. Pull before you start, and push small
  commits often. Before each push, run the no-data tests
  (`python -m pytest -m "not thirdparty and not needs_data and not gpu" -q`), then
  `git pull --no-rebase origin main`; if it stops with a conflict, resolve it, commit the merge
  and run the tests again. Then push. Never rebase, squash or amend a pushed commit and never
  force-push, so commit hashes cited in the logs stay valid. Fix mistakes with a new commit.
- **Pre-push hook.** Turn it on once per clone: `git config core.hooksPath .githooks`. Before each
  push it runs `.github/guards.sh` on the commits you send and refuses the push if they change
  one of the six hashed `third_party/` modules, change or delete an existing `train_log_*.csv`,
  `history_*.json` or `q_*.log` under `results/third_party/`, add a file over 10 MB, or have a
  CI skip marker such as `[skip ci]` in a commit message. It also refuses a force-push. GitHub
  cannot remove a file from the history without a force-push, so this check has to happen
  before the push. Never skip it with `--no-verify`. The hook runs only when the checked-out
  commit has it: on a branch made before 2026-10-25, merge `origin/main` first. Changes to the
  guard files (`.github/guards.sh`, `.githooks/`, `.github/workflows/tests.yml`) need
  Leonardo's OK.
- **Stage files by name** (`git add src/x.py`), never `git add -A` or `git add .`.
- **CI** (`.github/workflows/tests.yml`) runs the no-data tests and the same guard checks on
  every push and PR. A commit message with `[skip ci]` makes GitHub skip CI, which is why the
  hook refuses it. If CI fails on your push, say so in the team chat and fix it with a new
  commit. Data goes in the Drive folder, not in git.
- **Logs.** Each work session adds one file, `log/YYYY-MM-DD_<initials>_<topic>.md`: what
  changed, results with numbers, open questions, next steps. Do not add to `LOG.md`.
- **Results.** Every new run writes to its own folder: pass `--out-tag _<initials>_<topic>`, so
  `src/train_gnn.py --out-tag _ac_lgbm_k5000` writes `results/gnn_pilot_ac_lgbm_k5000/`. Never
  overwrite another person's results folder. The scripts' `config.json` does not record the
  commit, the command, the author or the date yet; write those in your log file. Changes to the
  frozen inputs (`results/splits/`, `qc/`, `cpg/`, `meta/`) need Leonardo's OK first.
- **GPU runs.** Only Leonardo's machine has a large GPU (RTX 5070 Ti, 16 GB). Use your CPU
  or Colab for short runs. For a long run, push your commit and open a GitHub Issue from the
  template `.github/ISSUE_TEMPLATE/gpu-run.md` (label `gpu-run`); fill in every field. Leonardo
  says when the run can start (jobs share about 10-13 GB of free RAM on his machine). His agent
  runs the exact commit, writes `log/YYYY-MM-DD_lk_gpu_<issue#>.md`, pushes the results folder
  and that log to `main`, and comments on the Issue. The full steps are under "GPU runs" in
  `AGENTS.md`.
- **Agents.** Claude Code reads `CLAUDE.md`, which imports `AGENTS.md`; Codex reads `AGENTS.md`.
  Put personal settings in `CLAUDE.local.md` (gitignored) or `~/.codex/AGENTS.md`, never in the
  shared files. The full rules, including what needs a human's OK, are in `AGENTS.md`.
- **Questions.** Ask Leonardo in the team chat.
