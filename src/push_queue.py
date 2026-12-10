"""Queue of the GNN push runs (S0 component C12): sealed jobs, one or two lanes, on the GPU.

The rules come from protocol_p1.md section 8 (the F1a entry and the P10 mechanics) and the S0
spec (C12, with amendments 8 and 9). The queue runs ``src/train_gnn.py`` (sealed modes only) and
``src/matched_enet.py`` jobs from a detached git worktree, so later code work in the clone cannot
change a running job.

Jobs file (CSV), one row per job::

    job_id,lane,argv
    g1,A,"[""src/train_gnn.py"", ""--val-only"", ""--models"", ""gcn"", ""--out-tag"", ""_lk_g1""]"

* ``argv`` is a JSON list: the script (src/train_gnn.py or src/matched_enet.py, relative to the
  worktree), then its arguments. Write flags in full (no abbreviations).
* ``lane``: one or two lanes. Each lane runs its jobs in file order, one at a time. A job that
  ends without success is recorded, and its lane goes on with the next job.

Refused at the start, before any job runs:

* a train_gnn argv without ``--val-only``, ``--smoke`` or ``--outer-after-f2``, and any argv
  with ``--final``, ``--overwrite``, ``--summarize-only`` or ``--plot-only`` (they score or
  replace test outputs);
* any ``--outer-after-f2`` argv (S5, after F2) unless ``--allow-outer`` is given,
  results/dev_lk_push/freeze_F2.json is committed in the worktree with every file it hashes
  unchanged (``push_io.read_freeze``), and the worktree's commit passes the S5 commit rule
  (``push_io.check_s5_code``: the frozen commit, or a later one that changes only push outputs,
  logs and documents, such as the commit that adds freeze_F2.json);
* ``--resume`` or ``--gpu-mem-fraction`` in an argv (the queue adds them), an argv without a
  valid ``--out-tag``, two jobs with one job_id or one --out-tag, a run folder that already
  exists although this queue never ran its job, a job that changed after it started, a resume
  at another commit than the stopped attempt's (C3 refuses it), and a second push queue on
  this machine;
* a worktree whose HEAD is not ``--commit``, that is not detached, or whose tree is not clean
  (``push_io.git_state``: no changed tracked file, no untracked file in src/). This is checked
  again before every start.

Before each start (every attempt) the queue waits until

* no other GPU job of this machine is alive: a python process running one of
  ``GPU_JOB_SCRIPTS`` (the P10 runners run_relage.py, run_graphage_seq_lso.py and
  run_cap200.py, other push jobs, ...), a python process whose command line cannot be read
  (it could be one), a shell running a queue script of GPU jobs (``run_queue*.sh``, such as
  the P10 lanes' run_queue_p10.sh, which has no python job alive between two of its runs), or
  a process matching a ``--wait-for`` pattern, or a python process that holds a CUDA context
  (``nvidia-smi --query-compute-apps``: a GPU script of another project, whatever its name).
  The jobs of this queue's own lanes do not count, so two lanes can run together;
* at least ``--min-free-gb`` (default 12) GiB of RAM are free (psutil, available memory);
* ``--start-gap`` seconds have passed since its last start, so the RAM check sees the memory of
  the job started just before.

Every argv gets ``--gpu-mem-fraction`` (amendment 9; default 12/16 of the card for one lane and
7/16 for two), so a config that does not fit stops with an out-of-memory error instead of
spilling into system RAM. A job keeps its fraction on every retry (a resume needs the same args).

Exit codes (train_gnn.py's EXIT_* codes) and retries. In push mode a fit that fails is recorded
inside the run, which goes on (amendment 8), so these are the codes of a whole process; a
train_gnn push run whose fits ran out of GPU memory while predicting ends with exit 6 after
every other fit, so the retry below refits them. A job gets ``MAX_RETRIES`` = 3 retries for
attempts that failed on their own without progress (no new fit row in the run folder). An
attempt the queue ended (Ctrl+C, or a STOP file while it ran: a pause), one whose end is unknown
(a reboot or a killed queue) and one that crashed after progress use no retry, so a long job
survives pauses; ``MAX_ATTEMPTS`` caps all attempts of a job, so a crash loop still ends:

* 0: done.
* 3 (non-finite prediction), 4 (rewiring failed): no retry. 2 (a command-line error) neither,
  since it would only fail again.
* 5 (training out of GPU memory): retry with ``--resume``. In a smoke run (time and memory only)
  an out-of-memory stop is the result, so smoke runs are not retried on 5 or 6. A matched_enet
  smoke run has no --resume, so it is not retried at all (run it again under a new --out-tag).
* 6 (evaluation out of GPU memory): retry with ``--resume`` and half the eval batch (train_gnn
  only), in the same run folder. The eval batch is a resource setting, not part of config_id, so
  the resumed run keeps its configs and finished fits (C3 lets a resume change only it); the new
  eval batch is in exits.csv, in the resume entry of config.json and in each later fit row. An
  S5 run (``--outer-after-f2``) is not retried on 6: a smaller eval batch can change the
  rounding and so the chosen epoch, which would change the predictions frozen at F2.
* Any other code, or an attempt whose code is unknown (the queue stopped while it ran): retry
  with ``--resume``.

Records:

* ``results/dev_lk_push/queue/<name>/exits.csv`` in the worktree: one row per attempt
  (job_id, attempt, start, end, exit_code, argv, then lane, commit, out_tag, eval_batch, reason,
  decision, stdout, and fits_before, fits_after and ended_by, which decide whether the attempt
  used a retry). The row is written at the start with an empty exit code and completed at
  the end. ``push_registry.py collect`` reads it. ``jobs.csv`` next to it is a copy of the jobs
  file. A queue started again with the same name continues from exits.csv: finished jobs are
  skipped and a stopped job is resumed.
* Console output of each attempt goes to ``<logs>/stdout_<job_id>_<attempt>.txt``, a folder
  outside the repo. The queue never reads it, and nobody needs to: the registry uses exits.csv
  and inner_fits.csv. The queue itself prints only job ids, exit codes, times and waits.
* With ``--clone``, the run folders of each job and the queue folder are copied into the clone
  (the main working copy) after every attempt, to be committed there. Files are only added or
  replaced, never deleted. ``--copy-only`` copies without running anything.

Stopping: create the file ``<logs>/STOP``. The queue then starts nothing new (no retry either),
waits for its running jobs and exits; to stop at once, also end the running job's python
process. Ctrl+C stops the queue and its running jobs. A later start (after removing STOP)
continues with ``--resume``.

Run the worktree's own copy, from any folder, for example::

    C:/venvs/cs224w/Scripts/python.exe <worktree>/src/push_queue.py --jobs <jobs.csv> \\
        --worktree <worktree> --commit <hash> --logs <folder outside the repo> --clone <clone>
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import re
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import psutil

import push_io
import push_registry

SCRIPTS = {"src/train_gnn.py": "train_gnn", "src/matched_enet.py": "matched_enet"}

# Python scripts of this repo that can use the GPU. A live process running one of them (and not
# started by this queue) blocks every start. The P10 runners and the cap-200 wrapper are listed
# by name, as run_cap200.py's docstring asks. --wait-for adds more.
GPU_JOB_SCRIPTS = (
    "train_gnn.py", "matched_enet.py", "baseline_elasticnet.py", "baselines_graphage_lso.py",
    "baselines_graphage_split.py", "validate_enet_gpu.py", "explain.py", "sample_quantiles.py",
    "find_duplicates.py",
    "run_relage.py", "run_graphage_seq_lso.py", "run_cap200.py", "run_graphage.py", "run_graphage_seq.py",
    "diag_relage_init.py", "diag_relage_within.py",
)
# Shell scripts that queue GPU jobs, such as the P10 lanes (run_queue_p10.sh in Git Bash). Between
# two of their runs no python job is alive, so the shell process itself blocks every start.
GPU_QUEUE_SCRIPT_RE = re.compile(r"^run_queue.*\.sh$", re.IGNORECASE)
SHELLS = ("bash", "sh", "dash", "zsh")
QUEUE_SCRIPT = "push_queue.py"

MAX_RETRIES = 3                      # retries per job for attempts that failed without progress
MAX_ATTEMPTS = 30                    # all attempts of a job, whatever ended them
NO_RETRY_CODES = (2, 3, 4)           # command-line error, non-finite prediction, rewiring failed
OOM_CODES = (5, 6)                   # training and evaluation out of GPU memory
EVAL_OOM = 6
DEFAULT_EVAL_BATCH = 512             # train_gnn.py's --eval-batch default (a test checks it)
MIN_FREE_GB = 12.0                   # GiB of free RAM before each start (P10 mechanics)
LANE_FRACTIONS = {1: 12 / 16, 2: 7 / 16}  # default --gpu-mem-fraction (critique 9, spec 784-785)
MAX_LANES = 2
WAIT_REPEAT_S = 1800                 # a waiting line is printed again after this many seconds

# Flags the queue checks or sets. A shorter token that argparse would expand to one of them
# (``--outer`` for ``--outer-after-f2``) is refused, so no check can be passed by abbreviation.
SEALED_FLAGS = ("--val-only", "--smoke", "--outer-after-f2")
REFUSED_FLAGS = ("--final", "--overwrite", "--summarize-only", "--plot-only")
QUEUE_FLAGS = ("--resume", "--gpu-mem-fraction")
GUARDED_FLAGS = SEALED_FLAGS + REFUSED_FLAGS + QUEUE_FLAGS + ("--out-tag", "--eval-batch")

JOB_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
NAME_RE = re.compile(r"^[a-z0-9_]+$")
EXITS_FILE_COLUMNS = push_registry.EXITS_COLUMNS + ("lane", "commit", "out_tag", "eval_batch", "reason", "decision",
                                                    "stdout", "fits_before", "fits_after", "ended_by")
JOBS_COLUMNS = ("job_id", "lane", "argv")


# ---------------------------------------------------------------------------------------------
# Jobs and their argv


@dataclass
class Job:
    """One row of the jobs file. ``argv`` is the script and its arguments, as in the file."""

    job_id: str
    lane: str
    argv: list[str]
    script: str = ""                 # "train_gnn" or "matched_enet"
    rows: list[dict] = field(default_factory=list)   # its exits.csv rows, in attempt order


def get_opt(argv: list[str], flag: str) -> str | None:
    """The value of ``flag`` in ``argv`` (``--flag value`` or ``--flag=value``; the last one
    wins, as in argparse), or None."""
    value = None
    for i, t in enumerate(argv):
        if t == flag and i + 1 < len(argv):
            value = argv[i + 1]
        elif t.startswith(flag + "="):
            value = t.partition("=")[2]
    return value


def has_flag(argv: list[str], flag: str) -> bool:
    """True if ``flag`` is in ``argv`` (also as ``--flag=value``)."""
    return any(t == flag or t.startswith(flag + "=") for t in argv)


def drop_opt(argv: list[str], flag: str, takes_value: bool = True) -> list[str]:
    """``argv`` without ``flag`` (and its value, if it takes one)."""
    out, skip = [], False
    for t in argv:
        if skip:
            skip = False
        elif t == flag:
            skip = takes_value
        elif not t.startswith(flag + "="):
            out.append(t)
    return out


def set_opt(argv: list[str], flag: str, value) -> list[str]:
    """``argv`` with ``flag`` set to ``value`` (earlier values removed, the new one at the end)."""
    return drop_opt(argv, flag) + [flag, str(value)]


def with_resume(argv: list[str]) -> list[str]:
    """``argv`` with exactly one ``--resume``, at the end."""
    return drop_opt(argv, "--resume", takes_value=False) + ["--resume"]


def script_of(argv: list[str]) -> str:
    """The script key ("train_gnn" or "matched_enet") of an argv; stop for any other script."""
    if not argv:
        raise SystemExit("an empty argv: it starts with src/train_gnn.py or src/matched_enet.py")
    path = str(argv[0]).replace("\\", "/").removeprefix("./")
    if path not in SCRIPTS:
        raise SystemExit(f"argv starts with {argv[0]!r}: the queue runs only {sorted(SCRIPTS)} (relative to the "
                         "worktree)")
    return SCRIPTS[path]


def is_outer(argv: list[str]) -> bool:
    """True for an S5 argv (``--outer-after-f2``)."""
    return has_flag(argv, "--outer-after-f2")


def is_smoke(argv: list[str]) -> bool:
    """True for a smoke argv (time and memory only)."""
    return has_flag(argv, "--smoke")


def eval_batch_of(script: str, argv: list[str]) -> int | None:
    """The eval batch of a train_gnn argv (--eval-batch or the default); None for other scripts."""
    if script != "train_gnn":
        return None
    v = get_opt(argv, "--eval-batch")
    return DEFAULT_EVAL_BATCH if v is None else int(v)


def target_of(argv: list[str]) -> tuple[str, str]:
    """(kind, folder name) of the run folder an argv writes, as ``push_registry`` reads it."""
    t = push_registry.job_target(argv)
    if t is None:
        raise SystemExit(f"argv {argv} has no --out-tag")
    return t


def rel_run_dir(argv: list[str]) -> str:
    """The run folder of an argv relative to its repo: results/dev_lk_push/<kind>/<folder>."""
    kind, folder = target_of(argv)
    return f"results/dev_lk_push/{kind}/{folder}"


def check_argv(argv, allow_outer: bool = False, freeze_ok: bool = False) -> str:
    """Stop unless ``argv`` is a sealed job the queue may run. Returns the script key.

    ``freeze_ok``: results/dev_lk_push/freeze_F2.json is committed in the worktree (F2 done).
    """
    if not isinstance(argv, list) or not all(isinstance(t, str) for t in argv):
        raise SystemExit(f"argv must be a JSON list of strings, not {argv!r}")
    script = script_of(argv)
    for t in argv[1:]:
        if t.startswith("--"):
            name = t.partition("=")[0]
            if name not in GUARDED_FLAGS and any(g.startswith(name) for g in GUARDED_FLAGS):
                raise SystemExit(f"{t!r} is an abbreviation; write the flag in full ({argv})")
    bad = [f for f in REFUSED_FLAGS + QUEUE_FLAGS if has_flag(argv, f)]
    if bad:
        why = "the queue adds them itself" if set(bad) <= set(QUEUE_FLAGS) else "they score or replace test outputs"
        raise SystemExit(f"{' '.join(bad)} in {argv}: not in a queue job ({why})")
    if is_outer(argv):
        if has_flag(argv, "--val-only") or has_flag(argv, "--smoke"):
            raise SystemExit(f"{argv}: --outer-after-f2 excludes --val-only and --smoke")
        if not allow_outer:
            raise SystemExit(f"{argv}: --outer-after-f2 (S5) runs only with the queue's --allow-outer, after F2")
        if not freeze_ok:
            raise SystemExit(f"{argv}: --outer-after-f2 needs results/dev_lk_push/freeze_F2.json committed in the "
                             "worktree (F2)")
    elif script == "train_gnn" and not any(has_flag(argv, f) for f in SEALED_FLAGS):
        raise SystemExit(f"{argv}: a train_gnn job must be sealed (--val-only or --smoke); without them it scores "
                         "the outer test folds")
    if get_opt(argv, "--out-tag") is None:
        raise SystemExit(f"{argv}: every job needs --out-tag _<initials>_<topic>")
    push_io.check_tag(get_opt(argv, "--out-tag"))
    eb = get_opt(argv, "--eval-batch")
    if eb is not None and (not eb.isdigit() or int(eb) < 1):
        raise SystemExit(f"{argv}: --eval-batch {eb!r} must be a positive integer")
    return script


def read_jobs(path) -> list[Job]:
    """The jobs of a jobs file (job_id, lane, argv), in file order; stop on any format error."""
    path = Path(path)
    with open(path, newline="", encoding="utf-8-sig") as fh:          # -sig: a BOM from PowerShell
        reader = csv.DictReader(fh)
        missing = [c for c in JOBS_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise SystemExit(f"{path}: missing columns {missing} (need {list(JOBS_COLUMNS)})")
        jobs = []
        for row in reader:
            job_id, lane = (row["job_id"] or "").strip(), (row["lane"] or "").strip()
            if not JOB_ID_RE.match(job_id):
                raise SystemExit(f"{path}: job_id {job_id!r} must use letters, digits, '_', '.' or '-'")
            if not lane:
                raise SystemExit(f"{path}: job {job_id} has no lane")
            try:
                argv = json.loads(row["argv"])
            except (TypeError, json.JSONDecodeError):
                raise SystemExit(f"{path}: job {job_id}: argv is not a JSON list") from None
            jobs.append(Job(job_id, lane, argv))
    if not jobs:
        raise SystemExit(f"{path}: no jobs")
    ids = [j.job_id for j in jobs]
    if len(set(ids)) != len(ids):
        raise SystemExit(f"{path}: a job_id is listed twice")
    return jobs


def fit_rows(worktree, argv: list[str]) -> int:
    """The fit rows a job's run folder holds so far: the data rows of its inner_fits.csv
    (smoke.csv for a smoke run), 0 without the file. More rows after an attempt is progress."""
    path = Path(worktree) / rel_run_dir(argv) / ("smoke.csv" if is_smoke(argv) else "inner_fits.csv")
    if not path.is_file():
        return 0
    with open(path, "rb") as fh:
        return max(0, sum(1 for line in fh if line.strip()) - 1)


def free_reason(row: dict) -> str:
    """Why an attempt (an exits.csv row) used no retry, or "" when it used one.

    An attempt uses a retry when it ended on its own (its exit code is known, and neither Ctrl+C
    nor the STOP file ended it) with a failure and without progress (no new fit row). A row of an
    older exits.csv without the progress columns uses one.
    """
    def text(key) -> str:
        """The row's value as stripped text ("" when missing; 0 stays "0")."""
        v = row.get(key)
        return "" if v is None else str(v).strip()

    code = text("exit_code")
    if not code:
        return "its end is unknown (the queue stopped during it)"
    if int(float(code)) == 0:
        return "it succeeded"
    if text("ended_by"):
        return f"ended by {text('ended_by')}"
    before, after = text("fits_before"), text("fits_after")
    if before and after and int(after) > int(before):
        return f"it made progress ({int(after) - int(before)} new fit rows)"
    return ""


def retries_spent(rows) -> int:
    """How many of these exits.csv rows used a retry (``free_reason`` is "")."""
    return sum(1 for r in rows if not free_reason(r))


def retry_decision(script: str, argv: list[str], code: int | None, retries_used: int, free: str = "",
                   attempts: int = 1) -> tuple[bool, str, list[str] | None]:
    """Whether an attempt that ended with ``code`` is retried: (retry, reason, next argv).

    ``argv`` is the argv the attempt ran with (with the queue's flags); ``code`` is None when
    the queue stopped during the attempt. ``retries_used``: the job's earlier attempts that used
    a retry; ``free``: why this attempt uses none (``free_reason``; "" when it uses one);
    ``attempts``: all attempts of the job so far, this one included. Every retry resumes the
    same run folder.
    """
    if code == 0:
        return False, "done", None
    if code in NO_RETRY_CODES:
        what = {2: "a command-line error", 3: "a non-finite prediction", 4: "the rewiring failed"}[code]
        return False, f"no retry: exit {code} ({what}) is not retried", None
    if code in OOM_CODES and is_smoke(argv):
        return False, f"no retry: exit {code} (out of GPU memory) is the result of a smoke run", None
    if script == "matched_enet" and is_smoke(argv):
        return False, (f"no retry: exit {'unknown' if code is None else code}: a matched_enet smoke run has no "
                       "--resume (run it again under a new --out-tag)"), None
    if code == EVAL_OOM and script == "train_gnn" and is_outer(argv):
        # A smaller eval batch can change the rounding and so the chosen epoch: the refit would
        # no longer give the predictions frozen at F2. A resume as it is would run out of memory
        # again.
        return False, "no retry: exit 6 in an S5 run (a smaller eval batch could change the frozen predictions)", None
    if attempts >= MAX_ATTEMPTS:
        return False, f"no retry: {MAX_ATTEMPTS} attempts made", None
    if not free and retries_used >= MAX_RETRIES:
        return False, f"no retry: {MAX_RETRIES} retries used", None
    nxt = with_resume(argv)
    n = f"retry {retries_used + 1} of {MAX_RETRIES}" if not free else f"no retry used: {free}"
    if code == EVAL_OOM and script == "train_gnn":
        eb = eval_batch_of(script, argv)
        if eb // 2 < 1:
            return False, "no retry: exit 6 (evaluation out of GPU memory) at eval batch 1", None
        nxt = set_opt(nxt, "--eval-batch", eb // 2)
        return True, (f"exit 6 (evaluation out of GPU memory): eval batch {eb} -> {eb // 2}, same run folder, "
                      f"--resume ({n})"), nxt
    if code is None:
        return True, f"exit code unknown (the queue stopped during the attempt): --resume ({n})", nxt
    return True, f"exit {code}: --resume ({n})", nxt


# ---------------------------------------------------------------------------------------------
# Gates: other GPU jobs, free RAM, the worktree


def free_ram_gb() -> float:
    """Free (available) physical memory in GiB, from psutil."""
    return psutil.virtual_memory().available / 2 ** 30


def is_python(name: str) -> bool:
    """True for a python interpreter's process name (python.exe, python3.11, py.exe, ...)."""
    name = name.lower()
    return "python" in name or name in ("py", "py.exe")


def is_shell(name: str) -> bool:
    """True for a shell's process name (bash.exe, sh, ...), which can run a queue script."""
    return name.lower().removesuffix(".exe") in SHELLS


def process_table(all_cmdlines: bool = False) -> list[tuple[int, int, str, list[str] | None, float | None]]:
    """(pid, parent pid, name, command line, start time) of every process.

    Command lines are read for python and shell processes only (reading all of them takes
    seconds on Windows), or for every process with ``all_cmdlines``; the others get []. A
    command line is None when it cannot be read (for example a process started as
    administrator). The start time (``create_time``) is None when it cannot be read.
    """
    rows = []
    for p in psutil.process_iter(["pid", "ppid", "name", "create_time"]):
        info = p.info
        name, cmd = info.get("name") or "", []
        if all_cmdlines or is_python(name) or is_shell(name):
            try:
                cmd = [str(c) for c in p.cmdline()]
            except psutil.NoSuchProcess:
                continue                             # ended while the table was read
            except psutil.Error:
                cmd = None
        rows.append((int(info["pid"]), int(info.get("ppid") or 0), name, cmd, info.get("create_time")))
    return rows


def _base_name(token: str) -> str:
    """The file name of a command-line token, in lower case (src/train_gnn.py -> train_gnn.py)."""
    return re.split(r"[\\/]", token)[-1].lower()


def runs_script(name: str, cmdline: list[str] | None, scripts) -> bool:
    """True if a python process runs one of ``scripts`` (file names) by its command line."""
    if not is_python(name) or not cmdline:
        return False
    wanted = {s.lower() for s in scripts}
    return any(_base_name(t) in wanted for t in cmdline)


def is_gpu_job(name: str, cmdline: list[str] | None, patterns=()) -> bool:
    """True if a process may be a GPU job: python running one of ``GPU_JOB_SCRIPTS``, a python
    process whose command line cannot be read (it could be one), a shell running a queue script
    of GPU jobs (``GPU_QUEUE_SCRIPT_RE``), or any process whose command line matches one of the
    regular expressions ``patterns``."""
    if cmdline is None:
        return is_python(name)
    if is_shell(name) and any(GPU_QUEUE_SCRIPT_RE.match(_base_name(t)) for t in cmdline):
        return True
    joined = " ".join(cmdline)
    return runs_script(name, cmdline, GPU_JOB_SCRIPTS) or any(re.search(p, joined) for p in patterns)


def own_pids(table, roots=()) -> set[int]:
    """This process, its ancestors, and ``roots`` with all their descendants.

    The roots are the queue's running jobs (on Windows a venv's python.exe starts the real
    interpreter as a child, so a job is two processes). A parent link counts only if the
    parent started before the child: Windows reuses the pid of an ended process, so a process
    whose parent ended can name an unrelated newer process as its parent (psutil's
    ``children`` makes the same check).
    """
    parent = {pid: ppid for pid, ppid, _, _, _ in table}
    born = {pid: t for pid, _, _, _, t in table}
    children = defaultdict(list)
    for pid, ppid, _, _, _ in table:
        children[ppid].append(pid)

    def linked(child: int, par: int) -> bool:
        """True if ``par`` is really ``child``'s parent: both start times known, par's first."""
        c, p = born.get(child), born.get(par)
        return c is not None and p is not None and p <= c

    own, stack = set(), [int(r) for r in roots]
    while stack:
        pid = stack.pop()
        if pid not in own:
            own.add(pid)
            stack.extend(c for c in children.get(pid, []) if linked(c, pid))
    pid = os.getpid()
    for _ in range(64):                  # the parent chain (bounded, in case of a pid cycle)
        if not pid or pid in own and pid != os.getpid():
            break
        own.add(pid)
        par = parent.get(pid)
        pid = par if par is not None and linked(pid, par) else None
    return own


def _short(cmdline: list[str] | None, width: int = 160) -> str:
    """A command line on one line, cut to ``width`` characters."""
    if cmdline is None:
        return "(a python process whose command line cannot be read)"
    s = " ".join(cmdline)
    return s if len(s) <= width else s[:width - 3] + "..."


def gpu_compute_pids() -> set[int]:
    """The pids of the processes that hold a CUDA context (``nvidia-smi --query-compute-apps``);
    an empty set without nvidia-smi or when it fails. A test seam."""
    try:
        r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return set()
    return {int(t) for t in r.stdout.split() if t.strip().isdigit()} if r.returncode == 0 else set()


def foreign_gpu_jobs(own_roots=(), patterns=()) -> list[tuple[int, str]]:
    """(pid, command line) of every live GPU job that this queue did not start: a process that
    ``is_gpu_job`` names, or a python process that nvidia-smi lists with a CUDA context (a GPU
    script of another project, whatever its name)."""
    table = process_table(all_cmdlines=bool(patterns))
    own = own_pids(table, own_roots)
    jobs = [(pid, _short(cmd)) for pid, _, name, cmd, _ in table
            if pid not in own and is_gpu_job(name, cmd, patterns)]
    seen, info = {pid for pid, _ in jobs}, {pid: (name, cmd) for pid, _, name, cmd, _ in table}
    for pid in sorted(gpu_compute_pids() - own - seen):
        if pid in info and is_python(info[pid][0]):
            jobs.append((pid, f"{_short(info[pid][1])} (holds the GPU: nvidia-smi)"))
    return jobs


def other_queues() -> list[tuple[int, str]]:
    """(pid, command line) of every other push queue process on this machine."""
    table = process_table()
    own = own_pids(table)
    return [(pid, _short(cmd)) for pid, _, name, cmd, _ in table
            if pid not in own and runs_script(name, cmd, (QUEUE_SCRIPT,))]


def _git(repo: Path, *args) -> subprocess.CompletedProcess:
    """Run git in ``repo`` (never raises; the caller reads the return code)."""
    try:
        return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    except FileNotFoundError:
        raise SystemExit("git not found: the queue checks the worktree's commit") from None


def check_worktree(worktree, commit: str) -> str:
    """Stop unless ``worktree`` is a detached, clean git worktree at ``commit``. Returns its hash.

    Clean as in ``push_io.git_state``: no changed tracked file and no untracked file in src/
    (run outputs under results/ do not count).
    """
    worktree = Path(worktree)
    top = _git(worktree, "rev-parse", "--show-toplevel")
    if top.returncode != 0 or Path(top.stdout.strip()).resolve() != worktree.resolve():
        raise SystemExit(f"{worktree} is not the top folder of a git worktree")
    want = _git(worktree, "rev-parse", "--verify", "--quiet", f"{commit}^{{commit}}")
    if want.returncode != 0:
        raise SystemExit(f"--commit {commit} is not a commit of {worktree}")
    head = _git(worktree, "rev-parse", "HEAD").stdout.strip()
    if head != want.stdout.strip():
        raise SystemExit(f"{worktree} is at {head}, not at --commit {commit} ({want.stdout.strip()})")
    if _git(worktree, "symbolic-ref", "-q", "HEAD").returncode == 0:
        raise SystemExit(f"{worktree} has a branch checked out; the queue runs from a detached worktree "
                         f"(git worktree add --detach <path> {commit})")
    if not push_io.git_state(worktree)["clean"]:
        raise SystemExit(f"{worktree} is not clean (a changed tracked file or an untracked file in src/)")
    return head


def freeze_tracked(worktree) -> bool:
    """True if results/dev_lk_push/freeze_F2.json exists and is committed in ``worktree``."""
    rel = "results/dev_lk_push/freeze_F2.json"
    if not (Path(worktree) / rel).is_file():
        return False
    return _git(Path(worktree), "ls-files", "--error-unmatch", "--", rel).returncode == 0


def outer_freeze_ok(worktree, commit: str) -> bool:
    """True once F2 is committed in ``worktree`` and S5 may run there at ``commit``.

    False while freeze_F2.json is not committed. When it is, it must pass ``push_io.read_freeze``
    (its format, and every file it hashes unchanged in the worktree), and ``commit`` the S5
    commit rule (``push_io.check_s5_code``), the rule of train_gnn's and matched_enet's S5 gates
    and of push_score; otherwise the queue stops.
    """
    if not freeze_tracked(worktree):
        return False
    freeze = push_io.read_freeze(Path(worktree) / "results" / "dev_lk_push")
    try:
        push_io.check_s5_code(freeze["commit"], commit, repo=worktree)
    except SystemExit as e:
        raise SystemExit(f"--outer-after-f2 jobs: the worktree at {commit} is not the frozen code ({e})") from None
    return True


def kill_tree(pid: int, timeout: float = 10.0) -> int | None:
    """End a process and all its descendants (terminate, then kill what is left).

    Returns the exit code of ``pid`` when psutil collected it, else None. On Linux psutil reaps
    a child of this process while it waits, so ``Popen.wait()`` afterwards can only report 0;
    the caller uses this code instead.
    """
    try:
        root = psutil.Process(pid)
        procs = root.children(recursive=True) + [root]
    except psutil.Error:
        return None
    for p in procs:
        try:
            p.terminate()
        except psutil.Error:
            pass
    gone, alive = psutil.wait_procs(procs, timeout=timeout)
    for p in alive:
        try:
            p.kill()
        except psutil.Error:
            pass
    if alive:
        gone += psutil.wait_procs(alive, timeout=timeout)[0]
    codes = [getattr(p, "returncode", None) for p in gone if p.pid == pid]
    return codes[0] if codes else None


# ---------------------------------------------------------------------------------------------
# Files: exits.csv and the copy into the clone


def _utc_now() -> str:
    """The time now, UTC, e.g. '2026-11-07T01:00:00Z' (sortable, as push_registry sorts on it)."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _stamp() -> str:
    """Local time for the queue's console lines."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def read_exits_rows(path) -> list[dict]:
    """The rows of a queue's exits.csv as dicts of strings ([] if the file is missing)."""
    path = Path(path)
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def write_exits_rows(path, rows: list[dict]) -> None:
    """Write exits.csv atomically ("\\n" line ends): ``EXITS_FILE_COLUMNS`` in that order."""
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(EXITS_FILE_COLUMNS)
    for r in rows:
        w.writerow(["" if r.get(c) is None else str(r.get(c)) for c in EXITS_FILE_COLUMNS])
    push_io.atomic_write(Path(path), buf.getvalue().encode())


def copy_tree(src_root: Path, dst_root: Path, rel_dir: str) -> list[str]:
    """Copy the files of ``rel_dir`` from ``src_root`` to ``dst_root`` (atomic writes; changed or
    new files only; nothing is deleted; temp files of a running write are skipped).

    Returns the copied paths, relative to the roots.
    """
    src = Path(src_root) / rel_dir
    if not src.is_dir():
        return []
    copied = []
    for p in sorted(src.rglob("*")):
        if not p.is_file() or push_io.TMP_RE.match(p.name):
            continue
        rel = p.relative_to(src_root).as_posix()
        data, dst = p.read_bytes(), Path(dst_root) / rel
        if dst.is_file() and dst.read_bytes() == data:
            continue
        push_io.atomic_write(dst, data)
        copied.append(rel)
    return copied


def _inside(path: Path, folder: Path) -> bool:
    """True if ``path`` is ``folder`` or inside it."""
    try:
        Path(path).resolve().relative_to(Path(folder).resolve())
        return True
    except ValueError:
        return False


# ---------------------------------------------------------------------------------------------
# The queue


@dataclass
class Attempt:
    """A running attempt of a job."""

    job: Job
    row: dict
    argv: list[str]
    proc: subprocess.Popen
    log: object
    t0: float


class Queue:
    """Runs the jobs of a jobs file from a worktree, lane by lane (see the module docstring).

    ``sleep`` and ``clock`` are test seams.
    """

    def __init__(self, jobs_file, worktree, commit: str, logs, *, name: str | None = None, clone=None,
                 gpu_mem_fraction: float | None = None, min_free_gb: float = MIN_FREE_GB, poll: float = 30.0,
                 start_gap: float = 180.0, allow_outer: bool = False, wait_for=(), python: str | None = None,
                 sleep=time.sleep, clock=time.monotonic):
        self.jobs_file = Path(jobs_file)
        self.worktree = Path(worktree).resolve()
        self.commit = str(commit)
        self.logs = Path(logs).resolve()
        self.clone = Path(clone).resolve() if clone else None
        self.name = name if name is not None else self.jobs_file.stem.lower()
        self.min_free_gb, self.poll, self.start_gap = float(min_free_gb), float(poll), float(start_gap)
        self.allow_outer, self.wait_for = bool(allow_outer), tuple(wait_for or ())
        self.python = python or sys.executable
        self.sleep, self.clock = sleep, clock
        self.jobs = read_jobs(self.jobs_file)
        self.lanes = list(dict.fromkeys(j.lane for j in self.jobs))
        if len(self.lanes) > MAX_LANES:
            raise SystemExit(f"{self.jobs_file}: {len(self.lanes)} lanes {self.lanes}; the queue runs one or two")
        self.fraction = LANE_FRACTIONS[len(self.lanes)] if gpu_mem_fraction is None else float(gpu_mem_fraction)
        if not (0 < self.fraction <= 1):
            raise SystemExit(f"--gpu-mem-fraction {self.fraction} must be in (0, 1]")
        self.full_commit = None
        self.rows: list[dict] = []
        self.done: set[str] = set()          # job_ids with no further attempt in this run
        self.fatal: str | None = None

    # -- paths ---------------------------------------------------------------------------------

    @property
    def queue_rel(self) -> str:
        """The queue folder relative to the repo: results/dev_lk_push/queue/<name>."""
        return f"results/dev_lk_push/queue/{self.name}"

    @property
    def exits_path(self) -> Path:
        """exits.csv of this queue in the worktree."""
        return self.worktree / self.queue_rel / "exits.csv"

    @property
    def stop_path(self) -> Path:
        """The STOP file: while it exists, nothing new starts."""
        return self.logs / "STOP"

    # -- checks --------------------------------------------------------------------------------

    def prepare(self, dry_run: bool = False) -> None:
        """Every check before the first start; then read exits.csv and save the jobs file copy."""
        if not NAME_RE.match(self.name):
            raise SystemExit(f"queue name {self.name!r} must use a-z, 0-9 and '_' (give --name)")
        for other in (self.worktree, self.clone):
            if other is not None and _inside(self.logs, other):
                raise SystemExit(f"--logs {self.logs} is inside {other}; job console output stays outside the repo")
        if self.clone is not None:
            if self.clone == self.worktree or _inside(self.clone, self.worktree) or _inside(self.worktree, self.clone):
                raise SystemExit("--clone and --worktree must be two separate folders")
            if not (self.clone / "results").is_dir():
                raise SystemExit(f"--clone {self.clone} has no results/ folder")
        if self.stop_path.exists():
            raise SystemExit(f"{self.stop_path} exists; remove it to start the queue")
        others = other_queues()
        if others:
            raise SystemExit("another push queue runs on this machine: "
                             + "; ".join(f"pid {p}: {c}" for p, c in others))
        self.full_commit = check_worktree(self.worktree, self.commit)
        outer = any(is_outer(j.argv) for j in self.jobs if isinstance(j.argv, list))
        freeze = outer and self.allow_outer and outer_freeze_ok(self.worktree, self.full_commit)
        for job in self.jobs:
            try:
                job.script = check_argv(job.argv, self.allow_outer, freeze)
            except SystemExit as e:
                raise SystemExit(f"job {job.job_id}: {e}") from None
            if not (self.worktree / job.argv[0]).is_file():
                raise SystemExit(f"job {job.job_id}: {job.argv[0]} does not exist at commit {self.full_commit}")
        tags = [target_of(j.argv)[1] for j in self.jobs]
        if len(set(tags)) != len(tags):
            raise SystemExit(f"{self.jobs_file}: two jobs write one run folder (the same --out-tag)")
        self.rows = read_exits_rows(self.exits_path)
        if self.clone is not None and (self.clone / self.queue_rel).exists() and not self.exits_path.exists():
            raise SystemExit(f"{self.clone / self.queue_rel} exists, but this worktree has no such queue; "
                             "pick another --name")
        for job in self.jobs:
            job.rows = sorted((r for r in self.rows if r["job_id"] == job.job_id), key=lambda r: int(r["attempt"]))
            if job.rows:
                first = drop_opt(json.loads(job.rows[0]["argv"]), "--gpu-mem-fraction")
                if first != job.argv:
                    raise SystemExit(f"job {job.job_id} changed after it started (exits.csv has {first}); give the "
                                     "new version a new job_id and --out-tag")
                continue
            rel = rel_run_dir(job.argv)
            for root in (self.worktree, self.clone):
                if root is not None and (root / rel).exists():
                    raise SystemExit(f"job {job.job_id}: {root / rel} already exists, and this queue never ran the "
                                     "job; pick a new --out-tag")
        for job in self.jobs:
            # C3 refuses a resume at another commit, so the queue does too (before any start).
            last = job.rows[-1] if job.rows else None
            if last is not None and last.get("commit") not in ("", None, self.full_commit):
                nxt = self.plan(job)
                if nxt is not None and get_opt(nxt[0], "--out-tag") == get_opt(json.loads(last["argv"]), "--out-tag"):
                    raise SystemExit(f"job {job.job_id} ran at commit {last['commit']}; a resume needs that commit. "
                                     "Run it from a worktree at that commit, or give it a new job_id and --out-tag")
        if not dry_run:
            self.logs.mkdir(parents=True, exist_ok=True)
            push_io.atomic_write(self.worktree / self.queue_rel / "jobs.csv", self.jobs_file.read_bytes())
            if not self.exits_path.exists():
                write_exits_rows(self.exits_path, [])

    # -- planning ------------------------------------------------------------------------------

    def plan(self, job: Job) -> tuple[list[str], str] | None:
        """(argv, reason) of the job's next attempt, or None when it has no further attempt."""
        if job.job_id in self.done:
            return None
        if not job.rows:
            return job.argv + ["--gpu-mem-fraction", f"{self.fraction:g}"], "first attempt"
        last = job.rows[-1]
        code = int(float(last["exit_code"])) if str(last.get("exit_code", "")).strip() else None
        retry, reason, argv = retry_decision(job.script, json.loads(last["argv"]), code, retries_spent(job.rows[:-1]),
                                             free_reason(last), len(job.rows))
        return (argv, reason) if retry else None

    def next_job(self, lane: str) -> tuple[Job, list[str], str] | None:
        """The next attempt of a lane: (job, argv, reason), or None when the lane is done."""
        for job in self.jobs:
            if job.lane != lane or job.job_id in self.done:
                continue
            p = self.plan(job)
            if p is None:
                self.done.add(job.job_id)
                continue
            return job, p[0], p[1]
        return None

    # -- running -------------------------------------------------------------------------------

    def say(self, msg: str) -> None:
        """One console line of the queue (never a job's output)."""
        print(f"[{_stamp()}] {msg}", flush=True)

    def gate(self, running: dict, last_start: float) -> tuple[str, str] | None:
        """Why no job may start now, as (key, text), or None. In order: the start gap, other GPU
        jobs, free RAM. The key changes only when the reason does (it decides what is printed)."""
        if self.clock() - last_start < self.start_gap:
            return "gap", f"the start gap ({self.start_gap:g} s between two starts)"
        jobs = foreign_gpu_jobs([a.proc.pid for a in running.values()], self.wait_for)
        if jobs:
            return (f"gpu {sorted(p for p, _ in jobs)}",
                    "another GPU job is alive: " + "; ".join(f"pid {p}: {c}" for p, c in jobs[:4]))
        free = free_ram_gb()
        if free < self.min_free_gb:
            return "ram", f"free RAM {free:.1f} GiB < {self.min_free_gb:g} GiB"
        return None

    def save(self) -> None:
        """Write exits.csv (every row of this queue, in start order)."""
        write_exits_rows(self.exits_path, self.rows)

    def copy(self, argvs=()) -> None:
        """With --clone: copy the queue folder and the run folders of ``argvs`` into the clone."""
        if self.clone is None:
            return
        for rel in [rel_run_dir(a) for a in argvs] + [self.queue_rel]:
            copy_tree(self.worktree, self.clone, rel)

    def start(self, lane: str, job: Job, argv: list[str], reason: str) -> Attempt:
        """Start one attempt of ``job``: its exits.csv row first, then the process."""
        number = len(job.rows) + 1
        log_path = self.logs / f"stdout_{job.job_id}_{number}.txt"
        row = {"job_id": job.job_id, "attempt": number, "start": _utc_now(), "end": "", "exit_code": "",
               "argv": json.dumps(argv), "lane": lane, "commit": self.full_commit,
               "out_tag": get_opt(argv, "--out-tag"), "eval_batch": eval_batch_of(job.script, argv),
               "reason": reason, "decision": "", "stdout": log_path.name,
               "fits_before": fit_rows(self.worktree, argv), "fits_after": "", "ended_by": ""}
        job.rows.append(row)
        self.rows.append(row)
        self.save()
        env = {**os.environ, "PYTHONUNBUFFERED": "1"}
        log = open(log_path, "ab")
        try:
            proc = subprocess.Popen([self.python, *argv], cwd=self.worktree, stdout=log, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL, env=env)
        except OSError:
            log.close()
            row.update(end=_utc_now(), decision="could not start the process")
            self.save()
            raise
        self.say(f"lane {lane}: start {job.job_id} attempt {number} (pid {proc.pid}; {reason}): {' '.join(argv)}")
        return Attempt(job, row, argv, proc, log, self.clock())

    def finish(self, lane: str, att: Attempt, code: int | None, note: str = "") -> None:
        """Record the end of an attempt, decide its retry and copy its outputs.

        ``note``: why the queue ended it (Ctrl+C). An attempt that ends while the STOP file exists
        counts as ended by it (a pause: the user ends the job's python after creating STOP).
        """
        att.log.close()
        ended = "Ctrl+C" if note else "the STOP file" if self.stop_path.exists() else ""
        att.row.update(end=_utc_now(), exit_code="" if code is None else int(code),
                       fits_after=fit_rows(self.worktree, att.argv), ended_by=ended)
        retry, decision, _ = retry_decision(att.job.script, att.argv, code, retries_spent(att.job.rows[:-1]),
                                            free_reason(att.row), len(att.job.rows))
        if retry and (note or self.stop_path.exists() or self.fatal):
            decision = f"{decision}; not started: {note or ('STOP file' if self.stop_path.exists() else 'stopped')}"
        att.row["decision"] = decision
        self.save()
        self.copy([att.argv])
        mins = (self.clock() - att.t0) / 60
        self.say(f"lane {lane}: {att.job.job_id} attempt {att.row['attempt']} exit {code} after {mins:.1f} min; "
                 f"{decision}")

    def run(self) -> int:
        """Run every job (see the module docstring). Returns 0, or 1 if the worktree changed."""
        self.prepare()
        self.say(f"queue {self.name}: {len(self.jobs)} jobs in lanes {self.lanes}, worktree {self.worktree} at "
                 f"{self.full_commit}, --gpu-mem-fraction {self.fraction:g}, RAM gate {self.min_free_gb:g} GiB")
        running: dict[str, Attempt] = {}
        last_start, last_wait, last_said = -math.inf, None, -math.inf
        try:
            while True:
                for lane, att in list(running.items()):
                    code = att.proc.poll()
                    if code is not None:
                        del running[lane]
                        self.finish(lane, att, code)
                stopping = self.fatal is not None or self.stop_path.exists()
                ready = [] if stopping else [(lane, n) for lane in self.lanes if lane not in running
                                             for n in [self.next_job(lane)] if n is not None]
                if not ready and not running:
                    break
                if ready:
                    why = self.gate(running, last_start)
                    if why is None:
                        try:
                            check_worktree(self.worktree, self.full_commit)
                        except SystemExit as e:
                            self.fatal = str(e)
                            self.say(f"stopping: {e}")
                            continue
                        lane, (job, argv, reason) = ready[0]
                        running[lane] = self.start(lane, job, argv, reason)
                        last_start, last_wait = self.clock(), None
                        continue
                    if why[0] != last_wait or self.clock() - last_said >= WAIT_REPEAT_S:
                        self.say(f"waiting: {why[1]}")
                        last_wait, last_said = why[0], self.clock()
                self.sleep(self.poll)
        except KeyboardInterrupt:
            for lane, att in running.items():
                code = kill_tree(att.proc.pid)
                waited = att.proc.wait()
                self.finish(lane, att, waited if code is None else code, note="queue stopped by Ctrl+C")
            raise
        finally:
            self.copy([j.argv for j in self.jobs] + [json.loads(r["argv"]) for r in self.rows])
        self.summary()
        return 1 if self.fatal else 0

    def summary(self) -> None:
        """One console line per job: its attempts and its last exit code."""
        for job in self.jobs:
            last = job.rows[-1] if job.rows else None
            code = "?" if last is None or str(last["exit_code"]) == "" else last["exit_code"]
            state = "not started" if last is None else f"attempts {len(job.rows)}, last exit {code}"
            self.say(f"{job.job_id} (lane {job.lane}): {state}")

    def dry_run(self) -> None:
        """Check everything and print the next attempt of each job; start and write nothing."""
        self.prepare(dry_run=True)
        for job in self.jobs:
            p = self.plan(job)
            nxt = "nothing (finished)" if p is None else f"{p[1]}: {' '.join(p[0])}"
            self.say(f"{job.job_id} (lane {job.lane}): {nxt}")


# ---------------------------------------------------------------------------------------------
# CLI


def build_parser() -> argparse.ArgumentParser:
    """The command-line arguments of push_queue.py."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", required=True, help="jobs file (CSV: job_id, lane, argv as a JSON list)")
    ap.add_argument("--worktree", required=True, help="detached git worktree at --commit; jobs run there")
    ap.add_argument("--commit", required=True, help="the commit the worktree must be at")
    ap.add_argument("--logs", required=True,
                    help="folder outside the repo for stdout_<job>_<attempt>.txt and the STOP file")
    ap.add_argument("--clone", default=None, help="the main clone: run folders are copied there after each attempt")
    ap.add_argument("--name", default=None, help="queue name: results/dev_lk_push/queue/<name>/ (default: the jobs "
                                                 "file name)")
    ap.add_argument("--gpu-mem-fraction", type=float, default=None,
                    help="passed to every job (default: 12/16 for one lane, 7/16 for two)")
    ap.add_argument("--min-free-gb", type=float, default=MIN_FREE_GB, help="GiB of free RAM before each start")
    ap.add_argument("--poll", type=float, default=30.0, help="seconds between checks")
    ap.add_argument("--start-gap", type=float, default=180.0, help="seconds between two starts")
    ap.add_argument("--allow-outer", action="store_true",
                    help="allow --outer-after-f2 jobs (S5; also needs freeze_F2.json committed)")
    ap.add_argument("--wait-for", nargs="+", default=[],
                    help="extra regular expressions: a process whose command line matches one blocks every start")
    ap.add_argument("--python", default=None, help="python for the jobs (default: this one)")
    ap.add_argument("--dry-run", action="store_true", help="check everything and print the plan; run nothing")
    ap.add_argument("--copy-only", action="store_true", help="only copy this queue's outputs into --clone")
    return ap


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; returns the exit code."""
    args = build_parser().parse_args(argv)
    q = Queue(args.jobs, args.worktree, args.commit, args.logs, name=args.name, clone=args.clone,
              gpu_mem_fraction=args.gpu_mem_fraction, min_free_gb=args.min_free_gb, poll=args.poll,
              start_gap=args.start_gap, allow_outer=args.allow_outer, wait_for=args.wait_for, python=args.python)
    if args.dry_run:
        q.dry_run()
        return 0
    if args.copy_only:
        if q.clone is None or not (q.clone / "results").is_dir():
            raise SystemExit("--copy-only needs --clone with a results/ folder")
        q.rows = read_exits_rows(q.exits_path)
        q.copy([j.argv for j in q.jobs] + [json.loads(r["argv"]) for r in q.rows])
        return 0
    try:
        return q.run()
    except KeyboardInterrupt:
        print("queue stopped by Ctrl+C; its running jobs were ended and recorded", flush=True)
        return 130


if __name__ == "__main__":
    sys.exit(main())
