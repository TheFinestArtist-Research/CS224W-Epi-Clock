"""Sealed output format, guards and readers of the GNN push (S0 component C3).

The push (reports/plan/plan_gnn_push.md; protocol_p1.md section 8, the F1a entry) tunes every
clock on inner validation rows only. Its runs write only under results/dev_lk_push/<kind>/<tag>/,
where the folder name is the --out-tag without its leading "_":

  kind   runs    S1-S4 runs (``train_gnn.py --val-only``, ``matched_enet.py``)
         smoke   time and memory only (``--smoke``): config.json and smoke.csv
         outer   S5 runs after F2 (``--outer-after-f2``)

A run folder of kind runs holds exactly these files (kind outer adds the outer_* files):

  config.json                  args, mode, git commit, clean-tree flag, shared-list sha256,
                               start and end time; written at the start, ``finished`` at the end
  configs.csv                  one row per (config_id, arm): model, family, arch, residual, k,
                               threshold, max_degree, settings (JSON), and the planned units
  inner/s{S}_f{F}_r{R}.csv.gz  SampleID, config_id, arm, rep, pred (years, "%.5f")
  rows/s{S}_f{F}_r{R}.csv      SampleID, cohort, DatasetID, Platform, age (the va rows)
  inner_fits.csv               one row per fit: FIT_COLUMNS, then any extra info columns
  outer_s{S}_f{F}.csv.gz       kind outer only: SampleID, config_id, arm, rep, pred

S is the fold seed (lso_s<S>), F the outer fold and R the inner rotation. "cohort" is the merged
cohort label (``data.study_groups``, the LSO unit), not the DatasetID.

config_id. One config is one model recipe: every resolved knob and every run-level flag that
changes a fit (``resolved_settings``), hashed by ``config_id``. The graph kind is not in it, so
the four arms of one config (real, rewired, ER, empty) share a config_id; ``arm`` names the
graph kind ("none" for the MLP, ElasticNet and LightGBM). Labels and plan flags (stage, family,
--out-tag, --reps, --seeds, ...) are not in it either, so the S4 reps and the S5 refit of a config
have the config_id of its S1-S3 fit. Nor are resource settings (the device, the GPU memory cap and
the eval batch): they change how a fit runs, not the recipe, so a retry with half the eval batch
is the same config (each fit row keeps its eval batch as a cost column). A new flag is in the hash
unless it is listed in ``ID_EXCLUDED``: a flag that does not change a fit then only splits a config
in two, which is safe; leaving out a flag that does change it would merge two different fits.

The F2 freeze. results/dev_lk_push/freeze_F2.json is written once, by ``write_freeze``
(``push_select.py --freeze``), and read only through ``read_freeze``, which checks it:

  format        FREEZE_FORMAT (1)
  commit        the 40-hex commit of the frozen code
  frozen_at     UTC time of the freeze
  sha256        {path: sha256} of every frozen file, paths relative to results/dev_lk_push/:
                ``FREEZE_FILES`` (registry.csv and C10's winners.csv, blend_w.csv and
                frozen_rstar.json) and each S5 --fold-models file
  fold_models   the paths (keys of sha256) of the files an S5 run may take as --fold-models;
                selection/winners.csv is always one of them (matched_enet reads its menet rows)
  runs          the run tags of the registry (from frozen_rstar.json)
  frozen_rstar  frozen_rstar.json's ``rstar`` (with its config_id), or None
  frozen_w      frozen_rstar.json's ``w``, or None
  frozen_enet   frozen_rstar.json's ``frozen_enet`` (for the record), or None

freeze_F2.json is committed after F2, so S5 runs and the scoring run at a later commit. The S5
commit rule (``s5_code_problems``, ``check_s5_code``) accepts the frozen commit or a later commit
on top of it that changes only push outputs, logs and documents (``S5_ALLOWED_CHANGES``). Every
S5 step uses it: train_gnn's and matched_enet's --outer-after-f2, the queue and push_score.

Guards. Every write is atomic (temp file, then ``os.replace``). Per fit the order is: the rows
file of the unit, then the predictions, then the inner_fits.csv row, so a fit listed there always
has its predictions (``done_keys`` is the resume key). No column may be named like a test metric
(``check_columns``), no written SampleID may be in the outer test fold
(``assert_no_outer_test_rows``; the test fold is given by SampleID, so the check cannot compare
IDs with row positions), and every SampleID written for a unit is one of its va rows.
``check_push_folder`` refuses any folder outside results/dev_lk_push/, a folder that holds an
earlier run unless --resume, and kind outer while results/dev_lk_push/freeze_F2.json is absent;
``start_run`` refuses a resume with other args (a smaller eval batch aside, outside S5) or another
commit.

Readers for the inner selection (C10): ``load_inner`` (a long table joined with rows/),
``inner_scores`` (cohort-mean and pooled MAE in years per fold seed, fold, config, arm and rep)
and ``ensemble`` (the mean of the predictions in years over the model-seed reps).

Nothing here computes, prints or writes a metric on outer-test rows.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import math
import os
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from config import AGENT_DIR, RESULTS_DIR

KINDS = ("runs", "smoke", "outer")
MODES = {"runs": "val_only", "smoke": "smoke", "outer": "outer_after_f2"}
TAG_RE = re.compile(r"^_[a-z]{2}_[a-z0-9_]+$")       # AGENTS.md "Results": _<initials>_<topic>
UNIT_RE = re.compile(r"^s(\d+)_f(\d+)_r(\d+)$")
OUTER_RE = re.compile(r"^outer_s(\d+)_f(\d+)\.csv\.gz$")
TMP_RE = re.compile(r"^\..+\.\d+\.tmp$")              # atomic_write's temp files

# Column names that would hold a test metric. ``check_columns`` also refuses any name with the
# word "test", "te" (train_gnn's key of the outer test rows) or "outer" in it (test_mae, n_test,
# "Test MAE", test1, mae_te, outer_mae), but not words like "latest" or "rate".
FORBIDDEN_COLUMNS = frozenset({"test_mae", "n_test"})
_TEST_WORD = re.compile(r"(?i)(^|[^a-z])(test|te|outer)([^a-z]|$)")

ROWS_COLUMNS = ("SampleID", "cohort", "DatasetID", "Platform", "age")
PRED_COLUMNS = ("SampleID", "config_id", "arm", "rep", "pred")
CONFIG_COLUMNS = ("config_id", "arm", "model", "family", "arch", "residual", "k", "threshold", "max_degree",
                  "settings", "fold_units", "rotations", "reps")
# One fit; the resume key.
KEY_COLUMNS = ("fold_seed", "fold", "rotation", "rep", "config_id", "arm")

# inner_fits.csv and registry.csv, one row per fit (s0_spec.md section 4). Extra info columns
# (for example ``val_mae`` or ``rel_gate`` from train_gnn) follow, in name order.
FIT_COLUMNS = (
    # run
    "stage", "run_tag", "commit", "family",
    # config
    "config_id", "arm", "model", "arch", "residual", "k", "threshold", "max_degree", "settings",
    # unit
    "fold_seed", "fold", "rotation", "rep",
    # outcome
    "status", "attempts",
    # rows
    "n_train", "n_val", "n_val_cohorts",
    # inner score, years, this rotation only (xsel: amendment 11, filled by the fitting code)
    "val_mae_pooled", "val_mae_cohort", "val_mae_cohort_xsel",
    # fit (best epoch or boosting round; alpha for the matched ElasticNet)
    "best_epoch", "epochs_run", "alpha", "alpha_index", "at_grid_edge", "converged", "n_nonzero",
    # graph
    "n_edges", "mean_degree", "n_isolated",
    # cost: gpu_min = (time_s + prep_s / models_sharing_prep) / 60
    "time_s", "prep_s", "models_sharing_prep", "gpu_min", "gpu_peak_alloc_gb", "gpu_peak_reserved_gb",
    "eval_batch",
    # time (UTC, from the writer)
    "finished_at",
)
# Columns the writer fills itself. A caller's info may repeat them only with the same value.
_OWNED = ("stage", "run_tag", "commit", "family", "config_id", "arm", "model", "arch", "residual", "k",
          "threshold", "max_degree", "settings", "fold_seed", "fold", "rotation", "rep", "status", "attempts",
          "n_val", "n_val_cohorts", "val_mae_pooled", "val_mae_cohort", "finished_at")
_STRING_COLUMNS = ("SampleID", "config_id", "arm", "model", "family", "arch", "stage", "run_tag", "commit",
                   "settings", "status", "cohort", "DatasetID", "Platform", "finished_at")

# Fit outcomes (amendment 8: in push mode a failed fit gets a row with its status, and the run goes
# on). The registry adds not_run (a planned fit that never ran) and smoke (a smoke-test row).
FIT_STATUSES = ("ok", "exit_3", "exit_4", "exit_5", "exit_6", "exit_other")
STATUSES = FIT_STATUSES + ("not_run", "smoke")

# smoke.csv: time and memory only (C4). config_id and arm are allowed too (they hold no score).
SMOKE_COLUMNS = ("model", "arch", "k", "hidden", "layers", "batch", "eval_batch", "n_edges", "mean_degree",
                 "prep_s", "time_s", "epochs_run", "sec_per_epoch", "gpu_peak_alloc_gb", "gpu_peak_reserved_gb",
                 "ram_peak_gb", "exit_code")
SMOKE_OPTIONAL = ("config_id", "arm")

# Deterministic fits: their "3-seed ensemble" is rep 0 alone (Q6; the matched ElasticNet).
DETERMINISTIC_ARCHS = ("menet",)

# Keys that never enter config_id: which fits run (not how; push runs are LSO only, and
# matched_enet's --fold-seeds and --grid name units and a grid file whose row values enter on
# their own), labels and modes, run control, resource settings (hardware, memory, the eval batch
# of the neural nets' predictions), a path (the shared list enters through its sha256), and the
# identifiers of one fit or arm. Everything else that ``resolved_settings`` gets is hashed.
ID_EXCLUDED = frozenset({
    "models", "protocols", "seeds", "fold_seeds", "folds", "rotations", "reps", "fold_models", "grid",
    "family", "stage", "out_tag", "label_secondary", "val_only", "smoke", "outer_after_f2",
    "resume", "overwrite", "plot_only", "summarize_only", "final",
    "device", "gpu_mem_fraction", "eval_batch",
    "shared_ids",
    "model", "arm", "graph", "fold_seed", "fold", "rotation", "rep", "seed", "config_id",
})
ID_REQUIRED = ("arch", "residual", "k")
# Args a resume may change (``start_run``): a smaller eval batch after an evaluation
# out-of-memory stop (push_queue's exit-6 retry). Not in an S5 run: F2 froze its predictions.
RESUME_MAY_CHANGE = ("eval_batch",)


class SealedError(AssertionError):
    """A sealed-mode guard failed (a test-like column, an outer-test row, or a row mix-up)."""


def exit_status(code: int) -> str:
    """The status of an exit code: 0 -> ok; 3-6 (train_gnn's EXIT_* codes) -> exit_<code>;
    any other code -> exit_other."""
    code = int(code)
    if code == 0:
        return "ok"
    return f"exit_{code}" if code in (3, 4, 5, 6) else "exit_other"


# ---------------------------------------------------------------------------------------------
# Paths


def push_root() -> Path:
    """results/dev_lk_push/ (read at call time, so tests can move ``RESULTS_DIR``)."""
    return RESULTS_DIR / "dev_lk_push"


def freeze_path() -> Path:
    """results/dev_lk_push/freeze_F2.json: written at F2; the S5 path and push_score need it."""
    return push_root() / "freeze_F2.json"


def registry_path() -> Path:
    """results/dev_lk_push/registry.csv, written only by ``push_registry.py collect``."""
    return push_root() / "registry.csv"


def check_tag(tag: str) -> str:
    """Return ``tag`` if it has the form _<initials>_<topic> (lower case), else stop."""
    if not isinstance(tag, str) or not TAG_RE.match(tag):
        raise SystemExit(f"--out-tag {tag!r} must look like _<initials>_<topic> (lower-case letters, digits and "
                         "_), e.g. _lk_s1_enet")
    return tag


def run_dir(kind: str, tag: str) -> Path:
    """results/dev_lk_push/<kind>/<tag without its leading _>/ for kind runs, smoke or outer."""
    if kind not in KINDS:
        raise SystemExit(f"unknown push folder kind {kind!r}; choose from {KINDS}")
    return push_root() / kind / check_tag(tag).lstrip("_")


def unit_name(fold_seed: int, fold: int, rotation: int) -> str:
    """'s0_f1_r2': the file stem of one inner unit (fold seed, outer fold, rotation)."""
    return f"s{int(fold_seed)}_f{int(fold)}_r{int(rotation)}"


def locate(out) -> tuple[str, str]:
    """(kind, tag) of a push run folder; stop if it is not results/dev_lk_push/<kind>/<name>/."""
    out, root = Path(out), push_root()
    try:
        rel = out.resolve().relative_to(root.resolve())
    except ValueError:
        raise SystemExit(f"{out} is outside {root}: push runs write and read only under "
                         "results/dev_lk_push/<runs|smoke|outer>/<tag>/") from None
    if len(rel.parts) != 2 or rel.parts[0] not in KINDS:
        raise SystemExit(f"{out} is not a push run folder: expected results/dev_lk_push/<runs|smoke|outer>/<tag>/")
    return rel.parts[0], check_tag("_" + rel.parts[1])


# ---------------------------------------------------------------------------------------------
# Guards


def check_columns(columns) -> None:
    """Stop with SealedError if a column name could hold a test metric."""
    bad = [c for c in columns if str(c) in FORBIDDEN_COLUMNS or _TEST_WORD.search(str(c))]
    if bad:
        raise SealedError(f"sealed outputs cannot have the column(s) {bad}: no test metric is computed or written "
                          "before F2")


def _id_values(ids) -> list:
    """The IDs as a plain list (numpy and pandas values become Python ones)."""
    if ids is None:
        return []
    return ids.tolist() if hasattr(ids, "tolist") else list(ids)


def _id_kind(values: list) -> str | None:
    """'id' if every value is a string (SampleIDs), 'position' if every value is an integer
    (row positions), 'mixed' otherwise, and None for no values."""
    if not values:
        return None
    if all(isinstance(x, str) for x in values):
        return "id"
    if all(isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_)) for x in values):
        return "position"
    return "mixed"


def _id_set(ids) -> set[str]:
    """The IDs as a set of strings (row positions and SampleIDs alike)."""
    return {str(x) for x in _id_values(ids)}


def assert_no_outer_test_rows(ids, te_ids) -> None:
    """Stop with SealedError if any of ``ids`` is in the outer test fold ``te_ids``.

    Both must be SampleIDs or both row positions: SampleIDs compared with positions never
    overlap, so the check would pass without checking anything.
    """
    a, b = _id_values(ids), _id_values(te_ids)
    kinds = {_id_kind(a), _id_kind(b)} - {None}
    if len(kinds) > 1 or "mixed" in kinds:
        raise SealedError(f"assert_no_outer_test_rows compares {' with '.join(sorted(kinds))}: give both as "
                          "SampleIDs or both as row positions")
    both = {str(x) for x in a} & {str(x) for x in b}
    if both:
        raise SealedError(f"{len(both)} outer-test row(s) would be used or written, e.g. {sorted(both)[:3]}")


def require_freeze(kind: str) -> None:
    """Stop for kind outer (S5: outer-test predictions) unless the F2 freeze file exists.

    This only checks that F2 has happened; the S5 path (C4, C8) also checks the freeze file
    (``read_freeze``), its --fold-models file and the S5 commit rule (``check_s5_code``).
    """
    if kind == "outer" and not freeze_path().exists():
        raise SystemExit(f"push runs of kind outer (S5, --outer-after-f2) write outer-test predictions and run "
                         f"only after F2; {freeze_path()} does not exist")


def check_push_folder(out, resume: bool) -> str:
    """Stop unless ``out`` is a push run folder that this run may write. Returns its kind.

    Refused: any folder outside results/dev_lk_push/<runs|smoke|outer>/<tag>/; kind outer (S5
    writes outer-test predictions) while results/dev_lk_push/freeze_F2.json is absent; a folder
    that holds files of an earlier run, unless ``resume``; and with ``resume``, files without a
    config.json (not a push run that can be continued). With ``resume``, ``start_run`` then
    checks that the args and the commit are the same. The temp files of an unfinished atomic
    write (``TMP_RE``, left by a run killed inside one) do not count: they are never data.
    """
    out = Path(out)
    kind, tag = locate(out)
    require_freeze(kind)
    if out.exists() and not out.is_dir():
        raise SystemExit(f"{out} exists and is not a folder")
    files = sorted(p for p in out.rglob("*") if p.is_file() and not TMP_RE.match(p.name)) if out.exists() else []
    if not files:
        return kind
    names = ", ".join(p.relative_to(out).as_posix() for p in files[:3]) + (", ..." if len(files) > 3 else "")
    where = f"results/dev_lk_push/{kind}/{out.name}"
    if not resume:
        raise SystemExit(f"{where} already holds outputs of an earlier run ({names}). Add --resume to continue it "
                         "with the same args and commit, or pick a new --out-tag.")
    if not (out / "config.json").exists():
        raise SystemExit(f"{where} holds files ({names}) but no config.json, so it is not a push run that "
                         "--resume can continue. Pick a new --out-tag.")
    return kind


# ---------------------------------------------------------------------------------------------
# config_id


def _canon(v):
    """A JSON-ready canonical copy of a settings value: every number becomes a float.

    So 150 and 150.0 hash alike, and numpy scalars equal Python ones. A NaN or an unknown
    type stops, because it would hash to something that cannot be compared or read back.
    """
    if v is None or isinstance(v, str):
        return v
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, float, np.integer, np.floating)):
        x = float(v)
        if not math.isfinite(x):
            raise ValueError(f"settings value {v!r} is not finite")
        return x
    if isinstance(v, Path):
        return v.as_posix()
    if isinstance(v, (list, tuple)):
        return [_canon(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _canon(x) for k, x in v.items()}
    raise TypeError(f"settings value {v!r} of type {type(v).__name__} cannot enter config_id")


def canonical_json(resolved: dict) -> str:
    """The canonical JSON text of a settings dict (sorted keys, numbers as floats, no spaces)."""
    return json.dumps(_canon(dict(resolved)), sort_keys=True, separators=(",", ":"), allow_nan=False)


def config_id(resolved: dict) -> str:
    """The first 10 hex digits of sha1 over the canonical JSON of a config's resolved settings.

    ``resolved`` holds every knob after ``model_args`` and every run-level flag that changes a
    fit, plus ``arch`` and ``residual`` (see ``resolved_settings``). It must not hold the graph
    kind or any unit, label or plan key (``ID_EXCLUDED``): the four arms of a config, its reps
    and its S5 refit share one config_id.
    """
    bad = sorted(set(resolved) & ID_EXCLUDED)
    if bad:
        raise ValueError(f"config_id: {bad} name a fit, an arm, a label or the plan, not a config; leave them out "
                         "(resolved_settings does)")
    missing = [k for k in ID_REQUIRED if k not in resolved]
    if missing:
        raise ValueError(f"config_id: the resolved settings need {missing}")
    return hashlib.sha1(canonical_json(resolved).encode()).hexdigest()[:10]


def resolved_settings(margs, *, arch: str, residual: bool, shared_sha256: str | None) -> dict:
    """The settings that define a config, for ``config_id``.

    ``margs`` is the Namespace (or dict) of one model after ``train_gnn.model_args``: run-level
    flags with the model's ``@key=value`` settings applied. Every key is kept except
    ``ID_EXCLUDED``. ``arch`` and ``residual`` come from the model name (its graph kind is the
    arm, not part of the config). ``shared_sha256`` is the sha256 of the shared-sample list
    (None for no drop): the list changes the training and va rows, its path does not.
    """
    values = dict(margs) if isinstance(margs, dict) else dict(vars(margs))
    out = {k: v for k, v in values.items() if k not in ID_EXCLUDED}
    out.update(arch=str(arch), residual=bool(residual), shared_sha256=shared_sha256)
    return out


def compact_settings(model: str, resolved: dict) -> str:
    """JSON of the model's own ``@key=value`` settings, with their resolved values (fit rows)."""
    raw = dict(item.partition("=")[::2] for item in model.partition("@")[2].split(",") if item)
    return json.dumps(_canon({k: resolved.get(k, v) for k, v in raw.items()}), sort_keys=True,
                      separators=(",", ":"))


# ---------------------------------------------------------------------------------------------
# Git state and config.json


def git_state(repo=None) -> dict:
    """The commit of ``repo`` (default: this clone), whether the tree matches it (``clean``), and
    ``diff_sha256``, which changes when uncommitted code changes.

    ``clean``: no tracked file is changed and src/ has no untracked file (new code a run could
    import). Other untracked files, such as new run outputs, do not count. ``diff_sha256``: the
    sha256 of ``git diff HEAD`` without results/third_party/, plus the paths and bytes of the
    untracked src/ files; it is the same for every clean tree.

    Tests replace this function with monkeypatch (the test seam), so they need no git.
    """
    repo = Path(repo or AGENT_DIR)

    def git(*args) -> bytes:
        try:
            r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True)
        except FileNotFoundError:
            raise SystemExit("git not found: push runs record their commit in config.json") from None
        if r.returncode != 0:
            raise SystemExit(f"git {' '.join(args)} failed in {repo}: {r.stderr.decode(errors='replace').strip()}")
        return r.stdout

    commit = git("rev-parse", "HEAD").decode().strip()
    changed = git("status", "--porcelain", "--untracked-files=no").decode().strip()
    new_code = sorted(p for p in git("ls-files", "--others", "--exclude-standard", "-z", "--", "src")
                      .decode().split("\0") if p)
    # The diff leaves out results/third_party/, the folder of the closed per-epoch logs (they are
    # also marked -diff), so no closed content enters it. It is hashed, never printed.
    h = hashlib.sha256(git("diff", "HEAD", "--no-ext-diff", "--no-textconv", "--", ".",
                           ":(exclude)results/third_party"))
    for p in new_code:
        h.update(b"\0" + p.encode() + b"\0" + (repo / p).read_bytes())
    return {"commit": commit, "clean": not changed and not new_code, "diff_sha256": h.hexdigest()}


def _utc_now() -> str:
    """The time now, UTC, e.g. '2026-10-31T15:04:05Z'."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _jsonable(obj):
    """A JSON round trip of ``obj`` (tuples become lists, Paths strings, numpy scalars numbers)."""
    def default(o):
        if isinstance(o, Path):
            return o.as_posix()
        if isinstance(o, (np.integer, np.floating, np.bool_)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(f"{o!r} of type {type(o).__name__} cannot go into config.json")

    return json.loads(json.dumps(obj, default=default))


def read_config(out) -> dict:
    """config.json of a push run folder."""
    return json.loads((Path(out) / "config.json").read_text(encoding="utf-8"))


def start_run(out, args, *, resume: bool, shared_sha256: str | None, mode: str | None = None) -> dict:
    """Check the folder and write config.json at the start of a run, with ``finished`` false.

    ``args`` is the run's Namespace or dict (all flags). With ``resume`` and an earlier
    config.json, the run continues only if every arg except ``resume`` is the same, and the
    commit, the uncommitted code (``diff_sha256``) and the shared list are the same; the resume
    is recorded. Only the eval batch may change (``RESUME_MAY_CHANGE``: a resource setting, not
    part of config_id), and not in an S5 run; the resume records it, and each fit row its own.
    Any other changed flag needs a new run with a new --out-tag. Returns the config dict.
    """
    out = Path(out)
    kind = check_push_folder(out, resume)
    args = _jsonable(dict(args) if isinstance(args, dict) else dict(vars(args)))
    state = git_state()
    path, now = out / "config.json", _utc_now()
    if resume and path.exists():
        cfg = read_config(out)
        free = ("resume",) + (RESUME_MAY_CHANGE if kind != "outer" else ())
        old = {k: v for k, v in cfg["args"].items() if k not in free}
        new = {k: v for k, v in args.items() if k not in free}
        diff = sorted(k for k in set(old) | set(new) if old.get(k, "<missing>") != new.get(k, "<missing>"))
        if diff:
            why = " (an S5 run keeps its eval batch: F2 froze its predictions)" if "eval_batch" in diff else ""
            raise SystemExit(f"--resume: this run's args differ from the stopped run's config.json in {diff}{why}. "
                             "Resume with the same args, or start a new run with a new --out-tag.")
        if (cfg["commit"], cfg.get("diff_sha256")) != (state["commit"], state["diff_sha256"]):
            raise SystemExit(f"--resume: the code differs from the stopped run's (commit {cfg['commit']}, "
                             f"now {state['commit']}; or uncommitted changes differ). Resume from the same "
                             "commit, or start a new run with a new --out-tag.")
        if cfg.get("shared_sha256") != shared_sha256:
            raise SystemExit("--resume: the shared-sample list differs from the stopped run's")
        entry = {"at": now, "clean": state["clean"]}
        entry.update({k: args.get(k) for k in RESUME_MAY_CHANGE if args.get(k) != cfg["args"].get(k)})
        cfg["resumes"] = cfg.get("resumes", []) + [entry]
        cfg.update(finished=False, finished_at=None)
    else:
        cfg = {"kind": kind, "mode": mode or MODES[kind], "run_tag": "_" + out.name, "stage": args.get("stage"),
               "family": args.get("family"), "commit": state["commit"], "clean": state["clean"],
               "diff_sha256": state["diff_sha256"], "shared_sha256": shared_sha256, "started_at": now,
               "finished_at": None, "finished": False, "resumes": [], "args": args}
    out.mkdir(parents=True, exist_ok=True)
    _write_json(path, cfg)
    return cfg


def finish_run(out) -> dict:
    """Set ``finished`` and the end time in config.json (the last write of a run)."""
    cfg = read_config(out)
    cfg.update(finished=True, finished_at=_utc_now())
    _write_json(Path(out) / "config.json", cfg)
    return cfg


# ---------------------------------------------------------------------------------------------
# The F2 freeze (format in the module docstring) and the S5 commit rule

FREEZE_FORMAT = 1
WINNERS_FILE = "selection/winners.csv"
# Files every freeze holds the sha256 of (paths relative to results/dev_lk_push/).
FREEZE_FILES = ("registry.csv", WINNERS_FILE, "selection/blend_w.csv", "selection/frozen_rstar.json")
FREEZE_KEYS = ("format", "commit", "frozen_at", "sha256", "fold_models", "runs", "frozen_rstar", "frozen_w",
               "frozen_enet")
# Paths that may change between the frozen commit and a later commit an S5 step runs from (such
# as the commit that adds freeze_F2.json): push outputs, logs and documents, never code or inputs.
# A file at the top of the repo may change only if it is Markdown (README.md, LOG.md, ...).
S5_ALLOWED_CHANGES = ("results/dev_lk_push/", "log/", "reports/", "docs/")
_HEX40 = re.compile(r"^[0-9a-f]{40}$")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


def sha256_file(path) -> str:
    """The sha256 of a file's bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _freeze_rel(path, root: Path) -> str:
    """``path`` relative to the push root ``root`` (POSIX); stop if it is not a file under it."""
    try:
        rel = Path(path).resolve().relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        raise SystemExit(f"{path} is outside {root}: every file frozen at F2 is under results/dev_lk_push/") from None
    if not (Path(root) / rel).is_file():
        raise SystemExit(f"{path} does not exist: it cannot be frozen")
    return rel


def check_freeze(doc, where: str = "freeze_F2.json") -> dict:
    """Stop unless ``doc`` has the freeze format of the module docstring. Returns ``doc``."""
    if not isinstance(doc, dict):
        raise SystemExit(f"{where} is not a JSON object")
    problems = []
    missing = [k for k in FREEZE_KEYS if k not in doc]
    if missing:
        problems.append(f"no {missing}")
    if doc.get("format") != FREEZE_FORMAT:
        problems.append(f"format {doc.get('format')!r}, not {FREEZE_FORMAT}")
    if not (isinstance(doc.get("commit"), str) and _HEX40.match(doc["commit"])):
        problems.append("'commit' is not a 40-hex commit")
    sha = doc.get("sha256")
    if not (isinstance(sha, dict) and all(isinstance(v, str) and _HEX64.match(v) for v in sha.values())):
        problems.append("'sha256' is not {path: 64-hex sha256}")
        sha = {}
    bad = [p for p in sha if p.startswith("/") or "\\" in p or ":" in p or ".." in p.split("/")]
    if bad:
        problems.append(f"paths {bad} are not relative to results/dev_lk_push/")
    lacking = [p for p in FREEZE_FILES if p not in sha]
    if lacking:
        problems.append(f"no sha256 of {lacking}")
    fm = doc.get("fold_models")
    if not (isinstance(fm, list) and WINNERS_FILE in fm and all(p in sha for p in fm)):
        problems.append(f"'fold_models' must list {WINNERS_FILE} and only files of 'sha256'")
    rstar, w = doc.get("frozen_rstar"), doc.get("frozen_w")
    if rstar is not None and not (isinstance(rstar, dict) and isinstance(rstar.get("config_id"), str)):
        problems.append("'frozen_rstar' is neither null nor an object with a config_id")
    if w is not None and not (isinstance(w, (int, float)) and not isinstance(w, bool) and 0.0 <= w <= 1.0):
        problems.append("'frozen_w' is neither null nor a number in [0, 1]")
    if not isinstance(doc.get("runs"), list):
        problems.append("'runs' is not a list")
    if problems:
        raise SystemExit(f"{where} is not a valid F2 freeze file: {'; '.join(problems)}")
    return doc


def read_freeze(root=None, check_files: bool = True) -> dict:
    """results/dev_lk_push/freeze_F2.json (or ``root``/freeze_F2.json), checked.

    Stops if the file is missing (F2 has not happened), is not in the freeze format
    (``check_freeze``), or, with ``check_files``, if a file it hashes is missing or differs.
    """
    root = Path(root) if root is not None else push_root()
    path = root / "freeze_F2.json"
    if not path.exists():
        raise SystemExit(f"this step runs only after F2: {path} does not exist")
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        raise SystemExit(f"{path} is not valid JSON ({e})") from None
    check_freeze(doc, str(path))
    if check_files:
        for rel, digest in doc["sha256"].items():
            f = root / rel
            if not f.is_file():
                raise SystemExit(f"{f} is missing; it was frozen at F2")
            if sha256_file(f) != digest:
                raise SystemExit(f"{f} differs from the file frozen at F2 (sha256 mismatch)")
    return doc


def write_freeze(commit: str, fold_models=(), root=None) -> dict:
    """Write freeze_F2.json (F2; once) for the frozen ``commit`` and return it.

    ``fold_models``: the S5 --fold-models files besides selection/winners.csv (files under
    results/dev_lk_push/). It records the sha256 of every file of ``FREEZE_FILES`` and of each
    fold-models file; frozen_rstar, frozen_w, frozen_enet and the runs come from
    selection/frozen_rstar.json (C10).
    """
    root = Path(root) if root is not None else push_root()
    path = root / "freeze_F2.json"
    if path.exists():
        raise SystemExit(f"{path} exists: F2 happens once")
    files = [_freeze_rel(root / rel, root) for rel in FREEZE_FILES]
    fm = list(dict.fromkeys([WINNERS_FILE] + [_freeze_rel(p, root) for p in fold_models]))
    record = json.loads((root / "selection" / "frozen_rstar.json").read_text(encoding="utf-8"))
    doc = {"format": FREEZE_FORMAT, "commit": commit, "frozen_at": _utc_now(),
           "sha256": {rel: sha256_file(root / rel) for rel in dict.fromkeys(files + fm)}, "fold_models": fm,
           "runs": sorted((record.get("inputs") or {}).get("runs", [])), "frozen_rstar": record.get("rstar"),
           "frozen_w": record.get("w"), "frozen_enet": record.get("frozen_enet")}
    check_freeze(doc)
    _write_json(path, doc)
    return doc


def check_frozen_fold_models(freeze: dict, path) -> str:
    """Stop unless the file ``path`` is one of the S5 --fold-models files frozen at F2 (the same
    sha256 as a file of ``freeze["fold_models"]``). Returns that frozen path."""
    digest = sha256_file(path)
    for rel in freeze["fold_models"]:
        if freeze["sha256"][rel] == digest:
            return rel
    raise SystemExit(f"--fold-models {path}: sha256 {digest[:12]}... is not a file frozen at F2 (fold_models in "
                     f"freeze_F2.json: {freeze['fold_models']})")


def s5_code_problems(frozen_commit: str, frozen: str | None, commit: str, ancestor: bool, changed) -> list[str]:
    """The S5 commit rule: problems (empty: none) if ``commit`` is not the frozen code.

    ``frozen``: the full hash of ``frozen_commit`` (None if the clone does not have it);
    ``ancestor``: ``frozen`` is ``commit`` or an ancestor of it; ``changed``: the paths that
    differ between them (None if unknown). The commit passes if it is the frozen commit, or a
    later commit on top of it that changes only push outputs, logs and documents
    (``S5_ALLOWED_CHANGES``, and Markdown files at the top of the repo).
    """
    if frozen is None:
        return [f"the frozen commit {frozen_commit} is not in this clone"]
    if commit == frozen:
        return []
    if not ancestor or changed is None:
        return [f"commit {commit[:12]} is not the frozen commit {frozen[:12]} or a later commit on top of it"]
    code = [p for p in changed if not (p.startswith(S5_ALLOWED_CHANGES) or ("/" not in p and p.endswith(".md")))]
    if code:
        return [f"files changed since the frozen commit {frozen[:12]}: {code[:5]}; S5 runs the frozen code and "
                "inputs"]
    return []


def commit_facts(frozen_commit: str, commit: str = "HEAD", repo=None) -> dict:
    """What the S5 commit rule needs from git (a test seam): ``frozen`` and ``commit`` (full
    hashes, or None if the clone does not have them), ``ancestor`` and ``changed`` (the paths that
    differ between the two, without results/third_party/; None if unknown)."""
    repo = Path(repo or AGENT_DIR)

    def git(*args) -> subprocess.CompletedProcess:
        """Run git in the repo (never raises on a git error)."""
        try:
            return subprocess.run(["git", "-C", str(repo), *args], capture_output=True)
        except FileNotFoundError:
            raise SystemExit("git not found: S5 steps check the frozen commit") from None

    def full(c: str) -> str | None:
        """The full hash of a commit, or None."""
        r = git("rev-parse", "--verify", "--quiet", f"{c}^{{commit}}")
        return r.stdout.decode().strip() if r.returncode == 0 else None

    frozen, head = full(frozen_commit), full(commit)
    ancestor = frozen is not None and head is not None and git("merge-base", "--is-ancestor", frozen,
                                                                head).returncode == 0
    changed = None
    if frozen is not None and head is not None:
        d = git("diff", "--name-only", "--no-renames", frozen, head, "--", ".", ":(exclude)results/third_party")
        changed = [x for x in d.stdout.decode().splitlines() if x] if d.returncode == 0 else None
    return {"frozen": frozen, "commit": head, "ancestor": ancestor, "changed": changed}


def check_s5_code(frozen_commit: str, commit: str = "HEAD", repo=None) -> str:
    """Stop unless ``commit`` (in ``repo``) passes the S5 commit rule (``s5_code_problems``).
    Returns the full frozen hash. The frozen commit itself, as a full hash, needs no git."""
    if commit == frozen_commit and _HEX40.match(str(commit)):
        return commit
    facts = commit_facts(frozen_commit, commit, repo)
    if facts["commit"] is None:
        raise SystemExit(f"commit {commit} is not in this clone")
    problems = s5_code_problems(frozen_commit, facts["frozen"], facts["commit"], facts["ancestor"], facts["changed"])
    if problems:
        raise SystemExit("; ".join(problems))
    return facts["frozen"]


# ---------------------------------------------------------------------------------------------
# Low-level writing


def atomic_write(path: Path, data: bytes) -> None:
    """Write ``data`` to a temp file next to ``path``, then move it into place in one step.

    A reader sees the old file or the new one, never half of one. On Windows a virus scanner
    can hold a new file for a moment, so a refused move is retried a few times.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    for attempt in range(10):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(0.1 * (attempt + 1))


def _write_json(path: Path, obj) -> None:
    """Atomic JSON write with "\\n" line ends."""
    atomic_write(path, (json.dumps(obj, indent=2) + "\n").encode())


def _fmt(v) -> str:
    """One CSV cell: '' for None or NaN, repr for floats (exact round trip), JSON for lists."""
    if v is None:
        return ""
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return "" if math.isnan(v) else repr(float(v))
    if isinstance(v, str):
        return v
    if isinstance(v, (dict, list, tuple)):
        return json.dumps(_jsonable(v), sort_keys=True, separators=(",", ":"))
    if hasattr(v, "tolist"):                       # numpy arrays, torch tensors
        return _fmt(v.tolist())
    raise TypeError(f"cannot write {v!r} of type {type(v).__name__} into a CSV cell")


def _csv_text(header, rows) -> str:
    """CSV text ("\\n" line ends) of ``rows`` (dicts of cells that are already strings)."""
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    for r in rows:
        w.writerow([r.get(c, "") for c in header])
    return buf.getvalue()


def _read_csv_rows(path: Path) -> tuple[list[str], list[dict]]:
    """Header and rows (dicts of strings) of a CSV file written here; ([], []) if it is missing."""
    if not Path(path).exists():
        return [], []
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        header = next(reader, [])
        return header, [dict(zip(header, row)) for row in reader]


def _append_csv_row(path: Path, row: dict, columns) -> None:
    """Append one row to a CSV with fixed leading ``columns`` and extra columns in name order.

    Earlier rows keep their exact text. The whole file is rewritten atomically, so a crash
    leaves the old file or the new one.
    """
    header, rows = _read_csv_rows(path)
    extras = sorted((set(header) | set(row)) - set(columns))
    header = list(columns) + extras
    rows.append({k: _fmt(v) for k, v in row.items()})
    atomic_write(path, _csv_text(header, rows).encode())


def _gzip_bytes(text: str) -> bytes:
    """gzip with mtime 0, so equal text gives equal bytes (resumed and uninterrupted runs match)."""
    return gzip.compress(text.encode(), mtime=0)


def _read_pred_text(path: Path) -> pd.DataFrame:
    """A predictions file as strings (rewriting keeps earlier rows byte for byte)."""
    if not Path(path).exists():
        return pd.DataFrame(columns=list(PRED_COLUMNS), dtype=str)
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _update_pred_file(path: Path, block: pd.DataFrame, cid: str, arm: str, rep: int) -> None:
    """Put the predictions of one fit into a unit file, replacing any earlier block of that fit.

    An earlier block can only be left by an interrupted fit (no inner_fits.csv row). Blocks are
    kept in (config_id, arm, rep) order, so the file does not depend on the order of the fits.
    """
    old = _read_pred_text(path)
    old = old[~((old.config_id == cid) & (old.arm == arm) & (old.rep == str(int(rep))))]
    new = pd.DataFrame({"SampleID": block.SampleID.astype(str).to_numpy(), "config_id": cid, "arm": arm,
                        "rep": str(int(rep)), "pred": [f"{x:.5f}" for x in block.pred]})
    both = pd.concat([old, new], ignore_index=True) if len(old) else new
    order = both.assign(_rep=both.rep.astype(int)).sort_values(["config_id", "arm", "_rep"], kind="stable").index
    both = both.loc[order, list(PRED_COLUMNS)]
    atomic_write(path, _gzip_bytes(both.to_csv(index=False, lineterminator="\n")))


def read_fits(path: Path) -> pd.DataFrame:
    """inner_fits.csv (or registry.csv) with the ID and label columns as strings."""
    if not Path(path).exists():
        return pd.DataFrame(columns=list(FIT_COLUMNS))
    header = pd.read_csv(path, nrows=0).columns
    return pd.read_csv(path, dtype={c: str for c in _STRING_COLUMNS if c in header}, keep_default_na=True)


def fit_key(row) -> tuple:
    """The KEY_COLUMNS tuple of a row (ints for the unit, strings for config_id and arm)."""
    return (int(row["fold_seed"]), int(row["fold"]), int(row["rotation"]), int(row["rep"]), str(row["config_id"]),
            str(row["arm"]))


def cohort_mean_mae(err, cohort) -> float:
    """The mean over cohorts of each cohort's mean absolute error (inner score, years)."""
    return float(pd.Series(np.asarray(err, dtype=np.float64)).groupby(np.asarray(cohort)).mean().mean())


def rows_frame(samples: pd.DataFrame, cohorts, idx) -> pd.DataFrame:
    """The rows/ table of the rows ``idx`` (positions in ``samples``, the matrix rows).

    ``samples`` is indexed by SampleID with DatasetID, Platform and Age; ``cohorts`` is
    ``data.study_groups(samples)``. train_gnn and matched_enet both use this, so their rows match.
    """
    idx = np.asarray(idx)
    return pd.DataFrame({"SampleID": samples.index[idx].astype(str), "cohort": np.asarray(cohorts)[idx].astype(str),
                         "DatasetID": samples["DatasetID"].to_numpy()[idx].astype(str),
                         "Platform": samples["Platform"].to_numpy()[idx].astype(str),
                         "age": samples["Age"].to_numpy(dtype=np.float64)[idx]})


# ---------------------------------------------------------------------------------------------
# Writer


class InnerWriter:
    """Writes the sealed outputs of one push run folder (kind runs or outer).

    Use, after ``start_run``::

        w = InnerWriter(out)
        ids = w.set_configs([{"model": m, "arm": arm, "resolved": res, "fold_units": [(0, 0), ...],
                              "rotations": [0, 1, 2], "reps": [0]}, ...])
        done = done_keys(out)                                # with --resume
        w.write_rows(s, f, r, rows_frame(samples, cohorts, va), te_ids=samples.index[te])
        w.write_fit(s, f, r, rep, cid, arm, pred=va_pred_years, info=info)       # status "ok"
        w.write_fit(s, f, r, rep, cid, arm, status="exit_5", info={...})         # a failed fit
        finish_run(out)

    It computes the inner scores itself (pooled and cohort-mean MAE in years on the unit's va
    rows), so every component scores the same way.
    """

    def __init__(self, out):
        self.out = Path(out)
        self.kind, self.tag = locate(self.out)
        if self.kind not in ("runs", "outer"):
            raise SystemExit(f"InnerWriter writes kind runs or outer, not {self.kind}")
        require_freeze(self.kind)
        if not (self.out / "config.json").exists():
            raise RuntimeError(f"{self.out}: no config.json; call start_run first")
        cfg = read_config(self.out)
        self.stage, self.family, self.commit = cfg.get("stage"), cfg.get("family"), cfg.get("commit")
        self.run_tag = cfg.get("run_tag", self.tag)
        for p in self.out.rglob(".*.tmp"):           # left by a run killed inside atomic_write
            if TMP_RE.match(p.name):
                p.unlink()
        self.configs: dict[tuple[str, str], dict] = {}
        self._rows: dict[str, pd.DataFrame] = {}
        self._te: dict[str, set] = {}

    # -- configs -------------------------------------------------------------------------------

    def set_configs(self, configs: list[dict]) -> list[str]:
        """Write configs.csv once, before any fit; on resume it must be the same. Returns the ids.

        Each dict: ``model`` (full name), ``arm`` (graph kind, "none" without a graph),
        ``resolved`` (``resolved_settings``), the plan ``fold_units`` [(fold seed, fold), ...],
        ``rotations`` and ``reps``, and optionally ``family`` (default: the run's).
        """
        rows = []
        for c in configs:
            res = c["resolved"]
            rows.append({"config_id": config_id(res), "arm": str(c["arm"]), "model": str(c["model"]),
                         "family": c.get("family", self.family), "arch": res["arch"], "residual": bool(res["residual"]),
                         "k": int(res["k"]), "threshold": res.get("threshold"), "max_degree": res.get("max_degree"),
                         "settings": canonical_json(res),
                         "fold_units": [[int(s), int(f)] for s, f in c["fold_units"]],
                         "rotations": [int(r) for r in c["rotations"]], "reps": [int(r) for r in c["reps"]]})
        keys = [(r["config_id"], r["arm"]) for r in rows]
        if len(set(keys)) != len(keys):
            raise ValueError("set_configs: a (config_id, arm) pair is listed twice (the same model twice?)")
        if self.kind == "outer" and any(r["rotations"] != [0] for r in rows):
            raise ValueError("an outer (S5) run fits rotation 0 only")
        text = _csv_text(CONFIG_COLUMNS, [{k: _fmt(v) for k, v in r.items()} for r in rows])
        path = self.out / "configs.csv"
        if path.exists() and path.read_text(encoding="utf-8") != text:
            raise SystemExit(f"{path}: the planned configs differ from the stopped run's; resume with the same "
                             "models and plan, or start a new run")
        if not path.exists():
            atomic_write(path, text.encode())
        self.configs = {k: r for k, r in zip(keys, rows)}
        return [r["config_id"] for r in rows]

    # -- rows ----------------------------------------------------------------------------------

    def write_rows(self, fold_seed: int, fold: int, rotation: int, rows: pd.DataFrame, te_ids) -> None:
        """Write rows/s{S}_f{F}_r{R}.csv (the va rows of a unit) before any fit of the unit.

        ``te_ids`` are the SampleIDs of the outer test fold (not row positions, and never empty):
        no va row may be one of them. On resume the file must be the same.
        """
        unit = unit_name(fold_seed, fold, rotation)
        if self.kind == "outer" and int(rotation) != 0:
            raise ValueError("an outer (S5) run fits rotation 0 only")
        if _id_kind(_id_values(te_ids)) != "id":
            raise SealedError(f"rows of {unit}: te_ids must be the SampleIDs (strings) of the outer test fold, "
                              "not row positions or nothing")
        if "SampleID" not in rows.columns and rows.index.name == "SampleID":
            rows = rows.reset_index()
        missing = [c for c in ROWS_COLUMNS if c not in rows.columns]
        if missing:
            raise ValueError(f"rows of {unit}: missing columns {missing}")
        rows = rows.loc[:, list(ROWS_COLUMNS)].reset_index(drop=True)
        rows = rows.astype({"SampleID": str, "cohort": str, "DatasetID": str, "Platform": str})
        rows["age"] = rows["age"].astype(np.float64)
        if rows.empty or rows.SampleID.duplicated().any() or not np.isfinite(rows.age).all():
            raise ValueError(f"rows of {unit}: empty, duplicated SampleIDs or non-finite ages")
        assert_no_outer_test_rows(rows.SampleID, te_ids)
        text = _csv_text(ROWS_COLUMNS, [{k: _fmt(v) for k, v in r.items()} for r in rows.to_dict("records")])
        path = self.out / "rows" / f"{unit}.csv"
        if path.exists() and path.read_text(encoding="utf-8") != text:
            raise SealedError(f"{path}: the va rows differ from the stopped run's")
        if not path.exists():
            atomic_write(path, text.encode())
        self._rows[unit] = rows
        self._te[unit] = _id_set(te_ids)

    def _unit_rows(self, unit: str) -> pd.DataFrame | None:
        """The va rows of a unit (from memory, else from its rows/ file), or None."""
        if unit not in self._rows:
            path = self.out / "rows" / f"{unit}.csv"
            if not path.exists():
                return None
            self._rows[unit] = pd.read_csv(path, dtype={c: str for c in ROWS_COLUMNS if c != "age"})
        return self._rows[unit]

    # -- fits ----------------------------------------------------------------------------------

    def write_fit(self, fold_seed: int, fold: int, rotation: int, rep: int, config_id: str, arm: str,
                  pred=None, info: dict | None = None, status: str = "ok", outer_pred=None) -> dict:
        """Write one fit: its va predictions (years), then its inner_fits.csv row. Returns the row.

        ``pred``: the va predictions in years, as an array in the order of the unit's rows/ file
        or a Series indexed by SampleID with exactly those rows. ``status`` "ok" needs ``pred``;
        a failed fit (exit_3 ... exit_other) has none. ``info``: the fit's other columns
        (``FIT_COLUMNS`` and any extras); keys the writer fills itself must agree if given.
        ``outer_pred`` (kind outer only, required there): a Series of outer-test predictions in
        years, indexed by exactly the unit's ``te_ids``.
        """
        s, f, r, rep = int(fold_seed), int(fold), int(rotation), int(rep)
        unit, key = unit_name(s, f, r), (s, f, r, rep, str(config_id), str(arm))
        cfg = self.configs.get((str(config_id), str(arm)))
        if cfg is None:
            raise ValueError(f"({config_id}, {arm}) is not in configs.csv; call set_configs first")
        if [s, f] not in cfg["fold_units"] or r not in cfg["rotations"] or rep not in cfg["reps"]:
            raise ValueError(f"{cfg['model']} at {unit} rep {rep} is not in the run's plan (configs.csv)")
        if status not in FIT_STATUSES:
            raise ValueError(f"status {status!r}: choose from {FIT_STATUSES}")
        info = dict(info or {})
        check_columns(info)
        rows = self._unit_rows(unit)
        settings = json.loads(cfg["settings"])
        row = {"stage": self.stage, "run_tag": self.run_tag, "commit": self.commit, "family": cfg["family"],
               "config_id": cfg["config_id"], "arm": cfg["arm"], "model": cfg["model"], "arch": cfg["arch"],
               "residual": cfg["residual"], "k": cfg["k"], "threshold": cfg["threshold"],
               "max_degree": cfg["max_degree"], "settings": compact_settings(cfg["model"], settings),
               "fold_seed": s, "fold": f, "rotation": r, "rep": rep, "status": status}
        if rows is not None:
            row.update(n_val=len(rows), n_val_cohorts=int(rows.cohort.nunique()))
        outer_block = None
        if status == "ok":
            if rows is None:
                raise RuntimeError(f"{unit}: write_rows comes before the first fit of a unit")
            p = self._align(pred, rows, unit)
            err = np.abs(p - rows.age.to_numpy(dtype=np.float64))
            row.update(val_mae_pooled=float(err.mean()), val_mae_cohort=cohort_mean_mae(err, rows.cohort))
            if self.kind == "outer":
                outer_block = self._outer_block(outer_pred, unit)
            elif outer_pred is not None:
                raise SealedError("outer predictions are written only by an outer (S5) run, after F2")
        elif pred is not None or outer_pred is not None:
            raise ValueError(f"a fit with status {status} has no predictions")
        if info.get("k") is not None and int(info["k"]) != int(cfg["k"]):
            # Fewer CpGs than k passed the missing-value screen: keep the number used.
            info["k_used"] = int(info.pop("k"))
        self._check_owned(info, row)
        for k in _OWNED:
            info.pop(k, None)
        row.update(info)
        if row.get("gpu_min") is None and row.get("time_s") is not None and row.get("prep_s") is not None:
            share = row.get("models_sharing_prep") or 1
            row["gpu_min"] = (float(row["time_s"]) + float(row["prep_s"]) / float(share)) / 60
        _, old = _read_csv_rows(self.out / "inner_fits.csv")
        row["attempts"] = 1 + sum(fit_key(o) == key for o in old)
        row["finished_at"] = _utc_now()
        check_columns(row)
        # The order is the guarantee: predictions first, the fits row last.
        if status == "ok":
            block = pd.DataFrame({"SampleID": rows.SampleID, "pred": p})
            _update_pred_file(self.out / "inner" / f"{unit}.csv.gz", block, key[4], key[5], rep)
            if outer_block is not None:
                _update_pred_file(self.out / f"outer_s{s}_f{f}.csv.gz", outer_block, key[4], key[5], rep)
        _append_csv_row(self.out / "inner_fits.csv", row, FIT_COLUMNS)
        return row

    @staticmethod
    def _align(pred, rows: pd.DataFrame, unit: str) -> np.ndarray:
        """``pred`` as a float array in the order of the unit's va rows; stop on any mismatch."""
        if pred is None:
            raise ValueError(f"{unit}: a fit with status ok needs its va predictions")
        if isinstance(pred, pd.Series) and not isinstance(pred.index, pd.RangeIndex):
            ids = pred.index.astype(str)
            if ids.duplicated().any() or set(ids) != set(rows.SampleID):
                extra = sorted(set(ids) - set(rows.SampleID))
                raise SealedError(f"{unit}: the predictions are not exactly the unit's va rows "
                                  f"({len(extra)} other SampleIDs, e.g. {extra[:3]})")
            p = pd.Series(pred.to_numpy(dtype=np.float64), index=ids).loc[rows.SampleID].to_numpy()
        else:
            p = np.asarray(pred, dtype=np.float64).reshape(-1)
            if len(p) != len(rows):
                raise SealedError(f"{unit}: {len(p)} predictions for {len(rows)} va rows")
        if not np.isfinite(p).all():
            raise ValueError(f"{unit}: non-finite predictions (record the fit as exit_3)")
        return p

    @staticmethod
    def _check_owned(info: dict, row: dict) -> None:
        """Stop if ``info`` repeats a column the writer fills with another value."""
        for k in _OWNED:
            a, b = info.get(k), row.get(k)
            if a is None or (isinstance(a, (float, np.floating)) and math.isnan(a)):
                continue
            if b is None:
                raise ValueError(f"info[{k!r}]: the writer fills this column itself")
            if isinstance(a, (float, np.floating)) or isinstance(b, float):
                same = math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-12)
            else:
                same = str(a) == str(b)
            if not same:
                raise ValueError(f"info[{k!r}] = {a!r}, but the writer has {b!r}")

    def _outer_block(self, outer_pred, unit: str) -> pd.DataFrame:
        """Kind outer (after F2): the checked outer-test predictions of one fit (no metric)."""
        if not isinstance(outer_pred, pd.Series):
            raise ValueError("an outer (S5) fit needs outer_pred: a Series indexed by the outer-test SampleIDs")
        ids = outer_pred.index.astype(str)
        te = self._te.get(unit)
        if te is None:
            raise RuntimeError(f"{unit}: write_rows (with te_ids) comes before the first fit")
        if ids.duplicated().any() or set(ids) != te:
            raise SealedError(f"{unit}: the outer predictions are not exactly the outer-test rows")
        p = outer_pred.to_numpy(dtype=np.float64)
        if not np.isfinite(p).all():
            raise ValueError(f"{unit}: non-finite outer predictions")
        return pd.DataFrame({"SampleID": ids, "pred": p})


def write_smoke(out, rows: list[dict]) -> None:
    """Write smoke/<tag>/smoke.csv: time and memory columns only (``SMOKE_COLUMNS``).

    Any other column (a score, a prediction) stops the write. Call it after each smoke fit with
    all rows so far, so a crash keeps the finished ones.
    """
    kind, _ = locate(out)
    if kind != "smoke":
        raise SystemExit("smoke.csv is written only under results/dev_lk_push/smoke/<tag>/")
    allowed = SMOKE_COLUMNS + SMOKE_OPTIONAL
    bad = sorted({k for r in rows for k in r} - set(allowed))
    if bad:
        raise SealedError(f"smoke.csv takes only time and memory columns; not {bad}")
    header = [c for c in allowed if c in SMOKE_COLUMNS or any(c in r for r in rows)]
    atomic_write(Path(out) / "smoke.csv", _csv_text(header, [{k: _fmt(v) for k, v in r.items()} for r in rows])
                  .encode())


def unexpected_files(out) -> list[str]:
    """Files in a push run folder that are not in the sealed format of its kind (should be [])."""
    out = Path(out)
    kind, _ = locate(out)
    bad = []
    for p in sorted(out.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(out).as_posix()
        parts = rel.split("/")
        if kind == "smoke":
            ok = rel in ("config.json", "smoke.csv")
        else:
            ok = (rel in ("config.json", "configs.csv", "inner_fits.csv")
                  or (len(parts) == 2 and parts[0] == "inner" and parts[1].endswith(".csv.gz")
                      and UNIT_RE.match(parts[1][:-len(".csv.gz")]) is not None)
                  or (len(parts) == 2 and parts[0] == "rows" and parts[1].endswith(".csv")
                      and UNIT_RE.match(parts[1][:-len(".csv")]) is not None)
                  or (kind == "outer" and len(parts) == 1 and OUTER_RE.match(rel) is not None))
        if not ok:
            bad.append(rel)
    return bad


# ---------------------------------------------------------------------------------------------
# Resume and readers


def _pred_keys(path: Path, s: int, f: int, r: int | None) -> set:
    """KEY_COLUMNS tuples (or (s, f, rep, config_id, arm) for an outer file) present in a file."""
    P = _read_pred_text(path)[["config_id", "arm", "rep"]].drop_duplicates()
    if r is None:
        return {(s, f, int(rep), cid, arm) for cid, arm, rep in P.itertuples(index=False)}
    return {(s, f, r, int(rep), cid, arm) for cid, arm, rep in P.itertuples(index=False)}


def _last_rows(out) -> dict:
    """{fit key: its last inner_fits.csv row} of a run folder."""
    last = {}
    for row in read_fits(Path(out) / "inner_fits.csv").to_dict("records"):
        last[fit_key(row)] = row
    return last


def _eval_batch(row) -> float:
    """The eval batch of a fit row, or NaN."""
    v = pd.to_numeric(pd.Series([row.get("eval_batch")]), errors="coerce").iloc[0]
    return float(v)


def eval_oom_keys(out, eval_batch: int) -> set[tuple]:
    """The fits whose last row is exit_6 (the GPU ran out of memory while predicting) at an eval
    batch of at least ``eval_batch``: a resume with a smaller eval batch can still refit them
    (``done_keys`` with ``retry_eval_batch``). A row without an eval batch is not one of them."""
    return {k for k, row in _last_rows(out).items() if row["status"] == "exit_6" and _eval_batch(row) >= eval_batch}


def done_keys(out, retry_failed: bool = False, retry_eval_batch: int | None = None) -> set[tuple]:
    """The fits a resumed run skips: (fold_seed, fold, rotation, rep, config_id, arm) tuples.

    A fit is done when its last inner_fits.csv row has status ok and its predictions are in the
    unit file (and, for kind outer, in the outer file). A fit that stopped before its fits row is
    not done. A fit recorded as failed (exit_*) counts as done too, unless ``retry_failed``, or
    unless it is an exit_6 fit (out of GPU memory while predicting) recorded at an eval batch
    larger than ``retry_eval_batch``: a resume with that smaller eval batch fits it again.
    """
    out = Path(out)
    kind, _ = locate(out)
    rows = _last_rows(out)
    if not rows:
        return set()
    last = {k: row["status"] for k, row in rows.items()}
    have, outer = set(), set()
    for path in (out / "inner").glob("*.csv.gz"):
        m = UNIT_RE.match(path.name[:-len(".csv.gz")])
        if m:
            have |= _pred_keys(path, *map(int, m.groups()))
    if kind == "outer":
        for path in out.glob("outer_s*_f*.csv.gz"):
            m = OUTER_RE.match(path.name)
            if m:
                outer |= _pred_keys(path, *map(int, m.groups()), None)
    done = set()
    for key, status in last.items():
        if status == "ok":
            if key in have and (kind != "outer" or (key[0], key[1], key[3], key[4], key[5]) in outer):
                done.add(key)
        elif retry_failed:
            continue
        elif status == "exit_6" and retry_eval_batch is not None and _eval_batch(rows[key]) > retry_eval_batch:
            continue
        else:
            done.add(key)
    return done


def read_configs(out) -> pd.DataFrame:
    """configs.csv of a run; stops if a config_id is not the hash of its stored settings."""
    path = Path(out) / "configs.csv"
    C = pd.read_csv(path, dtype={c: str for c in ("config_id", "arm", "model", "family", "arch", "settings")})
    for cid, settings in zip(C.config_id, C.settings):
        if config_id(json.loads(settings)) != cid:
            raise SealedError(f"{path}: config_id {cid} is not the hash of its settings")
    return C


def load_inner(run_dirs) -> pd.DataFrame:
    """Inner va predictions of push runs as one long table, joined with rows/ and configs.csv.

    Columns: run_tag, fold_seed, fold, rotation, SampleID, config_id, arm, rep, pred (years),
    cohort, DatasetID, Platform, age, model, family, arch, residual, k. Only fits whose last
    inner_fits.csv row has status ok are kept. Reads only inner/ and rows/ (never outer_* or
    predictions*); refuses folders outside results/dev_lk_push/<runs|outer>/. Stops if two runs
    hold the same fit or different va rows for one unit.
    """
    parts, unit_rows = [], {}
    for d in run_dirs:
        d = Path(d)
        kind, _ = locate(d)
        if kind not in ("runs", "outer"):
            raise SystemExit(f"{d}: load_inner reads runs (and the va part of outer runs) only")
        cfg, C = read_config(d), read_configs(d)
        fits = read_fits(d / "inner_fits.csv")
        last = {}
        for row in fits.to_dict("records"):
            last[fit_key(row)] = row["status"]
        ok = {k for k, v in last.items() if v == "ok"}
        found = set()
        for path in sorted((d / "inner").glob("*")):
            if TMP_RE.match(path.name):
                continue                    # an unfinished atomic write of a killed run: never data
            m = UNIT_RE.match(path.name.removesuffix(".csv.gz")) if path.name.endswith(".csv.gz") else None
            if m is None:
                raise SealedError(f"{path}: not an inner unit file")
            s, f, r = map(int, m.groups())
            P = pd.read_csv(path, dtype={"SampleID": str, "config_id": str, "arm": str})
            keys = list(zip([s] * len(P), [f] * len(P), [r] * len(P), P.rep.astype(int), P.config_id, P.arm))
            P = P[[k in ok for k in keys]]
            found |= {k for k in set(keys) if k in ok}
            R = pd.read_csv(d / "rows" / f"{path.name.removesuffix('.csv.gz')}.csv",
                            dtype={c: str for c in ROWS_COLUMNS if c != "age"})
            prev = unit_rows.setdefault((s, f, r), R)
            if not prev.equals(R):
                raise SealedError(f"unit {unit_name(s, f, r)}: the va rows differ between runs")
            P = P.merge(R, on="SampleID", how="left", validate="many_to_one")
            if P.age.isna().any():
                raise SealedError(f"{path}: predictions for rows that are not in the unit's va rows")
            parts.append(P.assign(run_tag=cfg.get("run_tag", "_" + d.name), fold_seed=s, fold=f, rotation=r)
                         .merge(C[["config_id", "arm", "model", "family", "arch", "residual", "k"]],
                                on=["config_id", "arm"], how="left", validate="many_to_one"))
        if ok - found:
            raise SealedError(f"{d}: {len(ok - found)} fit(s) have an ok row but no predictions")
    cols = ["run_tag", "fold_seed", "fold", "rotation", "SampleID", "config_id", "arm", "rep", "pred", "cohort",
            "DatasetID", "Platform", "age", "model", "family", "arch", "residual", "k"]
    if not parts:
        return pd.DataFrame(columns=cols)
    out = pd.concat(parts, ignore_index=True)[cols]
    dup = out.duplicated(["fold_seed", "fold", "rotation", "config_id", "arm", "rep", "SampleID"])
    if dup.any():
        d = out[dup].iloc[0]
        raise SealedError(f"two runs hold the same fit: config {d.config_id} arm {d.arm} rep {d.rep} at "
                          f"{unit_name(d.fold_seed, d.fold, d.rotation)}")
    return out


def ensemble(pred: pd.DataFrame, reps, deterministic=DETERMINISTIC_ARCHS, drop_incomplete: bool = False):
    """The model-seed ensemble: the mean of the predictions in years over ``reps`` (Q5).

    It averages predictions, not errors. Every (fold seed, fold, rotation, config, arm) needs all
    ``reps`` for every one of its va rows; an incomplete one stops (or is left out with
    ``drop_incomplete``). A deterministic fit (arch in ``deterministic``, the matched ElasticNet)
    needs rep 0 only: its ensemble is that fit (Q6). Returns the table without ``rep`` and with
    ``n_reps``.
    """
    reps = sorted({int(r) for r in reps})
    unit = ["fold_seed", "fold", "rotation", "config_id", "arm"]
    if not np.isfinite(pred.pred.to_numpy(dtype=np.float64)).all():
        raise ValueError("ensemble: non-finite predictions")
    det = pred.arch.isin(deterministic).to_numpy() if "arch" in pred.columns else np.zeros(len(pred), bool)
    rep = pred.rep.astype(int).to_numpy()
    D, N = pred[det & (rep == 0)], pred[~det & np.isin(rep, reps)]
    # Units with too few reps: a non-deterministic unit missing a rep on any row, or a
    # deterministic unit without rep 0.
    n = N.groupby(unit + ["SampleID"], sort=False).rep.nunique()
    short = set(n[n < len(reps)].index.droplevel("SampleID"))
    have_d = set(map(tuple, D[unit].drop_duplicates().itertuples(index=False)))
    short |= set(map(tuple, pred[det][unit].drop_duplicates().itertuples(index=False))) - have_d
    short |= set(map(tuple, pred[~det][unit].drop_duplicates().itertuples(index=False))) - set(
        map(tuple, N[unit].drop_duplicates().itertuples(index=False)))
    if short and not drop_incomplete:
        raise ValueError(f"ensemble: {len(short)} unit(s) lack some of reps {reps}, e.g. {sorted(short)[:3]}")
    mean = N.groupby(unit + ["SampleID"], sort=False).pred.mean().rename("pred").reset_index()
    first = N.drop_duplicates(unit + ["SampleID"]).drop(columns=["pred", "rep"] + (["run_tag"] if "run_tag" in N
                                                                                    else []))
    Nm = first.merge(mean, on=unit + ["SampleID"], how="left", validate="one_to_one").assign(n_reps=len(reps))
    Dm = D.drop(columns=["rep"] + (["run_tag"] if "run_tag" in D else [])).assign(n_reps=1)
    out = pd.concat([x for x in (Nm, Dm) if len(x)], ignore_index=True) if len(Nm) or len(Dm) else Nm
    if short:
        keep = [tuple(k) not in short for k in out[unit].itertuples(index=False)]
        out = out[keep].reset_index(drop=True)
    return out


def inner_scores(pred: pd.DataFrame) -> pd.DataFrame:
    """Inner scores per (fold seed, fold, config_id, arm[, rep]) over all its rotations together.

    val_mae_cohort: the mean over cohorts of each cohort's mean absolute error, in years (each
    cohort is in exactly one rotation; this stops otherwise). val_mae_pooled: the mean absolute
    error over all va rows. Also n_val, n_cohorts and n_rotations (C10 needs all 3 rotations of a
    unit before a config can be a candidate there). Works on ``load_inner`` and on ``ensemble``
    output (no rep column).
    """
    keys = ["fold_seed", "fold", "config_id", "arm"] + (["rep"] if "rep" in pred.columns else [])
    p = pred.assign(err=(pred.pred.astype(np.float64) - pred.age.astype(np.float64)).abs())
    if not np.isfinite(p.err).all():
        raise ValueError("inner_scores: non-finite predictions or ages")
    if (p.groupby(keys + ["cohort"]).rotation.nunique() > 1).any():
        raise ValueError("inner_scores: a cohort is in more than one rotation of a unit")
    per_cohort = p.groupby(keys + ["cohort"]).err.mean()
    g = p.groupby(keys)
    out = pd.DataFrame({"val_mae_cohort": per_cohort.groupby(level=keys).mean(), "val_mae_pooled": g.err.mean(),
                        "n_val": g.size(), "n_cohorts": per_cohort.groupby(level=keys).size(),
                        "n_rotations": g.rotation.nunique()})
    carry = [c for c in ("model", "family", "arch", "k") if c in p.columns]
    if carry:
        out = out.join(g[carry].first())
    return out.reset_index()
