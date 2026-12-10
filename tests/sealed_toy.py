"""Toy runs of the sealed push mode of train_gnn.py (--val-only, --smoke, --outer-after-f2).

Shared by tests/test_sealed_mode.py and tests/test_push_outer.py (S0 component C4). It uses the
golden toy world (``golden_c0.toy_world``: 15 cohorts x 16 samples, 300 CpGs, an age signal on 20
of them, 2% missing values) and runs ``train_gnn.main()`` on it:

* the data loaders are patched to the toy world; X is saved as .npy and opened as a memory map,
  as in real runs (critique 17);
* every output goes to a temporary results folder (``train_gnn.RESULTS_DIR`` and
  ``push_io.RESULTS_DIR``), with the toy outer_folds.csv in it;
* push_io's git state is replaced (its test seam), so no git is needed;
* one PyTorch thread on the CPU, so two runs give the same bits;
* stdout and stderr are captured.

A toy shared-sample list leaves out all of GSE90004 (a whole cohort) and 8 of the 16 samples of
GSE90009 (part of a cohort), with a manifest like push_shared.py writes.
"""

from __future__ import annotations

import contextlib
import gc
import hashlib
import io
import itertools
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import golden_c0  # noqa: E402

FAKE_GIT = {"commit": "c" * 40, "clean": True, "diff_sha256": "0" * 64}
TAG = "_xx_t"
MODELS = ("enet", "mlp", "gcn", "gcn_rewired", "gcn_er", "gcn_empty", "enet+mlp")
SHARED_STUDY, PART_STUDY, PART_N = "GSE90004", "GSE90009", 8
# Columns of inner_fits.csv that hold wall-clock time or memory (they differ between equal runs).
COST_COLUMNS = ("time_s", "prep_s", "gpu_min", "gpu_peak_alloc_gb", "gpu_peak_reserved_gb", "finished_at")
_RUN = itertools.count()

# Every console line of a sealed run must match one of these (critique 18: an allow list).
LINE_PATTERNS = {
    "start": r"sealed push run \((val_only|smoke|outer_after_f2)\), stage (S[1-5]|smoke), family [\w]+: "
             r"results/dev_lk_push/(runs|smoke|outer)/[a-z0-9_]+; \d+ configs x arms; fold seeds \[[\d, ]*\], "
             r"folds \[[\d, ]*\], rotations \[[\d, ]*\], reps \[[\d, ]*\]",
    "mapped": r"mapped X \(\d+, \d+\) \(CPU; compute on cpu\) in \d+s",
    "fit": r"s\d+ f\d+ r\d+ rep\d+ \S+ inner MAE \d+\.\d\d \(cohort-mean \d+\.\d\d\), \d+ s, \d+\.\d GB",
    "outer_fit": r"s\d+ f\d+ r0 rep\d+ \S+: predictions written \(va and outer rows\), \d+ s, \d+\.\d GB",
    "smoke_fit": r"smoke s\d+ f\d+ r\d+ rep0 \S+: k \d+, prep [\d.-]+ s, fit [\d.-]+ s, [\d-]+ epochs, "
                 r"[\d.-]+ s/epoch, GPU [\d.-]+/[\d.-]+ GB, RAM [\d.na-]+ GB, exit \d",
    "failed": r"s\d+ f\d+ r\d+ rep\d+ \S+ failed \(exit_[3-6]: [a-zA-Z -]+\); recorded, going on",
    "resume": r"resume: \d+ fits already done",
    "done": r"done in \d+\.\d min",
    "eval_oom": r"STOPPED \(exit 6\): \d+ fits ran out of GPU memory while predicting at eval batch \d+; a --resume "
                r"with a smaller --eval-batch refits them",
}
DENY = re.compile(r"(?i)test[ _]mae|n_test|test fold")


def argv(seed: int = 0, fold: int = 0, *, mode: str = "--val-only", tag: str = TAG, models=MODELS,
         rotations=(0, 1, 2), reps=(0, 1), stage: str | None = "S2", shared: Path | None = None, extra=()) -> list:
    """The argv of the spec's sealed test run (S0 spec section 3), with the given changes.

    ``models=None`` leaves out --models, ``rotations=None`` leaves out --rotations and
    ``stage=None`` leaves out --stage.
    """
    a = [mode, "--seeds", str(seed), "--folds", str(fold)]
    if rotations is not None:
        a += ["--rotations", *map(str, rotations)]
    a += ["--reps", *map(str, reps)]
    if models is not None:
        a += ["--models", *models]
    a += ["--k", "40", "--threshold", "0.45", "--max-degree", "10", "--epochs", "2", "--hidden", "8", "--device",
          "cpu", "--family", "G1"]
    if stage is not None:
        a += ["--stage", stage]
    a += ["--out-tag", tag]
    if shared is not None:
        a += ["--shared-ids", str(shared)]
    return a + list(extra)


def toy_shared_ids(world: dict) -> set:
    """The toy shared samples: all of GSE90004 and the first 8 samples of GSE90009."""
    ids, ds = world["samples"].index, world["samples"].DatasetID.to_numpy()
    return set(ids[ds == SHARED_STUDY]) | set(ids[ds == PART_STUDY][:PART_N])


def write_shared_list(ids, folder: Path, name: str = "shared_toy.csv") -> Path:
    """A shared list (SampleID column) with the manifest that push_shared.load_shared_ids checks."""
    folder.mkdir(parents=True, exist_ok=True)
    data = pd.DataFrame({"SampleID": sorted(ids)}).to_csv(index=False, lineterminator="\n").encode()
    path = folder / name
    path.write_bytes(data)
    path.with_suffix(".json").write_text(json.dumps({"list_sha256": hashlib.sha256(data).hexdigest(),
                                                     "n": len(set(ids))}))
    return path


def poisoned(world: dict, rows, seed: int = 99) -> dict:
    """A copy of the world with X of ``rows`` replaced by noise and their ages set to 999."""
    rows = np.asarray(sorted(rows))
    X = world["X"].copy()
    X[rows] = np.random.default_rng(seed).uniform(0.0, 1.0, (len(rows), X.shape[1])).astype(X.dtype)
    samples = world["samples"].copy()
    samples.iloc[rows, samples.columns.get_loc("Age")] = 999.0
    return {**world, "X": X, "samples": samples}


def toy_env(world: dict, tmp: Path) -> SimpleNamespace:
    """Write the toy inputs and return the patches that make ``train_gnn.main()`` use them.

    The results folder is ``tmp/results`` (shared by the runs of one test, so a run can be
    resumed); X goes to a new data folder for each run (an open memory map cannot be replaced).
    ``loads`` records every call of the patched ``load_common_matrix``.
    """
    import push_io
    import train_gnn

    results, figures, data = tmp / "results", tmp / "figures", tmp / f"data{next(_RUN)}"
    for d in (results / "splits", figures, data):
        d.mkdir(parents=True, exist_ok=True)
    world["folds"].to_csv(results / "splits" / "outer_folds.csv", lineterminator="\n")
    np.save(data / "X.npy", world["X"])
    donors = pd.Series(world["donors"], index=world["samples"].index)
    loads = []

    def load_common_matrix(mmap: bool = False):
        """The toy matrix (a read-only memory map), its CpG names and meta rows."""
        loads.append(mmap)
        return np.load(data / "X.npy", mmap_mode="r" if mmap else None), list(world["cpgs"]), world["samples"].copy()

    pairs = [(train_gnn, "RESULTS_DIR", results), (train_gnn, "FIGURES_DIR", figures),
             (train_gnn, "load_common_matrix", load_common_matrix),
             (train_gnn, "study_groups", lambda meta: meta["DatasetID"].to_numpy()),
             (train_gnn, "donor_ids", lambda meta: donors.reindex(meta.index).to_numpy()),
             (push_io, "RESULTS_DIR", results), (push_io, "git_state", lambda repo=None: dict(FAKE_GIT))]
    return SimpleNamespace(results=results, figures=figures, root=results / "dev_lk_push", pairs=pairs, loads=loads)


def run_main(world: dict, tmp: Path, args: list, pairs=()) -> SimpleNamespace:
    """``train_gnn.main()`` with ``args`` on the toy world; returns the env with stdout and stderr.

    ``pairs``: more (object, attribute, value) patches, for spies. An exception from main (a
    SystemExit of a refused run, a simulated crash) is raised as it is, with the env in its ``env``
    attribute and the captured text in ``captured``.
    """
    import matplotlib

    matplotlib.use("Agg")
    import train_gnn

    env = toy_env(world, tmp)
    out, err = io.StringIO(), io.StringIO()
    try:
        with golden_c0.patched(env.pairs + [(sys, "argv", ["train_gnn.py", *args])] + list(pairs)), \
                golden_c0.one_thread(), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            train_gnn.main()
    except BaseException as e:
        e.env, e.captured = env, (out.getvalue(), err.getvalue())
        raise
    finally:
        gc.collect()                                     # close the memory maps
    env.stdout, env.stderr = out.getvalue(), err.getvalue()
    return env


def run_folder(env: SimpleNamespace, kind: str = "runs", tag: str = TAG) -> Path:
    """results/dev_lk_push/<kind>/<tag without _>/ of a toy run."""
    return env.root / kind / tag.lstrip("_")


def at_results(results: Path):
    """Context: push_io's readers (done_keys, unexpected_files, ...) see ``results`` as RESULTS_DIR."""
    import push_io

    return golden_c0.patched([(push_io, "RESULTS_DIR", results)])


def read_tree(folder: Path) -> dict:
    """{relative path: bytes} of every file under ``folder``."""
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()}


def fits_without_cost(path: Path, drop=()) -> pd.DataFrame:
    """inner_fits.csv as text, without the time and memory columns (and ``drop``)."""
    F = pd.read_csv(path, dtype=str, keep_default_na=False)
    return F.drop(columns=[c for c in COST_COLUMNS + tuple(drop) if c in F.columns])


def check_lines(text: str, allowed) -> list:
    """The lines of ``text`` that match none of the ``allowed`` LINE_PATTERNS keys (should be [])."""
    pats = [re.compile(LINE_PATTERNS[k]) for k in allowed]
    return [line for line in text.splitlines() if line and not any(p.fullmatch(line) for p in pats)]


class Spy:
    """Wraps a function: each call appends ``record(*args, **kwargs)`` to ``calls``, then runs it."""

    def __init__(self, fn, record):
        """Wrap ``fn``; ``record`` maps a call's arguments to what is kept."""
        self.fn, self.record, self.calls = fn, record, []

    def __call__(self, *args, **kwargs):
        """Record the call, then run the wrapped function."""
        self.calls.append(self.record(*args, **kwargs))
        return self.fn(*args, **kwargs)


def tripwire(name: str):
    """A stand-in that fails the test if a sealed run ever calls ``name``."""
    def call(*args, **kwargs):
        """Fail: a sealed run must not get here."""
        raise AssertionError(f"a sealed push run called {name}")

    return call


def unit_rows(world: dict, seed: int, fold: int, r: int, drop_ids=()) -> SimpleNamespace:
    """tr_all, te, hold, tr and va of one toy unit (push_rotations, as the sealed run uses it)."""
    from push_rotations import hold_groups, outer_split, rotation_rows

    ids = world["samples"].index
    cohorts = world["samples"].DatasetID.to_numpy()
    drop = np.asarray(ids.isin(list(drop_ids)), dtype=bool)
    tr_all, te = outer_split(world["folds"][f"lso_s{seed}"].to_numpy(), fold)
    hold = hold_groups("lso", cohorts, world["donors"], tr_all, seed, fold)
    tr, va = rotation_rows(tr_all, hold, r, drop, cohorts=cohorts)
    return SimpleNamespace(tr_all=tr_all, te=te, hold=hold, tr=tr, va=va, drop=drop)
