"""Run the graphage-seq training script (Li et al.) under leave-study-out (P5).

The working copy (``Data/external/code/graphage-seq_local/graphagewithseq_no_cnn_local.py``,
yaoli2022/graphage-seq@f65fb8c plus 4 path edits, sha256 pinned below) is a plain script. This
runner executes it in one namespace as four text pieces, with runtime hooks between them. It
imports ``run_graphage.py`` (P3), ``run_relage.py`` (P4), ``run_graphage_seq.py`` and the two
patch modules without changing them. The rules are fixed in reports/plan/protocol_p1.md
(section 6 and the 08:01 and 08:51 entries of section 8).

Pieces (copy line numbers; each piece is compiled with its own line offset, so tracebacks show
the copy's lines):
  A  L1-310     imports, seed 0, CpG annotation, make_graph, the degree function, select().
                After A: protocol runs need ``device`` = cuda.
  B  L311-333   loads the 94 Kaggle files (Spartan ``os.listdir`` order, every file read and the
                study order recorded and checked) and splits each study 80/20. After B: the
                within-study split must be the authors' (2,951 + 756 rows, test rows in the order
                of their released predictions); then the rows are regrouped into outer-training
                rows and the test studies of LSO fold F (P3's ``lso_split``). The per-file frames
                are deleted (unused, about 0.6 GB).
  C  L334-1504  within-study frames, the authors' module-level shape checks (they draw from the
                RNG; nothing there depends on the data), the model, training and evaluation
                definitions. After C: the unused within-study frames are deleted (about 0.9 GB).
  F  the final ``cross_validation_training(...)`` call, with these hooks:
     * ``KFold`` -> ``StudyKFold``: validation = study group 2 of 5 of the outer-training
       studies (the authors' DESIRED_FOLD = 2), the same rows as P3, P4 and P6;
     * ``make_graph``: the row-blocked builder (same edges), called once on the inner-train rows,
       after a node-order check (CpG columns = annotation rows = ``x_seq`` rows); ``--arm``:
       ``real``, ``none`` (no edges) or ``rewired`` (optional; P3's double-edge swap);
     * ``compute_max_in_degree_and_histogram``: P3's stand-in (one loader pass, which draws
       from the torch RNG like the authors' function, then the authors' degree vector of the
       REAL graph), so every arm gets the same PNA constants;
     * ``HierarchicalNet``: before construction the torch RNG state must equal the state after
       C plus one DataLoader draw; the initial parameters (float64 sum, sha256) and the RNG
       hashes are logged and, in protocol runs, must equal ``init_reference.json`` (written by
       ``--init-check within``), else the run stops before epoch 1 (exit code 4);
     * training (``SeqLsoHooks``): stop at the epoch cap (100) or after 20 epochs without a
       better validation MAE; stall rule: training R2 <= 0 in each of the first 10 epochs stops
       the run (exit code 3, ``stalled_*.json``, no predictions); our resume file
       ``ours_last.pth`` (with RNG states) replaces the authors' ``cv_fold2_checkpoint.pth``,
       which is never written; their lowest-test checkpoint is never written; their rule
       (validation improves and test MAE < 5.5) is logged, not used.
  Then ``ours_best_val.pth`` is scored with the authors' own ``test_hierarchical``.

Modes:
  (default)            one LSO run: ``--lso-fold F --arm {real,none,rewired}``. Any setting other
                       than the protocol's (cap 100, patience 20, no ``--max-steps/--max-eval``)
                       makes a smoke run whose outputs stay in its run folder; smoke runs only
                       log the init check. ``--resume`` continues from ``ours_last.pth``;
                       ``--resume --rescore`` scores a finished run again.
  --init-check within  the authors' within-study path, unchanged (their KFold fold 2, their
                       degree function, the real graph of 4,635,140 edges), stopped at model
                       creation. It checks P3's stand-in against the authors' degree function on
                       the real loader (same result and same RNG state afterwards) and writes
                       results/third_party/graphage_seq_lso/init_reference.json (initial
                       parameter sum and sha256, RNG hashes, versions, module sha256s). Run it
                       once on the GPU before any protocol run; it refuses to overwrite.

Exit codes: 0 done (or already finished), 3 stalled (stall rule), 4 init check failed (missing
or different reference; copy, module or torch/PyG/CUDA version drift; or an RNG state at model
creation other than the authors' path), 5 a condition a retry cannot fix (no CUDA or the wrong
device, a copy that is not the pinned one, a best/last checkpoint pair that cannot be resumed, a
rescored MAE more than 0.01 years off the log). Anything else is an error the queue may retry with
``--resume`` (for example an interrupted loop: the authors' code catches KeyboardInterrupt and
returns, and the runner then stops without scoring).

Outputs in results/third_party/graphage_seq_lso/ (P3's file names and columns):
predictions_f<F>_<arm><tag>.csv.gz, train_log_f<F>_<arm><tag>.csv, summary_f<F>_<arm><tag>.json,
stalled_f<F>_<arm><tag>.json (only when the stall rule fires). Run folders (checkpoints, the
authors' CSVs, log.txt with errors and warnings) go to
<runs root>/graphage_seq_lso[_smoke]_f<F>_<arm><tag>/ outside Drive. Each run prints one
``[local] epoch k: ... train R2 ...`` line and one ``Epoch k/1000, Loss: ..., R2: ...`` line per
new epoch (the second one is the format the queue's stall check reads).

Run from the repo root, one run at a time (about 10 GB RAM), for example:
    C:/venvs/cs224w/Scripts/python.exe third_party/run_graphage_seq_lso.py --init-check within
    C:/venvs/cs224w/Scripts/python.exe third_party/run_graphage_seq_lso.py --lso-fold 0 --arm real \\
        --max-epochs 1 --max-steps 300 --max-eval 150                   # smoke + timing
    C:/venvs/cs224w/Scripts/python.exe third_party/run_graphage_seq_lso.py --lso-fold 0 --arm real \\
        --max-epochs 2 --max-steps 300 --max-eval 150 --resume          # resume check
    C:/venvs/cs224w/Scripts/python.exe third_party/run_graphage_seq_lso.py --lso-fold 0 --arm real
    C:/venvs/cs224w/Scripts/python.exe third_party/run_graphage_seq_lso.py --lso-fold 0 --arm none --resume
"""

from __future__ import annotations

import os

if __name__ == "__main__":   # before anything imports tqdm (it reads TQDM_* at import time) or pyplot
    os.environ.setdefault("TQDM_MININTERVAL", "30")    # the progress bars only go to the console
    os.environ["MPLBACKEND"] = "Agg"

import argparse
import contextlib
import datetime
import gc
import hashlib
import json
import re
import sys
import textwrap
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

AGENT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AGENT_DIR / "src"))
sys.path.insert(0, str(AGENT_DIR / "third_party"))
from config import RESULTS_DIR  # noqa: E402
import local_patches as lp  # noqa: E402
import relage_patches  # noqa: E402
import run_graphage as rg  # noqa: E402
import run_graphage_seq as rs  # noqa: E402
import run_relage as rr  # noqa: E402
from local_patches import (atomic_save, edge_digest, force_weights_only, free_ram_gb, listdir_order,  # noqa: E402
                           peak_rss_gb, process_rss_gb, wait_for_ram)
from relage_patches import closing_show, pna_degree_buffers  # noqa: E402

COPY = rs.COPIES["graphage-seq"]
# graphagewithseq_no_cnn.py at yaoli2022/graphage-seq@f65fb8c plus the 4 path edits of CHANGES.json.
# CHANGES.json has no copy hash (make_local_copies.make_seq_copy writes only the source's), so it is pinned here.
# All pins hash the text with CRLF turned into LF (text_sha256), so a checkout that only changes line endings
# still matches. The file as written on 2026-10-15 (CRLF) has raw sha256 3b7aa5824b76...c30c8.
COPY_SHA256 = "073014cc3808c67483425dab9860087cab9b778574443492dbf41ed7a5ac064a"
ALL_ORGANS = rs.ALL_ORGANS
OUT_DIR = RESULTS_DIR / "third_party" / "graphage_seq_lso"
DEFAULT_RUNS_ROOT = lp.DEFAULT_RUNS_ROOT
REFERENCE_NAME = "init_reference.json"
# Recorded in every summary and in the reference; a protocol run stops if one differs from the reference.
MODULES = {"run_graphage.py": Path(rg.__file__), "run_relage.py": Path(rr.__file__),
           "run_graphage_seq.py": Path(rs.__file__), "local_patches.py": Path(lp.__file__),
           "relage_patches.py": Path(relage_patches.__file__), "run_graphage_seq_lso.py": Path(__file__)}
released_test_ids = rs.released_test_ids   # test sample IDs in the order of the authors' released predictions

# Piece boundaries in the copy (each must occur exactly once; see split_copy).
A_END = "folder_paths = ["                              # L311: the data-loading part starts
B_END = "train_data, val_data = train_test_split"        # L334: the within-study frames start
FINAL_CALL = rs.FINAL_CALL                               # L1505: the call, not the def
# Names that the rest of the copy never reads again (checked in the tests): deleted to save RAM.
AFTER_B_UNUSED = ("train_frames", "test_frames", "df", "train_df", "test_df")
AFTER_C_UNUSED = ("X_train", "X_val", "X_test", "y_train", "y_val", "y_test", "train_data", "val_data",
                  "variables_check")
# The authors' within-study run, as reproduced here with the Spartan order (third_party/README.md).
WITHIN = {"n_train_combined": 2951, "n_test": 756, "n_edges": 4635140}
VAL_GROUP, K_FOLDS, NUM_EPOCHS_RELEASED = 2, 5, 150
ARMS = ("real", "none", "rewired")
AUTHORS_RULE_TEST_MAX = 5.5        # L1436: "if val_mae < best_val_mae and test_mae < 5.5"
STALL_EPOCHS = 10                  # protocol_p1.md section 8, 08:51 entry (P5 stall rule)
# 3 stalled, 4 init check failed, 5 a condition a retry cannot fix (the queue stops on all three)
EXIT_STALLED, EXIT_INIT_CHECK, EXIT_FATAL = 3, 4, 5
VERSION_KEYS = ("torch", "torch_geometric", "cuda")   # must equal the init reference's in protocol runs
PROTOCOL_DEVICE = "cuda"
FIGURES_KEPT = 6
# P3's CSV columns first (run_graphage.TrainHooks), then the extra columns.
HIST_KEYS = ("train_loss", "val_mae", "test_mae", "lr", "epoch_s", "their_rule_saved", "ram_peak_gb",
             "gpu_peak_allocated_gb", "train_mae", "train_mse", "train_r2", "val_mse", "val_r2", "test_mse",
             "test_r2", "train_s", "val_s", "test_s")
INIT_KEYS = ("param_sum", "param_sha256", "n_parameters", "cpu_rng_sha256", "cuda_rng_sha256", "device")
# Kept from the old summary when a finished run is scored again (--resume --rescore).
PREVIOUS_RUN_KEYS = ("timing", "wall_s_total", "phase_seconds", "rss_gb_end", "ram_peak_gb", "gpu_peak_allocated_gb",
                     "gpu_peak_reserved_gb", "figures_saved", "selection", "gpu", "provenance", "init_check")
CKPT_FILE = re.compile(r"cv_fold\d+_checkpoint\.pth$")          # the authors' resume file (never written)
BEST_TEST_FILE = re.compile(r"cv_fold\d+_best_test_model\.pth$")  # chosen on test MAE (never written)


class StopStall(Exception):
    """Training R2 <= 0 in each of the first ``STALL_EPOCHS`` epochs (P5 stall rule)."""


class StopInit(Exception):
    """``--init-check within``: the reference is written; stop before training."""


class InitCheckFailed(RuntimeError):
    """The model would not start from the authors' initial weights; the run stops before epoch 1."""


class FatalRunError(RuntimeError):
    """A condition a retry cannot fix (exit code 5): no CUDA or the wrong device, a best/last checkpoint
    pair that cannot be resumed, a rescored MAE more than 0.01 years off the log."""


def fatal_exit(msg: str):
    print(f"[local] {msg}")
    raise SystemExit(EXIT_FATAL)


# ---------------------------------------------------------------- the copy in pieces

def split_copy(text: str) -> dict:
    """Cut the copy into A, B, C and F (module docstring). Returns {name: (code, line offset)}.

    A, B and C are the text between the markers; F is the final call, dedented. Prepending
    ``offset`` newlines before compiling gives every piece the copy's own line numbers.
    """
    for mark in (A_END, B_END):
        n = text.count(mark)
        if n != 1:
            raise RuntimeError(f"marker {mark!r} occurs {n} times in the copy (expected once)")
    calls = list(FINAL_CALL.finditer(text))
    if len(calls) != 1:
        raise RuntimeError(f"{len(calls)} calls of cross_validation_training( at a line start (expected one)")
    a, b, c = text.index(A_END), text.index(B_END), calls[0].start()
    if not 0 < a < b < c:
        raise RuntimeError("the copy's markers are out of order")
    for pos, mark in ((a, A_END), (b, B_END)):
        if text[pos - 1] != "\n":
            raise RuntimeError(f"{mark!r} does not start a line")

    def line(pos):
        return text.count("\n", 0, pos)
    return {"A": (text[:a], 0), "B": (text[a:b], line(a)), "C": (text[b:c], line(b)),
            "F": (textwrap.dedent(text[c:]), line(c))}


def run_piece(ns: dict, pieces: dict, name: str, phase: dict) -> None:
    """Execute one piece in ``ns`` (with the copy's line numbers) and record its wall time."""
    code, offset = pieces[name]
    t0 = time.perf_counter()
    try:
        exec(compile("\n" * offset + code, str(COPY), "exec"), ns)
    finally:
        phase[name] = round(time.perf_counter() - t0, 2)


def drop_names(ns: dict, names) -> list:
    """Delete names the rest of the copy never reads (RAM); returns the ones that existed."""
    gone = [n for n in names if n in ns]
    for n in gone:
        del ns[n]
    gc.collect()
    return gone


def check_device(ns: dict, smoke: bool) -> str:
    """Piece A sets ``device``; protocol runs (and the reference) need the protocol device."""
    if "device" not in ns:
        raise RuntimeError("piece A did not define device")
    dev = ns["device"].type
    if not smoke and dev != PROTOCOL_DEVICE:
        raise FatalRunError(f"protocol runs need {PROTOCOL_DEVICE}; the copy chose {dev}")
    return dev


def check_released_settings(ns: dict) -> None:
    """The final call trains fold 2 of 5 (no override needed, unlike RelAge) for 150 epochs."""
    for name, want in (("DESIRED_FOLD", VAL_GROUP), ("K_FOLDS", K_FOLDS), ("NUM_EPOCHS", NUM_EPOCHS_RELEASED)):
        if ns.get(name) != want:
            raise RuntimeError(f"{name} is {ns.get(name)}, expected {want}")


def check_checkpoint_dir(ns: dict, run_dir: Path) -> Path:
    """The copy's CHECKPOINT_DIR is the run folder's, and the authors' resume file is not there."""
    ckpt = Path(ns["CHECKPOINT_DIR"]).resolve()
    if ckpt != (run_dir / "checkpoint").resolve():
        raise RuntimeError(f"CHECKPOINT_DIR is {ckpt}, expected {run_dir / 'checkpoint'}")
    if (ckpt / "cv_fold2_checkpoint.pth").exists():
        raise SystemExit(f"{ckpt / 'cv_fold2_checkpoint.pth'} exists: the authors' load_cv_checkpoint would "
                         "resume from it (its deg, no RNG state); remove it")
    return ckpt


def within_split_check(ns: dict) -> dict:
    """After B: the Spartan order must reproduce the authors' within-study split exactly."""
    test_ids = [str(i) for i in ns["test_combined"].index]
    got = {"n_train_combined": len(ns["train_combined"]), "n_test": len(test_ids),
           "test_order_matches_released_predictions": test_ids == [str(i) for i in released_test_ids()]}
    want = {"n_train_combined": WITHIN["n_train_combined"], "n_test": WITHIN["n_test"],
            "test_order_matches_released_predictions": True}
    print(f"[local] within-study split check: {got}")
    if got != want:
        raise RuntimeError(f"the within-study split is not the authors' ({got}, expected {want}): "
                           "the study files were not read in the Spartan order")
    return got


def check_node_order(ns: dict, information, meth) -> int:
    """r comes from meth's columns; chromosome, gene and MapInfo from the annotation rows; x_seq
    (seq_data, L1134-1138) from filtered_information's rows. All three must be one order."""
    cols = [str(c) for c in meth.columns]
    if not (cols == [str(i) for i in information.IlmnID] == [str(i) for i in ns["filtered_information"].index]):
        raise RuntimeError("node order: the CpG columns of the training rows, the annotation rows and the "
                           "x_seq rows are not in the same order")
    if len(ns["seq_data"]) != len(cols):
        raise RuntimeError(f"seq_data has {len(ns['seq_data'])} rows for {len(cols)} CpGs")
    return len(cols)


# ---------------------------------------------------------------- RNG and initial weights

def advance(state):
    """The torch CPU RNG state after one DataLoader start from ``state``: one int64 draw
    (``torch/utils/data/dataloader.py``, ``_base_seed``). The global state is not changed."""
    import torch
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(state)
        torch.empty((), dtype=torch.int64).random_()
        return torch.get_rng_state()


def state_sha(state) -> str:
    return hashlib.sha256(state.cpu().numpy().tobytes()).hexdigest()


def init_record(model, s0, expected) -> dict:
    """Float64 sum and sha256 of the initial parameters (named_parameters order, on the CPU,
    before ``.to(device)``), plus hashes of the post-prefix CPU RNG state and the CUDA RNG state."""
    import torch
    h = hashlib.sha256()
    total = torch.zeros((), dtype=torch.float64)
    n = 0
    for name, p in model.named_parameters():
        t = p.detach().cpu().contiguous()
        h.update(f"{name}|{tuple(t.shape)}|{t.dtype}|".encode())
        h.update(t.numpy().tobytes())
        total += t.to(torch.float64).sum()
        n += t.numel()
    cuda = state_sha(torch.cuda.get_rng_state()) if torch.cuda.is_available() else None
    return {"param_sum": float(total), "param_sha256": h.hexdigest(), "n_parameters": int(n),
            "cpu_rng_sha256": state_sha(s0), "expected_state_sha256": state_sha(expected), "cuda_rng_sha256": cuda}


def build_model(ns: dict, cls, wrapper, *a, **k):
    """Build the authors' model while ``ns['HierarchicalNet']`` is the class itself.

    Its ``__init__`` calls ``super(HierarchicalNet, self)``, which looks the name up in the
    namespace at that moment; under a wrapper function (or a subclass) that call fails. The
    wrapper goes back in place right after. Nothing here draws from an RNG.
    """
    ns["HierarchicalNet"] = cls
    try:
        return cls(*a, **k)
    finally:
        ns["HierarchicalNet"] = wrapper


def compare_init(rec: dict, ref: dict | None) -> list:
    """Keys of ``INIT_KEYS`` that differ from the reference (all of them if there is none)."""
    if ref is None:
        return list(INIT_KEYS)
    return [k for k in INIT_KEYS if rec.get(k) != ref.get(k)]


def print_init(rec: dict, prefix: str = "[local] initial parameters") -> None:
    print(f"{prefix}: sum {rec['param_sum']:.10f} sha {rec['param_sha256'][:12]} "
          f"cpu-rng {rec['cpu_rng_sha256'][:12]} cuda-rng {(rec['cuda_rng_sha256'] or 'none')[:12]}")


def reference_path() -> Path:
    return OUT_DIR / REFERENCE_NAME


def load_reference() -> dict | None:
    p = reference_path()
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def text_sha256(path: Path) -> str:
    """sha256 of a text file with CRLF turned into LF (git may change line endings, not content)."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def module_hashes() -> dict:
    return {name: text_sha256(path) for name, path in MODULES.items()}


def versions() -> dict:
    import torch
    import torch_geometric
    # plain str (torch.__version__ is a TorchVersion, which torch.load(weights_only=True) refuses in ours_last.pth)
    out = {"python": sys.version.split()[0], "torch": torch.__version__,
           "torch_geometric": torch_geometric.__version__, "cuda": torch.version.cuda,
           "numpy": np.__version__, "pandas": pd.__version__,
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    return {k: None if v is None else str(v) for k, v in out.items()}


def copy_provenance() -> dict:
    """The copy must be the pinned file; the modules this runner imports are recorded."""
    if not COPY.exists():
        fatal_exit(f"{COPY} not found: run third_party/make_local_copies.py")
    sha = text_sha256(COPY)
    if sha != COPY_SHA256:
        fatal_exit(f"{COPY} has (LF) sha256 {sha[:12]}, not the pinned {COPY_SHA256[:12]} "
                   "(graphage-seq@f65fb8c plus the 4 path edits); regenerate it with make_local_copies.py")
    changes_path = COPY.parent / "CHANGES.json"
    changes = json.loads(changes_path.read_text(encoding="utf-8")) if changes_path.exists() else {}
    return {"copy": str(COPY), "copy_sha256": sha, "source": changes.get("source"), "commit": changes.get("commit"),
            "source_sha256": changes.get("source_sha256"), "modules": module_hashes()}


def drift_from_reference(provenance: dict, ref: dict) -> list:
    """Copy or modules that differ from those recorded with the init reference."""
    out = [] if ref.get("copy_sha256") == provenance["copy_sha256"] else ["copy"]
    old = ref.get("modules", {})
    return out + [k for k, v in provenance["modules"].items() if old.get(k) != v]


def version_drift(ref: dict) -> list:
    """torch, PyG and CUDA versions that differ from those of the init reference."""
    now, old = versions(), ref.get("versions", {})
    return [f"{k} {old.get(k)} -> {now[k]}" for k in VERSION_KEYS if old.get(k) != now[k]]


def cuda_available() -> bool:
    return rr.cuda_available()


def stall_reason(train_r2: list, epoch: int, n: int | None = None) -> str | None:
    """Reason to stop before ``epoch``: training R2 <= 0 in each of the first ``n`` epochs.

    ``n`` defaults to ``STALL_EPOCHS`` (10 for P5: both healthy within-study runs had training
    R2 <= 0 in epochs 1-4 and turned positive at epoch 5). A run that stops here is reported as
    not trained; any rerun applies to every arm of that fold and goes in protocol section 8.
    """
    n = STALL_EPOCHS if n is None else n
    first = list(train_r2)[:n]
    if epoch > n and len(first) == n and all(r <= 0 for r in first):
        return f"stall rule: training R2 <= 0 in each of epochs 1-{n} ({', '.join(f'{r:.4f}' for r in first)})"
    return None


# ---------------------------------------------------------------- leave-study-out run

class SeqLso(rg.LsoRun):
    """Everything that differs from the authors' training run (P5 rules).

    Reused from P3 (``run_graphage.LsoRun``) as is: the load-order record and the regrouping
    into outer folds (``after_data_cell``), and the graph arms (``wrap_make_graph``). Borrowed
    from P4: the per-file read record and the file-order check. New here: the node-order guard,
    the degree stand-in, the loader capture (train, val, test), the initial-weight check and the
    final scoring with the authors' ``test_hierarchical``.
    """

    recording_reads = rr.RelAgeLso.recording_reads   # note each file pd.read_pickle reads while B runs

    def __init__(self, ns: dict, args, out_dir: Path):
        super().__init__(ns, args, out_dir)
        self.files_read: list[dict] = []
        self._last_read = None
        self.file_order: dict = {}
        self.within: dict = {}
        self.dropped: list = []
        self.degree: dict = {}
        self.deg = None
        self.init: dict = {}
        self.hooks = None
        self._graph_calls = 0

    # -- piece B ------------------------------------------------------------------
    def before_data_cell(self):
        """As P3 (record the load order), plus which file each select() call's rows came from
        (RelAgeLso.before_data_cell, rewritten here because it calls super())."""
        super().before_data_cell()
        inner = self.ns["select"]

        def select(d):
            b = inner(d)
            studies = list(pd.unique(b["dataset"].astype(str))) if len(b) else []
            self.files_read.append({"file": self._last_read, "rows": int(len(b)), "studies": studies})
            self._last_read = None
            return b
        self.ns["select"] = select       # the base after_data_cell() restores the authors' select

    def check_file_order(self, order: list, name: str) -> dict:
        """P4's check (files read in the requested order; studies first appear in that order).
        Its messages say "cell 77": here that is the data loading of piece B (L311-333)."""
        return rr.RelAgeLso.check_file_order(self, order, name)

    # -- piece F: graph -------------------------------------------------------------
    def guard(self, fn):
        """``make_graph`` runs once (L1290, inner-train rows), after the node-order check and a RAM wait."""
        def make_graph(information, threshold_corr, threshold_dist, meth, cpg2node, chromosomes):
            if self._graph_calls:
                raise RuntimeError("make_graph called a second time; only the final call's L1290 call is expected")
            self._graph_calls += 1
            check_node_order(self.ns, information, meth)
            gc.collect()
            wait_for_ram(self.args.need_ram)   # the correlation matrix alone is about 3.3 GB
            return fn(information, threshold_corr, threshold_dist, meth, cpg2node, chromosomes)
        return make_graph

    # -- piece F: degree, loaders, model ----------------------------------------------
    def degree_stand_in(self, loader):
        """Stands in for the authors' ``compute_max_in_degree_and_histogram(train_loader_h)`` (L232-257).

        Returns what the authors' function gives for the REAL graph on the inner-train rows:
        (largest target node ID, n_inner x in-degree indexed by node ID). Every arm gets this,
        so every arm has the same PNA constants (the authors' function fails on an empty graph).
        """
        if self.real_ei is None:
            raise RuntimeError("degree requested before the graph was built")
        if not self.made or loader is not self.made[0]["loader"]:
            raise RuntimeError("degree requested for a loader other than the captured training loader")
        # The authors' function starts one pass over the loader (it reads the first batch), and
        # starting a DataLoader iterator draws from the torch RNG. Do the same, so the model
        # created next gets the authors' initial weights (protocol section 8, 08:01: without
        # this draw P3's fold 0 started from other weights and did not learn).
        for _ in loader:
            break
        n = len(loader.dataset)
        max_d, deg = rg.authors_degree_histogram(self.real_ei, n)
        lin, log = pna_degree_buffers(deg)
        self.deg = deg
        self.degree = {"source": "authors' degree function (L232-257) on the real graph of the inner-train rows; "
                                 "same in every arm",
                       "n_inner_train": n, "max_target_node": int(max_d), "deg_len": int(len(deg)),
                       "deg_sum": int(deg.sum()), "avg_deg_lin": float(lin), "avg_deg_log": float(log)}
        if self.args.arm != "real":
            self.real_ei = None          # the arm's loaders do not hold the real edges; free them
        print(f"[local] PNA degrees from the real graph: max target node {max_d}, avg_deg_lin {float(lin):.4f}, "
              f"avg_deg_log {float(log):.6f} ({n} inner-train rows)")
        return max_d, deg

    def checked_model(self, cls, s0, expected, reference: dict | None):
        """Wrap ``HierarchicalNet``: check the RNG state before construction and the initial
        weights after it (on the CPU, before the copy's ``.to(device)``)."""
        import torch
        protocol = not self.args.lso_smoke

        def HierarchicalNet(*a, **k):
            if not torch.equal(torch.get_rng_state(), expected):
                raise InitCheckFailed("the torch RNG state at model creation is not the state after piece C plus "
                                      "one DataLoader draw: the initial weights would differ from the authors' "
                                      "path (protocol_p1.md section 8, 08:01 and 08:51)")
            if self.deg is None or k.get("deg") is not self.deg:
                raise RuntimeError("the model did not get the degree stand-in's vector")
            model = build_model(self.ns, cls, HierarchicalNet, *a, **k)
            rec = {**init_record(model, s0, expected), "device": self.ns["device"].type}
            diff = compare_init(rec, reference)
            self.init = {**rec, "expected_state_ok": True, "reference": str(reference_path()),
                         "reference_found": reference is not None, "reference_match": not diff, "differences": diff,
                         "enforced": protocol}
            print_init(rec)
            if reference is None:
                print(f"[local] init check: no reference at {reference_path()} (smoke run: logged only)")
            elif diff:
                print(f"[local] init check: differs from the reference in {diff}"
                      + ("" if protocol else " (smoke run: logged only)"))
            else:
                print("[local] init check: equal to the within-study reference")
            if protocol and diff:
                raise InitCheckFailed(f"initial weights differ from {reference_path()} in {diff}; "
                                      "the run stops before epoch 1")
            return model
        return HierarchicalNet

    def install_training_patches(self, s0, expected, reference: dict | None) -> None:
        """Hooks for the final call; nothing here draws from an RNG."""
        ns = self.ns
        check_released_settings(ns)
        ns["KFold"] = rg.StudyKFold                       # L1245; validation = study group 2 (DESIRED_FOLD)
        ns["make_graph"] = self.wrap_make_graph(self.guard(lp.blocked_make_graph_for(ns)))
        ns["compute_max_in_degree_and_histogram"] = self.degree_stand_in
        orig_maker = ns["data_loader_maker_hierarchical"]

        def data_loader_maker_hierarchical(X_, y_, *a, **k):
            if k.get("batch_size", 1) != 1:
                raise RuntimeError("the model's head (mlp(x.T)) needs batch size 1")
            loader = orig_maker(X_, y_, *a, **k)
            self.made.append({"ids": [str(i) for i in X_.index], "age": np.asarray(y_, dtype=float), "loader": loader})
            if len(self.made) == 3 and self.hooks is not None:   # L1298-1315: train, val, test
                self.hooks.eval_loaders = {"val": self.made[1]["loader"], "test": self.made[2]["loader"]}
            return loader
        ns["data_loader_maker_hierarchical"] = data_loader_maker_hierarchical
        ns["HierarchicalNet"] = self.checked_model(ns["HierarchicalNet"], s0, expected, reference)
        print(f"[local] final call: KFold -> StudyKFold (group {VAL_GROUP} of {K_FOLDS}), make_graph -> blocked + "
              f"arm {self.args.arm}, degree -> the real graph's, model -> init check")

    def check_degree_buffers(self, model) -> dict:
        """The model's PNA buffers must be the ones the stand-in's degree vector gives."""
        import torch
        if self.deg is None:
            raise RuntimeError("degree vector missing: the degree stand-in was not called")
        want = pna_degree_buffers(self.deg)
        agg = model.LastLayer.aggr_module
        got = (agg.avg_deg_lin.detach().cpu(), agg.avg_deg_log.detach().cpu())
        ok = torch.equal(got[0], want[0]) and torch.equal(got[1], want[1])
        out = {"avg_deg_lin": float(got[0]), "avg_deg_log": float(got[1]), "equal_ours": ok}
        if not ok:
            raise RuntimeError(f"LastLayer PNA buffers {out} differ from the degree stand-in's")
        return out

    # -- after training -------------------------------------------------------------
    def _check_rows(self) -> tuple:
        """Captured loaders: test rows, validation = study group 2 (also by P6's rule), partition."""
        from splits import group_folds
        ns = self.ns
        if len(self.made) != 3:
            raise RuntimeError(f"expected 3 loaders (train, val, test), got {len(self.made)}")
        tr_m, va_m, te_m = self.made
        outer = ns["train_combined"]
        outer_ids = [str(i) for i in outer.index]
        test_ids = [str(i) for i in ns["test_combined"].index]
        val_ids = rg.StudyKFold.seen.get(VAL_GROUP)
        if te_m["ids"] != test_ids or va_m["ids"] != val_ids:
            raise RuntimeError("captured loaders do not match the test rows / validation study group")
        if set(tr_m["ids"]) & set(val_ids) or set(tr_m["ids"]) | set(val_ids) != set(outer_ids):
            raise RuntimeError("inner-train and validation rows do not partition the outer-training rows")
        g = group_folds(outer["dataset"].astype(str).to_numpy(), rg.INNER_FOLDS, seed=rg.INNER_SEED)
        if [i for i, f in zip(outer_ids, g) if f == VAL_GROUP] != val_ids:
            raise RuntimeError("validation rows differ from P6's rule (group_folds, seed 0, group 2)")
        return tr_m, va_m, te_m, val_ids, test_ids

    def write_stalled(self, hooks, meta: dict) -> dict:
        """Stall rule fired: record the R2 history; no predictions are written."""
        tr_m, va_m, te_m, val_ids, test_ids = self._check_rows()
        h = hooks.hist
        rec = {"fold": self.args.lso_fold, "arm": self.args.arm, "tag": self.args.tag,
               "smoke": bool(self.args.lso_smoke), "result": "not trained (stall rule)",
               "stop_reason": hooks.stop_reason,
               "stall_rule": {"epochs": STALL_EPOCHS, "rule": f"training R2 <= 0 in each of the first {STALL_EPOCHS} "
                                                              "epochs (protocol_p1.md section 8, 08:51)",
                              "fired": True},
               "train_r2": list(h["train_r2"]), "epochs_run": len(h["train_r2"]),
               "history": {k: list(h[k]) for k in ("train_loss", "train_r2", "val_mae", "test_mae", "lr")},
               "inner_validation": {"group": VAL_GROUP, "n_inner_train": len(tr_m["ids"]), "n_val": len(val_ids)},
               **self.split_info, "file_order": self.file_order, "graph": self.graph, "degree": self.degree,
               "init_check": self.init, "processes": hooks.processes, "log_csv": str(hooks.log_csv),
               **{k: v for k, v in meta.items() if k != "t_start"}}
        path = self.out_dir / f"stalled_{self.name}.json"
        path.write_text(json.dumps(rec, indent=2, default=float))
        print(f"[local] STALLED: {hooks.stop_reason}; wrote {path} (no predictions)")
        return rec

    def final_eval(self, hooks, meta: dict) -> dict:
        """Score ours_best_val.pth with the authors' test_hierarchical; write predictions and the summary."""
        import torch
        ns, args = self.ns, self.args
        if not args.lso_smoke and hooks.stop_reason is None:
            # protocol runs always end by the cap or the patience rule; anything else was cut short
            raise RuntimeError("protocol run without a stop reason (cap or patience): not scored; "
                               "continue it with --resume")
        tr_m, va_m, te_m, val_ids, test_ids = self._check_rows()
        tr_m["loader"] = None                       # free the training graphs before scoring
        gc.collect()
        if not hooks.best_path.exists():
            raise RuntimeError(f"{hooks.best_path} not found: no epoch finished")
        val_hist = np.asarray(hooks.hist["val_mae"], dtype=float)
        chosen = int(np.argmin(np.nan_to_num(val_hist, nan=np.inf))) + 1
        hooks.check_best_checkpoint()            # the file is the chosen epoch's (as ours_last.pth recorded)
        model, device = hooks.model, ns["device"]
        model.load_state_dict(torch.load(hooks.best_path, map_location=device, weights_only=True))
        buffers = self.check_degree_buffers(model)
        dataset_of = self.folds["dataset"]
        criterion = torch.nn.MSELoss()           # test_hierarchical takes it but does not use it
        parts, mae = [], {}
        for split, m in (("val", va_m), ("test", te_m)):    # val first, as in the loop
            loader, ids, age = m["loader"], m["ids"], m["age"]
            if args.max_eval:
                loader = ns["DataLoader"](loader.dataset[:args.max_eval], batch_size=1)
                ids, age = ids[:args.max_eval], age[:args.max_eval]
            out = hooks.orig_test(loader, model, criterion, None, False)
            truths, pred = np.asarray(out[3], dtype=float), np.asarray(out[4], dtype=float)
            if len(pred) != len(ids) or not np.allclose(truths, age, atol=1e-4):
                raise RuntimeError(f"{split}: the scored rows are not the captured rows in loader order")
            mae[split] = float(out[0])
            parts.append(pd.DataFrame({"sample": ids, "dataset": dataset_of.reindex(ids).to_numpy(), "age": age,
                                       "pred": pred, "split": split}))
        logged = {"val": float(val_hist[chosen - 1]), "test": float(hooks.hist["test_mae"][chosen - 1])}
        max_diff = max(abs(mae["val"] - logged["val"]), abs(mae["test"] - logged["test"]))
        if not args.lso_smoke and not max_diff <= rr.MAX_RESCORE_DIFF:
            raise FatalRunError(f"rescored MAE differs from the logged epoch-{chosen} MAE by {max_diff:.4f} years "
                                f"(> {rr.MAX_RESCORE_DIFF}): ours_best_val.pth is not the logged model")
        pred_df = pd.concat(parts, ignore_index=True)
        pred_df.insert(0, "fold", args.lso_fold)
        pred_df.insert(1, "arm", args.arm)
        pred_df["epoch"] = chosen
        self.out_dir.mkdir(parents=True, exist_ok=True)
        pred_path = self.out_dir / f"predictions_{self.name}.csv.gz"
        pred_df.to_csv(pred_path, index=False)
        # scaled to the protocol's cap, whatever --max-epochs a smoke run used
        timing = rr.timing_estimate(hooks.timing, len(tr_m["ids"]), len(val_ids), len(test_ids), rr.LSO_MAX_EPOCHS)
        if timing is not None and hooks.first_epoch_t is not None and "t_start" in meta:
            timing["setup_s"] = round(hooks.first_epoch_t - meta["t_start"], 1)
        meta = {k: v for k, v in meta.items() if k != "t_start"}
        h = hooks.hist
        summary = {
            "fold": args.lso_fold, "arm": args.arm, "tag": args.tag, "order": args.order, "graph_impl": args.graph,
            "smoke": bool(args.lso_smoke), "max_epochs": args.max_epochs, "patience": args.patience,
            "max_steps": args.max_steps, "max_eval": args.max_eval,
            "inner_validation": {"folds": rg.INNER_FOLDS, "seed": rg.INNER_SEED, "group": VAL_GROUP,
                                 "same_rows_as_p6_rule": True, "n_inner_train": len(tr_m["ids"]),
                                 "n_val": len(val_ids),
                                 "val_studies": sorted(dataset_of.reindex(val_ids).astype(str).unique())},
            **self.split_info,
            "within_split_check": self.within,
            "chosen_epoch": chosen, "epochs_run": len(val_hist), "stop_reason": hooks.stop_reason,
            "possibly_capped": bool(chosen >= rr.CAPPED_EPOCH),
            "val_mae": mae["val"], "test_mae": mae["test"], "logged_mae_at_chosen_epoch": logged,
            "max_abs_diff_vs_log": max_diff, "selection": hooks.summary(),
            "best_checkpoint": {"epoch": hooks.best_epoch, "sha256": hooks.best_sha256},
            "authors_rule": "validation MAE improves and test MAE < 5.5 (L1436); logged as their_rule_saved, "
                            "not used; their lowest-test checkpoint is not written",
            "stall_rule": {"epochs": STALL_EPOCHS, "rule": f"training R2 <= 0 in each of the first {STALL_EPOCHS} "
                                                           "epochs stops the run", "fired": False,
                           "train_r2_first_epochs": list(h["train_r2"][:STALL_EPOCHS])},
            "file_order": self.file_order, "graph": self.graph, "degree": self.degree, "pna_buffers": buffers,
            "init_check": self.init, "frames_deleted": self.dropped,
            "processes": hooks.processes,   # each process: pid, start, copy/module hashes, versions, epochs trained
            "rescored": bool(getattr(args, "rescore", False)), "previous_run": getattr(args, "previous_run", None),
            "model": {"class": type(model).__name__, "n_parameters": int(sum(p.numel() for p in model.parameters()))},
            "timing": timing, "predictions": str(pred_path), "log_csv": str(hooks.log_csv),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            **meta,
        }
        (self.out_dir / f"summary_{self.name}.json").write_text(json.dumps(summary, indent=2, default=float))
        print(f"[local] LSO fold {args.lso_fold} arm {args.arm}: epoch {chosen} of {len(val_hist)} "
              f"({hooks.stop_reason}); val MAE {mae['val']:.4f}, test MAE {mae['test']:.4f} "
              f"(log: {logged['val']:.4f} / {logged['test']:.4f})")
        if args.lso_smoke and timing is not None:
            print(f"[local] timing: {timing['per_train_sample_s']:.4f} s per training sample, "
                  f"{timing['per_eval_sample_s']:.4f} s per eval sample -> about {timing['epoch_estimate_s'] / 60:.1f} "
                  f"min per full epoch ({len(tr_m['ids'])} train + {len(val_ids) + len(test_ids)} eval rows), "
                  f"{timing['run_estimate_h_at_cap']:.1f} h at the {timing['epochs_cap']}-epoch cap"
                  + (f"; setup {timing['setup_s']:.0f} s" if "setup_s" in timing else ""))
        return summary


class _NoFrame:
    """Stands in for the per-age-group table while finished epochs are replayed: the authors
    write it to CSV when their rule fires (L1442-1447) and print it every 10 epochs (L1467-1471)."""

    def to_csv(self, *args, **kwargs):
        return None

    def to_string(self, *args, **kwargs):
        return "(replayed epoch: per-age-group table not recomputed)"


class SeqLsoHooks(rg.TrainHooks):
    """Runner-level additions around the authors' unchanged loop (``cross_validation_training``).

    Differences from P3's hooks (``run_graphage.TrainHooks``):

    * ``train_hierarchical`` returns 4 values and ``test_hierarchical`` 6; while replaying,
      the stored floats are returned (the authors' CSV line formats all of them);
    * validation and test are labelled by LOADER IDENTITY (the captured val and test loaders),
      and validation must come first in each epoch;
    * the epoch ends in ``save_cv_checkpoint`` (L1459, after the scheduler step and the
      authors' saves), which never writes the authors' resume file;
    * the P5 stall rule (training R2 <= 0 in each of the first 10 epochs) stops the run;
    * the CSV adds train MAE/MSE/R2, validation and test MSE/R2 and the per-phase seconds.

    Inherited unchanged: replay of finished epochs on ``--resume`` (no compute, no loader pass,
    no RNG draw, no saves), restore of model/optimizer/scheduler/RNG, ``write_csv``, ``summary``.
    Borrowed from P4: the check that ``ours_best_val.pth`` is the file ``ours_last.pth`` recorded.
    """

    def __init__(self, ns: dict, args, run_dir: Path, log_csv: Path):
        super().__init__(ns, args, run_dir, log_csv)
        self.hist = {k: list(self.hist.get(k, [])) for k in HIST_KEYS}
        if any(len(v) != self.replay_upto for v in self.hist.values()):
            raise FatalRunError(f"{self.last_path}: history columns do not all have {self.replay_upto} epochs")
        self.val_epoch = None
        self.timing: list[dict] = []
        self.first_epoch_t = None
        self.eval_loaders: dict = {}
        self.orig_test = None
        # A new best is first written here, then ours_last.pth (which records its sha256), then renamed
        # over ours_best_val.pth, so a stop at any point leaves a pair a resume can repair.
        self.next_path = run_dir / "ours_best_val.next.pth"
        self.best_epoch, self.best_sha256 = None, None
        self.processes: list[dict] = []   # one record per process that worked on this run (also in ours_last.pth)
        if self.state is not None:
            self.best_epoch, self.best_sha256 = self.state.get("best_epoch"), self.state.get("best_sha256")
            self.processes = [dict(p) for p in self.state.get("processes", [])]
            self.finish_staged_best()
            self.check_best_checkpoint()
        elif self.next_path.exists():
            self.next_path.unlink()          # staged before any ours_last.pth existed: from an unsaved epoch 1

    def finish_staged_best(self):
        """Repair a stop between the two saves of an improving epoch (see ``end_epoch``)."""
        if not self.next_path.exists():
            return
        if self.best_sha256 is not None and rr.file_sha256(self.next_path) == self.best_sha256:
            os.replace(self.next_path, self.best_path)       # ours_last.pth was saved: finish the rename
            print(f"[local] resume: finished the interrupted rename of {self.next_path.name} (epoch {self.best_epoch})")
        else:
            self.next_path.unlink()                           # ours_last.pth was not saved: an unsaved epoch's file
            print(f"[local] resume: removed a staged best checkpoint that {self.last_path.name} does not know")

    def check_best_checkpoint(self):
        """P4's check (ours_best_val.pth is the epoch-``best_epoch`` file ours_last.pth recorded); a
        mismatch cannot be fixed by a retry."""
        try:
            rr.RelAgeHooks.check_best_checkpoint(self)
        except RuntimeError as e:
            raise FatalRunError(str(e)) from e

    def start_process(self, provenance: dict) -> None:
        """Record this process (hashes, versions, epochs it trains) next to the earlier ones."""
        self.processes.append({"pid": os.getpid(),
                               "started": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
                               "copy_sha256": provenance["copy_sha256"], "modules": provenance["modules"],
                               "versions": versions(), "resumed_from_epoch": self.resumed_from,
                               "first_epoch": None, "last_epoch": None})

    def role_of(self, loader) -> str:
        for role, known in self.eval_loaders.items():
            if loader is known:
                return role
        raise RuntimeError("test_hierarchical() got a loader that is neither the captured validation loader "
                           "nor the test loader")

    def install(self):
        import torch
        ns, hooks, args = self.ns, self, self.args
        orig_train = ns["train_hierarchical"]
        self.orig_test = orig_test = ns["test_hierarchical"]
        DataLoader = ns["DataLoader"]

        def train_hierarchical(train_loader, model, optimizer, criterion, epoch, show_plot=True):
            hooks.model, hooks.optimizer = model, optimizer
            reason = rg.early_stop(hooks.hist["val_mae"], epoch, args.max_epochs, args.patience)
            if reason:
                hooks.stop_reason = reason
                raise rg.StopTraining(reason)
            reason = stall_reason(hooks.hist["train_r2"], epoch)
            if reason:
                hooks.stop_reason = reason
                raise StopStall(reason)
            hooks.cur_epoch, hooks.val_epoch, hooks._pending = epoch, None, {}
            if epoch <= hooks.replay_upto:      # finished epoch: no compute, no loader pass, no RNG draw
                h = hooks.hist
                return tuple(h[k][epoch - 1] for k in ("train_loss", "train_mae", "train_mse", "train_r2"))
            if not hooks.restored:
                hooks.restore()
            loader = train_loader
            if args.max_steps:
                loader = DataLoader(train_loader.dataset[:args.max_steps], batch_size=1)
            rg.cuda_sync()
            hooks.t_epoch = time.perf_counter()
            if hooks.first_epoch_t is None:
                hooks.first_epoch_t = hooks.t_epoch
            out = orig_train(loader, model, optimizer, criterion, epoch, show_plot)
            rg.cuda_sync()
            hooks._pending = {"train_loss": float(out[0]), "train_mae": float(out[1]), "train_mse": float(out[2]),
                              "train_r2": float(out[3]), "train_s": time.perf_counter() - hooks.t_epoch,
                              "n_train": len(loader.dataset)}
            return out

        def test_hierarchical(loader, model, criterion, epoch=None, show_plot=True):
            role = hooks.role_of(loader)
            if epoch is None or epoch != hooks.cur_epoch:
                raise RuntimeError(f"test_hierarchical() called outside the training loop (epoch {epoch}, "
                                   f"current {hooks.cur_epoch})")
            if role == "test" and hooks.val_epoch != epoch:
                raise RuntimeError(f"the test loader was scored before the validation loader in epoch {epoch}")
            if epoch <= hooks.replay_upto:
                if role == "val":
                    hooks.val_epoch = epoch
                h = hooks.hist
                return (h[f"{role}_mae"][epoch - 1], h[f"{role}_mse"][epoch - 1], h[f"{role}_r2"][epoch - 1],
                        None, None, _NoFrame())
            if args.max_eval:
                loader = DataLoader(loader.dataset[:args.max_eval], batch_size=1)
            rg.cuda_sync()
            t0 = time.perf_counter()
            out = orig_test(loader, model, criterion, epoch, show_plot)
            rg.cuda_sync()
            hooks._pending.update({f"{role}_mae": float(out[0]), f"{role}_mse": float(out[1]),
                                   f"{role}_r2": float(out[2]), f"{role}_s": time.perf_counter() - t0,
                                   f"n_{role}": len(loader.dataset)})
            if role == "val":
                hooks.val_epoch = epoch
            return out

        class LoggedPlateau(ns["ReduceLROnPlateau"]):
            """The authors' scheduler on validation MAE (L1352, L1425); no step while replaying."""

            def __init__(self, *a, **k):
                super().__init__(*a, **k)
                hooks.scheduler = self

            def step(self, metrics, *a, **k):
                if hooks.replaying():
                    return None
                if float(metrics) != hooks._pending.get("val_mae"):
                    raise RuntimeError("the scheduler was stepped on something other than this epoch's validation MAE")
                return super().step(metrics, *a, **k)

        def save_cv_checkpoint(path, model, optimizer, scheduler, epoch, best_val_mae, best_test_mae, fold, params,
                               train_losses, val_maes, test_maes, deg):
            # Replaces the authors' per-epoch resume file (L1166-1188): it restores no RNG state, and
            # its deg would replace ours on a restart. Ours (ours_last.pth) is written instead.
            if hooks.replaying():
                return None
            hooks.end_epoch(epoch, scheduler, best_val_mae, train_losses, val_maes, test_maes)

        def save(obj, f, *a, **k):
            name = os.path.basename(str(f))
            if hooks.replaying():
                print(f"[local] replay: not saving {name}")
                return None
            if CKPT_FILE.match(name) or BEST_TEST_FILE.match(name):
                print(f"[local] {name} not written (P5: no authors' resume file, no test-chosen checkpoint)")
                return None
            return hooks.real_save(obj, f, *a, **k)

        ns["train_hierarchical"], ns["test_hierarchical"] = train_hierarchical, test_hierarchical
        ns["ReduceLROnPlateau"] = LoggedPlateau
        ns["save_cv_checkpoint"] = save_cv_checkpoint
        torch.save = save

    def end_epoch(self, epoch: int, scheduler, authors_best_val, train_losses, val_maes, test_maes):
        """After the epoch's scheduler step and the authors' saves: check, log, checkpoint, CSV."""
        p = self._pending
        missing = [k for k in ("train_loss", "val_mae", "test_mae") if k not in p]
        if missing:
            raise RuntimeError(f"epoch {epoch} ended without {missing}")
        if scheduler is not self.scheduler:
            raise RuntimeError("save_cv_checkpoint got another scheduler than the one the hooks captured")
        val, tst = p["val_mae"], p["test_mae"]
        if len(val_maes) != epoch or (float(train_losses[-1]), float(val_maes[-1]), float(test_maes[-1])) != (
                p["train_loss"], val, tst):
            raise RuntimeError("the authors' history lists differ from the values the hooks recorded")
        their = bool(val < self.their_best and tst < AUTHORS_RULE_TEST_MAX)     # L1436
        if their:
            self.their_best = val
        if float(authors_best_val) != self.their_best:
            raise RuntimeError("the replica of the authors' save rule differs from their best_val_mae")
        lr = float(self.optimizer.param_groups[0]["lr"])
        row = {"train_loss": p["train_loss"], "val_mae": val, "test_mae": tst, "lr": lr,
               "epoch_s": time.perf_counter() - self.t_epoch, "their_rule_saved": their,
               "ram_peak_gb": peak_rss_gb(),
               "gpu_peak_allocated_gb": rg.gpu_peak().get("gpu_peak_allocated_gb", float("nan")),
               **{k: p[k] for k in ("train_mae", "train_mse", "train_r2", "val_mse", "val_r2", "test_mse", "test_r2",
                                    "train_s", "val_s", "test_s")}}
        for k in HIST_KEYS:
            self.hist[k].append(row[k])
        staged = False
        if val < self.ours_best:                 # NaN never counts as better; the first minimum is kept
            self.ours_best = val
            atomic_save(self.model.state_dict(), self.next_path, save=self.real_save)
            self.best_epoch, self.best_sha256 = epoch, rr.file_sha256(self.next_path)
            staged = True
        proc = self.processes[-1]
        proc["first_epoch"] = proc["first_epoch"] or epoch
        proc["last_epoch"] = epoch
        # Written after the epoch's three loader passes and the scheduler step, so the stored RNG state
        # is the one the next epoch starts from. It records the new best file's epoch and sha256 before
        # that file replaces ours_best_val.pth; a resume finishes or drops a pending rename.
        atomic_save({"epoch": epoch, "model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
                     "scheduler": scheduler.state_dict(), "history": self.hist,
                     "their_best": self.their_best, "ours_best": self.ours_best, "rng": rg.rng_state(),
                     "best_epoch": self.best_epoch, "best_sha256": self.best_sha256, "processes": self.processes},
                    self.last_path, save=self.real_save)
        if staged:
            os.replace(self.next_path, self.best_path)
        self.write_csv()
        self.timing.append({"epoch": epoch, **{k: p[k] for k in ("n_train", "n_val", "n_test", "train_s", "val_s",
                                                                  "test_s")}})
        # train R2 at full precision: a value such as 3e-05 must not print as 0.0000 for the stall checks
        print(f"[local] epoch {epoch}: train loss {p['train_loss']:.4f} train R2 {p['train_r2']} "
              f"val MAE {val:.4f} test MAE {tst:.4f} lr {lr:.2e} ({row['epoch_s']:.0f} s) "
              f"authors' rule saved: {their}")
        # The queue's stall check reads lines in this format (the GraphAge and RelAge codes print
        # them; graphage-seq prints "  Train - Loss: ..." instead). Printed for new epochs only, so a
        # resumed run never repeats a line in the queue's log.
        print(f"Epoch {epoch}/1000, Loss: {p['train_loss']}, MAE: {p['train_mae']}, MSE: {p['train_mse']}, "
              f"R2: {p['train_r2']}")


# ---------------------------------------------------------------- the runs

def run_lso(args, ns: dict, lso: SeqLso, run_dir: Path, out_dir: Path, order: list, provenance: dict,
            reference: dict | None, t_start: float) -> int:
    """Pieces A, B, C and F with the hooks, then the final scoring (``main``'s body). Returns the exit code."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.show = closing_show(run_dir / "figures", keep=FIGURES_KEPT)
    force_weights_only()
    import torch

    pieces = split_copy(COPY.read_text(encoding="utf-8"))
    hooks = SeqLsoHooks(ns, args, run_dir, out_dir / f"train_log_{lso.name}.csv")
    hooks.start_process(provenance)
    lso.hooks = hooks
    phase: dict = {}
    print(f"[local] graphage-seq lso: fold {args.lso_fold}, arm {args.arm}, cap {args.max_epochs} epochs, patience "
          f"{args.patience}, stall rule {STALL_EPOCHS} epochs, smoke {args.lso_smoke}, run_dir {run_dir}")
    print(f"[local] free RAM at start: {free_ram_gb():.1f} GB")
    run_piece(ns, pieces, "A", phase)
    check_device(ns, args.lso_smoke)
    gc.collect()
    wait_for_ram(args.need_ram_start)            # before the data: the process holds almost nothing yet
    with contextlib.ExitStack() as ctx:
        ctx.enter_context(listdir_order(ALL_ORGANS, order))
        ctx.enter_context(lso.recording_reads())
        lso.before_data_cell()
        run_piece(ns, pieces, "B", phase)
    lso.within = within_split_check(ns)         # before regrouping: proves the Spartan order
    lso.after_data_cell()                         # outer-training rows / test studies of fold F
    lso.check_file_order(order, args.order)
    lso.dropped = drop_names(ns, AFTER_B_UNUSED)
    os.environ["GRAPHAGE_SEQ_CHECKPOINT_DIR"] = str(run_dir / "checkpoint")   # read at L1158
    run_piece(ns, pieces, "C", phase)
    check_checkpoint_dir(ns, run_dir)
    lso.dropped += drop_names(ns, AFTER_C_UNUSED)
    # Everything the copy draws before the model (seed 0 at L59-64, then the module-level checks
    # in C) does not depend on the data. Between here and the model, only the degree function's
    # loader pass draws (one int64 from the torch CPU generator).
    s0 = torch.get_rng_state()
    expected = advance(s0)
    lso.install_training_patches(s0, expected, reference)
    hooks.install()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    stalled = False
    try:
        run_piece(ns, pieces, "F", phase)
        n_done = len(hooks.hist["val_mae"])
        if hooks.stop_reason is None and n_done < NUM_EPOCHS_RELEASED:
            # The authors' loop catches KeyboardInterrupt (L1473-1475) and returns normally. Such a run is
            # cut short: score nothing and write no summary; ours_last.pth stays the resume point.
            raise RuntimeError(f"the training loop returned without the runner's stop after {n_done} epochs "
                               "(interrupted?); no predictions or summary written; continue with --resume")
        print("[local] warning: the training loop ran all its epochs without the runner's stop")
    except rg.StopTraining as stop:
        print(f"[local] training stopped: {stop}")
    except StopStall as stop:
        stalled = True
        print(f"[local] training stopped: {stop}")
    hooks.state = None   # a resumed run that stops at once still holds ours_last.pth in RAM
    gc.collect()
    meta = {"t_start": t_start, "wall_s_total": round(time.perf_counter() - t_start, 1), "phase_seconds": phase,
            "run_dir": str(run_dir), "rss_gb_end": process_rss_gb(), "ram_peak_gb": peak_rss_gb(),
            "provenance": {**provenance, "versions": versions()},
            "figures_saved": min(plt.show.counter["n"], FIGURES_KEPT), **rg.gpu_peak()}
    if stalled:
        lso.write_stalled(hooks, meta)
        return EXIT_STALLED
    lso.final_eval(hooks, meta)
    return 0


class WithinReference:
    """``--init-check within``: hooks for the authors' within-study final call, stopped at the model.

    Nothing of the LSO path is installed: the authors' ``KFold`` (fold 2), their degree
    function and the real graph stay. Run-only changes as in every run: the row-blocked graph
    builder (same edges) and a RAM wait before it.
    """

    def __init__(self, ns: dict, args, run_dir: Path, provenance: dict, within: dict):
        self.ns, self.args, self.run_dir, self.provenance, self.within = ns, args, run_dir, provenance, within
        self.graph: dict = {}
        self.real_ei = None
        self.degree_check: dict = {}
        self.reference: dict | None = None

    def install(self, s0, expected) -> None:
        import torch
        ns = self.ns
        check_released_settings(ns)
        blocked = lp.blocked_make_graph_for(ns)

        def make_graph(information, threshold_corr, threshold_dist, meth, cpg2node, chromosomes):
            if self.graph:
                raise RuntimeError("make_graph called a second time")
            n_nodes = check_node_order(ns, information, meth)
            gc.collect()
            wait_for_ram(self.args.need_ram)
            ei, ea = blocked(information, threshold_corr, threshold_dist, meth, cpg2node, chromosomes)
            from search_graphage_order import FINGERPRINT
            self.graph = {"n_edges": int(ei.shape[1]), "n_nodes": n_nodes,
                          **edge_digest(ei.numpy(), ea.numpy(), FINGERPRINT, n_nodes=n_nodes)}
            self.real_ei = ei
            print(f"[local] within-study graph: {ei.shape[1]} edges")
            return ei, ea

        authors_degree = ns["compute_max_in_degree_and_histogram"]

        def compute_max_in_degree_and_histogram(loader):
            # P3's stand-in on the same loader, under fork_rng so the authors' function then runs
            # from the same RNG state: both must give the same result and leave the same state.
            with torch.random.fork_rng(devices=[]):
                for _ in loader:
                    break
                ours = rg.authors_degree_histogram(self.real_ei, len(loader.dataset))
                ours_state = torch.get_rng_state()
            theirs = authors_degree(loader)
            same = ours[0] == theirs[0] and torch.equal(ours[1], theirs[1])
            same_state = torch.equal(ours_state, torch.get_rng_state())
            lin, log = pna_degree_buffers(theirs[1])
            self.degree_check = {"stand_in_equals_authors": bool(same), "rng_state_after_equal": bool(same_state),
                                 "n_inner_train": len(loader.dataset), "max_target_node": int(theirs[0]),
                                 "avg_deg_lin": float(lin), "avg_deg_log": float(log)}
            print(f"[local] degree stand-in vs the authors' function: {self.degree_check}")
            if not (same and same_state):
                raise RuntimeError("P3's degree stand-in differs from the authors' function on the within-study loader")
            return theirs

        cls = ns["HierarchicalNet"]

        def HierarchicalNet(*a, **k):
            if not torch.equal(torch.get_rng_state(), expected):
                raise InitCheckFailed("within-study path: the RNG state at model creation is not the state after "
                                      "piece C plus one DataLoader draw")
            if self.graph.get("n_edges") != WITHIN["n_edges"]:
                raise RuntimeError(f"within-study graph has {self.graph.get('n_edges')} edges, "
                                   f"expected {WITHIN['n_edges']}")
            model = build_model(ns, cls, HierarchicalNet, *a, **k)
            rec = {**init_record(model, s0, expected), "device": ns["device"].type}
            self.reference = {
                "what": "initial weights of graphage-seq's HierarchicalNet on the authors' within-study path "
                        "(KFold fold 2, their degree function, real graph), stopped at model creation; "
                        "every P5 protocol run must match INIT_KEYS",
                "created": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
                **rec, "init_keys": list(INIT_KEYS), "expected_state_ok": True,
                "degree_check": self.degree_check,
                "within": {**self.within, "n_edges": self.graph["n_edges"], "n_nodes": self.graph["n_nodes"],
                           "edge_sha256": self.graph["sha256_sorted_int64_keys"]},
                "versions": versions(), "copy_sha256": self.provenance["copy_sha256"],
                "modules": self.provenance["modules"], "run_dir": str(self.run_dir)}
            path = reference_path()
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.reference, indent=2, default=float))
            os.replace(tmp, path)
            print_init(rec, "[local] reference initial parameters")
            print(f"[local] wrote {path}")
            raise StopInit
        ns["make_graph"] = make_graph
        ns["compute_max_in_degree_and_histogram"] = compute_max_in_degree_and_histogram
        ns["HierarchicalNet"] = HierarchicalNet


def run_within(args, ns: dict, run_dir: Path, order: list, provenance: dict) -> dict:
    """``--init-check within``: the authors' within-study path up to model creation."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.show = closing_show(run_dir / "figures", keep=FIGURES_KEPT)
    force_weights_only()
    import torch

    pieces = split_copy(COPY.read_text(encoding="utf-8"))
    phase: dict = {}
    print(f"[local] graphage-seq init check (within-study reference), run_dir {run_dir}")
    print(f"[local] free RAM at start: {free_ram_gb():.1f} GB")
    run_piece(ns, pieces, "A", phase)
    check_device(ns, smoke=False)
    gc.collect()
    wait_for_ram(args.need_ram_start)
    with listdir_order(ALL_ORGANS, order):
        run_piece(ns, pieces, "B", phase)
    within = within_split_check(ns)
    drop_names(ns, AFTER_B_UNUSED)
    os.environ["GRAPHAGE_SEQ_CHECKPOINT_DIR"] = str(run_dir / "checkpoint")
    run_piece(ns, pieces, "C", phase)
    check_checkpoint_dir(ns, run_dir)
    drop_names(ns, AFTER_C_UNUSED)
    s0 = torch.get_rng_state()
    expected = advance(s0)
    ref = WithinReference(ns, args, run_dir, provenance, within)
    ref.install(s0, expected)
    try:
        run_piece(ns, pieces, "F", phase)
    except StopInit:
        pass
    else:
        raise RuntimeError("the final call ended without creating the model")
    print(f"[local] init check within done ({phase})")
    return ref.reference


def default_run_dir(args) -> Path:
    """<runs root>/graphage_seq_lso{_smoke}_f<F>_<arm><tag> (outside the synced Drive folder)."""
    return DEFAULT_RUNS_ROOT / (f"graphage_seq_lso{'_smoke' if args.lso_smoke else ''}"
                                f"_f{args.lso_fold}_{args.arm}{args.tag}")


def lock_holder_is_this_run(pid: int, fold=None, arm=None, init_check: bool = False) -> bool:
    """True only if ``pid`` is a live python process running this runner for this fold and arm (or
    ``--init-check``). After a reboot, a PID left in a lock file can belong to any other process."""
    import psutil
    try:
        proc = psutil.Process(pid)
        if not proc.is_running() or proc.status() == psutil.STATUS_ZOMBIE:
            return False
        name, cmd = proc.name().lower(), [str(c) for c in proc.cmdline()]
    except (psutil.Error, OSError):        # gone, or not ours to inspect: not this runner
        return False
    if "python" not in name or not any(Path(c).name == Path(__file__).name for c in cmd):
        return False

    def value(flag, default=None):
        for i, c in enumerate(cmd):
            if c == flag and i + 1 < len(cmd):
                return cmd[i + 1]
            if c.startswith(flag + "="):
                return c.split("=", 1)[1]
        return default
    if init_check:
        return value("--init-check") is not None
    return value("--lso-fold") == str(fold) and value("--arm", "real") == arm and value("--init-check") is None


@contextlib.contextmanager
def run_lock(run_dir: Path, fold=None, arm=None, init_check: bool = False):
    """``run_dir/.lock`` holds this process's PID while it runs. A lock is held only if its PID is
    this runner on the same run (``lock_holder_is_this_run``); any other lock is removed as stale.
    (P4's ``run_lock`` treats any live PID as a holder.)"""
    lock = run_dir / ".lock"
    for _ in range(2):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            try:
                pid = int(lock.read_text().strip() or 0)
            except (OSError, ValueError):
                pid = 0
            if pid and lock_holder_is_this_run(pid, fold, arm, init_check):
                raise SystemExit(f"{run_dir} is in use by process {pid} (delete {lock} if that is wrong)")
            print(f"[local] removing a stale lock {lock} (process {pid} is not this run)")
            lock.unlink(missing_ok=True)
    else:
        raise SystemExit(f"could not create {lock}")
    try:
        os.write(fd, str(os.getpid()).encode())
    finally:
        os.close(fd)
    try:
        yield
    finally:
        lock.unlink(missing_ok=True)


@contextlib.contextmanager
def logged_run(run_dir: Path, append: bool, fold=None, arm=None, init_check: bool = False):
    """Lock the run folder, change into it, and copy stdout and stderr to log.txt."""
    with run_lock(run_dir, fold, arm, init_check):
        cwd = os.getcwd()
        os.chdir(run_dir)    # anything the copy writes to its cwd stays in the run folder
        out, err = sys.stdout, sys.stderr
        sys.stdout = tee = rg.Tee(run_dir / "log.txt", "a" if append else "w")
        sys.stderr = rr._StderrTee(tee, err)    # warnings, tracebacks and progress bars also go to log.txt
        try:
            yield
        finally:
            sys.stdout, sys.stderr = out, err
            tee.file.close()
            os.chdir(cwd)


def init_check_main(args) -> None:
    path = reference_path()
    if path.exists():
        raise SystemExit(f"{path} exists: the reference is written once. Move it away first (a regenerated "
                         "reference must be recorded in protocol_p1.md section 8)")
    provenance = copy_provenance()
    if PROTOCOL_DEVICE == "cuda" and not cuda_available():
        fatal_exit("the reference is recorded on the GPU, and CUDA is not available")
    run_dir = (args.run_dir or DEFAULT_RUNS_ROOT / "graphage_seq_lso_init_within").resolve()
    if (run_dir / "checkpoint" / "cv_fold2_checkpoint.pth").exists():
        raise SystemExit(f"{run_dir / 'checkpoint' / 'cv_fold2_checkpoint.pth'} exists: the authors' code would "
                         "resume from it and skip the degree function; use another --run-dir")
    run_dir.mkdir(parents=True, exist_ok=True)
    order = rg.load_order("spartan")   # read before chdir: the path may be relative
    ns: dict = {"__name__": "__main__"}
    code = 0
    with logged_run(run_dir, append=False, init_check=True):
        try:
            run_within(args, ns, run_dir, order, provenance)
        except FatalRunError:
            print(traceback.format_exc())    # through the Tee into log.txt
            code = EXIT_FATAL
        except BaseException:
            print(traceback.format_exc())
            raise
    if code:
        raise SystemExit(code)


def main(argv: list | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lso-fold", type=int, choices=range(5), default=None, help="outer fold (test studies)")
    ap.add_argument("--arm", choices=ARMS, default="real", help="graph arm")
    ap.add_argument("--tag", default="", help="suffix of the run dir and output files of a further run, e.g. _r2")
    ap.add_argument("--resume", action="store_true", help="continue from ours_last.pth in the run dir")
    ap.add_argument("--rescore", action="store_true",
                    help="with --resume on a finished run: score ours_best_val.pth again and rewrite the outputs")
    ap.add_argument("--max-epochs", type=int, default=None,
                    help=f"epoch cap (default {rr.LSO_MAX_EPOCHS}; another value makes a smoke run)")
    ap.add_argument("--patience", type=int, default=rg.LSO_PATIENCE,
                    help=f"stop after this many epochs without a better validation MAE (default {rg.LSO_PATIENCE})")
    ap.add_argument("--max-steps", type=int, default=None, help="smoke run: training samples per epoch")
    ap.add_argument("--max-eval", type=int, default=None, help="smoke run: validation/test samples per epoch")
    ap.add_argument("--need-ram", type=float, default=7.0, help="GB free before the graph build (default 7)")
    ap.add_argument("--need-ram-start", type=float, default=None,
                    help=f"GB free before the data is loaded (default --need-ram + {rr.START_RAM_MARGIN_GB:g})")
    ap.add_argument("--run-dir", type=Path, default=None, help=f"working dir (default under {DEFAULT_RUNS_ROOT})")
    ap.add_argument("--init-check", choices=["within"], default=None,
                    help="write the within-study initial-weight reference (once, on the GPU) and stop")
    args = ap.parse_args(argv)
    try:     # the queue reads the log while the run goes on: write each line at once
        sys.stdout.reconfigure(line_buffering=True)
    except (AttributeError, ValueError):
        pass
    # One order and one graph builder for every P5 run (rr.is_smoke and rr.same_settings read them).
    args.order, args.graph, args.keep_periodic = "spartan", "blocked", False
    if args.need_ram_start is None:
        args.need_ram_start = args.need_ram + rr.START_RAM_MARGIN_GB
    if args.init_check:
        if (args.lso_fold is not None or args.resume or args.rescore or args.tag or args.max_steps or args.max_eval
                or args.max_epochs is not None or args.patience != rg.LSO_PATIENCE):
            ap.error("--init-check within takes only --run-dir, --need-ram and --need-ram-start")
        init_check_main(args)
        return
    if args.lso_fold is None:
        ap.error("--lso-fold is required")
    if args.rescore and not args.resume:
        ap.error("--rescore needs --resume")
    if args.max_epochs is None:
        args.max_epochs = rr.LSO_MAX_EPOCHS
    args.lso_smoke = rr.is_smoke(args)
    provenance = copy_provenance()
    if not args.lso_smoke and not cuda_available():
        fatal_exit("protocol runs need CUDA")
    reference = load_reference()
    if not args.lso_smoke:
        if reference is None:
            print(f"[local] {reference_path()} not found: run --init-check within first (on the GPU)")
            raise SystemExit(EXIT_INIT_CHECK)
        drift = drift_from_reference(provenance, reference) + version_drift(reference)
        if drift:
            print(f"[local] {drift} changed since the init reference was written; restore them, or regenerate "
                  "the reference (record it in protocol_p1.md section 8)")
            raise SystemExit(EXIT_INIT_CHECK)
    run_dir = (args.run_dir or default_run_dir(args)).resolve()
    out_dir = run_dir if args.lso_smoke else OUT_DIR
    ns: dict = {"__name__": "__main__"}
    lso = SeqLso(ns, args, out_dir)
    stalled_path = out_dir / f"stalled_{lso.name}.json"
    if stalled_path.exists():
        print(f"[local] {stalled_path} exists: this run stopped under the stall rule and is not resumed "
              "(a rerun covers every arm of the fold and is recorded in protocol section 8; use --tag)")
        raise SystemExit(EXIT_STALLED)
    summary_path = out_dir / f"summary_{lso.name}.json"
    args.previous_run = None
    if summary_path.exists():
        old = json.loads(summary_path.read_text())
        if not args.resume:
            raise SystemExit(f"{summary_path} exists: this run is finished (use --tag for a further run, "
                             "or --resume --rescore to score it again)")
        if rr.same_settings(old, args):
            if not args.rescore:
                print(f"[local] {summary_path} exists: this run is already finished (--rescore scores it again)")
                return
            args.previous_run = {k: old.get(k) for k in PREVIOUS_RUN_KEYS}
        # else: a smoke run continued with other settings (e.g. a higher --max-epochs)
    if not args.resume and any((run_dir / f).exists()
                               for f in ("ours_last.pth", "ours_best_val.pth", "ours_best_val.next.pth")):
        raise SystemExit(f"{run_dir} holds checkpoints of an unfinished run: use --resume, or --tag / remove the "
                         "folder for a new run")
    if (run_dir / "checkpoint" / "cv_fold2_checkpoint.pth").exists():
        raise SystemExit(f"{run_dir / 'checkpoint' / 'cv_fold2_checkpoint.pth'} exists: the authors' code would "
                         "resume from it (its deg, no RNG state); P5 never writes it (remove it)")
    run_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    order = rg.load_order(args.order)   # read before chdir: the path may be relative
    code = 0
    with logged_run(run_dir, append=args.resume, fold=args.lso_fold, arm=args.arm):
        t_start = time.perf_counter()
        try:
            code = run_lso(args, ns, lso, run_dir, out_dir, order, provenance, reference, t_start)
        except InitCheckFailed:
            print(traceback.format_exc())    # through the Tee into log.txt
            code = EXIT_INIT_CHECK
        except FatalRunError:
            print(traceback.format_exc())
            code = EXIT_FATAL
        except BaseException:
            print(traceback.format_exc())
            raise
    if code:
        raise SystemExit(code)


if __name__ == "__main__":
    main()
