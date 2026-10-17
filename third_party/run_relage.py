"""Run the local RelAge-GNN working copy cell by cell under leave-study-out (P4).

The working copy (``Data/external/code/RelAge-GNN_local/relage_local.py``, written by
``make_local_copies.py --only relage``) keeps the notebook's cells and their numbers
(0-based notebook positions, markdown included). This runner executes the kept code
cells up to the training call (cell 190) in one namespace, like Jupyter, and adds only
runtime hooks. It reuses the P3 GraphAge runner (``run_graphage.py``: outer folds,
study-grouped validation, rewiring, degree function, early stop, resume) and
``local_patches.py`` without changing them; the RelAge-only helpers are in
``relage_patches.py``. The rules are fixed in reports/plan/protocol_p1.md (section 6
and the P4 entry of section 8).

Mode:
  lso   P4: the authors' training code (gated ``MultiGraphNet``, cell 116, trained from
        scratch) on the Kaggle data with whole studies held out.
        * ``--lso-fold F``: test = the studies of fold F of our ElasticNet's seed-0 LSO
          folds (results/graphage_split/predictions_cv.csv.gz); the other studies are
          outer-training rows (cell 77's rows, rebuilt in load order, Spartan file order).
        * Validation = study group 2 of 5 of the outer-training studies: ``StudyKFold``
          replaces ``KFold`` in cell 189, and cell 189's ``desired_fold=4`` is set to 2.
          The same rows as P3 and P6.
        * Graphs (cell 59, row-blocked, tested equal): G1 |r| > 0.70 (attribute r),
          G2 same chromosome and |r| > 0.7 (attribute 1), G3 same gene symbol (attribute
          1), from the inner-train rows. ``--arm``: ``real``, ``none`` (three empty edge
          lists) or ``rewired`` (optional P10: each relation rewired on its own, 10
          swaps per edge, seed 0, attribute rows permuted).
        * PNA degrees: ``deg/deg.pt`` is never loaded. ``load_degree_info_torch`` is
          replaced by the authors' degree function (cell 109; the commented-out call in
          cell 189) on the REAL G1, G2, G3 and the inner-train rows; conv k gets G_k,
          in every arm.
        * Training as released (Adam lr 3.2e-5, weight decay 6e-4, MSE, batch size 1,
          4-step gradient accumulation; the scheduler is created but never stepped), but
          stopped at the ``--max-epochs`` cap (100) or after ``--patience`` (20) epochs
          without a better validation MAE (``test2``, cell 123). The authors' save rule
          (test MAE improves) is logged, not used. ``ours_best_val.pth`` is then scored
          on the validation and test rows.
        Outputs in results/third_party/relage_lso/: predictions_f<F>_<arm><tag>.csv.gz
        (fold, arm, sample, dataset, age, pred, split in {val, test}, epoch),
        train_log_f<F>_<arm><tag>.csv (per epoch) and summary_f<F>_<arm><tag>.json.
        Files the notebook writes (checkpoints, ytest.npy, figures, log) go to the run
        folder <runs root>/relage_lso_f<F>_<arm><tag>/ outside Drive. Any setting other
        than the protocol's (cap 100, patience 20, order spartan, blocked graph, no
        ``--max-steps/--max-eval``) makes a smoke run whose outputs stay in its run folder
        (relage_lso_smoke_f<F>_<arm><tag>); a smoke run prints a timing estimate.
        Guards: a finished run is not overwritten (``--tag`` for another; ``--resume`` only
        reports it as finished; ``--resume --rescore`` scores it again); a folder with
        checkpoints needs ``--resume``; a ``.lock`` file keeps a second process out; a best
        checkpoint that ``ours_last.pth`` does not know, a working copy that differs from its
        CHANGES.json, a study order other than the requested one, a ``deg/deg.pt`` in the run
        folder, and (protocol runs) no CUDA or a rescored MAE more than 0.01 years off the log
        all stop the run. RAM: waits for ``--need-ram-start`` GB (default 11) before cell 77 and
        ``--need-ram`` GB (default 7) before the graph build. Errors and warnings go to log.txt.

Run from the repo root, one run at a time (about 10 GB RAM), for example:
    C:/venvs/cs224w/Scripts/python.exe third_party/make_local_copies.py --only relage
    C:/venvs/cs224w/Scripts/python.exe third_party/run_relage.py --lso-fold 0 --arm real \\
        --max-epochs 1 --max-steps 300 --max-eval 150                  # smoke + timing
    C:/venvs/cs224w/Scripts/python.exe third_party/run_relage.py --lso-fold 0 --arm real \\
        --max-epochs 2 --max-steps 300 --max-eval 150 --resume         # resume check
    C:/venvs/cs224w/Scripts/python.exe third_party/run_relage.py --lso-fold 0 --arm real
    C:/venvs/cs224w/Scripts/python.exe third_party/run_relage.py --lso-fold 0 --arm none --resume
"""

from __future__ import annotations

import os

if __name__ == "__main__":   # before anything imports tqdm (it reads TQDM_* at import time) or pyplot
    os.environ.setdefault("TQDM_MININTERVAL", "30")    # the progress bars only go to the console
    os.environ["MPLBACKEND"] = "Agg"

import argparse
import contextlib
import gc
import hashlib
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

AGENT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AGENT_DIR / "src"))
sys.path.insert(0, str(AGENT_DIR / "third_party"))
from config import EXTERNAL_DIR, RESULTS_DIR  # noqa: E402
import run_graphage as rg  # noqa: E402
from run_graphage import (ALL_ORGANS, INNER_FOLDS, INNER_SEED, LSO_MAX_EPOCHS, LSO_PATIENCE,  # noqa: E402
                          PERIODIC_CKPT, StopTraining, StudyKFold, Tee, _NoCsv, authors_degree_histogram,
                          cuda_sync, early_stop, gpu_peak, load_order, read_cells, rewire_graph, rng_state)
from local_patches import (DEFAULT_RUNS_ROOT, atomic_save, edge_digest, force_weights_only,  # noqa: E402
                           free_ram_gb, listdir_order, peak_rss_gb, process_rss_gb, wait_for_ram, with_gc)
from relage_patches import blocked_relage_make_graph_for, closing_show, pna_degree_buffers  # noqa: E402

COPY = EXTERNAL_DIR / "code" / "RelAge-GNN_local" / "relage_local.py"
RELAGE_MANIFEST = EXTERNAL_DIR / "code" / "RelAge-GNN" / "manifest.json"
RELAGE_NB = "relagegnn-final-version-for-result-and-explanation.ipynb"
OUT_DIR = RESULTS_DIR / "third_party" / "relage_lso"

# Hook points (0-based notebook cell positions, markdown included).
IMAGE_FLAG_CELL = 1     # I_want_to_see_images=True -> set to False (display only)
FLAG_CELL = 6           # I_want_to_train=True etc.: asserted, not set
THRESHOLD_CELL = 52     # THRESHOLD_CORR=.70
GRAPH_DEF_CELL = 59     # defines make_graph (three graphs)
FEATURE_CELL = 63       # node features: INPUT_DIM = 9 + 1
DATA_CELL = 77          # loads the study files with os.listdir
CPG_COUNT_CELL = 112    # number_of_cpgs
TEST_CELL = 122         # defines test(): test rows
VAL_CELL = 123          # defines test2(): validation rows
DEVICE_CELL = 137       # its else branch is the only place that defines device
DEG_DEF_CELL = 160      # defines load_degree_info_torch (replaced at cell 189)
TRAIN_DEF_CELL = 189    # defines cross_validation_training(); sets desired_fold=4
TRAIN_LAST_CELL = 190   # calls it with num_epochs=200
LSO_SKIP = {
    158: "display only (reads a .webp image)",
    167: "builds a fold-2 graph and three loaders at top level (~3 GB kept, one NumPy draw)",
    169: "inference with the released checkpoint (guarded by I_want_to_see_the_best)",
    170: "NameError (test_loss) without the inference cells",
    182: "inference with the released checkpoint (guarded)",
    183: "NameError (graph_age_pred) without the inference cells",
    185: "top-level get_X_Y(2, ...): one NumPy draw and ~0.6 GB of frames",
}
ARMS = ("real", "none", "rewired")
VAL_GROUP = 2                 # protocol: study group 2 of 5 (overrides cell 189's desired_fold=4)
AUTHORS_DESIRED_FOLD = 4      # what cell 189 sets
N_CPGS = 20318
RELEASED_FLAGS = {"I_want_to_train": True, "I_want_to_see_the_best": False, "I_want_to_change_features": False}
SELECTED_FEATURES =["CPG_ISLAND", "CPG_ISLAND_LEN", "Distance_to_TSS", "Next_Base_A", "Next_Base_C",
                     "Next_Base_T", "start", "end", "Normalized_MapInfo"]
FIGURES_KEPT = 6
CAPPED_EPOCH = 90             # protocol: a best epoch >= 90 is reported as possibly capped
MAX_RESCORE_DIFF = 0.01       # years: rescored vs logged MAE of the chosen epoch (protocol runs)
PROTOCOL_DEVICE = "cuda"      # protocol runs train on the GPU (cell 137's device)
START_RAM_MARGIN_GB = 4.0     # --need-ram-start default = --need-ram + this (data, loaders, frames)
# Kept from the old summary when a finished run is scored again (--resume --rescore).
PREVIOUS_RUN_KEYS = ("timing", "wall_s_total", "cell_seconds", "rss_gb_end", "ram_peak_gb", "gpu_peak_allocated_gb",
                     "gpu_peak_reserved_gb", "figures_saved", "selection", "gpu", "working_copy")
# PNA constants that deg/deg.pt would give (measured in the design survey; the file is never loaded).
DEG_PT_REFERENCE = {"conv1": {"avg_deg_lin": 10170.6846, "avg_deg_log": 8.924101},
                    "conv2": {"avg_deg_lin": 10186.6416, "avg_deg_log": 8.922395},
                    "conv3": {"avg_deg_lin": 10125.3311, "avg_deg_log": 8.913260}}
HIST_KEYS = ("train_loss", "val_mae", "test_mae", "lr", "epoch_s", "train_s", "val_s", "test_s",
             "their_rule_saved", "ram_peak_gb", "gpu_peak_allocated_gb")
# The P4 fit rule (protocol_p1.md section 8, 2026-10-16 13:56 and 15:12), used by FitRuleHooks.
FIT_RULE = True                       # main() trains P4 runs with FitRuleHooks (tests switch it off)
FIT_STALL_MIN, FIT_STALL_MARGIN = 40, 20   # stall window W = max(40, E + 20), E from the within-study check
P4_INIT_PARAM_SUM = 904.9629099650774      # initial parameter sum of every P4 run (seed 42, no RNG draw before)
INIT_SUM_TOL = 1e-9
EXIT_STALLED, EXIT_FATAL = 3, 5      # 5: a fit-rule check failed (a retry cannot fix it; the queue stops)
STALL_RULE_REF = "protocol_p1.md section 8, 2026-10-16 13:56 and 15:12"
WITHIN_CHECK = RESULTS_DIR / "third_party" / "relage_lso" / "diag_within_train_r2.json"
WITHIN_CHECK_EPOCHS = 40


class FitRuleError(RuntimeError):
    """A fit-rule check failed (initial weights, stall window, stored best): exit code 5."""


def stall_window_from_check(path=None) -> int:
    """W = max(40, E + 20) from the within-study check (protocol 15:12); SystemExit if P4 must not run."""
    path = WITHIN_CHECK if path is None else path
    if not Path(path).exists():
        raise FitRuleError(f"{path} not found: the within-study check has not finished")
    rec = json.loads(Path(path).read_text(encoding="utf-8"))
    if rec.get("epochs_run") != WITHIN_CHECK_EPOCHS:
        raise FitRuleError(f"{path}: {rec.get('epochs_run')} epochs, not {WITHIN_CHECK_EPOCHS}")
    e = rec.get("first_epoch_train_r2_positive")
    if e is None or e > WITHIN_CHECK_EPOCHS:
        raise FitRuleError(f"{path}: no epoch with training R2 > 0 in {WITHIN_CHECK_EPOCHS}; P4 ends ({STALL_RULE_REF})")
    return max(FIT_STALL_MIN, int(e) + FIT_STALL_MARGIN)


class StopStall(StopTraining):
    """Training R2 <= 0 in each of the first W epochs (the P4 stall rule of 2026-10-16)."""


def train_r2_series(train_loss: list, age_var: float) -> list[float]:
    """Training R2 per epoch: 1 - training MSE / variance of the training ages.

    The authors' printed R2 (r2_score over the epoch's training predictions) is this value: their
    epoch loss is the mean squared error over the same rows.
    """
    return [1.0 - float(v) / age_var for v in train_loss]


def first_fit_epoch(r2: list) -> int | None:
    """F: the first epoch (1-based) with training R2 > 0; later dips do not change it."""
    return next((i + 1 for i, r in enumerate(r2) if r > 0), None)


def fit_best_epoch(val_history: list, r2: list) -> int | None:
    """The first minimum of validation MAE over epochs F .. last (None before F)."""
    f = first_fit_epoch(r2)
    if f is None or len(val_history) < f:
        return None
    v = np.nan_to_num(np.asarray(val_history[f - 1:], dtype=float), nan=np.inf)
    if not np.isfinite(v).any():
        return None
    return f + int(np.argmin(v))


def fit_stall_reason(r2: list, epoch: int, window: int | None) -> str | None:
    """Reason to stop before ``epoch``: training R2 <= 0 in each of epochs 1 .. ``window``.

    A NaN R2 counts as not fitted, as in ``first_fit_epoch``.
    """
    if not window:
        return None
    first = list(r2)[:window]
    if epoch > window and len(first) == window and all(not (x > 0) for x in first):
        return f"stall rule: training R2 <= 0 in each of epochs 1-{window}"
    return None


def fit_early_stop(val_history: list, r2: list, epoch: int, max_epochs: int, patience: int) -> str | None:
    """Reason to stop before ``epoch`` (1-based) under the fit rule, or None.

    The cap as in ``early_stop``. No patience stop before F; from F on, stop when the last
    ``patience`` epochs brought no strict improvement of the best validation MAE among epochs
    >= F. Uses epochs 1 .. epoch-1 only.
    """
    if epoch > max_epochs:
        return f"epoch cap {max_epochs}"
    best = fit_best_epoch(list(val_history)[:epoch - 1], list(r2)[:epoch - 1])
    if best is not None and (epoch - 1) - best >= patience:
        return (f"no improvement for {patience} epochs (best epoch {best}, first epoch with training "
                f"R2 > 0: {first_fit_epoch(list(r2)[:epoch - 1])})")
    return None


class RelAgeHooks(rg.TrainHooks):
    """Runner-level additions around the authors' unchanged loop (cell 189).

    Differences from the GraphAge hooks (``run_graphage.TrainHooks``):

    * validation and test are labelled by FUNCTION, not by call order: ``test2`` (cell
      123, called on the validation loader) gives ``val_mae``, ``test`` (cell 122) gives
      ``test_mae``; a ``test`` call before the epoch's ``test2`` raises;
    * cell 189 creates a ``ReduceLROnPlateau`` but never steps it, so the epoch ends right
      after the real ``test()`` call (``end_epoch``); the scheduler is only captured for
      its state, and a ``step()`` call raises;
    * the authors' rule is "test MAE strictly improves" (``their_rule_saved``, logged only);
    * the CSV also has the train/val/test seconds of each epoch.

    Inherited unchanged: replay of finished epochs on ``--resume`` (no compute, no saves),
    restore of model/optimizer/scheduler/RNG, ``write_csv`` and ``summary``.
    """

    def __init__(self, ns: dict, args, run_dir: Path, log_csv: Path):
        super().__init__(ns, args, run_dir, log_csv)
        self.hist = {k: list(self.hist.get(k, [])) for k in HIST_KEYS}
        if any(len(v) != self.replay_upto for v in self.hist.values()):
            raise RuntimeError(f"{self.last_path}: history columns do not all have {self.replay_upto} epochs")
        self.val_epoch = None        # epoch of the last test2() call
        self.timing: list[dict] = []  # epochs computed in this process (for the timing estimate)
        self.first_epoch_t = None
        # ours_best_val.pth as ours_last.pth knows it (a stop between the two saves would break the pair)
        self.best_epoch, self.best_sha256 = None, None
        if self.state is not None:
            self.best_epoch, self.best_sha256 = self.state.get("best_epoch"), self.state.get("best_sha256")
            self.check_best_checkpoint()

    def check_best_checkpoint(self):
        """ours_best_val.pth must be the file ours_last.pth recorded, at the first minimum of val MAE."""
        val = np.nan_to_num(np.asarray(self.hist["val_mae"], dtype=float), nan=np.inf)
        first_min = int(np.argmin(val)) + 1 if len(val) and np.isfinite(val.min()) else None
        if self.best_epoch != first_min:
            raise RuntimeError(f"{self.last_path}: best epoch {self.best_epoch}, but the validation history's "
                               f"first minimum is epoch {first_min}")
        if self.best_epoch is None:
            return
        sha = file_sha256(self.best_path) if self.best_path.exists() else None
        if sha != self.best_sha256:
            raise RuntimeError(f"{self.best_path} is not the epoch-{self.best_epoch} checkpoint that "
                               f"{self.last_path.name} recorded (a stop between the two saves?); "
                               "this run cannot be resumed safely: start it again under a new --tag")

    def install(self):
        import torch
        ns, hooks, args = self.ns, self, self.args
        orig_train, orig_test, orig_test2 = ns["train"], ns["test"], ns["test2"]
        DataLoader = ns["DataLoader"]

        def train(train_loader, model, optimizer, criterion, epoch):
            hooks.model, hooks.optimizer = model, optimizer
            reason = hooks.stop_reason_before(epoch)
            if reason:
                hooks.stop_reason = reason
                raise StopTraining(reason)
            hooks.cur_epoch = epoch
            hooks._pending = {}
            if epoch <= hooks.replay_upto:
                return hooks.hist["train_loss"][epoch - 1]
            if not hooks.restored:
                hooks.restore()
            loader = train_loader
            if args.max_steps:
                loader = DataLoader(train_loader.dataset[:args.max_steps], batch_size=1)
            cuda_sync()
            hooks.t_epoch = time.perf_counter()
            if hooks.first_epoch_t is None:
                hooks.first_epoch_t = hooks.t_epoch
            loss = orig_train(loader, model, optimizer, criterion, epoch)
            cuda_sync()
            hooks._pending = {"train_loss": float(loss), "train_s": time.perf_counter() - hooks.t_epoch,
                              "n_train": len(loader.dataset)}
            return loss

        def evaluator(orig, role: str, name: str):
            def run(loader, model, criterion, gender=None, epoch=None):
                if epoch is None or epoch != hooks.cur_epoch:
                    raise RuntimeError(f"{name}() called outside the training loop (epoch {epoch}, "
                                       f"current {hooks.cur_epoch})")
                if role == "test" and hooks.val_epoch != epoch:
                    raise RuntimeError(f"test() ran before test2() in epoch {epoch}: the val/test labels "
                                       "would be wrong")
                if epoch <= hooks.replay_upto:
                    if role == "val":
                        hooks.val_epoch = epoch
                    return hooks.hist[f"{role}_mae"][epoch - 1], _NoCsv()
                if args.max_eval:
                    loader = DataLoader(loader.dataset[:args.max_eval], batch_size=1)
                    gender = None if gender is None else gender[:args.max_eval]
                cuda_sync()
                t0 = time.perf_counter()
                out = orig(loader, model, criterion, gender, epoch)
                cuda_sync()
                hooks._pending.update({f"{role}_mae": float(out[0]), f"{role}_s": time.perf_counter() - t0,
                                       f"n_{role}": len(loader.dataset)})
                if role == "val":
                    hooks.val_epoch = epoch
                else:
                    hooks.end_epoch(epoch)
                return out
            run.__name__ = name
            return run

        class CapturePlateau(ns["ReduceLROnPlateau"]):
            """The authors' scheduler, kept only for its state (cell 189 never steps it)."""

            def __init__(self, *a, **k):
                super().__init__(*a, **k)
                hooks.scheduler = self

            def step(self, *a, **k):
                raise RuntimeError("cell 189 never steps the scheduler; the runner's epoch end assumes that")

        def save(obj, f, *a, **k):
            name = os.path.basename(str(f))
            if hooks.replaying():
                print(f"[local] replay: not saving {name}")
                return None
            if PERIODIC_CKPT.match(name) and not getattr(args, "keep_periodic", False):
                print(f"[local] periodic checkpoint {name} not kept (ours_last.pth is the resume point)")
                return None
            return hooks.real_save(obj, f, *a, **k)

        ns["train"] = train
        ns["test"] = evaluator(orig_test, "test", "test")
        ns["test2"] = evaluator(orig_test2, "val", "test2")
        ns["ReduceLROnPlateau"] = CapturePlateau
        torch.save = save

    # Selection rules (FitRuleHooks overrides these three).
    def stop_reason_before(self, epoch: int) -> str | None:
        """Reason to stop before ``epoch``: the cap, or ``patience`` epochs without a better validation MAE."""
        return early_stop(self.hist["val_mae"], epoch, self.args.max_epochs, self.args.patience)

    def is_new_best(self, epoch: int, val: float) -> bool:
        """Epoch ``epoch`` (already in the history) becomes ours_best_val.pth (NaN never counts)."""
        return val < self.ours_best

    def extra_state(self) -> dict:
        """More entries for ours_last.pth (none here)."""
        return {}

    def chosen_epoch(self) -> int | None:
        """The epoch final_eval scores: the first minimum of validation MAE."""
        val = np.nan_to_num(np.asarray(self.hist["val_mae"], dtype=float), nan=np.inf)
        return int(np.argmin(val)) + 1 if len(val) and np.isfinite(val.min()) else None

    def end_epoch(self, epoch: int):
        """After the epoch's real test() call: log, checkpoint, CSV."""
        p = self._pending
        val, tst = p["val_mae"], p["test_mae"]
        their = bool(tst < self.their_best)      # cell 189: "if  test_loss < best_test_loss:"
        if their:
            self.their_best = tst
        lr = float(self.optimizer.param_groups[0]["lr"])
        row = {"train_loss": p["train_loss"], "val_mae": val, "test_mae": tst, "lr": lr,
               "epoch_s": time.perf_counter() - self.t_epoch, "train_s": p["train_s"], "val_s": p["val_s"],
               "test_s": p["test_s"], "their_rule_saved": their, "ram_peak_gb": peak_rss_gb(),
               "gpu_peak_allocated_gb": gpu_peak().get("gpu_peak_allocated_gb", float("nan"))}
        for k in HIST_KEYS:
            self.hist[k].append(row[k])
        if self.is_new_best(epoch, val):         # NaN never counts as better
            self.ours_best = val
            atomic_save(self.model.state_dict(), self.best_path, save=self.real_save)
            self.best_epoch, self.best_sha256 = epoch, file_sha256(self.best_path)
        # Written after test(), so the RNG state includes the epoch's three DataLoader draws. The best
        # file's epoch and sha256 let a resume detect a stop between the two saves.
        atomic_save({"epoch": epoch, "model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
                     "scheduler": self.scheduler.state_dict(), "history": self.hist,
                     "their_best": self.their_best, "ours_best": self.ours_best, "rng": rng_state(),
                     "best_epoch": self.best_epoch, "best_sha256": self.best_sha256, **self.extra_state()},
                    self.last_path, save=self.real_save)
        self.write_csv()
        self.timing.append({"epoch": epoch, **{k: p[k] for k in ("n_train", "n_val", "n_test", "train_s",
                                                                  "val_s", "test_s")}})
        print(f"[local] epoch {epoch}: train {p['train_loss']:.4f} val MAE {val:.4f} test MAE {tst:.4f} "
              f"lr {lr:.2e} ({row['epoch_s']:.0f} s) authors' test rule saved: {their}")


class FitRuleHooks(RelAgeHooks):
    """P4 hooks under the fit rule (protocol_p1.md section 8, 2026-10-16 13:56 and 15:12).

    * Training R2 of an epoch = 1 - training MSE / variance of the training ages (the R2 the
      authors print); F = the first epoch with training R2 > 0 (later dips do not change it).
    * Stall: training R2 <= 0 in each of epochs 1 .. ``--stall-window`` stops the run
      (``StopStall``; the runner writes stalled_<name>.json and exits with code 3).
    * Only epochs >= F can become ours_best_val.pth or be chosen; there is no patience stop
      before F, and the patience counts from the best epoch >= F. The cap is unchanged.
    * Initial weights: the parameter sum at the first train() call of every process (epoch 1,
      the model as cell 189 built it) must be ``P4_INIT_PARAM_SUM``.
    * Resume: the stored best epoch must be the fit rule's. ``--drop-stored-best`` moves aside
      a best checkpoint that the old rule chose before any epoch fitted (fold 0 real).
    ``train_ages`` (set by run_cells) returns the inner-train ages in loader order.
    """

    def __init__(self, ns: dict, args, run_dir: Path, log_csv: Path):
        self.age_var = None
        self.train_ages = None
        self.init_check = None
        self.dropped_best = None
        super().__init__(ns, args, run_dir, log_csv)   # its best-checkpoint check waits for the ages
        if self.state is not None:
            self.dropped_best = self.state.get("dropped_best")
            stored = self.state.get("stall_window")
            if "stall_window" in self.state and stored != getattr(args, "stall_window", None):
                raise FitRuleError(f"{self.last_path}: stall window {stored}, but this process has "
                                   f"{getattr(args, 'stall_window', None)}")

    def extra_state(self) -> dict:
        return {"stall_window": getattr(self.args, "stall_window", None), "dropped_best": self.dropped_best,
                "train_age_var": self.age_var}

    def r2(self) -> list[float]:
        if self.age_var is None:
            raise RuntimeError("the training ages are not known yet")
        return train_r2_series(self.hist["train_loss"], self.age_var)

    def stop_reason_before(self, epoch: int) -> str | None:
        if self.age_var is None:
            self.setup_fit_rule()
        r2 = self.r2()
        reason = fit_stall_reason(r2, epoch, getattr(self.args, "stall_window", None))
        if reason:
            self.stop_reason = reason
            raise StopStall(reason)
        return fit_early_stop(self.hist["val_mae"], r2, epoch, self.args.max_epochs, self.args.patience)

    def is_new_best(self, epoch: int, val: float) -> bool:
        f = first_fit_epoch(self.r2())            # this epoch's loss is already in the history
        return f is not None and epoch >= f and val < self.ours_best

    def chosen_epoch(self) -> int | None:
        return fit_best_epoch(self.hist["val_mae"], self.r2())

    def check_best_checkpoint(self):
        """ours_best_val.pth must be the file ours_last.pth recorded, at the fit rule's best epoch."""
        if self.age_var is None:
            return                                # checked in setup_fit_rule() and again in final_eval
        want = self.chosen_epoch()
        if self.best_epoch != want:
            raise FitRuleError(f"{self.last_path}: best epoch {self.best_epoch}, but the fit rule's best epoch "
                               f"is {want}")
        if self.best_epoch is None:
            return
        sha = file_sha256(self.best_path) if self.best_path.exists() else None
        if sha != self.best_sha256:
            raise RuntimeError(f"{self.best_path} is not the epoch-{self.best_epoch} checkpoint that "
                               f"{self.last_path.name} recorded (a stop between the two saves?); "
                               "this run cannot be resumed safely: start it again under a new --tag")

    def setup_fit_rule(self):
        """First train() call of this process: training-age variance, initial-weight check, resume check."""
        if self.train_ages is None:
            raise RuntimeError("FitRuleHooks needs train_ages (the inner-train ages)")
        ages = np.asarray(self.train_ages(), dtype=float)
        if self.args.max_steps:
            ages = ages[:self.args.max_steps]
        if len(ages) < 2 or not np.var(ages) > 0:
            raise RuntimeError(f"cannot compute training R2 from {len(ages)} training ages")
        self.age_var = float(np.var(ages))
        params = [p.detach().double().cpu() for p in self.model.parameters()]
        s = float(sum(p.sum() for p in params))
        expected = P4_INIT_PARAM_SUM
        self.init_check = {"param_sum": s, "expected": expected, "n_parameters": int(sum(p.numel() for p in params)),
                           "equal": expected is None or abs(s - expected) <= INIT_SUM_TOL}
        print(f"[local] fit rule: training-age variance {self.age_var:.3f} ({len(ages)} rows); initial parameter "
              f"sum {s!r} (expected {expected!r})")
        if not self.init_check["equal"]:
            raise FitRuleError(f"initial parameter sum {s!r} differs from {expected!r}: not P4's initial weights "
                               f"({STALL_RULE_REF})")
        if self.replay_upto:
            want = self.chosen_epoch()
            if self.best_epoch != want:
                if not getattr(self.args, "drop_stored_best", False):
                    raise FitRuleError(f"{self.last_path}: stored best epoch {self.best_epoch}, but the fit rule's "
                                       f"is {want}; --drop-stored-best moves the old file aside ({STALL_RULE_REF})")
                if want is not None:
                    raise FitRuleError(f"{self.last_path}: the fit rule's best epoch {want} has no saved weights")
                moved = self.best_path.with_name(f"ours_best_val_dropped_epoch{self.best_epoch}.pth")
                if self.best_path.exists():
                    if file_sha256(self.best_path) != self.best_sha256:
                        raise FitRuleError(f"{self.best_path} is not the epoch-{self.best_epoch} checkpoint that "
                                           f"{self.last_path.name} recorded; it is not moved")
                    if moved.exists():
                        raise FitRuleError(f"{moved} exists; it is not overwritten")
                    os.replace(self.best_path, moved)
                elif not (moved.exists() and file_sha256(moved) == self.best_sha256):
                    raise FitRuleError(f"neither {self.best_path.name} nor {moved.name} is the epoch-{self.best_epoch} "
                                       f"checkpoint that {self.last_path.name} recorded")
                # else: an earlier try moved it and stopped before the next epoch's ours_last.pth
                self.dropped_best = {"epoch": self.best_epoch, "sha256": self.best_sha256, "val_mae": self.ours_best,
                                     "moved_to": moved.name}
                print(f"[local] fit rule: dropped the stored best (epoch {self.best_epoch}, chosen before any epoch "
                      f"fitted); {self.best_path.name} -> {self.dropped_best['moved_to']}")
                self.best_epoch, self.best_sha256, self.ours_best = None, None, float("inf")
            self.check_best_checkpoint()

    def fit_info(self) -> dict:
        r2 = self.r2() if self.age_var is not None else None
        return {"rule": STALL_RULE_REF, "stall_window": getattr(self.args, "stall_window", None),
                "train_age_var": self.age_var, "train_r2": r2,
                "first_fit_epoch": first_fit_epoch(r2) if r2 is not None else None,
                "init_check": self.init_check, "dropped_best": self.dropped_best}

    def summary(self) -> dict:
        out = super().summary()
        if "val_only_best" in out:        # over all epochs: the fit rule may not choose it
            out["val_only_best_any_epoch_not_used"] = out.pop("val_only_best")
        chosen = self.chosen_epoch() if self.age_var is not None else None
        out["fit_rule_best"] = None if chosen is None else {
            "epoch": chosen, "val_mae": float(self.hist["val_mae"][chosen - 1]),
            "test_mae": float(self.hist["test_mae"][chosen - 1])}
        return {**out, "fit_rule": self.fit_info()}


def timing_estimate(timing: list, n_inner: int, n_val: int, n_test: int, max_epochs: int = LSO_MAX_EPOCHS):
    """Per-sample seconds from the epochs computed in this process, scaled to a full epoch and run."""
    if not timing:
        return None
    step = float(np.median([t["train_s"] / t["n_train"] for t in timing]))
    ev = float(np.median([(t["val_s"] + t["test_s"]) / (t["n_val"] + t["n_test"]) for t in timing]))
    epoch = n_inner * step + (n_val + n_test) * ev
    return {"measured_epochs": [t["epoch"] for t in timing],
            "measured_samples": [{k: t[k] for k in ("n_train", "n_val", "n_test")} for t in timing],
            "per_train_sample_s": step, "per_eval_sample_s": ev,
            "full_epoch_rows": {"inner_train": n_inner, "val": n_val, "test": n_test},
            "epoch_estimate_s": epoch, "epochs_cap": max_epochs, "run_estimate_h_at_cap": max_epochs * epoch / 3600}


def file_sha256(path: Path) -> str:
    """sha256 of a file, read in 16 MB chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def _keys(ei, n_nodes: int) -> np.ndarray:
    e = ei.cpu().numpy()
    return e[0].astype(np.int64) * n_nodes + e[1].astype(np.int64)


def relation_record(ei, ea, n_nodes: int, chrom_codes: np.ndarray | None = None) -> dict:
    """Edge count, order-free digest, isolated nodes, attribute range (and the cross-chromosome share)."""
    e = ei.cpu().numpy()
    rec = edge_digest(e, ea.cpu().numpy(), [], n_nodes=n_nodes)
    rec.pop("fingerprint_edges", None)
    rec.pop("fingerprint_r", None)
    rec["isolated_nodes"] = int((np.bincount(e.ravel(), minlength=n_nodes) == 0).sum())
    rec["self_loops"] = int((e[0] == e[1]).sum())
    if e.shape[1]:
        rec["attr_min"], rec["attr_max"] = float(ea.min()), float(ea.max())
        if chrom_codes is not None:
            rec["cross_chromosome_share"] = float((chrom_codes[e[0]] != chrom_codes[e[1]]).mean())
    return rec


class RelAgeLso(rg.LsoRun):
    """``--mode lso`` for RelAge: what differs from the authors' training run (P4 rules).

    Reused from ``run_graphage.LsoRun`` as is: the cell-77 split rebuild
    (``before_data_cell``/``after_data_cell``) and the outer folds. Changed:

    * ``make_graph`` builds the three REAL graphs on the inner-train rows, records them,
      keeps their edge lists until the degree call, and returns the arm's graphs;
    * cell 189: ``desired_fold`` 4 -> 2, ``KFold`` -> ``StudyKFold``,
      ``data_loader_maker`` wrapped to keep the loaders and their sample IDs, and
      ``load_degree_info_torch('deg/deg.pt')`` -> the authors' degree function on the real
      graphs (:meth:`degree_stand_in`);
    * after training: ``ours_best_val.pth`` scored with the three-graph forward; the PNA
      buffers of the model are checked against our degree vectors.
    """

    def __init__(self, ns: dict, args, out_dir: Path):
        super().__init__(ns, args, out_dir)
        self.real = None                 # the three real edge_index tensors, until the degree call
        self.degree: dict = {}
        self.degree_vectors = None
        self.files_read: list[dict] = []  # cell 77: file read, its rows and studies, in read order
        self._last_read = None
        self.file_order: dict = {}

    # -- cell 77 ----------------------------------------------------------------
    def before_data_cell(self):
        """As P3 (record the load order), plus which file each select() call's rows came from."""
        super().before_data_cell()
        inner = self.ns["select"]

        def select(d):
            b = inner(d)
            studies = list(pd.unique(b["dataset"].astype(str))) if len(b) else []
            self.files_read.append({"file": self._last_read, "rows": int(len(b)), "studies": studies})
            self._last_read = None
            return b
        self.ns["select"] = select       # the base after_data_cell() restores the authors' select

    @contextlib.contextmanager
    def recording_reads(self):
        """While cell 77 runs, note the name of each file ``pd.read_pickle`` reads (nothing else changes)."""
        real = pd.read_pickle

        def read_pickle(path, *a, **k):
            self._last_read = os.path.basename(str(path))
            return real(path, *a, **k)
        pd.read_pickle = read_pickle
        try:
            yield
        finally:
            pd.read_pickle = real

    def check_file_order(self, order: list, name: str) -> dict:
        """The files were read in the requested order, and the studies first appear in that order.

        The study order of the loaded rows (from the load order) must equal the requested file
        order mapped from file to study, keeping only files that gave rows.
        """
        want_files = [f for f in order if f.endswith(".pkl")]
        got_files = [r["file"] for r in self.files_read]
        if got_files != want_files:
            first = next((i for i, (a, b) in enumerate(zip(got_files, want_files)) if a != b), None)
            raise RuntimeError(f"cell {DATA_CELL} read {len(got_files)} files, not in the requested {name} order "
                               f"of {len(want_files)} (first difference at position {first})")
        studies_of = {r["file"]: r["studies"] for r in self.files_read if r["rows"] > 0}
        want = list(dict.fromkeys(s for f in want_files if f in studies_of for s in studies_of[f]))
        got = list(dict.fromkeys(self.folds["dataset"].astype(str).reindex(self.load_order).tolist()))
        if got != want:
            raise RuntimeError(f"the loaded studies appear in another order than the requested {name} order")
        self.file_order = {"name": name, "sha256": hashlib.sha256("\n".join(order).encode()).hexdigest(),
                           "n_files_read": len(got_files), "n_files_with_rows": len(studies_of),
                           "study_order": got}
        print(f"[local] file order {name} checked: {len(got_files)} files read, {len(studies_of)} with rows, "
              f"{len(got)} studies in the requested order (sha256 {self.file_order['sha256'][:12]})")
        return self.file_order

    # -- graph ------------------------------------------------------------------
    def wrap_make_graph(self, fn):
        import torch
        arm = self.args.arm

        def make_graph(information, threshold_corr, threshold_dist, meth, cpg2node, chromosomes):
            if self.graph:
                raise RuntimeError("make_graph called a second time; only cell 189's call is expected")
            # G1's node order is meth's column order; G2, G3 and the node features use the
            # annotation order. They must be the same order.
            if list(meth.columns) != list(information.IlmnID):
                raise RuntimeError("CpG columns of the training rows and annotation rows are in different orders")
            n_nodes = int(meth.shape[1])
            t0 = time.perf_counter()
            real = fn(information, threshold_corr, threshold_dist, meth, cpg2node, chromosomes)
            build_s = time.perf_counter() - t0
            chrom = pd.factorize(pd.Series(np.asarray(information.Chr.values)))[0]
            k1 = np.sort(_keys(real[0][0], n_nodes))
            rec_real = {}
            for k, (ei, ea) in enumerate(real, 1):
                rec_real[f"G{k}"] = relation_record(ei, ea, n_nodes, chrom if k == 1 else None)
            rec_real["G2"]["subset_of_G1"] = bool(np.isin(_keys(real[1][0], n_nodes), k1).all())
            t0 = time.perf_counter()
            if arm == "rewired":
                out, rec_arm = [], {}
                for k, (ei, ea) in enumerate(real, 1):
                    ei2, ea2, info = rewire_graph(ei, ea, n_nodes)
                    if not info["degrees_equal"]:
                        raise RuntimeError(f"rewiring changed a degree in G{k}")
                    out.append((ei2, ea2))
                    rec_arm[f"G{k}"] = {**relation_record(ei2, ea2, n_nodes, chrom if k == 1 else None),
                                        "rewiring": info}
                rec_arm["G2"]["subset_of_G1"] = bool(np.isin(_keys(out[1][0], n_nodes),
                                                             np.sort(_keys(out[0][0], n_nodes))).all())
            elif arm == "none":
                out = [(torch.empty((2, 0), dtype=ei.dtype), torch.empty((0, ea.shape[1]), dtype=ea.dtype))
                       for ei, ea in real]
                rec_arm = {f"G{k}": {"n_edges": 0} for k in (1, 2, 3)}
            else:
                out = list(real)
                rec_arm = {"same_as_real": True, **{f"G{k}": {"n_edges": rec_real[f"G{k}"]["n_edges"]}
                                                    for k in (1, 2, 3)}}
            self.real = tuple(ei for ei, _ in real)
            # n_edges at the top of 'real' and 'arm' (sum over G1-G3) as in P3's summary; per relation below
            self.graph = {"n_nodes": n_nodes, "threshold_corr_global": self.ns.get("THRESHOLD_CORR"),
                          "build_s": round(build_s, 1),
                          "real": {"n_edges": sum(rec_real[f"G{k}"]["n_edges"] for k in (1, 2, 3)), **rec_real},
                          "arm": {"arm": arm, "n_edges": int(sum(o[0].shape[1] for o in out)),
                                  "seconds": round(time.perf_counter() - t0, 1), **rec_arm}}
            del real, k1
            gc.collect()
            print("[local] graphs (real): " + ", ".join(f"G{k} {rec_real[f'G{k}']['n_edges']}" for k in (1, 2, 3))
                  + f"; G2 subset of G1: {rec_real['G2']['subset_of_G1']}; arm {arm}: "
                  + ", ".join(f"G{k} {int(o[0].shape[1])}" for k, o in enumerate(out, 1)))
            return tuple(out)
        return make_graph

    # -- cell 189 ---------------------------------------------------------------
    def install_training_patches(self):
        ns = self.ns
        if ns.get("desired_fold") != AUTHORS_DESIRED_FOLD:
            raise RuntimeError(f"cell 189 should set desired_fold={AUTHORS_DESIRED_FOLD}, "
                               f"found {ns.get('desired_fold')}")
        ns["desired_fold"] = VAL_GROUP
        ns["KFold"] = StudyKFold
        orig_maker = ns["data_loader_maker"]

        def data_loader_maker(X_, y_, *a, **k):
            loader = orig_maker(X_, y_, *a, **k)
            self.made.append({"ids": [str(i) for i in X_.index], "age": np.asarray(y_, dtype=float), "loader": loader})
            return loader
        ns["data_loader_maker"] = data_loader_maker
        ns["load_degree_info_torch"] = self.degree_stand_in
        print(f"[local] cell 189: desired_fold {AUTHORS_DESIRED_FOLD} -> {VAL_GROUP} (StudyKFold), "
              "load_degree_info_torch -> the authors' degree function on the real graphs")

    def degree_stand_in(self, load_path="degree_info.pt"):
        """Stands in for ``load_degree_info_torch('deg/deg.pt')`` (cell 160, called in cell 189).

        Returns what the authors' ``compute_max_in_degree_and_histogram(train_loader,
        edge_key='edge_index{k}')`` (cell 109; the commented-out lines of cell 189) gives
        for the REAL graph k on the inner-train rows, k = 1, 2, 3. Every arm gets these.
        """
        if load_path != "deg/deg.pt":
            raise RuntimeError(f"unexpected degree file {load_path!r}")
        if self.real is None:
            raise RuntimeError("degree requested before the graphs were built")
        if not self.made:
            raise RuntimeError("degree requested before the training loader was built")
        n_inner = len(self.made[0]["ids"])
        degs = []
        for k, ei in enumerate(self.real, 1):
            max_d, deg = authors_degree_histogram(ei, n_inner)
            lin, log = pna_degree_buffers(deg)
            self.degree[f"conv{k}"] = {"relation": f"G{k}", "n_inner_train": n_inner, "max_target_node": max_d,
                                       "avg_deg_lin": float(lin), "avg_deg_log": float(log)}
            degs.append(deg)
        self.degree_vectors = degs
        self.real = None                 # keep only the digests in self.graph
        gc.collect()
        print("[local] PNA degrees from the real graphs (deg/deg.pt not loaded): "
              + ", ".join(f"{c} lin {v['avg_deg_lin']:.4f} log {v['avg_deg_log']:.6f}" for c, v in self.degree.items()))
        return tuple(degs)

    def check_degree_buffers(self, model) -> dict:
        """The model's PNA buffers must be the ones our degree vectors give (raise otherwise)."""
        import torch
        out = {}
        for k, deg in enumerate(self.degree_vectors or [], 1):
            want = pna_degree_buffers(deg)
            agg = getattr(model, f"conv{k}").aggr_module
            got = (agg.avg_deg_lin.detach().cpu(), agg.avg_deg_log.detach().cpu())
            ok = torch.equal(got[0], want[0]) and torch.equal(got[1], want[1])
            out[f"conv{k}"] = {"avg_deg_lin": float(got[0]), "avg_deg_log": float(got[1]), "equal_ours": ok}
            if not ok:
                raise RuntimeError(f"conv{k} PNA buffers {out[f'conv{k}']} differ from our degree vector's")
        if len(out) != 3:
            raise RuntimeError("degree vectors missing: the degree stand-in was not called")
        return out

    # -- after training -----------------------------------------------------------
    def write_stalled(self, hooks, meta: dict) -> dict:
        """The fit rule's stall fired (FitRuleHooks): write stalled_<name>.json; no predictions.

        Like ``mark_stalled.py``'s record: training R2, loss, validation MAE and learning rate per
        epoch (not the test MAE). An existing record is never overwritten.
        """
        path = self.out_dir / f"stalled_{self.name}.json"
        if path.exists():
            raise RuntimeError(f"{path} exists; a stall record is not overwritten")
        h, w = hooks.hist, getattr(self.args, "stall_window", None)
        rec = {"fold": self.args.lso_fold, "arm": self.args.arm, "tag": self.args.tag,
               "smoke": bool(self.args.lso_smoke), "result": "not trained (stall rule)",
               "stop_reason": hooks.stop_reason,
               "stall_rule": {"epochs": w, "rule": f"training R2 <= 0 in each of the first {w} epochs "
                                                   f"({STALL_RULE_REF})", "fired": True},
               "train_r2": hooks.r2(), "epochs_run": len(h["train_loss"]),
               "history": {k: list(h[k]) for k in ("train_loss", "val_mae", "lr")},
               "fit_rule": hooks.fit_info(), **self.split_info, "file_order": self.file_order,
               "graph": self.graph, "degree": self.degree, "log_csv": str(hooks.log_csv),
               **{k: v for k, v in meta.items() if k != "t_start"}}
        self.out_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rec, indent=2, default=float))
        print(f"[local] STALLED: {hooks.stop_reason}; wrote {path} (no predictions)")
        return {**rec, "stalled": True}

    def smoke_without_fit(self, hooks, meta: dict, tr_m: dict, val_ids: list, test_ids: list) -> dict:
        """A smoke run that ended (cap) before any epoch had training R2 > 0: nothing to score; timing only."""
        args = self.args
        timing = timing_estimate(hooks.timing, len(tr_m["ids"]), len(val_ids), len(test_ids), LSO_MAX_EPOCHS)
        summary = {"fold": args.lso_fold, "arm": args.arm, "tag": args.tag, "smoke": True, "chosen_epoch": None,
                   "epochs_run": len(hooks.hist["val_mae"]), "stop_reason": hooks.stop_reason,
                   "result": "no epoch with training R2 > 0 before the cap (fit rule); nothing scored",
                   "selection": hooks.summary(), "timing": timing,
                   **{k: v for k, v in meta.items() if k != "t_start"}}
        (self.out_dir / f"summary_{self.name}.json").write_text(json.dumps(summary, indent=2, default=float))
        print(f"[local] smoke: {summary['result']}")
        if timing is not None:
            print(f"[local] timing: about {timing['epoch_estimate_s'] / 60:.1f} min per full epoch, "
                  f"{timing['run_estimate_h_at_cap']:.1f} h at the {timing['epochs_cap']}-epoch cap")
        return summary

    def final_eval(self, hooks, meta: dict) -> dict:
        """Score ours_best_val.pth on the val and test rows; write predictions and the summary."""
        import torch
        ns, args = self.ns, self.args
        if len(self.made) != 3:
            raise RuntimeError(f"expected 3 loaders (train, test, val), got {len(self.made)}")
        tr_m, te_m, va_m = self.made
        tr_m["loader"] = None                       # free the training graphs before scoring
        gc.collect()
        if ns["desired_fold"] != VAL_GROUP:
            raise RuntimeError(f"validation group {ns['desired_fold']}, expected {VAL_GROUP}")
        test_ids = [str(i) for i in ns["test_combined"].index]
        val_ids = StudyKFold.seen.get(ns["desired_fold"])
        outer = set(str(i) for i in ns["train_combined"].index)
        if te_m["ids"] != test_ids or va_m["ids"] != val_ids:
            raise RuntimeError("captured loaders do not match the test rows / validation study group")
        if set(tr_m["ids"]) & set(val_ids) or set(tr_m["ids"]) | set(val_ids) != outer:
            raise RuntimeError("inner-train and validation rows do not partition the outer-training rows")
        val_hist = np.array(hooks.hist["val_mae"], dtype=float)
        chosen = hooks.chosen_epoch()            # FitRuleHooks: only epochs from the first with training R2 > 0
        if chosen is None and isinstance(hooks, FitRuleHooks) and args.lso_smoke:
            return self.smoke_without_fit(hooks, meta, tr_m, val_ids, test_ids)
        if chosen is None:
            raise RuntimeError("no epoch can be chosen (no validation MAE, or no epoch with training R2 > 0)")
        if not hooks.best_path.exists():
            raise RuntimeError(f"{hooks.best_path} not found: no epoch finished")
        hooks.check_best_checkpoint()            # the file is the chosen epoch's (as ours_last.pth recorded)
        model, device = hooks.model, ns["device"]
        model.load_state_dict(torch.load(hooks.best_path, map_location=device, weights_only=True))
        buffers = self.check_degree_buffers(model)
        model.eval()
        dataset_of = self.folds["dataset"]
        parts, mae = [], {}
        for split, m in (("val", va_m), ("test", te_m)):
            loader, ids, age = m["loader"], m["ids"], m["age"]
            if args.max_eval:
                loader = ns["DataLoader"](loader.dataset[:args.max_eval], batch_size=1)
                ids, age = ids[:args.max_eval], age[:args.max_eval]
            pred = predict_loader_relage(model, loader, device)
            if len(pred) != len(ids):
                raise RuntimeError(f"{split}: {len(pred)} predictions for {len(ids)} rows")
            mae[split] = float(np.abs(pred - age).mean())
            parts.append(pd.DataFrame({"sample": ids, "dataset": dataset_of.reindex(ids).to_numpy(), "age": age,
                                       "pred": pred, "split": split}))
        logged = {"val": float(val_hist[chosen - 1]), "test": float(hooks.hist["test_mae"][chosen - 1])}
        max_diff = max(abs(mae["val"] - logged["val"]), abs(mae["test"] - logged["test"]))
        if not args.lso_smoke and not max_diff <= MAX_RESCORE_DIFF:
            raise RuntimeError(f"rescored MAE differs from the logged epoch-{chosen} MAE by {max_diff:.4f} years "
                               f"(> {MAX_RESCORE_DIFF}): ours_best_val.pth is not the logged model")
        pred_df = pd.concat(parts, ignore_index=True)
        pred_df.insert(0, "fold", args.lso_fold)
        pred_df.insert(1, "arm", args.arm)
        pred_df["epoch"] = chosen
        self.out_dir.mkdir(parents=True, exist_ok=True)
        pred_path = self.out_dir / f"predictions_{self.name}.csv.gz"
        pred_df.to_csv(pred_path, index=False)
        # scaled to the protocol's cap, whatever --max-epochs a smoke run used
        timing = timing_estimate(hooks.timing, len(tr_m["ids"]), len(val_ids), len(test_ids), LSO_MAX_EPOCHS)
        if timing is not None and hooks.first_epoch_t is not None and "t_start" in meta:
            timing["setup_s"] = round(hooks.first_epoch_t - meta["t_start"], 1)
        meta = {k: v for k, v in meta.items() if k != "t_start"}
        summary = {
            "fold": args.lso_fold, "arm": args.arm, "tag": args.tag, "order": args.order, "graph_impl": args.graph,
            "smoke": bool(args.lso_smoke), "max_epochs": args.max_epochs, "patience": args.patience,
            "max_steps": args.max_steps, "max_eval": args.max_eval,
            "inner_validation": {"folds": INNER_FOLDS, "seed": INNER_SEED, "group": int(ns["desired_fold"]),
                                 "authors_desired_fold_overridden": AUTHORS_DESIRED_FOLD,
                                 "n_inner_train": len(tr_m["ids"]), "n_val": len(val_ids),
                                 "val_studies": sorted(dataset_of.reindex(val_ids).astype(str).unique())},
            **self.split_info,
            "chosen_epoch": chosen, "epochs_run": len(val_hist), "stop_reason": hooks.stop_reason,
            "possibly_capped": bool(chosen >= CAPPED_EPOCH),
            "val_mae": mae["val"], "test_mae": mae["test"], "logged_mae_at_chosen_epoch": logged,
            "max_abs_diff_vs_log": max_diff, "selection": hooks.summary(),
            "best_checkpoint": {"epoch": hooks.best_epoch, "sha256": hooks.best_sha256},
            "file_order": self.file_order,
            "rescored": bool(getattr(args, "rescore", False)),
            "previous_run": getattr(args, "previous_run", None),
            "authors_rule": "test MAE strictly improves (cell 189); test-chosen, logged as their_rule_saved, not used",
            "graph": self.graph,
            "degree": {"source": "authors' degree function (cell 109) on the real G1/G2/G3, inner-train rows; "
                                 "conv k gets G_k; same in every arm",
                       "ours": self.degree, "model_buffers": buffers,
                       "deg_pt_reference_not_loaded": DEG_PT_REFERENCE},
            "model": {"class": type(model).__name__, "gated": hasattr(model, "gate"),
                      "n_parameters": int(sum(p.numel() for p in model.parameters()))},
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


def predict_loader_relage(model, loader, device) -> np.ndarray:
    """Per-sample predictions, computed as the authors' ``test()`` does (eval mode, no grad,
    the three-graph forward), one graph per batch, in loader order."""
    import torch
    out = []
    model.eval()
    with torch.no_grad():
        for data in loader:
            if data.num_graphs != 1:
                raise RuntimeError("the model's head (mlp(merged.T)) needs batch size 1")
            data = data.to(device)
            pred = model(data.x, data.edge_index1, data.edge_attr1, data.edge_index2, data.edge_attr2,
                         data.edge_index3, data.edge_attr3, data.batch)
            out.append(pred.detach().cpu().numpy().reshape(-1))
    return np.concatenate(out) if out else np.empty(0)


def is_smoke(args) -> bool:
    """Anything other than the protocol's settings makes a smoke run (outputs stay in the run dir)."""
    return bool(args.max_steps or args.max_eval or args.max_epochs != LSO_MAX_EPOCHS
                or args.patience != LSO_PATIENCE or args.order != "spartan" or args.graph != "blocked")


def default_run_dir(args) -> Path:
    """<runs root>/relage_lso{_smoke}_f<F>_<arm><tag> (outside the synced Drive folder)."""
    return DEFAULT_RUNS_ROOT / (f"relage_lso{'_smoke' if args.lso_smoke else ''}"
                                f"_f{args.lso_fold}_{args.arm}{args.tag}")


def copy_provenance() -> dict:
    """The working copy must be the file CHANGES.json describes, made from the manifest's notebook."""
    changes = json.loads((COPY.parent / "CHANGES.json").read_text(encoding="utf-8"))
    manifest = json.loads(RELAGE_MANIFEST.read_text(encoding="utf-8"))
    entry = next(f for f in manifest["files"] if f["path"] == RELAGE_NB)
    if changes["source_sha256"] != entry["sha256"]:
        raise SystemExit(f"{COPY.parent / 'CHANGES.json'}: source sha256 differs from {RELAGE_MANIFEST}")
    sha = file_sha256(COPY)
    if changes.get("copy_sha256") != sha:
        raise SystemExit(f"{COPY} (sha256 {sha[:12]}) is not the copy CHANGES.json describes "
                         f"({str(changes.get('copy_sha256'))[:12]}): regenerate it with "
                         "third_party/make_local_copies.py --only relage")
    return {"copy": str(COPY), "copy_sha256": sha, "source": changes["source"],
            "source_sha256": changes["source_sha256"]}


def cuda_available() -> bool:
    import torch
    return torch.cuda.is_available()


def same_settings(old: dict, args) -> bool:
    """A finished summary was made with the current stopping and smoke settings."""
    return (old.get("max_epochs"), old.get("patience"), old.get("max_steps"), old.get("max_eval"), old.get("order"),
            old.get("graph_impl")) == (args.max_epochs, args.patience, args.max_steps, args.max_eval, args.order,
                                       args.graph)


class _StderrTee:
    """sys.stderr stand-in: the console plus the stdout Tee's log file (warnings, tracebacks, progress bars)."""

    def __init__(self, tee, console):
        self.tee, self.console = tee, console

    def write(self, text):
        self.console.write(text)
        self.tee.file.write(text)

    def flush(self):
        self.console.flush()
        self.tee.file.flush()

    def __getattr__(self, name):
        return getattr(self.console, name)


@contextlib.contextmanager
def run_lock(run_dir: Path):
    """``run_dir/.lock`` holds this process's PID while it runs; a live PID there refuses a second process.

    A lock left by a process that no longer runs is removed. (``psutil.pid_exists``, not
    ``os.kill(pid, 0)``, which would terminate the process on Windows.)
    """
    import psutil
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
            if pid and psutil.pid_exists(pid):
                raise SystemExit(f"{run_dir} is in use by process {pid} (delete {lock} if that is wrong)")
            print(f"[local] removing a stale lock {lock} (process {pid} is not running)")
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["lso"], default="lso")
    ap.add_argument("--lso-fold", type=int, choices=range(5), required=True, help="outer fold (test studies)")
    ap.add_argument("--arm", choices=ARMS, default="real", help="graph arm")
    ap.add_argument("--order", default="spartan",
                    help="study-file order: spartan (protocol) | windows | live | path to a list (smoke only)")
    ap.add_argument("--graph", choices=["blocked", "original"], default="blocked",
                    help="blocked = same edges with less RAM; original = the authors' dense function "
                         "(17-20 GB; smoke only)")
    ap.add_argument("--resume", action="store_true", help="continue from ours_last.pth in the run dir")
    ap.add_argument("--rescore", action="store_true",
                    help="with --resume on a finished run: score ours_best_val.pth again and rewrite the outputs")
    ap.add_argument("--max-epochs", type=int, default=LSO_MAX_EPOCHS,
                    help=f"epoch cap (default {LSO_MAX_EPOCHS}; another value makes a smoke run)")
    ap.add_argument("--patience", type=int, default=LSO_PATIENCE,
                    help=f"stop after this many epochs without a better validation MAE (default {LSO_PATIENCE})")
    ap.add_argument("--max-steps", type=int, default=None, help="smoke run: training samples per epoch")
    ap.add_argument("--max-eval", type=int, default=None, help="smoke run: validation/test samples per epoch")
    ap.add_argument("--need-ram", type=float, default=None,
                    help="GB free before the graph build in cell 190 (default: 7 blocked, 20 original)")
    ap.add_argument("--need-ram-start", type=float, default=None,
                    help=f"GB free before the data cell {DATA_CELL}, while the process holds almost nothing "
                         f"(default: --need-ram + {START_RAM_MARGIN_GB:g}, i.e. 11 for the blocked graph)")
    ap.add_argument("--run-dir", type=Path, default=None,
                    help=f"working dir for files the notebook writes (default under {DEFAULT_RUNS_ROOT})")
    ap.add_argument("--tag", default="", help="suffix of the run dir and output files of a further run, e.g. _r2")
    ap.add_argument("--stall-window", type=int, default=None,
                    help=f"fit rule: stop when training R2 <= 0 in each of epochs 1..W. Protocol runs take W = "
                         f"max({FIT_STALL_MIN}, E + {FIT_STALL_MARGIN}) from {WITHIN_CHECK.name} ({STALL_RULE_REF}); "
                         "a different value stops the run. Smoke runs: no stall stop unless given")
    ap.add_argument("--drop-stored-best", action="store_true",
                    help="fit rule, with --resume: move aside a best checkpoint that the old rule chose before any "
                         "epoch fitted (fold 0 real, stopped at epoch 9)")
    args = ap.parse_args()
    if args.rescore and not args.resume:
        ap.error("--rescore needs --resume")
    if args.drop_stored_best and not args.resume:
        ap.error("--drop-stored-best needs --resume")
    args.keep_periodic = False
    args.lso_smoke = is_smoke(args)
    if FIT_RULE and not args.lso_smoke:
        try:
            want = stall_window_from_check()
        except FitRuleError as e:
            print(f"[local] FATAL: {e}", file=sys.stderr)
            sys.exit(EXIT_FATAL)
        if args.stall_window is None:
            args.stall_window = want
        if args.stall_window != want:
            print(f"[local] FATAL: --stall-window {args.stall_window}, but the within-study check gives "
                  f"max({FIT_STALL_MIN}, E + {FIT_STALL_MARGIN}) = {want}", file=sys.stderr)
            sys.exit(EXIT_FATAL)
    if args.need_ram is None:   # blocked: the 3.3 GB correlation matrix + ~0.5 GB per block + loaders
        args.need_ram = 7.0 if args.graph == "blocked" else 20.0
    if args.need_ram_start is None:
        args.need_ram_start = args.need_ram + START_RAM_MARGIN_GB
    if not COPY.exists():
        raise SystemExit(f"{COPY} not found: run third_party/make_local_copies.py --only relage")
    provenance = copy_provenance()
    if not args.lso_smoke and not cuda_available():
        raise SystemExit("protocol runs need CUDA")
    run_dir = (args.run_dir or default_run_dir(args)).resolve()
    out_dir = run_dir if args.lso_smoke else OUT_DIR
    ns: dict = {"__name__": "__main__"}
    lso = RelAgeLso(ns, args, out_dir)
    summary_path = out_dir / f"summary_{lso.name}.json"
    stalled_path = out_dir / f"stalled_{lso.name}.json"
    if stalled_path.exists():
        print(f"[local] FATAL: {stalled_path} exists: this run stalled. A stalled run is not resumed unless "
              "protocol section 8 says so; then the record is renamed first", file=sys.stderr)
        sys.exit(EXIT_FATAL)
    args.previous_run = None
    if summary_path.exists():
        old = json.loads(summary_path.read_text())
        if not args.resume:
            raise SystemExit(f"{summary_path} exists: this run is finished (use --tag for a further run, "
                             "or --resume --rescore to score it again)")
        if same_settings(old, args):
            if not args.rescore:
                print(f"[local] {summary_path} exists: this run is already finished (--rescore scores it again)")
                return
            args.previous_run = {k: old.get(k) for k in PREVIOUS_RUN_KEYS}
        # else: a smoke run continued with other settings (e.g. a higher --max-epochs)
    if not args.resume and any((run_dir / f).exists() for f in ("ours_last.pth", "ours_best_val.pth")):
        raise SystemExit(f"{run_dir} holds checkpoints of an unfinished run: use --resume, or --tag / remove the "
                         "folder for a new run")
    if args.drop_stored_best and not (run_dir / "ours_last.pth").exists():
        print(f"[local] FATAL: --drop-stored-best, but {run_dir / 'ours_last.pth'} does not exist "
              "(wrong run dir?)", file=sys.stderr)
        sys.exit(EXIT_FATAL)
    run_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "deg" / "deg.pt").exists():
        raise SystemExit(f"{run_dir / 'deg' / 'deg.pt'} exists; P4 never loads deg.pt (remove it)")
    order = load_order(args.order)  # read before chdir: the path may be relative
    result = None
    with run_lock(run_dir):
        t_start = time.perf_counter()
        cwd = os.getcwd()
        os.chdir(run_dir)  # the notebook writes ytest.npy, Ablation_G1/, hyperparameter files ... to its cwd
        out, err = sys.stdout, sys.stderr
        sys.stdout = tee = Tee(run_dir / "log.txt", "a" if args.resume else "w")
        sys.stderr = _StderrTee(tee, err)    # warnings, tracebacks and progress bars also go to log.txt
        fatal = None
        try:
            result = run_cells(args, ns, lso, run_dir, out_dir, order, provenance, t_start)
        except FitRuleError as e:
            print(traceback.format_exc())    # through the Tee into log.txt
            fatal = e
        except BaseException:
            print(traceback.format_exc())    # through the Tee into log.txt
            raise
        finally:
            sys.stdout, sys.stderr = out, err
            tee.file.close()
            os.chdir(cwd)
    if fatal is not None:
        print(f"[local] FATAL: {fatal}", file=sys.stderr)
        sys.exit(EXIT_FATAL)
    if result is not None and result.get("stalled"):
        sys.exit(EXIT_STALLED)


def run_cells(args, ns: dict, lso: RelAgeLso, run_dir: Path, out_dir: Path, order, provenance: dict,
              t_start: float) -> dict:
    """Execute the kept cells up to the training call with the hooks, then score (``main``'s body)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.show = closing_show(run_dir / "figures", keep=FIGURES_KEPT)
    force_weights_only()
    import torch

    cells = read_cells(COPY)
    hooks = (FitRuleHooks if FIT_RULE else RelAgeHooks)(ns, args, run_dir, out_dir / f"train_log_{lso.name}.csv")
    if isinstance(hooks, FitRuleHooks):
        hooks.train_ages = lambda: lso.made[0]["age"]      # inner-train ages, captured in cell 189
    phase_s: dict = {}
    print(f"[local] RelAge-GNN lso: fold {args.lso_fold}, arm {args.arm}, cap {args.max_epochs} epochs, patience "
          f"{args.patience}, order {args.order}, graph {args.graph}, smoke {args.lso_smoke}, run_dir {run_dir}")
    print(f"[local] free RAM at start: {free_ram_gb():.1f} GB")
    current = {"label": None, "t0": time.perf_counter()}
    stalled = False
    try:
        for label, code in cells:
            if label.startswith("markdown") or "DROPPED" in label:
                continue
            idx = int(label.split()[1]) if label.startswith("cell") else -1
            if idx > TRAIN_LAST_CELL:
                raise RuntimeError(f"{label}: the copy keeps a code cell after {TRAIN_LAST_CELL}")
            if idx in LSO_SKIP:
                print(f"[local] skip cell {idx}: {LSO_SKIP[idx]}")
                continue
            ctx = contextlib.ExitStack()
            if idx == DATA_CELL:
                wait_for_ram(args.need_ram_start)   # the process holds almost nothing yet
                ctx.enter_context(listdir_order(ALL_ORGANS, order))
                ctx.enter_context(lso.recording_reads())
                lso.before_data_cell()
            if idx == TRAIN_LAST_CELL:
                gc.collect()
                wait_for_ram(args.need_ram)
            current.update(label=label, t0=time.perf_counter())
            with ctx:
                exec(compile(code, f"<RelAge {label}>", "exec"), ns)
            phase_s[label] = round(time.perf_counter() - current["t0"], 2)
            if idx == DATA_CELL:
                lso.after_data_cell()
                if order is not None:
                    lso.check_file_order(order, args.order)
                else:
                    lso.file_order = {"name": args.order, "checked": False}
            if idx == IMAGE_FLAG_CELL:
                ns["I_want_to_see_images"] = False     # display only
            if idx == FLAG_CELL:   # the released flags are already right; assert rather than set
                flags = {k: ns[k] for k in RELEASED_FLAGS}
                if flags != RELEASED_FLAGS:
                    raise RuntimeError(f"cell {FLAG_CELL}: unexpected flags {flags}")
            if idx == THRESHOLD_CELL and ns["THRESHOLD_CORR"] != 0.70:
                raise RuntimeError(f"THRESHOLD_CORR is {ns['THRESHOLD_CORR']}, expected 0.70")
            if idx == GRAPH_DEF_CELL:
                fn = blocked_relage_make_graph_for(ns) if args.graph == "blocked" else with_gc(ns["make_graph"])
                ns["make_graph"] = lso.wrap_make_graph(fn)
                print(f"[local] make_graph -> {args.graph} version (+ gc.collect), arm {args.arm}")
            if idx == FEATURE_CELL and (ns["INPUT_DIM"] != len(SELECTED_FEATURES) + 1
                                        or list(ns["user_selected_features"]) != SELECTED_FEATURES):
                raise RuntimeError(f"node features {ns['user_selected_features']} (INPUT_DIM {ns['INPUT_DIM']})")
            if idx == CPG_COUNT_CELL and ns["number_of_cpgs"] != N_CPGS:
                raise RuntimeError(f"number_of_cpgs is {ns['number_of_cpgs']}, expected {N_CPGS}")
            if idx == DEVICE_CELL:
                if "device" not in ns:
                    raise RuntimeError(f"cell {DEVICE_CELL} did not define device")
                if not args.lso_smoke and str(ns["device"]) != PROTOCOL_DEVICE:
                    raise SystemExit(f"protocol runs need CUDA; cell {DEVICE_CELL} chose {ns['device']}")
            if idx == TRAIN_DEF_CELL:
                hooks.install()
                lso.install_training_patches()
                (run_dir / "Ablation_G1").mkdir(exist_ok=True)   # cell 189 saves there; nothing creates it
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
            if idx >= TRAIN_LAST_CELL:
                break
        print("[local] warning: the training loop ended without the runner's stop")
    except StopTraining as stop:
        phase_s[current["label"]] = round(time.perf_counter() - current["t0"], 2)
        hooks.state = None   # a resumed run that stops at once still holds ours_last.pth in RAM
        gc.collect()
        stalled = isinstance(stop, StopStall)
        print(f"[local] training stopped: {stop}")

    meta = {"t_start": t_start, "wall_s_total": round(time.perf_counter() - t_start, 1), "cell_seconds": phase_s,
            "run_dir": str(run_dir), "rss_gb_end": process_rss_gb(), "ram_peak_gb": peak_rss_gb(),
            "working_copy": provenance, "figures_saved": min(plt.show.counter["n"], FIGURES_KEPT), **gpu_peak()}
    if stalled:
        return lso.write_stalled(hooks, meta)
    return lso.final_eval(hooks, meta)


if __name__ == "__main__":
    main()
