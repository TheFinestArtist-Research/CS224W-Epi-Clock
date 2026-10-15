"""Run the local GraphAge working copy cell by cell, like Jupyter does.

The working copy (``Data/external/code/GraphAge_local/graphage_local.py``,
written by ``make_local_copies.py``) keeps the notebook's cells and their
numbers. This runner executes the kept code cells in order in one namespace
and adds only runtime hooks (see ``local_patches.py``): the ``os.listdir``
order while cell 73 loads the study files, the row-blocked ``make_graph``
(followed by ``gc.collect()``), ``plt.show`` saving figures, safe ``torch.load``,
and RAM checks before the graph builds.

Modes:
  infer         The notebook's own flags (cell 6): load the released checkpoint
                ``best_model_fold_2_thre_0.7 cur best 3.pth`` (cell 161/163),
                rebuild loaders (166), evaluate on the 756-sample test set (168),
                predict (181) and print MedAE (182). We then save predictions,
                metrics, the edge count, the graph fingerprint and an edge digest.
  train         The notebook's own training run, unchanged: flags
                I_want_to_train=True, I_want_to_see_the_best=False, then
                ``cross_validation_training`` (cells 187-190): fold 2, 150 epochs,
                Adam (lr 0.5e-3 * 0.4**2, weight decay 6e-4), ReduceLROnPlateau
                (factor 0.4, patience 4, min_lr 1e-11) on the validation MAE, MSE
                loss, batch size 1, and the authors' save rule (validation MAE
                improves AND test MAE < 5.5 -> ``best_model_fold_2_thre_0.7.pth``).
                Runner-level additions only (see ``TrainHooks``): a per-epoch CSV
                (train loss, val MAE, test MAE, lr, time) in results/third_party/
                graphage/, our own ``ours_best_val.pth`` (validation MAE only) and
                ``ours_last.pth`` (model + optimizer + scheduler + epoch + RNG) in
                the run folder, ``--resume`` from ``ours_last.pth``, peak RAM/GPU
                and wall time. The authors' every-4-epochs checkpoint
                (``checkpoint_fold2_thres_0.7.pth``) is not kept (``--keep-periodic``
                keeps it). ``--max-epochs/--max-steps/--max-eval`` give a short
                smoke run whose outputs stay in the run folder.
  train-timing  Like train, but ``train`` runs only the first ``--steps`` samples
                of epoch 1 and ``test`` only the first ``--eval-steps`` samples;
                the run stops at the start of epoch 2. Used to time the training.
  lso           P3 of reports/plan/protocol_p1.md (section 6 fixes the rules): the
                authors' training code on the Kaggle data under leave-study-out.
                ``--lso-fold F``: the test set is the studies of fold F of our
                ElasticNet's seed-0 LSO folds (results/graphage_split/
                predictions_cv.csv.gz), the other studies are outer-training rows
                (cell 73's rows, rebuilt in load order). Validation = study group 2
                of 5 of the outer-training studies (``StudyKFold`` replaces ``KFold``
                in cell 189; the authors' desired_fold=2). ``--arm``: ``real`` (the
                authors' graph on the inner-train rows), ``rewired`` (degree-preserving
                double-edge swaps, 10 per edge, seed 0, attribute rows permuted) or
                ``none`` (no edges); every arm gets the real graph's PNA degree
                histogram. Training as in ``train`` (same hooks, ``--resume``) but it
                stops at the ``--max-epochs`` cap (default 100) or after ``--patience``
                (20) epochs without a better validation MAE; the authors' "test <
                5.5" rule is logged, not used. Then ``ours_best_val.pth`` is scored on
                the validation and test rows. Outputs in results/third_party/
                graphage_lso/: predictions_f<F>_<arm><tag>.csv.gz (sample, dataset,
                age, pred, split), train_log_f<F>_<arm><tag>.csv, summary_f<F>_<arm>
                <tag>.json. Any setting other than the protocol's (cap 100, patience
                20, order spartan, no ``--max-steps/--max-eval``) makes a smoke run
                whose outputs stay in the run folder (graphage_lso_smoke_f<F>_<arm>).
                A finished full run is not overwritten (use ``--tag`` for another).

Study-file orders (``--order``): ``windows`` (results/third_party/file_orders/
windows_listdir.txt, the alphabetical order this machine listed), ``live`` (this
machine's ``os.listdir`` at run time), ``spartan`` (Li et al.'s order),
``recovered`` (file_orders/recovered.txt, only if the order search found one), or
a path to a list. Default: windows for infer/train-timing; for train, recovered
if that file exists, else spartan; for lso, always spartan.

Run from the repo root, for example:
    C:/venvs/cs224w/Scripts/python.exe third_party/run_graphage.py --mode infer --order windows
    C:/venvs/cs224w/Scripts/python.exe third_party/run_graphage.py --mode train --order spartan
    C:/venvs/cs224w/Scripts/python.exe third_party/run_graphage.py --mode train --order spartan --resume
    C:/venvs/cs224w/Scripts/python.exe third_party/run_graphage.py --mode train --order spartan --tag _r2  # a further run
    C:/venvs/cs224w/Scripts/python.exe third_party/run_graphage.py --mode lso --lso-fold 0 --arm real \
        --max-epochs 2 --max-steps 20 --max-eval 20                     # smoke run (~15 min, ~13 GB RAM)
    C:/venvs/cs224w/Scripts/python.exe third_party/run_graphage.py --mode lso --lso-fold 0 --arm rewired
    C:/venvs/cs224w/Scripts/python.exe third_party/run_graphage.py --mode lso --lso-fold 0 --arm none --resume
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import os
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

AGENT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AGENT_DIR / "src"))
sys.path.insert(0, str(AGENT_DIR / "third_party"))
from config import EXTERNAL_DIR, RESULTS_DIR  # noqa: E402
from local_patches import (DEFAULT_RUNS_ROOT, atomic_save, blocked_make_graph_for,  # noqa: E402
                           force_weights_only, free_ram_gb, inline_show, listdir_order,
                           peak_rss_gb, process_rss_gb, wait_for_ram, with_gc)

COPY = EXTERNAL_DIR / "code" / "GraphAge_local" / "graphage_local.py"
ALL_ORGANS = EXTERNAL_DIR / "kaggle_all_organs4" / "all_organs"
ORDER_DIR = RESULTS_DIR / "third_party" / "file_orders"
OUT_DIR = RESULTS_DIR / "third_party" / "graphage"
NAMED_ORDERS = {"windows": ORDER_DIR / "windows_listdir.txt",
                "spartan": ORDER_DIR / "spartan_graphage_seq.txt",
                "recovered": ORDER_DIR / "recovered.txt"}

# Reported by the notebook (cell 163, 166, 168, 182 outputs) and stored in the checkpoint.
REPORTED = {"test_mae": 3.2073516979044867, "val_mae": 3.2819053652617387,
            "test_medae": 2.086862564086914, "n_edges": 4558878,
            "ckpt_avg_deg_lin": 10126.249023, "ckpt_avg_deg_log": 8.913267}
DATA_CELL = 73          # loads the study files with os.listdir
GRAPH_DEF_CELL = 55     # defines make_graph
FLAG_CELL = 6           # the "YOU HAVE TO CHOOSE" flags
TEST_DEF_CELL = 125     # defines test()
TRAIN_DEF_CELL = 189    # defines cross_validation_training()
GRAPH_BUILD_CELLS = {163, 166, 190}
TRAIN_SKIP = {166, 168, 169, 181, 182}   # inference-only cells, skipped when training
TRAIN_LAST_CELL = 190
PERIODIC_CKPT = re.compile(r"checkpoint_fold\d+_thres_")   # the authors' every-4-epochs file


class StopTiming(Exception):
    """Raised to stop the training run after the timed part of epoch 1."""


class StopTraining(Exception):
    """Raised to end training: a smoke run after ``--max-epochs`` epochs, or (``--mode lso``) the
    epoch cap or the patience rule (see :func:`early_stop`)."""


# ---------------------------------------------------------------- leave-study-out mode (P3)
# Rules: reports/plan/protocol_p1.md, section 6.
LSO_OUT_DIR = RESULTS_DIR / "third_party" / "graphage_lso"
KAGGLE_LSO_FOLDS = RESULTS_DIR / "graphage_split" / "predictions_cv.csv.gz"
ARMS = ("real", "rewired", "none")
LSO_MAX_EPOCHS, LSO_PATIENCE = 100, 20
INNER_FOLDS, INNER_SEED = 5, 0        # validation = study group 2 of 5 (the authors' desired_fold=2)
REWIRE_SWAPS_PER_EDGE, REWIRE_SEED = 10, 0


def kaggle_lso_folds(path: Path = KAGGLE_LSO_FOLDS) -> pd.DataFrame:
    """Sample -> dataset, outer fold: the seed-0 LSO folds our ElasticNet used on the Kaggle data."""
    p = pd.read_csv(path, usecols=["sample", "dataset", "model", "protocol", "seed", "fold"])
    p = p[(p.model == "ElasticNet") & (p.protocol == "lso") & (p.seed == 0)]
    out = p.drop_duplicates("sample").set_index("sample")[["dataset", "fold"]]
    out.index = out.index.astype(str)
    if len(out) != len(p) or out.groupby("dataset").fold.nunique().max() != 1:
        raise RuntimeError(f"{path}: expected one fold per sample and per study")
    return out


def lso_split(frame: pd.DataFrame, row_order: list, folds: pd.DataFrame, fold: int):
    """(train, test) frames of outer fold ``fold``: test = the studies in that fold.

    ``frame`` holds every loaded row (index = sample ID, column ``dataset``); ``row_order`` is
    the order the rows were loaded in, which both outputs keep.
    """
    if not frame.index.is_unique:
        raise RuntimeError("sample IDs are not unique across the loaded studies")
    ids = pd.Index([str(i) for i in frame.index])
    order = [str(i) for i in row_order]
    if len(order) != len(ids) or set(order) != set(ids):
        raise RuntimeError("recorded load order does not cover the loaded rows")
    if set(ids) != set(folds.index):
        raise RuntimeError(f"loaded samples ({len(ids)}) differ from the fold file's ({len(folds)})")
    frame = frame.set_axis(ids).loc[order]
    if not (frame["dataset"].astype(str).to_numpy() == folds.loc[frame.index, "dataset"].astype(str).to_numpy()).all():
        raise RuntimeError("dataset labels differ between the loaded rows and the fold file")
    in_test = (folds.loc[frame.index, "fold"] == fold).to_numpy()
    if not in_test.any() or in_test.all():
        raise RuntimeError(f"fold {fold} gives an empty train or test set")
    return frame[~in_test], frame[in_test]


class StudyKFold:
    """Drop-in for ``KFold(n_splits, shuffle, random_state)`` that keeps whole studies together.

    ``split(frame)`` assigns the studies in ``frame['dataset']`` to ``n_splits`` groups with
    balanced sample counts (``splits.group_folds``, fixed seed; ``shuffle``/``random_state`` are
    accepted and ignored) and yields (train positions, validation positions) per group.
    """
    seen: dict = {}            # fold -> validation sample IDs of the last split (for checks)

    def __init__(self, n_splits=INNER_FOLDS, shuffle=True, random_state=None, seed=INNER_SEED):
        self.n_splits, self.seed = n_splits, seed

    def split(self, X, y=None, groups=None):
        from splits import group_folds
        g = group_folds(X["dataset"].astype(str).to_numpy(), self.n_splits, seed=self.seed)
        StudyKFold.seen = {}
        for f in range(self.n_splits):
            val = np.flatnonzero(g == f)
            StudyKFold.seen[f] = [str(i) for i in X.index[val]]
            yield np.flatnonzero(g != f), val


def double_edge_swap(pairs: np.ndarray, n_nodes: int, n_swaps: int, seed: int = 0,
                     max_rounds: int | None = None) -> tuple[np.ndarray, dict]:
    """Degree-preserving randomization of a simple undirected graph (vectorized double-edge swaps).

    ``pairs``: [m, 2] undirected edges with u < v, no duplicates. Each round pairs up the edges at
    random (disjoint pairs) and proposes, per pair, (a,b),(c,d) -> (a,d),(c,b) or (a,c),(b,d)
    (coin flip). A proposal is rejected if it makes a self loop, an edge that already exists, or
    the same new edge as another proposal of the round. Accepted swaps are applied together, so
    the graph stays simple and every degree is kept. Stops after ``n_swaps`` accepted swaps (as
    ``networkx.double_edge_swap`` counts them). Returns the new [m, 2] pairs (u < v, sorted) and
    counts.
    """
    rng = np.random.default_rng(seed)
    u, v = pairs[:, 0].astype(np.int64).copy(), pairs[:, 1].astype(np.int64).copy()
    m, n = len(u), np.int64(n_nodes)
    info = {"m": int(m), "target_swaps": int(n_swaps), "accepted": 0, "proposed": 0, "rounds": 0}
    if m < 2 or n_swaps <= 0:
        return np.stack([u, v], 1), info
    max_rounds = max_rounds or 50 + 20 * int(np.ceil(2 * n_swaps / m))
    keys = np.sort(u * n + v)

    def exists(key):
        pos = np.searchsorted(keys, key)
        return keys[np.minimum(pos, m - 1)] == key

    while info["accepted"] < n_swaps:
        if info["rounds"] >= max_rounds:
            raise RuntimeError(f"double_edge_swap: {info['accepted']} of {n_swaps} swaps after {max_rounds} rounds")
        k = min(m // 2, n_swaps - info["accepted"])
        perm = rng.permutation(m)
        a, b = perm[:k], perm[k:2 * k]
        flip = rng.random(k) < 0.5
        s1, t1 = u[a], np.where(flip, u[b], v[b])
        s2, t2 = np.where(flip, v[a], u[b]), np.where(flip, v[b], v[a])
        s1, t1 = np.minimum(s1, t1), np.maximum(s1, t1)
        s2, t2 = np.minimum(s2, t2), np.maximum(s2, t2)
        k1, k2 = s1 * n + t1, s2 * n + t2
        ok = (s1 != t1) & (s2 != t2) & (k1 != k2) & ~exists(k1) & ~exists(k2)
        uniq, cnt = np.unique(np.concatenate([k1[ok], k2[ok]]), return_counts=True)
        dup = uniq[cnt > 1]
        if len(dup):
            ok &= ~(np.isin(k1, dup) | np.isin(k2, dup))
        u[a[ok]], v[a[ok]], u[b[ok]], v[b[ok]] = s1[ok], t1[ok], s2[ok], t2[ok]
        keys = np.sort(u * n + v)
        info["accepted"] += int(ok.sum())
        info["proposed"] += int(k)
        info["rounds"] += 1
    order = np.lexsort((v, u))
    return np.stack([u[order], v[order]], 1), info


def rewire_graph(edge_index, edge_attr, n_nodes: int, swaps_per_edge: int = REWIRE_SWAPS_PER_EDGE,
                 seed: int = REWIRE_SEED, max_one_directional: int | None = None):
    """Rewired control of the authors' graph (protocol_p1.md section 6).

    The graph lists every pair in both directions. Its undirected pairs (u < v) are randomized
    with :func:`double_edge_swap`; each new pair takes the attribute row of a random real pair
    (a permutation with ``seed``) and is listed in both directions, sorted by (source, target)
    like the authors' ``np.where`` output. Returns (edge_index, edge_attr, info).

    ``np.corrcoef`` need not be bitwise symmetric, so a pair at the threshold could appear in
    one direction only. Such pairs count as undirected pairs (attribute row of the direction
    present); up to ``max_one_directional`` (default: max(10, 1e-4 x pairs)) are allowed and
    counted in ``info``, more raise an error. ``degrees_equal`` compares node degrees with those
    of the symmetrized real graph (exactly the real degrees when no pair is one-directional).
    """
    import torch
    ei = edge_index.cpu().numpy().astype(np.int64)
    ea = edge_attr.cpu().numpy()
    src, dst = ei
    n = np.int64(n_nodes)
    if (src == dst).any():
        raise RuntimeError("the graph has self loops")
    lo, hi = np.minimum(src, dst), np.maximum(src, dst)
    key = lo * n + hi
    order = np.lexsort((src > dst, key))           # by pair; the u < v direction first
    key_sorted = key[order]
    starts = np.flatnonzero(np.r_[True, key_sorted[1:] != key_sorted[:-1]])
    counts = np.diff(np.r_[starts, len(key_sorted)])
    if counts.max(initial=0) > 2:
        raise RuntimeError("the graph has duplicate edges")
    first = order[starts]
    one_dir = int((counts == 1).sum())
    limit = max(10, int(1e-4 * len(first))) if max_one_directional is None else max_one_directional
    if one_dir > limit:
        raise RuntimeError(f"{one_dir} pairs appear in one direction only (limit {limit}); expected a symmetric graph")
    both = counts == 2
    attr_asym = float(np.abs(ea[first[both]] - ea[order[starts[both] + 1]]).max()) if both.any() else 0.0
    pairs, attr = np.stack([lo[first], hi[first]], 1), ea[first]
    del lo, hi, key, order, key_sorted
    new, info = double_edge_swap(pairs, n_nodes, swaps_per_edge * len(pairs), seed=seed)
    new_attr = attr[np.random.default_rng(seed).permutation(len(pairs))]
    s = np.concatenate([new[:, 0], new[:, 1]])
    t = np.concatenate([new[:, 1], new[:, 0]])
    a = np.concatenate([new_attr, new_attr])
    o = np.lexsort((t, s))
    out_ei = torch.from_numpy(np.stack([s[o], t[o]]).astype(np.int64))
    out_ea = torch.from_numpy(np.ascontiguousarray(a[o])).to(edge_attr.dtype)
    same_deg = bool(np.array_equal(np.bincount(pairs.ravel(), minlength=n_nodes),
                                   np.bincount(new.ravel(), minlength=n_nodes)))
    kept = int(np.isin(new[:, 0] * n + new[:, 1], pairs[:, 0] * n + pairs[:, 1]).sum())
    info.update({"degrees_equal": same_deg, "undirected_pairs": int(len(pairs)), "pairs_unchanged": kept,
                 "real_one_directional_pairs": one_dir, "attr_max_asymmetry_real": attr_asym})
    return out_ei, out_ea, info


def authors_degree_histogram(edge_index, n_samples: int):
    """What the authors' ``compute_max_in_degree_and_histogram`` returns for a training loader
    whose ``n_samples`` graphs all share ``edge_index`` (batch size 1): (largest target node ID,
    ``n_samples`` x bincount of the target node IDs). In ``--mode lso`` every arm gets this for
    the REAL graph, so all arms share the PNA scaler constants (protocol_p1.md section 6)."""
    import torch
    dst = edge_index[1].cpu()
    max_d = int(dst.max())
    return max_d, torch.bincount(dst, minlength=max_d + 1).to(torch.long) * int(n_samples)


def early_stop(val_history: list, epoch: int, max_epochs: int, patience: int) -> str | None:
    """Reason to stop before running ``epoch`` (1-based), or None.

    ``val_history`` holds the validation MAE of epochs 1 .. epoch-1 (a longer list is cut).
    Stop when ``epoch > max_epochs`` or when the last ``patience`` epochs brought no strict
    improvement of the best validation MAE (the first minimum counts, as for ours_best_val.pth).
    """
    if epoch > max_epochs:
        return f"epoch cap {max_epochs}"
    v = list(val_history)[:epoch - 1]
    if v:
        best = int(np.argmin(np.nan_to_num(np.asarray(v, dtype=float), nan=np.inf))) + 1
        if (epoch - 1) - best >= patience:
            return f"no improvement for {patience} epochs (best epoch {best})"
    return None


class Tee:
    """Write to the console and to a log file."""

    def __init__(self, path: Path, mode: str = "w"):
        self.file = open(path, mode, encoding="utf-8", buffering=1)  # line-buffered
        self.console = sys.stdout
        try:  # the authors print Chinese and emoji; a cp1252 console cannot encode them
            self.console.reconfigure(encoding="utf-8", errors="replace")
        except AttributeError:
            pass

    def write(self, text):
        self.console.write(text)
        self.file.write(text)

    def flush(self):
        self.console.flush()
        self.file.flush()


def read_cells(path: Path) -> list[tuple[str, str]]:
    """Split the percent-format copy into (label, code) pairs, in file order."""
    cells, label, buf = [], None, []
    for line in path.read_text(encoding="utf-8").splitlines(keepends=True):
        m = re.match(r"# %% \[(.+?)\]", line)
        if m:
            if label is not None:
                cells.append((label, "".join(buf)))
            label, buf = m.group(1), []
            if "DROPPED" in line:
                label += " DROPPED"
        else:
            buf.append(line)
    cells.append((label, "".join(buf)))
    return cells


def resolve_order(name: str | None, mode: str) -> str:
    """Default order per mode (see module docstring)."""
    if name is not None:
        return name
    if mode == "lso":
        return "spartan"   # P3: one fixed order for all 15 runs, whatever files appear later
    if mode == "train":
        return "recovered" if NAMED_ORDERS["recovered"].exists() else "spartan"
    return "windows"


def load_order(name: str) -> list[str] | None:
    """File order: 'live' (None = real os.listdir), a named order, or a path to a list."""
    if name == "live":
        return None
    path = NAMED_ORDERS.get(name, Path(name))
    if not path.exists():
        raise FileNotFoundError(f"order file not found: {path}")
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def cuda_sync():
    """Wait for queued GPU work so wall-clock timings are honest."""
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def gpu_peak() -> dict:
    """Peak GPU memory of this process (GB) since the start or the last reset."""
    import torch
    if not torch.cuda.is_available():
        return {}
    return {"gpu_peak_allocated_gb": torch.cuda.max_memory_allocated() / 1e9,
            "gpu_peak_reserved_gb": torch.cuda.max_memory_reserved() / 1e9}


def timing_wrappers(ns: dict, n_steps: int, n_eval: int, rec: dict):
    """Wrap the notebook's train/test so epoch 1 runs a timed subset, then stop."""
    orig_train, orig_test = ns["train"], ns["test"]

    def train(train_loader, model, optimizer, criterion, epoch):
        if rec.get("train_calls", 0) >= 1:
            raise StopTiming
        rec["train_calls"] = 1
        rec["n_train_full"] = len(train_loader.dataset)
        loader = ns["DataLoader"](train_loader.dataset[:n_steps], batch_size=1)
        stamps = []
        real_step = optimizer.step

        def step(*a, **k):
            out = real_step(*a, **k)
            cuda_sync()
            stamps.append(time.perf_counter())
            return out
        optimizer.step = step
        import torch
        torch.cuda.reset_peak_memory_stats()
        cuda_sync()
        t0 = time.perf_counter()
        loss = orig_train(loader, model, optimizer, criterion, epoch)
        rec["train_wall_s"] = time.perf_counter() - t0
        optimizer.step = real_step
        gaps = [b - a for a, b in zip(stamps, stamps[1:])]
        steady = sorted(gaps[20:]) if len(gaps) > 40 else sorted(gaps)
        rec["train_steps"] = len(stamps)
        rec["train_first_step_s"] = stamps[0] - t0 if stamps else None
        rec["train_step_median_s"] = steady[len(steady) // 2] if steady else None
        rec["train_step_mean_s"] = (stamps[-1] - stamps[20]) / (len(stamps) - 21) if len(stamps) > 40 else None
        rec["train_loss_subset"] = float(loss)
        rec["gpu_peak_allocated_gb_train"] = torch.cuda.max_memory_allocated() / 1e9
        rec["gpu_peak_reserved_gb_train"] = torch.cuda.max_memory_reserved() / 1e9
        return loss

    def test(loader, model, criterion, gender=None, epoch=None):
        n_full = len(loader.dataset)
        small = ns["DataLoader"](loader.dataset[:n_eval], batch_size=1)
        cuda_sync()
        t0 = time.perf_counter()
        out = orig_test(small, model, criterion, None if gender is None else gender[:n_eval], epoch)
        dt = time.perf_counter() - t0
        rec.setdefault("evals", []).append({"n_full": n_full, "n_timed": len(small.dataset), "wall_s": dt,
                                            "per_sample_s": dt / max(len(small.dataset), 1)})
        return out

    return train, test


class _NoCsv:
    """Stands in for the per-age metric DataFrame while finished epochs are replayed."""

    def to_csv(self, *args, **kwargs):
        return None


class TrainHooks:
    """Runner-level additions around the authors' unchanged training loop (cell 189).

    * ``train``/``test`` wrappers record train loss (MSE), validation MAE and test
      MAE of every epoch (the loop calls test on the validation loader first,
      then on the test loader).
    * A ReduceLROnPlateau subclass calls ``end_epoch`` right after the scheduler
      step: it writes ``ours_best_val.pth`` when the validation MAE improves,
      ``ours_last.pth`` (model, optimizer, scheduler, epoch, history, RNG states),
      and the per-epoch CSV.
    * ``--resume``: epochs up to the one in ``ours_last.pth`` are replayed from the
      stored history (no compute, no saves), so the authors' local best-val
      bookkeeping is rebuilt exactly; at the next epoch the model, optimizer,
      scheduler and RNG states are restored and training continues.
    * ``torch.save`` is wrapped: no saves while replaying, and the authors'
      periodic checkpoint is skipped unless ``--keep-periodic``.
    """

    def __init__(self, ns: dict, args, run_dir: Path, log_csv: Path):
        import torch
        self.ns, self.args, self.run_dir, self.log_csv = ns, args, run_dir, log_csv
        self.hist = {k: [] for k in ("train_loss", "val_mae", "test_mae", "lr", "epoch_s", "their_rule_saved",
                                     "ram_peak_gb", "gpu_peak_allocated_gb")}
        self.replay_upto, self.restored, self.state = 0, True, None
        self.cur_epoch = 0
        self._pending: dict = {}
        self.model = self.optimizer = self.scheduler = None
        self.calls_in_epoch: dict[int, int] = {}
        self.their_best = float("inf")    # replica of the authors' best_val_loss (for the CSV flag)
        self.ours_best = float("inf")
        self.t_epoch = None
        self.resumed_from = None
        self.stop_reason = None
        self.real_save = torch.save
        self.last_path, self.best_path = run_dir / "ours_last.pth", run_dir / "ours_best_val.pth"
        if args.resume and self.last_path.exists():
            self.state = torch.load(self.last_path, map_location="cpu", weights_only=True)
            self.replay_upto = int(self.state["epoch"])
            self.hist = {k: list(v) for k, v in self.state["history"].items()}
            self.their_best = float(self.state["their_best"])
            self.ours_best = float(self.state["ours_best"])
            self.restored = False
            self.resumed_from = self.replay_upto
            print(f"[local] resume: replaying epochs 1-{self.replay_upto} from {self.last_path}")
        elif args.resume:
            print(f"[local] --resume given but {self.last_path} does not exist; starting at epoch 1")

    # -- wrappers -------------------------------------------------------------
    def install(self):
        import torch
        ns, hooks = self.ns, self
        orig_train, orig_test = ns["train"], ns["test"]
        DataLoader = ns["DataLoader"]
        args = self.args

        def train(train_loader, model, optimizer, criterion, epoch):
            hooks.model, hooks.optimizer = model, optimizer
            if getattr(args, "mode", "train") == "lso":
                reason = early_stop(hooks.hist["val_mae"], epoch, args.max_epochs, args.patience)
                if reason:
                    hooks.stop_reason = reason
                    raise StopTraining(reason)
            elif args.max_epochs and epoch > args.max_epochs:
                raise StopTraining
            hooks.cur_epoch = epoch
            if epoch <= hooks.replay_upto:
                return hooks.hist["train_loss"][epoch - 1]
            if not hooks.restored:
                hooks.restore()
            loader = train_loader
            if args.max_steps:
                loader = DataLoader(train_loader.dataset[:args.max_steps], batch_size=1)
            hooks.t_epoch = time.perf_counter()
            loss = orig_train(loader, model, optimizer, criterion, epoch)
            hooks._pending = {"train_loss": float(loss)}
            return loss

        def test(loader, model, criterion, gender=None, epoch=None):
            k = hooks.calls_in_epoch.get(epoch, 0)
            hooks.calls_in_epoch[epoch] = k + 1
            role = "val_mae" if k == 0 else "test_mae"
            if epoch is not None and epoch <= hooks.replay_upto:
                return hooks.hist[role][epoch - 1], _NoCsv()
            if args.max_eval:
                loader = DataLoader(loader.dataset[:args.max_eval], batch_size=1)
                gender = None if gender is None else gender[:args.max_eval]
            out = orig_test(loader, model, criterion, gender, epoch)
            hooks._pending[role] = float(out[0])
            return out

        base = ns["ReduceLROnPlateau"]

        class LoggedPlateau(base):
            """The authors' scheduler; after each real step the runner logs and checkpoints."""

            def __init__(self, *a, **k):
                super().__init__(*a, **k)
                hooks.scheduler = self

            def step(self, metrics, *a, **k):
                if hooks.replaying():
                    return None
                out = super().step(metrics, *a, **k)
                hooks.end_epoch(hooks.cur_epoch)
                return out

        def save(obj, f, *a, **k):
            name = os.path.basename(str(f))
            if hooks.replaying():
                print(f"[local] replay: not saving {name}")
                return None
            if PERIODIC_CKPT.match(name) and not args.keep_periodic:
                print(f"[local] periodic checkpoint {name} not kept (ours_last.pth is the resume point)")
                return None
            return hooks.real_save(obj, f, *a, **k)

        ns["train"], ns["test"] = train, test
        ns["ReduceLROnPlateau"] = LoggedPlateau
        torch.save = save

    # -- epoch end / resume -----------------------------------------------------
    def replaying(self) -> bool:
        """True while the loop goes through epochs that the stored history already covers."""
        return 0 < self.cur_epoch <= self.replay_upto

    def end_epoch(self, epoch: int):
        import torch
        p = self._pending
        val, tst = p["val_mae"], p["test_mae"]
        their = bool(val < self.their_best and tst < 5.5)
        if their:
            self.their_best = val
        lr = float(self.optimizer.param_groups[0]["lr"])
        dt = time.perf_counter() - self.t_epoch
        for k, v in (("train_loss", p["train_loss"]), ("val_mae", val), ("test_mae", tst), ("lr", lr),
                     ("epoch_s", dt), ("their_rule_saved", their), ("ram_peak_gb", peak_rss_gb()),
                     ("gpu_peak_allocated_gb", gpu_peak().get("gpu_peak_allocated_gb", float("nan")))):
            self.hist[k].append(v)
        if val < self.ours_best:
            self.ours_best = val
            atomic_save(self.model.state_dict(), self.best_path, save=self.real_save)
        atomic_save({"epoch": epoch, "model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
                     "scheduler": self.scheduler.state_dict(), "history": self.hist,
                     "their_best": self.their_best, "ours_best": self.ours_best, "rng": rng_state()},
                    self.last_path, save=self.real_save)
        self.write_csv()
        print(f"[local] epoch {epoch}: train {p['train_loss']:.4f} val MAE {val:.4f} test MAE {tst:.4f} "
              f"lr {lr:.2e} ({dt:.0f} s) their rule saved: {their}")

    def restore(self):
        """Load model/optimizer/scheduler/RNG from ours_last.pth before the first new epoch."""
        s = self.state
        self.model.load_state_dict(s["model"])
        self.optimizer.load_state_dict(s["optimizer"])
        self.scheduler.load_state_dict(s["scheduler"])
        set_rng_state(s["rng"])
        self.restored = True
        self.state = None
        gc.collect()
        print(f"[local] resume: restored model, optimizer, scheduler and RNG at epoch {self.replay_upto}; "
              f"continuing with epoch {self.replay_upto + 1}")

    def write_csv(self):
        import pandas as pd
        df = pd.DataFrame(self.hist)
        df.insert(0, "epoch", range(1, len(df) + 1))
        df.to_csv(self.log_csv, index=False)

    def summary(self) -> dict:
        import numpy as np
        h = self.hist
        n = len(h["val_mae"])
        if n == 0:
            return {"epochs_completed": 0}
        val, tst = np.array(h["val_mae"]), np.array(h["test_mae"])
        saved = [i for i, f in enumerate(h["their_rule_saved"]) if f]

        def pick(i):
            return {"epoch": int(i + 1), "val_mae": float(val[i]), "test_mae": float(tst[i])}
        return {"epochs_completed": n,
                "their_rule_last_saved": pick(saved[-1]) if saved else None,
                "val_only_best": pick(int(np.argmin(val))),
                "test_best_for_reference": pick(int(np.argmin(tst))),
                "last_epoch": pick(n - 1),
                "median_epoch_s": float(np.median(h["epoch_s"])),
                "resumed_from_epoch": self.resumed_from, "stop_reason": self.stop_reason}


def rng_state() -> dict:
    """Python, NumPy and torch RNG states in a form torch.load(weights_only=True) accepts."""
    import numpy as np
    import torch
    name, keys, pos, has_gauss, cached = np.random.get_state()
    out = {"np_keys": torch.from_numpy(keys.astype(np.int64)), "np_pos": int(pos), "np_has_gauss": int(has_gauss),
           "np_cached": float(cached), "py": list(random.getstate()[1]), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        out["cuda"] = torch.cuda.get_rng_state_all()
    return out


def set_rng_state(s: dict) -> None:
    import numpy as np
    import torch
    np.random.set_state(("MT19937", s["np_keys"].numpy().astype(np.uint32), s["np_pos"], s["np_has_gauss"],
                         s["np_cached"]))
    random.setstate((3, tuple(s["py"]), None))
    torch.set_rng_state(s["torch"])
    if "cuda" in s and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])


def recording_test(ns: dict, rec: list):
    """Wrap the notebook's test() to keep each returned loss (no other change)."""
    orig = ns["test"]

    def test(loader, model, criterion, gender=None, epoch=None):
        out = orig(loader, model, criterion, gender, epoch)
        rec.append({"n": len(loader.dataset), "mae": float(out[0])})
        return out
    return test


def graph_fingerprint(ns: dict) -> dict:
    """Edge count, the PNA degree buffers our graph would store, and an edge digest."""
    import torch
    from search_graphage_order import FINGERPRINT
    from local_patches import edge_digest
    deg = ns["deg"]
    net = ns["Net"](deg)
    sd = net.state_dict()
    ours = {"n_edges": int(ns["cur_edge_index"].shape[1]),
            "avg_deg_lin": float(sd["LastLayer.aggr_module.avg_deg_lin"]),
            "avg_deg_log": float(sd["LastLayer.aggr_module.avg_deg_log"])}
    loaded = ns["model"].state_dict()
    ours["ckpt_avg_deg_lin"] = float(loaded["LastLayer.aggr_module.avg_deg_lin"])
    ours["ckpt_avg_deg_log"] = float(loaded["LastLayer.aggr_module.avg_deg_log"])
    ours["fingerprint_match"] = bool(
        torch.equal(sd["LastLayer.aggr_module.avg_deg_lin"].cpu(), loaded["LastLayer.aggr_module.avg_deg_lin"].cpu()))
    ours["digest"] = edge_digest(ns["cur_edge_index"].numpy(), ns["cur_edge_attr"].numpy(), FINGERPRINT)
    return ours


def save_inference(ns: dict, args, rec_tests: list, meta: dict) -> dict:
    """Write predictions and metrics of the inference run."""
    import numpy as np
    import pandas as pd
    from metrics import regression_metrics
    from sklearn.metrics import mean_absolute_error, median_absolute_error, r2_score, mean_squared_error

    tc = ns["test_combined"]
    pred = np.asarray(ns["graph_age_pred"], dtype=float)
    y = tc.age.to_numpy(dtype=float)
    df = pd.DataFrame({"sample_id": tc.index, "dataset": tc.dataset.values, "gender": tc.gender.values,
                       "age": y, "pred": pred})
    tag = f"{args.order_tag}_{args.graph}"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / f"test_predictions_{tag}.csv", index=False)
    ns["test_metric"].to_csv(OUT_DIR / f"test_metric_by_age_sex_{tag}.csv", index=False)
    m = {"mae": mean_absolute_error(y, pred), "mse": mean_squared_error(y, pred),
         "medae": median_absolute_error(y, pred), "r2": r2_score(y, pred)}
    ours = regression_metrics(y, pred)
    keep = y > 0
    summary = {
        "order": args.order, "graph_impl": args.graph, "n_test": int(len(y)), "n_test_age0": int((~keep).sum()),
        "test": {**m, "pearson_r": ours["pearson_r"], "bias_median": ours["bias"]},
        "test_age_gt0": {"mae": mean_absolute_error(y[keep], pred[keep]),
                         "medae": median_absolute_error(y[keep], pred[keep])},
        "test_age0": {"mae": mean_absolute_error(y[~keep], pred[~keep])} if (~keep).any() else None,
        "notebook_test_loss_cell168": float(ns["graph_age_mae"]),
        "notebook_medae_cell182": float(ns["graphage_medae"]),
        "val_mae_cell163": rec_tests[0]["mae"] if rec_tests else None,
        "n_val": rec_tests[0]["n"] if rec_tests else None,
        "first_test_ids": list(map(str, tc.index[:5])), "last_test_ids": list(map(str, tc.index[-5:])),
        "graph": graph_fingerprint(ns),
        "reported": REPORTED,
        **meta,
    }
    (OUT_DIR / f"inference_{tag}.json").write_text(json.dumps(summary, indent=2, default=float))
    return summary


class LsoRun:
    """``--mode lso``: everything that differs from the authors' training run (protocol_p1.md s. 6).

    * cell 73: ``select`` is wrapped to record the order in which rows are loaded; afterwards
      ``train_combined``/``test_combined`` are rebuilt from all loaded rows with the Kaggle LSO
      folds (:func:`lso_split`);
    * ``make_graph`` builds the real graph on the inner-train rows, then returns the arm's graph;
    * cell 189: ``KFold`` -> :class:`StudyKFold` (validation = study group 2),
      ``compute_max_in_degree_and_histogram`` -> the real graph's (:func:`authors_degree_histogram`),
      ``data_loader_maker`` is wrapped to keep the val/test loaders and their sample IDs;
    * after training: ``ours_best_val.pth`` scored on the val and test rows, per-sample
      predictions and a summary written to ``out_dir``.
    """

    def __init__(self, ns: dict, args, out_dir: Path):
        self.ns, self.args, self.out_dir = ns, args, out_dir
        self.folds = kaggle_lso_folds()
        self.load_order: list[str] = []
        self.real_ei = None
        self.graph: dict = {}
        self.made: list[dict] = []
        self.split_info: dict = {}
        self._select = None
        self.name = f"f{args.lso_fold}_{args.arm}{args.tag}"

    # -- cell 73 ----------------------------------------------------------------
    def before_data_cell(self):
        orig = self._select = self.ns["select"]

        def select(d):
            b = orig(d)
            if len(b) > 0:
                self.load_order.extend(str(i) for i in b.index)
            return b
        self.ns["select"] = select

    def after_data_cell(self):
        ns = self.ns
        ns["select"] = self._select
        frame = pd.concat([ns["train_combined"], ns["test_combined"]])
        train, test = lso_split(frame, self.load_order, self.folds, self.args.lso_fold)
        del frame
        ns["train_combined"], ns["test_combined"] = train, test
        ns["train_data"], ns["val_data"] = train, test   # cells 74-88 only print and plot these
        gc.collect()
        self.split_info = {"n_loaded": len(self.load_order), "n_outer_train": len(train), "n_test": len(test),
                           "test_studies": sorted(test["dataset"].astype(str).unique()),
                           "outer_train_studies": sorted(train["dataset"].astype(str).unique())}
        print(f"[local] LSO fold {self.args.lso_fold}: {len(train)} outer-training rows "
              f"({len(self.split_info['outer_train_studies'])} studies), {len(test)} test rows "
              f"({len(self.split_info['test_studies'])} studies)")

    # -- graph ------------------------------------------------------------------
    def wrap_make_graph(self, fn):
        import torch
        from local_patches import edge_digest
        from search_graphage_order import FINGERPRINT
        arm = self.args.arm

        def make_graph(information, threshold_corr, threshold_dist, meth, cpg2node, chromosomes):
            ei, ea = fn(information, threshold_corr, threshold_dist, meth, cpg2node, chromosomes)
            n_nodes = int(meth.shape[1])
            self.real_ei = ei
            self.graph["real"] = {"n_edges": int(ei.shape[1]), "n_nodes": n_nodes,
                                  **edge_digest(ei.numpy(), ea.numpy(), FINGERPRINT, n_nodes=n_nodes)}
            t0 = time.perf_counter()
            if arm == "rewired":
                ei2, ea2, info = rewire_graph(ei, ea, n_nodes)
                if not info["degrees_equal"]:
                    raise RuntimeError("rewiring changed a degree")
            elif arm == "none":
                ei2, ea2, info = torch.empty((2, 0), dtype=ei.dtype), torch.empty((0, ea.shape[1]), dtype=ea.dtype), {}
            else:
                ei2, ea2, info = ei, ea, {}
            self.graph["arm"] = {"arm": arm, "n_edges": int(ei2.shape[1]), "seconds": round(time.perf_counter() - t0, 1),
                                 **info}
            print(f"[local] graph arm {arm}: {ei2.shape[1]} directed edges (real graph: {ei.shape[1]})")
            gc.collect()
            return ei2, ea2
        return make_graph

    # -- cell 189 ---------------------------------------------------------------
    def install_training_patches(self):
        ns = self.ns
        ns["KFold"] = StudyKFold

        def histogram(loader):
            if self.real_ei is None:
                raise RuntimeError("degree histogram requested before the graph was built")
            # The authors' function starts one pass over the loader (it reads the first batch),
            # and starting a DataLoader iterator draws from the torch RNG. Do the same, so the
            # model created next gets the same initial weights as in the authors' code path.
            # (Without this draw the initial weights differed, and on LSO fold 0 every node's
            # PNA output started positive and training stalled at the mean age.)
            for _ in loader:
                break
            return authors_degree_histogram(self.real_ei, len(loader.dataset))
        ns["compute_max_in_degree_and_histogram"] = histogram
        orig_maker = ns["data_loader_maker"]

        def data_loader_maker(X_, y_, *a, **k):
            loader = orig_maker(X_, y_, *a, **k)
            self.made.append({"ids": [str(i) for i in X_.index], "age": np.asarray(y_, dtype=float), "loader": loader})
            return loader
        ns["data_loader_maker"] = data_loader_maker

    # -- after training -----------------------------------------------------------
    def final_eval(self, hooks, meta: dict) -> dict:
        """Score ours_best_val.pth on the val and test rows; write predictions and the summary."""
        import torch
        ns, args = self.ns, self.args
        if len(self.made) != 3:
            raise RuntimeError(f"expected 3 loaders (train, test, val), got {len(self.made)}")
        tr_m, te_m, va_m = self.made
        tr_m["loader"] = None                       # free the training graphs before scoring
        gc.collect()
        test_ids = [str(i) for i in ns["test_combined"].index]
        val_ids = StudyKFold.seen.get(ns["desired_fold"])
        outer = set(str(i) for i in ns["train_combined"].index)
        if te_m["ids"] != test_ids or va_m["ids"] != val_ids:
            raise RuntimeError("captured loaders do not match the test rows / validation study group")
        if set(tr_m["ids"]) & set(val_ids) or set(tr_m["ids"]) | set(val_ids) != outer:
            raise RuntimeError("inner-train and validation rows do not partition the outer-training rows")
        if not hooks.best_path.exists():
            raise RuntimeError(f"{hooks.best_path} not found: no epoch finished")
        model, device = hooks.model, ns["device"]
        model.load_state_dict(torch.load(hooks.best_path, map_location=device, weights_only=True))
        model.eval()
        val_hist = np.array(hooks.hist["val_mae"])
        chosen = int(np.argmin(np.nan_to_num(val_hist.astype(float), nan=np.inf))) + 1
        dataset_of = self.folds["dataset"]
        parts, mae = [], {}
        for split, m in (("val", va_m), ("test", te_m)):
            loader, ids, age = m["loader"], m["ids"], m["age"]
            if args.max_eval:
                loader = ns["DataLoader"](loader.dataset[:args.max_eval], batch_size=1)
                ids, age = ids[:args.max_eval], age[:args.max_eval]
            pred = predict_loader(model, loader, device)
            if len(pred) != len(ids):
                raise RuntimeError(f"{split}: {len(pred)} predictions for {len(ids)} rows")
            mae[split] = float(np.abs(pred - age).mean())
            parts.append(pd.DataFrame({"sample": ids, "dataset": dataset_of.reindex(ids).to_numpy(), "age": age,
                                       "pred": pred, "split": split}))
        pred_df = pd.concat(parts, ignore_index=True)
        pred_df.insert(0, "fold", args.lso_fold)
        pred_df.insert(1, "arm", args.arm)
        pred_df["epoch"] = chosen
        self.out_dir.mkdir(parents=True, exist_ok=True)
        pred_path = self.out_dir / f"predictions_{self.name}.csv.gz"
        pred_df.to_csv(pred_path, index=False)
        logged = {"val": float(val_hist[chosen - 1]), "test": float(hooks.hist["test_mae"][chosen - 1])}
        summary = {
            "fold": args.lso_fold, "arm": args.arm, "tag": args.tag, "order": args.order, "graph_impl": args.graph,
            "smoke": bool(args.lso_smoke), "max_epochs": args.max_epochs, "patience": args.patience,
            "max_steps": args.max_steps, "max_eval": args.max_eval,
            "inner_validation": {"folds": INNER_FOLDS, "seed": INNER_SEED, "group": int(ns["desired_fold"]),
                                 "n_inner_train": len(tr_m["ids"]), "n_val": len(val_ids),
                                 "val_studies": sorted(dataset_of.reindex(val_ids).astype(str).unique())},
            **self.split_info,
            "chosen_epoch": chosen, "epochs_run": len(val_hist), "stop_reason": hooks.stop_reason,
            "val_mae": mae["val"], "test_mae": mae["test"], "logged_mae_at_chosen_epoch": logged,
            "max_abs_diff_vs_log": max(abs(mae["val"] - logged["val"]), abs(mae["test"] - logged["test"])),
            "selection": hooks.summary(), "graph": self.graph, "predictions": str(pred_path),
            "log_csv": str(hooks.log_csv), "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            **meta,
        }
        (self.out_dir / f"summary_{self.name}.json").write_text(json.dumps(summary, indent=2, default=float))
        print(f"[local] LSO fold {args.lso_fold} arm {args.arm}: epoch {chosen} of {len(val_hist)} "
              f"({hooks.stop_reason}); val MAE {mae['val']:.4f}, test MAE {mae['test']:.4f} "
              f"(log: {logged['val']:.4f} / {logged['test']:.4f})")
        return summary


def predict_loader(model, loader, device) -> np.ndarray:
    """Per-sample predictions, computed as the authors' ``test()`` does (eval mode, no grad,
    ``model(x, edge_index, edge_attr, batch)``), one graph per batch, in loader order."""
    import torch
    out = []
    model.eval()
    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            out.append(model(data.x, data.edge_index, data.edge_attr, data.batch).detach().cpu().numpy().reshape(-1))
    return np.concatenate(out) if out else np.empty(0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["infer", "train", "train-timing", "lso"], default="infer")
    ap.add_argument("--order", default=None,
                    help="windows | live | spartan | recovered | path to a file list (default: see above)")
    ap.add_argument("--graph", choices=["blocked", "original"], default="blocked",
                    help="blocked = same edges with less RAM; original needs ~20 GB free")
    ap.add_argument("--steps", type=int, default=200, help="train steps timed (train-timing)")
    ap.add_argument("--eval-steps", type=int, default=100, help="eval samples timed (train-timing)")
    ap.add_argument("--resume", action="store_true", help="train/lso: continue from ours_last.pth in the run dir")
    ap.add_argument("--keep-periodic", action="store_true", help="train: keep the authors' 4-epoch checkpoint")
    ap.add_argument("--max-epochs", type=int, default=None,
                    help=f"train smoke run: stop after this many epochs; lso: epoch cap (default {LSO_MAX_EPOCHS}; "
                         "another value makes a smoke run)")
    ap.add_argument("--max-steps", type=int, default=None, help="train smoke run: train samples per epoch")
    ap.add_argument("--max-eval", type=int, default=None, help="train smoke run: val/test samples per epoch")
    ap.add_argument("--need-ram", type=float, default=None,
                    help="GB free before each graph build (default: 7 for blocked, 20 for original)")
    ap.add_argument("--run-dir", type=Path, default=None,
                    help=f"working dir for files the notebook writes (default under {DEFAULT_RUNS_ROOT})")
    ap.add_argument("--tag", default="",
                    help="train/lso: suffix of the run dir and output files of a further run, e.g. _r2")
    ap.add_argument("--lso-fold", type=int, choices=range(5), default=None, help="lso: outer fold (test studies)")
    ap.add_argument("--arm", choices=ARMS, default="real", help="lso: graph arm")
    ap.add_argument("--patience", type=int, default=LSO_PATIENCE,
                    help="lso: stop after this many epochs without a better validation MAE")
    args = ap.parse_args()
    args.order = resolve_order(args.order, args.mode)
    args.order_tag = args.order if args.order in NAMED_ORDERS or args.order == "live" else Path(args.order).stem
    if args.mode == "lso":
        if args.lso_fold is None:
            ap.error("--mode lso needs --lso-fold")
        if args.max_epochs is None:
            args.max_epochs = LSO_MAX_EPOCHS
        # anything other than the protocol's settings makes a smoke run (outputs stay in the run dir)
        args.lso_smoke = bool(args.max_steps or args.max_eval or args.max_epochs != LSO_MAX_EPOCHS
                              or args.patience != LSO_PATIENCE or args.order != "spartan")
    if args.need_ram is None:  # blocked graph: ~5 GB extra (3.3 GB correlation matrix + blocks)
        args.need_ram = 7.0 if args.graph == "blocked" else 20.0
    smoke = args.mode == "train" and any(v is not None for v in (args.max_epochs, args.max_steps, args.max_eval))
    if args.mode == "lso":
        default_dir = DEFAULT_RUNS_ROOT / (f"graphage_lso{'_smoke' if args.lso_smoke else ''}_f{args.lso_fold}"
                                           f"_{args.arm}{args.tag}")
    else:
        sub = {"infer": "infer", "train": "smoke" if smoke else "train", "train-timing": "train_timing"}[args.mode]
        default_dir = DEFAULT_RUNS_ROOT / f"graphage_{sub}_{args.order_tag}{args.tag}"

    run_dir = args.run_dir or default_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    order = load_order(args.order)  # read before chdir: the path may be relative
    os.chdir(run_dir)  # the notebook writes ytest.npy, edge_index.npy, checkpoints, ... to its cwd
    sys.stdout = Tee(run_dir / "log.txt", "a" if args.resume else "w")
    os.environ["MPLBACKEND"] = "Agg"
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.show = inline_show(run_dir / "figures")
    force_weights_only()
    import torch

    cells = read_cells(COPY)
    ns: dict = {"__name__": "__main__"}
    rec_tests: list = []
    timing: dict = {}
    phase_s: dict = {}
    graph_info: dict = {}
    t_start = time.perf_counter()
    print(f"[local] mode={args.mode} order={args.order} graph={args.graph} run_dir={run_dir}")
    print(f"[local] free RAM at start: {free_ram_gb():.1f} GB")
    lso = None
    if args.mode == "train":
        out_dir = run_dir if smoke else OUT_DIR
        out_dir.mkdir(parents=True, exist_ok=True)
        log_csv = out_dir / f"train_log_{args.order_tag}{args.tag}.csv"
        hooks = TrainHooks(ns, args, run_dir, log_csv)
    elif args.mode == "lso":
        out_dir = run_dir if args.lso_smoke else LSO_OUT_DIR
        out_dir.mkdir(parents=True, exist_ok=True)
        lso = LsoRun(ns, args, out_dir)
        if not args.lso_smoke and (out_dir / f"summary_{lso.name}.json").exists() and not args.resume:
            raise SystemExit(f"{out_dir / f'summary_{lso.name}.json'} exists: this run is finished "
                             "(use --tag for a further run)")
        hooks = TrainHooks(ns, args, run_dir, out_dir / f"train_log_{lso.name}.csv")
        print(f"[local] lso: fold {args.lso_fold}, arm {args.arm}, cap {args.max_epochs} epochs, "
              f"patience {args.patience}")

    def record_graph(fn):
        """Keep the edge digest of the training graph (train mode)."""
        from search_graphage_order import FINGERPRINT
        from local_patches import edge_digest

        def make_graph(*a, **k):
            ei, ea = fn(*a, **k)
            graph_info.update(edge_digest(ei.numpy(), ea.numpy(), FINGERPRINT))
            return ei, ea
        return make_graph

    current = {"label": None, "t0": time.perf_counter()}
    try:
        for label, code in cells:
            if label.startswith("markdown") or "DROPPED" in label:
                continue
            idx = int(label.split()[1]) if label.startswith("cell") else -1
            if args.mode != "infer" and idx in TRAIN_SKIP:
                print(f"[local] skip cell {idx} (inference only)")
                continue
            if args.mode == "infer" and idx == 166:
                # cell 163's graph and loaders are not used again; free them before 166 builds its own
                ns["Organ_edge"].clear()
                ns["Organ_attr"].clear()
                gc.collect()
            if idx in GRAPH_BUILD_CELLS:
                wait_for_ram(args.need_ram)
            ctx = listdir_order(ALL_ORGANS, order) if idx == DATA_CELL else contextlib.nullcontext()
            if lso and idx == DATA_CELL:
                lso.before_data_cell()
            current.update(label=label, t0=time.perf_counter())
            with ctx:
                exec(compile(code, f"<GraphAge {label}>", "exec"), ns)
            phase_s[label] = round(time.perf_counter() - current["t0"], 2)
            if lso and idx == DATA_CELL:
                lso.after_data_cell()
            if idx == FLAG_CELL and args.mode != "infer":
                ns["I_want_to_train"], ns["I_want_to_see_the_best"] = True, False
                print("[local] flags: I_want_to_train=True, I_want_to_see_the_best=False")
            if idx == GRAPH_DEF_CELL:
                ns["make_graph"] = blocked_make_graph_for(ns) if args.graph == "blocked" else with_gc(ns["make_graph"])
                if args.mode == "train":
                    ns["make_graph"] = record_graph(ns["make_graph"])
                if lso:
                    ns["make_graph"] = lso.wrap_make_graph(ns["make_graph"])
                print(f"[local] make_graph -> {args.graph} version (+ gc.collect after each build)")
            if idx == TEST_DEF_CELL and args.mode == "infer":
                ns["test"] = recording_test(ns, rec_tests)
            if idx == 188 and args.mode == "train-timing":
                ns["train"], ns["test"] = timing_wrappers(ns, args.steps, args.eval_steps, timing)
            if idx == TRAIN_DEF_CELL and args.mode in ("train", "lso"):
                hooks.install()
                if lso:
                    lso.install_training_patches()
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
            if args.mode != "infer" and idx >= TRAIN_LAST_CELL:
                break
            if args.mode == "infer" and idx == 182:
                print(f"[local] RSS after inference: {process_rss_gb():.1f} GB")
    except StopTiming:
        phase_s[current["label"]] = round(time.perf_counter() - current["t0"], 2)
        print("[local] stopped at the start of epoch 2 (timed subset of epoch 1 done)")
    except StopTraining as stop:
        phase_s[current["label"]] = round(time.perf_counter() - current["t0"], 2)
        if lso:
            hooks.state = None   # a resumed run that stops at once still holds ours_last.pth in RAM
            gc.collect()
            print(f"[local] training stopped: {stop}")
        else:
            print(f"[local] smoke run stopped after {args.max_epochs} epoch(s)")

    meta = {"wall_s_total": round(time.perf_counter() - t_start, 1), "cell_seconds": phase_s,
            "run_dir": str(run_dir), "rss_gb_end": process_rss_gb(), "ram_peak_gb": peak_rss_gb(),
            **gpu_peak()}
    if args.mode == "lso":
        lso.final_eval(hooks, meta)
    elif args.mode == "infer":
        summary = save_inference(ns, args, rec_tests, meta)
        print(json.dumps({k: summary[k] for k in ("test", "val_mae_cell163", "graph")}, indent=2, default=float))
    elif args.mode == "train":
        summary = {"order": args.order, "graph_impl": args.graph, "smoke": smoke,
                   "max_epochs": args.max_epochs, "max_steps": args.max_steps, "max_eval": args.max_eval,
                   "graph": graph_info, "selection": hooks.summary(), "log_csv": str(log_csv),
                   "checkpoints": sorted(p.name for p in run_dir.glob("*.pth")),
                   "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                   "reported": REPORTED, **meta}
        path = (run_dir if smoke else OUT_DIR) / f"train_{args.order_tag}{args.tag}.json"
        path.write_text(json.dumps(summary, indent=2, default=float))
        print(json.dumps({k: v for k, v in summary.items() if k != "cell_seconds"}, indent=2, default=float))
    else:
        n_train = timing.get("n_train_full", 0)
        evals = timing.get("evals", [])
        n_eval = sum(v["n_full"] for v in evals)
        per_eval = [v["per_sample_s"] for v in evals]
        step = timing.get("train_step_mean_s") or 0
        epoch_s = n_train * step + n_eval * (sum(per_eval) / max(len(per_eval), 1))
        timed = timing.get("train_wall_s", 0) + sum(v["wall_s"] for v in evals)
        timing.update({"epoch_estimate_s": epoch_s, "num_epochs": 150,
                       "full_training_estimate_h": 150 * epoch_s / 3600,
                       "setup_s_graph_loaders_deg": round(phase_s.get("cell 190", 0) - timed, 1),
                       "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                       **meta})
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        (OUT_DIR / f"train_timing_{args.order_tag}_{args.graph}.json").write_text(
            json.dumps(timing, indent=2, default=float))
        print(json.dumps({k: v for k, v in timing.items() if k != "cell_seconds"}, indent=2, default=float))


if __name__ == "__main__":
    main()
