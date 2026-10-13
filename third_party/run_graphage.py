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

Study-file orders (``--order``): ``windows`` (results/third_party/file_orders/
windows_listdir.txt, the alphabetical order this machine listed), ``live`` (this
machine's ``os.listdir`` at run time), ``spartan`` (Li et al.'s order),
``recovered`` (file_orders/recovered.txt, only if the order search found one), or
a path to a list. Default: windows for infer/train-timing; for train, recovered
if that file exists, else spartan.

Run from the repo root, for example:
    C:/venvs/cs224w/Scripts/python.exe third_party/run_graphage.py --mode infer --order windows
    C:/venvs/cs224w/Scripts/python.exe third_party/run_graphage.py --mode train --order spartan
    C:/venvs/cs224w/Scripts/python.exe third_party/run_graphage.py --mode train --order spartan --resume
    C:/venvs/cs224w/Scripts/python.exe third_party/run_graphage.py --mode train --order spartan --tag _r2  # a further run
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
    """Raised to end a smoke run after ``--max-epochs`` epochs."""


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
            if args.max_epochs and epoch > args.max_epochs:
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
                "resumed_from_epoch": self.resumed_from}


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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["infer", "train", "train-timing"], default="infer")
    ap.add_argument("--order", default=None,
                    help="windows | live | spartan | recovered | path to a file list (default: see above)")
    ap.add_argument("--graph", choices=["blocked", "original"], default="blocked",
                    help="blocked = same edges with less RAM; original needs ~20 GB free")
    ap.add_argument("--steps", type=int, default=200, help="train steps timed (train-timing)")
    ap.add_argument("--eval-steps", type=int, default=100, help="eval samples timed (train-timing)")
    ap.add_argument("--resume", action="store_true", help="train: continue from ours_last.pth in the run dir")
    ap.add_argument("--keep-periodic", action="store_true", help="train: keep the authors' 4-epoch checkpoint")
    ap.add_argument("--max-epochs", type=int, default=None, help="train smoke run: stop after this many epochs")
    ap.add_argument("--max-steps", type=int, default=None, help="train smoke run: train samples per epoch")
    ap.add_argument("--max-eval", type=int, default=None, help="train smoke run: val/test samples per epoch")
    ap.add_argument("--need-ram", type=float, default=None,
                    help="GB free before each graph build (default: 7 for blocked, 20 for original)")
    ap.add_argument("--run-dir", type=Path, default=None,
                    help=f"working dir for files the notebook writes (default under {DEFAULT_RUNS_ROOT})")
    ap.add_argument("--tag", default="",
                    help="train: suffix of the run dir and output files of a further run, e.g. _r2")
    args = ap.parse_args()
    if args.need_ram is None:  # blocked graph: ~5 GB extra (3.3 GB correlation matrix + blocks)
        args.need_ram = 7.0 if args.graph == "blocked" else 20.0
    args.order = resolve_order(args.order, args.mode)
    args.order_tag = args.order if args.order in NAMED_ORDERS or args.order == "live" else Path(args.order).stem
    smoke = args.mode == "train" and any(v is not None for v in (args.max_epochs, args.max_steps, args.max_eval))
    sub = {"infer": "infer", "train": "smoke" if smoke else "train", "train-timing": "train_timing"}[args.mode]

    run_dir = args.run_dir or DEFAULT_RUNS_ROOT / f"graphage_{sub}_{args.order_tag}{args.tag}"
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
    if args.mode == "train":
        out_dir = run_dir if smoke else OUT_DIR
        out_dir.mkdir(parents=True, exist_ok=True)
        log_csv = out_dir / f"train_log_{args.order_tag}{args.tag}.csv"
        hooks = TrainHooks(ns, args, run_dir, log_csv)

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
            current.update(label=label, t0=time.perf_counter())
            with ctx:
                exec(compile(code, f"<GraphAge {label}>", "exec"), ns)
            phase_s[label] = round(time.perf_counter() - current["t0"], 2)
            if idx == FLAG_CELL and args.mode != "infer":
                ns["I_want_to_train"], ns["I_want_to_see_the_best"] = True, False
                print("[local] flags: I_want_to_train=True, I_want_to_see_the_best=False")
            if idx == GRAPH_DEF_CELL:
                ns["make_graph"] = blocked_make_graph_for(ns) if args.graph == "blocked" else with_gc(ns["make_graph"])
                if args.mode == "train":
                    ns["make_graph"] = record_graph(ns["make_graph"])
                print(f"[local] make_graph -> {args.graph} version (+ gc.collect after each build)")
            if idx == TEST_DEF_CELL and args.mode == "infer":
                ns["test"] = recording_test(ns, rec_tests)
            if idx == 188 and args.mode == "train-timing":
                ns["train"], ns["test"] = timing_wrappers(ns, args.steps, args.eval_steps, timing)
            if idx == TRAIN_DEF_CELL and args.mode == "train":
                hooks.install()
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
            if args.mode != "infer" and idx >= TRAIN_LAST_CELL:
                break
            if args.mode == "infer" and idx == 182:
                print(f"[local] RSS after inference: {process_rss_gb():.1f} GB")
    except StopTiming:
        phase_s[current["label"]] = round(time.perf_counter() - current["t0"], 2)
        print("[local] stopped at the start of epoch 2 (timed subset of epoch 1 done)")
    except StopTraining:
        phase_s[current["label"]] = round(time.perf_counter() - current["t0"], 2)
        print(f"[local] smoke run stopped after {args.max_epochs} epoch(s)")

    meta = {"wall_s_total": round(time.perf_counter() - t_start, 1), "cell_seconds": phase_s,
            "run_dir": str(run_dir), "rss_gb_end": process_rss_gb(), "ram_peak_gb": peak_rss_gb(),
            **gpu_peak()}
    if args.mode == "infer":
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
