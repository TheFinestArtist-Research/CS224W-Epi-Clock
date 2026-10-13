"""Run the Li et al. graphage-seq training script (time it, or train it in full).

Runs the local working copy ``Data/external/code/graphage-seq_local/
graphagewithseq_no_cnn_local.py`` (written by ``make_local_copies.py``):
everything before the final ``cross_validation_training(...)`` call is
executed unchanged (CpG annotation, data loading and split, model, and the
authors' own shape checks), then the final call is executed as written, with
these runtime hooks (see ``local_patches.py``):

* ``os.listdir`` returns the study order of the authors' run on Spartan
  (recovered by ``recover_file_orders.py``), so the split, fold 2 and the graph
  match their run. We check this: the test rows must come out in the same order
  as the sample IDs in their released prediction files.
* ``make_graph`` is the row-blocked version (same edges, less RAM), followed by
  ``gc.collect()``; every ``torch.load`` uses ``weights_only=True``.
* Checkpoints go to ``<run dir>/checkpoint`` (outside Drive).

Modes:
  train-timing  ``train_hierarchical`` runs only the first ``--steps`` samples of
                epoch 1 and ``test_hierarchical`` only the first ``--eval-steps``
                samples; the run stops at the start of epoch 2.
  train         The authors' full run, unchanged: fold 2, 150 epochs, Adam
                (lr 8e-5, weight decay 6e-4), ReduceLROnPlateau on the validation
                MAE (factor 0.4, patience 4, min_lr 1e-11), MSE loss, batch size 1.
                The authors' code already writes, every epoch,
                ``cv_fold2_checkpoint.pth`` (model, optimizer, scheduler, epoch,
                history, deg: the resume point), ``cv_fold2_best_model.pth``
                (their rule: validation MAE improves AND test MAE < 5.5),
                ``cv_fold2_best_test_model.pth`` (lowest test MAE; their released
                predictions come from this file) and ``cv_fold2_all_metrics.csv``.
                It resumes by itself when ``cv_fold2_checkpoint.pth`` exists.
                Runner-level additions: ``ours_best_val.pth`` (lowest validation
                MAE only), a per-epoch CSV in results/third_party/graphage_seq/
                (train loss, val MAE, test MAE, lr, epoch time, peak RAM/GPU), a
                summary JSON (both selection rules, peak RAM/GPU, wall time), and
                ``--max-epochs/--max-steps/--max-eval`` for a short smoke run whose
                outputs stay in the run folder.
  infer         Per-sample predictions of a finished ``train`` run's checkpoints
                (the authors' best-model, best-test-model and last-epoch files, and
                our ``ours_best_val.pth``) on the fold-2 validation rows and the 756
                test rows. The authors' code runs as in ``train`` (same split, graph,
                loaders, degree histogram and model) in a fresh run folder, so it
                does not resume; in epoch 1, ``train_hierarchical`` does nothing and
                each ``test_hierarchical`` call (validation, then test) evaluates
                every checkpoint with the authors' function, then the run stops. The
                checkpoints are only read. Output:
                results/third_party/graphage_seq/retrain_predictions_spartan<tag>.csv.gz
                and retrain_infer_spartan<tag>.json (MAE per checkpoint next to the
                training log's value for that epoch).
  --tag         names a further run (e.g. ``_r2`` for a second training run): run folder
                ``graphage_seq_<mode>_spartan<tag>`` and output files ``..._spartan<tag>...``,
                so the first run's files are kept.
  --source      which copy of the authors' script runs: ``graphage-seq`` (default; the repo
                we first ran, yaoli2022/graphage-seq) or ``seq-graph-aging`` (the authors'
                MIT-licensed repo, a cleaned-up copy; its final call sits under
                ``if __name__ == '__main__':`` and is run dedented). The MIT copy is for
                ``--mode infer`` only: it saves one shared list as the train/val/test history
                (our training hooks read it), and without the original module-level shape
                checks the same seed gives other initial weights. For example,
                ``--mode infer --source seq-graph-aging --tag _mitcode --from-run <first run>``
                evaluates the first run's checkpoints with the MIT code.

Run from the repo root:
    C:/venvs/cs224w/Scripts/python.exe third_party/run_graphage_seq.py --mode train-timing
    C:/venvs/cs224w/Scripts/python.exe third_party/run_graphage_seq.py --mode train
    C:/venvs/cs224w/Scripts/python.exe third_party/run_graphage_seq.py --mode train --resume
    C:/venvs/cs224w/Scripts/python.exe third_party/run_graphage_seq.py --mode infer
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
import time
from pathlib import Path

AGENT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AGENT_DIR / "src"))
sys.path.insert(0, str(AGENT_DIR / "third_party"))
from config import EXTERNAL_DIR, RESULTS_DIR  # noqa: E402
from local_patches import (DEFAULT_RUNS_ROOT, atomic_save, blocked_make_graph_for,  # noqa: E402
                           edge_digest, force_weights_only, free_ram_gb, inline_show, listdir_order,
                           peak_rss_gb, process_rss_gb, wait_for_ram, with_gc)
from run_graphage import Tee, cuda_sync, gpu_peak  # noqa: E402

COPIES = {name: EXTERNAL_DIR / "code" / f"{name}_local" / "graphagewithseq_no_cnn_local.py"
          for name in ("graphage-seq", "seq-graph-aging")}        # written by make_local_copies.py
SEQ_REPO = EXTERNAL_DIR / "code" / "graphage-seq"
ALL_ORGANS = EXTERNAL_DIR / "kaggle_all_organs4" / "all_organs"
ORDER_FILE = RESULTS_DIR / "third_party" / "file_orders" / "spartan_graphage_seq.txt"
OUT_DIR = RESULTS_DIR / "third_party" / "graphage_seq"
FINAL_CALL = re.compile(r"^[ \t]*cross_validation_training\(", re.M)    # the call, not the def
FOLD = 2


class StopTiming(Exception):
    """Raised to stop the training run after the timed part of epoch 1."""


class StopTraining(Exception):
    """Raised to end a smoke run after ``--max-epochs`` epochs (after the epoch's checkpoint)."""


class StopInfer(Exception):
    """Raised after every checkpoint has been evaluated on the test rows."""


# infer: checkpoint files of a train run, and where the epoch of each is found
INFER_CHECKPOINTS = {
    "authors_rule": ("cv_fold2_best_model.pth", "their_rule_best_model"),
    "ours_best_val": ("ours_best_val.pth", "val_only_best"),
    "lowest_test": ("cv_fold2_best_test_model.pth", "their_best_test_model"),
    "last": ("cv_fold2_checkpoint.pth", "last_epoch"),
}


def infer_wrappers(ns: dict, ckpt_dir: Path, rec: dict):
    """No-op training step; each evaluation runs every checkpoint, then the run stops after the test rows."""
    import torch
    orig_test = ns["test_hierarchical"]

    def train_hierarchical(train_loader, model, optimizer, criterion, epoch, show_plot=True):
        return 0.0, 0.0, 0.0, 0.0

    def test_hierarchical(loader, model, criterion, epoch=None, show_plot=True):
        split = "val" if "val" not in rec else "test"
        rec[split] = {}
        for name, (fname, _) in INFER_CHECKPOINTS.items():
            state = torch.load(ckpt_dir / fname, map_location=ns["device"])
            if "model_state_dict" in state:            # the authors' per-epoch checkpoint
                state = state["model_state_dict"]
            model.load_state_dict(state)
            print(f"[local] infer {split}: {name} ({fname})")
            mae, _, _, truths, preds, _ = orig_test(loader, model, criterion, epoch, False)
            rec[split][name] = {"mae": float(mae), "truths": truths, "preds": preds}
        if split == "test":
            raise StopInfer
        return rec[split]["last"]["mae"], 0.0, 0.0, None, None, None

    return train_hierarchical, test_hierarchical


def released_test_ids() -> list[str]:
    """Test sample IDs in the order of the authors' released prediction file."""
    import pandas as pd
    text = subprocess.run(["git", "-C", str(SEQ_REPO), "show", "7dd72fe:baselines/altumage_predictions.csv"],
                          check=True, capture_output=True).stdout.decode()
    return list(pd.read_csv(io.StringIO(text), index_col=0).index)


def timing_wrappers(ns: dict, n_steps: int, n_eval: int, rec: dict):
    """Wrap train_hierarchical/test_hierarchical to time a subset of epoch 1, then stop."""
    import torch
    orig_train, orig_test = ns["train_hierarchical"], ns["test_hierarchical"]
    DataLoader = ns["DataLoader"]

    def train_hierarchical(train_loader, model, optimizer, criterion, epoch, show_plot=True):
        if rec.get("train_calls", 0) >= 1:
            raise StopTiming
        rec["train_calls"] = 1
        rec["n_train_full"] = len(train_loader.dataset)
        loader = DataLoader(train_loader.dataset[:n_steps], batch_size=1)
        stamps, real_step = [], optimizer.step

        def step(*a, **k):
            out = real_step(*a, **k)
            cuda_sync()
            stamps.append(time.perf_counter())
            return out
        optimizer.step = step
        torch.cuda.reset_peak_memory_stats()
        cuda_sync()
        t0 = time.perf_counter()
        out = orig_train(loader, model, optimizer, criterion, epoch, show_plot)
        rec["train_wall_s"] = time.perf_counter() - t0
        optimizer.step = real_step
        gaps = sorted(b - a for a, b in zip(stamps[20:], stamps[21:]))
        rec["train_steps"] = len(stamps)
        rec["train_first_step_s"] = stamps[0] - t0 if stamps else None
        rec["train_step_median_s"] = gaps[len(gaps) // 2] if gaps else None
        rec["train_step_mean_s"] = (stamps[-1] - stamps[20]) / (len(stamps) - 21) if len(stamps) > 40 else None
        rec["train_loss_subset"] = float(out[0])
        rec["gpu_peak_allocated_gb_train"] = torch.cuda.max_memory_allocated() / 1e9
        rec["gpu_peak_reserved_gb_train"] = torch.cuda.max_memory_reserved() / 1e9
        return out

    def test_hierarchical(loader, model, criterion, epoch=None, show_plot=True):
        small = DataLoader(loader.dataset[:n_eval], batch_size=1)
        cuda_sync()
        t0 = time.perf_counter()
        out = orig_test(small, model, criterion, epoch, show_plot)
        dt = time.perf_counter() - t0
        rec.setdefault("evals", []).append({"n_full": len(loader.dataset), "n_timed": len(small.dataset),
                                            "wall_s": dt, "per_sample_s": dt / max(len(small.dataset), 1)})
        return out

    return train_hierarchical, test_hierarchical


class SeqTrainHooks:
    """Runner-level additions around the authors' unchanged loop (see module docstring)."""

    def __init__(self, ns: dict, args, ckpt_dir: Path, log_csv: Path):
        import torch
        self.ns, self.args, self.ckpt_dir, self.log_csv = ns, args, ckpt_dir, log_csv
        self.real_save = torch.save
        self.t_epoch = None
        self.extra: dict[int, dict] = {}       # epoch -> time / RAM / GPU
        if log_csv.exists():                   # keep timings of epochs before a resume
            import pandas as pd
            for row in pd.read_csv(log_csv).to_dict("records"):
                self.extra[int(row["epoch"])] = {k: row.get(k) for k in ("epoch_s", "ram_peak_gb",
                                                                         "gpu_peak_allocated_gb")}
        self.history: dict = {}
        self.optimizer = None

    def install(self):
        ns, hooks, args = self.ns, self, self.args
        orig_train, orig_test, orig_save = ns["train_hierarchical"], ns["test_hierarchical"], ns["save_cv_checkpoint"]
        DataLoader = ns["DataLoader"]

        def train_hierarchical(train_loader, model, optimizer, criterion, epoch, show_plot=True):
            hooks.optimizer = optimizer
            loader = train_loader
            if args.max_steps:
                loader = DataLoader(train_loader.dataset[:args.max_steps], batch_size=1)
            hooks.t_epoch = time.perf_counter()
            return orig_train(loader, model, optimizer, criterion, epoch, show_plot)

        def test_hierarchical(loader, model, criterion, epoch=None, show_plot=True):
            if args.max_eval:
                loader = DataLoader(loader.dataset[:args.max_eval], batch_size=1)
            return orig_test(loader, model, criterion, epoch, show_plot)

        def save_cv_checkpoint(path, model, optimizer, scheduler, epoch, best_val_mae, best_test_mae, fold,
                               params, train_losses, val_maes, test_maes, deg):
            orig_save(path, model, optimizer, scheduler, epoch, best_val_mae, best_test_mae, fold, params,
                      train_losses, val_maes, test_maes, deg)
            if val_maes and val_maes[-1] < min(val_maes[:-1], default=float("inf")):
                atomic_save(model.state_dict(), hooks.ckpt_dir / "ours_best_val.pth", save=hooks.real_save)
            hooks.extra[int(epoch)] = {"epoch_s": time.perf_counter() - hooks.t_epoch,
                                       "ram_peak_gb": peak_rss_gb(),
                                       "gpu_peak_allocated_gb": gpu_peak().get("gpu_peak_allocated_gb")}
            hooks.history = {"train_loss": list(train_losses), "val_mae": list(val_maes),
                             "test_mae": list(test_maes), "lr": float(optimizer.param_groups[0]["lr"])}
            hooks.write_csv()
            if args.max_epochs and epoch >= args.max_epochs:
                raise StopTraining

        ns["train_hierarchical"], ns["test_hierarchical"] = train_hierarchical, test_hierarchical
        ns["save_cv_checkpoint"] = save_cv_checkpoint

    def write_csv(self):
        """Our per-epoch CSV, plus a copy of the authors' own metrics CSV next to it."""
        import pandas as pd
        h = self.history
        n = len(h["val_mae"])
        df = pd.DataFrame({"epoch": range(1, n + 1), "train_loss": h["train_loss"], "val_mae": h["val_mae"],
                           "test_mae": h["test_mae"]})
        for k in ("epoch_s", "ram_peak_gb", "gpu_peak_allocated_gb"):
            df[k] = [self.extra.get(e, {}).get(k) for e in df.epoch]
        df.to_csv(self.log_csv, index=False)
        theirs = self.ckpt_dir / f"cv_fold{FOLD}_all_metrics.csv"
        if theirs.exists():   # includes lr and train/val/test MSE and R2
            shutil.copyfile(theirs, self.log_csv.with_name(self.log_csv.stem + "_authors_metrics.csv"))

    def summary(self) -> dict:
        import numpy as np
        h = self.history
        if not h:
            return {"epochs_completed": 0}
        val, tst = np.array(h["val_mae"]), np.array(h["test_mae"])

        def pick(i):
            return {"epoch": int(i + 1), "val_mae": float(val[i]), "test_mae": float(tst[i])}
        best, their = float("inf"), None
        for i in range(len(val)):          # the authors' rule, replayed on the logged values
            if val[i] < best and tst[i] < 5.5:
                best, their = val[i], i
        return {"epochs_completed": int(len(val)),
                "their_rule_best_model": pick(their) if their is not None else None,
                "val_only_best": pick(int(np.argmin(val))),
                "their_best_test_model": pick(int(np.argmin(tst))),
                "last_epoch": pick(len(val) - 1)}


def write_infer(ns: dict, infer: dict, train_run: Path, meta: dict, tag: str = "") -> None:
    """Save the per-sample predictions of ``--mode infer`` and check them against the training log."""
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import KFold

    train_combined, test_combined = ns["train_combined"], ns["test_combined"]
    val_index = list(KFold(n_splits=5, shuffle=True, random_state=42).split(train_combined))[FOLD][1]
    rows = {"val": train_combined.iloc[val_index], "test": test_combined}   # loader order = row order

    # epoch of each checkpoint: the rules of SeqTrainHooks.summary on the run's own per-epoch log
    log = pd.read_csv(train_run / "checkpoint" / f"cv_fold{FOLD}_all_metrics.csv")
    eligible = log[log.test_mae < 5.5]
    idx = {"authors_rule": eligible.val_mae.idxmin(), "ours_best_val": log.val_mae.idxmin(),
           "lowest_test": log.test_mae.idxmin(), "last": log.index[-1]}

    preds, checks = [], {}
    for name in INFER_CHECKPOINTS:
        r = log.loc[idx[name]]
        checks[name] = {"epoch": int(r.epoch)}
        for split, d in rows.items():
            got = infer[split][name]
            if len(got["truths"]) != len(d) or not np.allclose(got["truths"], d.age.to_numpy(), atol=1e-4):
                raise RuntimeError(f"{split} rows do not match the loader order")
            preds.append(pd.DataFrame({"split": split, "SampleID": d.index.astype(str), "age": d.age.to_numpy(),
                                       "checkpoint": name, "epoch": int(r.epoch), "pred": got["preds"]}))
            checks[name].update({f"{split}_mae": got["mae"], f"{split}_mae_log": float(r[f"{split}_mae"]),
                                 f"{split}_abs_diff": abs(got["mae"] - float(r[f"{split}_mae"]))})
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.concat(preds, ignore_index=True).to_csv(OUT_DIR / f"retrain_predictions_spartan{tag}.csv.gz", index=False)
    out = {"train_run": str(train_run), "n_val": len(rows["val"]), "n_test": len(rows["test"]),
           "checkpoints": checks, **meta}
    (OUT_DIR / f"retrain_infer_spartan{tag}.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(checks, indent=2, default=float))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["train-timing", "train", "infer"], default="train-timing")
    ap.add_argument("--from-run", type=Path, default=None,
                    help=f"infer: the train run folder (default {DEFAULT_RUNS_ROOT}/graphage_seq_train_spartan<tag>)")
    ap.add_argument("--tag", default="", help="suffix of the run folder and output files of a further run, e.g. _r2")
    ap.add_argument("--steps", type=int, default=200, help="train-timing: train steps timed")
    ap.add_argument("--eval-steps", type=int, default=100, help="train-timing: eval samples timed")
    ap.add_argument("--resume", action="store_true",
                    help="train: continue from <run dir>/checkpoint/cv_fold2_checkpoint.pth (the authors' resume)")
    ap.add_argument("--max-epochs", type=int, default=None, help="train smoke run: stop after this many epochs")
    ap.add_argument("--max-steps", type=int, default=None, help="train smoke run: train samples per epoch")
    ap.add_argument("--max-eval", type=int, default=None, help="train smoke run: val/test samples per epoch")
    ap.add_argument("--need-ram", type=float, default=None,
                    help="GB free before each graph build (default: 7 for blocked, 20 for original)")
    ap.add_argument("--graph", choices=["blocked", "original"], default="blocked")
    ap.add_argument("--run-dir", type=Path, default=None, help=f"default under {DEFAULT_RUNS_ROOT}")
    ap.add_argument("--source", choices=sorted(COPIES), default="graphage-seq",
                    help="which copy of the authors' script runs (see the module docstring)")
    args = ap.parse_args()
    if args.need_ram is None:  # blocked graph: ~5 GB extra (3.3 GB correlation matrix + blocks)
        args.need_ram = 7.0 if args.graph == "blocked" else 20.0
    if args.source == "seq-graph-aging" and args.mode != "infer":
        # In that copy `train_losses = val_maes = test_maes = []` makes one shared list, which our training hooks
        # read, and the removed module-level shape checks shift the random stream before the model is built.
        raise SystemExit("--source seq-graph-aging is for --mode infer only (see third_party/README.md)")
    smoke = args.mode == "train" and any(v is not None for v in (args.max_epochs, args.max_steps, args.max_eval))
    sub = {"train-timing": "train_timing", "infer": "infer"}.get(args.mode, "smoke" if smoke else "train")

    run_dir = args.run_dir or DEFAULT_RUNS_ROOT / f"graphage_seq_{sub}_spartan{args.tag}"
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = run_dir / "checkpoint"
    ckpt_dir.mkdir(exist_ok=True)
    last = ckpt_dir / f"cv_fold{FOLD}_checkpoint.pth"
    if args.mode == "train" and last.exists() and not args.resume:
        raise SystemExit(f"{last} exists: the authors' code would resume from it. "
                         "Pass --resume, or choose a new --run-dir.")
    if args.mode == "infer":
        if last.exists():
            raise SystemExit(f"{last} exists: the authors' code would resume from it; use a fresh --run-dir.")
        from_ckpt = (args.from_run or DEFAULT_RUNS_ROOT / f"graphage_seq_train_spartan{args.tag}") / "checkpoint"
        missing = [f for f, _ in INFER_CHECKPOINTS.values() if not (from_ckpt / f).exists()]
        if missing:
            raise SystemExit(f"missing in {from_ckpt}: {missing}")
    os.chdir(run_dir)
    os.environ["GRAPHAGE_SEQ_CHECKPOINT_DIR"] = str(ckpt_dir)
    sys.stdout = Tee(run_dir / "log.txt", "a" if args.resume else "w")
    os.environ["MPLBACKEND"] = "Agg"
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.show = inline_show(run_dir / "figures")
    force_weights_only()
    import torch

    copy = COPIES[args.source]
    text = copy.read_text(encoding="utf-8")
    cut = list(FINAL_CALL.finditer(text))[-1].start()
    prefix, final_call = text[:cut], textwrap.dedent(text[cut:])
    order = [line.strip() for line in ORDER_FILE.read_text().splitlines() if line.strip()]
    print(f"[local] mode={args.mode} source={args.source} free RAM at start: {free_ram_gb():.1f} GB; "
          f"run_dir={run_dir}")

    ns: dict = {"__name__": "__main__"}
    timing: dict = {}
    graph_info: dict = {}
    t_start = time.perf_counter()
    with listdir_order(ALL_ORGANS, order):
        exec(compile(prefix, "<graphagewithseq_no_cnn_local.py>", "exec"), ns)
    t_prefix = time.perf_counter() - t_start

    # Check that the recovered order reproduces the authors' split exactly.
    test_ids = list(map(str, ns["test_combined"].index))
    checks = {"n_train_combined": len(ns["train_combined"]), "n_test": len(test_ids),
              "test_order_matches_released_predictions": test_ids == released_test_ids()}
    print(f"[local] split checks: {checks}")

    from search_graphage_order import FINGERPRINT
    make_graph = blocked_make_graph_for(ns) if args.graph == "blocked" else with_gc(ns["make_graph"])

    def recorded_make_graph(*a, **k):
        ei, ea = make_graph(*a, **k)
        graph_info.update(edge_digest(ei.numpy(), ea.numpy(), FINGERPRINT))
        return ei, ea
    ns["make_graph"] = recorded_make_graph

    infer: dict = {}
    if args.mode == "train-timing":
        ns["train_hierarchical"], ns["test_hierarchical"] = timing_wrappers(ns, args.steps, args.eval_steps, timing)
    elif args.mode == "infer":
        ns["train_hierarchical"], ns["test_hierarchical"] = infer_wrappers(ns, from_ckpt, infer)
    else:
        out_dir = run_dir if smoke else OUT_DIR
        out_dir.mkdir(parents=True, exist_ok=True)
        hooks = SeqTrainHooks(ns, args, ckpt_dir, out_dir / f"train_log_spartan{args.tag}.csv")
        hooks.install()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    wait_for_ram(args.need_ram)
    t_call = time.perf_counter()
    try:
        exec(compile(final_call, "<graphagewithseq_no_cnn_local.py: final call>", "exec"), ns)
    except StopTiming:
        print("[local] stopped at the start of epoch 2 (timed subset of epoch 1 done)")
    except StopTraining:
        print(f"[local] smoke run stopped after epoch {args.max_epochs}")
    except StopInfer:
        print("[local] infer: every checkpoint evaluated on the validation and test rows")
    t_call = time.perf_counter() - t_call

    meta = {"split_checks": checks, "graph": graph_info, "script_prefix_s": round(t_prefix, 1),
            "wall_s_total": round(time.perf_counter() - t_start, 1),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "rss_gb_end": process_rss_gb(), "ram_peak_gb": peak_rss_gb(), **gpu_peak(),
            "run_dir": str(run_dir), "graph_impl": args.graph, "source": args.source, "copy": str(copy)}
    if args.mode == "train":
        summary = {"smoke": smoke, "resume": args.resume, "max_epochs": args.max_epochs,
                   "max_steps": args.max_steps, "max_eval": args.max_eval, "selection": hooks.summary(),
                   "checkpoints": sorted(p.name for p in ckpt_dir.glob("*.pth")), **meta}
        (out_dir / f"train_spartan{args.tag}.json").write_text(json.dumps(summary, indent=2, default=float))
        print(json.dumps(summary, indent=2, default=float))
        return
    if args.mode == "infer":
        write_infer(ns, infer, from_ckpt.parent, meta, args.tag)
        return
    n_train = timing.get("n_train_full", 0)
    evals = timing.get("evals", [])
    n_eval = sum(v["n_full"] for v in evals)
    per_eval = sum(v["per_sample_s"] for v in evals) / max(len(evals), 1)
    step = timing.get("train_step_mean_s") or 0
    epoch_s = n_train * step + n_eval * per_eval
    timed = timing.get("train_wall_s", 0) + sum(v["wall_s"] for v in evals)
    timing.update({
        "epoch_estimate_s": epoch_s, "num_epochs": ns["NUM_EPOCHS"],
        "full_training_estimate_h": ns["NUM_EPOCHS"] * epoch_s / 3600,
        "setup_s_graph_loaders_deg_model": round(t_call - timed, 1), **meta,
    })
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"train_timing_spartan{args.tag}_{args.graph}.json").write_text(json.dumps(timing, indent=2, default=float))
    print(json.dumps(timing, indent=2, default=float))


if __name__ == "__main__":
    main()
