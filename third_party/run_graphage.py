"""Run the local GraphAge working copy cell by cell, like Jupyter does.

The working copy (``Data/external/code/GraphAge_local/graphage_local.py``,
written by ``make_local_copies.py``) keeps the notebook's cells and their
numbers. This runner executes the kept code cells in order in one namespace
and adds only runtime hooks (see ``local_patches.py``): the ``os.listdir``
order while cell 73 loads the study files, the row-blocked ``make_graph``,
``plt.show`` saving figures, and RAM checks before the graph builds.

Modes:
  infer         The notebook's own flags (cell 6): load the released checkpoint
                ``best_model_fold_2_thre_0.7 cur best 3.pth`` (cell 161/163),
                rebuild loaders (166), evaluate on the 756-sample test set (168),
                predict (181) and print MedAE (182). We then save predictions,
                metrics, the edge count and a graph fingerprint.
  train-timing  Flags I_want_to_train=True, I_want_to_see_the_best=False, then
                the original ``cross_validation_training`` (cells 187-190).
                ``train`` runs only the first ``--steps`` samples of epoch 1 and
                ``test`` only the first ``--eval-steps`` samples; the run stops
                at the start of epoch 2. Used to time the training.

Run from the repo root, for example:
    C:/venvs/cs224w/Scripts/python.exe third_party/run_graphage.py --mode infer --order windows
    C:/venvs/cs224w/Scripts/python.exe third_party/run_graphage.py --mode train-timing --order windows
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

AGENT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AGENT_DIR / "src"))
sys.path.insert(0, str(AGENT_DIR / "third_party"))
from config import EXTERNAL_DIR, RESULTS_DIR  # noqa: E402
from local_patches import (blocked_make_graph_for, free_ram_gb, inline_show,  # noqa: E402
                           listdir_order, process_rss_gb, wait_for_ram)

COPY = EXTERNAL_DIR / "code" / "GraphAge_local" / "graphage_local.py"
ALL_ORGANS = EXTERNAL_DIR / "kaggle_all_organs4" / "all_organs"
ORDER_DIR = RESULTS_DIR / "third_party" / "file_orders"
OUT_DIR = RESULTS_DIR / "third_party" / "graphage"

# Reported by the notebook (cell 163, 166, 168, 182 outputs) and stored in the checkpoint.
REPORTED = {"test_mae": 3.2073516979044867, "val_mae": 3.2819053652617387,
            "test_medae": 2.086862564086914, "n_edges": 4558878,
            "ckpt_avg_deg_lin": 10126.249023, "ckpt_avg_deg_log": 8.913267}
DATA_CELL = 73          # loads the study files with os.listdir
GRAPH_DEF_CELL = 55     # defines make_graph
FLAG_CELL = 6           # the "YOU HAVE TO CHOOSE" flags
GRAPH_BUILD_CELLS = {163, 166, 190}
TRAIN_SKIP = {166, 168, 169, 181, 182}   # inference-only cells, skipped when timing training
TRAIN_LAST_CELL = 190


class StopTiming(Exception):
    """Raised to stop the training run after the timed part of epoch 1."""


class Tee:
    """Write to the console and to a log file."""

    def __init__(self, path: Path):
        self.file = open(path, "w", encoding="utf-8", buffering=1)  # line-buffered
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


def load_order(name: str) -> list[str] | None:
    """File order: 'windows' (this machine's os.listdir), 'spartan', or a path to a list."""
    if name == "windows":
        return None
    path = ORDER_DIR / "spartan_graphage_seq.txt" if name == "spartan" else Path(name)
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def cuda_sync():
    """Wait for queued GPU work so wall-clock timings are honest."""
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()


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


def recording_test(ns: dict, rec: list):
    """Wrap the notebook's test() to keep each returned loss (no other change)."""
    orig = ns["test"]

    def test(loader, model, criterion, gender=None, epoch=None):
        out = orig(loader, model, criterion, gender, epoch)
        rec.append({"n": len(loader.dataset), "mae": float(out[0])})
        return out
    return test


def graph_fingerprint(ns: dict) -> dict:
    """Edge count and the PNA degree buffers our graph would store in a checkpoint."""
    import torch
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
    ap.add_argument("--mode", choices=["infer", "train-timing"], default="infer")
    ap.add_argument("--order", default="windows", help="windows | spartan | path to a file list")
    ap.add_argument("--graph", choices=["blocked", "original"], default="blocked",
                    help="blocked = same edges with less RAM; original needs ~20 GB free")
    ap.add_argument("--steps", type=int, default=200, help="train steps timed (train-timing)")
    ap.add_argument("--eval-steps", type=int, default=100, help="eval samples timed (train-timing)")
    ap.add_argument("--need-ram", type=float, default=None,
                    help="GB free before each graph build (default: 7 for blocked, 20 for original)")
    ap.add_argument("--run-dir", type=Path, default=None, help="working dir for files the notebook writes")
    args = ap.parse_args()
    if args.need_ram is None:  # blocked graph: ~5 GB extra (3.3 GB correlation matrix + blocks)
        args.need_ram = 7.0 if args.graph == "blocked" else 20.0
    args.order_tag = Path(args.order).stem if args.order not in ("windows", "spartan") else args.order

    run_dir = args.run_dir or Path(tempfile.gettempdir()) / "cs224w_third_party" / f"graphage_{args.mode}_{args.order_tag}"
    run_dir.mkdir(parents=True, exist_ok=True)
    order = load_order(args.order)  # read before chdir: the path may be relative
    os.chdir(run_dir)  # the notebook writes ytest.npy, edge_index.npy, checkpoints, ... to its cwd
    sys.stdout = Tee(run_dir / "log.txt")
    os.environ["MPLBACKEND"] = "Agg"
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.show = inline_show(run_dir / "figures")

    cells = read_cells(COPY)
    ns: dict = {"__name__": "__main__"}
    rec_tests: list = []
    timing: dict = {}
    phase_s: dict = {}
    t_start = time.perf_counter()
    print(f"[local] mode={args.mode} order={args.order} graph={args.graph} run_dir={run_dir}")
    print(f"[local] free RAM at start: {free_ram_gb():.1f} GB")

    current = {"label": None, "t0": time.perf_counter()}
    try:
        for label, code in cells:
            if label.startswith("markdown") or "DROPPED" in label:
                continue
            idx = int(label.split()[1]) if label.startswith("cell") else -1
            if args.mode == "train-timing" and idx in TRAIN_SKIP:
                print(f"[local] skip cell {idx} (inference only)")
                continue
            if idx in GRAPH_BUILD_CELLS:
                wait_for_ram(args.need_ram)
            ctx = listdir_order(ALL_ORGANS, order) if idx == DATA_CELL else contextlib.nullcontext()
            current.update(label=label, t0=time.perf_counter())
            with ctx:
                exec(compile(code, f"<GraphAge {label}>", "exec"), ns)
            phase_s[label] = round(time.perf_counter() - current["t0"], 2)
            if idx == FLAG_CELL and args.mode == "train-timing":
                ns["I_want_to_train"], ns["I_want_to_see_the_best"] = True, False
                print("[local] flags: I_want_to_train=True, I_want_to_see_the_best=False")
            if idx == GRAPH_DEF_CELL and args.graph == "blocked":
                ns["make_graph"] = blocked_make_graph_for(ns)
                print("[local] make_graph -> row-blocked version (same edges)")
            if idx == 125:  # test() defined
                if args.mode == "infer":
                    ns["test"] = recording_test(ns, rec_tests)
            if idx == 188 and args.mode == "train-timing":
                ns["train"], ns["test"] = timing_wrappers(ns, args.steps, args.eval_steps, timing)
            if args.mode == "train-timing" and idx >= TRAIN_LAST_CELL:
                break
            if args.mode == "infer" and idx == 182:
                print(f"[local] RSS after inference: {process_rss_gb():.1f} GB")
    except StopTiming:
        phase_s[current["label"]] = round(time.perf_counter() - current["t0"], 2)
        print("[local] stopped at the start of epoch 2 (timed subset of epoch 1 done)")

    meta = {"wall_s_total": round(time.perf_counter() - t_start, 1), "cell_seconds": phase_s,
            "run_dir": str(run_dir), "rss_gb_end": process_rss_gb()}
    if args.mode == "infer":
        summary = save_inference(ns, args, rec_tests, meta)
        print(json.dumps({k: summary[k] for k in ("test", "val_mae_cell163", "graph")}, indent=2, default=float))
    else:
        import torch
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
