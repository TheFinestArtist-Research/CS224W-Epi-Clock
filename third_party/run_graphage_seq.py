"""Start (and stop) the Li et al. graphage-seq training run to time it.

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
* ``make_graph`` is the row-blocked version (same edges, less RAM).
* ``train_hierarchical`` runs only the first ``--steps`` samples of epoch 1 and
  ``test_hierarchical`` only the first ``--eval-steps`` samples; the run stops
  at the start of epoch 2. Checkpoints go to ``--run-dir`` (outside Drive).

Run from the repo root:
    C:/venvs/cs224w/Scripts/python.exe third_party/run_graphage_seq.py
"""

from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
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
from run_graphage import Tee, cuda_sync  # noqa: E402

COPY = EXTERNAL_DIR / "code" / "graphage-seq_local" / "graphagewithseq_no_cnn_local.py"
SEQ_REPO = EXTERNAL_DIR / "code" / "graphage-seq"
ALL_ORGANS = EXTERNAL_DIR / "kaggle_all_organs4" / "all_organs"
ORDER_FILE = RESULTS_DIR / "third_party" / "file_orders" / "spartan_graphage_seq.txt"
OUT_DIR = RESULTS_DIR / "third_party" / "graphage_seq"
FINAL_CALL = "\ncross_validation_training(\n"


class StopTiming(Exception):
    """Raised to stop the training run after the timed part of epoch 1."""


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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--eval-steps", type=int, default=100)
    ap.add_argument("--need-ram", type=float, default=None,
                    help="GB free before each graph build (default: 7 for blocked, 20 for original)")
    ap.add_argument("--graph", choices=["blocked", "original"], default="blocked")
    ap.add_argument("--run-dir", type=Path, default=None)
    args = ap.parse_args()
    if args.need_ram is None:  # blocked graph: ~5 GB extra (3.3 GB correlation matrix + blocks)
        args.need_ram = 7.0 if args.graph == "blocked" else 20.0

    run_dir = args.run_dir or Path(tempfile.gettempdir()) / "cs224w_third_party" / "graphage_seq_train_timing"
    run_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(run_dir)
    os.environ["GRAPHAGE_SEQ_CHECKPOINT_DIR"] = str(run_dir / "checkpoint")
    sys.stdout = Tee(run_dir / "log.txt")
    os.environ["MPLBACKEND"] = "Agg"
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.show = inline_show(run_dir / "figures")

    text = COPY.read_text(encoding="utf-8")
    cut = text.rfind(FINAL_CALL)
    prefix, final_call = text[:cut], text[cut:]
    order = [line.strip() for line in ORDER_FILE.read_text().splitlines() if line.strip()]
    print(f"[local] free RAM at start: {free_ram_gb():.1f} GB; run_dir={run_dir}")

    ns: dict = {"__name__": "__main__"}
    timing: dict = {}
    t_start = time.perf_counter()
    with listdir_order(ALL_ORGANS, order):
        exec(compile(prefix, "<graphagewithseq_no_cnn_local.py>", "exec"), ns)
    t_prefix = time.perf_counter() - t_start

    # Check that the recovered order reproduces the authors' split exactly.
    test_ids = list(map(str, ns["test_combined"].index))
    checks = {"n_train_combined": len(ns["train_combined"]), "n_test": len(test_ids),
              "test_order_matches_released_predictions": test_ids == released_test_ids()}
    print(f"[local] split checks: {checks}")

    if args.graph == "blocked":
        ns["make_graph"] = blocked_make_graph_for(ns)
    ns["train_hierarchical"], ns["test_hierarchical"] = timing_wrappers(ns, args.steps, args.eval_steps, timing)
    wait_for_ram(args.need_ram)
    t_call = time.perf_counter()
    try:
        exec(compile(final_call, "<graphagewithseq_no_cnn_local.py: final call>", "exec"), ns)
    except StopTiming:
        print("[local] stopped at the start of epoch 2 (timed subset of epoch 1 done)")
    t_call = time.perf_counter() - t_call

    import torch
    n_train = timing.get("n_train_full", 0)
    evals = timing.get("evals", [])
    n_eval = sum(v["n_full"] for v in evals)
    per_eval = sum(v["per_sample_s"] for v in evals) / max(len(evals), 1)
    step = timing.get("train_step_mean_s") or 0
    epoch_s = n_train * step + n_eval * per_eval
    timed = timing.get("train_wall_s", 0) + sum(v["wall_s"] for v in evals)
    timing.update({
        "split_checks": checks, "epoch_estimate_s": epoch_s, "num_epochs": ns["NUM_EPOCHS"],
        "full_training_estimate_h": ns["NUM_EPOCHS"] * epoch_s / 3600,
        "setup_s_graph_loaders_deg_model": round(t_call - timed, 1),
        "script_prefix_s": round(t_prefix, 1), "wall_s_total": round(time.perf_counter() - t_start, 1),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "rss_gb_end": process_rss_gb(), "run_dir": str(run_dir), "graph_impl": args.graph,
    })
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"train_timing_spartan_{args.graph}.json").write_text(json.dumps(timing, indent=2, default=float))
    print(json.dumps(timing, indent=2, default=float))


if __name__ == "__main__":
    main()
