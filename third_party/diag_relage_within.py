"""Diagnostic, not a result: RelAge-GNN on the authors' within-study split, training R2 per epoch.

Why: the P4 run of LSO fold 0, real graph, hit the 10-epoch stall rule (training R2 <= 0 in
epochs 1-10). This run checks whether the released settings start to fit the training rows
(training R2 > 0) in our environment on the authors' own split, and in which epoch. How the
answer is used is fixed in reports/plan/protocol_p1.md section 8 (2026-10-16 entry) before
this run started.

What differs from ``run_relage.py --mode lso`` (everything else is the same code path):
  * cell 77's train/test split stays as released (no LSO split);
  * cell 189 stays as released: ``KFold`` with ``desired_fold=4`` (no StudyKFold, no group 2);
  * the authors' degree function on the real graphs of the inner-train rows stands in for
    ``deg/deg.pt``, as in P4.
Run with smoke settings, so all outputs stay in the run folder: ``--max-epochs 40`` (cap),
``--patience 1000`` (no early stop), ``--max-eval 100`` (validation and test scoring use only
their first 100 rows, to save time; those numbers are not used). The model, graphs, features,
loaders, optimizer and initial weights are the P4 ones.

Output: ``<run dir>/ws_train_r2.json`` and, if the environment variable ``DIAG_OUT`` names a
file, a copy there: per epoch the training MSE and R2 (the authors' printed R2 over the epoch's
training predictions), the first epoch with R2 > 0, and the row counts. No validation or test
numbers are written.

Usage (from Agent/):
    DIAG_OUT=results/third_party/relage_lso/diag_within_train_r2.json \\
    C:/venvs/cs224w/Scripts/python.exe -I third_party/diag_relage_within.py --lso-fold 0 --arm real \\
        --tag _ws --max-epochs 40 --patience 1000 --max-eval 100 --run-dir <scratch>/relage_ws_diag
(``--lso-fold`` is required by the runner's parser; the LSO split is not used.)
"""

from __future__ import annotations

import os

if __name__ == "__main__":
    os.environ.setdefault("TQDM_MININTERVAL", "30")
    os.environ["MPLBACKEND"] = "Agg"

import json
import re
import sys
from pathlib import Path

import numpy as np

AGENT_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(AGENT_DIR / "third_party"), str(AGENT_DIR / "src")]
import run_relage as rr  # noqa: E402

EPOCH_LINE = re.compile(r"^Epoch (\d+)/1000, Loss: ([-\d.eE+]+), MAE: [-\d.eE+]+, MSE: ([-\d.eE+]+), R2: ([-\d.eE+]+)")


def train_r2_from_log(text: str) -> dict[int, dict]:
    """Epoch -> training MSE and R2 from the authors' epoch lines (the last line per epoch counts)."""
    out = {}
    for line in text.splitlines():
        m = EPOCH_LINE.match(line.strip())
        if m:
            out[int(m.group(1))] = {"mse": float(m.group(3)), "r2": float(m.group(4))}
    return out


class WithinStudy(rr.RelAgeLso):
    """``RelAgeLso`` with the LSO-specific changes removed (see the module docstring)."""

    def after_data_cell(self):
        ns = self.ns
        ns["select"] = self._select                 # the authors' select, as the base class restores it
        tr, te = ns["train_combined"], ns["test_combined"]
        self.split_info = {"within_study": True, "n_loaded": len(self.load_order),
                           "n_train_combined": int(len(tr)), "n_test_combined": int(len(te))}
        print(f"[diag] within-study: cell {rr.DATA_CELL}'s split kept: {len(tr)} training rows, {len(te)} test rows")

    def install_training_patches(self):
        ns = self.ns
        if ns.get("desired_fold") != rr.AUTHORS_DESIRED_FOLD:
            raise RuntimeError(f"cell 189 should set desired_fold={rr.AUTHORS_DESIRED_FOLD}, "
                               f"found {ns.get('desired_fold')}")
        orig_maker = ns["data_loader_maker"]

        def data_loader_maker(X_, y_, *a, **k):
            loader = orig_maker(X_, y_, *a, **k)
            self.made.append({"ids": [str(i) for i in X_.index], "age": np.asarray(y_, dtype=float),
                              "loader": loader})
            return loader
        ns["data_loader_maker"] = data_loader_maker
        ns["load_degree_info_torch"] = self.degree_stand_in
        print("[diag] cell 189 as released (KFold, desired_fold 4); load_degree_info_torch -> the authors' "
              "degree function on the real graphs")

    def final_eval(self, hooks, meta: dict) -> dict:
        sys.stdout.flush()
        run_dir = Path(meta["run_dir"])
        epochs = train_r2_from_log((run_dir / "log.txt").read_text(encoding="utf-8", errors="replace"))
        n_done = len(hooks.hist["train_loss"])
        rows = [{"epoch": e, **epochs[e]} for e in sorted(epochs) if e <= n_done]
        first_pos = next((r["epoch"] for r in rows if r["r2"] > 0), None)
        y = self.made[0]["age"] if self.made else np.array([])
        out = {"diagnostic": "RelAge-GNN within-study (released split, KFold fold 4 of 5), P4 settings otherwise",
               "not_a_result": True, "max_epochs": self.args.max_epochs, "epochs_run": n_done,
               "first_epoch_train_r2_positive": first_pos, "per_epoch": rows,
               "n_inner_train": int(len(y)), "inner_train_age_var": float(np.var(y)) if len(y) else None,
               "split": self.split_info, "degree": self.degree, "graph": self.graph,
               "file_order": self.file_order, "working_copy": meta.get("working_copy"),
               "wall_s_total": meta.get("wall_s_total"), "ram_peak_gb": meta.get("ram_peak_gb")}
        text = json.dumps(out, indent=1, default=str)
        (run_dir / "ws_train_r2.json").write_text(text, encoding="utf-8")
        dest = os.environ.get("DIAG_OUT")
        if dest:
            p = Path(dest)
            if not p.is_absolute():
                p = AGENT_DIR / p
            p.write_text(text, encoding="utf-8")
        print(f"[diag] {n_done} epochs; first epoch with training R2 > 0: {first_pos}")
        return out


if __name__ == "__main__":
    rr.RelAgeLso = WithinStudy        # main() looks the class up by this name
    rr.FIT_RULE = False               # the hooks the check started with (it reads only the training R2)
    sys.argv[0] = str(AGENT_DIR / "third_party" / "run_relage.py")
    rr.main()
