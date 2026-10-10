"""Compare GraphAge inference runs that differ only in the study-file order.

The released GraphAge checkpoint was trained on a graph built from the KFold
fold-2 training rows, and those rows depend on the order in which Kaggle listed
the study files (unknown, see ``recover_file_orders.py``). Each run of
``run_graphage.py --mode infer --order ...`` rebuilds the graph from the rows
that its order gives, then evaluates the same checkpoint on the same 756 test
samples. This script puts the runs side by side:

* graph: edge count, PNA degree fingerprint vs the checkpoint's, and the
  overlap of edge sets between runs (Jaccard index of the directed edge sets);
* predictions: test MAE / MedAE / R2 / median bias, and how much the
  predictions for the same samples move between runs.

Outputs: results/third_party/graphage/order_sensitivity.csv and
order_sensitivity_pairs.csv.

Run from the repo root:
    C:/venvs/cs224w/Scripts/python.exe third_party/compare_graphage_runs.py
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

AGENT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AGENT_DIR / "src"))
from config import RESULTS_DIR  # noqa: E402

OUT_DIR = RESULTS_DIR / "third_party" / "graphage"
N_NODES = 20318


def edge_keys(run_dir: Path) -> np.ndarray | None:
    """Sorted int64 keys (src * N + dst) of the graph a run saved (cell 266), or None."""
    path = Path(run_dir) / "edge_index.npy"
    if not path.exists():
        return None
    ei = np.load(path, allow_pickle=False)  # our own output file, plain int64 array
    return np.sort(ei[0].astype(np.int64) * N_NODES + ei[1].astype(np.int64))


def main() -> None:
    runs = []
    for f in sorted(OUT_DIR.glob("inference_*_blocked.json")):
        d = json.loads(f.read_text())
        tag = f.stem.replace("inference_", "").replace("_blocked", "")
        pred = pd.read_csv(OUT_DIR / f"test_predictions_{tag}_blocked.csv")
        runs.append({"tag": tag, "summary": d, "pred": pred, "run_dir": d.get("run_dir")})

    rows = []
    for r in runs:
        s = r["summary"]
        g = s["graph"]
        rows.append({"order": r["tag"], "n_edges": g["n_edges"],
                     "edges_minus_reported": g["n_edges"] - s["reported"]["n_edges"],
                     "avg_deg_lin": g["avg_deg_lin"], "ckpt_avg_deg_lin": g["ckpt_avg_deg_lin"],
                     "fingerprint_match": g["fingerprint_match"],
                     "val_mae": s["val_mae_cell163"], "test_mae": s["test"]["mae"],
                     "test_medae": s["test"]["medae"], "test_r2": s["test"]["r2"],
                     "test_bias_median": s["test"]["bias_median"],
                     "test_mae_age_gt0": s["test_age_gt0"]["mae"]})
    table = pd.DataFrame(rows)
    table.to_csv(OUT_DIR / "order_sensitivity.csv", index=False)

    keys = {r["tag"]: edge_keys(r["run_dir"]) for r in runs}
    pairs = []
    for a, b in itertools.combinations(runs, 2):
        ka, kb = keys[a["tag"]], keys[b["tag"]]
        jac = None
        if ka is not None and kb is not None:
            inter = np.intersect1d(ka, kb, assume_unique=True).size
            jac = inter / (ka.size + kb.size - inter)
        # Test rows come out in a different order per file order: align by sample ID.
        m = a["pred"].merge(b["pred"], on="sample_id", suffixes=("_a", "_b"), validate="one_to_one")
        assert len(m) == len(a["pred"]) == len(b["pred"])
        diff = (m.pred_a - m.pred_b).abs()
        pairs.append({"order_a": a["tag"], "order_b": b["tag"], "edge_jaccard": jac,
                      "mean_abs_pred_diff": diff.mean(), "max_abs_pred_diff": diff.max()})
    pairs = pd.DataFrame(pairs)
    pairs.to_csv(OUT_DIR / "order_sensitivity_pairs.csv", index=False)

    pd.set_option("display.width", 200)
    print(table.round(4).to_string(index=False))
    print()
    print(pairs.round(4).to_string(index=False))
    print(f"\ntest MAE over orders: mean {table.test_mae.mean():.3f}, sd {table.test_mae.std():.3f}, "
          f"range {table.test_mae.min():.3f}-{table.test_mae.max():.3f} (reported 3.207)")


if __name__ == "__main__":
    main()
