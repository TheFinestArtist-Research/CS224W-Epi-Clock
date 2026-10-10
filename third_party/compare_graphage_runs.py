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

Edge-set Jaccard and prediction shift are separate measures: two graphs can
share most edges and still move the same checkpoint's predictions a lot.

Each run's graph files (``edge_index.npy``, ``edge_attr.npy``, written by
notebook cell 266) stay in its run folder outside Drive (``run_dir`` in the run's
inference JSON, e.g. ``<scratchpad>/runs/graphage_infer_<order>/``). A missing
edge file is an error. A compact digest per run (sha256 of the sorted int64 edge
keys ``src * 20318 + dst``, edge count, first/last edges, and the r of the 10
fingerprint edges printed by the authors' explanation notebook) is saved to
``results/third_party/graphage/edge_digests.json``, so the comparison can be
checked after the run folders are deleted.

Outputs: results/third_party/graphage/order_sensitivity.csv,
order_sensitivity_pairs.csv and edge_digests.json.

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
sys.path.insert(0, str(AGENT_DIR / "third_party"))
from config import RESULTS_DIR  # noqa: E402
from local_patches import edge_digest  # noqa: E402
from search_graphage_order import FINGERPRINT  # noqa: E402

OUT_DIR = RESULTS_DIR / "third_party" / "graphage"
N_NODES = 20318


def load_edges(run_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """edge_index and edge_attr a run saved (cell 266); raises if either file is missing."""
    paths = [Path(run_dir) / "edge_index.npy", Path(run_dir) / "edge_attr.npy"]
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"missing graph file {path}: rerun run_graphage.py --mode infer for this order")
    # our own output files, plain numeric arrays
    return np.load(paths[0], allow_pickle=False), np.load(paths[1], allow_pickle=False)


def edge_keys(edge_index: np.ndarray) -> np.ndarray:
    """Sorted int64 keys (src * N + dst) of a graph."""
    return np.sort(edge_index[0].astype(np.int64) * N_NODES + edge_index[1].astype(np.int64))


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

    keys, digests = {}, {}
    for r in runs:
        ei, ea = load_edges(r["run_dir"])
        if ei.shape[1] != r["summary"]["graph"]["n_edges"]:
            raise ValueError(f"{r['run_dir']}: edge file does not match the run summary")
        digests[r["tag"]] = {"run_dir": r["run_dir"], **edge_digest(ei, ea, FINGERPRINT)}
        keys[r["tag"]] = edge_keys(ei)
        del ei, ea
    target = [fr for _, _, fr, _ in FINGERPRINT]
    (OUT_DIR / "edge_digests.json").write_text(json.dumps(
        {"note": "sha256 of sorted int64 keys src*20318+dst (little-endian); fingerprint = 10 edges printed in "
                 "graph-age-exaplanation-analysis.ipynb cells 28/30 (authors' training graph, 4,558,878 edges)",
         "authors_fingerprint_r": target, "authors_n_edges": 4558878, "runs": digests}, indent=2))
    pairs = []
    for a, b in itertools.combinations(runs, 2):
        ka, kb = keys[a["tag"]], keys[b["tag"]]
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
