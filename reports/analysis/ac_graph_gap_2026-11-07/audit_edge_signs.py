"""Describe edge signs on existing inner fitting subsets, without fitting models.

Reuses CpGs recorded by cpg_robustness_ac. No held-out methylation rows are
loaded. Prints JSON; redirect to a new path to preserve a fresh result.
"""

from pathlib import Path
import json
import sys

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))

import numpy as np
import pandas as pd
import torch

from build_common_cpgs import load_common_matrix
from config import RESULTS_DIR
from data import donor_ids, study_groups
from gnn_models import GNNClock, MLPClock
from graphs import CorrelationGraph
from splits import make_folds


def main():
    """Rebuild five fitting-only graphs; report signs and model parameter counts."""
    torch.set_num_threads(4)
    X, names, samples = load_common_matrix(mmap=True)
    lookup = {c: i for i, c in enumerate(names)}
    cohorts, donors = study_groups(samples), donor_ids(samples)
    folds = pd.read_csv(RESULTS_DIR / "splits/outer_folds.csv", index_col=0)
    assert list(folds.index) == list(samples.index)
    cpgs = pd.read_csv(RESULTS_DIR / "cpg_robustness_ac/per_cpg.csv.gz")
    prior = pd.read_csv(RESULTS_DIR / "residual_graph_ac/graphs.csv")
    rows = []
    for fold in range(5):
        outer_train = np.flatnonzero(folds.lso_s0.to_numpy() != fold)
        hold = make_folds("lso", cohorts[outer_train], donors[outer_train], 6,
                          seed=2000 + fold)
        fit = outer_train[hold >= 2]
        chosen = cpgs[(cpgs.seed == 0) & (cpgs.fold == fold)]
        assert len(chosen) == 2000
        cols = np.array([lookup[c] for c in chosen.cpg])
        A = np.array(X[np.ix_(fit, cols)], dtype=np.float32)
        fill = np.nanmean(A, axis=0)
        A = np.where(np.isnan(A), fill, A)
        A = (A - A.mean(0)) / np.maximum(A.std(0), 1e-8)
        graph = CorrelationGraph().fit(torch.from_numpy(A))
        e, weights = graph.edge_index_, graph.edge_weight_
        unique = e[0] < e[1]
        n_edges = int(unique.sum())
        expected = prior[(prior.seed == 0) & (prior.fold == fold) & (prior.graph == "p1")]
        assert n_edges == int(expected.iloc[0].n_edges)
        rows.append({
            "seed": 0, "fold": fold, "n_fit": len(fit), "n_edges": n_edges,
            "negative_edge_fraction": float((weights[unique] < 0).float().mean()),
            "mean_abs_edge_correlation": float(weights[unique].abs().mean()),
        })
    result = {
        "scope": "Descriptive; five seed-0 fitting subsets matching enet_support_ac; "
                 "no model fits or held-out methylation rows loaded.",
        "rows": rows,
        "mean_negative_edge_fraction": float(np.mean([r["negative_edge_fraction"] for r in rows])),
        "gcn_2000_parameters": sum(p.numel() for p in GNNClock(2000).parameters()),
        "mlp_2000_parameters": sum(p.numel() for p in MLPClock(2000).parameters()),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
