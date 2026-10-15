"""Small runtime helpers for running the RelAge-GNN notebook locally (P4).

Kept apart from ``local_patches.py`` so that the GraphAge runs (P3), which import
``local_patches`` at the start of each run, never see a changed file. Like those
helpers, these change *how* the authors' code runs on this machine, never *what*
it computes:

* ``make_relage_graphs_blocked``: the authors' ``make_graph`` (notebook cell 59),
  which returns three graphs, evaluated in row blocks. The original builds several
  dense 20,318 x 20,318 matrices at once (chromosome, gene, an unused distance
  matrix, the correlation matrix and its |r| copies; about 16-18 GB peak). This
  version computes the same correlation matrix with the same ``np.corrcoef`` call
  and applies the same three edge rules to 1,024 rows at a time (about 5 GB on top
  of the inputs). Edges, their order, and edge attributes are identical (checked
  against the authors' function in ``tests/test_relage_lso.py``).
* ``blocked_relage_make_graph_for``: drop-in for ``make_graph`` inside the
  notebook namespace (reads ``THRESHOLD_CORR`` at call time, as the original does).
* ``closing_show``: ``plt.show`` stand-in that saves the first few figures and
  then only closes them. The authors' ``train()`` opens a figure every epoch and
  ``test()``/``test2()`` show one each, so ``inline_show`` would write three PNGs
  per epoch.
* ``pna_degree_buffers``: the ``avg_deg_lin``/``avg_deg_log`` buffers PyG's PNA
  layer stores for a degree vector (used to record and check the PNA constants).

``make_relage_graphs_blocked`` is a short adaptation of the authors' edge rules.
RelAge-GNN has no license file; per Leonardo (2026-10-14) we proceed as if the
authors allowed running and modifying their code. That is not a license.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from local_patches import with_gc

G2_LITERAL_THRESHOLD = 0.7   # cell 59 uses the literal 0.7 for G2, not THRESHOLD_CORR


def make_relage_graphs_blocked(information, meth, threshold_corr, block_rows=1024, verbose=True):
    """Row-blocked version of the authors' three-graph ``make_graph`` (same edges and attributes).

    Edge rules (from cell 59; i != j in all three, both directions listed):
      G1: |r_ij| > threshold_corr, attribute r_ij (co-methylation);
      G2: same chromosome and |r_ij| > 0.7 (a literal in the original), attribute 1.0;
      G3: same gene symbol (a missing symbol never matches), attribute 1.0.

    Args:
        information: CpG annotation rows in node order (columns Chr and Symbol).
        meth: samples x CpGs DataFrame used for the correlations (inner-train rows).
        threshold_corr: the G1 threshold. The original reads the global THRESHOLD_CORR;
            :func:`blocked_relage_make_graph_for` passes that global in.
        block_rows: rows of the dense matrices evaluated at once.

    Returns:
        ((edge_index1, edge_attr1), (edge_index2, edge_attr2), (edge_index3, edge_attr3)),
        each edge_index [2, E] int64 and edge_attr [E, 1] float32, as in the original.
    """
    chromosomes = np.array(information.Chr.values)
    genes = np.array(information.Symbol.values)
    if verbose:
        print("making comethylation adjacency... (blocked RelAge make_graph)")
    # Same call as the original, so the correlation values are bit-identical.
    adj = np.corrcoef(meth.to_numpy(), rowvar=False)
    n = adj.shape[0]
    if n != len(chromosomes):
        raise ValueError(f"{n} CpG columns but {len(chromosomes)} annotation rows")
    cols = np.arange(n)
    parts = {k: ([], [], []) for k in (1, 2, 3)}
    for r0 in range(0, n, block_rows):
        r1 = min(r0 + block_rows, n)
        a = adj[r0:r1]
        absa = np.abs(a)
        off = np.arange(r0, r1)[:, None] != cols
        chrom_adj = (chromosomes[r0:r1, None] == chromosomes).astype(np.float32)
        genes_adj = (genes[r0:r1, None] == genes).astype(np.float32)
        rules = ((1, (absa > threshold_corr) & off, a),
                 (2, ((chrom_adj == 1) & (absa > G2_LITERAL_THRESHOLD)) & off, chrom_adj),
                 (3, (genes_adj == 1) & off, genes_adj))
        for k, mask, attr in rules:
            src, dst = np.where(mask)      # row-major within the block = the original's order
            parts[k][0].append(src + r0)
            parts[k][1].append(dst)
            parts[k][2].append(attr[src, dst])
        del a, absa, off, chrom_adj, genes_adj, rules
    del adj
    out = []
    for k in (1, 2, 3):
        src, dst, w = (np.concatenate(p) for p in parts[k])
        edge_index = torch.stack([torch.tensor(src, dtype=torch.int64), torch.tensor(dst, dtype=torch.int64)], dim=0)
        edge_attr = torch.tensor(w.reshape(-1, 1), dtype=torch.float32)
        out.append((edge_index, edge_attr))
        if verbose:
            print(f"G{k} edges: {edge_index.shape[1]}")
    return tuple(out)


def blocked_relage_make_graph_for(namespace: dict, block_rows: int = 1024):
    """Drop-in replacement for the authors' ``make_graph`` inside the notebook namespace.

    Keeps the signature ``make_graph(information, threshold_corr, threshold_dist, meth,
    cpg2node, chromosomes)``. Like the original it ignores the ``threshold_corr``,
    ``threshold_dist``, ``cpg2node`` and ``chromosomes`` arguments and reads the global
    ``THRESHOLD_CORR`` from the namespace at call time. ``gc.collect()`` runs afterwards.
    """
    def make_graph(information, threshold_corr, threshold_dist, meth, cpg2node, chromosomes):
        return make_relage_graphs_blocked(information, meth, namespace["THRESHOLD_CORR"], block_rows=block_rows)
    return with_gc(make_graph)


def closing_show(fig_dir: Path, keep: int = 6, prefix: str = "fig"):
    """Return a ``plt.show`` stand-in that saves the first ``keep`` figures, then only closes them."""
    import matplotlib.pyplot as plt
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    counter = {"n": 0}

    def show(*args, **kwargs):
        for num in plt.get_fignums():
            counter["n"] += 1
            if counter["n"] <= keep:
                plt.figure(num).savefig(fig_dir / f"{prefix}_{counter['n']:03d}.png", dpi=80)
        plt.close("all")
    show.counter = counter
    return show


def pna_degree_buffers(deg) -> tuple:
    """(avg_deg_lin, avg_deg_log) buffers that PyG's PNA aggregation stores for ``deg``."""
    from torch_geometric.nn.aggr import DegreeScalerAggregation
    agg = DegreeScalerAggregation("mean", "identity", deg)
    return agg.avg_deg_lin.detach().cpu().clone(), agg.avg_deg_log.detach().cpu().clone()
