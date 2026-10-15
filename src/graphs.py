"""Shared CpG graphs for GNN clocks, plus random-graph controls.

Every sample uses the SAME graph (nodes = selected CpGs); only the node values
(beta values) change between samples. So we build one ``edge_index`` per
training fold and batch samples as node-feature tensors of shape
``[batch, num_nodes, channels]`` (PyG's static-graph mode).

* :class:`CorrelationGraph` builds a co-methylation graph from a samples x
  features matrix. It follows a fit/transform style so it is fit on training
  rows only (leakage rule). This is also the planned PyG contribution.
* :func:`rewire_degree_preserving` and :func:`random_graph_like` make control
  graphs with the same degrees or the same expected number of edges, to test whether a
  GNN gains anything from the real graph structure.
"""

from __future__ import annotations

import networkx as nx
import torch
from torch_geometric.utils import coalesce, erdos_renyi_graph, to_undirected


class CorrelationGraph:
    """Feature-correlation graph fit on training samples.

    Two features (CpGs) are connected when the absolute Pearson correlation of
    their values across training samples is at least ``threshold``. Each node
    keeps at most ``max_degree`` strongest partners before symmetrization, which
    stops a few hub CpGs from connecting to everything.

    Args:
        threshold: minimum |r| for an edge.
        max_degree: per-node cap on partners (top-k by |r|), before symmetrization.

    Attributes after :meth:`fit`:
        edge_index_: LongTensor [2, num_edges] (undirected, no self loops).
        edge_weight_: Pearson r of each edge.

    Example::

        graph = CorrelationGraph(threshold=0.45, max_degree=10).fit(X_train)
        out = conv(x_batch, graph.edge_index_)   # x_batch: [B, num_features, C]
    """

    def __init__(self, threshold: float = 0.45, max_degree: int = 10):
        self.threshold = threshold
        self.max_degree = max_degree

    def fit(self, X: torch.Tensor) -> "CorrelationGraph":
        """X: [num_samples, num_features] training matrix without NaN."""
        Xc = X - X.mean(dim=0)
        Xc = Xc / Xc.norm(dim=0).clamp_min(1e-12)
        C = Xc.T @ Xc                                   # Pearson r, [p, p]
        C.fill_diagonal_(0.0)
        vals, idx = C.abs().topk(self.max_degree, dim=1)
        keep = vals >= self.threshold
        src = torch.arange(C.shape[0], device=C.device).repeat_interleave(self.max_degree)[keep.flatten()]
        dst = idx.flatten()[keep.flatten()]
        edge_index = to_undirected(torch.stack([src, dst]), num_nodes=C.shape[0])
        self.edge_index_ = edge_index
        self.edge_weight_ = C[edge_index[0], edge_index[1]]
        self.num_nodes_ = C.shape[0]
        return self


def rewire_degree_preserving(edge_index: torch.Tensor, num_nodes: int, seed: int = 0,
                             swaps_per_edge: int = 10) -> torch.Tensor:
    """Randomize an undirected graph but keep every node's degree (double-edge swaps)."""
    und = edge_index[:, edge_index[0] < edge_index[1]].cpu().tolist()
    G = nx.Graph()
    G.add_nodes_from(range(num_nodes))
    G.add_edges_from(zip(und[0], und[1]))
    m = G.number_of_edges()
    if m >= 2:
        nx.double_edge_swap(G, nswap=swaps_per_edge * m, max_tries=100 * swaps_per_edge * m, seed=seed)
    e = torch.tensor(list(G.edges()), dtype=torch.long).reshape(-1, 2).T
    return to_undirected(e, num_nodes=num_nodes).to(edge_index.device)


def random_graph_like(edge_index: torch.Tensor, num_nodes: int, seed: int = 0) -> torch.Tensor:
    """Erdos-Renyi graph with the same expected number of undirected edges."""
    m = int((edge_index[0] < edge_index[1]).sum())
    p = 2.0 * m / (num_nodes * (num_nodes - 1))
    state = torch.random.get_rng_state()   # erdos_renyi_graph uses the global CPU RNG
    torch.random.manual_seed(seed)
    e = erdos_renyi_graph(num_nodes, p)
    torch.random.set_rng_state(state)
    return coalesce(e, num_nodes=num_nodes).to(edge_index.device)


def graph_stats(edge_index: torch.Tensor, num_nodes: int) -> dict:
    """Edges (undirected), mean degree, and isolated nodes."""
    deg = torch.bincount(edge_index[0], minlength=num_nodes)
    return {"n_edges": int(edge_index.shape[1] // 2), "mean_degree": float(deg.float().mean()),
            "n_isolated": int((deg == 0).sum())}
