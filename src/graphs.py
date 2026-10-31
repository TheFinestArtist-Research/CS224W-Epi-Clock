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
  GNN gains anything from the real graph structure. :func:`shuffle_relations` keeps the
  edges of a typed graph and moves the relation labels (RGCN control).
* GNN push, secondary graphs (S0 component C7): :func:`signed_relations` splits a
  co-methylation graph by the sign of r (one relation per sign), and
  :func:`age_adjusted_graph` links CpGs by what age does not explain. :func:`laplacian_pe`
  gives Laplacian eigenvector encodings of the nodes (C7b).
"""

from __future__ import annotations

import networkx as nx
import numpy as np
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


def shuffle_relations(edge_index: torch.Tensor, edge_type: torch.Tensor, num_nodes: int,
                      num_relations: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep the CpG pairs of a typed graph but move their relation labels to other pairs.

    Each undirected pair has a set of relations (a pair can be in several). The sets are
    permuted across the pairs, so the pairs, the edge count per relation and the overlap
    between relations stay the same; only which pair has which relation changes. The input
    must store both directions of every edge; so does the output.
    """
    dev = edge_index.device
    keep = edge_index[0] < edge_index[1]
    pair = edge_index[0, keep] * num_nodes + edge_index[1, keep]
    uniq, inv = torch.unique(pair, return_inverse=True)
    mask = torch.zeros(len(uniq), dtype=torch.long, device=dev)
    for r in range(num_relations):
        mask[inv[edge_type[keep] == r]] |= 1 << r
    perm = torch.randperm(len(uniq), generator=torch.Generator().manual_seed(seed)).to(dev)
    mask = mask[perm]
    eis, ets = [], []
    for r in range(num_relations):
        p = uniq[(mask >> r) & 1 == 1]
        e = to_undirected(torch.stack([p // num_nodes, p % num_nodes]), num_nodes=num_nodes)
        eis.append(e)
        ets.append(torch.full((e.shape[1],), r, dtype=torch.long, device=dev))
    return torch.cat(eis, dim=1), torch.cat(ets)


def graph_stats(edge_index: torch.Tensor, num_nodes: int) -> dict:
    """Edges (undirected), mean degree, and isolated nodes."""
    deg = torch.bincount(edge_index[0], minlength=num_nodes)
    return {"n_edges": int(edge_index.shape[1] // 2), "mean_degree": float(deg.float().mean()),
            "n_isolated": int((deg == 0).sum())}


def stack_relations(edge_sets: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """One typed graph (edge_index, edge_type) from a list of edge sets; edge set r is relation r."""
    dev = edge_sets[0].device
    ei = torch.cat(edge_sets, dim=1)
    et = torch.cat([torch.full((e.shape[1],), r, dtype=torch.long, device=dev) for r, e in enumerate(edge_sets)])
    return ei, et


def signed_relations(graph: CorrelationGraph) -> list[torch.Tensor]:
    """The edges of a fitted :class:`CorrelationGraph` split by the sign of r: [r > 0, r < 0].

    Relation 0 holds the positively correlated pairs and relation 1 the negatively correlated
    ones (``edge_weight_`` is the signed Pearson r). The correlation matrix is symmetric, so both
    directions of an edge get the same sign and each relation is undirected (float rounding could
    split a pair only at |r| near 0, below any useful threshold). r = 0 goes to relation 0.
    """
    neg = graph.edge_weight_ < 0
    return [graph.edge_index_[:, ~neg], graph.edge_index_[:, neg]]


def age_adjusted_graph(X: torch.Tensor, y, threshold: float = 0.45, max_degree: int = 10) -> CorrelationGraph:
    """Co-methylation graph of what age does not explain, fit on training rows only.

    Each column of ``X`` is regressed on [1, y] by ordinary least squares, and a
    :class:`CorrelationGraph` is fit on the residuals (a partial correlation given age). Two CpGs
    that are correlated only because both follow age lose their edge; a link that age does not
    explain stays. At the P1 threshold this graph can be almost empty: callers log its edge count.

    Args:
        X: [num_samples, num_features] training matrix without NaN (the inner-train rows).
        y: [num_samples] targets of the same rows (transformed age). Never validation or test ages.
    """
    y = torch.as_tensor(y, dtype=X.dtype, device=X.device).reshape(-1)
    if len(y) != X.shape[0]:
        raise ValueError(f"age_adjusted_graph: {len(y)} ages for {X.shape[0]} rows (inner-train rows only)")
    yc = y - y.mean()
    Xc = X - X.mean(dim=0)
    beta = (yc @ Xc) / (yc @ yc).clamp_min(1e-12)                 # OLS slope of every column on age
    return CorrelationGraph(threshold, max_degree).fit(Xc - yc[:, None] * beta[None, :])


PE_ZERO_TOL = 1e-8   # Laplacian eigenvalues at or below this count as zero (one per component)
PE_TIE_TOL = 1e-9    # sign rule: |values| within this relative distance of the largest are a tie


def laplacian_pe(edge_index: torch.Tensor, num_nodes: int, d: int, tol: float = PE_ZERO_TOL) -> torch.Tensor:
    """[num_nodes, d] Laplacian eigenvector encodings of the nodes of one graph (C7b), float32, CPU.

    L = I - D^-1/2 A D^-1/2 (A: the undirected 0/1 adjacency) on the nodes with edges. An isolated
    node is a component of its own (eigenvalue 0) and gets a zero row. Column j is the
    eigenvector of the j-th smallest eigenvalue above ``tol`` (dense float64 ``scipy.linalg.eigh``
    on the CPU; one zero eigenvalue per component). Columns without such an eigenvalue are zero,
    so a graph without edges gets all zeros.

    Sign rule: in each column the entry with the largest |value| is positive; entries within
    ``PE_TIE_TOL`` (relative) of it tie, and the lowest node index wins. The eigenvectors of a
    repeated eigenvalue (for example from several equal components) are not unique, and the sign
    rule does not make them unique: such columns are a deterministic but arbitrary basis of their
    eigenspace.

    Cost: up to O(n^3) time for the n nodes with edges (seconds at 2,000) and two dense n x n
    float64 arrays (about 400 MB at 5,000).
    """
    from scipy.linalg import eigh
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    pe = np.zeros((num_nodes, d))
    ei = edge_index.detach().cpu().numpy()
    ei = ei[:, ei[0] != ei[1]]                                       # no self loops
    nodes = np.unique(ei)                                            # the nodes with edges
    if d > 0 and len(nodes):
        local = np.searchsorted(nodes, ei)
        m = len(nodes)
        A = np.zeros((m, m))
        A[local[0], local[1]] = A[local[1], local[0]] = 1.0          # undirected; repeated edges count once
        inv = 1.0 / np.sqrt(A.sum(axis=1))
        n_zero = connected_components(coo_matrix(A), directed=False)[0]   # zero eigenvalues: components
        L = A                                                        # in place: no second n x n array
        L *= inv[:, None]
        L *= inv[None, :]
        np.subtract(0.0, L, out=L)
        L[np.diag_indices(m)] += 1.0                                 # I - D^-1/2 A D^-1/2 (zero diagonal in A)
        vals, vecs = eigh(L, subset_by_index=[0, min(m, n_zero + d) - 1])
        V = vecs[:, np.flatnonzero(vals > tol)[:d]]
        mag = np.abs(V)
        top = np.argmax(mag >= mag.max(axis=0) * (1 - PE_TIE_TOL), axis=0)   # first index of a (tied) largest
        pe[nodes, :V.shape[1]] = V * np.where(V[top, np.arange(V.shape[1])] < 0, -1.0, 1.0)
    return torch.as_tensor(pe, dtype=torch.float32)
