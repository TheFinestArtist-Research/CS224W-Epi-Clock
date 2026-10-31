"""Neural epigenetic clocks: GNNs on a shared CpG graph and an MLP baseline.

All models take one sample as a vector of standardized beta values over the
same selected CpGs (shape ``[batch, num_cpgs]``, optionally followed by
per-sample covariates such as cell proportions) and predict transformed age.
All contain a linear skip term (a plain linear clock), so the hidden layers
only have to learn what a linear clock misses. That keeps the comparison fair:
any difference between a GNN on the real graph and on a random graph comes
from the graph structure, not from capacity.

Batching. Every sample has the same graph, so node states have shape
``[B, N, H]``. Convolutions that accept this shape with one shared
``edge_index`` (PyG "static graph" support: GCN, GraphSAGE, GIN, GraphConv) run
on it directly. The others (GAT, PNA, RGCN) see one big disjoint graph of B
copies, ``[B * N, H]``, with the edge index repeated B times (cached per batch
size).
"""

from __future__ import annotations

import torch
from torch import nn
from torch_geometric.nn import GATConv, GCNConv, GINConv, GraphConv, PNAConv, RGCNConv, SAGEConv

CONVS = ("gcn", "sage", "gin", "graphconv", "gat", "pna", "rgcn")
STATIC_CONVS = {"gcn", "sage", "gin", "graphconv"}   # accept x of shape [B, N, H] with a shared edge_index


class RelConv(nn.Module):
    """One conv per edge type, summed: sum_r conv_r(x, edges of type r) (signed graphs, C7).

    Each conv sees one fixed edge set, so a cached GCN normalization stays valid. Edge signs are
    never used as weights: GCN normalization with negative weights can give zero or negative
    degrees. The edge index of each type is cached by data pointer (the latest graph only).
    """

    def __init__(self, convs: list[nn.Module]):
        super().__init__()
        self.convs = nn.ModuleList(convs)
        self._split: dict = {}

    def split(self, edge_index: torch.Tensor, edge_type: torch.Tensor) -> list[torch.Tensor]:
        """The edge index of each relation, cached for the latest (edge_index, edge_type).

        The cache also holds the two input tensors, so their memory (and data pointer) cannot be
        reused by another graph while the split is cached.
        """
        key = (edge_index.data_ptr(), edge_index.shape[1], edge_type.data_ptr(), edge_index.device)
        if key not in self._split:
            parts = [edge_index[:, edge_type == r] for r in range(len(self.convs))]
            self._split = {key: (parts, edge_index, edge_type)}
        return self._split[key][0]

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_type: torch.Tensor | None) -> torch.Tensor:
        """x: node states ([B, N, H] or [B * N, H]); edge_type: the relation of every edge."""
        if edge_type is None:
            raise ValueError("relational layers need edge types (a graph without them would merge the relations)")
        out = None
        for conv, ei in zip(self.convs, self.split(edge_index, edge_type)):
            h = conv(x, ei)
            out = h if out is None else out + h
        return out


def make_conv(kind: str, hidden: int, heads: int = 4, num_relations: int = 3,
              deg: torch.Tensor | None = None, relational: bool = False) -> nn.Module:
    """One message-passing layer that maps ``hidden`` -> ``hidden`` channels.

    Args:
        kind: one of :data:`CONVS`.
        heads: attention heads for GAT (``hidden`` must be divisible by it).
        num_relations: edge types for RGCN (and for relational layers).
        deg: in-degree histogram for PNA (``torch_geometric.utils.degree`` then bincount).
        relational: one layer of ``kind`` per edge type, summed (:class:`RelConv`; signed
            graphs, component C7). Not for RGCN, which has its own relation weights.
    """
    if relational:
        if kind == "rgcn":
            raise ValueError("rgcn is relational already; relational=True is for the other convs")
        return RelConv([make_conv(kind, hidden, heads, num_relations, deg) for _ in range(num_relations)])
    if kind == "gcn":
        return GCNConv(hidden, hidden, cached=True)
    if kind == "sage":
        return SAGEConv(hidden, hidden)
    if kind == "gin":
        return GINConv(nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden)),
                       train_eps=True)
    if kind == "graphconv":
        return GraphConv(hidden, hidden)
    if kind == "gat":
        return GATConv(hidden, hidden // heads, heads=heads)
    if kind == "pna":
        return PNAConv(hidden, hidden, aggregators=["mean", "min", "max", "std"],
                       scalers=["identity", "amplification", "attenuation"], deg=deg)
    if kind == "rgcn":
        return RGCNConv(hidden, hidden, num_relations)
    raise ValueError(f"unknown conv {kind!r}; choose from {CONVS}")


class GNNClock(nn.Module):
    """GNN clock on one graph shared by all samples.

    Node input: the CpG's value times a learned vector, plus a learned embedding
    of the CpG's identity (without it, nodes with the same value would look the
    same). Then ``num_layers`` residual message-passing layers. Readout: a
    node-specific linear map of the final node states (the node order is fixed,
    so this keeps which CpG said what), plus the linear skip on the raw values.

    Two optional inputs (both start switched off, so at initialization the model
    gives exactly the output of the same model without them):

    - ``reliability``: a fixed score per CpG in [0, 1] (probe test-retest
      reliability, e.g. the ICC percentile). It scales each node's value
      embedding, and each layer's update is multiplied by
      ``1 + tanh(g_l) * (1 - 2 r_j)``. A learned ``g_l > 0`` means unreliable
      probes take more from message passing and reliable ones less.
    - ``num_covariates``: extra per-sample inputs after the CpG values (e.g. cell
      proportions). They shift every node's initial state (sample-level
      conditioning; off with ``covariate_shift=False``) and enter the linear skip.

    Args:
        num_nodes: number of CpGs (graph nodes).
        conv: layer type, one of :data:`CONVS`.
        hidden: node-state size.
        num_layers: message-passing layers (each sees one more hop).
        dropout: dropout on node states.
        heads, num_relations, deg, relational: passed to :func:`make_conv` (``relational``: one
            conv per edge type, for the signed graphs of component C7).
        reliability: optional [num_nodes] tensor of per-CpG scores in [0, 1].
        num_covariates: number of per-sample covariate columns appended to ``x``.
        covariate_shift: if False, covariates enter the linear skip only.
        pe: optional [num_nodes, d] fixed node encodings (Laplacian eigenvectors, component
            C7). ``pe @ pe_proj`` is added to every node's initial state; ``pe_proj`` starts at
            zero and is created last, so the model starts as the same model without them.
        readout_rank: if > 0, the node-specific readout is low rank: ``U @ V`` with U
            [num_nodes, rank] random (SD 0.1) and V [rank, hidden] zero (component C6). U must be
            random: with both factors at zero neither would get a gradient.
        readout_hidden: if > 0, an MLP readout of this width (component C6): each node's state is
            projected to one number, ``s = (h * R).sum(-1)`` with R [num_nodes, hidden] random
            (SD 0.1), then Linear(num_nodes, m), ReLU, Linear(m, 1) with the last layer zero.
            Use at most one of ``readout_rank`` and ``readout_hidden``. Either one replaces the
            full readout (there is then no ``readout`` parameter). Their parts are created last,
            so every other parameter gets the same initial values as in the model without them,
            and the readout gives 0 at initialization, as the full readout does.
    """

    def __init__(self, num_nodes: int, conv: str = "gcn", hidden: int = 32, num_layers: int = 2,
                 dropout: float = 0.2, heads: int = 4, num_relations: int = 3, deg: torch.Tensor | None = None,
                 reliability: torch.Tensor | None = None, num_covariates: int = 0, covariate_shift: bool = True,
                 relational: bool = False, pe: torch.Tensor | None = None, readout_rank: int = 0,
                 readout_hidden: int = 0):
        super().__init__()
        if readout_rank < 0 or readout_hidden < 0 or (readout_rank and readout_hidden):
            raise ValueError(f"readout_rank {readout_rank}, readout_hidden {readout_hidden}: each must be >= 0, "
                             "and at most one of them > 0")
        self.kind = conv
        self.num_nodes = num_nodes
        self.value_proj = nn.Parameter(torch.randn(hidden) * 0.1)
        self.node_emb = nn.Parameter(torch.randn(num_nodes, hidden) * 0.1)
        self.relational = relational
        self.convs = nn.ModuleList(make_conv(conv, hidden, heads, num_relations, deg, relational)
                                   for _ in range(num_layers))
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(num_layers))
        self.readout_rank, self.readout_hidden = readout_rank, readout_hidden
        if readout_rank or readout_hidden:   # replaced by the readout parts created at the end
            self.register_parameter("readout", None)
        else:
            self.readout = nn.Parameter(torch.zeros(num_nodes, hidden))
        self.skip = nn.Linear(num_nodes, 1)
        self.dropout = nn.Dropout(dropout)
        self._batched: dict = {}
        # Optional parts are created last and start at zero: they draw no random numbers,
        # so a model with them has the same initial weights as the same model without them.
        self.register_buffer("reliability", None if reliability is None
                             else torch.as_tensor(reliability, dtype=torch.float32).reshape(-1))
        if reliability is not None:
            self.value_rel = nn.Parameter(torch.zeros(hidden))
            self.rel_gate = nn.Parameter(torch.zeros(num_layers))
        self.num_covariates = num_covariates
        if num_covariates:
            self.cov_proj = nn.Parameter(torch.zeros(num_covariates, hidden)) if covariate_shift else None
            self.cov_skip = nn.Parameter(torch.zeros(num_covariates))
        self.register_buffer("pe", None if pe is None else torch.as_tensor(pe, dtype=torch.float32))
        if pe is not None:
            self.pe_proj = nn.Parameter(torch.zeros(self.pe.shape[1], hidden))
        # Low-rank or MLP readout: last, because these parts draw random numbers.
        if readout_rank:
            self.readout_u = nn.Parameter(torch.randn(num_nodes, readout_rank) * 0.1)
            self.readout_v = nn.Parameter(torch.zeros(readout_rank, hidden))
        if readout_hidden:
            self.readout_proj = nn.Parameter(torch.randn(num_nodes, hidden) * 0.1)
            self.readout_mlp = nn.Sequential(nn.Linear(num_nodes, readout_hidden), nn.ReLU(),
                                             nn.Linear(readout_hidden, 1))
            nn.init.zeros_(self.readout_mlp[-1].weight)
            nn.init.zeros_(self.readout_mlp[-1].bias)

    def _zero_readout(self) -> None:
        """Set the readout's output to 0 (the full readout, V, or the readout MLP's last layer)."""
        if self.readout is not None:
            nn.init.zeros_(self.readout)
        if self.readout_rank:
            nn.init.zeros_(self.readout_v)
        if self.readout_hidden:
            nn.init.zeros_(self.readout_mlp[-1].weight)
            nn.init.zeros_(self.readout_mlp[-1].bias)

    def zero_output(self) -> "GNNClock":
        """Start with output 0 (used when the model learns a correction to another clock)."""
        self._zero_readout()
        nn.init.zeros_(self.skip.weight)
        nn.init.zeros_(self.skip.bias)
        return self

    def start_skip(self, w, b, y_mean: float = 0.0, y_sd: float = 1.0) -> "GNNClock":
        """Start as the linear clock ``x @ w + b`` (component C6, ``skip_init``).

        The training code predicts ``y_mean + y_sd * model(x)``, so the skip is set to
        ``w / y_sd`` and ``(b - y_mean) / y_sd``, and the readout to 0 (it starts there anyway).
        Covariate weights stay at 0. See :func:`set_linear_skip`.
        """
        set_linear_skip(self.skip, w, b, y_mean, y_sd)
        self._zero_readout()
        return self

    def _disjoint(self, edge_index, edge_type, B: int, N: int):
        """Edge index (and types) of B disjoint copies of the graph, cached per batch size."""
        key = (B, edge_index.data_ptr(), edge_index.shape[1])
        if key not in self._batched:
            E = edge_index.shape[1]
            offset = (torch.arange(B, device=edge_index.device) * N).repeat_interleave(E)
            ei = edge_index.repeat(1, B) + offset
            et = None if edge_type is None else edge_type.repeat(B)
            self._batched = {key: (ei, et)}          # keep only the latest batch size
        return self._batched[key]

    def _message_pass(self, conv, h, edge_index, edge_type):
        """One layer on [B, N, H] states. Static convs merge the edge types unless relational."""
        if self.kind in STATIC_CONVS:
            return conv(h, edge_index, edge_type) if self.relational else conv(h, edge_index)
        B, N, H = h.shape
        ei, et = self._disjoint(edge_index, edge_type, B, N)
        out = conv(h.reshape(B * N, H), ei) if et is None else conv(h.reshape(B * N, H), ei, et)
        return out.reshape(B, N, -1)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor,
                edge_type: torch.Tensor | None = None) -> torch.Tensor:
        """x: [B, N (+ covariates)] standardized values; edge_index: [2, E] shared graph. Returns [B]."""
        x, z = x[:, :self.num_nodes], x[:, self.num_nodes:]
        value_proj = self.value_proj
        if self.reliability is not None:
            value_proj = value_proj + self.reliability[:, None] * self.value_rel   # [N, H]
        h = x.unsqueeze(-1) * value_proj + self.node_emb               # [B, N, H]
        if self.pe is not None:
            h = h + self.pe @ self.pe_proj                              # fixed node encodings
        if self.num_covariates and self.cov_proj is not None:
            h = h + (z @ self.cov_proj)[:, None, :]
        for layer, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            update = self.dropout(torch.relu(norm(self._message_pass(conv, h, edge_index, edge_type))))
            if self.reliability is not None:
                update = update * (1 + torch.tanh(self.rel_gate[layer]) * (1 - 2 * self.reliability))[None, :, None]
            h = h + update
        out = self._read(h) + self.skip(x).squeeze(-1)
        return out + z @ self.cov_skip if self.num_covariates else out

    def _read(self, h: torch.Tensor) -> torch.Tensor:
        """Readout of the final node states h [B, N, H] -> [B] (full, low-rank or MLP)."""
        if self.readout_hidden:
            return self.readout_mlp((h * self.readout_proj).sum(dim=-1)).squeeze(-1)
        readout = self.readout_u @ self.readout_v if self.readout_rank else self.readout
        return (h * readout).sum(dim=(1, 2))


class GCNClock(GNNClock):
    """:class:`GNNClock` with GCN layers (the model of the GNN pilot)."""

    def __init__(self, num_nodes: int, hidden: int = 32, num_layers: int = 2, dropout: float = 0.2):
        super().__init__(num_nodes, "gcn", hidden, num_layers, dropout)


class MLPClock(nn.Module):
    """MLP on the same CpG values, plus the same linear skip.

    ``hidden``: the widths of the hidden layers, one or more (default: the pilot's two, 256 and
    64). Each hidden layer is Linear, ReLU, Dropout; then Linear(last width, 1). With two widths
    the layers are ``net.0``, ``net.3`` and ``net.6`` and draw their initial weights in the same
    order as the pilot's MLP, so saved models still load.

    ``num_covariates``: extra per-sample inputs after the CpG values (e.g. cell
    proportions). As in :class:`GNNClock` their weights are created last and start
    at zero, so the model has the same initial weights and output as without them.
    They enter the first hidden layer (off with ``covariate_shift=False``) and the
    linear skip.
    """

    def __init__(self, num_inputs: int, hidden: tuple[int, ...] = (256, 64), dropout: float = 0.2,
                 num_covariates: int = 0, covariate_shift: bool = True):
        super().__init__()
        hidden = tuple(int(h) for h in hidden)
        if not hidden or min(hidden) < 1:
            raise ValueError(f"hidden widths {hidden}: give at least one width, each >= 1")
        self.num_inputs = num_inputs
        layers, width = [], num_inputs
        for h in hidden:
            layers += [nn.Linear(width, h), nn.ReLU(), nn.Dropout(dropout)]
            width = h
        self.net = nn.Sequential(*layers, nn.Linear(width, 1))
        self.skip = nn.Linear(num_inputs, 1)
        self.num_covariates = num_covariates
        if num_covariates:
            self.cov_in = nn.Parameter(torch.zeros(num_covariates, hidden[0])) if covariate_shift else None
            self.cov_skip = nn.Parameter(torch.zeros(num_covariates))

    def zero_output(self) -> "MLPClock":
        """Start with output 0 (used when the model learns a correction to another clock)."""
        for layer in (self.net[-1], self.skip):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        return self

    def start_skip(self, w, b, y_mean: float = 0.0, y_sd: float = 1.0) -> "MLPClock":
        """Start as the linear clock ``x @ w + b`` (component C6, ``skip_init``).

        As :meth:`GNNClock.start_skip`: the skip is set from (w, b) and the last layer of the MLP
        is set to 0, so the nonlinear part adds nothing at first. Covariate weights stay at 0.
        """
        set_linear_skip(self.skip, w, b, y_mean, y_sd)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        return self

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor | None = None,
                edge_type: torch.Tensor | None = None) -> torch.Tensor:
        if not self.num_covariates:
            return self.net(x).squeeze(-1) + self.skip(x).squeeze(-1)
        x, z = x[:, :self.num_inputs], x[:, self.num_inputs:]
        h = self.net[0](x)
        if self.cov_in is not None:
            h = h + z @ self.cov_in
        return self.net[1:](h).squeeze(-1) + self.skip(x).squeeze(-1) + z @ self.cov_skip


def set_linear_skip(skip: nn.Linear, w, b, y_mean: float = 0.0, y_sd: float = 1.0) -> None:
    """Set a model's skip so that ``y_mean + y_sd * skip(x)`` equals ``x @ w + b``.

    ``w`` ([num_inputs], e.g. the coefficients of the run's ElasticNet) and ``b`` are in target
    units; the networks are trained on (target - y_mean) / y_sd. Computed in float64, then stored
    in the skip's dtype.
    """
    w = torch.as_tensor(w, dtype=torch.float64).reshape(-1)
    if w.numel() != skip.in_features:
        raise ValueError(f"{w.numel()} coefficients for a skip over {skip.in_features} inputs")
    with torch.no_grad():
        skip.weight.copy_((w / y_sd).reshape(1, -1))
        skip.bias.fill_((float(b) - y_mean) / y_sd)
