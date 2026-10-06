"""Neural epigenetic clocks: a GCN on a shared CpG graph and an MLP baseline.

Both models take one sample as a vector of standardized beta values over the
same selected CpGs (shape ``[batch, num_cpgs]``) and predict transformed age.
Both contain a linear skip term (a plain linear clock), so the hidden layers
only have to learn what a linear clock misses. That keeps the comparison fair:
any difference between the GCN on the real graph and on a random graph comes
from the graph structure, not from capacity.
"""

from __future__ import annotations

import torch
from torch import nn
from torch_geometric.nn import GCNConv


class GCNClock(nn.Module):
    """GCN clock on one graph shared by all samples (PyG static-graph batching).

    Node input: the CpG's value times a learned vector, plus a learned embedding
    of the CpG's identity (without it, nodes with the same value would look the
    same). Then ``num_layers`` residual GCN layers. Readout: a node-specific
    linear map of the final node states (the node order is fixed, so this keeps
    which CpG said what), plus the linear skip on the raw values.

    Args:
        num_nodes: number of CpGs (graph nodes).
        hidden: node-state size.
        num_layers: GCN layers (each sees one more hop).
        dropout: dropout on node states.
    """

    def __init__(self, num_nodes: int, hidden: int = 32, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.value_proj = nn.Parameter(torch.randn(hidden) * 0.1)
        self.node_emb = nn.Parameter(torch.randn(num_nodes, hidden) * 0.1)
        self.convs = nn.ModuleList(GCNConv(hidden, hidden, cached=True) for _ in range(num_layers))
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(num_layers))
        self.readout = nn.Parameter(torch.zeros(num_nodes, hidden))
        self.skip = nn.Linear(num_nodes, 1)
        self.dropout = nn.Dropout(dropout)

    def zero_output(self) -> "GCNClock":
        """Start with output 0 (used when the model learns a correction to another clock)."""
        nn.init.zeros_(self.readout)
        nn.init.zeros_(self.skip.weight)
        nn.init.zeros_(self.skip.bias)
        return self

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """x: [B, N] standardized values; edge_index: [2, E] shared graph. Returns [B]."""
        h = x.unsqueeze(-1) * self.value_proj + self.node_emb           # [B, N, H]
        for conv, norm in zip(self.convs, self.norms):
            h = h + self.dropout(torch.relu(norm(conv(h, edge_index))))  # residual message passing
        return (h * self.readout).sum(dim=(1, 2)) + self.skip(x).squeeze(-1)


class MLPClock(nn.Module):
    """Two-hidden-layer MLP on the same CpG values, plus the same linear skip."""

    def __init__(self, num_inputs: int, hidden: tuple[int, int] = (256, 64), dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(num_inputs, hidden[0]), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden[0], hidden[1]), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden[1], 1))
        self.skip = nn.Linear(num_inputs, 1)

    def zero_output(self) -> "MLPClock":
        """Start with output 0 (used when the model learns a correction to another clock)."""
        for layer in (self.net[-1], self.skip):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        return self

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor | None = None) -> torch.Tensor:
        return self.net(x).squeeze(-1) + self.skip(x).squeeze(-1)
