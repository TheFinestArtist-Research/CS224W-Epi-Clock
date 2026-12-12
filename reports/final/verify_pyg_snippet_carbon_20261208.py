#!/usr/bin/env python3
"""Self-contained synthetic PyG snippet verifier for CS224W final blog insert.

Runs purely on synthetic CPU tensors using standard PyTorch and PyTorch Geometric
(no project data, no trained checkpoints, no research metrics).
"""
from __future__ import annotations

import torch
from torch import nn
from torch_geometric.nn import GCNConv
from torch_geometric.utils import to_undirected


class ToyMaskGraphBlock(nn.Module):
    """Minimal static-graph [B, N, H] masked-probe block with observation clamping."""

    def __init__(self, num_nodes: int, hidden: int = 16):
        super().__init__()
        self.in_proj = nn.Linear(2, hidden)
        self.node_emb = nn.Parameter(torch.randn(num_nodes, hidden) * 0.05)
        self.conv = GCNConv(hidden, hidden, cached=False)
        self.norm = nn.LayerNorm(hidden)
        self.out_proj = nn.Linear(hidden, 1)

    def forward(self, z_obs: torch.Tensor, obs_mask: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x_in = torch.stack([z_obs * obs_mask, obs_mask], dim=-1)      # [B, N, 2]
        h0 = self.in_proj(x_in) + self.node_emb.unsqueeze(0)          # [B, N, H]
        h1 = h0 + torch.relu(self.norm(self.conv(h0, edge_index)))    # static [B, N, H]
        z_hat = self.out_proj(h1).squeeze(-1)                         # [B, N]
        return torch.where(obs_mask > 0.5, z_obs, z_hat)              # clamp observed sites


def main() -> None:
    torch.manual_seed(224)
    B, N = 3, 6
    z_true = torch.randn(B, N)
    obs_mask = torch.tensor([[1, 0, 1, 0, 0, 1],
                             [1, 1, 0, 0, 1, 0],
                             [0, 1, 0, 1, 0, 1]], dtype=torch.float32)
    z_obs = z_true * obs_mask

    # Real 6-node graph (deg = [3, 2, 3, 2, 1, 1]) vs degree-preserving swap vs empty [2, 0]
    ei_real = to_undirected(torch.tensor([[0, 0, 0, 1, 2, 3], [1, 2, 3, 2, 4, 5]]), num_nodes=N)
    ei_rew = to_undirected(torch.tensor([[0, 0, 0, 1, 2, 2], [1, 2, 4, 3, 3, 5]]), num_nodes=N)
    ei_empty = torch.empty((2, 0), dtype=torch.long)

    deg_real = torch.bincount(ei_real[0], minlength=N).tolist()
    deg_rew = torch.bincount(ei_rew[0], minlength=N).tolist()
    assert deg_real == deg_rew == [3, 2, 3, 2, 1, 1]

    outs = {}
    ref_state = None
    for name, ei in (("real", ei_real), ("rewired", ei_rew), ("empty", ei_empty)):
        torch.manual_seed(7)  # identical initial parameters across all graph arms
        model = ToyMaskGraphBlock(num_nodes=N, hidden=16).eval()
        if ref_state is None:
            ref_state = model.state_dict()
        else:
            assert all(torch.equal(ref_state[k], v) for k, v in model.state_dict().items())
        with torch.no_grad():
            outs[name] = model(z_obs, obs_mask, ei)
        assert outs[name].shape == (B, N)
        assert torch.equal(outs[name][obs_mask > 0.5], z_obs[obs_mask > 0.5])

    hidden_mask = obs_mask < 0.5
    diff_real_rew = float((outs["real"][hidden_mask] - outs["rewired"][hidden_mask]).abs().mean())
    diff_real_emp = float((outs["real"][hidden_mask] - outs["empty"][hidden_mask]).abs().mean())
    print(f"Batch output shape: {tuple(outs['real'].shape)} | degrees real={deg_real}, rewired={deg_rew}")
    print(f"Observed-site clamp max|err|: {float((outs['real'] - z_obs)[obs_mask > 0.5].abs().max()):.1e}")
    print(f"Untrained hidden-site mean|diff|: real vs rewired = {diff_real_rew:.4f}, real vs empty = {diff_real_emp:.4f}")


if __name__ == "__main__":
    main()
