"""Synthetic checks for the P9 explanation helpers (no data needed)."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch
from torch_geometric.explain.algorithm.utils import clear_masks, set_masks

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from explain_p9_zr import disjoint_pass, drop_edges, edge_mask, fidelity, graph_reliance, ig_overlap
from gnn_models import GNNClock

ARCHS = ["sage", "gin", "gat"]          # the P9 archs PyG's edge-mask hook supports (MASKABLE)


def toy(arch: str, n: int = 12, e: int = 30, b: int = 5):
    """A small fitted-looking GNNClock (random weights, non-zero readout), inputs and a graph."""
    torch.manual_seed(0)
    model = GNNClock(n, arch, hidden=8, num_layers=2, dropout=0.0, heads=2)
    torch.nn.init.normal_(model.readout, std=0.5)
    ei = torch.randint(0, n, (2, e))
    ei = ei[:, ei[0] != ei[1]]
    et = torch.randint(0, 3, (ei.shape[1],)) if arch == "rgcn" else None
    return model.eval(), torch.randn(b, n), (ei, et)


def masked_output(model, A, graph, logit: float) -> torch.Tensor:
    """Output with every edge's mask logit set to ``logit`` (through PyG's explain hook)."""
    e, t = graph
    model._message_pass = disjoint_pass.__get__(model)
    ei, _ = model._disjoint(e, t, len(A), model.num_nodes)
    set_masks(model, torch.full((ei.shape[1],), logit), ei, apply_sigmoid=True)
    try:
        with torch.no_grad():
            return model(A, e, t)
    finally:
        clear_masks(model)
        del model._message_pass


@pytest.mark.parametrize("arch", ARCHS)
def test_mask_of_ones_and_zeros(arch):
    """Mask 1 gives the unmasked output; mask 0 gives the output with no edges (not for GAT).

    GAT: the mask scales messages after the attention softmax, so masked edges still take
    attention weight from the self-loop; mask 0 is then not the same as removing the edges.
    """
    model, A, graph = toy(arch)
    with torch.no_grad():
        full = model(A, *graph)
        none = model(A, *drop_edges(graph, torch.zeros(graph[0].shape[1], dtype=torch.bool)))
    assert torch.allclose(masked_output(model, A, graph, 50.0), full, atol=1e-5)
    zero = masked_output(model, A, graph, -50.0)
    assert torch.allclose(zero, none, atol=1e-5) != (arch == "gat")
    assert not torch.allclose(full, none, atol=1e-3)          # the toy graph matters at all


def test_rgcn_is_not_maskable():
    """RGCN propagates per relation: the hook's size check fails, so P9 skips its mask."""
    from explain_p9_zr import MASKABLE
    model, A, graph = toy("rgcn")
    assert "rgcn" not in MASKABLE
    with pytest.raises(AssertionError):
        masked_output(model, A, graph, 50.0)


@pytest.mark.parametrize("arch", ARCHS)
def test_edge_mask_runs_and_restores_model(arch):
    """The learned mask is in (0, 1), one value per edge, and the model is unchanged after."""
    model, A, graph = toy(arch)
    with torch.no_grad():
        before = model(A, *graph)
    mask = edge_mask(model, A, graph, epochs=5)
    assert mask.shape == (graph[0].shape[1],) and bool(((mask > 0) & (mask < 1)).all())
    assert "_message_pass" not in model.__dict__ and all(p.requires_grad for p in model.parameters())
    with torch.no_grad():
        assert torch.equal(model(A, *graph), before)


@pytest.mark.parametrize("arch", ["gat", "gcn"])
def test_years_ignores_stale_graph_caches(arch):
    """A new graph in the same tensor storage (same data_ptr and size) is used, not the cached one.

    GAT caches its batched edge list per (batch, data_ptr, edge count); GCNConv(cached=True)
    keeps its first graph. Random edge subsets of one size often reuse a freed tensor's address.
    """
    from explain_p9_zr import years
    model, A, (ei, _) = toy(arch)
    other = torch.flip(ei, dims=[1]).roll(1, dims=0)          # same size, different edges
    buf = ei.clone()
    first = years(model, A, (buf, None), 40.0, 10.0)
    buf.copy_(other)                                            # same storage, new edges
    again = years(model, A, (buf, None), 40.0, 10.0)
    fresh, _, _ = toy(arch)
    expect = years(fresh, A, (other.clone(), None), 40.0, 10.0)
    assert np.allclose(again, expect, atol=1e-6) and not np.allclose(first, again, atol=1e-6)


def test_reliance_and_fidelity_edge_cases():
    """No edges -> reliance 0; keeping every edge -> fidelity 0."""
    model, A, graph = toy("sage")
    empty = drop_edges(graph, torch.zeros(graph[0].shape[1], dtype=torch.bool))
    assert graph_reliance(model, A, empty, 40.0, 10.0) == 0.0
    assert graph_reliance(model, A, graph, 40.0, 10.0) > 0.0
    import explain_p9_zr
    old = explain_p9_zr.KEEP
    explain_p9_zr.KEEP = 1.0
    try:
        f = fidelity(model, A, graph, torch.rand(graph[0].shape[1]), 40.0, 10.0)
    finally:
        explain_p9_zr.KEEP = old
    assert f["fid_top"] == pytest.approx(0.0, abs=1e-9) and f["fid_random"] == pytest.approx(0.0, abs=1e-9)


def test_ig_overlap_pairs_controls_with_real():
    """Controls are paired with their real-graph model; identical rankings give Jaccard 1."""
    cpgs = [f"c{i}" for i in range(150)]
    ig = pd.concat([pd.DataFrame({"seed": 0, "model": m, "cpg": cpgs, "ig": np.arange(150.0)})
                    for m in ("gat", "gat_rewired", "gat_empty")])
    enet = pd.DataFrame({"seed": 0, "cpg": cpgs, "abs_coef": np.arange(150.0)})
    r = ig_overlap(ig, enet).set_index("model")
    assert r.loc["gat_rewired", "real_model"] == "gat" and r.loc["gat_rewired", "jaccard_top100_vs_real"] == 1.0
    assert np.isnan(r.loc["gat", "jaccard_top100_vs_real"]) and r.loc["gat", "spearman_abs_enet"] == pytest.approx(1.0)
