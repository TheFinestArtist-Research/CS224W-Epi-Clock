"""Tests for the optional model inputs: cell-proportion covariates and probe reliability."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gnn_models import GNNClock, MLPClock  # noqa: E402
from graph_linear import signed_norm_adjacency  # noqa: E402
from train_gnn import (fit_enet_grid, model_args, neighbor_smoothers,  # noqa: E402
                       reliability_weights)


def ring(n):
    src = torch.arange(n)
    dst = (src + 1) % n
    return torch.cat([torch.stack([src, dst]), torch.stack([dst, src])], dim=1)


@pytest.mark.parametrize("conv", ["gcn", "gat", "rgcn"])
def test_gnn_optional_inputs_start_switched_off(conv):
    n, B, C = 12, 5, 3
    ei = ring(n)
    et = torch.zeros(ei.shape[1], dtype=torch.long) if conv == "rgcn" else None
    x = torch.randn(B, n)
    z = torch.randn(B, C)
    rel = torch.rand(n)
    torch.manual_seed(0)
    plain = GNNClock(n, conv, hidden=8, dropout=0.0).eval()
    torch.manual_seed(0)
    extra = GNNClock(n, conv, hidden=8, dropout=0.0, reliability=rel, num_covariates=C).eval()
    # same random initial weights; the optional parts start at zero
    for k, v in plain.state_dict().items():
        assert torch.equal(v, extra.state_dict()[k]), k
    out_plain = plain(x, ei, et)
    out_extra = extra(torch.cat([x, z], dim=1), ei, et)
    assert torch.allclose(out_plain, out_extra, atol=1e-6)
    # once trained away from zero, the extra inputs change the output
    with torch.no_grad():
        extra.rel_gate.fill_(1.0)
        extra.cov_skip.fill_(1.0)
    assert not torch.allclose(out_plain, extra(torch.cat([x, z], dim=1), ei, et))


@pytest.mark.parametrize("shift", [True, False])
def test_mlp_covariates_start_switched_off(shift):
    n, B, C = 20, 6, 4
    x, z = torch.randn(B, n), torch.randn(B, C)
    for residual in (False, True):
        torch.manual_seed(3)
        plain = MLPClock(n, hidden=(16, 8), dropout=0.0)
        torch.manual_seed(3)
        extra = MLPClock(n, hidden=(16, 8), dropout=0.0, num_covariates=C, covariate_shift=shift)
        if residual:
            plain.zero_output(), extra.zero_output()
        for k, v in plain.state_dict().items():
            assert torch.equal(v, extra.state_dict()[k]), k
        assert torch.allclose(plain(x), extra(torch.cat([x, z], dim=1)), atol=1e-6)
    assert (extra.cov_in is not None) == shift
    with torch.no_grad():
        extra.cov_skip.fill_(1.0)
    assert not torch.allclose(plain(x), extra(torch.cat([x, z], dim=1)))


def test_gnn_covariate_skip_only():
    n, C = 10, 2
    torch.manual_seed(0)
    m = GNNClock(n, "gcn", hidden=8, dropout=0.0, num_covariates=C, covariate_shift=False).eval()
    assert m.cov_proj is None and m.cov_skip.shape == (C,)
    x, z = torch.randn(3, n), torch.randn(3, C)
    with torch.no_grad():
        m.cov_skip.copy_(torch.tensor([1.0, -2.0]))
    base = m(torch.cat([x, torch.zeros(3, C)], dim=1), ring(n))
    assert torch.allclose(m(torch.cat([x, z], dim=1), ring(n)) - base, z @ m.cov_skip, atol=1e-5)


def test_reliability_weights():
    r = np.array([0.25, 0.5, 1.0])
    T = reliability_weights(r, [0.0, 2.0], n_extra=1, device="cpu")
    A = torch.ones(2, 4)
    assert torch.equal(T[0.0](A), A)
    assert torch.allclose(T[2.0](A)[0], torch.tensor([0.0625, 0.25, 1.0, 1.0]))


def test_neighbor_smoothers():
    torch.manual_seed(0)
    n = 6
    A_tr = torch.randn(200, n)
    A_tr[:, 1] = -A_tr[:, 0] + 0.1 * torch.randn(200)            # node 1 anti-correlated with node 0
    ei = torch.tensor([[0, 1], [1, 0]])                             # only nodes 0 and 1 have a neighbor
    S = signed_norm_adjacency(ei, n, A_tr)
    m = np.ones(n)
    T = neighbor_smoothers(S, m, [0.0, 1.0], torch.cat([A_tr, torch.ones(200, 2)], dim=1))
    A = torch.cat([A_tr[:5], 7 * torch.ones(5, 2)], dim=1)
    assert torch.equal(T[0.0](A), A)
    out = T[1.0](A)
    # lam = 1, m = 1: node 0 becomes the sign-flipped value of node 1 (then restandardized)
    raw0 = -A[:, 1]
    sm = -A_tr[:, 1]
    assert torch.allclose(out[:, 0], (raw0 - sm.mean()) / sm.std(unbiased=False), atol=1e-5)
    # isolated nodes keep their values (up to restandardization) and covariates pass through
    c, s = A_tr[:, 3].mean(), A_tr[:, 3].std(unbiased=False)
    assert torch.allclose(out[:, 3], (A[:, 3] - c) / s, atol=1e-5)
    assert torch.equal(out[:, n:], A[:, n:])


def test_fit_enet_grid_coefficients_match_predictions():
    torch.manual_seed(1)
    n, p = 300, 8
    A = torch.randn(n, p)
    y = (A[:, 0] - 2 * A[:, 1] + 0.1 * torch.randn(n)).numpy()
    ei = ring(p)
    S = signed_norm_adjacency(ei, p, A[:240])
    transforms = neighbor_smoothers(S, np.linspace(0, 1, p), [0.0, 0.5], A[:240])
    predict, info = fit_enet_grid(A[:240], y[:240], A[240:], y[240:], transforms)
    assert info["best_option"] in (0.0, 0.5)
    lin = (A[240:] @ predict.coef_ + predict.intercept_).numpy()
    assert np.allclose(predict(A[240:]), lin, atol=1e-4)


def test_model_args_inputs():
    args = argparse.Namespace(cell="0", icc="none", lr=1e-3)
    a = model_args("gcn@icc=shuffled,cell=1", args)
    assert (a.icc, a.cell) == ("shuffled", "1")
    assert model_args("enet", argparse.Namespace(lr=1e-3)).icc == "none"     # defaults filled in
    with pytest.raises(ValueError):
        model_args("mlp@icc=real", args)
    with pytest.raises(ValueError):
        model_args("genet@cell=1", args)
    with pytest.raises(ValueError):
        model_args("gcn@icc=yes", args)
    assert model_args("gcn@cell=skip", args).cell == "skip"
    for bad in ("enet@cell=skip", "lgbm@cell=skip", "genet@cell=skip"):
        with pytest.raises(ValueError):
            model_args(bad, args)


def test_pna_controls_use_the_source_graph_degree_histogram():
    """PNA on the empty control: with its own histogram (all degrees 0) the amplification
    scaler divides by mean log(deg + 1) = 0 and the output is NaN; with the histogram of the
    co-methylation graph it is finite and the arms share the scaler constants."""
    from torch_geometric.utils import degree

    from train_gnn import GRAPHS, PNA_DEG_FROM

    n, B = 12, 4
    real = ring(n)
    empty = torch.empty(2, 0, dtype=torch.long)
    x = torch.randn(B, n)

    def out(ei, deg_from):
        torch.manual_seed(0)
        m = GNNClock(n, "pna", hidden=8, dropout=0.0, deg=torch.bincount(degree(deg_from[1], n, dtype=torch.long)))
        torch.nn.init.normal_(m.readout, std=0.1)              # readout starts at 0; make the graph part count
        return m.eval()(x, ei)

    assert torch.isnan(out(empty, empty)).any()
    assert torch.isfinite(out(empty, real)).all()
    assert not torch.allclose(out(empty, real), out(real, real))
    # every control graph kind maps to a graph that build_graphs always returns with it
    real_kinds = {"comethyl", "prior", "typed", "signed", "ageadj"}   # signed, ageadj: the push's (C7)
    assert set(PNA_DEG_FROM) == {g for g in GRAPHS if g not in real_kinds}
    assert set(PNA_DEG_FROM.values()) <= real_kinds
