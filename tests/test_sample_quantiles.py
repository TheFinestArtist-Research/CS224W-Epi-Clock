"""Tests for per-sample quantile normalization."""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sample_quantiles import QuantileNormalizer, quantile_map, row_quantiles  # noqa: E402


def test_row_quantiles_match_numpy_and_skip_nan():
    rng = np.random.default_rng(0)
    X = rng.beta(2, 5, size=(4, 500)).astype(np.float32)
    X[1, :50] = np.nan
    Q = row_quantiles(torch.from_numpy(X), grid=11).numpy()
    for i in range(4):
        ref = np.quantile(X[i][~np.isnan(X[i])], np.linspace(0, 1, 11))
        assert np.allclose(Q[i], ref, atol=1e-6)


def test_quantile_map_identity_and_shift_removal():
    rng = np.random.default_rng(1)
    base = rng.beta(0.5, 0.5, size=(3, 4000))
    X = torch.as_tensor(np.stack([base[0], base[1], 0.8 * base[2]]))   # sample 2: compressed scale
    Q = row_quantiles(X, grid=1001).double()
    # mapping a sample onto its own quantile function is (almost) the identity
    out = quantile_map(X[:1], Q[:1], Q[0])
    assert torch.allclose(out, X[:1], atol=2e-3)
    # after normalization to a common target, the compressed sample has the target's distribution
    target = Q[:2].mean(dim=0)
    out = quantile_map(X, Q, target)
    q_after = torch.quantile(out[2], torch.tensor([0.1, 0.5, 0.9], dtype=out.dtype))
    q_target = target[[100, 500, 900]]
    assert torch.allclose(q_after, q_target, atol=5e-3)
    # NaN stays NaN; ranks within a sample are kept
    V = X[:, :10].clone()
    V[0, 3] = float("nan")
    out = quantile_map(V, Q, target)
    assert torch.isnan(out[0, 3]) and not torch.isnan(out[0, :3]).any()
    order_in, order_out = torch.argsort(V[2]), torch.argsort(out[2])
    assert torch.equal(order_in, order_out)


def test_normalizer_target_uses_fit_rows_only():
    Q = np.stack([np.linspace(0, 1, 5), np.linspace(0, 0.5, 5), np.linspace(0.5, 1, 5)]).astype(np.float32)
    norm = QuantileNormalizer(Q, fit_rows=np.array([0, 1]))
    assert np.allclose(norm.target.numpy(), (Q[0] + Q[1]) / 2)
    out = norm(torch.tensor([[0.25, 0.75]], dtype=torch.float64), np.array([2]))
    # 0.25 lies below sample 2's minimum (0.5) -> target minimum; 0.75 is its median -> target median
    assert torch.allclose(out, torch.tensor([[0.0, norm.target[2].item()]], dtype=torch.float64))
