"""Fast unit tests for the data, split, metric, and ElasticNet helpers.

Run from ``Agent/``::

    C:\\venvs\\cs224w\\Scripts\\python.exe -m pytest -q tests
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from baseline_elasticnet import nested_feature_stats, prepare_design, top_k  # noqa: E402
from data import cpg_row_map, horvath_inverse, horvath_transform, load_meta, proxy_donor_ids  # noqa: E402
from metrics import regression_metrics  # noqa: E402
from splits import group_folds, random_folds  # noqa: E402


def test_horvath_transform_roundtrip_and_continuity():
    ages = np.array([0.0, 0.02, 1.0, 10.0, 19.999, 20.0, 20.001, 45.0, 102.0])
    assert np.allclose(horvath_inverse(horvath_transform(ages)), ages)
    # continuous at the adult age (both branches give 0 at age 20)
    assert abs(horvath_transform(np.array([20.0]))[0]) < 1e-12
    assert np.all(np.diff(horvath_transform(np.linspace(0, 100, 1001))) > 0)  # monotone


def test_random_folds_balanced_and_deterministic():
    f1, f2 = random_folds(103, 5, seed=1), random_folds(103, 5, seed=1)
    assert np.array_equal(f1, f2)
    counts = np.bincount(f1)
    assert counts.max() - counts.min() <= 1 and counts.sum() == 103
    assert not np.array_equal(f1, random_folds(103, 5, seed=2))


def test_group_folds_keep_groups_together_and_balance():
    rng = np.random.default_rng(0)
    sizes = rng.integers(5, 300, size=40)
    groups = np.repeat([f"G{i}" for i in range(40)], sizes)
    for seed in range(3):
        f = group_folds(groups, 5, seed=seed)
        df = pd.DataFrame({"g": groups, "f": f})
        assert df.groupby("g").f.nunique().max() == 1  # no group split across folds
        load = np.bincount(f, minlength=5)
        assert load.max() <= 1.25 * len(groups) / 5
        assert np.array_equal(f, group_folds(groups, 5, seed=seed))  # deterministic


def test_regression_metrics_known_values():
    m = regression_metrics([10, 20, 30, 40], [12, 18, 33, 40])
    assert m["mae"] == pytest.approx(7 / 4)
    assert m["medae"] == pytest.approx(2.0)
    assert m["bias"] == pytest.approx(1.0)  # median of [2, -2, 3, 0]
    assert m["mean_error"] == pytest.approx(0.75)


def test_cpg_row_map_epicv2_rules():
    ids = ["cg01", "cg02_TC21", "cg02", "cg03_BC21", "cg03_TC11", "ch.1.2", "rs123", "ctl_x"]
    rows = cpg_row_map(ids)
    assert rows == {"cg01": [0], "cg02": [2], "cg03": [3, 4]}  # plain row wins; replicates averaged


def _reference_stats(X, rows, y):
    sub = pd.DataFrame(X[rows].astype(np.float64))
    filled = sub.fillna(sub.mean())
    corr = filled.apply(lambda c: np.corrcoef(c, y)[0, 1] if c.std() > 0 else 0.0).to_numpy()
    return sub.isna().mean().to_numpy(), sub.mean().to_numpy(), corr


def test_nested_feature_stats_matches_reference():
    rng = np.random.default_rng(0)
    X = rng.random((200, 37)).astype(np.float32)
    X[rng.random(X.shape) < 0.05] = np.nan
    X[:, 5] = 0.3  # constant column
    rows = np.sort(rng.choice(200, 150, replace=False))
    y = rng.normal(size=150)
    inner = rng.permutation(150) % 4
    miss, mean, corr = nested_feature_stats(X, rows, y, inner, chunk=8)  # small chunks test boundaries
    m_ref, mean_ref, c_ref = _reference_stats(X, rows, y)  # all outer-training rows = last subset
    assert np.allclose(miss[-1], m_ref) and np.allclose(mean, mean_ref) and np.allclose(corr[-1], c_ref)
    for k in range(4):  # inner-training subset k = rows not in inner fold k
        keep = inner != k
        m_k, _, c_k = _reference_stats(X, rows[keep], y[keep])
        assert np.allclose(miss[k], m_k) and np.allclose(corr[k], c_k)
    assert np.all(corr[:, 5] == 0.0)


def test_top_k_respects_missing_filter():
    miss = np.array([0.0, 0.5, 0.0, 0.0])
    corr = np.array([0.1, 0.9, -0.8, 0.3])
    assert list(top_k(miss, corr, 2, max_missing=0.1)) == [2, 3]


def test_donor_ids_group_multi_celltype_studies():
    meta = pd.DataFrame({"DatasetID": ["GSE59065", "GSE59065", "GSE59065", "GSE1"],
                         "Age": [40.0, 40.0, 41.0, 40.0], "Gender": ["F", "F", "F", "F"]},
                        index=["a", "b", "c", "d"])
    d = proxy_donor_ids(meta)
    assert d[0] == d[1] and d[0] != d[2] and d[3] == "d"


def test_load_meta_unique_ids_and_celltypes():
    for split in ("train", "benchmark"):
        try:
            m = load_meta(split)
        except FileNotFoundError:
            pytest.skip("meta files not downloaded")
        assert m.index.is_unique
        assert not m.CellType.str.contains(r"T-cells|B-cells|CD4 \+T").any()


def test_prepare_design_uses_training_statistics():
    rng = np.random.default_rng(1)
    X = rng.random((50, 6)).astype(np.float32)
    X[3, 2] = np.nan
    X[40, 4] = np.nan
    tr, te, cols = np.arange(30), np.arange(30, 50), np.array([1, 2, 4])
    fill = np.nanmean(X[tr][:, cols].astype(np.float64), axis=0)
    A_tr, center, scale = prepare_design(X, tr, cols, fill)
    A_te, _, _ = prepare_design(X, te, cols, fill, center, scale)
    assert np.allclose(A_tr.mean(0), 0) and np.allclose(A_tr.std(0), 1)
    ref_te = X[te][:, cols].astype(np.float64)
    ref_te = np.where(np.isnan(ref_te), fill, ref_te)
    assert np.allclose(A_te, (ref_te - center) / scale)


@pytest.mark.parametrize("batched", [True, False])
def test_gpu_elasticnet_matches_sklearn(batched):
    torch = pytest.importorskip("torch")
    from sklearn.linear_model import ElasticNetCV

    from enet_gpu import ElasticNetCVGPU

    rng = np.random.default_rng(0)
    n, p = 300, 120
    X = rng.normal(size=(n, p))
    X[:, :10] += rng.normal(size=(n, 1))  # correlated block
    w = np.zeros(p)
    w[:8] = rng.normal(size=8)
    y = X @ w + 0.5 * rng.normal(size=n)
    folds = rng.permutation(n) % 5
    cv = [(np.flatnonzero(folds != k), np.flatnonzero(folds == k)) for k in range(5)]
    sk = ElasticNetCV(l1_ratio=0.5, alphas=30, cv=cv, tol=1e-6, max_iter=100000).fit(X, y)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gp = ElasticNetCVGPU(l1_ratio=0.5, n_alphas=30, cv=cv, tol=1e-6, device=device,
                         dtype=torch.float64, batched=batched).fit(X, y)
    assert np.allclose(sk.alphas_, gp.alphas_, rtol=1e-6)
    assert np.allclose(sk.mse_path_, gp.mse_path_, rtol=1e-3)
    assert sk.alpha_ == pytest.approx(gp.alpha_)
    assert np.allclose(sk.coef_, gp.coef_, atol=1e-3)
    assert np.allclose(sk.predict(X), gp.predict(X), atol=1e-3)


def test_gpu_feature_masks_match_sklearn_on_column_subset():
    """Masking every fold to the same columns S equals fitting on X[:, S]."""
    torch = pytest.importorskip("torch")
    from sklearn.linear_model import ElasticNetCV

    from enet_gpu import ElasticNetCVGPU

    rng = np.random.default_rng(1)
    n, p = 250, 60
    X = rng.normal(size=(n, p))
    y = X[:, :5] @ rng.normal(size=5) + 0.5 * rng.normal(size=n)
    S = np.sort(rng.choice(p, 25, replace=False))
    folds = rng.permutation(n) % 5
    cv = [(np.flatnonzero(folds != k), np.flatnonzero(folds == k)) for k in range(5)]
    sk = ElasticNetCV(l1_ratio=0.5, alphas=25, cv=cv, tol=1e-6, max_iter=100000).fit(X[:, S], y)
    masks = np.zeros((p, 6), dtype=bool)
    masks[S] = True
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gp = ElasticNetCVGPU(l1_ratio=0.5, n_alphas=25, cv=cv, tol=1e-6, device=device,
                         dtype=torch.float64).fit(X, y, feature_masks=masks)
    assert np.allclose(sk.alphas_, gp.alphas_, rtol=1e-6)
    assert sk.alpha_ == pytest.approx(gp.alpha_)
    assert np.all(gp.coef_[np.setdiff1d(np.arange(p), S)] == 0)
    assert np.allclose(sk.coef_, gp.coef_[S], atol=1e-3)


def test_correlation_graph_links_correlated_features_only():
    torch = pytest.importorskip("torch")
    from graphs import CorrelationGraph

    g = torch.Generator().manual_seed(0)
    base = torch.randn(500, 3, generator=g)
    noise = 0.3 * torch.randn(500, 6, generator=g)
    X = torch.cat([base[:, [0, 0, 1, 1, 2, 2]] + noise, torch.randn(500, 4, generator=g)], dim=1)  # 10 features
    graph = CorrelationGraph(threshold=0.5, max_degree=3).fit(X)
    pairs = {tuple(e) for e in graph.edge_index_.T.tolist()}
    assert pairs == {(0, 1), (1, 0), (2, 3), (3, 2), (4, 5), (5, 4)}
    assert torch.all(graph.edge_weight_ > 0.5)


def test_random_graph_controls():
    torch = pytest.importorskip("torch")
    from torch_geometric.utils import to_undirected

    from graphs import graph_stats, random_graph_like, rewire_degree_preserving

    g = torch.Generator().manual_seed(1)
    ei = to_undirected(torch.randint(0, 200, (2, 600), generator=g), num_nodes=200)
    ei = ei[:, ei[0] != ei[1]]
    rew = rewire_degree_preserving(ei, 200, seed=0)
    deg = lambda e: torch.bincount(e[0], minlength=200)  # noqa: E731
    assert torch.equal(deg(ei), deg(rew))                      # same degree of every node
    assert {tuple(x) for x in rew.T.tolist()} != {tuple(x) for x in ei.T.tolist()}
    er = random_graph_like(ei, 200, seed=0)
    m, m_er = graph_stats(ei, 200)["n_edges"], graph_stats(er, 200)["n_edges"]
    assert abs(m_er - m) < 0.2 * m                             # same expected edge count


def test_zero_output_models_start_at_zero():
    torch = pytest.importorskip("torch")
    from gnn_models import GCNClock, MLPClock

    x = torch.randn(4, 30)
    ei = torch.tensor([[0, 1], [1, 0]])
    assert torch.all(GCNClock(30, hidden=8).zero_output()(x, ei) == 0)
    assert torch.all(MLPClock(30).zero_output()(x) == 0)
