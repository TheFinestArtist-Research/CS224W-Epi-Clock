"""Tests of ``src/laplacian_check_zr.py`` on small synthetic data (no data folder needed).

Run from the repo root::

    python -m pytest tests/test_laplacian_check_zr.py -q
"""

import argparse

import numpy as np
import pytest
import torch

import laplacian_check_zr as lc


def test_between_fraction_matches_a_hand_computed_value():
    """Two groups with means 0 and 2 and within-group spread 1: eta^2 = 1 / (1 + 1) = 0.5."""
    Z = np.array([[-1.0], [1.0], [1.0], [3.0]])
    groups = np.array(["a", "a", "b", "b"])
    assert lc.between_fraction(Z, groups)[0] == pytest.approx(0.5)
    assert np.isnan(lc.between_fraction(np.ones((4, 1)), groups)[0])     # constant column


def test_neighbor_mean_on_a_path_graph_and_an_isolated_node():
    """Path 0-1-2 plus isolated node 3: node 1 averages nodes 0 and 2; node 3 has no neighbours."""
    A = torch.tensor([[1.0, 2.0, 5.0, 7.0]], dtype=torch.float64)
    ei = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
    M, iso = lc.neighbor_mean(A, ei)
    assert M[0].tolist() == pytest.approx([2.0, 3.0, 2.0, 0.0])
    assert iso.tolist() == [False, False, False, True]


def test_difference_removes_an_offset_shared_by_neighbours():
    """Each study shifts two connected CpGs by the same amount: their mean keeps it, the difference not."""
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(6), 50)
    offset = np.array([-6.0, -3.0, 0.0, 3.0, 6.0, 9.0])[groups]       # between-study sd ~5, noise sd 1
    A = torch.as_tensor(np.column_stack([offset + rng.normal(0, 1, 300), offset + rng.normal(0, 1, 300)]))
    ei = torch.tensor([[0, 1], [1, 0]])
    M, _ = lc.neighbor_mean(A, ei)
    assert lc.between_fraction(M.numpy(), groups)[0] > 0.8
    assert lc.between_fraction((A - M).numpy(), groups)[0] < 0.1


def test_center_within_zeroes_each_group_mean():
    """After centring, every group's column means are 0."""
    A = torch.arange(12, dtype=torch.float64).reshape(6, 2)
    groups = np.array([0, 0, 0, 1, 1, 1])
    C = lc.center_within(A, groups)
    for g in (0, 1):
        assert C[groups == g].mean(dim=0).abs().max() < 1e-12


def toy_world(n_cohorts=24, per=20, p=60, seed=0):
    """Synthetic beta matrix with age signal, cohort offsets and correlated CpG blocks."""
    rng = np.random.default_rng(seed)
    cohorts = np.repeat([f"c{i}" for i in range(n_cohorts)], per)
    n = len(cohorts)
    age = rng.uniform(1, 90, n)
    off = rng.normal(0, 0.05, (n_cohorts, p))[np.repeat(np.arange(n_cohorts), per)]
    block = rng.normal(0, 1, (n, p // 6)).repeat(6, axis=1)               # 6 CpGs share a factor
    X = 0.5 + 0.002 * age[:, None] * (np.arange(p) % 3 == 0) + off + 0.03 * block + rng.normal(0, 0.02, (n, p))
    fold_ids = np.repeat(np.arange(n_cohorts) % 4, per)
    donors = np.array([f"d{i}" for i in range(n)])
    return X.astype(np.float32), age, cohorts, donors, fold_ids


def args_for_test():
    """Small settings so the toy run takes a few seconds."""
    return argparse.Namespace(k=40, max_missing=0.10, threshold=0.3, max_degree=5, l1_ratio=0.5, n_alphas=5,
                              cv_folds=3, max_iter=500, jobs=1)


def test_fold_check_never_reads_the_outer_test_fold():
    """Poison the test-fold rows with NaN and inf: every output must stay finite and unchanged."""
    X, age, cohorts, donors, fold_ids = toy_world()
    share, mae = lc.fold_check(X, age, cohorts, donors, fold_ids, 0, 1, args_for_test())
    Xp, agep = X.copy(), age.copy()
    Xp[fold_ids == 1] = np.inf
    agep[fold_ids == 1] = np.nan
    share_p, mae_p = lc.fold_check(Xp, agep, cohorts, donors, fold_ids, 0, 1, args_for_test())
    assert [r["share_median"] for r in share] == [r["share_median"] for r in share_p]
    assert [r["val_mae"] for r in mae] == [r["val_mae"] for r in mae_p]
    assert all(np.isfinite(r["val_mae"]) for r in mae)
    assert {r["features"] for r in mae} == {"x"} | {f"x+diff_{g}" for g in lc.GRAPHS}
    assert {(r["graph"], r["feature"]) for r in share} == (
        {("none", "x")} | {(g, f) for g in lc.GRAPHS for f in ("mean", "diff")})


def test_main_refuses_an_existing_output_folder(tmp_path, monkeypatch):
    """A results folder that already exists stops the run before any data is loaded."""
    monkeypatch.setattr(lc, "RESULTS_DIR", tmp_path)
    (tmp_path / "laplacian_check_zr_x").mkdir()
    monkeypatch.setattr("sys.argv", ["laplacian_check_zr.py", "--out-tag", "_x"])
    with pytest.raises(SystemExit, match="exists"):
        lc.main()
