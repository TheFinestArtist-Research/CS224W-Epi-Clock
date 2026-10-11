"""Reading through memory maps with page release gives the same numbers as in-memory arrays."""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from baseline_elasticnet import nested_feature_stats, prepare_design  # noqa: E402
from build_bench_matrix import gather_columns  # noqa: E402
from memmap_pages import release_pages  # noqa: E402


def _matrices(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.random((1300, 700), dtype=np.float32)
    X[rng.random(X.shape) < 0.05] = np.nan
    np.save(tmp_path / "X.npy", X)
    return X, np.load(tmp_path / "X.npy", mmap_mode="r")


def test_release_pages_keeps_values(tmp_path):
    X, M = _matrices(tmp_path)
    before = np.asarray(M[:10])
    release_pages(M)
    release_pages(X)                       # not a memory map: no-op
    assert np.array_equal(before, np.asarray(M[:10]), equal_nan=True)


def test_memmap_paths_match_in_memory(tmp_path):
    X, M = _matrices(tmp_path)
    rng = np.random.default_rng(1)
    rows = rng.permutation(1300)[:1100]    # unsorted, more than one 512-row block
    cols = np.sort(rng.choice(700, 50, replace=False))
    fill = np.nanmean(X[rows][:, cols], axis=0)
    for dev in [None, "cuda"] if torch.cuda.is_available() else [None]:
        a = prepare_design(X, rows, cols, fill, device=dev)
        b = prepare_design(M, rows, cols, fill, device=dev)
        for u, v in zip(a, b):
            assert torch.equal(torch.as_tensor(u), torch.as_tensor(v))
    assert prepare_design(M, rows[:0], cols, fill, *a[1:])[0].shape == (0, 50)
    y = rng.normal(size=len(rows))
    inner = np.arange(len(rows)) % 3
    for u, v in zip(nested_feature_stats(X, rows, y, inner, chunk=128),
                    nested_feature_stats(M, rows, y, inner, chunk=128)):
        assert np.array_equal(u, v)
    assert np.array_equal(gather_columns(X, cols, chunk=100), gather_columns(M, cols, chunk=100), equal_nan=True)
