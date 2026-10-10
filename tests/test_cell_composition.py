"""Tests for the reference-based cell-composition deconvolution (src/cell_composition.py).

Mixtures simulated from a reference (plus noise and missing CpGs) must be
recovered within 0.05 per cell type. Tests that need the computage wheel or
the processed parquet files are skipped when those files are absent.

Run from ``Agent/``::

    C:\\venvs\\cs224w\\Scripts\\python.exe -m pytest -q tests/test_cell_composition.py
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cell_composition import (CELL_TYPES, PARQUET, REFERENCES, composition_frame,  # noqa: E402
                              deconvolve, load_cell_composition, load_reference)
from config import PROCESSED_DIR  # noqa: E402
from reference_clocks import WHEEL  # noqa: E402

COMMON_CPGS = PROCESSED_DIR / "train_common_cpgs.txt"


def simulate(R: np.ndarray, n: int, noise: float, missing: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Mixtures b = R p + noise with p from a Dirichlet (whole-blood-like and PBMC-like), some CpGs NaN."""
    rng = np.random.default_rng(seed)
    wb = rng.dirichlet([30, 5, 3, 8, 5, 4], size=n // 2)      # neutrophil-rich (order = CELL_TYPES)
    pbmc = rng.dirichlet([0.3, 5, 6, 20, 12, 8], size=n - n // 2)  # almost no neutrophils
    P = np.vstack([wb, pbmc])
    B = np.clip(P @ R.T + rng.normal(0, noise, size=(n, R.shape[0])), 0, 1)
    B[rng.random(B.shape) < missing] = np.nan
    return P, B


def synthetic_reference(m: int = 300, seed: int = 0) -> np.ndarray:
    """A reference with m CpGs; each CpG is high (or low) in one marker cell type."""
    rng = np.random.default_rng(seed)
    R = rng.uniform(0.05, 0.25, size=(m, len(CELL_TYPES)))
    for j in range(m):
        R[j, j % len(CELL_TYPES)] = rng.uniform(0.7, 0.95)
    return R


def test_recovers_mixtures_synthetic_reference():
    R = synthetic_reference()
    P, B = simulate(R, 200, noise=0.03, missing=0.05, seed=1)
    raw, n_used, rmse = deconvolve(B, R)
    df = composition_frame(raw, n_used, rmse, index=np.arange(len(B)))
    assert np.abs(df[CELL_TYPES].to_numpy() - P).max() < 0.05
    assert np.abs(df["raw_sum"] - 1).max() < 0.05
    assert np.allclose(df[CELL_TYPES].sum(axis=1), 1)
    assert (df["rmse"] < 0.05).all() and (df["n_cpgs"] < R.shape[0]).all()


@pytest.mark.skipif(not WHEEL.exists(), reason="computage wheel not downloaded")
@pytest.mark.parametrize("name", list(REFERENCES))
def test_recovers_mixtures_real_reference_on_common_cpgs(name):
    ref = load_reference(name)
    if COMMON_CPGS.exists():  # the CpGs we actually use (113 Salas, 222 Reinius)
        common = set(COMMON_CPGS.read_text().split())
        ref = ref.loc[[c for c in ref.index if c in common]]
    R = ref.to_numpy()
    P, B = simulate(R, 300, noise=0.02, missing=0.05, seed=2)
    raw, n_used, rmse = deconvolve(B, R)
    err = np.abs(raw / raw.sum(axis=1, keepdims=True) - P)
    assert err.max() < 0.05, f"{name}: max error {err.max():.3f}"


def test_nan_cpgs_are_skipped_not_imputed():
    R = synthetic_reference(120)
    _, B = simulate(R, 4, noise=0.02, missing=0.0, seed=3)
    keep = np.ones(R.shape[0], bool)
    keep[::7] = False
    B_nan = B.copy()
    B_nan[:, ~keep] = np.nan
    raw_nan, n_nan, _ = deconvolve(B_nan, R)
    raw_drop, _, _ = deconvolve(B[:, keep], R[keep])
    assert np.allclose(raw_nan, raw_drop) and (n_nan == keep.sum()).all()


def test_too_few_cpgs_give_nan():
    R = synthetic_reference(60)
    _, B = simulate(R, 2, noise=0.02, missing=0.0, seed=4)
    B[0, 20:] = np.nan  # 20 usable CpGs < MIN_CPGS
    raw, n_used, rmse = deconvolve(B, R, min_cpgs=50)
    assert np.isnan(raw[0]).all() and np.isnan(rmse[0]) and n_used[0] == 20
    assert np.isfinite(raw[1]).all()
    assert (raw[1] >= 0).all()


@pytest.mark.skipif(not all(p.exists() for p in PARQUET.values()), reason="cell composition not computed")
@pytest.mark.parametrize("split", list(PARQUET))
def test_load_cell_composition(split):
    df = load_cell_composition(split)
    assert list(df.columns) == CELL_TYPES and df.index.is_unique
    ok = df.dropna()
    assert len(ok) > 0.95 * len(df)
    assert ((ok >= 0) & (ok <= 1)).all().all()
    assert np.allclose(ok.sum(axis=1), 1, atol=1e-4)
