"""Tests for the reference-based cell-composition deconvolution (src/cell_composition.py).

Mixtures simulated from a reference (plus noise and missing CpGs) must be
recovered within 0.05 per cell type at noise SD 0.02-0.03, and with mean
absolute error < 0.02 and max < 0.12 at noise SD 0.04 (the per-sample
uncertainty quoted in src/cell_composition.py). Tests that need the computage
wheel or the processed parquet files are skipped when those files are absent.

Run from ``Agent/``::

    C:\\venvs\\cs224w\\Scripts\\python.exe -m pytest -q tests/test_cell_composition.py
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cell_composition as cc  # noqa: E402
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


@pytest.mark.skipif(not WHEEL.exists(), reason="computage wheel not downloaded")
@pytest.mark.parametrize("name", list(REFERENCES))
def test_recovers_mixtures_real_reference_noise_004(name):
    """Noise SD 0.04 (about the residual RMSE of real bulk-blood samples): small mean error, bounded worst case."""
    ref = load_reference(name)
    if COMMON_CPGS.exists():
        common = set(COMMON_CPGS.read_text().split())
        ref = ref.loc[[c for c in ref.index if c in common]]
    R = ref.to_numpy()
    P, B = simulate(R, 300, noise=0.04, missing=0.05, seed=5)
    raw, _, _ = deconvolve(B, R)
    err = np.abs(raw / raw.sum(axis=1, keepdims=True) - P)
    assert err.mean() < 0.02, f"{name}: mean error {err.mean():.3f}"
    assert err.max() < 0.12, f"{name}: max error {err.max():.3f}"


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


def test_variant_fits_absorb_shift_and_sum_to_one():
    R = synthetic_reference()
    P, B = simulate(R, 40, noise=0.01, missing=0.0, seed=6)
    shifted = B - 0.05  # an additive shift of every beta, as on a miscalibrated array
    raw_i, _, rmse_i, offset = cc.deconvolve_with_offset(shifted, R)
    assert abs(np.median(offset) + 0.05) < 0.005 and np.abs(offset + 0.05).max() < 0.02  # offset found
    assert np.abs(raw_i / raw_i.sum(axis=1, keepdims=True) - P).max() < 0.05
    raw_plain, _, rmse_plain = deconvolve(shifted, R)
    assert (rmse_i < rmse_plain).all()  # the intercept fits the shifted data better
    raw_s, _, _ = deconvolve(shifted, R, model="sum_to_one")
    assert np.allclose(raw_s.sum(axis=1), 1, atol=1e-3) and (raw_s >= 0).all()
    with pytest.raises(ValueError):
        deconvolve(B, R, model="nope")


def test_marker_contrast_orders_neutrophil_rich_and_poor_samples():
    import pandas as pd
    R = synthetic_reference(300)
    ref = pd.DataFrame(R, columns=CELL_TYPES, index=[f"cg{i:08d}" for i in range(len(R))])
    ref.iloc[::7, :] = 0.85  # every 7th CpG: high in all types except neutrophils (hypo markers)
    ref.iloc[::7, 0] = 0.05
    hypo, hyper = cc.cell_markers(ref)
    assert len(hypo) > 10 and len(hyper) > 10 and not set(hypo) & set(hyper)
    pure = np.eye(len(CELL_TYPES))
    mixes = np.array([pure[0], [0.6, 0.05, 0.05, 0.15, 0.1, 0.05], [0.0, 0.15, 0.1, 0.4, 0.2, 0.15]])
    B = mixes @ ref.to_numpy().T
    c = cc.marker_contrast(B, ref)
    assert c[0] < c[1] < c[2] and c[0] < 0 < c[2]  # pure neutrophil < whole blood < PBMC
    assert np.allclose(cc.marker_contrast(B + 0.03, ref), c)  # an additive shift cancels
    B[1, :] = np.nan
    assert np.isnan(cc.marker_contrast(B, ref)[1])


def test_quality_flag():
    ok = cc.quality_flag([1.0, 0.85, 1.0, 1.15, np.nan], [0.03, 0.03, 0.09, 0.03, np.nan])
    assert ok.tolist() == [True, False, False, False, False]
    R = synthetic_reference()
    _, B = simulate(R, 10, noise=0.01, missing=0.0, seed=7)
    df = composition_frame(*deconvolve(B, R), index=np.arange(10))
    assert df["ok"].all()


@pytest.mark.skipif(not all(p.exists() for p in PARQUET.values()), reason="cell composition not computed")
@pytest.mark.parametrize("split", list(PARQUET))
def test_load_composition_quality(split):
    q = cc.load_composition_quality(split)
    comp = load_cell_composition(split)
    assert q.index.equals(comp.index) and q["ok"].dtype == bool
    assert {"raw_sum", "rmse", "ok"} <= set(q.columns)
    expected = cc.quality_flag(q["raw_sum"], q["rmse"])
    assert (q["ok"].to_numpy() == expected).all()
    assert not q.loc[comp[CELL_TYPES[0]].isna(), "ok"].any()  # no estimate -> not ok
    with pytest.raises(ValueError):
        cc.load_composition_quality(split, reference="nope")
