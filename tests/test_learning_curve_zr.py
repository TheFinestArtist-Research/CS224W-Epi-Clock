"""Toy-data tests for the zr learning-curve script (no data folder)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

import learning_curve_zr as lc
from baseline_elasticnet import nested_feature_stats


def toy(seed: int = 0):
    """30 cohorts of 10 samples with an age signal, a cohort offset and some missing values."""
    rng = np.random.default_rng(seed)
    n_coh, per, p = 30, 10, 200
    cohorts = np.repeat(np.arange(n_coh), per)
    age = rng.uniform(20, 80, n_coh * per)
    w = rng.normal(0, 0.01, p)
    X = 0.5 + np.outer(age - 50, w) + rng.normal(0, 0.03, (n_coh, p))[cohorts] + rng.normal(0, 0.05, (len(age), p))
    X = X.astype(np.float32)
    X[rng.random(X.shape) < 0.02] = np.nan
    return X, age, cohorts.astype(str), np.arange(len(age)).astype(str), cohorts % 3


ARGS = SimpleNamespace(fractions=[0.35, 0.7, 1.0], k=30, pool=100, max_missing=0.1, n_alphas=5, cv_folds=3,
                       max_iter=500, jobs=1)


def test_run_cell_never_reads_the_outer_test_fold():
    """Outer-test rows set to inf (ages NaN) give identical rows; all three curves are present."""
    X, age, cohorts, donors, fold_ids = toy()
    a = pd.DataFrame(lc.run_cell(X, age, cohorts, donors, fold_ids, 0, 0, ARGS))
    X2, age2 = X.copy(), age.copy()
    X2[fold_ids == 0], age2[fold_ids == 0] = np.inf, np.nan
    b = pd.DataFrame(lc.run_cell(X2, age2, cohorts, donors, fold_ids, 0, 0, ARGS))
    assert a.equals(b)
    assert set(a["mode"]) == set(lc.MODES)
    full = a[a["fraction"] == 1.0].set_index("mode")
    assert full.loc["rows", "n_train"] == full.loc["cohorts", "n_train"]     # all cohorts = all rows
    assert (a.groupby("mode")["n_train"].apply(lambda s: s.is_monotonic_increasing)).all()


def test_screen_matches_nested_feature_stats():
    """The in-memory screen ranks CpGs by the same imputed Pearson r as the pipeline."""
    X, age, *_ = toy(1)
    rows = np.arange(200)
    y = age[rows]
    miss, _, corr = nested_feature_stats(X, rows, y, np.arange(len(rows)) % 2)
    top, _ = lc.screen(X[rows].astype(np.float64), y, 25, 0.1)
    ok = np.flatnonzero(miss[-1] <= 0.1)
    ref = np.sort(ok[np.argsort(-np.abs(corr[-1][ok]), kind="stable")[:25]])
    assert np.array_equal(top, ref)


def test_fit_curve_recovers_a_known_power_law():
    """A noiseless a + b n^-c curve gives back its asymptote and the 2x prediction."""
    n = np.array([500, 1000, 1800, 2500, 3500, 5000], float)
    mae = lc.power_law(n, 2.4, 60.0, 0.6)
    f = lc.fit_curve(n, mae)
    assert abs(f["a"] - 2.4) < 1e-3 and abs(f["c"] - 0.6) < 1e-3
    assert abs(f["mae_at_2x"] - lc.power_law(10_000, 2.4, 60.0, 0.6)) < 1e-3
