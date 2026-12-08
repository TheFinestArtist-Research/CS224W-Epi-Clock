"""Checks of the closed-form bounds in src/graph_limits_sim_zr.py (synthetic data, no data folder)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import graph_limits_sim_zr as sim  # noqa: E402


def test_cohort_context_bound_is_not_above_the_per_sample_bound():
    """V_inf <= V1 for several batch strengths (more information cannot raise the Bayes risk)."""
    for sb in (0.0, 0.5, 1.0, 2.0):
        mod = sim.make_model(50, sb, np.random.default_rng(1))
        v1, v_inf, _ = sim.bounds(mod, 1.0, 1.0)
        assert 0 < v_inf <= v1 + 1e-12


def test_bayes_linear_predictor_reaches_v1_on_new_cohorts():
    """The linear f* scored on many new cohorts has MSE close to V1 (Proposition 1 is tight)."""
    rng = np.random.default_rng(2)
    mod = sim.make_model(50, 0.5, rng)
    v1, _, w = sim.bounds(mod, 1.0, 1.0)
    X, t, _ = sim.sample(mod, 3000, 4, 1.0, 1.0, rng)
    assert abs(np.mean((X @ w - t) ** 2) - v1) < 0.05 * v1


def test_no_predictor_of_one_sample_beats_v1_here():
    """A ridge fit on a huge training set (close to the population fit) does not go below V1."""
    from sklearn.linear_model import Ridge

    rng = np.random.default_rng(3)
    mod = sim.make_model(50, 1.0, rng)
    v1, _, _ = sim.bounds(mod, 1.0, 1.0)
    Xtr, ttr, _ = sim.sample(mod, 2000, 5, 1.0, 1.0, rng)
    Xte, tte, _ = sim.sample(mod, 2000, 5, 1.0, 1.0, rng)
    mse = np.mean((Ridge(alpha=1.0).fit(Xtr, ttr).predict(Xte) - tte) ** 2)
    assert mse > 0.95 * v1


def test_centre_removes_cohort_means():
    """centre() leaves every cohort with column means of zero."""
    X = np.arange(12, dtype=float).reshape(6, 2)
    g = np.array([0, 0, 1, 1, 1, 2])
    Z = sim.centre(X, g)
    for c in np.unique(g):
        assert np.allclose(Z[g == c].mean(0), 0)
