"""Synthetic unit tests (no Data folder required) for Tracks 1-4 final push runners."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bio_module_deconf_ac import (
    BipartiteModuleClock,
    age_conditioned_cohort_penalty,
    rewire_bipartite_incidence,
)
from cross_platform_prop_ac import (
    MaskDenoisingMLP,
    MaskGraphImputer,
    build_signed_laplacian,
    evaluate_masked_split,
    fit_spd_gmrf_on_support,
    solve_conditional_system,
)
from final_push_common_ac import (
    ROTATION_VAL_GROUPS,
    SupportSubsetWrapper,
    atomic_write_csv,
    cohort_mean_mae,
    fit_nn_cohort_select,
    fit_ridge_grouped_cv,
    mark_unit_done,
    prepare_inner_unit,
    prepare_or_resume_run_dir,
    verify_bundle_reload,
)
from gnn_models import GNNClock, MLPClock
from graphs import rewire_degree_preserving
from train_gnn import predict_nn


def _make_toy_dataset(n_cohorts: int = 30, per_cohort: int = 6, n_cpgs: int = 60, seed: int = 42):
    rng = np.random.default_rng(seed)
    n = n_cohorts * per_cohort
    cohorts = np.repeat([f"C{c:02d}" for c in range(n_cohorts)], per_cohort)
    donors = np.array([f"D{i:04d}" for i in range(n)])
    age = rng.uniform(20.0, 80.0, size=n)
    # Create beta values in (0.05, 0.95) with signal on first 10 CpGs
    X = np.clip(0.5 + 0.003 * (age[:, None] - 50.0) * (np.arange(n_cpgs) < 10) + rng.normal(0.0, 0.05, size=(n, n_cpgs)), 0.02, 0.98).astype(np.float32)
    cpg_names = [f"cg{j:08d}" for j in range(n_cpgs)]
    samples = pd.DataFrame(
        {"DatasetID": cohorts, "Platform": "450K", "CellType": "Whole blood", "Age": age},
        index=[f"S{i:04d}" for i in range(n)],
    )
    # 5 outer LSO folds over the 12 cohorts
    cohort_to_fold = {f"C{c:02d}": c % 5 for c in range(n_cohorts)}
    folds = pd.DataFrame(
        {"lso_s0": [cohort_to_fold[c] for c in cohorts]},
        index=samples.index,
    )
    return X, cpg_names, samples, cohorts, donors, folds


def test_inner_unit_outer_blindness_and_five_rotations():
    """Outer-test rows are never read, and scoring group 1 is fixed and disjoint across all 5 rotations."""
    X, cpg_names, samples, cohorts, donors, folds = _make_toy_dataset()
    X_poison = X.copy()
    samples_poison = samples.copy()
    te_mask = folds["lso_s0"].to_numpy() == 0
    X_poison[te_mask] = np.inf
    samples_poison.loc[samples_poison.index[te_mask], "Age"] = np.nan

    prep_clean, parts_clean = prepare_inner_unit(
        X, cpg_names, samples, cohorts, donors, folds, fold_seed=0, outer_fold=0, val_group=0, k=30, device="cpu"
    )
    prep_pois, parts_pois = prepare_inner_unit(
        X_poison, cpg_names, samples_poison, cohorts, donors, folds, fold_seed=0, outer_fold=0, val_group=0, k=30, device="cpu"
    )
    assert np.array_equal(prep_clean.cols, prep_pois.cols)
    assert torch.allclose(prep_clean.A_tr, prep_pois.A_tr)
    assert np.allclose(prep_clean.base["sc"], prep_pois.base["sc"])

    sc_ref = parts_clean["sc"]
    val_union = set()
    for vg in ROTATION_VAL_GROUPS:
        _, p_rot = prepare_inner_unit(
            X, cpg_names, samples, cohorts, donors, folds, fold_seed=0, outer_fold=0, val_group=vg, k=30, device="cpu"
        )
        assert np.array_equal(p_rot["sc"], sc_ref)
        assert len(set(p_rot["sc"]) & set(p_rot["va"])) == 0
        assert len(set(p_rot["sc"]) & set(p_rot["fit"])) == 0
        val_union |= set(p_rot["va"].tolist())
    # Every non-scoring outer-train row appears in validation in exactly one of the 5 rotations
    tr_non_sc = set(np.flatnonzero(~te_mask).tolist()) - set(sc_ref.tolist())
    assert val_union == tr_non_sc


def test_signed_laplacian_clamping_and_disconnected_prior_mean():
    """Observed nodes stay clamped and disconnected unknown components return exact 0.0 (prior mean)."""
    # Component A: nodes 0-1 (edge w = -0.8, signed negative correlation); Component B: nodes 2-3 (no observed node)
    ei = torch.tensor([[0, 1, 2, 3], [1, 0, 3, 2]], dtype=torch.long)
    ew = torch.tensor([-0.8, -0.8, 0.7, 0.7], dtype=torch.float64)
    L_sig = build_signed_laplacian(ei, ew, num_nodes=4)
    eigvals = np.linalg.eigvalsh(L_sig)
    assert np.min(eigvals) >= -1e-12, "Signed Laplacian must be PSD"

    z_obs = np.array([[2.0, 0.0, 0.0, 0.0]], dtype=np.float64)
    obs_mask = np.array([[True, False, False, False]], dtype=bool)
    z_hat = solve_conditional_system(L_sig + 0.1 * np.eye(4), z_obs, obs_mask)

    assert np.isclose(z_hat[0, 0], 2.0), "Observed node must remain clamped"
    assert z_hat[0, 1] < 0.0, "Negative correlation edge must propagate negative standardized value"
    assert np.isclose(z_hat[0, 2], 0.0, atol=1e-12) and np.isclose(z_hat[0, 3], 0.0, atol=1e-12), (
        "Disconnected unknown component must return exact 0.0 prior mean"
    )


def test_finite_withheld_mse_ignores_natural_nans():
    """Naturally missing raw entries are excluded from observed inputs and withheld MSE denominators."""
    raw = np.array(
        [
            [0.2, 0.6, np.nan, 0.8],
            [0.3, np.nan, 0.5, 0.7],
        ],
        dtype=np.float64,
    )
    panel_mask = np.array([True, True, False, False], dtype=bool)  # cols 0,1 on panel; cols 2,3 off panel
    center = np.array([0.25, 0.6, 0.5, 0.75], dtype=np.float64)
    scale = np.array([0.1, 0.1, 0.1, 0.1], dtype=np.float64)
    S_idx = np.array([1, 2, 3], dtype=np.int64)
    # Row 0: col 2 is NaN (off-panel, NOT counted), col 3 is 0.8 (withheld finite -> counted: 1)
    # Row 1: col 1 is NaN (on-panel, NOT observed!), col 2 is 0.5 & col 3 is 0.7 (withheld finite -> counted: 2)
    z_hat = np.zeros_like(raw)
    ev = evaluate_masked_split(
        z_hat,
        raw,
        panel_mask,
        center,
        scale,
        S_idx,
        age_true=np.array([40.0, 50.0]),
        cohorts_split=np.array(["C1", "C2"]),
        predict_enet_f=lambda Z: np.zeros(len(Z)),
        predict_mlp_s_f=lambda Zs: np.zeros(len(Zs)),
    )
    assert ev["n_withheld_finite_P2000"] == 3
    assert ev["n_withheld_finite_S"] == 3


def test_common_spd_gmrf_real_and_rewired():
    """Both real and rewired supports produce symmetric positive definite precision matrices with exact sparsity."""
    rng = np.random.default_rng(7)
    X_syn = rng.normal(size=(80, 12))
    X_syn[:, 1] += 0.8 * X_syn[:, 0]
    S_cov = np.cov(X_syn, rowvar=False)
    ei_real = torch.tensor([[0, 1, 2, 3, 4, 5], [1, 0, 3, 2, 5, 4]], dtype=torch.long)
    ei_rew = rewire_degree_preserving(ei_real, 12, seed=99)

    for ei in (ei_real, ei_rew):
        Theta, info = fit_spd_gmrf_on_support(S_cov, ei, 12, max_iter=25, device="cpu")
        assert np.allclose(Theta, Theta.T, atol=1e-12)
        np.linalg.cholesky(Theta)  # raises LinAlgError if not strictly SPD
        assert info["final_nll"] <= info["init_nll"] + 1e-9


def test_bipartite_rewiring_and_age_conditioned_penalty():
    """Bipartite rewiring preserves exact margins; age-conditioned penalty spares pure linear age signal."""
    rng = np.random.default_rng(11)
    B = (rng.uniform(size=(25, 6)) < 0.35).astype(np.float32)
    B[np.arange(25), np.arange(25) % 6] = 1.0
    B_rew, jacc = rewire_bipartite_incidence(B, seed=123)
    assert np.array_equal(B.sum(axis=1), B_rew.sum(axis=1))
    assert np.array_equal(B.sum(axis=0), B_rew.sum(axis=0))
    assert 0.0 <= jacc <= 1.0

    # Pure linear age activation across cohorts with very different mean ages -> ~0 penalty
    cohorts_b = torch.tensor([0] * 8 + [1] * 8 + [2] * 8, dtype=torch.long)
    y_b = torch.cat([torch.linspace(-1.5, -0.5, 8), torch.linspace(-0.2, 0.4, 8), torch.linspace(0.8, 1.8, 8)])
    acts_pure_age = torch.stack([2.5 * y_b + 1.0, -1.2 * y_b + 0.3], dim=1)
    pen_age = float(age_conditioned_cohort_penalty(acts_pure_age, y_b, cohorts_b).item())
    assert pen_age < 1e-4

    # Cohort shift orthogonal to age -> strictly positive penalty
    shift = torch.tensor([1.5] * 8 + [-1.5] * 8 + [0.0] * 8).unsqueeze(1)
    pen_shift = float(age_conditioned_cohort_penalty(acts_pure_age + shift, y_b, cohorts_b).item())
    assert pen_shift > 0.2

    # Forward check on BipartiteModuleClock and neural imputers
    mod = BipartiteModuleClock(25, B, hidden=16, num_layers=2, num_covariates=3)
    out = mod(torch.randn(10, 28))
    assert out.shape == (10,) and torch.isfinite(out).all()

    m_gnn = MaskGraphImputer(12, hidden=16, num_layers=2)
    m_mlp = MaskDenoisingMLP(12, hidden=32)
    z_in = torch.randn(6, 12)
    om = (torch.rand(6, 12) > 0.5).float()
    ei = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
    for m_imp in (m_gnn, m_mlp):
        zh = m_imp(z_in, om, ei)
        assert zh.shape == (6, 12)
        assert torch.allclose(zh[om > 0.5], z_in[om > 0.5])
        loss_imp = ((zh - z_in) ** 2).mean()
        loss_imp.backward()


def test_support_wrapper_and_weights_only_bundle_reload():
    """Saved SupportSubsetWrapper + linear bundles reload under weights_only=True with < 1e-6 drift."""
    torch.manual_seed(0)
    K, n_S = 20, 7
    S_idx = np.array([0, 2, 5, 8, 11, 14, 18], dtype=np.int64)
    ei_S = torch.tensor([[0, 1, 2, 3], [1, 0, 3, 2]], dtype=torch.long)

    mlp_w = SupportSubsetWrapper(MLPClock(n_S, hidden=(32, 16)), S_idx, K)
    gcn_w = SupportSubsetWrapper(GNNClock(n_S, "gcn", hidden=16, num_layers=2), S_idx, K)
    mlp_w.eval()
    gcn_w.eval()

    A_check = torch.randn(15, K)
    y_mean, y_sd = 0.25, 1.4
    enet_coef = torch.randn(K) * 0.1
    enet_b = -0.05

    expected = {
        "enet": (A_check.double().numpy() @ enet_coef.double().numpy() + enet_b),
        "mlp_S__rep0": y_mean + predict_nn(mlp_w, A_check, (None, None)).numpy().astype(np.float64) * y_sd,
        "gcn_S__rep0": y_mean + predict_nn(gcn_w, A_check, (ei_S, None)).numpy().astype(np.float64) * y_sd,
    }
    bundle = {
        "seed": 0,
        "cpgs": [f"cg{i:08d}" for i in range(K)],
        "cols": np.arange(K, dtype=np.int64),
        "support_idx": S_idx,
        "fill": np.full(K, 0.5, dtype=np.float64),
        "center": torch.zeros(K),
        "scale": torch.ones(K),
        "y_mean": y_mean,
        "y_sd": y_sd,
        "train_rows": np.arange(10, dtype=np.int64),
        "val_rows": np.arange(10, 15, dtype=np.int64),
        "n_reps": 1,
        "blend_specs": {},
        "models": {
            "enet": {"kind": "linear", "coef": enet_coef, "intercept": enet_b},
            "mlp_S__rep0": {
                "kind": "neural",
                "arch": "mlp",
                "num_sub_cpgs": n_S,
                "full_num_cpgs": K,
                "num_covariates": 0,
                "support_idx": torch.as_tensor(S_idx, dtype=torch.long),
                "edge_index": torch.empty((2, 0), dtype=torch.long),
                "edge_type": None,
                "settings": {"mlp_width": 32, "mlp_width2": 16, "dropout": 0.2},
                "state_dict": mlp_w.state_dict(),
            },
            "gcn_S__rep0": {
                "kind": "neural",
                "arch": "gcn",
                "num_sub_cpgs": n_S,
                "full_num_cpgs": K,
                "num_covariates": 0,
                "support_idx": torch.as_tensor(S_idx, dtype=torch.long),
                "edge_index": ei_S,
                "edge_type": None,
                "settings": {"hidden": 16, "layers": 2, "dropout": 0.2, "heads": 4},
                "state_dict": gcn_w.state_dict(),
            },
        },
    }
    with tempfile.TemporaryDirectory() as tmpd:
        p = Path(tmpd) / "models_s0.pt"
        torch.save(bundle, p)
        diffs = verify_bundle_reload(p, A_check, expected, atol=1e-6)
        assert max(diffs.values()) < 1e-6


def test_ridge_grouped_cv_handles_skewed_cohort_sizes():
    """GroupKFold inside fit_ridge_grouped_cv succeeds even when one cohort dominates >40% of rows."""
    rng = np.random.default_rng(9)
    cohorts = np.array(["BIG"] * 50 + ["C1"] * 10 + ["C2"] * 10 + ["C3"] * 10 + ["C4"] * 10 + ["C5"] * 10)
    X = rng.normal(size=(len(cohorts), 16))
    y = 0.5 * X[:, 0] - 0.3 * X[:, 1] + rng.normal(scale=0.1, size=len(cohorts))
    pred_fn, w, b, info = fit_ridge_grouped_cv(X, y, cohorts)
    preds = pred_fn(X)
    assert preds.shape == (len(cohorts),) and np.all(np.isfinite(preds))
    assert info["best_alpha"] >= 1.0
    # Verify vectorized cohort_mean_mae matches pandas groupby mean exactly
    err = preds - y
    expected_cmae = float(pd.Series(np.abs(err)).groupby(cohorts).mean().mean())
    assert np.isclose(cohort_mean_mae(err, cohorts), expected_cmae, atol=1e-14)


def test_atomic_per_unit_resume_and_config_lock():
    """prepare_or_resume_run_dir enforces config lock and DONE markers survive atomic CSV writes."""
    with tempfile.TemporaryDirectory() as tmpd:
        out_dir = Path(tmpd) / "run_a"
        lock = {"track": "t1", "seeds": [0, 1], "k": 2000, "commit": "abc1234"}
        units_root = prepare_or_resume_run_dir(out_dir, resume=False, lock_spec=lock)
        u0 = units_root / "s0_f0"
        df = pd.DataFrame({"a": [1, 2], "b": [3.5, 4.5]})
        atomic_write_csv(df, u0 / "rows.csv")
        atomic_write_csv(df, u0 / "predictions.csv.gz")
        mark_unit_done(u0, {"fold_seed": 0, "outer_fold": 0})
        assert (u0 / "DONE").exists()
        assert pd.read_csv(u0 / "predictions.csv.gz").shape == (2, 2)

        # Resume with matching lock succeeds
        units_root2 = prepare_or_resume_run_dir(out_dir, resume=True, lock_spec=lock)
        assert (units_root2 / "s0_f0" / "DONE").exists()

        # Resume with mismatched lock raises SystemExit
        try:
            prepare_or_resume_run_dir(out_dir, resume=True, lock_spec={**lock, "k": 500})
            raise AssertionError("Expected SystemExit on mismatched lock_spec")
        except SystemExit:
            pass
