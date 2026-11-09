"""Fixed-rank (q=16) outside-support principal-component context appended to MLP-S (exploratory, inner rows).

Designed in the Codex-Argon-Claude exchange (messages C018, C019, A008, C021).
Tests whether a compact 16-dimensional summary of excluded screened CpGs (O = {0..k-1} \\ S)
appended via the existing ``MLPClock(num_covariates=16)`` pathway improves cohort-held-out
transfer over ``MLP-S`` and over matched-capacity inside-S PCA and outside-S random-projection
controls.

No outer-test row is loaded. All 15 inner units (seeds 0, 1, 2 x folds 0-4) match E1-E3:
  - Support S (|S| non-zero weights of the original MSE-selected ElasticNet) and O = {0..k-1} \\ S
    are fixed per unit from the fitting rows.
  - All bases V in R^{|U| x q} (q = 16, V^T V = I_q), feature means mu_U, and score standardization
    statistics (c_Z, s_Z) are computed strictly on the fitting rows (in float64 on CPU with
    threadpool_limits(limits=4) and full_matrices=False), then applied unchanged to validation and
    scoring rows:
      1. pc_out (U = O): top-16 right singular vectors of centered A_tr[:, O] (deterministic sign
         convention: largest-magnitude entry of each column of V is positive; reproducibility
         convention only).
      2. pc_in  (U = S): top-16 right singular vectors of centered A_tr[:, S] (controls for the
         4,112 extra parameters and low-rank re-expression of features already in S).
      3. rp_out (U = O): 16 orthonormal columns from QR decomposition (positive R diagonal) of a
         standard normal matrix drawn with np.random.default_rng(60_000 + 1_000*seed + fold)
         (controls for compact access to O without PCA's learned covariance directions).
  - Four cold neural trajectories per unit (all using ``model_seed("mlp", seed, fold)`` so initial
    CpG weights and initial predictions are bit-for-bit identical across all four):
      1. mlp_S         MLPClock(|S|, num_covariates=0) on x_S
      2. mlp_S_pc_out  MLPClock(|S|, num_covariates=16) on [x_S, Z_pc_out]
      3. mlp_S_pc_in   MLPClock(|S|, num_covariates=16) on [x_S, Z_pc_in]
      4. mlp_S_rp_out  MLPClock(|S|, num_covariates=16) on [x_S, Z_rp_out]
  - Along each trajectory, both validation selectors (__sel_pooled and __sel_cohort) are retained
    from the unchanged pooled-stopping schedule via ``selection_metric_ac.fit_nn_dual``
    (__sel_cohort is primary; __sel_pooled is sensitivity).
  - Together with the 3 captured ElasticNet selectors (enet__sel_pooled_mse, enet__sel_pooled_mae,
    enet__sel_cohort_mae), this produces:
      3 + 4 x 2 = 11 output arms per unit (165 rows across 15 units).

Run self-checks only::

    python src/outside_pc_context_ac.py --self-check-only

Run smoke (seed 0, fold 0) or all 15 inner units::

    python src/outside_pc_context_ac.py --seeds 0 --folds 0 --out-tag _ac_argon_codex_e4_smoke_20261108
    python src/outside_pc_context_ac.py --seeds 0 1 2 --out-tag _ac_argon_codex_e4_20261108
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import time
import warnings

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from baseline_elasticnet import prepare_design
from build_common_cpgs import load_common_matrix
from config import RESULTS_DIR, default_device
from data import donor_ids, study_groups
from enet_support_ac import cohort_mean_mae, git_commit
from gcn_subset_controls_ac import cpg_list_sha256
from gnn_models import MLPClock
from selection_metric_ac import (
    ENET_ARMS,
    evaluate_enet_selectors,
    fit_nn_dual,
    prepare_fold_with_enet_capture,
)
from splits import make_folds
from train_gnn import build_parser, check_finite, fit_one, model_seed

RANK_Q = 16
SVD_BLAS_THREADS = 4
RP_SEED_BASE = 60_000

NEURAL_TRAJECTORIES = (
    ("mlp_S", "none"),
    ("mlp_S_pc_out", "pc_out"),
    ("mlp_S_pc_in", "pc_in"),
    ("mlp_S_rp_out", "rp_out"),
)
ALL_ARMS = ENET_ARMS + tuple(
    f"{traj}__{sel}"
    for traj, _ in NEURAL_TRAJECTORIES
    for sel in ("sel_pooled", "sel_cohort")
)
assert len(ALL_ARMS) == 11, f"expected 11 output arms, got {len(ALL_ARMS)}"


def fix_column_signs(V: np.ndarray) -> np.ndarray:
    """Multiply each column j of V by the sign of its largest-magnitude entry (reproducibility convention)."""
    out = V.copy()
    for j in range(out.shape[1]):
        col = out[:, j]
        idx = int(np.argmax(np.abs(col)))
        if col[idx] < 0:
            out[:, j] = -col
    return out


def fit_orthonormal_context(
    A_tr: torch.Tensor,
    A_va: torch.Tensor,
    A_sc: torch.Tensor,
    cols_idx: np.ndarray,
    kind: str,
    q: int = RANK_Q,
    seed: int = 0,
    blas_threads: int = SVD_BLAS_THREADS,
) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], dict]:
    """Fit a rank-q orthonormal projection V on A_tr[:, cols_idx] only and return standardized
    covariate blocks (Z_tr, Z_va, Z_sc) on the target device alongside audit diagnostics.
    """
    p_sub = len(cols_idx)
    if p_sub < q:
        raise ValueError(f"subset size {p_sub} < rank q={q} for kind={kind!r}")

    idx_cpu = np.asarray(cols_idx, dtype=np.int64)
    X_tr = A_tr.detach().cpu().numpy()[:, idx_cpu].astype(np.float64, copy=True)
    X_va = A_va.detach().cpu().numpy()[:, idx_cpu].astype(np.float64, copy=True)
    X_sc = A_sc.detach().cpu().numpy()[:, idx_cpu].astype(np.float64, copy=True)

    with threadpool_limits(limits=blas_threads, user_api="blas"):
        mu = X_tr.mean(axis=0, keepdims=True)
        Xc_tr = X_tr - mu
        Xc_va = X_va - mu
        Xc_sc = X_sc - mu
        total_ss = float(np.sum(Xc_tr ** 2))

        if kind in ("pc_out", "pc_in"):
            _, s_vals, Vt = np.linalg.svd(Xc_tr, full_matrices=False)
            V = fix_column_signs(Vt[:q, :].T)                       # [p_sub, q]
        elif kind == "rp_out":
            rng = np.random.default_rng(seed)
            G = rng.standard_normal((p_sub, q))
            Q, R_mat = np.linalg.qr(G, mode="reduced")
            diag_sign = np.where(np.diag(R_mat) < 0, -1.0, 1.0)
            V = Q * diag_sign[None, :]                              # [p_sub, q], QR with positive R diagonal
        else:
            raise ValueError(f"unknown context kind {kind!r}")

        R_tr = Xc_tr @ V
        R_va = Xc_va @ V
        R_sc = Xc_sc @ V

        proj_ss = float(np.sum(R_tr ** 2))
        var_explained_frac = proj_ss / max(total_ss, 1e-30)

        c_z = R_tr.mean(axis=0, keepdims=True)
        s_z = np.maximum(R_tr.std(axis=0, ddof=0, keepdims=True), 1e-6)
        Z_tr_np = (R_tr - c_z) / s_z
        Z_va_np = (R_va - c_z) / s_z
        Z_sc_np = (R_sc - c_z) / s_z

    ortho_err = float(np.max(np.abs(V.T @ V - np.eye(q))))
    assert ortho_err < 1e-10, f"{kind}: basis not orthonormal (max err {ortho_err})"
    fit_mean_err = float(np.max(np.abs(Z_tr_np.mean(axis=0))))
    fit_sd_err = float(np.max(np.abs(Z_tr_np.std(axis=0, ddof=0) - 1.0)))
    assert fit_mean_err < 1e-10 and fit_sd_err < 1e-6, (
        f"{kind}: fitting scores not standardized (mean_err={fit_mean_err}, sd_err={fit_sd_err})"
    )

    basis_sha256 = hashlib.sha256(np.ascontiguousarray(V, dtype="<f8").tobytes()).hexdigest()[:16]
    th = hashlib.sha256()
    for arr in (mu, V, c_z, s_z):
        th.update(np.ascontiguousarray(arr, dtype="<f8").tobytes())
    transform_sha256 = th.hexdigest()[:16]
    dev, dt = A_tr.device, A_tr.dtype
    tensors = (
        torch.as_tensor(Z_tr_np, dtype=dt, device=dev),
        torch.as_tensor(Z_va_np, dtype=dt, device=dev),
        torch.as_tensor(Z_sc_np, dtype=dt, device=dev),
    )
    diag = {
        "context_kind": kind,
        "q": int(q),
        "source_dim": int(p_sub),
        "basis_sha256": basis_sha256,
        "transform_sha256": transform_sha256,
        "var_explained_frac": round(float(var_explained_frac), 6),
        "basis_ortho_max_err": float(ortho_err),
        "fit_score_max_abs_mean": float(fit_mean_err),
        "fit_score_max_abs_sd_err": float(fit_sd_err),
    }
    return tensors, diag


def cov_weight_diagnostics(model: MLPClock) -> dict:
    """Frobenius norm of cov_in and L2 norm of cov_skip at a selected checkpoint."""
    if not getattr(model, "num_covariates", 0):
        return {"cov_in_fro_norm": 0.0, "cov_skip_l2_norm": 0.0}
    cin = float(torch.linalg.norm(model.cov_in.detach()).item()) if model.cov_in is not None else 0.0
    csk = float(torch.linalg.norm(model.cov_skip.detach()).item())
    return {"cov_in_fro_norm": round(cin, 6), "cov_skip_l2_norm": round(csk, 6)}


def self_check() -> dict:
    """Verify fitting-only invariance, basis orthonormality, score standardization, and MLPClock
    initial-weight / step-0 pre-clipping gradient parity with active cov_in and cov_skip gradients.
    """
    rng = np.random.default_rng(20261108)
    n_tr, n_va, n_sc, k_tot = 60, 25, 20, 80
    S = np.arange(0, 24, dtype=np.int64)
    O = np.arange(24, k_tot, dtype=np.int64)
    A_tr = torch.tensor(rng.standard_normal((n_tr, k_tot)), dtype=torch.float32)
    A_va = torch.tensor(rng.standard_normal((n_va, k_tot)), dtype=torch.float32)
    A_sc = torch.tensor(rng.standard_normal((n_sc, k_tot)), dtype=torch.float32)
    y = torch.tensor(rng.standard_normal(n_tr), dtype=torch.float32)

    # 1. Orthonormal bases and fitting-score standardization across pc_out, pc_in, rp_out
    (Z_tr_pco, Z_va_pco, Z_sc_pco), d_pco = fit_orthonormal_context(A_tr, A_va, A_sc, O, "pc_out", q=RANK_Q)
    (Z_tr_pci, _, _), d_pci = fit_orthonormal_context(A_tr, A_va, A_sc, S, "pc_in", q=RANK_Q)
    (Z_tr_rpo, _, _), d_rpo = fit_orthonormal_context(A_tr, A_va, A_sc, O, "rp_out", q=RANK_Q, seed=60000)

    # 2. Fitting-only invariance: mutating A_va and A_sc must not change basis_sha256, transform_sha256, or Z_tr
    A_va_pert = A_va * 100.0 + 50.0
    A_sc_pert = A_sc * -77.0 - 12.0
    (Z_tr_pco2, _, _), d_pco2 = fit_orthonormal_context(A_tr, A_va_pert, A_sc_pert, O, "pc_out", q=RANK_Q)
    assert d_pco["basis_sha256"] == d_pco2["basis_sha256"], "PCA basis changed when val/score rows changed"
    assert d_pco["transform_sha256"] == d_pco2["transform_sha256"], "transform_sha256 changed when val/score rows changed"
    assert torch.equal(Z_tr_pco, Z_tr_pco2), "fitting scores changed when val/score rows changed"

    # 3. Exact initial CpG weights, initial predictions, and shared pre-clipping gradients vs MLPClock(num_covariates=0)
    n_s = len(S)
    X_tr_s = A_tr[:, S]
    D_tr_cov = torch.cat([X_tr_s, Z_tr_pco], dim=1)

    torch.manual_seed(31415)
    m_base = MLPClock(n_s, dropout=0.2, num_covariates=0)
    torch.manual_seed(31415)
    m_cov = MLPClock(n_s, dropout=0.2, num_covariates=RANK_Q)

    base_params = dict(m_base.named_parameters())
    cov_params = dict(m_cov.named_parameters())
    for k1, p1 in base_params.items():
        assert k1 in cov_params and torch.equal(p1, cov_params[k1]), f"initial parameter mismatch on {k1}"
    assert int(sum(p.numel() for p in m_cov.parameters()) - sum(p.numel() for p in m_base.parameters())) == RANK_Q * 256 + RANK_Q

    m_base.train()
    m_cov.train()
    torch.manual_seed(2718)
    out_base = m_base(X_tr_s)
    torch.manual_seed(2718)
    out_cov = m_cov(D_tr_cov)
    assert torch.equal(out_base, out_cov), "initial forward output differed with zero-initialized covariates"

    loss_base = torch.nn.functional.mse_loss(out_base, y)
    loss_cov = torch.nn.functional.mse_loss(out_cov, y)
    loss_base.backward()
    loss_cov.backward()

    max_shared_grad_diff = 0.0
    for k1, p1 in base_params.items():
        p2 = cov_params[k1]
        diff = float((p1.grad - p2.grad).abs().max().item())
        max_shared_grad_diff = max(max_shared_grad_diff, diff)
        assert torch.allclose(p1.grad, p2.grad, atol=1e-7, rtol=0.0), f"pre-clipping gradient mismatch on {k1}"

    assert m_cov.cov_in.grad is not None and float(m_cov.cov_in.grad.abs().max().item()) > 1e-4, "cov_in grad is zero"
    assert m_cov.cov_skip.grad is not None and float(m_cov.cov_skip.grad.abs().max().item()) > 1e-4, "cov_skip grad is zero"

    res = {
        "n_output_arms": len(ALL_ARMS),
        "rank_q": RANK_Q,
        "extra_params_count": int(RANK_Q * 256 + RANK_Q),
        "fitting_only_invariance_exact": True,
        "basis_ortho_max_err": max(d_pco["basis_ortho_max_err"], d_pci["basis_ortho_max_err"], d_rpo["basis_ortho_max_err"]),
        "fit_score_max_abs_mean": max(d_pco["fit_score_max_abs_mean"], d_pci["fit_score_max_abs_mean"], d_rpo["fit_score_max_abs_mean"]),
        "fit_score_max_abs_sd_err": max(d_pco["fit_score_max_abs_sd_err"], d_pci["fit_score_max_abs_sd_err"], d_rpo["fit_score_max_abs_sd_err"]),
        "initial_forward_exact_match": True,
        "pre_clipping_shared_grad_max_diff": max_shared_grad_diff,
        "step0_cov_in_grad_max": float(m_cov.cov_in.grad.abs().max().item()),
        "step0_cov_skip_grad_max": float(m_cov.cov_skip.grad.abs().max().item()),
    }
    print("self-check ok:", json.dumps(res), flush=True)
    return res


def run_unit(X, cpg_names, samples, cohorts, donors, folds, seed, fold, args):
    """Run all 11 output arms on one inner unit (seed, fold)."""
    age = samples["Age"].to_numpy(dtype=np.float64)
    f = folds[f"lso_s{seed}"].to_numpy()
    tr_all = np.flatnonzero(f != fold)
    hold = make_folds("lso", cohorts[tr_all], donors[tr_all], 6, seed=2000 + 1000 * seed + fold)
    va, sc, fit = tr_all[hold == 0], tr_all[hold == 1], tr_all[hold >= 2]
    assert len(set(cohorts[sc]) & set(cohorts[fit])) == 0, "a scoring cohort is in the fitting rows"
    assert len(set(cohorts[va]) & set(cohorts[fit])) == 0, "a validation cohort is in the fitting rows"
    assert len(set(cohorts[va]) & set(cohorts[sc])) == 0, "a validation cohort is in the scoring rows"

    cohorts_va = cohorts[va]
    cohorts_sc = cohorts[sc]
    age_sc = age[sc]
    n_val_cohorts = int(len(set(cohorts_va)))
    n_score_cohorts = int(len(set(cohorts_sc)))

    dev = args.device
    targets = {
        "sc": lambda cols, fill, c, s, tf=None: prepare_design(X, sc, cols, fill, c, s, device=dev)[0].float()
    }
    prep, alphas, path_tuple = prepare_fold_with_enet_capture(
        X, cpg_names, fit, va, targets, "random", cohorts, donors, age, seed, fold, args
    )

    # 1. ElasticNet selectors (3 arms)
    p_enet_ref, _ = fit_one(prep, "enet", args)
    enet_preds, enet_infos = evaluate_enet_selectors(prep, alphas, path_tuple, cohorts_va, cohorts_sc, age_sc)
    assert np.array_equal(enet_preds["enet__sel_pooled_mse"], p_enet_ref["sc"]), (
        "enet__sel_pooled_mse did not match fit_one(prep, 'enet', args) bit-for-bit"
    )

    # 2. Define S and O = {0..k-1} \ S
    n_tot = prep.A_tr.shape[1]
    S = np.flatnonzero(prep.enet_predict.coef_.numpy() != 0).astype(np.int64)
    O = np.setdiff1d(np.arange(n_tot, dtype=np.int64), S)
    n_s, n_o = int(len(S)), int(len(O))
    if n_s < RANK_Q or n_o < RANK_Q:
        raise RuntimeError(f"seed {seed} fold {fold}: |S|={n_s} or |O|={n_o} < q={RANK_Q}")

    cpg_sha_S = cpg_list_sha256(prep.cpgs, S)
    cpg_sha_O = cpg_list_sha256(prep.cpgs, O)

    # 3. Fit the 3 orthonormal q=16 context blocks strictly on prep.A_tr
    rp_seed = RP_SEED_BASE + 1_000 * seed + fold
    z_pc_out, diag_pc_out = fit_orthonormal_context(prep.A_tr, prep.A_va, prep.A_t["sc"], O, "pc_out", q=RANK_Q)
    z_pc_in, diag_pc_in = fit_orthonormal_context(prep.A_tr, prep.A_va, prep.A_t["sc"], S, "pc_in", q=RANK_Q)
    z_rp_out, diag_rp_out = fit_orthonormal_context(prep.A_tr, prep.A_va, prep.A_t["sc"], O, "rp_out", q=RANK_Q, seed=rp_seed)

    s_t = torch.as_tensor(S, dtype=torch.long, device=dev)
    X_tr_s, X_va_s, X_sc_s = prep.A_tr[:, s_t], prep.A_va[:, s_t], prep.A_t["sc"][:, s_t]

    def cat_cov(z_tuple):
        return (
            torch.cat([X_tr_s, z_tuple[0]], dim=1),
            torch.cat([X_va_s, z_tuple[1]], dim=1),
            torch.cat([X_sc_s, z_tuple[2]], dim=1),
        )

    context_map = {
        "none": (
            (X_tr_s, X_va_s, X_sc_s),
            {
                "context_kind": "none",
                "q": 0,
                "source_dim": 0,
                "basis_sha256": "none",
                "transform_sha256": "none",
                "var_explained_frac": 0.0,
                "basis_ortho_max_err": 0.0,
                "fit_score_max_abs_mean": 0.0,
                "fit_score_max_abs_sd_err": 0.0,
            },
        ),
        "pc_out": (cat_cov(z_pc_out), diag_pc_out),
        "pc_in": (cat_cov(z_pc_in), diag_pc_in),
        "rp_out": (cat_cov(z_rp_out), diag_rp_out),
    }

    for info in enet_infos:
        info.update({
            "context_kind": "full_enet",
            "q": 0,
            "source_dim": int(n_tot),
            "n_inputs": int(n_tot),
            "n_params": int(n_tot + 1),
            "basis_sha256": "none",
            "transform_sha256": "none",
            "var_explained_frac": np.nan,
            "basis_ortho_max_err": np.nan,
            "fit_score_max_abs_mean": np.nan,
            "fit_score_max_abs_sd_err": np.nan,
            "cov_in_fro_norm": 0.0,
            "cov_skip_l2_norm": 0.0,
        })

    preds = dict(enet_preds)
    infos = list(enet_infos)

    mseed = model_seed("mlp", seed, fold)
    off_tr = np.full(len(prep.y_tr), prep.y_mean)
    off_va = np.full(len(prep.y_va), prep.y_mean)
    off_sc = np.full(len(sc), prep.y_mean)
    no_graph = (None, None)

    for traj_name, ckind in NEURAL_TRAJECTORIES:
        t1 = time.time()
        (D_tr, D_va, D_sc), cdiag = context_map[ckind]
        n_cov = 0 if ckind == "none" else RANK_Q
        torch.manual_seed(mseed)
        model = MLPClock(n_s, dropout=args.dropout, num_covariates=n_cov).to(dev)
        n_params = int(sum(p.numel() for p in model.parameters()))

        pred_p, pred_c, info_p, info_c, model_p, model_c = fit_nn_dual(
            model, no_graph, D_tr, prep.y_tr, D_va, prep.age_va, cohorts_va, D_sc,
            off_tr, off_va, off_sc, prep.y_sd, args, seed=mseed,
        )
        fit_s = round(time.time() - t1, 2)

        for sel_tag, pred_vec, sel_info, fitted_m in (
            ("sel_pooled", pred_p, info_p, model_p),
            ("sel_cohort", pred_c, info_c, model_c),
        ):
            arm_name = f"{traj_name}__{sel_tag}"
            check_finite(arm_name, {"sc": pred_vec}, seed, fold)
            preds[arm_name] = pred_vec
            err_sc = pred_vec - age_sc
            infos.append({
                "seed": int(seed),
                "fold": int(fold),
                "arm": arm_name,
                "base_model": traj_name,
                "trajectory": traj_name,
                "numerical_repeat": 0,
                "selector": sel_tag,
                "mseed": int(mseed),
                "n_inputs": int(D_tr.shape[1]),
                "n_params": n_params,
                "fit_s": fit_s,
                **cdiag,
                **sel_info,
                **cov_weight_diagnostics(fitted_m),
                "score_mae": float(np.mean(np.abs(err_sc))),
                "score_mae_cohort": cohort_mean_mae(err_sc, cohorts_sc),
            })

    unit_common = {
        "n_fit": int(len(fit)),
        "n_val": int(len(va)),
        "n_val_cohorts": n_val_cohorts,
        "n_score": int(len(sc)),
        "n_score_cohorts": n_score_cohorts,
        "n_S": n_s,
        "n_O": n_o,
        "cpg_sha256_S": cpg_sha_S,
        "cpg_sha256_O": cpg_sha_O,
        "pc_out_var_explained_frac": diag_pc_out["var_explained_frac"],
        "pc_in_var_explained_frac": diag_pc_in["var_explained_frac"],
        "rp_out_var_explained_frac": diag_rp_out["var_explained_frac"],
        "rp_seed": int(rp_seed),
    }
    rows = []
    for info in infos:
        info.update(unit_common)
        rows.append(
            pd.DataFrame({
                "SampleID": samples.index[sc],
                "cohort": cohorts_sc,
                "seed": seed,
                "fold": fold,
                "arm": info["arm"],
                "age": age_sc,
                "pred": preds[info["arm"]],
            })
        )
    assert len(infos) == 11, f"expected 11 info rows for unit ({seed}, {fold}), got {len(infos)}"
    return pd.concat(rows, ignore_index=True), infos


def summarize(units: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mean and SD over units per arm, plus primary cohort-selected and sensitivity pooled-selected contrasts."""
    meta_cols = ["base_model", "trajectory", "context_kind", "q", "numerical_repeat", "selector"]
    meta = units.groupby("arm", sort=False)[[c for c in meta_cols if c in units.columns]].first()
    p_stats = units.groupby("arm", sort=False)["n_params"].agg(
        n_params_mean="mean", n_params_min="min", n_params_max="max"
    ).round(1)
    summ = units.groupby("arm", sort=False)[
        ["score_mae", "score_mae_cohort", "var_explained_frac", "cov_in_fro_norm", "cov_skip_l2_norm"]
    ].agg(["mean", "std"]).round(4)
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ = meta.join(p_stats).join(summ).reset_index().assign(n_units=units.groupby("arm", sort=False).size().to_numpy())

    wide = units.pivot_table(index=["seed", "fold"], columns="arm", values=["score_mae", "score_mae_cohort"])
    paired = []

    def add_pair(arm: str, ref: str, kind: str):
        if arm not in wide["score_mae"].columns or ref not in wide["score_mae"].columns:
            return
        for scale in ("score_mae", "score_mae_cohort"):
            d = (wide[(scale, arm)] - wide[(scale, ref)]).dropna()
            paired.append({
                "kind": kind,
                "arm": arm,
                "reference": ref,
                "scale": scale,
                "n_units": int(len(d)),
                "mean_diff": float(d.mean()),
                "sd_diff": float(d.std()),
                "units_arm_better": int((d < 0).sum()),
                "units_exact_tie": int((d == 0).sum()),
            })

    for sel in ("sel_cohort", "sel_pooled"):
        mlp_ref = f"mlp_S__{sel}"
        pc_in_ref = f"mlp_S_pc_in__{sel}"
        pc_out_arm = f"mlp_S_pc_out__{sel}"
        rp_out_arm = f"mlp_S_rp_out__{sel}"
        enet_matched = "enet__sel_cohort_mae" if sel == "sel_cohort" else "enet__sel_pooled_mae"
        enet_orig = "enet__sel_pooled_mse"

        # Primary context contrasts vs mlp_S and vs matched-capacity pc_in
        add_pair(pc_out_arm, mlp_ref, f"outside_vs_mlp_S_{sel}")
        add_pair(rp_out_arm, mlp_ref, f"outside_vs_mlp_S_{sel}")
        add_pair(pc_in_ref, mlp_ref, f"inside_control_vs_mlp_S_{sel}")
        add_pair(pc_out_arm, pc_in_ref, f"outside_vs_inside_pc_control_{sel}")
        add_pair(rp_out_arm, pc_in_ref, f"outside_vs_inside_pc_control_{sel}")
        add_pair(pc_out_arm, rp_out_arm, f"pca_vs_random_projection_outside_{sel}")

        # Comparisons vs matched and historical ElasticNet
        for traj, _ in NEURAL_TRAJECTORIES:
            arm = f"{traj}__{sel}"
            add_pair(arm, enet_matched, f"vs_enet_matched_{sel}")
            add_pair(arm, enet_orig, f"vs_enet_orig_mse_ref_{sel}")

    # Within-trajectory selector contrasts (__sel_cohort vs __sel_pooled)
    add_pair("enet__sel_pooled_mae", "enet__sel_pooled_mse", "within_trajectory_selector")
    add_pair("enet__sel_cohort_mae", "enet__sel_pooled_mse", "within_trajectory_selector")
    add_pair("enet__sel_cohort_mae", "enet__sel_pooled_mae", "within_trajectory_selector")
    for traj, _ in NEURAL_TRAJECTORIES:
        add_pair(f"{traj}__sel_cohort", f"{traj}__sel_pooled", "within_trajectory_selector")

    return summ, pd.DataFrame(paired).round(4)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--k", type=int, default=2000)
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--out-tag", default="")
    ap.add_argument("--self-check-only", action="store_true")
    opts = ap.parse_args()

    checks = self_check()
    if opts.self_check_only:
        return
    if not opts.out_tag:
        raise SystemExit("--out-tag is required unless --self-check-only is set")

    out = RESULTS_DIR / f"outside_pc_context{opts.out_tag}"
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} already holds outputs; pick a new --out-tag")
    out.mkdir(parents=True, exist_ok=True)

    args = build_parser().parse_args([
        "--models", "enet", "mlp", "gcn", "--k", str(opts.k), "--device", str(opts.device),
    ])

    t0 = time.time()
    X, cpg_names, samples = load_common_matrix(mmap=True)
    warnings.filterwarnings("ignore", message="The given NumPy array is not writable", category=UserWarning)
    cohorts, donors = study_groups(samples), donor_ids(samples)
    folds = pd.read_csv(RESULTS_DIR / "splits" / "outer_folds.csv", index_col=0)
    assert list(folds.index) == list(samples.index), "outer folds and matrix rows differ"

    all_pred, all_info = [], []
    for seed in opts.seeds:
        for fold in opts.folds:
            t1 = time.time()
            p, infos = run_unit(X, cpg_names, samples, cohorts, donors, folds, seed, fold, args)
            all_pred.append(p)
            all_info += infos
            pd.DataFrame(all_info).to_csv(out / "units.csv", index=False)
            c_rows = [i for i in infos if i["selector"] == "sel_cohort"]
            line = ", ".join(f"{i['base_model']} {i['score_mae_cohort']:.2f}" for i in c_rows)
            print(
                f"seed {seed} fold {fold}: |S|={infos[0]['n_S']}, |O|={infos[0]['n_O']}, "
                f"pc_out_var={infos[0]['pc_out_var_explained_frac']:.3f}; cohort-sel: {line} ({time.time() - t1:.0f}s)",
                flush=True,
            )

    pred_df = pd.concat(all_pred, ignore_index=True)
    assert np.isfinite(pred_df["pred"]).all(), "non-finite predictions in pred_df"
    pred_df.to_csv(out / "predictions.csv.gz", index=False)
    units = pd.DataFrame(all_info)
    summ, paired = summarize(units)
    summ.to_csv(out / "summary.csv", index=False)
    paired.to_csv(out / "paired.csv", index=False)

    script_bytes = pathlib.Path(__file__).read_bytes()
    sel_bytes = (pathlib.Path(__file__).parent / "selection_metric_ac.py").read_bytes()
    cfg = {
        **vars(opts),
        "device": str(opts.device),
        "command": " ".join([sys.executable, *sys.argv]),
        "commit": git_commit(),
        "script_sha256": hashlib.sha256(script_bytes).hexdigest(),
        "selection_metric_ac_sha256": hashlib.sha256(sel_bytes).hexdigest(),
        "rank_q": RANK_Q,
        "svd_blas_threads": SVD_BLAS_THREADS,
        "rp_seed_base": RP_SEED_BASE,
        "numpy_version": np.__version__,
        "torch": torch.__version__,
        "cuda_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() and str(opts.device).startswith("cuda") else None,
        "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32) if torch.cuda.is_available() else None,
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32) if torch.cuda.is_available() else None,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "design_dtype": "float32",
        "arms": list(ALL_ARMS),
        "output_arms": list(ALL_ARMS),
        "self_check": checks,
        "runtime_min": round((time.time() - t0) / 60, 2),
        "rows": "scoring rows = cohort group 1 of the outer-training rows; outer-test rows never loaded",
    }
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    print(summ.to_string(index=False))
    print(paired[paired.scale == "score_mae_cohort"].to_string(index=False))
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
