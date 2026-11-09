"""Selection-metric alignment diagnostic across ElasticNet, MLP-S, outside-S gates, and GCN-S (exploratory, inner rows).

Designed in the Codex-Argon-Claude exchange (messages C006, A004, C011, C012, C014).
Tests whether the mismatch between sample-pooled validation selection and equal-cohort evaluation
explains or alters model comparisons on the 15 inner units (seeds 0, 1, 2 x folds 0-4).
No outer-test row is loaded.

In each unit:
  - Support S, the 2,000 screened CpGs, and the graphs are fixed by the original prepare_fold call.
  - train_gnn.enet_path_multi is wrapped during prepare_fold (and restored in finally) to capture
    the exact 40-alpha full-fit path (slot C) without refitting. Three selectors are evaluated on
    the held-out validation cohorts (va):
      1. enet__sel_pooled_mse   (original: min sample-pooled MSE in Horvath-transformed age)
      2. enet__sel_pooled_mae   (min sample-pooled MAE in years on va)
      3. enet__sel_cohort_mae   (min equal-cohort mean MAE in years on va)
  - Eight neural trajectories are trained with the unchanged pooled-validation stopping schedule
    (patience=20, epochs=150, lr=1e-3, weight_decay=1e-4, batch=128):
      - 4 dense / no-edge models (1 trajectory each, numerical_repeat=0):
          mlp_S, gate_out_S, gate_out_rewired_S, gcn_empty_S
      - 2 edge-bearing GCN models (2 trajectories each with identical seed/graph/settings,
        numerical_repeat=0 and 1, to quantify CUDA scatter_add_ variation separately):
          gcn_S_rep0, gcn_S_rep1, gcn_rewired_S_rep0, gcn_rewired_S_rep1
  - Along each single neural trajectory (from epoch -1 through epochs_run - 1), both the
    sample-pooled validation MAE winner (__sel_pooled) and the equal-cohort validation MAE winner
    (__sel_cohort) are retained from the same per-epoch validation prediction call. When both
    selectors pick the same epoch, scoring predictions are computed once and reused under both
    labels.

Total output arms per unit: 3 (ElasticNet) + 8 x 2 (neural) = 19 arms (285 rows across 15 units).

Run self-checks only::

    python src/selection_metric_ac.py --self-check-only

Run smoke (seed 0, fold 0) or all 15 inner units::

    python src/selection_metric_ac.py --seeds 0 --folds 0 --out-tag _ac_argon_codex_e2_smoke_20261108
    python src/selection_metric_ac.py --seeds 0 1 2 --out-tag _ac_argon_codex_e2_20261108
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import hashlib
import json
import pathlib
import sys
import time
import warnings

import numpy as np
import pandas as pd
import torch

import train_gnn
from baseline_elasticnet import prepare_design
from bipartite_gates_ac import (
    GatedMLPClock,
    build_contrast_matrix,
    gate_stats,
    partition_anchor_edges,
    rewire_bipartite_outside,
)
from build_common_cpgs import load_common_matrix
from config import ADULT_AGE, RESULTS_DIR, default_device
from data import donor_ids, horvath_inverse, study_groups
from enet_support_ac import cohort_mean_mae, git_commit, subset_prep
from gnn_models import GNNClock, MLPClock
from splits import make_folds
from train_gnn import build_parser, check_finite, fit_nn, fit_one, model_seed, predict_nn, prepare_fold

S_GRAPHS = {"comethyl", "rewired", "empty"}

ENET_ARMS = (
    "enet__sel_pooled_mse",
    "enet__sel_pooled_mae",
    "enet__sel_cohort_mae",
)
NEURAL_TRAJECTORIES = (
    ("mlp_S", "mlp_S", 0),
    ("gate_out_S", "gate_out_S", 0),
    ("gate_out_rewired_S", "gate_out_rewired_S", 0),
    ("gcn_empty_S", "gcn_empty_S", 0),
    ("gcn_S_rep0", "gcn_S", 0),
    ("gcn_S_rep1", "gcn_S", 1),
    ("gcn_rewired_S_rep0", "gcn_rewired_S", 0),
    ("gcn_rewired_S_rep1", "gcn_rewired_S", 1),
)
ALL_ARMS = ENET_ARMS + tuple(
    f"{traj}__{sel}"
    for traj, _, _ in NEURAL_TRAJECTORIES
    for sel in ("sel_pooled", "sel_cohort")
)
assert len(ALL_ARMS) == 19, f"expected 19 output arms, got {len(ALL_ARMS)}"


def prepare_fold_with_enet_capture(
    X, cpg_names, fit, va, targets, protocol, cohorts, donors, age, seed, fold, args
) -> tuple:
    """Call train_gnn.prepare_fold while capturing the exact enet_path_multi return tuple."""
    captured = []
    orig_enet_path_multi = train_gnn.enet_path_multi

    def wrapped_enet_path_multi(At, yt, masks, alphas, l1_ratio=0.5, tol=1e-4, max_iter=2000, **kw):
        res = orig_enet_path_multi(At, yt, masks, alphas, l1_ratio, tol, max_iter, **kw)
        captured.append((np.asarray(alphas, dtype=np.float64).copy(), res))
        return res

    train_gnn.enet_path_multi = wrapped_enet_path_multi
    try:
        prep = prepare_fold(X, cpg_names, fit, va, targets, protocol, cohorts, donors, age, seed, fold, args)
    finally:
        train_gnn.enet_path_multi = orig_enet_path_multi

    assert len(captured) == 1, f"expected exactly 1 enet_path_multi call in prepare_fold, got {len(captured)}"
    alphas, path_tuple = captured[0]
    return prep, alphas, path_tuple


def evaluate_enet_selectors(prep, alphas: np.ndarray, path_tuple: tuple, cohorts_va: np.ndarray, cohorts_sc: np.ndarray, age_sc: np.ndarray) -> tuple[dict, list[dict]]:
    """Score the 3 ElasticNet selectors from the captured full-fit path (slot C) without refitting."""
    coefs, icepts, iters_all, gaps_all, conv_all = path_tuple
    w_path = coefs[-1]          # [40, p] on all fitting rows (slot C)
    b_path = icepts[-1]         # [40]
    iters_c = iters_all[:, -1]  # [40]
    gaps_c = gaps_all[:, -1]    # [40]
    conv_c = conv_all[:, -1]    # [40] bool

    A_va_f = prep.A_va.float()
    A_sc_f = prep.A_t["sc"].float()
    yt_va = torch.as_tensor(prep.y_va, dtype=torch.float32, device=A_va_f.device)

    pred_va_y = A_va_f @ w_path.T + b_path                          # [n_va, 40]
    mse_va = ((pred_va_y - yt_va[:, None]) ** 2).mean(dim=0).detach().cpu().numpy()

    pred_va_years = horvath_inverse(pred_va_y.detach().cpu().numpy(), ADULT_AGE)  # [n_va, 40]
    abs_err_va = np.abs(pred_va_years - prep.age_va[:, None])
    mae_pooled_va = abs_err_va.mean(axis=0)
    mae_cohort_va = np.array([
        cohort_mean_mae(pred_va_years[:, j] - prep.age_va, cohorts_va)
        for j in range(len(alphas))
    ])
    if not (np.isfinite(mse_va).all() and np.isfinite(mae_pooled_va).all() and np.isfinite(mae_cohort_va).all()):
        raise FloatingPointError(f"seed {prep.seed} fold {prep.fold}: non-finite validation curve in evaluate_enet_selectors")

    idx_mse = int(np.argmin(mse_va))
    idx_pmae = int(np.argmin(mae_pooled_va))
    idx_cmae = int(np.argmin(mae_cohort_va))
    assert idx_mse == int(prep.enet_info["best_alpha_index"]), (
        f"captured MSE selector index {idx_mse} != prep.enet_info {prep.enet_info['best_alpha_index']}"
    )

    choices = (
        ("enet__sel_pooled_mse", "sel_pooled_mse", idx_mse),
        ("enet__sel_pooled_mae", "sel_pooled_mae", idx_pmae),
        ("enet__sel_cohort_mae", "sel_cohort_mae", idx_cmae),
    )

    preds_by_idx: dict[int, np.ndarray] = {}
    preds, infos = {}, []
    for arm_name, sel_name, k in choices:
        if k not in preds_by_idx:
            raw_sc = (A_sc_f @ w_path[k] + b_path[k]).detach().cpu().numpy()
            pred_sc = horvath_inverse(raw_sc, ADULT_AGE)
            check_finite(arm_name, {"sc": pred_sc}, prep.seed, prep.fold)
            preds_by_idx[k] = pred_sc
        pred_sc = preds_by_idx[k].copy()
        preds[arm_name] = pred_sc
        err_sc = pred_sc - age_sc
        infos.append({
            "seed": int(prep.seed),
            "fold": int(prep.fold),
            "arm": arm_name,
            "base_model": "enet",
            "trajectory": "enet",
            "numerical_repeat": 0,
            "selector": sel_name,
            "mseed": -1,
            "fit_s": 0.0,
            "best_alpha_index": int(k),
            "alpha": float(alphas[k]),
            "n_nonzero": int((w_path[k] != 0).sum().item()),
            "chosen_converged": bool(conv_c[k]),
            "chosen_rel_gap": float(gaps_c[k]),
            "chosen_iters": int(iters_c[k]),
            "path_not_converged": int((~conv_c).sum()),
            "path_max_rel_gap": float(gaps_c.max()),
            "val_mse_transformed": float(mse_va[k]),
            "val_mae_pooled": float(mae_pooled_va[k]),
            "val_mae_cohort": float(mae_cohort_va[k]),
            "index_changed_vs_mse": bool(k != idx_mse),
            "score_mae": float(np.mean(np.abs(err_sc))),
            "score_mae_cohort": cohort_mean_mae(err_sc, cohorts_sc),
        })
    return preds, infos


def fit_nn_dual(
    model: torch.nn.Module,
    graph: tuple,
    A_tr: torch.Tensor,
    y_tr: np.ndarray,
    A_va: torch.Tensor,
    age_va: np.ndarray,
    cohorts_va: np.ndarray,
    A_sc: torch.Tensor,
    off_tr: np.ndarray,
    off_va: np.ndarray,
    off_sc: np.ndarray,
    y_sd: float,
    args,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, dict, dict, torch.nn.Module, torch.nn.Module]:
    """Train one neural trajectory under the exact pooled stopping schedule while retaining both
    the pooled-validation-MAE checkpoint and the cohort-validation-MAE checkpoint.

    When both selectors pick the same epoch, scoring predictions on A_sc are computed once and
    reused under both labels.
    """
    torch.manual_seed(seed)
    dev = A_tr.device
    yt = torch.as_tensor((y_tr - off_tr) / y_sd, dtype=torch.float32, device=dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def eval_va() -> tuple[float, float]:
        pred = horvath_inverse(
            off_va + predict_nn(model, A_va, graph, args.eval_batch).cpu().numpy() * y_sd,
            ADULT_AGE,
        )
        err = pred - age_va
        return float(np.mean(np.abs(err))), cohort_mean_mae(err, cohorts_va)

    mae_p0, mae_c0 = eval_va()
    best_p, best_epoch_p, wait = mae_p0, -1, 0
    state_p = copy.deepcopy(model.state_dict())
    val_c_at_p = mae_c0

    best_c, best_epoch_c = mae_c0, -1
    state_c = copy.deepcopy(model.state_dict())
    val_p_at_c = mae_p0

    n = len(A_tr)
    for epoch in range(args.epochs):
        model.train()
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, args.batch):
            idx = perm[i:i + args.batch]
            loss = torch.nn.functional.mse_loss(model(A_tr[idx], *graph), yt[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        mae_p, mae_c = eval_va()
        if mae_c < best_c - 1e-4:
            best_c, best_epoch_c = mae_c, epoch
            state_c = copy.deepcopy(model.state_dict())
            val_p_at_c = mae_p

        if mae_p < best_p - 1e-4:
            best_p, best_epoch_p, wait = mae_p, epoch, 0
            state_p = copy.deepcopy(model.state_dict())
            val_c_at_p = mae_c
        else:
            wait += 1
            if wait >= args.patience:
                break

    epochs_run = epoch + 1
    model_p = copy.deepcopy(model)
    model_p.load_state_dict(state_p)
    pred_sc_p = horvath_inverse(
        off_sc + predict_nn(model_p, A_sc, graph, args.eval_batch).cpu().numpy() * y_sd,
        ADULT_AGE,
    )

    if best_epoch_c == best_epoch_p:
        model_c = model_p
        pred_sc_c = pred_sc_p.copy()
    else:
        model_c = copy.deepcopy(model)
        model_c.load_state_dict(state_c)
        pred_sc_c = horvath_inverse(
            off_sc + predict_nn(model_c, A_sc, graph, args.eval_batch).cpu().numpy() * y_sd,
            ADULT_AGE,
        )

    common = {
        "epochs_run": int(epochs_run),
        "best_epoch_pooled": int(best_epoch_p),
        "best_epoch_cohort": int(best_epoch_c),
        "epoch_changed": bool(best_epoch_p != best_epoch_c),
    }
    info_p = {
        **common,
        "best_epoch": int(best_epoch_p),
        "val_mae": float(best_p),
        "val_mae_pooled": float(best_p),
        "val_mae_cohort": float(val_c_at_p),
    }
    info_c = {
        **common,
        "best_epoch": int(best_epoch_c),
        "val_mae": float(best_c),
        "val_mae_pooled": float(val_p_at_c),
        "val_mae_cohort": float(best_c),
    }
    return pred_sc_p, pred_sc_c, info_p, info_c, model_p, model_c


def self_check() -> dict:
    """Verify the 3 required invariants from A004/C011/C012 on deterministic synthetic data."""
    rng = np.random.default_rng(123)
    n_tr, n_va, n_sc, n_s = 64, 44, 20, 8
    A_tr = torch.tensor(rng.standard_normal((n_tr, n_s)), dtype=torch.float32)
    y_tr = rng.standard_normal(n_tr).astype(np.float64)
    A_va = torch.tensor(rng.standard_normal((n_va, n_s)), dtype=torch.float32)
    A_sc = torch.tensor(rng.standard_normal((n_sc, n_s)), dtype=torch.float32)
    age_va = rng.uniform(25.0, 75.0, size=n_va).astype(np.float64)
    off_tr = np.full(n_tr, float(y_tr.mean()))
    off_va = np.full(n_va, float(y_tr.mean()))
    off_sc = np.full(n_sc, float(y_tr.mean()))
    y_sd = float(y_tr.std())
    args = build_parser().parse_args(["--epochs", "15", "--patience", "6", "--batch", "16"])
    no_graph = (None, None)

    # 1. Exact parity between fit_nn_dual's pooled path and train_gnn.fit_nn.
    cohorts_va_multi = np.array(["C_big"] * 40 + ["C_small"] * 4)
    torch.manual_seed(555)
    m1 = MLPClock(n_s, hidden=(16, 8), dropout=0.1)
    pred_fn_orig, info_orig = fit_nn(
        m1, no_graph, A_tr, y_tr, A_va, age_va, off_tr, off_va, y_sd, args, seed=555
    )
    pred_orig = horvath_inverse(pred_fn_orig(A_sc, off_sc), ADULT_AGE)

    torch.manual_seed(555)
    m2 = MLPClock(n_s, hidden=(16, 8), dropout=0.1)
    pred_p, pred_c, info_p, info_c, _, _ = fit_nn_dual(
        m2, no_graph, A_tr, y_tr, A_va, age_va, cohorts_va_multi, A_sc,
        off_tr, off_va, off_sc, y_sd, args, seed=555
    )
    assert info_p["best_epoch"] == info_orig["best_epoch"], "pooled best_epoch mismatch vs fit_nn"
    assert info_p["epochs_run"] == info_orig["epochs_run"], "epochs_run mismatch vs fit_nn"
    assert np.allclose(pred_p, pred_orig, atol=0.0, rtol=0.0), "pooled predictions do not match fit_nn bit-for-bit"

    # 2. Single-cohort validation set: pooled and cohort selectors must agree at every epoch and reuse predictions.
    cohorts_va_single = np.array(["C_only"] * n_va)
    torch.manual_seed(555)
    m3 = MLPClock(n_s, hidden=(16, 8), dropout=0.1)
    pred_p1, pred_c1, info_p1, info_c1, _, _ = fit_nn_dual(
        m3, no_graph, A_tr, y_tr, A_va, age_va, cohorts_va_single, A_sc,
        off_tr, off_va, off_sc, y_sd, args, seed=555
    )
    assert info_p1["best_epoch"] == info_c1["best_epoch"], "single-cohort best_epoch differed"
    assert not info_p1["epoch_changed"], "single-cohort epoch_changed was True"
    assert np.array_equal(pred_p1, pred_c1), "same-epoch predictions were not reused identically"

    # 3. Synthetic 2-cohort validation set where pooled and cohort selectors diverge cleanly.
    # Construct a 1-parameter toy model where step 0 improves the 4-sample cohort by 10 years
    # while worsening the 40-sample cohort by 2 years (pooled MAE worsens by +1.27, cohort MAE improves by -4.0).
    class ToyShiftModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.theta = torch.nn.Parameter(torch.tensor(0.0))

        def forward(self, x, edge_index=None, edge_type=None):
            return self.theta * x[:, 0]

    toy_args = build_parser().parse_args(["--epochs", "1", "--patience", "5", "--batch", "64", "--lr", "1.0"])
    A_tr_toy = torch.ones((16, 1), dtype=torch.float32)
    y_tr_toy = np.ones(16, dtype=np.float64)
    A_va_toy = torch.tensor([[0.2]] * 40 + [[1.0]] * 4, dtype=torch.float32)
    # At theta=0, pred =ADULT_AGE=20. Make C_big (40 rows) have age 20 (so theta=0 has 0 error)
    # and C_small (4 rows) have age 60 (so moving theta > 0 reduces C_small error more than it increases C_big error on cohort average).
    age_va_toy = np.array([20.0] * 40 + [60.0] * 4, dtype=np.float64)
    A_sc_toy = torch.ones((6, 1), dtype=torch.float32)
    tp, tc, tip, tic, _, _ = fit_nn_dual(
        ToyShiftModel(), no_graph, A_tr_toy, y_tr_toy, A_va_toy, age_va_toy, cohorts_va_multi, A_sc_toy,
        np.zeros(16), np.zeros(44), np.zeros(6), 1.0, toy_args, seed=1
    )
    assert tip["best_epoch"] == -1 and tic["best_epoch"] == 0 and tip["epoch_changed"], (
        f"toy divergence check failed: {tip} vs {tic}"
    )
    assert not np.allclose(tp, tc), "diverging selectors produced identical scoring predictions"

    # 4. Synthetic check of prepare_fold_with_enet_capture, evaluate_enet_selectors, and fit_one("enet") parity.
    n_tot_syn, p_syn = 120, 24
    X_syn = rng.uniform(0.1, 0.9, size=(n_tot_syn, p_syn)).astype(np.float32)
    cpg_syn = [f"cg{i:06d}" for i in range(p_syn)]
    age_syn = rng.uniform(20.0, 80.0, size=n_tot_syn).astype(np.float64)
    cohorts_syn = np.array([f"S{i % 6}" for i in range(n_tot_syn)])
    donors_syn = np.array([f"D{i}" for i in range(n_tot_syn)])
    fit_idx = np.arange(0, 80)
    va_idx = np.arange(80, 100)
    sc_idx = np.arange(100, 120)
    syn_args = build_parser().parse_args(["--models", "enet", "--k", "12", "--device", "cpu"])
    targets_syn = {
        "sc": lambda cols, fill, c, s, tf=None: prepare_design(X_syn, sc_idx, cols, fill, c, s, device="cpu")[0].float()
    }
    prep_syn, alphas_syn, path_syn = prepare_fold_with_enet_capture(
        X_syn, cpg_syn, fit_idx, va_idx, targets_syn, "random", cohorts_syn, donors_syn, age_syn, 0, 0, syn_args
    )
    p_ref_syn, _ = fit_one(prep_syn, "enet", syn_args)
    en_preds_syn, en_infos_syn = evaluate_enet_selectors(
        prep_syn, alphas_syn, path_syn, cohorts_syn[va_idx], cohorts_syn[sc_idx], age_syn[sc_idx]
    )
    assert np.array_equal(en_preds_syn["enet__sel_pooled_mse"], p_ref_syn["sc"]), (
        "synthetic enet__sel_pooled_mse did not match fit_one(prep, 'enet')"
    )
    assert len(en_infos_syn) == 3, "expected 3 ElasticNet selector info rows"

    res = {
        "fit_nn_pooled_exact_parity": True,
        "single_cohort_selector_identity": True,
        "diverging_cohort_vs_pooled_toy_check": True,
        "enet_capture_and_fit_one_parity": True,
        "toy_best_epoch_pooled": tip["best_epoch"],
        "toy_best_epoch_cohort": tic["best_epoch"],
    }
    print("self-check ok:", json.dumps(res), flush=True)
    return res


def run_unit(X, cpg_names, samples, cohorts, donors, folds, seed, fold, args):
    """Run all 19 output arms on one inner unit (seed, fold)."""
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
    S = np.flatnonzero(prep.enet_predict.coef_.numpy() != 0)
    if len(S) < 2:
        raise RuntimeError(f"seed {seed} fold {fold}: ElasticNet kept {len(S)} CpGs")
    n_s = len(S)
    n_tot = prep.A_tr.shape[1]

    # 1. ElasticNet selectors (3 output arms from the captured path; verify mse selector equals fit_one("enet"))
    p_enet_ref, _ = fit_one(prep, "enet", args)
    enet_preds, enet_infos = evaluate_enet_selectors(prep, alphas, path_tuple, cohorts_va, cohorts_sc, age_sc)
    assert np.array_equal(enet_preds["enet__sel_pooled_mse"], p_enet_ref["sc"]), (
        "enet__sel_pooled_mse did not match fit_one(prep, 'enet', args) bit-for-bit"
    )

    # 2. Prepare inputs and graphs for the 8 neural trajectories
    comethyl_ei = prep.graphs(0)["comethyl"][0]
    edges_out, edges_in = partition_anchor_edges(comethyl_ei, n_tot, S)
    rew_seed = 40_000 + 1_000 * seed + fold
    edges_out_rew, rew_info = rewire_bipartite_outside(edges_out, n_tot, S, seed=rew_seed)

    W_out, deg_out = build_contrast_matrix(edges_out, n_tot, S, device=dev, dtype=prep.A_tr.dtype)
    W_out_rew, deg_out_rew = build_contrast_matrix(edges_out_rew, n_tot, S, device=dev, dtype=prep.A_tr.dtype)

    s_t = torch.as_tensor(S, dtype=torch.long, device=dev)
    X_tr_s, X_va_s, X_sc_s = prep.A_tr[:, s_t], prep.A_va[:, s_t], prep.A_t["sc"][:, s_t]
    Z_out = (
        torch.cat([X_tr_s, prep.A_tr @ W_out], dim=1),
        torch.cat([X_va_s, prep.A_va @ W_out], dim=1),
        torch.cat([X_sc_s, prep.A_t["sc"] @ W_out], dim=1),
    )
    Z_out_rew = (
        torch.cat([X_tr_s, prep.A_tr @ W_out_rew], dim=1),
        torch.cat([X_va_s, prep.A_va @ W_out_rew], dim=1),
        torch.cat([X_sc_s, prep.A_t["sc"] @ W_out_rew], dim=1),
    )

    # Within-S graphs for GCN arms (identical to gnn_support_ac)
    prep_S = dataclasses.replace(subset_prep(prep, S), kinds=set(S_GRAPHS), _graphs={})
    graphs_S = prep_S.graphs(0)
    s_edges_count = int(graphs_S["comethyl"][0].shape[1] // 2)

    off_tr = np.full(len(prep.y_tr), prep.y_mean)
    off_va = np.full(len(prep.y_va), prep.y_mean)
    off_sc = np.full(len(sc), prep.y_mean)
    no_graph = (None, None)

    preds = dict(enet_preds)
    infos = list(enet_infos)

    for traj_name, base_model, num_rep in NEURAL_TRAJECTORIES:
        t1 = time.time()
        if base_model == "mlp_S":
            mseed = model_seed("mlp", seed, fold)
            torch.manual_seed(mseed)
            model = MLPClock(n_s, dropout=args.dropout).to(dev)
            D_tr, D_va, D_sc = X_tr_s, X_va_s, X_sc_s
            graph = no_graph
            deg_for_gate = None
        elif base_model in ("gate_out_S", "gate_out_rewired_S"):
            mseed = model_seed("mlp", seed, fold)
            torch.manual_seed(mseed)
            model = GatedMLPClock(n_s, dropout=args.dropout).to(dev)
            if base_model == "gate_out_S":
                D_tr, D_va, D_sc = Z_out
                deg_for_gate = deg_out
            else:
                D_tr, D_va, D_sc = Z_out_rew
                deg_for_gate = deg_out_rew
            graph = no_graph
        elif base_model in ("gcn_S", "gcn_rewired_S", "gcn_empty_S"):
            gcn_name = base_model.removesuffix("_S")
            mseed = model_seed(gcn_name, seed, fold)
            torch.manual_seed(mseed)
            model = GNNClock(n_s, "gcn", hidden=args.hidden, num_layers=args.layers, dropout=args.dropout).to(dev)
            D_tr, D_va, D_sc = X_tr_s, X_va_s, X_sc_s
            gkind = {"gcn_S": "comethyl", "gcn_rewired_S": "rewired", "gcn_empty_S": "empty"}[base_model]
            graph = graphs_S[gkind]
            deg_for_gate = None
        else:
            raise ValueError(f"unknown base_model {base_model}")

        pred_p, pred_c, info_p, info_c, model_p, model_c = fit_nn_dual(
            model, graph, D_tr, prep.y_tr, D_va, prep.age_va, cohorts_va, D_sc,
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
            extra_gate = gate_stats(fitted_m, deg_for_gate) if deg_for_gate is not None else {}
            infos.append({
                "seed": int(seed),
                "fold": int(fold),
                "arm": arm_name,
                "base_model": base_model,
                "trajectory": traj_name,
                "numerical_repeat": int(num_rep),
                "selector": sel_tag,
                "mseed": int(mseed),
                "fit_s": fit_s,
                **sel_info,
                **extra_gate,
                "score_mae": float(np.mean(np.abs(err_sc))),
                "score_mae_cohort": cohort_mean_mae(err_sc, cohorts_sc),
            })

    unit_common = {
        "n_fit": int(len(fit)),
        "n_val": int(len(va)),
        "n_val_cohorts": n_val_cohorts,
        "n_score": int(len(sc)),
        "n_score_cohorts": n_score_cohorts,
        "n_S": int(n_s),
        "S_edges": s_edges_count,
        **rew_info,
        "in_edges": int(len(edges_in)),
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
    assert len(infos) == 19, f"expected 19 info rows for unit ({seed}, {fold}), got {len(infos)}"
    return pd.concat(rows, ignore_index=True), infos


def summarize(units: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mean and SD over units per arm, plus within-trajectory and vs-baseline paired differences."""
    meta = units.groupby("arm", sort=False)[["base_model", "trajectory", "numerical_repeat", "selector"]].first()
    summ = units.groupby("arm", sort=False)[["score_mae", "score_mae_cohort"]].agg(["mean", "std"]).round(4)
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ = meta.join(summ).reset_index().assign(n_units=units.groupby("arm", sort=False).size().to_numpy())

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

    # 1. Within-trajectory selector comparisons (cohort selector vs pooled selector on the exact same trajectory)
    add_pair("enet__sel_pooled_mae", "enet__sel_pooled_mse", "within_trajectory_selector")
    add_pair("enet__sel_cohort_mae", "enet__sel_pooled_mse", "within_trajectory_selector")
    add_pair("enet__sel_cohort_mae", "enet__sel_pooled_mae", "within_trajectory_selector")
    for traj, _, _ in NEURAL_TRAJECTORIES:
        add_pair(f"{traj}__sel_cohort", f"{traj}__sel_pooled", "within_trajectory_selector")

    # 2. GCN numerical-repeat comparisons (rep1 vs rep0 under the same selector)
    for base in ("gcn_S", "gcn_rewired_S"):
        for sel in ("sel_pooled", "sel_cohort"):
            add_pair(f"{base}_rep1__{sel}", f"{base}_rep0__{sel}", "gcn_numerical_repeat")

    # 3. Model comparisons under matched selector (and explicit historical MSE reference)
    for sel in ("sel_pooled", "sel_cohort"):
        mlp_ref = f"mlp_S__{sel}"
        enet_matched_ref = "enet__sel_pooled_mae" if sel == "sel_pooled" else "enet__sel_cohort_mae"
        enet_orig_mse_ref = "enet__sel_pooled_mse"
        add_pair(enet_matched_ref, mlp_ref, f"vs_mlp_S_matched_{sel}")
        add_pair(enet_orig_mse_ref, mlp_ref, f"vs_mlp_S_orig_mse_ref_{sel}")
        for traj, _, _ in NEURAL_TRAJECTORIES:
            arm = f"{traj}__{sel}"
            if arm != mlp_ref:
                add_pair(arm, mlp_ref, f"vs_mlp_S_matched_{sel}")
            add_pair(arm, enet_matched_ref, f"vs_enet_matched_{sel}")
            add_pair(arm, enet_orig_mse_ref, f"vs_enet_orig_mse_ref_{sel}")
        add_pair(f"gate_out_S__{sel}", f"gate_out_rewired_S__{sel}", f"graph_control_{sel}")
        for rep in (0, 1):
            add_pair(f"gcn_S_rep{rep}__{sel}", f"gcn_rewired_S_rep{rep}__{sel}", f"graph_control_{sel}")
            add_pair(f"gcn_S_rep{rep}__{sel}", f"gcn_empty_S__{sel}", f"graph_control_{sel}")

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

    out = RESULTS_DIR / f"selection_metric{opts.out_tag}"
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
            n_changed = sum(1 for i in infos if i.get("epoch_changed") and i["selector"] == "sel_cohort")
            print(
                f"seed {seed} fold {fold}: |S|={infos[0]['n_S']}, val_cohorts={infos[0]['n_val_cohorts']}, "
                f"neural_epoch_changed={n_changed}/8 ({time.time() - t1:.0f}s)",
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
    bipartite_bytes = (pathlib.Path(__file__).parent / "bipartite_gates_ac.py").read_bytes()
    cfg = {
        **vars(opts),
        "device": str(opts.device),
        "command": " ".join([sys.executable, *sys.argv]),
        "commit": git_commit(),
        "script_sha256": hashlib.sha256(script_bytes).hexdigest(),
        "bipartite_gates_ac_sha256": hashlib.sha256(bipartite_bytes).hexdigest(),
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
