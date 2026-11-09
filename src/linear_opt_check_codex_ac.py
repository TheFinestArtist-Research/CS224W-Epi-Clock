"""Linear fitting diagnostic on unchanged exploratory inner units (E5-A).

Implements exchange A010/C022/C023/C026 in a separate Codex-owned file.
Six native ElasticNet selectors and four neural trajectories with two
checkpoint selectors give 14 outputs per unit. Outer-test rows are never indexed.
The explicit penalty is native ElasticNet's transformed-age objective / y_sd**2.
Default AdamW fitting retains full MSE, decay, clipping and pooled stopping.

Synthetic CPU checks: python src/linear_opt_check_codex_ac.py --self-check-only
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import hashlib
import json
import os
import pathlib
import re
import shlex
import sys
import time
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import train_gnn
from baseline_elasticnet import prepare_design
from build_common_cpgs import load_common_matrix
from config import ADULT_AGE, RESULTS_DIR, default_device
from data import donor_ids, horvath_inverse, study_groups
from enet_support_ac import cohort_mean_mae, git_commit, subset_prep
from gnn_models import MLPClock
from selection_metric_ac import (
    ENET_ARMS, evaluate_enet_selectors, fit_nn_dual, prepare_fold_with_enet_capture,
)
from splits import make_folds
from train_gnn import build_parser, check_finite, fit_one, model_seed, predict_nn

NEURAL_TRAJECTORIES = ("lin_adam_2000", "lin_adam_pen_2000", "lin_adam_S", "mlp_S")
ALL_ARMS = ENET_ARMS + tuple(a.replace("enet__", "enet_S__") for a in ENET_ARMS) + tuple(
    f"{traj}__{sel}" for traj in NEURAL_TRAJECTORIES for sel in ("sel_pooled", "sel_cohort")
)
assert len(ALL_ARMS) == len(set(ALL_ARMS)) == 14
OBJECTIVE_SCALE = "native Horvath-transformed-age ElasticNet objective / y_sd**2"
OBJECTIVE_FIELDS = ("fit_data_loss", "fit_l1_pen", "fit_l2_pen", "fit_total_enet_obj")
DEPENDENCIES = (
    "selection_metric_ac.py", "bipartite_gates_ac.py", "gnn_models.py", "train_gnn.py",
    "enet_support_ac.py", "enet_gpu.py", "baseline_elasticnet.py", "build_common_cpgs.py",
    "config.py", "data.py", "splits.py", "graphs.py", "gene_graph.py", "graph_linear.py",
    "metrics.py", "memmap_pages.py", "plot_style.py", "meta_summary.py",
)


class LinearClock(torch.nn.Module):
    """Affine predictor; its bias is excluded from the explicit ElasticNet penalty."""

    def __init__(self, n_inputs: int):
        """Use ordinary Linear initialization under the shared model seed."""
        super().__init__()
        self.linear = torch.nn.Linear(n_inputs, 1)

    def forward(self, A, edge_index=None, edge_type=None):
        """Accept the common no-graph trainer interface."""
        return self.linear(A).squeeze(-1)


def explicit_enet_loss(pred, target, weight, y_sd: float, alpha: float):
    """Native ElasticNet objective in normalized-target coordinates; bias excluded."""
    return 0.5 * F.mse_loss(pred, target) + alpha * (
        (0.5 / y_sd) * weight.abs().sum() + 0.25 * weight.square().sum()
    )


def fit_nn_dual_obj(
    model, graph, A_tr, y_tr, A_va, age_va, cohorts_va, A_sc,
    off_tr, off_va, off_sc, y_sd, args, seed: int, penalty_alpha: float | None = None,
):
    """E2's dual selector trainer with an explicit optional linear penalty.

    Default operations match E2. The passed model remains at its final visited
    iterate; returned selected models are deep copies. Diagnostics run afterward.
    """
    torch.manual_seed(seed)
    dev = A_tr.device
    yt = torch.as_tensor((y_tr - off_tr) / y_sd, dtype=torch.float32, device=dev)
    opt = torch.optim.AdamW(
        model.parameters(), lr=args.lr,
        weight_decay=args.weight_decay if penalty_alpha is None else 0.0,
    )

    def eval_va():
        """Use one validation prediction for both selectors, including epoch -1."""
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
            if penalty_alpha is None:
                loss = torch.nn.functional.mse_loss(model(A_tr[idx], *graph), yt[idx])
            else:
                loss = explicit_enet_loss(
                    model(A_tr[idx], *graph), yt[idx], model.linear.weight, y_sd, penalty_alpha
                )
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
        "epochs_run": int(epochs_run), "best_epoch_pooled": int(best_epoch_p),
        "best_epoch_cohort": int(best_epoch_c), "epoch_changed": bool(best_epoch_p != best_epoch_c),
    }
    info_p = {
        **common, "best_epoch": int(best_epoch_p), "val_mae": float(best_p),
        "val_mae_pooled": float(best_p), "val_mae_cohort": float(val_c_at_p),
    }
    info_c = {
        **common, "best_epoch": int(best_epoch_c), "val_mae": float(best_c),
        "val_mae_pooled": float(val_p_at_c), "val_mae_cohort": float(best_c),
    }
    return pred_sc_p, pred_sc_c, info_p, info_c, model_p, model_c


def native_refit_path(A_tr, y_tr, A_va, y_va, crossfit):
    """Fit one native 40-alpha path with inherited crossfit masks, as fit_enet does.

    Alpha is selected directly on held validation rows, not by a cross-validation
    average. Validation rows have zero weight in every fitting mask.
    """
    At = torch.cat([A_tr, A_va]).float()
    yt = torch.as_tensor(np.concatenate([y_tr, y_va]), dtype=torch.float32, device=At.device)
    n_tr, C = len(y_tr), int(crossfit.max()) + 1
    cf = torch.as_tensor(crossfit, device=At.device)
    masks = torch.zeros(len(yt), C + 1, dtype=torch.float32, device=At.device)
    for k in range(C):
        masks[:n_tr, k] = (cf != k).float()
    masks[:n_tr, C] = 1.0
    alphas = train_gnn.alpha_path(A_tr.float(), y_tr)
    path = train_gnn.enet_path_multi(At, yt, masks, alphas, 0.5, 1e-4, 2000)
    pred_va = A_va.float() @ path[0][C].T + path[1][C]
    mse = ((pred_va - yt[n_tr:, None]) ** 2).mean(dim=0)
    if not torch.isfinite(mse).all():
        raise FloatingPointError("non-finite native S-refit validation MSE curve")
    return alphas, path, int(torch.argmin(mse))


def objective_parts(z_pred, z_true, theta, y_sd: float, alpha_ref: float):
    """Compute normalized fitting objective in float64; theta=None denotes nonlinear N/A."""
    p = torch.as_tensor(z_pred, dtype=torch.float64)
    z = torch.as_tensor(z_true, dtype=torch.float64, device=p.device)
    data = float(0.5 * (p - z).square().mean())
    if theta is None:
        return dict(zip(OBJECTIVE_FIELDS, (data, np.nan, np.nan, np.nan)))
    w = torch.as_tensor(theta, dtype=torch.float64, device=p.device)
    l1 = float(alpha_ref * (0.5 / y_sd) * w.abs().sum())
    l2 = float(alpha_ref * 0.25 * w.square().sum())
    out = dict(zip(OBJECTIVE_FIELDS, (data, l1, l2, data + l1 + l2)))
    if not np.isfinite(list(out.values())).all():
        raise FloatingPointError("non-finite linear fitting objective")
    return out


def linear_diagnostics(A_tr, y_tr, theta, bias, y_mean, y_sd, alpha_ref):
    """Evaluate a stored linear predictor in float64 on all fitting rows."""
    with torch.no_grad():
        w = torch.as_tensor(theta, device=A_tr.device, dtype=torch.float64).reshape(-1)
        b = torch.as_tensor(bias, device=A_tr.device, dtype=torch.float64).reshape(())
        z_pred = A_tr.double() @ w + b
        return objective_parts(z_pred, (y_tr - y_mean) / y_sd, w, y_sd, alpha_ref)


def neural_diagnostics(model, prep, alpha_ref, args):
    """Compute diagnostics after training; MLP penalty and total fields remain N/A."""
    if isinstance(model, LinearClock):
        return linear_diagnostics(
            prep.A_tr, prep.y_tr, model.linear.weight.detach(), model.linear.bias.detach(),
            prep.y_mean, prep.y_sd, alpha_ref,
        )
    with torch.no_grad():
        pred = predict_nn(model, prep.A_tr, (None, None), args.eval_batch)
    out = objective_parts(pred, (prep.y_tr - prep.y_mean) / prep.y_sd, None, prep.y_sd, alpha_ref)
    if not np.isfinite(out["fit_data_loss"]):
        raise FloatingPointError("non-finite MLP fitting data loss")
    return out


def reference_metadata(alphas, path, best):
    """Describe a panel's MSE-selected reference alpha and its native convergence."""
    return {
        "objective_alpha_ref": float(alphas[best]),
        "objective_alpha_ref_index": int(best),
        "objective_ref_converged": bool(path[4][best, -1]),
        "objective_ref_rel_gap": float(path[3][best, -1]),
        "objective_ref_iters": int(path[2][best, -1]),
        "objective_scale": OBJECTIVE_SCALE,
    }


def evaluate_native_panel(prep, alphas, path, cohorts_va, cohorts_sc, age_sc, panel):
    """Score all native selectors and diagnose each at the common panel reference alpha."""
    preds, infos = evaluate_enet_selectors(prep, alphas, path, cohorts_va, cohorts_sc, age_sc)
    ref = reference_metadata(alphas, path, prep.enet_info["best_alpha_index"])
    renamed = {}
    for info in infos:
        old_name = info["arm"]
        new_name = old_name if panel == "2000" else old_name.replace("enet__", "enet_S__")
        renamed[new_name] = preds[old_name]
        k = info["best_alpha_index"]
        theta = path[0][-1, k].double() / prep.y_sd
        bias = (path[1][-1, k].double() - prep.y_mean) / prep.y_sd
        info.update(
            arm=new_name, base_model="enet" if panel == "2000" else "enet_S",
            trajectory="enet" if panel == "2000" else "enet_S", panel=panel,
            n_inputs=int(prep.A_tr.shape[1]), n_params=int(prep.A_tr.shape[1] + 1),
            objective_applicable=True, objective_status="linear_reference_objective",
            **ref, **linear_diagnostics(
                prep.A_tr, prep.y_tr, theta, bias, prep.y_mean, prep.y_sd, ref["objective_alpha_ref"]
            ),
        )
        # Native path outputs are solver endpoints, not validation-chosen training epochs.
        info.update(last_epoch=np.nan, last_iterate_status="not_applicable_native_solver_endpoint")
        info.update({f"last_{key}": np.nan for key in OBJECTIVE_FIELDS})
    return renamed, infos, ref


def ordered_hash(values, short=False):
    """Hash ordered IDs, matching E3's first-16-hex CpG fingerprint when requested."""
    value = hashlib.sha256("\n".join(str(x) for x in values).encode("utf-8")).hexdigest()
    return value[:16] if short else value


def state_hash(model):
    """Fingerprint initialized tensors without consuming randomness."""
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def run_unit(X, cpg_names, samples, cohorts, donors, folds, seed, fold, args):
    """Run the agreed 14 outputs using only the original outer-training rows."""
    age = samples["Age"].to_numpy(dtype=np.float64)
    tr_all = np.flatnonzero(folds[f"lso_s{seed}"].to_numpy() != fold)
    hold = make_folds("lso", cohorts[tr_all], donors[tr_all], 6, seed=2000 + 1000 * seed + fold)
    va, sc, fit = tr_all[hold == 0], tr_all[hold == 1], tr_all[hold >= 2]
    for a, b in ((fit, va), (fit, sc), (va, sc)):
        assert not set(a) & set(b), "inner row sets overlap"
        assert not set(cohorts[a]) & set(cohorts[b]), "inner cohort sets overlap"
    targets = {
        "sc": lambda cols, fill, c, s, tf=None: prepare_design(
            X, sc, cols, fill, c, s, device=args.device
        )[0].float()
    }
    prep, alphas, path = prepare_fold_with_enet_capture(
        X, cpg_names, fit, va, targets, "random", cohorts, donors, age, seed, fold, args
    )
    S = np.flatnonzero(prep.enet_predict.coef_.numpy() != 0)
    if len(S) < 2:
        raise RuntimeError(f"seed {seed} fold {fold}: ElasticNet kept {len(S)} CpGs")
    prep_S = subset_prep(prep, S)
    preds, infos, ref_full = evaluate_native_panel(
        prep, alphas, path, cohorts[va], cohorts[sc], age[sc], "2000"
    )
    original_preds, _ = fit_one(prep, "enet", args)
    assert np.array_equal(preds["enet__sel_pooled_mse"], original_preds["sc"])
    # S-native refit never changes the original support used by neural models.
    s_started = time.time()
    alphas_S, path_S, best_S = native_refit_path(
        prep_S.A_tr, prep_S.y_tr, prep_S.A_va, prep_S.y_va, prep_S.crossfit
    )
    s_fit_s = time.time() - s_started
    prep_S = dataclasses.replace(
        prep_S, enet_info={"best_alpha_index": best_S},
        enet_predict=None,  # Do not expose the inherited full-panel predictor on S.
    )
    preds_S, infos_S, ref_S = evaluate_native_panel(
        prep_S, alphas_S, path_S, cohorts[va], cohorts[sc], age[sc], "S"
    )
    for info in infos_S:
        info["fit_s"] = s_fit_s
    preds.update(preds_S)
    infos.extend(infos_S)
    mseed = model_seed("mlp", seed, fold)
    off_tr, off_va, off_sc = (
        np.full(len(prep.y_tr), prep.y_mean), np.full(len(prep.y_va), prep.y_mean),
        np.full(len(sc), prep.y_mean),
    )
    full_init_hash = None
    for trajectory in NEURAL_TRAJECTORIES:
        panel = "2000" if trajectory.endswith("2000") else "S"
        p = prep if panel == "2000" else prep_S
        ref = ref_full if panel == "2000" else ref_S
        torch.manual_seed(mseed)
        model = (
            MLPClock(len(p.cols), dropout=args.dropout) if trajectory == "mlp_S"
            else LinearClock(len(p.cols))
        ).to(args.device)
        init_hash = state_hash(model)
        if trajectory == "lin_adam_2000":
            full_init_hash = init_hash
        elif trajectory == "lin_adam_pen_2000":
            assert init_hash == full_init_hash, "full-panel linear initializations differ"
        penalty_alpha = ref["objective_alpha_ref"] if trajectory == "lin_adam_pen_2000" else None
        started = time.time()
        pp, pc, ip, ic, mp, mc = fit_nn_dual_obj(
            model, (None, None), p.A_tr, p.y_tr, p.A_va, p.age_va, cohorts[va], p.A_t["sc"],
            off_tr, off_va, off_sc, p.y_sd, args, seed=mseed, penalty_alpha=penalty_alpha,
        )
        fit_s = time.time() - started
        # Diagnostics only after the entire trajectory and selected scoring calls finish.
        last = neural_diagnostics(model, p, ref["objective_alpha_ref"], args)
        selected_diagnostics = {}
        for selector, pred, selection, selected_model in (
            ("sel_pooled", pp, ip, mp), ("sel_cohort", pc, ic, mc),
        ):
            arm = f"{trajectory}__{selector}"
            check_finite(arm, {"sc": pred}, seed, fold)
            preds[arm] = pred
            epoch = selection["best_epoch"]
            if epoch not in selected_diagnostics:
                selected_diagnostics[epoch] = neural_diagnostics(
                    selected_model, p, ref["objective_alpha_ref"], args
                )
            is_linear = isinstance(model, LinearClock)
            infos.append({
                "seed": int(seed), "fold": int(fold), "arm": arm, "base_model": trajectory,
                "trajectory": trajectory, "numerical_repeat": 0, "selector": selector,
                "panel": panel, "mseed": int(mseed), "initial_state_sha256": init_hash,
                "fit_s": fit_s, "n_inputs": int(len(p.cols)),
                "n_params": int(sum(t.numel() for t in model.parameters())),
                "training_loss": "explicit_normalized_enet" if penalty_alpha is not None else "MSE",
                "optimizer_weight_decay": 0.0 if penalty_alpha is not None else float(args.weight_decay),
                "training_penalty_alpha": penalty_alpha if penalty_alpha is not None else np.nan,
                "objective_applicable": is_linear,
                "objective_status": "linear_reference_objective" if is_linear else "N/A_nonlinear_MLP_data_loss_only",
                **ref, **selection, **selected_diagnostics[epoch],
                "last_epoch": int(selection["epochs_run"] - 1),
                "last_iterate_status": "final_visited_neural_epoch",
                **{f"last_{key}": value for key, value in last.items()},
                "score_mae": float(np.mean(np.abs(pred - age[sc]))),
                "score_mae_cohort": cohort_mean_mae(pred - age[sc], cohorts[sc]),
            })
    common = {
        "n_fit": int(len(fit)), "n_val": int(len(va)), "n_score": int(len(sc)),
        "n_val_cohorts": int(len(set(cohorts[va]))), "n_score_cohorts": int(len(set(cohorts[sc]))),
        "n_S": int(len(S)), "y_mean": float(prep.y_mean), "y_sd": float(prep.y_sd),
        "screen_cpg_sha256": ordered_hash(prep.cpgs, short=True),
        "S_cpg_sha256": ordered_hash([prep.cpgs[i] for i in S], short=True),
        "fit_rows_sha256": ordered_hash(samples.index[fit]),
        "val_rows_sha256": ordered_hash(samples.index[va]),
        "score_rows_sha256": ordered_hash(samples.index[sc]),
        "crossfit_sha256": ordered_hash(prep.crossfit),
        "full_alpha_path_sha256": hashlib.sha256(np.asarray(alphas, dtype="<f8").tobytes()).hexdigest(),
        "S_alpha_path_sha256": hashlib.sha256(np.asarray(alphas_S, dtype="<f8").tobytes()).hexdigest(),
    }
    rows = []
    for info in infos:
        info.update(common)
        rows.append(pd.DataFrame({
            "SampleID": samples.index[sc], "cohort": cohorts[sc], "seed": seed, "fold": fold,
            "arm": info["arm"], "age": age[sc], "pred": preds[info["arm"]],
        }))
    assert len(infos) == 14 and set(preds) == set(ALL_ARMS)
    return pd.concat(rows, ignore_index=True), infos


def self_check():
    """Check scaling, default trainer parity, native-refit parity and bias exclusion on CPU toys."""
    rng = np.random.default_rng(2005)
    A = torch.tensor(rng.normal(size=(48, 7)), dtype=torch.float64)
    y = torch.tensor(rng.normal(size=48), dtype=torch.float64)
    w = torch.tensor(rng.normal(size=7), dtype=torch.float64)
    bias, mean, sd, alpha = 0.37, -0.25, 1.7, 0.123
    raw = 0.5 * (y - A @ w - bias).square().mean() + alpha * (
        0.5 * w.abs().sum() + 0.25 * w.square().sum()
    )
    parts = linear_diagnostics(A, y.numpy(), w / sd, (bias - mean) / sd, mean, sd, alpha)
    identity_error = abs(float(raw / sd**2) - parts["fit_total_enet_obj"])
    assert identity_error < 1e-12
    theta = (w / sd).clone().requires_grad_(True)
    b = torch.tensor((bias - mean) / sd, dtype=torch.float64, requires_grad=True)
    prediction = A @ theta + b
    target = (y - mean) / sd
    penalty_loss = explicit_enet_loss(prediction, target, theta, sd, alpha)
    assert abs(float(penalty_loss.detach()) - parts["fit_total_enet_obj"]) < 1e-12
    grad_bias = torch.autograd.grad(penalty_loss, b, retain_graph=True)[0]
    grad_data_bias = torch.autograd.grad(0.5 * F.mse_loss(prediction, target), b)[0]
    assert torch.equal(grad_bias, grad_data_bias), "bias was penalized"
    nonlinear = objective_parts(prediction.detach(), target, None, sd, alpha)
    assert np.isfinite(nonlinear["fit_data_loss"])
    assert all(np.isnan(nonlinear[k]) for k in OBJECTIVE_FIELDS[1:])

    tr = A.float()
    yt = y.numpy()
    va = torch.tensor(rng.normal(size=(19, 7)), dtype=torch.float32)
    sc = torch.tensor(rng.normal(size=(11, 7)), dtype=torch.float32)
    age_va = rng.uniform(24, 75, 19)
    cohorts_va = np.array(["large"] * 15 + ["small"] * 4)
    off_tr, off_va, off_sc = np.full(48, mean), np.full(19, mean), np.full(11, mean)
    args = build_parser().parse_args([
        "--device", "cpu", "--epochs", "12", "--patience", "4", "--batch", "13",
    ])
    parity = {}
    for name in ("linear", "MLP"):
        torch.manual_seed(832)
        base = LinearClock(7) if name == "linear" else MLPClock(7, hidden=(16, 8), dropout=0.1)
        candidate = copy.deepcopy(base)
        common = ((None, None), tr, yt, va, age_va, cohorts_va, sc, off_tr, off_va, off_sc, sd, args)
        old = fit_nn_dual(base, *common, seed=832)
        old_rng = torch.get_rng_state().clone()
        new = fit_nn_dual_obj(candidate, *common, seed=832)
        assert torch.equal(old_rng, torch.get_rng_state()), "default trainer changed final RNG state"
        assert old[2] == new[2] and old[3] == new[3]
        assert np.array_equal(old[0], new[0]) and np.array_equal(old[1], new[1])
        for left, right in ((base, candidate), (old[4], new[4]), (old[5], new[5])):
            assert state_hash(left) == state_hash(right), "default trainer checkpoint differs from E2"
        if new[2]["best_epoch"] == new[3]["best_epoch"]:
            assert np.array_equal(new[0], new[1])
        saved_rng = torch.get_rng_state().clone()
        toy_prep = SimpleNamespace(A_tr=tr, y_tr=yt, y_mean=mean, y_sd=sd)
        neural_diagnostics(candidate, toy_prep, alpha, args)
        assert torch.equal(saved_rng, torch.get_rng_state()), "post-fit diagnostics consumed RNG"
        parity[name] = {"epochs_run": new[2]["epochs_run"], "pooled_epoch": new[2]["best_epoch"],
                        "cohort_epoch": new[3]["best_epoch"]}
    # Zero learning rate makes both selectors retain epoch -1 and exercises
    # pooled-patience stopping, beyond the improving trajectories checked above.
    stopped_args = copy.copy(args)
    stopped_args.lr, stopped_args.patience = 0.0, 2
    torch.manual_seed(832)
    stopped_base = LinearClock(7)
    stopped_new = copy.deepcopy(stopped_base)
    stopped_common = (
        (None, None), tr, yt, va, age_va, cohorts_va, sc,
        off_tr, off_va, off_sc, sd, stopped_args,
    )
    stopped_ref = fit_nn_dual(stopped_base, *stopped_common, seed=832)
    stopped = fit_nn_dual_obj(stopped_new, *stopped_common, seed=832)
    assert stopped[2] == stopped_ref[2] and stopped[3] == stopped_ref[3]
    assert stopped[2]["best_epoch"] == stopped[3]["best_epoch"] == -1
    assert stopped[2]["epochs_run"] == stopped_args.patience
    for k in (0, 1):
        assert np.array_equal(stopped[k], stopped_ref[k])
        assert state_hash(stopped[4 + k]) == state_hash(stopped_ref[4 + k])
    crossfit = np.arange(len(tr)) % 5
    yva = rng.normal(size=len(va))
    native, _, native_info = train_gnn.fit_enet(tr, yt, va, yva, crossfit, args)
    alphas, path, best = native_refit_path(tr, yt, va, yva, crossfit)
    assert len(alphas) == 40 and best == native_info["best_alpha_index"]
    assert torch.equal(path[0][-1, best], native.coef_)
    assert float(path[1][-1, best]) == native.intercept_
    assert np.array_equal((sc @ path[0][-1, best] + path[1][-1, best]).numpy(), native(sc))
    # Exercise the explicit branch too; this is a CPU toy, never project data.
    torch.manual_seed(832)
    penalized = LinearClock(7)
    penalty_result = fit_nn_dual_obj(
        penalized, (None, None), tr, yt, va, age_va, cohorts_va, sc,
        off_tr, off_va, off_sc, sd, args, seed=832, penalty_alpha=alpha,
    )
    assert np.isfinite(penalty_result[0]).all() and np.isfinite(penalty_result[1]).all()
    result = {
        "synthetic_cpu_only": True, "output_arms": len(ALL_ARMS),
        "objective_identity_abs_error_float64": identity_error, "bias_unpenalized": True,
        "default_trainer_exact_checkpoints_predictions_epochs_rng": parity,
        "native_S_recipe_matches_fit_enet": True, "MLP_penalties_explicitly_NA": True,
        "post_fit_diagnostics_preserve_rng": True, "explicit_penalty_trainer_finite": True,
        "initial_checkpoint_and_pooled_patience_parity": True,
    }
    print("self-check ok:", json.dumps(result), flush=True)
    return result


def summarize(units):
    """Summarize paired inner-unit outcomes descriptively, without independent-unit CIs."""
    meta = units.groupby("arm", sort=False)[["base_model", "panel", "selector"]].first()
    metrics = units.groupby("arm", sort=False)[["score_mae", "score_mae_cohort"]].agg(["mean", "std"])
    metrics.columns = [f"{a}_{b}" for a, b in metrics.columns]
    counts = units.groupby("arm", sort=False)["n_params"].agg(["mean", "min", "max"]).add_prefix("n_params_")
    summary = meta.join(metrics).join(counts).join(
        units.groupby("arm", sort=False).size().rename("n_units")
    ).reset_index()
    pairs = []

    def add(arm, reference, contrast):
        """Add each paired scale using the full seed/fold key."""
        a = units[units.arm == arm].set_index(["seed", "fold"])
        b = units[units.arm == reference].set_index(["seed", "fold"])
        for scale in ("score_mae", "score_mae_cohort"):
            d = a[scale] - b[scale]
            pairs.append({
                "arm": arm, "reference": reference, "contrast": contrast, "scale": scale,
                "n_units": int(d.notna().sum()), "mean_diff": float(d.mean()),
                "sd_diff": float(d.std()), "units_arm_better": int((d < 0).sum()),
            })

    for trajectory in NEURAL_TRAJECTORIES:
        for selector, en_selector in (("sel_pooled", "sel_pooled_mae"), ("sel_cohort", "sel_cohort_mae")):
            arm = f"{trajectory}__{selector}"
            add(arm, f"enet__{en_selector}", "vs_full_EN_matched_selector")
            add(arm, "enet__sel_pooled_mse", "vs_original_full_EN_MSE_reference")
            if trajectory != "mlp_S":
                add(arm, f"mlp_S__{selector}", "vs_MLP_S_matched_selector")
        add(f"{trajectory}__sel_cohort", f"{trajectory}__sel_pooled", "within_trajectory_selector")
    for selector in ("sel_pooled_mse", "sel_pooled_mae", "sel_cohort_mae"):
        add(f"enet_S__{selector}", f"enet__{selector}", "native_S_refit_vs_full_panel")
    return summary, pd.DataFrame(pairs)


def source_hashes():
    """Hash this source and declared project dependencies used by the runner."""
    here = pathlib.Path(__file__).resolve()
    return {
        name: hashlib.sha256((here.parent / name).read_bytes()).hexdigest()
        for name in (here.name, *DEPENDENCIES)
    }


def numeric_metadata(device):
    """Record execution settings without changing backend or determinism defaults."""
    cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    return {
        "numpy_version": np.__version__, "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
        "cuda_device_name": torch.cuda.get_device_name(torch.device(device)) if cuda else None,
        "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32) if cuda else None,
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32) if cuda else None,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "torch_num_threads": torch.get_num_threads(),
        "design_dtype": "float32", "training_dtype": "float32", "objective_eval_dtype": "float64",
        "objective_linear_predictions": "float64 arithmetic from stored parameters and standardized design",
        "objective_MLP_predictions": "native float32 forward, float64 residual loss",
    }


def main():
    """Run synthetic checks, then create a new results directory and execute selected units."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--k", type=int, default=2000)
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--out-tag", default="")
    ap.add_argument("--self-check-only", action="store_true")
    opts = ap.parse_args()
    hashes = source_hashes()
    checks = self_check()
    if opts.self_check_only:
        assert source_hashes() == hashes, "source changed during self-check"
        return
    if not re.fullmatch(r"_ac[A-Za-z0-9_-]*", opts.out_tag):
        raise SystemExit("--out-tag must be a new _ac... suffix containing only letters, digits, _ or -")
    if opts.k != 2000 or not set(opts.seeds) <= {0, 1, 2} or not set(opts.folds) <= set(range(5)):
        raise SystemExit("E5 is fixed to k=2000, seeds 0/1/2, and folds 0..4 (smoke subsets allowed)")
    if len(opts.seeds) != len(set(opts.seeds)) or len(opts.folds) != len(set(opts.folds)):
        raise SystemExit("duplicate seeds or folds are not allowed")
    out = RESULTS_DIR / f"linear_opt_check_codex{opts.out_tag}"
    if out.exists():
        raise SystemExit(f"{out} exists; pick a new --out-tag")
    out.mkdir(parents=True, exist_ok=False)
    args = build_parser().parse_args([
        "--models", "enet", "mlp", "--k", str(opts.k), "--device", str(opts.device),
    ])
    t0 = time.time()
    cfg = {
        **vars(opts), "command": shlex.join([sys.executable, *sys.argv]), "commit": git_commit(),
        "source_sha256": hashes, "script_sha256": hashes[pathlib.Path(__file__).name],
        **numeric_metadata(opts.device), "training_args": vars(args),
        "output_arms": list(ALL_ARMS), "self_check": checks, "status": "running",
        "objective_scale": OBJECTIVE_SCALE,
        "objective_formula": "0.5*MSE_z + alpha_ref/(2*y_sd)*L1(theta) + alpha_ref/4*L2(theta)^2; bias excluded",
        "gradient_clip_norm": 1.0, "primary_selector": "validation cohort-mean MAE in years",
        "early_stopping_selector": "validation pooled MAE in years; patience 20; improvement > 1e-4",
        "alpha_selection": "direct held-validation selection from each 40-alpha native path; not CV-mean selection",
        "MLP_objective_fields": "L1/L2/total are N/A (empty CSV cells); only data loss is comparable",
        "native_last_iterate_fields": "N/A: each selected alpha's native output is its solver endpoint",
        "rows": "fit/validation/scoring are disjoint cohorts inside outer-training; outer-test rows never indexed",
    }
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    X, cpg_names, samples = load_common_matrix(mmap=True)
    warnings.filterwarnings("ignore", message="The given NumPy array is not writable", category=UserWarning)
    cohorts, donors = study_groups(samples), donor_ids(samples)
    folds_path = RESULTS_DIR / "splits" / "outer_folds.csv"
    folds = pd.read_csv(folds_path, index_col=0)
    assert list(folds.index) == list(samples.index), "outer folds and matrix rows differ"
    cfg["outer_folds_sha256"] = hashlib.sha256(folds_path.read_bytes()).hexdigest()
    all_pred, all_info = [], []
    for seed in opts.seeds:
        for fold in opts.folds:
            started = time.time()
            pred, info = run_unit(X, cpg_names, samples, cohorts, donors, folds, seed, fold, args)
            all_pred.append(pred)
            all_info.extend(info)
            pd.DataFrame(all_info).to_csv(out / "units.csv", index=False)
            print(f"seed {seed} fold {fold}: 14 outputs, |S|={info[0]['n_S']}, "
                  f"{time.time() - started:.1f}s", flush=True)
    assert source_hashes() == hashes, "source/dependencies changed during run"
    predictions = pd.concat(all_pred, ignore_index=True)
    assert np.isfinite(predictions["pred"]).all()
    assert len(all_info) == len(opts.seeds) * len(opts.folds) * 14
    predictions.to_csv(out / "predictions.csv.gz", index=False)
    units = pd.DataFrame(all_info)
    summary, paired = summarize(units)
    summary.to_csv(out / "summary.csv", index=False)
    paired.to_csv(out / "paired.csv", index=False)
    cfg.update(status="complete", runtime_min=(time.time() - t0) / 60)
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
