"""Track 4 (Codex Experiment 3 + External Native 27K Evaluation + Restricted-MLP IG Enrichment).

Performs matched ``--final`` fits across seeds {0, 1, 2} (using ``train_gnn.run_final``'s exact
whole-cohort validation split ``make_folds("lso", cohorts, donors, 6, seed=5000 + seed)``),
verifies ``weights_only=True`` fresh-load prediction agreement before any benchmark scoring, and
evaluates on ``ComputAgeBench`` benchmark studies:

1. Explicit per-endpoint and per-platform study/sample eligibility counts.
2. Healthy-control chronological-age MAE, MedAE, bias, study-level paired differences, and
   breakdowns by age group and platform with group sizes.
3. AA1/AA2 age-acceleration scores via ``benchmark_eval.aa_pvalues`` and ``benchmark_eval.scores``.
4. Native GPL8490 (27K) cross-platform missing-probe evaluation across all paired Track 1
   graph, rewired/empty, and strong non-graph (dense Ledoit-Wolf, panel Ridge, mask MLP) imputers.
5. Seed-wise Integrated Gradients and GenAge/CellAge hypergeometric enrichment (with BH FDR)
   for ``mlp_S`` alongside ``enet`` and ``gcn_S`` controls in the seed's screened gene universe.

Supports ``--fit-and-verify-only`` so pre-launch timing and bundle-reload verification never open
or score benchmark outcome files prior to frozen launch approval.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.covariance import LedoitWolf
import torch

from baseline_elasticnet import AGE_BINS, AGE_LABELS, prepare_design
from benchmark_eval import TISSUES, aa_pvalues, scores as compute_bench_scores, task_table
from build_bench_matrix import SAMPLES as BENCH_SAMPLES, gather_columns
from build_common_cpgs import load_common_matrix
from config import ADULT_AGE, DATA_DIR, RESULTS_DIR, default_device
from cross_platform_prop_ac import (
    GAMMA_GRID,
    NEURAL_IMPUTER_LRS,
    PRIMARY_MASK,
    RIDGE_ALPHA_GRID,
    MaskDenoisingMLP,
    MaskGraphImputer,
    _apply_panel_ridge,
    build_panel_masks,
    build_signed_laplacian,
    evaluate_masked_split,
    fit_spd_gmrf_on_support,
    solve_conditional_system,
    standardize_and_clip_imputed,
    train_neural_imputer,
)
from data import donor_ids, horvath_inverse, study_groups
from explain import integrated_gradients
from gene_graph import aging_gene_sets, cpg_gene_map
from final_push_common_ac import (
    SupportSubsetWrapper,
    atomic_write_csv,
    atomic_write_json,
    cohort_mean_mae,
    fit_nn_cohort_select,
    fit_ridge_grouped_cv,
    git_commit,
    pooled_mae,
    reconstruct_model_from_entry,
    subset_prep_with_graphs,
    verify_bundle_reload,
)
from gnn_models import GNNClock, MLPClock
from graphs import CorrelationGraph, random_graph_like, rewire_degree_preserving
from splits import make_folds
from support_tune_blend_ac import BLEND_GRID, CONFIG_GRID, PRIMARY_NEURAL_ARMS, S_GRAPH_KINDS
from train_gnn import build_parser, graph_seed, load_bundle, model_seed, predict_nn, prepare_fold

TOP_GENE_NS = (25, 50, 100, 200, 500)


def build_eligibility_table(meta: pd.DataFrame, tasks: pd.DataFrame) -> pd.DataFrame:
    """Compute exact study and sample eligibility counts across tissues, HC age, and AA1/AA2."""
    rows: list[dict] = []
    bsb = meta[meta["Tissue"].isin(TISSUES) & meta["Age"].notna()]
    hc_bsb = bsb[bsb["Condition"] == "HC"]

    rows.append(
        {
            "slice": "ALL_BENCHMARK",
            "n_samples": len(meta),
            "n_studies": int(meta["DatasetID"].nunique()),
            "n_hc_age_eligible": len(hc_bsb),
            "n_hc_studies": int(hc_bsb["DatasetID"].nunique()),
        }
    )
    for plat, grp in meta.groupby("PlatformID", sort=True):
        g_bsb = grp[grp["Tissue"].isin(TISSUES) & grp["Age"].notna()]
        g_hc = g_bsb[g_bsb["Condition"] == "HC"]
        plat_studies = set(grp["DatasetID"].unique())
        t_sub = tasks[tasks["DatasetID"].isin(plat_studies)]
        rows.append(
            {
                "slice": f"PlatformID={plat}",
                "n_samples": len(grp),
                "n_studies": int(grp["DatasetID"].nunique()),
                "n_hc_age_eligible": len(g_hc),
                "n_hc_studies": int(g_hc["DatasetID"].nunique()),
                "n_declared_aa1_tasks": int((t_sub["test"] == "AA1").sum()),
                "n_declared_aa2_tasks": int((t_sub["test"] == "AA2").sum()),
            }
        )
    return pd.DataFrame(rows)


def fit_final_seed(
    X: np.ndarray,
    cpg_names: list[str],
    samples: pd.DataFrame,
    cohorts: np.ndarray,
    donors: np.ndarray,
    gmap: pd.DataFrame,
    seed: int,
    n_reps: int,
    k: int,
    device: str,
    out_dir: Path,
) -> dict:
    """Fit all Track 4 standalone models, blends, and Track 1 imputers for one final seed."""
    t0 = time.time()
    age = samples["Age"].to_numpy(dtype=np.float64)
    hold = make_folds("lso", cohorts, donors, 6, seed=5000 + seed)
    tr = np.flatnonzero(hold != 0)
    va = np.flatnonzero(hold == 0)
    cohorts_tr, cohorts_va = cohorts[tr], cohorts[va]
    age_va = age[va]
    dev = torch.device(device)

    args = build_parser().parse_args(
        ["--models", "enet", "mlp", "gcn", "gcn_rewired", "gcn_er", "gcn_empty", "--k", str(k), "--device", str(device)]
    )
    targets = {
        "va": lambda cols, fill, c, s, tf=None: prepare_design(
            X, va, cols, fill, c, s, device=device, transform=tf
        )[0].float()
    }
    prep = prepare_fold(
        X, cpg_names, tr, va, targets, "lso", cohorts, donors, age, seed, 0, args, rotation=0
    )

    S_idx = np.flatnonzero(prep.enet_predict.coef_.numpy() != 0).astype(np.int64)
    prep_S = subset_prep_with_graphs(prep, S_idx, kinds=S_GRAPH_KINDS)
    K = len(prep.cols)

    # Linear models: enet and ridge
    enet_va_f = prep.base["va"].astype(np.float64)
    ridge_fn, ridge_w, ridge_b, ridge_info = fit_ridge_grouped_cv(
        prep.A_tr, prep.y_tr, cohorts_tr, donors_tr=donors[tr], seed=500 + seed
    )
    ridge_va_f = ridge_fn(prep.A_va)

    bundle_models: dict[str, dict] = {
        "enet": {
            "kind": "linear",
            "coef": prep.enet_predict.coef_.detach().cpu().float(),
            "intercept": float(prep.enet_predict.intercept_),
        },
        "ridge": {
            "kind": "linear",
            "coef": torch.as_tensor(ridge_w, dtype=torch.float32),
            "intercept": float(ridge_b),
        },
    }
    expected_va_f: dict[str, np.ndarray] = {"enet": enet_va_f, "ridge": ridge_va_f}
    selected_va_f: dict[str, np.ndarray] = {"enet": enet_va_f, "ridge": ridge_va_f}
    fit_rows_info: list[dict] = [
        {"seed": seed, "model": "enet", "selected_config": "enet_40alpha_mse", "n_inputs": K, "val_cohort_mae": cohort_mean_mae(horvath_inverse(enet_va_f, ADULT_AGE) - age_va, cohorts_va)},
        {"seed": seed, "model": "ridge", "selected_config": f"alpha_{ridge_info['best_alpha']:.2g}", "n_inputs": K, "val_cohort_mae": cohort_mean_mae(horvath_inverse(ridge_va_f, ADULT_AGE) - age_va, cohorts_va)},
    ]

    # Neural standalone models on S across 4-config grid x n_reps
    for arm_name, arch, gkind in PRIMARY_NEURAL_ARMS:
        best_cfg_idx = 0
        best_val_cmae = float("inf")
        best_rep_entries: list[dict] = []
        best_rep_va_list: list[np.ndarray] = []
        best_ens_va_f = None

        for cfg_idx, (cfg_id, lr, wd) in enumerate(CONFIG_GRID):
            rep_va_list = []
            rep_entries = []
            for rep in range(n_reps):
                mseed = model_seed(arch, seed, 0, rep=rep, rotation=0)
                graphs_r = prep_S.graphs(rep)
                gtup = graphs_r[gkind] if gkind else (None, None)
                torch.manual_seed(mseed)
                base_mod = MLPClock(len(S_idx)).to(dev) if arch == "mlp" else GNNClock(len(S_idx), arch).to(dev)
                pf, _, best_sd, finfo = fit_nn_cohort_select(
                    base_mod,
                    gtup,
                    prep_S.A_tr,
                    prep_S.y_tr,
                    prep_S.A_va,
                    age_va,
                    cohorts_va,
                    {},
                    prep_S.y_mean,
                    prep_S.y_sd,
                    lr=lr,
                    weight_decay=wd,
                    seed=mseed,
                    select_by="cohort",
                )
                base_mod.load_state_dict(best_sd)
                wrapper = SupportSubsetWrapper(base_mod.cpu(), S_idx, K, num_covariates=0)
                entry = {
                    "kind": "neural",
                    "arch": arch,
                    "num_sub_cpgs": int(len(S_idx)),
                    "full_num_cpgs": K,
                    "num_covariates": 0,
                    "support_idx": torch.as_tensor(S_idx, dtype=torch.long),
                    "edge_index": gtup[0].detach().cpu() if gtup[0] is not None else torch.empty((2, 0), dtype=torch.long),
                    "edge_type": gtup[1].detach().cpu() if gtup[1] is not None else None,
                    "settings": {"lr": lr, "weight_decay": wd, "hidden": 32, "layers": 2, "dropout": 0.2, "heads": 4, "mlp_width": 256},
                    "state_dict": {k_s: v_s.detach().cpu() for k_s, v_s in wrapper.state_dict().items()},
                    "val_cohort_mae": finfo["val_cohort_mae"],
                    "best_epoch": finfo["best_epoch"],
                }
                rep_entries.append(entry)
                rep_va_list.append(pf["va"])

            ens_va = np.mean(rep_va_list, axis=0)
            c_mae = cohort_mean_mae(horvath_inverse(ens_va, ADULT_AGE) - age_va, cohorts_va)
            if c_mae < best_val_cmae - 1e-8:
                best_val_cmae = c_mae
                best_cfg_idx = cfg_idx
                best_rep_entries = rep_entries
                best_rep_va_list = rep_va_list
                best_ens_va_f = ens_va

        assert best_ens_va_f is not None
        chosen_cfg_id = CONFIG_GRID[best_cfg_idx][0]
        selected_va_f[arm_name] = best_ens_va_f
        for r_i, (ent, direct_va_f) in enumerate(zip(best_rep_entries, best_rep_va_list)):
            m_key = f"{arm_name}__rep{r_i}"
            bundle_models[m_key] = ent
            # Non-circular reload reference: direct prediction from base_mod BEFORE wrapping/saving, for EVERY rep
            expected_va_f[m_key] = direct_va_f

        fit_rows_info.append(
            {
                "seed": seed,
                "model": arm_name,
                "selected_config": chosen_cfg_id,
                "n_inputs": int(len(S_idx)),
                "val_cohort_mae": round(best_val_cmae, 6),
            }
        )

    # Select blend weights strictly on validation group
    blend_specs: dict[str, tuple[str, float]] = {}
    for comp in ("ridge", "mlp_S", "gcn_S", "gcn_rewired_S", "gcn_er_S", "gcn_empty_S"):
        best_w, best_m = 0.0, float("inf")
        for w in BLEND_GRID:
            f_try = (1.0 - w) * enet_va_f + w * selected_va_f[comp]
            cm = cohort_mean_mae(horvath_inverse(f_try, ADULT_AGE) - age_va, cohorts_va)
            if cm < best_m - 1e-8:
                best_m = cm
                best_w = w
        blend_specs[f"blend_val__enet_plus_{comp}"] = (comp, best_w)
        blend_specs[f"blend_50__enet_plus_{comp}"] = (comp, 0.5)
        fit_rows_info.append(
            {
                "seed": seed,
                "model": f"blend_val__enet_plus_{comp}",
                "selected_config": f"w={best_w:.1f}",
                "n_inputs": K,
                "val_cohort_mae": round(best_m, 6),
            }
        )

    # Save and verify reloadable bundle (strictly weights_only=True safe!)
    bundle_obj = {
        "seed": int(seed),
        "cpgs": list(prep.cpgs),
        "cols": np.asarray(prep.cols, dtype=np.int64),
        "support_idx": np.asarray(S_idx, dtype=np.int64),
        "fill": np.asarray(prep.fill, dtype=np.float64),
        "center": prep.center.detach().cpu().float(),
        "scale": prep.scale.detach().cpu().float(),
        "y_mean": float(prep_S.y_mean),
        "y_sd": float(prep_S.y_sd),
        "train_rows": np.asarray(tr, dtype=np.int64),
        "val_rows": np.asarray(va, dtype=np.int64),
        "n_reps": int(n_reps),
        "blend_specs": {k_b: {"component": v_b[0], "weight": float(v_b[1])} for k_b, v_b in blend_specs.items()},
        "models": bundle_models,
    }
    bundle_path = out_dir / f"models_s{seed}.pt"
    torch.save(bundle_obj, bundle_path)
    size_mb = bundle_path.stat().st_size / 1e6
    if size_mb >= 9.8:
        raise RuntimeError(f"Bundle {bundle_path} is {size_mb:.2f} MB (>= 10 MB git guard limit)")
    reload_diffs = verify_bundle_reload(bundle_path, prep.A_va, expected_va_f, atol=1e-4)

    # Freeze Track 1 native-27K imputer hyperparameters & neural state_dicts during fit phase (BEFORE any benchmark file is opened)
    raw_tr = np.asarray(X[tr][:, prep.cols], dtype=np.float64)
    raw_va = np.asarray(X[va][:, prep.cols], dtype=np.float64)
    center_np = prep.center.detach().cpu().numpy().astype(np.float64)
    scale_np = prep.scale.detach().cpu().numpy().astype(np.float64)
    mlp_wrappers_va = [reconstruct_model_from_entry(bundle_models[f"mlp_S__rep{r_i}"], device=dev)[0] for r_i in range(n_reps)]

    def predict_mlp_full_z_va(Z_np: np.ndarray) -> np.ndarray:
        zt = torch.as_tensor(Z_np, dtype=torch.float32, device=dev)
        with torch.no_grad():
            outs = [float(prep_S.y_mean) + w_m(zt).detach().cpu().numpy().astype(np.float64) * float(prep_S.y_sd) for w_m in mlp_wrappers_va]
        return np.mean(outs, axis=0)

    pmask_27k = build_panel_masks(prep.cpgs, gmap=gmap)[PRIMARY_MASK]
    gseed = graph_seed(seed, 0, rep=0, rotation=0)
    cg = CorrelationGraph(0.45, 10).fit(prep.A_tr)
    ei_real = cg.edge_index_
    ei_rew = rewire_degree_preserving(ei_real, K, seed=gseed)
    ei_er = random_graph_like(ei_real, K, seed=gseed)
    ei_empty = torch.empty((2, 0), dtype=torch.long, device=dev)

    Xc = prep.A_tr.double() - prep.A_tr.double().mean(dim=0)
    Xc = Xc / Xc.norm(dim=0).clamp_min(1e-12)
    C_fit = (Xc.T @ Xc).detach().cpu().numpy()
    np.fill_diagonal(C_fit, 0.0)
    und_real = ei_real[:, ei_real[0] < ei_real[1]].cpu().numpy()
    und_rew = ei_rew[:, ei_rew[0] < ei_rew[1]].cpu().numpy()
    w_und_perm = np.random.default_rng(gseed + 31337).permutation(C_fit[und_real[0], und_real[1]])
    ei_rew_perm = torch.as_tensor(np.concatenate([und_rew, und_rew[::-1]], axis=1), dtype=torch.long, device=dev)
    w_rew_perm = torch.as_tensor(np.concatenate([w_und_perm, w_und_perm]), dtype=torch.float64)

    L_real = build_signed_laplacian(ei_real, torch.as_tensor(C_fit[ei_real[0].cpu().numpy(), ei_real[1].cpu().numpy()]), K)
    L_rew = build_signed_laplacian(ei_rew, torch.as_tensor(C_fit[ei_rew[0].cpu().numpy(), ei_rew[1].cpu().numpy()]), K)
    L_rew_perm = build_signed_laplacian(ei_rew_perm, w_rew_perm, K)
    L_er = build_signed_laplacian(ei_er, torch.as_tensor(C_fit[ei_er[0].cpu().numpy(), ei_er[1].cpu().numpy()]), K)

    fin_va = np.isfinite(raw_va)
    om_va = fin_va & pmask_27k[None, :]
    z_va_obs = np.where(om_va, (np.where(fin_va, raw_va, center_np[None, :]) - center_np[None, :]) / scale_np[None, :], 0.0)

    def val_mae_from_zhat(zh_va: np.ndarray) -> float:
        _, z_std = standardize_and_clip_imputed(zh_va, raw_va, om_va, center_np, scale_np)
        yr_m = horvath_inverse(predict_mlp_full_z_va(z_std), ADULT_AGE)
        return cohort_mean_mae(yr_m - age_va, cohorts_va)

    def select_lap_gamma(L_mat: np.ndarray) -> float:
        best_g, best_m = GAMMA_GRID[0], float("inf")
        for g in GAMMA_GRID:
            cm = val_mae_from_zhat(solve_conditional_system(L_mat + g * np.eye(K), z_va_obs, om_va))
            if cm < best_m - 1e-6:
                best_m, best_g = cm, g
        return float(best_g)

    g_real = select_lap_gamma(L_real)
    g_rew = select_lap_gamma(L_rew)
    g_rew_perm = select_lap_gamma(L_rew_perm)
    g_er = select_lap_gamma(L_er)

    A_tr_np = prep.A_tr.detach().cpu().numpy().astype(np.float64)
    O_p, U_p = np.flatnonzero(pmask_27k), np.flatnonzero(~pmask_27k)
    xm, ym = A_tr_np[:, O_p].mean(axis=0), A_tr_np[:, U_p].mean(axis=0)
    U_s, s_s, Vt_s = np.linalg.svd(A_tr_np[:, O_p] - xm, full_matrices=False)
    uty = U_s.T @ (A_tr_np[:, U_p] - ym)
    best_r_alpha, best_r_m, W_pr = float(RIDGE_ALPHA_GRID[0]), float("inf"), None
    for a_r in RIDGE_ALPHA_GRID:
        W_cand = Vt_s.T @ ((s_s[:, None] / (s_s[:, None] ** 2 + a_r)) * uty)
        cm = val_mae_from_zhat(_apply_panel_ridge(z_va_obs, om_va, O_p, U_p, W_cand, ym - xm @ W_cand))
        if cm < best_r_m - 1e-6:
            best_r_m, best_r_alpha, W_pr = cm, float(a_r), W_cand
    assert W_pr is not None
    b_pr = ym - xm @ W_pr

    Sigma_lw = LedoitWolf().fit(A_tr_np).covariance_
    Theta_lw = np.linalg.inv(Sigma_lw + 1e-4 * np.eye(K))
    Theta_lw = 0.5 * (Theta_lw + Theta_lw.T)
    np.linalg.cholesky(Theta_lw)
    d_inv = 1.0 / np.sqrt(np.clip(np.diag(Theta_lw), 1e-12, None))
    pcorr = np.abs(Theta_lw * np.outer(d_inv, d_inv))
    iu_r, iu_c = np.triu_indices(K, k=1)
    top_e = np.argsort(-pcorr[iu_r, iu_c], kind="stable")[: int(und_real.shape[1])]
    src_p, dst_p = iu_r[top_e], iu_c[top_e]
    ei_prec = torch.as_tensor(np.vstack([np.concatenate([src_p, dst_p]), np.concatenate([dst_p, src_p])]), dtype=torch.long, device=dev)
    ei_prec_rew = rewire_degree_preserving(ei_prec, K, seed=gseed + 500)
    Theta_gmrf, gmrf_real_info = fit_spd_gmrf_on_support(Sigma_lw, ei_prec, K, device=dev)
    Theta_gmrf_rew, gmrf_rew_info = fit_spd_gmrf_on_support(Sigma_lw, ei_prec_rew, K, device=dev)

    def _pack_sparse(M_sp: np.ndarray) -> dict:
        rr, cc = np.nonzero(M_sp)
        return {
            "row": rr.astype(np.int64),
            "col": cc.astype(np.int64),
            "val": M_sp[rr, cc].astype(np.float64),
            "K": int(M_sp.shape[0]),
        }

    fin_tr_t = torch.as_tensor(np.isfinite(raw_tr), dtype=torch.bool, device=dev)
    Z_tr_raw_t = torch.as_tensor(
        np.where(np.isfinite(raw_tr), (np.nan_to_num(raw_tr, nan=0.0) - center_np[None, :]) / scale_np[None, :], 0.0),
        dtype=torch.float32,
        device=dev,
    )
    z_va_t = torch.as_tensor(z_va_obs, dtype=torch.float32, device=dev)
    om_va_t = torch.as_tensor(om_va, dtype=torch.float32, device=dev)

    def val_eval_n(mod, ei):
        mod.eval()
        chunks = []
        with torch.no_grad():
            for ib in range(0, len(z_va_t), 256):
                chunks.append(mod(z_va_t[ib : ib + 256], om_va_t[ib : ib + 256], ei).detach().cpu().numpy().astype(np.float64))
        return val_mae_from_zhat(np.concatenate(chunks, axis=0))

    imp_seed = 800_000 + 1000 * seed
    neural_selected_lrs: dict[str, float] = {}
    gnn_imp_states: dict[str, dict] = {}
    mlp_imp_state: dict = {}
    for aname, bld, ei_a in (
        ("mask_mlp", lambda: MaskDenoisingMLP(K).to(dev), ei_empty),
        ("mask_gnn", lambda: MaskGraphImputer(K).to(dev), ei_real),
        ("mask_gnn_rewired", lambda: MaskGraphImputer(K).to(dev), ei_rew),
        ("mask_gnn_er", lambda: MaskGraphImputer(K).to(dev), ei_er),
        ("mask_gnn_empty", lambda: MaskGraphImputer(K).to(dev), ei_empty),
    ):
        best_mc, best_nv, best_lr_c = None, float("inf"), float(NEURAL_IMPUTER_LRS[0])
        for lr_c in NEURAL_IMPUTER_LRS:
            torch.manual_seed(imp_seed)
            mc_c, inf_c = train_neural_imputer(bld(), ei_a, Z_tr_raw_t, fin_tr_t, val_eval_n, lr=lr_c, seed=imp_seed)
            if inf_c["val_27k_mlp_cohort_mae"] < best_nv - 1e-6:
                best_nv = inf_c["val_27k_mlp_cohort_mae"]
                best_mc = copy.deepcopy(mc_c)
                best_lr_c = float(lr_c)
        assert best_mc is not None
        neural_selected_lrs[aname] = best_lr_c
        sd_cpu = {ks: vs.detach().cpu() for ks, vs in best_mc.state_dict().items()}
        if aname == "mask_mlp":
            mlp_imp_state = {"state_dict": sd_cpu}
        else:
            gnn_imp_states[aname] = {"state_dict": sd_cpu, "edge_index": ei_a.detach().cpu()}

    mlp_imp_path = out_dir / f"mask_mlp_s{seed}.pt"
    gnn_imp_path = out_dir / f"mask_gnns_s{seed}.pt"
    analytic_path = out_dir / f"imputer_analytic_s{seed}.pt"
    lw_paths = []
    step_lw = 700
    for p_idx, r0 in enumerate(range(0, K, step_lw)):
        lp = out_dir / f"theta_lw_p{p_idx}_s{seed}.pt"
        torch.save({"slice": torch.as_tensor(Theta_lw[r0 : r0 + step_lw], dtype=torch.float64)}, lp)
        lw_paths.append(lp)

    torch.save(
        {
            "O_p": O_p.astype(np.int64),
            "U_p": U_p.astype(np.int64),
            "W_pr": W_pr.astype(np.float64),
            "b_pr": b_pr.astype(np.float64),
            "L_real": _pack_sparse(L_real),
            "L_rew": _pack_sparse(L_rew),
            "L_rew_perm": _pack_sparse(L_rew_perm),
            "L_er": _pack_sparse(L_er),
            "Theta_gmrf": _pack_sparse(Theta_gmrf),
            "Theta_gmrf_rew": _pack_sparse(Theta_gmrf_rew),
            "n_lw_parts": len(lw_paths),
        },
        analytic_path,
    )
    torch.save(mlp_imp_state, mlp_imp_path)
    torch.save(gnn_imp_states, gnn_imp_path)
    for ip in (mlp_imp_path, gnn_imp_path, analytic_path, *lw_paths):
        isz = ip.stat().st_size / 1e6
        if isz >= 9.8:
            raise RuntimeError(f"Imputer bundle {ip} is {isz:.2f} MB (>= 10 MB git guard limit)")
        _ = load_bundle(ip)  # verify weights_only=True compatibility

    atomic_write_json(
        {
            "seed": int(seed),
            "gamma_real": g_real,
            "gamma_rew": g_rew,
            "gamma_rew_perm": g_rew_perm,
            "gamma_er": g_er,
            "ridge_alpha": best_r_alpha,
            "gmrf_real_info": gmrf_real_info,
            "gmrf_rew_info": gmrf_rew_info,
            "neural_selected_lrs": neural_selected_lrs,
        },
        out_dir / f"imputer_params_s{seed}.json",
    )

    print(
        f"Final seed {seed}: |S|={len(S_idx)}, bundle={size_mb:.2f} MB, "
        f"max_reload_diff={max(reload_diffs.values()):.2e} (all {len(reload_diffs)} models verified, {time.time() - t0:.1f}s)",
        flush=True,
    )
    return {
        "bundle_path": bundle_path,
        "fit_rows_info": fit_rows_info,
        "reload_diffs": reload_diffs,
    }


def _unpack_sparse(d: dict) -> np.ndarray:
    K = int(d["K"])
    M = np.zeros((K, K), dtype=np.float64)
    M[np.asarray(d["row"], dtype=np.int64), np.asarray(d["col"], dtype=np.int64)] = np.asarray(d["val"], dtype=np.float64)
    return M


def score_benchmark_from_bundle(
    bundle_path: Path,
    Xb: np.ndarray,
    bench_meta: pd.DataFrame,
    device: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score full benchmark matrix and native 27K rows strictly from frozen fit-phase bundles (zero X_train access)."""
    out_final_dir = bundle_path.parent
    b = load_bundle(bundle_path)
    seed = int(b["seed"])
    cols = np.asarray(b["cols"], dtype=np.int64)
    S_idx = np.asarray(b["support_idx"], dtype=np.int64)
    fill = np.asarray(b["fill"], dtype=np.float64)
    center = b["center"].float()
    scale = b["scale"].float()
    center_np = center.numpy().astype(np.float64)
    scale_np = scale.numpy().astype(np.float64)
    y_mean = float(b["y_mean"])
    y_sd = float(b["y_sd"])
    n_reps = int(b["n_reps"])
    dev = torch.device(device)

    B_raw = np.asarray(gather_columns(Xb, cols), dtype=np.float64)
    A_bench = prepare_design(B_raw, np.arange(len(B_raw)), np.arange(len(cols)), fill, center, scale)[0]
    A_bench_t = torch.as_tensor(A_bench, dtype=torch.float32, device=dev)

    preds_f: dict[str, np.ndarray] = {}
    for m_name in ("enet", "ridge"):
        m = b["models"][m_name]
        w = m["coef"].to(dev).float()
        icept = float(m["intercept"])
        preds_f[m_name] = (A_bench_t @ w + icept).detach().cpu().numpy().astype(np.float64)

    for arm_name, _, _ in PRIMARY_NEURAL_ARMS:
        rep_f = []
        for r_i in range(n_reps):
            ent = b["models"][f"{arm_name}__rep{r_i}"]
            w_mod, g_mod = reconstruct_model_from_entry(ent, device=dev)
            raw_out = predict_nn(w_mod, A_bench_t, g_mod, batch=2048).cpu().numpy().astype(np.float64)
            rep_f.append(y_mean + raw_out * y_sd)
        preds_f[arm_name] = np.mean(rep_f, axis=0)

    for b_name, spec in b["blend_specs"].items():
        comp = spec["component"]
        w_val = float(spec["weight"])
        preds_f[b_name] = (1.0 - w_val) * preds_f["enet"] + w_val * preds_f[comp]

    bench_rows = []
    for m_name, f_vec in preds_f.items():
        yr_vec = horvath_inverse(f_vec, ADULT_AGE)
        if not np.isfinite(yr_vec).all():
            raise FloatingPointError(f"Nonfinite benchmark prediction for {m_name}")
        bench_rows.append(
            pd.DataFrame({"SampleID": bench_meta.index, "seed": seed, "model": m_name, "pred": yr_vec})
        )

    # Load frozen fit-phase native-27K artifacts (zero training matrix access, zero selection!)
    imp_params = json.loads((out_final_dir / f"imputer_params_s{seed}.json").read_text(encoding="utf-8"))
    an_b = load_bundle(out_final_dir / f"imputer_analytic_s{seed}.pt")
    mlp_imp_b = load_bundle(out_final_dir / f"mask_mlp_s{seed}.pt")
    gnn_imp_b = load_bundle(out_final_dir / f"mask_gnns_s{seed}.pt")

    lw_slices = [
        load_bundle(out_final_dir / f"theta_lw_p{p_i}_s{seed}.pt")["slice"].double().numpy()
        for p_i in range(int(an_b["n_lw_parts"]))
    ]
    Theta_lw = np.concatenate(lw_slices, axis=0)
    O_p = np.asarray(an_b["O_p"], dtype=np.int64)
    U_p = np.asarray(an_b["U_p"], dtype=np.int64)
    W_pr = np.asarray(an_b["W_pr"], dtype=np.float64)
    b_pr = np.asarray(an_b["b_pr"], dtype=np.float64)
    L_real = _unpack_sparse(an_b["L_real"])
    L_rew = _unpack_sparse(an_b["L_rew"])
    L_rew_perm = _unpack_sparse(an_b["L_rew_perm"])
    L_er = _unpack_sparse(an_b["L_er"])
    Theta_gmrf = _unpack_sparse(an_b["Theta_gmrf"])
    Theta_gmrf_rew = _unpack_sparse(an_b["Theta_gmrf_rew"])

    enet_w = b["models"]["enet"]["coef"].numpy().astype(np.float64)
    enet_b = float(b["models"]["enet"]["intercept"])
    mlp_wrappers = [reconstruct_model_from_entry(b["models"][f"mlp_S__rep{r_i}"], device=dev)[0] for r_i in range(n_reps)]

    def predict_enet_f(Z_np: np.ndarray) -> np.ndarray:
        return Z_np @ enet_w + enet_b

    def predict_mlp_full_z(Z_np: np.ndarray) -> np.ndarray:
        zt = torch.as_tensor(Z_np, dtype=torch.float32, device=dev)
        with torch.no_grad():
            outs = [y_mean + w_m(zt).detach().cpu().numpy().astype(np.float64) * y_sd for w_m in mlp_wrappers]
        return np.mean(outs, axis=0)

    K = len(cols)
    ei_empty = torch.empty((2, 0), dtype=torch.long, device=dev)
    idx_27k = np.flatnonzero((bench_meta["PlatformID"] == "GPL8490").to_numpy())
    raw_27k = B_raw[idx_27k]
    fin_27k = np.isfinite(raw_27k)
    z_27k_obs = np.where(fin_27k, (np.where(fin_27k, raw_27k, center_np[None, :]) - center_np[None, :]) / scale_np[None, :], 0.0)

    imp_preds_27k: dict[str, np.ndarray] = {
        "mean_impute": z_27k_obs,
        "ledoit_wolf_dense": solve_conditional_system(Theta_lw, z_27k_obs, fin_27k),
        "panel_ridge": _apply_panel_ridge(z_27k_obs, fin_27k, O_p, U_p, W_pr, b_pr),
        "comethyl_fp": solve_conditional_system(L_real + float(imp_params["gamma_real"]) * np.eye(K), z_27k_obs, fin_27k),
        "comethyl_rewired_fp": solve_conditional_system(L_rew + float(imp_params["gamma_rew"]) * np.eye(K), z_27k_obs, fin_27k),
        "comethyl_rewired_permw_fp": solve_conditional_system(L_rew_perm + float(imp_params["gamma_rew_perm"]) * np.eye(K), z_27k_obs, fin_27k),
        "comethyl_er_fp": solve_conditional_system(L_er + float(imp_params["gamma_er"]) * np.eye(K), z_27k_obs, fin_27k),
        "gmrf_spd_fp": solve_conditional_system(Theta_gmrf, z_27k_obs, fin_27k),
        "gmrf_rewired_spd_fp": solve_conditional_system(Theta_gmrf_rew, z_27k_obs, fin_27k),
    }

    zt = torch.as_tensor(z_27k_obs, dtype=torch.float32, device=dev)
    omt = torch.as_tensor(fin_27k, dtype=torch.float32, device=dev)
    mlp_imp = MaskDenoisingMLP(K)
    mlp_imp.load_state_dict(mlp_imp_b["state_dict"])
    mlp_imp.to(dev).eval()
    with torch.no_grad():
        imp_preds_27k["mask_mlp"] = mlp_imp(zt, omt, ei_empty).detach().cpu().numpy().astype(np.float64)

    for aname, ent_g in gnn_imp_b.items():
        g_imp = MaskGraphImputer(K)
        g_imp.load_state_dict(ent_g["state_dict"])
        g_imp.to(dev).eval()
        ei_g = ent_g["edge_index"].to(dev)
        with torch.no_grad():
            imp_preds_27k[aname] = g_imp(zt, omt, ei_g).detach().cpu().numpy().astype(np.float64)

    rows_27k = []
    meta_27k = bench_meta.iloc[idx_27k]
    for imp_name, z_h in imp_preds_27k.items():
        _, z_std = standardize_and_clip_imputed(z_h, raw_27k, fin_27k, center_np, scale_np)
        f_en = predict_enet_f(z_std)
        f_ml = predict_mlp_full_z(z_std)
        f_bl = 0.5 * f_en + 0.5 * f_ml
        rows_27k.append(
            pd.DataFrame(
                {
                    "SampleID": meta_27k.index,
                    "DatasetID": meta_27k["DatasetID"].to_numpy(),
                    "Condition": meta_27k["Condition"].to_numpy(),
                    "Age": meta_27k["Age"].to_numpy(dtype=np.float64),
                    "seed": seed,
                    "imputer": imp_name,
                    "n_finite_in_P2000": fin_27k.sum(axis=1),
                    "n_finite_in_S": fin_27k[:, S_idx].sum(axis=1),
                    "pred_mlp_S": horvath_inverse(f_ml, ADULT_AGE),
                    "pred_enet": horvath_inverse(f_en, ADULT_AGE),
                    "pred_blend50": horvath_inverse(f_bl, ADULT_AGE),
                }
            )
        )

    return pd.concat(bench_rows, ignore_index=True), pd.concat(rows_27k, ignore_index=True)


def run_mlp_s_ig_enrichment(bundle_paths: list[Path], X_train: np.ndarray, device: str) -> pd.DataFrame:
    """Seed-wise Integrated Gradients & GenAge/CellAge enrichment in each seed's screened gene universe."""
    gmap = cpg_gene_map()["genes"]
    sets = aging_gene_sets()
    dev = torch.device(device)
    enr_rows: list[dict] = []

    for bp in bundle_paths:
        b = load_bundle(bp)
        seed = int(b["seed"])
        cols = np.asarray(b["cols"], dtype=np.int64)
        cpgs = list(b["cpgs"])
        fill = np.asarray(b["fill"], dtype=np.float64)
        center = b["center"].float()
        scale = b["scale"].float()
        va_rows = np.asarray(b["val_rows"], dtype=np.int64)
        n_reps = int(b["n_reps"])

        raw_va = np.asarray(X_train[va_rows][:, cols], dtype=np.float64)
        A_va = prepare_design(raw_va, np.arange(len(raw_va)), np.arange(len(cols)), fill, center, scale, device=dev)[0].float()
        rows_ig = torch.randperm(len(A_va), generator=torch.Generator().manual_seed(0))[: min(256, len(A_va))]
        A_ig = A_va[rows_ig.to(dev)]

        genes_of = {c: [g.strip() for g in str(gmap.get(c, "")).split(";") if g.strip() and g.strip() != "nan"] for c in cpgs}
        universe = set().union(*genes_of.values())

        imp_by_model: dict[str, np.ndarray] = {
            "enet": b["models"]["enet"]["coef"].abs().numpy().astype(np.float64)
        }
        for arm_name, _, _ in PRIMARY_NEURAL_ARMS:
            rep_igs = []
            for r_i in range(n_reps):
                ent = b["models"][f"{arm_name}__rep{r_i}"]
                w_mod, g_mod = reconstruct_model_from_entry(ent, device=dev)
                ig_vec = integrated_gradients(w_mod, A_ig, g_mod).numpy().astype(np.float64)
                rep_igs.append(ig_vec)
            imp_by_model[arm_name] = np.mean(rep_igs, axis=0)

        for m_name, imp_vec in imp_by_model.items():
            best_gene_score: dict[str, float] = {}
            for c_id, val in zip(cpgs, imp_vec):
                fval = float(val)
                if fval <= 0.0:
                    continue
                for g_sym in genes_of[c_id]:
                    if fval > best_gene_score.get(g_sym, 0.0):
                        best_gene_score[g_sym] = fval
            ranked = sorted(best_gene_score, key=lambda g_k: (-best_gene_score[g_k], g_k))
            for top_n in TOP_GENE_NS:
                chosen = set(ranked[:top_n]) & universe
                for set_name, gene_set in sets.items():
                    g_in = gene_set & universe
                    hits = len(chosen & g_in)
                    pval = float(stats.hypergeom.sf(hits - 1, len(universe), len(g_in), len(chosen)))
                    enr_rows.append(
                        {
                            "seed": seed,
                            "model": m_name,
                            "gene_set": set_name,
                            "top_n": top_n,
                            "n_positive_genes": len(ranked),
                            "n_chosen_in_universe": len(chosen),
                            "universe_genes": len(universe),
                            "set_in_universe": len(g_in),
                            "hits": hits,
                            "expected": round(len(chosen) * len(g_in) / max(len(universe), 1), 3),
                            "p": pval,
                        }
                    )

    df = pd.DataFrame(enr_rows)
    df["p_bh_all"] = stats.false_discovery_control(df["p"].fillna(1.0).to_numpy(), method="bh")
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--n-reps", type=int, default=3)
    ap.add_argument("--k", type=int, default=2000)
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--fit-and-verify-only", action="store_true", help="fit & verify reload without reading/scoring benchmark")
    ap.add_argument("--score-from", default=None, help="existing gnn_final folder name/path under results/ to score without refitting")
    ap.add_argument("--out-tag", required=True)
    opts = ap.parse_args()

    out_bench = RESULTS_DIR / f"benchmark{opts.out_tag}"
    t0 = time.time()

    if opts.score_from is not None:
        sf_cand = Path(opts.score_from)
        out_final = sf_cand if sf_cand.is_absolute() else (RESULTS_DIR / opts.score_from)
        if not out_final.exists():
            raise SystemExit(f"--score-from directory not found: {out_final}")
        if out_bench.exists() and any(out_bench.iterdir()):
            raise SystemExit(f"{out_bench} already exists and is non-empty; choose a fresh --out-tag")
        out_bench.mkdir(parents=True, exist_ok=True)
        bundle_paths = [out_final / f"models_s{s}.pt" for s in opts.seeds]
        for bp in bundle_paths:
            if not bp.exists():
                raise SystemExit(f"Missing frozen bundle {bp}")
        reload_summary = {"mode": f"scored_from_existing_{out_final.name}"}
    else:
        out_final = RESULTS_DIR / f"gnn_final{opts.out_tag}"
        for d in ([out_final] if opts.fit_and_verify_only else [out_final, out_bench]):
            if d.exists() and any(d.iterdir()):
                raise SystemExit(f"{d} already exists and is non-empty; choose a fresh --out-tag")
            d.mkdir(parents=True, exist_ok=True)

        X, cpg_names, samples = load_common_matrix(mmap=True)
        warnings.filterwarnings("ignore", message="The given NumPy array is not writable", category=UserWarning)
        cohorts, donors = study_groups(samples), donor_ids(samples)
        gmap = cpg_gene_map()

        fit_infos: list[dict] = []
        bundle_paths = []
        reload_summary = {}
        for s in opts.seeds:
            res_s = fit_final_seed(
                X, cpg_names, samples, cohorts, donors, gmap, s, opts.n_reps, opts.k, str(opts.device), out_final
            )
            fit_infos.extend(res_s["fit_rows_info"])
            bundle_paths.append(res_s["bundle_path"])
            reload_summary[f"seed_{s}"] = res_s["reload_diffs"]
            atomic_write_csv(pd.DataFrame(fit_infos), out_final / "fits.csv")

        enr_df = run_mlp_s_ig_enrichment(bundle_paths, X, str(opts.device))
        atomic_write_csv(enr_df, out_final / "enrichment_mlp_s_vs_controls.csv")

        if opts.fit_and_verify_only:
            atomic_write_json(
                {
                    **vars(opts),
                    "device": str(opts.device),
                    "mode": "fit_and_verify_only_no_benchmark_loaded",
                    "headline_comparison": "mlp_S vs enet, gcn_S vs gcn_rewired_S, and blend_val__enet_plus_mlp_S vs blend_val__enet_plus_ridge",
                    "reload_max_diffs": reload_summary,
                    "commit": git_commit(),
                    "torch": torch.__version__,
                    "runtime_min": round((time.time() - t0) / 60.0, 2),
                    "command": " ".join([sys.executable, *sys.argv]),
                },
                out_final / "config.json",
            )
            print("Fit-and-verify-only complete (benchmark files untouched).")
            return

    # Benchmark scoring (only when --fit-and-verify-only is False; consumes ONLY saved artifacts!)
    Xb = np.load(DATA_DIR / "processed/bench_common_betas.npy", mmap_mode="r")
    bench_meta = pd.read_csv(BENCH_SAMPLES, sep="\t", index_col=0)
    tasks = task_table()
    elig_df = build_eligibility_table(bench_meta, tasks)
    elig_df.to_csv(out_bench / "eligibility_counts.csv", index=False)

    bench_preds_all, native27k_all = [], []
    for bp in bundle_paths:
        bp_df, n27_df = score_benchmark_from_bundle(bp, Xb, bench_meta, str(opts.device))
        bench_preds_all.append(bp_df)
        native27k_all.append(n27_df)

    pred_df = pd.concat(bench_preds_all, ignore_index=True)
    atomic_write_csv(pred_df, out_bench / "bench_predictions.csv.gz")
    if opts.score_from is None:
        atomic_write_csv(pred_df, out_final / "bench_predictions.csv.gz")

    # AA1/AA2 & HC chronological-age evaluation
    pvals = aa_pvalues(pred_df, bench_meta, tasks)
    sc_df = compute_bench_scores(pred_df, bench_meta, pvals)
    pvals.to_csv(out_bench / "aa_pvalues.csv", index=False)
    sc_df.to_csv(out_bench / "scores.csv", index=False)

    cols_s = ["score", "AA2", "AA2_tasks", "AA1", "AA1_tasks", "hc_medae", "hc_mede", "hc_mae"]
    summ = sc_df.groupby("model", sort=False)[cols_s].agg(["mean", "std"]).round(5)
    summ.columns = [f"{c}_{st}" for c, st in summ.columns]
    summ = summ.reset_index().sort_values("score_mean", ascending=False)
    summ.to_csv(out_bench / "scores_summary.csv", index=False)

    # Study-level HC errors, paired differences vs enet, and subgroup tables with sample/study counts
    hc_meta = bench_meta[bench_meta["Tissue"].isin(TISSUES) & bench_meta["Age"].notna() & (bench_meta["Condition"] == "HC")].copy()
    hc_meta["age_group"] = pd.cut(hc_meta["Age"], AGE_BINS, labels=AGE_LABELS, right=False)
    merged_hc = pred_df.merge(hc_meta[["DatasetID", "PlatformID", "Age", "age_group"]], left_on="SampleID", right_index=True)
    merged_hc["abs_err"] = (merged_hc["pred"] - merged_hc["Age"]).abs()
    merged_hc["err"] = merged_hc["pred"] - merged_hc["Age"]

    hc_study = (
        merged_hc.groupby(["model", "seed", "DatasetID", "PlatformID"], sort=False)
        .agg(n_hc=("abs_err", "size"), mae=("abs_err", "mean"), medae=("abs_err", "median"), bias=("err", "median"))
        .reset_index()
    )
    hc_study.to_csv(out_bench / "hc_by_study_seed.csv", index=False)

    # Paired study-level MAE difference vs enet (averaged over seeds per study first)
    study_mean = hc_study.groupby(["model", "DatasetID"], sort=False)["mae"].mean().unstack("model")
    paired_study = []
    for m_col in study_mean.columns:
        if m_col == "enet":
            continue
        d = (study_mean[m_col] - study_mean["enet"]).dropna()
        paired_study.append(
            {
                "model": m_col,
                "reference": "enet",
                "n_hc_studies": len(d),
                "mean_study_mae_diff": round(float(d.mean()), 5),
                "sd_study_mae_diff": round(float(d.std()), 5),
                "studies_model_lower_mae": int((d < 0).sum()),
            }
        )
    pd.DataFrame(paired_study).to_csv(out_bench / "hc_paired_study_diffs.csv", index=False)

    # Subgroups by platform and age_group with explicit sample & study counts
    for g_col, fn_out in (("PlatformID", "hc_by_platform.csv"), ("age_group", "hc_by_age_group.csv")):
        sub_g = (
            merged_hc.groupby(["model", "seed", g_col], observed=False)
            .agg(n_samples=("abs_err", "size"), n_studies=("DatasetID", "nunique"), mae=("abs_err", "mean"), medae=("abs_err", "median"), bias=("err", "median"))
            .reset_index()
        )
        sub_agg = (
            sub_g.groupby(["model", g_col], observed=False)
            .agg(
                n_samples=("n_samples", "first"),
                n_studies=("n_studies", "first"),
                mae_mean=("mae", "mean"),
                mae_sd=("mae", "std"),
                medae_mean=("medae", "mean"),
                bias_mean=("bias", "mean"),
            )
            .round(5)
            .reset_index()
        )
        sub_agg.to_csv(out_bench / fn_out, index=False)

    # Native GPL8490 (27K) summary: study-equal mean per seed first, then mean/SD across seeds (never mixing study & seed SDs)
    n27_df = pd.concat(native27k_all, ignore_index=True)
    n27_df.to_csv(out_bench / "native_27k_predictions.csv.gz", index=False)
    n27_hc = n27_df[n27_df["Condition"] == "HC"].copy()
    for clk_col in ("pred_mlp_S", "pred_enet", "pred_blend50"):
        n27_hc[f"abs_err_{clk_col}"] = (n27_hc[clk_col] - n27_hc["Age"]).abs()
    n27_by_study = (
        n27_hc.groupby(["imputer", "seed", "DatasetID"], sort=False)
        .agg(
            n_hc=("Age", "size"),
            mean_finite_P2000=("n_finite_in_P2000", "mean"),
            mean_finite_S=("n_finite_in_S", "mean"),
            mlp_S_mae=("abs_err_pred_mlp_S", "mean"),
            enet_mae=("abs_err_pred_enet", "mean"),
            blend50_mae=("abs_err_pred_blend50", "mean"),
        )
        .reset_index()
    )
    n27_by_study.to_csv(out_bench / "native_27k_hc_by_study.csv", index=False)
    n27_pooled_seed = (
        n27_hc.groupby(["imputer", "seed"], sort=False)
        .agg(
            mlp_S_pooled_mae=("abs_err_pred_mlp_S", "mean"),
            enet_pooled_mae=("abs_err_pred_enet", "mean"),
            blend50_pooled_mae=("abs_err_pred_blend50", "mean"),
        )
        .reset_index()
    )
    n27_seed_study = (
        n27_by_study.groupby(["imputer", "seed"], sort=False)[["mlp_S_mae", "enet_mae", "blend50_mae"]]
        .mean()
        .reset_index()
        .merge(n27_pooled_seed, on=["imputer", "seed"])
    )
    n27_summ = (
        n27_seed_study.groupby("imputer", sort=False)[
            ["mlp_S_mae", "mlp_S_pooled_mae", "enet_mae", "blend50_mae"]
        ]
        .agg(["mean", "std"])
        .round(5)
    )
    n27_summ.columns = [f"{a}_{b}" for a, b in n27_summ.columns]
    n27_summ = n27_summ.reset_index().assign(
        n_seeds=n27_seed_study.groupby("imputer", sort=False).size().to_numpy(),
        n_hc_studies=int(n27_by_study["DatasetID"].nunique()),
        n_hc_samples=int(n27_hc["SampleID"].nunique()),
    )
    n27_summ.to_csv(out_bench / "native_27k_hc_summary.csv", index=False)

    cfg_payload = {
        **vars(opts),
        "device": str(opts.device),
        "headline_comparison": "mlp_S vs enet, gcn_S vs gcn_rewired_S, and blend_val__enet_plus_mlp_S vs blend_val__enet_plus_ridge",
        "reload_max_diffs": reload_summary,
        "commit": git_commit(),
        "torch": torch.__version__,
        "runtime_min": round((time.time() - t0) / 60.0, 2),
        "command": " ".join([sys.executable, *sys.argv]),
    }
    atomic_write_json(cfg_payload, out_bench / "config.json")
    if opts.score_from is None:
        atomic_write_json(cfg_payload, out_final / "config.json")
    print("\n=== Track 4 Benchmark Summary ===")
    print(summ[["model", "score_mean", "AA2_mean", "AA1_mean", "hc_medae_mean", "hc_mae_mean"]].to_string(index=False))
    print("\n=== Native 27K HC Summary ===")
    print(n27_summ.to_string(index=False))


if __name__ == "__main__":
    main()
