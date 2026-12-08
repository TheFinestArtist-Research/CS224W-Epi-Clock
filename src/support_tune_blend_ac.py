"""Track 3 (Codex Experiments 1 & 2 + Safe 5-Rotation Ensemble): Support Tuning & Blends.

Implements:
1. Matched 4-configuration tuning (2 learning rates x 2 weight decays, including the P1
   default lr=1e-3, wd=1e-4) with 3 decoupled model/graph seeds per inner development unit
   across ``mlp_S`` and ``gcn_S`` (real, rewired, ER, empty) as the primary block, plus
   optional gated ``gin_S`` and ``sage_S`` secondary blocks.
2. Explicit export of aligned inner-validation and inner-scoring predictions (both Horvath
   transformed-age F(age) and years) with full provenance (fold_seed, outer_fold, rotation,
   model_rep, model_seed, graph_seed, config_id).
3. Matched ElasticNet blends in transformed-age coordinates (validation-selected w in
   {0.0, 0.1, ..., 1.0} and declared fixed 50/50 reference) against ``enet + mlp_S``,
   ``enet + ridge``, and ``enet + graph controls``, plus validation-error correlations.
4. Safe 5-rotation ensemble keeping cohort group 1 permanently excluded as the scoring set
   while rotating validation across cohort groups {0, 2, 3, 4, 5}.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy import stats
import torch

from build_common_cpgs import load_common_matrix
from config import ADULT_AGE, RESULTS_DIR, default_device
from data import donor_ids, horvath_inverse, horvath_transform, study_groups
from final_push_common_ac import (
    ROTATION_VAL_GROUPS,
    VAL_GROUP_TO_ROT_ID,
    atomic_write_csv,
    atomic_write_json,
    cohort_mean_mae,
    fit_nn_cohort_select,
    fit_ridge_grouped_cv,
    git_commit,
    mark_unit_done,
    pooled_mae,
    prepare_inner_unit,
    prepare_or_resume_run_dir,
    subset_prep_with_graphs,
)
from gnn_models import GNNClock, MLPClock
from train_gnn import graph_seed, model_seed

CONFIG_GRID: tuple[tuple[str, float, float], ...] = (
    ("cfg0_lr1e-3_wd1e-4", 1e-3, 1e-4),
    ("cfg1_lr1e-3_wd1e-3", 1e-3, 1e-3),
    ("cfg2_lr3e-4_wd1e-4", 3e-4, 1e-4),
    ("cfg3_lr3e-4_wd1e-3", 3e-4, 1e-3),
)

PRIMARY_NEURAL_ARMS: tuple[tuple[str, str, str | None], ...] = (
    ("mlp_S", "mlp", None),
    ("gcn_S", "gcn", "comethyl"),
    ("gcn_rewired_S", "gcn", "rewired"),
    ("gcn_er_S", "gcn", "er"),
    ("gcn_empty_S", "gcn", "empty"),
)

SECONDARY_NEURAL_ARMS: tuple[tuple[str, str, str | None], ...] = (
    ("gin_S", "gin", "comethyl"),
    ("gin_rewired_S", "gin", "rewired"),
    ("gin_er_S", "gin", "er"),
    ("gin_empty_S", "gin", "empty"),
    ("sage_S", "sage", "comethyl"),
    ("sage_rewired_S", "sage", "rewired"),
    ("sage_er_S", "sage", "er"),
    ("sage_empty_S", "sage", "empty"),
)

BLEND_GRID = tuple(round(0.1 * i, 1) for i in range(11))
S_GRAPH_KINDS = {"comethyl", "rewired", "er", "empty"}


def run_tuning_unit(
    X: np.ndarray,
    cpg_names: list[str],
    samples: pd.DataFrame,
    cohorts: np.ndarray,
    donors: np.ndarray,
    folds: pd.DataFrame,
    fold_seed: int,
    outer_fold: int,
    neural_arms: tuple[tuple[str, str, str | None], ...],
    n_reps: int,
    k: int,
    device: str,
) -> dict:
    """Run all linear, historical-reference, and 4-config x n_reps neural fits on one unit."""
    t0 = time.time()
    prep, parts = prepare_inner_unit(
        X, cpg_names, samples, cohorts, donors, folds, fold_seed, outer_fold, val_group=0, k=k, device=device
    )
    fit_rows, va_rows, sc_rows = parts["fit"], parts["va"], parts["sc"]
    age_va, age_sc = parts["age_va"], parts["age_sc"]
    cohorts_fit, cohorts_va, cohorts_sc = parts["cohorts_fit"], parts["cohorts_va"], parts["cohorts_sc"]
    dev = torch.device(device)

    S_idx = np.flatnonzero(prep.enet_predict.coef_.numpy() != 0).astype(np.int64)
    prep_S = subset_prep_with_graphs(prep, S_idx, kinds=S_GRAPH_KINDS)

    # 1. Linear baselines on P_2000: enet and cohort-CV ridge
    enet_va_f = prep.base["va"].astype(np.float64)
    enet_sc_f = prep.base["sc"].astype(np.float64)
    enet_va_yr = horvath_inverse(enet_va_f, ADULT_AGE)
    enet_sc_yr = horvath_inverse(enet_sc_f, ADULT_AGE)

    ridge_pred_fn, _, _, ridge_info = fit_ridge_grouped_cv(
        prep.A_tr, prep.y_tr, cohorts_fit, donors_tr=donors[fit_rows], seed=100 * fold_seed + outer_fold
    )
    ridge_va_f = ridge_pred_fn(prep.A_va)
    ridge_sc_f = ridge_pred_fn(prep.A_t["sc"])
    ridge_va_yr = horvath_inverse(ridge_va_f, ADULT_AGE)
    ridge_sc_yr = horvath_inverse(ridge_sc_f, ADULT_AGE)

    # 2. Historical pooled-selected rep=0 default MLP reference (reproducing enet_support_ac 3.6031)
    mseed_hist = model_seed("mlp", fold_seed, outer_fold, rep=0, rotation=0)
    torch.manual_seed(mseed_hist)
    mlp_hist = MLPClock(len(S_idx)).to(dev)
    hist_f, hist_yr, _, hist_info = fit_nn_cohort_select(
        mlp_hist,
        (None, None),
        prep_S.A_tr,
        prep_S.y_tr,
        prep_S.A_va,
        age_va,
        cohorts_va,
        {"sc": prep_S.A_t["sc"]},
        prep_S.y_mean,
        prep_S.y_sd,
        lr=1e-3,
        weight_decay=1e-4,
        seed=mseed_hist,
        select_by="pooled",
    )

    candidate_rows: list[dict] = []
    selected_rows: list[dict] = []
    pred_records: list[pd.DataFrame] = []

    def append_selected(arm: str, block: str, sel_cfg: str, va_f: np.ndarray, sc_f: np.ndarray, extra: dict) -> None:
        va_yr = horvath_inverse(va_f, ADULT_AGE)
        sc_yr = horvath_inverse(sc_f, ADULT_AGE)
        selected_rows.append(
            {
                "fold_seed": fold_seed,
                "outer_fold": outer_fold,
                "rotation": 0,
                "arm": arm,
                "block": block,
                "selected_config": sel_cfg,
                "n_fit": len(fit_rows),
                "n_val": len(va_rows),
                "n_score": len(sc_rows),
                "n_S": len(S_idx),
                "val_cohort_mae": round(cohort_mean_mae(va_yr - age_va, cohorts_va), 6),
                "val_pooled_mae": round(pooled_mae(va_yr - age_va), 6),
                "score_cohort_mae": round(cohort_mean_mae(sc_yr - age_sc, cohorts_sc), 6),
                "score_pooled_mae": round(pooled_mae(sc_yr - age_sc), 6),
                **extra,
            }
        )
        for split_role, r_idx, coh, age_vec, f_vec, yr_vec in (
            ("va", va_rows, cohorts_va, age_va, va_f, va_yr),
            ("sc", sc_rows, cohorts_sc, age_sc, sc_f, sc_yr),
        ):
            pred_records.append(
                pd.DataFrame(
                    {
                        "SampleID": samples.index[r_idx],
                        "cohort": coh,
                        "role": split_role,
                        "fold_seed": fold_seed,
                        "outer_fold": outer_fold,
                        "rotation": 0,
                        "arm": arm,
                        "selected_config": sel_cfg,
                        "age": age_vec,
                        "pred_f": f_vec,
                        "pred_years": yr_vec,
                    }
                )
            )

    append_selected("enet", "baseline", "enet_40alpha_mse", enet_va_f, enet_sc_f, {"best_alpha_idx": prep.enet_info["best_alpha_index"]})
    append_selected("ridge", "baseline", f"ridge_alpha_{ridge_info['best_alpha']:.2g}", ridge_va_f, ridge_sc_f, {})
    append_selected("mlp_S_hist_pooled_rep0", "historical_ref", "cfg0_pooled_rep0", hist_f["va"], hist_f["sc"], {"best_epoch": hist_info["best_epoch"]})

    # 3. 4-config x n_reps matched tuning across neural arms
    primary_names = {a[0] for a in PRIMARY_NEURAL_ARMS}
    selected_f_by_arm: dict[str, dict[str, np.ndarray]] = {
        "enet": {"va": enet_va_f, "sc": enet_sc_f},
        "ridge": {"va": ridge_va_f, "sc": ridge_sc_f},
    }

    for arm_name, arch, gkind in neural_arms:
        block_label = "primary" if arm_name in primary_names else "secondary"
        cfg_ens_va_f: dict[str, np.ndarray] = {}
        cfg_ens_sc_f: dict[str, np.ndarray] = {}
        cfg_val_cmae: dict[str, float] = {}

        for cfg_idx, (cfg_id, lr, wd) in enumerate(CONFIG_GRID):
            rep_va_f, rep_sc_f = [], []
            for rep in range(n_reps):
                mseed = model_seed(arch, fold_seed, outer_fold, rep=rep, rotation=0)
                gseed = graph_seed(fold_seed, outer_fold, rep=rep, rotation=0)
                graphs_rep = prep_S.graphs(rep)
                graph_tuple = graphs_rep[gkind] if gkind else (None, None)

                torch.manual_seed(mseed)
                if arch == "mlp":
                    mod = MLPClock(len(S_idx)).to(dev)
                else:
                    mod = GNNClock(len(S_idx), arch, hidden=32, num_layers=2, dropout=0.2).to(dev)

                t_f0 = time.time()
                pf, pyr, _, finfo = fit_nn_cohort_select(
                    mod,
                    graph_tuple,
                    prep_S.A_tr,
                    prep_S.y_tr,
                    prep_S.A_va,
                    age_va,
                    cohorts_va,
                    {"sc": prep_S.A_t["sc"]},
                    prep_S.y_mean,
                    prep_S.y_sd,
                    lr=lr,
                    weight_decay=wd,
                    seed=mseed,
                    select_by="cohort",
                )
                rep_va_f.append(pf["va"])
                rep_sc_f.append(pf["sc"])
                candidate_rows.append(
                    {
                        "fold_seed": fold_seed,
                        "outer_fold": outer_fold,
                        "rotation": 0,
                        "arm": arm_name,
                        "arch": arch,
                        "graph_kind": gkind or "none",
                        "block": block_label,
                        "config_idx": cfg_idx,
                        "config_id": cfg_id,
                        "lr": lr,
                        "weight_decay": wd,
                        "model_rep": rep,
                        "model_seed": mseed,
                        "graph_seed": gseed,
                        "n_S": len(S_idx),
                        "fit_s": round(time.time() - t_f0, 3),
                        **finfo,
                        "score_cohort_mae": round(cohort_mean_mae(pyr["sc"] - age_sc, cohorts_sc), 6),
                        "score_pooled_mae": round(pooled_mae(pyr["sc"] - age_sc), 6),
                    }
                )

            ens_va = np.mean(rep_va_f, axis=0)
            ens_sc = np.mean(rep_sc_f, axis=0)
            ens_va_yr = horvath_inverse(ens_va, ADULT_AGE)
            c_mae = cohort_mean_mae(ens_va_yr - age_va, cohorts_va)
            cfg_ens_va_f[cfg_id] = ens_va
            cfg_ens_sc_f[cfg_id] = ens_sc
            cfg_val_cmae[cfg_id] = c_mae

            # Also export equal-config 3-seed ensemble row so paired graph contrasts exist at every fixed config
            ens_sc_yr = horvath_inverse(ens_sc, ADULT_AGE)
            candidate_rows.append(
                {
                    "fold_seed": fold_seed,
                    "outer_fold": outer_fold,
                    "rotation": 0,
                    "arm": arm_name,
                    "arch": arch,
                    "graph_kind": gkind or "none",
                    "block": f"{block_label}_3rep_fixed_cfg",
                    "config_idx": cfg_idx,
                    "config_id": cfg_id,
                    "lr": lr,
                    "weight_decay": wd,
                    "model_rep": -1,
                    "model_seed": -1,
                    "graph_seed": -1,
                    "n_S": len(S_idx),
                    "fit_s": 0.0,
                    "best_epoch": -1,
                    "epochs_run": 0,
                    "val_cohort_mae": round(c_mae, 6),
                    "val_pooled_mae": round(pooled_mae(ens_va_yr - age_va), 6),
                    "gpu_peak_alloc_gb": 0.0,
                    "gpu_peak_reserved_gb": 0.0,
                    "score_cohort_mae": round(cohort_mean_mae(ens_sc_yr - age_sc, cohorts_sc), 6),
                    "score_pooled_mae": round(pooled_mae(ens_sc_yr - age_sc), 6),
                }
            )

        # Deterministic selection across CONFIG_GRID: lowest validation cohort-mean MAE (tie -> smaller config_idx)
        best_cfg_id = min(
            range(len(CONFIG_GRID)),
            key=lambda idx: (round(cfg_val_cmae[CONFIG_GRID[idx][0]], 8), idx),
        )
        chosen_cfg = CONFIG_GRID[best_cfg_id][0]
        append_selected(arm_name, block_label, chosen_cfg, cfg_ens_va_f[chosen_cfg], cfg_ens_sc_f[chosen_cfg], {})
        selected_f_by_arm[arm_name] = {"va": cfg_ens_va_f[chosen_cfg], "sc": cfg_ens_sc_f[chosen_cfg]}

    # 4. Experiment 2: Validation-selected and fixed 50/50 ElasticNet blends (zero extra training)
    blend_rows: list[dict] = []
    err_enet_va = enet_va_yr - age_va
    for comp_name, comp_f in selected_f_by_arm.items():
        if comp_name == "enet":
            continue
        comp_va_yr = horvath_inverse(comp_f["va"], ADULT_AGE)
        err_comp_va = comp_va_yr - age_va
        r_pear = float(stats.pearsonr(err_enet_va, err_comp_va).statistic) if len(err_enet_va) > 2 else float("nan")
        r_spear = float(stats.spearmanr(err_enet_va, err_comp_va).statistic) if len(err_enet_va) > 2 else float("nan")

        # Select w in BLEND_GRID minimizing inner-validation cohort-mean MAE (tie -> smaller w, closer to enet)
        best_w = 0.0
        best_w_val = float("inf")
        for w in BLEND_GRID:
            f_try = (1.0 - w) * enet_va_f + w * comp_f["va"]
            yr_try = horvath_inverse(f_try, ADULT_AGE)
            cm = cohort_mean_mae(yr_try - age_va, cohorts_va)
            if cm < best_w_val - 1e-8:
                best_w_val = cm
                best_w = w

        for mode_label, w_use in (("val_selected", best_w), ("fixed_50_50", 0.5)):
            va_b_f = (1.0 - w_use) * enet_va_f + w_use * comp_f["va"]
            sc_b_f = (1.0 - w_use) * enet_sc_f + w_use * comp_f["sc"]
            va_b_yr = horvath_inverse(va_b_f, ADULT_AGE)
            sc_b_yr = horvath_inverse(sc_b_f, ADULT_AGE)
            b_arm = f"blend_{mode_label}__enet_plus_{comp_name}"
            blend_rows.append(
                {
                    "fold_seed": fold_seed,
                    "outer_fold": outer_fold,
                    "blend_arm": b_arm,
                    "mode": mode_label,
                    "component": comp_name,
                    "weight_comp": w_use,
                    "selected_zero_weight": int(w_use == 0.0),
                    "val_err_pearson_with_enet": round(r_pear, 4),
                    "val_err_spearman_with_enet": round(r_spear, 4),
                    "val_cohort_mae": round(cohort_mean_mae(va_b_yr - age_va, cohorts_va), 6),
                    "val_pooled_mae": round(pooled_mae(va_b_yr - age_va), 6),
                    "score_cohort_mae": round(cohort_mean_mae(sc_b_yr - age_sc, cohorts_sc), 6),
                    "score_pooled_mae": round(pooled_mae(sc_b_yr - age_sc), 6),
                }
            )

    print(
        f"Track3 tune/blend s{fold_seed} f{outer_fold}: |S|={len(S_idx)}, "
        f"{len(neural_arms)} neural arms x {len(CONFIG_GRID)} cfgs x {n_reps} reps ({time.time() - t0:.1f}s)",
        flush=True,
    )
    return {
        "candidates": candidate_rows,
        "selected": selected_rows,
        "blends": blend_rows,
        "predictions": pd.concat(pred_records, ignore_index=True),
    }


def run_five_rotation_unit(
    X: np.ndarray,
    cpg_names: list[str],
    samples: pd.DataFrame,
    cohorts: np.ndarray,
    donors: np.ndarray,
    folds: pd.DataFrame,
    fold_seed: int,
    outer_fold: int,
    k: int,
    device: str,
) -> list[dict]:
    """Safe 5-rotation ensemble keeping scoring group 1 untouched across all 5 rotations."""
    t0 = time.time()
    dev = torch.device(device)
    rot_sc_f: dict[str, list[np.ndarray]] = {
        "enet": [],
        "ridge": [],
        "mlp_S": [],
        "gcn_S": [],
        "gcn_rewired_S": [],
        "gcn_er_S": [],
        "gcn_empty_S": [],
    }
    age_sc_ref = None
    cohorts_sc_ref = None

    for val_g in ROTATION_VAL_GROUPS:
        rot_id = VAL_GROUP_TO_ROT_ID[val_g]
        prep, parts = prepare_inner_unit(
            X, cpg_names, samples, cohorts, donors, folds, fold_seed, outer_fold, val_group=val_g, k=k, device=device
        )
        fit_rows, va_rows, sc_rows = parts["fit"], parts["va"], parts["sc"]
        age_va, age_sc = parts["age_va"], parts["age_sc"]
        cohorts_fit, cohorts_va, cohorts_sc = parts["cohorts_fit"], parts["cohorts_va"], parts["cohorts_sc"]
        if age_sc_ref is None:
            age_sc_ref = age_sc
            cohorts_sc_ref = cohorts_sc
        else:
            assert np.array_equal(age_sc_ref, age_sc), "Scoring set must stay identical across rotations"

        S_idx = np.flatnonzero(prep.enet_predict.coef_.numpy() != 0).astype(np.int64)
        prep_S = subset_prep_with_graphs(prep, S_idx, kinds=S_GRAPH_KINDS)

        rot_sc_f["enet"].append(prep.base["sc"].astype(np.float64))
        ridge_fn, _, _, _ = fit_ridge_grouped_cv(
            prep.A_tr, prep.y_tr, cohorts_fit, donors_tr=donors[fit_rows], seed=1000 * rot_id + 100 * fold_seed + outer_fold
        )
        rot_sc_f["ridge"].append(ridge_fn(prep.A_t["sc"]))

        for arm_name, arch, gkind in PRIMARY_NEURAL_ARMS:
            mseed = model_seed(arch, fold_seed, outer_fold, rep=0, rotation=rot_id)
            graphs_r = prep_S.graphs(0)
            gtup = graphs_r[gkind] if gkind else (None, None)
            torch.manual_seed(mseed)
            mod = MLPClock(len(S_idx)).to(dev) if arch == "mlp" else GNNClock(len(S_idx), arch).to(dev)
            pf, _, _, _ = fit_nn_cohort_select(
                mod,
                gtup,
                prep_S.A_tr,
                prep_S.y_tr,
                prep_S.A_va,
                age_va,
                cohorts_va,
                {"sc": prep_S.A_t["sc"]},
                prep_S.y_mean,
                prep_S.y_sd,
                lr=1e-3,
                weight_decay=1e-4,
                seed=mseed,
                select_by="cohort",
            )
            rot_sc_f[arm_name].append(pf["sc"])

    assert age_sc_ref is not None and cohorts_sc_ref is not None
    rows: list[dict] = []
    mean_f_by_arm = {arm: np.mean(f_list, axis=0) for arm, f_list in rot_sc_f.items()}
    for arm, f_ens in mean_f_by_arm.items():
        yr_ens = horvath_inverse(f_ens, ADULT_AGE)
        rows.append(
            {
                "fold_seed": fold_seed,
                "outer_fold": outer_fold,
                "arm": f"rot5__{arm}",
                "kind": "standalone_5rot",
                "score_cohort_mae": round(cohort_mean_mae(yr_ens - age_sc_ref, cohorts_sc_ref), 6),
                "score_pooled_mae": round(pooled_mae(yr_ens - age_sc_ref), 6),
            }
        )
    # Fixed 50/50 rotated blends (secondary analysis without cross-fit validation leakage)
    for comp in ("ridge", "mlp_S", "gcn_S", "gcn_rewired_S", "gcn_er_S", "gcn_empty_S"):
        f_b = 0.5 * mean_f_by_arm["enet"] + 0.5 * mean_f_by_arm[comp]
        yr_b = horvath_inverse(f_b, ADULT_AGE)
        rows.append(
            {
                "fold_seed": fold_seed,
                "outer_fold": outer_fold,
                "arm": f"rot5_blend50__enet_plus_{comp}",
                "kind": "fixed50_blend_5rot",
                "score_cohort_mae": round(cohort_mean_mae(yr_b - age_sc_ref, cohorts_sc_ref), 6),
                "score_pooled_mae": round(pooled_mae(yr_b - age_sc_ref), 6),
            }
        )
    print(f"Track3 5-rot s{fold_seed} f{outer_fold} done ({time.time() - t0:.1f}s)", flush=True)
    return rows


def summarize_track3(selected_df: pd.DataFrame, blends_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Summarize standalone tuned arms, paired contrasts, and Experiment 2 blends."""
    s_cols = ["score_cohort_mae", "score_pooled_mae", "val_cohort_mae", "val_pooled_mae"]
    summ_sel = selected_df.groupby(["block", "arm"], sort=False)[s_cols].agg(["mean", "std"]).round(5)
    summ_sel.columns = [f"{a}_{b}" for a, b in summ_sel.columns]
    summ_sel = summ_sel.reset_index().assign(
        n_units=selected_df.groupby(["block", "arm"], sort=False).size().to_numpy()
    )

    wide = selected_df.pivot_table(index=["fold_seed", "outer_fold"], columns="arm", values="score_cohort_mae")
    paired_rows = []
    for ref in ("enet", "mlp_S", "gcn_rewired_S", "gcn_er_S", "gcn_empty_S"):
        if ref not in wide.columns:
            continue
        for arm in wide.columns:
            if arm == ref:
                continue
            d = (wide[arm] - wide[ref]).dropna()
            paired_rows.append(
                {
                    "arm": arm,
                    "reference": ref,
                    "scale": "score_cohort_mae",
                    "n_units": len(d),
                    "mean_diff": round(float(d.mean()), 5),
                    "sd_diff": round(float(d.std()), 5),
                    "units_arm_lower_mae": int((d < 0).sum()),
                }
            )

    b_cols = [
        "score_cohort_mae",
        "score_pooled_mae",
        "weight_comp",
        "selected_zero_weight",
        "val_err_pearson_with_enet",
    ]
    summ_blend = blends_df.groupby(["mode", "blend_arm"], sort=False)[b_cols].agg(["mean", "std"]).round(5)
    summ_blend.columns = [f"{a}_{b}" for a, b in summ_blend.columns]
    summ_blend = summ_blend.reset_index().assign(
        n_units=blends_df.groupby(["mode", "blend_arm"], sort=False).size().to_numpy()
    )
    return summ_sel, pd.DataFrame(paired_rows), summ_blend


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--n-reps", type=int, default=3)
    ap.add_argument("--include-secondary-archs", action="store_true", help="include GIN_S and GraphSAGE_S secondary block")
    ap.add_argument("--run-rotations", action="store_true", help="also run safe 5-rotation ensemble block")
    ap.add_argument("--only-rotations", action="store_true", help="run ONLY the safe 5-rotation secondary block")
    ap.add_argument("--resume", action="store_true", help="resume from atomic per-unit DONE checkpoints")
    ap.add_argument("--k", type=int, default=2000)
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--out-tag", required=True)
    opts = ap.parse_args()

    out = RESULTS_DIR / f"support_tune_blend{opts.out_tag}"
    commit_sha = git_commit()
    lock_spec = {
        "track": "track3_support_tune_blend",
        "seeds": [int(x) for x in opts.seeds],
        "folds": [int(x) for x in opts.folds],
        "n_reps": int(opts.n_reps),
        "include_secondary_archs": bool(opts.include_secondary_archs),
        "run_rotations": bool(opts.run_rotations),
        "only_rotations": bool(opts.only_rotations),
        "k": int(opts.k),
        "commit": commit_sha,
    }
    units_root = prepare_or_resume_run_dir(out, bool(opts.resume), lock_spec)

    neural_arms = PRIMARY_NEURAL_ARMS + (SECONDARY_NEURAL_ARMS if opts.include_secondary_archs else ())

    t0 = time.time()
    X, cpg_names, samples = load_common_matrix(mmap=True)
    warnings.filterwarnings("ignore", message="The given NumPy array is not writable", category=UserWarning)
    cohorts, donors = study_groups(samples), donor_ids(samples)
    folds = pd.read_csv(RESULTS_DIR / "splits" / "outer_folds.csv", index_col=0)

    cand_frames, sel_frames, blend_frames, rot_frames = [], [], [], []
    for s in opts.seeds:
        for f in opts.folds:
            udir = units_root / f"s{int(s)}_f{int(f)}"
            if opts.resume and (udir / "DONE").exists():
                print(f"Skipping completed unit s{s} f{f} (DONE marker present)", flush=True)
                if not opts.only_rotations:
                    cand_frames.append(pd.read_csv(udir / "candidates.csv"))
                    sel_frames.append(pd.read_csv(udir / "selected.csv"))
                    blend_frames.append(pd.read_csv(udir / "blends.csv"))
                if opts.run_rotations or opts.only_rotations:
                    rot_frames.append(pd.read_csv(udir / "rotation5.csv"))
                continue

            if not opts.only_rotations:
                res = run_tuning_unit(
                    X, cpg_names, samples, cohorts, donors, folds, s, f, neural_arms, opts.n_reps, opts.k, str(opts.device)
                )
                c_df = pd.DataFrame(res["candidates"])
                s_df = pd.DataFrame(res["selected"])
                b_df = pd.DataFrame(res["blends"])
                atomic_write_csv(c_df, udir / "candidates.csv")
                atomic_write_csv(s_df, udir / "selected.csv")
                atomic_write_csv(b_df, udir / "blends.csv")
                atomic_write_csv(res["predictions"], udir / "predictions.csv.gz")
                cand_frames.append(c_df)
                sel_frames.append(s_df)
                blend_frames.append(b_df)

            if opts.run_rotations or opts.only_rotations:
                r_rows = run_five_rotation_unit(X, cpg_names, samples, cohorts, donors, folds, s, f, opts.k, str(opts.device))
                r_df = pd.DataFrame(r_rows)
                atomic_write_csv(r_df, udir / "rotation5.csv")
                rot_frames.append(r_df)

            mark_unit_done(udir, {"fold_seed": int(s), "outer_fold": int(f)})
            if sel_frames:
                atomic_write_csv(pd.concat(sel_frames, ignore_index=True), out / "selected_units.csv")
                atomic_write_csv(pd.concat(cand_frames, ignore_index=True), out / "all_candidates.csv")
                atomic_write_csv(pd.concat(blend_frames, ignore_index=True), out / "blend_units.csv")
            if rot_frames:
                atomic_write_csv(pd.concat(rot_frames, ignore_index=True), out / "rotation5_units.csv")

    if not opts.only_rotations:
        cand_df = pd.concat(cand_frames, ignore_index=True)
        sel_df = pd.concat(sel_frames, ignore_index=True)
        blend_df = pd.concat(blend_frames, ignore_index=True)
        summ_sel, paired_df, summ_blend = summarize_track3(sel_df, blend_df)

        atomic_write_csv(cand_df, out / "all_candidates.csv")
        atomic_write_csv(sel_df, out / "selected_units.csv")
        atomic_write_csv(blend_df, out / "blend_units.csv")
        atomic_write_csv(summ_sel, out / "summary_standalone.csv")
        atomic_write_csv(paired_df, out / "paired_standalone.csv")
        atomic_write_csv(summ_blend, out / "summary_blends.csv")
        pred_parts = [pd.read_csv(units_root / f"s{int(s)}_f{int(f)}" / "predictions.csv.gz") for s in opts.seeds for f in opts.folds]
        atomic_write_csv(pd.concat(pred_parts, ignore_index=True), out / "predictions_va_and_sc.csv.gz")

    if rot_frames:
        rot_df = pd.concat(rot_frames, ignore_index=True)
        atomic_write_csv(rot_df, out / "rotation5_units.csv")
        rot_summ = rot_df.groupby(["kind", "arm"], sort=False)[["score_cohort_mae", "score_pooled_mae"]].agg(["mean", "std"]).round(5)
        rot_summ.columns = [f"{a}_{b}" for a, b in rot_summ.columns]
        atomic_write_csv(rot_summ.reset_index(), out / "summary_rotation5.csv")

    atomic_write_json(
        {
            **vars(opts),
            "device": str(opts.device),
            "config_grid": [{"id": c[0], "lr": c[1], "weight_decay": c[2]} for c in CONFIG_GRID],
            "blend_grid": list(BLEND_GRID),
            "blend_scale": "Horvath transformed-age F(age), inverted to years",
            "primary_selector": "inner_validation_cohort_mean_mae",
            "rotation5_role": "secondary_fixed_cfg0_rep0",
            "commit": commit_sha,
            "torch": torch.__version__,
            "runtime_min": round((time.time() - t0) / 60.0, 2),
            "command": " ".join([sys.executable, *sys.argv]),
        },
        out / "config.json",
    )
    if not opts.only_rotations:
        print("\n=== Track 3 Standalone Summary ===")
        print(summ_sel.to_string(index=False))
        print("\n=== Track 3 Blends Summary ===")
        print(summ_blend.to_string(index=False))
    print(f"Track 3 complete in {(time.time() - t0) / 60.0:.2f} min")


if __name__ == "__main__":
    main()
