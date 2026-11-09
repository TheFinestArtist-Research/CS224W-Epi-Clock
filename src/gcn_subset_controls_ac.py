"""GCN and MLP subset-identity vs capacity controls: S (ElasticNet support) vs T (top-|r|) vs R (random) (exploratory, inner rows).

Designed in the Codex-Argon-Claude exchange (messages A005, C015, C016, A006, C019, C020).
Tests subset identity at fixed input/node count (|S| nodes and identical parameter counts across S, T,
and R) alongside within-subset real vs rewired vs empty graph controls. Different subsets also induce
different graphs, so an S advantage supports useful subset identity at fixed size rather than uniquely
identifying non-redundancy as the sole causal mechanism.

No outer-test row is loaded. All 15 inner units (seeds 0, 1, 2 x folds 0-4) match ``enet_support_ac.py``:
  - S: the |S| CpGs with non-zero weights in the original MSE-selected in-run ElasticNet
  - T: the |S| screened CpGs with largest |r(CpG, transformed age)| on the fitting rows
       (stable sort, then sorted column indices, identical to enet_support_ac)
  - R: |S| screened CpGs drawn without replacement using np.random.default_rng(9000 + 1000*seed + fold),
       then sorted column indices (identical to enet_support_ac)

Within each subset U in {S, T, R}:
  - The P1 graph (|r| >= 0.45, max_degree = 10) and its degree-preserving rewired and empty controls
    are rebuilt on U using ``subset_prep(prep, U)`` (matching ``gnn_support_ac.py``), and actual
    rebuilt edge counts, mean degrees, and isolated node fractions are logged.
  - All three subsets have identical size |S|, so ``MLPClock(|S|)`` and ``GNNClock(|S|, "gcn")`` have
    identical parameter counts and start from bit-for-bit identical initial weights across S, T, and R
    (using ``model_seed("mlp", seed, fold)`` and ``model_seed("gcn", seed, fold)``).
  - Six trajectories are fit per subset U:
      1. mlp_<U>                 (1 trajectory, numerical_repeat=0)
      2. gcn_empty_<U>           (1 trajectory, numerical_repeat=0)
      3. gcn_<U>_rep0            (real graph on U, numerical_repeat=0)
      4. gcn_<U>_rep1            (real graph on U, numerical_repeat=1)
      5. gcn_rewired_<U>_rep0    (rewired graph on U, numerical_repeat=0)
      6. gcn_rewired_<U>_rep1    (rewired graph on U, numerical_repeat=1)
  - Along each trajectory, both validation selectors (__sel_pooled and __sel_cohort) are retained
    from the unchanged pooled-stopping trajectory via ``selection_metric_ac.fit_nn_dual``.
  - Together with the 3 ElasticNet selectors captured from the single prepare_fold path
    (enet__sel_pooled_mse, enet__sel_pooled_mae, enet__sel_cohort_mae), this produces:
      3 + 3 x 6 x 2 = 39 output arms per unit (585 rows across 15 units).

Run self-checks only::

    python src/gcn_subset_controls_ac.py --self-check-only

Run smoke (seed 0, fold 0) or all 15 inner units::

    python src/gcn_subset_controls_ac.py --seeds 0 --folds 0 --out-tag _ac_argon_codex_e3_smoke_20261108
    python src/gcn_subset_controls_ac.py --seeds 0 1 2 --out-tag _ac_argon_codex_e3_20261108
"""

from __future__ import annotations

import argparse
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

from baseline_elasticnet import prepare_design
from build_common_cpgs import load_common_matrix
from config import RESULTS_DIR, default_device
from data import donor_ids, study_groups
from enet_support_ac import abs_corr, cohort_mean_mae, git_commit, subset_prep
from gnn_models import GNNClock, MLPClock
from gnn_support_ac import graph_info
from selection_metric_ac import (
    ENET_ARMS,
    evaluate_enet_selectors,
    fit_nn_dual,
    prepare_fold_with_enet_capture,
)
from splits import make_folds
from train_gnn import build_parser, check_finite, fit_one, model_seed

S_GRAPHS = {"comethyl", "rewired", "empty"}
SUBSETS = ("S", "T", "R")


def subset_trajectories(sub: str) -> tuple[tuple[str, str, str, int], ...]:
    """(trajectory_name, base_model, arch_kind, numerical_repeat) for subset ``sub``."""
    return (
        (f"mlp_{sub}", f"mlp_{sub}", "mlp", 0),
        (f"gcn_empty_{sub}", f"gcn_empty_{sub}", "empty", 0),
        (f"gcn_{sub}_rep0", f"gcn_{sub}", "comethyl", 0),
        (f"gcn_{sub}_rep1", f"gcn_{sub}", "comethyl", 1),
        (f"gcn_rewired_{sub}_rep0", f"gcn_rewired_{sub}", "rewired", 0),
        (f"gcn_rewired_{sub}_rep1", f"gcn_rewired_{sub}", "rewired", 1),
    )


ALL_NEURAL_TRAJECTORIES = tuple(
    item for sub in SUBSETS for item in subset_trajectories(sub)
)
ALL_ARMS = ENET_ARMS + tuple(
    f"{traj}__{sel}"
    for traj, _, _, _ in ALL_NEURAL_TRAJECTORIES
    for sel in ("sel_pooled", "sel_cohort")
)
assert len(ALL_ARMS) == 39, f"expected 39 output arms, got {len(ALL_ARMS)}"


def build_subsets(A_tr: torch.Tensor, y_tr: np.ndarray, enet_coef: np.ndarray, seed: int, fold: int) -> dict[str, np.ndarray]:
    """Construct S, T, and R subsets exactly as in enet_support_ac.py and cpg_redundancy_ac.py."""
    S = np.flatnonzero(enet_coef != 0).astype(np.int64)
    if len(S) < 2:
        raise RuntimeError(f"seed {seed} fold {fold}: ElasticNet kept {len(S)} CpGs")
    k_sub = len(S)
    n_screen = A_tr.shape[1]
    T = np.sort(np.argsort(-abs_corr(A_tr, y_tr), kind="stable")[:k_sub]).astype(np.int64)
    R = np.sort(
        np.random.default_rng(9000 + 1000 * seed + fold).choice(n_screen, size=k_sub, replace=False)
    ).astype(np.int64)
    assert len(S) == len(T) == len(R) == k_sub
    assert len(np.unique(S)) == k_sub and len(np.unique(T)) == k_sub and len(np.unique(R)) == k_sub
    return {"S": S, "T": T, "R": R}


def cpg_list_sha256(cpg_names: list[str], idx: np.ndarray) -> str:
    """First 16 hex digits of SHA-256 over the ordered CpG IDs of a subset."""
    payload = "\n".join(cpg_names[int(j)] for j in idx).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def self_check() -> dict:
    """Verify subset construction, initial-weight parity across S/T/R, and 39-arm structure."""
    rng = np.random.default_rng(2026)
    A_tr = torch.tensor(rng.standard_normal((80, 50)), dtype=torch.float32)
    y_tr = rng.standard_normal(80).astype(np.float64)
    coef = np.zeros(50, dtype=np.float64)
    coef[[1, 4, 7, 12, 19, 23, 31, 44]] = rng.standard_normal(8)
    subs = build_subsets(A_tr, y_tr, coef, seed=0, fold=0)
    assert [len(subs[k]) for k in SUBSETS] == [8, 8, 8]
    # Verify deterministic repeatability of T and R
    subs2 = build_subsets(A_tr, y_tr, coef, seed=0, fold=0)
    for k in SUBSETS:
        assert np.array_equal(subs[k], subs2[k]), f"subset {k} not deterministic"

    # Verify cross-subset initial weight parity for MLPClock and GNNClock
    mseed_mlp = model_seed("mlp", 0, 0)
    mseed_gcn = model_seed("gcn", 0, 0)
    mlp_states, gcn_states = [], []
    for _ in SUBSETS:
        torch.manual_seed(mseed_mlp)
        mlp_states.append(MLPClock(8, dropout=0.2).state_dict())
        torch.manual_seed(mseed_gcn)
        gcn_states.append(GNNClock(8, "gcn", hidden=32, num_layers=2, dropout=0.2).state_dict())
    for st in mlp_states[1:]:
        for k in mlp_states[0]:
            assert torch.equal(mlp_states[0][k], st[k]), f"MLP init mismatch across subsets on {k}"
    for st in gcn_states[1:]:
        for k in gcn_states[0]:
            assert torch.equal(gcn_states[0][k], st[k]), f"GCN init mismatch across subsets on {k}"

    n_params_mlp = sum(p.numel() for p in MLPClock(8, dropout=0.2).parameters())
    n_params_gcn = sum(p.numel() for p in GNNClock(8, "gcn", hidden=32, num_layers=2, dropout=0.2).parameters())
    res = {
        "n_output_arms": len(ALL_ARMS),
        "subset_size_and_determinism_ok": True,
        "cross_subset_mlp_init_exact_match": True,
        "cross_subset_gcn_init_exact_match": True,
        "toy_k8_params_mlp": int(n_params_mlp),
        "toy_k8_params_gcn": int(n_params_gcn),
    }
    print("self-check ok:", json.dumps(res), flush=True)
    return res


def run_unit(X, cpg_names, samples, cohorts, donors, folds, seed, fold, args):
    """Run all 39 output arms on one inner unit (seed, fold)."""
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

    # 2. Construct subsets S, T, R of identical size |S|
    enet_coef = prep.enet_predict.coef_.numpy()
    subsets = build_subsets(prep.A_tr, prep.y_tr, enet_coef, seed, fold)
    n_s = len(subsets["S"])
    overlaps = {
        "overlap_S_T": int(len(np.intersect1d(subsets["S"], subsets["T"]))),
        "overlap_S_R": int(len(np.intersect1d(subsets["S"], subsets["R"]))),
        "overlap_T_R": int(len(np.intersect1d(subsets["T"], subsets["R"]))),
    }
    sub_hashes = {
        f"cpg_sha256_{k}": cpg_list_sha256(prep.cpgs, idx) for k, idx in subsets.items()
    }

    for info in enet_infos:
        info.update({
            "subset": "full",
            "n_inputs": int(prep.A_tr.shape[1]),
            "n_params": int(prep.A_tr.shape[1] + 1),
            "subset_cpg_sha256": cpg_list_sha256(prep.cpgs, np.arange(len(prep.cpgs))),
            "subset_edges": np.nan,
            "subset_mean_degree": np.nan,
            "subset_isolated_frac": np.nan,
            "rewired_edges": np.nan,
            "rewired_mean_degree": np.nan,
            "rewired_isolated_frac": np.nan,
        })

    preds = dict(enet_preds)
    infos = list(enet_infos)

    off_tr = np.full(len(prep.y_tr), prep.y_mean)
    off_va = np.full(len(prep.y_va), prep.y_mean)
    off_sc = np.full(len(sc), prep.y_mean)
    no_graph = (None, None)

    mseed_mlp = model_seed("mlp", seed, fold)
    mseed_gcn = model_seed("gcn", seed, fold)

    for sub_name in SUBSETS:
        sub_idx = subsets[sub_name]
        prep_U = dataclasses.replace(subset_prep(prep, sub_idx), kinds=set(S_GRAPHS), _graphs={})
        graphs_U = prep_U.graphs(0)
        ginfo_real = graph_info(graphs_U["comethyl"][0], n_s)
        ginfo_rew = graph_info(graphs_U["rewired"][0], n_s)
        sub_hash = sub_hashes[f"cpg_sha256_{sub_name}"]

        D_tr, D_va, D_sc = prep_U.A_tr, prep_U.A_va, prep_U.A_t["sc"]

        for traj_name, base_model, arch_kind, num_rep in subset_trajectories(sub_name):
            t1 = time.time()
            if arch_kind == "mlp":
                mseed = mseed_mlp
                torch.manual_seed(mseed)
                model = MLPClock(n_s, dropout=args.dropout).to(dev)
                graph = no_graph
            else:
                mseed = mseed_gcn
                torch.manual_seed(mseed)
                model = GNNClock(n_s, "gcn", hidden=args.hidden, num_layers=args.layers, dropout=args.dropout).to(dev)
                graph = graphs_U[arch_kind]

            n_params = int(sum(p.numel() for p in model.parameters()))
            pred_p, pred_c, info_p, info_c, _, _ = fit_nn_dual(
                model, graph, D_tr, prep_U.y_tr, D_va, prep_U.age_va, cohorts_va, D_sc,
                off_tr, off_va, off_sc, prep_U.y_sd, args, seed=mseed,
            )
            fit_s = round(time.time() - t1, 2)

            for sel_tag, pred_vec, sel_info in (
                ("sel_pooled", pred_p, info_p),
                ("sel_cohort", pred_c, info_c),
            ):
                arm_name = f"{traj_name}__{sel_tag}"
                check_finite(arm_name, {"sc": pred_vec}, seed, fold)
                preds[arm_name] = pred_vec
                err_sc = pred_vec - age_sc
                infos.append({
                    "seed": int(seed),
                    "fold": int(fold),
                    "arm": arm_name,
                    "subset": sub_name,
                    "base_model": base_model,
                    "trajectory": traj_name,
                    "arch_kind": arch_kind,
                    "numerical_repeat": int(num_rep),
                    "selector": sel_tag,
                    "mseed": int(mseed),
                    "n_inputs": int(n_s),
                    "n_params": n_params,
                    "subset_cpg_sha256": sub_hash,
                    "subset_edges": int(ginfo_real["S_edges"]),
                    "subset_mean_degree": float(ginfo_real["S_mean_degree"]),
                    "subset_isolated_frac": float(ginfo_real["S_isolated_frac"]),
                    "rewired_edges": int(ginfo_rew["S_edges"]),
                    "rewired_mean_degree": float(ginfo_rew["S_mean_degree"]),
                    "rewired_isolated_frac": float(ginfo_rew["S_isolated_frac"]),
                    "fit_s": fit_s,
                    **sel_info,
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
        **overlaps,
        **sub_hashes,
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
    assert len(infos) == 39, f"expected 39 info rows for unit ({seed}, {fold}), got {len(infos)}"
    return pd.concat(rows, ignore_index=True), infos


def summarize(units: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mean and SD over units per arm, plus subset-identity, graph-control, and selector contrasts."""
    meta_cols = ["subset", "base_model", "trajectory", "numerical_repeat", "selector"]
    meta = units.groupby("arm", sort=False)[[c for c in meta_cols if c in units.columns]].first()
    p_stats = units.groupby("arm", sort=False)["n_params"].agg(
        n_params_mean="mean", n_params_min="min", n_params_max="max"
    ).round(1)
    summ = units.groupby("arm", sort=False)[["score_mae", "score_mae_cohort", "subset_edges", "subset_mean_degree", "subset_isolated_frac"]].agg(["mean", "std"]).round(4)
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

    for sel in ("sel_pooled", "sel_cohort"):
        # 1. Primary subset-identity contrasts (S vs T and S vs R at matched architecture, repeat, and selector)
        for other in ("T", "R"):
            add_pair(f"mlp_S__{sel}", f"mlp_{other}__{sel}", f"subset_identity_mlp_{sel}")
            add_pair(f"gcn_empty_S__{sel}", f"gcn_empty_{other}__{sel}", f"subset_identity_gcn_empty_{sel}")
            for rep in (0, 1):
                add_pair(f"gcn_S_rep{rep}__{sel}", f"gcn_{other}_rep{rep}__{sel}", f"subset_identity_gcn_real_{sel}")
                add_pair(f"gcn_rewired_S_rep{rep}__{sel}", f"gcn_rewired_{other}_rep{rep}__{sel}", f"subset_identity_gcn_rewired_{sel}")

        # 2. Within-subset graph controls (real vs rewired, real vs empty, real vs subset MLP)
        for sub in SUBSETS:
            add_pair(f"gcn_empty_{sub}__{sel}", f"mlp_{sub}__{sel}", f"within_{sub}_no_edge_vs_mlp_{sel}")
            for rep in (0, 1):
                add_pair(f"gcn_{sub}_rep{rep}__{sel}", f"gcn_rewired_{sub}_rep{rep}__{sel}", f"within_{sub}_graph_control_{sel}")
                add_pair(f"gcn_{sub}_rep{rep}__{sel}", f"gcn_empty_{sub}__{sel}", f"within_{sub}_graph_control_{sel}")
                add_pair(f"gcn_{sub}_rep{rep}__{sel}", f"mlp_{sub}__{sel}", f"within_{sub}_vs_subset_mlp_{sel}")

        # 3. Every candidate vs mlp_S__<sel> and vs matched/historical ElasticNet
        mlp_s_ref = f"mlp_S__{sel}"
        enet_matched = "enet__sel_pooled_mae" if sel == "sel_pooled" else "enet__sel_cohort_mae"
        enet_orig = "enet__sel_pooled_mse"
        add_pair(enet_matched, mlp_s_ref, f"vs_mlp_S_matched_{sel}")
        add_pair(enet_orig, mlp_s_ref, f"vs_mlp_S_orig_mse_ref_{sel}")
        for traj, _, _, _ in ALL_NEURAL_TRAJECTORIES:
            arm = f"{traj}__{sel}"
            if arm != mlp_s_ref:
                add_pair(arm, mlp_s_ref, f"vs_mlp_S_matched_{sel}")
            add_pair(arm, enet_matched, f"vs_enet_matched_{sel}")
            add_pair(arm, enet_orig, f"vs_enet_orig_mse_ref_{sel}")

    # 4. Within-trajectory selector contrasts (__sel_cohort vs __sel_pooled) and GCN numerical repeats (rep1 vs rep0)
    add_pair("enet__sel_pooled_mae", "enet__sel_pooled_mse", "within_trajectory_selector")
    add_pair("enet__sel_cohort_mae", "enet__sel_pooled_mse", "within_trajectory_selector")
    add_pair("enet__sel_cohort_mae", "enet__sel_pooled_mae", "within_trajectory_selector")
    for traj, _, _, _ in ALL_NEURAL_TRAJECTORIES:
        add_pair(f"{traj}__sel_cohort", f"{traj}__sel_pooled", "within_trajectory_selector")

    for sub in SUBSETS:
        for base in (f"gcn_{sub}", f"gcn_rewired_{sub}"):
            for sel in ("sel_pooled", "sel_cohort"):
                add_pair(f"{base}_rep1__{sel}", f"{base}_rep0__{sel}", "gcn_numerical_repeat")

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

    out = RESULTS_DIR / f"gcn_subset_controls{opts.out_tag}"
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
            s_edges = next(i["subset_edges"] for i in infos if i["subset"] == "S")
            t_edges = next(i["subset_edges"] for i in infos if i["subset"] == "T")
            r_edges = next(i["subset_edges"] for i in infos if i["subset"] == "R")
            print(
                f"seed {seed} fold {fold}: |S|={infos[0]['n_S']}, edges(S/T/R)={s_edges}/{t_edges}/{r_edges}, "
                f"|S&T|={infos[0]['overlap_S_T']} ({time.time() - t1:.0f}s)",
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
    print(paired[paired.scale == "score_mae_cohort"].head(40).to_string(index=False))
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
