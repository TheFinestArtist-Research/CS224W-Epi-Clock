"""Fits for the checks C2 step 1 and C3 on the 15 inner units (exploratory, inner rows only).

The checks and their stop rules are in ``reports/plan/gnn_win_ideas.md`` section 8; their details
were fixed in ``log/2026-11-14_lk_gnn_win_checks.md`` before this script ran. The unit layout is
the one of Anna's ``enet_support_ac.py`` (branch ``ac/enet-support``) with the rotations of her E7
proposal.

No outer-test row is ever loaded. For fold seed ``s`` and outer fold ``f`` of
``results/splits/outer_folds.csv`` (column ``lso_s{s}``), only the outer-training rows are used.
They are split by cohort into 6 groups with the same call as ``train_gnn.run_fold``:

  group 1          scoring rows in every rotation: cohorts no model saw
  rotation 0       validation group 0, fitting groups 2, 3, 4, 5
  rotation 1       validation group 2, fitting groups 0, 3, 4, 5
  rotation 2       validation group 3, fitting groups 0, 2, 4, 5

Every rotation refits the CpG screen, the scaling, the in-run ElasticNet (alpha by validation MSE,
the P1 rule) and its support S (the CpGs with non-zero weights). Members, all with ``train_gnn``
defaults:

  enet             the native 2,000-CpG ElasticNet (one fit per rotation)
  mlp_S            the P1 MLP on S
  gcn_S            the P1 GCN on S, P1 graph rule among S
  gcn_rewired_S    the same GCN on the rewired graph (redrawn for every model-seed rep)
  gcn_empty_S      the same GCN with no edges

Model-seed reps 0-2 in every rotation and reps 3-8 in rotation 0. Rotation 0 also fits the C3 arms
(the ElasticNet-anchored head W1 in three cheap forms):

  enet_S           ElasticNet refit on S (reference for K2)
  k2_basis         K2: ElasticNet on S with the columns z, z^2 and relu(z) of every CpG
  k3_enet+mlp_S    K3: the P1 residual MLP on S, trained on leave-cohort-out ElasticNet residuals,
                   with the 2,000-CpG ElasticNet as the exact offset (reps 0-2)
  k1_none/real/rew0/rew1
                   K1: ridge regression of the leave-cohort-out ElasticNet residual on pooled
                   statistics sum_v a_v f(z_v, m_v) of S (a_v: ElasticNet weight, z_v: standardized
                   value, m_v: mean of z over the neighbours of v); node terms only, or node and
                   graph terms with the real graph or one of two rewired graphs

Outputs in results/win_checks<tag>/: one ``pred_s<seed>_f<fold>.csv.gz`` per unit (scoring rows;
one column per member, named ``arm|r<rotation>|s<rep>``) and one ``info_s<seed>_f<fold>.csv`` (one
row per fit), plus config.json. ``win_checks_read_lk.py`` reads them. A unit whose files exist is
skipped, so a stopped run can be started again with the same command.

Run from the repo root::

    python src/win_checks_fit_lk.py --out-tag _lk_fit
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from baseline_elasticnet import prepare_design
from build_common_cpgs import load_common_matrix
from config import ADULT_AGE, RESULTS_DIR, default_device
from data import donor_ids, horvath_inverse, study_groups
from splits import group_folds, make_folds
from train_gnn import build_parser, fit_enet, fit_one, prepare_fold

SCORE_GROUP = 1
ROTATIONS = {0: 0, 1: 2, 2: 3}                     # rotation -> validation group
NN_ARMS = {"mlp_S": "mlp", "gcn_S": "gcn", "gcn_rewired_S": "gcn_rewired", "gcn_empty_S": "gcn_empty"}
S_GRAPHS = {"comethyl", "rewired", "empty"}
RIDGE_LAMBDAS = np.logspace(-3, 3, 13)             # K1: ridge strengths (per row), plus "no correction"


def subset_prep(prep, idx: np.ndarray):
    """A copy of ``prep`` restricted to the columns ``idx`` (as ``enet_support_ac.subset_prep``).

    The scaling values stay those of the fitting rows. The graphs are dropped; the caller sets the
    graph kinds it needs.
    """
    idx = np.asarray(idx)
    t = torch.as_tensor(idx, device=prep.A_tr.device)
    return dataclasses.replace(
        prep, A_tr=prep.A_tr[:, t], A_va=prep.A_va[:, t], A_t={k: A[:, t] for k, A in prep.A_t.items()},
        cols=prep.cols[idx], fill=prep.fill[idx], center=prep.center[t], scale=prep.scale[t],
        cpgs=[prep.cpgs[j] for j in idx], kinds=set(), _graphs={0: {}})


def cohort_parts(cohorts_fit: np.ndarray, seed: int) -> np.ndarray:
    """Parts of whole cohorts with balanced sizes, for leave-cohort-out ElasticNet residuals.

    Five parts within 1.25 times the mean size often do not exist on four cohort groups, so the
    balance and then the number of parts are relaxed until a draw exists.
    """
    for n in (5, 4, 3):
        for ratio in (1.25, 1.5, 2.0, 3.0):
            try:
                return group_folds(cohorts_fit, n, seed=seed, max_ratio=ratio, max_tries=2000)
            except (RuntimeError, ValueError):
                continue
    raise RuntimeError("no cohort parts for the leave-cohort-out residuals")


def neighbor_mean(Z: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    """Mean of Z over each node's neighbours (0 for a node without neighbours). Z: [rows, nodes]."""
    M = torch.zeros_like(Z)
    if edge_index.numel() == 0:
        return M
    src, dst = edge_index[0], edge_index[1]
    M.index_add_(1, dst, Z[:, src])
    deg = torch.bincount(dst, minlength=Z.shape[1]).clamp_min(1).to(Z.dtype)
    return M / deg


def pooled_stats(Z: torch.Tensor, a: torch.Tensor, edge_index: torch.Tensor | None) -> torch.Tensor:
    """K1 statistics sum_v a_v f(z_v, m_v) per row: 3 node terms, plus 7 graph terms with a graph."""
    terms = [Z ** 2, torch.relu(Z), Z ** 3]
    if edge_index is not None:
        M = neighbor_mean(Z, edge_index)
        D = Z - M
        terms += [M, M ** 2, Z * M, torch.relu(M), D ** 2, torch.relu(D), D.abs()]
    return torch.stack([(t * a).sum(dim=1) for t in terms], dim=1).double()


def ridge_correction(F_tr, r_tr, F_va, base_va, age_va, F_sc, base_sc):
    """K1: ridge of the ElasticNet residual on the statistics; strength chosen on validation rows.

    ``r_tr`` is the leave-cohort-out residual (transformed age) on the fitting rows. "No
    correction" is one of the choices and wins ties. Returns (scoring predictions in years, info).
    """
    mu, sd = F_tr.mean(dim=0), F_tr.std(dim=0).clamp_min(1e-12)
    Ft, Fv, Fs = (F_tr - mu) / sd, (F_va - mu) / sd, (F_sc - mu) / sd
    r = torch.as_tensor(r_tr, dtype=torch.float64, device=Ft.device)
    b, rc = r.mean(), r - r.mean()
    G, g, n = Ft.T @ Ft, Ft.T @ rc, len(r)
    eye = torch.eye(Ft.shape[1], dtype=torch.float64, device=Ft.device)

    def val_mae(pred_va):
        return float(np.mean(np.abs(horvath_inverse(pred_va, ADULT_AGE) - age_va)))

    best = (val_mae(base_va), None, np.zeros(len(base_sc)))            # no correction
    mae_none = best[0]
    for lam in RIDGE_LAMBDAS:
        beta = torch.linalg.solve(G + lam * n * eye, g)
        mae = val_mae(base_va + (Fv @ beta + b).cpu().numpy())
        if mae < best[0] - 1e-9:
            best = (mae, float(lam), (Fs @ beta + b).cpu().numpy())
    pred = horvath_inverse(base_sc + best[2], ADULT_AGE)
    return pred, {"ridge_lambda": best[1], "val_mae": best[0], "val_mae_no_correction": mae_none}


def c3_arms(prep, prep_S, S, cohorts, seed, fold, args, n_reps):
    """The C3 arms of one unit at rotation 0. Returns ({column: scoring predictions}, info rows)."""
    preds, infos = {}, []
    dev = prep.A_tr.device
    base_sc, base_va = prep.base["sc"], prep.base["va"]

    # Leave-cohort-out ElasticNet predictions for the fitting rows (same alpha path and choice).
    cf = cohort_parts(cohorts[prep.tr], seed=4000 + 1000 * seed + fold)
    _, oof, info = fit_enet(prep.A_tr, prep.y_tr, prep.A_va, prep.y_va, cf, args)
    same_alpha = info["best_alpha_index"] == prep.enet_info["best_alpha_index"]
    if not same_alpha:
        warnings.warn(f"seed {seed} fold {fold}: the leave-cohort-out refit chose another alpha")
    lco = {"n_cohort_parts": int(cf.max()) + 1, "lco_same_alpha": bool(same_alpha)}

    # K2 and its reference: native ElasticNet on S, with and without the basis columns.
    t1 = time.time()
    predict, _, info = fit_enet(prep_S.A_tr, prep_S.y_tr, prep_S.A_va, prep_S.y_va, prep_S.crossfit, args)
    preds["enet_S|r0"] = horvath_inverse(predict(prep_S.A_t["sc"]), ADULT_AGE)
    infos.append({"arm": "enet_S", "rotation": 0, "rep": -1, "n_inputs": len(S), "fit_s": time.time() - t1, **info})

    def basis(A):
        return torch.cat([A, A ** 2, torch.relu(A)], dim=1)

    t1 = time.time()
    B_tr = basis(prep_S.A_tr)
    mu, sd = B_tr.mean(dim=0), B_tr.std(dim=0).clamp_min(1e-8)
    predict, _, info = fit_enet((B_tr - mu) / sd, prep_S.y_tr, (basis(prep_S.A_va) - mu) / sd, prep_S.y_va,
                                prep_S.crossfit, args)
    preds["k2_basis|r0"] = horvath_inverse(predict((basis(prep_S.A_t["sc"]) - mu) / sd), ADULT_AGE)
    infos.append({"arm": "k2_basis", "rotation": 0, "rep": -1, "n_inputs": 3 * len(S), "fit_s": time.time() - t1,
                  **info})

    # K3: the residual MLP on S, trained on the leave-cohort-out residuals.
    prep_lco = dataclasses.replace(prep_S, crossfit=cf, enet_oof=oof, base={**prep.base, "tr": oof})
    for rep in range(n_reps):
        t1 = time.time()
        p, info = fit_one(prep_lco, "enet+mlp", args, rep=rep)
        preds[f"k3_enet+mlp_S|r0|s{rep}"] = p["sc"]
        infos.append({"arm": "k3_enet+mlp_S", "rotation": 0, "rep": rep, "n_inputs": len(S),
                      "fit_s": time.time() - t1, **lco,
                      **{k: info[k] for k in ("best_epoch", "epochs_run", "val_mae") if k in info}})

    # K1: ridge on pooled statistics of S.
    a = prep.enet_predict.coef_[torch.as_tensor(S)].to(dev, torch.float32)
    graphs = {"none": None, "real": prep_S.graphs(0)["comethyl"][0], "rew0": prep_S.graphs(0)["rewired"][0],
              "rew1": prep_S.graphs(1)["rewired"][0]}
    r_tr = prep.y_tr - oof
    for key, ei in graphs.items():
        t1 = time.time()
        F = {part: pooled_stats(A, a, ei) for part, A in (("tr", prep_S.A_tr), ("va", prep_S.A_va),
                                                           ("sc", prep_S.A_t["sc"]))}
        pred, info = ridge_correction(F["tr"], r_tr, F["va"], base_va, prep.age_va, F["sc"], base_sc)
        preds[f"k1_{key}|r0"] = pred
        infos.append({"arm": f"k1_{key}", "rotation": 0, "rep": -1, "n_inputs": F["tr"].shape[1],
                      "fit_s": time.time() - t1, **lco, **info})
    return preds, infos


def run_unit(X, cpg_names, samples, cohorts, donors, folds, seed, fold, args, opts):
    """Every member and C3 arm of one unit. Returns (wide prediction frame, info frame)."""
    age = samples["Age"].to_numpy(dtype=np.float64)
    f = folds[f"lso_s{seed}"].to_numpy()
    tr_all = np.flatnonzero(f != fold)                       # outer-training rows only
    hold = make_folds("lso", cohorts[tr_all], donors[tr_all], 6, seed=2000 + 1000 * seed + fold)
    sc = tr_all[hold == SCORE_GROUP]
    dev = args.device
    targets = {"sc": lambda cols, fill, c, s, tf=None: prepare_design(X, sc, cols, fill, c, s,
                                                                     device=dev)[0].float()}
    preds, infos = {}, []
    for rot, val_group in ROTATIONS.items():
        va = tr_all[hold == val_group]
        fit = tr_all[(hold != SCORE_GROUP) & (hold != val_group)]
        assert not set(cohorts[sc]) & (set(cohorts[fit]) | set(cohorts[va])), "a scoring cohort is used for fitting"
        assert not set(cohorts[va]) & set(cohorts[fit]), "a validation cohort is in the fitting rows"
        t0 = time.time()
        # Cross-fit parts by donor, as in enet_support_ac (cohort parts are made in c3_arms).
        prep = prepare_fold(X, cpg_names, fit, va, targets, "random", cohorts, donors, age, seed, fold, args,
                            rotation=rot)
        S = np.flatnonzero(prep.enet_predict.coef_.numpy() != 0)
        if len(S) < 2:
            raise RuntimeError(f"seed {seed} fold {fold} rotation {rot}: ElasticNet kept {len(S)} CpGs")
        common = {"n_fit": len(fit), "n_val": len(va), "n_score": len(sc), "n_S": len(S)}
        preds[f"enet|r{rot}"] = horvath_inverse(prep.base["sc"], ADULT_AGE)
        infos.append({"arm": "enet", "rotation": rot, "rep": -1, "n_inputs": len(prep.cols),
                      "fit_s": time.time() - t0, **common, **prep.enet_info})
        prep_S = dataclasses.replace(subset_prep(prep, S), kinds=set(S_GRAPHS), _graphs={})
        n_edges = int(prep_S.graphs(0)["comethyl"][0].shape[1] // 2)
        reps = range(opts.reps_rot0 if rot == 0 else opts.reps)
        for arm, name in NN_ARMS.items():
            for rep in reps:
                t1 = time.time()
                p, info = fit_one(prep_S, name, args, rep=rep)
                preds[f"{arm}|r{rot}|s{rep}"] = p["sc"]
                infos.append({"arm": arm, "rotation": rot, "rep": rep, "n_inputs": len(S), "S_edges": n_edges,
                              "fit_s": time.time() - t1, **common,
                              **{k: info[k] for k in ("best_epoch", "epochs_run", "val_mae") if k in info}})
        if rot == 0:
            p3, i3 = c3_arms(prep, prep_S, S, cohorts, seed, fold, args, opts.reps)
            preds.update(p3)
            infos += [{**common, **i} for i in i3]
        print(f"  seed {seed} fold {fold} rotation {rot}: |S| = {len(S)}, edges on S = {n_edges}, "
              f"{time.time() - t0:.0f}s", flush=True)
    frame = pd.DataFrame({"SampleID": samples.index[sc], "cohort": cohorts[sc], "age": age[sc], **preds})
    info = pd.DataFrame(infos)
    info.insert(0, "seed", seed)
    info.insert(1, "fold", fold)
    return frame, info


def git_commit() -> str:
    """The checked-out commit, with "+dirty" if tracked files have uncommitted changes."""
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True,
                               text=True, check=True).stdout.strip()
        return head + ("+dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main() -> None:
    """Parse the arguments, run every unit that is not on disk yet, and write the outputs."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="fold seeds (lso_s<seed>)")
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--reps", type=int, default=3, help="model-seed reps in every rotation")
    ap.add_argument("--reps-rot0", type=int, default=9, help="model-seed reps in rotation 0")
    ap.add_argument("--k", type=int, default=2000, help="CpGs screened by |r| with age (as in P1)")
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--out-tag", required=True, help="output folder suffix, e.g. _lk_fit")
    ap.add_argument("--out-dir", type=Path, default=None, help="other output folder (for smoke runs)")
    opts = ap.parse_args()
    if opts.reps_rot0 < opts.reps:
        raise SystemExit("--reps-rot0 must be at least --reps")

    out = opts.out_dir or RESULTS_DIR / f"win_checks{opts.out_tag}"
    out.mkdir(parents=True, exist_ok=True)
    # train_gnn's defaults for every model setting (the P1 MLP, GCN and ElasticNet).
    args = build_parser().parse_args(["--models", "enet", "mlp", "gcn", "--k", str(opts.k),
                                      "--device", str(opts.device)])
    cfg = {**{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(opts).items()}, "device": str(opts.device),
           "command": " ".join([sys.executable, *sys.argv]), "commit": git_commit(), "torch": torch.__version__,
           "rotations": {str(r): {"validation_group": g} for r, g in ROTATIONS.items()}, "scoring_group": SCORE_GROUP,
           "rows": "scoring rows = cohort group 1 of the outer-training rows; outer-test rows never loaded"}
    cfg_path = out / "config.json"
    runs = json.loads(cfg_path.read_text())["runs"] if cfg_path.exists() else []
    cfg_path.write_text(json.dumps({"runs": runs + [cfg]}, indent=2))

    t0 = time.time()
    X, cpg_names, samples = load_common_matrix(mmap=True)
    warnings.filterwarnings("ignore", message="The given NumPy array is not writable", category=UserWarning)
    cohorts, donors = study_groups(samples), donor_ids(samples)
    folds = pd.read_csv(RESULTS_DIR / "splits" / "outer_folds.csv", index_col=0)
    assert list(folds.index) == list(samples.index), "outer folds and matrix rows differ"
    print(f"mapped X {tuple(X.shape)} on {opts.device} in {time.time() - t0:.0f}s", flush=True)

    for seed in opts.seeds:
        for fold in opts.folds:
            pred_path, info_path = out / f"pred_s{seed}_f{fold}.csv.gz", out / f"info_s{seed}_f{fold}.csv"
            if pred_path.exists() and info_path.exists():
                print(f"seed {seed} fold {fold}: on disk, skipped", flush=True)
                continue
            t1 = time.time()
            frame, info = run_unit(X, cpg_names, samples, cohorts, donors, folds, seed, fold, args, opts)
            frame.to_csv(pred_path, index=False, float_format="%.4f")
            info.round(4).to_csv(info_path, index=False)
            print(f"seed {seed} fold {fold}: {frame.shape[1] - 3} columns, {len(frame)} scoring rows, "
                  f"{(time.time() - t1) / 60:.1f} min", flush=True)
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
