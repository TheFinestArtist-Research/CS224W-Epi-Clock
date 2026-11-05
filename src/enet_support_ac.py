"""Does an MLP do better on the CpGs that ElasticNet keeps? (exploratory, inner rows only)

Question: under leave-study-out (LSO) evaluation, ElasticNet beats the MLP and the GCN (P1).
ElasticNet keeps only part of the 2,000 screened CpGs (non-zero weights). If an MLP trained
only on those CpGs closes the gap, a penalty on how many inputs (nodes) a network uses is worth
trying for the GNNs.

No outer-test row is ever loaded. For fold seed ``s`` and outer fold ``f`` of
``results/splits/outer_folds.csv`` (column ``lso_s{s}``), only the outer-training rows are used.
They are split by cohort into 6 groups with the same call as ``train_gnn.run_fold``:

  group 0     validation rows: ElasticNet's alpha and the MLP's epoch are chosen here
  group 1     scoring rows: cohorts no model saw; all comparisons use these rows only
  groups 2-5  fitting rows: CpG screen, scaling, ElasticNet and MLP weights

Arms (all scored on the same scoring rows):

  enet         ElasticNet on the k screened CpGs (train_gnn's in-run ElasticNet)
  mlp          the P1 MLP (``MLPClock``, linear skip) on the k screened CpGs
  enet_S       ElasticNet refit on S, the CpGs with non-zero ElasticNet weights (check)
  mlp_S        the MLP on S
  mlp_topcorr  the MLP on the |S| CpGs with the largest |r| with age (fitting rows)
  mlp_random   the MLP on |S| CpGs drawn at random from the k screened CpGs

``mlp_topcorr`` and ``mlp_random`` separate "these CpGs" from "fewer CpGs". All MLP arms share
the model seed (``train_gnn.model_seed``), so they differ only in their input CpGs.

Outputs in results/enet_support<tag>/: predictions.csv.gz (scoring rows), units.csv (one row
per arm and unit), summary.csv (mean and SD over units), paired.csv (differences per unit
against ``enet`` and ``mlp``) and config.json. Exploratory: no protocol reading applies.

Run from the repo root::

    python src/enet_support_ac.py --seeds 0 --folds 0 --out-tag _ac_timing
    python src/enet_support_ac.py --seeds 0 1 2 --out-tag _ac
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import subprocess
import sys
import time
import warnings

import numpy as np
import pandas as pd
import torch

from baseline_elasticnet import prepare_design
from build_common_cpgs import load_common_matrix
from config import ADULT_AGE, RESULTS_DIR, default_device
from data import donor_ids, horvath_inverse, study_groups
from splits import make_folds
from train_gnn import build_parser, check_finite, fit_enet, fit_one, prepare_fold

ARMS = ("enet", "mlp", "enet_S", "mlp_S", "mlp_topcorr", "mlp_random")


def subset_prep(prep, idx: np.ndarray):
    """A copy of ``prep`` restricted to the selected columns ``idx`` (positions in ``prep.cols``).

    The scaling values stay those of the fitting rows. The graphs are dropped: the MLP uses none.
    """
    idx = np.asarray(idx)
    t = torch.as_tensor(idx, device=prep.A_tr.device)
    return dataclasses.replace(
        prep, A_tr=prep.A_tr[:, t], A_va=prep.A_va[:, t], A_t={k: A[:, t] for k, A in prep.A_t.items()},
        cols=prep.cols[idx], fill=prep.fill[idx], center=prep.center[t], scale=prep.scale[t],
        cpgs=[prep.cpgs[j] for j in idx], kinds=set(), _graphs={0: {}})


def abs_corr(A: torch.Tensor, y: np.ndarray) -> np.ndarray:
    """|Pearson r| of each column of the standardized design ``A`` with ``y``."""
    Ac = A.double() - A.double().mean(dim=0)
    yc = torch.as_tensor(y - y.mean(), dtype=torch.float64, device=A.device)
    r = (Ac.T @ yc) / (Ac.norm(dim=0) * yc.norm()).clamp_min(1e-12)
    return r.abs().cpu().numpy()


def cohort_mean_mae(err: np.ndarray, cohorts: np.ndarray) -> float:
    """Mean over cohorts of the within-cohort MAE (the protocol's cohort-mean scale)."""
    return float(pd.Series(np.abs(err)).groupby(cohorts).mean().mean())


def run_unit(X, cpg_names, samples, cohorts, donors, folds, seed, fold, args):
    """All arms on one unit (fold seed, outer fold). Returns (prediction frame, info rows)."""
    age = samples["Age"].to_numpy(dtype=np.float64)
    f = folds[f"lso_s{seed}"].to_numpy()
    tr_all = np.flatnonzero(f != fold)                       # outer-training rows only
    hold = make_folds("lso", cohorts[tr_all], donors[tr_all], 6, seed=2000 + 1000 * seed + fold)
    va, sc, fit = tr_all[hold == 0], tr_all[hold == 1], tr_all[hold >= 2]
    assert not set(sc) & set(fit) and not set(sc) & set(va)
    assert len(set(cohorts[sc]) & set(cohorts[fit])) == 0, "a scoring cohort is in the fitting rows"
    dev = args.device
    targets = {"sc": lambda cols, fill, c, s, tf=None: prepare_design(X, sc, cols, fill, c, s,
                                                                     device=dev)[0].float()}
    t0 = time.time()
    # prepare_fold's protocol sets only its 5 cross-fit parts. They give out-of-fold ElasticNet
    # predictions for "enet+" correction models, which this script does not fit; the ElasticNet
    # itself is fit on all fitting rows. 5 cohort-balanced parts often do not exist on 4 of the
    # 6 cohort groups, so the parts are drawn by donor.
    prep = prepare_fold(X, cpg_names, fit, va, targets, "random", cohorts, donors, age, seed, fold, args)
    t_prep = time.time() - t0

    coef = prep.enet_predict.coef_.numpy()
    S = np.flatnonzero(coef != 0)
    if len(S) < 2:
        raise RuntimeError(f"seed {seed} fold {fold}: ElasticNet kept {len(S)} CpGs")
    rng = np.random.default_rng(9000 + 1000 * seed + fold)
    sets = {"S": S,
            "topcorr": np.sort(np.argsort(-abs_corr(prep.A_tr, prep.y_tr), kind="stable")[:len(S)]),
            "random": np.sort(rng.choice(len(prep.cols), size=len(S), replace=False))}

    preds, infos = {}, []

    def add(arm, p, info):
        check_finite(arm, {"sc": p}, seed, fold)
        preds[arm] = p
        infos.append({"seed": seed, "fold": fold, "arm": arm, **info})

    p, info = fit_one(prep, "enet", args)
    add("enet", p["sc"], {"n_inputs": len(prep.cols), **info})
    p, info = fit_one(prep, "mlp", args)
    add("mlp", p["sc"], {"n_inputs": len(prep.cols), **info})

    prep_S = subset_prep(prep, S)
    predict, _, info = fit_enet(prep_S.A_tr, prep_S.y_tr, prep_S.A_va, prep_S.y_va, prep_S.crossfit, args)
    add("enet_S", horvath_inverse(predict(prep_S.A_t["sc"]), ADULT_AGE), {"n_inputs": len(S), "model": "enet", **info})
    for key in ("S", "topcorr", "random"):
        sub = prep_S if key == "S" else subset_prep(prep, sets[key])
        p, info = fit_one(sub, "mlp", args)
        add(f"mlp_{key}", p["sc"], {"n_inputs": len(sets[key]), **info})

    overlap = {k: len(np.intersect1d(S, v)) for k, v in sets.items() if k != "S"}
    rows = []
    for info in infos:
        err = preds[info["arm"]] - age[sc]
        info.update(n_fit=len(fit), n_val=len(va), n_score=len(sc), n_score_cohorts=len(set(cohorts[sc])),
                    n_S=len(S), S_overlap_topcorr=overlap["topcorr"], S_overlap_random=overlap["random"],
                    prep_s=round(t_prep, 1), score_mae=float(np.mean(np.abs(err))),
                    score_mae_cohort=cohort_mean_mae(err, cohorts[sc]))
        rows.append(pd.DataFrame({"SampleID": samples.index[sc], "cohort": cohorts[sc], "seed": seed, "fold": fold,
                                  "arm": info["arm"], "age": age[sc], "pred": preds[info["arm"]]}))
    return pd.concat(rows, ignore_index=True), infos


def summarize(units: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mean and SD over units per arm, and per-unit paired differences against enet and mlp.

    A difference is arm MAE - reference MAE: positive means the arm has the larger error.
    """
    summ = (units.groupby("arm", sort=False)[["score_mae", "score_mae_cohort", "n_inputs"]]
            .agg(["mean", "std"]).round(4))
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ = summ.reset_index().assign(n_units=units.groupby("arm", sort=False).size().to_numpy())
    wide = units.pivot_table(index=["seed", "fold"], columns="arm", values=["score_mae", "score_mae_cohort"])
    paired = []
    for ref in ("enet", "mlp"):
        for arm in ARMS:
            if arm == ref:
                continue
            for scale in ("score_mae", "score_mae_cohort"):
                d = (wide[(scale, arm)] - wide[(scale, ref)]).dropna()
                paired.append({"arm": arm, "reference": ref, "scale": scale, "n_units": len(d),
                               "mean_diff": d.mean(), "sd_diff": d.std(), "units_arm_better": int((d < 0).sum())})
    return summ, pd.DataFrame(paired).round(4)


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
    """Parse the arguments, run every unit, and write the outputs."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="fold seeds (lso_s<seed>); also the model seed")
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--k", type=int, default=2000, help="CpGs screened by |r| with age (as in P1)")
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--out-tag", required=True, help="output folder suffix, e.g. _ac or _ac_timing")
    opts = ap.parse_args()

    out = RESULTS_DIR / f"enet_support{opts.out_tag}"
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} already holds outputs; pick a new --out-tag")
    out.mkdir(parents=True, exist_ok=True)
    # train_gnn's defaults for every model setting (the P1 MLP and ElasticNet).
    args = build_parser().parse_args(["--models", "enet", "mlp", "--k", str(opts.k), "--device", str(opts.device)])

    t0 = time.time()
    X, cpg_names, samples = load_common_matrix(mmap=True)
    warnings.filterwarnings("ignore", message="The given NumPy array is not writable", category=UserWarning)
    cohorts, donors = study_groups(samples), donor_ids(samples)
    folds = pd.read_csv(RESULTS_DIR / "splits" / "outer_folds.csv", index_col=0)
    assert list(folds.index) == list(samples.index), "outer folds and matrix rows differ"
    print(f"mapped X {tuple(X.shape)} on {opts.device} in {time.time() - t0:.0f}s", flush=True)

    all_pred, all_info = [], []
    for seed in opts.seeds:
        for fold in opts.folds:
            t1 = time.time()
            p, infos = run_unit(X, cpg_names, samples, cohorts, donors, folds, seed, fold, args)
            all_pred.append(p)
            all_info += infos
            pd.DataFrame(all_info).to_csv(out / "units.csv", index=False)
            line = ", ".join(f"{i['arm']} {i['score_mae']:.2f}" for i in infos)
            print(f"seed {seed} fold {fold}: |S| = {infos[0]['n_S']}; scoring-row MAE {line} "
                  f"({time.time() - t1:.0f}s)", flush=True)

    pd.concat(all_pred, ignore_index=True).to_csv(out / "predictions.csv.gz", index=False)
    units = pd.DataFrame(all_info)
    summ, paired = summarize(units)
    summ.to_csv(out / "summary.csv", index=False)
    paired.to_csv(out / "paired.csv", index=False)
    (out / "config.json").write_text(json.dumps(
        {**vars(opts), "device": str(opts.device), "command": " ".join([sys.executable, *sys.argv]),
         "commit": git_commit(), "torch": torch.__version__, "runtime_min": round((time.time() - t0) / 60, 1),
         "rows": "scoring rows = cohort group 1 of the outer-training rows; outer-test rows never loaded"},
        indent=2))
    print(summ.to_string(index=False))
    print(paired[paired.scale == "score_mae_cohort"].to_string(index=False))
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
