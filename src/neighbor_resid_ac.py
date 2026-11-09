"""Does subtracting a neighbor average help on ElasticNet's CpGs? (exploratory, inner rows only)

Hypothesis: P1 edges join CpGs that share a study shift. A GCN mixes a CpG with those neighbors
and can add the shift into the age prediction. The other use of the same edges is to estimate
the shift and remove it: replace each CpG by its value minus the mean of its graph neighbors,
then predict age from what remains.

Rows match ``enet_support_ac.run_unit``. No outer-test row is loaded. The graph is the P1
co-methylation graph on the k screened CpGs (|r| >= 0.45 on the fitting rows, at most 10
partners), so a kept CpG's neighbors may be CpGs ElasticNet dropped. An isolated CpG is left
unchanged. Residual columns are restandardized with the fitting rows only. The rewired graph
(same degrees, fitting-row seed) is the control, so a gain that appears there too is not the
real edges.

Arms, all scored on the same scoring rows:

  enet              ElasticNet on the k screened CpGs
  enet_S            ElasticNet refit on S (non-zero ElasticNet weights)
  mlp_S             the P1 MLP on S (the result to beat)
  enet_sub          ElasticNet on S after subtracting neighbor means (real graph)
  mlp_sub           the P1 MLP on those residual CpGs
  enet_sub_rewired  the same subtraction on the rewired graph
  mlp_sub_rewired   the P1 MLP on those residual CpGs

The three MLP arms share the model seed. Outputs in results/neighbor_resid<tag>/:
predictions.csv.gz, units.csv, summary.csv, paired.csv, config.json. Exploratory: no protocol
reading applies.

Run from the repo root::

    python src/neighbor_resid_ac.py --seeds 0 --folds 0 --out-tag _ac_smoke
    python src/neighbor_resid_ac.py --seeds 0 1 2 --out-tag _ac
"""

from __future__ import annotations

import argparse
import dataclasses
import json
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
from enet_support_ac import cohort_mean_mae, git_commit, subset_prep
from splits import make_folds
from train_gnn import build_parser, check_finite, fit_enet, fit_one, prepare_fold

ARMS = ("enet", "enet_S", "mlp_S", "enet_sub", "mlp_sub", "enet_sub_rewired", "mlp_sub_rewired")
REFERENCES = ("mlp_S", "enet_S", "mlp_sub_rewired", "enet_sub_rewired")


def subtract_neighbor_mean(A: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    """Each column minus the mean of its neighbor columns. An isolated column is unchanged.

    ``edge_index`` is symmetric (both directions) and has no self-loops. The mean is over the
    columns named by the edge, for each row separately.
    """
    out = A.clone()
    if edge_index.numel() == 0:
        return out
    src, dst = edge_index[0], edge_index[1]
    deg = torch.bincount(src, minlength=A.shape[1]).to(dtype=A.dtype)
    summed = torch.zeros_like(A)
    summed.index_add_(1, src, A.index_select(1, dst))
    keep = deg > 0
    out[:, keep] = A[:, keep] - summed[:, keep] / deg[keep]
    return out


def neighbor_stats(edge_index: torch.Tensor, n: int, kept: np.ndarray) -> dict:
    """Degree of the kept nodes, and the share of their neighbors that lie outside the kept set."""
    deg = torch.bincount(edge_index[0], minlength=n).cpu().numpy() if edge_index.numel() else np.zeros(n)
    kept_deg = deg[kept]
    src, dst = edge_index.cpu().numpy()
    in_kept = np.zeros(n, dtype=bool)
    in_kept[kept] = True
    touch = in_kept[src]
    return {"mean_degree": float(kept_deg.mean()),
            "isolated_frac": float((kept_deg == 0).mean()),
            "neighbor_outside_frac": float((~in_kept[dst][touch]).mean()) if touch.any() else np.nan}


def residual_prep(prep, edge_index: torch.Tensor, kept: np.ndarray):
    """``prep`` restricted to ``kept``, after subtracting neighbor means and restandardizing.

    The mean and standard deviation are computed on the fitting rows, over every screened CpG,
    and then applied to the validation and scoring rows. Only the kept columns are returned.
    """
    def shifted(A):
        return subtract_neighbor_mean(A, edge_index)

    train = shifted(prep.A_tr)
    center = train.mean(dim=0)
    scale = train.std(dim=0, unbiased=False).clamp_min(1e-6)

    def ready(A):
        return (shifted(A) - center) / scale

    columns = torch.as_tensor(kept, device=prep.A_tr.device)
    sub = subset_prep(prep, kept)
    return dataclasses.replace(sub, A_tr=ready(prep.A_tr)[:, columns], A_va=ready(prep.A_va)[:, columns],
                               A_t={"sc": ready(prep.A_t["sc"])[:, columns]})


def run_unit(X, cpg_names, samples, cohorts, donors, folds, seed, fold, args):
    """Every arm on one unit. Returns (prediction frame, info rows)."""
    age = samples["Age"].to_numpy(dtype=np.float64)
    f = folds[f"lso_s{seed}"].to_numpy()
    tr_all = np.flatnonzero(f != fold)
    hold = make_folds("lso", cohorts[tr_all], donors[tr_all], 6, seed=2000 + 1000 * seed + fold)
    va, sc, fit = tr_all[hold == 0], tr_all[hold == 1], tr_all[hold >= 2]
    assert len(set(cohorts[sc]) & set(cohorts[fit])) == 0, "a scoring cohort is in the fitting rows"
    dev = args.device
    targets = {"sc": lambda cols, fill, c, s, tf=None: prepare_design(X, sc, cols, fill, c, s,
                                                                     device=dev)[0].float()}
    prep = prepare_fold(X, cpg_names, fit, va, targets, "random", cohorts, donors, age, seed, fold, args)
    kept = np.flatnonzero(prep.enet_predict.coef_.numpy() != 0)
    if len(kept) < 2:
        raise RuntimeError(f"seed {seed} fold {fold}: ElasticNet kept {len(kept)} CpGs")
    graphs = prep.graphs(0)
    real, rewired = graphs["comethyl"][0], graphs["rewired"][0]
    n = prep.A_tr.shape[1]
    stats = {"real": neighbor_stats(real, n, kept), "rewired": neighbor_stats(rewired, n, kept)}
    prepared = {"raw": subset_prep(prep, kept),
                "real": residual_prep(prep, real, kept),
                "rewired": residual_prep(prep, rewired, kept)}

    preds, infos = {}, []

    def add_mlp(arm, sub):
        t1 = time.time()
        p, info = fit_one(sub, "mlp", args)
        check_finite(arm, p, seed, fold)
        preds[arm] = p["sc"]
        infos.append({"seed": seed, "fold": fold, "arm": arm, "n_inputs": len(kept),
                      "fit_s": round(time.time() - t1, 1), "best_epoch": info.get("best_epoch")})
        print(f"  seed {seed} fold {fold} {arm}: {time.time() - t1:.0f}s", flush=True)

    def add_enet(arm, sub):
        t1 = time.time()
        predict, _, info = fit_enet(sub.A_tr, sub.y_tr, sub.A_va, sub.y_va, sub.crossfit, args)
        pred = horvath_inverse(predict(sub.A_t["sc"]), ADULT_AGE)
        check_finite(arm, {"sc": pred}, seed, fold)
        preds[arm] = pred
        infos.append({"seed": seed, "fold": fold, "arm": arm, "n_inputs": sub.A_tr.shape[1],
                      "fit_s": round(time.time() - t1, 1), "n_nonzero": info["n_nonzero"]})
        print(f"  seed {seed} fold {fold} {arm}: {time.time() - t1:.0f}s", flush=True)

    t1 = time.time()
    p, info = fit_one(prep, "enet", args)
    check_finite("enet", p, seed, fold)
    preds["enet"] = p["sc"]
    infos.append({"seed": seed, "fold": fold, "arm": "enet", "n_inputs": n,
                  "fit_s": round(time.time() - t1, 1), "n_nonzero": info.get("n_nonzero")})
    add_enet("enet_S", prepared["raw"])
    add_mlp("mlp_S", prepared["raw"])
    add_enet("enet_sub", prepared["real"])
    add_mlp("mlp_sub", prepared["real"])
    add_enet("enet_sub_rewired", prepared["rewired"])
    add_mlp("mlp_sub_rewired", prepared["rewired"])

    rows = []
    for info in infos:
        err = preds[info["arm"]] - age[sc]
        info.update(n_fit=len(fit), n_val=len(va), n_score=len(sc), n_score_cohorts=len(set(cohorts[sc])),
                    n_S=len(kept),
                    S_mean_degree=stats["real"]["mean_degree"],
                    S_isolated_frac=stats["real"]["isolated_frac"],
                    neighbor_outside_frac=stats["real"]["neighbor_outside_frac"],
                    rewired_neighbor_outside_frac=stats["rewired"]["neighbor_outside_frac"],
                    score_mae=float(np.mean(np.abs(err))),
                    score_mae_cohort=cohort_mean_mae(err, cohorts[sc]))
        rows.append(pd.DataFrame({"SampleID": samples.index[sc], "cohort": cohorts[sc], "seed": seed, "fold": fold,
                                  "arm": info["arm"], "age": age[sc], "pred": preds[info["arm"]]}))
    return pd.concat(rows, ignore_index=True), infos


def summarize(units: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mean and SD over units, and paired differences. Positive means the arm has the larger error."""
    summ = units.groupby("arm", sort=False)[["score_mae", "score_mae_cohort"]].agg(["mean", "std"]).round(4)
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ = summ.reset_index().assign(n_units=units.groupby("arm", sort=False).size().to_numpy())
    wide = units.pivot_table(index=["seed", "fold"], columns="arm", values=["score_mae", "score_mae_cohort"])
    paired = []
    arms = list(dict.fromkeys(units["arm"]))
    for ref in (r for r in REFERENCES if r in arms):
        for arm in (a for a in arms if a != ref):
            for scale in ("score_mae", "score_mae_cohort"):
                d = (wide[(scale, arm)] - wide[(scale, ref)]).dropna()
                paired.append({"arm": arm, "reference": ref, "scale": scale, "n_units": len(d),
                               "mean_diff": d.mean(), "sd_diff": d.std(), "units_arm_better": int((d < 0).sum())})
    return summ, pd.DataFrame(paired).round(4)


def main() -> None:
    """Parse the arguments, run every unit, and write the outputs."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--k", type=int, default=2000)
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--out-tag", required=True)
    opts = ap.parse_args()

    out = RESULTS_DIR / f"neighbor_resid{opts.out_tag}"
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} already holds outputs; pick a new --out-tag")
    out.mkdir(parents=True, exist_ok=True)
    # gcn and gcn_rewired are listed so prepare_fold builds both graphs. This script does not fit them.
    args = build_parser().parse_args(["--models", "enet", "mlp", "gcn", "gcn_rewired",
                                      "--k", str(opts.k), "--device", str(opts.device)])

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
            pred, infos = run_unit(X, cpg_names, samples, cohorts, donors, folds, seed, fold, args)
            all_pred.append(pred)
            all_info += infos
            pd.DataFrame(all_info).to_csv(out / "units.csv", index=False)
            line = ", ".join(f"{i['arm']} {i['score_mae_cohort']:.2f}" for i in infos)
            print(f"seed {seed} fold {fold}: |S| = {infos[0]['n_S']}, degree {infos[0]['S_mean_degree']:.1f}, "
                  f"neighbors outside S {infos[0]['neighbor_outside_frac']:.2f}; cohort-mean MAE {line} "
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
