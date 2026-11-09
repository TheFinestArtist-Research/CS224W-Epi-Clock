"""Does a GCN on the CpGs that ElasticNet keeps beat the MLP on them? (exploratory, inner rows only)

Follow-up of ``enet_support_ac.py``. There, an MLP on S (the CpGs with non-zero ElasticNet
weights) closed most of its gap to ElasticNet. Here the P1 GCN gets the same inputs, with the
P1 graph rule applied among S only (|r| >= 0.45 on the fitting rows, at most 10 partners per
CpG), and two graph controls with the same model seed, so the three GCN arms differ only in the
graph.

Rows are those of ``enet_support_ac.run_unit``: no outer-test row is loaded; the outer-training
rows of each unit are split by cohort into validation rows (group 0: ElasticNet's alpha, the
networks' epoch), scoring rows (group 1: cohorts no model saw) and fitting rows (groups 2-5).

Arms (all scored on the same scoring rows):

  enet            ElasticNet on the k screened CpGs (reference)
  mlp_S           the P1 MLP on S (reference: the result to beat)
  gcn             the P1 GCN on the k screened CpGs with the P1 graph (reference)
  gcn_S           the P1 GCN on S, P1 graph rule among S
  gcn_rewired_S   the same graph, rewired with every degree kept
  gcn_empty_S     no edges

Outputs in results/gnn_support<tag>/: predictions.csv.gz (scoring rows), units.csv (one row per
arm and unit, with the edge count of the graph on S), summary.csv (mean and SD over units),
paired.csv (differences per unit against mlp_S and gcn_empty_S) and config.json. Exploratory: no
protocol reading applies.

Run from the repo root::

    python src/gnn_support_ac.py --seeds 0 --folds 0 --out-tag _ac_timing
    python src/gnn_support_ac.py --seeds 0 1 2 --out-tag _ac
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
from config import RESULTS_DIR, default_device
from data import donor_ids, study_groups
from enet_support_ac import cohort_mean_mae, git_commit, subset_prep
from splits import make_folds
from train_gnn import build_parser, check_finite, fit_one, prepare_fold

ARMS = ("enet", "mlp_S", "gcn", "gcn_S", "gcn_rewired_S", "gcn_empty_S")
S_GRAPHS = {"comethyl", "rewired", "empty"}
REFERENCES = ("mlp_S", "gcn_empty_S")


def graph_info(edge_index: torch.Tensor, n: int) -> dict:
    """Undirected edge count, mean degree and share of isolated nodes of a symmetric edge_index."""
    deg = torch.bincount(edge_index[0], minlength=n) if edge_index.numel() else torch.zeros(n)
    return {"S_edges": int(edge_index.shape[1] // 2), "S_mean_degree": float(deg.float().mean()),
            "S_isolated_frac": float((deg == 0).float().mean())}


def run_unit(X, cpg_names, samples, cohorts, donors, folds, seed, fold, args, arms):
    """The selected arms on one unit (fold seed, outer fold). Returns (prediction frame, info rows)."""
    age = samples["Age"].to_numpy(dtype=np.float64)
    f = folds[f"lso_s{seed}"].to_numpy()
    tr_all = np.flatnonzero(f != fold)                       # outer-training rows only
    hold = make_folds("lso", cohorts[tr_all], donors[tr_all], 6, seed=2000 + 1000 * seed + fold)
    va, sc, fit = tr_all[hold == 0], tr_all[hold == 1], tr_all[hold >= 2]
    assert len(set(cohorts[sc]) & set(cohorts[fit])) == 0, "a scoring cohort is in the fitting rows"
    dev = args.device
    targets = {"sc": lambda cols, fill, c, s, tf=None: prepare_design(X, sc, cols, fill, c, s,
                                                                     device=dev)[0].float()}
    # Cross-fit parts by donor, as in enet_support_ac (they feed only "enet+" models, not fit here).
    prep = prepare_fold(X, cpg_names, fit, va, targets, "random", cohorts, donors, age, seed, fold, args)
    S = np.flatnonzero(prep.enet_predict.coef_.numpy() != 0)
    if len(S) < 2:
        raise RuntimeError(f"seed {seed} fold {fold}: ElasticNet kept {len(S)} CpGs")
    # Graphs among S: built by train_gnn.build_graphs from the S columns of the fitting rows.
    prep_S = dataclasses.replace(subset_prep(prep, S), kinds=set(S_GRAPHS), _graphs={})
    ginfo = graph_info(prep_S.graphs(0)["comethyl"][0], len(S))

    preds, infos = {}, []
    for arm in arms:
        t1 = time.time()
        if arm in ("enet", "gcn"):
            p, info = fit_one(prep, arm, args)
            n_in = len(prep.cols)
        else:
            p, info = fit_one(prep_S, arm.removesuffix("_S"), args)
            n_in = len(S)
        check_finite(arm, p, seed, fold)
        preds[arm] = p["sc"]
        print(f"  seed {seed} fold {fold} {arm}: {time.time() - t1:.0f}s, epochs {info.get('epochs_run', '-')}",
              flush=True)
        infos.append({"seed": seed, "fold": fold, "arm": arm, "n_inputs": n_in, "fit_s": round(time.time() - t1, 1),
                      **{k: v for k, v in info.items() if k in ("best_epoch", "epochs_run", "val_mae", "alpha")}})

    rows = []
    for info in infos:
        err = preds[info["arm"]] - age[sc]
        info.update(n_fit=len(fit), n_val=len(va), n_score=len(sc), n_score_cohorts=len(set(cohorts[sc])),
                    n_S=len(S), **ginfo, score_mae=float(np.mean(np.abs(err))),
                    score_mae_cohort=cohort_mean_mae(err, cohorts[sc]))
        rows.append(pd.DataFrame({"SampleID": samples.index[sc], "cohort": cohorts[sc], "seed": seed, "fold": fold,
                                  "arm": info["arm"], "age": age[sc], "pred": preds[info["arm"]]}))
    return pd.concat(rows, ignore_index=True), infos


def summarize(units: pd.DataFrame, arms) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mean and SD over units per arm, and per-unit paired differences against the references.

    A difference is arm MAE - reference MAE: positive means the arm has the larger error.
    """
    summ = (units.groupby("arm", sort=False)[["score_mae", "score_mae_cohort"]].agg(["mean", "std"]).round(4))
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ = summ.reset_index().assign(n_units=units.groupby("arm", sort=False).size().to_numpy())
    wide = units.pivot_table(index=["seed", "fold"], columns="arm", values=["score_mae", "score_mae_cohort"])
    paired = []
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
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="fold seeds (lso_s<seed>); also the model seed")
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--arms", nargs="+", default=[a for a in ARMS if a != "gcn"], choices=ARMS,
                    help="the 2,000-CpG gcn is off by default: over an hour per unit on an 8-CPU machine")
    ap.add_argument("--k", type=int, default=2000, help="CpGs screened by |r| with age (as in P1)")
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--out-tag", required=True, help="output folder suffix, e.g. _ac or _ac_timing")
    opts = ap.parse_args()

    out = RESULTS_DIR / f"gnn_support{opts.out_tag}"
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} already holds outputs; pick a new --out-tag")
    out.mkdir(parents=True, exist_ok=True)
    # train_gnn's defaults for every model setting (the P1 MLP, GCN and ElasticNet).
    args = build_parser().parse_args(["--models", "enet", "mlp", "gcn", "--k", str(opts.k),
                                      "--device", str(opts.device)])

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
            p, infos = run_unit(X, cpg_names, samples, cohorts, donors, folds, seed, fold, args, opts.arms)
            all_pred.append(p)
            all_info += infos
            pd.DataFrame(all_info).to_csv(out / "units.csv", index=False)
            line = ", ".join(f"{i['arm']} {i['score_mae_cohort']:.2f} ({i['fit_s']:.0f}s)" for i in infos)
            print(f"seed {seed} fold {fold}: |S| = {infos[0]['n_S']}, edges on S = {infos[0]['S_edges']}; "
                  f"cohort-mean MAE {line} ({time.time() - t1:.0f}s)", flush=True)

    pd.concat(all_pred, ignore_index=True).to_csv(out / "predictions.csv.gz", index=False)
    units = pd.DataFrame(all_info)
    summ, paired = summarize(units, opts.arms)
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
