"""Exploratory check: do AlphaGenome's predicted methylation levels predict age-linked CpGs?

Follow-up to question 1 of ``seqgraph_check_zr.py`` (idea 3). Same targets, from the inner-train
rows of each ComputAgeBench LSO fold: |r| with the transformed age, being one of the k screened
CpGs, and the sign of r among the top 10% by |r|. Priors are fitted on six feature sets:

* ``hand``: the 10 hand sequence features (``seqgraph_check_zr.SEQ_COLS``);
* ``ag``: 9 AlphaGenome features from ``alphagenome_probe_zr.py`` (per condition and track the
  mean of the values at the C and the G; their overall mean; the SD of the condition means;
  min(mean, 1 - mean));
* ``obs``: the CpG's observed inner-train mean beta and min(mean, 1 - mean) (no age used);
* ``hand+ag``, ``hand+obs``, ``hand+obs+ag``.

Each prior is gradient boosting fitted across chromosome parity (``fit_prior``). Reported per
cell: Spearman rho, AUC top-k, AUC sign, and the ElasticNet validation MAE of ``x`` and of
``x_prior_<set>`` (columns scaled by the prior) for ``hand``, ``hand+ag`` and ``hand+obs+ag``.
The reading rule is in ``log/2026-11-19_zr_seqgraph.md`` (fixed before the run).

The outer test fold is never read, scored or printed. Exploratory: decides nothing for the LSO
test folds. Outputs: ``results/alphagenome_prior_zr<tag>/`` (``prior_fit.csv``, ``val_mae.csv``,
``config.json``).

    python src/alphagenome_prior_zr.py --out-tag _blood3_s012 --seeds 0 1 2 --jobs 4
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score

from baseline_elasticnet import nested_feature_stats, prepare_design, top_k
from config import ADULT_AGE, DATA_DIR, RESULTS_DIR
from data import donor_ids, horvath_transform, study_groups
from seqgraph_check_zr import SEQ_COLS, enet_mae, load_seq_table
from splits import make_folds

SETS = ("hand", "ag", "hand+ag", "obs", "hand+obs", "hand+obs+ag")
MAE_SETS = ("hand", "hand+ag", "hand+obs+ag")


def ag_features(long: pd.DataFrame, cpgs: list[str]) -> pd.DataFrame:
    """Per-CpG AlphaGenome features from the long table (cpg, condition, track, at_c, at_g).

    Columns: one per track (mean of the C and G values), ``ag_mean``, ``ag_celltype_sd`` (SD of
    the per-condition means) and ``ag_intermediate`` (min(mean, 1 - mean)). Rows follow ``cpgs``;
    every CpG must be present.
    """
    long = long.assign(v=(long["at_c"] + long["at_g"]) / 2)
    wide = long.pivot_table(index="cpg", columns="track", values="v", aggfunc="mean")
    wide.columns = ["ag_" + c.split("_", 2)[-1].replace(":", "-") for c in wide.columns]
    by_cond = long.pivot_table(index="cpg", columns="condition", values="v", aggfunc="mean")
    wide["ag_mean"] = by_cond.mean(axis=1)
    wide["ag_celltype_sd"] = by_cond.std(axis=1, ddof=0)
    wide["ag_intermediate"] = np.minimum(wide["ag_mean"], 1 - wide["ag_mean"])
    missing = pd.Index(cpgs).difference(wide.index)
    if len(missing):
        raise RuntimeError(f"{len(missing)} matrix CpGs have no AlphaGenome values")
    return wide.loc[cpgs]


def fit_prior_cols(F: np.ndarray, chrom_num: np.ndarray, target: np.ndarray, eligible: np.ndarray,
                   seed: int) -> np.ndarray:
    """Cross-chromosome prediction of ``target`` from the columns of F (as ``fit_prior``).

    Each CpG's prediction comes from a model fit on eligible CpGs of the other chromosome parity.
    """
    odd = (chrom_num % 2) == 1
    pred = np.full(len(F), np.nan)
    for fit_odd in (True, False):
        fit_rows = np.flatnonzero(eligible & (odd == fit_odd))
        apply_rows = np.flatnonzero(odd != fit_odd)
        m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=31,
                                          random_state=seed).fit(F[fit_rows], target[fit_rows])
        pred[apply_rows] = m.predict(F[apply_rows])
    return pred


def feature_sets(tab: pd.DataFrame, ag: pd.DataFrame, obs_mean: np.ndarray) -> dict[str, np.ndarray]:
    """The six feature matrices (rows = CpGs, in matrix order)."""
    hand = tab[SEQ_COLS].to_numpy(np.float64)
    a = ag.to_numpy(np.float64)
    o = np.column_stack([obs_mean, np.minimum(obs_mean, 1 - obs_mean)])
    return {"hand": hand, "ag": a, "hand+ag": np.hstack([hand, a]), "obs": o,
            "hand+obs": np.hstack([hand, o]), "hand+obs+ag": np.hstack([hand, o, a])}


def fold_check(X, tab, ag, age, cohorts, donors, fold_ids, seed, fold, args):
    """Prior metrics and validation MAE for one outer LSO fold, from its training-study rows only."""
    tr_all = np.flatnonzero(fold_ids != fold)          # the outer test fold is never touched
    hold = make_folds("lso", cohorts[tr_all], donors[tr_all], 6, seed=2000 + 1000 * seed + fold)
    tr, va = tr_all[hold != 0], tr_all[hold == 0]
    y_tr = horvath_transform(age[tr], ADULT_AGE)
    miss, mean, corr = nested_feature_stats(X, tr, y_tr, np.arange(len(tr)) % 2)
    r, eligible = corr[-1], miss[-1] <= args.max_missing
    cols = top_k(miss[-1], r, args.k, args.max_missing)
    key = {"seed": seed, "fold": fold, "n_inner_train": len(tr), "n_val": len(va), "k": len(cols)}
    el = np.flatnonzero(eligible)
    in_top = np.zeros(len(r), bool)
    in_top[cols] = True
    sign_rows = el[np.abs(r[el]) >= np.quantile(np.abs(r[el]), 0.9)]
    chrom = tab["chrom_num"].to_numpy()
    sets = feature_sets(tab, ag, np.nan_to_num(mean, nan=0.5))   # mean: all inner-train rows
    priors, rows = {}, []
    for name, F in sets.items():
        p = fit_prior_cols(F, chrom, np.abs(r), eligible, seed)
        s = fit_prior_cols(F, chrom, (r > 0).astype(float), eligible, seed + 7)
        priors[name] = p
        rows.append({**key, "features": name, "n_features": F.shape[1],
                     "spearman_abs_r": float(spearmanr(p[el], np.abs(r[el]))[0]),
                     "auc_top_k": float(roc_auc_score(in_top[el], p[el])),
                     "auc_sign_top10pct": float(roc_auc_score(r[sign_rows] > 0, s[sign_rows]))})
        print(f"  s{seed} f{fold} {name:12s} rho {rows[-1]['spearman_abs_r']:.3f} AUC top-k "
              f"{rows[-1]['auc_top_k']:.3f} AUC sign {rows[-1]['auc_sign_top10pct']:.3f}", flush=True)

    x_tr, cen, sc = prepare_design(X, tr, cols, mean[cols], device="cpu")
    x_va = prepare_design(X, va, cols, mean[cols], cen, sc, device="cpu")[0]
    x_tr, x_va = x_tr.double().numpy(), x_va.double().numpy()
    inner = make_folds("lso", cohorts[tr], donors[tr], args.cv_folds, seed=3000 + 1000 * seed + fold)
    splits = [(np.flatnonzero(inner != q), np.flatnonzero(inner == q)) for q in range(args.cv_folds)]
    designs = {"x": (x_tr, x_va)}
    for name in MAE_SETS:
        w = np.clip(priors[name][cols], 1e-6, None)
        w = w / w.mean()
        designs[f"x_prior_{name}"] = (x_tr * w, x_va * w)
    mae = []
    for name, (F_tr, F_va) in designs.items():
        v, nnz = enet_mae(F_tr, y_tr, F_va, age[va], splits, args)
        mae.append({**key, "features": name, "val_mae": v, "n_nonzero": nnz})
        print(f"  s{seed} f{fold} {name:22s} validation MAE {v:.3f} ({nnz} non-zero)", flush=True)
    return rows, mae


def main() -> None:
    """Run every requested (seed, fold) and write the tables."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-tag", required=True)
    ap.add_argument("--ag-tag", default="blood3", help="Data/team/zr/alphagenome/<tag>/")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--k", type=int, default=2000)
    ap.add_argument("--max-missing", type=float, default=0.10)
    ap.add_argument("--n-alphas", type=int, default=20)
    ap.add_argument("--cv-folds", type=int, default=5)
    ap.add_argument("--max-iter", type=int, default=2000)
    ap.add_argument("--jobs", type=int, default=1)
    args = ap.parse_args()
    from build_common_cpgs import load_common_matrix

    out = RESULTS_DIR / f"alphagenome_prior_zr{args.out_tag}"
    if out.exists():
        raise SystemExit(f"{out} exists; pick a new --out-tag")
    t0 = time.time()
    X, cpgs, samples = load_common_matrix(mmap=True)
    tab = load_seq_table()
    assert list(tab.index) == list(cpgs), "sequence table and matrix columns differ"
    ag = ag_features(pd.read_csv(DATA_DIR / "team" / "zr" / "alphagenome" / args.ag_tag /
                                 "methylation_at_cpgs.csv.gz"), cpgs)
    folds = pd.read_csv(RESULTS_DIR / "splits" / "outer_folds.csv", index_col=0)
    assert list(folds.index) == list(samples.index), "outer folds and matrix rows differ"
    age = samples["Age"].to_numpy(dtype=np.float64)
    cohorts, donors = study_groups(samples), donor_ids(samples)
    fits, mae = [], []
    for seed in args.seeds:
        for fold in args.folds:
            f, m = fold_check(X, tab, ag, age, cohorts, donors, folds[f"lso_s{seed}"].to_numpy(), seed, fold, args)
            fits += f
            mae += m
    out.mkdir(parents=True)
    pd.DataFrame(fits).to_csv(out / "prior_fit.csv", index=False, lineterminator="\n")
    pd.DataFrame(mae).to_csv(out / "val_mae.csv", index=False, lineterminator="\n")
    (out / "config.json").write_text(json.dumps({**vars(args), "ag_features": list(ag.columns),
                                                 "runtime_min": round((time.time() - t0) / 60, 1)}, indent=2),
                                     newline="\n")
    print(pd.DataFrame(fits).groupby("features")[["spearman_abs_r", "auc_top_k", "auc_sign_top10pct"]]
          .mean().round(3).to_string())
    print(pd.DataFrame(mae).groupby("features")["val_mae"].mean().round(3).to_string())


if __name__ == "__main__":
    main()
