"""Exploratory learning curve: how far could ElasticNet's validation MAE fall with more data?

Per outer LSO fold (``outer_folds.csv``), from the training-study rows only, inner-train and
validation rows as ``train_gnn.run_fold``. Three curves, each at training fractions
``--fractions`` (nested draws, one draw per fraction and cell):

* ``rows``: random inner-train rows, scored on the usual validation cohorts (unseen studies);
* ``cohorts``: random whole inner-train cohorts, same validation cohorts (skipped when fewer
  than ``--cv-folds`` cohorts remain);
* ``within``: 1/6 of the inner-train donors are held out as within-study validation rows, and
  the curve trains on fractions of the other inner-train rows (no study shift).

Every fit redoes the CpG screen on its own training rows (missing share <= ``--max-missing``,
top ``--k`` by |r| with the transformed age), inside a pool of ``--pool`` CpGs ranked on the
cell's full training rows of that curve. ElasticNet as ``seqgraph_check_zr.enet_mae``. Then
MAE(n) = a + b * n^(-c) is fitted per curve; ``a`` is the error left with unlimited data of the
same mix. The rule was fixed in ``log/2026-11-19_zr_seqgraph.md`` before the run.

The outer test fold is never read, scored or printed. Exploratory: decides nothing for the LSO
test folds. Outputs: ``results/learning_curve_zr<tag>/`` (``val_mae.csv``, ``curve.csv``,
``fit.json``, ``config.json``).

    python src/learning_curve_zr.py --out-tag _s012 --seeds 0 1 2 --jobs 4
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from sklearn.linear_model import ElasticNetCV
from sklearn.model_selection import GroupKFold

from baseline_elasticnet import nested_feature_stats
from config import ADULT_AGE, RESULTS_DIR
from data import donor_ids, horvath_inverse, horvath_transform, study_groups
from splits import make_folds

MODES = ("rows", "cohorts", "within")


def gather(X, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """X[rows][:, cols] as float32, read in blocks of 512 rows (works on a memory map)."""
    out = np.empty((len(rows), len(cols)), np.float32)
    for i in range(0, len(rows), 512):
        out[i:i + 512] = np.asarray(X[rows[i:i + 512]])[:, cols]
    return out


def screen(B: np.ndarray, y: np.ndarray, k: int, max_missing: float):
    """Top-k columns of B by |Pearson r| with y after mean imputation; also the column means.

    Only columns with missing share <= max_missing and non-zero variance are eligible. Same
    statistic as ``nested_feature_stats`` (r of the mean-imputed column).
    """
    miss = np.isnan(B).mean(0)
    mean = np.nanmean(np.where(miss[None] < 1, B, 0.0), 0)
    Z = np.where(np.isnan(B), mean, B) - mean
    sd = np.sqrt((Z ** 2).mean(0))
    yc = y - y.mean()
    r = (Z * yc[:, None]).mean(0) / np.where(sd > 0, sd * yc.std(), np.inf)
    ok = np.flatnonzero((miss <= max_missing) & (sd > 0))
    top = ok[np.argsort(-np.abs(r[ok]), kind="stable")[:k]]
    return np.sort(top), mean


def inner_splits(groups: np.ndarray, donors: np.ndarray, n: int, seed: int, by_donor: bool):
    """Inner CV folds grouped by cohort (or by donor); GroupKFold when no balanced draw exists."""
    try:
        f = make_folds("random" if by_donor else "lso", groups, donors, n, seed=seed)
    except RuntimeError:
        f = np.empty(len(groups), int)
        for q, (_, te) in enumerate(GroupKFold(n).split(groups, groups=donors if by_donor else groups)):
            f[te] = q
    return [(np.flatnonzero(f != q), np.flatnonzero(f == q)) for q in range(n)]


def fit_eval(A, age, tr, va, groups, donors, pool, seed, args, by_donor=False) -> tuple[float, int]:
    """Screen on rows ``tr`` (indices into A), fit ElasticNet, return validation MAE and non-zeros."""
    y = horvath_transform(age[tr], ADULT_AGE)
    B = A[np.ix_(tr, pool)].astype(np.float64)
    top, mean = screen(B, y, args.k, args.max_missing)
    B = np.where(np.isnan(B[:, top]), mean[top], B[:, top])
    cen, sc = B.mean(0), B.std(0)
    sc[sc == 0] = 1.0
    V = A[np.ix_(va, pool[top])].astype(np.float64)
    V = (np.where(np.isnan(V), mean[top], V) - cen) / sc
    splits = inner_splits(groups[tr], donors[tr], args.cv_folds, seed, by_donor)
    m = ElasticNetCV(l1_ratio=0.5, alphas=args.n_alphas, cv=splits, max_iter=args.max_iter, tol=1e-3,
                     n_jobs=args.jobs).fit((B - cen) / sc, y)
    pred = horvath_inverse(m.predict(V), ADULT_AGE)
    return float(np.mean(np.abs(pred - age[va]))), int(np.sum(m.coef_ != 0))


def run_cell(X, age, cohorts, donors, fold_ids, seed, fold, args) -> list[dict]:
    """All three curves for one outer LSO fold, from its training-study rows only."""
    tr_all = np.flatnonzero(fold_ids != fold)          # the outer test fold is never touched
    hold = make_folds("lso", cohorts[tr_all], donors[tr_all], 6, seed=2000 + 1000 * seed + fold)
    tr, va = tr_all[hold != 0], tr_all[hold == 0]
    wv = make_folds("random", cohorts[tr], donors[tr], 6, seed=4000 + 1000 * seed + fold) == 0
    # one pass over X: stats on all inner-train rows (index -1) and on the within-train rows (0)
    miss, _, corr = nested_feature_stats(X, tr, horvath_transform(age[tr], ADULT_AGE), (~wv).astype(int))

    def pool_of(i):
        ok = np.flatnonzero(miss[i] <= args.max_missing)
        return np.sort(ok[np.argsort(-np.abs(corr[i][ok]), kind="stable")[:args.pool]])

    pools = {"lso": pool_of(-1), "within": pool_of(0)}
    cols = np.union1d(pools["lso"], pools["within"])
    rows = np.concatenate([tr, va])
    A = gather(X, rows, cols)
    loc = {k: np.searchsorted(cols, p) for k, p in pools.items()}
    a_age, a_coh, a_don = age[rows], cohorts[rows], donors[rows]
    i_tr, i_va = np.arange(len(tr)), np.arange(len(tr), len(rows))
    i_wtr, i_wva = i_tr[~wv], i_tr[wv]

    rng = np.random.default_rng(5000 + 1000 * seed + fold)
    perm_rows, perm_w = rng.permutation(i_tr), rng.permutation(i_wtr)
    coh = rng.permutation(np.unique(a_coh[i_tr]))
    out = []
    for frac in args.fractions:
        draws = {"rows": (perm_rows[:max(int(round(frac * len(perm_rows))), 1)], i_va, False),
                 "within": (perm_w[:max(int(round(frac * len(perm_w))), 1)], i_wva, True)}
        n_coh = int(round(frac * len(coh)))
        if n_coh >= args.cv_folds:
            draws["cohorts"] = (i_tr[np.isin(a_coh[i_tr], coh[:n_coh])], i_va, False)
        for mode in MODES:
            if mode not in draws:
                continue
            t, v, by_donor = draws[mode]
            pool = loc["within" if mode == "within" else "lso"]
            mae, nnz = fit_eval(A, a_age, t, v, a_coh, a_don, pool, 3000 + 1000 * seed + fold, args, by_donor)
            out.append({"seed": seed, "fold": fold, "mode": mode, "fraction": frac, "n_train": len(t),
                        "n_train_cohorts": len(np.unique(a_coh[t])), "n_val": len(v),
                        "val_mae": mae, "n_nonzero": nnz})
            print(f"  s{seed} f{fold} {mode:8s} frac {frac:.2f} n {len(t):5d} MAE {mae:.3f}", flush=True)
    return out


def power_law(n, a, b, c):
    """MAE(n) = a + b * n^(-c)."""
    return a + b * np.power(n, -c)


def fit_curve(n: np.ndarray, mae: np.ndarray) -> dict:
    """Least-squares fit of ``power_law``; returns a, b, c, the MAE at 2x max n, and the RMS residual."""
    p, _ = curve_fit(power_law, n, mae, p0=[max(mae.min() - 0.5, 0.0), 50.0, 0.5],
                     bounds=([0.0, 0.0, 0.05], [np.inf, np.inf, 2.0]), maxfev=20000)
    res = mae - power_law(n, *p)
    return {"a": float(p[0]), "b": float(p[1]), "c": float(p[2]),
            "mae_at_2x": float(power_law(2 * n.max(), *p)), "rms_resid": float(np.sqrt(np.mean(res ** 2)))}


def summarize(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Mean curve per (mode, fraction) and the power-law fits (pooled and per seed)."""
    curve = (df.groupby(["mode", "fraction"])
             .agg(n_train=("n_train", "mean"), n_cells=("val_mae", "size"), val_mae=("val_mae", "mean"),
                  sd_cells=("val_mae", "std")).reset_index())
    fits = {}
    for mode, g in curve.groupby("mode"):
        if len(g) < 4:
            continue
        f = fit_curve(g["n_train"].to_numpy(float), g["val_mae"].to_numpy(float))
        f["mae_at_full"] = float(g.loc[g["fraction"].idxmax(), "val_mae"])
        per_seed = []
        for _, s in df[df["mode"] == mode].groupby("seed"):
            c = s.groupby("fraction").agg(n=("n_train", "mean"), m=("val_mae", "mean"))
            if len(c) >= 4:
                per_seed.append(fit_curve(c["n"].to_numpy(float), c["m"].to_numpy(float))["a"])
        f["a_per_seed"] = per_seed
        fits[mode] = f
    return curve, fits


def main() -> None:
    """Run every requested (seed, fold) and write the tables."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-tag", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--fractions", type=float, nargs="+", default=[0.10, 0.20, 0.35, 0.50, 0.70, 1.00])
    ap.add_argument("--k", type=int, default=2000)
    ap.add_argument("--pool", type=int, default=20000)
    ap.add_argument("--max-missing", type=float, default=0.10)
    ap.add_argument("--n-alphas", type=int, default=20)
    ap.add_argument("--cv-folds", type=int, default=5)
    ap.add_argument("--max-iter", type=int, default=2000)
    ap.add_argument("--jobs", type=int, default=1)
    args = ap.parse_args()
    from build_common_cpgs import load_common_matrix

    out = RESULTS_DIR / f"learning_curve_zr{args.out_tag}"
    if out.exists():
        raise SystemExit(f"{out} exists; pick a new --out-tag")
    t0 = time.time()
    X, _, samples = load_common_matrix(mmap=True)
    folds = pd.read_csv(RESULTS_DIR / "splits" / "outer_folds.csv", index_col=0)
    assert list(folds.index) == list(samples.index), "outer folds and matrix rows differ"
    age = samples["Age"].to_numpy(dtype=np.float64)
    cohorts, donors = study_groups(samples), donor_ids(samples)
    rows = []
    for seed in args.seeds:
        for fold in args.folds:
            rows += run_cell(X, age, cohorts, donors, folds[f"lso_s{seed}"].to_numpy(), seed, fold, args)
    df = pd.DataFrame(rows)
    curve, fits = summarize(df)
    out.mkdir(parents=True)
    df.to_csv(out / "val_mae.csv", index=False, lineterminator="\n")
    curve.to_csv(out / "curve.csv", index=False, lineterminator="\n")
    (out / "fit.json").write_text(json.dumps(fits, indent=2), newline="\n")
    (out / "config.json").write_text(json.dumps({**vars(args), "runtime_min": round((time.time() - t0) / 60, 1)},
                                                indent=2), newline="\n")
    print(curve.round(3).to_string(index=False))
    print(json.dumps(fits, indent=2))


if __name__ == "__main__":
    main()
