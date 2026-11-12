"""Go/no-go check for neighbour-difference (Laplacian) features on the co-methylation graph.

Question: neighbour averages on the co-methylation graph carry mostly between-study offset.
Does the difference ``d_i = x_i - mean(neighbours of i)`` remove that offset, and does it still
add age signal? This decides whether a GNN with difference messages is worth a full run.

The script reads TRAINING-STUDY ROWS ONLY. For each requested outer LSO fold it takes the rows
outside that fold, splits them into inner-train and validation rows exactly like
``train_gnn.run_fold`` (whole cohorts held out, ``make_folds(..., 6, seed=2000 + 1000 * seed +
fold)``), and never reads, scores or prints anything from the outer test fold.

Per outer fold it builds, from inner-train rows only:

* the k CpGs and their scaling, as in ``train_gnn.prepare_fold`` (same screen, same imputation);
* four graphs on those CpGs: ``comethyl`` (|r| >= threshold, as in the pilot), ``rewired``
  (degree-preserving rewiring of ``comethyl``), ``within`` (the same rule on values centred
  inside each inner-train cohort, so batch offsets do not create edges) and ``within_rewired``.

Two measurements:

1. Batch share. For the inner-train rows, the fraction of each feature's variance that lies
   between cohorts (eta squared). Reported for the CpGs themselves (``x``), the neighbour means
   (``mean``) and the differences (``diff``), per graph. Nodes without neighbours are left out
   of ``mean`` and ``diff``.
2. Age signal. ElasticNet (alpha by cohort-grouped inner cross-validation on inner-train rows)
   on ``x`` alone and on ``x`` plus the differences of each graph, scored as MAE in years on the
   validation rows. Validation rows are whole held-out cohorts inside the training studies.

Outputs go to ``results/laplacian_check_zr<tag>/`` (the folder must not exist):
``batch_share.csv``, ``val_mae.csv`` and ``config.json``.

Run from the repo root, with the data folder (``CS224W_DATA``)::

    python src/laplacian_check_zr.py --out-tag _seed0 --seeds 0
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import ElasticNetCV

from baseline_elasticnet import nested_feature_stats, prepare_design, top_k
from config import ADULT_AGE, RESULTS_DIR
from data import donor_ids, horvath_inverse, horvath_transform, study_groups
from graphs import CorrelationGraph, rewire_degree_preserving
from splits import make_folds

GRAPHS = ("comethyl", "rewired", "within", "within_rewired")


def neighbor_mean(A: torch.Tensor, edge_index: torch.Tensor) -> tuple[torch.Tensor, np.ndarray]:
    """Mean of each node's neighbours, per sample.

    Args:
        A: [n_samples, p] node values (one column per CpG).
        edge_index: [2, E] undirected edges (both directions listed), no self loops.

    Returns:
        M: [n_samples, p] neighbour means (0 for nodes without neighbours).
        isolated: boolean (p,) array, True for nodes without neighbours.
    """
    p = A.shape[1]
    src, dst = edge_index[0], edge_index[1]
    deg = torch.bincount(dst, minlength=p).to(A.dtype)
    # Sum of neighbour values for each node: column dst collects column src.
    S = torch.zeros_like(A).index_add_(1, dst, A[:, src])
    M = S / deg.clamp_min(1.0)
    return M, (deg == 0).cpu().numpy()


def between_fraction(Z: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Per-column share of the variance that lies between groups (eta squared).

    eta^2 = sum_g n_g (mean_g - mean)^2 / sum_i (z_i - mean)^2. Columns with zero variance get
    NaN.
    """
    Z = np.asarray(Z, dtype=np.float64)
    codes, inv = np.unique(groups, return_inverse=True)
    n_g = np.bincount(inv, minlength=len(codes)).astype(np.float64)
    sums = np.zeros((len(codes), Z.shape[1]))
    np.add.at(sums, inv, Z)
    mu = Z.mean(axis=0)
    between = (n_g[:, None] * (sums / n_g[:, None] - mu) ** 2).sum(axis=0)
    total = ((Z - mu) ** 2).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(total > 0, between / total, np.nan)


def center_within(A: torch.Tensor, groups: np.ndarray) -> torch.Tensor:
    """Subtract each group's column means (removes per-cohort offsets before the correlation)."""
    out = A.clone()
    for g in np.unique(groups):
        rows = torch.as_tensor(np.flatnonzero(groups == g), device=A.device)
        out[rows] -= out[rows].mean(dim=0, keepdim=True)
    return out


def enet_val_mae(F_tr: np.ndarray, y_tr: np.ndarray, F_va: np.ndarray, age_va: np.ndarray,
                 splits: list, args) -> tuple[float, float, int]:
    """ElasticNet on inner-train rows, alpha by the given grouped splits; MAE (years) on validation.

    Returns (validation MAE, chosen alpha, number of non-zero coefficients).
    """
    model = ElasticNetCV(l1_ratio=args.l1_ratio, alphas=args.n_alphas, cv=splits,   # int: path length max_iter=args.max_iter,
                         tol=1e-3, n_jobs=args.jobs, selection="cyclic")
    model.fit(F_tr, y_tr)
    pred = horvath_inverse(model.predict(F_va), ADULT_AGE)
    return float(np.mean(np.abs(pred - age_va))), float(model.alpha_), int(np.sum(model.coef_ != 0))


def fold_check(X, age: np.ndarray, cohorts: np.ndarray, donors: np.ndarray, fold_ids: np.ndarray,
               seed: int, fold: int, args) -> tuple[list[dict], list[dict]]:
    """Both measurements for one outer LSO fold, from its training-study rows only.

    Args:
        X: full matrix (n_samples, n_cpgs), NaN = missing. Rows in the outer fold are never read.
        age: age in years per row of X.
        cohorts, donors: LSO group and donor per row of X.
        fold_ids: outer LSO fold per row of X (``outer_folds.csv``, column ``lso_s<seed>``).

    Returns:
        (batch-share rows, validation-MAE rows), as lists of dicts.
    """
    tr_all = np.flatnonzero(fold_ids != fold)          # the outer test fold is never touched
    hold = make_folds("lso", cohorts[tr_all], donors[tr_all], 6, seed=2000 + 1000 * seed + fold)
    tr, va = tr_all[hold != 0], tr_all[hold == 0]
    y_tr = horvath_transform(age[tr], ADULT_AGE)

    miss, mean, corr = nested_feature_stats(X, tr, y_tr, np.arange(len(tr)) % 2)
    cols = top_k(miss[-1], corr[-1], args.k, args.max_missing)
    A_tr, c, s = prepare_design(X, tr, cols, mean[cols], device="cpu")
    A_va = prepare_design(X, va, cols, mean[cols], c, s, device="cpu")[0]
    A_tr, A_va = A_tr.double(), A_va.double()
    g_tr = cohorts[tr]

    gseed = 5000 + 1000 * seed + fold
    real = CorrelationGraph(args.threshold, args.max_degree).fit(A_tr).edge_index_
    within = CorrelationGraph(args.threshold, args.max_degree).fit(center_within(A_tr, g_tr)).edge_index_
    p = len(cols)
    graphs = {"comethyl": real, "rewired": rewire_degree_preserving(real, p, seed=gseed),
              "within": within, "within_rewired": rewire_degree_preserving(within, p, seed=gseed + 1)}

    key = {"seed": seed, "fold": fold, "n_inner_train": len(tr), "n_val": len(va),
           "n_cohorts_inner_train": len(np.unique(g_tr)), "k": p}
    eta_x = between_fraction(A_tr.numpy(), g_tr)
    share = [{**key, "graph": "none", "feature": "x", "n_edges": 0, "n_isolated": 0,
              **summary(eta_x)}]
    diffs = {}
    for name in GRAPHS:
        ei = graphs[name]
        M_tr, iso = neighbor_mean(A_tr, ei)
        D_tr = A_tr - M_tr
        M_va, _ = neighbor_mean(A_va, ei)
        keep = ~iso
        n_edges = int((ei[0] < ei[1]).sum())
        for feat, Z in (("mean", M_tr), ("diff", D_tr)):
            share.append({**key, "graph": name, "feature": feat, "n_edges": n_edges, "n_isolated": int(iso.sum()),
                          **summary(between_fraction(Z.numpy()[:, keep], g_tr))})
        diffs[name] = (D_tr[:, keep].numpy(), (A_va - M_va)[:, keep].numpy())

    inner = make_folds("lso", g_tr, donors[tr], args.cv_folds, seed=3000 + 1000 * seed + fold)
    splits = [(np.flatnonzero(inner != k), np.flatnonzero(inner == k)) for k in range(args.cv_folds)]
    mae = []
    sets = {"x": (A_tr.numpy(), A_va.numpy())}
    for name in GRAPHS:
        sets[f"x+diff_{name}"] = (np.hstack([A_tr.numpy(), diffs[name][0]]), np.hstack([A_va.numpy(), diffs[name][1]]))
    for name, (F_tr, F_va) in sets.items():
        t0 = time.time()
        val_mae, alpha, nnz = enet_val_mae(F_tr, y_tr, F_va, age[va], splits, args)
        mae.append({**key, "features": name, "n_features": F_tr.shape[1], "val_mae": val_mae, "alpha": alpha,
                    "n_nonzero": nnz, "time_s": round(time.time() - t0, 1)})
        print(f"  s{seed} f{fold} {name:22s} validation MAE {val_mae:.3f} ({nnz} non-zero, "
              f"{time.time() - t0:.0f}s)", flush=True)
    return share, mae


def summary(v: np.ndarray) -> dict:
    """Median and quartiles of per-feature batch shares (NaN columns left out)."""
    v = v[np.isfinite(v)]
    if not len(v):
        return {"share_median": np.nan, "share_q25": np.nan, "share_q75": np.nan, "n_features": 0}
    q25, q50, q75 = np.quantile(v, [0.25, 0.5, 0.75])
    return {"share_median": float(q50), "share_q25": float(q25), "share_q75": float(q75), "n_features": len(v)}


def build_parser() -> argparse.ArgumentParser:
    """Command-line arguments; the graph settings default to the pilot's (train_gnn.py)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-tag", required=True, help="results/laplacian_check_zr<tag>/ (must not exist)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--k", type=int, default=2000, help="CpGs (graph nodes) per fold")
    ap.add_argument("--max-missing", type=float, default=0.10)
    ap.add_argument("--threshold", type=float, default=0.45)
    ap.add_argument("--max-degree", type=int, default=10)
    ap.add_argument("--l1-ratio", type=float, default=0.5)
    ap.add_argument("--n-alphas", type=int, default=20)
    ap.add_argument("--cv-folds", type=int, default=5)
    ap.add_argument("--max-iter", type=int, default=2000)
    ap.add_argument("--jobs", type=int, default=1)
    return ap


def main() -> None:
    """Run the check on the ComputAgeBench training matrix and write the two tables."""
    args = build_parser().parse_args()
    out = RESULTS_DIR / f"laplacian_check_zr{args.out_tag}"
    if out.exists():
        raise SystemExit(f"{out} exists; pick a new --out-tag")
    from build_common_cpgs import load_common_matrix

    t0 = time.time()
    X, _, samples = load_common_matrix(mmap=True)
    folds = pd.read_csv(RESULTS_DIR / "splits" / "outer_folds.csv", index_col=0)
    assert list(folds.index) == list(samples.index), "outer folds and matrix rows differ"
    age = samples["Age"].to_numpy(dtype=np.float64)
    cohorts, donors = study_groups(samples), donor_ids(samples)
    share, mae = [], []
    for seed in args.seeds:
        for fold in args.folds:
            s, m = fold_check(X, age, cohorts, donors, folds[f"lso_s{seed}"].to_numpy(), seed, fold, args)
            share += s
            mae += m
    out.mkdir(parents=True)
    pd.DataFrame(share).to_csv(out / "batch_share.csv", index=False, lineterminator="\n")
    pd.DataFrame(mae).to_csv(out / "val_mae.csv", index=False, lineterminator="\n")
    # "\n" line ends on every system, so the file hashes the same in git and on Windows (results index).
    (out / "config.json").write_text(json.dumps({**vars(args), "runtime_min": round((time.time() - t0) / 60, 1)},
                                                indent=2), newline="\n")
    print(pd.DataFrame(share).groupby(["graph", "feature"])["share_median"].mean().round(3).to_string())
    print(pd.DataFrame(mae).groupby("features")["val_mae"].mean().round(3).to_string())


if __name__ == "__main__":
    main()
