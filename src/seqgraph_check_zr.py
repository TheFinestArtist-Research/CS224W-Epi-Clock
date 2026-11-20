"""Exploratory check: do sequence-derived graphs or sequence priors add age signal? (validation rows)

Two questions, on the ComputAgeBench LSO folds of ``results/splits/outer_folds.csv``:

1. (Idea 3) Is a CpG's age association predictable from its DNA sequence context? Target: |r|
   between the CpG and transformed age on the inner-train rows. Features: the label-free table
   from ``src/seq_context_zr.py`` (CpG density in +-100/500/2000 bp, GC, CpG o/e, probe density,
   CGI class, distance to TSS). Gradient boosting, trained on odd chromosomes and scored on even
   ones and the reverse. Reported: Spearman rho of predicted vs actual |r|, the AUC for being one
   of the k screened CpGs, and the AUC for the sign of r (gain vs loss with age).
2. (Idea 2) Do sequence or genomic neighbours add age signal beyond the k screened CpGs?
   ElasticNet, validation MAE in years, for these feature sets:

   * ``x``: the k CpGs (as ``train_gnn.prepare_fold``);
   * ``x+region``: plus, for each CpG, the mean of the other array CpGs within +-1 kb on the
     genome (all 180,335, not only the screened ones). This is one mean-aggregation step on a
     genomic-proximity graph. Leakage-free: it uses coordinates only;
   * ``x+region_random``: control: the mean of as many randomly chosen CpGs;
   * ``x+seqknn``: plus the mean of the 10 nearest screened CpGs in sequence-feature space;
   * ``x+seqknn_rewired``: control: degree-preserving rewiring of that graph;
   * ``x+comethyl``: reference: neighbour mean on the pilot co-methylation graph;
   * ``x_prior``: ``x`` with each column multiplied by the sequence prior (predicted |r| from
     question 1, model fit on the other chromosomes), i.e. a smaller penalty for CpGs whose
     sequence looks like that of age CpGs.

   Also the batch share (eta squared by cohort, inner-train rows) of ``x`` and of each mean.

Training-study rows only: inner-train and validation rows as ``train_gnn.run_fold``
(``make_folds(..., 6, seed=2000 + 1000 * seed + fold)``). The outer test fold is never read,
scored or printed. Exploratory: no protocol rule was fixed before this run.

Outputs: ``results/seqgraph_check_zr<tag>/`` with ``val_mae.csv``, ``batch_share.csv``,
``prior_fit.csv`` and ``config.json``.

    python src/seqgraph_check_zr.py --out-tag _s012 --seeds 0 1 2 --jobs 8
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import ElasticNetCV
from sklearn.metrics import roc_auc_score

from baseline_elasticnet import nested_feature_stats, prepare_design, top_k
from config import ADULT_AGE, DATA_DIR, RESULTS_DIR
from data import donor_ids, horvath_inverse, horvath_transform, study_groups
from graphs import CorrelationGraph, rewire_degree_preserving
from laplacian_check_zr import between_fraction, neighbor_mean, summary
from splits import make_folds

SEQ_COLS = ["cpg_100", "cpg_500", "cpg_2000", "gc_500", "oe_500", "probes_1k", "log_dist_tss",
            "cgi_Island", "cgi_Shore", "cgi_Shelf"]


def load_seq_table() -> pd.DataFrame:
    """The label-free per-CpG table of ``seq_context_zr.py``, with model-ready columns."""
    tab = pd.read_csv(DATA_DIR / "team" / "zr" / "seq_context" / "seq_context_zr.csv.gz", index_col=0)
    tab["log_dist_tss"] = np.log10(tab["dist_tss"].fillna(1e6) + 1)
    for c in ("Island", "Shore", "Shelf"):
        tab[f"cgi_{c}"] = (tab["cgi"] == c).astype(float)
    tab["chrom_num"] = tab["chrom"].str.replace("chr", "").astype(int)
    return tab


def fit_prior(tab: pd.DataFrame, target: np.ndarray, eligible: np.ndarray, seed: int) -> np.ndarray:
    """Cross-chromosome prediction of ``target`` from sequence features.

    Each CpG's prediction comes from a model fit on CpGs of the other chromosome parity
    (odd vs even), so no CpG's own target is used for its own prior.
    """
    F = tab[SEQ_COLS].to_numpy(np.float64)
    odd = (tab["chrom_num"].to_numpy() % 2) == 1
    pred = np.full(len(tab), np.nan)
    for fit_odd in (True, False):
        fit_rows = np.flatnonzero(eligible & (odd == fit_odd))
        apply_rows = np.flatnonzero(odd != fit_odd)
        m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=31,
                                          random_state=seed).fit(F[fit_rows], target[fit_rows])
        pred[apply_rows] = m.predict(F[apply_rows])
    return pred


def region_members(tab: pd.DataFrame, cols: np.ndarray, window: int) -> list[np.ndarray]:
    """For each column in ``cols``, the other matrix CpGs within +-window bp on its chromosome."""
    out = []
    chrom, pos = tab["chrom"].to_numpy(), tab["pos"].to_numpy(np.int64)
    by_chrom = {c: np.flatnonzero(chrom == c) for c in np.unique(chrom)}
    sorted_pos = {c: (idx[np.argsort(pos[idx])], np.sort(pos[idx])) for c, idx in by_chrom.items()}
    for j in cols:
        idx, sp = sorted_pos[chrom[j]]
        lo, hi = np.searchsorted(sp, pos[j] - window, "left"), np.searchsorted(sp, pos[j] + window, "right")
        nb = idx[lo:hi]
        out.append(nb[nb != j])
    return out


def group_mean(A_all: np.ndarray, col_of: dict, members: list[np.ndarray], own: np.ndarray) -> np.ndarray:
    """Per sample, the mean of each CpG's member columns; CpGs without members keep their own value."""
    M = own.copy()
    for i, nb in enumerate(members):
        if len(nb):
            M[:, i] = A_all[:, [col_of[c] for c in nb]].mean(axis=1)
    return M


def knn_graph(F: np.ndarray, k: int) -> torch.Tensor:
    """Undirected k-nearest-neighbour graph (both directions listed) on standardized features."""
    Z = (F - F.mean(0)) / (F.std(0) + 1e-9)
    D = ((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(D, np.inf)
    nn = np.argsort(D, axis=1)[:, :k]
    pairs = {(min(i, j), max(i, j)) for i in range(len(Z)) for j in nn[i]}
    e = np.array(sorted(pairs)).T
    return torch.as_tensor(np.hstack([e, e[::-1]]), dtype=torch.long)


def enet_mae(F_tr, y_tr, F_va, age_va, splits, args) -> tuple[float, int]:
    """ElasticNet (alpha by grouped CV on inner-train rows); validation MAE in years, non-zeros."""
    m = ElasticNetCV(l1_ratio=0.5, alphas=args.n_alphas, cv=splits, max_iter=args.max_iter, tol=1e-3,
                     n_jobs=args.jobs).fit(F_tr, y_tr)
    pred = horvath_inverse(m.predict(F_va), ADULT_AGE)
    return float(np.mean(np.abs(pred - age_va))), int(np.sum(m.coef_ != 0))


def fold_check(X, tab, age, cohorts, donors, fold_ids, seed, fold, args):
    """Both questions for one outer LSO fold, from its training-study rows only."""
    tr_all = np.flatnonzero(fold_ids != fold)          # the outer test fold is never touched
    hold = make_folds("lso", cohorts[tr_all], donors[tr_all], 6, seed=2000 + 1000 * seed + fold)
    tr, va = tr_all[hold != 0], tr_all[hold == 0]
    y_tr = horvath_transform(age[tr], ADULT_AGE)
    miss, mean, corr = nested_feature_stats(X, tr, y_tr, np.arange(len(tr)) % 2)
    r = corr[-1]
    eligible = miss[-1] <= args.max_missing
    cols = top_k(miss[-1], r, args.k, args.max_missing)
    key = {"seed": seed, "fold": fold, "n_inner_train": len(tr), "n_val": len(va), "k": len(cols)}

    # Question 1: sequence prior for |r|.
    prior = fit_prior(tab, np.abs(r), eligible, seed)
    in_top = np.zeros(len(r), bool)
    in_top[cols] = True
    el = np.flatnonzero(eligible)
    sign_rows = el[np.abs(r[el]) >= np.quantile(np.abs(r[el]), 0.9)]   # sign: only clearly age-linked CpGs
    sign_pred = fit_prior(tab, (r > 0).astype(float), eligible, seed + 7)
    prior_row = {**key, "spearman_abs_r": float(spearmanr(prior[el], np.abs(r[el]))[0]),
                 "auc_top_k": float(roc_auc_score(in_top[el], prior[el])),
                 "auc_sign_top10pct": float(roc_auc_score(r[sign_rows] > 0, sign_pred[sign_rows])),
                 "n_eligible": len(el)}
    print(f"  s{seed} f{fold} prior: rho {prior_row['spearman_abs_r']:.3f}, AUC top-k "
          f"{prior_row['auc_top_k']:.3f}, AUC sign {prior_row['auc_sign_top10pct']:.3f}", flush=True)

    # Question 2: neighbour features. Region members come from all CpGs, so gather their columns.
    members = region_members(tab, cols, args.window)
    rng = np.random.default_rng(7000 + 1000 * seed + fold)
    rand_members = [rng.choice(np.setdiff1d(el, [j]), len(nb), replace=False) if len(nb) else nb
                    for j, nb in zip(cols, members)]
    extra = np.setdiff1d(np.unique(np.concatenate(members + rand_members + [cols])), cols)
    all_cols = np.concatenate([cols, extra])
    col_of = {c: i for i, c in enumerate(all_cols)}
    A_tr, cen, sc = prepare_design(X, tr, all_cols, mean[all_cols], device="cpu")
    A_va = prepare_design(X, va, all_cols, mean[all_cols], cen, sc, device="cpu")[0]
    A_tr, A_va = A_tr.double().numpy(), A_va.double().numpy()
    x_tr, x_va = A_tr[:, :len(cols)], A_va[:, :len(cols)]

    feats = {}
    feats["region"] = (group_mean(A_tr, col_of, members, x_tr), group_mean(A_va, col_of, members, x_va))
    feats["region_random"] = (group_mean(A_tr, col_of, rand_members, x_tr),
                              group_mean(A_va, col_of, rand_members, x_va))
    gseed = 5000 + 1000 * seed + fold
    knn = knn_graph(tab.iloc[cols][SEQ_COLS].to_numpy(np.float64), args.knn)
    xt_tr, xt_va = torch.as_tensor(x_tr), torch.as_tensor(x_va)
    com = CorrelationGraph(args.threshold, args.max_degree).fit(xt_tr).edge_index_
    for name, ei in (("seqknn", knn), ("seqknn_rewired", rewire_degree_preserving(knn, len(cols), seed=gseed)),
                     ("comethyl", com)):
        M_tr, iso = neighbor_mean(xt_tr, ei)
        M_va, _ = neighbor_mean(xt_va, ei)
        M_tr, M_va = M_tr.numpy(), M_va.numpy()
        M_tr[:, iso], M_va[:, iso] = x_tr[:, iso], x_va[:, iso]
        feats[name] = (M_tr, M_va)

    g_tr = cohorts[tr]
    share = [{**key, "feature": "x", **summary(between_fraction(x_tr, g_tr))}]
    n_mem = np.array([len(m) for m in members])
    for name, (M_tr, _) in feats.items():
        keep = n_mem > 0 if name.startswith("region") else np.ones(len(cols), bool)
        share.append({**key, "feature": f"mean_{name}", **summary(between_fraction(M_tr[:, keep], g_tr))})

    inner = make_folds("lso", g_tr, donors[tr], args.cv_folds, seed=3000 + 1000 * seed + fold)
    splits = [(np.flatnonzero(inner != q), np.flatnonzero(inner == q)) for q in range(args.cv_folds)]
    w = prior[cols] / np.mean(prior[cols])
    sets = {"x": (x_tr, x_va), "x_prior": (x_tr * w, x_va * w)}
    for name, (M_tr, M_va) in feats.items():
        sets[f"x+{name}"] = (np.hstack([x_tr, M_tr]), np.hstack([x_va, M_va]))
    mae = []
    for name, (F_tr, F_va) in sets.items():
        t0 = time.time()
        v, nnz = enet_mae(F_tr, y_tr, F_va, age[va], splits, args)
        mae.append({**key, "features": name, "val_mae": v, "n_nonzero": nnz,
                    "n_with_region": int((n_mem > 0).sum()), "time_s": round(time.time() - t0, 1)})
        print(f"  s{seed} f{fold} {name:20s} validation MAE {v:.3f} ({nnz} non-zero)", flush=True)
    return prior_row, share, mae


def build_parser() -> argparse.ArgumentParser:
    """Command-line arguments (graph settings as the pilot's in train_gnn.py)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-tag", required=True, help="results/seqgraph_check_zr<tag>/ (must not exist)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--k", type=int, default=2000)
    ap.add_argument("--max-missing", type=float, default=0.10)
    ap.add_argument("--window", type=int, default=1000, help="bp for the genomic region mean")
    ap.add_argument("--knn", type=int, default=10)
    ap.add_argument("--threshold", type=float, default=0.45)
    ap.add_argument("--max-degree", type=int, default=10)
    ap.add_argument("--n-alphas", type=int, default=20)
    ap.add_argument("--cv-folds", type=int, default=5)
    ap.add_argument("--max-iter", type=int, default=2000)
    ap.add_argument("--jobs", type=int, default=1)
    return ap


def main() -> None:
    """Run every requested (seed, fold) and write the tables."""
    args = build_parser().parse_args()
    out = RESULTS_DIR / f"seqgraph_check_zr{args.out_tag}"
    if out.exists():
        raise SystemExit(f"{out} exists; pick a new --out-tag")
    from build_common_cpgs import load_common_matrix

    t0 = time.time()
    X, cpgs, samples = load_common_matrix(mmap=True)
    tab = load_seq_table()
    assert list(tab.index) == list(cpgs), "sequence table and matrix columns differ"
    folds = pd.read_csv(RESULTS_DIR / "splits" / "outer_folds.csv", index_col=0)
    assert list(folds.index) == list(samples.index), "outer folds and matrix rows differ"
    age = samples["Age"].to_numpy(dtype=np.float64)
    cohorts, donors = study_groups(samples), donor_ids(samples)
    priors, share, mae = [], [], []
    for seed in args.seeds:
        for fold in args.folds:
            p, s, m = fold_check(X, tab, age, cohorts, donors, folds[f"lso_s{seed}"].to_numpy(), seed, fold, args)
            priors.append(p)
            share += s
            mae += m
    out.mkdir(parents=True)
    pd.DataFrame(priors).to_csv(out / "prior_fit.csv", index=False, lineterminator="\n")
    pd.DataFrame(share).to_csv(out / "batch_share.csv", index=False, lineterminator="\n")
    pd.DataFrame(mae).to_csv(out / "val_mae.csv", index=False, lineterminator="\n")
    (out / "config.json").write_text(json.dumps({**vars(args), "runtime_min": round((time.time() - t0) / 60, 1)},
                                                indent=2), newline="\n")
    print(pd.DataFrame(priors).mean(numeric_only=True).round(3).to_string())
    print(pd.DataFrame(share).groupby("feature")["share_median"].mean().round(3).to_string())
    print(pd.DataFrame(mae).groupby("features")["val_mae"].mean().round(3).to_string())


if __name__ == "__main__":
    main()
