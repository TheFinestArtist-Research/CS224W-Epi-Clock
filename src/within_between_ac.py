"""Within-study vs between-study co-methylation graphs: what does a neighbor mean contain?

Exploratory and descriptive. No model is fit and no outer-test row is loaded.

Motivation. Three runs agree that the P1 co-methylation graph cannot be used by a GNN:
averaging over it (gcn_S) loses to an MLP on the same CpGs, and subtracting the neighbor mean
(neighbor_resid_ac) loses by much more, and loses to its own rewired control. The reading is
that P1 edges carry the age signal and the shared study shift entangled in the same direction,
so neither averaging nor subtracting can win. residual_graph_ac showed that removing the age
trend does not separate them (85% of residual edges are P1 edges), because age explains only
about 10% of each screened CpG's variance.

This script tests the other separation: within-study vs between-study.

  A_w   each CpG centered inside each study, then correlated and pooled -> co-regulation that
        reproduces inside a cohort, with every between-study offset removed
  M     each CpG's per-study means, then correlated across studies -> the structure that only
        exists between cohorts (platform, cell mix, batch)

Graphs built with P1's rule (|r| >= threshold, at most max_degree partners) on A_tr (p1), on A_w
(within), and on M (between, plus a stricter between_t<x> because M has few rows). Each gets a
degree-preserving rewired control.

The decision-relevant measurement is not the overlap of the edge sets but what a node's neighbor
mean contains, because that is the quantity a GCN adds and the neighbor-residual arm subtracts.
Per graph, over the analysis rows:

  nbr_age_r         mean over nodes of |corr(neighbor mean, Horvath-transformed age)|
  nbr_study_eta2    mean over nodes of the share of the neighbor mean's variance explained by
                    study membership
  self_age_r        the same two for the node's own value (graph-independent reference)
  self_study_eta2

A graph worth averaging over has a neighbor mean high in age_r and low in study_eta2. A graph
worth subtracting has the reverse. P1 is expected to be high in both, which is the hypothesis
for why both operations failed.

Edge-level descriptives, for continuity with residual_graph_ac:

  n_edges, mean_degree, isolated_frac
  jaccard_vs_p1, frac_edges_in_p1, jaccard_within_between (on the units.csv rows)
  study_comove      mean |corr| between the endpoints' study means (raw, not residual)
  mean_abs_corr     mean |r| of the endpoints on the analysis rows
  mean_age_prod     mean |r_a(age) * r_b(age)|: the part of an edge's correlation a shared age
                    factor would explain
  age_share         mean_age_prod / mean_abs_corr
  age_sign_agree    share of edges where sign(corr_ab) == sign(r_a(age) * r_b(age))
  strong_weak_frac  share of edges joining a top-half to a bottom-half |r(age)| CpG

Rows. For each unit (fold seed s, outer fold f) the fitting rows and the k screened CpGs of
``enet_support_ac.run_unit`` are rebuilt: cohort groups 2-5 of the outer-training rows. Study
statistics and all neighbor metrics use only the rows of studies with at least MIN_N fitting
rows (so a study mean is estimated from enough samples); that subset is the "analysis rows".

Outputs in results/within_between<tag>/: graphs.csv (one row per unit and graph), units.csv
(one row per unit), config.json.

Run from the repo root::

    python src/within_between_ac.py --seeds 0 --out-tag _ac
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings

import numpy as np
import pandas as pd
import torch

from build_common_cpgs import load_common_matrix
from config import RESULTS_DIR, default_device
from data import donor_ids, study_groups
from enet_support_ac import abs_corr, git_commit
from graphs import CorrelationGraph, rewire_degree_preserving
from splits import make_folds
from train_gnn import build_parser, prepare_fold

MIN_N = 20              # fitting rows a study needs to enter the analysis rows
N_RANDOM_PAIRS = 20000


def edge_set(edge_index: torch.Tensor) -> set:
    """Undirected edges of an edge_index stored in both directions, as (low, high) pairs."""
    e = edge_index.cpu().numpy()
    keep = e[0] < e[1]
    return set(zip(e[0][keep].tolist(), e[1][keep].tolist()))


def corr_with(V: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Pearson r of every column of V with y (signed)."""
    Vc = V - V.mean(0)
    yc = y - y.mean()
    denom = Vc.norm(dim=0).clamp_min(1e-12) * yc.norm().clamp_min(1e-12)
    return (Vc * yc[:, None]).sum(0) / denom


def eta2(V: torch.Tensor, codes: torch.Tensor, n_groups: int) -> torch.Tensor:
    """Share of each column's variance explained by group membership (one-way between/total)."""
    counts = torch.bincount(codes, minlength=n_groups).to(V.dtype)
    means = torch.zeros(n_groups, V.shape[1], dtype=V.dtype)
    means.index_add_(0, codes, V)
    means = means / counts[:, None].clamp_min(1)
    grand = V.mean(0)
    ssb = (counts[:, None] * (means - grand) ** 2).sum(0)
    sst = ((V - grand) ** 2).sum(0)
    return ssb / sst.clamp_min(1e-30)


def neighbor_mean(V: torch.Tensor, edge_index: torch.Tensor, p: int) -> tuple:
    """Mean of each node's neighbors' columns, and each node's degree."""
    deg = torch.bincount(edge_index[0], minlength=p)
    if edge_index.numel() == 0:
        return torch.zeros_like(V), deg
    vals = torch.ones(edge_index.shape[1], dtype=V.dtype)
    adj = torch.sparse_coo_tensor(edge_index, vals, (p, p)).coalesce()
    Z = torch.sparse.mm(adj, V.T).T
    return Z / deg.to(V.dtype).clamp_min(1)[None, :], deg


def graph_from(mat: torch.Tensor, thr: float, cap: int) -> torch.Tensor:
    """P1's graph rule applied to any samples x features matrix."""
    return CorrelationGraph(threshold=thr, max_degree=cap).fit(mat).edge_index_


def describe(edge_index, p, A_u, y_u, codes, n_groups, C_raw, M_corr, r_age, strong) -> dict:
    """Edge-level and neighbor-mean descriptives of one graph."""
    E = edge_set(edge_index)
    deg = torch.bincount(edge_index[0], minlength=p)
    out = {"n_edges": len(E), "mean_degree": float(deg.to(torch.float64).mean()),
           "isolated_frac": float((deg == 0).to(torch.float64).mean())}
    if len(E):
        pairs = np.array(sorted(E), dtype=np.int64)
        a, b = pairs[:, 0], pairs[:, 1]
        prod = r_age[a] * r_age[b]
        cab = C_raw[a, b]
        out.update({
            "study_comove": float(np.abs(M_corr[a, b]).mean()),
            "mean_abs_corr": float(np.abs(cab).mean()),
            "mean_age_prod": float(np.abs(prod).mean()),
            "age_share": float(np.abs(prod).mean() / max(1e-12, np.abs(cab).mean())),
            "age_sign_agree": float((np.sign(cab) == np.sign(prod)).mean()),
            "strong_weak_frac": float((strong[a] != strong[b]).mean()),
        })
    Z, _ = neighbor_mean(A_u, edge_index, p)
    keep = deg > 0
    if int(keep.sum()):
        out["nbr_age_r"] = float(corr_with(Z, y_u).abs()[keep].mean())
        out["nbr_study_eta2"] = float(eta2(Z, codes, n_groups)[keep].mean())
    return out


def run_unit(X, cpg_names, samples, cohorts, donors, folds, seed, fold, args, opts) -> tuple:
    """(graph rows, unit row) for one unit, using fitting rows only."""
    age = samples["Age"].to_numpy(dtype=np.float64)
    f = folds[f"lso_s{seed}"].to_numpy()
    tr_all = np.flatnonzero(f != fold)                       # outer-training rows only
    hold = make_folds("lso", cohorts[tr_all], donors[tr_all], 6, seed=2000 + 1000 * seed + fold)
    va, fit = tr_all[hold == 0], tr_all[hold >= 2]           # as in enet_support_ac.run_unit
    assert not set(fit) & set(np.flatnonzero(f == fold)), "fitting rows touch the outer-test fold"
    prep = prepare_fold(X, cpg_names, fit, va, {}, "random", cohorts, donors, age, seed, fold, args)
    A = prep.A_tr.double()
    p = A.shape[1]

    # Analysis rows: studies with enough fitting rows for a stable study mean.
    st = pd.Series(cohorts[fit]).to_numpy()
    counts = pd.Series(st).value_counts()
    big = sorted(counts[counts >= MIN_N].index.tolist())
    use = np.flatnonzero(np.isin(st, big))
    codes = torch.as_tensor(pd.Categorical(st[use], categories=big).codes.astype(np.int64))
    A_u = A[torch.as_tensor(use)]
    y_u = torch.as_tensor(prep.y_tr[use], dtype=torch.float64)

    # Within-study design (study offsets removed) and the between-study design (study means).
    means = torch.zeros(len(big), p, dtype=torch.float64)
    means.index_add_(0, codes, A_u)
    means = means / torch.bincount(codes, minlength=len(big)).to(torch.float64)[:, None]
    A_w = A_u - means[codes]
    M = means

    def corr_mat(V):
        Vc = V - V.mean(0)
        Vc = Vc / Vc.norm(dim=0).clamp_min(1e-12)
        return (Vc.T @ Vc)

    C_raw = corr_mat(A_u).numpy()
    M_corr = corr_mat(M).numpy()
    r_age = corr_with(A_u, y_u).numpy()
    strong = np.abs(r_age) >= np.median(np.abs(r_age))

    thr, cap = args.threshold, args.max_degree
    graphs = {"p1": graph_from(A, thr, cap),
              "within": graph_from(A_w, thr, cap),
              "between": graph_from(M, thr, cap),
              f"between_t{int(opts.between_threshold * 100):02d}": graph_from(M, opts.between_threshold, cap)}
    for name in ("p1", "within", "between"):
        graphs[f"{name}_rewired"] = rewire_degree_preserving(
            graphs[name], p, seed=7000 + 1000 * seed + fold)

    key = {"seed": seed, "fold": fold, "n_fit": len(fit), "n_rows_used": len(use),
           "n_studies": len(big), "k": p}
    rows = []
    for name, ei in graphs.items():
        rows.append({**key, "graph": name,
                     **describe(ei, p, A_u, y_u, codes, len(big), C_raw, M_corr, r_age, strong),
                     "jaccard_vs_p1": len(edge_set(ei) & edge_set(graphs["p1"]))
                                      / max(1, len(edge_set(ei) | edge_set(graphs["p1"]))),
                     "frac_edges_in_p1": len(edge_set(ei) & edge_set(graphs["p1"]))
                                         / max(1, len(edge_set(ei)))})

    rng = np.random.default_rng(11000 + 1000 * seed + fold)
    rp = rng.integers(0, p, size=(N_RANDOM_PAIRS, 2))
    rp = rp[rp[:, 0] != rp[:, 1]]
    a, b = rp[:, 0], rp[:, 1]
    prod = r_age[a] * r_age[b]
    rows.append({**key, "graph": "random_pairs", "n_edges": len(rp),
                 "study_comove": float(np.abs(M_corr[a, b]).mean()),
                 "mean_abs_corr": float(np.abs(C_raw[a, b]).mean()),
                 "mean_age_prod": float(np.abs(prod).mean()),
                 "age_share": float(np.abs(prod).mean() / max(1e-12, np.abs(C_raw[a, b]).mean())),
                 "age_sign_agree": float((np.sign(C_raw[a, b]) == np.sign(prod)).mean()),
                 "strong_weak_frac": float((strong[a] != strong[b]).mean())})

    Ew, Eb = edge_set(graphs["within"]), edge_set(graphs["between"])
    unit = {**key,
            "self_age_r": float(np.abs(r_age).mean()),
            "self_study_eta2": float(eta2(A_u, codes, len(big)).mean()),
            "jaccard_within_between": len(Ew & Eb) / max(1, len(Ew | Eb)),
            "frac_between_in_within": len(Ew & Eb) / max(1, len(Eb)),
            "frac_within_in_p1": len(Ew & edge_set(graphs["p1"])) / max(1, len(Ew)),
            "frac_between_in_p1": len(Eb & edge_set(graphs["p1"])) / max(1, len(Eb))}
    return rows, unit


def main() -> None:
    """Parse the arguments, run every unit, and write the outputs."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--k", type=int, default=2000)
    ap.add_argument("--between-threshold", type=float, default=0.7)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out-tag", required=True)
    opts = ap.parse_args()
    torch.set_num_threads(opts.threads)

    out = RESULTS_DIR / f"within_between{opts.out_tag}"
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} already holds outputs; pick a new --out-tag")
    out.mkdir(parents=True, exist_ok=True)
    args = build_parser().parse_args(["--models", "enet", "--k", str(opts.k), "--device", str(opts.device)])

    t0 = time.time()
    X, cpg_names, samples = load_common_matrix(mmap=True)
    warnings.filterwarnings("ignore", message="The given NumPy array is not writable", category=UserWarning)
    cohorts, donors = study_groups(samples), donor_ids(samples)
    folds = pd.read_csv(RESULTS_DIR / "splits" / "outer_folds.csv", index_col=0)
    assert list(folds.index) == list(samples.index), "outer folds and matrix rows differ"

    rows, units = [], []
    for seed in opts.seeds:
        for fold in opts.folds:
            t1 = time.time()
            r, u = run_unit(X, cpg_names, samples, cohorts, donors, folds, seed, fold, args, opts)
            rows += r
            units.append(u)
            pd.DataFrame(rows).to_csv(out / "graphs.csv", index=False)
            pd.DataFrame(units).to_csv(out / "units.csv", index=False)
            print(f"seed {seed} fold {fold} ({time.time() - t1:.0f}s)", flush=True)

    g = pd.DataFrame(rows)
    cols = ["n_edges", "frac_edges_in_p1", "study_comove", "mean_abs_corr", "age_share",
            "age_sign_agree", "strong_weak_frac", "nbr_age_r", "nbr_study_eta2"]
    print(g.groupby("graph", sort=False)[cols].mean().round(3).to_string())
    print(pd.DataFrame(units)[["self_age_r", "self_study_eta2", "jaccard_within_between",
                               "frac_within_in_p1", "frac_between_in_p1"]].mean().round(3).to_string())
    (out / "config.json").write_text(json.dumps(
        {**vars(opts), "command": " ".join([sys.executable, *sys.argv]), "commit": git_commit(),
         "threshold": args.threshold, "max_degree": args.max_degree, "min_n": MIN_N,
         "runtime_min": round((time.time() - t0) / 60, 1),
         "rows": "fitting rows = cohort groups 2-5 of the outer-training rows; outer-test rows never loaded; "
                 "analysis rows = fitting rows of studies with >= MIN_N fitting rows"}, indent=2))
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
