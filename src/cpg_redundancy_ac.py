"""Is the set of CpGs that ElasticNet keeps less redundant? (exploratory, inner rows only)

``cpg_robustness_ac.py`` found that ElasticNet swaps many of the CpGs with the largest |r| with
age for weaker ones. This script tests whether the kept set is less redundant, i.e. its CpGs
correlate less with each other.

For each unit (fold seed s, outer fold f) it rebuilds the fitting rows, the 2,000 screened CpGs and
the sets of ``enet_support_ac.run_unit`` (no outer-test row is loaded):

  S       CpGs with non-zero ElasticNet weights
  T       the |S| screened CpGs with the largest |r| with age (fitting rows)
  R       |S| screened CpGs drawn at random (the draw of ``enet_support_ac``)
  S_minus_T, T_minus_S   the CpGs where S and T differ

Per set, on the standardized and imputed fitting rows:

  mean_abs_r     mean |r| over all pairs of CpGs in the set
  eff_dim_frac   participation ratio of the set's correlation matrix, (sum l)^2 / sum l^2 over its
                 eigenvalues l, divided by the set size: the share of "independent signals"
  mean_degree    average number of neighbors inside the set, in the P1 co-methylation graph
                 (|r| >= 0.45, at most 10 partners per CpG, built by ``prepare_fold`` on the 2,000
                 CpGs; undirected, stored in both directions)
  frac_isolated  share of the set's CpGs with no such edge inside the set

And per CpG: for T_minus_S (top-|r| CpGs that ElasticNet dropped), the largest |r| with a CpG in S
("covered by a kept CpG"); for S_minus_T, the largest |r| with the rest of S.

Outputs in results/cpg_redundancy<tag>/: sets.csv (one row per unit and set), coverage.csv
(per unit), config.json.

Run from the repo root::

    python src/cpg_redundancy_ac.py --seeds 0 --out-tag _ac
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
from splits import make_folds
from train_gnn import build_parser, prepare_fold


def corr_matrix(A: torch.Tensor) -> torch.Tensor:
    """Pearson correlation matrix of the columns of ``A`` (float64)."""
    X = A.double()
    X = (X - X.mean(0)) / X.std(0).clamp_min(1e-12)
    return (X.T @ X) / (len(X) - 1)


def set_stats(C: torch.Tensor, idx: np.ndarray, edges: np.ndarray) -> dict:
    """Redundancy statistics of the CpGs ``idx`` (see the module docstring)."""
    n = len(idx)
    sub = C[idx][:, idx]
    off = sub.abs()[~torch.eye(n, dtype=torch.bool)]
    lam = torch.linalg.eigvalsh(sub).clamp_min(0)
    inside = np.isin(edges[0], idx) & np.isin(edges[1], idx)    # each edge appears in both directions
    deg = np.bincount(edges[0][inside], minlength=C.shape[0])[idx]
    return {"n": n, "mean_abs_r": float(off.mean()),
            "eff_dim_frac": float(lam.sum() ** 2 / (lam ** 2).sum() / n),
            "mean_degree": float(deg.mean()), "frac_isolated": float((deg == 0).mean())}


def run_unit(X, cpg_names, samples, cohorts, donors, folds, seed, fold, args):
    """Set and coverage rows for one unit (fitting rows only)."""
    age = samples["Age"].to_numpy(dtype=np.float64)
    f = folds[f"lso_s{seed}"].to_numpy()
    tr_all = np.flatnonzero(f != fold)                       # outer-training rows only
    hold = make_folds("lso", cohorts[tr_all], donors[tr_all], 6, seed=2000 + 1000 * seed + fold)
    va, fit = tr_all[hold == 0], tr_all[hold >= 2]           # as in enet_support_ac.run_unit
    prep = prepare_fold(X, cpg_names, fit, va, {}, "random", cohorts, donors, age, seed, fold, args)
    S = np.flatnonzero(prep.enet_predict.coef_.numpy() != 0)
    T = np.sort(np.argsort(-abs_corr(prep.A_tr, prep.y_tr), kind="stable")[:len(S)])
    R = np.sort(np.random.default_rng(9000 + 1000 * seed + fold).choice(len(prep.cols), size=len(S),
                                                                        replace=False))
    sets = {"S": S, "T": T, "R": R, "S_minus_T": np.setdiff1d(S, T), "T_minus_S": np.setdiff1d(T, S)}
    C = corr_matrix(prep.A_tr)
    edges = prep.graphs(0)["comethyl"][0].cpu().numpy()
    key = {"seed": seed, "fold": fold}
    rows = [{**key, "set": name, **set_stats(C, idx, edges)} for name, idx in sets.items() if len(idx) > 1]

    A = C.abs().clone()
    A.fill_diagonal_(0)
    dropped_cov = A[sets["T_minus_S"]][:, S].max(dim=1).values
    added = sets["S_minus_T"]
    added_cov = A[added][:, S].max(dim=1).values
    cov = {**key, "n_T_minus_S": len(sets["T_minus_S"]), "n_S_minus_T": len(added),
           "dropped_maxr_to_S_median": float(dropped_cov.median()),
           "dropped_maxr_to_S_ge_0.8": float((dropped_cov >= 0.8).double().mean()),
           "added_maxr_to_S_median": float(added_cov.median()),
           "added_maxr_to_S_ge_0.8": float((added_cov >= 0.8).double().mean())}
    return rows, cov


def main() -> None:
    """Parse the arguments, run every unit, and write the outputs."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--k", type=int, default=2000)
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--out-tag", required=True)
    opts = ap.parse_args()

    out = RESULTS_DIR / f"cpg_redundancy{opts.out_tag}"
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} already holds outputs; pick a new --out-tag")
    out.mkdir(parents=True, exist_ok=True)
    # P1's graph settings (train_gnn defaults: |r| >= 0.45, at most 10 partners per CpG).
    args = build_parser().parse_args(["--models", "enet", "--k", str(opts.k), "--device", str(opts.device)])

    t0 = time.time()
    X, cpg_names, samples = load_common_matrix(mmap=True)
    warnings.filterwarnings("ignore", message="The given NumPy array is not writable", category=UserWarning)
    cohorts, donors = study_groups(samples), donor_ids(samples)
    folds = pd.read_csv(RESULTS_DIR / "splits" / "outer_folds.csv", index_col=0)
    assert list(folds.index) == list(samples.index), "outer folds and matrix rows differ"

    rows, covs = [], []
    for seed in opts.seeds:
        for fold in opts.folds:
            t1 = time.time()
            r, c = run_unit(X, cpg_names, samples, cohorts, donors, folds, seed, fold, args)
            rows += r
            covs.append(c)
            pd.DataFrame(rows).to_csv(out / "sets.csv", index=False)
            pd.DataFrame(covs).to_csv(out / "coverage.csv", index=False)
            print(f"seed {seed} fold {fold}: |S| = {r[0]['n']} ({time.time() - t1:.0f}s)", flush=True)

    sets = pd.DataFrame(rows)
    print(sets.groupby("set", sort=False)[["n", "mean_abs_r", "eff_dim_frac", "mean_degree",
                                            "frac_isolated"]].mean().round(3).to_string())
    print(pd.DataFrame(covs).drop(columns=["seed", "fold"]).mean().round(3).to_string())
    (out / "config.json").write_text(json.dumps(
        {**vars(opts), "device": str(opts.device), "command": " ".join([sys.executable, *sys.argv]),
         "commit": git_commit(), "threshold": args.threshold, "max_degree": args.max_degree,
         "runtime_min": round((time.time() - t0) / 60, 1),
         "rows": "fitting rows = cohort groups 2-5 of the outer-training rows; outer-test rows never loaded"},
        indent=2))
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
