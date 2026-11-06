"""How different is a graph built on age residuals from the P1 co-methylation graph? (exploratory)

Idea: the P1 graph links CpGs whose beta values correlate, which mostly means CpGs that share the
age signal (near-copies). A graph built on the residuals of each CpG after removing its linear
age trend links CpGs that deviate from their age trend together: shared study shifts, blood-cell
mix, technical effects. Such neighbors could help a model subtract a study shift instead of
averaging it in. This script only checks whether the two graphs differ, before any model uses
the new one.

For each unit (fold seed s, outer fold f) it rebuilds the fitting rows and the 2,000 screened CpGs
of ``enet_support_ac.run_unit`` (cohort groups 2-5 of the outer-training rows; no outer-test row
is loaded). On those rows only:

  residuals   each standardized CpG minus its least-squares fit on y (Horvath-transformed age,
              one pooled slope; study offsets are kept on purpose: they are the shared noise)
  graphs      ``graphs.CorrelationGraph`` on the raw design (P1) and on the residuals (resid),
              each with P1's rule (|r| >= 0.45, at most 10 partners) and as top-10 partners with
              no threshold (``_top10``)

Per graph:
  n_edges            undirected edges
  jaccard_vs_p1      |E cap E_p1| / |E cup E_p1| against the P1 graph of the same rule
  study_comove       mean over edges of |r| between the two CpGs' study means of the residuals
                     (studies with >= MIN_N fitting rows): do the endpoints shift together
                     across studies?
  strong_weak_frac   share of edges that join a CpG in the top half of |r| with age to one in the
                     bottom half (the "reference neighbor" pattern)
  random pairs       the same two scores for random CpG pairs, as a baseline

Outputs in results/residual_graph<tag>/: graphs.csv (one row per unit and graph), config.json.

Run from the repo root::

    python src/residual_graph_ac.py --seeds 0 --out-tag _ac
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
from graphs import CorrelationGraph
from splits import make_folds
from train_gnn import build_parser, prepare_fold

MIN_N = 20             # fitting rows a study needs for its mean to enter study_comove
N_RANDOM_PAIRS = 20000


def age_residuals(A: torch.Tensor, y: np.ndarray) -> torch.Tensor:
    """Columns of ``A`` minus their least-squares fit on ``y`` (intercept + one slope)."""
    X = A.double()
    yc = torch.as_tensor(y - y.mean(), dtype=torch.float64, device=X.device)
    Xc = X - X.mean(0)
    return Xc - yc[:, None] * ((Xc.T @ yc) / (yc @ yc))


def edge_set(edge_index: torch.Tensor) -> set:
    """Undirected edges of an edge_index stored in both directions, as (low, high) pairs."""
    e = edge_index.cpu().numpy()
    keep = e[0] < e[1]
    return set(zip(e[0][keep].tolist(), e[1][keep].tolist()))


def pair_scores(pairs: np.ndarray, M_corr: np.ndarray, strong: np.ndarray) -> dict:
    """study_comove and strong_weak_frac of CpG pairs [n_pairs, 2] (see the module docstring)."""
    if len(pairs) == 0:
        return {"study_comove": np.nan, "strong_weak_frac": np.nan}
    a, b = pairs[:, 0], pairs[:, 1]
    return {"study_comove": float(np.abs(M_corr[a, b]).mean()),
            "strong_weak_frac": float((strong[a] != strong[b]).mean())}


def run_unit(X, cpg_names, samples, cohorts, donors, folds, seed, fold, args) -> list:
    """Rows of graphs.csv for one unit (fitting rows only)."""
    age = samples["Age"].to_numpy(dtype=np.float64)
    f = folds[f"lso_s{seed}"].to_numpy()
    tr_all = np.flatnonzero(f != fold)                       # outer-training rows only
    hold = make_folds("lso", cohorts[tr_all], donors[tr_all], 6, seed=2000 + 1000 * seed + fold)
    va, fit = tr_all[hold == 0], tr_all[hold >= 2]           # as in enet_support_ac.run_unit
    prep = prepare_fold(X, cpg_names, fit, va, {}, "random", cohorts, donors, age, seed, fold, args)
    A = prep.A_tr.double()
    Rz = age_residuals(A, prep.y_tr)

    # Study means of the residuals, then their correlation between CpGs across studies.
    studies = pd.Series(cohorts[fit])
    big = [s for s, n in studies.value_counts().items() if n >= MIN_N]
    M = torch.stack([Rz[torch.as_tensor(np.flatnonzero(studies.to_numpy() == s))].mean(0) for s in big])
    Mc = M - M.mean(0)
    Mc = Mc / Mc.norm(dim=0).clamp_min(1e-12)
    M_corr = (Mc.T @ Mc).cpu().numpy()
    r_age = abs_corr(prep.A_tr, prep.y_tr)
    strong = r_age >= np.median(r_age)

    graphs = {}
    for rule, (thr, cap) in {"": (args.threshold, args.max_degree), "_top10": (0.0, 10)}.items():
        graphs[f"p1{rule}"] = edge_set(CorrelationGraph(thr, cap).fit(A).edge_index_)
        graphs[f"resid{rule}"] = edge_set(CorrelationGraph(thr, cap).fit(Rz).edge_index_)
    key = {"seed": seed, "fold": fold, "n_fit": len(fit), "n_studies_comove": len(big)}
    rows = []
    for name, E in graphs.items():
        ref = graphs["p1_top10" if name.endswith("_top10") else "p1"]
        pairs = np.array(sorted(E), dtype=np.int64).reshape(-1, 2)
        rows.append({**key, "graph": name, "n_edges": len(E),
                     "jaccard_vs_p1": len(E & ref) / max(1, len(E | ref)),
                     "frac_edges_in_p1": len(E & ref) / max(1, len(E)),
                     **pair_scores(pairs, M_corr, strong)})
    rng = np.random.default_rng(11000 + 1000 * seed + fold)
    rp = rng.integers(0, A.shape[1], size=(N_RANDOM_PAIRS, 2))
    rp = rp[rp[:, 0] != rp[:, 1]]
    rows.append({**key, "graph": "random_pairs", "n_edges": len(rp), **pair_scores(rp, M_corr, strong)})
    return rows


def main() -> None:
    """Parse the arguments, run every unit, and write the outputs."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--k", type=int, default=2000)
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--out-tag", required=True)
    opts = ap.parse_args()

    out = RESULTS_DIR / f"residual_graph{opts.out_tag}"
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

    rows = []
    for seed in opts.seeds:
        for fold in opts.folds:
            t1 = time.time()
            rows += run_unit(X, cpg_names, samples, cohorts, donors, folds, seed, fold, args)
            pd.DataFrame(rows).to_csv(out / "graphs.csv", index=False)
            print(f"seed {seed} fold {fold} ({time.time() - t1:.0f}s)", flush=True)

    g = pd.DataFrame(rows)
    print(g.groupby("graph", sort=False)[["n_edges", "jaccard_vs_p1", "frac_edges_in_p1", "study_comove",
                                          "strong_weak_frac"]].mean().round(3).to_string())
    (out / "config.json").write_text(json.dumps(
        {**vars(opts), "device": str(opts.device), "command": " ".join([sys.executable, *sys.argv]),
         "commit": git_commit(), "threshold": args.threshold, "max_degree": args.max_degree, "min_n": MIN_N,
         "runtime_min": round((time.time() - t0) / 60, 1),
         "rows": "fitting rows = cohort groups 2-5 of the outer-training rows; outer-test rows never loaded"},
        indent=2))
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
