"""Mechanistic simulation: when can a CpG graph help an epigenetic clock? (synthetic data only)

Each simulated person is a population of cells. Each cell carries a binary state (methylated or
not) at every CpG. Every year, each site flips up or down with small probabilities. Two regimes:

* ``c = 0`` (independent drift): every site flips on its own. This is the "accumulating
  stochastic variation" picture (Meyer & Schumacher 2024, Nature Aging): sites start near 0 or 1
  and drift, so the bulk level changes with age without any coordination between sites.
* ``c > 0`` (collaborative maintenance, after Haerter et al. 2014, NAR): CpGs come in genomic
  regions of ``--region-size`` sites. The flip-up probability of a site in a cell grows with the
  methylated fraction of its region in that cell, and the flip-down probability with the
  unmethylated fraction. Regions then switch more as a unit, so neighbouring CpGs share noise.

Bulk beta of a sample = mean over its cells, plus a per-cohort batch offset (low rank plus
per-CpG) and array noise. Each person also has a rate multiplier (biological ageing speed), so
age is not perfectly recoverable. Cohorts have different mean ages.

Models are fitted on ``--train-cohorts`` cohorts and scored on ``--test-cohorts`` new simulated
cohorts (leave-cohort-out in the synthetic world; nothing here touches project data). Arms, all
ElasticNet with cohort-grouped CV on training cohorts:

* ``x``: the CpGs only;
* ``x+mean_<graph>``: the CpGs plus the mean of each CpG's neighbours in a graph, for graphs
  ``region`` (true region membership, the "sequence/genomic" graph), ``comethyl`` (|r| >= 0.45
  on training rows, top 10 partners) and ``rewired`` (degree-preserving rewiring of ``region``).

Writes ``results/methyl_dynamics_sim_zr<tag>/sim_heldout_mae.csv`` (simulated held-out cohorts, not project data) and ``config.json``.

    python src/methyl_dynamics_sim_zr.py --out-tag _s012 --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNetCV

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def site_rates(n_regions: int, size: int, rng: np.random.Generator) -> dict:
    """Per-site start level and yearly flip probabilities.

    A third of the regions start low (near 0.1), a third high (near 0.9) and a third in the
    middle. Flips are symmetric on average, so low regions gain and high regions lose methylation
    with age (drift towards 0.5), with site-to-site variation in speed.
    """
    p = n_regions * size
    kind = np.repeat(rng.integers(0, 3, n_regions), size)
    beta0 = np.choose(kind, [0.1, 0.9, 0.5]) + rng.normal(0, 0.03, p)
    speed = np.repeat(rng.lognormal(np.log(0.004), 0.5, n_regions), size) * rng.lognormal(0, 0.3, p)
    return {"beta0": np.clip(beta0, 0.02, 0.98), "up": speed, "down": speed, "kind": kind}


def simulate_bulk(ages: np.ndarray, rate_mult: np.ndarray, rates: dict, size: int, c: float,
                  n_cells: int, rng: np.random.Generator) -> np.ndarray:
    """Bulk beta (fraction of methylated cells) per sample and CpG, before batch and array noise.

    Args:
        ages: integer age in years per sample.
        rate_mult: per-sample multiplier of all flip probabilities (biological ageing speed).
        rates: output of ``site_rates``.
        size: CpGs per region (consecutive columns form a region).
        c: collaboration strength in [0, 1]; 0 = independent sites.
        n_cells: cells per sample.
    """
    n, p = len(ages), len(rates["beta0"])
    S = rng.random((n, n_cells, p), dtype=np.float32) < rates["beta0"]
    for year in range(int(ages.max())):
        live = np.flatnonzero(ages > year)               # samples that are still ageing
        if not len(live):
            break
        St = S[live]
        if c > 0:
            # Methylated fraction of each site's region in that cell, broadcast back to sites.
            f = St.reshape(len(live), n_cells, -1, size).mean(-1, dtype=np.float32)
            f = np.repeat(f, size, axis=-1)
        else:
            f = np.float32(0.5)
        m = rate_mult[live][:, None, None].astype(np.float32)
        p_up = m * rates["up"] * (1 - c + 2 * c * f)
        p_dn = m * rates["down"] * (1 - c + 2 * c * (1 - f))
        u = rng.random(St.shape, dtype=np.float32)
        S[live] = np.where(St, u >= p_dn, u < p_up)
    return S.mean(axis=1)


def make_cohorts(n_cohorts: int, n_per: int, rates: dict, args, c: float, rng: np.random.Generator):
    """Simulate cohorts: bulk beta + cohort offset + array noise. Returns X, age, cohort label."""
    p = len(rates["beta0"])
    mean_age = rng.uniform(25, 75, n_cohorts)
    ages = np.clip(np.rint(np.repeat(mean_age, n_per) + rng.normal(0, 12, n_cohorts * n_per)), 1, 100).astype(int)
    mult = rng.lognormal(0, args.rate_sd, len(ages))
    X = simulate_bulk(ages, mult, rates, args.region_size, c, args.cells, rng)
    L = rng.normal(0, 1, (p, 3)) * args.batch_sd / np.sqrt(3)
    g = np.repeat(np.arange(n_cohorts), n_per)
    offset = rng.normal(size=(n_cohorts, 3)) @ L.T + rng.normal(0, args.batch_sd / 2, (n_cohorts, p))
    X = X + offset[g] + rng.normal(0, args.array_sd, X.shape)
    return X, ages.astype(float), g


def region_graph(n_regions: int, size: int) -> np.ndarray:
    """Adjacency (p x p, 0/1) linking every pair of CpGs in the same region."""
    A = np.kron(np.eye(n_regions), np.ones((size, size)))
    np.fill_diagonal(A, 0)
    return A


def comethyl_graph(X: np.ndarray, thr: float, k: int) -> np.ndarray:
    """|r| >= thr on the given rows, keeping each CpG's k strongest partners, symmetrised."""
    R = np.abs(np.corrcoef(X.T))
    np.fill_diagonal(R, 0)
    R[R < thr] = 0
    A = np.zeros_like(R)
    top = np.argsort(-R, axis=1)[:, :k]
    rows = np.repeat(np.arange(len(R)), k)
    keep = R[rows, top.ravel()] > 0
    A[rows[keep], top.ravel()[keep]] = 1
    return np.maximum(A, A.T)


def rewire(A: np.ndarray, rng: np.random.Generator, n_swaps: int | None = None) -> np.ndarray:
    """Degree-preserving rewiring by double edge swaps (undirected, no self loops or multi-edges)."""
    A = A.copy()
    iu = np.argwhere(np.triu(A, 1) > 0)
    edges = [tuple(e) for e in iu]
    eset = set(edges)
    n_swaps = n_swaps or 10 * len(edges)
    for _ in range(n_swaps):
        i, j = rng.integers(0, len(edges), 2)
        (a, b), (c, d) = edges[i], edges[j]
        if len({a, b, c, d}) < 4:
            continue
        e1, e2 = tuple(sorted((a, d))), tuple(sorted((c, b)))
        if e1 in eset or e2 in eset:
            continue
        eset -= {edges[i], edges[j]}
        eset |= {e1, e2}
        edges[i], edges[j] = e1, e2
    out = np.zeros_like(A)
    for a, b in edges:
        out[a, b] = out[b, a] = 1
    return out


def neighbour_mean(X: np.ndarray, A: np.ndarray) -> np.ndarray:
    """Mean of each CpG's neighbours per sample; isolated CpGs get their own value."""
    deg = A.sum(1)
    return np.where(deg > 0, (X @ A.T) / np.maximum(deg, 1), X)


def fit_score(F_tr, y_tr, g_tr, F_te, y_te, jobs: int) -> tuple[float, int]:
    """ElasticNet (l1_ratio 0.5, alpha by 5-fold cohort-grouped CV); test MAE in years."""
    cv = [(np.flatnonzero(g_tr % 5 != k), np.flatnonzero(g_tr % 5 == k)) for k in range(5)]
    mu, sd = F_tr.mean(0), F_tr.std(0) + 1e-8          # scaling from training rows only
    m = ElasticNetCV(l1_ratio=0.5, alphas=20, cv=cv, max_iter=5000, n_jobs=jobs)
    m.fit((F_tr - mu) / sd, y_tr)
    pred = m.predict((F_te - mu) / sd)
    return float(np.mean(np.abs(pred - y_te))), int(np.sum(m.coef_ != 0))


def run_one(seed: int, c: float, args) -> list[dict]:
    """One seed and one collaboration strength: simulate, build graphs, score every arm."""
    rng = np.random.default_rng(10_000 * seed + int(round(100 * c)))
    rates = site_rates(args.regions, args.region_size, rng)
    Xtr, ytr, gtr = make_cohorts(args.train_cohorts, args.per_cohort, rates, args, c, rng)
    Xte, yte, _ = make_cohorts(args.test_cohorts, args.per_cohort, rates, args, c, rng)
    A_reg = region_graph(args.regions, args.region_size)
    graphs = {"region": A_reg, "comethyl": comethyl_graph(Xtr, 0.45, 10), "rewired": rewire(A_reg, rng)}
    # Within-region correlation of the bulk signal, on training rows (does the graph carry signal?)
    R = np.corrcoef(Xtr.T)
    within_r = float(np.mean(R[A_reg > 0]))
    rows = []
    sets = {"x": (Xtr, Xte)}
    for name, A in graphs.items():
        sets[f"x+mean_{name}"] = (np.hstack([Xtr, neighbour_mean(Xtr, A)]), np.hstack([Xte, neighbour_mean(Xte, A)]))
    for name, (F_tr, F_te) in sets.items():
        mae, nnz = fit_score(F_tr, ytr, gtr, F_te, yte, args.jobs)
        rows.append({"seed": seed, "c": c, "arm": name, "test_mae": mae, "n_nonzero": nnz,
                     "mean_within_region_r": within_r,
                     "n_edges": int(graphs[name.split("_", 1)[1]].sum() // 2) if "+" in name else 0})
        print(f"  seed {seed} c {c:.2f} {name:20s} MAE {mae:.3f} ({nnz} non-zero)", flush=True)
    return rows


def build_parser() -> argparse.ArgumentParser:
    """Command-line arguments (defaults give a few minutes per seed on a laptop CPU)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-tag", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--collab", type=float, nargs="+", default=[0.0, 0.9])
    ap.add_argument("--regions", type=int, default=60)
    ap.add_argument("--region-size", type=int, default=5)
    ap.add_argument("--cells", type=int, default=60)
    ap.add_argument("--train-cohorts", type=int, default=30)
    ap.add_argument("--test-cohorts", type=int, default=15)
    ap.add_argument("--per-cohort", type=int, default=40)
    ap.add_argument("--rate-sd", type=float, default=0.15, help="SD of log ageing-speed multiplier")
    ap.add_argument("--batch-sd", type=float, default=0.02)
    ap.add_argument("--array-sd", type=float, default=0.03)
    ap.add_argument("--jobs", type=int, default=4)
    return ap


def main() -> None:
    """Run every (seed, c) cell and write the table."""
    args = build_parser().parse_args()
    out = RESULTS_DIR / f"methyl_dynamics_sim_zr{args.out_tag}"
    if out.exists():
        raise SystemExit(f"{out} exists; pick a new --out-tag")
    t0 = time.time()
    rows = [r for s in args.seeds for c in args.collab for r in run_one(s, c, args)]
    out.mkdir(parents=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "sim_heldout_mae.csv", index=False, lineterminator="\n")
    (out / "config.json").write_text(json.dumps({**vars(args), "runtime_min": round((time.time() - t0) / 60, 1)},
                                                indent=2), newline="\n")
    print(df.pivot_table(index="arm", columns="c", values="test_mae", aggfunc=["mean", "std"]).round(3).to_string())


if __name__ == "__main__":
    main()
