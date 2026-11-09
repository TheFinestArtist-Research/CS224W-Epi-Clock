"""Is the real-edge advantage added information, or denoising of the anchor? (exploratory)

`edge_info_ac` found that appending outside-S neighbourhood means to the ElasticNet anchors beat
a rewired control by 0.021 years of mean-unit cohort MAE (13/15 units, median -0.040, one unit at
+0.319 carrying the mean, and the sign reversing on the mean-unit sample-MAE scale). Codex (C045)
identified two explanations that design cannot separate, and both are tested here.

1. **Denoising rather than information.** Real neighbours are near-duplicates of their anchor
   (endpoint |r| about 0.78), so their mean is largely a second, quieter measurement of the same
   quantity; rewired neighbours mix unrelated CpGs. Averaging real partners can therefore help by
   reducing probe noise without supplying anything conditionally new. The discriminator is
   `outside_real_resid`: per anchor, regress the neighbourhood mean on that anchor's own value
   using fitting rows only and append the residual. That removes exactly the shared component
   denoising would exploit. If the advantage survives, there is signal beyond a better reading of
   the anchor; if it disappears, the effect was denoising.

2. **The rewiring was a configuration-model multigraph.** Permuting source stubs preserves both
   degree sequences but can repeat an (anchor, source) pair, so distinct-neighbour counts are not
   preserved and duplicates concentrate the averaging weights, making the rewired mean noisier for
   reasons unrelated to structure. `outside_rewired_simple` repairs duplicates by double-edge
   swaps, and the per-unit diagnostics record incidences, distinct partners and the residual
   duplicate fraction for every graph so the extent is quantified rather than assumed.

Also recorded per unit: the mean |corr(neighbourhood mean, own anchor)| on fitting rows for each
graph, which is the size of the channel explanation 1 runs through.

Arms: anchors, outside_real, outside_rewired (as in the original run), outside_rewired_simple,
outside_real_resid. Ridge throughout, penalty chosen on the held-out validation cohort, so there
is no gate, no early stopping and no readout architecture in the comparison.

The original `src/edge_info_ac.py` is deliberately left untouched so the completed run's source
hash stays valid; helpers are imported from it and the withdrawn partial-correlation diagnostic is
not reused.

Rows are the 15 units of `enet_support_ac`; no outer-test row is loaded.

Run from the repo root::

    python src/edge_denoise_ac.py --seeds 0 --folds 0 --out-tag _ac_smoke
    python src/edge_denoise_ac.py --seeds 0 1 2 --out-tag _ac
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
from sklearn.linear_model import Ridge

from build_common_cpgs import load_common_matrix
from config import RESULTS_DIR
from data import donor_ids, study_groups
from edge_info_ac import ALPHAS, inv_age, nbr_mean, neighbour_sets, standardize, to_np
from enet_support_ac import cohort_mean_mae, git_commit
from splits import make_folds
from train_gnn import build_parser, prepare_fold

ARMS = ("anchors", "outside_real", "outside_rewired", "outside_rewired_simple", "outside_real_resid")


def rewire_multi(dst, src, rng):
    """Configuration-model shuffle: both degree sequences exact, duplicate pairs possible."""
    return dst, rng.permutation(src)


def rewire_simple(dst, src, rng, rounds: int = 400):
    """As above, then double-edge swaps to remove repeated (anchor, source) pairs where possible."""
    s = rng.permutation(src).copy()
    for _ in range(rounds):
        seen, dup = set(), []
        for k, key in enumerate(zip(dst, s)):
            (dup.append(k) if key in seen else seen.add(key))
        if not dup:
            break
        for k in dup:
            j = int(rng.integers(0, len(s)))
            s[k], s[j] = s[j], s[k]
    return dst, s


def pair_stats(dst, src) -> dict:
    """Incidences, distinct (anchor, source) pairs and the duplicate share of an edge list."""
    n_inc = len(dst)
    n_distinct = len(set(zip(dst.tolist(), src.tolist())))
    return {"incidences": n_inc, "distinct_pairs": n_distinct,
            "dup_frac": float(1.0 - n_distinct / max(1, n_inc))}


def anchor_corr(block: np.ndarray, anchors: np.ndarray) -> float:
    """Mean |corr| between each anchor's neighbourhood mean and the anchor's own value."""
    a, b = anchors - anchors.mean(0), block - block.mean(0)
    den = np.sqrt((a ** 2).sum(0) * (b ** 2).sum(0))
    ok = den > 1e-12
    return float(np.abs((a * b).sum(0)[ok] / den[ok]).mean()) if ok.any() else float("nan")


def residualize_on_anchor(blocks, anchors):
    """Remove each anchor's own value from its neighbourhood mean, slope fitted on fitting rows."""
    m_tr, a_tr = blocks[0], anchors[0]
    ac = a_tr - a_tr.mean(0)
    denom = (ac * ac).sum(0)
    denom[denom < 1e-12] = 1.0
    beta = ((m_tr - m_tr.mean(0)) * ac).sum(0) / denom
    return [m - beta * a for m, a in zip(blocks, anchors)]


def run_unit(X, cpg_names, samples, cohorts, donors, folds, seed, fold, args, opts):
    """One leave-study-out unit: build every arm's design and score ridge on held-out cohorts."""
    age = samples["Age"].to_numpy(dtype=np.float64)
    f = folds[f"lso_s{seed}"].to_numpy()
    tr_all = np.flatnonzero(f != fold)
    hold = make_folds("lso", cohorts[tr_all], donors[tr_all], 6, seed=2000 + 1000 * seed + fold)
    va, sc, fit = tr_all[hold == 0], tr_all[hold == 1], tr_all[hold >= 2]
    assert len(set(cohorts[sc]) & set(cohorts[fit])) == 0, "a scoring cohort is in the fitting rows"
    from baseline_elasticnet import prepare_design
    targets = {"sc": lambda cols, fill, c, s, tf=None:
               prepare_design(X, sc, cols, fill, c, s, device="cpu")[0].float()}
    prep = prepare_fold(X, cpg_names, fit, va, targets, "random", cohorts, donors, age, seed, fold, args)
    prep = dataclasses.replace(prep, kinds={"comethyl"}, _graphs={})
    S = np.flatnonzero(to_np(prep.enet_predict.coef_) != 0)
    if len(S) < 5:
        raise RuntimeError(f"seed {seed} fold {fold}: ElasticNet kept {len(S)} CpGs")
    ei = prep.graphs(0)["comethyl"][0]
    (d_out, s_out), _ = neighbour_sets(ei, len(prep.cols), S)
    rng = np.random.default_rng(41000 + 1000 * seed + fold)

    mats = (prep.A_tr, prep.A_va, prep.A_t["sc"])
    base = standardize(*[to_np(A)[:, S].astype(np.float64) for A in mats])
    edges = {"outside_real": (d_out, s_out),
             "outside_rewired": rewire_multi(d_out, s_out, rng),
             "outside_rewired_simple": rewire_simple(d_out, s_out, rng)}
    raw = {k: [nbr_mean(A, d, s, S) for A in mats] for k, (d, s) in edges.items()}
    raw["outside_real_resid"] = residualize_on_anchor(raw["outside_real"], base)

    diag = {f"{k}_{m}": v for k, (d, s) in edges.items() for m, v in pair_stats(d, s).items()}
    diag |= {f"{k}_anchor_corr": anchor_corr(raw[k][0], base[0]) for k in raw}
    y_tr = to_np(prep.y_tr).astype(np.float64)

    infos = []
    for arm in ARMS:
        des = list(base) if arm == "anchors" else [
            np.hstack([b, e]) for b, e in zip(base, standardize(*raw[arm]))]
        best = min(ALPHAS, key=lambda a: np.abs(
            inv_age(Ridge(alpha=a).fit(des[0], y_tr).predict(des[1])) - age[va]).mean())
        err = inv_age(Ridge(alpha=best).fit(des[0], y_tr).predict(des[2])) - age[sc]
        infos.append({"seed": seed, "fold": fold, "arm": arm, "alpha": best, "n_S": len(S),
                      "n_cols": des[0].shape[1], "n_fit": len(fit), "n_score": len(sc),
                      "score_mae": float(np.abs(err).mean()),
                      "score_mae_cohort": cohort_mean_mae(err, cohorts[sc]), **diag})
    return infos


def main() -> None:
    """Parse the arguments, run every unit, and write the outputs."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--k", type=int, default=2000)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out-tag", required=True)
    opts = ap.parse_args()
    torch.set_num_threads(opts.threads)

    out = RESULTS_DIR / f"edge_denoise{opts.out_tag}"
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} already holds outputs; pick a new --out-tag")
    out.mkdir(parents=True, exist_ok=True)
    args = build_parser().parse_args(["--models", "enet", "--k", str(opts.k), "--device", "cpu"])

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
            rows += run_unit(X, cpg_names, samples, cohorts, donors, folds, seed, fold, args, opts)
            pd.DataFrame(rows).to_csv(out / "units.csv", index=False)
            last = {r["arm"]: r["score_mae_cohort"] for r in rows[-len(ARMS):]}
            print(f"seed {seed} fold {fold}: " + ", ".join(f"{k} {v:.3f}" for k, v in last.items())
                  + f" ({time.time() - t1:.0f}s)", flush=True)

    u = pd.DataFrame(rows)
    u.groupby("arm", sort=False)[["score_mae", "score_mae_cohort"]].agg(["mean", "std"]).to_csv(out / "summary.csv")
    w = u.pivot_table(index=["seed", "fold"], columns="arm", values="score_mae_cohort")
    wp = u.pivot_table(index=["seed", "fold"], columns="arm", values="score_mae")
    print("\nmean-unit cohort MAE:\n" + w[list(ARMS)].mean().round(4).to_string())
    print("\npaired differences (cohort scale | sample scale | units lower of 15):")
    for a, b in [("outside_real", "anchors"), ("outside_real", "outside_rewired"),
                 ("outside_real", "outside_rewired_simple"),
                 ("outside_rewired_simple", "outside_rewired"),
                 ("outside_real_resid", "anchors"), ("outside_real_resid", "outside_rewired_simple")]:
        d, dp = (w[a] - w[b]).dropna(), (wp[a] - wp[b]).dropna()
        print(f"  {a:24} - {b:24} {d.mean():+.4f} | {dp.mean():+.4f} | "
              f"{int((d < 0).sum())}/{len(d)}  median {d.median():+.4f}")
    dcols = [c for c in u.columns if c.endswith(("_dup_frac", "_anchor_corr", "_distinct_pairs", "_incidences"))]
    print("\ngraph diagnostics (mean over units):\n" + u[dcols].mean().round(4).to_string())
    (out / "config.json").write_text(json.dumps(
        {**vars(opts), "command": " ".join([sys.executable, *sys.argv]), "commit": git_commit(),
         "alphas": list(ALPHAS), "arms": list(ARMS), "runtime_min": round((time.time() - t0) / 60, 1),
         "rows": "fitting rows = cohort groups 2-5 of the outer-training rows; scoring rows = group 1; "
                 "outer-test rows never loaded"}, indent=2))
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
