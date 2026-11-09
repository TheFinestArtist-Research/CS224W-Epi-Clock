"""Do the edges carry age information beyond the anchors, across cohorts? (exploratory, inner rows)

Motivation. "Adding edges should help if the edges have information" is right in principle, but
every test of it so far has been confounded by the model. gcn_S and mlphead_S could only mix S
with S, which adds no information (mlp_S's first layer already sees all of S); gnn_diff_ac and
neighbor_resid_ac fixed the sign of the edge term by hand; and gnn_bipartite_ac, which did reach
the excluded CpGs, left its gates at |tanh(alpha)| = 0.034, so the model never used what it was
offered. Those are failures of architecture and of optimization, not measurements of information.

This script removes both. Ridge regression is closed-form: no gate, no early stopping, no
readout. The only thing that differs between arms is which columns are supplied. If the edges
carry age information that transfers across cohorts, appending neighbourhood means to the anchor
values must lower out-of-cohort error; if they do not, it cannot.

Arms, all ridge on the same rows, with the penalty chosen on the validation split:

  anchors          x_S                                      the baseline
  outside_real     [x_S, mean of each anchor's neighbours OUTSIDE S in the 2,000-CpG graph]
  outside_rewired  the same, over a bipartite configuration-model rewiring of those edges that
                   preserves both the per-anchor degree and the outside-CpG degree sequence
                   (whole-graph rewiring does not: it moves the share of anchor incidences
                   leading outside S from 72.9% to 80.5%, which would confound the contrast)
  within_real      [x_S, mean of each anchor's neighbours INSIDE S]

``within_real`` is a positive control on the method rather than on the biology: its extra columns
are linear functions of x_S, so a correct test must show it changing almost nothing. If it moves
the error appreciably, the screen is measuring something other than information and the other
arms cannot be trusted.

Also reported, independent of any model: the partial correlation between an anchor's
neighbourhood mean and age given the anchor's own value, averaged over anchors, computed
separately on the fitting rows and on the held-out scoring cohorts. The gap between those two is
the part of the neighbourhood's apparent information that does not transfer.

Rows are the 15 units of ``enet_support_ac``: fitting rows are cohort groups 2-5 of the
outer-training rows, scoring rows are cohort group 1, and no outer-test row is loaded.

Outputs in results/edge_info<tag>/: units.csv, summary.csv, config.json.

Run from the repo root::

    python src/edge_info_ac.py --seeds 0 --folds 0 --out-tag _ac_smoke
    python src/edge_info_ac.py --seeds 0 1 2 --out-tag _ac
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
from data import donor_ids, horvath_inverse, study_groups
from enet_support_ac import cohort_mean_mae, git_commit
from splits import make_folds
from train_gnn import build_parser, prepare_fold

ALPHAS = (1.0, 10.0, 100.0, 1000.0, 10000.0)


def to_np(a) -> np.ndarray:
    """Accept a torch tensor or a numpy array; the repo returns both depending on the field."""
    return a.detach().cpu().numpy() if hasattr(a, "detach") else np.asarray(a)


def inv_age(a) -> np.ndarray:
    """Horvath-transformed prediction -> years, tolerating either return type."""
    r = horvath_inverse(torch.as_tensor(np.asarray(a, dtype=np.float64)))
    return to_np(r)


def neighbour_sets(edge_index: torch.Tensor, n: int, S: np.ndarray):
    """Per-anchor lists of neighbours inside and outside S, from an undirected edge_index."""
    e = to_np(edge_index).astype(np.int64)
    in_S = np.zeros(n, dtype=bool)
    in_S[S] = True
    anchor = in_S[e[1]]                                   # keep edges whose target is an anchor
    dst, src = e[1][anchor], e[0][anchor]
    out_mask = ~in_S[src]
    return (dst[out_mask], src[out_mask]), (dst[~out_mask], src[~out_mask])


def rewire_bipartite(dst: np.ndarray, src: np.ndarray, rng) -> tuple[np.ndarray, np.ndarray]:
    """Configuration-model shuffle that preserves both degree sequences exactly."""
    return dst, rng.permutation(src)


def nbr_mean(A: torch.Tensor, dst: np.ndarray, src: np.ndarray, S: np.ndarray) -> np.ndarray:
    """Mean of each anchor's listed neighbours; zero for anchors with none."""
    X = to_np(A)
    pos = {c: i for i, c in enumerate(S)}
    out = np.zeros((X.shape[0], len(S)), dtype=np.float64)
    cnt = np.zeros(len(S))
    for d, s in zip(dst, src):
        j = pos[d]
        out[:, j] += X[:, s]
        cnt[j] += 1
    nz = cnt > 0
    out[:, nz] /= cnt[nz]
    return out


def standardize(train: np.ndarray, *others: np.ndarray):
    """Centre and scale on the fitting rows; apply the same shift to the other blocks."""
    mu, sd = train.mean(0), train.std(0)
    sd[sd < 1e-8] = 1.0
    return [(b - mu) / sd for b in (train, *others)]


def partial_corr(x: np.ndarray, m: np.ndarray, y: np.ndarray) -> float:
    """Mean over anchors of |corr(m_i, y | x_i)| -- the neighbourhood's signal beyond the anchor."""
    def resid(a, b):
        bc = b - b.mean(0)
        denom = (bc * bc).sum(0)
        denom[denom < 1e-12] = 1.0
        return a - bc * ((a * bc).sum(0) / denom)
    yr, mr = resid(np.repeat(y[:, None], x.shape[1], 1), x), resid(m, x)
    num = (yr * mr).sum(0)
    den = np.sqrt((yr ** 2).sum(0) * (mr ** 2).sum(0))
    ok = den > 1e-12
    return float(np.abs(num[ok] / den[ok]).mean()) if ok.any() else float("nan")


def run_unit(X, cpg_names, samples, cohorts, donors, folds, seed, fold, args, opts):
    """One leave-study-out unit: build the arms' designs and score ridge on held-out cohorts."""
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
    n = len(prep.cols)
    (d_out, s_out), (d_in, s_in) = neighbour_sets(ei, n, S)
    rng = np.random.default_rng(31000 + 1000 * seed + fold)
    d_rw, s_rw = rewire_bipartite(d_out, s_out, rng)

    blocks = {}
    for name, (d, s) in (("outside_real", (d_out, s_out)), ("outside_rewired", (d_rw, s_rw)),
                         ("within_real", (d_in, s_in))):
        blocks[name] = [nbr_mean(A, d, s, S) for A in (prep.A_tr, prep.A_va, prep.A_t["sc"])]

    base = [to_np(A)[:, S].astype(np.float64) for A in (prep.A_tr, prep.A_va, prep.A_t["sc"])]
    base = standardize(*base)
    y_tr = to_np(prep.y_tr).astype(np.float64)

    infos = []
    for arm in ("anchors", "outside_real", "outside_rewired", "within_real"):
        des = list(base) if arm == "anchors" else [
            np.hstack([b, e]) for b, e in zip(base, standardize(*blocks[arm]))]
        best = min(ALPHAS, key=lambda a: np.abs(
            inv_age(Ridge(alpha=a).fit(des[0], y_tr).predict(des[1])) - age[va]).mean())
        pred = inv_age(Ridge(alpha=best).fit(des[0], y_tr).predict(des[2]))
        err = pred - age[sc]
        info = {"seed": seed, "fold": fold, "arm": arm, "alpha": best, "n_S": len(S),
                "n_cols": des[0].shape[1], "n_fit": len(fit), "n_score": len(sc),
                "score_mae": float(np.abs(err).mean()),
                "score_mae_cohort": cohort_mean_mae(err, cohorts[sc])}
        if arm != "anchors":
            m_tr, _, m_sc = standardize(*blocks[arm])
            # raw age on both blocks, so the fitting and scoring values are on one scale
            info["pcorr_fit"] = partial_corr(base[0], m_tr, age[fit])
            info["pcorr_score"] = partial_corr(base[2], m_sc, age[sc])
            info["isolated_frac"] = float((np.abs(blocks[arm][0]).sum(0) == 0).mean())
        infos.append(info)
    infos[0]["frac_edges_outside_S"] = float(len(d_out) / max(1, len(d_out) + len(d_in)))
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

    out = RESULTS_DIR / f"edge_info{opts.out_tag}"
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
            last = {r["arm"]: r["score_mae_cohort"] for r in rows[-4:]}
            print(f"seed {seed} fold {fold}: " +
                  ", ".join(f"{k} {v:.3f}" for k, v in last.items()) +
                  f" ({time.time() - t1:.0f}s)", flush=True)

    u = pd.DataFrame(rows)
    summ = u.groupby("arm", sort=False)[["score_mae", "score_mae_cohort"]].agg(["mean", "std"])
    summ.to_csv(out / "summary.csv")
    base = u[u.arm == "anchors"].set_index(["seed", "fold"]).score_mae_cohort
    print(summ.round(3).to_string())
    print("\npaired vs anchors (cohort-mean MAE):")
    for arm in ("outside_real", "outside_rewired", "within_real"):
        d = (u[u.arm == arm].set_index(["seed", "fold"]).score_mae_cohort - base).dropna()
        print(f"  {arm:16} {d.mean():+.3f}  SD {d.std():.3f}  lower in {int((d < 0).sum())}/{len(d)}")
    pc = u[u.arm != "anchors"].groupby("arm")[["pcorr_fit", "pcorr_score", "isolated_frac"]].mean()
    print("\npartial correlation of the neighbourhood mean with age, given the anchor:")
    print(pc.round(4).to_string())
    (out / "config.json").write_text(json.dumps(
        {**vars(opts), "command": " ".join([sys.executable, *sys.argv]), "commit": git_commit(),
         "alphas": list(ALPHAS), "runtime_min": round((time.time() - t0) / 60, 1),
         "rows": "fitting rows = cohort groups 2-5 of the outer-training rows; scoring rows = group 1; "
                 "outer-test rows never loaded"}, indent=2))
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
