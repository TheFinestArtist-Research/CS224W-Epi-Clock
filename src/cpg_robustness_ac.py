"""Are the CpGs that ElasticNet keeps more stable across studies? (exploratory, inner rows only)

``enet_support_ac.py`` found that an MLP on the CpGs with non-zero ElasticNet weights (S) did
about as well as ElasticNet under LSO-style scoring, while an MLP on the same number of CpGs with
the largest |r| with age did not. This script asks whether S differs from the other screened CpGs
in how stable each CpG's age signal is across studies.

For each unit (fold seed s, outer fold f) it rebuilds exactly the fitting rows, the 2,000 screened
CpGs and S of ``enet_support_ac.run_unit`` (cohort groups 2-5 of the outer-training rows; no
outer-test row is loaded). Every score below uses those fitting rows only, with the merged cohorts
of ``data.study_groups`` as studies and the standardized, imputed design of ``prepare_fold``.
y is the Horvath-transformed age.

Per-CpG scores:

  abs_r             |Pearson r| of the CpG with y, all fitting rows pooled
  study_share       share of the CpG's variance explained by study offsets beyond age:
                    (SS_res[x ~ y] - SS_res[x ~ y + study]) / SS_tot, with one common slope
  slope_i2          I^2 of the per-study slopes of x on y (studies with >= MIN_N rows and an age
                    SD >= MIN_AGE_SD years): 0 = the slopes agree up to noise, 1 = they differ
  sign_agree        fraction of those studies whose slope has the sign of the within-study slope
  within_vs_pooled  within-study slope / pooled slope; near 1 when the pooled age signal is not
                    driven by differences between studies (age ranges differ across studies)
  icc_zhang, icc_sugden   published probe reliability (``probe_reliability``), for comparison

Comparisons per unit, then summarized over units:
  groups.csv       median of each score in S, in the other screened CpGs, in the top-|r| set of
                   the same size (T), and in S - T and T - S (the CpGs where the two sets differ)
  conditional.csv  logistic regression of "in S" on z(abs_r) and z(score), one score at a time,
                   over the 2,000 screened CpGs: does the score predict selection beyond |r|?

Run from the repo root::

    python src/cpg_robustness_ac.py --seeds 0 1 2 --out-tag _ac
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
from sklearn.linear_model import LogisticRegression

from build_common_cpgs import load_common_matrix
from config import RESULTS_DIR, default_device
from data import donor_ids, study_groups
from enet_support_ac import abs_corr, git_commit
from probe_reliability import load_probe_reliability
from splits import make_folds
from train_gnn import build_parser, prepare_fold

MIN_N = 20            # rows a study needs for its own slope
MIN_AGE_SD = 5.0      # years; studies with a narrower age range give no usable slope
SCORES = ("abs_r", "study_share", "slope_i2", "sign_agree", "within_vs_pooled", "icc_zhang", "icc_sugden")


def study_scores(A: torch.Tensor, y: np.ndarray, age: np.ndarray, studies: np.ndarray) -> dict:
    """Per-column study-stability scores of the design ``A`` (rows x CpGs); see the module docstring.

    Returns {score name: array over columns} for study_share, slope_i2, sign_agree,
    within_vs_pooled, and n_slope_studies (studies that entered the slope scores).
    """
    X = A.double().cpu()
    yv = torch.as_tensor(y, dtype=torch.float64)
    Xc, yc = X - X.mean(0), yv - yv.mean()
    ss_tot = (Xc ** 2).sum(0)
    b_pool = (Xc.T @ yc) / (yc @ yc)
    ss_age = ((Xc - yc[:, None] * b_pool) ** 2).sum(0)

    # Within-study centering gives the common-slope model with one offset per study.
    Xw, yw = X.clone(), yv.clone()
    labels = pd.Series(studies)
    slopes, ses = [], []
    for s, idx in labels.groupby(labels).groups.items():
        rows = torch.as_tensor(np.asarray(idx))
        xs, ys = X[rows], yv[rows]
        xs_c, ys_c = xs - xs.mean(0), ys - ys.mean()
        Xw[rows], yw[rows] = xs_c, ys_c
        if len(rows) >= MIN_N and np.std(age[np.asarray(idx)]) >= MIN_AGE_SD:
            syy = ys_c @ ys_c
            b = (xs_c.T @ ys_c) / syy
            resid = ((xs_c - ys_c[:, None] * b) ** 2).sum(0) / (len(rows) - 2)
            slopes.append(b)
            ses.append(torch.sqrt(resid / syy))
    b_w = (Xw.T @ yw) / (yw @ yw)
    ss_full = ((Xw - yw[:, None] * b_w) ** 2).sum(0)
    out = {"study_share": ((ss_age - ss_full) / ss_tot).numpy(),
           "within_vs_pooled": (b_w / b_pool).numpy(),
           "n_slope_studies": np.full(X.shape[1], len(slopes))}
    if len(slopes) >= 3:
        B, SE = torch.stack(slopes), torch.stack(ses).clamp_min(1e-12)
        w = 1.0 / SE ** 2
        b_fe = (w * B).sum(0) / w.sum(0)
        Q = (w * (B - b_fe) ** 2).sum(0)
        df = len(slopes) - 1
        out["slope_i2"] = torch.clamp((Q - df) / Q.clamp_min(1e-12), min=0.0).numpy()
        out["sign_agree"] = (torch.sign(B) == torch.sign(b_w)).double().mean(0).numpy()
    else:
        out["slope_i2"] = out["sign_agree"] = np.full(X.shape[1], np.nan)
    return out


def unit_frame(X, cpg_names, samples, cohorts, donors, folds, icc, seed, fold, args) -> pd.DataFrame:
    """Scores and set labels of the screened CpGs for one unit (fitting rows only)."""
    age = samples["Age"].to_numpy(dtype=np.float64)
    f = folds[f"lso_s{seed}"].to_numpy()
    tr_all = np.flatnonzero(f != fold)                       # outer-training rows only
    hold = make_folds("lso", cohorts[tr_all], donors[tr_all], 6, seed=2000 + 1000 * seed + fold)
    va, fit = tr_all[hold == 0], tr_all[hold >= 2]           # as in enet_support_ac.run_unit
    # Same call as enet_support_ac (protocol "random" sets only the unused cross-fit parts).
    prep = prepare_fold(X, cpg_names, fit, va, {}, "random", cohorts, donors, age, seed, fold, args)
    S = np.flatnonzero(prep.enet_predict.coef_.numpy() != 0)
    r = abs_corr(prep.A_tr, prep.y_tr)
    T = np.sort(np.argsort(-r, kind="stable")[:len(S)])
    sc = study_scores(prep.A_tr, prep.y_tr, age[fit], cohorts[fit])
    d = pd.DataFrame({"seed": seed, "fold": fold, "cpg": prep.cpgs, "abs_r": r,
                      **{k: v for k, v in sc.items()},
                      "icc_zhang": icc["zhang"].reindex(prep.cpgs).to_numpy(),
                      "icc_sugden": icc["sugden"].reindex(prep.cpgs).to_numpy()})
    d["in_S"] = np.isin(np.arange(len(d)), S)
    d["in_T"] = np.isin(np.arange(len(d)), T)
    d["n_fit"], d["n_fit_studies"] = len(fit), len(set(cohorts[fit]))
    return d


def compare(d: pd.DataFrame) -> tuple[list, list]:
    """Group medians and conditional logistic coefficients for one unit's frame."""
    groups = {"S": d.in_S, "not_S": ~d.in_S, "T": d.in_T, "S_minus_T": d.in_S & ~d.in_T,
              "T_minus_S": d.in_T & ~d.in_S}
    key = {"seed": int(d.seed.iloc[0]), "fold": int(d.fold.iloc[0])}
    rows = [{**key, "group": g, "n": int(m.sum()), **{s: float(d.loc[m, s].median()) for s in SCORES}}
            for g, m in groups.items()]
    cond = []
    y = d.in_S.to_numpy()
    for s in SCORES:
        if s == "abs_r":
            continue
        ok = d[s].notna().to_numpy()
        Z = d.loc[ok, ["abs_r", s]].to_numpy()
        Z = (Z - Z.mean(0)) / Z.std(0)
        m = LogisticRegression(C=1e6, max_iter=1000).fit(Z, y[ok])
        cond.append({**key, "score": s, "n": int(ok.sum()), "coef_abs_r": float(m.coef_[0, 0]),
                     "coef_score": float(m.coef_[0, 1])})
    return rows, cond


def main() -> None:
    """Parse the arguments, score every unit, and write the outputs."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--k", type=int, default=2000)
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--out-tag", required=True)
    opts = ap.parse_args()

    out = RESULTS_DIR / f"cpg_robustness{opts.out_tag}"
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
    icc = {s: load_probe_reliability(cpg_names, source=s) for s in ("zhang", "sugden")}

    frames, groups, cond = [], [], []
    for seed in opts.seeds:
        for fold in opts.folds:
            t1 = time.time()
            d = unit_frame(X, cpg_names, samples, cohorts, donors, folds, icc, seed, fold, args)
            g, c = compare(d)
            frames.append(d)
            groups += g
            cond += c
            print(f"seed {seed} fold {fold}: |S| = {int(d.in_S.sum())}, {int(d.n_slope_studies.iloc[0])} of "
                  f"{int(d.n_fit_studies.iloc[0])} studies with a slope ({time.time() - t1:.0f}s)", flush=True)
            pd.DataFrame(groups).to_csv(out / "groups.csv", index=False)
            pd.DataFrame(cond).to_csv(out / "conditional.csv", index=False)

    pd.concat(frames, ignore_index=True).to_csv(out / "per_cpg.csv.gz", index=False)
    g, c = pd.DataFrame(groups), pd.DataFrame(cond)
    print(g.groupby("group", sort=False)[["n", *SCORES]].mean().round(3).to_string())
    print(c.groupby("score", sort=False).agg(coef_score_mean=("coef_score", "mean"),
                                             units_positive=("coef_score", lambda v: int((v > 0).sum())),
                                             coef_abs_r_mean=("coef_abs_r", "mean")).round(3).to_string())
    (out / "config.json").write_text(json.dumps(
        {**vars(opts), "device": str(opts.device), "command": " ".join([sys.executable, *sys.argv]),
         "commit": git_commit(), "min_n": MIN_N, "min_age_sd": MIN_AGE_SD,
         "runtime_min": round((time.time() - t0) / 60, 1),
         "rows": "fitting rows = cohort groups 2-5 of the outer-training rows; outer-test rows never loaded"},
        indent=2))
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
