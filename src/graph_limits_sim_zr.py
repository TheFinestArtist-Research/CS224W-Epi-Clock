"""Synthetic check of the propositions in ``reports/theory_zr/graph_limits_zr.md`` (no real data).

Model (one cohort c, sample i):  x_i = beta * t_i + delta_c + eps_i,  t_i = m_c + u_i, with
m_c ~ N(0, tau^2), u_i ~ N(0, s^2), delta_c ~ N(0, Sigma_d), eps_i ~ N(0, Sigma_e). Sigma_e has
blocks of co-methylated CpGs, so a correlation graph exists. ``--sb`` sets the SD of the part of
the study offset that lies along beta (it shifts the clock like an age shift).

Leave-cohort-out: models are fitted on ``--train-cohorts`` cohorts and scored (MSE in t units) on
``--test-cohorts`` new cohorts. Printed:

* the Bayes bound for any per-sample predictor, V1 (Proposition 1), and the Bayes linear predictor
  f*(x) = V1 beta' Sigma^{-1} x, scored on the test cohorts (it should land near V1);
* the cohort-context bound for very large cohorts, V_inf (Proposition 3);
* fitted per-sample models: ridge, ElasticNet, an MLP, and an SGC+MLP (one mean-aggregation step
  on the training-correlation graph, then the MLP) with the real graph and with a relabelled graph
  (same degrees, wrong CpGs);
* a fitted cohort-context model: ridge on cohort means for the cohort level plus ridge on
  cohort-centred values for the deviation.

Run from the repo root (a few minutes on a laptop CPU)::

    python src/graph_limits_sim_zr.py --sb 0 0.5 1.0
"""

from __future__ import annotations

import argparse

import numpy as np
from sklearn.linear_model import ElasticNetCV, RidgeCV
from sklearn.neural_network import MLPRegressor


def make_model(p: int, sb: float, rng: np.random.Generator) -> dict:
    """Parameters of the linear-Gaussian batch model (beta, covariances, Cholesky factors)."""
    beta = np.zeros(p)
    beta[:40] = rng.normal(0, 0.3, 40)                  # 40 age CpGs out of p
    sig_e = np.kron(np.eye(p // 10), np.ones((10, 10))) * 0.5 + np.eye(p) * 0.5  # blocks of 10
    L = rng.normal(0, 0.35, (p, 5))                     # rank-5 study offsets ...
    sig_d = L @ L.T + 0.02 * np.eye(p) + sb ** 2 * np.outer(beta, beta)  # ... plus a part along beta
    return {"beta": beta, "sig_e": sig_e, "sig_d": sig_d,
            "ce": np.linalg.cholesky(sig_e), "cd": np.linalg.cholesky(sig_d)}


def sample(mod: dict, cohorts: int, n_c: int, tau: float, s: float, rng: np.random.Generator):
    """Draw ``cohorts`` cohorts of ``n_c`` samples. Returns X, t and the cohort label per row."""
    p = len(mod["beta"])
    X, t, g = [], [], []
    for c in range(cohorts):
        tt = rng.normal(0, tau) + rng.normal(0, s, n_c)  # m_c + u_i
        delta = mod["cd"] @ rng.normal(size=p)          # one offset for the whole cohort
        X.append(np.outer(tt, mod["beta"]) + delta + rng.normal(size=(n_c, p)) @ mod["ce"].T)
        t.append(tt)
        g += [c] * n_c
    return np.vstack(X), np.concatenate(t), np.array(g)


def bounds(mod: dict, tau: float, s: float) -> tuple[float, float, np.ndarray]:
    """V1 (per sample), V_inf (cohort context, n_c -> infinity) and the Bayes linear weights."""
    b, sig = mod["beta"], mod["sig_d"] + mod["sig_e"]
    v1 = 1 / (1 / (tau ** 2 + s ** 2) + b @ np.linalg.solve(sig, b))
    w_star = v1 * np.linalg.solve(sig, b)               # f*(x) = w*' x  (mu = 0, m0 = 0)
    v_m = 1 / (1 / tau ** 2 + b @ np.linalg.solve(mod["sig_d"], b))   # cohort mean from xbar_c
    v_u = 1 / (1 / s ** 2 + b @ np.linalg.solve(mod["sig_e"], b))     # deviation from x_i - xbar_c
    return float(v1), float(v_m + v_u), w_star


def smooth(X: np.ndarray, A: np.ndarray) -> np.ndarray:
    """One SGC-style step: (x + mean of graph neighbours) / 2; isolated nodes keep x."""
    deg = A.sum(1)[None, :]
    M = np.where(deg > 0, (X @ A.T) / np.maximum(deg, 1), X)
    return (X + M) / 2


def centre(X: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Subtract each cohort's column means."""
    out = X.copy()
    for c in np.unique(g):
        out[g == c] -= X[g == c].mean(0)
    return out


def run(sb: float, args) -> dict:
    """All bounds and fitted models for one value of ``sb``. Returns {name: test MSE}."""
    rng = np.random.default_rng(args.seed)
    mod = make_model(args.p, sb, rng)
    Xtr, ttr, gtr = sample(mod, args.train_cohorts, args.n_c, args.tau, args.s, rng)
    Xte, tte, gte = sample(mod, args.test_cohorts, args.n_c, args.tau, args.s, rng)
    v1, v_inf, w_star = bounds(mod, args.tau, args.s)
    mse = lambda pred: float(np.mean((pred - tte) ** 2))   # noqa: E731
    res = {"bound V1 (any per-sample model)": v1, "Bayes linear f* (true parameters)": mse(Xte @ w_star),
           "bound V_inf (cohort context, large n_c)": v_inf}
    cv = [(np.flatnonzero(gtr % 5 != k), np.flatnonzero(gtr % 5 == k)) for k in range(5)]  # cohort-grouped
    alphas = np.logspace(-2, 4, 25)
    res["ridge"] = mse(RidgeCV(alphas=alphas, cv=cv).fit(Xtr, ttr).predict(Xte))
    res["elasticnet"] = mse(ElasticNetCV(l1_ratio=0.5, cv=cv, n_jobs=4).fit(Xtr, ttr).predict(Xte))
    # Correlation graph on training rows; the relabelled copy keeps every degree.
    R = np.corrcoef(Xtr.T)
    np.fill_diagonal(R, 0)
    A = (np.abs(R) >= 0.3).astype(float)
    perm = rng.permutation(args.p)
    A_rel = A[perm][:, perm]
    for name, F_tr, F_te in (("mlp", Xtr, Xte), ("sgc+mlp, real graph", smooth(Xtr, A), smooth(Xte, A)),
                             ("sgc+mlp, relabelled graph", smooth(Xtr, A_rel), smooth(Xte, A_rel))):
        preds = [MLPRegressor(hidden_layer_sizes=(64,), alpha=1e-1, max_iter=400, early_stopping=True,
                              random_state=r).fit(F_tr, ttr).predict(F_te) for r in range(3)]
        res[name] = mse(np.mean(preds, 0))
    # Cohort context: cohort level from cohort means (one row per training cohort) + deviations.
    dev = RidgeCV(alphas=alphas, cv=cv).fit(centre(Xtr, gtr), centre(ttr[:, None], gtr)[:, 0])
    M_tr = np.array([Xtr[gtr == c].mean(0) for c in np.unique(gtr)])
    m_tr = np.array([ttr[gtr == c].mean() for c in np.unique(gtr)])
    lev = RidgeCV(alphas=alphas).fit(M_tr, m_tr)
    M_te = np.array([Xte[gte == c].mean(0) for c in np.unique(gte)])
    res["cohort context (fitted, linear)"] = mse(lev.predict(M_te)[gte] + centre(Xte, gte) @ dev.coef_)
    return res


def build_parser() -> argparse.ArgumentParser:
    """Command-line arguments (defaults: 40 training cohorts, as in one ComputAgeBench LSO fold)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sb", type=float, nargs="+", default=[0.0, 0.5, 1.0])
    ap.add_argument("--p", type=int, default=200)
    ap.add_argument("--n-c", type=int, default=60, help="samples per cohort")
    ap.add_argument("--train-cohorts", type=int, default=40)
    ap.add_argument("--test-cohorts", type=int, default=400)
    ap.add_argument("--tau", type=float, default=1.0, help="SD of cohort mean age (t units)")
    ap.add_argument("--s", type=float, default=1.0, help="SD of age inside a cohort (t units)")
    ap.add_argument("--seed", type=int, default=0)
    return ap


def main() -> None:
    """Print one table per value of --sb."""
    args = build_parser().parse_args()
    for sb in args.sb:
        print(f"\nsb = {sb}  (test MSE, t units)")
        for name, v in run(sb, args).items():
            print(f"  {name:42s} {v:.3f}")


if __name__ == "__main__":
    main()
