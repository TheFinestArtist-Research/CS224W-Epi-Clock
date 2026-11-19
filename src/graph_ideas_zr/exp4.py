"""Exploratory: per-sample levers (more CpGs, nonlinearity, blends) and two graph versions of them.

Validation rows only. Per (seed, fold):
  enet_k2000 / enet_k5000 / ridge_k2000     linear clocks
  mlpS            P1 MLPClock on ElasticNet's non-zero CpGs (S), mean of 3 inits
  sgcS_real       the same MLP on 1-hop co-methylation-smoothed CpGs (x + mean_nbr x)/2, restricted
                  to S: a one-layer SGC + MLP (a simple GNN); graph from inner-train rows
  sgcS_rew        same with a degree-preserving rewired graph (control)
  blend_<m>       0.5 enet_k2000 + 0.5 <m> (transformed-age scale, fixed weight)
  psmooth_l<lam>  sample graph: each validation prediction mixed with the mean prediction of its
                  10 nearest samples in the same cohort, (1-lam) p_i + lam mean_nbr p
"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.linear_model import ElasticNetCV, RidgeCV

REPO = Path(sys.argv[1]); CACHE = Path(sys.argv[2]); OUT = Path(sys.argv[3])
sys.path.insert(0, str(REPO / "src"))
from config import ADULT_AGE
from data import horvath_inverse, horvath_transform
from graphs import CorrelationGraph, rewire_degree_preserving
from gnn_models import MLPClock
from splits import make_folds
exec(open(Path(__file__).with_name("common.py")).read())
torch.set_num_threads(8)


def smooth(A, ei):
    """(x + mean of graph neighbours) / 2 per sample; nodes without neighbours keep x."""
    A = torch.as_tensor(A, dtype=torch.float64)
    p = A.shape[1]
    deg = torch.bincount(ei[1], minlength=p).to(A.dtype)
    S = torch.zeros_like(A).index_add_(1, ei[1], A[:, ei[0]])
    M = torch.where(deg > 0, S / deg.clamp_min(1), A)
    return ((A + M) / 2).numpy()


def fit_mlp(Ftr, ytr, sel, Fva, rep, epochs=80, patience=15):
    """MLPClock, Adam lr 1e-3, wd 1e-4, batch 128; epoch chosen on the held-out inner cohorts `sel`."""
    torch.manual_seed(rep)
    mu, sd = Ftr[~sel].mean(0), Ftr[~sel].std(0) + 1e-8
    X = torch.tensor((Ftr - mu) / sd, dtype=torch.float32); Xv = torch.tensor((Fva - mu) / sd, dtype=torch.float32)
    ym, ys = ytr[~sel].mean(), ytr[~sel].std()
    Y = torch.tensor((ytr - ym) / ys, dtype=torch.float32)
    fit_idx = np.flatnonzero(~sel); sel_idx = torch.as_tensor(np.flatnonzero(sel))
    m = MLPClock(X.shape[1])
    opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)
    g = np.random.default_rng(rep)
    best, state, bad = np.inf, None, 0
    for ep in range(epochs):
        m.train()
        for b in np.array_split(g.permutation(fit_idx), max(1, len(fit_idx) // 128)):
            opt.zero_grad(); loss = ((m(X[b]) - Y[b]) ** 2).mean(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            v = (m(X[sel_idx]) - Y[sel_idx]).abs().mean().item()
        if v < best:
            best, state, bad = v, {k: t.clone() for k, t in m.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    m.load_state_dict(state); m.eval()
    with torch.no_grad():
        return m(Xv).numpy() * ys + ym


def knn_within(Z, groups, k=10):
    """Index array of the k nearest samples (cosine) inside each cohort; -1 padded."""
    nb = -np.ones((len(Z), k), int)
    for c in np.unique(groups):
        r = np.flatnonzero(groups == c)
        if len(r) < 2:
            continue
        Zn = Z[r] / np.linalg.norm(Z[r], axis=1, keepdims=True)
        S = Zn @ Zn.T; np.fill_diagonal(S, -np.inf)
        kk = min(k, len(r) - 1)
        nb[r, :kk] = r[np.argsort(-S, axis=1)[:, :kk]]
    return nb


rows = []
for f in sorted(CACHE.glob("s*_f*.npz")):
    seed, fold = int(f.stem[1]), int(f.stem[4])
    t0 = time.time()
    d = load(f)
    z = np.load(f)
    o5 = np.sort(np.argsort(-z["absr"], kind="stable")[:5000])
    y = horvath_transform(d["age_tr"], ADULT_AGE)
    sp = cv_splits(d, seed, fold)
    sel = np.zeros(len(y), bool); sel[sp[0][1]] = True
    P = {}
    en = ElasticNetCV(l1_ratio=0.5, n_alphas=20, cv=sp, max_iter=3000, tol=1e-3, n_jobs=8).fit(d["A_tr"], y)
    P["enet_k2000"] = en.predict(d["A_va"])
    A5tr, A5va = z["A_tr"][:, o5].astype(np.float64), z["A_va"][:, o5].astype(np.float64)
    P["enet_k5000"] = ElasticNetCV(l1_ratio=0.5, n_alphas=20, cv=sp, max_iter=3000, tol=1e-3,
                                   n_jobs=8).fit(A5tr, y).predict(A5va)
    P["ridge_k2000"] = RidgeCV(alphas=np.logspace(0, 5, 11), cv=sp).fit(d["A_tr"], y).predict(d["A_va"])
    S = np.flatnonzero(en.coef_ != 0)
    ei = CorrelationGraph(0.45, 10).fit(torch.as_tensor(d["A_tr"])).edge_index_
    eir = rewire_degree_preserving(ei, d["A_tr"].shape[1], seed=5000 + 1000 * seed + fold)
    feats = {"mlpS": (d["A_tr"][:, S], d["A_va"][:, S])}
    for nm, g in (("sgcS_real", ei), ("sgcS_rew", eir)):
        feats[nm] = (smooth(d["A_tr"], g)[:, S], smooth(d["A_va"], g)[:, S])
    for nm, (Ftr, Fva) in feats.items():
        P[nm] = np.mean([fit_mlp(Ftr, y, sel, Fva, rep) for rep in range(3)], axis=0)
    for nm in ["enet_k5000", "ridge_k2000", "mlpS", "sgcS_real", "sgcS_rew"]:
        P[f"blend_{nm}"] = 0.5 * P["enet_k2000"] + 0.5 * P[nm]
    # Sample-graph prediction smoothing (validation cohorts are their own graphs).
    mu = d["A_tr"].mean(0)
    _, _, Vt = np.linalg.svd(d["A_tr"] - mu, full_matrices=False)
    nb = knn_within((d["A_va"] - mu) @ Vt[:32].T, d["coh_va"])
    for lam in (0.25, 0.5):
        for base in ("enet_k2000", "blend_mlpS"):
            p = P[base]
            pn = np.array([p[r[r >= 0]].mean() if (r >= 0).any() else p[i] for i, r in enumerate(nb)])
            P[f"psmooth_l{lam}_{base}"] = (1 - lam) * p + lam * pn
    for nm, p in P.items():
        rows.append({"seed": seed, "fold": fold, "arm": nm, "n_support": len(S),
                     **metrics(horvath_inverse(p, ADULT_AGE), d["age_va"], d["coh_va"])})
    print(seed, fold, len(S), round(time.time() - t0), "s", flush=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
df = pd.DataFrame(rows)
print(df.groupby("arm")[["pooled", "cohort_mean", "offset_abs", "within_mae"]].mean().round(3))
