"""Exploratory, dev-only, item 4: graph repair of off-partner values (fits).

Same 15 dev units, rows, inner CV and ElasticNetCVGPU settings as formulas.py.
For each CpG A: hat_A from a ridge of z_A on its partners (inner-train, lambda 0.01),
e = z_A - hat_A, tau_A = k x 1.4826 x MAD(e on inner-train rows).
Repaired A* = hat_A + clip(e, -tau, tau); mean-imputed entries (|z| < 1e-6) -> hat_A.
A* is re-standardized on inner-train rows and REPLACES z (same 2000 columns).
Arms: enet; rep_real_k{2,2.5,3}; rep_rew_k2.5 (rewired partners); rep_dense_k2.5 (hat from all
other 1999 CpGs, ridge lambda 0.1); rep_self_k2.5 (winsorize z at median +- tau, no partners);
rep_real_delta (z plus the column A* - A, k 2.5, appended).
Usage: python repair.py <repo> <cache> <out.csv> [s0_f0,...]
"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch

REPO = Path(sys.argv[1]); CACHE = Path(sys.argv[2]); OUT = Path(sys.argv[3])
ONLY = set(sys.argv[4].split(",")) if len(sys.argv) > 4 else None
sys.path.insert(0, str(REPO / "src"))
from config import ADULT_AGE
from data import horvath_inverse, horvath_transform
from enet_gpu import ElasticNetCVGPU
from graphs import CorrelationGraph, rewire_degree_preserving
from splits import make_folds


def metrics(pred, age, coh):
    e = pred - age
    df = pd.DataFrame({"e": e, "c": coh})
    return {"pooled": float(np.mean(np.abs(e))),
            "cohort_mean": float(df.groupby("c")["e"].apply(lambda v: np.mean(np.abs(v))).mean())}


def standardize(tr, va):
    m, s = tr.mean(0), tr.std(0)
    s = np.where(s > 1e-8, s, 1.0)
    return (tr - m) / s, (va - m) / s


def partner_hat(Ztr, Zva, ei, p, lam=0.01):
    C = Ztr.T @ Ztr / len(Ztr)
    nb = [[] for _ in range(p)]
    for a, b in ei.T:
        nb[a].append(b)
    Htr, Hva = np.zeros_like(Ztr), np.zeros_like(Zva)
    for A in range(p):
        if nb[A]:
            N = np.array(nb[A])
            coef = np.linalg.solve(C[np.ix_(N, N)] + lam * np.eye(len(N)), C[N, A])
            Htr[:, A], Hva[:, A] = Ztr[:, N] @ coef, Zva[:, N] @ coef
    return Htr, Hva


def dense_hat(Ztr, Zva, lam=0.1):
    """Ridge prediction of each column from all other columns (inverse-covariance trick)."""
    C = Ztr.T @ Ztr / len(Ztr)
    P = np.linalg.inv(C + lam * np.eye(len(C)))
    dP = np.diag(P)
    return Ztr - (Ztr @ P) / dP, Zva - (Zva @ P) / dP


def repaired(Ztr, Zva, Htr, Hva, mtr, mva, k):
    Etr, Eva = Ztr - Htr, Zva - Hva
    tau = k * 1.4826 * np.median(np.abs(Etr - np.median(Etr, 0)), 0)
    tau = np.where(tau > 1e-8, tau, np.inf)
    Atr = np.where(mtr, Htr, Htr + np.clip(Etr, -tau, tau))
    Ava = np.where(mva, Hva, Hva + np.clip(Eva, -tau, tau))
    return Atr, Ava, float((np.abs(Eva) > tau).mean())


rows = []
files = sorted(CACHE.glob("s*_f*.npz"))
if ONLY:
    files = [f for f in files if f.stem in ONLY]
for f in files:
    seed, fold = int(f.stem[1]), int(f.stem[4])
    t0 = time.time()
    z = np.load(f, allow_pickle=True)
    d = {k: z[k] for k in z.files}
    Ztr, Zva = d["A_tr"].astype(np.float64), d["A_va"].astype(np.float64)
    mtr, mva = np.abs(Ztr) < 1e-6, np.abs(Zva) < 1e-6
    p = Ztr.shape[1]
    y = horvath_transform(d["age_tr"], ADULT_AGE)
    inner = make_folds("lso", d["coh_tr"], d["don_tr"], 5, seed=3000 + 1000 * seed + fold)
    sp = [(np.flatnonzero(inner != k), np.flatnonzero(inner == k)) for k in range(5)]
    cg = CorrelationGraph(0.45, 10).fit(torch.as_tensor(Ztr))
    ei = cg.edge_index_.cpu().numpy()
    ei_rew = rewire_degree_preserving(cg.edge_index_.cpu(), p, seed=5000 + 1000 * seed + fold).cpu().numpy()

    def fit_arm(arm, Xtr, Xva, changed=np.nan):
        t1 = time.time()
        en = ElasticNetCVGPU(l1_ratio=0.5, n_alphas=20, cv=sp, tol=1e-3, max_iter=3000,
                             device="cuda").fit(Xtr.astype(np.float32), y)
        pred = Xva.astype(np.float64) @ en.coef_ + en.intercept_
        rows.append({"seed": seed, "fold": fold, "arm": arm, "n_feat": Xtr.shape[1],
                     "n_nonzero": int((en.coef_ != 0).sum()), "changed_va": changed,
                     "alpha": en.alpha_, "not_conv": en.n_not_converged_,
                     "sec": round(time.time() - t1, 1),
                     **metrics(horvath_inverse(pred, ADULT_AGE), d["age_va"], d["coh_va"])})
        print(f"  {arm}: {rows[-1]['pooled']:.3f} pooled, {rows[-1]['cohort_mean']:.3f} cm, "
              f"changed {changed:.3f}, {rows[-1]['sec']} s", flush=True)
        torch.cuda.empty_cache()

    fit_arm("enet", Ztr, Zva)
    H = {"real": partner_hat(Ztr, Zva, ei, p), "rew": partner_hat(Ztr, Zva, ei_rew, p),
         "dense": dense_hat(Ztr, Zva)}
    for k in (2.0, 2.5, 3.0):
        Atr, Ava, ch = repaired(Ztr, Zva, *H["real"], mtr, mva, k)
        fit_arm(f"rep_real_k{k}", *standardize(Atr, Ava), changed=ch)
        if k == 2.5:
            Dtr, Dva = standardize(Atr - Ztr, Ava - Zva)
            fit_arm("rep_real_delta", np.hstack([Ztr, Dtr]), np.hstack([Zva, Dva]), changed=ch)
    for g in ("rew", "dense"):
        Atr, Ava, ch = repaired(Ztr, Zva, *H[g], mtr, mva, 2.5)
        fit_arm(f"rep_{g}_k2.5", *standardize(Atr, Ava), changed=ch)
    med = np.median(Ztr, 0)
    Mtr, Mva = np.broadcast_to(med, Ztr.shape), np.broadcast_to(med, Zva.shape)
    Atr, Ava, ch = repaired(Ztr, Zva, Mtr, Mva, np.zeros_like(mtr), np.zeros_like(mva), 2.5)
    fit_arm("rep_self_k2.5", *standardize(Atr, Ava), changed=ch)
    print(f"s{seed}_f{fold} done", round(time.time() - t0), "s", flush=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)

print(pd.DataFrame(rows).groupby("arm", sort=False)[["pooled", "cohort_mean", "changed_va"]].mean().round(3))
