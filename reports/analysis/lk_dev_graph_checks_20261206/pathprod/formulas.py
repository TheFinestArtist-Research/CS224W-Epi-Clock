"""Exploratory, dev-only: formula candidates 1-4 from the review (Leonardo picked "as recommended").

Rows and model as in path_product.py: 15 units (3 split seeds x 5 ComputAgeBench LSO folds),
inner-train / validation rows inside the outer-training studies; outer test fold never read.
ElasticNetCVGPU l1_ratio 0.5, 20 alphas, tol 1e-3, max_iter 3000, cohort-grouped inner CV.
Base design: z-scores of the top 2000 CpGs (cache). Extra columns standardized on inner-train rows.

1 glob_*   per-sample disorder columns. u_AB = (z_A - rho z_B)^2 / (1 - rho^2) per undirected edge.
           none: [V, P] (V = mean z^2, P = mean 1[|z|>3]); real / rew: [V, P] + [En, L, En+, En-, Rel]
           (En = mean log(1+u), L = share u > 9, En+/- on positive/negative edges,
           Rel = log(median u + .05)). rho = inner-train corr of each pair (own rho on rewired).
2 logit_*  M = ln((x+.01)/(1-x+.01)), zM standardized. c_A = zM_A - sum_B w_AB s_AB zM_B,
           w = s^2 / row sum. self: + zM. c_real: + c (s = real rho of zM). c_rew: rewired partners,
           slopes = real rho shuffled. c_lvl: level-matched non-neighbors (closest mean M), slopes =
           A's own real rho permuted. self_c_real: + zM + c_real.
3 disc_*   e_AB = (zM_A - rho zM_B)/sqrt(1-rho^2) per directed edge (own rho), D_A = sum w min(e^2, 9),
           X_A = log(D_A+.05) - log(median_A' D_A' + .05). self: S_A with min(zM_A^2, 9).
           real / rew / lvl partners; real_glob: + X_real + item-1 real columns.
4 repair   counts only: ridge of z_A on its real partners (inner-train), e = z_A - hat,
           tau = k x 1.4826 x MAD(e on inner-train); share |e| > tau per validation cohort.
Imputed entries (|z| < 1e-6, mean-imputed) are skipped in u, e and D.
Usage: python formulas.py <repo> <cache> <out_prefix> [s0_f0,...]
Writes <out_prefix>.csv (fits), <out_prefix>_eta2.csv, <out_prefix>_repair.csv.
"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch

REPO = Path(sys.argv[1]); CACHE = Path(sys.argv[2]); OUT = sys.argv[3]
ONLY = set(sys.argv[4].split(",")) if len(sys.argv) > 4 else None
sys.path.insert(0, str(REPO / "src"))
from config import ADULT_AGE
from data import horvath_inverse, horvath_transform
from enet_gpu import ElasticNetCVGPU
from graphs import CorrelationGraph, rewire_degree_preserving
from splits import make_folds

DEV = "cuda"
F = torch.float32


def cv_splits(d, seed, fold, n=5):
    inner = make_folds("lso", d["coh_tr"], d["don_tr"], n, seed=3000 + 1000 * seed + fold)
    return [(np.flatnonzero(inner != k), np.flatnonzero(inner == k)) for k in range(n)]


def metrics(pred, age, coh):
    e = pred - age
    df = pd.DataFrame({"e": e, "c": coh})
    return {"pooled": float(np.mean(np.abs(e))),
            "cohort_mean": float(df.groupby("c")["e"].apply(lambda v: np.mean(np.abs(v))).mean())}


def standardize(tr, va):
    m, s = tr.mean(0), tr.std(0)
    s = np.where(s > 1e-8, s, 1.0)
    return (tr - m) / s, (va - m) / s


def shuffled_vals(ei_ctrl, ei_real, v_real, p, seed):
    """Give each undirected control edge a value of a real undirected edge, shuffled (symmetric)."""
    und_c = ei_ctrl[:, ei_ctrl[0] < ei_ctrl[1]]
    v_und = v_real[ei_real[0] < ei_real[1]]
    rng = np.random.default_rng(seed)
    vals = rng.permutation(v_und) if len(v_und) == und_c.shape[1] else rng.choice(v_und, und_c.shape[1])
    W = np.zeros((p, p))
    W[und_c[0], und_c[1]] = vals
    W[und_c[1], und_c[0]] = vals
    return W[ei_ctrl[0], ei_ctrl[1]]


def eta2(X, g):
    """Between-cohort share of variance, per column (inner-train rows)."""
    X = X - X.mean(0)
    codes, uniq = pd.factorize(g)
    O = (codes[None, :] == np.arange(len(uniq))[:, None]).astype(np.float64)
    n_g = O.sum(1)
    means = (O @ X) / n_g[:, None]
    ssb = (n_g[:, None] * means ** 2).sum(0)
    return ssb / np.maximum((X ** 2).sum(0), 1e-12)


def pair_rho(Ztr, a, b):
    return np.clip((Ztr[:, a] * Ztr[:, b]).mean(0), -0.999, 0.999)


def level_matched(ei, meanM, p, seed, min_win=50):
    """Directed edges: for each A, deg(A) non-neighbors closest to A in inner-train mean M.
    Returns (src, dst, perm) where perm maps each new edge to one of A's real edges (shuffled)."""
    rng = np.random.default_rng(seed)
    order = np.argsort(meanM, kind="stable")
    pos = np.empty(p, int); pos[order] = np.arange(p)
    nbrs = [set() for _ in range(p)]
    eid = [[] for _ in range(p)]
    for k, (a, b) in enumerate(ei.T):
        nbrs[a].add(b); eid[a].append(k)
    src, dst, perm = [], [], []
    for A in range(p):
        deg = len(eid[A])
        if deg == 0:
            continue
        h = max(min_win, 3 * deg) // 2
        while True:
            win = order[max(0, pos[A] - h): pos[A] + h + 1]
            cand = [c for c in win if c != A and c not in nbrs[A]]
            if len(cand) >= deg or h > p:
                break
            h *= 2
        pick = rng.choice(cand, deg, replace=False)
        src += [A] * deg; dst += list(pick); perm += list(rng.permutation(eid[A]))
    return np.array(src), np.array(dst), np.array(perm)


def row_norm_w(src, s, p):
    """w_k = s_k^2 / sum over edges with the same source of s^2."""
    tot = np.bincount(src, weights=s ** 2, minlength=p)
    return s ** 2 / np.maximum(tot[src], 1e-12)


def contrast(zM, src, dst, slope, w, p):
    K = np.zeros((p, p))
    np.add.at(K, (src, dst), w * slope)
    return zM - zM @ K.T


def glob_cols(Z, mask, a, b, rho, chunk=4000):
    """Per-sample [En, L, En+, En-, Rel] on undirected edges (a, b) with slopes rho (torch, GPU)."""
    Zt = torch.as_tensor(Z, dtype=F, device=DEV); Mt = torch.as_tensor(mask, device=DEV)
    n = Z.shape[0]
    U = torch.empty(n, len(a), dtype=F, device=DEV)
    for s in range(0, len(a), chunk):
        aa = torch.as_tensor(a[s:s + chunk], device=DEV); bb = torch.as_tensor(b[s:s + chunk], device=DEV)
        rr = torch.as_tensor(rho[s:s + chunk], dtype=F, device=DEV)
        u = (Zt[:, aa] - rr * Zt[:, bb]) ** 2 / (1 - rr ** 2)
        u[Mt[:, aa] | Mt[:, bb]] = float("nan")
        U[:, s:s + chunk] = u
    ok = ~torch.isnan(U)
    cnt = ok.sum(1).clamp(min=1)
    lu = torch.where(ok, torch.log1p(U), torch.zeros_like(U))
    En = lu.sum(1) / cnt
    L = torch.where(ok, (U > 9).to(F), torch.zeros_like(U)).sum(1) / cnt
    pos = torch.as_tensor(rho > 0, device=DEV)
    def part(m):
        if int(m.sum()) == 0:
            return torch.zeros(n, device=DEV)
        return lu[:, m].sum(1) / ok[:, m].sum(1).clamp(min=1)
    Rel = torch.log(torch.nanmedian(U, dim=1).values + 0.05)
    out = torch.stack([En, L, part(pos), part(~pos), Rel], 1).cpu().numpy().astype(np.float64)
    del U, lu, ok
    torch.cuda.empty_cache()
    return out


def disc_X(zM, mask, src, dst, rho, w, chunk=8000):
    """Per-CpG log-normalized squared partner discordance (torch, GPU)."""
    Zt = torch.as_tensor(zM, dtype=F, device=DEV); Mt = torch.as_tensor(mask, device=DEV)
    n, p = zM.shape
    D = torch.zeros(n, p, dtype=F, device=DEV)
    for s in range(0, len(src), chunk):
        aa = torch.as_tensor(src[s:s + chunk], device=DEV); bb = torch.as_tensor(dst[s:s + chunk], device=DEV)
        rr = torch.as_tensor(rho[s:s + chunk], dtype=F, device=DEV)
        ww = torch.as_tensor(w[s:s + chunk], dtype=F, device=DEV)
        e2 = ((Zt[:, aa] - rr * Zt[:, bb]) ** 2 / (1 - rr ** 2)).clamp(max=9.0)
        e2[Mt[:, aa] | Mt[:, bb]] = 0.0
        D.index_add_(1, aa, e2 * ww)
    X = torch.log(D + 0.05) - torch.log(D.median(1, keepdim=True).values + 0.05)
    out = X.cpu().numpy().astype(np.float64)
    del D, X
    torch.cuda.empty_cache()
    return out


def self_S(zM, mask):
    s = np.minimum(np.where(mask, 0.0, zM) ** 2, 9.0)
    return np.log(s + 0.05) - np.log(np.median(s, 1, keepdims=True) + 0.05)


rows, etas, reps = [], [], []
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
    Rtr = np.clip(Ztr * d["scale"] + d["center"], 0.0, 1.0)
    Rva = np.clip(Zva * d["scale"] + d["center"], 0.0, 1.0)
    p = Ztr.shape[1]
    y = horvath_transform(d["age_tr"], ADULT_AGE)
    sp = cv_splits(d, seed, fold)
    cg = CorrelationGraph(0.45, 10).fit(torch.as_tensor(Ztr))
    ei = cg.edge_index_.cpu().numpy()
    ei_rew = rewire_degree_preserving(cg.edge_index_.cpu(), p, seed=5000 + 1000 * seed + fold).cpu().numpy()
    tag = f"s{seed}_f{fold}"

    def fit_arm(arm, Xtr, Xva):
        t1 = time.time()
        en = ElasticNetCVGPU(l1_ratio=0.5, n_alphas=20, cv=sp, tol=1e-3, max_iter=3000,
                             device=DEV).fit(Xtr, y)
        pred = Xva.astype(np.float64) @ en.coef_ + en.intercept_
        nz = en.coef_ != 0
        rows.append({"seed": seed, "fold": fold, "arm": arm, "n_feat": Xtr.shape[1],
                     "n_nonzero": int(nz.sum()), "n_nonzero_extra": int(nz[p:].sum()),
                     "alpha": en.alpha_, "not_conv": en.n_not_converged_,
                     "sec": round(time.time() - t1, 1),
                     **metrics(horvath_inverse(pred, ADULT_AGE), d["age_va"], d["coh_va"])})
        print(f"  {arm}: {rows[-1]['pooled']:.3f} pooled, {rows[-1]['cohort_mean']:.3f} cm, "
              f"{rows[-1]['n_feat']} feat, {rows[-1]['n_nonzero_extra']} extra nz, {rows[-1]['sec']} s",
              flush=True)
        torch.cuda.empty_cache()

    def note_eta(name, Xtr):
        e = eta2(Xtr, d["coh_tr"])
        etas.append({"seed": seed, "fold": fold, "set": name, "mean": float(e.mean()),
                     "median": float(np.median(e)), "max": float(e.max())})

    f32 = lambda *m: np.hstack(m).astype(np.float32)
    fit_arm("enet", Ztr.astype(np.float32), Zva.astype(np.float32))
    note_eta("z_beta", Ztr)

    # ---- item 1: per-sample disorder columns
    VP = lambda Z: np.stack([(Z ** 2).mean(1), (np.abs(Z) > 3).mean(1)], 1)
    vp_tr, vp_va = VP(Ztr), VP(Zva)
    G = {}
    for g, e in (("real", ei), ("rew", ei_rew)):
        und = e[:, e[0] < e[1]]
        rho = pair_rho(Ztr, und[0], und[1])
        G[g] = (glob_cols(Ztr, mtr, und[0], und[1], rho), glob_cols(Zva, mva, und[0], und[1], rho))
        if g == "real":
            print(f"  real graph: {und.shape[1]} undirected edges, {(rho < 0).sum()} negative", flush=True)
    names = ["V", "P", "En", "L", "En+", "En-", "Rel"]
    for g in G:
        e = eta2(np.hstack([vp_tr, G[g][0]]), d["coh_tr"])
        for nm, v in zip(names, e):
            etas.append({"seed": seed, "fold": fold, "set": f"glob_{g}:{nm}", "mean": float(v),
                         "median": float(v), "max": float(v)})
    a_tr, a_va = standardize(vp_tr, vp_va)
    fit_arm("glob_none", f32(Ztr, a_tr), f32(Zva, a_va))
    for g in G:
        a_tr, a_va = standardize(np.hstack([vp_tr, G[g][0]]), np.hstack([vp_va, G[g][1]]))
        fit_arm(f"glob_{g}", f32(Ztr, a_tr), f32(Zva, a_va))
    glob_real_tr, glob_real_va = standardize(np.hstack([vp_tr, G["real"][0]]), np.hstack([vp_va, G["real"][1]]))

    # ---- items 2 and 3: log-odds scale
    Mtr = np.log((Rtr + .01) / (1 - Rtr + .01)); Mva = np.log((Rva + .01) / (1 - Rva + .01))
    zMtr, zMva = standardize(Mtr, Mva)
    meanM = Mtr.mean(0)
    rhoM_real = pair_rho(zMtr, ei[0], ei[1])
    # partners: real, rewired, level-matched (directed edges)
    s_rew = shuffled_vals(ei_rew, ei, rhoM_real, p, seed=7000 + 1000 * seed + fold)
    l_src, l_dst, l_perm = level_matched(ei, meanM, p, seed=8000 + 1000 * seed + fold)
    s_lvl = rhoM_real[l_perm]
    P = {"real": (ei[0], ei[1]), "rew": (ei_rew[0], ei_rew[1]), "lvl": (l_src, l_dst)}

    # item 2 (slopes: real rho, shuffled for controls)
    slopes = {"real": rhoM_real, "rew": s_rew, "lvl": s_lvl}
    C = {}
    for g, (sa, sb) in P.items():
        w = row_norm_w(sa, slopes[g], p)
        C[g] = standardize(contrast(zMtr, sa, sb, slopes[g], w, p), contrast(zMva, sa, sb, slopes[g], w, p))
        note_eta(f"logit_c_{g}", C[g][0])
    note_eta("zM", zMtr)
    fit_arm("logit_self", f32(Ztr, zMtr), f32(Zva, zMva))
    for g in P:
        fit_arm(f"logit_c_{g}", f32(Ztr, C[g][0]), f32(Zva, C[g][1]))
    fit_arm("logit_self_c_real", f32(Ztr, zMtr, C["real"][0]), f32(Zva, zMva, C["real"][1]))
    del C

    # item 3 (own rho of each pair, calibrated residuals)
    X = {}
    for g, (sa, sb) in P.items():
        rho = pair_rho(zMtr, sa, sb)
        w = row_norm_w(sa, rho, p)
        X[g] = standardize(disc_X(zMtr, mtr, sa, sb, rho, w), disc_X(zMva, mva, sa, sb, rho, w))
        note_eta(f"disc_{g}", X[g][0])
        if g != "real":
            print(f"  {g} partners: mean |rho| {np.abs(rho).mean():.3f}", flush=True)
    print(f"  real partners: mean |rho| {np.abs(rhoM_real).mean():.3f} (zM scale)", flush=True)
    X["self"] = standardize(self_S(zMtr, mtr), self_S(zMva, mva))
    note_eta("disc_self", X["self"][0])
    for g in ("real", "rew", "self", "lvl"):
        fit_arm(f"disc_{g}", f32(Ztr, X[g][0]), f32(Zva, X[g][1]))
    fit_arm("disc_real_glob", f32(Ztr, X["real"][0], glob_real_tr), f32(Zva, X["real"][1], glob_real_va))
    del X

    # ---- item 4: repair counts only (real graph), no fits
    Cz = Ztr.T @ Ztr / len(Ztr)
    nb = [[] for _ in range(p)]
    for a, b in ei.T:
        nb[a].append(b)
    E_tr, E_va = np.zeros_like(Ztr), np.zeros_like(Zva)
    for A in range(p):
        if not nb[A]:
            E_tr[:, A], E_va[:, A] = Ztr[:, A], Zva[:, A]
            continue
        N = np.array(nb[A])
        coef = np.linalg.solve(Cz[np.ix_(N, N)] + 0.01 * np.eye(len(N)), Cz[N, A])
        E_tr[:, A] = Ztr[:, A] - Ztr[:, N] @ coef
        E_va[:, A] = Zva[:, A] - Zva[:, N] @ coef
    mad = 1.4826 * np.median(np.abs(E_tr - np.median(E_tr, 0)), 0)
    mad_self = 1.4826 * np.median(np.abs(Ztr - np.median(Ztr, 0)), 0)
    mad, mad_self = np.where(mad > 1e-8, mad, np.inf), np.where(mad_self > 1e-8, mad_self, np.inf)
    for c in np.unique(d["coh_va"]):
        r = d["coh_va"] == c
        rec = {"seed": seed, "fold": fold, "cohort": c, "n": int(r.sum()),
               "imputed": float(mva[r].mean())}
        for k in (2.0, 2.5, 3.0):
            rec[f"graph_k{k}"] = float((np.abs(E_va[r]) > k * mad).mean())
            rec[f"self_k{k}"] = float((np.abs(Zva[r] - np.median(Ztr, 0)) > k * mad_self).mean())
        reps.append(rec)
    rec = {"seed": seed, "fold": fold, "cohort": "_inner_train", "n": len(Ztr), "imputed": float(mtr.mean())}
    for k in (2.0, 2.5, 3.0):
        rec[f"graph_k{k}"] = float((np.abs(E_tr) > k * mad).mean())
        rec[f"self_k{k}"] = float((np.abs(Ztr - np.median(Ztr, 0)) > k * mad_self).mean())
    reps.append(rec)
    del E_tr, E_va

    print(tag, "done", round(time.time() - t0), "s", flush=True)
    pd.DataFrame(rows).to_csv(OUT + ".csv", index=False)
    pd.DataFrame(etas).to_csv(OUT + "_eta2.csv", index=False)
    pd.DataFrame(reps).to_csv(OUT + "_repair.csv", index=False)

df = pd.DataFrame(rows)
print(df.groupby("arm", sort=False)[["pooled", "cohort_mean", "n_nonzero_extra", "sec"]].mean().round(3))
