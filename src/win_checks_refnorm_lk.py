"""Check C4 step 2: can reference CpGs remove a cohort offset before ElasticNet? (exploratory)

The check and its stop rule are in ``reports/plan/gnn_win_ideas.md`` section 8 (idea W4, the
reference-anchor offset graph); the details were fixed in ``log/2026-11-14_lk_gnn_win_checks.md``
before this script ran. Inner rows only: the 15 units of ``win_checks_fit_lk.py`` at rotation 0
(validation group 0, scoring group 1, fitting groups 2-5 of the outer-training rows). No
outer-test row enters a fit, a statistic or a score. (The matrix is held in RAM as a whole, so
the rows are in memory; they are never selected.)

Stage 2 is the native ElasticNet in every arm (2,000 CpGs screened on raw values, alpha by
validation MSE). Only its inputs change. Stage 1 predicts, for every clock CpG, the part of its
value that the same sample's reference CpGs explain, and subtracts it:

  references   5,000 CpGs drawn at random from the CpGs with no age relation on the fitting rows
               (outside the 20,000 largest |r| with age; within-cohort |r| <= 0.05; between-cohort
               |r| <= 0.30; at most 10% missing)
  target       clock CpG deviation from its fitting mean, minus its pooled age trend
  correction   ridge prediction of the target from reference features of the same sample;
               leave-cohort-out on the fitting rows, fitted on all fitting rows for the others

Arms: ``raw`` (no correction), ``pc2`` and ``pc5`` (principal components of the references),
``strata10`` (mean reference deviation in 10 strata of mean level), ``dense`` (all references),
``near20`` (per clock CpG, the 20 references nearest in mean level: the local arm), ``rand20``
(20 random references: its rewired control) and ``qnorm`` (the pilot's per-sample quantile
normalization, a comparison arm).

Outputs in results/win_checks<tag>/: ``pred_s<seed>_f<fold>.csv.gz`` and ``info_s<seed>_f<fold>.csv``
per unit, and with all units ``c4_step2.csv``, ``c4_step2_units.csv`` and ``readings.json``.
A unit whose files exist is skipped.

Run from the repo root::

    python src/win_checks_refnorm_lk.py --out-tag _lk_refnorm
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from baseline_elasticnet import prepare_design
from build_common_cpgs import load_common_matrix
from config import ADULT_AGE, RESULTS_DIR, default_device
from data import donor_ids, horvath_inverse, study_groups
from sample_quantiles import load_sample_quantiles
from splits import make_folds
from train_gnn import build_parser, fit_enet, prepare_fold
from win_checks_fit_lk import SCORE_GROUP, cohort_parts, git_commit
from win_checks_saved_lk import cohort_mae

N_REF, K_LOCAL, AGE_TOP, R_WITHIN, R_BETWEEN, MAX_MISSING = 5000, 20, 20000, 0.05, 0.30, 0.10
LAMBDAS = (1e-3, 1e-2, 1e-1, 1.0, 10.0)            # ridge strength, times the mean feature variance
REF_ARMS = ("pc2", "pc5", "strata10", "dense", "near20", "rand20")
GLOBAL_ARMS = ("pc2", "pc5", "strata10", "dense")
ARMS = ("raw",) + REF_ARMS + ("qnorm",)
STOP_GAIN, GRAPH_GAIN = 0.15, 0.10


def cohort_stats(X, rows, y, cohorts, device, block: int = 512) -> dict:
    """Per-CpG statistics on ``rows`` over observed values: missing share, mean and three age relations.

    ``r_all`` is the pooled correlation with ``y``; ``r_within`` uses values and ages centred by
    cohort; ``r_between`` relates the cohort means to the cohort mean ages, weighted by cohort size.
    """
    codes = pd.factorize(cohorts)[0]
    C, p = int(codes.max()) + 1, X.shape[1]
    f8 = dict(dtype=torch.float64, device=device)
    S, N, Y = torch.zeros(C, p, **f8), torch.zeros(C, p, **f8), torch.zeros(C, p, **f8)
    sxx, sxy, syy = torch.zeros(p, **f8), torch.zeros(p, **f8), torch.zeros(p, **f8)
    yt = torch.as_tensor(y, **f8)
    for i in range(0, len(rows), block):
        B = torch.from_numpy(np.asarray(X[rows[i:i + block]])).to(device, torch.float64)
        obs = (~torch.isnan(B)).double()
        B = torch.nan_to_num(B, nan=0.0)
        yb = yt[i:i + block, None]
        H = torch.zeros(len(B), C, **f8)
        H[torch.arange(len(B)), torch.as_tensor(codes[i:i + block], device=device)] = 1.0
        S += H.T @ B
        N += H.T @ obs
        Y += H.T @ (obs * yb)
        sxx += (B * B).sum(dim=0)
        sxy += (B * yb).sum(dim=0)
        syy += (obs * yb * yb).sum(dim=0)
    n = N.sum(dim=0).clamp_min(1)
    mean, ybar = S.sum(dim=0) / n, Y.sum(dim=0) / n
    Nc = N.clamp_min(1)
    cm, cy = S / Nc, Y / Nc                                    # cohort means of x and of y (observed rows)
    ssw = sxx - (N * cm * cm).sum(dim=0)
    cov_w = sxy - (S * cy).sum(dim=0)
    var_yw = syy - (N * cy * cy).sum(dim=0)
    ssb = (N * (cm - mean) ** 2).sum(dim=0)
    cov_b = (N * (cm - mean) * (cy - ybar)).sum(dim=0)
    var_yb = (N * (cy - ybar) ** 2).sum(dim=0)
    eps = 1e-18
    out = {"miss": 1 - N.sum(dim=0) / len(rows), "mean": mean,
           "r_all": (sxy - n * mean * ybar) / ((sxx - n * mean ** 2) * (syy - n * ybar ** 2)).clamp_min(eps).sqrt(),
           "r_within": cov_w / (ssw * var_yw).clamp_min(eps).sqrt(),
           "r_between": cov_b / (ssb * var_yb).clamp_min(eps).sqrt(),
           "var": (sxx - n * mean ** 2) / n}
    return {k: v.cpu().numpy() for k, v in out.items()}


def choose_references(st: dict, rng: np.random.Generator) -> tuple[np.ndarray, int]:
    """Random references from the CpGs with no age relation. Returns (sorted columns, pool size)."""
    top = np.argsort(-np.abs(np.nan_to_num(st["r_all"])), kind="stable")[:AGE_TOP]
    ok = (st["miss"] <= MAX_MISSING) & (st["var"] > 1e-8)
    ok &= (np.abs(st["r_within"]) <= R_WITHIN) & (np.abs(st["r_between"]) <= R_BETWEEN)
    ok[top] = False
    pool = np.flatnonzero(ok)
    return np.sort(rng.choice(pool, size=min(N_REF, len(pool)), replace=False)), len(pool)


def gather(X, rows, cols, fill, device) -> torch.Tensor:
    """X[rows][:, cols] as float64 deviations from ``fill`` (missing values become 0)."""
    A = torch.from_numpy(X[np.ix_(rows, cols)]).to(device, torch.float64)
    return torch.nan_to_num(A - torch.as_tensor(fill, dtype=torch.float64, device=device), nan=0.0)


def ridge_shared(F_tr, T_tr, F_new, lam):
    """Ridge with one design for all targets. Returns predictions for each block of ``F_new``."""
    n, p = F_tr.shape
    if p <= n:
        G = F_tr.T @ F_tr
        B = torch.linalg.solve(G + lam * n * torch.eye(p, dtype=G.dtype, device=G.device), F_tr.T @ T_tr)
    else:                                                       # dual form: fewer rows than features
        K = F_tr @ F_tr.T
        B = F_tr.T @ torch.linalg.solve(K + lam * n * torch.eye(n, dtype=K.dtype, device=K.device), T_tr)
    return [F @ B for F in F_new]


def ridge_local(F_tr, T_tr, F_new, lam):
    """Ridge with an own design per target. ``F_*``: [targets, rows, K]; ``T_tr``: [rows, targets]."""
    n, k = F_tr.shape[1], F_tr.shape[2]
    G = F_tr.transpose(1, 2) @ F_tr                              # [targets, K, K]
    g = (F_tr.transpose(1, 2) @ T_tr.T.unsqueeze(2))             # [targets, K, 1]
    B = torch.linalg.solve(G + lam * n * torch.eye(k, dtype=G.dtype, device=G.device), g)
    return [(F @ B).squeeze(2).T for F in F_new]


def stage1(feat: dict, T_tr, parts: np.ndarray, local: bool):
    """Leave-cohort-out ridge corrections. Returns ({"tr", "va", "sc": correction}, info).

    ``feat`` holds the reference features of the fitting ("tr"), validation and scoring rows:
    [rows, p], or [targets, rows, K] when ``local``. The ridge strength with the lowest
    leave-cohort-out error on the fitting rows is used.
    """
    fit = ridge_local if local else ridge_shared
    take = (lambda F, m: F[:, m]) if local else (lambda F, m: F[m])
    scale = float((feat["tr"] ** 2).mean())                     # mean feature variance (features are centred)
    base = float((T_tr ** 2).mean())
    best = None
    for lam in LAMBDAS:
        oof = torch.empty_like(T_tr)
        for k in range(int(parts.max()) + 1):
            m = torch.as_tensor(parts == k, device=T_tr.device)
            oof[m] = fit(take(feat["tr"], ~m), T_tr[~m], [take(feat["tr"], m)], lam * scale)[0]
        mse = float(((T_tr - oof) ** 2).mean())
        if best is None or mse < best[0]:
            best = (mse, lam, oof)
    mse, lam, oof = best
    va, sc = fit(feat["tr"], T_tr, [feat["va"], feat["sc"]], lam * scale)
    return {"tr": oof, "va": va, "sc": sc}, {"ridge_rel": lam, "stage1_r2_cohort_out": 1 - mse / base}


def run_unit(X, Q, cpg_names, samples, cohorts, donors, folds, seed, fold, args):
    """Every arm of one unit. Returns (wide prediction frame, info frame)."""
    age = samples["Age"].to_numpy(dtype=np.float64)
    f = folds[f"lso_s{seed}"].to_numpy()
    tr_all = np.flatnonzero(f != fold)                           # outer-training rows only
    hold = make_folds("lso", cohorts[tr_all], donors[tr_all], 6, seed=2000 + 1000 * seed + fold)
    va, sc, fit = tr_all[hold == 0], tr_all[hold == SCORE_GROUP], tr_all[hold >= 2]
    assert not set(cohorts[sc]) & (set(cohorts[fit]) | set(cohorts[va])), "a scoring cohort is used for fitting"
    dev = args.device
    targets = {"sc": lambda cols, fill, c, s, tf=None: prepare_design(X, sc, cols, fill, c, s, device=dev,
                                                                     transform=tf)[0].float()}
    preds, infos = {}, []
    prep = prepare_fold(X, cpg_names, fit, va, targets, "random", cohorts, donors, age, seed, fold, args)
    in_run = horvath_inverse(prep.base["sc"], ADULT_AGE)

    def stage2(D: dict) -> tuple[np.ndarray, dict]:
        """Native ElasticNet on corrected deviations {"tr", "va", "sc"} (standardized on "tr")."""
        c, s = D["tr"].mean(dim=0), D["tr"].std(dim=0, unbiased=False)
        s = torch.where(s == 0, torch.ones_like(s), s)
        A = {k: ((v - c) / s).float() for k, v in D.items()}
        predict, _, info = fit_enet(A["tr"], prep.y_tr, A["va"], prep.y_va, prep.crossfit, args)
        return horvath_inverse(predict(A["sc"]), ADULT_AGE), info

    # Raw arm with this script's own design code: it must give the in-run ElasticNet again.
    rows = {"tr": fit, "va": va, "sc": sc}
    V = {k: gather(X, r, prep.cols, prep.fill, dev) for k, r in rows.items()}
    t1 = time.time()
    preds["raw"], info = stage2(V)
    infos.append({"arm": "raw", "fit_s": time.time() - t1, "max_abs_diff_in_run": float(np.abs(preds["raw"] - in_run).max()),
                  **info})

    # References and the stage-1 target (fitting rows only).
    t1 = time.time()
    st = cohort_stats(X, fit, prep.y_tr, cohorts[fit], dev)
    rng = np.random.default_rng(5000 + 1000 * seed + fold)
    refs, n_pool = choose_references(st, rng)
    assert not set(refs) & set(prep.cols), "a reference is a clock CpG"
    R = {k: gather(X, r, refs, st["mean"][refs], dev) for k, r in rows.items()}
    yc = torch.as_tensor(prep.y_tr - prep.y_tr.mean(), dtype=torch.float64, device=dev)
    slope = (V["tr"] * yc[:, None]).sum(dim=0) / (yc * yc).sum()
    T_tr = V["tr"] - yc[:, None] * slope                          # deviation minus the pooled age trend
    parts = cohort_parts(cohorts[fit], seed=4000 + 1000 * seed + fold)
    t_ref = time.time() - t1

    # Reference features per arm.
    _, _, Vh = torch.linalg.svd(R["tr"], full_matrices=False)
    ref_mean = st["mean"][refs]
    strata = np.searchsorted(np.quantile(ref_mean, np.linspace(0, 1, 11)[1:-1]), ref_mean)
    M = torch.zeros(len(refs), 10, dtype=torch.float64, device=dev)
    M[torch.arange(len(refs)), torch.as_tensor(strata, device=dev)] = 1.0
    M = M / M.sum(dim=0).clamp_min(1)
    clock_mean = prep.fill
    near = np.argsort(np.abs(clock_mean[:, None] - ref_mean[None, :]), axis=1, kind="stable")[:, :K_LOCAL]
    rand = np.stack([rng.choice(len(refs), size=K_LOCAL, replace=False) for _ in range(len(prep.cols))])
    feats = {"pc2": {k: r @ Vh[:2].T for k, r in R.items()}, "pc5": {k: r @ Vh[:5].T for k, r in R.items()},
             "strata10": {k: r @ M for k, r in R.items()}, "dense": R}
    for name, idx in (("near20", near), ("rand20", rand)):
        t_idx = torch.as_tensor(idx, device=dev)
        feats[name] = {k: r[:, t_idx].permute(1, 0, 2).contiguous() for k, r in R.items()}   # [targets, rows, K]

    for arm in REF_ARMS:
        t1 = time.time()
        corr, info1 = stage1(feats[arm], T_tr, parts, local=arm in ("near20", "rand20"))
        preds[arm], info2 = stage2({k: V[k] - corr[k] for k in V})
        infos.append({"arm": arm, "fit_s": time.time() - t1, **info1, **info2})
        del corr
    del feats, R

    # Comparison arm: the pilot's per-sample quantile normalization (the screen uses it too).
    t1 = time.time()
    prep_q = prepare_fold(X, cpg_names, fit, va, targets, "random", cohorts, donors, age, seed, fold, args,
                          feats={"qnorm": Q})
    preds["qnorm"] = horvath_inverse(prep_q.base["sc"], ADULT_AGE)
    infos.append({"arm": "qnorm", "fit_s": time.time() - t1, **prep_q.enet_info})

    frame = pd.DataFrame({"SampleID": samples.index[sc], "cohort": cohorts[sc], "age": age[sc], **preds})
    info = pd.DataFrame(infos).assign(n_fit=len(fit), n_val=len(va), n_score=len(sc), n_ref_pool=n_pool,
                                      n_refs=len(refs), n_cohort_parts=int(parts.max()) + 1, ref_s=t_ref)
    info.insert(0, "seed", seed)
    info.insert(1, "fold", fold)
    return frame, info


def summarize(out: Path) -> None:
    """Mean-unit cohort MAE per arm, gains on ``raw`` by fold seed, and the C4 step 2 reading."""
    rows = []
    for path in sorted(out.glob("pred_s*_f*.csv.gz")):
        seed, fold = (int(t[1:]) for t in path.name.split(".")[0].split("_")[1:])
        df = pd.read_csv(path)
        rows += [{"seed": seed, "fold": fold, "arm": arm,
                  "mae": cohort_mae(df[arm].to_numpy() - df["age"].to_numpy(), df["cohort"].to_numpy())} for arm in ARMS]
    units = pd.DataFrame(rows).pivot(index=["seed", "fold"], columns="arm", values="mae")[list(ARMS)]
    gain = -units.sub(units["raw"], axis=0)
    table = pd.DataFrame({"mae": units.mean(), "gain_on_raw": gain.mean(), "sd_gain": gain.std(),
                          "units_better": (gain > 0).sum()})
    for s, g in gain.groupby(level="seed"):
        table[f"gain_s{s}"] = g.mean()
    table = table.rename_axis("arm").reset_index()
    seed_cols = [c for c in table.columns if c.startswith("gain_s")]
    ref = table[table.arm.isin(REF_ARMS)].set_index("arm")
    best = ref["gain_on_raw"].idxmax()
    passed = bool(ref.loc[best, "gain_on_raw"] >= STOP_GAIN and (ref.loc[best, seed_cols] > 0).all())
    best_global = ref.loc[list(GLOBAL_ARMS), "mae"].min()
    local_gain = float(best_global - ref.loc["near20", "mae"])
    reading = {"n_units": len(units), "best_reference_arm": best, "its_gain_on_raw": float(ref.loc[best, "gain_on_raw"]),
               "c4_step2_rule": "go on" if passed else "stop W4", "near20_below_best_global": local_gain,
               "graph_rule": "keep the graph" if local_gain >= GRAPH_GAIN else "drop the graph"}
    table.round(4).to_csv(out / "c4_step2.csv", index=False)
    units.round(4).reset_index().to_csv(out / "c4_step2_units.csv", index=False)
    (out / "readings.json").write_text(json.dumps(reading, indent=2))
    pd.set_option("display.width", 200, "display.float_format", "{:.3f}".format)
    print(table.to_string(index=False))
    print(json.dumps(reading, indent=1))


def main() -> None:
    """Parse the arguments, run every unit that is not on disk yet, and summarize."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="fold seeds (lso_s<seed>)")
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--k", type=int, default=2000, help="CpGs screened by |r| with age (as in P1)")
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--out-tag", required=True, help="output folder suffix, e.g. _lk_refnorm")
    ap.add_argument("--out-dir", type=Path, default=None, help="other output folder (for smoke runs)")
    opts = ap.parse_args()
    out = opts.out_dir or RESULTS_DIR / f"win_checks{opts.out_tag}"
    out.mkdir(parents=True, exist_ok=True)
    args = build_parser().parse_args(["--models", "enet", "--k", str(opts.k), "--device", str(opts.device)])
    cfg = {**{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(opts).items()}, "device": str(opts.device),
           "command": " ".join([sys.executable, *sys.argv]), "commit": git_commit(), "torch": torch.__version__,
           "n_ref": N_REF, "k_local": K_LOCAL, "age_top": AGE_TOP, "r_within": R_WITHIN, "r_between": R_BETWEEN,
           "lambdas": LAMBDAS, "rows": "rotation 0 of the 15 inner units; outer-test rows never loaded"}
    cfg_path = out / "config.json"
    runs = json.loads(cfg_path.read_text())["runs"] if cfg_path.exists() else []
    cfg_path.write_text(json.dumps({"runs": runs + [cfg]}, indent=2))

    t0 = time.time()
    X, cpg_names, samples = load_common_matrix(mmap=False)       # in RAM (5 GiB): many row and column gathers
    Q = load_sample_quantiles("train")
    assert len(Q) == X.shape[0], "sample quantiles and matrix rows differ"
    warnings.filterwarnings("ignore", message="The given NumPy array is not writable", category=UserWarning)
    cohorts, donors = study_groups(samples), donor_ids(samples)
    folds = pd.read_csv(RESULTS_DIR / "splits" / "outer_folds.csv", index_col=0)
    assert list(folds.index) == list(samples.index), "outer folds and matrix rows differ"
    print(f"loaded X {tuple(X.shape)} on {opts.device} in {time.time() - t0:.0f}s", flush=True)

    for seed in opts.seeds:
        for fold in opts.folds:
            pred_path, info_path = out / f"pred_s{seed}_f{fold}.csv.gz", out / f"info_s{seed}_f{fold}.csv"
            if pred_path.exists() and info_path.exists():
                print(f"seed {seed} fold {fold}: on disk, skipped", flush=True)
                continue
            t1 = time.time()
            frame, info = run_unit(X, Q, cpg_names, samples, cohorts, donors, folds, seed, fold, args)
            frame.to_csv(pred_path, index=False, float_format="%.4f")
            info.round(5).to_csv(info_path, index=False)
            maes = {a: cohort_mae(frame[a].to_numpy() - frame["age"].to_numpy(), frame["cohort"].to_numpy()) for a in ARMS}
            print(f"seed {seed} fold {fold} ({(time.time() - t1) / 60:.1f} min): "
                  + ", ".join(f"{a} {m:.2f}" for a, m in maes.items()), flush=True)
    if len(list(out.glob("pred_s*_f*.csv.gz"))) == len(opts.seeds) * len(opts.folds):
        summarize(out)
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
