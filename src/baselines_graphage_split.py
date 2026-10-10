"""Our baselines on GraphAge's data and test split, next to the numbers the GraphAge paper reports.

GraphAge [1] reports test MAE 3.207 years on a 756-sample test set (20% of each
of 37 blood studies; AltumAge retrained 3.296, DeepMAge 3.54, Horvath
retrained 4.02 on the same set). ``kaggle_altumage.py`` rebuilds that data and
split exactly. This script asks three questions:

1. ``main``: how do strong non-graph baselines do on that split? Trained on the
   2,951 training rows only (tuning by inner 5-fold CV on those rows, each
   inner fold again 20% of every study), evaluated once on the 756 test rows:
     * ElasticNet: Horvath age transform, all 20,318 CpGs standardized with
       training statistics, l1_ratio 0.5, penalty chosen by inner CV
       (``enet_gpu.ElasticNetCVGPU``, scikit-learn's objective on the GPU).
     * LightGBM on the same CpGs (transformed age); leaves and rounds by inner CV.
     * AltumAge-style MLP (``kaggle_altumage.AltumAgeNet``): RobustScaler fit
       on training rows, 5 x 32 SELU layers with BatchNorm, Gaussian dropout
       0.1, AltumAge's L2 weight and activity penalties, Adam with
       ReduceLROnPlateau, untransformed age as target. Learning rate, penalty
       scale, and epoch count by inner CV; then 3 seeds on all training rows.
       Not reproduced: AltumAge's adversarial regularization (neural
       structured learning). The output bias starts at the training mean age.
     * Pretrained AltumAge (weights and scaler from the AltumAge repository,
       MIT), README recipe. AltumAge was trained on 60% of each of its
       studies, which include these, so it has seen many test samples; we
       estimate which ones (``altumage_train_mask``) and report both parts.
2. ``variance``: how much does the test MAE move with the split seed? The
   ElasticNet is refit for per-study 80/20 splits with random_state 0..9.
   ``mlp_seeds``: and with the training seed? The MLP setting chosen in
   ``main`` is retrained with seeds 0..9 on the same split.
3. ``cv``: how much of the error is "seen study" advantage? 5-fold
   within-study CV (every study in every fold, the K-fold analog of the split
   above) vs 5-fold leave-study-out (whole studies per fold), same samples,
   ElasticNet for 3 seeds and LightGBM for ``--lgbm-cv-seeds``.

Outputs (results/graphage_split/):
  study_table.csv        per-study counts (file, blood, kept, train/test, ages)
  split_check.json       totals and the order check against GraphAge's notebook
  duplicates.csv         repeated sample IDs or identical beta profiles
  predictions_main.csv.gz, fits_main.csv (chosen hyperparameters, inner-CV errors)
  metrics_main.csv       all 756 test samples, and without likely related or duplicated samples
  metrics_main_by_study.csv
  altumage_overlap.csv   pretrained AltumAge MAE on probably-seen vs unseen samples
  variance.csv, variance_summary.csv, mlp_seeds.csv
  predictions_cv.csv.gz, folds_cv.csv, metrics_cv.csv, metrics_cv_summary.csv,
  metrics_cv_by_study.csv (per-study MAE and bias under each protocol)
  study_table.csv also has a label-free beta QC per study (mean beta, median-profile r)
  config.json
figures/fig_graphage_split.png

Run from ``Agent/``::

    C:\\venvs\\cs224w\\Scripts\\python.exe src/baselines_graphage_split.py                  # all steps
    C:\\venvs\\cs224w\\Scripts\\python.exe src/baselines_graphage_split.py --steps main     # one step
    C:\\venvs\\cs224w\\Scripts\\python.exe src/baselines_graphage_split.py --steps tables figure  # no refits
    C:\\venvs\\cs224w\\Scripts\\python.exe src/baselines_graphage_split.py --steps cv --resume   # continue

[1] Hossain et al., GraphAge, PNAS Nexus 2025. [2] de Lima Camillo et al.,
AltumAge, npj Aging 2022.
"""

from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import pandas as pd
import torch

import kaggle_altumage as ka
from baseline_elasticnet import prepare_design
from config import ADULT_AGE, FIGURES_DIR, RESULTS_DIR
from data import horvath_inverse, horvath_transform
from enet_gpu import ElasticNetCVGPU
from metrics import regression_metrics

OUT = RESULTS_DIR / "graphage_split"
FIG = FIGURES_DIR / "fig_graphage_split.png"
STEPS = ("main", "variance", "mlp_seeds", "cv", "tables", "figure")

# Test MAE (years) reported in the GraphAge paper on the same 756 test samples.
REPORTED = {"GraphAge": 3.207, "AltumAge (retrained)": 3.296, "DeepMAge (retrained)": 3.54,
            "Horvath (retrained)": 4.02}


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def metrics_row(y_true, y_pred) -> dict:
    """Project metrics plus R^2 (1 - SSE / SST, as scikit-learn's r2_score)."""
    m = regression_metrics(y_true, y_pred)
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    m["r2"] = float(1 - np.sum((y_true - y_pred) ** 2) / np.sum((y_true - y_true.mean()) ** 2))
    return m


def bootstrap_se(abs_err: np.ndarray, n_boot: int = 1000, seed: int = 0) -> float:
    """Bootstrap standard error of the MAE over test samples (how noisy one test set is)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(abs_err), size=(n_boot, len(abs_err)))
    return float(abs_err[idx].mean(axis=1).std(ddof=1))


def inner_splits(fold_ids: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """(train, validation) row positions for every inner fold ID."""
    return [(np.flatnonzero(fold_ids != k), np.flatnonzero(fold_ids == k)) for k in np.unique(fold_ids)]


def inner_folds(meta: pd.DataFrame, tr: np.ndarray, protocol: str, seed: int, k: int = 5) -> np.ndarray:
    """Inner fold IDs over the training rows, following the outer protocol."""
    datasets = meta["dataset"].astype(str).to_numpy()[tr]
    if protocol == "lso":
        return ka.study_folds(datasets, k, seed)
    return ka.within_study_folds(datasets, k, seed)


# --------------------------------------------------------------------------
# Models: each takes the full X, ages, training/test rows, and inner fold IDs
# (over the training rows), and returns test predictions in years plus info.
# --------------------------------------------------------------------------

def fit_enet(X, age, tr, te, inner, args):
    """Horvath-style ElasticNet on all CpGs; penalty from the inner CV curve."""
    y_tr = horvath_transform(age[tr], ADULT_AGE)
    cols = np.arange(X.shape[1])
    fill = X[tr].mean(axis=0)  # no NaN in this data; kept for safety
    A_tr, center, scale = prepare_design(X, tr, cols, fill, device=args.device)
    A_te, _, _ = prepare_design(X, te, cols, fill, center, scale, device=args.device)
    model = ElasticNetCVGPU(l1_ratio=0.5, n_alphas=args.n_alphas, eps=args.eps, cv=inner_splits(inner),
                            tol=1e-4, max_iter=args.max_iter, device=args.device)
    model.fit(A_tr, y_tr)
    pred = horvath_inverse(model.predict(A_te), ADULT_AGE)
    best = int(np.argmin(np.abs(model.alphas_ - model.alpha_)))
    info = {"alpha": model.alpha_, "alpha_index": best, "alpha_at_grid_edge": best in (0, args.n_alphas - 1),
            "n_nonzero": int(np.sum(model.coef_ != 0)), "fits_not_converged": model.n_not_converged_,
            "final_rel_gap": model.final_gap_,
            "train_mae": float(np.mean(np.abs(horvath_inverse(model.predict(A_tr), ADULT_AGE) - age[tr])))}
    del A_tr, A_te
    if args.device == "cuda":
        torch.cuda.empty_cache()
    return pred, info


def fit_lgbm(X, age, tr, te, inner, args, seed=0):
    """LightGBM on the transformed age. Leaves and rounds by inner CV, then refit on all rows.

    For each grid value of ``num_leaves``, every inner fold trains with early
    stopping on its validation rows; the setting with the lowest mean
    validation MAE (years) wins, and the final model uses the mean best round.
    """
    import lightgbm as lgb

    y_tr = horvath_transform(age[tr], ADULT_AGE)
    base = dict(objective="regression", learning_rate=args.lgbm_lr, min_data_in_leaf=20, bagging_fraction=0.8,
                bagging_freq=1, feature_fraction=0.3, lambda_l2=1.0, num_threads=args.lgbm_jobs, verbose=-1,
                seed=seed, max_bin=63)
    Xtr = X[tr]
    results = {}
    for f_tr, f_va in inner_splits(inner):
        d_tr = lgb.Dataset(Xtr[f_tr], y_tr[f_tr], params={"max_bin": 63}, free_raw_data=False)
        d_va = lgb.Dataset(Xtr[f_va], y_tr[f_va], reference=d_tr)
        for leaves in args.lgbm_leaves:
            booster = lgb.train({**base, "num_leaves": leaves}, d_tr, num_boost_round=args.lgbm_rounds,
                                valid_sets=[d_va], callbacks=[lgb.early_stopping(args.lgbm_patience, verbose=False)])
            p = horvath_inverse(booster.predict(Xtr[f_va], num_iteration=booster.best_iteration), ADULT_AGE)
            results.setdefault(leaves, []).append((float(np.mean(np.abs(p - age[tr][f_va]))), booster.best_iteration))
    cv_mae = {k: np.mean([m for m, _ in v]) for k, v in results.items()}
    leaves = min(cv_mae, key=cv_mae.get)
    rounds = int(round(np.mean([it for _, it in results[leaves]])))
    booster = lgb.train({**base, "num_leaves": leaves}, lgb.Dataset(Xtr, y_tr, params={"max_bin": 63}),
                        num_boost_round=max(rounds, 1))
    pred = horvath_inverse(booster.predict(X[te]), ADULT_AGE)
    info = {"num_leaves": leaves, "rounds": rounds, "inner_cv_mae": float(cv_mae[leaves]),
            "inner_cv_mae_all": json.dumps({str(k): round(float(v), 4) for k, v in cv_mae.items()})}
    return pred, info


def robust_scale(X, tr, te):
    """RobustScaler (median, IQR) fit on the training rows; NaN -> 0 after scaling (AltumAge recipe)."""
    from sklearn.preprocessing import RobustScaler

    sc = RobustScaler().fit(X[tr])
    return (np.nan_to_num(sc.transform(X[tr]).astype(np.float32)),
            np.nan_to_num(sc.transform(X[te]).astype(np.float32)))


def train_altum_mlp(Z_tr, y_tr, epochs, lr, reg, seed, args, Z_va=None, y_va=None):
    """Train ``AltumAgeNet`` the AltumAge way. Returns (model, [(epoch, val MAE), ...]).

    Loss = MSE + reg * (AltumAge's penalties): L2 on the hidden kernels with
    weight 2c and an L2 activity penalty on the first BatchNorm output with
    weight 10c (per-sample mean, as Keras), c = 0.05 sqrt(2 ln p / n).
    """
    dev = args.device
    torch.manual_seed(seed)
    n, p = Z_tr.shape
    coeff = 0.05 * math.sqrt(2.0 * math.log(p) / n)
    model = ka.AltumAgeNet(p, noise=0.1).to(dev)
    model.init_like_keras(bias=float(np.mean(y_tr)))
    opt = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-7)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.2, patience=30, min_lr=1e-5)
    Zt = torch.as_tensor(Z_tr, device=dev)
    yt = torch.as_tensor(y_tr, dtype=torch.float32, device=dev)
    Zv = None if Z_va is None else torch.as_tensor(Z_va, device=dev)
    kernels = [getattr(model, f"linear{i}").weight for i in range(1, model.n_hidden + 1)]
    g = torch.Generator(device=dev).manual_seed(seed)
    curve = []
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n, device=dev, generator=g)
        total = 0.0
        for i in range(0, n, args.mlp_batch):
            idx = perm[i:i + args.mlp_batch]
            pred, first = model(Zt[idx], return_first_bn=True)
            loss = torch.mean((pred - yt[idx]) ** 2)
            if reg > 0:
                loss = loss + reg * (10 * coeff * first.pow(2).sum(1).mean()
                                     + 2 * coeff * sum(w.pow(2).sum() for w in kernels))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(idx)
        sched.step(total / n)  # AltumAge reduces the learning rate on the training loss
        if Zv is not None and (epoch % args.mlp_eval_every == 0 or epoch == epochs):
            model.eval()
            with torch.no_grad():
                pv = model(Zv).cpu().numpy()
            curve.append((epoch, float(np.mean(np.abs(pv - y_va)))))
    model.eval()
    return model, curve


def fit_altum_mlp(X, age, tr, te, inner, args, seeds=(0, 1, 2)):
    """AltumAge-style MLP: grid (lr, penalty scale) x epoch count by inner CV; refit with several seeds.

    Returns {seed: test predictions in years} and info.
    """
    curves = {}
    for f_tr, f_va in inner_splits(inner):
        Z_ftr, Z_fva = robust_scale(X, tr[f_tr], tr[f_va])
        for lr in args.mlp_lrs:
            for reg in args.mlp_regs:
                _, c = train_altum_mlp(Z_ftr, age[tr][f_tr], args.mlp_epochs, lr, reg, 0, args, Z_fva, age[tr][f_va])
                curves.setdefault((lr, reg), []).append(c)
        del Z_ftr, Z_fva
    rows = []
    for (lr, reg), cs in curves.items():
        mean_curve = np.mean([[m for _, m in c] for c in cs], axis=0)
        epochs = [e for e, _ in cs[0]]
        j = int(np.argmin(mean_curve))
        rows.append({"lr": lr, "reg": reg, "epochs": epochs[j], "inner_cv_mae": float(mean_curve[j]),
                     "inner_cv_mae_last": float(mean_curve[-1])})
    grid = pd.DataFrame(rows).sort_values("inner_cv_mae")
    best = grid.iloc[0]
    Z_tr, Z_te = robust_scale(X, tr, te)
    preds = {}
    for s in seeds:
        model, _ = train_altum_mlp(Z_tr, age[tr], int(best.epochs), float(best.lr), float(best.reg), s, args)
        with torch.no_grad():
            preds[s] = model(torch.as_tensor(Z_te, device=args.device)).cpu().numpy().astype(np.float64)
    info = {"lr": float(best.lr), "reg": float(best.reg), "epochs": int(best.epochs),
            "inner_cv_mae": float(best.inner_cv_mae), "grid": grid.round(4).to_dict("records")}
    if args.device == "cuda":
        torch.cuda.empty_cache()
    return preds, info


# --------------------------------------------------------------------------
# Steps
# --------------------------------------------------------------------------

# IDs printed by GraphAge's notebook (cell 86): the first and last five test
# samples, in test-set order. Ours must match in the same order.
GRAPHAGE_FIRST_TEST = ["GSM1299708", "GSM1299748", "GSM1299717", "GSM1300377", "GSM1299799"]
GRAPHAGE_LAST_TEST = ["GSM1363624", "GSM1363630", "GSM1363639", "GSM1363638", "GSM1363618"]


def related_pairs(meta: pd.DataFrame, test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Likely related samples (twins, or two samples of one person) and the test side of a leak.

    A pair = exactly two samples in one study with the same sex and the same
    age to better than 0.1 year. Integer ages are too common to say anything,
    so only finer ages count.

    Returns:
        (pair, leak): boolean masks; ``leak`` marks test samples whose partner
        is in the training part.
    """
    fine = (np.abs(meta["age"] * 10 - np.round(meta["age"] * 10)) > 1e-6).to_numpy()
    key = meta["file"] + "|" + meta["age"].round(6).astype(str) + "|" + meta["gender"].astype(str)
    pair = fine & (key.map(key.value_counts()) == 2).to_numpy()
    leak = test & pair & key.isin(set(key[~test & pair])).to_numpy()
    return pair, leak


def check_split(meta: pd.DataFrame, test: np.ndarray, table: pd.DataFrame, X: np.ndarray) -> None:
    """Write study_table.csv, split_check.json, and duplicates.csv."""
    m = meta.assign(test=test)
    per = m.groupby("file").agg(dataset=("dataset", "first"), n_kept=("age", "size"), n_test=("test", "sum"),
                                age_min=("age", "min"), age_median=("age", "median"), age_max=("age", "max"),
                                tissue_types=("tissue_type", lambda s: " | ".join(sorted(set(map(str, s))))))
    per["n_train"] = per["n_kept"] - per["n_test"]
    pair, leak = related_pairs(meta, test)
    per["n_age_sex_pairs_samples"] = pd.Series(pair, index=m.index).groupby(m["file"]).sum()
    per["n_test_with_pair_partner_in_train"] = pd.Series(leak, index=m.index).groupby(m["file"]).sum()
    # Label-free QC of each study's beta values: mean beta, and the correlation of
    # the study's median profile with the median profile of all samples (a low
    # value hints at different preprocessing or a batch effect).
    ref = np.median(X, axis=0)
    files = m["file"].to_numpy()
    qc = {f: (float(X[files == f].mean()), float(np.corrcoef(np.median(X[files == f], axis=0), ref)[0, 1]))
          for f in pd.unique(files)}
    per["mean_beta"] = [qc[f][0] for f in per.index]
    per["r_median_profile_vs_all"] = [qc[f][1] for f in per.index]
    full = table.set_index("file")[["n_file", "n_blood", "n_blood_with_nan", "n_cpgs_present"]].join(per, how="left")
    full = full.reset_index()
    full["used"] = full["n_kept"].notna()
    full.to_csv(OUT / "study_table.csv", index=False)

    def order_in_test(ids):
        f = meta.loc[ids[0], "file"]
        idx = np.flatnonzero(meta["file"].to_numpy() == f)
        return meta.index[idx[ka._split_positions(len(idx), ka.GRAPHAGE_TEST_SIZE, ka.GRAPHAGE_SEED)]].tolist()

    first, last = order_in_test(GRAPHAGE_FIRST_TEST), order_in_test(GRAPHAGE_LAST_TEST)
    check = {"n_samples": int(len(meta)), "n_studies": int(meta["dataset"].nunique()), "n_test": int(test.sum()),
             "n_train": int((~test).sum()), "n_files": int(len(table)), "n_files_used": int(meta["file"].nunique()),
             "expected": {"n_samples": 3707, "n_studies": 37, "n_test": 756, "n_train": 2951},
             "first_test_ids_match_graphage_notebook": first[:5] == GRAPHAGE_FIRST_TEST,
             "last_test_ids_match_graphage_notebook": last[-5:] == GRAPHAGE_LAST_TEST,
             "n_test_with_pair_partner_in_train": int(per["n_test_with_pair_partner_in_train"].sum())}
    check["counts_match"] = all(check[k] == v for k, v in check["expected"].items())
    (OUT / "split_check.json").write_text(json.dumps(check, indent=2))
    dup = ka.duplicate_samples(X, meta)
    dup["n_in_test"] = [int(meta.loc[s.split(";")].index.isin(meta.index[test]).sum()) for s in dup["samples"]]
    dup.to_csv(OUT / "duplicates.csv", index=False)
    print(json.dumps(check, indent=2))


def run_main(X, meta, args) -> None:
    """GraphAge split: ElasticNet, LightGBM, AltumAge-style MLP (3 seeds), pretrained AltumAge."""
    age = meta["age"].to_numpy()
    test = ka.graphage_split(meta, ka.GRAPHAGE_SEED)
    tr, te = np.flatnonzero(~test), np.flatnonzero(test)
    inner = inner_folds(meta, tr, "within", seed=0)
    preds, fits = [], []

    def add(model, seed, pred, info, t0):
        preds.append(pd.DataFrame({"sample": meta.index[te], "dataset": meta["dataset"].to_numpy()[te],
                                   "age": age[te], "model": model, "seed": seed, "pred": pred}))
        mae = float(np.mean(np.abs(pred - age[te])))
        fits.append({"model": model, "seed": seed, "test_mae": mae, "time_s": round(time.time() - t0, 1),
                     **{k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in info.items()}})
        print(f"  {model:22s} seed {seed}: test MAE {mae:.3f}  ({time.time() - t0:.0f}s)", flush=True)
        pd.DataFrame(fits).to_csv(OUT / "fits_main.csv", index=False)  # checkpoint

    t0 = time.time()
    pred, info = fit_enet(X, age, tr, te, inner, args)
    add("ElasticNet", 0, pred, info, t0)

    t0 = time.time()
    model, center, scale, cpgs = ka.load_altumage()
    pred_all = ka.predict_altumage(model, X, center, scale)
    add("AltumAge (pretrained)", 0, pred_all[te], {"note": "trained on ~60% of these studies"}, t0)
    seen = ka.altumage_train_mask(meta)
    rows = []
    for subset, mask in (("all 3,707", np.ones(len(meta), bool)), ("test 756", test)):
        for label, s in (("all", np.ones(len(meta), bool)), ("probably in AltumAge training", seen),
                         ("probably not in AltumAge training", ~seen)):
            mm = mask & s
            rows.append({"samples": subset, "part": label, **metrics_row(age[mm], pred_all[mm])})
    pd.DataFrame(rows).to_csv(OUT / "altumage_overlap.csv", index=False)
    print(pd.DataFrame(rows)[["samples", "part", "n", "mae", "medae", "pearson_r"]].to_string(index=False))

    t0 = time.time()
    pred, info = fit_lgbm(X, age, tr, te, inner, args)
    add("LightGBM", 0, pred, info, t0)

    t0 = time.time()
    preds_mlp, info = fit_altum_mlp(X, age, tr, te, inner, args, seeds=args.mlp_seeds)
    for s, p in preds_mlp.items():
        add("AltumAge-style MLP", s, p, info, t0)
    if len(preds_mlp) > 1:  # average of the seeds' predictions (a small ensemble), for the table only
        add("AltumAge-style MLP, seed ensemble", -1, np.mean(list(preds_mlp.values()), axis=0), info, t0)

    pd.concat(preds, ignore_index=True).to_csv(OUT / "predictions_main.csv.gz", index=False)
    summarize_main(meta)


SUBSET_ALL, SUBSET_CLEAN = "test (756)", "test without likely related or duplicated samples"


def summarize_main(meta: pd.DataFrame) -> None:
    """metrics_main.csv (all test samples, and a sensitivity subset) and metrics_main_by_study.csv.

    The subset drops test samples whose likely twin or repeat sample is in
    training (:func:`related_pairs`) and samples whose beta profile is
    identical to another sample's (``duplicates.csv``).
    """
    pred = pd.read_csv(OUT / "predictions_main.csv.gz")
    test = ka.graphage_split(meta, ka.GRAPHAGE_SEED)
    _, leak = related_pairs(meta, test)
    drop = set(meta.index[leak])
    if (OUT / "duplicates.csv").exists():
        dup = pd.read_csv(OUT / "duplicates.csv")
        drop |= {s for v in dup.loc[dup.key == "profile", "samples"] for s in v.split(";")}
    rows = []
    for (m, s), g in pred.groupby(["model", "seed"]):
        clean = g[~g["sample"].isin(drop)]
        rows.append({"model": m, "seed": s, "subset": SUBSET_ALL, **metrics_row(g["age"], g["pred"]),
                     "mae_boot_se": bootstrap_se(np.abs(g["pred"] - g["age"]).to_numpy())})
        rows.append({"model": m, "seed": s, "subset": SUBSET_CLEAN, **metrics_row(clean["age"], clean["pred"]),
                     "mae_boot_se": bootstrap_se(np.abs(clean["pred"] - clean["age"]).to_numpy())})
    met = pd.DataFrame(rows)
    met.to_csv(OUT / "metrics_main.csv", index=False)
    by_study = (pred.assign(abs_err=(pred["pred"] - pred["age"]).abs(), err=pred["pred"] - pred["age"])
                .groupby(["model", "seed", "dataset"]).agg(n=("age", "size"), mae=("abs_err", "mean"),
                                                           bias=("err", "median"))
                .groupby(["model", "dataset"]).agg(n=("n", "first"), mae=("mae", "mean"), bias=("bias", "mean")))
    by_study.reset_index().to_csv(OUT / "metrics_main_by_study.csv", index=False)
    print(met[met.seed >= 0].groupby(["subset", "model"])[["n", "mae", "medae", "r2", "pearson_r"]]
          .agg(["mean", "std"]).round(3).to_string())


def run_mlp_seeds(X, meta, args) -> None:
    """Training-seed variance of the AltumAge-style MLP on GraphAge's split.

    Uses the setting (lr, penalty scale, epochs) that ``main`` chose by inner CV
    (fits_main.csv), so only the random initialization, dropout noise, and batch
    order change between seeds.
    """
    fit = pd.read_csv(OUT / "fits_main.csv")
    fit = fit[fit.model == "AltumAge-style MLP"].iloc[0]
    age = meta["age"].to_numpy()
    test = ka.graphage_split(meta, ka.GRAPHAGE_SEED)
    tr, te = np.flatnonzero(~test), np.flatnonzero(test)
    Z_tr, Z_te = robust_scale(X, tr, te)
    rows = []
    for s in args.mlp_extra_seeds:
        t0 = time.time()
        model, _ = train_altum_mlp(Z_tr, age[tr], int(fit.epochs), float(fit.lr), float(fit.reg), s, args)
        with torch.no_grad():
            pred = model(torch.as_tensor(Z_te, device=args.device)).cpu().numpy().astype(np.float64)
        rows.append({"model": "AltumAge-style MLP", "seed": s, "epochs": int(fit.epochs), "lr": float(fit.lr),
                     "reg": float(fit.reg), **metrics_row(age[te], pred), "time_s": round(time.time() - t0, 1)})
        print(f"  MLP seed {s}: test MAE {rows[-1]['mae']:.3f}", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "mlp_seeds.csv", index=False)
    print(out["mae"].agg(["count", "mean", "std", "min", "max"]).round(3).to_string())


def run_variance(X, meta, args) -> None:
    """ElasticNet test MAE for per-study 80/20 splits with random_state 0..9 (and 42)."""
    age = meta["age"].to_numpy()
    path = OUT / "variance.csv"
    done = pd.read_csv(path) if path.exists() and args.resume else pd.DataFrame()
    rows = done.to_dict("records")
    for rs in args.variance_states:
        if len(done) and rs in set(done["random_state"]):
            continue
        t0 = time.time()
        test = ka.graphage_split(meta, rs)
        tr, te = np.flatnonzero(~test), np.flatnonzero(test)
        pred, info = fit_enet(X, age, tr, te, inner_folds(meta, tr, "within", seed=0), args)
        rows.append({"random_state": rs, "model": "ElasticNet", "n_test": len(te), **metrics_row(age[te], pred),
                     **{k: info[k] for k in ("alpha_index", "n_nonzero", "alpha_at_grid_edge")},
                     "time_s": round(time.time() - t0, 1)})
        print(f"  random_state {rs:2d}: test MAE {rows[-1]['mae']:.3f}  ({time.time() - t0:.0f}s)", flush=True)
        pd.DataFrame(rows).to_csv(path, index=False)
    var = pd.DataFrame(rows)
    sub = var[var.random_state != ka.GRAPHAGE_SEED]
    summ = sub.groupby("model")["mae"].agg(["count", "mean", "std", "min", "max"]).reset_index()
    if ka.GRAPHAGE_SEED in set(var.random_state):
        summ["mae_random_state_42"] = float(var.loc[var.random_state == ka.GRAPHAGE_SEED, "mae"].iloc[0])
    summ.to_csv(OUT / "variance_summary.csv", index=False)
    print(summ.round(3).to_string(index=False))


def run_cv(X, meta, args) -> None:
    """5-fold within-study CV vs 5-fold leave-study-out on all 3,707 samples."""
    age = meta["age"].to_numpy()
    datasets = meta["dataset"].astype(str).to_numpy()
    pred_path, fold_path = OUT / "predictions_cv.csv.gz", OUT / "folds_cv.csv"
    preds = [pd.read_csv(pred_path)] if pred_path.exists() and args.resume else []
    folds_info = pd.read_csv(fold_path).to_dict("records") if fold_path.exists() and args.resume else []
    done = {(r["model"], r["protocol"], r["seed"], r["fold"]) for r in folds_info}
    jobs = [("ElasticNet", s) for s in args.cv_seeds] + [("LightGBM", s) for s in args.lgbm_cv_seeds]
    for model, seed in jobs:
        for protocol in ("within", "lso"):
            make = ka.within_study_folds if protocol == "within" else ka.study_folds
            ids = make(datasets, 5, seed)
            for fold in range(5):
                if (model, protocol, seed, fold) in done:
                    continue
                t0 = time.time()
                tr, te = np.flatnonzero(ids != fold), np.flatnonzero(ids == fold)
                inner = inner_folds(meta, tr, protocol, seed=1000 * seed + fold)
                fit = fit_enet if model == "ElasticNet" else fit_lgbm
                pred, info = fit(X, age, tr, te, inner, args)
                preds.append(pd.DataFrame({"sample": meta.index[te], "dataset": datasets[te], "age": age[te],
                                           "model": model, "protocol": protocol, "seed": seed, "fold": fold,
                                           "pred": pred}))
                mae = float(np.mean(np.abs(pred - age[te])))
                folds_info.append({"model": model, "protocol": protocol, "seed": seed, "fold": fold,
                                   "n_train": len(tr), "n_test": len(te),
                                   "n_test_studies": int(len(np.unique(datasets[te]))), "test_mae": mae,
                                   "time_s": round(time.time() - t0, 1),
                                   **{k: v for k, v in info.items() if not isinstance(v, (list, dict))}})
                print(f"  {model:10s} {protocol:6s} seed {seed} fold {fold}: test MAE {mae:.3f} "
                      f"({len(te)} samples, {time.time() - t0:.0f}s)", flush=True)
                pd.concat(preds, ignore_index=True).to_csv(pred_path, index=False)  # checkpoint
                pd.DataFrame(folds_info).to_csv(fold_path, index=False)
    pred = pd.concat(preds, ignore_index=True)
    rows = []
    for (m, p, s), g in pred.groupby(["model", "protocol", "seed"]):
        study_mae = g.groupby("dataset").apply(lambda d: np.mean(np.abs(d.pred - d.age)), include_groups=False)
        rows.append({"model": m, "protocol": p, "seed": s, **metrics_row(g["age"], g["pred"]),
                     "study_macro_mae": float(study_mae.mean())})
    met = pd.DataFrame(rows)
    met.to_csv(OUT / "metrics_cv.csv", index=False)
    # Per-study error under each protocol (mean over seeds): which studies drive the LSO gap.
    err = pred.assign(abs_err=(pred["pred"] - pred["age"]).abs(), err=pred["pred"] - pred["age"])
    by_study = (err.groupby(["model", "protocol", "seed", "dataset"])
                .agg(n=("age", "size"), age_median=("age", "median"), mae=("abs_err", "mean"), bias=("err", "median"))
                .groupby(["model", "protocol", "dataset"])
                .agg(n=("n", "first"), age_median=("age_median", "first"), mae=("mae", "mean"), bias=("bias", "mean")))
    by_study.reset_index().to_csv(OUT / "metrics_cv_by_study.csv", index=False)
    cols = ["mae", "medae", "r2", "pearson_r", "study_macro_mae"]
    summ = met.groupby(["model", "protocol"])[cols].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ = summ.reset_index()
    gaps = []
    for m, g in met.groupby("model"):  # paired by seed
        w = g.pivot(index="seed", columns="protocol", values="mae")
        if {"within", "lso"} <= set(w.columns):
            d = (w["lso"] - w["within"]).dropna()
            gaps.append({"model": m, "protocol": "lso_minus_within", "mae_mean": d.mean(),
                         "mae_std": d.std() if len(d) > 1 else np.nan})
    summ = pd.concat([summ, pd.DataFrame(gaps)], ignore_index=True)
    summ.to_csv(OUT / "metrics_cv_summary.csv", index=False)
    print(summ.round(3).to_string(index=False))


# --------------------------------------------------------------------------
# Figure
# --------------------------------------------------------------------------

def make_figure() -> None:
    """(a) test MAE on GraphAge's split, ours vs reported; (b) split variance; (c) within vs LSO."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    import plot_style as ps

    ps.apply_style()
    met = pd.read_csv(OUT / "metrics_main.csv")
    met = met[met.subset == SUBSET_ALL]
    var = pd.read_csv(OUT / "variance.csv") if (OUT / "variance.csv").exists() else None
    cv = pd.read_csv(OUT / "metrics_cv.csv") if (OUT / "metrics_cv.csv").exists() else None
    overlap = pd.read_csv(OUT / "altumage_overlap.csv")

    fig = plt.figure(figsize=(12.5, 4.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.55, 1.0, 0.95], wspace=0.42)

    # (a) bars: ours (blue, mean +- SD over seeds) and reported (gray).
    ax = fig.add_subplot(gs[0, 0])
    ours = met[met.seed >= 0].groupby("model")["mae"].agg(["mean", "std", "count"])
    test_rows = overlap[overlap.samples == "test 756"].set_index("part")["n"]
    seen_pct = 100 * test_rows["probably in AltumAge training"] / test_rows["all"]
    order = ["ElasticNet", "LightGBM", "AltumAge-style MLP", "AltumAge (pretrained)"]
    bars = [(m, ours.loc[m, "mean"], ours.loc[m, "std"] if ours.loc[m, "count"] > 1 else 0.0, "ours")
            for m in order if m in ours.index]
    bars += [(m, v, 0.0, "reported") for m, v in REPORTED.items()]
    bars.sort(key=lambda b: b[1])
    y = np.arange(len(bars))
    for yi, (name, v, sd, kind) in zip(y, bars):
        pretrained = name == "AltumAge (pretrained)"
        color = ps.DEEMPH if kind == "reported" else (ps.AQUA if pretrained else ps.BLUE)
        ax.barh(yi, v, height=0.62, color=color, linewidth=0)
        if sd > 0:
            ax.errorbar(v, yi, xerr=sd, fmt="none", ecolor=ps.INK, elinewidth=1, capsize=2.5)
        ax.text(v + sd + 0.05, yi, f"{v:.2f}" if kind == "ours" else str(v), va="center", fontsize=7.5,
                color=ps.INK_2)  # reported values as published
    labels = []
    for name, _, _, kind in bars:
        if kind == "reported":
            labels.append(f"{name}\n[reported by GraphAge]")
        elif name == "AltumAge (pretrained)":
            labels.append(f"AltumAge, pretrained\n[ours; trained on ~{seen_pct:.0f}% of test]")
        elif ours.loc[name, "count"] > 1:
            labels.append(f"{name}" + "\n" + f"[ours; mean ± SD, {int(ours.loc[name, 'count'])} seeds]")
        else:
            labels.append(f"{name} [ours]")
    ax.set_yticks(y, labels, fontsize=7.5)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(b[1] + b[2] for b in bars) * 1.18)
    ax.set_xlabel("Test MAE (years), 756 test samples")
    ax.set_title("GraphAge's split (per-study 80/20, random_state 42)")
    ax.legend(handles=[Patch(color=ps.BLUE, label="ours, trained on the 2,951 training rows"),
                       Patch(color=ps.DEEMPH, label="reported in the GraphAge paper (same test set)"),
                       Patch(color=ps.AQUA, label="ours, published AltumAge weights")],
              loc="upper center", bbox_to_anchor=(0.3, -0.13), ncol=2, fontsize=7)
    ps.panel_label(ax, "a")

    # (b) variance: ElasticNet over split seeds; MLP over training seeds (split fixed at 42).
    ax = fig.add_subplot(gs[0, 1])
    mlp = pd.read_csv(OUT / "mlp_seeds.csv") if (OUT / "mlp_seeds.csv").exists() else None
    strips = []
    if var is not None and len(var):
        v = var[var.model == "ElasticNet"]
        strips.append(("ElasticNet\nsplit seed 0-9", v.loc[v.random_state != ka.GRAPHAGE_SEED, "mae"],
                       v.loc[v.random_state == ka.GRAPHAGE_SEED, "mae"]))
    if mlp is not None and len(mlp):
        strips.append(("AltumAge-style MLP\ntraining seed 0-9\n(split seed 42)", mlp["mae"], None))
    rng = np.random.default_rng(0)
    vals = []
    for k, (label, m, m42) in enumerate(strips):
        ax.scatter(k + rng.uniform(-0.1, 0.1, len(m)), m, s=30, color=ps.BLUE, edgecolors=ps.SURFACE,
                   linewidths=0.8, zorder=3, label="one fit" if k == 0 else None)
        if m42 is not None and len(m42):
            ax.scatter([k + 0.24], m42, s=44, marker="D", color=ps.ORANGE, edgecolors=ps.SURFACE, zorder=4,
                       label="split seed 42 (GraphAge's)")
        ax.hlines(m.mean(), k - 0.2, k + 0.2, color=ps.INK, lw=1.2, zorder=2)
        ax.text(k, m.max() + 0.06, f"mean {m.mean():.2f}, SD {m.std():.2f}\n{m.min():.2f}-{m.max():.2f}",
                ha="center", va="bottom", fontsize=7, color=ps.INK_2)
        vals += list(m) + ([] if m42 is None else list(m42))
    for name, short in (("GraphAge", "GraphAge, reported"), ("AltumAge (retrained)", "AltumAge, reported")):
        ax.axhline(REPORTED[name], color=ps.MUTED, lw=0.9, ls="--", zorder=1)
        nudge = -0.012 if name == "GraphAge" else 0.012  # keep the label off its line
        # centered in the gap between the two strips, where there are no dots
        ax.text((len(strips) - 1) / 2, REPORTED[name] + nudge, short, fontsize=6.3, color=ps.MUTED,
                va="top" if name == "GraphAge" else "bottom", ha="center")
    if strips:
        ax.set_xticks(range(len(strips)), [s_[0] for s_ in strips], fontsize=7.2)
        ax.set_xlim(-0.55, len(strips) - 0.45)
        ax.set_ylim(min(vals + [REPORTED["GraphAge"]]) - 0.15, max(vals) + 0.35)
        ax.legend(loc="lower left", fontsize=6.8)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Test MAE (years)")
    ax.set_title("Seed variance on the 80/20 split")
    ps.panel_label(ax, "b")

    # (c) within-study 5-fold CV vs leave-study-out, pooled MAE, mean +- SD over seeds.
    ax = fig.add_subplot(gs[0, 2])
    if cv is not None and len(cv):
        models = [m for m in ("ElasticNet", "LightGBM") if m in set(cv.model)]
        x = np.arange(len(models))
        w = 0.36
        for k, (protocol, label) in enumerate((("within", "Within-study 5-fold"), ("lso", "Leave-study-out 5-fold"))):
            g = cv[cv.protocol == protocol].groupby("model")["mae"].agg(["mean", "std", "count"]).reindex(models)
            xx = x + (k - 0.5) * (w + 0.04)
            color = ps.PROTOCOL_COLORS["random" if protocol == "within" else "lso"]
            ax.bar(xx, g["mean"], width=w, color=color, label=label)
            sd = g["std"].where(g["count"] > 1, 0).fillna(0)
            multi = (g["count"] > 1).to_numpy()  # no error bar for a single seed
            ax.errorbar(xx[multi], g["mean"][multi], yerr=sd[multi], fmt="none", ecolor=ps.INK, elinewidth=1,
                        capsize=2.5)
            for xi, mval, s, n in zip(xx, g["mean"], sd, g["count"]):
                ax.text(xi, mval + s + 0.08, f"{mval:.2f}", ha="center", va="bottom", fontsize=7.5, color=ps.INK_2)
        ax.set_xticks(x, models)
        ax.grid(axis="x", visible=False)
        top = cv.groupby(["model", "protocol"])["mae"].mean().max()
        ax.set_ylim(0, top * 1.3)
        ax.set_ylabel("Pooled out-of-fold MAE (years)")
        ax.legend(loc="upper left", fontsize=7)
        n_seeds = cv.groupby("model")["seed"].nunique().to_dict()
        ax.set_title("Seen vs unseen studies, all 3,707 samples")
        ax.text(0.0, -0.13, "seeds: " + ", ".join(f"{m} {n}" for m, n in n_seeds.items()), transform=ax.transAxes,
                fontsize=6.8, color=ps.MUTED, va="top")
    ps.panel_label(ax, "c")

    fig.savefig(FIG)
    plt.close(fig)
    print("wrote", FIG)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", nargs="+", default=list(STEPS), choices=list(STEPS))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--n-alphas", type=int, default=40)
    ap.add_argument("--eps", type=float, default=1e-3, help="alpha_min / alpha_max of the ElasticNet path")
    ap.add_argument("--max-iter", type=int, default=5000, help="FISTA iterations per alpha")
    ap.add_argument("--lgbm-leaves", nargs="+", type=int, default=[7, 31])
    ap.add_argument("--lgbm-lr", type=float, default=0.05)
    ap.add_argument("--lgbm-rounds", type=int, default=4000)
    ap.add_argument("--lgbm-patience", type=int, default=200)
    ap.add_argument("--lgbm-jobs", type=int, default=8)
    ap.add_argument("--mlp-lrs", nargs="+", type=float, default=[2e-3, 5e-4])
    ap.add_argument("--mlp-regs", nargs="+", type=float, default=[1.0, 0.1], help="scale of AltumAge's penalties")
    ap.add_argument("--mlp-epochs", type=int, default=300)
    ap.add_argument("--mlp-batch", type=int, default=256)
    ap.add_argument("--mlp-eval-every", type=int, default=10)
    ap.add_argument("--mlp-seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--mlp-extra-seeds", nargs="+", type=int, default=list(range(10)),
                    help="training seeds for the mlp_seeds step")
    ap.add_argument("--variance-states", nargs="+", type=int, default=list(range(10)) + [42])
    ap.add_argument("--cv-seeds", nargs="+", type=int, default=[0, 1, 2], help="ElasticNet seeds for the cv step")
    ap.add_argument("--lgbm-cv-seeds", nargs="*", type=int, default=[0], help="LightGBM seeds for the cv step")
    ap.add_argument("--resume", action="store_true", help="skip variance/cv fits already saved")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    if set(args.steps) <= {"tables", "figure"}:  # no refitting: tables and figure from saved files
        if "tables" in args.steps:
            X, meta, table = ka.load_blood_studies()
            check_split(meta, ka.graphage_split(meta), table, X)
            summarize_main(meta)
        if "figure" in args.steps:
            make_figure()
        return
    t0 = time.time()
    X, meta, table = ka.load_blood_studies()
    print(f"loaded {X.shape} from {meta['file'].nunique()} studies in {time.time() - t0:.0f}s", flush=True)
    check_split(meta, ka.graphage_split(meta), table, X)
    cfg_path = OUT / "config.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    for step, fn in (("main", run_main), ("variance", run_variance), ("mlp_seeds", run_mlp_seeds), ("cv", run_cv)):
        if step in args.steps:
            ts = time.time()
            print(f"== {step}", flush=True)
            fn(X, meta, args)
            cfg[step] = {**vars(args), "runtime_min": round((time.time() - ts) / 60, 1),
                         "torch": torch.__version__, "date": time.strftime("%Y-%m-%d")}
            cfg_path.write_text(json.dumps(cfg, indent=2))
    if "tables" in args.steps and (OUT / "predictions_main.csv.gz").exists():
        summarize_main(meta)  # check_split above already rewrote the split tables
    if "figure" in args.steps:
        make_figure()


if __name__ == "__main__":
    main()
