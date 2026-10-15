"""P6: non-graph baselines on the exact rows of the GraphAge leave-study-out runs (P3).

reports/plan/protocol_p1.md section 6 fixes the rules: the baselines for P3-P5 are "fitted on the
same inner-train rows and chosen on the same validation rows as the published model". For each of
the 5 outer folds (the seed-0 LSO folds of our ElasticNet on the Kaggle data,
results/graphage_split/predictions_cv.csv.gz, protocol ``lso``, seed 0):

* test rows      = the studies in that fold;
* validation rows = study group 2 of 5 of the outer-training studies (``splits.group_folds``,
  seed 0), the same rows ``third_party/run_graphage.py --mode lso`` (``StudyKFold``) uses;
* inner-train rows = the other outer-training rows.

Every choice (penalty, leaves and rounds, learning rate, penalty scale, epoch) is made on the
validation rows only, and no model is refit on them, as in the GraphAge runs (the epoch with the
lowest validation MAE is kept there).

Models (all 20,318 CpGs; preprocessing fit on inner-train rows):
  enet  ElasticNet (l1_ratio 0.5) on the Horvath-transformed age, CpGs standardized with
        inner-train statistics; a 40-value penalty path on inner-train rows, the penalty with the
        lowest validation MSE (transformed age), as ``train_gnn.fit_enet``.
  lgbm  LightGBM on the transformed age (``baselines_graphage_split.fit_lgbm`` settings); for each
        ``--lgbm-leaves`` value, trained on inner-train rows with early stopping on the validation
        rows; the leaves value with the lowest validation MAE (years) and its best round.
  mlp   AltumAge-style MLP (``baselines_graphage_split.train_altum_mlp``): RobustScaler fit on
        inner-train rows, untransformed age. Each (lr, penalty scale) setting is trained once
        (seed 0) for ``--mlp-epochs`` epochs with the validation MAE every ``--mlp-eval-every``
        epochs, for the last weights and for the lowest-training-loss weights. The setting, restore
        choice and epoch count with the lowest validation MAE win (ties: restore, as AltumAge).
        Then seeds ``--mlp-seeds`` train that setting for that many epochs on inner-train rows;
        the seed ensemble is their mean.

Not here yet: Graph-EN on GraphAge's graph (needs the graph's edge list from the P3 runs).

Outputs (results/graphage_lso_baselines/):
  predictions.csv.gz  sample, dataset, age, model, seed, fold, split (val/test), pred
  fits.csv            one row per (model, seed, fold): sizes, choices, validation and test MAE
  metrics.csv         pooled test metrics over the 5 folds (all 3,707 samples) per model and seed,
                      with the study-macro MAE; also our earlier ElasticNet (outer-train rows,
                      inner 5-fold CV, refit; predictions_cv.csv.gz) as a reference
  metrics_by_study.csv  per-study test MAE and bias
  splits.csv          sample, dataset, fold, role (inner_train / val / test) for every outer fold
  settings.json       the fit settings (a --resume with other values stops)
  p3_rows_checked.json  the P3 prediction files whose val and test rows were compared (all matched)
  config.json

Run from ``Agent/``::

    C:/venvs/cs224w/Scripts/python.exe src/baselines_graphage_lso.py --device cpu
    C:/venvs/cs224w/Scripts/python.exe src/baselines_graphage_lso.py --device cpu --resume
    C:/venvs/cs224w/Scripts/python.exe src/baselines_graphage_lso.py --steps tables   # no refits
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import kaggle_altumage as ka
from baseline_elasticnet import prepare_design
from baselines_graphage_split import metrics_row, train_altum_mlp, wait_for_gpu, wait_for_ram
from config import ADULT_AGE, RESULTS_DIR
from data import horvath_inverse, horvath_transform
from enet_gpu import alpha_grid, enet_path
from splits import group_folds

OUT = RESULTS_DIR / "graphage_lso_baselines"
CV_PRED = RESULTS_DIR / "graphage_split" / "predictions_cv.csv.gz"
P3_DIR = RESULTS_DIR / "third_party" / "graphage_lso"
MODELS = ("enet", "lgbm", "mlp")
LABELS = {"enet": "ElasticNet", "lgbm": "LightGBM", "mlp": "AltumAge-style MLP"}
INNER_FOLDS, INNER_SEED, VAL_GROUP = 5, 0, 2      # as run_graphage.StudyKFold / desired_fold=2
# Settings that change the fits; a --resume must use the same values as the saved fits.
FIT_SETTINGS = ("device", "n_alphas", "eps", "max_iter", "lgbm_leaves", "lgbm_lr", "lgbm_rounds", "lgbm_patience",
                "mlp_lrs", "mlp_regs", "mlp_epochs", "mlp_batch", "mlp_eval_every", "mlp_seeds")


# --------------------------------------------------------------------------
# Splits
# --------------------------------------------------------------------------

def outer_folds(path=CV_PRED) -> pd.DataFrame:
    """Sample -> dataset, outer fold: the seed-0 LSO folds of our ElasticNet (as run_graphage)."""
    p = pd.read_csv(path, usecols=["sample", "dataset", "model", "protocol", "seed", "fold"])
    p = p[(p.model == "ElasticNet") & (p.protocol == "lso") & (p.seed == 0)]
    out = p.drop_duplicates("sample").set_index("sample")[["dataset", "fold"]]
    out.index = out.index.astype(str)
    if len(out) != len(p) or out.groupby("dataset").fold.nunique().max() != 1:
        raise RuntimeError(f"{path}: expected one fold per sample and per study")
    return out


def split_rows(datasets: np.ndarray, fold_of: np.ndarray, fold: int) -> dict[str, np.ndarray]:
    """Row positions of the inner-train, validation and test rows of one outer fold.

    Validation = study group ``VAL_GROUP`` of ``group_folds(outer-train studies, 5, seed 0)``.
    ``group_folds`` depends only on the studies and their sample counts (it sorts the labels), so
    the groups do not depend on the row order (run_graphage uses the notebook's load order).
    """
    te = np.flatnonzero(fold_of == fold)
    tr = np.flatnonzero(fold_of != fold)
    g = group_folds(datasets[tr], INNER_FOLDS, seed=INNER_SEED)
    return {"inner_train": tr[g != VAL_GROUP], "val": tr[g == VAL_GROUP], "test": te}


def check_against_p3(sample_ids: np.ndarray, rows: dict[str, np.ndarray], fold: int) -> list[str]:
    """Compare our validation and test rows with any finished P3 run of this fold (same rows needed)."""
    notes = []
    for path in sorted(P3_DIR.glob(f"predictions_f{fold}_*.csv.gz")):
        p = pd.read_csv(path, usecols=["sample", "split"])
        p["sample"] = p["sample"].astype(str)
        for role, split in (("val", "val"), ("test", "test")):
            theirs = set(p.loc[p.split == split, "sample"])
            ours = set(sample_ids[rows[role]])
            if theirs != ours:
                raise RuntimeError(f"{path.name}: {role} rows differ from P3's ({len(ours)} vs {len(theirs)})")
        notes.append(path.name)
    return notes


# --------------------------------------------------------------------------
# Models: each takes X, ages, the three row sets, and returns
# ({seed: {"val": pred, "test": pred}}, info) with predictions in years.
# --------------------------------------------------------------------------

def fit_enet(X, age, rows, args):
    """ElasticNet path on inner-train rows; the penalty with the lowest validation MSE (transformed age)."""
    wait_for_gpu(args)
    tr, va, te = rows["inner_train"], rows["val"], rows["test"]
    cols = np.arange(X.shape[1])
    fill = np.nanmean(X[tr], axis=0)
    A_tr, center, scale = prepare_design(X, tr, cols, fill, device=args.device)
    A_va, _, _ = prepare_design(X, va, cols, fill, center, scale, device=args.device)
    A_te, _, _ = prepare_design(X, te, cols, fill, center, scale, device=args.device)
    y_tr, y_va = horvath_transform(age[tr], ADULT_AGE), horvath_transform(age[va], ADULT_AGE)
    y_mean = float(y_tr.mean())
    yc = torch.as_tensor(y_tr - y_mean, dtype=A_tr.dtype, device=A_tr.device)
    alphas = alpha_grid(A_tr, yc, 0.5, args.eps, args.n_alphas)
    coefs, iters, gaps, conv = enet_path(A_tr, yc, alphas, 0.5, tol=1e-4, max_iter=args.max_iter)
    pv = (A_va @ coefs.T).cpu().numpy() + y_mean                      # (n_val, n_alphas)
    mse = ((pv - y_va[:, None]) ** 2).mean(axis=0)
    best = int(np.argmin(mse))
    w = coefs[best]
    pred = {"val": horvath_inverse(pv[:, best], ADULT_AGE),
            "test": horvath_inverse((A_te @ w).cpu().numpy() + y_mean, ADULT_AGE)}
    info = {"alpha": float(alphas[best]), "alpha_index": best, "alpha_at_grid_edge": best in (0, len(alphas) - 1),
            "n_nonzero": int((w != 0).sum()), "fits_not_converged": int(np.sum(~np.asarray(conv))),
            "train_mae": float(np.mean(np.abs(horvath_inverse((A_tr @ w).cpu().numpy() + y_mean, ADULT_AGE)
                                              - age[tr])))}
    del A_tr, A_va, A_te, coefs
    if args.device == "cuda":
        torch.cuda.empty_cache()
    return {0: pred}, info


def fit_lgbm(X, age, rows, args, seed=0):
    """LightGBM trained on inner-train rows, early stopping and leaves chosen on the validation rows."""
    import lightgbm as lgb

    wait_for_ram(args)
    tr, va, te = rows["inner_train"], rows["val"], rows["test"]
    y_tr, y_va = horvath_transform(age[tr], ADULT_AGE), horvath_transform(age[va], ADULT_AGE)
    base = dict(objective="regression", learning_rate=args.lgbm_lr, min_data_in_leaf=20, bagging_fraction=0.8,
                bagging_freq=1, feature_fraction=0.3, lambda_l2=1.0, num_threads=args.lgbm_jobs, verbose=-1,
                seed=seed, max_bin=63)
    d_tr = lgb.Dataset(X[tr], y_tr, params={"max_bin": 63}, free_raw_data=False)
    d_va = lgb.Dataset(X[va], y_va, reference=d_tr)
    best, val_mae = None, {}
    for leaves in args.lgbm_leaves:
        booster = lgb.train({**base, "num_leaves": leaves}, d_tr, num_boost_round=args.lgbm_rounds,
                            valid_sets=[d_va], callbacks=[lgb.early_stopping(args.lgbm_patience, verbose=False)])
        p = horvath_inverse(booster.predict(X[va], num_iteration=booster.best_iteration), ADULT_AGE)
        val_mae[leaves] = float(np.mean(np.abs(p - age[va])))
        if best is None or val_mae[leaves] < val_mae[best[0]]:
            best = (leaves, booster)
    leaves, booster = best
    it = booster.best_iteration
    pred = {"val": horvath_inverse(booster.predict(X[va], num_iteration=it), ADULT_AGE),
            "test": horvath_inverse(booster.predict(X[te], num_iteration=it), ADULT_AGE)}
    # Early stopping cannot have fired if fewer than --lgbm-patience rounds followed the best one.
    info = {"num_leaves": leaves, "rounds": int(it), "cap_may_bind": int(it) + args.lgbm_patience > args.lgbm_rounds,
            "val_mae_all": json.dumps({str(k): round(v, 4) for k, v in val_mae.items()})}
    return {seed: pred}, info


def robust_scale3(X, tr, va, te):
    """RobustScaler (median, IQR) fit on inner-train rows; NaN -> 0 after scaling (AltumAge recipe)."""
    from sklearn.preprocessing import RobustScaler

    sc = RobustScaler().fit(X[tr])
    return [np.nan_to_num(sc.transform(X[r]).astype(np.float32)) for r in (tr, va, te)]


def fit_mlp(X, age, rows, args):
    """AltumAge-style MLP: setting, restore choice and epoch count on the validation rows; then seeds."""
    wait_for_gpu(args)
    tr, va, te = rows["inner_train"], rows["val"], rows["test"]
    Z_tr, Z_va, Z_te = robust_scale3(X, tr, va, te)
    grid = []
    for lr in args.mlp_lrs:
        for reg in args.mlp_regs:
            _, curve = train_altum_mlp(Z_tr, age[tr], args.mlp_epochs, lr, reg, 0, args, Z_va, age[va])
            for epoch, mae_last, mae_restore, _ in curve:
                grid.append({"lr": lr, "reg": reg, "epochs": epoch, "restore_best_loss": False, "val_mae": mae_last})
                grid.append({"lr": lr, "reg": reg, "epochs": epoch, "restore_best_loss": True,
                             "val_mae": mae_restore})
    grid = pd.DataFrame(grid).sort_values(["val_mae", "restore_best_loss", "epochs"], ascending=[True, False, True])
    best = grid.iloc[0]
    preds, loss_epochs = {}, {}
    for s in args.mlp_seeds:
        model, _ = train_altum_mlp(Z_tr, age[tr], int(best.epochs), float(best.lr), float(best.reg), s, args,
                                   restore_best_loss=bool(best.restore_best_loss))
        with torch.no_grad():
            preds[s] = {k: model(torch.as_tensor(Z, device=args.device)).cpu().numpy().astype(np.float64)
                        for k, Z in (("val", Z_va), ("test", Z_te))}
        loss_epochs[s] = int(model.best_loss_epoch)
    info = {"lr": float(best.lr), "reg": float(best.reg), "epochs": int(best.epochs),
            "restore_best_loss": bool(best.restore_best_loss), "val_mae_selection_run": float(best.val_mae),
            "best_loss_epoch": json.dumps(loss_epochs)}
    if args.device == "cuda":
        torch.cuda.empty_cache()
    return preds, info


FITS = {"enet": fit_enet, "lgbm": fit_lgbm, "mlp": fit_mlp}


# --------------------------------------------------------------------------
# Steps
# --------------------------------------------------------------------------

def run_fits(X, meta, args, out_dir: Path) -> None:
    age = meta["age"].to_numpy(dtype=np.float64)
    datasets = meta["dataset"].astype(str).to_numpy()
    ids = meta.index.astype(str).to_numpy()
    folds = outer_folds()
    if set(ids) != set(folds.index) or len(ids) != len(folds):
        raise RuntimeError(f"loaded samples ({len(ids)}) differ from the fold file's ({len(folds)})")
    if not (folds.loc[ids, "dataset"].astype(str).to_numpy() == datasets).all():
        raise RuntimeError("dataset labels differ between the loaded rows and the fold file")
    fold_of = folds.loc[ids, "fold"].to_numpy()

    pred_path, fit_path, set_path = out_dir / "predictions.csv.gz", out_dir / "fits.csv", out_dir / "settings.json"
    settings = {k: getattr(args, k) for k in FIT_SETTINGS}
    preds, fits = [], []
    if args.resume and fit_path.exists():
        saved = json.loads(set_path.read_text()) if set_path.exists() else None
        if saved != json.loads(json.dumps(settings)):
            raise SystemExit(f"--resume with other fit settings than the saved fits ({set_path}): {saved} vs {settings}")
        fits = pd.read_csv(fit_path).to_dict("records")
    done = {(r["model"], r["fold"]) for r in fits}
    if done and pred_path.exists():
        # Keep only the rows of finished fits (a stop between the two checkpoint writes leaves extra rows).
        prev = pd.read_csv(pred_path, float_precision="round_trip")
        inv = {v: k for k, v in LABELS.items()}
        preds = [prev[[(inv[m], f) in done for m, f in zip(prev.model, prev.fold)]]]
    set_path.write_text(json.dumps(settings, indent=2))
    split_all = {int(f): split_rows(datasets, fold_of, f) for f in np.unique(fold_of)}
    pd.concat([pd.DataFrame({"sample": ids[r], "dataset": datasets[r], "fold": f, "role": role})
               for f, rows in split_all.items() for role, r in rows.items()],
              ignore_index=True).to_csv(out_dir / "splits.csv", index=False)
    for fold in args.folds:
        rows = split_all[fold]
        p3 = check_against_p3(ids, rows, fold)
        sizes = {f"n_{k}": len(v) for k, v in rows.items()}
        sizes.update({f"n_{k}_studies": int(len(np.unique(datasets[v]))) for k, v in rows.items()})
        print(f"fold {fold}: " + ", ".join(f"{k} {v}" for k, v in sizes.items())
              + (f"; same rows as P3 {p3}" if p3 else ""), flush=True)
        for model in args.models:
            if (model, fold) in done:
                continue
            t0 = time.time()
            out, info = FITS[model](X, age, rows, args)
            for seed, pr in out.items():
                for split, p in pr.items():
                    r = rows[split]
                    preds.append(pd.DataFrame({"sample": ids[r], "dataset": datasets[r], "age": age[r],
                                               "model": LABELS[model], "seed": seed, "fold": fold, "split": split,
                                               "pred": p}))
                fits.append({"model": model, "seed": seed, "fold": fold, **sizes,
                             "val_mae": float(np.mean(np.abs(pr["val"] - age[rows["val"]]))),
                             "test_mae": float(np.mean(np.abs(pr["test"] - age[rows["test"]]))),
                             "time_s": round(time.time() - t0, 1), **info})
            print(f"  {LABELS[model]:20s} fold {fold}: done in {time.time() - t0:.0f}s "
                  f"({len(out)} seed{'s' if len(out) > 1 else ''})", flush=True)
            # Checkpoint: predictions first, then fits (which mark the fit as done). Each file is
            # written under a temporary name and then renamed, so a stop never leaves a cut file.
            atomic_csv(pd.concat(preds, ignore_index=True), pred_path)
            atomic_csv(pd.DataFrame(fits), fit_path)


def atomic_csv(df: pd.DataFrame, path: Path) -> None:
    """Write ``df`` to ``path`` through a temporary file in the same folder."""
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False, compression="gzip" if path.suffix == ".gz" else None)
    os.replace(tmp, path)


def check_p3_rows(out_dir: Path) -> list[str]:
    """Compare splits.csv with every finished P3 run (val and test rows); returns the files that matched."""
    sp = pd.read_csv(out_dir / "splits.csv")
    sp["sample"] = sp["sample"].astype(str)
    checked = []
    for fold, g in sp.groupby("fold"):
        ids = g["sample"].to_numpy()
        rows = {role: np.flatnonzero(g.role.to_numpy() == role) for role in ("val", "test")}
        checked += check_against_p3(ids, rows, int(fold))
    if not checked:
        print("note: no P3 predictions yet; the P3 rows were not compared", flush=True)
    return checked


def summarize(out_dir: Path) -> pd.DataFrame:
    """Pooled test metrics per model and seed (plus the seed-ensemble MLP and the reference ElasticNet)."""
    pred = pd.read_csv(out_dir / "predictions.csv.gz", float_precision="round_trip")
    if pred.duplicated(["sample", "model", "seed", "fold", "split"]).any():
        raise RuntimeError("predictions.csv.gz has duplicate rows")
    test = pred[pred.split == "test"].copy()
    mlp = test[test.model == LABELS["mlp"]]
    if len(mlp):
        ens = (mlp.groupby(["sample", "fold"], as_index=False)
               .agg(dataset=("dataset", "first"), age=("age", "first"), pred=("pred", "mean"))
               .assign(model=LABELS["mlp"] + ", seed ensemble", seed=-1, split="test"))
        test = pd.concat([test, ens], ignore_index=True)
    ref = pd.read_csv(CV_PRED)
    ref = ref[(ref.model == "ElasticNet") & (ref.protocol == "lso") & (ref.seed == 0)]
    ref = ref.assign(model="ElasticNet (outer-train rows, inner 5-fold CV, refit)", split="test")
    test = pd.concat([test, ref[["sample", "dataset", "age", "model", "seed", "fold", "split", "pred"]]],
                     ignore_index=True)
    rows, by_study = [], []
    for (m, s), g in test.groupby(["model", "seed"]):
        study = g.groupby("dataset").apply(lambda d: np.mean(np.abs(d.pred - d.age)), include_groups=False)
        rows.append({"model": m, "seed": s, "n": len(g), "n_folds": g.fold.nunique(),
                     **metrics_row(g["age"], g["pred"]), "study_macro_mae": float(study.mean())})
        e = g.assign(abs_err=(g.pred - g.age).abs(), err=g.pred - g.age)
        by_study.append(e.groupby("dataset").agg(n=("age", "size"), mae=("abs_err", "mean"), bias=("err", "median"))
                        .reset_index().assign(model=m, seed=s))
    met = pd.DataFrame(rows)
    met.to_csv(out_dir / "metrics.csv", index=False)
    pd.concat(by_study, ignore_index=True).to_csv(out_dir / "metrics_by_study.csv", index=False)
    print(met.round(3).to_string(index=False))
    checked = check_p3_rows(out_dir)
    (out_dir / "p3_rows_checked.json").write_text(json.dumps(checked, indent=2))
    return met


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", nargs="+", default=["fit", "tables"], choices=["fit", "tables"])
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--n-alphas", type=int, default=40)
    ap.add_argument("--eps", type=float, default=1e-3, help="alpha_min / alpha_max of the ElasticNet path")
    ap.add_argument("--max-iter", type=int, default=5000, help="FISTA iterations per alpha")
    ap.add_argument("--lgbm-leaves", nargs="+", type=int, default=[7, 31])
    ap.add_argument("--lgbm-lr", type=float, default=0.05)
    ap.add_argument("--lgbm-rounds", type=int, default=4000)
    ap.add_argument("--lgbm-patience", type=int, default=200)
    ap.add_argument("--lgbm-jobs", type=int, default=4)
    ap.add_argument("--mlp-lrs", nargs="+", type=float, default=[2e-3, 5e-4])
    ap.add_argument("--mlp-regs", nargs="+", type=float, default=[1.0, 0.1], help="scale of AltumAge's penalties")
    ap.add_argument("--mlp-epochs", type=int, default=300)
    ap.add_argument("--mlp-batch", type=int, default=256)
    ap.add_argument("--mlp-eval-every", type=int, default=10)
    ap.add_argument("--mlp-seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--gpu-max-used-gb", type=float, default=11.0,
                    help="wait before a GPU fit while more GPU memory than this is in use (0 = never wait)")
    ap.add_argument("--gpu-poll-s", type=int, default=180)
    ap.add_argument("--min-free-ram-gb", type=float, default=0.0,
                    help="also wait before each fit while less RAM than this is free (0 = never wait)")
    ap.add_argument("--resume", action="store_true", help="keep the (model, fold) fits already saved")
    ap.add_argument("--out-dir", type=Path, default=OUT, help="output folder (another one for smoke runs)")
    args = ap.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    if "fit" in args.steps:
        t0 = time.time()
        X, meta, _ = ka.load_blood_studies()
        print(f"loaded {X.shape} from {meta['file'].nunique()} studies in {time.time() - t0:.0f}s", flush=True)
        run_fits(X, meta, args, out)
        (out / "config.json").write_text(json.dumps({**vars(args), "out_dir": str(out), "runtime_min": round((time.time() - t0) / 60, 1),
                                                     "torch": torch.__version__, "date": time.strftime("%Y-%m-%d")},
                                                    indent=2))
    if "tables" in args.steps:
        summarize(out)


if __name__ == "__main__":
    main()
