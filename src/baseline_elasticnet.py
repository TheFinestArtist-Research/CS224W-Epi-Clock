"""Step 5: Horvath-style ElasticNet clock, random split vs leave-study-out.

Pipeline for every outer fold (all statistics come from the training rows of
that fold only; the test fold is never used to choose anything):

1. Missing-rate filter: drop CpGs with more than ``--max-missing`` NaN in the
   training rows.
2. Screening: keep the ``--top-k`` CpGs with the largest |Pearson r| between
   the (mean-imputed) beta value and the transformed age of training rows.
3. Impute NaN with the training mean and standardize with training mean/SD
   (glmnet's default standardization, as in Horvath 2013).
4. ElasticNetCV (l1_ratio = 0.5, as in Horvath 2013) on the Horvath-transformed
   age F(age). The penalty strength is chosen by an inner 5-fold CV that
   follows the outer protocol: random inner folds for ``random``, inner
   leave-study-out folds for ``lso``.
5. Predict the test fold and map back to years with F^-1.

Outputs (results/elasticnet/):
  predictions.csv.gz    out-of-fold prediction per sample, protocol, and seed
  folds.csv             per-fold details (alpha, non-zero CpGs, errors, time)
  metrics_pooled.csv    metrics per protocol and seed (pooled OOF predictions)
  metrics_summary.csv   mean and SD over seeds, plus the LSO - random gap
  metrics_by_study.csv, metrics_by_age_group.csv, metrics_by_platform.csv,
  metrics_by_celltype.csv
  config.json
results/splits/outer_folds.csv  fold IDs, so later models reuse the same splits
figures/fig_elasticnet_baseline.png

Run from ``Agent/``::

    C:\\venvs\\cs224w\\Scripts\\python.exe src/baseline_elasticnet.py
    C:\\venvs\\cs224w\\Scripts\\python.exe src/baseline_elasticnet.py --quick   # one fold, smoke test
"""

from __future__ import annotations

import argparse
import json
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNetCV

from build_common_cpgs import load_common_matrix
from config import ADULT_AGE, FIGURES_DIR, N_OUTER_FOLDS, RESULTS_DIR, SEEDS
from data import horvath_inverse, horvath_transform
from metrics import grouped_metrics, regression_metrics
from splits import make_folds

OUT = RESULTS_DIR / "elasticnet"
SPLITS_OUT = RESULTS_DIR / "splits"
AGE_BINS = [0, 20, 40, 60, 200]
AGE_LABELS = ["<20", "20-40", "40-60", "60+"]
BULK = {"Whole blood", "PBMC", "PBL", "Buffy coat"}


def train_feature_stats(X: np.ndarray, rows: np.ndarray, y: np.ndarray,
                        chunk: int = 8192) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-CpG missing fraction, mean, and Pearson r with ``y`` on ``rows`` only.

    Works in column chunks so the full training matrix is never copied.
    NaNs are replaced by the column mean before computing r.
    """
    p = X.shape[1]
    miss = np.empty(p, dtype=np.float64)
    mean = np.empty(p, dtype=np.float64)
    corr = np.empty(p, dtype=np.float64)
    yc = (y - y.mean()).astype(np.float32)
    y_norm = float(np.sqrt(np.sum(yc.astype(np.float64) ** 2)))
    for j0 in range(0, p, chunk):
        j1 = min(j0 + chunk, p)
        block = X[rows, j0:j1]  # (n_train, chunk) float32 copy
        nan = np.isnan(block)
        n_obs = (~nan).sum(axis=0)
        miss[j0:j1] = nan.mean(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            m = np.where(n_obs > 0, np.nansum(block, axis=0, dtype=np.float64) / n_obs, np.nan)
        mean[j0:j1] = m
        block = np.where(nan, m.astype(np.float32), block) - m.astype(np.float32)  # impute, center
        cov = yc @ block
        sd = np.sqrt(np.einsum("ij,ij->j", block, block, dtype=np.float64))
        with np.errstate(invalid="ignore", divide="ignore"):
            corr[j0:j1] = np.where(sd > 0, cov / (sd * y_norm), 0.0)
    corr[~np.isfinite(corr)] = 0.0
    return miss, mean, corr


def prepare_design(X: np.ndarray, rows: np.ndarray, cols: np.ndarray, fill: np.ndarray,
                   center: np.ndarray | None = None, scale: np.ndarray | None = None):
    """Gather X[rows][:, cols] as float64, mean-impute, and standardize.

    ``fill`` is the training mean of each column. If ``center``/``scale`` are
    None they are computed from these rows (training call); pass the training
    values to transform test rows.
    """
    A = X[np.ix_(rows, cols)].astype(np.float64)
    nan = np.isnan(A)
    if nan.any():
        A[nan] = np.take(fill, np.nonzero(nan)[1])
    if center is None:
        center = A.mean(axis=0)
        scale = A.std(axis=0)
        scale[scale == 0] = 1.0
    A -= center
    A /= scale
    return A, center, scale


def run_fold(X, y_age, groups, tr, te, protocol, seed, fold, args):
    """Fit one outer fold. Returns (test predictions in years, info dict)."""
    t0 = time.time()
    y_tr = horvath_transform(y_age[tr], ADULT_AGE)
    miss, mean, corr = train_feature_stats(X, tr, y_tr)
    eligible = np.flatnonzero(miss <= args.max_missing)
    k = min(args.top_k, len(eligible))
    top = eligible[np.argsort(-np.abs(corr[eligible]), kind="stable")[:k]]
    cols = np.sort(top)
    t_screen = time.time() - t0

    A_tr, center, scale = prepare_design(X, tr, cols, mean[cols])
    A_te, _, _ = prepare_design(X, te, cols, mean[cols], center, scale)

    # Inner CV follows the outer protocol; its seed depends on (seed, fold).
    inner = make_folds(protocol, groups[tr], args.inner_folds, seed=1000 * seed + fold)
    inner_splits = [(np.flatnonzero(inner != f), np.flatnonzero(inner == f)) for f in range(args.inner_folds)]
    model = ElasticNetCV(l1_ratio=args.l1_ratio, n_alphas=args.n_alphas, eps=args.eps, cv=inner_splits,
                         max_iter=args.max_iter, tol=args.tol, n_jobs=args.n_jobs, selection="cyclic")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(A_tr, y_tr)
    n_conv_warn = sum(issubclass(w.category, ConvergenceWarning) for w in caught)

    pred_te = horvath_inverse(model.predict(A_te), ADULT_AGE)
    pred_tr = horvath_inverse(model.predict(A_tr), ADULT_AGE)
    info = {
        "protocol": protocol, "seed": seed, "fold": fold,
        "n_train": int(len(tr)), "n_test": int(len(te)),
        "n_train_studies": int(len(np.unique(groups[tr]))), "n_test_studies": int(len(np.unique(groups[te]))),
        "n_cpgs_eligible": int(len(eligible)), "n_cpgs_screened": int(k),
        "min_abs_r_screened": float(np.abs(corr[top]).min()),
        "alpha": float(model.alpha_), "alpha_at_grid_edge": bool(model.alpha_ in (model.alphas_.max(), model.alphas_.min())),
        "n_nonzero": int(np.sum(model.coef_ != 0)),
        "train_mae": float(np.mean(np.abs(pred_tr - y_age[tr]))),
        "test_mae": float(np.mean(np.abs(pred_te - y_age[te]))),
        "convergence_warnings": n_conv_warn,
        "time_screen_s": round(t_screen, 1), "time_total_s": round(time.time() - t0, 1),
    }
    return pred_te, info


def age_group(age: pd.Series) -> pd.Series:
    return pd.cut(age, AGE_BINS, labels=AGE_LABELS, right=False)


def summarize(pred: pd.DataFrame) -> None:
    """Write pooled, summary, and subset metric tables.

    Besides metrics on the pooled out-of-fold predictions, two study-level
    numbers are added per protocol and seed: the MAE averaged over studies
    (each study weighted equally) and the median over studies of |study bias|,
    which measures study-specific offsets (batch effects).
    """
    cols = ["mae", "medae", "bias", "mean_error", "rmse", "pearson_r", "study_macro_mae", "study_median_abs_bias"]
    pooled = grouped_metrics(pred, ["protocol", "seed"])
    per_study_seed = grouped_metrics(pred, ["protocol", "seed", "DatasetID"])
    per_study_seed.to_csv(OUT / "metrics_by_study_seed.csv", index=False)
    macro = per_study_seed.groupby(["protocol", "seed"]).agg(
        study_macro_mae=("mae", "mean"), study_median_abs_bias=("bias", lambda b: float(np.median(np.abs(b)))))
    pooled = pooled.merge(macro.reset_index(), on=["protocol", "seed"])
    pooled.to_csv(OUT / "metrics_pooled.csv", index=False)

    summ = pooled.groupby("protocol")[cols].agg(["mean", "std"])
    summ.columns = [f"{c}_{s}" for c, s in summ.columns]
    summ = summ.reindex(["random", "lso"])
    gap = {f"{c}_mean": summ.loc["lso", f"{c}_mean"] - summ.loc["random", f"{c}_mean"] for c in cols}
    # SD of the per-seed gap (seeds are paired by index, not by fold content)
    per_seed = pooled.pivot(index="seed", columns="protocol", values=cols)
    for c in cols:
        gap[f"{c}_std"] = float((per_seed[c]["lso"] - per_seed[c]["random"]).std())
    summ.loc["lso_minus_random"] = pd.Series(gap)
    summ.index.name = "protocol"
    summ.to_csv(OUT / "metrics_summary.csv")

    base = cols[:6]

    def subset(by: str, name: str) -> None:
        g = grouped_metrics(pred, ["protocol", "seed", by])
        g = g.groupby(["protocol", by], observed=True).agg(
            n=("n", "first"), **{f"{c}_mean": (c, "mean") for c in base}, **{f"{c}_std": (c, "std") for c in base})
        g.reset_index().to_csv(OUT / f"metrics_by_{name}.csv", index=False)

    subset("DatasetID", "study")
    subset("age_group", "age_group")
    subset("Platform", "platform")
    subset("cell_group", "celltype")


def make_figure(out_dir, path) -> None:
    """Scatter per protocol, metric comparison, and per-study MAE (random vs LSO)."""
    import matplotlib.pyplot as plt

    import plot_style as ps

    pred = pd.read_csv(out_dir / "predictions.csv.gz")
    pooled = pd.read_csv(out_dir / "metrics_pooled.csv")
    by_study = pd.read_csv(out_dir / "metrics_by_study.csv")
    seed0 = int(pred.seed.min())
    n_seeds = pooled.seed.nunique()
    ps.apply_style()
    fig = plt.figure(figsize=(12.5, 9.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 0.95], hspace=0.62, wspace=0.34)
    lim = (-2, 105)

    def pm(m: pd.Series, fmt: str) -> str:
        return f"{m.mean():{fmt}}" + (f" ± {m.std():.2f}" if n_seeds > 1 else "")

    # (a, b) predicted vs true age for one seed.
    for k, protocol in enumerate(["random", "lso"]):
        ax = fig.add_subplot(gs[0, k])
        d = pred[(pred.protocol == protocol) & (pred.seed == seed0)]
        ax.plot([0, 100], [0, 100], color=ps.INK_2, lw=1, zorder=1)
        ax.scatter(d.age, d.pred, s=5, color=ps.PROTOCOL_COLORS[protocol], alpha=0.28, linewidths=0,
                   rasterized=True, zorder=2)
        m = pooled[pooled.protocol == protocol]
        txt = (f"MAE    {pm(m.mae, '.2f')}\nMedAE  {pm(m.medae, '.2f')}\nBias   {pm(m.bias, '+.2f')}\n"
               f"r      {m.pearson_r.mean():.3f}")
        ax.text(0.04, 0.96, txt, transform=ax.transAxes, va="top", ha="left", fontsize=7.8, color=ps.INK,
                family="monospace", bbox=dict(boxstyle="round,pad=0.45", fc=ps.SURFACE, ec=ps.GRID, lw=0.8))
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_aspect("equal")
        ax.set_xlabel("Chronological age (years)")
        ax.set_ylabel("Predicted age (years)")
        ax.set_title(ps.PROTOCOL_LABELS[protocol])
        ps.panel_label(ax, "ab"[k])

    # (c) metric comparison, mean ± SD over seeds.
    ax = fig.add_subplot(gs[0, 2])
    metrics = [("mae", "MAE"), ("medae", "Median\nAE"), ("bias", "Bias"), ("study_median_abs_bias", "Median\n|study bias|")]
    x = np.arange(len(metrics))
    w = 0.36
    top = 0.0
    for k, protocol in enumerate(["random", "lso"]):
        m = pooled[pooled.protocol == protocol]
        means = np.array([m[c].mean() for c, _ in metrics])
        sds = np.array([m[c].std() if n_seeds > 1 else 0.0 for c, _ in metrics])
        xx = x + (k - 0.5) * (w + 0.04)
        ax.bar(xx, means, width=w, color=ps.PROTOCOL_COLORS[protocol], label=ps.PROTOCOL_LABELS[protocol])
        ax.errorbar(xx, means, yerr=sds, fmt="none", ecolor=ps.INK, elinewidth=1, capsize=2.5)
        for xi, v, sd in zip(xx, means, sds):
            ax.text(xi, v + sd + 0.12 if v >= 0 else v - sd - 0.12, f"{v:.1f}", ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=7, color=ps.INK_2)
        top = max(top, (means + sds).max())
    ax.axhline(0, color=ps.AXIS, lw=0.8)
    ax.set_xticks(x, [label for _, label in metrics], fontsize=7.5)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Years")
    ax.set_ylim(min(0, ax.get_ylim()[0]), top * 1.3)
    ax.set_title(f"Error metrics (mean ± SD, {n_seeds} seeds)")
    ax.legend(loc="upper left", fontsize=7)
    ps.panel_label(ax, "c")

    # (d) per-study MAE, random vs leave-study-out (dumbbell), sorted by LSO MAE.
    ax = fig.add_subplot(gs[1, :])
    s = by_study.pivot(index="DatasetID", columns="protocol", values="mae_mean")
    n = by_study.groupby("DatasetID")["n"].first()
    order = s.sort_values("lso", ascending=False).index
    xx = np.arange(len(order))
    ax.vlines(xx, s.loc[order, "random"], s.loc[order, "lso"], color=ps.GRID, lw=2.5, zorder=1)
    for protocol in ["random", "lso"]:
        ax.scatter(xx, s.loc[order, protocol], s=30, color=ps.PROTOCOL_COLORS[protocol], edgecolors=ps.SURFACE,
                   linewidths=1, zorder=3, label=ps.PROTOCOL_LABELS[protocol])
    ax.set_xticks(xx, [f"{d} ({n[d]})" for d in order], rotation=90, fontsize=6.5)
    ax.set_xlim(-0.8, len(order) - 0.2)
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, s.max().max() * 1.1)
    ax.set_ylabel("MAE (years), mean over seeds")
    ratio = (s["lso"] / s["random"]).median()
    ax.set_title(f"Per-study MAE (study, n samples); median LSO/random ratio = {ratio:.2f}")
    ax.legend(loc="upper right")
    ps.panel_label(ax, "d")

    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--protocols", nargs="+", default=["random", "lso"])
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--n-folds", type=int, default=N_OUTER_FOLDS)
    ap.add_argument("--inner-folds", type=int, default=5)
    ap.add_argument("--top-k", type=int, default=10_000, help="CpGs kept after correlation screening")
    ap.add_argument("--max-missing", type=float, default=0.10, help="max NaN fraction in training rows")
    ap.add_argument("--l1-ratio", type=float, default=0.5)
    ap.add_argument("--n-alphas", type=int, default=40)
    ap.add_argument("--eps", type=float, default=1e-3, help="alpha_min / alpha_max of the path")
    ap.add_argument("--max-iter", type=int, default=5000)
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--n-jobs", type=int, default=5, help="threads for the inner CV")
    ap.add_argument("--quick", action="store_true", help="smoke test: first seed, first fold of each protocol")
    ap.add_argument("--out-tag", default="", help="suffix for the output folder (e.g. _k5000)")
    ap.add_argument("--plot-only", action="store_true", help="redraw the figure from saved results")
    args = ap.parse_args()

    global OUT
    OUT = RESULTS_DIR / f"elasticnet{args.out_tag}{'_quick' if args.quick else ''}"
    OUT.mkdir(parents=True, exist_ok=True)
    SPLITS_OUT.mkdir(parents=True, exist_ok=True)
    fig_path = FIGURES_DIR / f"fig_elasticnet_baseline{args.out_tag}{'_quick' if args.quick else ''}.png"
    if args.plot_only:
        make_figure(OUT, fig_path)
        return

    t0 = time.time()
    X, cpgs, samples = load_common_matrix()
    print(f"loaded X {X.shape} in {time.time() - t0:.0f}s", flush=True)
    age = samples["Age"].to_numpy(dtype=np.float64)
    groups = samples["DatasetID"].to_numpy()

    # Outer folds for every protocol and seed (saved for reuse by other models).
    folds = pd.DataFrame(index=samples.index)
    folds["DatasetID"] = groups
    for protocol in ("random", "lso"):
        for seed in SEEDS:
            folds[f"{protocol}_s{seed}"] = make_folds(protocol, groups, args.n_folds, seed)
    folds.to_csv(SPLITS_OUT / "outer_folds.csv")
    for c in folds.columns[1:]:  # sanity: leave-study-out folds never share a study
        if c.startswith("lso"):
            assert folds.groupby("DatasetID")[c].nunique().max() == 1

    pred_rows, infos = [], []
    seeds = args.seeds[:1] if args.quick else args.seeds
    for protocol in args.protocols:
        for seed in seeds:
            f_ids = folds[f"{protocol}_s{seed}"].to_numpy()
            for fold in (range(1) if args.quick else range(args.n_folds)):
                tr, te = np.flatnonzero(f_ids != fold), np.flatnonzero(f_ids == fold)
                pred, info = run_fold(X, age, groups, tr, te, protocol, seed, fold, args)
                infos.append(info)
                print(f"{protocol:6s} seed {seed} fold {fold}: test MAE {info['test_mae']:.2f} "
                      f"(train {info['train_mae']:.2f}), alpha {info['alpha']:.4g}, "
                      f"{info['n_nonzero']} CpGs, {info['time_total_s']:.0f}s", flush=True)
                pred_rows.append(pd.DataFrame({"SampleID": samples.index[te], "protocol": protocol, "seed": seed,
                                               "fold": fold, "pred": pred}))
                pd.DataFrame(infos).to_csv(OUT / "folds.csv", index=False)  # checkpoint

    pred = pd.concat(pred_rows, ignore_index=True)
    pred = pred.merge(samples[["DatasetID", "Platform", "CellType", "Age"]].rename(columns={"Age": "age"}),
                      left_on="SampleID", right_index=True)
    pred["age_group"] = age_group(pred["age"])
    pred["cell_group"] = np.where(pred["CellType"].isin(BULK), "bulk blood", "sorted cells")
    pred.to_csv(OUT / "predictions.csv.gz", index=False)
    summarize(pred)
    config = {k: v for k, v in vars(args).items()}
    config.update(n_samples=int(len(samples)), n_cpgs_common=int(len(cpgs)), adult_age=ADULT_AGE,
                  runtime_min=round((time.time() - t0) / 60, 1))
    (OUT / "config.json").write_text(json.dumps(config, indent=2))
    print(pd.read_csv(OUT / "metrics_summary.csv").to_string(index=False))
    make_figure(OUT, fig_path)
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
