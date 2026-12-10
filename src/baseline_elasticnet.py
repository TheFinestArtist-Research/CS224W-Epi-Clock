"""Step 5: Horvath-style ElasticNet clock, random split vs leave-study-out.

Pipeline for every outer fold. All statistics come from the training rows of
that fold; the test fold is never used to choose anything.

1. Inner folds: 5 folds of the outer-training rows that follow the outer
   protocol (random over donors for ``random``, whole studies for ``lso``).
2. Screening, nested: for the outer-training rows AND for each inner-training
   subset separately, drop CpGs with more than ``--max-missing`` NaN, then keep
   the ``--top-k`` CpGs with the largest |Pearson r| between the mean-imputed
   beta value and the transformed age. Each inner fold may only use its own
   screened CpGs, so the inner CV error is honest and the penalty is not tuned
   on CpGs that were picked with the inner validation labels.
3. Impute NaN with the outer-training mean and standardize with the
   outer-training mean/SD (glmnet's default standardization, as in Horvath 2013).
   These steps use no labels.
4. ElasticNet (l1_ratio = 0.5, as in Horvath 2013) on the Horvath-transformed
   age F(age), with the penalty chosen by the inner CV (lowest mean MSE over a
   40-value alpha grid), then refit on all outer-training rows using the
   outer-screened CpGs. Solver: ``enet_gpu.ElasticNetCVGPU`` (scikit-learn's
   objective, alpha grid, and duality-gap stopping rule, solved on the GPU;
   checked against scikit-learn in tests/ and src/validate_enet_gpu.py).
5. Predict the test fold and map back to years with F^-1.

Outputs (results/elasticnet/):
  predictions.csv.gz    out-of-fold prediction per sample, protocol, and seed
  folds.csv             per-fold details (alpha, non-zero CpGs, errors, time)
  metrics_pooled.csv    metrics per protocol and seed (pooled OOF predictions)
  metrics_summary.csv   mean and SD over seeds, plus the LSO - random gap
  metrics_by_study.csv, metrics_by_study_seed.csv, metrics_by_age_group.csv,
  metrics_by_platform.csv, metrics_by_celltype.csv, config.json
results/splits/outer_folds.csv  fold IDs (canonical 5-fold setup), reused by later models.
  Frozen: written only when missing. A rerun checks that its folds equal the saved
  ones and stops if they differ (``src/extend_folds.py`` adds seeds).
figures/fig_elasticnet_baseline.png

A run stops before it loads any data if its output folder (or its figure) already holds
outputs of an earlier run, e.g. the tracked results/elasticnet/ with the default empty
--out-tag: pick a new --out-tag, redraw only the figure with --plot-only, or replace the
old outputs with --overwrite (a rerun of the run in LOG.md step 5 needs ``--overwrite``).
There is no --resume: a stopped run starts again with --overwrite.

Run from the repo root, with your own tag (``_<initials>_<topic>``)::

    python src/baseline_elasticnet.py --out-tag _<initials>_<topic>
    python src/baseline_elasticnet.py --quick --out-tag _<initials>_<topic>   # one fold, smoke test

``--device`` defaults to "cuda" when PyTorch sees an NVIDIA GPU, else "cpu".
"""

from __future__ import annotations

import argparse
import io
import json
import time

import numpy as np
import pandas as pd
import torch

from build_common_cpgs import load_common_matrix
from config import ADULT_AGE, FIGURES_DIR, N_OUTER_FOLDS, RESULTS_DIR, SEEDS, default_device
from data import donor_ids, horvath_inverse, horvath_transform, study_groups
from enet_gpu import ElasticNetCVGPU
from memmap_pages import release_pages
from metrics import grouped_metrics
from splits import make_folds

OUT = RESULTS_DIR / "elasticnet"
SPLITS_OUT = RESULTS_DIR / "splits"
AGE_BINS = [0, 20, 40, 60, 200]
AGE_LABELS = ["<20", "20-40", "40-60", "60+"]
BULK = {"Whole blood", "PBMC", "PBL", "Buffy coat"}
PROTOCOLS = ("random", "lso")


def nested_feature_stats(X, rows: np.ndarray, y: np.ndarray, inner: np.ndarray, chunk: int = 8192,
                         device=None, transform=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-CpG statistics for the outer-training rows and every inner-training subset.

    One pass over X in column chunks, computed on ``device`` (default: where X
    is; with X on the CPU and ``device="cuda"``, each chunk is copied to the GPU,
    so the full matrix never has to sit in GPU memory). For
    each inner fold f we sum, over the observed (non-NaN) entries of the rows in
    f: count, sum x, sum x^2, sum x*y, and sum y. The statistics of any union of
    folds are then sums of these. Subset s = all outer-training rows (index K) or
    all rows except inner fold k (index k < K).

    Pearson r is computed after mean imputation within the subset, i.e. imputed
    entries add nothing to the covariance or the variance:
        cov = sum_obs (x - m)(y - ybar),  var_x = sum_obs (x - m)^2,
        var_y = sum_all (y - ybar)^2,      m = mean of observed x in the subset.

    Args:
        X: full matrix (n_samples, p), float32 numpy array or torch tensor, NaN = missing.
        rows: outer-training row indices into X.
        y: target for ``rows`` (transformed age).
        inner: inner fold id (0..K-1) for each of ``rows``.
        transform: optional callable (block, rows) -> block applied to every
            (rows x chunk) block after reading, e.g. a per-sample normalization.

    Returns (numpy arrays):
        miss (K+1, p): missing fraction per subset.
        mean (p,): mean of observed values over all outer-training rows.
        corr (K+1, p): Pearson r per subset (0 for constant or empty columns).
    """
    Xt = X if isinstance(X, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(X))
    dev, f64 = (Xt.device if device is None else torch.device(device)), torch.float64
    K = int(inner.max()) + 1
    n, p = len(rows), Xt.shape[1]
    rows_x = torch.as_tensor(rows, device=Xt.device)
    onehot = torch.zeros(n, K, dtype=f64, device=dev)
    onehot[torch.arange(n, device=dev), torch.as_tensor(inner, device=dev)] = 1.0
    yv = torch.as_tensor(y, dtype=f64, device=dev)
    oy = onehot * yv[:, None]                       # (n, K): y in its own fold's column
    N, Sx, Sxx, Sxy, Sy = (torch.zeros(K, p, dtype=f64, device=dev) for _ in range(5))
    zero = torch.zeros((), dtype=f64, device=dev)
    for j0 in range(0, p, chunk):
        j1 = min(j0 + chunk, p)
        block = Xt[rows_x, j0:j1].to(dev, f64)      # (n, chunk)
        release_pages(X)
        if transform is not None:
            block = transform(block, rows)
        obs = ~torch.isnan(block)
        block = torch.where(obs, block, zero)
        obsf = obs.to(f64)
        N[:, j0:j1] = onehot.T @ obsf
        Sx[:, j0:j1] = onehot.T @ block
        Sxx[:, j0:j1] = onehot.T @ (block * block)
        Sxy[:, j0:j1] = oy.T @ block
        Sy[:, j0:j1] = oy.T @ obsf
    N, Sx, Sxx, Sxy, Sy = (t.cpu().numpy() for t in (N, Sx, Sxx, Sxy, Sy))
    onehot, oy, yv = onehot.cpu().numpy(), oy.cpu().numpy(), yv.cpu().numpy()
    n_fold = onehot.sum(0)                          # rows per inner fold
    y_fold, yy_fold = oy.sum(0), (oy * yv[:, None]).sum(0)

    def subset_stats(w: np.ndarray):
        """w: (K,) 0/1 weights choosing which inner folds form the subset."""
        n_s = w @ n_fold
        y_s, yy_s = w @ y_fold, w @ yy_fold
        ybar = y_s / n_s
        var_y = yy_s - n_s * ybar ** 2
        n_obs = w @ N
        sx, sxx, sxy, sy = w @ Sx, w @ Sxx, w @ Sxy, w @ Sy
        with np.errstate(invalid="ignore", divide="ignore"):
            m = sx / n_obs
            cov = sxy - m * sy - ybar * sx + n_obs * m * ybar
            var_x = sxx - n_obs * m ** 2
            r = cov / np.sqrt(var_x * var_y)
        r[~np.isfinite(r) | (var_x <= 1e-12 * np.maximum(sxx, 1e-300))] = 0.0
        return 1.0 - n_obs / n_s, m, r

    miss = np.empty((K + 1, p))
    corr = np.empty((K + 1, p))
    for k in range(K):
        w = np.ones(K)
        w[k] = 0.0
        miss[k], _, corr[k] = subset_stats(w)
    miss[K], mean, corr[K] = subset_stats(np.ones(K))
    return miss, mean, corr


def top_k(miss: np.ndarray, corr: np.ndarray, k: int, max_missing: float) -> np.ndarray:
    """Indices of the k CpGs with the largest |r| among those with miss <= max_missing."""
    eligible = np.flatnonzero(miss <= max_missing)
    order = np.argsort(-np.abs(corr[eligible]), kind="stable")
    return np.sort(eligible[order[:k]])


def prepare_design(X, rows: np.ndarray, cols: np.ndarray, fill: np.ndarray,
                   center=None, scale=None, device=None, transform=None):
    """Gather X[rows][:, cols] as float64, mean-impute, and standardize.

    ``fill`` is the training mean of each column. If ``center``/``scale`` are
    None they are computed from these rows (training call); pass the training
    values to transform test rows. Works on numpy arrays or torch tensors (CPU or
    GPU) and returns the same kind as ``X``, unless ``device`` is given: then the
    gathered block is moved there and torch tensors are returned.
    ``transform``: optional callable (block, rows) -> block applied to the raw
    gathered values before imputation (as in :func:`nested_feature_stats`).
    """
    as_numpy = not isinstance(X, torch.Tensor) and device is None
    Xt = X if isinstance(X, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(X))
    src = Xt.device
    dev = src if device is None else torch.device(device)
    if isinstance(X, np.memmap):
        # Blocks of 512 rows (about 370 MB each); the mapped pages are released after each block.
        rows_np, cols_t = np.asarray(rows), torch.as_tensor(cols)
        parts = []
        for i in range(0, len(rows_np), 512):
            parts.append(torch.from_numpy(np.asarray(X[rows_np[i:i + 512]])).index_select(1, cols_t))
            release_pages(X)
        A = torch.cat(parts or [torch.empty(0, len(cols_t))]).to(dev, torch.float64)
    else:
        # Columns first: gathering whole rows first would copy all 180k CpGs (GBs).
        A = Xt.index_select(1, torch.as_tensor(cols, device=src)).index_select(
            0, torch.as_tensor(rows, device=src)).to(dev, torch.float64)
    if transform is not None:
        A = transform(A, rows)
    fill_t = torch.as_tensor(fill, dtype=torch.float64, device=dev)
    A = torch.where(torch.isnan(A), fill_t.expand_as(A), A)
    if center is None:
        center = A.mean(dim=0)
        scale = A.std(dim=0, unbiased=False)
        scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    else:
        center = torch.as_tensor(center, dtype=torch.float64, device=dev)
        scale = torch.as_tensor(scale, dtype=torch.float64, device=dev)
    A = (A - center) / scale
    if as_numpy:
        return A.numpy(), center.numpy(), scale.numpy()
    return A, center, scale


def run_fold(X, y_age, studies, cohorts, donors, tr, te, protocol, seed, fold, args):
    """Fit one outer fold.

    ``studies`` (DatasetID) is used for reporting; ``cohorts`` (studies that
    share people merged) and ``donors`` define the inner folds.

    Returns:
        pred_te: test predictions in years.
        test_imputed: per test sample, the fraction of the model's CpGs that were
            missing and therefore imputed with the training mean.
        info: per-fold diagnostics (written to folds.csv).
    """
    t0 = time.time()
    y_tr = horvath_transform(y_age[tr], ADULT_AGE)
    # Inner CV follows the outer protocol; its seed depends on (seed, fold).
    inner = make_folds(protocol, cohorts[tr], donors[tr], args.inner_folds, seed=1000 * seed + fold)
    # The solver device; X itself may stay on the CPU (--x-device cpu). The values copied
    # to ``dev`` are the same either way, so the results do not depend on where X lives.
    dev = torch.device(args.device)
    miss, mean, corr = nested_feature_stats(X, tr, y_tr, inner, device=dev)
    K = args.inner_folds
    selected = [top_k(miss[s], corr[s], args.top_k, args.max_missing) for s in range(K + 1)]
    cols = np.unique(np.concatenate(selected))      # union; the solver masks per fold
    masks = np.stack([np.isin(cols, sel) for sel in selected], axis=1)   # (len(cols), K + 1)
    t_screen = time.time() - t0

    if dev.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    A_tr, center, scale = prepare_design(X, tr, cols, mean[cols], device=dev)
    A_te, _, _ = prepare_design(X, te, cols, mean[cols], center, scale, device=dev)
    inner_splits = [(np.flatnonzero(inner != f), np.flatnonzero(inner == f)) for f in range(K)]
    model = ElasticNetCVGPU(l1_ratio=args.l1_ratio, n_alphas=args.n_alphas, eps=args.eps, cv=inner_splits,
                            tol=args.tol, max_iter=args.max_iter, device=args.device)
    model.fit(A_tr, y_tr, feature_masks=masks)

    pred_te = horvath_inverse(model.predict(A_te), ADULT_AGE)
    pred_tr = horvath_inverse(model.predict(A_tr), ADULT_AGE)
    # How many of the model's CpGs were missing (imputed with the training mean,
    # i.e. contribute nothing) in each test sample.
    used = cols[model.coef_ != 0]
    if len(used):
        sub = X.index_select(1, torch.as_tensor(used, device=X.device)).index_select(
            0, torch.as_tensor(te, device=X.device))
        test_imputed = torch.isnan(sub).to(torch.float64).mean(dim=1).cpu().numpy()
    else:
        test_imputed = np.zeros(len(te))
    outer_sel = selected[K]
    inner_overlap = np.mean([len(np.intersect1d(s, outer_sel)) / len(outer_sel) for s in selected[:K]])
    best = int(np.argmin(np.abs(model.alphas_ - model.alpha_)))
    info = {
        "protocol": protocol, "seed": seed, "fold": fold,
        "n_train": int(len(tr)), "n_test": int(len(te)),
        "n_train_studies": int(len(np.unique(studies[tr]))), "n_test_studies": int(len(np.unique(studies[te]))),
        "n_cpgs_eligible": int((miss[K] <= args.max_missing).sum()), "n_cpgs_screened": int(len(outer_sel)),
        "n_cpgs_union": int(len(cols)), "inner_outer_screen_overlap": round(float(inner_overlap), 4),
        "min_abs_r_screened": float(np.abs(corr[K][outer_sel]).min()),
        "alpha": float(model.alpha_), "alpha_index": best,
        "alpha_at_grid_edge": bool(best in (0, len(model.alphas_) - 1)),
        "n_nonzero": int(np.sum(model.coef_ != 0)),
        "train_mae": float(np.mean(np.abs(pred_tr - y_age[tr]))),
        "test_mae": float(np.mean(np.abs(pred_te - y_age[te]))),
        "fits_not_converged": int(model.n_not_converged_),
        "max_rel_gap_not_converged": float(model.max_rel_gap_not_converged_),
        "final_rel_gap": float(model.final_gap_),
        "test_imputed_frac_mean": float(test_imputed.mean()),
        "gpu_peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev.type == "cuda" else 0.0,
        "time_screen_s": round(t_screen, 1), "time_total_s": round(time.time() - t0, 1),
    }
    return pred_te, test_imputed, info


def age_group(age: pd.Series) -> pd.Series:
    return pd.cut(age, AGE_BINS, labels=AGE_LABELS, right=False)


def summarize(pred: pd.DataFrame) -> None:
    """Write pooled, summary, and subset metric tables.

    Besides metrics on the pooled out-of-fold predictions, two study-level
    numbers are added per protocol and seed: the MAE averaged over studies
    (each study weighted equally) and the median over studies of |study bias|.
    The second mixes study offsets (batch effects) with regression to the mean
    (studies differ in age range, and penalized clocks have slope < 1) and
    small-study noise, so compare it between protocols rather than read it as a
    pure batch effect.
    """
    cols = ["mae", "medae", "bias", "mean_error", "rmse", "pearson_r", "study_macro_mae", "study_median_abs_bias"]
    pooled = grouped_metrics(pred, ["protocol", "seed"])
    per_study_seed = grouped_metrics(pred, ["protocol", "seed", "DatasetID"])
    per_study_seed.to_csv(OUT / "metrics_by_study_seed.csv", index=False)
    macro = per_study_seed.groupby(["protocol", "seed"]).agg(
        study_macro_mae=("mae", "mean"), study_median_abs_bias=("bias", lambda b: float(np.median(np.abs(b)))))
    pooled = pooled.merge(macro.reset_index(), on=["protocol", "seed"])
    pooled.to_csv(OUT / "metrics_pooled.csv", index=False)

    present = [p for p in PROTOCOLS if p in set(pooled.protocol)]
    summ = pooled.groupby("protocol")[cols].agg(["mean", "std"])
    summ.columns = [f"{c}_{s}" for c, s in summ.columns]
    summ = summ.reindex(present)
    if len(present) == 2:  # gap only when both protocols were run
        gap = {f"{c}_mean": summ.loc["lso", f"{c}_mean"] - summ.loc["random", f"{c}_mean"] for c in cols}
        # SD of the per-seed difference (seeds are paired by index, not by fold content)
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
    protocols = [p for p in PROTOCOLS if p in set(pooled.protocol)]
    seed0 = int(pred.seed.min())
    n_seeds = pooled.seed.nunique()
    ps.apply_style()
    fig = plt.figure(figsize=(12.5, 9.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 0.95], hspace=0.42, wspace=0.34)
    lim = (-2, 105)

    def pm(m: pd.Series, fmt: str) -> str:
        return f"{m.mean():{fmt}}" + (f" ± {m.std():.2f}" if n_seeds > 1 else "")

    # (a, b) predicted vs true age for one seed.
    for k, protocol in enumerate(protocols):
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
        ax.set_title(f"{ps.PROTOCOL_LABELS[protocol]}, seed {seed0}")
        ps.panel_label(ax, "ab"[k])

    # (c) metric comparison, mean ± SD over seeds.
    ax = fig.add_subplot(gs[0, 2])
    metrics = [("mae", "MAE"), ("medae", "Median\nAE"), ("bias", "Bias"), ("study_median_abs_bias", "Median\n|study bias|")]
    x = np.arange(len(metrics))
    w = 0.36
    top = 0.0
    for k, protocol in enumerate(protocols):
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
    ax.set_title(f"Error metrics (mean ± SD, {n_seeds} seed{'s' if n_seeds != 1 else ''})")
    ax.legend(loc="upper left", fontsize=7)
    ps.panel_label(ax, "c")

    # (d) per-study MAE, random vs leave-study-out (dumbbell), sorted by LSO MAE.
    ax = fig.add_subplot(gs[1, :])
    s = by_study.pivot(index="DatasetID", columns="protocol", values="mae_mean")
    n = by_study.groupby("DatasetID")["n"].first()
    order = s.sort_values(protocols[-1], ascending=False).index
    xx = np.arange(len(order))
    if len(protocols) == 2:
        ax.vlines(xx, s.loc[order, "random"], s.loc[order, "lso"], color=ps.GRID, lw=2.5, zorder=1)
    for protocol in protocols:
        ax.scatter(xx, s.loc[order, protocol], s=30, color=ps.PROTOCOL_COLORS[protocol], edgecolors=ps.SURFACE,
                   linewidths=1, zorder=3, label=ps.PROTOCOL_LABELS[protocol])
    ax.set_xticks(xx, [f"{d} ({n[d]})" for d in order], rotation=90, fontsize=6.5)
    ax.set_xlim(-0.8, len(order) - 0.2)
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, s.max().max() * 1.1)
    ax.set_ylabel("MAE (years), mean over seeds")
    title = "Per-study MAE (study, n samples)"
    if len(protocols) == 2:
        title += f"; median LSO/random ratio = {(s['lso'] / s['random']).median():.2f}"
    ax.set_title(title)
    ax.legend(loc="upper right")
    ps.panel_label(ax, "d")

    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)


def save_or_check_folds(folds: pd.DataFrame, path) -> None:
    """Write the canonical outer folds if ``path`` is missing, else check them against it.

    ``results/splits/outer_folds.csv`` is frozen: every later model reads it, and
    ``extend_folds.py`` added more seeds to it. A rerun does not rewrite it. It
    checks that its rows, group columns, and fold columns equal the saved ones
    (the saved file may have more seeds) and stops if anything differs, e.g. after
    a change to the matrix, the donor/cohort grouping, or ``splits.py``.
    """
    if not path.exists():
        folds.to_csv(path)
        print("wrote", path)
        return
    saved = pd.read_csv(path, index_col=0)
    new = pd.read_csv(io.StringIO(folds.to_csv()), index_col=0)  # parsed like the saved file
    if not new.index.equals(saved.index):
        raise SystemExit(f"{path}: the samples (rows) differ from this run's matrix ({len(saved)} saved, "
                         f"{len(new)} now). Not changing the frozen folds; find out why the matrix changed.")
    missing = [c for c in new.columns if c not in saved.columns]
    if missing:
        seeds = sorted({int(c.rpartition("_s")[2]) for c in missing if c.startswith(PROTOCOLS)})
        raise SystemExit(f"{path} has no columns {missing}. Not changing the frozen folds; add the seeds "
                         f"first with: python src/extend_folds.py --seeds {' '.join(map(str, seeds))}")
    differ = [c for c in new.columns if not new[c].equals(saved[c])]
    if differ:
        raise SystemExit(f"{path}: columns {differ} differ from the folds this run made. Not changing the "
                         "frozen folds: every saved result uses them. Find out what changed (matrix, "
                         "donor/cohort grouping, or splits.py) before running again.")
    n_checked = sum(c.startswith(PROTOCOLS) for c in new.columns)
    print(f"outer folds match {path} ({n_checked} fold columns checked)")


# Files a run writes into its output folder (folds.csv after every fold, as a checkpoint;
# config.json last). A run with a non-canonical --n-folds also writes outer_folds_k<n>.csv there.
RUN_OUTPUTS = ("predictions.csv.gz", "folds.csv", "metrics_pooled.csv", "metrics_summary.csv",
               "metrics_by_study.csv", "metrics_by_study_seed.csv", "metrics_by_age_group.csv",
               "metrics_by_platform.csv", "metrics_by_celltype.csv", "config.json")


def check_output_folder(out, fig_path, args) -> None:
    """Stop if ``out`` (or the run's figure) already holds outputs of an earlier run.

    Without this check a run with the default empty --out-tag would replace the tracked
    results/elasticnet/ after about an hour. Allowed: --overwrite, and --plot-only, which
    only redraws the figure from the saved results. ``main`` calls it before loading data.
    """
    if args.overwrite or args.plot_only:
        return
    found = [out / f for f in RUN_OUTPUTS if (out / f).exists()] + sorted(out.glob("outer_folds_k*.csv"))
    if fig_path.exists():
        found.append(fig_path)
    if not found:
        return
    where = f"{out.parent.name}/{out.name}"
    names = ", ".join(p.name for p in found)
    if (out / "folds.csv").exists() and not (out / "config.json").exists():
        todo = ("It holds a stopped run (folds.csv without config.json, which is written last), and this "
                "script cannot resume it: pick a new folder with --out-tag, or add --overwrite to start again.")
    else:
        todo = ("Pick a new folder with --out-tag, redraw only the figure with --plot-only, or add --overwrite "
                "to replace them.")
    raise SystemExit(f"{where} already holds outputs of an earlier run ({names}); this run would replace "
                     f"them. {todo} Example: --out-tag _<initials>_<topic> writes "
                     "results/elasticnet_<initials>_<topic>/.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--protocols", nargs="+", default=list(PROTOCOLS), choices=list(PROTOCOLS))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--n-folds", type=int, default=N_OUTER_FOLDS)
    ap.add_argument("--inner-folds", type=int, default=5)
    ap.add_argument("--top-k", type=int, default=10_000, help="CpGs kept after correlation screening")
    ap.add_argument("--max-missing", type=float, default=0.10, help="max NaN fraction in training rows")
    ap.add_argument("--l1-ratio", type=float, default=0.5)
    ap.add_argument("--n-alphas", type=int, default=40)
    ap.add_argument("--eps", type=float, default=1e-3, help="alpha_min / alpha_max of the path")
    ap.add_argument("--tol", type=float, default=1e-4, help="duality-gap tolerance (relative to ||y||^2)")
    ap.add_argument("--max-iter", type=int, default=2000,
                    help="solver iterations per alpha; most fits converge in 700-2,000, the rest stop "
                         "with a duality gap slightly above tol (counted in folds.csv)")
    ap.add_argument("--device", default=default_device(),
                    help="'cuda' or 'cpu' (default: cuda if PyTorch sees an NVIDIA GPU; CPU works but is much "
                         "slower)")
    ap.add_argument("--x-device", default=None,
                    help="where the full matrix (5.4 GB in float32) is kept; default: --device. 'cpu' keeps it in "
                         "system RAM and copies each block to --device, for GPUs with less than about 16 GB. "
                         "The copied values are the same, so the results do not change")
    ap.add_argument("--quick", action="store_true", help="smoke test: first seed, first fold of each protocol")
    ap.add_argument("--out-tag", default="",
                    help="suffix of the output folder and figure, e.g. _<initials>_<topic> "
                         "(results/elasticnet_<initials>_<topic>/)")
    ap.add_argument("--plot-only", action="store_true", help="redraw the figure from saved results")
    ap.add_argument("--overwrite", action="store_true",
                    help="replace the outputs of an earlier run in the output folder (otherwise the run stops). "
                         "Old files that this run does not write again stay; delete the folder first to "
                         "start clean")
    args = ap.parse_args()

    global OUT
    tag = f"{args.out_tag}{'_quick' if args.quick else ''}"
    OUT = RESULTS_DIR / f"elasticnet{tag}"
    fig_path = FIGURES_DIR / f"fig_elasticnet_baseline{tag}.png"
    check_output_folder(OUT, fig_path, args)   # before the data are loaded
    OUT.mkdir(parents=True, exist_ok=True)
    if args.plot_only:
        make_figure(OUT, fig_path)
        return

    t0 = time.time()
    X, cpgs, samples = load_common_matrix()
    # Keep the whole matrix on the GPU (5.4 GB in float32): screening and design
    # gathers then take seconds instead of minutes, and system RAM is freed.
    X = torch.from_numpy(X).to(args.x_device or args.device)
    print(f"loaded X {tuple(X.shape)} on {args.x_device or args.device} in {time.time() - t0:.0f}s", flush=True)
    age = samples["Age"].to_numpy(dtype=np.float64)
    studies = samples["DatasetID"].to_numpy()
    cohorts = study_groups(samples)   # leave-study-out groups (studies sharing people merged)
    donors = donor_ids(samples)       # random-split groups (one person = one group)

    # Outer folds for every protocol and requested seed. The canonical 5-fold
    # assignment is shared with later models in results/splits/outer_folds.csv
    # (frozen: written once, then only checked); other settings are saved next to
    # their own results.
    seeds = args.seeds[:1] if args.quick else args.seeds
    folds = pd.DataFrame(index=samples.index)
    folds["DatasetID"] = studies
    folds["cohort"] = cohorts
    folds["donor"] = donors
    for protocol in PROTOCOLS:
        for seed in sorted(set(SEEDS) | set(seeds)):
            folds[f"{protocol}_s{seed}"] = make_folds(protocol, cohorts, donors, args.n_folds, seed)
    for c in folds.columns[3:]:  # sanity: no cohort (lso) or donor (random) split across folds
        key = "cohort" if c.startswith("lso") else "donor"
        assert folds.groupby(key)[c].nunique().max() == 1, c
    if args.n_folds == N_OUTER_FOLDS:  # canonical
        SPLITS_OUT.mkdir(parents=True, exist_ok=True)
        save_or_check_folds(folds, SPLITS_OUT / "outer_folds.csv")
    else:
        folds.to_csv(OUT / f"outer_folds_k{args.n_folds}.csv")

    pred_rows, infos = [], []
    for protocol in args.protocols:
        for seed in seeds:
            f_ids = folds[f"{protocol}_s{seed}"].to_numpy()
            for fold in (range(1) if args.quick else range(args.n_folds)):
                tr, te = np.flatnonzero(f_ids != fold), np.flatnonzero(f_ids == fold)
                pred, imputed, info = run_fold(X, age, studies, cohorts, donors, tr, te, protocol, seed, fold, args)
                infos.append(info)
                print(f"{protocol:6s} seed {seed} fold {fold}: test MAE {info['test_mae']:.2f} "
                      f"(train {info['train_mae']:.2f}), alpha {info['alpha']:.4g} [{info['alpha_index']}], "
                      f"{info['n_nonzero']} CpGs, union {info['n_cpgs_union']}, "
                      f"not converged {info['fits_not_converged']}, {info['time_total_s']:.0f}s", flush=True)
                pred_rows.append(pd.DataFrame({"SampleID": samples.index[te], "protocol": protocol, "seed": seed,
                                               "fold": fold, "pred": pred, "model_cpgs_imputed": imputed}))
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
                  solver="enet_gpu.ElasticNetCVGPU (batched FISTA, float32)", nested_screening=True,
                  runtime_min=round((time.time() - t0) / 60, 1))
    (OUT / "config.json").write_text(json.dumps(config, indent=2))
    print(pd.read_csv(OUT / "metrics_summary.csv").to_string(index=False))
    make_figure(OUT, fig_path)
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
