"""Clock test-retest consistency: do two samples of the same person get the same predicted age?

Why: a probe-reliability idea, applied to whole clocks. Two arrays from one
person on the same day (technical or biological replicates) should get the
same predicted age, and a clock whose output jumps between replicates is less
useful even if its MAE is good. Repeat visits of one person should differ by
the time between visits. Graph models smooth a sample's CpGs over neighbors,
which might make them steadier between replicates, or not.

Pairs: ``results/qc/duplicate_links.csv`` from ``find_duplicates.py``: 414
mutual-best-match pairs of residual methylation fingerprints in the
ComputAgeBench training data (likely the same person; replicates, repeat
visits, the same person in two GEO series, sometimes a twin or sibling).

  * Replicate pairs: age difference <= 0.1 year and no sex conflict
    (``--replicate-max-age-diff``). Here the two predictions should agree.
  * All pairs: the change in prediction should equal the change in age.

Predictions: out-of-fold predictions of every run in ``results/gnn_pilot*/``
and ``results/elasticnet/``; runs with a ``selected.csv`` (hyperparameter
tuning) also get a "<arch> (tuned)" model, assembled from the setting chosen
in each fold.

For each run, model, protocol and seed:
  (a) replicate pairs: mean and median |pred_a - pred_b|, ICC(2,1) of the
      predictions (two-way random effects, absolute agreement, one rater;
      Shrout and Fleiss 1979), and the ICC(2,1) of age acceleration
      (pred - age), which removes the large age spread that makes any
      clock's prediction ICC close to 1;
  (b) all pairs: mean and median |(pred_a - pred_b) - (age_a - age_b)|;
  (c) whether both samples were in the same outer fold (same fitted model),
      and (a)/(b) split by that.
  For scale, the out-of-fold MAE and the SD of age acceleration over all
  samples of the run are added.

Outputs (results/clock_consistency/):
  per_seed.csv   one row per run, model, protocol, seed
  summary.csv    mean and SD over seeds, per run, model, protocol
  pairs.csv      the pairs used, with the pair class
figures/fig_clock_consistency.png

CPU only. Run from ``Agent/``::

    C:\\venvs\\cs224w\\Scripts\\python.exe src/clock_consistency.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from config import FIGURES_DIR, RESULTS_DIR

OUT = RESULTS_DIR / "clock_consistency"
FIG = FIGURES_DIR / "fig_clock_consistency.png"
LINKS = RESULTS_DIR / "qc" / "duplicate_links.csv"

# Models shown in the figure: (run folder, model name in that run, label, group).
FIGURE_MODELS = [
    ("elasticnet", "enet", "ElasticNet, 10k CpGs", "Baselines"),
    ("gnn_pilot", "enet", "ElasticNet, 2k CpGs", "Baselines"),
    ("gnn_pilot", "mlp", "MLP", "Baselines"),
    ("gnn_pilot_tune_mlp", "mlp (tuned)", "MLP, tuned per fold", "Baselines"),
    ("gnn_pilot_linear", "lgbm", "LightGBM", "Baselines"),
    ("gnn_pilot_linear", "genet", "Graph-regularized linear", "Baselines"),
    ("gnn_pilot", "gcn", "GCN", "GCN and graph controls"),
    ("gnn_pilot", "gcn_rewired", "GCN, rewired graph", "GCN and graph controls"),
    ("gnn_pilot", "gcn_er", "GCN, random graph", "GCN and graph controls"),
    ("gnn_pilot", "gcn_empty", "GCN, no edges", "GCN and graph controls"),
    ("gnn_pilot", "enet+gcn", "ElasticNet + GCN residual", "GCN and graph controls"),
    ("gnn_pilot_tune_gcn", "gcn (tuned)", "GCN, tuned per fold (1 seed)", "GCN and graph controls"),
    ("gnn_pilot_archs", "gat", "GAT", "Other GNNs (1 seed)"),
    ("gnn_pilot_archs", "gin", "GIN", "Other GNNs (1 seed)"),
    ("gnn_pilot_archs", "sage", "GraphSAGE", "Other GNNs (1 seed)"),
    ("gnn_pilot_prior", "rgcn", "RGCN", "Other GNNs (1 seed)"),
]


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------

def icc_2_1(Y: np.ndarray) -> float:
    """ICC(2,1): two-way random effects, absolute agreement, single measurement.

    Args:
        Y: (n subjects, k raters) array; here one row per pair, k = 2.

    Returns:
        (MSR - MSE) / (MSR + (k-1) MSE + k (MSC - MSE) / n), with MSR, MSC, MSE
        the row, column and residual mean squares of a two-way ANOVA without
        replication [Shrout and Fleiss, Psychol Bull 1979; McGraw and Wong
        1996, ICC(A,1)]. NaN for fewer than 2 subjects.
    """
    Y = np.asarray(Y, dtype=np.float64)
    n, k = Y.shape
    if n < 2 or k < 2:
        return float("nan")
    grand = Y.mean()
    rows, cols = Y.mean(axis=1), Y.mean(axis=0)
    msr = k * np.sum((rows - grand) ** 2) / (n - 1)
    msc = n * np.sum((cols - grand) ** 2) / (k - 1)
    sse = np.sum((Y - rows[:, None] - cols[None, :] + grand) ** 2)
    mse = sse / ((n - 1) * (k - 1))
    denom = msr + (k - 1) * mse + k * (msc - mse) / n
    return float((msr - mse) / denom) if denom > 0 else float("nan")


def pair_metrics(pa, pb, aa, ab) -> dict:
    """Consistency of one clock on n pairs.

    Args:
        pa, pb: predicted ages of the two samples of each pair.
        aa, ab: chronological ages.

    Returns:
        n, mean/median |pa - pb|, mean/median |(pa - pb) - (aa - ab)|,
        ICC(2,1) of the predictions and of the age acceleration (pred - age).
    """
    pa, pb, aa, ab = (np.asarray(v, dtype=np.float64) for v in (pa, pb, aa, ab))
    d = np.abs(pa - pb)
    dd = np.abs((pa - pb) - (aa - ab))
    return {"n": len(pa),
            "mean_abs_pred_diff": float(d.mean()) if len(d) else np.nan,
            "median_abs_pred_diff": float(np.median(d)) if len(d) else np.nan,
            "mean_abs_change_error": float(dd.mean()) if len(dd) else np.nan,
            "median_abs_change_error": float(np.median(dd)) if len(dd) else np.nan,
            "icc21_pred": icc_2_1(np.column_stack([pa, pb])) if len(pa) else np.nan,
            "icc21_age_accel": icc_2_1(np.column_stack([pa - aa, pb - ab])) if len(pa) else np.nan}


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------

def load_pairs(path: Path = LINKS, max_age_diff: float = 0.1) -> pd.DataFrame:
    """Linked pairs with a ``replicate`` flag (age difference <= max_age_diff, no sex conflict)."""
    links = pd.read_csv(path)
    links["replicate"] = (links["age_diff"] <= max_age_diff) & ~links["sex_conflict"].astype(bool)
    return links


def run_predictions(run_dir: Path) -> pd.DataFrame:
    """Out-of-fold predictions of one run, with a ``model`` column; adds '<arch> (tuned)' models.

    A tuned model takes, in each (protocol, seed, fold), the predictions of
    the setting listed in the run's selected.csv (chosen on validation data).
    """
    pred = pd.read_csv(run_dir / "predictions.csv.gz",
                       usecols=lambda c: c in {"SampleID", "protocol", "seed", "fold", "model", "pred", "age",
                                               "DatasetID"})
    if "model" not in pred:
        pred["model"] = "enet"
    sel_path = run_dir / "selected.csv"
    if sel_path.exists():
        sel = pd.read_csv(sel_path)
        keys = sel[["protocol", "seed", "fold", "model"]].assign(_keep=True)
        for arch, s in sel.groupby("arch"):
            chosen = pred.merge(keys[sel["arch"] == arch], on=["protocol", "seed", "fold", "model"])
            pred = pd.concat([pred, chosen.drop(columns="_keep").assign(model=f"{arch} (tuned)")], ignore_index=True)
    return pred


def stranger_null(accel: pd.Series, study: pd.Series, a_ids, b_ids, b_study, k: int = 50,
                  seed: int = 0) -> np.ndarray:
    """Per pair: mean |accel(a) - accel(c)| over k random samples c from the study of b (c is not a or b).

    The same comparison as the pair's own |accel(a) - accel(b)|, but with a
    stranger from the same study (within-study pairs) or from the partner's
    study (cross-study pairs). A clock that is consistent for one person has
    a pair discordance well below this. Samples are sorted by ID before
    drawing, so every model gets the same strangers.
    """
    rng = np.random.default_rng(seed)
    order = np.argsort(accel.index.to_numpy().astype(str))
    ids = accel.index.to_numpy().astype(str)[order]
    acc = accel.to_numpy(dtype=np.float64)[order]
    st = study.reindex(accel.index).to_numpy().astype(str)[order]
    where = pd.Series(np.arange(len(ids)), index=ids)
    by_study = {s_: np.flatnonzero(st == s_) for s_ in np.unique(st)}
    out = np.full(len(a_ids), np.nan)
    for i, (a, b, s_) in enumerate(zip(a_ids, b_ids, b_study)):
        cand = by_study.get(str(s_))
        if cand is None or a not in where.index or b not in where.index:
            continue
        draw = cand[rng.integers(0, len(cand), k)]
        ok = (draw != where[a]) & (draw != where[b])
        if ok.any():
            out[i] = np.abs(acc[where[a]] - acc[draw[ok]]).mean()
    return out


PAIR_SETS = {  # name -> rule on the pairs table
    "replicate": lambda p: p.replicate,
    "replicate_within_study": lambda p: p.replicate & p.same_study,
    "replicate_cross_study": lambda p: p.replicate & ~p.same_study,
    "all": lambda p: p.replicate | ~p.replicate,
    "all_within_study": lambda p: p.same_study,
    "all_cross_study": lambda p: ~p.same_study,
}


def consistency_rows(pred: pd.DataFrame, pairs: pd.DataFrame, run: str, null_k: int = 50) -> list[dict]:
    """Per (model, protocol, seed) and pair set: consistency metrics, split by same/different outer fold."""
    rows = []
    for (model, protocol, seed), g in pred.groupby(["model", "protocol", "seed"], sort=True):
        g = g.drop_duplicates("SampleID").set_index("SampleID")
        p = pairs.assign(pred_a=pairs.sample_a.map(g["pred"]), pred_b=pairs.sample_b.map(g["pred"]),
                         fold_a=pairs.sample_a.map(g["fold"]), fold_b=pairs.sample_b.map(g["fold"]))
        p = p.dropna(subset=["pred_a", "pred_b"])
        if not len(p):
            continue
        p["same_fold"] = p.fold_a == p.fold_b
        accel = g["pred"] - g["age"]
        if "DatasetID" in g:
            p["null"] = stranger_null(accel, g["DatasetID"], p.sample_a.to_numpy(), p.sample_b.to_numpy(),
                                      p.study_b.to_numpy(), k=null_k)
        else:
            p["null"] = np.nan
        base = {"run": run, "model": model, "protocol": protocol, "seed": seed,
                "oof_mae": float(accel.abs().mean()), "age_accel_sd": float(accel.std()),
                "n_pairs_missing": int(len(pairs) - len(p))}
        for set_name, rule in PAIR_SETS.items():
            sub = p[rule(p).to_numpy()]
            r = {**base, "pairs": set_name, "share_same_fold": float(sub.same_fold.mean()) if len(sub) else np.nan,
                 **pair_metrics(sub.pred_a, sub.pred_b, sub.age_a, sub.age_b)}
            has_null = len(sub) > 0 and sub.null.notna().any()
            r["null_mean_abs_accel_diff"] = float(np.nanmean(sub.null)) if has_null else np.nan
            r["discordance_ratio"] = r["mean_abs_change_error"] / r["null_mean_abs_accel_diff"]
            for tag, part in (("same_fold", sub[sub.same_fold]), ("diff_fold", sub[~sub.same_fold])):
                m = pair_metrics(part.pred_a, part.pred_b, part.age_a, part.age_b)
                r[f"n_{tag}"] = m["n"]
                r[f"mean_abs_pred_diff_{tag}"] = m["mean_abs_pred_diff"]
                r[f"mean_abs_change_error_{tag}"] = m["mean_abs_change_error"]
            rows.append(r)
    return rows


def summarize(per_seed: pd.DataFrame) -> pd.DataFrame:
    """Mean and SD over seeds per (run, model, protocol, pairs)."""
    metrics = ["oof_mae", "age_accel_sd", "mean_abs_pred_diff", "median_abs_pred_diff", "mean_abs_change_error",
               "median_abs_change_error", "icc21_pred", "icc21_age_accel", "null_mean_abs_accel_diff",
               "discordance_ratio", "share_same_fold"]
    keys = ["run", "model", "protocol", "pairs"]
    g = per_seed.groupby(keys)
    summ = g[metrics].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ.insert(0, "n_seeds", g["seed"].nunique())
    summ.insert(1, "n", g["n"].first())
    return summ.reset_index()


# --------------------------------------------------------------------------
# Figure
# --------------------------------------------------------------------------

def make_figure(summ: pd.DataFrame, pairs: pd.DataFrame) -> None:
    """Per model and protocol: replicate |pred_a - pred_b| and ICC (same study), the same person in two
    GEO series, and the all-pair change error."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    import plot_style as ps

    ps.apply_style()
    shown = [(run, model, label, group) for run, model, label, group in FIGURE_MODELS
             if ((summ.run == run) & (summ.model == model)).any()]
    groups = list(dict.fromkeys(g for *_, g in shown))
    ypos, labels, y = {}, [], 0.0
    group_y = {}
    for grp in groups:
        group_y[grp] = y
        y += 0.9  # room for the group heading
        for run, model, label, g in shown:
            if g == grp:
                ypos[(run, model)] = y
                labels.append((y, label))
                y += 1.0
        y += 0.4
    n_within = int((pairs.replicate & pairs.same_study).sum())
    n_cross = int((pairs.replicate & ~pairs.same_study).sum())
    panels = [("replicate_within_study", "mean_abs_pred_diff",
               f"Replicates, same study (n = {n_within}):\nmean |pred A - pred B| (years)", "a"),
              ("replicate_within_study", "icc21_pred", "Replicates, same study:\nICC(2,1) of predicted age", "b"),
              ("replicate_cross_study", "mean_abs_pred_diff",
               f"Same person in two GEO series (n = {n_cross}):\nmean |pred A - pred B| (years)", "c"),
              ("all", "mean_abs_change_error",
               f"All linked pairs (n = {len(pairs)}):\nmean |(pred A - pred B) - (age A - age B)|", "d")]
    fig, axes = plt.subplots(1, 4, figsize=(15.5, 0.30 * y + 1.6), sharey=True, gridspec_kw={"wspace": 0.12})
    offsets = {"random": -0.17, "lso": 0.17}
    for ax, (pset, metric, title, letter) in zip(axes, panels):
        sub = summ[summ.pairs == pset]
        for (run, model), yy in ypos.items():
            for protocol, dy in offsets.items():
                r = sub[(sub.run == run) & (sub.model == model) & (sub.protocol == protocol)]
                if not len(r):
                    continue
                r = r.iloc[0]
                m, sd = r[f"{metric}_mean"], r[f"{metric}_std"]
                color = ps.PROTOCOL_COLORS[protocol]
                if not metric.startswith("icc"):  # stems from 0 for the error-like metrics
                    ax.hlines(yy + dy, 0, m, color=color, lw=1.2, alpha=0.35)
                ax.scatter([m], [yy + dy], s=26, color=color, zorder=3, edgecolors=ps.SURFACE, linewidths=0.6)
                if r.n_seeds > 1 and np.isfinite(sd) and sd > 0:
                    ax.errorbar(m, yy + dy, xerr=sd, fmt="none", ecolor=color, elinewidth=1, capsize=2, zorder=2)
        ax.set_title(title, fontsize=9)
        ax.grid(axis="y", visible=False)
        for grp, gy in group_y.items():
            ax.axhline(gy + 0.35, color=ps.GRID, lw=0.8, zorder=0)
        if metric.startswith("icc"):
            vals = [sub[(sub.run == a) & (sub.model == b)][f"{metric}_mean"].min() for a, b in ypos]
            ax.set_xlim(np.nanmin(vals) - 0.004, 1.0)
        else:
            ax.set_xlim(left=0)
        ps.panel_label(ax, letter)
    ax0 = axes[0]
    ax0.set_yticks([yy for yy, _ in labels], [lab for _, lab in labels], fontsize=7.8)
    for grp, gy in group_y.items():
        ax0.text(-0.02, gy + 0.45, grp, transform=ax0.get_yaxis_transform(), ha="right", va="center",
                 fontsize=8, fontweight="semibold", color=ps.INK)
    ax0.set_ylim(y - 0.2, -0.2)
    axes[3].legend(handles=[Line2D([], [], marker="o", ls="none", color=ps.PROTOCOL_COLORS[p],
                                   label=ps.PROTOCOL_LABELS[p]) for p in ("random", "lso")],
                   loc="upper right", fontsize=7.5)
    fig.text(0.125, 0.045,
             "Pairs: mutual-best methylation-fingerprint matches in the ComputAgeBench training data "
             "(find_duplicates.py). Replicate = age difference <= 0.1 year and no sex conflict; c = replicate pairs "
             "whose two samples come from different GEO series (batch effects between series).\nOut-of-fold "
             "predictions; both samples of every pair were in the same outer fold. Dots: mean over seeds (error bars: "
             "SD over 3 seeds; 1-seed models have none). Lower is better in a, c, d; higher in b. The ICC of age "
             "acceleration and a stranger-pair baseline are in results/clock_consistency/.",
             fontsize=7, color=ps.INK_2, va="top", ha="left")
    fig.savefig(FIG)
    plt.close(fig)
    print("wrote", FIG)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--replicate-max-age-diff", type=float, default=0.1)
    ap.add_argument("--runs", nargs="*", default=None,
                    help="run folders under results/ (default: gnn_pilot* and elasticnet with predictions)")
    ap.add_argument("--plot-only", action="store_true", help="redraw the figure from summary.csv")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    pairs = load_pairs(max_age_diff=args.replicate_max_age_diff)
    if args.plot_only:
        make_figure(pd.read_csv(OUT / "summary.csv"), pairs)
        return
    runs = args.runs or sorted(p.parent.name for p in RESULTS_DIR.glob("gnn_pilot*/predictions.csv.gz"))
    if args.runs is None and (RESULTS_DIR / "elasticnet" / "predictions.csv.gz").exists():
        runs.append("elasticnet")
    rows = []
    for run in runs:
        pred = run_predictions(RESULTS_DIR / run)
        rows += consistency_rows(pred, pairs, run)
        print(f"{run}: {pred.model.nunique()} models", flush=True)
    per_seed = pd.DataFrame(rows)
    per_seed.to_csv(OUT / "per_seed.csv", index=False)
    summ = summarize(per_seed)
    summ.to_csv(OUT / "summary.csv", index=False)
    pairs.to_csv(OUT / "pairs.csv", index=False)
    info = {"n_pairs": int(len(pairs)), "n_replicate_pairs": int(pairs.replicate.sum()),
            "replicate_rule": f"age_diff <= {args.replicate_max_age_diff} and no sex conflict",
            "n_replicate_cross_study": int((pairs.replicate & ~pairs.same_study).sum()),
            "share_same_fold_min": float(per_seed.share_same_fold.min()), "runs": runs}
    (OUT / "config.json").write_text(json.dumps(info, indent=2))
    cols = ["run", "model", "protocol", "n_seeds", "oof_mae_mean", "mean_abs_pred_diff_mean", "icc21_pred_mean",
            "icc21_age_accel_mean"]
    show = summ[(summ.pairs == "replicate")]
    show = show[show.apply(lambda r: (r.run, r.model) in {(a, b) for a, b, *_ in FIGURE_MODELS}, axis=1)]
    print(show[cols].round(3).to_string(index=False))
    make_figure(summ, pairs)


if __name__ == "__main__":
    main()
