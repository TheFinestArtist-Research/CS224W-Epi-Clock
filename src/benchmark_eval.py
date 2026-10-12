"""ComputAgeBench evaluation of our clocks and of published clocks on the benchmark samples.

Follows the ComputAgeBench protocol (Kriukov et al., 2024; computage 0.1.7
``EpiClocksBenchmarking`` with its defaults), re-implemented here:

* Samples: blood, saliva, or buccal tissue with a known age.
* Tasks: one per (study, condition) in ComputAgeBench's BSB task table.
  AA2 (study has healthy controls): is age acceleration (prediction - age)
  larger in the condition group than in the controls? One-sided Welch t-test.
  AA1 (no controls): is age acceleration in the condition group above 0?
  One-sided one-sample t-test. Ages limited to 18-90, except progeria (PGS).
* Per clock, Benjamini-Hochberg over the AA2 tasks and, separately, the AA1
  tasks; a task counts when the adjusted p < 0.05.
* Chronological age on all healthy controls (any age): median absolute error
  (MedAE) and median signed error (MedE, the bias).
* Total score = #AA2 + #AA1 * (1 - max(0, MedE) / MedAE).

Inputs: ``results/gnn_final<tag>/bench_predictions.csv.gz`` (our clocks, one row
per sample, seed, and model) and ``results/benchmark/reference_predictions.csv.gz``
(published clocks, from ``reference_clocks.py``).

Outputs in results/benchmark/: aa_pvalues.csv (every task, model, seed),
scores.csv (per model and seed), scores_summary.csv (mean and SD over seeds),
hc_by_study.csv; figure figures/fig_benchmark.png. ``--samples-from <run>`` scores every
clock on the samples that run predicted only (a quantile-normalized run leaves out the
samples with < 95% of the common CpGs observed); ``--out-tag`` keeps such a comparison apart
(results/benchmark<tag>/).

Run from ``Agent/``::

    C:\\venvs\\cs224w\\Scripts\\python.exe src/benchmark_eval.py --runs gnn_final
"""

from __future__ import annotations

import argparse
import io
import zipfile

import numpy as np
import pandas as pd
from scipy import stats

from build_bench_matrix import SAMPLES as BENCH_SAMPLES
from config import FIGURES_DIR, RESULTS_DIR
from reference_clocks import CLOCKS, WHEEL

OUT = RESULTS_DIR / "benchmark"
TISSUES = ("Blood", "Saliva", "Buccal")
AGE_LIMITS = (18.0, 90.0)
NO_AGE_LIMIT_CLASSES = ("PGS",)         # progeria: compared without the lower age limit
P_THRESHOLD = 0.05


def task_table() -> pd.DataFrame:
    """ComputAgeBench's BSB task table: DatasetID, Condition, test (AA1 or AA2)."""
    with zipfile.ZipFile(WHEEL) as z:
        t = pd.read_csv(io.BytesIO(z.read("computage/data_library/BenchBSB_table.csv")))
    return pd.DataFrame({"DatasetID": t["Dataset ID"], "Condition": t["Condition"],
                         "test": np.where(t["HC content"] == "HC", "AA2", "AA1")})


def aa_pvalues(pred: pd.DataFrame, meta: pd.DataFrame, tasks: pd.DataFrame) -> pd.DataFrame:
    """One-sided p-value of every task for every (model, seed) in ``pred``.

    ``pred`` has columns SampleID, model, seed, pred (years).
    """
    meta = meta[meta.Tissue.isin(TISSUES) & meta.Age.notna()]
    rows = []
    for (model, seed), g in pred.groupby(["model", "seed"], dropna=False):
        delta = g.set_index("SampleID")["pred"].reindex(meta.index) - meta.Age
        for t in tasks.itertuples():
            m = meta[meta.DatasetID == t.DatasetID]
            if not (m.Class[m.Condition == t.Condition].isin(NO_AGE_LIMIT_CLASSES).any()):
                m = m[m.Age.between(*AGE_LIMITS)]
            aac = delta[m.index[m.Condition == t.Condition]].dropna().to_numpy()
            hc = delta[m.index[m.Condition == "HC"]].dropna().to_numpy()
            if len(aac) == 0 or (t.test == "AA2" and len(hc) == 0):
                continue                                         # task not computable, as in ComputAgeBench
            if t.test == "AA2":
                p = stats.ttest_ind(aac, hc, equal_var=False, alternative="greater").pvalue
            else:
                p = stats.ttest_1samp(aac, 0.0, alternative="greater").pvalue
            rows.append({"model": model, "seed": seed, "DatasetID": t.DatasetID, "Condition": t.Condition,
                         "test": t.test, "n_aac": len(aac), "n_hc": len(hc), "mean_delta_aac": aac.mean(),
                         "mean_delta_hc": hc.mean() if len(hc) else np.nan, "p": p})
    out = pd.DataFrame(rows)
    out["p"] = out["p"].fillna(1.0)
    out["p_adj"] = out.groupby(["model", "seed", "test"], dropna=False)["p"].transform(
        lambda p: stats.false_discovery_control(p, method="bh"))   # = statsmodels fdr_bh
    out["significant"] = out["p_adj"] < P_THRESHOLD
    return out


def scores(pred: pd.DataFrame, meta: pd.DataFrame, pvals: pd.DataFrame) -> pd.DataFrame:
    """AA counts, healthy-control accuracy, and the total score per (model, seed)."""
    hc = meta[meta.Tissue.isin(TISSUES) & meta.Age.notna() & (meta.Condition == "HC")]
    rows = []
    for (model, seed), g in pred.groupby(["model", "seed"], dropna=False):
        err = (g.set_index("SampleID")["pred"].reindex(hc.index) - hc.Age).dropna()
        pv = pvals[(pvals.model == model) & (pvals.seed.fillna(-1) == (-1 if pd.isna(seed) else seed))]
        n2, n1 = int(pv[pv.test == "AA2"].significant.sum()), int(pv[pv.test == "AA1"].significant.sum())
        medae, mede = float(err.abs().median()), float(err.median())
        rows.append({"model": model, "seed": seed, "AA2": n2, "AA2_tasks": int((pv.test == "AA2").sum()),
                     "AA1": n1, "AA1_tasks": int((pv.test == "AA1").sum()),
                     "hc_n": len(err), "hc_medae": medae, "hc_mede": mede, "hc_mae": float(err.abs().mean()),
                     "score": n2 + n1 * (1 - max(0.0, mede) / medae)})
    return pd.DataFrame(rows)


CLOCK_LABELS = {"HorvathV1": "Horvath 2013", "Hannum": "Hannum 2013", "PhenoAgeV1": "PhenoAge 2018",
                "HorvathV2": "Horvath skin & blood 2018"}


def make_figure(summary: pd.DataFrame, path, n_seeds: int) -> None:
    """Total score, AA2 hits, and healthy-control MedAE and bias per model."""
    import matplotlib.pyplot as plt

    import plot_style as ps
    from train_gnn import model_label

    ps.apply_style()
    s = summary.sort_values("score_mean", ascending=True).reset_index(drop=True)

    def label(m):
        if m in CLOCKS:
            return CLOCK_LABELS[m]
        name, _, tag = m.partition(" [")
        return model_label(name, " ") + (f" [{tag}" if tag else "")

    colors = [ps.INK_2 if m in CLOCKS else ps.ORANGE for m in s.model]
    fig, axes = plt.subplots(1, 4, figsize=(15, 0.36 * len(s) + 1.6), sharey=True,
                             gridspec_kw={"wspace": 0.08})
    y = np.arange(len(s))
    panels = [("score", "Total score (higher is better)"), ("AA2", f"AA2 tasks passed (of {int(s.AA2_tasks_mean.max())})"),
              ("hc_medae", "Healthy controls: MedAE (years)"), ("hc_mede", "Healthy controls: bias (years)")]
    for ax, (col, title) in zip(axes, panels):
        ax.barh(y, s[f"{col}_mean"], xerr=s[f"{col}_std"].fillna(0), color=colors, height=0.65,
                error_kw={"elinewidth": 1, "capsize": 2})
        ax.set_title(title, fontsize=9)
        ax.grid(axis="y", visible=False)
        if col == "hc_mede":
            ax.axvline(0, color=ps.INK, lw=0.8)
    axes[0].set_yticks(y, [label(m) for m in s.model], fontsize=8)
    fig.suptitle(f"ComputAgeBench benchmark: our clocks (orange; mean $\\pm$ SD over {n_seeds} seed"
                 f"{'s' if n_seeds != 1 else ''}) vs published clocks (gray)", fontsize=10)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="*", default=["gnn_final"], help="results/<run>/bench_predictions.csv.gz")
    ap.add_argument("--models", nargs="*", default=None, help="our models to keep (default: all)")
    ap.add_argument("--samples-from", default=None,
                    help="score every clock only on the benchmark samples this run predicted "
                         "(e.g. a quantile-normalized run without the samples with < 95%% of the common CpGs observed)")
    ap.add_argument("--out-tag", default="", help="write to results/benchmark<tag>/ and fig_benchmark<tag>.png")
    args = ap.parse_args()
    out = RESULTS_DIR / f"benchmark{args.out_tag}"

    meta = pd.read_csv(BENCH_SAMPLES, sep="\t", index_col=0)
    if args.samples_from:
        keep = pd.read_csv(RESULTS_DIR / args.samples_from / "bench_predictions.csv.gz", usecols=["SampleID"])
        meta = meta[meta.index.isin(set(keep.SampleID))]
        print(f"scoring on the {len(meta)} benchmark samples predicted by {args.samples_from}")
    tasks = task_table()
    preds = []
    for run in args.runs:
        path = RESULTS_DIR / run / "bench_predictions.csv.gz"
        if not path.exists():
            print(f"skip {run}: no {path.name}")
            continue
        p = pd.read_csv(path)
        if args.models:
            p = p[p.model.isin(args.models)]
        tag = run.removeprefix("gnn_final").lstrip("_")
        if tag:
            p["model"] = p["model"] + f" [{tag}]"
        preds.append(p)
    ref = OUT / "reference_predictions.csv.gz"
    if ref.exists():
        preds.append(pd.read_csv(ref).assign(seed=np.nan))
    pred = pd.concat(preds, ignore_index=True)
    pred = pred[pred.SampleID.isin(meta.index)]

    pvals = aa_pvalues(pred, meta, tasks)
    sc = scores(pred, meta, pvals)
    out.mkdir(parents=True, exist_ok=True)
    pvals.to_csv(out / "aa_pvalues.csv", index=False)
    sc.to_csv(out / "scores.csv", index=False)
    cols = ["score", "AA2", "AA2_tasks", "AA1", "AA1_tasks", "hc_medae", "hc_mede", "hc_mae"]
    summary = sc.groupby("model")[cols].agg(["mean", "std"])
    summary.columns = [f"{c}_{s}" for c, s in summary.columns]
    summary = summary.reset_index().sort_values("score_mean", ascending=False)
    summary.to_csv(out / "scores_summary.csv", index=False)

    hc = meta[meta.Tissue.isin(TISSUES) & meta.Age.notna() & (meta.Condition == "HC")]
    by = pred.merge(hc[["DatasetID", "Age"]], left_on="SampleID", right_index=True)
    by["abs_err"] = (by.pred - by.Age).abs()
    by["err"] = by.pred - by.Age
    by.groupby(["model", "DatasetID"])[["abs_err", "err"]].median().rename(
        columns={"abs_err": "medae", "err": "mede"}).reset_index().to_csv(out / "hc_by_study.csv", index=False)

    show = summary[["model", "score_mean", "score_std", "AA2_mean", "AA2_tasks_mean", "AA1_mean", "AA1_tasks_mean",
                    "hc_medae_mean", "hc_mede_mean", "hc_mae_mean"]]
    print(show.round(2).to_string(index=False))
    make_figure(summary, FIGURES_DIR / f"fig_benchmark{args.out_tag}.png", int(sc.seed.nunique()))


if __name__ == "__main__":
    main()
