"""P3-P5 analysis: the published GNN clocks under leave-study-out, by graph arm, next to P6.

reports/plan/protocol_p1.md sections 6 and 8 fix the rules. Each published model was trained once
per (outer fold, graph arm) on the Kaggle GraphAge data, with the epoch chosen on validation
studies only. The P6 baselines were fitted on the same inner-train rows and chosen on the same
validation rows. This script only reads finished runs; it fits nothing.

Runs (``--run``):
  graphage_lso      P3, GraphAge (arms real, rewired, none)
  relage_lso        P4, RelAge-GNN (arms real, none)
  graphage_seq_lso  P5, graphage-seq (arms real, none)

Inputs:
  results/third_party/<run>/predictions_f<F>_<arm>.csv.gz   sample, dataset, age, pred, split
  results/third_party/<run>/summary_f<F>_<arm>.json         chosen epoch, stop reason, ...
  results/graphage_lso_baselines/predictions.csv.gz         P6: ElasticNet, LightGBM (seed 0),
                                                            AltumAge-style MLP (seeds 0-2)
  results/graphage_lso_baselines/splits.csv                 the rows of every outer fold
  results/graphage_split/predictions_cv.csv.gz              our earlier ElasticNet (outer-train
                                                            rows, inner CV, refit; seed-0 LSO)

Checks (a failure stops the script): every run's validation and test rows equal P6's rows for
its fold, the ages agree, every test sample has exactly one finite prediction per model, and a
run's validation and test MAE equal its summary's. A fold rerun under a tag is read with
``--fold-tag F=TAG`` (all arms of that fold).

Comparisons use the folds that every compared model finished (``n_folds`` in the outputs). A
fold whose run stalled or is missing is listed in runs.csv and left out of every comparison.

Paired statistics (one run per arm, so descriptive): for a pair (model, reference), d_s =
MAE_s(reference) - MAE_s(model) for each test study s (positive = the model is better), averaged
over studies, with ``analyze_controls.cohort_stats`` (seed 0 only: the two-way cluster SE reduces
to clustering by outer fold, df = folds - 1). Also the difference in pooled MAE over all test
samples and per fold. The "reading" column applies the section 8 rule (see ``reading``).

Outputs (results/third_party/<run>/analysis/):
  runs.csv            one row per (fold, arm): status (finished, not trained (stall rule), started
                      with no summary, missing), chosen epoch, epochs run, stop reason, possibly
                      capped, validation and test MAE
  metrics.csv         pooled test metrics per model over the common folds, and study-macro MAE
  metrics_by_study.csv  per-study n, MAE and bias per model
  paired.csv          one row per pair: cohort-level statistics, pooled and per-fold differences
                      (no sample-weighted mean: with one run it equals the pooled difference)
And figures/fig_<run>.png.

Run from ``Agent/``::

    C:/venvs/cs224w/Scripts/python.exe src/analyze_third_party_lso.py --run graphage_lso
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_controls import cohort_stats
from baselines_graphage_split import metrics_row
from config import FIGURES_DIR, RESULTS_DIR

RUNS = {"graphage_lso": ("GraphAge", ("real", "rewired", "none")),
        "relage_lso": ("RelAge-GNN", ("real", "none")),
        "graphage_seq_lso": ("graphage-seq", ("real", "none"))}
FOLDS = range(5)
P6 = RESULTS_DIR / "graphage_lso_baselines"
CV_PRED = RESULTS_DIR / "graphage_split" / "predictions_cv.csv.gz"
ENET, LGBM, MLP = "ElasticNet", "LightGBM", "AltumAge-style MLP, seed ensemble"
ENET_REFIT = "ElasticNet (outer-train rows, inner 5-fold CV, refit)"
BASELINES = (ENET, LGBM, MLP, ENET_REFIT)

# Reading rule (protocol_p1.md section 8): a difference counts only if its 95% CI over the outer
# folds excludes 0 AND the pooled-MAE difference is larger than NOISE_YEARS. The other outcome
# is "no clear difference" (one run per arm cannot show equivalence).
NOISE_YEARS = 0.35


def arm_name(label: str, arm: str) -> str:
    return f"{label} ({'real graph' if arm == 'real' else 'rewired graph' if arm == 'rewired' else 'no edges'})"


def load_runs(run: str, fold_tags: dict[int, str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Test and validation predictions of every finished (fold, arm), and one status row per (fold, arm).

    ``fold_tags``: {fold: tag} for a fold rerun under a tag (needs a protocol section 8 entry);
    every arm of that fold is then read from its tagged files. Status: ``finished``; ``not trained
    (stall rule)`` (P5 writes stalled_<name>.json); ``started, no summary`` (a train log or
    predictions without a summary: stopped by the queue's stall rule, killed, or still running;
    the log itself is not read); ``missing``. A finished run's validation and test MAE must equal
    its summary's.
    """
    label, arms = RUNS[run]
    run_dir = RESULTS_DIR / "third_party" / run
    fold_tags = fold_tags or {}
    preds, info, used = [], [], set()
    for f in FOLDS:
        for arm in arms:
            name = f"f{f}_{arm}{fold_tags.get(f, '')}"
            s_path, p_path = run_dir / f"summary_{name}.json", run_dir / f"predictions_{name}.csv.gz"
            row = {"fold": f, "arm": arm, "tag": fold_tags.get(f, ""), "model": arm_name(label, arm),
                   "status": "missing"}
            if s_path.exists() and p_path.exists():
                s = json.loads(s_path.read_text())
                row.update({k: s.get(k) for k in ("chosen_epoch", "epochs_run", "stop_reason", "possibly_capped",
                                                  "val_mae", "test_mae")})
                if row["possibly_capped"] is None and row["chosen_epoch"] is not None:
                    row["possibly_capped"] = bool(row["chosen_epoch"] >= 90)
                row["status"] = "finished"
                p = pd.read_csv(p_path, float_precision="round_trip")
                p["sample"] = p["sample"].astype(str)
                for split, key in (("val", "val_mae"), ("test", "test_mae")):
                    g = p[p.split == split]
                    if s.get(key) is not None and not abs(float(np.mean(np.abs(g.pred - g.age))) - s[key]) < 1e-5:
                        raise RuntimeError(f"{p_path.name}: {split} MAE differs from {s_path.name}")
                preds.append(p.assign(fold=f, model=row["model"])[["sample", "dataset", "age", "fold", "split",
                                                                    "model", "pred"]])
                used.add(p_path.name)
            elif (run_dir / f"stalled_{name}.json").exists():
                s = json.loads((run_dir / f"stalled_{name}.json").read_text())
                row.update(status=s.get("result", "not trained (stall rule)"), stop_reason=s.get("stop_reason"),
                           epochs_run=s.get("epochs_run"))
            elif any((run_dir / f"{k}_{name}{ext}").exists() for k, ext in
                     (("train_log", ".csv"), ("summary", ".json"), ("predictions", ".csv.gz"))):
                row["status"] = "started, no summary (stopped by the stall rule, killed, or running)"
            info.append(row)
    skipped = sorted({x.name for x in run_dir.glob("predictions_f*.csv.gz")} - used)
    if skipped:
        print("note: prediction files not read (other tags, or no summary):", ", ".join(skipped))
    if not preds:
        raise SystemExit(f"{run}: no finished runs yet")
    return pd.concat(preds, ignore_index=True), pd.DataFrame(info)


def load_baselines() -> pd.DataFrame:
    """P6 predictions (val and test; the MLP as its seed ensemble) and the refit ElasticNet (test)."""
    b = pd.read_csv(P6 / "predictions.csv.gz", float_precision="round_trip")
    b["sample"] = b["sample"].astype(str)
    mlp = b[b.model == "AltumAge-style MLP"]
    if sorted(mlp.seed.unique()) != [0, 1, 2]:
        raise RuntimeError("P6: expected MLP seeds 0-2")
    ens = (mlp.groupby(["sample", "fold", "split"], as_index=False)
           .agg(dataset=("dataset", "first"), age=("age", "first"), pred=("pred", "mean")).assign(model=MLP))
    single = b[b.model.isin([ENET, LGBM]) & (b.seed == 0)]
    ref = pd.read_csv(CV_PRED, float_precision="round_trip")
    ref = ref[(ref.model == "ElasticNet") & (ref.protocol == "lso") & (ref.seed == 0)]
    ref = ref.assign(sample=ref["sample"].astype(str), model=ENET_REFIT, split="test")
    cols = ["sample", "dataset", "age", "fold", "split", "model", "pred"]
    return pd.concat([single[cols], ens[cols], ref[cols]], ignore_index=True)


def check_rows(preds: pd.DataFrame, base: pd.DataFrame) -> None:
    """Every model's val/test rows per fold equal P6's splits.csv rows; ages agree; no duplicates;
    every prediction and age is finite."""
    sp = pd.read_csv(P6 / "splits.csv")
    sp["sample"] = sp["sample"].astype(str)
    allp = pd.concat([preds, base], ignore_index=True)
    if allp.duplicated(["sample", "fold", "split", "model"]).any():
        raise RuntimeError("duplicate predictions")
    bad = ~(np.isfinite(allp.pred.to_numpy(float)) & np.isfinite(allp.age.to_numpy(float)))
    if bad.any():
        raise RuntimeError(f"non-finite predictions or ages: {sorted(set(zip(allp.model[bad], allp.fold[bad])))}")
    for (m, f, split), g in allp.groupby(["model", "fold", "split"]):
        want = set(sp.loc[(sp.fold == f) & (sp.role == split), "sample"])
        if set(g["sample"]) != want:
            raise RuntimeError(f"{m} fold {f} {split}: rows differ from P6 ({len(g)} vs {len(want)})")
    ages = allp.groupby("sample")["age"].agg(["min", "max"])
    if not np.allclose(ages["min"], ages["max"], atol=1e-6):
        raise RuntimeError("ages differ between models for the same sample")


def common_folds(test: pd.DataFrame, models: list[str]) -> list[int]:
    have = [set(test.loc[test.model == m, "fold"]) for m in models]
    return sorted(set.intersection(*have)) if have else []


def pooled_metrics(test: pd.DataFrame, models: list[str], folds: list[int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, by_study = [], []
    for m in models:
        g = test[(test.model == m) & test.fold.isin(folds)]
        e = g.assign(abs_err=(g.pred - g.age).abs(), err=g.pred - g.age)
        st = e.groupby("dataset").agg(n=("age", "size"), mae=("abs_err", "mean"), bias=("err", "median"))
        rows.append({"model": m, "n_folds": len(folds), **metrics_row(g["age"], g["pred"]),
                     "study_macro_mae": float(st.mae.mean()), "n_studies": len(st),
                     "folds": ",".join(map(str, folds))})
        by_study.append(st.reset_index().assign(model=m))
    return pd.DataFrame(rows), pd.concat(by_study, ignore_index=True)


def reading(row: dict) -> str:
    """Section 8 rule for one pair: CI over folds excludes 0 and |pooled difference| > NOISE_YEARS."""
    if row["n_folds"] < 2:
        return "too few folds"
    big = abs(row["pooled_diff"]) > NOISE_YEARS
    if row["ci95_low"] > 0 and big and row["pooled_diff"] > 0:
        return "model better"
    if row["ci95_high"] < 0 and big and row["pooled_diff"] < 0:
        return "model worse"
    return "no clear difference"


def paired_rows(test: pd.DataFrame, pairs: list[tuple[str, str, str]]) -> pd.DataFrame:
    out = []
    for model, ref, kind in pairs:
        folds = common_folds(test, [model, ref])
        if not folds:
            continue
        a = test[(test.model == model) & test.fold.isin(folds)].set_index("sample")
        b = test[(test.model == ref) & test.fold.isin(folds)].set_index("sample").reindex(a.index)
        err_a, err_b = (a.pred - a.age).abs(), (b.pred - b.age).abs()
        cell = pd.DataFrame({"cohort": a.dataset, "fold": a.fold, "d": err_b - err_a})
        per = cell.groupby("cohort").agg(d=("d", "mean"), fold=("fold", "first"), n=("d", "size"))
        idx = pd.MultiIndex.from_arrays([np.zeros(len(per), int), per.index], names=["seed", "cohort"])
        D, fold = pd.Series(per.d.to_numpy(), index=idx), pd.Series(per.fold.to_numpy(), index=idx)
        if len(folds) >= 2:
            st = cohort_stats(D, fold, per.n, margin=NOISE_YEARS)
            st.pop("equivalent")                   # one run per arm: no equivalence claim
            st.pop("weighted_mean_diff")           # one seed: always equal to pooled_diff
        else:                                      # one fold: no SE over folds
            st = {"n_cohorts": len(per), "mean_diff": float(per.d.mean()), "ci95_low": np.nan, "ci95_high": np.nan,
                  "wins": int((per.d > 0).sum())}
        by_fold = cell.groupby("fold").d.mean()
        row = {"kind": kind, "model": model, "reference": ref, "n_folds": len(folds), "n_samples": len(cell),
               "mae_model": float(err_a.mean()), "mae_reference": float(err_b.mean()),
               "pooled_diff": float(err_b.mean() - err_a.mean()), **st,
               "folds_won": int((by_fold > 0).sum()),
               "per_fold_diff": ";".join(f"{f}:{v:+.3f}" for f, v in by_fold.items())}
        row["reading"] = reading(row)
        out.append(row)
    return pd.DataFrame(out)


def make_figure(test: pd.DataFrame, models: list[str], folds: list[int], paired: pd.DataFrame, path: Path,
                title: str) -> None:
    """Left: pooled test MAE per model with per-fold MAEs. Right: study-mean d with fold-clustered 95% CI."""
    import matplotlib.pyplot as plt

    import plot_style as ps

    ps.apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 0.45 * max(len(models), len(paired)) + 1.8))
    y = np.arange(len(models))
    for i, m in enumerate(models):
        g = test[(test.model == m) & test.fold.isin(folds)]
        per_fold = g.assign(e=(g.pred - g.age).abs()).groupby("fold").e.mean()
        color = ps.ORANGE if m not in BASELINES else ps.BLUE
        ax1.barh(i, (g.pred - g.age).abs().mean(), color=color, alpha=0.35, height=0.6)
        ax1.plot(per_fold.to_numpy(), np.full(len(per_fold), i), "o", ms=4, color=color)
    ax1.set_yticks(y, models, fontsize=8)
    ax1.invert_yaxis()
    ax1.set_xlabel("Test MAE, years (bar: pooled; dots: outer folds)", fontsize=8)
    ax1.set_title(f"{title} under leave-study-out (outer fold{'s' if len(folds) > 1 else ''} "
                  f"{', '.join(map(str, folds))})", fontsize=9)
    ax1.grid(axis="y", visible=False)
    if len(paired):
        yy = np.arange(len(paired))
        ax2.axvline(0, color=ps.INK, lw=0.8)
        ax2.axvspan(-NOISE_YEARS, NOISE_YEARS, color=ps.GRID, alpha=0.6, lw=0,
                    label=f"pooled difference within +-{NOISE_YEARS:g} years: below the threshold")
        colors = [ps.ORANGE if k == "control" else ps.BLUE for k in paired.kind]
        ax2.hlines(yy, paired.ci95_low, paired.ci95_high, color=colors, lw=1.2)
        ax2.scatter(paired.pooled_diff, yy, facecolor=ps.SURFACE, edgecolor=colors, linewidths=1.4, s=60, zorder=3,
                    label="pooled over test samples")
        ax2.scatter(paired.mean_diff, yy, color=colors, s=18, zorder=4, label="mean over studies (95% CI over folds)")
        ax2.set_yticks(yy, [f"{m}\nvs {r}\n({n} fold{'s' if n > 1 else ''}; {rd})" for m, r, n, rd in
                            zip(paired.model, paired.reference, paired.n_folds, paired.reading)], fontsize=7)
        ax2.invert_yaxis()
        ax2.grid(axis="y", visible=False)
        ax2.set_xlabel("MAE(reference) - MAE(model), years  (> 0: model better)", fontsize=8)
        ax2.set_title("Paired differences (one run per arm: descriptive)", fontsize=9)
        ax2.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=1)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", choices=sorted(RUNS), default="graphage_lso")
    ap.add_argument("--no-figure", action="store_true")
    ap.add_argument("--fold-tag", action="append", default=[], metavar="F=TAG",
                    help="read every arm of fold F from its files with this tag (a rerun; see protocol section 8)")
    args = ap.parse_args()
    fold_tags = {int(k): v for k, v in (x.split("=", 1) for x in args.fold_tag)}

    label, arms = RUNS[args.run]
    preds, info = load_runs(args.run, fold_tags)
    base = load_baselines()
    base = base[base.fold.isin(preds.fold.unique())]
    check_rows(preds, base)
    test = pd.concat([preds, base], ignore_index=True)
    test = test[test.split == "test"]

    out = RESULTS_DIR / "third_party" / args.run / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    info.to_csv(out / "runs.csv", index=False)
    print(info.to_string(index=False))

    gnn = [arm_name(label, a) for a in arms if arm_name(label, a) in set(test.model)]
    models = gnn + list(BASELINES)
    folds = common_folds(test, models)
    met, by_study = pooled_metrics(test, models, folds)
    met.to_csv(out / "metrics.csv", index=False)
    by_study.to_csv(out / "metrics_by_study.csv", index=False)

    real = arm_name(label, "real")
    pairs = [(real, arm_name(label, a), "control") for a in arms if a != "real"]
    pairs += [(m, b, "vs_baseline") for m in gnn for b in (ENET,)] + [(real, b, "vs_baseline") for b in BASELINES[1:]]
    paired = paired_rows(test, [p for p in pairs if p[0] in set(test.model) and p[1] in set(test.model)])
    paired.to_csv(out / "paired.csv", index=False)
    print(f"folds used for metrics: {folds}")
    if len(paired):
        print(paired[["model", "reference", "n_folds", "pooled_diff", "mean_diff", "ci95_low", "ci95_high",
                      "folds_won", "reading"]].round(3).to_string(index=False))
    if not args.no_figure and folds:
        make_figure(test, models, folds, paired, FIGURES_DIR / f"fig_{args.run}.png", label)


if __name__ == "__main__":
    main()
