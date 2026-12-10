"""Reading of the P8 substitute (protocol_p1.md section 8, "2026-12-08 21:45 PST, P8 substitute").

Reads results/p8_kaggle_lk/predictions.csv.gz (our P1 models on the Kaggle LSO rows, seeds 0-2)
and the per-study test MAE of the single-run comparators from the P3-P5 analysis tables
(results/third_party/<run>/analysis/metrics_by_study.csv, original runs). It fits nothing.

Statistics (as P3-P5; the seeds share the rows and folds, so the outer fold is the independent
unit): for a pair (model, reference), d per test study = MAE_study(reference) - MAE_study(model),
each MAE averaged over the seeds first; positive = the model is better. ``cohort_stats`` on that
single seed-averaged layer clusters by outer fold (df = folds - 1 = 4), as
``analyze_third_party_lso.paired_rows``. pooled_gap = pooled MAE(reference) - pooled MAE(model),
averaged over seeds.

Readings:
  family (8 pairs: gcn and genet vs the 4 comparators): pass if the Holm-adjusted p < 0.05,
    d > 0 and pooled_gap > 0.35 years;
  every pair, unadjusted (P3-P5 rule): "model better" if the 95% CI is above 0 and pooled_gap >
    0.35; "model worse" if the CI is below 0 and pooled_gap < -0.35; else "no clear difference".

Outputs (results/p8_kaggle_lk/analysis/): metrics.csv, metrics_by_study.csv, paired.csv.
Run from the repo root: C:/venvs/cs224w/Scripts/python.exe src/analyze_p8_kaggle_lk.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from analyze_controls import cohort_stats, holm
from config import RESULTS_DIR

RUN = RESULTS_DIR / "p8_kaggle_lk"
P6_SPLITS = RESULTS_DIR / "graphage_lso_baselines" / "splits.csv"
TP = RESULTS_DIR / "third_party"
NOISE = 0.35
OURS = ("enet", "gcn", "gcn_rewired", "gcn_empty", "genet", "genet_rewired")
COMPARATORS = {                     # label -> (analysis folder, model name in metrics_by_study.csv)
    "P6 ElasticNet": ("graphage_lso", "ElasticNet"),
    "GraphAge": ("graphage_lso", "GraphAge (real graph)"),
    "RelAge-GNN": ("relage_lso", "RelAge-GNN (real graph)"),
    "graphage-seq": ("graphage_seq_lso", "graphage-seq (real graph)"),
}
FAMILY = [(m, c) for m in ("gcn", "genet") for c in COMPARATORS]
OTHER = [("gcn", "gcn_rewired"), ("gcn", "gcn_empty"), ("genet", "genet_rewired"),
         ("gcn", "enet"), ("genet", "enet"), ("enet", "P6 ElasticNet")]


def load_ours() -> pd.DataFrame:
    p = pd.read_csv(RUN / "predictions.csv.gz", dtype={"sample": str})
    split = pd.read_csv(P6_SPLITS, dtype={"sample": str})
    test = split[split.role == "test"].set_index("sample")
    for (s, m), g in p.groupby(["seed", "model"]):
        if len(g) != len(test) or set(g["sample"]) != set(test.index) or not np.isfinite(g.pred).all():
            raise RuntimeError(f"seed {s} {m}: test rows differ from P6's or predictions are not finite")
        if not (test.loc[g["sample"], "fold"].to_numpy() == g.fold.to_numpy()).all():
            raise RuntimeError(f"seed {s} {m}: folds differ from P6's")
        if not (test.loc[g["sample"], "dataset"].to_numpy() == g.dataset.to_numpy()).all():
            raise RuntimeError(f"seed {s} {m}: study labels differ from P6's")
    if not np.isfinite(p.age).all() or p.groupby("sample").age.nunique().max() != 1:
        raise RuntimeError("ages are missing or differ between models and seeds")
    if set(p.model) != set(OURS) or set(p.seed) != {0, 1, 2}:
        raise RuntimeError(f"expected models {OURS} and seeds 0-2, got {sorted(set(p.model))} {sorted(set(p.seed))}")
    return p


def by_study_ours(p: pd.DataFrame) -> pd.DataFrame:
    p = p.assign(err=(p.pred - p.age).abs(), signed=p.pred - p.age)
    return (p.groupby(["model", "seed", "dataset"])
            .agg(n=("err", "size"), mae=("err", "mean"), bias=("signed", "median"), fold=("fold", "first"))
            .reset_index())


def load_comparators() -> pd.DataFrame:
    rows, en = [], {}
    for label, (run, name) in COMPARATORS.items():
        t = pd.read_csv(TP / run / "analysis" / "metrics_by_study.csv")
        t = t[t.model == name]
        if len(t) != 37:
            raise RuntimeError(f"{run}: {name} has {len(t)} studies, expected 37")
        rows.append(t.assign(model=label)[["model", "dataset", "n", "mae"]])
    for run in ("graphage_lso", "relage_lso", "graphage_seq_lso"):   # P6 rows are the same in all three
        t = pd.read_csv(TP / run / "analysis" / "metrics_by_study.csv")
        en[run] = t[t.model == "ElasticNet"].set_index("dataset").mae.sort_index()
    if not (np.allclose(en["graphage_lso"], en["relage_lso"]) and np.allclose(en["graphage_lso"], en["graphage_seq_lso"])):
        raise RuntimeError("P6 ElasticNet per-study MAE differs between the P3-P5 analysis tables")
    return pd.concat(rows, ignore_index=True)


def cell_table(ours: pd.DataFrame, comp: pd.DataFrame) -> pd.DataFrame:
    """MAE per (model, seed, study); comparators repeated over seeds 0-2."""
    c = pd.concat([comp.assign(seed=s) for s in (0, 1, 2)], ignore_index=True)
    fold = ours.drop_duplicates("dataset").set_index("dataset").fold
    c["fold"] = c.dataset.map(fold)
    t = pd.concat([ours[["model", "seed", "dataset", "n", "mae", "fold"]], c[["model", "seed", "dataset", "n", "mae", "fold"]]])
    n_ours = ours.drop_duplicates("dataset").set_index("dataset").n
    for label, g in comp.groupby("model"):
        nc = g.set_index("dataset").n
        if set(nc.index) != set(n_ours.index) or not (nc.reindex(n_ours.index) == n_ours).all():
            raise RuntimeError(f"{label}: studies or per-study counts differ from our run")
    return t


def pooled(t: pd.DataFrame) -> pd.Series:
    """Pooled MAE per (model, seed) from per-study MAE and counts."""
    return t.groupby(["model", "seed"]).apply(lambda g: np.average(g.mae, weights=g.n), include_groups=False)


def pair_row(t: pd.DataFrame, P: pd.Series, model: str, ref: str) -> dict:
    a = t[t.model == model].set_index(["seed", "dataset"])
    b = t[t.model == ref].set_index(["seed", "dataset"]).reindex(a.index)
    if b.mae.isna().any():
        raise RuntimeError(f"{model} vs {ref}: (seed, study) cells missing for the reference")
    dc = (b.mae - a.mae).groupby(level="dataset").mean()            # seed-averaged d per study
    fc = a.fold.groupby(level="dataset").first()
    idx = pd.MultiIndex.from_arrays([np.zeros(len(dc), int), dc.index], names=["seed", "cohort"])
    D = pd.Series(dc.to_numpy(), index=idx)
    fold = pd.Series(fc.reindex(dc.index).to_numpy(), index=idx)
    w = a.n.groupby(level="dataset").first().rename_axis("cohort")
    st = cohort_stats(D, fold, w, margin=0.3)
    gap = float((P[ref] - P[model]).mean())
    return {"model": model, "reference": ref, "d_mean": st["mean_diff"], "se": st["se_cluster"], "df": st["df"],
            "ci95_low": st["ci95_low"], "ci95_high": st["ci95_high"], "p": st["p_cluster"],
            "pooled_model": float(P[model].mean()), "pooled_reference": float(P[ref].mean()), "pooled_gap": gap,
            "studies_model_better": st["wins"], "n_studies": st["n_cohorts"], "median_d": st["median_diff"]}


def unadjusted(r: dict) -> str:
    if r["ci95_low"] > 0 and r["pooled_gap"] > NOISE:
        return "model better"
    if r["ci95_high"] < 0 and r["pooled_gap"] < -NOISE:
        return "model worse"
    return "no clear difference"


def main() -> None:
    p = load_ours()
    ours = by_study_ours(p)
    comp = load_comparators()
    t = cell_table(ours, comp)
    P = pooled(t)
    out = RUN / "analysis"
    out.mkdir(exist_ok=True)

    # Metrics per model: mean and SD over seeds; the 3-seed ensemble (mean prediction) for ours.
    rows = []
    for m, g in P.groupby(level="model"):
        macro = t[t.model == m].groupby("seed").mae.mean()
        single = m in COMPARATORS                       # one run, repeated over seeds in the table
        r = {"study": "P8 substitute", "model": m, "pooled_mae_mean": g.mean(),
             "pooled_mae_sd": np.nan if single else g.std(ddof=1),
             "study_macro_mae": macro.mean(), "n_seeds": 1 if single else len(g)}
        if m in OURS:
            e = p[p.model == m].groupby("sample").agg(pred=("pred", "mean"), age=("age", "first"))
            r["ensemble_pooled_mae"] = float((e.pred - e.age).abs().mean())
        rows.append(r)
    metrics = pd.DataFrame(rows).sort_values("pooled_mae_mean")
    metrics.to_csv(out / "metrics.csv", index=False)
    ours.to_csv(out / "metrics_by_study.csv", index=False)

    fam = pd.DataFrame([pair_row(t, P, m, c) for m, c in FAMILY])
    fam["kind"] = "family"
    # Holm on the two-sided p values; a pass also needs d > 0 and pooled_gap > 0.35.
    fam["p_holm"] = holm(fam.p.to_numpy())
    fam["family_pass"] = (fam.p_holm < 0.05) & (fam.d_mean > 0) & (fam.pooled_gap > NOISE)
    oth = pd.DataFrame([pair_row(t, P, m, c) for m, c in OTHER])
    oth["kind"] = "secondary"
    paired = pd.concat([fam, oth], ignore_index=True)
    paired["reading_unadjusted"] = [unadjusted(r) for r in paired.to_dict("records")]
    paired.insert(0, "study", "P8 substitute")
    paired.to_csv(out / "paired.csv", index=False)

    pd.set_option("display.width", 200)
    print("P8 substitute (protocol_p1.md section 8, 2026-12-08 21:45 PST): pooled test MAE, years")
    print(metrics.round(3).to_string(index=False))
    cols = ["kind", "model", "reference", "d_mean", "ci95_low", "ci95_high", "p", "p_holm", "pooled_model",
            "pooled_reference", "pooled_gap", "studies_model_better", "family_pass", "reading_unadjusted"]
    print(paired[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
