"""Reading of the RI Kaggle comparison (zr, exploratory); rules in plan_ri_vs_published_gnn_zr_20261210.md section 12.

Reads results/ri_kaggle_lso_zr/predictions.csv.gz (written by ``ri_kaggle_lso_zr.py --export``
after its replay passed), the P3-P5 per-study test MAE tables and the P8 substitute's predictions.
It fits nothing. Statistics and readings are those of the P8 substitute, through the functions of
``src/analyze_p8_kaggle_lk.py`` (``load_comparators``, ``pair_row``, ``unadjusted``) and
``analyze_controls.holm``:

- d per test study = MAE(reference) - MAE(candidate); positive = candidate better. The SE
  clusters by outer fold (df 4). pooled_gap = pooled MAE(reference) - pooled MAE(candidate).
- Family (8 pairs: C1 and C2, each a 3-replica 5-rotation ensemble, vs P6 ElasticNet, GraphAge,
  RelAge-GNN, graphage-seq): pass if Holm p < 0.05, d > 0 and pooled_gap > 0.35 years.
- Every pair also gets the unadjusted P3-P5 reading. Secondary pairs are descriptive.

Outputs (results/ri_kaggle_lso_zr/analysis/): metrics.csv, metrics_by_study.csv, paired.csv.
Run from the repo root: python scripts/analyze_ri_kaggle_lso_zr.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import analyze_p8_kaggle_lk as p8a  # noqa: E402
from analyze_controls import holm  # noqa: E402
from config import RESULTS_DIR  # noqa: E402

STUDY = "RI Kaggle comparison (zr, exploratory)"
RUN = RESULTS_DIR / "ri_kaggle_lso_zr"
C1, C2, BLEND = "C1_HuberMLP", "C2_year_huber3_PLE_TabM", "blend_half"
P8_MODELS = {"enet": "P8 substitute enet", "gcn": "P8 substitute gcn", "genet": "P8 substitute genet"}
FAMILY = [(m, c) for m in (C1, C2) for c in p8a.COMPARATORS]
SECONDARY = ([(BLEND, c) for c in p8a.COMPARATORS] + [(C1, C2)]
             + [(m, r) for m in (C1, C2) for r in P8_MODELS.values()])


def load_ri() -> pd.DataFrame:
    """Our test predictions, checked against P6's test rows, folds and study labels."""
    p = pd.read_csv(RUN / "predictions.csv.gz", dtype={"sample": str})
    split = pd.read_csv(p8a.P6_SPLITS, dtype={"sample": str})
    test = split[split.role == "test"].set_index("sample")
    for (m, k), g in p.groupby(["model", "clock"]):
        if len(g) != len(test) or set(g["sample"]) != set(test.index) or not np.isfinite(g.pred).all():
            raise RuntimeError(f"{m} {k}: test rows differ from P6's or predictions are not finite")
        if not (test.loc[g["sample"], "fold"].to_numpy() == g.fold.to_numpy()).all():
            raise RuntimeError(f"{m} {k}: folds differ from P6's")
        if not (test.loc[g["sample"], "dataset"].to_numpy() == g.dataset.to_numpy()).all():
            raise RuntimeError(f"{m} {k}: study labels differ from P6's")
    expected = {(C1, "ensemble"), (C2, "ensemble"), (BLEND, "ensemble")} | {
        (m, f"replica{i}") for m in (C1, C2) for i in range(3)}
    if set(map(tuple, p[["model", "clock"]].drop_duplicates().to_numpy())) != expected:
        raise RuntimeError("unexpected model/clock set in the predictions")
    return p


def by_study(p: pd.DataFrame, seed_col: str) -> pd.DataFrame:
    """MAE per (model, seed, study) with the study's count and outer fold."""
    p = p.assign(err=(p.pred - p.age).abs())
    return (p.groupby(["model", seed_col, "dataset"])
            .agg(n=("err", "size"), mae=("err", "mean"), fold=("fold", "first"))
            .reset_index().rename(columns={seed_col: "seed"}))


def main() -> None:
    """Write the metrics and paired tables and print them."""
    p = load_ri()
    ens = by_study(p[p.clock == "ensemble"].assign(seed=0), "seed")
    r = p[p.clock != "ensemble"]
    rep = by_study(r.assign(seed=r.clock.str[-1].astype(int)), "seed")
    p8 = p8a.load_ours()
    p8 = p8[p8.model.isin(P8_MODELS)].assign(model=lambda d: d.model.map(P8_MODELS))
    p8s = by_study(p8, "seed")
    comp = p8a.load_comparators()
    fold = ens.drop_duplicates("dataset").set_index("dataset").fold
    comp = comp.assign(seed=0, fold=comp.dataset.map(fold))
    # P8 models enter the paired table seed-averaged per study (one layer), as P8 itself does.
    p8_one = (p8s.groupby(["model", "dataset"]).agg(n=("n", "first"), mae=("mae", "mean"), fold=("fold", "first"))
              .reset_index().assign(seed=0))
    cols = ["model", "seed", "dataset", "n", "mae", "fold"]
    t = pd.concat([ens[cols], comp[cols], p8_one[cols]], ignore_index=True)
    n_ours = ens.drop_duplicates("dataset").set_index("dataset").n
    for label, g in t.groupby("model"):
        ng = g.set_index("dataset").n
        if set(ng.index) != set(n_ours.index) or not (ng.reindex(n_ours.index) == n_ours).all():
            raise RuntimeError(f"{label}: studies or per-study counts differ")
    P = p8a.pooled(t)

    rows = []
    for m, g in P.groupby(level="model"):
        r = {"study": STUDY, "model": m, "clock": "ensemble" if m in (C1, C2, BLEND) else "single run / seed-averaged",
             "pooled_mae": float(g.mean()), "study_macro_mae": float(t[t.model == m].mae.mean())}
        if m in (C1, C2):
            rp = p8a.pooled(rep[rep.model == m][cols])
            r.update(replica_pooled_mean=float(rp.mean()), replica_pooled_sd=float(rp.std(ddof=1)), n_replicas=len(rp))
        rows.append(r)
    metrics = pd.DataFrame(rows).sort_values("pooled_mae")
    out = RUN / "analysis"
    out.mkdir(exist_ok=True)
    metrics.to_csv(out / "metrics.csv", index=False)
    pd.concat([ens, rep.assign(model=rep.model + "_replica")], ignore_index=True).to_csv(
        out / "metrics_by_study.csv", index=False)

    fam = pd.DataFrame([p8a.pair_row(t, P, m, c) for m, c in FAMILY])
    fam["kind"] = "family"
    fam["p_holm"] = holm(fam.p.to_numpy())
    fam["family_pass"] = (fam.p_holm < 0.05) & (fam.d_mean > 0) & (fam.pooled_gap > p8a.NOISE)
    sec = pd.DataFrame([p8a.pair_row(t, P, m, c) for m, c in SECONDARY])
    sec["kind"] = "secondary (descriptive)"
    paired = pd.concat([fam, sec], ignore_index=True)
    paired["reading_unadjusted"] = [p8a.unadjusted(r) for r in paired.to_dict("records")]
    paired.insert(0, "study", STUDY)
    paired.to_csv(out / "paired.csv", index=False)

    pd.set_option("display.width", 220)
    print(f"{STUDY}: pooled test MAE, years")
    print(metrics.round(3).to_string(index=False))
    show = ["kind", "model", "reference", "d_mean", "ci95_low", "ci95_high", "p", "p_holm", "pooled_model",
            "pooled_reference", "pooled_gap", "studies_model_better", "family_pass", "reading_unadjusted"]
    print(paired[show].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
