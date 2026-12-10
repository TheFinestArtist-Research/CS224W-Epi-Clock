"""Reading of the ComputAgeBench confirmation (rules: plan_ri_confirm_cab_zr_20261210.md section 6).

Inputs: results/ri_cab_lso_zr/predictions.csv.gz (C2, C1, blend; seeds 0-9), the main ElasticNet
(results/elasticnet, seeds 0-2; results/elasticnet_zr_s2_9, seeds 3-9, seed 2 only as a check)
and, descriptive, the P1 in-run ElasticNet and MLP (results/gnn_pilot_p1). It fits nothing.

Primary: d_sc = MAE_sc(main ElasticNet) - MAE_sc(C2) per (seed, cohort); mean over cells with the
two-way cluster-robust SE of protocol section 4 (``analyze_controls.cohort_stats``; clusters:
(seed, fold) units and cohorts). C2 better if the 95% CI is above 0 and the gap (pooled MAE,
mean over seeds) is over 0.35 years; worse if the CI is below 0 and the gap under -0.35; else no
clear difference.

Outputs: results/ri_cab_lso_zr/analysis/{metrics.csv, paired.csv, cohort_mae.csv}.
Run from the repo root: python scripts/analyze_ri_cab_lso_zr.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from analyze_controls import cohort_stats  # noqa: E402

RES = ROOT / "results"
RUN = RES / "ri_cab_lso_zr"
SEEDS = tuple(range(10))
NOISE, MARGIN = 0.35, 0.3
EN = "main ElasticNet"
LARGEST = "GSE147740"            # sensitivity analysis without the largest cohort (protocol section 4)


def cohort_of() -> pd.Series:
    """Sample -> merged cohort (the LSO unit), from the frozen folds."""
    f = pd.read_csv(RES / "splits" / "outer_folds.csv", index_col=0)
    f.index = f.index.astype(str)
    return f["cohort"]


def load_main_en() -> tuple[pd.DataFrame, dict]:
    """Main ElasticNet LSO test predictions, seeds 0-9, plus the seed-2 rerun check."""
    old = pd.read_csv(RES / "elasticnet" / "predictions.csv.gz")
    new = pd.read_csv(RES / "elasticnet_zr_s2_9" / "predictions.csv.gz")
    old, new = old[old.protocol == "lso"], new[new.protocol == "lso"]
    pooled = lambda d: float((d.pred - d.age).abs().mean())   # noqa: E731
    check = {"seed2_existing": pooled(old[old.seed == 2]), "seed2_rerun": pooled(new[new.seed == 2])}
    check["abs_diff"] = abs(check["seed2_existing"] - check["seed2_rerun"])
    check["passed"] = check["abs_diff"] <= 0.01
    seeds = SEEDS if check["passed"] else (0, 1, 2)
    en = pd.concat([old[old.seed.isin([0, 1, 2])], new[new.seed.isin([s for s in seeds if s >= 3])]])
    en = en.rename(columns={"SampleID": "sample"})[["sample", "seed", "fold", "pred", "age"]]
    return en.assign(model=EN), check


def load_ours() -> pd.DataFrame:
    """Our ensemble test predictions (C2, C1, blend)."""
    p = pd.read_csv(RUN / "predictions.csv.gz", dtype={"sample": str})
    p = p[p.clock == "ensemble"]
    return p[["sample", "seed", "fold", "pred", "age", "model"]]


def load_p1() -> pd.DataFrame:
    """P1 in-run ElasticNet and MLP (descriptive)."""
    q = pd.read_csv(RES / "gnn_pilot_p1" / "predictions.csv.gz")
    q = q[(q.protocol == "lso") & q.model.isin(["enet", "mlp"])]
    q = q.rename(columns={"SampleID": "sample"}).assign(model=lambda d: "P1 in-run " + d.model)
    return q[["sample", "seed", "fold", "pred", "age", "model"]]


def cell_mae(p: pd.DataFrame, coh: pd.Series) -> pd.DataFrame:
    """MAE per (model, seed, cohort) with the cohort's outer fold and sample count."""
    p = p.assign(sample=p["sample"].astype(str))
    p = p.assign(cohort=coh.reindex(p["sample"]).to_numpy(), err=(p.pred - p.age).abs())
    if p.cohort.isna().any():
        raise RuntimeError("samples without a cohort")
    return (p.groupby(["model", "seed", "cohort"])
            .agg(mae=("err", "mean"), n=("err", "size"), fold=("fold", "first")).reset_index())


def pair(t: pd.DataFrame, pooled: pd.Series, model: str, ref: str, seeds, drop=None) -> dict:
    """Section-4 statistics of MAE(ref) - MAE(model) over (seed, cohort) cells."""
    a = t[(t.model == model) & t.seed.isin(seeds)].set_index(["seed", "cohort"])
    b = t[(t.model == ref) & t.seed.isin(seeds)].set_index(["seed", "cohort"]).reindex(a.index)
    if drop:
        keep = a.index.get_level_values("cohort") != drop
        a, b = a[keep], b[keep]
    if b.mae.isna().any():
        raise RuntimeError(f"{model} vs {ref}: missing cells")
    D = b.mae - a.mae
    w = a.n.groupby(level="cohort").first()
    st = cohort_stats(D, a.fold, w, margin=MARGIN)
    gap = float(np.mean([pooled[(ref, s)] - pooled[(model, s)] for s in seeds]))
    r = {"model": model, "reference": ref, "seeds": f"{min(seeds)}-{max(seeds)}", "without": drop or "",
         "d_mean": st["mean_diff"], "se": st["se_cluster"], "df": st["df"], "ci95_low": st["ci95_low"],
         "ci95_high": st["ci95_high"], "ci90_low": st["ci90_low"], "ci90_high": st["ci90_high"],
         "p": st["p_cluster"], "p_signflip_units": st["p_signflip_units"], "pooled_gap": gap,
         "cohorts_model_better": st["wins"], "n_cohorts": st["n_cohorts"], "n_units": st["n_units"]}
    r["reading"] = ("C better" if r["ci95_low"] > 0 and gap > NOISE else
                    "C worse" if r["ci95_high"] < 0 and gap < -NOISE else "no clear difference")
    return r


def main() -> None:
    """Write the tables and print the primary result first."""
    coh = cohort_of()
    en, check = load_main_en()
    seeds = SEEDS if check["passed"] else (0, 1, 2)
    allp = pd.concat([load_ours(), en, load_p1()], ignore_index=True)
    allp = allp[allp.seed.isin(seeds)]
    for m, g in allp.groupby("model"):
        counts = g.groupby("seed").size()
        if set(counts.index) != set(seeds) or counts.nunique() != 1 or counts.iloc[0] != len(coh):
            raise RuntimeError(f"{m}: expected one prediction per sample in each seed {seeds}")
    pooled = allp.assign(err=(allp.pred - allp.age).abs()).groupby(["model", "seed"]).err.mean()
    t = cell_mae(allp, coh)
    out = RUN / "analysis"
    out.mkdir(exist_ok=True)
    rows = [pair(t, pooled, "C2_year_huber3_PLE_TabM", EN, seeds)]          # primary, first row
    rows += [pair(t, pooled, "C2_year_huber3_PLE_TabM", EN, seeds, drop=LARGEST),
             pair(t, pooled, "C2_year_huber3_PLE_TabM", EN, (0, 1, 2))]
    for m in ("C1_HuberMLP", "blend_half"):
        rows.append(pair(t, pooled, m, EN, seeds))
    for m in ("C2_year_huber3_PLE_TabM", "C1_HuberMLP"):
        for ref in ("P1 in-run enet", "P1 in-run mlp"):
            rows.append(pair(t, pooled, m, ref, seeds))
    paired = pd.DataFrame(rows)
    paired.insert(0, "kind", ["primary"] + ["sensitivity"] * 2 + ["secondary (descriptive)"] * (len(rows) - 3))
    paired.to_csv(out / "paired.csv", index=False)
    metrics = pd.DataFrame([{"model": m, "pooled_mae_mean": g.mean(), "pooled_mae_sd": g.std(ddof=1),
                             "cohort_mean_mae": t[t.model == m].mae.mean(), "n_seeds": len(g)}
                            for m, g in pooled.groupby(level="model")]).sort_values("pooled_mae_mean")
    metrics.to_csv(out / "metrics.csv", index=False)
    t.to_csv(out / "cohort_mae.csv", index=False)
    (out / "en_seed2_check.json").write_text(json.dumps(check, indent=2), encoding="utf-8")
    pd.set_option("display.width", 220)
    print("ElasticNet seed-2 check:", check)
    print(metrics.round(3).to_string(index=False))
    show = ["kind", "model", "reference", "seeds", "without", "d_mean", "ci95_low", "ci95_high", "p",
            "pooled_gap", "cohorts_model_better", "n_cohorts", "reading"]
    print(paired[show].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
