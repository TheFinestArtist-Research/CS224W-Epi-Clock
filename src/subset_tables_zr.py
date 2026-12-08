"""P9 subset tables: real graph vs each control, and vs ElasticNet, within subgroups.

Reads only tracked LSO predictions of our own GNN pilots (no shared Data):

* P1 ``gnn_pilot_p1`` (GCN, 10 seeds), P2 ``gnn_pilot_p2`` (PNA, 3 seeds),
  P7 ``gnn_pilot_p7`` (GAT, GIN, GraphSAGE, 3 seeds) and
  ``gnn_pilot_lk_p7_rgcn`` (RGCN on the typed graph, 3 seeds).
* Subgroups: age group, platform and cell type (columns of predictions.csv.gz).

Per run, subgroup level and (model, reference) pair (``analyze_controls.pairs``):
the samples of that level are kept, MAE is taken per (seed, cohort), and the
difference d = MAE(reference) - MAE(model) is summarized with the same
two-way cluster-robust mean and 95% CI as the primary cohort test
(``analyze_controls.cohort_stats``). Positive d = the model (for example the
real graph) has the lower error.

Scale: cohort-mean MAE (every cohort that has samples in the level weighs the
same, whatever its sample count). It is not pooled MAE, so the numbers differ
from ``plot_subsets_zr.py``, which shows pooled subgroup MAE.

Status: descriptive and exploratory. protocol_p1.md fixes no reading rule for
subgroups, so there is no Holm family and no equivalence call here; a CI that
excludes 0 in one cell is not evidence of a graph effect. Levels with fewer than
``MIN_COHORTS`` cohorts get no CI (``ci_ok`` False).

Outputs (new folder, refuses to overwrite): results/subsets_zr<tag>/
subset_pairs_zr.csv, subset_counts_zr.csv and manifest_zr.json.

Run from the repo root::

    python -B src/subset_tables_zr.py --out-tag _p9
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess

import numpy as np
import pandas as pd

from analyze_controls import cohort_stats, pairs
from config import RESULTS_DIR
from data import study_groups

RUNS = {"gnn_pilot_p1": "P1", "gnn_pilot_p2": "P2", "gnn_pilot_p7": "P7", "gnn_pilot_lk_p7_rgcn": "P7"}
DIMS = {"age_group": "Age group", "Platform": "Platform", "CellType": "Cell type"}
MIN_COHORTS = 5          # below this, the cluster CI has too few clusters to be shown
MARGIN = 0.3             # passed to cohort_stats only; its equivalence flag is dropped here


def level_cells(pred: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Per-(seed, cohort) MAE per model, the outer fold per cell and samples per cohort.

    ``pred`` holds LSO rows of one subgroup level with a ``cohort`` column.
    """
    err = (pred.pred - pred.age).abs().rename("err")
    tab = pred.assign(err=err).groupby(["seed", "cohort", "model"]).err.mean().unstack("model")
    fold = pred.groupby(["seed", "cohort"]).fold.agg(["min", "max"])
    if (fold["min"] != fold["max"]).any():           # a cohort is scored by one fitted model per seed
        raise ValueError("a cohort is split across outer folds")
    n = pred.drop_duplicates("SampleID").groupby("cohort").size()
    return tab, fold["min"].rename("fold"), n


def pair_rows(tab: pd.DataFrame, fold: pd.Series, n: pd.Series) -> list[dict]:
    """Statistics of every (model, reference) pair in one level's cell table."""
    rows = []
    for model, ref, kind in pairs(list(tab.columns)):
        both = tab[[model, ref]].dropna()
        D = both[ref] - both[model]
        n_coh = D.index.get_level_values("cohort").nunique()
        row = {"kind": kind, "model": model, "reference": ref, "n_cohorts": n_coh,
               "n_seeds": D.index.get_level_values("seed").nunique(),
               "n_samples": int(n.reindex(D.index.get_level_values("cohort").unique()).sum()),
               "model_mae": float(both[model].groupby(level="cohort").mean().mean()),
               "ref_mae": float(both[ref].groupby(level="cohort").mean().mean()),
               "ci_ok": bool(n_coh >= MIN_COHORTS)}
        if row["ci_ok"]:
            s = cohort_stats(D, fold, n, MARGIN, n_boot=2_000)
            row.update({k: s[k] for k in ("mean_diff", "ci95_low", "ci95_high", "p_cluster", "wins")})
        else:
            dc = D.groupby(level="cohort").mean()
            row.update({"mean_diff": float(dc.mean()), "wins": int((dc > 0).sum())})
        rows.append(row)
    return rows


def build(runs: dict[str, str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(pair table, count table) for every run, subgroup dimension and level."""
    out, counts = [], []
    for run, step in runs.items():
        pred = pd.read_csv(RESULTS_DIR / run / "predictions.csv.gz")
        pred = pred[pred.protocol == "lso"].copy()
        if not np.isfinite(pred.pred).all():
            raise ValueError(f"{run}: non-finite predictions")
        pred["cohort"] = study_groups(pred)
        for dim, label in DIMS.items():
            for level, g in pred.groupby(dim, dropna=False):
                tab, fold, n = level_cells(g)
                base = {"step": step, "run": run, "dimension": label, "level": str(level)}
                counts.append({**base, "n_samples": int(n.sum()), "n_cohorts": len(n)})
                out += [{**base, **r} for r in pair_rows(tab, fold, n)]
    cols = ["step", "run", "dimension", "level", "kind", "model", "reference", "n_samples", "n_cohorts",
            "n_seeds", "model_mae", "ref_mae", "mean_diff", "ci95_low", "ci95_high", "p_cluster", "wins", "ci_ok"]
    return pd.DataFrame(out).reindex(columns=cols), pd.DataFrame(counts)


def sha256(path) -> str:
    """Hex digest of a file (provenance in the manifest)."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    """Build the tables and write them to a new results folder."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-tag", required=True, help="writes results/subsets_zr<tag>/")
    args = ap.parse_args()
    out = RESULTS_DIR / f"subsets_zr{args.out_tag}"
    if out.exists():
        raise SystemExit(f"{out} exists; pick a new --out-tag")
    table, counts = build(RUNS)
    out.mkdir(parents=True)
    table.to_csv(out / "subset_pairs_zr.csv", index=False)
    counts.to_csv(out / "subset_counts_zr.csv", index=False)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    manifest = {"script": "src/subset_tables_zr.py", "commit": commit, "scale": "cohort-mean MAE",
                "difference": "MAE(reference) - MAE(model); positive = model better",
                "status": "descriptive, exploratory; no reading rule, no multiplicity correction",
                "min_cohorts_for_ci": MIN_COHORTS,
                "inputs": {f"results/{r}/predictions.csv.gz": sha256(RESULTS_DIR / r / "predictions.csv.gz")
                           for r in RUNS},
                "rows": len(table)}
    (out / "manifest_zr.json").write_text(json.dumps(manifest, indent=2))
    print(f"wrote {out} ({len(table)} pair rows)")


if __name__ == "__main__":
    main()
