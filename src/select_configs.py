"""Nested tuning: pick one setting per outer fold by validation MAE.

A tuning run (``train_gnn.py`` with several ``arch@settings`` models, e.g.
``--out-tag _tune_mlp``) stores, for every outer fold, each setting's validation
MAE (inner validation rows, which are part of the outer-training rows) and its
test predictions. For each fold we keep the setting with the lowest validation
MAE, so the test fold never influences the choice. The result is one "tuned"
model per architecture, evaluated like any other model.

Outputs in results/gnn_pilot<tag>/: selected.csv (chosen setting per fold),
tuned_metrics_pooled.csv and tuned_metrics_summary.csv (tuned models next to
the untuned ones in the run).

Run from ``Agent/``::

    C:\\venvs\\cs224w\\Scripts\\python.exe src/select_configs.py --run gnn_pilot_tune_mlp
"""

from __future__ import annotations

import argparse

import pandas as pd

from config import RESULTS_DIR
from metrics import grouped_metrics


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="results/<run> of a tuning run")
    args = ap.parse_args()
    out = RESULTS_DIR / args.run
    folds = pd.read_csv(out / "folds.csv")
    pred = pd.read_csv(out / "predictions.csv.gz")

    tuned = folds[folds.model.str.contains("@")].copy()
    tuned["arch"] = tuned.model.str.partition("@")[0]
    keys = ["arch", "protocol", "seed", "fold"]
    best = tuned.loc[tuned.groupby(keys).val_mae.idxmin(), keys + ["model", "val_mae", "test_mae"]]
    best.to_csv(out / "selected.csv", index=False)
    print("settings chosen (count over folds):")
    print(best.groupby(["arch", "protocol"]).model.value_counts().to_string())

    chosen = pred.merge(best[["protocol", "seed", "fold", "model", "arch"]], on=["protocol", "seed", "fold", "model"])
    chosen["model"] = chosen["arch"] + "_tuned"
    plain = pred[~pred.model.str.contains("@")]
    best_fixed = (tuned.groupby(["arch", "model"]).val_mae.mean().reset_index()
                  .sort_values("val_mae").groupby("arch").head(1))
    fixed = pred[pred.model.isin(best_fixed.model)].copy()     # one setting for all folds (for reference)
    fixed["model"] = fixed.model.str.partition("@")[0] + "_best_fixed"
    allp = pd.concat([plain, chosen.drop(columns="arch"), fixed], ignore_index=True)
    pooled = grouped_metrics(allp, ["model", "protocol", "seed"])
    pooled.to_csv(out / "tuned_metrics_pooled.csv", index=False)
    cols = ["mae", "medae", "bias", "pearson_r"]
    summ = pooled.groupby(["model", "protocol"])[cols].agg(["mean", "std"])
    summ.columns = [f"{c}_{s}" for c, s in summ.columns]
    summ = summ.reset_index()
    summ.to_csv(out / "tuned_metrics_summary.csv", index=False)
    print(summ.round(3).to_string(index=False))
    print("best single setting by mean validation MAE:", ", ".join(best_fixed.model))


if __name__ == "__main__":
    main()
