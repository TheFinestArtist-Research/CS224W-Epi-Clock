"""P8 (substitute): our P1 GCN and Graph-EN on the Kaggle LSO rows of P3-P6.

reports/plan/protocol_p1.md section 8, entry "2026-12-08 21:45 PST, P8 substitute", fixes the rules. The
planned P8 clocks (R* and H*) were never chosen (S1-S5 did not run), so this runs the frozen P1
models instead, with no tuning on the Kaggle data.

Rows: exactly those of P6 (``baselines_graphage_lso.split_rows``), the same rows as the GraphAge,
RelAge-GNN and graphage-seq LSO runs (P3-P5): the seed-0 LSO outer folds on the Kaggle GraphAge
data (3,707 test samples, 37 test studies), validation = study group 2 of 5 of the outer-training
studies, inner-train = the other outer-training rows. Every choice (CpGs, scaling, graph,
ElasticNet penalty, Graph-EN strength, epoch) uses inner-train or validation rows only. No model
is refit on the validation rows. The test rows are predicted once per fit, after training.

Models (``train_gnn.fit_models``, P1 settings = the train_gnn.py defaults: top 2000 CpGs by
inner-train |r| with age, at most 10% missing; co-methylation graph |r| >= 0.45, 10 partners;
GCN hidden 32, 2 layers, dropout 0.2, AdamW lr 1e-3, wd 1e-4, batch 128, up to 150 epochs,
patience 20):
  enet           in-run ElasticNet on the same 2000 CpGs (penalty by validation MSE)
  gcn            GNNClock GCN on the co-methylation graph
  gcn_rewired    the same GCN on a degree-preserving rewiring of that graph
  gcn_empty      the same GCN with no edges
  genet          Graph-EN (Laplacian-regularized ElasticNet) on the co-methylation graph
  genet_rewired  Graph-EN on the rewired graph
Seeds 0, 1, 2 change the model and control-graph seeds (``train_gnn.model_seed`` / ``graph_seed``),
not the rows.

Outputs (results/p8_kaggle_lk/):
  predictions.csv.gz  sample, dataset, age, fold, seed, model, pred (test rows only)
  fits.csv            one row per (seed, fold, model): sizes, choices, validation MAE, timing
  config.json         settings, row counts, run time
A (seed, fold) unit already in fits.csv is skipped, so a stopped run resumes.

``--dry-run``: loads the data, checks the rows against results/graphage_lso_baselines/splits.csv,
and fits fold 0, seed 0 with validation rows only (no test rows are built or predicted), for
timing and memory. It writes nothing.

Run from the repo root::

    C:/venvs/cs224w/Scripts/python.exe src/p8_kaggle_lk.py --dry-run
    C:/venvs/cs224w/Scripts/python.exe src/p8_kaggle_lk.py
"""

from __future__ import annotations

import argparse
import json
import time
import warnings

import numpy as np
import pandas as pd
import torch

import kaggle_altumage as ka
from baseline_elasticnet import prepare_design
from baselines_graphage_lso import OUT as P6_DIR, atomic_csv, outer_folds, split_rows
from config import RESULTS_DIR
from train_gnn import build_parser, check_run_knobs, fit_models, model_args, parse_model

OUT = RESULTS_DIR / "p8_kaggle_lk"
MODELS = ("enet", "gcn", "gcn_rewired", "gcn_empty", "genet", "genet_rewired")
SEEDS = (0, 1, 2)
FOLDS = (0, 1, 2, 3, 4)
# fit_models uses its protocol argument only for the in-run ElasticNet's out-of-fold split, which
# only "enet+" correction models read (none here). Study-grouped ("lso") 5-fold splits of these
# inner-train studies fail the size-balance rule, so the split is by sample ("random"). Penalty
# choice and every prediction of every model here use all inner-train rows and do not depend on it.
CROSSFIT_PROTOCOL = "random"


def p1_args(device: str) -> argparse.Namespace:
    """The train_gnn.py defaults (= the P1 settings) with our model list and device."""
    args = build_parser().parse_args(["--models", *MODELS, "--device", device, "--protocols", "lso"])
    for m in args.models:
        parse_model(m)
        if model_args(m, args).k != args.k:
            raise SystemExit(f"{m}: per-model k is not allowed here")
    check_run_knobs(args)
    return args


def load():
    """Kaggle blood studies as in P6, with the P6 fold of each sample (checked like P6)."""
    t0 = time.time()
    X, meta, _ = ka.load_blood_studies()
    ids = meta.index.astype(str).to_numpy()
    datasets = meta["dataset"].astype(str).to_numpy()
    folds = outer_folds()
    if set(ids) != set(folds.index) or len(ids) != len(folds):
        raise RuntimeError(f"loaded samples ({len(ids)}) differ from the fold file's ({len(folds)})")
    if not (folds.loc[ids, "dataset"].astype(str).to_numpy() == datasets).all():
        raise RuntimeError("dataset labels differ between the loaded rows and the fold file")
    fold_of = folds.loc[ids, "fold"].to_numpy()
    print(f"loaded {X.shape} from {meta['file'].nunique()} files in {time.time() - t0:.0f}s", flush=True)
    return X, meta, ids, datasets, fold_of


def check_rows(ids: np.ndarray, datasets: np.ndarray, fold_of: np.ndarray) -> dict:
    """Our row sets per fold; stop unless they equal P6's splits.csv (sample, fold, role)."""
    rows = {f: split_rows(datasets, fold_of, f) for f in FOLDS}
    ours = pd.concat([pd.DataFrame({"sample": ids[r], "fold": f, "role": role})
                      for f, rr in rows.items() for role, r in rr.items()], ignore_index=True)
    p6 = pd.read_csv(P6_DIR / "splits.csv", usecols=["sample", "fold", "role"], dtype={"sample": str})
    key = ["sample", "fold", "role"]
    a = ours.sort_values(key).reset_index(drop=True)
    b = p6.sort_values(key).reset_index(drop=True)
    if not a.equals(b):
        raise RuntimeError("row sets differ from results/graphage_lso_baselines/splits.csv")
    n_test = sum(len(r["test"]) for r in rows.values())
    print(f"rows equal P6's splits.csv; {n_test} test samples in {len(rows)} folds", flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    args = p1_args(a.device)
    warnings.filterwarnings("ignore", message="The given NumPy array is not writable", category=UserWarning)
    X, meta, ids, datasets, fold_of = load()
    rows = check_rows(ids, datasets, fold_of)
    age = meta["age"].to_numpy(dtype=np.float64)
    donors = ids.copy()                                  # no donor IDs in the Kaggle data
    t0 = time.time()

    if a.dry_run:
        r = rows[0]
        _, infos = fit_models(X, ka.load_altumage_cpgs(), r["inner_train"], r["val"], {},
                              CROSSFIT_PROTOCOL, datasets, donors, age, 0, 0, args, {"seed": 0, "fold": 0})
        for i in infos:
            print({k: i.get(k) for k in ("model", "n_train", "n_val", "k", "time_s", "prep_s", "best_epoch",
                                         "epochs_run", "val_mae", "n_edges", "gpu_peak_reserved_gb")}, flush=True)
        print(f"dry run done in {time.time() - t0:.0f}s (no test rows built)", flush=True)
        return

    OUT.mkdir(parents=True, exist_ok=True)
    pred_path, fit_path, set_path = OUT / "predictions.csv.gz", OUT / "fits.csv", OUT / "settings.json"
    settings = {"models": list(MODELS), "seeds": list(SEEDS), "folds": list(FOLDS), "device": a.device,
                "crossfit_protocol": CROSSFIT_PROTOCOL,
                "train_gnn_args": {k: v for k, v in sorted(vars(args).items()) if isinstance(v, (int, float, str, bool))}}
    if fit_path.exists():                               # resume only with the same settings
        saved = json.loads(set_path.read_text()) if set_path.exists() else None
        if saved != json.loads(json.dumps(settings)):
            raise SystemExit(f"{OUT} holds fits with other settings; move it away first")
    set_path.write_text(json.dumps(settings, indent=2))
    fits = pd.read_csv(fit_path).to_dict("records") if fit_path.exists() else []
    done = {(int(f["seed"]), int(f["fold"])) for f in fits}
    preds = []
    if pred_path.exists():                               # keep only the rows of finished units
        prev = pd.read_csv(pred_path, dtype={"sample": str}, float_precision="round_trip")
        preds = [prev[[(s, f) in done for s, f in zip(prev.seed, prev.fold)]]]
    cpg_names = ka.load_altumage_cpgs()
    for seed in SEEDS:
        for fold in FOLDS:
            if (seed, fold) in done:
                continue
            t1 = time.time()
            r = rows[fold]
            te = r["test"]
            targets = {"te": lambda cols, fill, c, s, tf=None, te=te: prepare_design(
                X, te, cols, fill, c, s, device=args.device, transform=tf)[0].float()}
            out, infos = fit_models(X, cpg_names, r["inner_train"], r["val"], targets, CROSSFIT_PROTOCOL, datasets, donors,
                                    age, seed, fold, args, {"seed": seed, "fold": fold})
            unit = []
            for info in infos:
                m = info["model"]
                unit.append(pd.DataFrame({"sample": ids[te], "dataset": datasets[te], "age": age[te],
                                          "fold": fold, "seed": seed, "model": m, "pred": out[m]["te"]}))
                fits.append({k: v for k, v in info.items() if not isinstance(v, (list, dict))})
            preds.extend(unit)
            # Write predictions first, then fits: a unit counts as done only when both are saved.
            atomic_csv(pd.concat(preds, ignore_index=True), pred_path)
            atomic_csv(pd.DataFrame(fits), fit_path)
            print(f"seed {seed} fold {fold} done in {time.time() - t1:.0f}s "
                  f"({', '.join(i['model'] + ' val ' + format(i.get('val_mae', float('nan')), '.2f') for i in infos)})",
                  flush=True)
            torch.cuda.empty_cache() if a.device.startswith("cuda") else None
    (OUT / "config.json").write_text(json.dumps({
        "script": "src/p8_kaggle_lk.py", "models": list(MODELS), "seeds": list(SEEDS), "folds": list(FOLDS),
        "train_gnn_args": {k: v for k, v in vars(args).items() if isinstance(v, (int, float, str, list, bool))},
        "n_samples": int(len(ids)), "n_test": int(sum(len(r["test"]) for r in rows.values())),
        "rows": "P6 splits (results/graphage_lso_baselines/splits.csv), checked equal",
        "runtime_min": round((time.time() - t0) / 60, 1), "torch": torch.__version__,
        "date": time.strftime("%Y-%m-%d %H:%M %Z")}, indent=2))
    print(f"all units done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
