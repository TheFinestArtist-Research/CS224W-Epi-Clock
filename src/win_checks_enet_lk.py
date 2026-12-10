"""Post-hoc control for check C2 step 1: how strong can the ElasticNet side be? (exploratory)

Added on 2026-11-14 after the fit results were read; the reason and the reading are in
``log/2026-11-14_lk_gnn_win_checks.md``. In the fit run the rotation ensembles of the networks on S
were below the ElasticNet rotation ensemble. That ElasticNet chooses alpha by validation MSE on the
transformed age scale (the P1 rule), while the networks stop on validation MAE in years, and no
ElasticNet was fitted on all five groups. This script gives ElasticNet those options.

Same 15 inner units, rotations and scoring rows as ``win_checks_fit_lk.py`` (scoring rows = cohort
group 1 of the outer-training rows; no model sees them; no outer-test row enters a fit, a statistic
or a score).

  enet_<sel>|r<k>   the in-run 2,000-CpG ElasticNet of rotation k, with alpha chosen on its
                    validation group by <sel>: ``mse`` (MSE on the transformed scale: the P1 rule,
                    equal to ``enet|r<k>`` of the fit run), ``pmae`` (pooled MAE in years) or
                    ``cmae`` (cohort-mean MAE in years)
  enet5_<sel>       one ElasticNet on all five non-scoring groups (CpG screen and scaling on those
                    rows). Alpha by cross-validation over the three rotations: each rotation's
                    fitting rows are solved on this fit's alpha grid, and the alpha with the lowest
                    mean validation value over the three rotations is used.

The summary compares every variant with the network rotation ensembles of the fit run.

Outputs in results/win_checks<tag>/: ``pred_s<seed>_f<fold>.csv.gz`` and ``info_s<seed>_f<fold>.csv``
per unit, and with all units ``enet_variants.csv``, ``enet_variants_units.csv``, ``vs_networks.csv``
and ``readings.json``. A unit whose files exist is skipped.

Run from the repo root::

    python src/win_checks_enet_lk.py --out-tag _lk_enet --fit-tag _lk_fit
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import train_gnn
from baseline_elasticnet import prepare_design
from build_common_cpgs import load_common_matrix
from config import ADULT_AGE, RESULTS_DIR, default_device
from data import donor_ids, horvath_inverse, study_groups
from enet_gpu import enet_path_multi
from splits import make_folds
from train_gnn import build_parser, prepare_fold
from win_checks_fit_lk import ROTATIONS, SCORE_GROUP, git_commit
from win_checks_saved_lk import cohort_mae

SELECTORS = ("mse", "pmae", "cmae")
NETS = ("mlp_S", "gcn_S", "gcn_rewired_S", "gcn_empty_S")
N_REPS = 3                                           # model seeds per rotation in a network clock


def capture_prepare(X, cpg_names, tr, va, targets, cohorts, donors, age, seed, fold, args, rotation):
    """``prepare_fold`` with the ElasticNet path of its full fit captured.

    Returns (prep, alphas, weights [n_alphas, p], intercepts [n_alphas]) for the fit on all rows
    ``tr`` (the last slot of ``fit_enet``'s batch). The wrapper is the one of Anna's
    ``selection_metric_ac.py``.
    """
    captured = []
    orig = train_gnn.enet_path_multi

    def wrapped(At, yt, masks, alphas, *a, **kw):
        res = orig(At, yt, masks, alphas, *a, **kw)
        captured.append((np.asarray(alphas, dtype=np.float64).copy(), res))
        return res

    train_gnn.enet_path_multi = wrapped
    try:
        prep = prepare_fold(X, cpg_names, tr, va, targets, "random", cohorts, donors, age, seed, fold, args,
                            rotation=rotation)
    finally:
        train_gnn.enet_path_multi = orig
    assert len(captured) == 1, f"expected one ElasticNet path in prepare_fold, got {len(captured)}"
    alphas, (coefs, icepts, _, _, _) = captured[0]
    return prep, alphas, coefs[-1], icepts[-1]


def val_curves(A_va, w_path, b_path, y_va, age_va, cohorts_va) -> dict:
    """Validation value of every alpha for the three selectors (lower is better)."""
    pred = A_va.float() @ w_path.T + b_path                              # [n_va, n_alphas], transformed scale
    yt = torch.as_tensor(y_va, dtype=torch.float32, device=pred.device)
    mse = ((pred - yt[:, None]) ** 2).mean(dim=0)
    err = np.abs(horvath_inverse(pred.cpu().numpy(), ADULT_AGE) - np.asarray(age_va)[:, None])
    codes = pd.factorize(cohorts_va)[0]
    cmae = np.mean([err[codes == c].mean(axis=0) for c in range(int(codes.max()) + 1)], axis=0)
    return {"mse": mse.cpu().numpy().astype(np.float64), "pmae": err.mean(axis=0), "cmae": cmae}


def predict_years(A, w, b) -> np.ndarray:
    """Predictions in years of one ElasticNet (weights ``w``, intercept ``b``) for the design ``A``."""
    return horvath_inverse((A.float() @ w + b).cpu().numpy(), ADULT_AGE)


def run_unit(X, cpg_names, samples, cohorts, donors, folds, seed, fold, args):
    """Every ElasticNet variant of one unit. Returns (wide prediction frame, info frame)."""
    age = samples["Age"].to_numpy(dtype=np.float64)
    f = folds[f"lso_s{seed}"].to_numpy()
    tr_all = np.flatnonzero(f != fold)                           # outer-training rows only
    hold = make_folds("lso", cohorts[tr_all], donors[tr_all], 6, seed=2000 + 1000 * seed + fold)
    sc = tr_all[hold == SCORE_GROUP]
    dev = args.device
    targets = {"sc": lambda cols, fill, c, s, tf=None: prepare_design(X, sc, cols, fill, c, s,
                                                                     device=dev)[0].float()}
    preds, infos, preps = {}, [], {}
    for rot, val_group in ROTATIONS.items():
        va = tr_all[hold == val_group]
        fit = tr_all[(hold != SCORE_GROUP) & (hold != val_group)]
        assert not set(cohorts[sc]) & (set(cohorts[fit]) | set(cohorts[va])), "a scoring cohort is used for fitting"
        assert not set(cohorts[va]) & set(cohorts[fit]), "a validation cohort is in the fitting rows"
        t0 = time.time()
        prep, alphas, w, b = capture_prepare(X, cpg_names, fit, va, targets, cohorts, donors, age, seed, fold,
                                             args, rot)
        curves = val_curves(prep.A_va, w, b, prep.y_va, prep.age_va, cohorts[va])
        in_run = horvath_inverse(prep.base["sc"], ADULT_AGE)
        for sel in SELECTORS:
            k = int(np.argmin(curves[sel]))
            preds[f"enet_{sel}|r{rot}"] = predict_years(prep.A_t["sc"], w[k], b[k])
            row = {"arm": f"enet_{sel}", "rotation": rot, "alpha_index": k, "alpha": float(alphas[k]),
                   "n_alphas": len(alphas), "n_nonzero": int((w[k] != 0).sum()), "val_value": float(curves[sel][k]),
                   "n_fit": len(fit), "n_val": len(va), "fit_s": time.time() - t0}
            if sel == "mse":                                     # must be the in-run ElasticNet again
                assert k == int(prep.enet_info["best_alpha_index"]), "the MSE selector differs from fit_enet"
                row["max_abs_diff_in_run"] = float(np.abs(preds[f"enet_mse|r{rot}"] - in_run).max())
            infos.append(row)
        preps[rot] = (prep, va)

    # One fit on all five non-scoring groups; alpha by cross-validation over the three rotations.
    fit5 = tr_all[hold != SCORE_GROUP]
    assert not set(cohorts[sc]) & set(cohorts[fit5]), "a scoring cohort is used for fitting"
    t0 = time.time()
    # prepare_fold needs validation rows; its own alpha choice on them is not used.
    prep5, alphas5, w5, b5 = capture_prepare(X, cpg_names, fit5, tr_all[hold == 0], targets, cohorts, donors, age,
                                             seed, fold, args, 0)
    mean_curve = {sel: np.zeros(len(alphas5)) for sel in SELECTORS}
    for rot, (prep, va) in preps.items():
        At = torch.cat([prep.A_tr, prep.A_va]).float()
        yt = torch.as_tensor(np.concatenate([prep.y_tr, prep.y_va]), dtype=torch.float32, device=At.device)
        masks = torch.zeros(len(yt), 1, dtype=torch.float32, device=At.device)
        masks[:len(prep.y_tr), 0] = 1.0
        coefs, icepts, _, _, _ = enet_path_multi(At, yt, masks, alphas5, 0.5, 1e-4, 2000)
        curves = val_curves(prep.A_va, coefs[0], icepts[0], prep.y_va, prep.age_va, cohorts[va])
        for sel in SELECTORS:
            mean_curve[sel] += curves[sel] / len(preps)
    for sel in SELECTORS:
        k = int(np.argmin(mean_curve[sel]))
        preds[f"enet5_{sel}"] = predict_years(prep5.A_t["sc"], w5[k], b5[k])
        infos.append({"arm": f"enet5_{sel}", "rotation": -1, "alpha_index": k, "alpha": float(alphas5[k]),
                      "n_alphas": len(alphas5), "n_nonzero": int((w5[k] != 0).sum()),
                      "val_value": float(mean_curve[sel][k]), "n_fit": len(fit5), "n_val": 0,
                      "fit_s": time.time() - t0})
    frame = pd.DataFrame({"SampleID": samples.index[sc], "cohort": cohorts[sc], "age": age[sc], **preds})
    info = pd.DataFrame(infos)
    info.insert(0, "seed", seed)
    info.insert(1, "fold", fold)
    return frame, info


def load_units(folder: Path) -> pd.DataFrame:
    """All per-unit prediction files of a folder, indexed by (seed, fold, SampleID)."""
    frames = []
    for path in sorted(folder.glob("pred_s*_f*.csv.gz")):
        seed, fold = map(int, re.fullmatch(r"pred_s(\d+)_f(\d+)\.csv\.gz", path.name).groups())
        df = pd.read_csv(path)
        df.insert(0, "seed", seed)
        df.insert(1, "fold", fold)
        frames.append(df)
    return pd.concat(frames, ignore_index=True).set_index(["seed", "fold", "SampleID"]).sort_index()


def unit_mae(wide: pd.DataFrame, pred: pd.Series) -> pd.Series:
    """Cohort-mean MAE of ``pred`` in every unit (index: seed, fold)."""
    frame = pd.DataFrame({"res": pred - wide["age"], "cohort": wide["cohort"]})
    return frame.groupby(level=["seed", "fold"]).apply(
        lambda g: cohort_mae(g["res"].to_numpy(), g["cohort"].to_numpy()))


def summarize(out: Path, fit_folder: Path) -> None:
    """ElasticNet variants against each other and against the network rotation ensembles of the fit run."""
    mine, fit = load_units(out), load_units(fit_folder)
    assert mine.index.equals(fit.index), "the two runs do not hold the same scoring rows"
    assert np.allclose(mine["age"], fit["age"], atol=1e-3)
    check = max(float((mine[f"enet_mse|r{r}"] - fit[f"enet|r{r}"]).abs().max()) for r in range(3))

    clocks = {}
    for sel in SELECTORS:
        for r in range(3):
            clocks[f"enet_{sel}@r{r}"] = mine[f"enet_{sel}|r{r}"]
        clocks[f"enet_{sel}@rot"] = sum(mine[f"enet_{sel}|r{r}"] for r in range(3)) / 3
        clocks[f"enet5_{sel}"] = mine[f"enet5_{sel}"]
    maes = pd.DataFrame({name: unit_mae(mine, p) for name, p in clocks.items()})
    nets = {a: unit_mae(fit, sum(fit[[f"{a}|r{r}|s{s}" for s in range(N_REPS)]].mean(axis=1) for r in range(3)) / 3)
            for a in NETS}

    def by_seed(d: pd.Series) -> dict:
        return {f"s{s}": float(v) for s, v in d.groupby(level="seed").mean().items()}

    variants = pd.DataFrame([{"variant": name, "mae": m.mean(), **{f"mae_{k}": v for k, v in by_seed(m).items()}}
                             for name, m in maes.items()])
    strong = [f"enet_{sel}@rot" for sel in SELECTORS] + [f"enet5_{sel}" for sel in SELECTORS]
    rows = []
    for net, m_net in nets.items():
        for name in strong:
            d = maes[name] - m_net                           # positive: the network is lower
            rows.append({"network_rotation_ensemble": net, "mae_network": m_net.mean(), "elasticnet": name,
                         "mae_elasticnet": maes[name].mean(), "network_below": d.mean(), "sd": d.std(),
                         "units_network_better": int((d > 0).sum()), "n_units": len(d),
                         **{f"below_{k}": v for k, v in by_seed(d).items()}})
    vs = pd.DataFrame(rows)
    best = variants.set_index("variant").loc[strong, "mae"].idxmin()
    seed_cols = [c for c in vs.columns if c.startswith("below_s")]
    at_best = vs[vs.elasticnet == best].set_index("network_rotation_ensemble")
    reading = {"n_units": len(maes), "largest_difference_to_fit_run_enet": check,
               "strongest_elasticnet": best, "its_mae": float(maes[best].mean()),
               "network_below_strongest": at_best["network_below"].round(4).to_dict(),
               "below_in_all_fold_seeds": (at_best[seed_cols] > 0).all(axis=1).to_dict()}
    variants.round(4).to_csv(out / "enet_variants.csv", index=False)
    maes.round(4).reset_index().to_csv(out / "enet_variants_units.csv", index=False)
    vs.round(4).to_csv(out / "vs_networks.csv", index=False)
    (out / "readings.json").write_text(json.dumps(reading, indent=2))
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.float_format", "{:.3f}".format)
    print(variants.to_string(index=False))
    print(vs.to_string(index=False))
    print(json.dumps(reading, indent=1))


def main() -> None:
    """Parse the arguments, run every unit that is not on disk yet, and summarize."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="fold seeds (lso_s<seed>)")
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--k", type=int, default=2000, help="CpGs screened by |r| with age (as in P1)")
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--out-tag", required=True, help="output folder suffix, e.g. _lk_enet")
    ap.add_argument("--fit-tag", default="_lk_fit", help="suffix of the fit run with the network predictions")
    ap.add_argument("--out-dir", type=Path, default=None, help="other output folder (for smoke runs)")
    opts = ap.parse_args()
    out = opts.out_dir or RESULTS_DIR / f"win_checks{opts.out_tag}"
    out.mkdir(parents=True, exist_ok=True)
    args = build_parser().parse_args(["--models", "enet", "--k", str(opts.k), "--device", str(opts.device)])
    cfg = {**{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(opts).items()}, "device": str(opts.device),
           "command": " ".join([sys.executable, *sys.argv]), "commit": git_commit(), "torch": torch.__version__,
           "selectors": SELECTORS, "rotations": {str(r): {"validation_group": g} for r, g in ROTATIONS.items()},
           "scoring_group": SCORE_GROUP,
           "rows": "scoring rows = cohort group 1 of the outer-training rows; outer-test rows are never selected"}
    cfg_path = out / "config.json"
    runs = json.loads(cfg_path.read_text())["runs"] if cfg_path.exists() else []
    cfg_path.write_text(json.dumps({"runs": runs + [cfg]}, indent=2))

    t0 = time.time()
    X, cpg_names, samples = load_common_matrix(mmap=True)
    warnings.filterwarnings("ignore", message="The given NumPy array is not writable", category=UserWarning)
    cohorts, donors = study_groups(samples), donor_ids(samples)
    folds = pd.read_csv(RESULTS_DIR / "splits" / "outer_folds.csv", index_col=0)
    assert list(folds.index) == list(samples.index), "outer folds and matrix rows differ"
    print(f"mapped X {tuple(X.shape)} on {opts.device} in {time.time() - t0:.0f}s", flush=True)

    for seed in opts.seeds:
        for fold in opts.folds:
            pred_path, info_path = out / f"pred_s{seed}_f{fold}.csv.gz", out / f"info_s{seed}_f{fold}.csv"
            if pred_path.exists() and info_path.exists():
                print(f"seed {seed} fold {fold}: on disk, skipped", flush=True)
                continue
            t1 = time.time()
            frame, info = run_unit(X, cpg_names, samples, cohorts, donors, folds, seed, fold, args)
            frame.to_csv(pred_path, index=False, float_format="%.4f")
            info.round(6).to_csv(info_path, index=False)
            maes = {c: cohort_mae(frame[c].to_numpy() - frame["age"].to_numpy(), frame["cohort"].to_numpy())
                    for c in frame.columns[3:]}
            print(f"seed {seed} fold {fold} ({(time.time() - t1) / 60:.1f} min): "
                  + ", ".join(f"{c} {m:.2f}" for c, m in maes.items()), flush=True)
    if len(list(out.glob("pred_s*_f*.csv.gz"))) == len(opts.seeds) * len(opts.folds) and opts.out_dir is None:
        summarize(out, RESULTS_DIR / f"win_checks{opts.fit_tag}")
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
