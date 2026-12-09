"""Exploratory check: do CpGs under strong genetic control (GoDMC cis-mQTL) hurt LSO transfer?

Idea: a CpG whose level depends on a nearby common variant differs between cohorts with
different allele frequencies, which looks like a study offset to an age clock. If so, dropping
such CpGs from the screen could help leave-study-out prediction.

Input (``--godmc``): a per-CpG summary, either from the GoDMC API (Min et al. 2021 Nat Genet;
``godmc_api_zr.py``) or from Villicana et al. 2023 (``villicana_mqtl_zr.py``). A CpG is ``mqtl``
if it has a significant cis association with ``--effect-col`` >= ``--min-beta``: GoDMC
|beta| >= 0.5 SD per allele (p < 1e-8), or Villicana r2 >= 0.10 (FDR < 0.05).

Per outer LSO fold (``outer_folds.csv``), from the training-study rows only, inner-train and
validation rows as ``train_gnn.run_fold``:

* share of ``mqtl`` CpGs among the k screened CpGs vs among all eligible CpGs;
* batch share (eta squared by cohort, inner-train rows) of screened ``mqtl`` and other CpGs;
* ElasticNet validation MAE (years) for: ``all`` (the usual top-k screen), ``no_mqtl`` (top-k
  among CpGs that are not ``mqtl``, so still k CpGs), and ``random_drop`` (control: drop as many
  random screened CpGs as ``no_mqtl`` removes, refill with the next-ranked ones).

The outer test fold is never read, scored or printed. Exploratory: no protocol rule was fixed
before this run. Outputs: ``results/mqtl_check_zr<tag>/`` (``val_mae.csv``, ``overlap.csv``,
``config.json``).

    python src/mqtl_check_zr.py --godmc <path>/godmc_cpg_summary.csv --out-tag _s012 --seeds 0 1 2
    python src/mqtl_check_zr.py --godmc <villicana folder>/villicana_cpg_summary_zr.csv.gz \
        --effect-col max_r2_cis --min-beta 0.10 --out-tag _villicana_s012 --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from baseline_elasticnet import nested_feature_stats, prepare_design
from config import ADULT_AGE, DATA_DIR, RESULTS_DIR
from data import donor_ids, horvath_transform, study_groups
from laplacian_check_zr import between_fraction, summary
from seqgraph_check_zr import enet_mae
from splits import make_folds


def mqtl_flags(godmc: pd.DataFrame, cpgs: list[str], min_beta: float,
               effect_col: str = "max_abs_beta_cis") -> np.ndarray:
    """Boolean per matrix CpG: a significant cis-mQTL with ``effect_col`` >= ``min_beta``.

    GoDMC: |beta| in SD per allele (``max_abs_beta_cis``). Villicana 2023: variance explained
    (``max_r2_cis``, from ``villicana_mqtl_zr.py``).
    """
    g = godmc.set_index("cpg")
    strong = g.index[(g["n_cis_sig"] > 0) & (g[effect_col] >= min_beta)]
    return pd.Index(cpgs).isin(strong)


def candidates(X, age, cohorts, donors, fold_ids, seed, fold, n: int, max_missing: float) -> np.ndarray:
    """The n top-ranked eligible CpGs of one fold's inner-train screen (to look up in GoDMC).

    Same rows and statistics as ``fold_check``; only CpG indices are returned, no metric.
    """
    tr_all = np.flatnonzero(fold_ids != fold)
    hold = make_folds("lso", cohorts[tr_all], donors[tr_all], 6, seed=2000 + 1000 * seed + fold)
    tr = tr_all[hold != 0]
    miss, _, corr = nested_feature_stats(X, tr, horvath_transform(age[tr], ADULT_AGE), np.arange(len(tr)) % 2)
    return ranked_screen(miss[-1], corr[-1], max_missing, np.ones(len(corr[-1]), bool), n)


def ranked_screen(miss, corr, max_missing: float, allowed: np.ndarray, k: int) -> np.ndarray:
    """The k CpGs with the largest |r| among the allowed ones with miss <= max_missing (sorted)."""
    eligible = np.flatnonzero((miss <= max_missing) & allowed)
    order = np.argsort(-np.abs(corr[eligible]), kind="stable")
    return np.sort(eligible[order[:k]])


def fold_check(X, flags, age, cohorts, donors, fold_ids, seed, fold, args, looked_up=None):
    """All measurements for one outer LSO fold, from its training-study rows only.

    ``looked_up``: optional boolean per CpG, True if it was queried in GoDMC. Every CpG of every
    screen must have been queried (otherwise a missing lookup would pass as "no mQTL").
    """
    tr_all = np.flatnonzero(fold_ids != fold)          # the outer test fold is never touched
    hold = make_folds("lso", cohorts[tr_all], donors[tr_all], 6, seed=2000 + 1000 * seed + fold)
    tr, va = tr_all[hold != 0], tr_all[hold == 0]
    y_tr = horvath_transform(age[tr], ADULT_AGE)
    miss, mean, corr = nested_feature_stats(X, tr, y_tr, np.arange(len(tr)) % 2)
    miss, r = miss[-1], corr[-1]
    p = len(r)
    everything = np.ones(p, bool)
    n_unlooked = 0
    if looked_up is not None and getattr(args, "restrict_to_looked_up", False):
        # how many CpGs of the usual screen were never analysed by the mQTL source; then screen
        # only among analysed CpGs, so "no mQTL found" never stands in for "not analysed"
        n_unlooked = int((~looked_up[ranked_screen(miss, r, args.max_missing, everything, args.k)]).sum())
        everything = looked_up.copy()
    screens = {"all": ranked_screen(miss, r, args.max_missing, everything, args.k),
               "no_mqtl": ranked_screen(miss, r, args.max_missing, everything & ~flags, args.k)}
    n_drop = int(flags[screens["all"]].sum())
    rng = np.random.default_rng(9000 + 1000 * seed + fold)
    drop = rng.choice(screens["all"], n_drop, replace=False)
    allowed = everything.copy()
    allowed[drop] = False
    screens["random_drop"] = ranked_screen(miss, r, args.max_missing, allowed, args.k)
    if looked_up is not None:
        for name, c in screens.items():
            if not looked_up[c].all():
                raise RuntimeError(f"s{seed} f{fold} {name}: {int((~looked_up[c]).sum())} CpGs not looked up")

    key = {"seed": seed, "fold": fold, "n_inner_train": len(tr), "n_val": len(va), "k": args.k}
    eligible = (miss <= args.max_missing) & everything
    overlap = {**key, "mqtl_share_screened": float(flags[screens["all"]].mean()),
               "mqtl_share_eligible": float(flags[eligible].mean()), "n_mqtl_screened": n_drop,
               "n_usual_screen_not_analysed": n_unlooked}
    cols = screens["all"]
    A_tr = prepare_design(X, tr, cols, mean[cols], device="cpu")[0].double().numpy()
    g_tr = cohorts[tr]
    eta = between_fraction(A_tr, g_tr)
    f = flags[cols]
    overlap.update({f"batch_share_mqtl_{k}": v for k, v in summary(eta[f]).items()})
    overlap.update({f"batch_share_other_{k}": v for k, v in summary(eta[~f]).items()})
    print(f"  s{seed} f{fold} mQTL share: screened {overlap['mqtl_share_screened']:.3f}, eligible "
          f"{overlap['mqtl_share_eligible']:.3f}; batch share mQTL {overlap['batch_share_mqtl_share_median']:.3f} "
          f"vs other {overlap['batch_share_other_share_median']:.3f}", flush=True)

    inner = make_folds("lso", g_tr, donors[tr], args.cv_folds, seed=3000 + 1000 * seed + fold)
    splits = [(np.flatnonzero(inner != q), np.flatnonzero(inner == q)) for q in range(args.cv_folds)]
    mae = []
    for name, c in screens.items():
        Ft, cen, sc = prepare_design(X, tr, c, mean[c], device="cpu")
        Fv = prepare_design(X, va, c, mean[c], cen, sc, device="cpu")[0]
        v, nnz = enet_mae(Ft.double().numpy(), y_tr, Fv.double().numpy(), age[va], splits, args)
        mae.append({**key, "screen": name, "val_mae": v, "n_nonzero": nnz, "n_mqtl": int(flags[c].sum())})
        print(f"  s{seed} f{fold} {name:12s} validation MAE {v:.3f} ({nnz} non-zero)", flush=True)
    return overlap, mae


def main() -> None:
    """Run every requested (seed, fold) and write the tables."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--godmc", help="per-CpG GoDMC summary CSV (local file, from godmc_api_zr.py)")
    ap.add_argument("--write-candidates", help="pass 1: write the union of top --n-candidates CpGs per "
                    "fold to this text file (outside the repo) and stop")
    ap.add_argument("--n-candidates", type=int, default=4000)
    ap.add_argument("--out-tag")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--k", type=int, default=2000)
    ap.add_argument("--max-missing", type=float, default=0.10)
    ap.add_argument("--min-beta", type=float, default=0.5, help="threshold on --effect-col")
    ap.add_argument("--effect-col", default="max_abs_beta_cis",
                    help="effect column: max_abs_beta_cis (GoDMC) or max_r2_cis (Villicana 2023)")
    ap.add_argument("--restrict-to-looked-up", action="store_true",
                    help="screen only CpGs the mQTL source analysed (needed for Villicana: 4,098 matrix "
                         "CpGs were not analysed); without it, an unanalysed screened CpG stops the run")
    ap.add_argument("--n-alphas", type=int, default=20)
    ap.add_argument("--cv-folds", type=int, default=5)
    ap.add_argument("--max-iter", type=int, default=2000)
    ap.add_argument("--jobs", type=int, default=1)
    args = ap.parse_args()
    from build_common_cpgs import load_common_matrix

    t0 = time.time()
    X, cpgs, samples = load_common_matrix(mmap=True)
    folds = pd.read_csv(RESULTS_DIR / "splits" / "outer_folds.csv", index_col=0)
    assert list(folds.index) == list(samples.index), "outer folds and matrix rows differ"
    age = samples["Age"].to_numpy(dtype=np.float64)
    cohorts, donors = study_groups(samples), donor_ids(samples)
    if args.write_candidates:
        union = set()
        for seed in args.seeds:
            for fold in args.folds:
                c = candidates(X, age, cohorts, donors, folds[f"lso_s{seed}"].to_numpy(), seed, fold,
                               args.n_candidates, args.max_missing)
                union |= {cpgs[j] for j in c}
                print(f"  s{seed} f{fold}: union now {len(union)} CpGs", flush=True)
        with open(args.write_candidates, "w", newline="\n") as fh:
            fh.write("\n".join(sorted(union)) + "\n")
        return
    if not (args.godmc and args.out_tag):
        raise SystemExit("--godmc and --out-tag are needed for the check")
    out = RESULTS_DIR / f"mqtl_check_zr{args.out_tag}"
    if out.exists():
        raise SystemExit(f"{out} exists; pick a new --out-tag")
    godmc = pd.read_csv(args.godmc)
    flags = mqtl_flags(godmc, cpgs, args.min_beta, args.effect_col)
    looked_up = pd.Index(cpgs).isin(godmc.loc[godmc["fetched"] == 1, "cpg"])
    print(f"{flags.sum()} of {looked_up.sum()} looked-up CpGs flagged as strong cis-mQTL", flush=True)
    ov, mae = [], []
    for seed in args.seeds:
        for fold in args.folds:
            o, m = fold_check(X, flags, age, cohorts, donors, folds[f"lso_s{seed}"].to_numpy(), seed, fold, args,
                              looked_up)
            ov.append(o)
            mae += m
    out.mkdir(parents=True)
    pd.DataFrame(ov).to_csv(out / "overlap.csv", index=False, lineterminator="\n")
    pd.DataFrame(mae).to_csv(out / "val_mae.csv", index=False, lineterminator="\n")
    saved = vars(args).copy()
    try:                              # store a Data-relative path, never the local folder name
        saved["godmc"] = "<CS224W_DATA>/" + Path(args.godmc).resolve().relative_to(DATA_DIR.resolve()).as_posix()
    except ValueError:
        saved["godmc"] = Path(args.godmc).name
    (out / "config.json").write_text(json.dumps({**saved, "n_flagged": int(flags.sum()),
                                                 "runtime_min": round((time.time() - t0) / 60, 1)}, indent=2),
                                     newline="\n")
    print(pd.DataFrame(ov).mean(numeric_only=True).round(3).to_string())
    print(pd.DataFrame(mae).groupby("screen")["val_mae"].mean().round(3).to_string())


if __name__ == "__main__":
    main()
