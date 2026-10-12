"""Paired comparison of two versions of our clocks on the benchmark's healthy controls.

``benchmark_eval.py`` gives one healthy-control MedAE and one total score per model and
seed. This script asks whether a change (for example quantile normalization, run
``gnn_final_qnorm``) lowers the error on the same samples, with uncertainty that respects
the study structure:

* per sample, the absolute error of each version is averaged over the seeds both runs have;
* the difference (B - A) of the healthy-control MAE and MedAE, with a 95% interval from a
  bootstrap over studies (studies are resampled with replacement; 2,000 draws);
* per seed: B - A of the MAE and MedAE (does every seed agree?);
* per study: how many studies get a lower MAE (and the 5 largest changes).

Samples: healthy controls (blood, saliva, buccal; known age) that both runs predicted,
as in ``benchmark_eval.py``. Negative differences mean B is better.

Run from ``Agent/``::

    C:\\venvs\\cs224w\\Scripts\\python.exe src/benchmark_paired.py --a gnn_final --b gnn_final_qnorm --out-tag _qnorm

Output: results/benchmark<tag>/paired_hc<suffix>.csv and paired_hc_by_study<suffix>.csv.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from benchmark_eval import TISSUES
from build_bench_matrix import SAMPLES as BENCH_SAMPLES
from config import RESULTS_DIR

N_BOOT = 2000


def cluster_bootstrap(a: np.ndarray, b: np.ndarray, study: np.ndarray, stat, n_boot: int = N_BOOT,
                      seed: int = 0) -> np.ndarray:
    """95% interval of ``stat(a_rows, b_rows)`` when whole studies are resampled with replacement."""
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(study == s) for s in np.unique(study)]
    out = np.empty(n_boot)
    for i in range(n_boot):
        rows = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
        out[i] = stat(a[rows], b[rows])
    return np.percentile(out, [2.5, 97.5])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", default="gnn_final", help="reference run (results/<run>/bench_predictions.csv.gz)")
    ap.add_argument("--b", default="gnn_final_qnorm", help="changed run")
    ap.add_argument("--models", nargs="*", default=None, help="models in both runs (default: all shared)")
    ap.add_argument("--out-tag", default="_qnorm", help="write to results/benchmark<tag>/")
    ap.add_argument("--suffix", default="", help="output file suffix, e.g. _sel (paired_hc<suffix>.csv)")
    ap.add_argument("--samples-from", default=None,
                    help="also keep only the samples this run predicted (default: those both runs predicted)")
    args = ap.parse_args()

    meta = pd.read_csv(BENCH_SAMPLES, sep="\t", index_col=0)
    hc = meta[meta.Tissue.isin(TISSUES) & meta.Age.notna() & (meta.Condition == "HC")]
    pa = pd.read_csv(RESULTS_DIR / args.a / "bench_predictions.csv.gz")
    pb = pd.read_csv(RESULTS_DIR / args.b / "bench_predictions.csv.gz")
    models = args.models or sorted(set(pa.model) & set(pb.model))
    seeds = sorted(set(pa.seed) & set(pb.seed))
    keep = hc.index[hc.index.isin(pa.SampleID) & hc.index.isin(pb.SampleID)]
    if args.samples_from:
        ps = pd.read_csv(RESULTS_DIR / args.samples_from / "bench_predictions.csv.gz", usecols=["SampleID"])
        keep = keep[keep.isin(ps.SampleID)]
    print(f"{len(keep)} healthy controls in {hc.loc[keep].DatasetID.nunique()} studies; seeds {seeds}; "
          f"models {models}")

    def abs_err(p, model):
        w = p[(p.model == model) & p.seed.isin(seeds)].pivot(index="SampleID", columns="seed", values="pred")
        return (w.reindex(keep).sub(hc.loc[keep, "Age"], axis=0)).abs()   # samples x seeds

    rows, by_study = [], []
    study = hc.loc[keep, "DatasetID"]
    for model in models:
        ea, eb = abs_err(pa, model), abs_err(pb, model)
        if ea.isna().any().any() or eb.isna().any().any():
            raise RuntimeError(f"{model}: missing predictions for some healthy controls or seeds")
        a, b = ea.mean(axis=1), eb.mean(axis=1)                  # per sample, averaged over seeds
        d = b - a
        args_ = (a.to_numpy(), b.to_numpy(), study.to_numpy())
        mae_ci = cluster_bootstrap(*args_, lambda x, y: y.mean() - x.mean())
        med_ci = cluster_bootstrap(*args_, lambda x, y: np.median(y) - np.median(x))
        st = pd.DataFrame({"a": a, "b": b, "study": study}).groupby("study").mean()
        st["diff"] = st.b - st.a
        st["n"] = study.value_counts().reindex(st.index)
        by_study.append(st.reset_index().assign(model=model))
        rows.append({"model": model, "n_hc": len(d), "n_studies": len(st),
                     "mae_a": a.mean(), "mae_b": b.mean(), "mae_diff": d.mean(),
                     "mae_diff_lo": mae_ci[0], "mae_diff_hi": mae_ci[1],
                     "medae_a": np.median(a), "medae_b": np.median(b), "medae_diff": np.median(b) - np.median(a),
                     "medae_diff_lo": med_ci[0], "medae_diff_hi": med_ci[1],
                     "mae_diff_per_seed": " ".join(f"{(eb[s] - ea[s]).mean():+.3f}" for s in seeds),
                     "medae_diff_per_seed": " ".join(f"{eb[s].median() - ea[s].median():+.3f}" for s in seeds),
                     "studies_better": int((st["diff"] < 0).sum()), "studies_worse": int((st["diff"] > 0).sum())})
    res = pd.DataFrame(rows)
    out = RESULTS_DIR / f"benchmark{args.out_tag}"
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / f"paired_hc{args.suffix}.csv", index=False)
    bs = pd.concat(by_study, ignore_index=True)
    bs.to_csv(out / f"paired_hc_by_study{args.suffix}.csv", index=False)
    print(res.round(3).to_string(index=False))
    for model in models:
        s = bs[bs.model == model].sort_values("diff")
        print(f"\n{model}: largest changes (B - A, MAE per study)")
        print(pd.concat([s.head(5), s.tail(5)])[["study", "n", "a", "b", "diff"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
