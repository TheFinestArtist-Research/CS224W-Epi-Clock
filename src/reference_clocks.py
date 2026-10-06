"""Published epigenetic clocks on the ComputAgeBench benchmark samples (reference points).

Clocks: Horvath (2013, pan-tissue), Hannum (2013, blood), PhenoAge (Levine 2018),
and Horvath skin & blood (2018). Coefficients come from the computage 0.1.7
wheel (ComputAgeBench, CC BY-SA 4.0), read straight from the zip in
``../Data/external/computage/`` (see ``download_external.py``); the package
itself is not installed or run. As in ComputAgeBench, a CpG missing from a
sample is filled with its SeSAMe 450K median beta value, and the weighted sum
goes through the clock's published output transform.

Outputs:
    results/benchmark/reference_predictions.csv.gz   (SampleID, model, pred)
    results/benchmark/reference_coverage.csv         (per clock and study: CpGs missing)

Run from ``Agent/``::

    C:\\venvs\\cs224w\\Scripts\\python.exe src/reference_clocks.py
"""

from __future__ import annotations

import io
import time
import zipfile

import numpy as np
import pandas as pd

from build_bench_matrix import SAMPLES as BENCH_SAMPLES
from config import ADULT_AGE, EXTERNAL_DIR, RESULTS_DIR
from data import horvath_inverse, read_study_matrix, study_files

WHEEL = EXTERNAL_DIR / "computage" / "computage-0.1.7-py3-none-any.whl"
CLOCK_DIR = "computage/models_library/clocks/"
OUT = RESULTS_DIR / "benchmark"

# name: (coefficient file, output transform of the weighted sum), as in computage's model definitions
CLOCKS = {
    "HorvathV1": ("Horvath1.csv", lambda s: horvath_inverse(s + 0.696, ADULT_AGE)),
    "Hannum": ("Hannum.csv", lambda s: s),
    "PhenoAgeV1": ("PhenoAge.csv", lambda s: s + 60.664),
    "HorvathV2": ("Horvath2.csv", lambda s: horvath_inverse(s - 0.447119319, ADULT_AGE)),
}


def read_wheel_csv(name: str, **kw) -> pd.DataFrame:
    """A CSV from the computage wheel's clock folder."""
    with zipfile.ZipFile(WHEEL) as z:
        return pd.read_csv(io.BytesIO(z.read(CLOCK_DIR + name)), **kw)


def main() -> None:
    t0 = time.time()
    bench = pd.read_csv(BENCH_SAMPLES, sep="\t", index_col=0)
    coefs = {name: read_wheel_csv(f, index_col=0)["CoefficientTraining"] for name, (f, _) in CLOCKS.items()}
    cpgs = sorted(set().union(*[c.index for c in coefs.values()]))
    medians = read_wheel_csv("sesame_450k_median.csv", index_col=0)["median"].reindex(cpgs)
    if medians.isna().any():
        raise ValueError(f"{int(medians.isna().sum())} clock CpGs have no SeSAMe median")

    files = study_files("benchmark")
    blocks, coverage = [], []
    for study, ids in bench.groupby("DatasetID", sort=False).groups.items():
        Xs, _ = read_study_matrix(files[study], cpgs, list(ids), batch_size=128, allow_missing=True)
        blocks.append(pd.DataFrame(Xs, index=ids, columns=cpgs))
        for name, c in coefs.items():
            sub = blocks[-1][c.index]
            coverage.append({"model": name, "DatasetID": study, "n_cpgs": len(c),
                             "cpgs_all_missing": int(sub.isna().all().sum()),
                             "values_missing_frac": round(float(sub.isna().to_numpy().mean()), 4)})
    X = pd.concat(blocks).loc[bench.index].fillna(medians)

    rows = []
    for name, (_, transform) in CLOCKS.items():
        pred = transform(X[coefs[name].index].to_numpy(np.float64) @ coefs[name].to_numpy())
        rows.append(pd.DataFrame({"SampleID": bench.index, "model": name, "pred": pred}))
    OUT.mkdir(parents=True, exist_ok=True)
    pd.concat(rows).to_csv(OUT / "reference_predictions.csv.gz", index=False)
    cov = pd.DataFrame(coverage)
    cov.to_csv(OUT / "reference_coverage.csv", index=False)
    print(cov.groupby("model")[["cpgs_all_missing", "values_missing_frac"]].mean().round(3).to_string())
    print(f"wrote {OUT / 'reference_predictions.csv.gz'} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
