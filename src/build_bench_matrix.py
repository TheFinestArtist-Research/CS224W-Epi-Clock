"""Extract the benchmark samples on the training common-CpG set.

Our clocks use only CpGs from ``train_common_cpgs.txt`` (measured in all 46
training studies). This script reads every ComputAgeBench benchmark study once
and stores those CpGs as one float32 matrix, in the same column order as the
training matrix:

    ../Data/processed/bench_common_betas.npy     (n_bench_samples x 180,335, NaN = missing)
    ../Data/processed/bench_common_samples.tsv   (meta rows, same order)
    results/benchmark/bench_coverage.csv         (per study: CpGs absent, NaN fraction)

Benchmark studies on other arrays lack some CpGs (27K has about 25k probes;
EPICv2 dropped some 450K probes). Those columns are NaN; models fill them with
their training mean, as for any other missing value.

Run from ``Agent/``::

    C:\\venvs\\cs224w\\Scripts\\python.exe src/build_bench_matrix.py
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from build_common_cpgs import CPGS
from config import PROCESSED_DIR, RESULTS_DIR
from data import cpg_row_map, load_meta, read_probe_ids, read_study_matrix, sample_columns, study_files
from memmap_pages import release_pages

BETAS = PROCESSED_DIR / "bench_common_betas.npy"
SAMPLES = PROCESSED_DIR / "bench_common_samples.tsv"
OUT = RESULTS_DIR / "benchmark"


def load_bench_matrix(mmap: bool = True) -> tuple[np.ndarray, list[str], pd.DataFrame]:
    """Benchmark matrix (memory-mapped by default), its CpG names, and its meta rows."""
    X = np.load(BETAS, mmap_mode="r" if mmap else None)
    cpgs = CPGS.read_text().split()
    samples = pd.read_csv(SAMPLES, sep="\t", index_col=0)
    if X.shape != (len(samples), len(cpgs)):
        raise RuntimeError("benchmark files are out of sync; rerun build_bench_matrix.py --force")
    return X, cpgs, samples


def gather_columns(X: np.ndarray, cols: np.ndarray, chunk: int = 512) -> np.ndarray:
    """X[:, cols] for a large memory-mapped X, reading ``chunk`` rows at a time."""
    out = np.empty((X.shape[0], len(cols)), dtype=np.float32)
    for i in range(0, X.shape[0], chunk):
        out[i:i + chunk] = X[i:i + chunk][:, cols]
        release_pages(X)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="rebuild even if the files exist")
    ap.add_argument("--batch-size", type=int, default=128, help="samples read per parquet call")
    args = ap.parse_args()
    if BETAS.exists() and SAMPLES.exists() and not args.force:
        print(f"{BETAS.name} exists; use --force to rebuild")
        return

    t0 = time.time()
    cpgs = CPGS.read_text().split()
    meta = load_meta("benchmark")
    files = study_files("benchmark")
    if set(meta.DatasetID) - set(files):
        raise SystemExit(f"missing study files: {sorted(set(meta.DatasetID) - set(files))}")

    # One block of rows per study, in meta order within the study.
    order = []
    for study in sorted(meta.DatasetID.unique()):
        in_file = set(sample_columns(files[study]))
        ids = [s for s in meta.index[meta.DatasetID == study] if s in in_file]
        if len(ids) < (meta.DatasetID == study).sum():
            print(f"  {study}: {(meta.DatasetID == study).sum() - len(ids)} meta samples not in file")
        order.append((study, ids))
    n = sum(len(ids) for _, ids in order)
    X = np.lib.format.open_memmap(PROCESSED_DIR / "bench_common_betas.tmp.npy", mode="w+",
                                  dtype=np.float32, shape=(n, len(cpgs)))
    rows, report, start = [], [], 0
    for study, ids in order:
        t1 = time.time()
        present = cpg_row_map(read_probe_ids(files[study]))
        Xs, _ = read_study_matrix(files[study], cpgs, ids, batch_size=args.batch_size, allow_missing=True)
        X[start:start + len(ids)] = Xs
        absent = np.array([c not in present for c in cpgs])
        report.append({"DatasetID": study, "Platform": "+".join(sorted(meta.loc[ids, "Platform"].unique())),
                       "n_samples": len(ids), "cpgs_absent_frac": round(float(absent.mean()), 4),
                       "nan_frac": round(float(np.isnan(Xs).mean()), 4),
                       "nan_frac_present_cpgs": round(float(np.isnan(Xs[:, ~absent]).mean()), 4)
                       if (~absent).any() else 1.0})
        rows += ids
        start += len(ids)
        print(f"  {study:10s} {len(ids):5d} samples  absent {absent.mean():6.1%}  "
              f"NaN {report[-1]['nan_frac']:6.1%}  ({time.time() - t1:.0f}s)", flush=True)
        del Xs
    X.flush()
    del X
    (PROCESSED_DIR / "bench_common_betas.tmp.npy").replace(BETAS)
    meta.loc[rows].to_csv(SAMPLES, sep="\t")
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(report).to_csv(OUT / "bench_coverage.csv", index=False)
    print(f"wrote {BETAS} ({n} x {len(cpgs)}) in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
