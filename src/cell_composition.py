"""Blood cell composition of every sample by reference-based deconvolution.

Why: the cell mix differs a lot across studies. Whole blood is about 60%
neutrophils, while PBMC (peripheral blood mononuclear cells) has almost none,
and sorted-cell studies hold one cell type. Many CpGs in an epigenetic clock
differ between cell types, so a study with an unusual cell mix can look
"shifted" to a clock trained mostly on whole blood. Our GNNs failed on the
EPIC study GSE147740 (labeled PBMC) under leave-study-out (one GCN predicted
the whole study 12.7 years too young). We estimate the cell mix of every
sample to test whether a PBMC-like cell mix explains that failure, to check
the study cell-type labels, and to give the models a cell-mix covariate later.

Findings (exact numbers in results/cell_composition/summary.json, "headline")
  * The PBMC-vs-whole-blood explanation for the GSE147740 GNN failure is not
    supported: by composition the study is granulocyte-rich like whole blood.
    Three checks agree: plain NNLS (neutrophil 0.79), NNLS with an intercept
    (0.76) or with a sum-to-one constraint (0.70), and a model-free neutrophil
    marker contrast (0.03; whole-blood studies 0.00-0.16 at the 10th-90th
    percentile, PBMC studies 0.67-0.73).
  * Its absolute estimates (neutrophil 0.79, NK and B cells near 0) are
    unreliable, because its whole beta distribution is shifted: the NNLS raw
    sum is 0.81, the intercept fit needs an offset of -0.039 (whole blood
    +0.002), and only 11.3% of its betas are > 0.8 (16-49% in the other
    bulk-blood training studies). None of its 1,024 samples passes the ``ok``
    flag (91% of the other bulk-blood training samples do).
  * GSE234461 (raw sum 0.876) and GSE235717 (0.852) also have low raw sums
    (and few betas > 0.8) but only moderate LSO errors, so a low raw sum alone
    does not predict a failure.
  * Within-study correlations of the per-sample LSO error with the cell mix are
    weak (|Spearman rho| <= 0.27), so they are secondary evidence only.

Method (Houseman et al. 2012, the minfi ``projectCellType`` default): a
reference matrix R (CpGs x 6 cell types) holds the mean beta value of each
purified blood cell type. For one sample with beta vector b on the reference
CpGs, solve the non-negative least squares problem

    min_p ||R p - b||^2   subject to   p >= 0,

using only the reference CpGs that are measured (non-NaN) in that sample. We
report the raw proportions p, their sum (close to 1 for blood; far from 1
means the reference fits badly), the normalized proportions p / sum(p), the
number of CpGs used, and the residual RMSE. Samples with fewer than
``MIN_CPGS`` usable CpGs (the 27K benchmark studies) get NaN proportions.

Difference from minfi: ``estimateCellCounts`` first quantile-normalizes the
samples together with the raw purified-cell arrays of the reference, and only
then projects. This pipeline skips that step and uses the published reference
means directly, so an array-level shift of a whole study (for example a beta
distribution pulled toward the middle) goes straight into the estimates. The
raw sum, the RMSE, the ``ok`` flag, and the shift checks below show when that
happens.

Per-sample uncertainty: on simulated mixtures of the real references with
noise SD 0.04 (tests/test_cell_composition.py) the mean absolute error is
below 0.02 (0.014 Reinius, 0.016 Salas), but single samples can be off by
about 0.05-0.1 for the minor lymphoid types (NK, B, CD8+ T, and CD4+ T; worst
case 0.08). The simulation has no reference mismatch, so real errors are
larger. Prefer study means; treat per-sample values of these types as noisy.

Quality flag ``ok`` (stored per sample and reference): raw_sum in
``RAW_SUM_RANGE`` = [0.9, 1.1] and rmse < ``RMSE_MAX`` = 0.08. The RMSE cutoff
is about twice the median training RMSE (0.040) and near the 99th percentile
of the training bulk-blood RMSE (0.083) with the Reinius reference. Both limits
come from training rows only.

Shift checks (stored per sample and reference; see ``load_composition_quality``):
  neutrophil_intercept_fit    neutrophil share from min ||R p + c - b|| with p >= 0
                              and a free intercept c (c absorbs an additive shift)
  intercept_fit_offset        that intercept c
  neutrophil_sum_to_one_fit   neutrophil share with p >= 0 and sum(p) = 1
  neutrophil_marker_contrast  model-free: mean beta of neutrophil-hypomethylated
                              marker CpGs minus the mean of neutrophil-hypermethylated
                              ones. Markers are reference CpGs where the neutrophil mean
                              differs from every other cell type by > MARKER_DELTA = 0.2
                              (Reinius: 19 hypo, 7 hyper). An additive shift cancels.
                              Near 0 for whole blood, about 0.7 for PBMC.
  frac_beta_gt_0.8, median_beta   over all observed common CpGs of the sample
                              (reference independent)

References (6 cell types: neutrophil, NK, B, CD4+ T, CD8+ T, monocyte; 600
CpGs each), read from the computage 0.1.7 wheel (CC BY-SA 4.0):
  * ``salas``:   Salas et al. 2018, Genome Biology (EPIC, FlowSorted.Blood.EPIC;
                 built from study GSE110554, which is also one of our training studies).
  * ``reinius``: Reinius et al. 2012, PLoS ONE (450K, 6 adult donors).
We use only the reference CpGs inside our 180,335-CpG common set, so every
sample is deconvolved on the same CpGs (comparable features across studies).
``PRIMARY`` names the reference used downstream. It was chosen on training
rows only (benchmark numbers are descriptive); both are computed and stored.

Leakage: deconvolution uses an external reference and each sample's own beta
values. It uses no ages and no other samples, so computing it for all
training and benchmark samples up front cannot leak labels across folds. The
reference choice and the ``ok`` cutoffs use training rows only.

Outputs
  ../Data/processed/cell_composition_train.parquet   per sample, both references
  ../Data/processed/cell_composition_bench.parquet   (columns "<ref>__<field>" and "sample__<field>")
  results/cell_composition/*.csv, summary.json
  figures/fig_cell_composition.png

Run from ``Agent/`` (about 2 minutes with ``--force``: it reads both
memory-mapped matrices once, row block by row block, about 30 s for training
and 80 s for the benchmark; without ``--force`` only the tables and the figure
are rebuilt, in about 10 s)::

    C:\\venvs\\cs224w\\Scripts\\python.exe src/cell_composition.py [--force]
"""

from __future__ import annotations

import argparse
import json
import time
import warnings

import numpy as np
import pandas as pd
from scipy import optimize, stats

from config import PROCESSED_DIR, RESULTS_DIR

OUT = RESULTS_DIR / "cell_composition"
PARQUET = {"train": PROCESSED_DIR / "cell_composition_train.parquet",
           "benchmark": PROCESSED_DIR / "cell_composition_bench.parquet"}

# Cell types in the column order of the reference files.
CELL_TYPES = ["neutrophil", "nk_cell", "b_cell", "cd4_t_cell", "cd8_t_cell", "monocyte"]
REFERENCES = {"salas": "EPIC_salas_18_reference.csv", "reinius": "450K_reinius_12_reference.csv"}
# Reference used downstream, chosen on TRAINING rows only (results/cell_composition/reference_quality.csv):
# Reinius wins 4 of 5 criteria. It has 222 vs 113 CpGs in our common set (Salas loses its 343 EPIC-only
# CpGs), 35-43 marker CpGs per cell type (Salas 11-30), lower bulk-blood residual RMSE (0.0422 vs 0.0448),
# raw sums closer to 1 (median |sum - 1| 0.047 vs 0.071), and a higher median sorted-cell purity (0.872 vs
# 0.855, GSE110554 excluded); the mean purity is slightly lower (0.818 vs 0.826). write_tables() warns if
# the training-only choice ever disagrees with this constant.
PRIMARY = "reinius"
MIN_CPGS = 50  # fewer usable reference CpGs than this -> NaN proportions
RAW_SUM_RANGE = (0.9, 1.1)  # 'ok' needs the raw NNLS sum inside this range ...
RMSE_MAX = 0.08             # ... and the residual RMSE below this (see the module docstring)
MARKER_DELTA = 0.2          # neutrophil marker: differs from every other cell type by more than this
SUM_TO_ONE_WEIGHT = 1e3     # penalty-row weight that enforces sum(p) = 1 in the NNLS variant
HIGH_BETA = 0.8             # per-sample share of betas above this (a beta-distribution shift check)
SALAS_STUDY = "GSE110554"   # the Salas reference was built from this training study

# Sorted-cell labels (after data.normalize_celltype) -> the reference cell type(s) they should be.
SORTED_LABELS = {
    "Neutrophils": ["neutrophil"], "CD15+ Neutrophils": ["neutrophil"],
    "Granulocytes": ["neutrophil"], "CD15+ Granulocytes": ["neutrophil"],
    "CD14+ Monocytes": ["monocyte"], "CD11b+CD33+CD15- Monocytes": ["monocyte"],
    "CD19+ B cells": ["b_cell"], "CD56+ NK cells": ["nk_cell"],
    "CD4+ T cells": ["cd4_t_cell"], "CD4+ Naive T cells": ["cd4_t_cell"], "CD4+ Memory T cells": ["cd4_t_cell"],
    "CD8+ T cells": ["cd8_t_cell"], "CD8+ Naive T cells": ["cd8_t_cell"],
    "CD3+ T cells": ["cd4_t_cell", "cd8_t_cell"],
}
BULK_LABELS = ["Whole blood", "Buffy coat", "PBL", "PBMC"]
FOCUS_STUDY = "GSE147740"
QUALITY_COLUMNS = ["raw_sum", "rmse", "n_cpgs", "ok", "neutrophil_intercept_fit", "intercept_fit_offset",
                   "neutrophil_sum_to_one_fit", "neutrophil_marker_contrast", "frac_beta_gt_0.8", "median_beta"]


# ---------------------------------------------------------------- deconvolution

def load_reference(name: str = PRIMARY) -> pd.DataFrame:
    """Reference matrix (CpGs x CELL_TYPES, mean beta per purified cell type) from the computage wheel."""
    from reference_clocks import read_wheel_csv  # local import: tests can run without the wheel
    ref = read_wheel_csv(REFERENCES[name], index_col=0)
    return ref[CELL_TYPES].astype(np.float64)


def _solve(Rm: np.ndarray, b: np.ndarray, model: str) -> tuple[np.ndarray, float]:
    """One sample: proportions p >= 0 and an intercept (0 unless model == 'intercept')."""
    k = Rm.shape[1]
    if model == "nnls":
        return optimize.nnls(Rm, b)[0], 0.0
    if model == "intercept":  # free intercept c = c_plus - c_minus with c_plus, c_minus >= 0
        one = np.ones((len(b), 1))
        q = optimize.nnls(np.hstack([Rm, one, -one]), b)[0]
        return q[:k], float(q[k] - q[k + 1])
    if model == "sum_to_one":  # a heavily weighted extra row asks for sum(p) = 1
        w = SUM_TO_ONE_WEIGHT
        return optimize.nnls(np.vstack([Rm, np.full((1, k), w)]), np.append(b, w))[0], 0.0
    raise ValueError(f"unknown model {model!r}; choose 'nnls', 'intercept', or 'sum_to_one'")


def _deconvolve(B: np.ndarray, R: np.ndarray, min_cpgs: int, model: str):
    """Shared loop of deconvolve() and deconvolve_with_offset()."""
    B = np.asarray(B, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    n, k = B.shape[0], R.shape[1]
    raw = np.full((n, k), np.nan)
    rmse = np.full(n, np.nan)
    offset = np.full(n, np.nan)
    observed = ~np.isnan(B)
    n_used = observed.sum(axis=1)
    for i in range(n):
        if n_used[i] < min_cpgs:
            continue
        m = observed[i]
        p, c = _solve(R[m], B[i, m], model)
        raw[i], offset[i] = p, c
        rmse[i] = np.sqrt(np.mean((R[m] @ p + c - B[i, m]) ** 2))
    return raw, n_used, rmse, offset


def deconvolve(B: np.ndarray, R: np.ndarray, min_cpgs: int = MIN_CPGS,
               model: str = "nnls") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-sample non-negative least squares of beta values on a reference.

    Args:
        B: (n_samples, n_cpgs) beta values, NaN = missing. Columns match the rows of R.
        R: (n_cpgs, n_cell_types) reference mean betas.
        min_cpgs: samples with fewer non-NaN CpGs get NaN proportions.
        model: 'nnls' (default, Houseman), 'intercept' (adds a free intercept; use
            deconvolve_with_offset() to also get it), or 'sum_to_one' (p sums to 1).

    Returns:
        raw: (n_samples, n_cell_types) non-negative proportions (not forced to sum to 1).
        n_used: (n_samples,) CpGs used per sample.
        rmse: (n_samples,) residual RMSE on the CpGs used.
    """
    raw, n_used, rmse, _ = _deconvolve(B, R, min_cpgs, model)
    return raw, n_used, rmse


def deconvolve_with_offset(B: np.ndarray, R: np.ndarray, min_cpgs: int = MIN_CPGS):
    """NNLS with a free intercept: min ||R p + c - b|| with p >= 0. Returns raw, n_used, rmse, c."""
    return _deconvolve(B, R, min_cpgs, "intercept")


def quality_flag(raw_sum, rmse) -> np.ndarray:
    """True where raw_sum is inside RAW_SUM_RANGE and rmse < RMSE_MAX (False for NaN)."""
    raw_sum = np.asarray(raw_sum, dtype=np.float64)
    rmse = np.asarray(rmse, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        return (raw_sum >= RAW_SUM_RANGE[0]) & (raw_sum <= RAW_SUM_RANGE[1]) & (rmse < RMSE_MAX)


def composition_frame(raw: np.ndarray, n_used: np.ndarray, rmse: np.ndarray, index) -> pd.DataFrame:
    """Raw proportions, their sum, normalized proportions, CpGs used, RMSE, and the 'ok' flag as one table."""
    total = raw.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        norm = raw / total[:, None]
    df = pd.DataFrame(norm, index=index, columns=CELL_TYPES)
    for j, ct in enumerate(CELL_TYPES):
        df[f"raw_{ct}"] = raw[:, j]
    df["raw_sum"] = total
    df["n_cpgs"] = n_used.astype(np.int32)
    df["rmse"] = rmse
    df["ok"] = quality_flag(total, rmse)
    return df


def cell_markers(ref: pd.DataFrame, cell: str = "neutrophil",
                 delta: float = MARKER_DELTA) -> tuple[pd.Index, pd.Index]:
    """Reference CpGs where ``cell`` is lower (hypo) or higher (hyper) than every other type by > delta."""
    others = ref.drop(columns=cell)
    hypo = ref.index[(others.min(axis=1) - ref[cell]) > delta]
    hyper = ref.index[(ref[cell] - others.max(axis=1)) > delta]
    return hypo, hyper


def marker_contrast(B: np.ndarray, ref: pd.DataFrame, cell: str = "neutrophil", delta: float = MARKER_DELTA,
                    min_markers: int = 3) -> np.ndarray:
    """Per sample: mean beta of ``cell``-hypo markers minus mean beta of ``cell``-hyper markers.

    No model fit, and an additive shift of all betas cancels. For neutrophils it
    is strongly negative for pure neutrophils, near 0 for whole blood, and about
    0.7 for PBMC. NaN when fewer than ``min_markers`` of either group are observed.
    Columns of B match the rows of ``ref``.
    """
    hypo, hyper = cell_markers(ref, cell, delta)
    B = np.asarray(B, dtype=np.float64)
    lo, hi = B[:, ref.index.get_indexer(hypo)], B[:, ref.index.get_indexer(hyper)]
    enough = ((~np.isnan(lo)).sum(axis=1) >= min_markers) & ((~np.isnan(hi)).sum(axis=1) >= min_markers)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN rows
        c = np.nanmean(lo, axis=1) - np.nanmean(hi, axis=1)
    return np.where(enough, c, np.nan)


def shift_checks(B: np.ndarray, ref: pd.DataFrame, min_cpgs: int = MIN_CPGS) -> pd.DataFrame:
    """Neutrophil share under two other fits (intercept, sum-to-one), the intercept, and the marker contrast."""
    R = ref.to_numpy()
    j = CELL_TYPES.index("neutrophil")
    raw_i, _, _, offset = deconvolve_with_offset(B, R, min_cpgs)
    raw_s, _, _ = deconvolve(B, R, min_cpgs, model="sum_to_one")
    with np.errstate(invalid="ignore", divide="ignore"):
        return pd.DataFrame({"neutrophil_intercept_fit": raw_i[:, j] / raw_i.sum(axis=1),
                             "intercept_fit_offset": offset,
                             "neutrophil_sum_to_one_fit": raw_s[:, j] / raw_s.sum(axis=1),
                             "neutrophil_marker_contrast": marker_contrast(B, ref)})


# ---------------------------------------------------------------- data access

def load_matrix(split: str):
    """Memory-mapped beta matrix, its CpG names, and its sample meta for 'train' or 'benchmark'."""
    if split == "train":
        from build_common_cpgs import load_common_matrix
        return load_common_matrix(mmap=True)
    from build_bench_matrix import load_bench_matrix
    return load_bench_matrix(mmap=True)


def read_rows(X: np.ndarray, cols: np.ndarray, chunk: int = 512) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One pass over the rows of X: X[:, cols], each row's share of betas > HIGH_BETA, and its median beta.

    Both row statistics use the observed (non-NaN) values only. Reads ``chunk``
    rows at a time (about 370 MB for the training matrix).
    """
    n = X.shape[0]
    B = np.empty((n, len(cols)), dtype=np.float32)
    frac, med = np.full(n, np.nan), np.full(n, np.nan)
    for i in range(0, n, chunk):
        blk = np.asarray(X[i:i + chunk])
        B[i:i + chunk] = blk[:, cols]
        n_obs = (~np.isnan(blk)).sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            frac[i:i + chunk] = (blk > HIGH_BETA).sum(axis=1) / n_obs
            med[i:i + chunk] = np.nanmedian(blk, axis=1)
    return B, frac, med


def compute(split: str) -> pd.DataFrame:
    """Deconvolve every sample of ``split`` with both references; write the processed parquet."""
    t0 = time.time()
    X, cpgs, samples = load_matrix(split)
    pos = {c: i for i, c in enumerate(cpgs)}
    refs = {name: load_reference(name) for name in REFERENCES}
    refs = {name: r.loc[[c for c in r.index if c in pos]] for name, r in refs.items()}
    union = sorted(set().union(*[r.index for r in refs.values()]), key=pos.get)
    Bu, frac, med = read_rows(X, np.array([pos[c] for c in union]))
    B = pd.DataFrame(Bu, index=samples.index, columns=union)
    print(f"{split}: read {len(union)} reference CpGs for {len(samples):,} samples in {time.time() - t0:.0f}s")

    parts = []
    for name, r in refs.items():
        Bn = B[r.index].to_numpy()
        raw, n_used, rmse = deconvolve(Bn, r.to_numpy())
        frame = composition_frame(raw, n_used, rmse, samples.index)
        frame = frame.join(shift_checks(Bn, r).set_index(samples.index))
        parts.append(frame.add_prefix(f"{name}__"))
    parts.append(pd.DataFrame({"frac_beta_gt_0.8": frac, "median_beta": med}, index=samples.index)
                 .add_prefix("sample__"))
    out = pd.concat(parts, axis=1)
    out.index.name = "SampleID"
    tmp = PARQUET[split].with_name(PARQUET[split].name + ".tmp")  # replace in one step: readers never see half a file
    out.astype({c: np.float32 for c in out.columns if out[c].dtype.kind == "f"}).to_parquet(tmp)
    tmp.replace(PARQUET[split])
    print(f"{split}: wrote {PARQUET[split]} in {time.time() - t0:.0f}s")
    return out


def _split_name(split: str) -> str:
    if split in ("bench", "benchmark"):
        return "benchmark"
    if split != "train":
        raise ValueError(f"unknown split {split!r}; choose 'train' or 'benchmark'")
    return split


def load_composition_table(split: str, reference: str = PRIMARY) -> pd.DataFrame:
    """All stored fields for one reference (proportions, raw_sum, n_cpgs, rmse, ok, shift checks),
    plus the reference-independent per-sample fields (frac_beta_gt_0.8, median_beta)."""
    if reference not in REFERENCES:
        raise ValueError(f"unknown reference {reference!r}; choose from {sorted(REFERENCES)}")
    df = pd.read_parquet(PARQUET[_split_name(split)])
    keep = {c: c.split("__", 1)[1] for c in df.columns
            if c.startswith(f"{reference}__") or c.startswith("sample__")}
    out = df[list(keep)].rename(columns=keep)
    if "ok" not in out:  # files written before the flag existed
        out["ok"] = quality_flag(out["raw_sum"], out["rmse"])
    return out


def load_cell_composition(split: str, reference: str = PRIMARY) -> pd.DataFrame:
    """Normalized cell proportions (6 columns, rows sum to 1) indexed by sample ID.

    ``split`` is 'train' or 'benchmark' ('bench' also works). Rows are NaN for
    samples with fewer than MIN_CPGS usable reference CpGs (27K arrays), so a
    model that uses these as features must impute them (fit on training rows).

    Uncertainty: study means are reliable, single samples less so. On simulated
    mixtures with noise SD 0.04 the mean absolute error is < 0.02, but one
    sample can be off by about 0.05-0.1 for the minor lymphoid types (NK, B,
    CD8+ T, CD4+ T). Samples whose whole beta distribution is shifted (for example
    study GSE147740) also get biased estimates, because no quantile
    normalization against the reference is done. Use
    ``load_composition_quality`` to see the per-sample ``ok`` flag and the
    shift checks.
    """
    return load_composition_table(split, reference)[CELL_TYPES].astype(np.float64)


def load_composition_quality(split: str, reference: str = PRIMARY) -> pd.DataFrame:
    """Per-sample fit quality and shift checks, indexed by sample ID.

    Columns: raw_sum, rmse, n_cpgs, ok (raw_sum in RAW_SUM_RANGE and rmse <
    RMSE_MAX; False when there is no estimate), neutrophil_intercept_fit,
    intercept_fit_offset, neutrophil_sum_to_one_fit, neutrophil_marker_contrast,
    frac_beta_gt_0.8, and median_beta (see the module docstring). Columns that
    an older parquet file does not have are left out; rerun with ``--force``.
    """
    t = load_composition_table(split, reference)
    out = t[[c for c in QUALITY_COLUMNS if c in t.columns]].copy()
    out["ok"] = out["ok"].astype(bool)
    return out


# ---------------------------------------------------------------- sanity tables

def with_meta(split: str, reference: str = PRIMARY) -> pd.DataFrame:
    """Composition table joined with the sample meta (study, platform, cell label, age)."""
    _, _, samples = load_matrix(split)
    comp = load_composition_table(split, reference)
    meta = samples[["DatasetID", "Platform", "CellType", "Age"]]
    return meta.join(comp, how="left").assign(split=split)


def coverage_table(cpgs: list[str], bench: pd.DataFrame) -> pd.DataFrame:
    """Per reference: CpGs in the common set, per cell type, in raw training studies, and used per sample."""
    from build_common_cpgs import PRESENCE
    presence = pd.read_parquet(PRESENCE) if PRESENCE.exists() else None
    common = set(cpgs)
    rows = []
    for name in REFERENCES:
        r = load_reference(name)
        inset = r.index.isin(list(common))
        # each CpG's "marker" cell type: the one farthest from the mean of all six
        marker = r.sub(r.mean(axis=1), axis=0).abs().idxmax(axis=1)
        hypo, hyper = cell_markers(r[inset])
        row = {"reference": name, "n_ref_cpgs": len(r), "in_common_set": int(inset.sum()),
               "neutrophil_hypo_markers": len(hypo), "neutrophil_hyper_markers": len(hyper)}
        row.update({f"in_common_{ct}_marker": int((marker[inset] == ct).sum()) for ct in CELL_TYPES})
        if presence is not None:
            q = presence.reindex(r.index)
            row["in_all_46_raw_train_studies"] = int((q.n_studies == 46).sum())
            row["in_ge40_raw_train_studies"] = int((q.n_studies >= 40).sum())
            row["epic_only"] = int(((q.n_450K_studies == 0) & (q.n_EPIC_studies > 0)).sum())
        for plat, g in bench[bench.reference == name].groupby("Platform"):
            row[f"bench_{plat}_median_cpgs_used"] = float(g.n_cpgs.median())
        rows.append(row)
    return pd.DataFrame(rows)


def mean_composition(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Per group: mean normalized proportions, fit quality, and the shift checks.

    ``raw_sum_mean`` is the mean NNLS raw sum, ``frac_raw_sum_lt_0.9`` and
    ``frac_ok`` are shares of the samples that have an estimate.
    """
    has = df["raw_sum"].notna()
    df = df.assign(_lt=(df["raw_sum"] < 0.9).astype(float).where(has),
                   _ok=df["ok"].astype(float).where(has))
    g = df.groupby(by, observed=True)
    out = g[CELL_TYPES].mean()
    out.insert(0, "n", g.size())
    out["raw_sum_mean"] = g["raw_sum"].mean()
    out["frac_raw_sum_lt_0.9"] = g["_lt"].mean()
    out["frac_ok"] = g["_ok"].mean()
    out["rmse_mean"] = g["rmse"].mean()
    for c in ("neutrophil_marker_contrast", "neutrophil_intercept_fit", "neutrophil_sum_to_one_fit",
              "frac_beta_gt_0.8"):
        if c in df:
            out[f"{c}_mean"] = g[c].mean()
    out = out.round(4)
    out["n_cpgs_median"] = g["n_cpgs"].median()
    out["n_no_estimate"] = g[CELL_TYPES[0]].apply(lambda s: int(s.isna().sum()))
    return out.reset_index()


def _own_share(df: pd.DataFrame) -> pd.DataFrame:
    """Sorted-cell samples with an estimate, plus 'own' = proportion of the type they were sorted for."""
    s = df[df.CellType.isin(list(SORTED_LABELS))].dropna(subset=CELL_TYPES).copy()
    s["own"] = [row[SORTED_LABELS[ct]].sum() for ct, (_, row) in zip(s.CellType, s[CELL_TYPES].iterrows())]
    return s


def sorted_purity(df: pd.DataFrame) -> pd.DataFrame:
    """For sorted-cell samples: the proportion assigned to the cell type they were sorted for."""
    s = _own_share(df)
    g = s.groupby(["reference", "split", "CellType"], observed=True)
    out = g.own.agg(n="size", own_median="median", own_mean="mean", own_min="min").round(4)
    out["frac_own_ge_0.7"] = g.own.apply(lambda x: round(float((x >= 0.7).mean()), 4))
    return out.reset_index()


def purity_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Sample-weighted purity per reference and split, with and without GSE110554 (the Salas reference data).

    Only the 'train' rows may be used to choose a reference; 'benchmark' rows are descriptive.
    """
    s = _own_share(df)
    rows = []
    for ref in REFERENCES:
        for split in ("train", "benchmark"):
            for excl in (False, True):
                g = s[(s.reference == ref) & (s.split == split)]
                if excl:
                    g = g[g.DatasetID != SALAS_STUDY]
                rows.append({"reference": ref, "split": split, "excludes_GSE110554": excl, "n_sorted": len(g),
                             "own_median": round(float(g.own.median()), 4) if len(g) else np.nan,
                             "own_mean": round(float(g.own.mean()), 4) if len(g) else np.nan,
                             "frac_own_ge_0.7": round(float((g.own >= 0.7).mean()), 4) if len(g) else np.nan})
    return pd.DataFrame(rows)


def reference_agreement(df: pd.DataFrame) -> pd.DataFrame:
    """Per cell type: Pearson r and mean difference between the two references on bulk-blood samples."""
    bulk = df[df.CellType.isin(BULK_LABELS)]
    a = bulk[bulk.reference == "salas"].set_index(["split", "SampleID"])[CELL_TYPES]
    b = bulk[bulk.reference == "reinius"].set_index(["split", "SampleID"])[CELL_TYPES]
    a, b = a.dropna(), b.dropna()
    a, b = a.align(b, join="inner", axis=0)
    rows = [{"cell_type": ct, "n": len(a), "pearson_r": round(float(stats.pearsonr(a[ct], b[ct]).statistic), 4),
             "mean_salas": round(float(a[ct].mean()), 4), "mean_reinius": round(float(b[ct].mean()), 4)}
            for ct in CELL_TYPES]
    return pd.DataFrame(rows)


def age_correlation(train: pd.DataFrame, min_study_n: int = 20) -> pd.DataFrame:
    """Correlation of each proportion with age in training whole-blood samples.

    ``pooled`` mixes studies (so it also contains study differences);
    ``within_study`` first subtracts each study's mean age and mean proportion
    (studies with at least ``min_study_n`` whole-blood samples).
    """
    wb = train[(train.CellType == "Whole blood")].dropna(subset=CELL_TYPES)
    big = wb.groupby("DatasetID").filter(lambda g: len(g) >= min_study_n)
    centered = big[CELL_TYPES + ["Age"]] - big.groupby("DatasetID")[CELL_TYPES + ["Age"]].transform("mean")
    rows = []
    for ct in CELL_TYPES:
        slope = np.polyfit(wb.Age, wb[ct], 1)[0]
        rows.append({"cell_type": ct, "n": len(wb), "n_studies": wb.DatasetID.nunique(),
                     "pooled_pearson_r": stats.pearsonr(wb.Age, wb[ct]).statistic,
                     "pooled_spearman_rho": stats.spearmanr(wb.Age, wb[ct]).statistic,
                     "pooled_slope_per_decade": 10 * slope,
                     "within_n": len(big), "within_n_studies": big.DatasetID.nunique(),
                     "within_study_pearson_r": stats.pearsonr(centered.Age, centered[ct]).statistic})
    return pd.DataFrame(rows).round(4)


def lso_error_vs_composition(train: pd.DataFrame) -> pd.DataFrame:
    """Study-level leave-study-out error of saved models next to each study's mean composition and fit quality.

    Uses saved predictions (no refitting): ElasticNet (results/elasticnet,
    3 seeds) and the GCN of results/gnn_pilot (3 seeds). The error is the
    median signed error (prediction - age) per study and bulk label, averaged
    over seeds; ``abs_`` columns average the absolute value over seeds
    (GNN errors on some studies flip sign between seeds).
    """
    sources = {"enet": (RESULTS_DIR / "elasticnet" / "predictions.csv.gz", None),
               "gcn": (RESULTS_DIR / "gnn_pilot" / "predictions.csv.gz", "gcn")}
    comp = mean_composition(train[train.CellType.isin(BULK_LABELS)], ["DatasetID", "CellType"])
    keep = ["DatasetID", "CellType", "n", "neutrophil", "monocyte", "cd4_t_cell", "cd8_t_cell",
            "raw_sum_mean", "frac_raw_sum_lt_0.9", "frac_ok", "neutrophil_marker_contrast_mean",
            "frac_beta_gt_0.8_mean"]
    out = comp[[c for c in keep if c in comp]]
    for name, (path, model) in sources.items():
        if not path.exists():
            continue
        p = pd.read_csv(path)
        p = p[(p.protocol == "lso") & ((p.model == model) if model else True)]
        p = p.assign(err=p.pred - p.age)
        e = p.groupby(["DatasetID", "CellType", "seed"]).err.median().reset_index()
        e = e.groupby(["DatasetID", "CellType"]).err.agg(**{f"{name}_median_error": "mean",
                                                           f"{name}_abs_median_error": lambda x: x.abs().mean()})
        out = out.merge(e.reset_index(), on=["DatasetID", "CellType"], how="left")
    return out.sort_values("neutrophil").round(3)


def label_mismatches(by_study: pd.DataFrame) -> pd.DataFrame:
    """Bulk study labels that the estimated cell mix contradicts.

    PBMC has no granulocytes, so a 'PBMC' study with mean neutrophil > 0.3 looks
    like whole blood or leukocytes; a 'Whole blood' / 'Buffy coat' / 'PBL'
    study with mean neutrophil < 0.2 looks like PBMC.
    """
    pbmc_like_wb = (by_study.CellType == "PBMC") & (by_study.neutrophil > 0.3)
    wb_like_pbmc = by_study.CellType.isin(["Whole blood", "Buffy coat", "PBL"]) & (by_study.neutrophil < 0.2)
    out = by_study[pbmc_like_wb | wb_like_pbmc].copy()
    out.insert(4, "looks_like", np.where(out.CellType == "PBMC", "granulocyte-containing (whole blood)", "PBMC"))
    return out


TRAIN_CRITERIA = {  # column -> True if higher is better; used to choose PRIMARY on training rows
    "min_marker_cpgs_per_type": True, "train_bulk_mean_rmse": False, "train_bulk_median_abs_sum_minus_1": False,
    "train_sorted_own_mean_excl_GSE110554": True, "train_sorted_own_median_excl_GSE110554": True}


def reference_quality(both: pd.DataFrame, cov: pd.DataFrame, purity: pd.DataFrame) -> pd.DataFrame:
    """The numbers behind the choice of PRIMARY.

    ``train_*`` columns (training rows only) and the coverage columns decide the
    choice (``train_criteria_won``); ``bench_*`` columns are descriptive and are
    never used to choose. Sorted-cell purity excludes GSE110554, the study the
    Salas reference was built from.
    """
    rows = []
    for name in REFERENCES:
        c = cov.set_index("reference").loc[name]
        row = {"reference": name, "in_common_set": int(c.in_common_set),
               "min_marker_cpgs_per_type": int(min(c[f"in_common_{ct}_marker"] for ct in CELL_TYPES))}
        for split, tag in (("train", "train"), ("benchmark", "bench")):
            d = both[(both.reference == name) & (both.split == split)]
            bulk = d[d.CellType.isin(BULK_LABELS)].dropna(subset=CELL_TYPES)
            p = purity[(purity.reference == name) & (purity.split == split) & purity.excludes_GSE110554].iloc[0]
            row.update({f"{tag}_bulk_n": len(bulk),
                        f"{tag}_bulk_mean_rmse": round(float(bulk.rmse.mean()), 4),
                        f"{tag}_bulk_median_abs_sum_minus_1": round(float((bulk.raw_sum - 1).abs().median()), 4),
                        f"{tag}_sorted_n_excl_GSE110554": int(p.n_sorted),
                        f"{tag}_sorted_own_mean_excl_GSE110554": p.own_mean,
                        f"{tag}_sorted_own_median_excl_GSE110554": p.own_median})
        rows.append(row)
    q = pd.DataFrame(rows)
    best = {col: (q[col].max() if higher else q[col].min()) for col, higher in TRAIN_CRITERIA.items()}
    q["train_criteria_won"] = [int(sum(r[col] == best[col] for col in TRAIN_CRITERIA)) for _, r in q.iterrows()]
    return q


def choose_reference(quality: pd.DataFrame) -> str:
    """Reference that wins the most training-only criteria of reference_quality()."""
    return str(quality.sort_values("train_criteria_won", ascending=False).reference.iloc[0])


def focus_study_checks(train: pd.DataFrame, study: str = FOCUS_STUDY) -> tuple[pd.DataFrame, dict]:
    """Is ``study`` unusual in cell mix, and does its per-sample error follow the cell mix?

    Returns a table (one row per saved LSO model and seed: median error and the
    Spearman correlation of each sample's error with each proportion) and a dict
    with the study's percentiles among the other bulk-blood training samples.
    """
    if "SampleID" in train.columns:
        train = train.set_index("SampleID")
    f = train[train.DatasetID == study].dropna(subset=CELL_TYPES)
    rest = train[(train.DatasetID != study) & train.CellType.isin(BULK_LABELS)].dropna(subset=CELL_TYPES)
    lo, hi = rest[CELL_TYPES].quantile(0.01), rest[CELL_TYPES].quantile(0.99)
    extra = [c for c in ("raw_sum", "frac_beta_gt_0.8", "neutrophil_marker_contrast") if c in f]
    info = {"median_percentile_among_other_bulk": {c: round(float(stats.percentileofscore(rest[c], f[c].median())), 1)
                                                   for c in CELL_TYPES + extra},
            "frac_samples_inside_other_bulk_1_99_range": round(float(((f[CELL_TYPES] >= lo) & (f[CELL_TYPES] <= hi))
                                                                     .all(axis=1).mean()), 4),
            "frac_ok": round(float(f.ok.mean()), 4),
            "other_bulk_frac_ok": round(float(rest.ok.mean()), 4),
            "median_raw_sum": round(float(f.raw_sum.median()), 4),
            "other_bulk_median_raw_sum": round(float(rest.raw_sum.median()), 4)}
    sources = [("enet", RESULTS_DIR / "elasticnet" / "predictions.csv.gz", None),
               ("gcn", RESULTS_DIR / "gnn_pilot" / "predictions.csv.gz", "gcn"),
               ("gcn_prior", RESULTS_DIR / "gnn_pilot_prior" / "predictions.csv.gz", "gcn_prior")]
    rows = []
    for name, path, model in sources:
        if not path.exists():
            continue
        p = pd.read_csv(path)
        p = p[(p.protocol == "lso") & (p.DatasetID == study) & ((p.model == model) if model else True)]
        for seed, g in p.groupby("seed"):
            g = g.set_index("SampleID")
            j = f.join((g.pred - g.age).rename("err"), how="inner")
            if len(j) < 3:
                raise ValueError(f"{name} seed {seed}: only {len(j)} predictions match {study} samples")
            row = {"model": name, "seed": seed, "n": len(j), "median_error": round(float(j.err.median()), 3)}
            row.update({f"rho_{c}": round(float(stats.spearmanr(j[c], j.err).statistic), 3)
                        for c in CELL_TYPES + ["raw_sum", "Age"]})
            rows.append(row)
    return pd.DataFrame(rows), info


def shift_check_summary(train: pd.DataFrame, by_study: pd.DataFrame, mismatch: pd.DataFrame) -> dict:
    """Is the focus study granulocyte-rich under fits and checks that tolerate a shifted beta distribution?

    Whole-blood and PBMC reference ranges use training studies whose label agrees
    with the plain-NNLS estimate (label_mismatches() rows removed).
    """
    st = by_study[(by_study.split == "train")]
    flagged = set(zip(mismatch.DatasetID, mismatch.CellType))
    agree = st[[(d, c) not in flagged for d, c in zip(st.DatasetID, st.CellType)]]
    wb = agree[agree.CellType == "Whole blood"]
    pbmc = agree[(agree.CellType == "PBMC")]
    focus = train[train.DatasetID == FOCUS_STUDY]
    wbs = train[train.CellType == "Whole blood"]
    other_bulk = st[st.CellType.isin(BULK_LABELS) & (st.DatasetID != FOCUS_STUDY)]

    def rng(s: pd.Series) -> dict:
        return {"min": round(float(s.min()), 3), "q10": round(float(s.quantile(0.1)), 3),
                "q90": round(float(s.quantile(0.9)), 3), "max": round(float(s.max()), 3)}

    out = {"neutrophil_by_fit": {
        fit: {"focus_mean": round(float(focus[col].mean()), 3), "whole_blood_samples_mean": round(float(wbs[col].mean()), 3)}
        for fit, col in (("nnls", "neutrophil"), ("intercept", "neutrophil_intercept_fit"),
                         ("sum_to_one", "neutrophil_sum_to_one_fit"))},
        "intercept_fit_offset": {"focus_median": round(float(focus.intercept_fit_offset.median()), 4),
                                 "whole_blood_samples_median": round(float(wbs.intercept_fit_offset.median()), 4)},
        "marker_contrast": {"definition": (f"mean beta of neutrophil-hypo minus neutrophil-hyper marker CpGs "
                                           f"(neutrophil differs from every other type by > {MARKER_DELTA}); "
                                           "per-study means of per-sample values"),
                            "focus": round(float(focus.neutrophil_marker_contrast.mean()), 3),
                            "whole_blood_studies": rng(wb.neutrophil_marker_contrast_mean),
                            "n_whole_blood_studies": int(len(wb)),
                            "pbmc_studies": {r.DatasetID: round(float(r.neutrophil_marker_contrast_mean), 3)
                                             for r in pbmc.itertuples()}},
        "frac_beta_gt_0.8": {"focus": round(float(focus["frac_beta_gt_0.8"].mean()), 4),
                             "other_bulk_studies": rng(other_bulk["frac_beta_gt_0.8_mean"]),
                             "n_other_bulk_studies": int(len(other_bulk)),
                             "lowest_other_bulk_studies": {
                                 r["DatasetID"]: round(float(r["frac_beta_gt_0.8_mean"]), 4)
                                 for r in other_bulk.nsmallest(3, "frac_beta_gt_0.8_mean").to_dict("records")}}}
    return out


def write_tables(train: pd.DataFrame, bench: pd.DataFrame, both: pd.DataFrame, cpgs: list[str]) -> dict:
    """Write every sanity table to results/cell_composition/ and return headline numbers."""
    OUT.mkdir(parents=True, exist_ok=True)
    allp = pd.concat([train, bench])
    cov = coverage_table(cpgs, both[both.split == "benchmark"])
    cov.to_csv(OUT / "coverage.csv", index=False)
    by_label = mean_composition(allp, ["split", "CellType"])
    by_label = by_label.sort_values(["split", "neutrophil"], ascending=[False, False])
    by_label.to_csv(OUT / "by_celltype.csv", index=False)
    by_study = mean_composition(allp, ["split", "DatasetID", "Platform", "CellType"])
    by_study.sort_values(["split", "neutrophil"], ascending=[False, False]).to_csv(OUT / "by_study.csv", index=False)
    mismatch = label_mismatches(by_study)
    mismatch.to_csv(OUT / "label_mismatch.csv", index=False)
    purity = sorted_purity(both)
    purity.to_csv(OUT / "sorted_purity.csv", index=False)
    psum = purity_summary(both)
    psum.to_csv(OUT / "sorted_purity_summary.csv", index=False)
    agree = reference_agreement(both)
    agree.to_csv(OUT / "reference_agreement.csv", index=False)
    agecor = age_correlation(train)
    agecor.to_csv(OUT / "age_correlation_whole_blood.csv", index=False)
    lso = lso_error_vs_composition(train)
    lso.to_csv(OUT / "lso_error_vs_composition.csv", index=False)
    quality = reference_quality(both, cov, psum)
    quality.to_csv(OUT / "reference_quality.csv", index=False)
    choice = choose_reference(quality)
    if choice != PRIMARY:
        warnings.warn(f"training-only reference choice is {choice!r} but PRIMARY = {PRIMARY!r}; update PRIMARY")
    focus_err, focus_info = focus_study_checks(train)
    focus_err.to_csv(OUT / "focus_study_error_vs_composition.csv", index=False)
    shift = shift_check_summary(train, by_study, mismatch)

    focus = train[train.DatasetID == FOCUS_STUDY]
    rest = train[(train.DatasetID != FOCUS_STUDY)].dropna(subset=CELL_TYPES)
    rho_cols = [f"rho_{c}" for c in CELL_TYPES]
    max_rho = float(focus_err[rho_cols].abs().max().max()) if len(focus_err) else np.nan
    low = lso[(lso.raw_sum_mean < 0.9)].sort_values("raw_sum_mean")
    low_rows = [{k: (round(float(v), 3) if isinstance(v, (float, np.floating)) else v)
                 for k, v in r.items() if k in ("DatasetID", "CellType", "n", "raw_sum_mean", "frac_beta_gt_0.8_mean",
                                                "enet_median_error", "gcn_median_error", "gcn_abs_median_error")}
                for r in low.to_dict("records")]
    others_low = [r for r in low_rows if r["DatasetID"] != FOCUS_STUDY]
    fm = focus[CELL_TYPES + ["raw_sum", "rmse"]].mean()
    nb, mc, fb = shift["neutrophil_by_fit"], shift["marker_contrast"], shift["frac_beta_gt_0.8"]
    headline = (
        f"The PBMC-vs-whole-blood explanation for the {FOCUS_STUDY} GNN failure is not supported: by composition "
        f"the study is granulocyte-rich like whole blood (neutrophil {nb['nnls']['focus_mean']:.2f} with plain NNLS, "
        f"{nb['intercept']['focus_mean']:.2f} with an intercept, {nb['sum_to_one']['focus_mean']:.2f} with "
        f"sum-to-one; model-free neutrophil marker contrast {mc['focus']:.3f}, versus "
        f"{mc['whole_blood_studies']['q10']:.2f} to {mc['whole_blood_studies']['q90']:.2f} (10th-90th percentile) "
        f"in whole-blood studies and {min(mc['pbmc_studies'].values()):.2f}-{max(mc['pbmc_studies'].values()):.2f} "
        f"in PBMC studies). Its absolute estimates (neutrophil {fm.neutrophil:.2f}, NK/B near 0) are unreliable "
        f"because its whole beta distribution is shifted (NNLS raw sum {fm.raw_sum:.2f}; only "
        f"{100 * fb['focus']:.1f}% of betas > 0.8 vs {100 * fb['other_bulk_studies']['min']:.0f}-"
        f"{100 * fb['other_bulk_studies']['max']:.0f}% in the other bulk-blood training studies, "
        f"{fb['n_other_bulk_studies']} study-platform-label groups). Within-study error-vs-composition correlations are weak (|Spearman rho| <= "
        f"{max_rho:.2f}), secondary evidence.")
    notes = [
        "Low raw sums alone do not predict a large LSO error: " + "; ".join(
            f"{r['DatasetID']} raw sum {r['raw_sum_mean']:.3f} (betas > 0.8: {100 * r['frac_beta_gt_0.8_mean']:.1f}%), "
            f"ElasticNet {r.get('enet_median_error', np.nan):+.1f} y, GCN {r.get('gcn_median_error', np.nan):+.1f} y"
            for r in others_low) + f", against {FOCUS_STUDY} raw sum {fm.raw_sum:.3f}.",
        f"{100 * focus_info['frac_ok']:.0f}% of the {FOCUS_STUDY} samples pass the 'ok' flag "
        f"(other bulk-blood training samples: {100 * focus_info['other_bulk_frac_ok']:.0f}%); the intercept fit "
        f"needs an offset of {shift['intercept_fit_offset']['focus_median']:+.3f} there "
        f"(whole blood {shift['intercept_fit_offset']['whole_blood_samples_median']:+.3f}).",
        "PRIMARY was chosen on training rows only (reference_quality.csv train_* columns; Reinius wins "
        f"{int(quality.set_index('reference').train_criteria_won[PRIMARY])} of {len(TRAIN_CRITERIA)} criteria); "
        "bench_* columns are descriptive.",
        "No quantile normalization against the reference (unlike minfi estimateCellCounts), so study-level "
        "beta shifts enter the estimates; use the 'ok' flag and the shift checks.",
        "Per-sample uncertainty is about 0.05-0.1 for the minor lymphoid types (NK, B, CD8+ T, CD4+ T) in a "
        "simulation with noise SD 0.04 and no reference mismatch (mean absolute error < 0.02); study means are "
        "more reliable.",
    ]
    summary = {
        "headline": headline,
        "notes": notes,
        "primary_reference": PRIMARY, "primary_chosen_on": "training rows only",
        "training_only_choice": choice,
        "min_cpgs": MIN_CPGS, "ok_rule": {"raw_sum_range": list(RAW_SUM_RANGE), "rmse_max": RMSE_MAX},
        "frac_ok": {"train": round(float(train.ok.mean()), 4), "benchmark": round(float(bench.ok.mean()), 4)},
        "coverage": cov.set_index("reference")[["n_ref_cpgs", "in_common_set", "neutrophil_hypo_markers",
                                                "neutrophil_hyper_markers"]].to_dict("index"),
        "reference_quality": quality.to_dict("records"),
        "focus_study": FOCUS_STUDY,
        "focus_mean": fm.round(4).to_dict(),
        "focus_n": int(len(focus)),
        "focus_checks": focus_info,
        "focus_shift_checks": shift,
        "focus_max_abs_within_study_rho_error_vs_cell_type": round(max_rho, 3),
        "low_raw_sum_train_studies": low_rows,
        "label_mismatch": mismatch[["split", "DatasetID", "Platform", "CellType", "n", "neutrophil"]]
        .to_dict("records"),
        "other_train_frac_neutrophil_lt_0.2": round(float((rest.neutrophil < 0.2).mean()), 4),
        "other_train_n_pbmc_label": int((rest.CellType == "PBMC").sum()),
        "whole_blood_train_mean": train[train.CellType == "Whole blood"][CELL_TYPES].mean().round(4).to_dict(),
        "no_estimate": {"train": int(train[CELL_TYPES[0]].isna().sum()),
                        "benchmark": int(bench[CELL_TYPES[0]].isna().sum())},
        "sorted_purity": psum.to_dict("records"),
    }
    # across studies: does a study's LSO error follow its neutrophil fraction or its raw sum?
    for col in ("enet_median_error", "enet_abs_median_error", "gcn_median_error", "gcn_abs_median_error"):
        if col in lso:
            ok = lso.dropna(subset=[col])
            for x in ("neutrophil", "raw_sum_mean"):
                rho = stats.spearmanr(ok[x], ok[col]).statistic
                summary[f"spearman_{x}_vs_{col}"] = round(float(rho), 4)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    return summary


# ---------------------------------------------------------------- figure

# Stack order (myeloid first) and fixed palette slots 1-6 (validated as adjacent pairs).
STACK = ["neutrophil", "monocyte", "b_cell", "nk_cell", "cd4_t_cell", "cd8_t_cell"]
STACK_LABELS = {"neutrophil": "Neutrophil", "monocyte": "Monocyte", "b_cell": "B cell", "nk_cell": "NK cell",
                "cd4_t_cell": "CD4+ T", "cd8_t_cell": "CD8+ T"}


def _stacked(ax, table: pd.DataFrame, labels: list[str], colors: dict, bold: set[int] = frozenset()) -> None:
    """Horizontal stacked bars of normalized proportions, one row per table row (top to bottom)."""
    import plot_style as ps
    y = np.arange(len(table))[::-1]
    left = np.zeros(len(table))
    for ct in STACK:
        v = table[ct].fillna(0).to_numpy()
        ax.barh(y, v, left=left, height=0.78, color=colors[ct], edgecolor=ps.SURFACE, linewidth=0.6,
                label=STACK_LABELS[ct])
        left += v
    ax.set_yticks(y, labels)
    for i, tick in enumerate(ax.get_yticklabels()):  # ticks keep the table's row order
        if i in bold:
            tick.set_fontweight("bold")
            tick.set_color(ps.INK)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.6, len(table) - 0.4)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)


def figure_label(df: pd.DataFrame) -> pd.Series:
    """Cell-type label for the figure; PBMC is split into the focus study and the other PBMC studies."""
    pbmc = df.CellType == "PBMC"
    lab = df.CellType.astype(str).copy()
    lab[pbmc & (df.DatasetID == FOCUS_STUDY)] = f"PBMC ({FOCUS_STUDY})"
    lab[pbmc & (df.DatasetID != FOCUS_STUDY)] = "PBMC (other)"
    return lab


def make_figure(train: pd.DataFrame, bench: pd.DataFrame) -> None:
    """Mean composition per bulk-blood training study (a) and per cell-type label (b: train, c: benchmark)."""
    import matplotlib.pyplot as plt

    import plot_style as ps
    from config import FIGURES_DIR
    ps.apply_style()
    slots = [ps.BLUE, ps.ORANGE, ps.AQUA, ps.YELLOW, "#e87ba4", "#008300"]  # palette slots 1-6
    colors = dict(zip(STACK, slots))

    studies = mean_composition(train[train.CellType.isin(BULK_LABELS)], ["DatasetID", "Platform", "CellType"])
    studies = studies.sort_values("neutrophil", ascending=False).reset_index(drop=True)
    flagged = set(label_mismatches(studies).index)
    s_labels = [f"{'* ' if i in flagged else ''}{r.DatasetID} · {r.Platform} · {r.CellType} (n={r.n:,})"
                for i, r in enumerate(studies.itertuples())]
    focus = set(studies.index[studies.DatasetID == FOCUS_STUDY])

    def label_table(df: pd.DataFrame, split_pbmc: bool) -> tuple[pd.DataFrame, list[str], set[int]]:
        """Mean composition per figure label; labels with no estimate at all go last, with empty bars."""
        df = df.assign(Label=figure_label(df) if split_pbmc else df.CellType.astype(str))
        t = mean_composition(df.dropna(subset=CELL_TYPES), ["Label"])
        t = t.sort_values("neutrophil", ascending=False).reset_index(drop=True)
        labels = [f"{r.Label} (n={r.n:,})" for r in t.itertuples()]
        none = df.groupby("Label").filter(lambda g: g[CELL_TYPES[0]].isna().all())
        for lab, g in none.groupby("Label"):
            plats = ", ".join(sorted(g.Platform.astype(str).unique()))
            t = t.reindex(range(len(t) + 1))  # one empty (NaN) row; the bar stays blank
            t.loc[len(t) - 1, "Label"] = lab
            labels.append(f"{lab} (n={len(g):,}): no estimate, {plats} arrays")
        return t, labels, set(t.index[t.Label == f"PBMC ({FOCUS_STUDY})"])

    tr_t, tr_l, tr_bold = label_table(train, split_pbmc=True)
    be_t, be_l, _ = label_table(bench, split_pbmc=False)

    fig = plt.figure(figsize=(12.4, 10.8))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1], height_ratios=[len(tr_t) + 2, len(be_t) + 2],
                          wspace=0.95, hspace=0.32)
    ax_a = fig.add_subplot(gs[:, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 1])

    _stacked(ax_a, studies, s_labels, colors, bold=focus)
    for i in focus:  # arrow at the right end of the focus study's bar
        yy = len(studies) - 1 - i
        ax_a.annotate("GNN LSO failure", xy=(1.0, yy), xytext=(1.04, yy), textcoords="data",
                      fontsize=8, color=ps.INK, va="center", annotation_clip=False,
                      arrowprops=dict(arrowstyle="-|>", color=ps.INK, lw=1))
    ax_a.set_xlabel("Mean estimated proportion (normalized to sum 1)\n"
                    "* label contradicted by the estimate (PBMC with neutrophil > 0.3, or bulk blood with < 0.2)")
    ax_a.set_title(f"Bulk-blood training studies, sorted by neutrophil fraction ({PRIMARY.capitalize()} reference)")
    ps.panel_label(ax_a, "a")

    _stacked(ax_b, tr_t, tr_l, colors, bold=tr_bold)
    ax_b.set_title("Training samples by cell-type label")
    ps.panel_label(ax_b, "b")
    _stacked(ax_c, be_t, be_l, colors)
    ax_c.set_title("Benchmark samples by cell-type label")
    n_missing = int(bench[CELL_TYPES[0]].isna().sum())
    ax_c.set_xlabel(f"Mean estimated proportion\n({n_missing} samples on 27K arrays have < {MIN_CPGS} "
                    "reference CpGs and no estimate)")
    ps.panel_label(ax_c, "c")

    handles, labels = ax_a.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 0.955), handlelength=1.2,
               columnspacing=1.4)
    fig.suptitle("Estimated blood cell composition (Houseman-style NNLS deconvolution)", x=0.05, y=0.985,
                 ha="left", fontsize=11, fontweight="semibold")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / "fig_cell_composition.png")
    plt.close(fig)
    print(f"wrote {FIGURES_DIR / 'fig_cell_composition.png'}")


# ---------------------------------------------------------------- main

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--force", action="store_true", help="recompute the processed parquet files")
    args = parser.parse_args()
    t0 = time.time()
    for split, path in PARQUET.items():
        if args.force or not path.exists():
            compute(split)

    long = []
    for name in REFERENCES:
        for split in PARQUET:
            long.append(with_meta(split, name).assign(reference=name).rename_axis("SampleID").reset_index())
    both = pd.concat(long, ignore_index=True)
    train = both[(both.reference == PRIMARY) & (both.split == "train")]
    bench = both[(both.reference == PRIMARY) & (both.split == "benchmark")]
    _, cpgs, _ = load_matrix("train")
    summary = write_tables(train, bench, both, cpgs)
    make_figure(train, bench)
    print(summary["headline"])
    print(json.dumps({k: summary[k] for k in ("training_only_choice", "frac_ok", "focus_mean")}, indent=1))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
