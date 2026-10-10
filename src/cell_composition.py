"""Blood cell composition of every sample by reference-based deconvolution.

Why: the cell mix differs a lot across studies. Whole blood is about 60%
neutrophils, while PBMC (peripheral blood mononuclear cells) has almost none,
and sorted-cell studies hold one cell type. Many CpGs in an epigenetic clock
differ between cell types, so a study with an unusual cell mix can look
"shifted" to a clock trained mostly on whole blood. Our GNNs failed on the
EPIC study GSE147740 (labeled PBMC) under leave-study-out (one GCN predicted
the whole study 12.7 years too young), so we estimate the cell mix of every
sample to test that idea, to check the study cell-type labels, and to give the
models a cell-mix covariate later.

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

References (6 cell types: neutrophil, NK, B, CD4+ T, CD8+ T, monocyte; 600
CpGs each), read from the computage 0.1.7 wheel (CC BY-SA 4.0):
  * ``salas``:   Salas et al. 2018, Genome Biology (EPIC, FlowSorted.Blood.EPIC;
                 built from study GSE110554, which is also one of our training studies).
  * ``reinius``: Reinius et al. 2012, PLoS ONE (450K, 6 adult donors).
We use only the reference CpGs inside our 180,335-CpG common set, so every
sample is deconvolved on the same CpGs (comparable features across studies).
``PRIMARY`` names the reference used downstream; both are computed and stored.

Leakage: deconvolution uses an external reference and each sample's own beta
values. It uses no ages and no other samples, so computing it for all
training and benchmark samples up front cannot leak labels across folds.

Outputs
  ../Data/processed/cell_composition_train.parquet   per sample, both references
  ../Data/processed/cell_composition_bench.parquet   (columns "<ref>__<field>")
  results/cell_composition/*.csv, summary.json
  figures/fig_cell_composition.png

Run from ``Agent/`` (about 3-5 minutes; it reads both memory-mapped matrices
once; ``--force`` recomputes the parquet files, otherwise only the tables and
the figure are rebuilt)::

    C:\\venvs\\cs224w\\Scripts\\python.exe src/cell_composition.py
"""

from __future__ import annotations

import argparse
import json
import time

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
# Reference used downstream. Reinius wins on our common CpG set: 222 vs 113 CpGs (Salas loses its 343
# EPIC-only CpGs), 35-43 marker CpGs per cell type (Salas 11-30), lower residual RMSE, raw sums closer
# to 1, and higher sorted-cell purity; see results/cell_composition/reference_quality.csv.
PRIMARY = "reinius"
MIN_CPGS = 50  # fewer usable reference CpGs than this -> NaN proportions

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


# ---------------------------------------------------------------- deconvolution

def load_reference(name: str = PRIMARY) -> pd.DataFrame:
    """Reference matrix (CpGs x CELL_TYPES, mean beta per purified cell type) from the computage wheel."""
    from reference_clocks import read_wheel_csv  # local import: tests can run without the wheel
    ref = read_wheel_csv(REFERENCES[name], index_col=0)
    return ref[CELL_TYPES].astype(np.float64)


def deconvolve(B: np.ndarray, R: np.ndarray, min_cpgs: int = MIN_CPGS) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-sample non-negative least squares of beta values on a reference.

    Args:
        B: (n_samples, n_cpgs) beta values, NaN = missing. Columns match the rows of R.
        R: (n_cpgs, n_cell_types) reference mean betas.
        min_cpgs: samples with fewer non-NaN CpGs get NaN proportions.

    Returns:
        raw: (n_samples, n_cell_types) non-negative proportions (not forced to sum to 1).
        n_used: (n_samples,) CpGs used per sample.
        rmse: (n_samples,) residual RMSE on the CpGs used.
    """
    B = np.asarray(B, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    n, k = B.shape[0], R.shape[1]
    raw = np.full((n, k), np.nan)
    rmse = np.full(n, np.nan)
    observed = ~np.isnan(B)
    n_used = observed.sum(axis=1)
    for i in range(n):
        if n_used[i] < min_cpgs:
            continue
        m = observed[i]
        p, rnorm = optimize.nnls(R[m], B[i, m])
        raw[i], rmse[i] = p, rnorm / np.sqrt(m.sum())
    return raw, n_used, rmse


def composition_frame(raw: np.ndarray, n_used: np.ndarray, rmse: np.ndarray, index) -> pd.DataFrame:
    """Raw proportions, their sum, normalized proportions, CpGs used, and RMSE as one table."""
    total = raw.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        norm = raw / total[:, None]
    df = pd.DataFrame(norm, index=index, columns=CELL_TYPES)
    for j, ct in enumerate(CELL_TYPES):
        df[f"raw_{ct}"] = raw[:, j]
    df["raw_sum"] = total
    df["n_cpgs"] = n_used.astype(np.int32)
    df["rmse"] = rmse
    return df


# ---------------------------------------------------------------- data access

def load_matrix(split: str):
    """Memory-mapped beta matrix, its CpG names, and its sample meta for 'train' or 'benchmark'."""
    if split == "train":
        from build_common_cpgs import load_common_matrix
        return load_common_matrix(mmap=True)
    from build_bench_matrix import load_bench_matrix
    return load_bench_matrix(mmap=True)


def compute(split: str) -> pd.DataFrame:
    """Deconvolve every sample of ``split`` with both references; write the processed parquet."""
    from build_bench_matrix import gather_columns
    t0 = time.time()
    X, cpgs, samples = load_matrix(split)
    pos = {c: i for i, c in enumerate(cpgs)}
    refs = {name: load_reference(name) for name in REFERENCES}
    refs = {name: r.loc[[c for c in r.index if c in pos]] for name, r in refs.items()}
    union = sorted(set().union(*[r.index for r in refs.values()]), key=pos.get)
    B = pd.DataFrame(gather_columns(X, np.array([pos[c] for c in union])), index=samples.index, columns=union)
    print(f"{split}: read {len(union)} reference CpGs for {len(samples):,} samples in {time.time() - t0:.0f}s")

    parts = []
    for name, r in refs.items():
        raw, n_used, rmse = deconvolve(B[r.index].to_numpy(), r.to_numpy())
        parts.append(composition_frame(raw, n_used, rmse, samples.index).add_prefix(f"{name}__"))
    out = pd.concat(parts, axis=1)
    out.index.name = "SampleID"
    out.astype({c: np.float32 for c in out.columns if not c.endswith("n_cpgs")}).to_parquet(PARQUET[split])
    print(f"{split}: wrote {PARQUET[split]} in {time.time() - t0:.0f}s")
    return out


def load_composition_table(split: str, reference: str = PRIMARY) -> pd.DataFrame:
    """All stored fields (normalized and raw proportions, raw_sum, n_cpgs, rmse) for one reference."""
    split = "benchmark" if split in ("bench", "benchmark") else split
    df = pd.read_parquet(PARQUET[split])
    prefix = f"{reference}__"
    return df[[c for c in df.columns if c.startswith(prefix)]].rename(columns=lambda c: c[len(prefix):])


def load_cell_composition(split: str, reference: str = PRIMARY) -> pd.DataFrame:
    """Normalized cell proportions (6 columns, rows sum to 1) indexed by sample ID.

    ``split`` is 'train' or 'benchmark' ('bench' also works). Rows are NaN for
    samples with fewer than MIN_CPGS usable reference CpGs (27K arrays), so a
    model that uses these as features must impute them (fit on training rows).
    """
    return load_composition_table(split, reference)[CELL_TYPES].astype(np.float64)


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
        row = {"reference": name, "n_ref_cpgs": len(r), "in_common_set": int(inset.sum())}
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
    """Mean normalized proportions, raw sum, RMSE, and CpGs used per group."""
    g = df.groupby(by, observed=True)
    out = g[CELL_TYPES + ["raw_sum", "rmse"]].mean().round(4)
    out.insert(0, "n", g.size())
    out["n_cpgs_median"] = g["n_cpgs"].median()
    out["n_no_estimate"] = g[CELL_TYPES[0]].apply(lambda s: int(s.isna().sum()))
    return out.reset_index()


def sorted_purity(df: pd.DataFrame) -> pd.DataFrame:
    """For sorted-cell samples: the proportion assigned to the cell type they were sorted for."""
    s = df[df.CellType.isin(list(SORTED_LABELS))].dropna(subset=CELL_TYPES).copy()
    s["own"] = [row[SORTED_LABELS[ct]].sum() for ct, (_, row) in zip(s.CellType, s[CELL_TYPES].iterrows())]
    g = s.groupby(["reference", "split", "CellType"], observed=True)
    out = g.own.agg(n="size", own_median="median", own_mean="mean", own_min="min").round(4)
    out["frac_own_ge_0.7"] = g.own.apply(lambda x: round(float((x >= 0.7).mean()), 4))
    return out.reset_index()


def purity_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Sample-weighted purity per reference, with and without study GSE110554 (the Salas reference data)."""
    s = df[df.CellType.isin(list(SORTED_LABELS))].dropna(subset=CELL_TYPES).copy()
    s["own"] = [row[SORTED_LABELS[ct]].sum() for ct, (_, row) in zip(s.CellType, s[CELL_TYPES].iterrows())]
    rows = []
    for (ref, excl), g in [((r, e), s[(s.reference == r) & ((s.DatasetID != "GSE110554") if e else True)])
                           for r in REFERENCES for e in (False, True)]:
        rows.append({"reference": ref, "excludes_GSE110554": excl, "n_sorted": len(g),
                     "own_median": round(float(g.own.median()), 4), "own_mean": round(float(g.own.mean()), 4),
                     "frac_own_ge_0.7": round(float((g.own >= 0.7).mean()), 4)})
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
    """Study-level leave-study-out error of saved models next to each study's mean composition.

    Uses saved predictions (no refitting): ElasticNet (results/elasticnet,
    3 seeds) and the GCN of results/gnn_pilot (3 seeds). The error is the
    median signed error (prediction - age) per study and bulk label, averaged
    over seeds; ``abs_`` columns average the absolute value over seeds
    (GNN errors on some studies flip sign between seeds).
    """
    sources = {"enet": (RESULTS_DIR / "elasticnet" / "predictions.csv.gz", None),
               "gcn": (RESULTS_DIR / "gnn_pilot" / "predictions.csv.gz", "gcn")}
    comp = mean_composition(train[train.CellType.isin(BULK_LABELS)], ["DatasetID", "CellType"])
    out = comp[["DatasetID", "CellType", "n", "neutrophil", "monocyte", "cd4_t_cell", "cd8_t_cell"]]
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


def reference_quality(both: pd.DataFrame, cov: pd.DataFrame, purity: pd.DataFrame) -> pd.DataFrame:
    """The numbers behind the choice of PRIMARY: coverage, fit quality on bulk blood, sorted-cell purity."""
    rows = []
    for name in REFERENCES:
        d = both[both.reference == name]
        bulk = d[d.CellType.isin(BULK_LABELS)].dropna(subset=CELL_TYPES)
        c = cov.set_index("reference").loc[name]
        p = purity[(purity.reference == name) & purity.excludes_GSE110554].iloc[0]
        rows.append({"reference": name, "in_common_set": int(c.in_common_set),
                     "min_marker_cpgs_per_type": int(min(c[f"in_common_{ct}_marker"] for ct in CELL_TYPES)),
                     "bulk_mean_rmse": round(float(bulk.rmse.mean()), 4),
                     "bulk_median_abs_sum_minus_1": round(float((bulk.raw_sum - 1).abs().median()), 4),
                     "sorted_own_mean_excl_GSE110554": p.own_mean, "sorted_own_median_excl_GSE110554": p.own_median})
    return pd.DataFrame(rows)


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
    info = {"median_percentile_among_other_bulk": {c: round(float(stats.percentileofscore(rest[c], f[c].median())), 1)
                                                   for c in CELL_TYPES + ["raw_sum"]},
            "frac_samples_inside_other_bulk_1_99_range": round(float(((f[CELL_TYPES] >= lo) & (f[CELL_TYPES] <= hi))
                                                                     .all(axis=1).mean()), 4),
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
    focus_err, focus_info = focus_study_checks(train)
    focus_err.to_csv(OUT / "focus_study_error_vs_composition.csv", index=False)

    focus = train[train.DatasetID == FOCUS_STUDY]
    rest = train[(train.DatasetID != FOCUS_STUDY)].dropna(subset=CELL_TYPES)
    summary = {
        "primary_reference": PRIMARY, "min_cpgs": MIN_CPGS,
        "coverage": cov.set_index("reference")[["n_ref_cpgs", "in_common_set"]].to_dict("index"),
        "reference_quality": quality.to_dict("records"),
        "focus_study": FOCUS_STUDY,
        "focus_mean": focus[CELL_TYPES + ["raw_sum", "rmse"]].mean().round(4).to_dict(),
        "focus_n": int(len(focus)),
        "focus_checks": focus_info,
        "label_mismatch": mismatch[["split", "DatasetID", "Platform", "CellType", "n", "neutrophil"]]
        .to_dict("records"),
        "other_train_frac_neutrophil_lt_0.2": round(float((rest.neutrophil < 0.2).mean()), 4),
        "other_train_n_pbmc_label": int((rest.CellType == "PBMC").sum()),
        "whole_blood_train_mean": train[train.CellType == "Whole blood"][CELL_TYPES].mean().round(4).to_dict(),
        "no_estimate": {"train": int(train[CELL_TYPES[0]].isna().sum()),
                        "benchmark": int(bench[CELL_TYPES[0]].isna().sum())},
        "sorted_purity": psum.to_dict("records"),
    }
    # across studies: does a study's LSO error follow its neutrophil fraction?
    for col in ("enet_median_error", "enet_abs_median_error", "gcn_median_error", "gcn_abs_median_error"):
        if col in lso:
            ok = lso.dropna(subset=[col])
            rho = stats.spearmanr(ok.neutrophil, ok[col]).statistic
            summary[f"spearman_neutrophil_vs_{col}"] = round(float(rho), 4)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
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
        v = table[ct].to_numpy()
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

    def label_table(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
        t = mean_composition(df.dropna(subset=CELL_TYPES), ["CellType"])
        t = t.sort_values("neutrophil", ascending=False).reset_index(drop=True)
        return t, [f"{r.CellType} (n={r.n:,})" for r in t.itertuples()]

    tr_t, tr_l = label_table(train)
    be_t, be_l = label_table(bench)

    fig = plt.figure(figsize=(12, 10.5))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1], height_ratios=[len(tr_t) + 2, len(be_t) + 2],
                          wspace=0.85, hspace=0.32)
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

    _stacked(ax_b, tr_t, tr_l, colors)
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
    print(json.dumps({k: summary[k] for k in ("coverage", "focus_mean", "whole_blood_train_mean")}, indent=1))


if __name__ == "__main__":
    main()
