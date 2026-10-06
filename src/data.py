"""Loading helpers for ComputAgeBench meta tables and methylation parquet files.

Raw parquet layout: rows are probes (index column ``"index"``; ``"ID_REF"`` in the
benchmark study GSE42861), columns are GEO sample IDs, values are float32 beta values in [0, 1], NaN = missing.

Probe naming:
  * ``cg...`` = CpG sites (what we use), ``ch...`` = non-CpG sites,
    ``rs...`` = SNP probes, ``ctl_...`` = control probes (EPICv2 only).
  * EPICv2 (GPL29753) has replicate probes with suffixes such as
    ``cg00001229_TC11``. In ComputAgeBench most of them were already collapsed
    to plain ``cg`` names, but 7,811 suffixed rows remain in GSE167202. We keep
    the plain row when it exists; otherwise we average the suffixed replicates
    into one ``cg`` value (the same idea as SeSAMe ``betasCollapseToPfx``).
"""

from __future__ import annotations

import json
import re
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from config import (BENCH_META, BENCH_PARQUET_DIR, CELLTYPE_FIXES, CELLTYPE_REPLACE, EXCLUDED_SAMPLES,
                    MULTI_CELLTYPE_DONOR_STUDIES, PLATFORM_NAMES, RESULTS_DIR, TRAIN_META, TRAIN_PARQUET_DIR)

SUFFIX = re.compile(r"_[A-Z]{2}\d+$")  # EPICv2 replicate suffix, e.g. _TC21, _BO11


def normalize_celltype(label: str) -> str:
    """One spelling per cell type (e.g. 'CD4+ T-cells' and 'CD4 +T cells' -> 'CD4+ T cells')."""
    label = CELLTYPE_FIXES.get(label, label)
    for old, new in CELLTYPE_REPLACE:
        label = label.replace(old, new)
    return label


def load_meta(split: str = "train", drop_excluded: bool = True) -> pd.DataFrame:
    """Load a ComputAgeBench meta table indexed by GEO sample ID (one row per sample).

    * Adds ``Platform`` (27K / 450K / EPIC / EPICv2).
    * Missing sex becomes 'U'; missing cell type becomes 'Unknown'; cell-type
      spellings are normalized (:func:`normalize_celltype`).
    * Sample IDs listed twice (6 benchmark samples appear under two studies) keep
      one row: the one with known sex, else the first. A warning lists them.
    * Samples in ``config.EXCLUDED_SAMPLES`` are dropped unless ``drop_excluded=False``.
    """
    path = {"train": TRAIN_META, "benchmark": BENCH_META}[split]
    meta = pd.read_csv(path, sep="\t", index_col=0)
    meta["Gender"] = meta["Gender"].fillna("U")
    meta["CellType"] = meta["CellType"].fillna("Unknown").map(normalize_celltype)
    meta["Platform"] = meta["PlatformID"].map(PLATFORM_NAMES)
    if meta["Platform"].isna().any():
        raise ValueError(f"unknown PlatformID: {meta.loc[meta.Platform.isna(), 'PlatformID'].unique()}")
    if not meta.index.is_unique:
        dup = sorted(meta.index[meta.index.duplicated()].unique())
        warnings.warn(f"{split} meta: {len(dup)} sample IDs appear more than once; keeping one row each: {dup}")
        meta = meta.assign(_unknown_sex=(meta["Gender"] == "U"), _order=np.arange(len(meta)))
        meta = meta.sort_values(["_unknown_sex", "_order"])
        meta = meta[~meta.index.duplicated(keep="first")].sort_values("_order").drop(columns=["_unknown_sex", "_order"])
    if drop_excluded:
        meta = meta.drop(index=[s for s in EXCLUDED_SAMPLES if s in meta.index])
    return meta


def donor_ids(meta: pd.DataFrame) -> np.ndarray:
    """Donor label per sample, used to keep one person's samples in one fold.

    Uses ``results/qc/donor_groups.csv`` from ``find_duplicates.py``: samples
    linked by near-identical residual methylation profiles (replicates, repeat
    visits, twins, the same person in two GEO series) plus, in multi-cell-type
    studies, the (study, age, sex) proxy. Samples without a group are their own
    donor. If the QC file is missing, only the proxy is used (with a warning).
    """
    ids = meta.index.to_numpy().astype(object)
    path = RESULTS_DIR / "qc" / "donor_groups.csv"
    if path.exists():
        groups = pd.read_csv(path).set_index("SampleID")["donor_group"]
        mapped = meta.index.map(groups)
        return np.where(mapped.notna(), mapped.astype(object), ids)
    warnings.warn("results/qc/donor_groups.csv not found (run src/find_duplicates.py); "
                  "grouping only multi-cell-type studies by (study, age, sex)")
    return proxy_donor_ids(meta)


def proxy_donor_ids(meta: pd.DataFrame) -> np.ndarray:
    """(study, age, sex) donor proxy in multi-cell-type studies; sample ID elsewhere.

    Two donors of the same age and sex in such a study share a label, which only
    makes the groups a little coarser.
    """
    multi = meta["DatasetID"].isin(MULTI_CELLTYPE_DONOR_STUDIES).to_numpy()
    proxy = (meta["DatasetID"] + "|" + meta["Age"].astype(str) + "|" + meta["Gender"]).to_numpy()
    return np.where(multi, proxy, meta.index.to_numpy().astype(object))


def study_groups(meta: pd.DataFrame) -> np.ndarray:
    """Leave-study-out group per sample: the DatasetID, or a merged cohort label.

    Studies that share people (found by ``find_duplicates.py``, saved in
    ``results/qc/cohorts.json``) form one group, so a person is never in a
    training study and a test study at the same time. Per-study metrics still
    use the DatasetID.
    """
    path = RESULTS_DIR / "qc" / "cohorts.json"
    if not path.exists():
        warnings.warn("results/qc/cohorts.json not found (run src/find_duplicates.py); grouping by DatasetID")
        return meta["DatasetID"].to_numpy()
    cohort = json.loads(path.read_text())
    return meta["DatasetID"].map(lambda s: cohort.get(s, s)).to_numpy()


def study_files(split: str = "train") -> dict[str, Path]:
    """Map DatasetID -> parquet path for every downloaded study of a split."""
    folder = {"train": TRAIN_PARQUET_DIR, "benchmark": BENCH_PARQUET_DIR}[split]
    prefix = {"train": "computage_train_data_", "benchmark": "computage_bench_data_"}[split]
    return {p.stem.removeprefix(prefix): p for p in sorted(folder.glob(f"{prefix}*.parquet"))}


PROBE_COLUMNS = ("index", "ID_REF")


def probe_column(path: Path) -> str:
    """Name of the probe-ID column of a study parquet."""
    names = pq.ParquetFile(path).schema_arrow.names
    found = [c for c in PROBE_COLUMNS if c in names]
    if len(found) != 1:
        raise ValueError(f"{path.name}: expected one probe-ID column out of {PROBE_COLUMNS}")
    return found[0]


def sample_columns(path: Path) -> list[str]:
    """Sample IDs (all columns except the probe-ID column) of a study parquet."""
    probe = probe_column(path)
    return [c for c in pq.ParquetFile(path).schema_arrow.names if c != probe]


def read_probe_ids(path: Path) -> list[str]:
    """Read only the probe-ID column of a study parquet (fast, no beta values)."""
    return pq.read_table(path, columns=[probe_column(path)]).column(0).to_pylist()


def row_observed_counts(path: Path, sample_groups: dict[str, list[str]],
                        batch_size: int = 256) -> dict[str, np.ndarray]:
    """Count non-NaN values per probe row, separately for each group of samples.

    Used to tell whether a probe was actually measured for every platform of a
    study: a row can exist in the file but be NaN for all samples of one
    platform (this happens in the mixed 450K+EPIC study GSE142512).

    Returns:
        {group name: int array with one count per parquet row}.
    """
    counts = {}
    for group, samples in sample_groups.items():
        c = None
        for start in range(0, len(samples), batch_size):
            batch = samples[start:start + batch_size]
            table = pq.read_table(path, columns=batch)
            block = np.column_stack([table.column(s).to_numpy(zero_copy_only=False) for s in batch])
            obs = (~np.isnan(block)).sum(axis=1)
            c = obs if c is None else c + obs
        counts[group] = c
    return counts


def cpg_row_map(probe_ids: list[str]) -> dict[str, list[int]]:
    """Map each CpG name to the parquet row(s) that hold its value.

    Plain ``cg`` rows map to themselves. Suffixed EPICv2 replicates map to the
    stripped name, but only if no plain row exists for that CpG. Non-CpG probes
    (ch, rs, ctl) are skipped.
    """
    rows: dict[str, list[int]] = {}
    replicates: dict[str, list[int]] = defaultdict(list)
    for i, pid in enumerate(probe_ids):
        if not pid.startswith("cg"):
            continue
        if SUFFIX.search(pid):
            replicates[SUFFIX.sub("", pid)].append(i)
        else:
            rows[pid] = [i]
    for cpg, idx in replicates.items():
        rows.setdefault(cpg, idx)
    return rows


def read_study_matrix(path: Path, cpgs: list[str], samples: list[str] | None = None,
                      batch_size: int = 256, qc: dict | None = None,
                      allow_missing: bool = False) -> tuple[np.ndarray, list[str]]:
    """Read beta values of selected CpGs for one study as a samples x CpGs array.

    Args:
        path: study parquet file.
        cpgs: CpG names to return, in this column order. Every CpG must be
            present in the study (plain or as EPICv2 replicates), unless
            ``allow_missing`` is True: then absent CpGs come back as NaN columns
            (used for benchmark studies on other arrays, e.g. 27K).
        samples: sample IDs (parquet columns) to read; default = all.
        batch_size: number of samples read per parquet call (limits peak memory).
        qc: optional dict. If given, it is filled with quality-control counts
            over ALL ``cg`` rows of the file (not only ``cpgs``):
            ``n_cg_rows``, ``sample_nan_all_cg`` (NaNs per sample),
            ``cg_row_nan`` (NaNs per cg row), ``n_out_of_range`` (finite
            values outside [0, 1]) and ``n_inf``.

    Returns:
        (X, sample_ids) with X of shape (n_samples, len(cpgs)), dtype float32.
    """
    samples = sample_columns(path) if samples is None else list(samples)
    probe_ids = read_probe_ids(path)
    row_map = cpg_row_map(probe_ids)
    missing = [c for c in cpgs if c not in row_map]
    if missing and not allow_missing:
        raise KeyError(f"{path.name}: {len(missing)} requested CpGs absent, e.g. {missing[:3]}")
    absent = np.array([c not in row_map for c in cpgs])
    row_map = {**{c: [0] for c in missing}, **row_map}   # placeholder rows, set to NaN below

    single = np.array([row_map[c][0] if len(row_map[c]) == 1 else -1 for c in cpgs])
    multi = {j: row_map[c] for j, c in enumerate(cpgs) if len(row_map[c]) > 1}
    if qc is not None:
        cg_rows = np.array([i for i, pid in enumerate(probe_ids) if pid.startswith("cg")])
        qc.update(n_cg_rows=len(cg_rows), sample_nan_all_cg=np.zeros(len(samples), np.int64),
                  cg_row_nan=np.zeros(len(cg_rows), np.int64), n_out_of_range=0, n_inf=0)

    X = np.empty((len(samples), len(cpgs)), dtype=np.float32)
    for start in range(0, len(samples), batch_size):
        batch = samples[start:start + batch_size]
        table = pq.read_table(path, columns=batch)
        # probes x batch, float32
        block = np.column_stack([table.column(s).to_numpy(zero_copy_only=False) for s in batch])
        del table
        if qc is not None:
            cg_block = block[cg_rows]
            nan_mask = np.isnan(cg_block)
            qc["sample_nan_all_cg"][start:start + len(batch)] = nan_mask.sum(axis=0)
            qc["cg_row_nan"] += nan_mask.sum(axis=1)
            finite = cg_block[np.isfinite(cg_block)]
            qc["n_out_of_range"] += int(((finite < 0) | (finite > 1)).sum())
            qc["n_inf"] += int(np.isinf(cg_block).sum())
            del cg_block, nan_mask, finite
        out = block[np.where(single >= 0, single, 0)]  # rows for single-probe CpGs
        if multi:
            with warnings.catch_warnings():  # all-NaN replicate sets give NaN, which is what we want
                warnings.simplefilter("ignore", category=RuntimeWarning)
                for j, idx in multi.items():  # average EPICv2 replicates (NaN-aware)
                    out[j] = np.nanmean(block[idx], axis=0)
        if absent.any():
            out[absent] = np.nan
        X[start:start + len(batch)] = out.T
    return X, samples


def horvath_transform(age: np.ndarray, adult_age: float = 20.0) -> np.ndarray:
    """Horvath (2013) age transform F(age): log-linear, continuous at adult_age."""
    age = np.asarray(age, dtype=np.float64)
    return np.where(age <= adult_age,
                    np.log(age + 1.0) - np.log(adult_age + 1.0),
                    (age - adult_age) / (adult_age + 1.0))


def horvath_inverse(y: np.ndarray, adult_age: float = 20.0) -> np.ndarray:
    """Inverse of :func:`horvath_transform`."""
    y = np.asarray(y, dtype=np.float64)
    return np.where(y <= 0, (adult_age + 1.0) * np.exp(y) - 1.0, y * (adult_age + 1.0) + adult_age)
