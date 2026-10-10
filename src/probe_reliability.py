"""Per-probe reliability (ICC) of Illumina methylation probes, and how well it covers our CpGs.

Why: some CpG probes are noisy. When the same DNA is measured twice, their beta
values disagree, and published studies report this as a per-probe intraclass
correlation (ICC). A teammate's idea: a GNN could lean on reliable neighbors
where a probe is noisy. This module builds the first piece: a clean
CpG -> ICC table from published technical-replicate studies, a loader, and a
coverage report for the CpGs our models use.

Sources (downloaded by ``src/download_external.py`` into
``../Data/external/probe_reliability/``; ``manifest.json`` there has URL, size,
SHA-256, date). All three measured whole blood:

  sugden  Sugden et al. 2020, Patterns 1(2):100014, Data S1 (also on OSF 83ucs).
          350 E-Risk samples (age 18), each measured on 450K and again on EPIC.
          ICC(2,k=2): two-way random, absolute agreement, mean of 2 measures.
          438,593 autosomal probes on both arrays. CC BY 4.0 (article).
  zhang   Zhang et al. 2024, Epigenetics 19(1):2333660, probe table (GitHub
          TransBioInfoLab/DNAm-reliability, results/ADNI_ICC_annotation.xlsx;
          the article's Supplementary Table 6). 69 ADNI samples, each measured
          twice on EPIC v1 (on different plates), SeSAMe 2 preprocessing.
          ICC(2,1): two-way random, absolute agreement, single measure.
          CC BY-NC 4.0 (article); research use is fine, no commercial use.
  bose    Bose et al. 2014, BMC Bioinformatics 15:312, Additional file 2.
          130 ARIC participants with 265 technical replicates on 450K (raw
          GenomeStudio betas). One-way random-effects ICC, in [0, 1]. The file
          flags sites that failed the authors' QC (``qc_fail``). CC BY 2.0.

ICC scales differ: Sugden reports the mean of 2 measures, which is higher than
a single-measure ICC for the same probe. ``icc_single`` converts it with the
Spearman-Brown formula (exact for ICC(2,k) -> ICC(2,1)); for the other two
sources it equals the raw value. Cross-platform (450K vs EPIC) ICCs are also
lower than same-platform ones, so compare sources by rank, not by level.

Leakage: the ICCs come from cohorts outside ComputAgeBench (GSE105018, ADNI and
ARIC are not in our meta tables) and use no ages, so using them as fixed probe
features cannot leak labels. The descriptive per-CpG SD and age correlation in
the report use all training samples; they are only for the report, never for
choosing features or hyperparameters.

Outputs
  ../Data/processed/probe_reliability.parquet   long table, one row per (source, cpg):
      cpg, source, icc_raw (as published), icc (clipped to [0, 1]),
      icc_single (single-measure scale, clipped), mean_beta, sd_beta (from the
      source study), qc_fail (Bose only)
  results/probe_reliability/sources.csv          every source considered, with status
  results/probe_reliability/coverage.csv         share of each CpG set with a score
  results/probe_reliability/quantiles.csv        ICC distribution per source and CpG set
  results/probe_reliability/screened_vs_all.csv  age-screened CpGs vs all and SD-matched CpGs
  results/probe_reliability/icc_correlates.csv   ICC vs SD and age association in our training data
  results/probe_reliability/agreement.csv        Spearman correlation between sources
  results/probe_reliability/summary.json, fig_probe_reliability.png

Run from ``Agent/`` (about 2 minutes: parsing the .xlsx files takes ~45 s, the report
reads the training matrix once in column blocks; ``--rebuild`` re-parses the raw files)::

    C:\\venvs\\cs224w\\Scripts\\python.exe src/download_external.py
    C:\\venvs\\cs224w\\Scripts\\python.exe src/probe_reliability.py
"""

from __future__ import annotations

import argparse
import io
import json
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from config import EXTERNAL_DIR, PROCESSED_DIR, RESULTS_DIR

RAW = EXTERNAL_DIR / "probe_reliability"
TABLE = PROCESSED_DIR / "probe_reliability.parquet"
OUT = RESULTS_DIR / "probe_reliability"
TRAIN_CPGS = PROCESSED_DIR / "train_common_cpgs.txt"

# File names follow the download URLs in download_external.FILES["probe_reliability"].
SOURCES = {
    "sugden": {
        "file": "8yvdu",  # OSF file id of Sugden_MethylationReliability_Data_S1.xlsx
        "k": 2,           # ICC is the mean of k measures
        "citation": "Sugden et al. 2020, Patterns 1(2):100014, doi:10.1016/j.patter.2020.100014",
        "url": "https://osf.io/download/8yvdu (OSF project https://osf.io/83ucs/)",
        "license": "CC BY 4.0 (article Data S1; the OSF copy has the same values, checked 2026-10-10)",
        "arrays": "450K vs EPIC (cross-platform)",
        "design": "350 E-Risk blood samples (age 18), each measured on 450K and on EPIC",
        "icc_model": "ICC(2,k=2): two-way random, absolute agreement, mean of 2 measures",
    },
    "zhang": {
        "file": "ADNI_ICC_annotation.xlsx",
        "k": 1,
        "citation": "Zhang et al. 2024, Epigenetics 19(1):2333660, doi:10.1080/15592294.2024.2333660",
        "url": "https://github.com/TransBioInfoLab/DNAm-reliability/raw/main/results/ADNI_ICC_annotation.xlsx",
        "license": ("CC BY-NC 4.0 (article Supplementary Table 6; the GitHub copy has the same values, "
                    "checked 2026-10-10; the repo itself has no license file)"),
        "arrays": "EPIC v1 vs EPIC v1",
        "design": "69 ADNI blood samples, each measured twice on different plates; SeSAMe 2",
        "icc_model": "ICC(2,1): two-way random, absolute agreement, single measure",
    },
    "bose": {
        "file": "supplementaryFiles",  # Europe PMC zip of the article's additional files
        "k": 1,
        "citation": "Bose et al. 2014, BMC Bioinformatics 15:312, doi:10.1186/1471-2105-15-312",
        "url": "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC4180315/supplementaryFiles",
        "license": "CC BY 2.0 (article, Additional file 2)",
        "arrays": "450K vs 450K",
        "design": "130 ARIC participants (African American adults), 265 technical replicates, raw betas",
        "icc_model": "one-way random-effects ICC, in [0, 1]",
    },
}

NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
REL = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"


# ---------------------------------------------------------------------------
# Minimal .xlsx reader (standard library only, so no new dependency)
# ---------------------------------------------------------------------------

def _column_index(ref: str) -> int:
    """Zero-based column index of a cell reference such as 'B12' or 'AA3'."""
    idx = 0
    for ch in ref:
        if not ch.isalpha():
            break
        idx = idx * 26 + (ord(ch.upper()) - 64)
    return idx - 1


def _first_sheet_path(z: zipfile.ZipFile) -> str:
    """Path inside the zip of the workbook's first sheet."""
    wb = ET.fromstring(z.read("xl/workbook.xml"))
    rid = next(wb.iter(NS + "sheet")).get(REL + "id")
    rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
    target = next(r.get("Target") for r in rels if r.get("Id") == rid)
    return target.lstrip("/") if target.startswith("/") else "xl/" + target


def _shared_strings(z: zipfile.ZipFile) -> list[str]:
    """All shared strings, in order (rich-text runs joined; phonetic hints skipped)."""
    if "xl/sharedStrings.xml" not in z.namelist():
        return []
    out = []
    with z.open("xl/sharedStrings.xml") as f:
        for _, el in ET.iterparse(f):
            if el.tag == NS + "si":
                parts = [el.find(NS + "t")] + [r.find(NS + "t") for r in el.findall(NS + "r")]
                out.append("".join(t.text or "" for t in parts if t is not None))
                el.clear()
    return out


def _cell_value(c: ET.Element, strings: list[str]) -> str | None:
    """Text of one cell (shared strings resolved); None if empty."""
    kind = c.get("t")
    if kind == "inlineStr":
        return "".join(t.text or "" for t in c.iter(NS + "t"))
    v = c.find(NS + "v")
    if v is None or v.text is None:
        return None
    return strings[int(v.text)] if kind == "s" else v.text


def read_xlsx_columns(path: Path, header: Sequence[str]) -> pd.DataFrame:
    """Read the named columns of the first sheet of an .xlsx file.

    The header row is the first row that contains every name in ``header``;
    title rows above it are skipped. Values come back as strings (None if the
    cell is empty); the caller converts types. Streams the sheet row by row, so
    memory stays near the size of the returned table.
    """
    data: dict[str, list] = {h: [] for h in header}
    cols = None
    with zipfile.ZipFile(path) as z:
        strings = _shared_strings(z)
        with z.open(_first_sheet_path(z)) as f:
            parent = None
            for event, el in ET.iterparse(f, events=("start", "end")):
                if event == "start":
                    if el.tag == NS + "sheetData":
                        parent = el
                    continue
                if el.tag != NS + "row":
                    continue
                cells, pos = {}, 0
                for c in el.iter(NS + "c"):
                    pos = _column_index(c.get("r")) if c.get("r") else pos
                    cells[pos] = _cell_value(c, strings)
                    pos += 1
                if parent is not None:
                    parent.clear()  # drop finished rows so memory does not grow
                if cols is None:
                    where = {v: j for j, v in cells.items() if v is not None}
                    if all(h in where for h in header):
                        cols = [where[h] for h in header]
                    continue
                if all(cells.get(j) is None for j in cols):
                    continue  # blank row
                for h, j in zip(header, cols):
                    data[h].append(cells.get(j))
    if cols is None:
        raise ValueError(f"{path.name}: no row has all header names {list(header)}")
    return pd.DataFrame(data)


# ---------------------------------------------------------------------------
# One parser per source -> cpg, icc_raw, mean_beta, sd_beta, qc_fail
# ---------------------------------------------------------------------------

def _numeric(df: pd.DataFrame, names: dict[str, str]) -> pd.DataFrame:
    """Rename columns and convert everything except ``cpg`` to float."""
    df = df.rename(columns=names)
    for c in df.columns:
        if c != "cpg":
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["cpg"] = df["cpg"].astype(str).str.strip()
    return df


def parse_sugden(path: Path) -> pd.DataFrame:
    """Sugden et al. 2020 Data S1: 'Reliability' is the ICC (mean of 450K and EPIC)."""
    names = {"Illumina Probe ID": "cpg", "Reliability": "icc_raw",
             "Mean \u03b2 value": "mean_beta", "Standard Deviation \u03b2 value": "sd_beta"}
    return _numeric(read_xlsx_columns(path, list(names)), names)


def parse_zhang(path: Path) -> pd.DataFrame:
    """Zhang et al. 2024 probe table (EPIC v1 duplicates on different plates)."""
    names = {"cpg": "cpg", "ICC": "icc_raw", "mean of beta values": "mean_beta",
             "sd of beta values": "sd_beta"}
    return _numeric(read_xlsx_columns(path, list(names)), names)


def _find_csv(z: zipfile.ZipFile, name: str) -> bytes:
    """Bytes of ``name`` from a zip, looking one level into zips inside it."""
    for member in z.namelist():
        if member.rsplit("/", 1)[-1] == name:
            return z.read(member)
    for member in z.namelist():
        if member.lower().endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(z.read(member))) as inner:
                try:
                    return _find_csv(inner, name)
                except FileNotFoundError:
                    pass
    raise FileNotFoundError(f"{name} not found in {z.filename}")


def parse_bose(path: Path) -> pd.DataFrame:
    """Bose et al. 2014 Additional file 2 (ICC_values.csv, possibly inside a zip of zips)."""
    with zipfile.ZipFile(path) as z:
        raw = pd.read_csv(io.BytesIO(_find_csv(z, "ICC_values.csv")))
    by_start = {c.split("(")[0].strip(): c for c in raw.columns}
    df = pd.DataFrame({"cpg": raw[by_start["ilmnid"]], "icc_raw": raw[by_start["ICC value"]],
                       "qc_fail": raw[by_start["QC_drop"]]})
    df = _numeric(df, {})
    df["qc_fail"] = df["qc_fail"] == 1
    return df


PARSERS = {"sugden": parse_sugden, "zhang": parse_zhang, "bose": parse_bose}


def single_measure_icc(icc: np.ndarray, k: int) -> np.ndarray:
    """Spearman-Brown: ICC of one measure from the ICC of the mean of k measures.

    Exact for two-way ICCs: ICC(2,k) = k ICC(2,1) / (1 + (k - 1) ICC(2,1)).
    """
    icc = np.asarray(icc, dtype=np.float64)
    return icc if k == 1 else icc / (k - (k - 1) * icc)


def tidy(df: pd.DataFrame, source: str) -> pd.DataFrame:
    """Add source, clipped ICC, and single-measure ICC; keep one row per CpG.

    Only ``cg`` probes are kept (our matrices hold only ``cg`` CpGs; Bose also
    lists non-CpG and SNP probes under non-Illumina names).
    """
    df = df[df["cpg"].str.match(r"^cg\d+$") & df["icc_raw"].notna()].copy()
    n_dup = int(df["cpg"].duplicated().sum())
    if n_dup:
        print(f"  {source}: {n_dup} duplicated CpG rows; keeping the first")
        df = df.drop_duplicates("cpg")
    df.insert(1, "source", source)
    df["icc"] = df["icc_raw"].clip(0, 1)
    df["icc_single"] = np.clip(single_measure_icc(df["icc_raw"].to_numpy(), SOURCES[source]["k"]), 0, 1)
    for c in ("mean_beta", "sd_beta"):
        if c not in df:
            df[c] = np.nan
    if "qc_fail" not in df:
        df["qc_fail"] = pd.NA
    df["qc_fail"] = df["qc_fail"].astype("boolean")
    cols = ["cpg", "source", "icc_raw", "icc", "icc_single", "mean_beta", "sd_beta", "qc_fail"]
    out = df[cols].reset_index(drop=True)
    for c in cols[2:7]:
        out[c] = out[c].astype(np.float32)
    return out


def build_table(raw_dir: Path = RAW, out_path: Path = TABLE) -> pd.DataFrame:
    """Parse every source and write the long parquet table."""
    parts = []
    for source, parse in PARSERS.items():
        t0 = time.time()
        path = raw_dir / SOURCES[source]["file"]
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing; run src/download_external.py")
        part = tidy(parse(path), source)
        print(f"  parsed {source}: {len(part):,} CpGs ({time.time() - t0:.0f}s)", flush=True)
        parts.append(part)
    table = pd.concat(parts, ignore_index=True)
    table["source"] = table["source"].astype("category")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out_path, index=False, compression="zstd")
    return table


# ---------------------------------------------------------------------------
# Loader used by models and analyses
# ---------------------------------------------------------------------------

def load_probe_reliability(cpgs: Sequence[str] | None = None, source: str = "sugden",
                           value: str = "icc", path: Path = TABLE) -> pd.Series:
    """Per-CpG reliability as a Series indexed by CpG (NaN where the source has no score).

    Args:
        cpgs: CpG names to return, in this order. None = our 180,335 training CpGs
            (``train_common_cpgs.txt``).
        source: 'sugden' (450K vs EPIC), 'zhang' (EPIC vs EPIC), or 'bose' (450K vs 450K).
        value: 'icc' (published ICC clipped to [0, 1]), 'icc_raw' (as published,
            can be negative for Sugden), or 'icc_single' (single-measure scale, clipped).
    """
    if source not in SOURCES:
        raise ValueError(f"unknown source {source!r}; choose from {sorted(SOURCES)}")
    if value not in ("icc", "icc_raw", "icc_single"):
        raise ValueError(f"unknown value {value!r}")
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} is missing; run src/probe_reliability.py")
    table = pd.read_parquet(path, columns=["cpg", "source", value], filters=[("source", "==", source)])
    scores = table.set_index("cpg")[value].astype(np.float64)
    if cpgs is None:
        cpgs = TRAIN_CPGS.read_text().split()
    out = scores.reindex(pd.Index(cpgs, name="cpg"))
    out.name = f"{value}_{source}"
    return out


# ---------------------------------------------------------------------------
# Report: coverage, distributions, age-screened CpGs
# ---------------------------------------------------------------------------

QUANTILES = (0.0, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0)
MIN_STUDY_N = 20  # smaller studies are skipped for the per-study age correlations
SOURCE_LABELS = {"sugden": "Sugden 2020: 450K vs EPIC", "zhang": "Zhang 2024: EPIC vs EPIC",
                 "bose": "Bose 2014: 450K vs 450K"}


def model_cpg_sets() -> dict[str, list[str]]:
    """CpGs used by our final models (top-K by |r| with age on the training rows of each seed)."""
    import torch  # only needed here

    sets = {}
    for tag in ("gnn_final", "gnn_final_k10k"):
        for seed in (0, 1, 2):
            path = RESULTS_DIR / tag / f"models_s{seed}.pt"
            if path.exists():  # our own file, so a full load is fine
                sets[f"{tag}_s{seed}"] = list(torch.load(path, weights_only=False, map_location="cpu")["cpgs"])
    union = sorted(set().union(*(v for k, v in sets.items() if k.startswith("gnn_final_s"))))
    if union:
        sets["gnn_final_union_s012"] = union
    return sets


def _masked_sums(B: np.ndarray, M: np.ndarray, y: np.ndarray) -> tuple:
    """Per-column sums over observed values: n, sum x, sum x^2, sum y, sum y^2, sum xy."""
    Bz = np.where(M, B, 0.0)
    return M.sum(0), Bz.sum(0), (Bz ** 2).sum(0), y @ M, (y ** 2) @ M, y @ Bz


def _pearson(n, sx, sxx, sy, syy, sxy) -> np.ndarray:
    """Pearson r per column from masked sums (NaN where a variance is zero)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return (n * sxy - sx * sy) / np.sqrt((n * sxx - sx ** 2) * (n * syy - sy ** 2))


def training_cpg_stats(block: int = 4000) -> pd.DataFrame:
    """Per-CpG variability and age association in our training data, for the report only.

    Columns:
      sd_train       SD of beta over all training samples (includes shifts between studies)
      sd_within      pooled within-study SD (shifts between studies removed)
      abs_r_age      |Pearson r| with transformed age, all samples pooled
      r_within_mean  per-study r with transformed age, averaged with study-size weights and
                     signed so that it is positive when it agrees with the pooled r
      sign_agree     share of studies whose r has the same sign as the pooled r
    Per-study columns use studies with >= MIN_STUDY_N samples. This uses ages, so it must
    never choose features or thresholds for a model. Reads the memmap in column blocks.
    """
    from build_common_cpgs import load_common_matrix
    from data import horvath_transform

    X, cpgs, samples = load_common_matrix(mmap=True)
    y = horvath_transform(samples["Age"].to_numpy())
    studies = [np.flatnonzero((samples["DatasetID"] == d).to_numpy()) for d in samples["DatasetID"].unique()]
    out = {c: np.empty(len(cpgs)) for c in ("sd_train", "sd_within", "abs_r_age", "r_within_mean", "sign_agree")}
    for j0 in range(0, len(cpgs), block):
        cols = slice(j0, j0 + block)
        B = np.asarray(X[:, cols], dtype=np.float64)
        M = ~np.isnan(B)
        s = _masked_sums(B, M, y)
        n, sx, sxx = s[:3]
        r_pool = _pearson(*s)
        out["sd_train"][cols] = np.sqrt(np.maximum(n * sxx - sx ** 2, 0) / (n * np.maximum(n - 1, 1)))
        out["abs_r_age"][cols] = np.abs(r_pool)
        ss_w = df_w = r_sum = w_sum = agree = n_ok = 0
        for idx in studies:
            st_sums = _masked_sums(B[idx], M[idx], y[idx])
            ns, sxs, sxxs = st_sums[:3]
            ss_w = ss_w + np.maximum(sxxs - sxs ** 2 / np.maximum(ns, 1), 0)
            df_w = df_w + np.maximum(ns - 1, 0)
            if len(idx) >= MIN_STUDY_N and np.ptp(y[idx]) > 0:
                r_s = _pearson(*st_sums)
                ok = np.isfinite(r_s) & (ns >= MIN_STUDY_N)
                r_sum = r_sum + np.where(ok, r_s * ns, 0.0)
                w_sum = w_sum + np.where(ok, ns, 0)
                agree = agree + (ok & (np.sign(r_s) == np.sign(r_pool)))
                n_ok = n_ok + ok
        out["sd_within"][cols] = np.sqrt(ss_w / np.maximum(df_w, 1))
        with np.errstate(invalid="ignore", divide="ignore"):
            out["r_within_mean"][cols] = np.sign(r_pool) * r_sum / w_sum
            out["sign_agree"][cols] = agree / n_ok
    return pd.DataFrame(out, index=pd.Index(cpgs, name="cpg"))


def describe(x: pd.Series) -> dict:
    """Count, mean, quantiles, and share in the usual ICC bands (Cicchetti 1994)."""
    x = x.dropna()
    out = {"n": int(len(x)), "mean": float(x.mean()) if len(x) else np.nan}
    out.update({f"q{int(q * 100):02d}": float(x.quantile(q)) if len(x) else np.nan for q in QUANTILES})
    for lo, name in ((0.4, "fair_or_better"), (0.6, "good_or_better"), (0.75, "excellent")):
        out[f"frac_{name}"] = float((x >= lo).mean()) if len(x) else np.nan
    return out


def matched_draws(icc: pd.Series, cov: pd.Series, chosen: Sequence[str], n_rep: int = 200,
                  n_bins: int = 50, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Random CpG sets matched to ``chosen`` on a covariate (same quantile bin, chosen excluded).

    Answers: are age-screened CpGs more reliable than equally variable CpGs?
    Returns the median ICC of each of ``n_rep`` draws and the ICC values of the first draw.
    """
    ok = icc.notna() & cov.notna()
    icc, cov = icc[ok], cov[ok]
    bins = pd.Series(pd.qcut(cov, n_bins, labels=False, duplicates="drop"), index=cov.index)
    chosen = pd.Index(chosen).intersection(icc.index)
    free = ~icc.index.isin(chosen)
    pool = {b: np.flatnonzero((bins == b).to_numpy() & free) for b in np.unique(bins)}
    filled = [b for b in pool if len(pool[b])]
    for b in pool:  # a bin made only of chosen CpGs borrows from the nearest bin with free CpGs
        if not len(pool[b]):
            pool[b] = pool[min(filled, key=lambda f: abs(f - b))]
    need = bins[chosen].value_counts()
    rng = np.random.default_rng(seed)
    vals = icc.to_numpy()
    meds, first = np.empty(n_rep), None
    for i in range(n_rep):
        pick = np.concatenate([rng.choice(pool[b], size=c, replace=len(pool[b]) < c) for b, c in need.items()])
        meds[i] = np.median(vals[pick])
        first = vals[pick] if first is None else first
    return meds, first


def partial_spearman(a: pd.Series, b: pd.Series, z: pd.Series) -> float:
    """Spearman correlation of a and b after removing a linear effect of rank(z)."""
    df = pd.concat([a, b, z], axis=1).dropna().rank()
    zc = df.iloc[:, 2] - df.iloc[:, 2].mean()

    def resid(v):
        v = v - v.mean()
        return v - zc * (v @ zc) / (zc @ zc)

    ra, rb = resid(df.iloc[:, 0]), resid(df.iloc[:, 1])
    return float(ra @ rb / np.sqrt((ra @ ra) * (rb @ rb)))


def sources_table() -> pd.DataFrame:
    """Every source considered, with what it measured and whether we use it."""
    rows = []
    for name, s in SOURCES.items():
        rows.append({"source": name, "status": "used", **{k: v for k, v in s.items() if k != "k"}})
    rows += [
        {"source": "logue2017", "status": "not used: per-site Pearson r, not ICC; same 450K-EPIC design as Sugden",
         "citation": "Logue et al. 2017, Epigenomics 9(11):1363, doi:10.2217/epi-2017-0078",
         "url": "PMC5967357 supplementary epi-09-1363-s2.csv and -s3.csv (75 MB, 56 MB)",
         "license": "CC BY-NC-ND 4.0", "arrays": "450K vs EPIC", "design": "145 blood samples, 422,524 CpGs"},
        {"source": "xu_taylor2020", "status": "not used: no per-probe table found (supplement is one .docx)",
         "citation": "Xu and Taylor 2020, Epigenetics 16(5):495, doi:10.1080/15592294.2020.1805692",
         "url": "PMC8078668", "license": "public domain (US government work)",
         "arrays": "450K vs 450K", "design": "128 duplicate pairs, Sister Study blood"},
        {"source": "welsh2023",
         "status": "not used: data share only |delta beta| per replicate pair (1.7 GB .xlsx), no ICC",
         "citation": "Welsh et al. 2023, Clin Epigenetics 15:41, doi:10.1186/s13148-023-01459-z",
         "url": "https://doi.org/10.5061/dryad.cnp5hqc7v (Zenodo 7987738)", "license": "CC0 (data)",
         "arrays": "EPIC vs EPIC", "design": "16 replicated blood samples, 9 normalizations"},
        {"source": "higgins_chen2022", "status": "not used: ICCs only for 1,273 clock CpGs; publisher copyright",
         "citation": "Higgins-Chen et al. 2022, Nature Aging 2:644, doi:10.1038/s43587-022-00248-2",
         "url": "nature.com supplementary and source data files", "license": "not CC (subscription article)",
         "arrays": "450K vs 450K", "design": "36 pairs of technical replicates (GSE55763)"},
        {"source": "hannon_mill_lab", "status": "not used: no reliability table on the lab's data resources page",
         "citation": "Exeter/Essex epigenomics lab online data resources",
         "url": "https://www.epigenomicslab.com/online-data-resources/", "license": "not stated"},
        {"source": "pidsley2016_peters2024", "status": "not used: no per-probe replicate ICC table in the supplements",
         "citation": "Pidsley et al. 2016, Genome Biol 17:208; Peters et al. 2024, BMC Genomics 25:251",
         "url": "PMC5055731; PMC10916044", "license": "CC BY 4.0"},
    ]
    return pd.DataFrame(rows)


def _ecdf(ax, values: np.ndarray, color: str, label: str, ls: str = "-") -> None:
    """ECDF of values evaluated on a 0-1 grid."""
    grid = np.linspace(0, 1, 201)
    v = np.sort(values[~np.isnan(values)])
    ax.plot(grid, np.searchsorted(v, grid, side="right") / len(v), color=color, ls=ls, label=label)


def make_figure(scores: dict[str, pd.Series], stats: pd.DataFrame, screened: list[str],
                matched_first: dict[str, np.ndarray], path: Path) -> None:
    """a-c: ICC ECDFs (all CpGs, age-screened, SD-matched); d: ICC by within-study SD decile;
    e: cross-study sign agreement of the age correlation by ICC decile; f: agreement of two sources."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, LogNorm

    import plot_style as ps

    ps.apply_style()
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.6))
    is_scr = stats.index.isin(screened)
    for ax, letter, src in zip(axes[0], "abc", scores):
        s = scores[src]
        _ecdf(ax, s.to_numpy(), ps.BLUE, "All training CpGs")
        _ecdf(ax, s[is_scr].to_numpy(), ps.ORANGE, "Age-screened CpGs of the final models")
        _ecdf(ax, matched_first[src], ps.AQUA, "Random CpGs matched on within-study SD", ls="--")
        ax.text(0.97, 0.04, f"n: {s.notna().sum():,} all, {s[is_scr].notna().sum():,} screened", transform=ax.transAxes,
                ha="right", fontsize=8, color=ps.INK_2)
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="ICC (clipped to [0, 1])", title=SOURCE_LABELS[src])
        ps.panel_label(ax, letter)
    axes[0, 0].set_ylabel("Fraction of CpGs with ICC <= x")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.03))

    ax = axes[1, 0]  # d: same variability, still more reliable
    s = scores["sugden"]
    dec = pd.Series(pd.qcut(stats["sd_within"], 10, labels=False) + 1, index=stats.index)
    for mask, color, name in ((np.ones(len(s), bool), ps.BLUE, "All training CpGs"),
                              (is_scr, ps.ORANGE, "Age-screened")):
        g = s[mask].groupby(dec[mask])
        med = g.median()[g.size() >= 20]
        ax.plot(med.index, med.to_numpy(), color=color, marker="o", ms=4, label=name)
    ax.set(xticks=range(1, 11), ylim=(0, 1), xlabel="Within-study SD of beta, our training data (decile)",
           ylabel="Median ICC (Sugden)", title="ICC by within-study variability")
    ax.legend(loc="upper left")
    ps.panel_label(ax, "d")

    ax = axes[1, 1]  # e: reliable probes have age associations that agree across studies
    dec = pd.Series(pd.qcut(s.rank(method="first"), 10, labels=False) + 1, index=s.index)
    mean_share = stats["sign_agree"].groupby(dec).mean()
    ax.plot(mean_share.index, mean_share.to_numpy(), color=ps.BLUE, marker="o", ms=4)
    ax.set(xticks=range(1, 11), ylim=(0.4, 1.0), xlabel="ICC decile (Sugden; 1 = least reliable)",
           ylabel="Mean share of studies", title="Cross-study agreement of the age effect")
    ax.text(0.03, 0.95, "share of training studies whose age\ncorrelation has the pooled sign (all CpGs)",
            transform=ax.transAxes, va="top", fontsize=8, color=ps.INK_2)
    ps.panel_label(ax, "e")

    ax = axes[1, 2]  # f: agreement between two sources
    ok = scores["sugden"].notna() & scores["bose"].notna()
    cmap = LinearSegmentedColormap.from_list("blue_ramp", ps.BLUE_RAMP)
    hb = ax.hexbin(scores["bose"][ok], scores["sugden"][ok], gridsize=40, extent=(0, 1, 0, 1),
                   cmap=cmap, norm=LogNorm(), mincnt=1, linewidths=0)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="ICC, Bose 2014 (450K vs 450K)",
           ylabel="ICC, Sugden 2020 (450K vs EPIC)", title="Sources agree on rank")
    ax.grid(False)
    fig.colorbar(hb, ax=ax, label="CpGs per cell", shrink=0.85)
    ps.panel_label(ax, "f")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def report(table: pd.DataFrame) -> dict:
    """Write coverage, quantile, screened-vs-all, correlate, and agreement tables plus a figure."""
    from scipy import stats as st

    OUT.mkdir(parents=True, exist_ok=True)
    train_cpgs = TRAIN_CPGS.read_text().split()
    scores = {s: load_probe_reliability(train_cpgs, s) for s in SOURCES}
    sets = {"all_training": train_cpgs, **model_cpg_sets()}
    screened = sets["gnn_final_s0"]

    rows = []
    for set_name, cpgs in sets.items():
        any_score = np.zeros(len(cpgs), dtype=bool)
        for src, s in scores.items():
            has = s.reindex(cpgs).notna().to_numpy()
            any_score |= has
            rows.append({"cpg_set": set_name, "source": src, "n_cpgs": len(cpgs),
                         "n_with_score": int(has.sum()), "coverage": float(has.mean())})
        rows.append({"cpg_set": set_name, "source": "any", "n_cpgs": len(cpgs),
                     "n_with_score": int(any_score.sum()), "coverage": float(any_score.mean())})
    coverage = pd.DataFrame(rows)
    coverage.to_csv(OUT / "coverage.csv", index=False)

    qrows = []
    for src in SOURCES:
        full = table.loc[table.source == src].set_index("cpg")
        for value in ("icc_raw", "icc", "icc_single"):
            qrows.append({"source": src, "value": value, "cpg_set": "whole_source", **describe(full[value])})
        for set_name in ("all_training", "gnn_final_s0", "gnn_final_union_s012", "gnn_final_k10k_s0"):
            if set_name in sets:
                qrows.append({"source": src, "value": "icc", "cpg_set": set_name,
                              **describe(scores[src].reindex(sets[set_name]))})
    quantiles = pd.DataFrame(qrows)
    quantiles.to_csv(OUT / "quantiles.csv", index=False)

    print("  computing per-CpG SD and age association on the training matrix", flush=True)
    stats = training_cpg_stats()
    is_scr = pd.Series(stats.index.isin(screened), index=stats.index)

    srows, crows, matched_first = [], [], {}
    for src, s in scores.items():
        scr, other = s[is_scr].dropna(), s[~is_scr].dropna()
        base = {"source": src, "n_screened_scored": len(scr), "median_icc_screened": float(scr.median())}
        srows.append({**base, "match_on": "none (all other CpGs)", "median_icc_comparison": float(other.median()),
                      "comparison_2.5pct": np.nan, "comparison_97.5pct": np.nan,
                      "mannwhitney_p": float(st.mannwhitneyu(scr, other).pvalue)})
        sd_source = table.loc[table.source == src].set_index("cpg")["sd_beta"].astype(np.float64).reindex(s.index)
        for cov_name, cov in (("sd_train", stats["sd_train"]), ("sd_within", stats["sd_within"]),
                              ("sd_source_study", sd_source)):
            if cov.notna().sum() == 0:
                continue  # Bose gives no SD
            meds, first = matched_draws(s, cov, screened)
            if cov_name == "sd_within":
                matched_first[src] = first
            srows.append({**base, "match_on": cov_name, "median_icc_comparison": float(np.median(meds)),
                          "comparison_2.5pct": float(np.quantile(meds, 0.025)),
                          "comparison_97.5pct": float(np.quantile(meds, 0.975)), "mannwhitney_p": np.nan})
        row = {"source": src}
        for col in stats.columns:
            row[f"spearman_icc_vs_{col}"] = float(st.spearmanr(s, stats[col], nan_policy="omit").statistic)
        for col in ("abs_r_age", "r_within_mean", "sign_agree"):
            row[f"partial_spearman_icc_vs_{col}_given_sd_within"] = partial_spearman(s, stats[col], stats["sd_within"])
        crows.append(row)
    screened_df = pd.DataFrame(srows)
    screened_df.to_csv(OUT / "screened_vs_all.csv", index=False)
    correlates = pd.DataFrame(crows)
    correlates.to_csv(OUT / "icc_correlates.csv", index=False)

    arows = []
    names = list(SOURCES)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            ok = scores[a].notna() & scores[b].notna()
            arows.append({"source_a": a, "source_b": b, "n_shared_training_cpgs": int(ok.sum()),
                          "spearman": float(st.spearmanr(scores[a][ok], scores[b][ok]).statistic),
                          "pearson": float(np.corrcoef(scores[a][ok], scores[b][ok])[0, 1])})
    agreement = pd.DataFrame(arows)
    agreement.to_csv(OUT / "agreement.csv", index=False)

    sources_table().to_csv(OUT / "sources.csv", index=False)
    make_figure(scores, stats, screened, matched_first, OUT / "fig_probe_reliability.png")

    def by_source(set_name):
        return coverage[coverage.cpg_set == set_name].set_index("source").coverage.round(4).to_dict()

    sv = screened_df.set_index(["source", "match_on"]).median_icc_comparison
    cor = correlates.set_index("source")
    summary = {
        "n_rows_table": int(len(table)),
        "n_cpgs_per_source": table.source.value_counts().sort_index().astype(int).to_dict(),
        "coverage_all_training": by_source("all_training"),
        "coverage_gnn_final_s0": by_source("gnn_final_s0"),
        "median_icc_all_training": {s: round(float(scores[s].median()), 4) for s in SOURCES},
        "median_icc_gnn_final_s0": {s: round(float(scores[s].reindex(screened).median()), 4) for s in SOURCES},
        "median_icc_matched_sd_within": {s: round(float(sv[(s, "sd_within")]), 4) for s in SOURCES},
        "spearman_icc_vs_sd_within": cor["spearman_icc_vs_sd_within"].round(3).to_dict(),
        "partial_spearman_icc_vs_sign_agree_given_sd_within":
            cor["partial_spearman_icc_vs_sign_agree_given_sd_within"].round(3).to_dict(),
        "agreement_spearman": {f"{r.source_a}~{r.source_b}": round(r.spearman, 3) for r in agreement.itertuples()},
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rebuild", action="store_true", help="re-parse the raw files even if the table exists")
    parser.add_argument("--table-only", action="store_true", help="build the parquet table, skip the report")
    args = parser.parse_args()
    t0 = time.time()
    if args.rebuild or not TABLE.exists():
        print("building", TABLE, flush=True)
        table = build_table()
    else:
        table = pd.read_parquet(TABLE)
    if not args.table_only:
        print(json.dumps(report(table), indent=2))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
