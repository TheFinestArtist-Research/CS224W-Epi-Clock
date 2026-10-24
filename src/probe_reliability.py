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

ICC is cohort dependent. It is between-person variance over total variance,
so a probe that varies little between the people of one cohort gets a low ICC
there even if its technical noise is small. Sugden's E-Risk cohort is all age
18, so age-associated CpGs have little between-person variance and lower ICCs
than they would in an age-diverse cohort. ``error_sd`` (Sugden and Zhang only)
removes most of this dependence: error_sd = sd_beta * sqrt(1 - icc_single) is
the SD of the technical error of one measurement, on the beta scale, in the
source cohort. Bose gives no SD, so its error_sd is NaN.

Why Sugden is the default source: it scores 100% of our 180,335 training
CpGs and of every age-screened model set, and it measures 450K-vs-EPIC
disagreement, the cross-platform noise that our mixed 450K/EPIC training data
and leave-study-out folds face. Zhang (EPIC vs EPIC) scores 92.7% of the
training CpGs (94.0% of the screened sets of seeds 0 and 1, 93.6% for seed 2);
Bose (450K vs 450K) also scores 100% of them, but it uses raw GenomeStudio
betas and flags QC failures (``drop_qc_fail``).

What the report found (results/probe_reliability/summary.json): age-screened
CpGs are more reliable than all CpGs, and mostly because they are more
variable (the SD-matched comparison closes most of the gap). ICC correlates
with the cross-study sign agreement of a CpG's age effect, but after also
controlling for the strength of the age effect the link is weak (partial
Spearman about 0.02-0.20), inside the 2,000 screened CpGs it is absent (signs
differ between sources), and in the 10,000-CpG screened set it is at most 0.18.
So probe reliability is not a strong lever for leave-study-out
transfer among the CpGs our models already use.

Leakage: the ICCs come from cohorts outside ComputAgeBench (GSE105018, ADNI and
ARIC are not in our meta tables) and use no ages, so using them as fixed probe
features cannot leak labels. The descriptive per-CpG SD and age correlation in
the report use all training samples; they are only for the report, never for
choosing features or hyperparameters.

Downloads are pinned (OSF file version, GitHub commit) in
``download_external.FILES``. ``build_table`` warns when a file's SHA-256
differs from ``manifest.json``; for Bose, whose Europe PMC zip is generated on
request, it checks the inner ICC_values.csv instead (22,694,963 bytes, 485,577
rows). XML inside the .xlsx files is parsed with defusedxml, and zip members
are size-checked before they are read.

Outputs
  ../Data/processed/probe_reliability.parquet   long table, one row per (source, cpg):
      cpg, source, icc_raw (as published), icc (clipped to [0, 1]),
      icc_single (single-measure scale, clipped), mean_beta, sd_beta (from the
      source study), error_sd (sd_beta * sqrt(1 - icc_single); NaN for Bose),
      qc_fail (Bose only)
  results/probe_reliability/sources.csv          every source considered, with status
  results/probe_reliability/coverage.csv         share of each CpG set with a score
  results/probe_reliability/quantiles.csv        ICC distribution per source and CpG set
  results/probe_reliability/screened_vs_all.csv  age-screened CpGs vs all and SD-matched CpGs
  results/probe_reliability/icc_correlates.csv   ICC vs SD and age association in our training data
                                                 (all CpGs and the screened set; partial correlations)
  results/probe_reliability/agreement.csv        Spearman correlation between sources
  results/probe_reliability/summary.json, fig_probe_reliability.png

Run from the repo root (about 2 minutes with ``--rebuild``, which re-parses the raw files:
parsing the two .xlsx files takes ~75 s; the report alone reads the training matrix once
in column blocks and takes under a minute)::

    C:\\venvs\\cs224w\\Scripts\\python.exe src/download_external.py
    C:\\venvs\\cs224w\\Scripts\\python.exe src/probe_reliability.py
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import time
import warnings
import zipfile
from pathlib import Path
from typing import Sequence
from xml.etree.ElementTree import Element  # type hints only; all parsing goes through defusedxml

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from defusedxml import ElementTree as ET  # downloaded .xlsx files are untrusted XML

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
        "url": "https://osf.io/download/8yvdu/?revision=4 (OSF project https://osf.io/83ucs/, file version 4)",
        "license": "CC BY 4.0 (article Data S1; the OSF copy has the same values, checked 2026-10-10)",
        "arrays": "450K vs EPIC (cross-platform)",
        "design": "350 E-Risk blood samples (age 18), each measured on 450K and on EPIC",
        "icc_model": "ICC(2,k=2): two-way random, absolute agreement, mean of 2 measures",
    },
    "zhang": {
        "file": "ADNI_ICC_annotation.xlsx",
        "k": 1,
        "citation": "Zhang et al. 2024, Epigenetics 19(1):2333660, doi:10.1080/15592294.2024.2333660",
        "url": ("https://github.com/TransBioInfoLab/DNAm-reliability/raw/d4d8f1ce17ca155a90571282b15831ad0f1cf8cf/"
                "results/ADNI_ICC_annotation.xlsx (commit of 2024-02-03)"),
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
MAX_MEMBER_BYTES = 200 * 2 ** 20     # zip members read fully into memory (nested zips, csv, small xml)
MAX_STREAM_BYTES = 2 * 2 ** 30       # zip members parsed as a stream (the .xlsx sheets are 212-288 MB)
# Bose: the Europe PMC zip is built on request (its hash can change), so check the inner table instead.
BOSE_CSV = {"name": "ICC_values.csv", "bytes": 22_694_963, "rows": 485_577}


# ---------------------------------------------------------------------------
# Minimal .xlsx reader (zipfile + defusedxml; no spreadsheet library needed)
# ---------------------------------------------------------------------------

def _member_info(z: zipfile.ZipFile, name: str, limit: int) -> zipfile.ZipInfo:
    """ZipInfo of ``name``, refusing members whose uncompressed size is above ``limit`` bytes."""
    info = z.getinfo(name)
    if info.file_size > limit:
        raise ValueError(f"{name} in {z.filename}: {info.file_size:,} bytes uncompressed is over the "
                         f"{limit:,}-byte limit; refusing to read it")
    return info


def _read_member(z: zipfile.ZipFile, name: str, limit: int | None = None) -> bytes:
    """Whole member as bytes, after checking its declared uncompressed size (default MAX_MEMBER_BYTES)."""
    return z.read(_member_info(z, name, MAX_MEMBER_BYTES if limit is None else limit))


def _open_member(z: zipfile.ZipFile, name: str, limit: int | None = None):
    """Member opened for streaming, after checking its declared uncompressed size (default MAX_STREAM_BYTES)."""
    return z.open(_member_info(z, name, MAX_STREAM_BYTES if limit is None else limit))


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
    wb = ET.fromstring(_read_member(z, "xl/workbook.xml"))
    rid = next(wb.iter(NS + "sheet")).get(REL + "id")
    rels = ET.fromstring(_read_member(z, "xl/_rels/workbook.xml.rels"))
    target = next(r.get("Target") for r in rels if r.get("Id") == rid)
    return target.lstrip("/") if target.startswith("/") else "xl/" + target


def _shared_strings(z: zipfile.ZipFile) -> list[str]:
    """All shared strings, in order (rich-text runs joined; phonetic hints skipped)."""
    if "xl/sharedStrings.xml" not in z.namelist():
        return []
    out = []
    with _open_member(z, "xl/sharedStrings.xml") as f:
        for _, el in ET.iterparse(f):
            if el.tag == NS + "si":
                parts = [el.find(NS + "t")] + [r.find(NS + "t") for r in el.findall(NS + "r")]
                out.append("".join(t.text or "" for t in parts if t is not None))
                el.clear()
    return out


def _cell_value(c: Element, strings: list[str]) -> str | None:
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
        with _open_member(z, _first_sheet_path(z)) as f:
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


def _find_csv(z: zipfile.ZipFile, name: str, depth: int = 1) -> bytes:
    """Bytes of ``name`` from a zip, looking up to ``depth`` levels into zips inside it.

    Every member is size-checked (MAX_MEMBER_BYTES) before it is read into memory.
    """
    for member in z.namelist():
        if member.rsplit("/", 1)[-1] == name:
            return _read_member(z, member)
    if depth > 0:
        for member in z.namelist():
            if member.lower().endswith(".zip"):
                with zipfile.ZipFile(io.BytesIO(_read_member(z, member))) as inner:
                    try:
                        return _find_csv(inner, name, depth - 1)
                    except FileNotFoundError:
                        pass
    raise FileNotFoundError(f"{name} not found in {z.filename}")


def bose_csv_bytes(path: Path) -> bytes:
    """Raw bytes of Bose et al.'s ICC_values.csv from the Europe PMC zip (a zip inside a zip)."""
    with zipfile.ZipFile(path) as z:
        return _find_csv(z, BOSE_CSV["name"])


def parse_bose(path: Path) -> pd.DataFrame:
    """Bose et al. 2014 Additional file 2 (ICC_values.csv, possibly inside a zip of zips)."""
    raw = pd.read_csv(io.BytesIO(bose_csv_bytes(path)))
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


def error_sd(sd_beta, icc_single) -> np.ndarray:
    """SD of the technical error of one measurement: sd_beta * sqrt(1 - icc_single).

    With ICC = var_between / (var_between + var_error) and sd_beta^2 the total
    variance in the source cohort, var_error = sd_beta^2 (1 - ICC). Unlike the
    ICC, this does not drop just because the cohort varies little at a CpG.
    """
    sd = np.asarray(sd_beta, dtype=np.float64)
    icc = np.clip(np.asarray(icc_single, dtype=np.float64), 0, 1)
    return sd * np.sqrt(1 - icc)


def tidy(df: pd.DataFrame, source: str) -> pd.DataFrame:
    """Add source, clipped ICC, single-measure ICC, and error SD; keep one row per CpG.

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
    df["error_sd"] = error_sd(df["sd_beta"], df["icc_single"])  # NaN when the source has no SD (Bose)
    if "qc_fail" not in df:
        df["qc_fail"] = pd.NA
    df["qc_fail"] = df["qc_fail"].astype("boolean")
    cols = ["cpg", "source", "icc_raw", "icc", "icc_single", "mean_beta", "sd_beta", "error_sd", "qc_fail"]
    out = df[cols].reset_index(drop=True)
    for c in cols[2:8]:
        out[c] = out[c].astype(np.float32)
    return out


def sha256_file(path: Path) -> str:
    """SHA-256 of a file, read in 1 MB chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def verify_download(source: str, path: Path, manifest: dict) -> list[str]:
    """Check a raw file against what we downloaded and analyzed; warn and return the problems found.

    Sugden and Zhang: the SHA-256 must match ``manifest.json`` (written by
    download_external.py). Bose: the Europe PMC zip is generated on request, so
    the inner ICC_values.csv must have the expected size and row count instead.
    """
    problems = []
    if source == "bose":
        data = bose_csv_bytes(path)
        rows = data.count(b"\n") - 1  # minus the header line
        if len(data) != BOSE_CSV["bytes"] or rows != BOSE_CSV["rows"]:
            problems.append(f"bose: {BOSE_CSV['name']} has {len(data):,} bytes and {rows:,} rows; expected "
                            f"{BOSE_CSV['bytes']:,} bytes and {BOSE_CSV['rows']:,} rows")
    else:
        entry = manifest.get(path.name)
        if entry is None:
            problems.append(f"{source}: {path.name} is not in manifest.json, so its SHA-256 cannot be checked")
        elif sha256_file(path) != entry["sha256"]:
            problems.append(f"{source}: SHA-256 of {path.name} differs from manifest.json "
                            f"({entry['sha256'][:12]}...); the file changed since it was downloaded")
    for msg in problems:
        warnings.warn(msg, stacklevel=2)
    return problems


def build_table(raw_dir: Path = RAW, out_path: Path = TABLE) -> pd.DataFrame:
    """Check every raw file (verify_download), parse it, and write the long parquet table."""
    manifest_path = raw_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    parts = []
    for source, parse in PARSERS.items():
        t0 = time.time()
        path = raw_dir / SOURCES[source]["file"]
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing; run src/download_external.py")
        verify_download(source, path, manifest)
        part = tidy(parse(path), source)
        print(f"  parsed {source}: {len(part):,} CpGs ({time.time() - t0:.0f}s)", flush=True)
        parts.append(part)
    table = pd.concat(parts, ignore_index=True)
    table["source"] = table["source"].astype("category")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")  # replace in one step: readers never see half a file
    table.to_parquet(tmp, index=False, compression="zstd")
    tmp.replace(out_path)
    return table


# ---------------------------------------------------------------------------
# Loader used by models and analyses
# ---------------------------------------------------------------------------

VALUES = ("icc", "icc_raw", "icc_single", "error_sd")


def load_probe_reliability(cpgs: Sequence[str] | None = None, source: str = "sugden",
                           value: str = "icc", path: Path = TABLE, drop_qc_fail: bool = False) -> pd.Series:
    """Per-CpG reliability as a Series indexed by CpG (NaN where the source has no score).

    Args:
        cpgs: CpG names to return, in this order. None = our 180,335 training CpGs
            (``train_common_cpgs.txt``).
        source: 'sugden' (450K vs EPIC; the default, see the module docstring),
            'zhang' (EPIC vs EPIC), or 'bose' (450K vs 450K).
        value: 'icc' (published ICC clipped to [0, 1]), 'icc_raw' (as published,
            can be negative for Sugden), 'icc_single' (single-measure scale,
            clipped), or 'error_sd' (technical error SD on the beta scale,
            sd_beta * sqrt(1 - icc_single); less cohort dependent than the ICC;
            all NaN for Bose, which publishes no SD). Higher ICC = more reliable;
            higher error_sd = less reliable.
        drop_qc_fail: Bose only. True sets CpGs that failed Bose et al.'s QC to NaN.
    """
    if source not in SOURCES:
        raise ValueError(f"unknown source {source!r}; choose from {sorted(SOURCES)}")
    if value not in VALUES:
        raise ValueError(f"unknown value {value!r}; choose from {VALUES}")
    if drop_qc_fail and source != "bose":
        raise ValueError("drop_qc_fail needs source='bose' (only Bose et al. flag QC failures)")
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} is missing; run src/probe_reliability.py")
    stored = set(pq.read_schema(path).names)
    filters = [("source", "==", source)]
    if value in stored:
        t = pd.read_parquet(path, columns=["cpg", "source", value, "qc_fail"], filters=filters)
    elif value == "error_sd":  # a table built before error_sd existed: compute it here
        t = pd.read_parquet(path, columns=["cpg", "source", "sd_beta", "icc_single", "qc_fail"], filters=filters)
        t["error_sd"] = error_sd(t["sd_beta"], t["icc_single"])
    else:
        raise ValueError(f"{path} has no column {value!r}; rebuild it with --rebuild")
    if drop_qc_fail:
        t.loc[t["qc_fail"].fillna(False).astype(bool).to_numpy(), value] = np.nan
    scores = t.set_index("cpg")[value].astype(np.float64)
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
    from train_gnn import load_bundle  # only needed here (imports torch)

    sets = {}
    for tag in ("gnn_final", "gnn_final_k10k"):
        for seed in (0, 1, 2):
            path = RESULTS_DIR / tag / f"models_s{seed}.pt"
            if path.exists():  # tracked in git: load_bundle uses weights_only=True, so the file cannot run code
                sets[f"{tag}_s{seed}"] = list(load_bundle(path)["cpgs"])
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


def partial_spearman(a: pd.Series, b: pd.Series, z: pd.Series | pd.DataFrame | Sequence[pd.Series]) -> float:
    """Spearman correlation of a and b after removing a linear effect of the ranks of the covariate(s) z.

    ``z`` is one Series, a DataFrame, or a list of Series (aligned on the index).
    Rows with a NaN in any input are dropped, every column is ranked, a and b
    are regressed on all covariate ranks (least squares with an intercept), and
    the residuals are correlated. Only a linear effect of the covariate ranks is
    removed; a nonlinear dependence on the covariates can remain and inflate the
    result, so a small partial correlation is the more trustworthy direction.
    """
    if isinstance(z, pd.Series):
        zs = [z]
    elif isinstance(z, pd.DataFrame):
        zs = [z[c] for c in z.columns]
    else:
        zs = list(z)
    cols = [a.rename("_a"), b.rename("_b")] + [s.rename(f"_z{i}") for i, s in enumerate(zs)]
    df = pd.concat(cols, axis=1).dropna().rank()
    Z = df.iloc[:, 2:].to_numpy()
    Z = Z - Z.mean(axis=0)

    def resid(v: np.ndarray) -> np.ndarray:
        v = v - v.mean()
        coef = np.linalg.lstsq(Z, v, rcond=None)[0]
        return v - Z @ coef

    ra, rb = resid(df["_a"].to_numpy()), resid(df["_b"].to_numpy())
    return float(ra @ rb / np.sqrt((ra @ ra) * (rb @ rb)))


# (target, covariates): partial Spearman of ICC with the target at equal covariates.
# sd_within alone was the original control; adding an age-effect strength measure (abs_r_age, the pooled
# |r| with age, or abs_r_within_mean, the mean per-study r in absolute value) asks whether ICC still predicts
# cross-study agreement once stronger age effects (which agree more often by construction) are accounted for.
PARTIALS = [
    ("abs_r_age", ("sd_within",)),
    ("r_within_mean", ("sd_within",)),
    ("sign_agree", ("sd_within",)),
    ("sign_agree", ("sd_within", "abs_r_age")),
    ("sign_agree", ("sd_within", "abs_r_within_mean")),
    ("abs_r_age", ("sd_within", "abs_r_within_mean")),
]


def partial_name(target: str, covs: Sequence[str]) -> str:
    """Column name of one PARTIALS entry, e.g. partial_spearman_icc_vs_sign_agree_given_sd_within+abs_r_age."""
    return f"partial_spearman_icc_vs_{target}_given_{'+'.join(covs)}"


def icc_correlates(scores: dict[str, pd.Series], stats: pd.DataFrame, sets: dict[str, Sequence[str]]) -> pd.DataFrame:
    """Spearman and partial Spearman correlations of each source's ICC with the training-data CpG stats.

    One row per (source, CpG set). The sets are all training CpGs and the
    age-screened sets of the final models, so the table shows whether a link
    that holds over all CpGs also holds among the CpGs the models use.
    """
    from scipy import stats as st

    stats = stats.assign(abs_r_within_mean=stats["r_within_mean"].abs())
    rows = []
    for set_name, cpgs in sets.items():
        sub = stats.loc[stats.index.intersection(pd.Index(cpgs))]
        for src, sc in scores.items():
            icc = sc.reindex(sub.index)
            row = {"source": src, "cpg_set": set_name, "n_scored": int(icc.notna().sum())}
            for col in sub.columns:
                row[f"spearman_icc_vs_{col}"] = float(st.spearmanr(icc, sub[col], nan_policy="omit").statistic)
            for target, covs in PARTIALS:
                row[partial_name(target, covs)] = partial_spearman(icc, sub[target], [sub[c] for c in covs])
            rows.append(row)
    return pd.DataFrame(rows)


def expected_given(stats: pd.DataFrame, target: str, covs: Sequence[str], n_bins: int = 20) -> pd.Series:
    """Per CpG: the mean of ``target`` among CpGs in the same quantile bin of every covariate.

    This is what ``target`` would be if only the covariates mattered (a binned,
    model-free regression); NaN where a covariate is NaN.
    """
    keys = [pd.qcut(stats[c].rank(method="first"), n_bins, labels=False) for c in covs]
    return stats[target].groupby(keys).transform("mean")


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

    ax = axes[1, 1]  # e: sign agreement by ICC decile, observed vs expected from SD and age-effect strength
    dec = pd.Series(pd.qcut(s.rank(method="first"), 10, labels=False) + 1, index=s.index)
    expected = expected_given(stats, "sign_agree", ("sd_within", "abs_r_age"))
    ax.plot(stats["sign_agree"].groupby(dec).mean(), color=ps.BLUE, marker="o", ms=4, label="Observed")
    ax.plot(expected.groupby(dec).mean(), color=ps.AQUA, ls="--", marker="o", ms=4,
            label="Expected from SD and |r| with age alone")
    ax.set(xticks=range(1, 11), ylim=(0.4, 1.0), xlabel="ICC decile (Sugden; 1 = least reliable)",
           ylabel="Mean share of studies", title="Age-effect sign agreement tracks effect strength")
    ax.text(0.03, 0.97, "share of training studies whose age correlation\nhas the pooled sign (all training CpGs)",
            transform=ax.transAxes, va="top", fontsize=8, color=ps.INK_2)
    ax.legend(loc="lower right")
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
        if "error_sd" in full and full["error_sd"].notna().any():  # Bose has no SD, so no error_sd
            qrows.append({"source": src, "value": "error_sd", "cpg_set": "whole_source",
                          **describe(full["error_sd"].astype(np.float64))})
        for set_name in ("all_training", "gnn_final_s0", "gnn_final_union_s012", "gnn_final_k10k_s0"):
            if set_name in sets:
                qrows.append({"source": src, "value": "icc", "cpg_set": set_name,
                              **describe(scores[src].reindex(sets[set_name]))})
    quantiles = pd.DataFrame(qrows)
    quantiles.to_csv(OUT / "quantiles.csv", index=False)

    print("  computing per-CpG SD and age association on the training matrix", flush=True)
    stats = training_cpg_stats()
    is_scr = pd.Series(stats.index.isin(screened), index=stats.index)

    srows, matched_first = [], {}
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
    screened_df = pd.DataFrame(srows)
    screened_df.to_csv(OUT / "screened_vs_all.csv", index=False)
    corr_sets = {k: sets[k] for k in ("all_training", "gnn_final_s0", "gnn_final_k10k_s0") if k in sets}
    correlates = icc_correlates(scores, stats, corr_sets)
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
    cor = correlates[correlates.cpg_set == "all_training"].set_index("source")
    cor_scr = correlates[correlates.cpg_set == "gnn_final_s0"].set_index("source")
    cor_k10 = correlates[correlates.cpg_set == "gnn_final_k10k_s0"].set_index("source")
    p_sd = partial_name("sign_agree", ("sd_within",))
    p_abs = partial_name("sign_agree", ("sd_within", "abs_r_age"))
    p_within = partial_name("sign_agree", ("sd_within", "abs_r_within_mean"))
    strength = pd.concat([cor[p_abs], cor[p_within]])
    seeds = [k for k in sets if k.startswith("gnn_final_s") and k[-1].isdigit()]
    cov_seed = {k: by_source(k) for k in seeds}
    zh = {k: v["zhang"] for k, v in cov_seed.items()}
    full_cov = [src for src in SOURCES if all(v[src] == 1.0 for v in cov_seed.values())]
    zh_groups = {}
    for k, v in zh.items():
        zh_groups.setdefault(round(100 * v, 1), []).append(k.rsplit("_", 1)[-1])
    coverage_note = (f"{' and '.join(s.capitalize() for s in full_cov)} score 100% of the screened CpGs for all seeds "
                     f"({', '.join(k.rsplit('_', 1)[-1] for k in seeds)}); Zhang scores "
                     + " and ".join(f"{pct:.1f}% ({', '.join(ss)})" for pct, ss in sorted(zh_groups.items(),
                                                                                      reverse=True))
                     + f", and {100 * by_source('all_training')['zhang']:.1f}% of all training CpGs.")
    conclusion = (
        "ICC correlates with the cross-study sign agreement of a CpG's age effect (Spearman "
        f"{cor['spearman_icc_vs_sign_agree'].min():.2f}-{cor['spearman_icc_vs_sign_agree'].max():.2f}; at equal "
        f"within-study SD {cor[p_sd].min():.2f}-{cor[p_sd].max():.2f}). After also controlling for age-effect "
        f"strength the ICC-to-cross-study-agreement link is weak (partial Spearman {strength.min():.2f}-"
        f"{strength.max():.2f}) and absent inside the {len(screened):,} screened CpGs of gnn_final_s0 (raw "
        f"Spearman {cor_scr['spearman_icc_vs_sign_agree'].min():.2f} to "
        f"{cor_scr['spearman_icc_vs_sign_agree'].max():.2f}; partial "
        f"{pd.concat([cor_scr[p_abs], cor_scr[p_within]]).min():.2f} to "
        f"{pd.concat([cor_scr[p_abs], cor_scr[p_within]]).max():.2f}, with signs that differ between sources)"
        + (f"; in the 10,000 screened CpGs of gnn_final_k10k_s0 the partials are "
           f"{pd.concat([cor_k10[p_abs], cor_k10[p_within]]).min():.2f} to "
           f"{pd.concat([cor_k10[p_abs], cor_k10[p_within]]).max():.2f}" if len(cor_k10) else "")
        + ". So there is no consistent evidence that the more reliable of the screened CpGs transfer better across "
        "studies, and the earlier claim that this matters for leave-study-out is withdrawn.")
    err_sd = {src: load_probe_reliability(train_cpgs, src, value="error_sd") for src in ("sugden", "zhang")}
    summary = {
        "conclusion": conclusion,
        "cohort_note": ("ICC is cohort dependent: Sugden's E-Risk cohort is all age 18, so age-associated CpGs vary "
                        "little between its people and get lower ICCs there than in an age-diverse cohort. "
                        "error_sd = sd_beta * sqrt(1 - icc_single) (Sugden, Zhang) measures technical noise on the "
                        "beta scale and depends less on the cohort."),
        "default_source_note": ("Sugden stays the default: it scores 100% of the training CpGs and of every screened "
                                "set, and it measures 450K-vs-EPIC noise, which our mixed-platform training data and "
                                "leave-study-out folds face."),
        "coverage_note": coverage_note,
        "n_rows_table": int(len(table)),
        "n_cpgs_per_source": table.source.value_counts().sort_index().astype(int).to_dict(),
        "coverage_all_training": by_source("all_training"),
        "coverage_gnn_final_by_seed": cov_seed,
        "median_icc_all_training": {s: round(float(scores[s].median()), 4) for s in SOURCES},
        "median_icc_gnn_final_s0": {s: round(float(scores[s].reindex(screened).median()), 4) for s in SOURCES},
        "median_icc_matched_sd_within": {s: round(float(sv[(s, "sd_within")]), 4) for s in SOURCES},
        "median_error_sd_all_training": {s: round(float(v.median()), 4) for s, v in err_sd.items()},
        "median_error_sd_gnn_final_s0": {s: round(float(v.reindex(screened).median()), 4) for s, v in err_sd.items()},
        "spearman_icc_vs_sd_within": cor["spearman_icc_vs_sd_within"].round(3).to_dict(),
        "spearman_icc_vs_sign_agree": cor["spearman_icc_vs_sign_agree"].round(3).to_dict(),
        p_sd: cor[p_sd].round(3).to_dict(),
        p_abs: cor[p_abs].round(3).to_dict(),
        p_within: cor[p_within].round(3).to_dict(),
        "screened_gnn_final_s0": {
            "spearman_icc_vs_sign_agree": cor_scr["spearman_icc_vs_sign_agree"].round(3).to_dict(),
            p_sd: cor_scr[p_sd].round(3).to_dict(),
            p_abs: cor_scr[p_abs].round(3).to_dict(),
            p_within: cor_scr[p_within].round(3).to_dict()},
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
