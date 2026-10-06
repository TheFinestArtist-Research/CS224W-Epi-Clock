"""Project-wide paths and constants.

All scripts import paths from here, so a teammate only has to change this file
if their folders differ. The layout is::

    Projects/
      Agent/   <- this repo (code, results, figures, reports)
      Data/    <- downloads and processed data (not in git)
"""

from pathlib import Path

AGENT_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = AGENT_DIR.parent
DATA_DIR = PROJECT_DIR / "Data"

RAW_DIR = DATA_DIR / "raw" / "computage_bench"
TRAIN_PARQUET_DIR = RAW_DIR / "data" / "train"
BENCH_PARQUET_DIR = RAW_DIR / "data" / "benchmark"
TRAIN_META = RAW_DIR / "computage_train_meta.tsv"
BENCH_META = RAW_DIR / "computage_bench_meta.tsv"

PROCESSED_DIR = DATA_DIR / "processed"
EXTERNAL_DIR = DATA_DIR / "external"

RESULTS_DIR = AGENT_DIR / "results"
FIGURES_DIR = AGENT_DIR / "figures"

# GEO platform IDs -> array generation (from the ComputAgeBench README).
PLATFORM_NAMES = {
    "GPL8490": "27K",
    "GPL13534": "450K",
    "GPL16304": "450K",
    "GPL21145": "EPIC",
    "GPL23976": "EPIC",
    "GPL29753": "EPICv2",
}
PLATFORM_ORDER = ["27K", "450K", "EPIC", "EPICv2"]

# Samples removed before any analysis, with the reason. Keep this list short
# and explicit so every exclusion is visible in one place.
EXCLUDED_SAMPLES = {
    # Age is 891.0 years in computage_train_meta.tsv (study GSE80417, ages 18-87
    # otherwise). Almost certainly a typo, and the true value cannot be recovered.
    "GSM2126406": "implausible age (891 years)",
}

# Hugging Face commit of ComputAgeBench that our files come from (main on 2026-10-06;
# last upstream change 2025-02-05). Pin it so re-downloads give the same data.
HF_REVISION = "3cf52681537b303a5b7e21df03a3ae0a94ed497e"

# Benchmark meta lists 6 samples (GSM3330597-GSM3330602) under two studies
# (GSE118468 with sex unknown, GSE118469 with sex M). load_meta keeps one row per
# sample: the row with known sex, else the first row.

# Cell-type labels are spelled differently across studies; map them to one form.
CELLTYPE_FIXES = {"CD4 +T cells": "CD4+ T cells"}
CELLTYPE_REPLACE = [("T-cells", "T cells"), ("B-cells", "B cells")]

# Studies that profile several cell types from the same donors. In these, a donor
# is identified by (study, age, sex), and the random protocol keeps a donor's
# samples in one fold (otherwise the same person, same age, is in train and test).
# Found by: >1 cell type in a study and (age, sex) repeated across cell types.
# Other repeated people (replicates, repeat visits, the same cohort in two GEO
# series, some twins) are found from the data by src/find_duplicates.py.
MULTI_CELLTYPE_DONOR_STUDIES = ("GSE110554", "GSE184269", "GSE59065")

# Horvath (2013) log-linear age transform: log scale below ADULT_AGE, linear above.
ADULT_AGE = 20.0

SEEDS = (0, 1, 2)
N_OUTER_FOLDS = 5
