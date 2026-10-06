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

# Horvath (2013) log-linear age transform: log scale below ADULT_AGE, linear above.
ADULT_AGE = 20.0

SEEDS = (0, 1, 2)
N_OUTER_FOLDS = 5
