"""Summarize existing cell estimates and study metadata without ages or model fitting.

Run from the project root. Shared inputs are read through config paths; output
files are created exclusively beside this script. No raw beta matrix, benchmark
data, prediction file or restricted result directory is read.
"""

from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT / "src"))
from config import PROCESSED_DIR  # noqa: E402

OUT = Path(__file__).resolve().parent
META_PATH = PROCESSED_DIR / "train_common_samples.tsv"
CELL_PATH = PROCESSED_DIR / "cell_composition_train.parquet"
CELL_TYPES = ["neutrophil", "nk_cell", "b_cell", "cd4_t_cell", "cd8_t_cell", "monocyte"]
META_COLUMNS = ["SampleID", "DatasetID", "Platform", "Tissue", "CellType", "Gender"]

meta = pd.read_csv(META_PATH, sep="\t", usecols=META_COLUMNS).set_index("SampleID")
cells = pd.read_parquet(CELL_PATH)
assert meta.index.is_unique and cells.index.is_unique
assert set(meta.index) == set(cells.index)
cells = cells.reindex(meta.index)

summary = {
    "scope": "Feature availability and estimate-quality inventory only; no ages, predictions or fitting.",
    "samples": len(meta),
    "studies": int(meta.DatasetID.nunique()),
    "tissue_counts": meta.Tissue.value_counts().to_dict(),
    "platform_counts": meta.Platform.value_counts().to_dict(),
    "cell_label_counts": meta.CellType.value_counts().to_dict(),
    "gender_counts": meta.Gender.value_counts(dropna=False).to_dict(),
    "references": {},
    "input_sha256": {
        str(path.relative_to(PROCESSED_DIR)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (META_PATH, CELL_PATH)
    },
    "caveats": [
        "Fractions are estimates from methylation, not measured blood counts.",
        "The existing quality flag and reference choice are historical project choices, not newly fitted inside each proposed split.",
        "Distribution and reference-fit diagnostics can reflect biology as well as technical variation.",
        "No study or sample is excluded by this inventory.",
    ],
}
for reference in ("reinius", "salas"):
    fractions = cells[[f"{reference}__{name}" for name in CELL_TYPES]].to_numpy(float)
    finite = np.isfinite(fractions).all(axis=1)
    summary["references"][reference] = {
        "complete_fraction_rows": int(finite.sum()),
        "max_abs_fraction_sum_minus_one": float(np.max(np.abs(fractions[finite].sum(axis=1) - 1))),
        "existing_quality_pass_rows": int(cells[f"{reference}__ok"].astype(bool).sum()),
        "marker_cpg_count_min": int(cells[f"{reference}__n_cpgs"].min()),
        "marker_cpg_count_max": int(cells[f"{reference}__n_cpgs"].max()),
    }

joined = meta.join(cells)
study = joined.groupby("DatasetID", sort=True).agg(
    samples=("Platform", "size"),
    platform=("Platform", "first"),
    quality_pass_fraction=("reinius__ok", "mean"),
    median_raw_sum=("reinius__raw_sum", "median"),
    median_rmse=("reinius__rmse", "median"),
    median_intercept_fit_offset=("reinius__intercept_fit_offset", "median"),
    median_neutrophil=("reinius__neutrophil", "median"),
    median_neutrophil_marker_contrast=("reinius__neutrophil_marker_contrast", "median"),
    median_sample_beta=("sample__median_beta", "median"),
    median_high_beta_fraction=("sample__frac_beta_gt_0.8", "median"),
)
with (OUT / "metadata_inventory.json").open("x") as stream:
    json.dump(summary, stream, indent=2)
    stream.write("\n")
with (OUT / "study_context_inventory.csv").open("x") as stream:
    study.to_csv(stream)
print(json.dumps({"samples": summary["samples"], "studies": summary["studies"],
                  "references": summary["references"],
                  "GSE147740": study.loc["GSE147740"].to_dict()}))
