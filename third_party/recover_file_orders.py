"""Recover the study-file order that the authors' runs used.

Both codes read the 94 Kaggle study files with ``os.listdir``, split each file
80/20 (``train_test_split(test_size=0.2, random_state=42)``) and concatenate
the parts. The per-file split does not depend on the order, so the 756 test
samples are the same everywhere. The order does decide which training rows
fall into KFold fold 2 (``KFold(5, shuffle=True, random_state=42)`` over the
concatenated training rows), and so the validation rows and the rows used to
build the co-methylation graph.

``os.listdir`` order depends on the file system:

* Windows/NTFS (this machine): alphabetical.
* Spartan (Li et al.): recovered here exactly, because their released test
  prediction files (graphage-seq commit 7dd72fe, ``baselines/*_predictions.csv``)
  list the test sample IDs in their concatenation order.
* Kaggle (GraphAge notebook): only partly known. The notebook prints the first
  and last five test sample IDs (cell 86), which fixes the first and last study.

Outputs (results/third_party/file_orders/):
  per_file_split.csv        rows kept per study, train/test counts, first test ID
  windows_listdir.txt       order on this machine
  spartan_graphage_seq.txt  order used by Li et al. (one file name per line)
  kaggle_known.json         what the notebook output tells about the Kaggle order
  kaggle_like_<i>.txt       random orders that fit what is known about the Kaggle order

Run from the repo root:
    C:/venvs/cs224w/Scripts/python.exe third_party/recover_file_orders.py
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

AGENT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AGENT_DIR / "src"))
from config import EXTERNAL_DIR, RESULTS_DIR  # noqa: E402

ALL_ORGANS = EXTERNAL_DIR / "kaggle_all_organs4" / "all_organs"
CPG_LIST = EXTERNAL_DIR / "graphage_kaggle" / "graph-age" / "example_dependencies" / "multi_platform_cpgs.pkl"
SEQ_REPO = EXTERNAL_DIR / "code" / "graphage-seq"
SEQ_TEST_IDS = "7dd72fe:baselines/altumage_predictions.csv"
OUT_DIR = RESULTS_DIR / "third_party" / "file_orders"
META = ["age", "gender", "dataset", "tissue_type"]

# GraphAge notebook, cell 86 output: test_combined.gender (head and tail).
KAGGLE_FIRST_TEST = ["GSM1299708", "GSM1299748", "GSM1299717", "GSM1300377", "GSM1299799"]
KAGGLE_LAST_TEST = ["GSM1363624", "GSM1363630", "GSM1363639", "GSM1363638", "GSM1363618"]
N_KAGGLE_LIKE = 3  # random orders with the known first/last study (kaggle_like_<i>.txt)


def blood_rows(df: pd.DataFrame, cpgs: list[str]) -> pd.DataFrame:
    """Rows the authors keep: blood tissue, no missing value in the 20,318 CpGs or meta."""
    a = df[df.columns[df.columns.isin(cpgs)].tolist() + META]
    return a[a["tissue_type"].str.lower().str.contains("blood")].dropna()


def per_file_splits(files: list[str], cpgs: list[str]) -> dict[str, tuple[list, list]]:
    """Train and test sample IDs of each study file (empty files are skipped)."""
    out = {}
    for f in files:
        df = blood_rows(pd.read_pickle(ALL_ORGANS / f), cpgs)
        if len(df) <= 0:
            continue
        tr, te = train_test_split(df, test_size=0.2, random_state=42)
        out[f] = (list(tr.index), list(te.index))
    return out


def order_from_test_ids(test_ids: list[str], splits: dict) -> list[str]:
    """File order implied by a concatenated test-ID list; checks every block."""
    owner = {s: f for f, (_, te) in splits.items() for s in te}
    order = []
    for s in test_ids:
        if not order or order[-1] != owner[s]:
            order.append(owner[s])
    if len(order) != len(set(order)) or len(order) != len(splits):
        raise ValueError("test IDs are not grouped by study file")
    pos = 0
    for f in order:
        te = splits[f][1]
        if test_ids[pos:pos + len(te)] != te:
            raise ValueError(f"block for {f} does not match its test split")
        pos += len(te)
    return order


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # The CpG list pickle was scanned (pandas/numpy globals only) before loading.
    cpgs = np.array(pd.read_pickle(CPG_LIST)).tolist()
    all_pkls = [f for f in os.listdir(ALL_ORGANS) if f.endswith(".pkl")]
    splits = per_file_splits(all_pkls, cpgs)
    used = [f for f in all_pkls if f in splits]

    table = pd.DataFrame([{"file": f, "n_kept": len(tr) + len(te), "n_train": len(tr), "n_test": len(te),
                           "first_test_id": te[0]} for f, (tr, te) in splits.items()])
    table.to_csv(OUT_DIR / "per_file_split.csv", index=False)
    (OUT_DIR / "windows_listdir.txt").write_text("\n".join(all_pkls) + "\n")

    # Spartan order from Li et al.'s released test predictions (sample IDs in row order).
    text = subprocess.run(["git", "-C", str(SEQ_REPO), "show", SEQ_TEST_IDS],
                          check=True, capture_output=True).stdout.decode()
    seq_ids = list(pd.read_csv(io.StringIO(text), index_col=0).index)
    spartan_used = order_from_test_ids(seq_ids, splits)
    # Studies with no kept rows are skipped by the code, so their position does
    # not matter; put them at the end to get a full permutation of the folder.
    spartan = spartan_used + [f for f in all_pkls if f not in splits]
    (OUT_DIR / "spartan_graphage_seq.txt").write_text("\n".join(spartan) + "\n")

    # Kaggle: first and last study from the notebook's printed test IDs.
    first = [f for f, (_, te) in splits.items() if te[:5] == KAGGLE_FIRST_TEST]
    last = [f for f, (_, te) in splits.items() if te[-5:] == KAGGLE_LAST_TEST]
    kaggle = {"first_study_file": first, "last_study_file": last,
              "evidence": "GraphAge notebook cell 86 output (test_combined.gender head/tail)",
              "middle_order": "unknown (Kaggle input mounts list files in hash order)",
              "n_studies_used": len(used), "n_samples": int(table.n_kept.sum()),
              "n_train": int(table.n_train.sum()), "n_test": int(table.n_test.sum())}
    (OUT_DIR / "kaggle_known.json").write_text(json.dumps(kaggle, indent=2))

    # Orders that agree with everything known about the Kaggle run (first and last
    # study fixed, the rest shuffled). Used to see how much the unknown order matters.
    rng = np.random.default_rng(0)
    middle = [f for f in used if f not in first + last]
    for seed in range(N_KAGGLE_LIKE):
        perm = list(rng.permutation(middle))
        order = first + perm + last + [f for f in all_pkls if f not in splits]
        (OUT_DIR / f"kaggle_like_{seed}.txt").write_text("\n".join(order) + "\n")

    print(f"{len(used)} studies used, {table.n_kept.sum()} samples "
          f"({table.n_train.sum()} train, {table.n_test.sum()} test)")
    print("Spartan order (Li et al.):", spartan_used[:3], "...", spartan_used[-2:])
    print("Kaggle (GraphAge): first", first, "last", last)


if __name__ == "__main__":
    main()
