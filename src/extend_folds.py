"""Add outer-fold columns for more seeds to ``results/splits/outer_folds.csv``.

``baseline_elasticnet.py`` wrote the canonical folds for seeds 0-2. Runs with
more seeds (P1 in ``reports/plan/protocol_p1.md``: 10 seeds) need more columns.
This script rebuilds every existing column from the file's own ``cohort`` and
``donor`` columns with ``splits.make_folds``, stops if any of them differs (so
the old folds stay exactly as they were), and appends the new seeds. Rows and
the old columns are not changed.

Note: ``baseline_elasticnet.py`` no longer rewrites the file. It writes it only
when it is missing; otherwise it checks its own folds against the file (which may
have more seeds) and, if one of its seeds is missing, points to this script.

Run from ``Agent/``::

    C:\\venvs\\cs224w\\Scripts\\python.exe src/extend_folds.py --seeds 0 1 2 3 4 5 6 7 8 9
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from config import RESULTS_DIR
from splits import make_folds

N_FOLDS = 5
PROTOCOLS = ("random", "lso")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", nargs="+", type=int, required=True)
    args = ap.parse_args()
    path = RESULTS_DIR / "splits" / "outer_folds.csv"
    folds = pd.read_csv(path, index_col=0)
    cohorts, donors = folds["cohort"].to_numpy(), folds["donor"].to_numpy()

    for col in [c for c in folds.columns if c.startswith(PROTOCOLS)]:
        protocol, _, seed = col.rpartition("_s")
        again = make_folds(protocol, cohorts, donors, N_FOLDS, int(seed))
        if not np.array_equal(again, folds[col].to_numpy()):
            raise SystemExit(f"{col}: make_folds does not reproduce the saved column; not changing {path}")
    print("existing columns reproduced exactly:", [c for c in folds.columns if c.startswith(PROTOCOLS)])

    added = []
    for seed in args.seeds:
        for protocol in PROTOCOLS:
            col = f"{protocol}_s{seed}"
            if col not in folds:
                folds[col] = make_folds(protocol, cohorts, donors, N_FOLDS, seed)
                added.append(col)
    for col in added:  # same sanity check as baseline_elasticnet.py
        key = "cohort" if col.startswith("lso") else "donor"
        assert folds.groupby(key)[col].nunique().max() == 1, col
    if added:
        folds.to_csv(path)
    print("added:", added or "nothing")
    lso = [c for c in folds.columns if c.startswith("lso")]
    sizes = pd.DataFrame({c: folds[c].value_counts().sort_index() for c in lso})
    print("samples per LSO fold:\n", sizes.to_string())


if __name__ == "__main__":
    main()
