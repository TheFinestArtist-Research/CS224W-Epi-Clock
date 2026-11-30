"""Synthetic checks for the P9 subset tables (no data needed)."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from subset_tables_zr import MIN_COHORTS, level_cells, pair_rows


def toy(n_cohorts: int, shift: float) -> pd.DataFrame:
    """Two seeds, one fold per cohort; the rewired arm errs by ``shift`` more than the real graph."""
    rows = []
    for seed in (0, 1):
        for c in range(n_cohorts):
            for s in range(3):
                for model, err in (("gat", 1.0 + c), ("gat_rewired", 1.0 + c + shift), ("enet", 2.0)):
                    rows.append({"SampleID": f"c{c}s{s}", "seed": seed, "fold": c % 5, "cohort": f"c{c}",
                                 "model": model, "age": 50.0, "pred": 50.0 + err})
    return pd.DataFrame(rows)


def test_difference_sign_and_scale():
    """d = MAE(reference) - MAE(model) on the cohort-mean scale; positive = model better."""
    rows = {(r["model"], r["reference"]): r for r in pair_rows(*level_cells(toy(6, 0.5)))}
    r = rows[("gat", "gat_rewired")]
    assert r["mean_diff"] == pytest.approx(0.5) and r["wins"] == 6 and r["ci_ok"]
    assert r["model_mae"] == pytest.approx(np.mean([1.0 + c for c in range(6)]))
    assert r["n_samples"] == 18 and r["n_seeds"] == 2


def test_few_cohorts_get_no_ci():
    """Levels with fewer than MIN_COHORTS cohorts report the mean but no CI."""
    rows = pair_rows(*level_cells(toy(MIN_COHORTS - 1, 0.5)))
    assert all(not r["ci_ok"] and "ci95_low" not in r for r in rows)


def test_split_cohort_is_refused():
    """A cohort scored by two outer folds in one seed is an error, not averaged over."""
    df = toy(6, 0.5)
    df.loc[(df.cohort == "c0") & (df.SampleID == "c0s0"), "fold"] = 4
    with pytest.raises(ValueError):
        level_cells(df)
