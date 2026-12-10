"""Row and seed rules of scripts/ri_cab_lso_zr.py (ComputAgeBench confirmation), on toy cohorts.

The trainer modules (CUDA, tabm) are replaced by empty stand-ins; only pure functions run.
"""
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


@pytest.fixture(scope="module")
def cab():
    """Import the runner with stand-ins for the heavy modules."""
    names = ("ri_continuous_zr", "ri18f_year_ple_zr", "ri18b_embeddings_zr", "ri_cpu_zr", "ri_kaggle_lso_zr")
    saved = {n: sys.modules.get(n) for n in names}
    for n in names[:4]:
        stub = types.ModuleType(n)
        stub.metrics = None
        sys.modules[n] = stub
    spec = importlib.util.spec_from_file_location("ri_kaggle_lso_zr", ROOT / "scripts" / "ri_kaggle_lso_zr.py")
    rk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rk)
    sys.modules["ri_kaggle_lso_zr"] = rk
    spec2 = importlib.util.spec_from_file_location("ri_cab_lso_zr", ROOT / "scripts" / "ri_cab_lso_zr.py")
    mod = importlib.util.module_from_spec(spec2)
    try:
        spec2.loader.exec_module(mod)
    finally:
        for n, m in saved.items():
            if m is None:
                sys.modules.pop(n, None)
            else:
                sys.modules[n] = m
    return mod


def toy(seed=0):
    """Toy cohorts with donors shared inside cohorts, and 10 LSO fold seeds of whole cohorts."""
    rng = np.random.default_rng(seed)
    sizes = rng.integers(20, 150, 44)
    cohorts = np.repeat([f"C{i:02d}" for i in range(44)], sizes)
    donors = np.array([f"{c}_{j // 2}" for c, j in zip(cohorts, range(len(cohorts)))])
    folds = pd.DataFrame({f"lso_s{s}": np.repeat(rng.permutation(np.arange(44) % 5), sizes) for s in range(10)})
    return folds, cohorts, donors


def test_rotations_partition_training_cohorts(cab):
    """Each outer-training row is validation exactly once over the 5 rotations; test rows never."""
    folds, cohorts, donors = toy()
    for u in (0, 7, 49):
        seed, fold = divmod(u, 5)
        tr = np.flatnonzero(folds[f"lso_s{seed}"].to_numpy() != fold)
        va = np.concatenate([cab.rotation_rows(folds, cohorts, donors, u, r)["va"] for r in range(5)])
        assert np.array_equal(np.sort(va), tr)


def test_seeds_distinct(cab):
    """Registered seeds are distinct within and between candidates."""
    s = [cab.seed_of(c, u, r, i) for c in cab.SEED_BASE for u in cab.UNITS for r in range(5) for i in range(3)]
    assert len(s) == len(set(s)) == 1500
    assert cab.unit_of(9, 4) == 49
