"""Fold and seed rules of scripts/ri_kaggle_loso_zr.py, with the trainer modules stubbed out."""
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


@pytest.fixture(scope="module")
def loso():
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
    spec2 = importlib.util.spec_from_file_location("ri_kaggle_loso_zr", ROOT / "scripts" / "ri_kaggle_loso_zr.py")
    mod = importlib.util.module_from_spec(spec2)
    try:
        spec2.loader.exec_module(mod)
    finally:
        for n, m in saved.items():
            if m is None:
                sys.modules.pop(n, None)
            else:
                sys.modules[n] = m
    return mod, rk


def test_one_study_per_fold_and_distinct_seeds(loso):
    """Each fold holds exactly one study; every (fold, rotation, replica) has its own seed."""
    mod, rk = loso
    rng = np.random.default_rng(0)
    datasets = np.repeat([f"GSE{i:03d}" for i in range(37)], rng.integers(20, 100, 37))
    fold_of = mod.study_folds(datasets)
    for f in range(37):
        assert len(set(datasets[fold_of == f])) == 1
        rows = rk.rotation_rows(datasets, fold_of, f, 0)
        assert not set(datasets[rows["te"]]) & set(datasets[rows["fit"]])
    seeds = [mod.seed_of("C2", f, r, i) for f in range(37) for r in range(5) for i in range(3)]
    assert len(seeds) == len(set(seeds)) == 555
