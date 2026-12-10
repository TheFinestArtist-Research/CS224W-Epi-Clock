"""Row and seed rules of scripts/ri_kaggle_lso_zr.py (RI Kaggle comparison), on toy studies.

The heavy RI trainer modules (CUDA, tabm) are replaced by empty stand-ins, so only the pure
functions are tested: the rotation rows, the registered seeds and the configurations.
"""
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


@pytest.fixture(scope="module")
def rk():
    """Import the runner with stand-ins for the trainer modules it imports."""
    saved = {}
    for name in ("ri_continuous_zr", "ri18f_year_ple_zr", "ri18b_embeddings_zr", "ri_cpu_zr"):
        saved[name] = sys.modules.get(name)
        stub = types.ModuleType(name)
        stub.metrics = None
        sys.modules[name] = stub
    spec = importlib.util.spec_from_file_location("ri_kaggle_lso_zr", ROOT / "scripts" / "ri_kaggle_lso_zr.py")
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    finally:
        for name, m in saved.items():
            if m is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = m
    return mod


def toy(n_studies=30, seed=0):
    """Toy study labels with uneven sizes and 5 outer folds of whole studies."""
    rng = np.random.default_rng(seed)
    sizes = rng.integers(20, 120, n_studies)
    datasets = np.repeat([f"GSE{i:03d}" for i in range(n_studies)], sizes)
    study_fold = rng.permutation(np.arange(n_studies) % 5)
    fold_of = np.repeat(study_fold, sizes)
    return datasets, fold_of


def test_rotation_zero_has_p6_rows(rk):
    """Rotation 0 = P6's inner-train and validation rows (baselines_graphage_lso.split_rows)."""
    from baselines_graphage_lso import split_rows

    datasets, fold_of = toy()
    for f in range(5):
        p6 = split_rows(datasets, fold_of, f)
        r = rk.rotation_rows(datasets, fold_of, f, 0)
        assert np.array_equal(r["fit"], p6["inner_train"])
        assert np.array_equal(r["va"], p6["val"])
        assert np.array_equal(r["te"], p6["test"])


def test_rotations_cover_outer_training_once(rk):
    """Each outer-training row is validation in exactly one rotation; test rows never are."""
    datasets, fold_of = toy(seed=1)
    for f in range(5):
        va = np.concatenate([rk.rotation_rows(datasets, fold_of, f, r)["va"] for r in range(5)])
        assert np.array_equal(np.sort(va), np.flatnonzero(fold_of != f))
        for r in range(5):
            rows = rk.rotation_rows(datasets, fold_of, f, r)
            assert not set(datasets[rows["fit"]]) & set(datasets[rows["va"]])
            assert not set(datasets[rows["te"]]) & (set(datasets[rows["fit"]]) | set(datasets[rows["va"]]))


def test_seeds_are_distinct_per_fit(rk):
    """Every (candidate, fold, rotation, replica) has its own seed."""
    seeds = [rk.seed_of(c, f, r, i) for c in rk.CANDIDATES for f in rk.FOLDS
             for r in range(len(rk.ROTATION_GROUPS)) for i in rk.REPLICAS]
    assert len(seeds) == len(set(seeds)) == 150


def test_registered_configs(rk):
    """Two learning rates per candidate; C2 is the raw-year Huber PLE-TabM of RI18F."""
    c1, c2 = rk.configs("C1_HuberMLP"), rk.configs("C2_year_huber3_PLE_TabM", "x")
    assert [c["lr"] for c in c1] == [c["lr"] for c in c2] == [0.001, 0.0003]
    assert all(c["loss"] == "huber" and c["kind"] == "mlp" for c in c1)
    assert all(c["loss"] == "year_huber3" and c["embedding"] == "ple8" and c["k"] == 8
               and c["epochs"] == 500 and c["patience"] == 40 and c["input_sha256"] == "x" for c in c2)
    assert rk.ROTATION_GROUPS[0] == 2 and sorted(rk.ROTATION_GROUPS) == [0, 1, 2, 3, 4]
