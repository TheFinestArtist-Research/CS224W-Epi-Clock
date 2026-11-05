"""Tests for src/push_rotations.py: the inner rotation rows of the GNN push (S0 spec, C2).

Toy data on the CPU, plus the tracked results/splits/outer_folds.csv, results/qc/cohorts.json and
(once committed) the shared list of push_shared.py, which CI may read. No data folder, no GPU.

What they show:
- rotation 0 without a drop gives the pilot's tr, va and te, read from train_gnn.run_fold
  through spies (not retyped);
- the groups are formed before the drop;
- each va holds whole merged cohorts; the va sets of rotations 0-2 are disjoint, and together
  they are groups 0-2 minus the shared rows;
- no shared row and no outer-test row is in tr or va (by row index and by SampleID);
- with X and age of the shared rows poisoned (noise, 999), the readers give bitwise-equal outputs
  on the rows of this module, but not on the rows before the drop (so the test can tell);
- "cohort" is the merged cohort label (44 cohorts from 46 studies), not the DatasetID.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from baseline_elasticnet import nested_feature_stats, prepare_design, top_k  # noqa: E402
from config import RESULTS_DIR  # noqa: E402
from data import horvath_transform, study_groups  # noqa: E402
from push_rotations import (MIN_TRAIN_COHORTS, N_HOLD_GROUPS, ROTATIONS,  # noqa: E402
                            drop_mask, hold_groups, outer_split, rotation_rows)
from splits import make_folds  # noqa: E402

UNITS = [(s, f) for s in (0, 1) for f in range(5)]      # (fold seed, outer fold), as in S1-S4
# Every study with a sample in the shared list: the five studies of the 369 (S0 spec, C1) and
# GSE116378, whose 44 samples are the same people as shared GSE77445 samples (Q2).
SHARED_STUDIES = ("GSE53740", "GSE77445", "GSE51388", "GSE53128", "GSE65638", "GSE116378")
SHARED_LIST = RESULTS_DIR / "dev_lk_push" / "shared_kaggle_cab_train.csv"


def make_world(seed: int = 0, n_cpgs: int = 60) -> SimpleNamespace:
    """A toy ComputAgeBench: 32 studies in 30 cohorts, outer folds, ages, X and a shared list.

    D00+D01 and D02+D03 are merged cohorts (like GSE116378+GSE77445). The shared list holds all
    of D01 (one study of a merged cohort, like GSE77445), all of D10 and D11 (whole cohorts) and
    70% of D12 (part of a cohort, like GSE53740). In D05, pairs of samples share a donor.
    """
    rng = np.random.default_rng(seed)
    sizes = rng.integers(8, 31, size=32)
    dataset = np.repeat([f"D{i:02d}" for i in range(32)], sizes).astype(object)
    merged = {"D00": "D00+D01", "D01": "D00+D01", "D02": "D02+D03", "D03": "D02+D03"}
    cohorts = np.array([merged.get(d, d) for d in dataset], dtype=object)
    n = len(dataset)
    ids = np.array([f"GSM{1000 + i}" for i in range(n)], dtype=object)
    donors = ids.copy()
    d5 = np.flatnonzero(dataset == "D05")
    donors[d5] = [f"P{j // 2}" for j in range(len(d5))]
    folds = pd.DataFrame({"DatasetID": dataset, "cohort": cohorts, "donor": donors},
                         index=pd.Index(ids, name="SampleID"))
    for protocol in ("random", "lso"):
        for s in (0, 1):
            folds[f"{protocol}_s{s}"] = make_folds(protocol, cohorts, donors, 5, seed=s)
    age = rng.uniform(1.0, 90.0, n) + rng.normal(0.0, 5.0, 32)[np.repeat(np.arange(32), sizes)]
    age = np.clip(age, 0.5, 100.0)
    X = rng.uniform(0.0, 1.0, (n, n_cpgs))
    X[:, :10] = 1.0 / (1.0 + np.exp(-(age[:, None] - 45.0) / 20.0)) + rng.normal(0.0, 0.05, (n, 10))
    X[rng.random((n, n_cpgs)) < 0.02] = np.nan
    d12 = ids[dataset == "D12"]
    shared = set(ids[np.isin(dataset, ["D01", "D10", "D11"])]) | set(d12[: int(0.7 * len(d12))])
    samples = pd.DataFrame({"DatasetID": dataset, "Age": age}, index=folds.index)
    return SimpleNamespace(n=n, ids=ids, dataset=dataset, cohorts=cohorts, donors=donors,
                           folds=folds, samples=samples, age=age, X=X.astype(np.float32),
                           shared=shared)


@pytest.fixture(scope="module")
def world() -> SimpleNamespace:
    """One toy world for the whole module (the fold draws take a moment)."""
    return make_world()


def unit_rows(world, s: int, f: int, r: int, drop=None, protocol: str = "lso"):
    """(tr_all, te, hold, tr, va) of one unit of the toy world, with the shared drop by default."""
    drop = drop_mask(world.ids, world.shared) if drop is None else drop
    tr_all, te = outer_split(world.folds[f"{protocol}_s{s}"].to_numpy(), f)
    hold = hold_groups(protocol, world.cohorts, world.donors, tr_all, s, f)
    tr, va = rotation_rows(tr_all, hold, r, drop, cohorts=world.cohorts)
    return tr_all, te, hold, tr, va


# ---------------------------------------------------------------- the pilot split


class _Stop(Exception):
    """Raised by the spies to end run_fold before it fits anything."""


@pytest.mark.parametrize("protocol", ["lso", "random"])
@pytest.mark.parametrize("seed,fold", [(0, 0), (0, 3), (1, 1), (1, 4)])
def test_rotation0_without_a_drop_equals_the_pilot_split(monkeypatch, world, protocol, seed, fold):
    """run_fold's own tr, va (passed to fit_models) and te (passed to prepare_design) are ours."""
    import train_gnn

    seen = {}

    def spy_design(X, rows, *args, **kwargs):
        """Record the rows of the outer-test design and stop."""
        seen["te"] = np.asarray(rows).copy()
        raise _Stop

    def spy_fit(X, cpg_names, tr, va, targets, *args, **kwargs):
        """Record tr and va, build the te design through its callable, then stop."""
        seen["tr"], seen["va"] = np.asarray(tr).copy(), np.asarray(va).copy()
        with pytest.raises(_Stop):
            targets["te"](None, None, None, None)
        raise _Stop

    monkeypatch.setattr(train_gnn, "prepare_design", spy_design)
    monkeypatch.setattr(train_gnn, "fit_models", spy_fit)
    with pytest.raises(_Stop):
        train_gnn.run_fold(None, None, world.samples, world.cohorts, world.donors, world.folds,
                           protocol, seed, fold, SimpleNamespace(device="cpu"))
    tr_all, te, hold, tr, va = unit_rows(world, seed, fold, 0, np.zeros(world.n, bool), protocol)
    assert set(seen) == {"tr", "va", "te"}
    for name, ours in (("tr", tr), ("va", va), ("te", te)):
        assert ours.dtype == seen[name].dtype and np.array_equal(ours, seen[name]), name


def test_outer_split_follows_the_fold_column():
    """tr_all is every other fold, te this fold; a fold with no rows is refused."""
    f = pd.Series([0, 1, 2, 1, 0, 4])
    tr_all, te = outer_split(f, 1)
    assert tr_all.tolist() == [0, 2, 4, 5] and te.tolist() == [1, 3]
    with pytest.raises(ValueError, match="fold 3 has no rows"):
        outer_split(f, 3)


# ---------------------------------------------------------------- groups, cohorts and the drop


def test_groups_are_formed_before_the_drop(world):
    """hold uses every outer-training row; the drop then only removes rows, it moves none."""
    drop = drop_mask(world.ids, world.shared)
    zero = np.zeros(world.n, bool)
    differs = 0
    for s, f in UNITS:
        tr_all, te = outer_split(world.folds[f"lso_s{s}"].to_numpy(), f)
        hold = hold_groups("lso", world.cohorts, world.donors, tr_all, s, f)
        assert hold.shape == tr_all.shape and set(hold) == set(range(N_HOLD_GROUPS))
        pilot = make_folds("lso", world.cohorts[tr_all], world.donors[tr_all], 6,
                           seed=2000 + 1000 * s + f)                       # train_gnn.py:639
        assert np.array_equal(hold, pilot)
        for r in ROTATIONS:
            tr, va = rotation_rows(tr_all, hold, r, drop, cohorts=world.cohorts)
            tr0, va0 = rotation_rows(tr_all, hold, r, zero, cohorts=world.cohorts)
            assert np.array_equal(tr, tr0[~drop[tr0]]) and np.array_equal(va, va0[~drop[va0]])
        kept = ~drop[tr_all]
        after = make_folds("lso", world.cohorts[tr_all][kept], world.donors[tr_all][kept], 6,
                           seed=2000 + 1000 * s + f)
        differs += not np.array_equal(after, hold[kept])
    assert differs > 0      # grouping after the drop would give other groups: the test can tell


def test_each_va_holds_whole_cohorts_and_rotations_cover_groups_0_to_2(world):
    """No cohort is on both sides; tr and va split the kept rows; the 3 va sets are groups 0-2."""
    drop = drop_mask(world.ids, world.shared)
    for s, f in UNITS:
        vas = []
        for r in ROTATIONS:
            tr_all, te, hold, tr, va = unit_rows(world, s, f, r)
            assert not set(world.cohorts[tr]) & set(world.cohorts[va])   # no cohort on both sides
            assert np.array_equal(np.sort(np.concatenate([tr, va])), tr_all[~drop[tr_all]])
            assert np.array_equal(tr, np.sort(tr)) and np.array_equal(va, np.sort(va))
            vas.append(va)
        every_va = np.concatenate(vas)
        assert len(np.unique(every_va)) == len(every_va)               # disjoint across rotations
        assert np.array_equal(np.sort(every_va), tr_all[(hold <= 2) & ~drop[tr_all]])
        assert not set(every_va) & set(tr_all[hold >= 3])              # groups 3-5: never va


def test_no_shared_or_outer_test_row_in_tr_or_va(world):
    """By row index and by SampleID; and the drop really acted on tr and on va."""
    drop = drop_mask(world.ids, world.shared)
    dropped_tr = dropped_va = 0
    for s, f in UNITS:
        for r in ROTATIONS:
            tr_all, te, hold, tr, va = unit_rows(world, s, f, r)
            rows = np.concatenate([tr, va])
            assert not drop[rows].any()
            assert not set(world.ids[rows]) & world.shared
            assert not np.intersect1d(tr, va).size
            assert not np.intersect1d(rows, te).size
            assert not set(world.ids[rows]) & set(world.ids[te])
            assert (world.folds[f"lso_s{s}"].to_numpy()[rows] != f).all()
            dropped_tr += int(drop[tr_all[hold != r]].sum())
            dropped_va += int(drop[tr_all[hold == r]].sum())
    assert dropped_tr > 0 and dropped_va > 0


def reader_outputs(X, age, tr, va, cohorts, donors, seed: int, fold: int) -> dict:
    """What the readers of train_gnn.fit_models (lines 483-515) compute from the rows tr and va."""
    y_tr = horvath_transform(age[tr])
    miss, mean, corr = nested_feature_stats(X, tr, y_tr, np.arange(len(tr)) % 2)
    cols = top_k(miss[-1], corr[-1], 20, 0.2)
    A_tr, center, scale = prepare_design(X, tr, cols, mean[cols])
    A_va = prepare_design(X, va, cols, mean[cols], center, scale)[0]
    crossfit = make_folds("lso", cohorts[tr], donors[tr], 5, seed=3000 + 1000 * seed + fold)
    return {"y_tr": y_tr, "y_va": horvath_transform(age[va]), "miss": miss, "mean": mean,
            "corr": corr, "cols": cols, "A_tr": A_tr, "A_va": A_va, "center": center,
            "scale": scale, "crossfit": crossfit}


def as_memmap(path: Path, X: np.ndarray) -> np.memmap:
    """X saved as .npy and opened read-only as a memory map, as real runs read the matrix."""
    np.save(path, X)
    return np.load(path, mmap_mode="r")


@pytest.mark.filterwarnings("ignore:The given NumPy array is not writable")
@pytest.mark.parametrize("seed,fold,r", [(0, 0, 1), (1, 3, 2), (1, 2, 0)])
def test_poisoned_shared_rows_change_no_reader_output(tmp_path, world, seed, fold, r):
    """Critique 13: with noise in X and age 999 on the shared rows, every reader output on the rows
    of this module is bitwise equal; on the rows before the drop, they change."""
    drop = drop_mask(world.ids, world.shared)
    X_bad = world.X.copy()
    X_bad[drop] = np.random.default_rng(7).uniform(0.0, 1.0, (int(drop.sum()), world.X.shape[1]))
    age_bad = world.age.copy()
    age_bad[drop] = 999.0
    X, Xp = as_memmap(tmp_path / "x.npy", world.X), as_memmap(tmp_path / "x_bad.npy", X_bad)
    assert isinstance(X, np.memmap)
    tr_all, te, hold, tr, va = unit_rows(world, seed, fold, r)
    clean = reader_outputs(X, world.age, tr, va, world.cohorts, world.donors, seed, fold)
    poisoned = reader_outputs(Xp, age_bad, tr, va, world.cohorts, world.donors, seed, fold)
    for key, value in clean.items():
        assert value.dtype == poisoned[key].dtype and value.shape == poisoned[key].shape, key
        assert value.tobytes() == poisoned[key].tobytes(), key
    tr_u, va_u = tr_all[hold != r], tr_all[hold == r]          # the rows before the drop
    assert drop[tr_u].any()
    clean_u = reader_outputs(X, world.age, tr_u, va_u, world.cohorts, world.donors, seed, fold)
    poisoned_u = reader_outputs(Xp, age_bad, tr_u, va_u, world.cohorts, world.donors, seed, fold)
    assert clean_u["mean"].tobytes() != poisoned_u["mean"].tobytes()
    assert clean_u["y_tr"].tobytes() != poisoned_u["y_tr"].tobytes()
    del X, Xp


def test_cohort_is_the_merged_label(world):
    """Critique 23: the groups keep a merged cohort whole, also when the drop removes one of its
    studies; and the cross-fit check counts merged cohorts, not studies."""
    drop = drop_mask(world.ids, world.shared)
    d00, d01 = world.dataset == "D00", world.dataset == "D01"
    assert drop[d01].all() and not drop[d00].any()
    split_by_study = 0
    for s, f in UNITS:
        tr_all, te = outer_split(world.folds[f"lso_s{s}"].to_numpy(), f)
        both = d00[tr_all] | d01[tr_all]
        if not both.any():
            continue
        hold = hold_groups("lso", world.cohorts, world.donors, tr_all, s, f)
        assert len(set(hold[both])) == 1                          # D00 and D01 in one group
        for r in ROTATIONS:
            tr, va = rotation_rows(tr_all, hold, r, drop, cohorts=world.cohorts)
            assert d00[va].sum() in (0, d00.sum())                  # D00 stays, whole, on one side
            assert d00[va].sum() + d00[tr].sum() == d00.sum()
        by_study = make_folds("lso", world.dataset[tr_all], world.donors[tr_all], 6,
                              seed=2000 + 1000 * s + f)
        split_by_study += len(set(by_study[both])) > 1
    assert split_by_study > 0       # grouping by DatasetID would split the merged cohort

    # A unit whose tr has 5 studies but only 4 merged cohorts: refused with merged labels only.
    study = np.array(["A1", "A2", "B", "C", "D", "E"], dtype=object)
    cohort = np.array(["A", "A", "B", "C", "D", "E"], dtype=object)
    tr_all, hold, zero = np.arange(6), np.array([1, 2, 3, 4, 5, 0]), np.zeros(6, bool)
    with pytest.raises(ValueError, match="tr has 4 cohorts"):
        rotation_rows(tr_all, hold, 0, zero, cohorts=cohort)
    tr, va = rotation_rows(tr_all, hold, 0, zero, cohorts=study)
    assert tr.tolist() == [0, 1, 2, 3, 4] and va.tolist() == [5]


def test_tracked_cohort_labels_are_the_merged_cohorts():
    """outer_folds.csv's cohort column is study_groups of its DatasetIDs: 44 cohorts, 46 studies."""
    folds = pd.read_csv(RESULTS_DIR / "splits" / "outer_folds.csv", index_col=0)
    assert np.array_equal(study_groups(folds[["DatasetID"]]), folds.cohort.to_numpy())
    assert folds.DatasetID.nunique() == 46 and folds.cohort.nunique() == 44
    merged = folds[folds.cohort == "GSE116378+GSE77445"].DatasetID.value_counts().to_dict()
    assert merged == {"GSE77445": 85, "GSE116378": 49}


# ---------------------------------------------------------------- refusals


def test_rotation_rows_refuses_bad_input():
    """Groups 3-5, index arrays as masks, short masks, an empty va and too few tr cohorts; and
    the cohort labels are required, so the tr cohort check cannot be skipped."""
    tr_all = np.arange(14)
    hold = np.repeat(np.arange(6), [3, 3, 2, 2, 2, 2])
    cohorts = np.array([f"C{i}" for i in range(14)], dtype=object)
    zero = np.zeros(14, bool)
    assert rotation_rows(tr_all, hold, 2, zero, cohorts=cohorts)[1].tolist() == [6, 7]
    with pytest.raises(TypeError, match="cohorts"):
        rotation_rows(tr_all, hold, 0, zero)                    # the spec's 4-argument call
    for r in (3, 5, -1):
        with pytest.raises(ValueError, match="groups 3-5 are never validation"):
            rotation_rows(tr_all, hold, r, zero, cohorts)
    with pytest.raises(ValueError, match="boolean mask"):
        rotation_rows(tr_all, hold, 0, np.flatnonzero(cohorts == "C0"), cohorts)  # not a mask
    with pytest.raises(ValueError, match="drop covers 10 rows"):
        rotation_rows(tr_all, hold, 0, np.zeros(10, bool), cohorts)
    with pytest.raises(ValueError, match="hold has 13 entries"):
        rotation_rows(tr_all, hold[:-1], 0, zero, cohorts)
    group1 = zero.copy()
    group1[[3, 4, 5]] = True
    with pytest.raises(ValueError, match="no validation rows"):
        rotation_rows(tr_all, hold, 1, group1, cohorts)
    few = zero.copy()
    few[8:] = True                              # tr of rotation 0 keeps 5 rows in 5 cohorts
    assert len(rotation_rows(tr_all, hold, 0, few, cohorts=cohorts)[0]) == MIN_TRAIN_COHORTS
    few[7] = True
    with pytest.raises(ValueError, match="tr has 4 cohorts"):
        rotation_rows(tr_all, hold, 0, few, cohorts=cohorts)
    with pytest.raises(ValueError, match="cohorts has 13 entries"):
        rotation_rows(tr_all, hold, 0, zero, cohorts=cohorts[:-1])


def test_drop_mask_maps_ids_and_refuses_a_list_that_does_not_match():
    """IDs map to rows; an empty list or an ID that is not a sample is refused."""
    ids = pd.Index(["GSM1", "GSM2", "GSM3", "GSM4"], name="SampleID")
    mask = drop_mask(ids, {"GSM2", "GSM4"})
    assert mask.dtype == bool and mask.tolist() == [False, True, False, True]
    assert drop_mask(ids.to_numpy(), ["GSM4", "GSM4"]).tolist() == [False, False, False, True]
    with pytest.raises(ValueError, match="empty"):
        drop_mask(ids, set())
    with pytest.raises(ValueError, match="1 shared IDs are not samples"):
        drop_mask(ids, {"GSM2", "GSM9"})


# ---------------------------------------------------------------- the tracked folds


def tracked_folds() -> pd.DataFrame:
    """results/splits/outer_folds.csv (tracked; it holds fold IDs and labels, no result)."""
    return pd.read_csv(RESULTS_DIR / "splits" / "outer_folds.csv", index_col=0)


def test_every_unit_of_the_tracked_folds_keeps_rows_after_a_superset_drop():
    """Dropping every sample of every study the shared list touches still leaves each unit a va and
    at least 5 tr cohorts: fold seeds 0-9 (S5 runs the frozen R* on all ten), folds 0-4,
    rotations 0-2. A smaller drop only removes fewer rows, so the real list passes these checks
    too. The cross-fit's size balance is a different check (next test)."""
    folds = tracked_folds()
    cohorts, donors = folds.cohort.to_numpy(), folds.donor.to_numpy()
    superset = folds.DatasetID.isin(SHARED_STUDIES).to_numpy()
    assert superset.sum() == 193 + 85 + 60 + 43 + 16 + 49
    for s in range(10):
        for f in range(5):
            tr_all, te = outer_split(folds[f"lso_s{s}"].to_numpy(), f)
            hold = hold_groups("lso", cohorts, donors, tr_all, s, f)
            for r in ROTATIONS:
                tr, va = rotation_rows(tr_all, hold, r, superset, cohorts=cohorts)
                assert not set(cohorts[tr]) & set(cohorts[va])
                assert not superset[np.concatenate([tr, va])].any()


@pytest.mark.skipif(not SHARED_LIST.exists(),
                    reason="the shared list (push_shared.py, C1) is not committed yet")
def test_push_units_with_the_committed_shared_list():
    """The units with the real list (the 30 S1-S4 units, and rotation 0 of fold seeds 2-9 for S5):
    rows as above, and the in-run ElasticNet's cross-fit (train_gnn.py:515) finds its 5 groups.

    Checked by hand on 2026-10-31 with lists rebuilt like push_shared.py: the 369 list passes. The
    413 list (Q2) fails at lso_s1 fold 4 rotation 2: GSE147740 (1,024 samples) is more than 1.25
    times the mean cross-fit group (4,075 / 5), so group_folds has no valid split there.
    """
    folds = tracked_folds()
    cohorts, donors = folds.cohort.to_numpy(), folds.donor.to_numpy()
    shared = set(pd.read_csv(SHARED_LIST, usecols=["SampleID"]).SampleID)
    assert shared <= set(folds.index[folds.DatasetID.isin(SHARED_STUDIES)])
    drop = drop_mask(folds.index, shared)
    units = [(s, f, r) for s, f in UNITS for r in ROTATIONS]
    units += [(s, f, 0) for s in range(2, 10) for f in range(5)]
    no_crossfit = []
    for s, f, r in units:
        tr_all, te = outer_split(folds[f"lso_s{s}"].to_numpy(), f)
        hold = hold_groups("lso", cohorts, donors, tr_all, s, f)
        tr, va = rotation_rows(tr_all, hold, r, drop, cohorts=cohorts)
        assert not set(folds.index[np.concatenate([tr, va])]) & shared
        try:
            make_folds("lso", cohorts[tr], donors[tr], 5, seed=3000 + 1000 * s + f)
        except RuntimeError:
            largest = pd.Series(cohorts[tr]).value_counts()
            no_crossfit.append(f"lso_s{s} f{f} r{r}: {largest.index[0]} {largest.iloc[0]} "
                               f"of {len(tr)} tr rows")
    assert not no_crossfit, f"{len(shared)} shared IDs; no balanced cross-fit at {no_crossfit}"
