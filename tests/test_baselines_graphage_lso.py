"""Tests for ``src/baselines_graphage_lso.py`` (P6: baselines on the rows of the GraphAge LSO runs)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import baselines_graphage_lso as bl  # noqa: E402
from splits import group_folds  # noqa: E402


def toy_studies(n_studies=12, seed=0):
    rng = np.random.default_rng(seed)
    sizes = rng.integers(20, 120, n_studies)
    datasets = np.repeat([f"GSE{i:03d}" for i in range(n_studies)], sizes)
    fold_of = np.repeat(np.arange(n_studies) % 3, sizes)
    return datasets, fold_of


def test_split_rows_partition_and_validation_group():
    datasets, fold_of = toy_studies()
    for fold in range(3):
        rows = bl.split_rows(datasets, fold_of, fold)
        allr = np.concatenate(list(rows.values()))
        assert len(allr) == len(datasets) and len(np.unique(allr)) == len(datasets)
        assert set(datasets[rows["test"]]).isdisjoint(datasets[rows["inner_train"]])
        assert set(datasets[rows["val"]]).isdisjoint(datasets[rows["inner_train"]])  # whole studies
        assert (fold_of[rows["test"]] == fold).all()
        tr = np.flatnonzero(fold_of != fold)
        g = group_folds(datasets[tr], 5, seed=0)
        assert set(datasets[rows["val"]]) == set(datasets[tr][g == 2])


def test_split_rows_does_not_depend_on_row_order():
    datasets, fold_of = toy_studies(seed=1)
    perm = np.random.default_rng(5).permutation(len(datasets))
    for fold in range(3):
        a = bl.split_rows(datasets, fold_of, fold)
        b = bl.split_rows(datasets[perm], fold_of[perm], fold)
        for role in a:
            assert sorted(a[role]) == sorted(perm[b[role]])


def test_check_against_p3(tmp_path, monkeypatch):
    datasets, fold_of = toy_studies()
    ids = np.array([f"S{i}" for i in range(len(datasets))])
    rows = bl.split_rows(datasets, fold_of, 0)
    monkeypatch.setattr(bl, "P3_DIR", tmp_path)
    assert bl.check_against_p3(ids, rows, 0) == []
    good = pd.DataFrame({"sample": np.concatenate([ids[rows["val"]], ids[rows["test"]]]),
                         "split": ["val"] * len(rows["val"]) + ["test"] * len(rows["test"])})
    good.to_csv(tmp_path / "predictions_f0_real.csv.gz", index=False)
    assert bl.check_against_p3(ids, rows, 0) == ["predictions_f0_real.csv.gz"]
    good.iloc[1:].to_csv(tmp_path / "predictions_f0_none.csv.gz", index=False)
    with pytest.raises(RuntimeError, match="rows differ"):
        bl.check_against_p3(ids, rows, 0)


def test_split_rows_matches_run_graphage_studykfold():
    """P3 picks validation rows with StudyKFold on the outer-train frame in load order; same rows here."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "third_party"))
    import run_graphage as rg
    datasets, fold_of = toy_studies(seed=3)
    ids = np.array([f"S{i}" for i in range(len(datasets))])
    perm = np.random.default_rng(9).permutation(len(datasets))             # another load order
    frame = pd.DataFrame({"dataset": datasets[perm]}, index=ids[perm])
    for fold in range(3):
        outer_train = frame[fold_of[perm] != fold]
        splits = list(rg.StudyKFold().split(outer_train))
        val_ids = set(outer_train.index[splits[bl.VAL_GROUP][1]])
        assert val_ids == set(ids[bl.split_rows(datasets, fold_of, fold)["val"]])


def toy_problem(n_studies=20, n_cpgs=30, seed=0):
    rng = np.random.default_rng(seed)
    datasets, _ = toy_studies(n_studies, seed)
    n = len(datasets)
    age = rng.uniform(5, 90, n)
    X = (rng.uniform(0, 1, (n, n_cpgs)) * 0.2 + np.outer(age / 100, rng.uniform(-1, 1, n_cpgs)) + 0.4).astype(np.float32)
    meta = pd.DataFrame({"age": age, "dataset": datasets}, index=[f"S{i}" for i in range(n)])
    study_fold = {d: k % 3 for k, d in enumerate(sorted(set(datasets)))}
    folds = pd.DataFrame({"dataset": datasets, "fold": [study_fold[d] for d in datasets]}, index=meta.index)
    return X, meta, folds


def tiny_args(**kw):
    from types import SimpleNamespace
    a = dict(models=list(bl.MODELS), folds=[0, 1, 2], device="cpu", n_alphas=4, eps=1e-2, max_iter=200,
             lgbm_leaves=[3], lgbm_lr=0.1, lgbm_rounds=20, lgbm_patience=5, lgbm_jobs=1, mlp_lrs=[2e-3],
             mlp_regs=[0.1], mlp_epochs=4, mlp_batch=10_000, mlp_eval_every=2, mlp_seeds=[0, 1],
             gpu_max_used_gb=0, gpu_poll_s=1, min_free_ram_gb=0, resume=False)
    a.update(kw)
    return SimpleNamespace(**a)


def test_resume_keeps_finished_fits_and_drops_extra_rows(tmp_path, monkeypatch):
    X, meta, folds = toy_problem()
    monkeypatch.setattr(bl, "outer_folds", lambda: folds)
    monkeypatch.setattr(bl, "P3_DIR", tmp_path / "no_p3")
    out = tmp_path / "out"
    out.mkdir()
    bl.run_fits(X, meta, tiny_args(), out)
    full = pd.read_csv(out / "predictions.csv.gz")
    key = ["sample", "model", "seed", "fold", "split"]
    assert not full.duplicated(key).any()
    # A stop between the two checkpoint writes: predictions saved, the last fit not marked done.
    fits = pd.read_csv(out / "fits.csv")
    last = fits.iloc[-1]
    fits[~((fits.model == last.model) & (fits.fold == last.fold))].to_csv(out / "fits.csv", index=False)
    bl.run_fits(X, meta, tiny_args(resume=True), out)
    again = pd.read_csv(out / "predictions.csv.gz")
    assert not again.duplicated(key).any() and len(again) == len(full)
    assert len(pd.read_csv(out / "fits.csv")) == len(fits)
    met = bl.summarize(out)
    ens = met[met.model.str.endswith("seed ensemble")]
    assert len(ens) == 1 and int(ens.n.iloc[0]) == len(meta)
    with pytest.raises(SystemExit, match="other fit settings"):
        bl.run_fits(X, meta, tiny_args(resume=True, mlp_seeds=[0, 1, 2]), out)


def test_kaggle_fold_file_matches_run_graphage():
    if not bl.CV_PRED.exists():
        pytest.skip("results/graphage_split/predictions_cv.csv.gz not present")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "third_party"))
    import run_graphage as rg
    a, b = bl.outer_folds(), rg.kaggle_lso_folds()
    pd.testing.assert_frame_equal(a.sort_index(), b.sort_index())
    # Snapshot of the validation groups (samples / studies per outer fold); the P3 runner logs the
    # same sizes, and test_split_rows_matches_run_graphage_studykfold checks the rule itself.
    datasets, fold_of = a["dataset"].astype(str).to_numpy(), a["fold"].to_numpy()
    sizes = []
    for f in range(5):
        r = bl.split_rows(datasets, fold_of, f)
        sizes.append((len(r["val"]), len(np.unique(datasets[r["val"]]))))
    assert sizes == [(569, 8), (634, 3), (719, 1), (582, 10), (607, 4)]
