"""Unit tests for kaggle_altumage.py: safe unpickling, GraphAge selection and split, AltumAge loading.

All tests use small synthetic files, so they run without the Kaggle or AltumAge
downloads. Two optional tests use the real files when they exist.

Run from ``Agent/``::

    C:\\venvs\\cs224w\\Scripts\\python.exe -m pytest -q tests/test_kaggle_altumage.py
"""

import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import kaggle_altumage as ka  # noqa: E402


class _Evil:
    """Unpickling this calls os.system; the restricted unpickler must refuse it."""

    def __reduce__(self):
        return (os.system, ("echo should-not-run",))


def test_restricted_unpickler_refuses_code_globals(tmp_path):
    path = tmp_path / "evil.pkl"
    path.write_bytes(pickle.dumps(_Evil()))
    with pytest.raises(pickle.UnpicklingError, match="allow-list"):
        ka.safe_load_pickle(path)


def test_restricted_unpickler_loads_dataframe_and_series(tmp_path):
    df = pd.DataFrame({"cg1": [0.1, 0.2], "cg2": [0.5, np.nan], "age": [30.0, 40.0], "gender": ["F", "M"]},
                      index=["GSM1", "GSM2"])
    path = tmp_path / "df.pkl"
    df.to_pickle(path)
    pd.testing.assert_frame_equal(ka.safe_load_pickle(path), df)
    s = pd.Series(["cg1", "cg2", "cg3"])
    s.to_pickle(tmp_path / "s.pkl")
    pd.testing.assert_series_equal(ka.safe_load_pickle(tmp_path / "s.pkl"), s)


def test_scaler_state_is_read_without_sklearn_code(tmp_path):
    from sklearn.preprocessing import RobustScaler

    X = np.random.default_rng(0).normal(size=(50, 4))
    sc = RobustScaler().fit(X)
    path = tmp_path / "scaler.pkl"
    path.write_bytes(pickle.dumps(sc))
    state = ka.safe_load_pickle(path, state=ka.STATE_GLOBALS)
    assert isinstance(state, ka._State)
    assert np.allclose(state.center_, sc.center_) and np.allclose(state.scale_, sc.scale_)


def _study(n=10, seed=0, tissues=None, cpgs=("cg1", "cg2", "cg3")):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.uniform(size=(n, len(cpgs))), columns=list(cpgs),
                      index=[f"S{seed}_{i}" for i in range(n)])
    df["cg_extra"] = 0.5  # not an AltumAge CpG: must be dropped
    df["age"] = rng.uniform(0, 90, n)
    df["gender"] = "F"
    df["dataset"] = f"D{seed}"
    df["tissue_type"] = tissues if tissues is not None else ["Blood"] * n
    return df


def test_select_blood_matches_graphage_rule():
    df = _study(6, tissues=["Blood", "Saliva", "Whole blood", "Umbilical Cord blood", "Buccal", "Blood"])
    df.iloc[5, 0] = np.nan          # a blood row with a missing CpG: dropped
    cpgs = ["cg3", "cg1", "cg2"]
    kept, pos, counts = ka.select_blood(df, cpgs)
    # GraphAge's own expression on the same frame
    cols = df.columns[df.columns.isin(cpgs)].tolist() + ka.META_COLS
    ref = df[cols][df["tissue_type"].str.lower().str.contains("blood")].dropna()
    pd.testing.assert_frame_equal(kept, ref)
    assert list(pos) == [0, 2, 3]
    assert {k: counts[k] for k in ("n_file", "n_blood", "n_kept", "n_blood_with_nan", "n_cpgs_present")} == \
        {"n_file": 6, "n_blood": 4, "n_kept": 3, "n_blood_with_nan": 1, "n_cpgs_present": 3}
    assert counts["n_nan_altum_cpgs"] == 1 and counts["n_nan_all_cg"] == 1
    assert counts["n_blood_missing_age"] == 0 and counts["n_blood_missing_gender"] == 0


def test_select_blood_counts_missing_age_and_gender():
    df = _study(5)
    df["gender"] = df["gender"].astype(object)
    df.loc[df.index[1], "gender"] = None
    df.loc[df.index[2], "age"] = np.nan
    df.loc[df.index[2], "gender"] = None
    _, pos, counts = ka.select_blood(df, ["cg1", "cg2", "cg3"])
    assert list(pos) == [0, 3, 4]
    assert counts["n_blood_with_nan"] == 2 and counts["n_blood_missing_age_or_gender"] == 2
    assert counts["n_blood_missing_age"] == 1 and counts["n_blood_missing_gender"] == 2
    assert counts["n_nan_altum_cpgs"] == 0 and counts["n_tissue_labels"] == 1


def test_non_blood_parts_of_a_study_label():
    assert ka.non_blood_parts("Blood, endothelial cells, placenta") == ["endothelial cells", "placenta"]
    assert ka.non_blood_parts("Blood, Saliva, Menstrual blood, Vaginal swab") == ["Saliva", "Vaginal swab"]
    assert ka.non_blood_parts("Umbilical cord, Blood") == ["Umbilical cord"]
    assert ka.non_blood_parts("Blood (whole and umbilical cord)") == []
    assert ka.non_blood_parts("White blood cells") == []


def test_graphage_split_equals_per_study_train_test_split(tmp_path):
    from sklearn.model_selection import train_test_split

    cpgs = ["cg1", "cg2", "cg3"]
    frames = {"A": _study(23, 1), "B": _study(7, 2), "C": _study(40, 3)}
    for name, df in frames.items():
        df.to_pickle(tmp_path / f"{name}.pkl")
    X, meta, table = ka.load_blood_studies(tmp_path, cpgs)
    assert X.shape == (70, 3) and X.dtype == np.float32
    assert list(table["n_kept"]) == [23, 7, 40]
    for rs in (42, 0):
        test = ka.graphage_split(meta, rs)
        expected = set()
        for df in frames.values():
            expected |= set(train_test_split(df, test_size=0.2, random_state=rs)[1].index)
        assert set(meta.index[test]) == expected
    # columns come back in the requested (AltumAge) order
    assert np.allclose(X[meta.index.get_loc("S1_0")], frames["A"].loc["S1_0", cpgs].to_numpy(float))


def test_graphage_train_order_and_kfold_subsets_follow_graphage_code(tmp_path):
    from sklearn.model_selection import KFold, train_test_split

    cpgs = ["cg1", "cg2", "cg3"]
    frames = {"A": _study(23, 1), "B": _study(7, 2), "C": _study(40, 3)}
    for name, df in frames.items():
        df.to_pickle(tmp_path / f"{name}.pkl")
    _, meta, _ = ka.load_blood_studies(tmp_path, cpgs)
    # GraphAge: concatenate each study's train part (in train_test_split order), then KFold over the rows
    train_combined = pd.concat([train_test_split(frames[n], test_size=0.2, random_state=42)[0] for n in "ABC"])
    order = ka.graphage_train_order(meta)
    assert list(meta.index[order]) == list(train_combined.index)
    subsets = ka.graphage_train_subsets(meta)
    kf = KFold(5, shuffle=True, random_state=42)
    for sub, (tr, _) in zip(subsets, kf.split(train_combined)):
        assert list(meta.index[sub]) == list(train_combined.index[tr])
    assert len(subsets) == 5 and all(len(s) in (44, 45) for s in subsets)   # 80% of 56 training rows
    test = ka.graphage_split(meta)
    assert not any(test[s].any() for s in subsets)                            # never a test row


def test_related_groups_rules():
    meta = pd.DataFrame({
        "file": ["F"] * 6 + ["T"] * 4 + ["C"] * 3,
        "dataset": ["F"] * 6 + ["GSE36642"] * 4 + ["C"] * 3,
        "age": [30.25, 30.25, 30.25, 41.0, 41.0, 50.5,   # fine-age triple; integer pair (ignored); single
                33.0, 33.0, 33.0, 40.0,                   # twin/multi-tissue study: integer ages count
                0.375, 0.375, 0.375],                     # constant-age study: skipped
        "gender": ["F", "F", "F", "M", "M", "F", "M", "M", "M", "F", "F", "F", "F"]},
        index=[f"s{i}" for i in range(13)])
    g = ka.related_groups(meta)
    assert g["group"].notna().tolist() == [True] * 3 + [False] * 3 + [True] * 3 + [False] * 4
    assert set(g["rule"].dropna()) == {"fine age", "twin/multi-tissue study"}
    test = np.array([True, False, False, False, False, False, True, True, True, False, True, False, False])
    leak = ka.related_leak(meta, test, g)
    # s0 has relatives s1, s2 in training; s6-s8 are all in test, so no leak there
    assert np.flatnonzero(leak).tolist() == [0]


def test_within_study_folds_with_groups_keeps_groups_together():
    datasets = np.repeat(["a", "b", "c"], [30, 20, 12])
    groups = np.array([None] * len(datasets), dtype=object)
    groups[[0, 1, 2]] = "g1"
    groups[[5, 9]] = "g2"
    groups[[31, 32, 33, 34]] = "g3"
    folds = ka.within_study_folds(datasets, 5, seed=0, groups=groups)
    for name in ("g1", "g2", "g3"):
        assert len(set(folds[groups == name])) == 1
    counts = pd.crosstab(datasets, folds)
    assert (counts.max(axis=1) - counts.min(axis=1) <= 4).all()       # still close to even
    # without groups the result is unchanged from the original function
    assert np.array_equal(ka.within_study_folds(datasets, 5, seed=0),
                          ka.within_study_folds(datasets, 5, seed=0, groups=None))


def test_altumage_train_mask_uses_file_positions():
    from sklearn.model_selection import train_test_split

    # 10-row file; kept rows are file positions 1, 4, 5, 8
    meta = pd.DataFrame({"file": "A", "row_in_file": [1, 4, 5, 8], "n_file_rows": 10})
    test_pos = train_test_split(np.arange(10), test_size=0.4, random_state=1)[1]
    assert np.array_equal(ka.altumage_train_mask(meta), ~np.isin([1, 4, 5, 8], test_pos))


def test_study_and_within_study_folds():
    datasets = np.repeat(["a", "b", "c", "d", "e", "f", "g", "h", "i", "j"], [30, 5, 12, 25, 8, 20, 9, 14, 18, 11])
    lso = ka.study_folds(datasets, 5, seed=0)
    assert pd.Series(lso).groupby(datasets).nunique().max() == 1      # whole studies per fold
    within = ka.within_study_folds(datasets, 5, seed=0)
    counts = pd.crosstab(datasets, within)
    assert ((counts.max(axis=1) - counts.min(axis=1)) <= 1).all()    # each study spread evenly
    assert np.array_equal(within, ka.within_study_folds(datasets, 5, seed=0))
    assert not np.array_equal(within, ka.within_study_folds(datasets, 5, seed=1))


def test_duplicate_samples_finds_ids_and_profiles():
    X = np.array([[0.1, 0.2], [0.1, 0.2], [0.3, 0.4], [0.5, 0.6]], dtype=np.float32)
    meta = pd.DataFrame({"dataset": ["a", "a", "b", "c"]}, index=["s1", "s2", "s3", "s3"])
    dup = ka.duplicate_samples(X, meta)
    assert set(dup["key"]) == {"sample_id", "profile"}
    assert dup.loc[dup.key == "profile", "samples"].iloc[0] == "s1;s2"
    assert dup.loc[dup.key == "sample_id", "datasets"].iloc[0] == "b;c"


def test_duplicate_profiles_are_labeled():
    X = np.array([[0.1, 0.2]] * 3 + [[0.3, 0.4]] * 2 + [[0.5, 0.6]] * 2 + [[0.7, 0.8]], dtype=np.float32)
    meta = pd.DataFrame({"dataset": "a", "age": [30, 35, 26, 40, 66, 50, 50, 20.0],
                         "gender": ["F", "F", "M", "F", "F", "M", "M", "F"]}, index=[f"s{i}" for i in range(8)])
    dup = ka.duplicate_samples(X, meta).set_index("samples")["label"]
    assert dup["s0;s1;s2"] == "probable placeholder profiles (invalid)"
    assert dup["s3;s4"].startswith("identical profiles, different age or sex")
    assert dup["s5;s6"] == "identical profile pair (probable duplicate upload)"


class _FakeAltumAge(torch.nn.Module):
    """Stands in for pyaging's AltumAge class when building a test checkpoint."""


def test_read_torch_zip_roundtrip_into_altumagenet(tmp_path, monkeypatch):
    torch.manual_seed(0)
    ref = ka.AltumAgeNet(n_inputs=12, hidden=4, n_hidden=2)
    with torch.no_grad():
        for p in ref.parameters():
            p.normal_()
        ref.bn1.running_mean.normal_()
        ref.bn1.running_var.uniform_(0.5, 2.0)
    holder = _FakeAltumAge()
    for name, mod in ref.named_children():
        holder.add_module(name, mod)
    path = tmp_path / "AltumAge.pt"
    torch.save(holder, path)
    name = f"{_FakeAltumAge.__module__}._FakeAltumAge"
    state = ka.STATE_GLOBALS | {(_FakeAltumAge.__module__, "_FakeAltumAge")}
    loaded = ka.read_torch_zip(path, state=state)
    assert isinstance(loaded, ka._State), name
    net = ka.AltumAgeNet(n_inputs=12, hidden=4, n_hidden=2)
    sd = {f"{m}.{k}": v for m, mod in loaded._modules.items()
          for k, v in {**mod._parameters, **mod._buffers}.items() if v is not None}
    net.load_state_dict(sd)
    ref.eval()
    net.eval()
    x = torch.randn(5, 12)
    assert torch.allclose(net(x), ref(x))
    path.unlink()  # the zip file is closed after reading (on Windows an open file cannot be deleted)
    assert not path.exists()


def test_read_torch_zip_refuses_unknown_module(tmp_path):
    torch.save(_FakeAltumAge(), tmp_path / "m.pt")
    with pytest.raises(pickle.UnpicklingError, match="allow-list"):
        ka.read_torch_zip(tmp_path / "m.pt")


def test_altumagenet_shapes_and_gaussian_dropout_only_in_training():
    net = ka.AltumAgeNet(n_inputs=30, noise=0.1).init_like_keras(bias=40.0)
    x = torch.randn(8, 30)
    net.eval()
    out, first = net(x, return_first_bn=True)
    assert out.shape == (8,) and first.shape == (8, 30)
    assert torch.equal(net(x), net(x))                       # deterministic in eval mode
    assert float(net.linear6.bias.detach()) == 40.0
    net.train()
    assert not torch.equal(net(x), net(x))                   # noise in training mode


def test_write_manifests_records_size_hash_and_url(tmp_path):
    import hashlib
    import json

    kaggle_root, altum = tmp_path / "kaggle", tmp_path / "altum"
    (kaggle_root / ka.KAGGLE_DIR.name).mkdir(parents=True)
    altum.mkdir()
    (kaggle_root / ka.KAGGLE_DIR.name / "S1.pkl").write_bytes(b"abc")
    (kaggle_root / "archive.zip").write_bytes(b"zip")
    (altum / "scaler.pkl").write_bytes(b"xyz")
    written = ka.write_manifests(kaggle_root, altum)
    assert len(written) == 2
    km = json.loads((kaggle_root / "manifest.json").read_text())
    assert km["n_files"] == 1 and km["files"][0]["sha256"] == hashlib.sha256(b"abc").hexdigest()
    assert km["archive"][0]["url"] == ka.KAGGLE_SOURCE["url"]
    am = json.loads((altum / "manifest.json").read_text())
    assert am["files"] == [{**am["files"][0], "name": "scaler.pkl", "size": 3,
                            "url": ka.ALTUM_SOURCE["files"]["scaler.pkl"]}]


# --------------------------------------------------------------------------
# baselines_graphage_split helpers
# --------------------------------------------------------------------------

def test_paired_bootstrap_se_is_smaller_than_unpaired_for_shared_errors():
    import baselines_graphage_split as bgs

    rng = np.random.default_rng(0)
    shared = rng.exponential(3.0, 500)                      # hard samples are hard for both models
    a, b = shared + rng.normal(0, 0.2, 500), shared + 0.1 + rng.normal(0, 0.2, 500)
    res = bgs.paired_bootstrap({"a": np.abs(a), "b": np.abs(b)}, n_boot=500).iloc[0]
    assert res["model_a"] == "a" and res["diff"] == pytest.approx(np.mean(np.abs(a)) - np.mean(np.abs(b)))
    assert res.paired_se < 0.5 * res.unpaired_se
    assert res["ci_low"] < res["diff"] < res["ci_high"] and res["p_boot"] < 0.05


def test_train_altum_mlp_restores_lowest_loss_weights():
    import types

    import baselines_graphage_split as bgs

    rng = np.random.default_rng(0)
    Z = rng.normal(size=(64, 20)).astype(np.float32)
    y = (40 + 5 * Z[:, 0]).astype(np.float64)
    args = types.SimpleNamespace(device="cpu", mlp_batch=16, mlp_eval_every=5)
    last, curve = bgs.train_altum_mlp(Z, y, 15, 5e-2, 1.0, 0, args, Z, y, restore_best_loss=False)
    best, _ = bgs.train_altum_mlp(Z, y, 15, 5e-2, 1.0, 0, args, restore_best_loss=True)
    assert len(curve) == 3 and all(len(c) == 4 for c in curve)
    assert 1 <= best.best_loss_epoch <= 15 and best.best_loss_epoch == last.best_loss_epoch
    with torch.no_grad():
        p_best = best(torch.as_tensor(Z)).numpy()
    # the last curve point evaluates the lowest-loss snapshot on the same data
    assert np.mean(np.abs(p_best - y)) == pytest.approx(curve[-1][2], rel=1e-4)
    if best.best_loss_epoch < 15:
        with torch.no_grad():
            assert not np.allclose(p_best, last(torch.as_tensor(Z)).numpy())


def test_seed_and_subset_summaries(tmp_path, monkeypatch):
    import baselines_graphage_split as bgs

    monkeypatch.setattr(bgs, "OUT", tmp_path)
    rng = np.random.default_rng(0)
    rows, preds = [], []
    for setting, restore in (("lr=0.002,reg=0.1,epochs=290", True), ("lr=0.002,reg=0.1,epochs=290", False)):
        for s in range(3):
            mae = 3.2 + 0.1 * s + (0.5 if not restore and s == 1 else 0)
            rows.append({"setting": setting, "restore_best_loss": restore, "chosen_by_inner_cv": restore, "seed": s,
                         "lr": 0.002, "reg": 0.1, "epochs": 290, "best_loss_epoch": 280, "mae": mae,
                         "mean_error": 0.0})
            age = rng.uniform(20, 80, 10)
            preds.append(pd.DataFrame({"sample": [f"x{i}" for i in range(10)], "age": age, "pred": age + 1.0,
                                       "setting": setting, "restore_best_loss": restore, "seed": s}))
    pd.DataFrame(rows).to_csv(tmp_path / "mlp_seeds.csv", index=False)
    pd.concat(preds).to_csv(tmp_path / "predictions_mlp_seeds.csv.gz", index=False)
    summ = bgs.summarize_mlp_seeds().set_index("restore_best_loss")
    assert summ.loc[True, "n_seeds"] == 3 and summ.loc[True, "mae_mean"] == pytest.approx(3.3)
    assert summ.loc[False, "mae_max"] == pytest.approx(3.8) and summ.loc[True, "chosen_by_inner_cv"]
    per_fold = ["ElasticNet", "AltumAge-style MLP", "AltumAge-style MLP", "AltumAge-style MLP, seed ensemble"]
    fits = pd.DataFrame({"fold": np.repeat(range(5), 4), "model": per_fold * 5, "n_train": 2360,
                         "mae": rng.uniform(3, 4, 20)})
    fits.to_csv(tmp_path / "sub80.csv", index=False)
    sub = bgs.summarize_sub80().set_index("model")
    assert sub.loc["ElasticNet", "n_subsets"] == 5 and sub.loc["AltumAge-style MLP", "n_fits"] == 10
    per = fits[fits.model == "AltumAge-style MLP"].groupby("fold").mae.mean()
    assert sub.loc["AltumAge-style MLP", "mae_sd"] == pytest.approx(per.std())


ALTUM_FILES = [ka.ALTUM_DIR / f for f in ("AltumAge.pt", "scaler.pkl", "multi_platform_cpgs.pkl")]


@pytest.mark.skipif(not all(p.exists() for p in ALTUM_FILES), reason="AltumAge files not downloaded")
def test_real_altumage_files_load():
    model, center, scale, cpgs = ka.load_altumage()
    assert len(cpgs) == ka.N_ALTUM_CPGS and center.shape == scale.shape == (ka.N_ALTUM_CPGS,)
    assert (scale > 0).all()
    # a sample at the scaler's center maps to all-zero input
    pred = ka.predict_altumage(model, center[None, :], center, scale)
    assert pred.shape == (1,) and np.isfinite(pred).all()
