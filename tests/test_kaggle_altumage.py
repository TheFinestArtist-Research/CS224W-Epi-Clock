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
    assert counts == {"n_file": 6, "n_blood": 4, "n_kept": 3, "n_blood_with_nan": 1, "n_cpgs_present": 3}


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


ALTUM_FILES = [ka.ALTUM_DIR / f for f in ("AltumAge.pt", "scaler.pkl", "multi_platform_cpgs.pkl")]


@pytest.mark.skipif(not all(p.exists() for p in ALTUM_FILES), reason="AltumAge files not downloaded")
def test_real_altumage_files_load():
    model, center, scale, cpgs = ka.load_altumage()
    assert len(cpgs) == ka.N_ALTUM_CPGS and center.shape == scale.shape == (ka.N_ALTUM_CPGS,)
    assert (scale > 0).all()
    # a sample at the scaler's center maps to all-zero input
    pred = ka.predict_altumage(model, center[None, :], center, scale)
    assert pred.shape == (1,) and np.isfinite(pred).all()
