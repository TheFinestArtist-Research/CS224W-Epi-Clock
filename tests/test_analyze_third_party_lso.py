"""Tests for ``src/analyze_third_party_lso.py`` (P3-P5 analysis by graph arm, next to P6)."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import analyze_third_party_lso as at  # noqa: E402


def toy_test(n_folds=3, studies_per_fold=2, n_per_study=10, shift=None, seed=0):
    """Test rows of two models, 'A' and 'B', on the same samples. B's absolute error is A's plus
    ``shift[fold]`` (so MAE(B) - MAE(A) = shift[fold] in that fold)."""
    rng = np.random.default_rng(seed)
    shift = shift or {f: 0.5 for f in range(n_folds)}
    rows = []
    for f in range(n_folds):
        for s in range(studies_per_fold):
            for i in range(n_per_study):
                age = float(rng.uniform(20, 80))
                err = float(rng.uniform(1, 5))
                sample, ds = f"S{f}_{s}_{i}", f"GSE{f}{s}"
                rows.append({"sample": sample, "dataset": ds, "age": age, "fold": f, "split": "test",
                             "model": "A", "pred": age + err})
                rows.append({"sample": sample, "dataset": ds, "age": age, "fold": f, "split": "test",
                             "model": "B", "pred": age - (err + shift[f])})
    return pd.DataFrame(rows)


def test_paired_rows_differences_and_signs():
    shift = {0: 0.2, 1: 0.6, 2: 1.0}
    test = toy_test(shift=shift)
    r = at.paired_rows(test, [("A", "B", "control")]).iloc[0]
    assert r.n_folds == 3 and r.n_samples == 60
    assert r.pooled_diff == pytest.approx(0.6)            # equal fold sizes: mean of the shifts
    assert r.mean_diff == pytest.approx(0.6)               # every study has the same size
    assert r.folds_won == 3 and r.wins == 6
    assert r.per_fold_diff == "0:+0.200;1:+0.600;2:+1.000"
    assert r.df == 2 and r.ci95_low < 0.6 < r.ci95_high
    assert "equivalent" not in r.index


def test_paired_rows_reversed_pair_flips_sign():
    test = toy_test(shift={0: 0.2, 1: 0.6, 2: 1.0})
    a = at.paired_rows(test, [("A", "B", "control")]).iloc[0]
    b = at.paired_rows(test, [("B", "A", "control")]).iloc[0]
    assert b.pooled_diff == pytest.approx(-a.pooled_diff)
    assert b.mean_diff == pytest.approx(-a.mean_diff)
    assert b.ci95_high == pytest.approx(-a.ci95_low)


def test_paired_rows_uses_common_folds_only():
    test = toy_test(shift={0: 0.2, 1: 0.6, 2: 1.0})
    test = test[~((test.model == "B") & (test.fold == 2))]  # B misses fold 2
    r = at.paired_rows(test, [("A", "B", "control")]).iloc[0]
    assert r.n_folds == 2 and r.pooled_diff == pytest.approx(0.4)


def test_paired_rows_single_fold_has_no_ci():
    test = toy_test(n_folds=1, shift={0: 0.7})
    r = at.paired_rows(test, [("A", "B", "control")]).iloc[0]
    assert r.n_folds == 1 and np.isnan(r.ci95_low) and r.reading == "too few folds"
    assert r.mean_diff == pytest.approx(0.7)


@pytest.mark.parametrize("pooled, lo, hi, n, want", [
    (0.50, 0.10, 0.90, 5, "model better"),
    (0.30, 0.10, 0.50, 5, "no clear difference"),    # CI excludes 0 but below the noise threshold
    (0.50, -0.10, 1.10, 5, "no clear difference"),   # large but the CI includes 0
    (-0.50, -0.90, -0.10, 5, "model worse"),
    (0.50, -0.90, -0.10, 5, "no clear difference"),  # pooled and study-mean disagree in sign
    (0.50, 0.10, 0.90, 1, "too few folds"),
])
def test_reading_rule(pooled, lo, hi, n, want):
    assert at.reading({"pooled_diff": pooled, "ci95_low": lo, "ci95_high": hi, "n_folds": n}) == want


def test_reading_threshold_is_protocol_value():
    assert at.NOISE_YEARS == 0.35                           # protocol_p1.md section 8, 13:14 entry


def write_run(tmp, run, fold, arm, samples, stalled=False):
    d = tmp / "third_party" / run
    d.mkdir(parents=True, exist_ok=True)
    summary = {"chosen_epoch": 12, "epochs_run": 32, "stop_reason": "x", "val_mae": 1.0, "test_mae": 2.0}
    (d / f"summary_f{fold}_{arm}.json").write_text(json.dumps(summary))
    if not stalled:
        pd.DataFrame({"sample": samples, "dataset": "GSE1", "age": 50.0, "pred": 51.0, "split": "test",
                      "epoch": 12}).to_csv(d / f"predictions_f{fold}_{arm}.csv.gz", index=False)


def test_load_runs_lists_stalled_and_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(at, "RESULTS_DIR", tmp_path)
    write_run(tmp_path, "relage_lso", 0, "real", ["a", "b"])
    write_run(tmp_path, "relage_lso", 0, "none", ["a", "b"], stalled=True)
    preds, info = at.load_runs("relage_lso")
    st = info.set_index(["fold", "arm"]).status
    assert st[(0, "real")] == "finished" and st[(0, "none")] == "stalled or no predictions"
    assert st[(1, "real")] == "missing"
    assert set(preds.model) == {"RelAge-GNN (real graph)"}
    assert not bool(info.set_index(["fold", "arm"]).possibly_capped[(0, "real")])  # epoch 12 < 90


def test_check_rows_rejects_other_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(at, "P6", tmp_path)
    pd.DataFrame({"sample": ["a", "b", "c"], "fold": 0, "role": ["test", "test", "val"]}).to_csv(
        tmp_path / "splits.csv", index=False)
    ok = pd.DataFrame({"sample": ["a", "b"], "dataset": "G", "age": [1.0, 2.0], "fold": 0, "split": "test",
                       "model": "M", "pred": 0.0})
    at.check_rows(ok, ok.assign(model="N"))
    with pytest.raises(RuntimeError, match="rows differ"):
        at.check_rows(ok.iloc[:1], ok.assign(model="N"))
    with pytest.raises(RuntimeError, match="ages differ"):
        at.check_rows(ok, ok.assign(model="N", age=[1.0, 3.0]))
    with pytest.raises(RuntimeError, match="duplicate"):
        at.check_rows(pd.concat([ok, ok.iloc[:1]]), ok.assign(model="N"))
