"""Unit tests for clock_consistency.py on small synthetic pairs (no result files needed).

Run from ``Agent/``::

    C:\\venvs\\cs224w\\Scripts\\python.exe -m pytest -q tests/test_clock_consistency.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import clock_consistency as cc  # noqa: E402


def test_icc_2_1_matches_shrout_fleiss_example():
    # Shrout and Fleiss (1979), Table 2: 6 targets x 4 judges; ICC(2,1) = 0.29.
    Y = np.array([[9, 2, 5, 8], [6, 1, 3, 2], [8, 4, 6, 8], [7, 1, 2, 6], [10, 5, 6, 9], [6, 2, 4, 7]])
    assert cc.icc_2_1(Y) == pytest.approx(0.29, abs=0.005)


def test_icc_is_one_for_identical_raters_and_drops_with_noise_and_offset():
    rng = np.random.default_rng(0)
    truth = rng.uniform(20, 80, 200)
    assert cc.icc_2_1(np.column_stack([truth, truth])) == pytest.approx(1.0)
    noisy = cc.icc_2_1(np.column_stack([truth, truth + rng.normal(0, 5, 200)]))
    shifted = cc.icc_2_1(np.column_stack([truth, truth + 10]))  # absolute agreement punishes an offset
    assert 0.8 < noisy < 1.0 and shifted < 1.0


def test_pair_metrics_on_known_pairs():
    pa, pb = np.array([30.0, 50.0, 70.0]), np.array([32.0, 49.0, 70.0])
    aa, ab = np.array([30.0, 50.0, 60.0]), np.array([30.0, 50.0, 60.0])
    m = cc.pair_metrics(pa, pb, aa, ab)
    assert m["n"] == 3
    assert m["mean_abs_pred_diff"] == pytest.approx(1.0)
    assert m["median_abs_pred_diff"] == pytest.approx(1.0)
    assert m["mean_abs_change_error"] == pytest.approx(1.0)  # ages equal within pairs
    # a repeat visit 10 years later predicted exactly 10 years older: no change error
    m2 = cc.pair_metrics([40.0], [50.0], [40.0], [50.0])
    assert m2["mean_abs_pred_diff"] == 10.0 and m2["mean_abs_change_error"] == 0.0


def _synthetic(n_people=40, seed=0):
    """Predictions for 2 samples per person (replicates) plus unrelated samples, two studies, 2 folds."""
    rng = np.random.default_rng(seed)
    rows, pairs = [], []
    for i in range(n_people):
        age = rng.uniform(20, 80)
        accel = rng.normal(0, 4)          # person-level age acceleration, shared by both samples
        study = "S1" if i < n_people // 2 else "S2"
        fold = i % 2
        for k in range(2):
            rows.append({"SampleID": f"p{i}_{k}", "DatasetID": study, "age": age, "fold": fold,
                         "pred": age + accel + rng.normal(0, 0.5)})
        pairs.append({"sample_a": f"p{i}_0", "sample_b": f"p{i}_1", "study_a": study, "study_b": study,
                      "age_a": age, "age_b": age, "age_diff": 0.0, "sex_conflict": False, "same_study": True})
    pred = pd.DataFrame(rows).assign(model="m", protocol="random", seed=0)
    return pred, pd.DataFrame(pairs)


def test_consistency_rows_flags_replicates_folds_and_beats_strangers(tmp_path):
    pred, pairs = _synthetic()
    pairs.loc[0, ["age_b", "age_diff"]] = [pairs.loc[0, "age_a"] + 5.0, 5.0]  # one repeat visit: not a replicate
    pairs.to_csv(tmp_path / "links.csv", index=False)
    links = cc.load_pairs(tmp_path / "links.csv", max_age_diff=0.1)
    assert links.replicate.sum() == len(links) - 1
    rows = pd.DataFrame(cc.consistency_rows(pred, links, run="toy"))
    rep = rows[rows.pairs == "replicate"].iloc[0]
    assert rep.n == len(links) - 1 and rep.share_same_fold == 1.0
    assert rep.n_same_fold == rep.n and rep.n_diff_fold == 0
    # both samples share the person's acceleration, so they agree far better than strangers do
    assert rep.mean_abs_pred_diff < 1.0 and rep.discordance_ratio < 0.3
    assert rep.icc21_age_accel > 0.9
    assert set(rows.pairs) == set(cc.PAIR_SETS)


def test_consistency_rows_detects_split_pairs():
    pred, pairs = _synthetic()
    pairs["replicate"] = True
    pred.loc[pred.SampleID == "p0_1", "fold"] = 1 - pred.loc[pred.SampleID == "p0_0", "fold"].iloc[0]
    rows = pd.DataFrame(cc.consistency_rows(pred, pairs, run="toy"))
    rep = rows[rows.pairs == "replicate"].iloc[0]
    assert rep.n_diff_fold == 1 and rep.share_same_fold == pytest.approx(1 - 1 / len(pairs))


def test_summarize_mean_and_sd_over_seeds():
    per_seed = pd.DataFrame({"run": "r", "model": "m", "protocol": "lso", "pairs": "replicate", "seed": [0, 1, 2],
                             "n": 10, "oof_mae": [3.0, 4.0, 5.0], "age_accel_sd": 1.0,
                             "mean_abs_pred_diff": [1.0, 2.0, 3.0], "median_abs_pred_diff": 1.0,
                             "mean_abs_change_error": 1.0, "median_abs_change_error": 1.0, "icc21_pred": 0.9,
                             "icc21_age_accel": 0.5, "null_mean_abs_accel_diff": 2.0, "discordance_ratio": 0.5,
                             "share_same_fold": 1.0})
    s = cc.summarize(per_seed).iloc[0]
    assert s.n_seeds == 3 and s.mean_abs_pred_diff_mean == 2.0 and s.mean_abs_pred_diff_std == pytest.approx(1.0)
