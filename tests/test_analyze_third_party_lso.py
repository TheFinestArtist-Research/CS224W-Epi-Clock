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
    fold_means = np.array([0.2, 0.6, 1.0])                 # one seed: SE clustered by fold
    assert r.se_cluster == pytest.approx(fold_means.std(ddof=1) / np.sqrt(3))
    assert "equivalent" not in r.index and "weighted_mean_diff" not in r.index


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


def write_run(tmp, run, fold, arm, samples, val_samples=(), state="finished", tag="", pred_shift=1.0):
    """A run's files as the runners write them. state: finished, stalled (P5's stalled_*.json),
    started (a train log only)."""
    d = tmp / "third_party" / run
    d.mkdir(parents=True, exist_ok=True)
    name = f"f{fold}_{arm}{tag}"
    if state == "stalled":
        (d / f"stalled_{name}.json").write_text(json.dumps({"result": "not trained (stall rule)",
                                                             "stop_reason": "R2 <= 0", "epochs_run": 10}))
        return
    (d / f"train_log_{name}.csv").write_text("epoch,train_loss\n1,1.0\n")
    if state == "started":
        return
    rows = [{"sample": x, "split": "test"} for x in samples] + [{"sample": x, "split": "val"} for x in val_samples]
    p = pd.DataFrame(rows).assign(fold=fold, arm=arm, dataset="GSE1", age=50.0, pred=50.0 + pred_shift, epoch=12)
    p.to_csv(d / f"predictions_{name}.csv.gz", index=False)
    summary = {"chosen_epoch": 12, "epochs_run": 32, "stop_reason": "x", "val_mae": abs(pred_shift),
               "test_mae": abs(pred_shift)}
    (d / f"summary_{name}.json").write_text(json.dumps(summary))


def test_load_runs_statuses(tmp_path, monkeypatch):
    monkeypatch.setattr(at, "RESULTS_DIR", tmp_path)
    write_run(tmp_path, "graphage_seq_lso", 0, "real", ["a", "b"], ["c"])
    write_run(tmp_path, "graphage_seq_lso", 0, "none", [], state="stalled")
    write_run(tmp_path, "graphage_seq_lso", 1, "real", [], state="started")
    preds, info = at.load_runs("graphage_seq_lso")
    st = info.set_index(["fold", "arm"])
    assert st.status[(0, "real")] == "finished"
    assert st.status[(0, "none")] == "not trained (stall rule)" and st.epochs_run[(0, "none")] == 10
    assert st.status[(1, "real")].startswith("started, no summary")
    assert st.status[(1, "none")] == "missing"
    assert set(preds.model) == {"graphage-seq (real graph)"} and len(preds) == 3
    assert not bool(st.possibly_capped[(0, "real")])        # epoch 12 < 90


def test_load_runs_rejects_summary_mismatch(tmp_path, monkeypatch):
    monkeypatch.setattr(at, "RESULTS_DIR", tmp_path)
    write_run(tmp_path, "relage_lso", 0, "real", ["a", "b"], ["c"])
    d = tmp_path / "third_party" / "relage_lso"
    s = json.loads((d / "summary_f0_real.json").read_text())
    (d / "summary_f0_real.json").write_text(json.dumps({**s, "test_mae": s["test_mae"] + 0.01}))
    with pytest.raises(RuntimeError, match="test MAE differs"):
        at.load_runs("relage_lso")


def test_load_runs_fold_tag(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(at, "RESULTS_DIR", tmp_path)
    write_run(tmp_path, "relage_lso", 0, "real", ["a"], ["c"], pred_shift=1.0)
    write_run(tmp_path, "relage_lso", 0, "real", ["a"], ["c"], tag="_r2", pred_shift=2.0)
    preds, info = at.load_runs("relage_lso", {0: "_r2"})
    assert preds.pred.tolist() == [52.0, 52.0] and info.tag[0] == "_r2"
    assert "predictions_f0_real.csv.gz" in capsys.readouterr().out   # the untagged file is listed as not read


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
    with pytest.raises(RuntimeError, match="non-finite"):
        at.check_rows(ok.assign(pred=[0.0, np.nan]), ok.assign(model="N"))


def main_inputs(tmp_path, monkeypatch, none_stalled=False):
    """P6 files, the refit ElasticNet and a GraphAge run with two folds (3 test studies and 1
    validation study each). GraphAge (real graph) errs by 1 year less than ElasticNet in every test
    sample. With ``none_stalled`` the no-edges arm has a stall record in both folds instead of a run.
    Returns the run folder and the test rows."""
    rng = np.random.default_rng(0)
    res, p6 = tmp_path / "results", tmp_path / "p6"
    for d in (res, p6, tmp_path / "fig"):
        d.mkdir()
    rows = []
    for f in range(2):
        for s, role in enumerate(["test"] * 3 + ["val"]):
            for i in range(6):
                rows.append({"sample": f"S{f}{s}{i}", "dataset": f"GSE{f}{s}", "fold": f, "role": role,
                             "age": float(rng.uniform(20, 80)), "e": float(rng.uniform(2, 4))})
    sp = pd.DataFrame(rows)
    sp[["sample", "dataset", "fold", "role"]].to_csv(p6 / "splits.csv", index=False)
    base = sp.rename(columns={"role": "split"})
    b = [base.assign(model="ElasticNet", seed=0, pred=base.age + base.e),
         base.assign(model="LightGBM", seed=0, pred=base.age - base.e)]
    b += [base.assign(model="AltumAge-style MLP", seed=k, pred=base.age + base.e + k) for k in (0, 1, 2)]
    cols = ["sample", "dataset", "age", "model", "seed", "fold", "split", "pred"]
    pd.concat(b)[cols].to_csv(p6 / "predictions.csv.gz", index=False)
    t = base[base.split == "test"]
    t.assign(model="ElasticNet", protocol="lso", seed=0, pred=t.age + 2 * t.e)[
        ["sample", "dataset", "age", "model", "protocol", "seed", "fold", "pred"]].to_csv(tmp_path / "cv.csv.gz",
                                                                                        index=False)
    run_dir = res / "third_party" / "graphage_lso"
    run_dir.mkdir(parents=True)
    for f in range(2):
        g = base[base.fold == f]
        for arm, err in (("real", g.e - 1), ("rewired", g.e - 0.5), ("none", g.e)):
            if arm == "none" and none_stalled:
                (run_dir / f"stalled_f{f}_none.json").write_text(json.dumps(
                    {"result": "not trained (stall rule)", "stop_reason": "R2 <= 0", "epochs_run": 4,
                     "train_r2": [-0.2, -0.1, -0.1, -0.1, -0.1]}))
                continue
            ep = 95 if (f, arm) == (1, "rewired") else 5               # one possibly capped run
            g.assign(arm=arm, pred=g.age + err, epoch=ep)[["fold", "arm", "sample", "dataset", "age", "pred",
                                                           "split", "epoch"]].to_csv(
                run_dir / f"predictions_f{f}_{arm}.csv.gz", index=False)
            mae = {sp_: float(err[g.split == sp_].abs().mean()) for sp_ in ("val", "test")}
            (run_dir / f"summary_f{f}_{arm}.json").write_text(json.dumps(
                {"chosen_epoch": ep, "epochs_run": min(ep + 20, 100), "stop_reason": "x", "val_mae": mae["val"],
                 "test_mae": mae["test"]}))
    monkeypatch.setattr(at, "RESULTS_DIR", res)
    monkeypatch.setattr(at, "P6", p6)
    monkeypatch.setattr(at, "CV_PRED", tmp_path / "cv.csv.gz")
    monkeypatch.setattr(at, "FIGURES_DIR", tmp_path / "fig")
    monkeypatch.setattr(sys, "argv", ["x", "--run", "graphage_lso"])
    return run_dir, t


def test_main_end_to_end(tmp_path, monkeypatch):
    """GraphAge (real graph) must read 'model better' vs ElasticNet with pooled_diff 1."""
    run_dir, t = main_inputs(tmp_path, monkeypatch)
    at.main()

    out = run_dir / "analysis"
    paired = pd.read_csv(out / "paired.csv")
    real, rew, none = "GraphAge (real graph)", "GraphAge (rewired graph)", "GraphAge (no edges)"
    want = {(real, rew, "control"), (real, none, "control"), (real, "ElasticNet", "vs_baseline"),
            (rew, "ElasticNet", "vs_baseline"), (none, "ElasticNet", "vs_baseline"),
            (real, "LightGBM", "vs_baseline"), (real, at.MLP, "vs_baseline"), (real, at.ENET_REFIT, "vs_baseline")}
    assert set(zip(paired.model, paired.reference, paired.kind)) == want
    p = paired.set_index(["model", "reference"])
    assert p.pooled_diff[(real, "ElasticNet")] == pytest.approx(1.0)
    assert p.mean_diff[(real, "ElasticNet")] == pytest.approx(1.0)
    assert p.reading[(real, "ElasticNet")] == "model better"
    assert p.pooled_diff[(real, rew)] == pytest.approx(0.5)
    assert p.reading[(real, rew)] == "model better"                 # 0.5 > 0.35, every study +0.5
    assert p.pooled_diff[(none, "ElasticNet")] == pytest.approx(0.0, abs=1e-12)
    assert p.reading[(none, "ElasticNet")] == "no clear difference"
    met = pd.read_csv(out / "metrics.csv").set_index("model")
    assert met.mae[at.MLP] == pytest.approx(t.e.mean() + 1.0)       # mean of seeds 0-2: e + 1
    assert met.mae[at.ENET_REFIT] == pytest.approx(2 * t.e.mean())
    assert (met.n_folds == 2).all() and (met.n == 36).all()
    runs = pd.read_csv(out / "runs.csv")
    assert (runs.status[runs.fold < 2] == "finished").all() and (runs.status[runs.fold >= 2] == "missing").all()
    capped = runs[runs.possibly_capped.eq(True)]
    assert list(zip(capped.fold, capped.arm)) == [(1, "rewired")]    # chosen epoch 95 >= 90
    assert (tmp_path / "fig" / "fig_graphage_lso.png").exists()


def test_main_none_arm_stalled_everywhere(tmp_path, monkeypatch):
    """Protocol 19:44: if the none arm stalls in every fold, its pairs are kept as 'not computed'
    rows (not dropped), the other pairs are unchanged, and runs.csv records the stall."""
    run_dir, _ = main_inputs(tmp_path, monkeypatch, none_stalled=True)
    at.main()

    out = run_dir / "analysis"
    p = pd.read_csv(out / "paired.csv").set_index(["model", "reference"])
    real, rew, none = "GraphAge (real graph)", "GraphAge (rewired graph)", "GraphAge (no edges)"
    assert len(p) == 8                                          # the same 8 pairs as with a trained none arm
    for pair in ((real, none), (none, "ElasticNet")):
        assert p.n_folds[pair] == 0 and p.n_samples[pair] == 0 and np.isnan(p.pooled_diff[pair])
        assert p.reading[pair] == "not computed: GraphAge (no edges) has no finished run"
    assert p.reading[(real, "ElasticNet")] == "model better" and p.n_folds[(real, rew)] == 2
    runs = pd.read_csv(out / "runs.csv")
    stalled = runs[(runs.arm == "none") & (runs.fold < 2)]
    assert (stalled.status == "not trained (stall rule)").all()
    assert (stalled.train_r2_epochs == 5).all() and (stalled.epochs_run == 4).all()
    met = pd.read_csv(out / "metrics.csv")
    assert none not in set(met.model) and (met.n_folds == 2).all()
    assert (tmp_path / "fig" / "fig_graphage_lso.png").exists()
