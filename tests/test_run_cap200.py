"""Tests for ``third_party/run_cap200.py`` (P10: the P4/P5 runs that reached the cap, rerun with cap 200).

Toy data on the CPU only; no data folder and no authors' code. Rules: reports/plan/protocol_p1.md
section 8, F1a item 7(a) and "P10 run rules" (2026-10-31). What is checked:

(a) the argument rules: only ``--tag _cap200`` with ``--max-epochs 200``, only for the four runs
    that reached the 100-epoch cap, and nothing runs before the check;
(b) ``cap200_mode``: cap 200 with protocol settings is a protocol run, any smoke setting still makes
    a smoke run, possibly capped from epoch 190; everything is restored afterwards, and without the
    mode the runners behave as before (cap 200 is a smoke run, possibly capped from epoch 90);
(c) the authors' loop gets cap + 1 epochs, so the cap stop ends a P4 (fit rule) and a P5 run after
    epoch 200 with "epoch cap 200", as it ends them after epoch 100 at cap 100; a rerun with no stop
    reason is not scored;
(d) P5 scoring of a rerun: possibly_capped, the cap200_rerun record and the timing at cap 200;
(e) P4 end to end on a toy copy (``test_relage_lso._toy_runner``): a protocol run with the tag, its
    outputs and its end at the cap, rescoring, no overwrite, CUDA, a tagged summary this script did
    not write;
(f) P5's lock counts a live rerun of this script on the same run.
"""

import contextlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

AGENT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AGENT_DIR / "src"))
sys.path.insert(0, str(AGENT_DIR / "third_party"))
import run_cap200 as rc  # noqa: E402
import run_graphage as rg  # noqa: E402
import run_graphage_seq_lso as seq  # noqa: E402
import run_relage as rr  # noqa: E402
from test_relage_lso import AGES_VAR100, _relage_like_loop, _scripted_ns, _toy_runner  # noqa: E402

ORIGINALS = {(rr, "LSO_MAX_EPOCHS"): 100, (rr, "CAPPED_EPOCH"): 90, (rr, "RelAgeLso"): rr.RelAgeLso,
             (seq, "SeqLso"): seq.SeqLso, (seq, "lock_holder_is_this_run"): seq.lock_holder_is_this_run}


@pytest.fixture(autouse=True)
def _cpu_only(monkeypatch):
    """A GPU run may be going on: nothing here touches CUDA."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def _exit_code(fn, *argv) -> int:
    with pytest.raises(SystemExit) as e:
        fn(*argv)
    return e.value.code


def _settings(**change):
    """A cap-200 rerun's settings (P4 fold 0 none), with ``change`` applied."""
    base = dict(max_steps=None, max_eval=None, max_epochs=200, patience=rg.LSO_PATIENCE, order="spartan",
                graph="blocked", lso_fold=0, arm="none", tag="_cap200")
    return SimpleNamespace(**{**base, **change})


def _assert_restored():
    for (obj, name), value in ORIGINALS.items():
        assert getattr(obj, name) is value or getattr(obj, name) == value, name


# ---------------------------------------------------------------- (a) argument rules

def test_only_the_four_capped_runs_take_the_tag(tmp_path, monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(rr, "OUT_DIR", tmp_path / "relage_lso")          # never the real results folder
    monkeypatch.setattr(seq, "OUT_DIR", tmp_path / "graphage_seq_lso")
    monkeypatch.setattr(rr, "main", lambda: calls.append(("relage_lso", sys.argv[1:], rr.LSO_MAX_EPOCHS,
                                                          rr.CAPPED_EPOCH, rr.RelAgeLso)))
    monkeypatch.setattr(seq, "main", lambda argv: calls.append(("graphage_seq_lso", argv, rr.LSO_MAX_EPOCHS,
                                                                rr.CAPPED_EPOCH, seq.SeqLso)))
    run = ["--lso-fold", "0", "--arm", "none"]
    for argv in (["relage_lso", *run],                                              # no tag
                 ["relage_lso", *run, "--tag", "_r2", "--max-epochs", "200"],       # another tag
                 ["relage_lso", *run, "--tag", "_cap200"],                          # cap 100
                 ["relage_lso", *run, "--tag", "_cap200", "--max-epochs", "150"],
                 ["relage_lso", *run, "--tag", "_cap200", "--max-epochs", "201"],
                 ["relage_lso", *run, "--tag", "_cap200", "--max-epoch", "200"],    # abbreviations do not count
                 ["relage_lso", "--lso-fold", "0", "--arm", "real", "--tag", "_cap200", "--max-epochs", "200"],
                 ["relage_lso", "--lso-fold", "2", "--arm", "none", "--tag", "_cap200", "--max-epochs", "200"],
                 ["relage_lso", "--lso-fold", "0", "--arm", "rewired", "--tag", "_cap200", "--max-epochs", "200"],
                 ["relage_lso", "--lso-fold", "4", "--arm", "none", "--tag", "_cap200", "--max-epochs", "200"],  # P5's
                 ["graphage_seq_lso", *run, "--tag", "_cap200", "--max-epochs", "200"],                       # P4's
                 ["graphage_seq_lso", "--lso-fold", "4", "--arm", "real", "--tag", "_cap200", "--max-epochs", "200"],
                 ["graphage_seq_lso", "--lso-fold", "1", "--arm", "real", "--tag", "_cap200", "--max-epochs", "200"],
                 ["graphage_lso", *run, "--tag", "_cap200", "--max-epochs", "200"]):                          # P3
        assert _exit_code(rc.main, argv) == 2, argv                 # an argument error, before any work
    err = capsys.readouterr().err
    assert "only for the relage_lso runs" in err and "only for the graphage_seq_lso runs" in err
    assert "needs --max-epochs 200" in err and "runs only the cap-200 reruns" in err
    assert calls == []
    _assert_restored()
    argv0 = list(sys.argv)
    for runner, fold, arm in (("relage_lso", 0, "none"), ("relage_lso", 1, "real"), ("graphage_seq_lso", 0, "real"),
                              ("graphage_seq_lso", 4, "none")):
        args = ["--lso-fold", str(fold), "--arm", arm, "--tag=_cap200", "--max-epochs", "200", "--resume"]
        rc.main([runner, *args])
        cls = rc.RelAgeCap200 if runner == "relage_lso" else rc.SeqCap200
        assert calls[-1] == (runner, args, 200, 190, cls)          # the runner's main, in the mode, same arguments
        assert sys.argv == argv0
        _assert_restored()


# ---------------------------------------------------------------- (b) the mode

def test_cap200_mode_routes_runs_and_restores_everything():
    # without the mode (the runners themselves): cap 200 is a smoke run, possibly capped from epoch 90
    assert rr.is_smoke(_settings()) and not rr.is_smoke(_settings(max_epochs=100, tag=""))
    assert rr.CAPPED_EPOCH == 90
    for runner, cls in (("relage_lso", rc.RelAgeCap200), ("graphage_seq_lso", rc.SeqCap200)):
        with rc.cap200_mode(runner) as module:
            assert module is rc.RUNNERS[runner]
            assert not rr.is_smoke(_settings()) and rr.CAPPED_EPOCH == 190
            for change in ({"max_steps": 300}, {"max_eval": 150}, {"patience": 5}, {"order": "windows"},
                           {"graph": "original"}, {"max_epochs": 100}):
                assert rr.is_smoke(_settings(**change)), change
            assert (rr.RelAgeLso is cls) == (runner == "relage_lso") and (seq.SeqLso is cls) == (runner != "relage_lso")
            assert (seq.lock_holder_is_this_run is rc.seq_lock_holder) == (runner != "relage_lso")
        _assert_restored()
    with pytest.raises(KeyError):
        with rc.cap200_mode("graphage_seq_lso"):
            raise KeyError("an error inside the block")
    _assert_restored()
    # the script is not one of the hashed modules, and the hashed set is the same six
    assert set(seq.MODULES) == {"run_graphage.py", "run_relage.py", "run_graphage_seq.py", "local_patches.py",
                                "relage_patches.py", "run_graphage_seq_lso.py"}


def test_loop_epochs():
    assert rc.loop_epochs(200, 200) == rc.loop_epochs(150, 200) == 201      # RelAge (cell 190), graphage-seq (L1505)
    assert rc.loop_epochs(300, 200) == 300 and rc.loop_epochs(200, 100) == 200


# ---------------------------------------------------------------- (c) the end after epoch 200

def _seq_lso(cls, monkeypatch, tmp_path, **kw):
    """A P5 LSO run object (``seq.SeqLso`` or ``rc.SeqCap200``) with toy outer folds."""
    monkeypatch.setattr(rg, "kaggle_lso_folds", lambda: pd.DataFrame({"dataset": [], "fold": []}))
    args = SimpleNamespace(lso_fold=0, arm="real", tag="_cap200", lso_smoke=False, need_ram=0.01, max_eval=None,
                           max_epochs=200)
    for k, v in kw.items():
        setattr(args, k, v)
    return cls({}, args, tmp_path)


def test_p5_final_call_gets_cap_plus_one_loop_epochs(tmp_path, monkeypatch):
    calls = []

    def cross_validation_training(param_grid, train_combined, test_combined, seq_data, filtered_information,
                                  num_epochs=150, k=5, desired_fold=2):
        calls.append(num_epochs)
    for cls, tag, max_epochs, want in ((seq.SeqLso, "", 100, 150), (rc.SeqCap200, "_cap200", 200, 201)):
        lso = _seq_lso(cls, monkeypatch, tmp_path, tag=tag, max_epochs=max_epochs)
        lso.ns.update({"DESIRED_FOLD": 2, "K_FOLDS": 5, "NUM_EPOCHS": 150, "data_loader_maker_hierarchical": None,
                       "HierarchicalNet": None, "cross_validation_training": cross_validation_training})
        lso.install_training_patches(None, None, None)
        lso.ns["cross_validation_training"](param_grid={}, train_combined=None, test_combined=None, seq_data=None,
                                            filtered_information=None, num_epochs=lso.ns["NUM_EPOCHS"],
                                            k=5, desired_fold=2)          # keywords, as the final call (L1505)
        assert calls[-1] == want and lso.ns["NUM_EPOCHS"] == seq.NUM_EPOCHS_RELEASED == 150
        assert (lso.ns["cross_validation_training"] is cross_validation_training) == (cls is seq.SeqLso)
        assert getattr(lso, "loop", {}) == ({"released": 150, "used": 201} if tag else {})


def test_a_rerun_without_a_stop_reason_is_not_scored(tmp_path, monkeypatch):
    lso = _seq_lso(rc.SeqCap200, monkeypatch, tmp_path, lso_smoke=True)    # P5 alone checks protocol runs only
    with pytest.raises(RuntimeError, match="cap-200 rerun without a stop reason"):
        lso.final_eval(SimpleNamespace(stop_reason=None), {})
    args = SimpleNamespace(lso_fold=0, arm="none", tag="_cap200", max_eval=None, order="spartan", graph="blocked",
                           lso_smoke=False, max_epochs=200, patience=20, max_steps=None, resume=False)
    p4 = rc.RelAgeCap200({}, args, tmp_path)
    with pytest.raises(RuntimeError, match="cap-200 rerun without a stop reason"):
        p4.final_eval(SimpleNamespace(stop_reason=None), {})


def _seq_like_training(ns, loaders):
    """A loop with the structure of the authors' final call (L1405-1465) on a toy model: train,
    validation, test, the scheduler step on validation MAE, their rule (L1436), save_cv_checkpoint."""
    def cross_validation_training(param_grid=None, num_epochs=150, k=5, desired_fold=2):
        torch.manual_seed(0)
        model = torch.nn.Linear(3, 1)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        scheduler = ns["ReduceLROnPlateau"](optimizer, mode="min", factor=0.5, patience=5)
        train_losses, val_maes, test_maes, best_val = [], [], [], float("inf")
        for epoch in range(1, num_epochs + 1):
            out = ns["train_hierarchical"](loaders["train"], model, optimizer, None, epoch, show_plot=False)
            train_losses.append(out[0])
            val_mae = ns["test_hierarchical"](loaders["val"], model, None, epoch, show_plot=False)[0]
            test_mae = ns["test_hierarchical"](loaders["test"], model, None, epoch, show_plot=False)[0]
            val_maes.append(val_mae)
            test_maes.append(test_mae)
            scheduler.step(val_mae)
            if val_mae < best_val and test_mae < 5.5:
                best_val = val_mae
            ns["save_cv_checkpoint"]("unused", model, optimizer, scheduler, epoch, best_val, None, 2, None,
                                     train_losses, val_maes, test_maes, None)
        return "the loop ended by itself"
    return cross_validation_training


def test_p5_cap_stop_at_200_works_as_at_100(tmp_path, monkeypatch):
    """The released loop runs 150 epochs. At cap 100 the cap stop fires in train_hierarchical() of
    epoch 101, as before. In a rerun the loop gets 201 epochs and the same stop fires in epoch 201;
    with the released 150 the loop would end by itself, without a stop reason."""
    monkeypatch.setattr(torch, "save", torch.save)   # restored after the test
    real_save = torch.save
    loaders = {k: SimpleNamespace(dataset=[0] * n) for k, n in (("train", 6), ("val", 3), ("test", 4))}

    def train(loader, model, optimizer, criterion, epoch, show_plot=True):
        optimizer.zero_grad()
        model(torch.ones(1, 3)).pow(2).sum().backward()
        optimizer.step()
        return 1.0 / epoch, 1.0, 1.0, 0.5                         # training R2 0.5: no stall

    def test(loader, model, criterion, epoch=None, show_plot=True):
        mae = 10.0 - 0.01 * epoch if loader is loaders["val"] else 4.0   # validation keeps improving
        return mae, mae ** 2, 0.5, None, None, None

    def run(name, max_epochs, wrap):
        run_dir = tmp_path / name
        run_dir.mkdir()
        args = SimpleNamespace(resume=False, max_epochs=max_epochs, patience=20, max_steps=None, max_eval=None)
        ns = {"train_hierarchical": train, "test_hierarchical": test, "DataLoader": None,
              "ReduceLROnPlateau": torch.optim.lr_scheduler.ReduceLROnPlateau}
        hooks = seq.SeqLsoHooks(ns, args, run_dir, run_dir / "log.csv")
        hooks.start_process({"copy_sha256": "toy", "modules": {}})
        record = {}
        try:
            hooks.install()
            hooks.eval_loaders = {"val": loaders["val"], "test": loaders["test"]}
            fn = _seq_like_training(ns, loaders)
            fn = rc.run_past_the_cap(fn, max_epochs, record) if wrap else fn
            ended = fn(param_grid={}, num_epochs=seq.NUM_EPOCHS_RELEASED, k=5, desired_fold=2)
        except rg.StopTraining as stop:
            ended = str(stop)
        finally:
            torch.save = real_save
        return hooks, record, ended

    old, _, ended = run("cap100", 100, wrap=False)
    assert ended == old.stop_reason == "epoch cap 100" and len(old.hist["val_mae"]) == 100
    new, record, ended = run("cap200", 200, wrap=True)
    assert ended == new.stop_reason == "epoch cap 200" and record == {"released": 150, "used": 201}
    assert len(new.hist["val_mae"]) == 200 and new.best_epoch == 200
    assert [(p["first_epoch"], p["last_epoch"]) for p in new.processes] == [(1, 200)]
    assert list(pd.read_csv(tmp_path / "cap200" / "log.csv").epoch) == list(range(1, 201))
    bare, _, ended = run("bare", 200, wrap=False)                    # the released loop alone
    assert ended == "the loop ended by itself" and bare.stop_reason is None and len(bare.hist["val_mae"]) == 150


def test_p4_fit_rule_rerun_ends_after_epoch_200(tmp_path, monkeypatch):
    """Cell 190 runs the loop for 200 epochs. A rerun gets 201 loop epochs, so the fit rule's cap stop
    ends it in train() of epoch 201 with "epoch cap 200"; the released loop alone ends by itself
    after epoch 200 with no stop reason. At cap 100 nothing changes."""
    monkeypatch.setattr(torch, "save", torch.save)   # restored after the test
    monkeypatch.setattr(rr, "P4_INIT_PARAM_SUM", None)
    real_save = torch.save
    losses, vals = [50.0] * 201, [10.0 - 0.01 * k for k in range(201)]    # fits from epoch 1; val keeps improving

    def run(run_dir, max_epochs, wrap):
        run_dir.mkdir()
        ns = _scripted_ns(losses, vals)
        args = SimpleNamespace(resume=False, max_epochs=max_epochs, patience=20, max_steps=None, max_eval=None,
                               keep_periodic=False, stall_window=40, drop_stored_best=False)
        hooks = rr.FitRuleHooks(ns, args, run_dir, run_dir / "log.csv")
        hooks.train_ages = lambda: AGES_VAR100
        hooks.install()

        def cross_validation_training(param_grid=None, num_epochs=100):
            _relage_like_loop(ns, run_dir, num_epochs=num_epochs)
            return "the loop ended by itself"
        record = {}
        fn = rc.run_past_the_cap(cross_validation_training, max_epochs, record) if wrap else cross_validation_training
        try:
            ended = fn({"lr": 0.01}, num_epochs=200)                     # as cell 190 calls it
        except rg.StopTraining as stop:
            ended = str(stop)
        finally:
            torch.save = real_save
        return hooks, record, ended

    hooks, record, ended = run(tmp_path / "cap200", 200, wrap=True)
    assert ended == hooks.stop_reason == "epoch cap 200" and record == {"released": 200, "used": 201}
    assert len(hooks.hist["val_mae"]) == 200 and hooks.chosen_epoch() == hooks.best_epoch == 200
    assert hooks.summary()["stop_reason"] == "epoch cap 200" and hooks.summary()["fit_rule_best"]["epoch"] == 200
    assert list(pd.read_csv(tmp_path / "cap200" / "log.csv").epoch) == list(range(1, 201))
    hooks.check_best_checkpoint()
    bare, _, ended = run(tmp_path / "bare", 200, wrap=False)        # the released loop alone
    assert ended == "the loop ended by itself" and bare.stop_reason is None and len(bare.hist["val_mae"]) == 200
    old, _, ended = run(tmp_path / "cap100", 100, wrap=False)       # cap 100, as before
    assert ended == old.stop_reason == "epoch cap 100" and len(old.hist["val_mae"]) == 100


# ---------------------------------------------------------------- (d) P5 scoring of a rerun

def test_p5_summary_of_a_rerun(tmp_path, monkeypatch):
    """``final_eval`` of P5 on stubbed loaders and hooks (the copy is not needed): in the mode,
    possibly_capped starts at epoch 190, the summary has the cap200_rerun record, and the timing is
    scaled to 200 epochs. The same scoring without the mode keeps 90 and 100."""
    val_ids, test_ids = ["v0", "v1", "v2"], ["t0", "t1", "t2", "t3"]
    folds = pd.DataFrame({"dataset": ["A"] * 3 + ["B", "B", "C", "C"]}, index=val_ids + test_ids)
    monkeypatch.setattr(rg, "kaggle_lso_folds", lambda: folds)
    monkeypatch.setattr(torch, "save", torch.save)
    monkeypatch.setattr(torch, "load", torch.load)

    def score(chosen, mode):
        val, test = [5.0] * 200, [6.0] * 200
        val[chosen - 1], test[chosen - 1] = 3.0, 4.0
        args = SimpleNamespace(lso_fold=0, arm="real", tag="_cap200" if mode else "", lso_smoke=False, max_eval=None,
                               max_steps=None, max_epochs=200 if mode else 100, patience=20, order="spartan",
                               graph="blocked")
        out = tmp_path / f"out_{chosen}_{mode}"
        out.mkdir()
        made = [{"ids": ["r0", "r1"], "age": np.array([30.0, 40.0]), "loader": "train"},
                {"ids": val_ids, "age": np.array([20.0, 50.0, 60.0]), "loader": "val"},
                {"ids": test_ids, "age": np.array([25.0, 35.0, 45.0, 55.0]), "loader": "test"}]
        model = torch.nn.Linear(1, 1)
        torch.save(model.state_dict(), out / "ours_best_val.pth")

        def orig_test(loader, model, criterion, epoch=None, show_plot=True):   # the authors' test_hierarchical
            m, mae = (made[1], val[chosen - 1]) if loader == "val" else (made[2], test[chosen - 1])
            return mae, mae ** 2, 0.5, m["age"], m["age"] + mae, None
        hooks = SimpleNamespace(stop_reason="epoch cap 200", best_path=out / "ours_best_val.pth",
                                hist={"val_mae": val, "test_mae": test, "train_r2": [0.5] * 200},
                                check_best_checkpoint=lambda: None, model=model, orig_test=orig_test,
                                summary=lambda: {}, best_epoch=chosen, best_sha256="toy", processes=[],
                                timing=[{"epoch": 1, "n_train": 2, "n_val": 3, "n_test": 4, "train_s": 1.0,
                                         "val_s": 0.3, "test_s": 0.4}], first_epoch_t=None, log_csv=out / "log.csv")
        with rc.cap200_mode("graphage_seq_lso") if mode else contextlib.nullcontext():
            lso = seq.SeqLso({"device": "cpu"}, args, out)
            if mode:
                lso.loop.update(released=150, used=201)        # as the wrapped final call records it
            lso._check_rows = lambda: (made[0], made[1], made[2], val_ids, test_ids)
            lso.check_degree_buffers = lambda model: {}
            s = lso.final_eval(hooks, {"t_start": 0.0})
        assert json.loads((out / f"summary_{lso.name}.json").read_text()) == json.loads(json.dumps(s, default=float))
        return s

    for chosen, capped in ((195, True), (190, True), (185, False)):
        s = score(chosen, mode=True)
        assert s["chosen_epoch"] == chosen and s["possibly_capped"] is capped and not s["smoke"]
        assert s["tag"] == "_cap200" and s["max_epochs"] == 200 and s["timing"]["epochs_cap"] == 200
        assert s["cap200_rerun"] == {"rule": rc.RULE_REF, "max_epochs": 200,
                                     "authors_loop_epochs": {"released": 150, "used": 201},
                                     "possibly_capped_from_epoch": 190, "script": "run_cap200.py",
                                     "script_sha256": seq.text_sha256(Path(rc.__file__))}
    s = score(185, mode=False)                                          # the runner alone, as before
    assert s["possibly_capped"] is True and s["timing"]["epochs_cap"] == 100 and "cap200_rerun" not in s
    _assert_restored()


# ---------------------------------------------------------------- (e) P4 end to end on a toy copy

AFTER_LOOP = "            open('after_loop.txt', 'w').write('the code after the loop ran')\n"


def test_p4_rerun_end_to_end_on_a_toy_copy(tmp_path, monkeypatch):
    """A toy rerun, with cap 4 and cell 190's loop of 4 epochs standing for 200 and 200: a protocol
    run (outputs in results/ with the tag); its loop gets one more epoch, so the cap stop ends it and
    the code after the loop never runs; rescoring and the guards work as in other runs."""
    _, _, run_main = _toy_runner(tmp_path, monkeypatch, num_epochs=4, after_loop=AFTER_LOOP)
    real_save = torch.save
    monkeypatch.setattr(rc, "CAP200_MAX_EPOCHS", 4)
    monkeypatch.setattr(rr, "cuda_available", lambda: True)
    monkeypatch.setattr(rr, "PROTOCOL_DEVICE", "cpu")  # CPU only in tests
    out, run_dir = tmp_path / "out", tmp_path / "runs" / "relage_lso_f0_none_cap200"
    args = ["relage_lso", "--need-ram", "0.01", "--need-ram-start", "0.01", "--lso-fold", "0", "--arm", "none",
            "--tag", "_cap200", "--max-epochs", "4"]
    rc.main(args)
    _assert_restored()
    s = json.loads((out / "summary_f0_none_cap200.json").read_text())
    assert {p.name for p in out.iterdir()} == {"summary_f0_none_cap200.json", "train_log_f0_none_cap200.csv",
                                                "predictions_f0_none_cap200.csv.gz"}
    assert not s["smoke"] and s["tag"] == "_cap200" and s["max_epochs"] == 4 and s["patience"] == rg.LSO_PATIENCE
    assert s["epochs_run"] == 4 and s["stop_reason"] == "epoch cap 4" and Path(s["run_dir"]) == run_dir.resolve()
    assert s["cap200_rerun"]["authors_loop_epochs"] == {"released": 4, "used": 5}
    assert s["cap200_rerun"]["possibly_capped_from_epoch"] == 4 - rc.CAPPED_MARGIN and s["possibly_capped"]
    assert s["timing"]["epochs_cap"] == 4 and s["max_abs_diff_vs_log"] <= rr.MAX_RESCORE_DIFF
    assert not (run_dir / "after_loop.txt").exists()                     # the loop never ended by itself
    log = (run_dir / "log.txt").read_text(encoding="utf-8")
    assert "the authors' loop gets 5 epochs instead of 4" in log and "without the runner's stop" not in log
    with pytest.raises(SystemExit, match="this run is finished"):        # no overwrite
        rc.main(args)
    rc.main([*args, "--resume", "--rescore"])                            # replays 4 epochs, stops at the cap again
    r = json.loads((out / "summary_f0_none_cap200.json").read_text())
    assert r["rescored"] and r["stop_reason"] == "epoch cap 4" and r["test_mae"] == pytest.approx(s["test_mae"])
    assert r["cap200_rerun"] == s["cap200_rerun"] and r["previous_run"]["timing"] == s["timing"]
    # the runner alone: a 4-epoch cap is a smoke run, and the same loop ends by itself as before
    torch.save = real_save        # a fresh process: the rescore left its replaying torch.save wrapper in place
    smoke_dir = tmp_path / "smoke"
    run_main("--lso-fold", "0", "--arm", "none", "--max-epochs", "4", "--max-eval", "5", "--run-dir", str(smoke_dir))
    sm = json.loads((smoke_dir / "summary_f0_none.json").read_text())
    assert sm["smoke"] and sm["stop_reason"] is None and "cap200_rerun" not in sm
    assert (smoke_dir / "after_loop.txt").exists()
    # protocol reruns need CUDA
    monkeypatch.setattr(rr, "cuda_available", lambda: False)
    with pytest.raises(SystemExit, match="need CUDA"):
        rc.main(["relage_lso", "--lso-fold", "1", "--arm", "real", "--tag", "_cap200", "--max-epochs", "4"])
    # a tagged summary this script did not write (e.g. run_relage.py --tag _cap200 at cap 100) is left alone
    (out / "summary_f1_real_cap200.json").write_text(json.dumps({"max_epochs": 100}))
    with pytest.raises(SystemExit, match="this script did not write it"):
        rc.main(["relage_lso", "--lso-fold", "1", "--arm", "real", "--tag", "_cap200", "--max-epochs", "4",
                 "--resume"])
    _assert_restored()


# ---------------------------------------------------------------- (f) P5's lock

def test_p5_lock_counts_a_live_rerun_of_this_script(tmp_path):
    holder = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "run_cap200.py",
                               "graphage_seq_lso", "--lso-fold", "4", "--arm", "none", "--tag", "_cap200"])
    try:
        time.sleep(0.5)
        assert rc.holder_runs_this_script(holder.pid, "graphage_seq_lso", 4, "none")
        assert not rc.holder_runs_this_script(holder.pid, "graphage_seq_lso", 4, "real")     # another arm
        assert not rc.holder_runs_this_script(holder.pid, "graphage_seq_lso", 0, "none")     # another fold
        assert not rc.holder_runs_this_script(holder.pid, "relage_lso", 4, "none")           # another runner
        assert not rc.holder_runs_this_script(os.getpid(), "graphage_seq_lso", 4, "none")    # not this script
        assert not rc.holder_runs_this_script(999999, "graphage_seq_lso", 4, "none")         # no such process
        assert rc.seq_lock_holder(holder.pid, 4, "none") and not rc.seq_lock_holder(holder.pid, init_check=True)
        assert not seq.lock_holder_is_this_run(holder.pid, 4, "none")    # P5's own check does not know this script
        lock = tmp_path / ".lock"
        lock.write_text(str(holder.pid))
        with rc.cap200_mode("graphage_seq_lso"):
            with pytest.raises(SystemExit, match="in use by process"):
                with seq.run_lock(tmp_path, 4, "none"):
                    pass
            with seq.run_lock(tmp_path, 0, "real"):                     # another run: the lock is stale for it
                assert lock.read_text() == str(os.getpid())
        assert not lock.exists()
        _assert_restored()
    finally:
        holder.kill()
        holder.wait()
