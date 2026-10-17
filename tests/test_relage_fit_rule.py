"""More tests of the P4 fit rule in third_party/run_relage.py (protocol_p1.md section 8, 2026-10-16
13:56 and 15:12), written in review wf_f70159da-2fa.

Toy data on the CPU only. They reuse the helpers of tests/test_relage_lso.py and compare every
interrupted and resumed run with an uninterrupted one, at every epoch boundary, and with the
protocol text applied by brute force. They also cover a repeated --drop-stored-best after a kill,
a NaN training R2 in the stall window and the initial-weight check on resume.
"""
import json
import math
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

AGENT = Path(__file__).resolve().parents[1]
for p in ("src", "third_party", "tests"):
    sys.path.insert(0, str(AGENT / p))
import run_graphage as rg  # noqa: E402
import run_relage as rr  # noqa: E402
import test_relage_lso as T  # noqa: E402

VAR = 100.0
AGES = T.AGES_VAR100
N = 200


class Crash(Exception):
    """A kill in the middle of an epoch (after training, before validation)."""


def losses_from_r2(r2):
    return [VAR * (1.0 - r) for r in r2]


def pad(seq, n=N, fill=None):
    seq = list(seq)
    return seq + [seq[-1] if fill is None else fill] * (n - len(seq))


def make_ns(losses, vals, crash_at=None):
    ns = T._scripted_ns(losses, vals)
    if crash_at is not None:
        inner = ns["test2"]

        def test2(loader, model, crit, gender=None, epoch=None):
            if epoch == crash_at:
                raise Crash(f"killed in epoch {epoch}")
            return inner(loader, model, crit, gender, epoch)
        ns["test2"] = test2
    return ns


def run(run_dir, r2, vals, *, resume=False, max_epochs=100, patience=3, W=None, drop=False, crash_at=None,
        hooks_cls=None):
    hooks_cls = hooks_cls or rr.FitRuleHooks
    run_dir.mkdir(exist_ok=True, parents=True)
    real_save = torch.save
    ns = make_ns(pad(losses_from_r2(r2)), pad(vals), crash_at)
    args = SimpleNamespace(resume=resume, max_epochs=max_epochs, patience=patience, max_steps=None, max_eval=None,
                           keep_periodic=False, stall_window=W, drop_stored_best=drop)
    hooks = hooks_cls(ns, args, run_dir, run_dir / "log.csv")
    if isinstance(hooks, rr.FitRuleHooks):
        hooks.train_ages = lambda: AGES
    hooks.install()
    try:
        T._relage_like_loop(ns, run_dir, num_epochs=N)
        outcome = ("loop ended", None)
    except rr.StopStall as e:
        outcome = ("stall", str(e))
    except rg.StopTraining as e:
        outcome = ("stop", str(e))
    except Crash as e:
        outcome = ("crash", str(e))
    finally:
        torch.save = real_save
    return hooks, outcome


def snap(run_dir, hooks, outcome):
    bp = run_dir / "ours_best_val.pth"
    best = torch.load(bp, weights_only=True) if bp.exists() else None
    last = torch.load(run_dir / "ours_last.pth", weights_only=True) if (run_dir / "ours_last.pth").exists() else None
    return {"outcome": outcome, "stop_reason": hooks.stop_reason, "val": list(hooks.hist["val_mae"]),
            "loss": list(hooks.hist["train_loss"]), "best_epoch": hooks.best_epoch, "chosen": hooks.chosen_epoch(),
            "ours_best": hooks.ours_best, "best": best, "last_model": None if last is None else last["model"],
            "last_epoch": None if last is None else last["epoch"]}


def same_float_list(a, b):
    return len(a) == len(b) and all((x == y) or (isinstance(x, float) and isinstance(y, float)
                                                 and math.isnan(x) and math.isnan(y)) for x, y in zip(a, b))


def assert_same(full, part, where):
    assert full["outcome"] == part["outcome"], (where, full["outcome"], part["outcome"])
    assert full["stop_reason"] == part["stop_reason"], (where, full["stop_reason"], part["stop_reason"])
    assert same_float_list(full["val"], part["val"]), where
    assert same_float_list(full["loss"], part["loss"]), where
    assert full["best_epoch"] == part["best_epoch"] and full["chosen"] == part["chosen"], (
        where, full["best_epoch"], part["best_epoch"], full["chosen"], part["chosen"])
    assert full["ours_best"] == part["ours_best"] or (math.isinf(full["ours_best"]) and math.isinf(part["ours_best"]))
    assert (full["best"] is None) == (part["best"] is None), where
    if full["best"] is not None:
        for k in full["best"]:
            assert torch.equal(full["best"][k], part["best"][k]), (where, k)
    assert full["last_epoch"] == part["last_epoch"], where
    for k in full["last_model"]:
        assert torch.equal(full["last_model"][k], part["last_model"][k]), (where, k)


# Scenarios: (training R2 per epoch, validation MAE per epoch, patience, W, cap)
NAN = float("nan")
SCEN = {
    # F = 4; the global val minimum is epoch 1 (as fold 0 real); patience 3
    "A_f4_min_at_1": ([-0.5] * 3 + [0.5] * 60, [1.0, 5, 5, 4, 3.5, 3.0, 3.2, 3.3, 3.4, 3.1] + [3.5] * 50, 3, None, 100),
    # R2 exactly 0 in epochs 5-7, F = 8; val falls before F; ties after F (first minimum = F)
    "B_r2_zero_then_ties": ([-0.5] * 4 + [0.0] * 3 + [0.5] * 60, [9, 8, 7, 6, 5, 4, 3] + [6.0] * 60, 3, None, 100),
    # F = 3, later dips (R2 <= 0) stay eligible; best 5
    "C_dips_after_F": ([-1, -1, 0.2, -0.1, -0.1, 0.3] + [0.3] * 60, [1, 2, 3, 2.5, 2.4, 2.6] + [2.7] * 60, 3, None, 100),
    # stall: R2 <= 0 (incl. exact 0) in each of epochs 1-6, R2 > 0 from 7 (F > W)
    "D_stall_F_after_W": ([-0.5, 0, 0, -0.5, 0, 0] + [0.5] * 60, [5.0] * 66, 3, 6, 100),
    # W = 6, F = 6: no stall
    "E_F_equals_W": ([-0.5] * 5 + [0.5] * 60, [5.0] * 5 + [4, 3, 3.5, 3.6, 3.7, 3.8] + [4.0] * 60, 3, 6, 100),
    # NaN validation MAE at F and after; best = first finite minimum
    "G_nan_val": ([-0.5, -0.5] + [0.5] * 60, [1, 2, NAN, 3, NAN, 2.5, 2.5, 4, 4, 4] + [4.0] * 60, 3, None, 100),
    # protocol-like: W = 40, patience 20, F = 16 (as E), best after F at 30, stop before 51
    "H_protocol_like": ([-0.3] * 15 + [0.1] * 100, [20 - 0.5 * i for i in range(10)] + [20.0] * 5 + [19.0 - 0.01 * i
                        for i in range(15)] + [19.5] * 80, 20, 40, 100),
    # cap reached while val keeps falling (F = 2), cap 25
    "I_cap": ([-0.5] + [0.5] * 60, [10 - 0.1 * i for i in range(60)], 3, None, 25),
    # stall at W = 40 exactly
    "J_stall_40": ([-0.01] * 40 + [0.5] * 60, [5.0] * 100, 20, 40, 100),
    # tiny positive R2 at F (1e-12), equal val values before and at F
    "K_tiny_positive": ([-0.5, -0.5, 1e-12] + [-0.1] * 60, [3.0, 3.0, 3.0, 3.0, 2.9] + [3.5] * 60, 3, None, 100),
}


@pytest.fixture(autouse=True)
def _no_init_check(monkeypatch):
    monkeypatch.setattr(torch, "save", torch.save)
    monkeypatch.setattr(rr, "P4_INIT_PARAM_SUM", None)


def reference(r2, vals, patience, W, cap):
    """The protocol text (15:12) applied by brute force: (stop kind, epochs run, chosen epoch)."""
    e = 1
    while True:
        done = e - 1
        if W and e > W and all(x <= 0 for x in r2[:W]):
            kind = "stall"
            break
        if e > cap:
            kind = "cap"
            break
        F = next((i + 1 for i in range(done) if r2[i] > 0), None)
        if F is not None:
            cand = [(vals[i], i + 1) for i in range(F - 1, done) if not math.isnan(vals[i])]
            if cand:
                m = min(v for v, _ in cand)
                best = min(i for v, i in cand if v == m)
                if done - best >= patience:
                    kind = "patience"
                    break
        e += 1
    done = e - 1
    F = next((i + 1 for i in range(done) if r2[i] > 0), None)
    chosen = None
    if F is not None and kind != "stall":
        cand = [(vals[i], i + 1) for i in range(F - 1, done) if not math.isnan(vals[i])]
        if cand:
            m = min(v for v, _ in cand)
            chosen = min(i for v, i in cand if v == m)
    return kind, done, chosen


@pytest.mark.parametrize("name", list(SCEN))
def test_uninterrupted_matches_the_protocol_reference(tmp_path, name):
    r2, vals, pat, W, cap = SCEN[name]
    r2, vals = pad(r2), pad(vals)
    hooks, outcome = run(tmp_path / "full", r2, vals, patience=pat, W=W, max_epochs=cap)
    kind, done, chosen = reference(r2, vals, pat, W, cap)
    got_kind = {"stall": "stall"}.get(outcome[0]) or ("cap" if "epoch cap" in outcome[1] else "patience")
    assert (got_kind, len(hooks.hist["val_mae"])) == (kind, done), (name, outcome, kind, done)
    if kind != "stall":
        assert hooks.chosen_epoch() == hooks.best_epoch == chosen, (name, hooks.chosen_epoch(), hooks.best_epoch, chosen)
    else:
        assert not (tmp_path / "full" / "ours_best_val.pth").exists() or hooks.best_epoch is not None


@pytest.mark.parametrize("name", list(SCEN))
def test_resume_at_every_epoch_boundary_equals_uninterrupted(tmp_path, name):
    r2, vals, pat, W, cap = SCEN[name]
    r2, vals = pad(r2), pad(vals)
    h, o = run(tmp_path / "full", r2, vals, patience=pat, W=W, max_epochs=cap)
    full = snap(tmp_path / "full", h, o)
    n = len(full["val"])
    for c in range(1, n + 1):
        d = tmp_path / f"crash{c}"
        h1, o1 = run(d, r2, vals, patience=pat, W=W, max_epochs=cap, crash_at=c)
        assert o1[0] == "crash", (name, c, o1)
        h2, o2 = run(d, r2, vals, patience=pat, W=W, max_epochs=cap, resume=True)
        assert_same(full, snap(d, h2, o2), (name, "crash", c))
        h3, o3 = run(d, r2, vals, patience=pat, W=W, max_epochs=cap, resume=True)   # resume a finished run
        assert_same(full, snap(d, h3, o3), (name, "resume-after-end", c))
        assert h3.timing == []
    # the cap as an interruption (stop before epoch k + 1, then resume with the protocol cap)
    for k in range(1, n):
        d = tmp_path / f"cap{k}"
        run(d, r2, vals, patience=pat, W=W, max_epochs=k)
        h2, o2 = run(d, r2, vals, patience=pat, W=W, max_epochs=cap, resume=True)
        assert_same(full, snap(d, h2, o2), (name, "cap", k))


@pytest.mark.parametrize("name", ["A_f4_min_at_1", "H_protocol_like", "C_dips_after_F"])
def test_two_kills_then_resume(tmp_path, name):
    r2, vals, pat, W, cap = SCEN[name]
    r2, vals = pad(r2), pad(vals)
    h, o = run(tmp_path / "full", r2, vals, patience=pat, W=W, max_epochs=cap)
    full = snap(tmp_path / "full", h, o)
    n = len(full["val"])
    rnd = random.Random(0)
    pairs = {(a, b) for a, b in ((rnd.randint(1, n), rnd.randint(1, n)) for _ in range(12)) if a < b}
    for a, b in sorted(pairs):
        d = tmp_path / f"k{a}_{b}"
        run(d, r2, vals, patience=pat, W=W, max_epochs=cap, crash_at=a)
        _, o2 = run(d, r2, vals, patience=pat, W=W, max_epochs=cap, crash_at=b, resume=True)
        assert o2[0] == "crash"
        h3, o3 = run(d, r2, vals, patience=pat, W=W, max_epochs=cap, resume=True)
        assert_same(full, snap(d, h3, o3), (name, a, b))


def test_random_sequences_match_the_reference(tmp_path):
    """Function level: fit_stall_reason + fit_early_stop, epoch by epoch, vs the brute-force reference."""
    rnd = random.Random(1)
    for trial in range(3000):
        n = 120
        f = rnd.randint(1, 70)
        r2 = [rnd.choice([-0.5, 0.0, -1e-9]) for _ in range(f - 1)] + [rnd.choice([0.5, 1e-9])] + [
            rnd.choice([-0.2, 0.0, 0.3]) for _ in range(n - f)]
        vals = [rnd.choice([1.0, 2.0, 3.0, NAN]) if rnd.random() < 0.1 else rnd.choice([1.0, 2.0, 3.0, 4.0])
                for _ in range(n)]
        pat = rnd.randint(1, 25)
        W = rnd.choice([None, 5, 20, 40, 60])
        cap = rnd.choice([30, 100])
        kind, done, chosen = reference(r2, vals, pat, W, cap)
        e = 1
        while True:
            if rr.fit_stall_reason(r2[:e - 1], e, W):
                gk = "stall"
                break
            reason = rr.fit_early_stop(vals[:e - 1], r2[:e - 1], e, cap, pat)
            if reason:
                gk = "cap" if reason.startswith("epoch cap") else "patience"
                break
            e += 1
        got_chosen = rr.fit_best_epoch(vals[:e - 1], r2[:e - 1]) if gk != "stall" else None
        assert (gk, e - 1, got_chosen) == (kind, done, chosen), (trial, r2, vals, pat, W, cap)


def test_random_sequences_hooks_level(tmp_path):
    """Hooks level (real FitRuleHooks in the toy loop) on random sequences, plus one kill and resume each."""
    rnd = random.Random(2)
    for trial in range(25):
        f = rnd.randint(1, 15)
        r2 = [rnd.choice([-0.5, 0.0]) for _ in range(f - 1)] + [0.5] + [rnd.choice([-0.2, 0.0, 0.3]) for _ in range(80)]
        vals = [rnd.choice([1.0, 2.0, 3.0, 4.0, NAN if rnd.random() < 0.1 else 2.5]) for _ in range(len(r2))]
        pat, W, cap = rnd.randint(1, 6), rnd.choice([None, 4, 10]), rnd.choice([15, 40])
        r2, vals = pad(r2), pad(vals)
        h, o = run(tmp_path / f"t{trial}_full", r2, vals, patience=pat, W=W, max_epochs=cap)
        kind, done, chosen = reference(r2, vals, pat, W, cap)
        gk = "stall" if o[0] == "stall" else ("cap" if "epoch cap" in o[1] else "patience")
        assert (gk, len(h.hist["val_mae"])) == (kind, done), (trial, r2[:done + 1], vals[:done + 1], pat, W, cap, o)
        if kind != "stall":
            assert h.best_epoch == h.chosen_epoch() == chosen, (trial, h.best_epoch, h.chosen_epoch(), chosen)
        full = snap(tmp_path / f"t{trial}_full", h, o)
        c = rnd.randint(1, max(1, done))
        d = tmp_path / f"t{trial}_c{c}"
        run(d, r2, vals, patience=pat, W=W, max_epochs=cap, crash_at=c)
        h2, o2 = run(d, r2, vals, patience=pat, W=W, max_epochs=cap, resume=True)
        assert_same(full, snap(d, h2, o2), (trial, c))


def test_fold0_epoch1_never_chosen_after_drop_at_every_old_stop(tmp_path):
    """Old-rule run (RelAgeHooks, like fold 0 real) stopped after k epochs, all with R2 <= 0, then resumed
    under the fit rule with --drop-stored-best: equals an uninterrupted fit-rule run; epoch 1 never chosen."""
    r2 = pad([-1.45, -1.0, -0.55, -0.24, -0.09, -0.03, -0.02, -0.01, -0.03, -0.03, -0.01, 0.02] + [0.05] * 60)
    vals = pad([18.9, 19.0, 19.6, 20.3, 21.3, 22.1, 22.6, 22.8, 22.9, 23.0, 22.0, 21.0, 20.5, 20.0, 20.2]
               + [20.4] * 60)
    pat, W = 20, 40
    h, o = run(tmp_path / "full", r2, vals, patience=pat, W=W)
    full = snap(tmp_path / "full", h, o)
    assert full["chosen"] != 1 and full["chosen"] >= 12
    for k in range(1, 12):              # F = 12: every old stop before F
        d = tmp_path / f"old{k}"
        old, oo = run(d, r2, vals, patience=pat, max_epochs=k, hooks_cls=rr.RelAgeHooks)
        assert old.best_epoch == 1
        with pytest.raises(rr.FitRuleError):
            run(d, r2, vals, patience=pat, W=W, resume=True)                # no flag: refused
        assert (d / "ours_best_val.pth").exists()
        h2, o2 = run(d, r2, vals, patience=pat, W=W, resume=True, drop=True)
        assert h2.dropped_best["epoch"] == 1
        assert_same(full, snap(d, h2, o2), ("drop", k))
        h3, o3 = run(d, r2, vals, patience=pat, W=W, resume=True, drop=True)   # flag repeated: no-op
        assert_same(full, snap(d, h3, o3), ("drop-again", k))
        assert h3.dropped_best == h2.dropped_best


def test_drop_then_kill_before_the_next_epoch_end(tmp_path):
    """--drop-stored-best moves the file, then the process is killed before ours_last.pth is rewritten."""
    r2 = pad([-0.5] * 9 + [-0.1, 0.2] + [0.2] * 60)
    vals = pad([1.0] + [5.0] * 8 + [6.0, 4.0, 3.0, 3.5, 3.6, 3.7, 3.8] + [4.0] * 60)
    h, o = run(tmp_path / "full", r2, vals, patience=3, W=40)
    full = snap(tmp_path / "full", h, o)
    d = tmp_path / "old"
    run(d, r2, vals, patience=100, max_epochs=9, hooks_cls=rr.RelAgeHooks)
    h1, o1 = run(d, r2, vals, patience=3, W=40, resume=True, drop=True, crash_at=10)
    assert o1[0] == "crash" and (d / "ours_best_val_dropped_epoch1.pth").exists()
    first_drop = dict(h1.dropped_best)
    h2, o2 = run(d, r2, vals, patience=3, W=40, resume=True, drop=True)
    assert_same(full, snap(d, h2, o2), "drop-kill-resume")
    # the record of where the dropped file went (moved_to) survives the second resume
    assert h2.dropped_best == first_drop and first_drop["moved_to"] == "ours_best_val_dropped_epoch1.pth"


def test_drop_refuses_a_best_file_that_is_not_the_recorded_one(tmp_path):
    """A stored best file that ours_last.pth did not record (a stop between the two saves) is not moved."""
    r2 = pad([-0.5] * 9 + [0.2] * 60)
    vals = pad([1.0] + [5.0] * 70)
    d = tmp_path / "old"
    run(d, r2, vals, patience=100, max_epochs=9, hooks_cls=rr.RelAgeHooks)
    torch.save({"w": torch.zeros(1)}, d / "ours_best_val.pth")
    with pytest.raises(rr.FitRuleError, match="not moved"):
        run(d, r2, vals, patience=3, W=40, resume=True, drop=True)
    assert (d / "ours_best_val.pth").exists() and not (d / "ours_best_val_dropped_epoch1.pth").exists()
    # and a kept dropped file is never overwritten
    run(tmp_path / "old2", r2, vals, patience=100, max_epochs=9, hooks_cls=rr.RelAgeHooks)
    (tmp_path / "old2" / "ours_best_val_dropped_epoch1.pth").write_bytes(b"kept")
    with pytest.raises(rr.FitRuleError, match="not overwritten"):
        run(tmp_path / "old2", r2, vals, patience=3, W=40, resume=True, drop=True)
    assert (tmp_path / "old2" / "ours_best_val_dropped_epoch1.pth").read_bytes() == b"kept"


def test_init_sum_is_checked_on_resume_before_restore(tmp_path, monkeypatch):
    torch.manual_seed(0)
    want = float(sum(p.detach().double().sum() for p in torch.nn.Linear(3, 1).parameters()))
    monkeypatch.setattr(rr, "P4_INIT_PARAM_SUM", want)
    r2, vals, pat, W, cap = SCEN["A_f4_min_at_1"]
    r2, vals = pad(r2), pad(vals)
    h, o = run(tmp_path / "full", r2, vals, patience=pat)
    run(tmp_path / "s", r2, vals, patience=pat, crash_at=5)
    h2, o2 = run(tmp_path / "s", r2, vals, patience=pat, resume=True)   # the restored weights differ from init
    assert h2.init_check["equal"] and h2.init_check["param_sum"] == want
    assert_same(snap(tmp_path / "full", h, o), snap(tmp_path / "s", h2, o2), "init-resume")


def test_nan_training_loss_in_the_window(tmp_path):
    """NaN training loss -> NaN R2 inside the stall window (the authors' r2_score would raise first)."""
    r2 = pad([-0.5, NAN, -0.5, -0.5, -0.5] + [-0.5] * 60)
    vals = pad([5.0] * 70)
    h, o = run(tmp_path / "nan", r2, vals, patience=3, W=5, max_epochs=20)
    assert o[0] == "stall" and len(h.hist["val_mae"]) == 5, o


def test_inf_training_loss_counts_as_not_fitting(tmp_path):
    r2 = pad([-0.5, -math.inf, -0.5, -0.5, -0.5] + [-0.5] * 60)
    h, o = run(tmp_path / "inf", r2, pad([5.0] * 70), patience=3, W=5, max_epochs=20)
    assert o[0] == "stall" and len(h.hist["val_mae"]) == 5


def test_authors_r2_score_raises_on_nan_predictions():
    from sklearn.metrics import r2_score
    with pytest.raises(ValueError):
        r2_score(np.array([1.0, 2.0, 3.0], dtype=np.float32), np.array([1.0, np.nan, 3.0], dtype=np.float32))


def test_r2_formula_matches_printed_r2_of_fold0_real():
    rec = json.loads((AGENT / "results/third_party/relage_lso/history_f0_real_stalled_10epoch.json").read_text())
    loss, printed = rec["history"]["train_loss"], rec["train_r2"][:len(rec["history"]["train_loss"])]
    var = loss[0] / (1 - printed[0])
    ours = rr.train_r2_series(loss, var)
    assert max(abs(a - b) for a, b in zip(ours, printed)) < 1e-5
    assert all(math.copysign(1, a) == math.copysign(1, b) for a, b in zip(ours, printed))


def test_W_from_the_real_within_study_check():
    assert rr.stall_window_from_check() == 40
    assert rr.WITHIN_CHECK_EPOCHS == 40 and (rr.FIT_STALL_MIN, rr.FIT_STALL_MARGIN) == (40, 20)


def test_stall_window_check_edge_values(tmp_path):
    p = tmp_path / "c.json"
    for e, want in ((16, 40), (20, 40), (21, 41), (40, 60), (16.0, 40)):
        p.write_text(json.dumps({"epochs_run": 40, "first_epoch_train_r2_positive": e}))
        assert rr.stall_window_from_check(p) == want, e
    for e in (41, None):
        p.write_text(json.dumps({"epochs_run": 40, "first_epoch_train_r2_positive": e}))
        with pytest.raises(rr.FitRuleError):
            rr.stall_window_from_check(p)
    p.write_text(json.dumps({"epochs_run": 40}))
    with pytest.raises(rr.FitRuleError):
        rr.stall_window_from_check(p)


def test_write_stalled_never_overwrites_and_main_refuses(tmp_path, monkeypatch):
    real_save = torch.save
    ns = T._scripted_ns([150.0] * 20, [5.0] * 20)
    hooks = T._fit_hooks(ns, tmp_path, stall_window=3)
    try:
        with pytest.raises(rr.StopStall):
            T._relage_like_loop(ns, tmp_path, num_epochs=20)
    finally:
        torch.save = real_save
    lso = T._lso(monkeypatch, tmp_path, stall_window=3)
    (tmp_path / "stalled_f0_real_t.json").write_text("{\"old\": true}")
    with pytest.raises(RuntimeError, match="not overwritten"):
        lso.write_stalled(hooks, {})
    assert json.loads((tmp_path / "stalled_f0_real_t.json").read_text()) == {"old": True}


@pytest.mark.parametrize("kill_at_best", [1, 2])
def test_kill_between_the_best_save_and_the_last_save(tmp_path, monkeypatch, kill_at_best):
    """Kill right after ours_best_val.pth is written, before ours_last.pth (the k-th improving epoch >= F)."""
    r2, vals, pat, W, cap = SCEN["A_f4_min_at_1"]       # improving epochs >= F: 4, 5, 6
    r2, vals = pad(r2), pad(vals)
    h, o = run(tmp_path / "full", r2, vals, patience=pat)
    full = snap(tmp_path / "full", h, o)
    d = tmp_path / "s"
    orig, calls = rr.file_sha256, {"n": 0}

    def sha(path):
        calls["n"] += 1
        if calls["n"] == kill_at_best:
            raise Crash("killed between the two saves")
        return orig(path)
    monkeypatch.setattr(rr, "file_sha256", sha)
    _, o1 = run(d, r2, vals, patience=pat)
    assert o1[0] == "crash"
    monkeypatch.setattr(rr, "file_sha256", orig)
    if kill_at_best == 1:     # no best recorded yet: the stale file is rewritten when that epoch is recomputed
        h2, o2 = run(d, r2, vals, patience=pat, resume=True)
        assert_same(full, snap(d, h2, o2), "kill-between-first")
    else:                     # a recorded best: the resume refuses (start again under a new tag)
        with pytest.raises(RuntimeError, match="cannot be resumed safely"):
            run(d, r2, vals, patience=pat, resume=True)


def test_main_end_to_end_scores_the_fit_rule_epoch_and_resumes(tmp_path, monkeypatch):
    """main() + FitRuleHooks + final_eval on the toy copy, with a scripted training R2 (epoch 1 never fits)."""
    _, _, run_main = T._toy_runner(tmp_path, monkeypatch)
    monkeypatch.setattr(rr, "FIT_RULE", True)
    monkeypatch.setattr(rr, "train_r2_series", lambda tl, var: [(-0.5 if i == 0 else 0.5) for i in range(len(tl))])
    run_dir = tmp_path / "run"
    smoke = ["--lso-fold", "0", "--arm", "none", "--order", str(tmp_path / "order.txt"), "--max-eval", "5",
             "--run-dir", str(run_dir)]
    run_main(*smoke, "--max-epochs", "3")
    s = json.loads((run_dir / "summary_f0_none.json").read_text())
    log = __import__("pandas").read_csv(run_dir / "train_log_f0_none.csv")
    v = list(log.val_mae)
    want = 2 + int(np.argmin(v[1:]))
    assert s["chosen_epoch"] == want == s["best_checkpoint"]["epoch"] and s["chosen_epoch"] != 1
    assert s["max_abs_diff_vs_log"] < 1e-4 and s["selection"]["fit_rule"]["first_fit_epoch"] == 2
    pred = __import__("pandas").read_csv(run_dir / "predictions_f0_none.csv.gz")
    assert set(pred.epoch) == {want}
    run_main(*smoke, "--max-epochs", "4", "--resume")
    s2 = json.loads((run_dir / "summary_f0_none.json").read_text())
    v2 = list(__import__("pandas").read_csv(run_dir / "train_log_f0_none.csv").val_mae)
    assert v2[:3] == v and s2["chosen_epoch"] == 2 + int(np.argmin(v2[1:])) == s2["best_checkpoint"]["epoch"]
    assert s2["max_abs_diff_vs_log"] < 1e-4


def test_main_drop_stored_best_needs_an_existing_last_checkpoint(tmp_path, monkeypatch):
    """--resume --drop-stored-best in a run dir without ours_last.pth (a wrong run dir) exits 5, not epoch 1."""
    _, _, run_main = T._toy_runner(tmp_path, monkeypatch)
    monkeypatch.setattr(rr, "FIT_RULE", True)
    run_dir = tmp_path / "no_last"
    with pytest.raises(SystemExit) as ex:
        run_main("--lso-fold", "0", "--arm", "none", "--order", str(tmp_path / "order.txt"), "--max-eval", "5",
                 "--run-dir", str(run_dir), "--max-epochs", "2", "--resume", "--drop-stored-best")
    assert ex.value.code == rr.EXIT_FATAL and not (run_dir / "ours_last.pth").exists()
