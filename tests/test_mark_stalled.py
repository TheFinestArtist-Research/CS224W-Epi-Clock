"""Tests for third_party/mark_stalled.py (stall records of P3/P4 runs stopped by the queue)."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "third_party"))
from mark_stalled import stall_record, train_r2  # noqa: E402

LOG = """[local] graph arm none: 0 directed edges (real graph: 2893292)
Epoch 2/1000, Loss: 741.06, MAE: 23.06, MSE: 741.06, R2: -0.15085458755493164
[local] epoch 1: train 741.0656 val MAE 20.8935
Epoch 3/1000, Loss: 657.54, MAE: 22.22, MSE: 657.54, R2: -0.02115166187286377
Epoch 4/1000, Loss: 653.52, MAE: 22.09, MSE: 653.52, R2: -1.4e-02
Test Results: Epoch 3, Loss: 30.1
Epoch 5/1000, Loss: 654.67, MAE: 22.15, MSE: 654.67, R2: -0.016
Epoch 6/1000, Loss: 657.45, MAE: 22.20, MSE: 657.45, R2: -0.021
"""


def test_train_r2_reads_only_epoch_lines():
    assert train_r2(LOG) == [-0.15085458755493164, -0.02115166187286377, -0.014, -0.016, -0.021]


def test_train_r2_counts_a_rerun_epoch_once_and_keeps_its_last_value():
    log = ("Epoch 1/1000, Loss: 1, R2: -0.5\n"
           "Epoch 2/1000, Loss: 1, R2: -0.4\n"
           "[local] resume: replaying epochs 1-1\n"
           "Epoch 2/1000, Loss: 1, R2: -0.3\n"
           "Epoch 3/1000, Loss: 1, R2: -0.2\n")
    assert train_r2(log) == [-0.5, -0.3, -0.2]
    with pytest.raises(ValueError):          # 3 distinct epochs, not 4 lines
        stall_record(train_r2(log), 4, None, 0, "none", "")


def test_record_fires_and_copies_history_without_test(tmp_path):
    csv = tmp_path / "train_log_f0_none.csv"
    pd.DataFrame({"epoch": [1, 2], "train_loss": [741.1, 657.5], "val_mae": [20.9, 21.0],
                  "test_mae": [32.0, 33.0], "lr": [8e-5, 8e-5]}).to_csv(csv, index=False)
    rec = stall_record(train_r2(LOG), 5, csv, 0, "none", "")
    assert rec["result"] == "not trained (stall rule)"
    assert rec["epochs_run"] == 2
    assert set(rec["history"]) == {"train_loss", "val_mae", "lr"}


def test_record_refuses_when_rule_not_met():
    with pytest.raises(ValueError):
        stall_record([-0.1, 0.05, -0.1, -0.1, -0.1], 5, None, 0, "none", "")
    with pytest.raises(ValueError):
        stall_record([-0.1, -0.1, -0.1], 5, None, 0, "none", "")


def test_main_never_overwrites_a_record(tmp_path, monkeypatch):
    import mark_stalled
    monkeypatch.setattr(mark_stalled, "RESULTS", tmp_path)
    (tmp_path / "relage_lso").mkdir()
    log = tmp_path / "console.log"
    log.write_text(LOG.replace("Epoch 2/", "Epoch 1/").replace("Epoch 3/", "Epoch 2/").replace("Epoch 4/", "Epoch 3/")
                   .replace("Epoch 5/", "Epoch 4/").replace("Epoch 6/", "Epoch 5/"))
    argv = ["mark_stalled.py", "--run", "relage_lso", "--fold", "0", "--arm", "real", "--epochs", "5", "--log", str(log)]
    monkeypatch.setattr(sys, "argv", argv)
    mark_stalled.main()
    first = (tmp_path / "relage_lso" / "stalled_f0_real.json").read_text()
    with pytest.raises(SystemExit, match="not overwritten"):
        mark_stalled.main()
    assert (tmp_path / "relage_lso" / "stalled_f0_real.json").read_text() == first
