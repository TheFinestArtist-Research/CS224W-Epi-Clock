"""Recompute the graphage-seq (Li et al. 2026) test metrics from its git history.

Li et al. (arXiv 2605.10541) report a test MAE of 3.149 years for their
sequence-gated GraphAge model and 3.192 for the epoch picked on validation.
The authors' repo removed the result files in its last commit, but commit
7dd72fe still holds them:

* ``checkpoint_seq_no_CNN/test_predictions.csv``: per-sample test predictions
  made by ``inference_and_plot.py`` from ``cv_fold2_best_test_model.pth``,
  the checkpoint with the lowest *test* MAE over 150 epochs.
* ``checkpoint_seq_no_CNN/cv_fold2_all_metrics.csv``: train/val/test metrics
  for every epoch.
* ``checkpoint_seq_no_CNN/cv_fold2_{val,test}_metrics.csv``: per-age-group
  metrics saved at the epoch picked by the training rule
  ``val_mae < best_val_mae and test_mae < 5.5``.

This script reads those files with ``git show`` (nothing is copied into our
repo), recomputes MAE/MSE/R2/MedAE, and finds which epoch each selection rule
picks. The point is to check how much of the reported number depends on
choosing the epoch with the test set.

Run from the repo root:
    C:/venvs/cs224w/Scripts/python.exe third_party/graphage_seq_history_metrics.py
"""

from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error, r2_score

AGENT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AGENT_DIR / "src"))
from config import EXTERNAL_DIR, RESULTS_DIR  # noqa: E402
from metrics import regression_metrics  # noqa: E402

REPO = EXTERNAL_DIR / "code" / "graphage-seq"
COMMIT = "7dd72fe"
OUT_DIR = RESULTS_DIR / "third_party" / "graphage_seq"

# Numbers reported in the paper (as given in our task notes).
PAPER_TEST_MAE = 3.149
PAPER_VAL_CHOSEN_TEST_MAE = 3.192

# Prediction files of the other models in the same commit (same 756 test rows).
OTHER_PREDICTIONS = {
    "GraphAge-seq + CNN (graphagewithCNN_3.26)": "graphagewithCNN_3.26_checkpoint/test_predictions_cnn.csv",
    "AltumAge (baseline)": "baselines/altumage_predictions.csv",
    "Horvath 2013 (baseline)": "baselines/horvath_predictions.csv",
    "DeepMAge (reimplemented)": "baselines/deepmage_predictions.csv",
    "ResnetAge (reimplemented)": "baselines/resnetage_predictions.csv",
}


def git_show(path: str) -> str:
    """Return the text of ``path`` at ``COMMIT`` in the graphage-seq clone."""
    out = subprocess.run(
        ["git", "-c", "core.longpaths=true", "-C", str(REPO), "show", f"{COMMIT}:{path}"],
        check=True, capture_output=True,
    )
    return out.stdout.decode("utf-8")


def read_csv_at_commit(path: str, **kwargs) -> pd.DataFrame:
    """Read a CSV file from the pinned commit."""
    return pd.read_csv(io.StringIO(git_show(path)), **kwargs)


def paper_style_metrics(y_true, y_pred) -> dict[str, float]:
    """The metrics the authors print (sklearn MAE, MSE, MedAE, R2) plus ours."""
    out = {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mse": float(mean_squared_error(y_true, y_pred)),
        "medae": float(median_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }
    ours = regression_metrics(y_true, y_pred)
    out.update({"bias_median": ours["bias"], "pearson_r": ours["pearson_r"], "n": ours["n"]})
    return out


def selection_rules(log: pd.DataFrame) -> pd.DataFrame:
    """Epoch picked by each rule, with its val and test MAE.

    ``train_rule`` replays the training script: a checkpoint is saved when
    val MAE improves AND test MAE < 5.5, so the last save is the lowest val MAE
    among epochs with test MAE < 5.5 (first one on ties).
    """
    rows = []

    def add(rule: str, idx: int) -> None:
        r = log.loc[idx]
        rows.append({"rule": rule, "epoch": int(r.epoch), "val_mae": r.val_mae,
                     "test_mae": r.test_mae, "test_mse": r.test_mse, "test_r2": r.test_r2})

    add("lowest test MAE (best_test_model.pth)", log.test_mae.idxmin())
    add("lowest val MAE", log.val_mae.idxmin())
    eligible = log[log.test_mae < 5.5]
    add("train rule: val improves and test < 5.5", eligible.val_mae.idxmin())
    add("last epoch (150)", log.index[-1])
    return pd.DataFrame(rows)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", COMMIT],
                          check=True, capture_output=True, text=True).stdout.strip()

    # 1. Per-sample predictions of the released model.
    pred = read_csv_at_commit("checkpoint_seq_no_CNN/test_predictions.csv")
    m_all = paper_style_metrics(pred.true_age, pred.predicted_age)
    no_zero = pred[pred.true_age > 0]
    m_no0 = paper_style_metrics(no_zero.true_age, no_zero.predicted_age)
    n_age0 = int((pred.true_age <= 0).sum())

    # 2. Per-epoch log and the epoch each selection rule picks.
    log = read_csv_at_commit("checkpoint_seq_no_CNN/cv_fold2_all_metrics.csv")
    rules = selection_rules(log)
    # Does the saved prediction file match the lowest-test-MAE epoch?
    best_test = rules.iloc[0]
    match_gap = abs(best_test.test_mae - m_all["mae"])

    # 3. Per-age-group file saved at the train-rule epoch: weighted MAE check.
    grp = read_csv_at_commit("checkpoint_seq_no_CNN/cv_fold2_test_metrics.csv")
    grp_mae = float((grp.MAE * grp.num_sample).sum() / grp.num_sample.sum())

    # 4. Other models on the same test rows (sanity check on row alignment).
    others = []
    for name, path in OTHER_PREDICTIONS.items():
        d = read_csv_at_commit(path)
        same_truth = bool(np.allclose(d.true_age.to_numpy(), pred.true_age.to_numpy()))
        m = paper_style_metrics(d.true_age, d.predicted_age)
        d0 = d[d.true_age > 0]
        others.append({"model": name, "same_true_age_order": same_truth, **m,
                       "mae_age_gt0": float(mean_absolute_error(d0.true_age, d0.predicted_age))})
    others.insert(0, {"model": "GraphAge-seq no CNN (released predictions)", "same_true_age_order": True,
                      **m_all, "mae_age_gt0": m_no0["mae"]})
    others = pd.DataFrame(others)

    # Write outputs.
    rules.to_csv(OUT_DIR / "epoch_selection.csv", index=False)
    others.to_csv(OUT_DIR / "test_metrics_by_model.csv", index=False)
    # The per-epoch log itself is the authors' file; it is read from git, not copied here.
    summary = {
        "source_repo": "https://github.com/yaoli2022/graphage-seq",
        "commit": head,
        "n_test": int(len(pred)),
        "n_test_age_0": n_age0,
        "released_predictions": m_all,
        "released_predictions_age_gt0": m_no0,
        "paper_test_mae": PAPER_TEST_MAE,
        "paper_val_chosen_test_mae": PAPER_VAL_CHOSEN_TEST_MAE,
        "epoch_selection": rules.to_dict(orient="records"),
        "prediction_file_vs_lowest_test_epoch_abs_diff": float(match_gap),
        "test_metrics_csv_weighted_mae": grp_mae,
        "n_epochs_logged": int(len(log)),
        "n_epochs_test_below_val_chosen": int((log.test_mae < rules.iloc[2].test_mae).sum()),
        # After the LR has decayed, test MAE is flat: how much can epoch choice matter?
        "test_mae_epochs_101_150": {"mean": float(log.test_mae[log.epoch > 100].mean()),
                                    "sd": float(log.test_mae[log.epoch > 100].std()),
                                    "min": float(log.test_mae[log.epoch > 100].min()),
                                    "max": float(log.test_mae[log.epoch > 100].max())},
        "corr_val_mae_test_mae_over_epochs": float(log[["val_mae", "test_mae"]].corr().iloc[0, 1]),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))

    # Print a short report.
    print(f"graphage-seq commit {head}")
    print(f"Test rows: {len(pred)} ({n_age0} with age 0)")
    print("Released predictions:", {k: round(v, 4) for k, v in m_all.items()})
    print("Released predictions, age > 0:", {k: round(v, 4) for k, v in m_no0.items()})
    print(f"Paper: {PAPER_TEST_MAE} (test-chosen), {PAPER_VAL_CHOSEN_TEST_MAE} (val-chosen)")
    print(rules.to_string(index=False))
    print(f"|pred file MAE - lowest-test-epoch MAE| = {match_gap:.6f}")
    print(f"Weighted MAE of cv_fold2_test_metrics.csv = {grp_mae:.4f}")
    print(others[["model", "same_true_age_order", "mae", "medae", "r2", "mae_age_gt0"]].to_string(index=False))


if __name__ == "__main__":
    main()
