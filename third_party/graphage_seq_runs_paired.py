"""graphage-seq: our two reruns compared sample by sample, and the authors' checkpoint vs their file.

1. Run against run at the same checkpoint rule (authors' rule, lowest test MAE, last epoch): our
   second rerun vs our first, and each rerun vs the authors' checkpoint chosen by the same rule.
   Paired test-MAE difference (run b - run a) on the same 756 test rows, with bootstrap SEs over
   rows and over studies, the correlation of the two runs' errors, and the mean |prediction
   difference|.
2. The authors' checkpoint, scored with our copy of their code (``run_graphage_seq.py --mode
   infer --tag _authorsckpt``), against the test predictions they released (commit 7dd72fe):
   their file comes from the lowest-test checkpoint (epoch 84), so the two should agree row by row.

Inputs: ``retrain_predictions_spartan{,_r2,_authorsckpt}.csv.gz`` in
results/third_party/graphage_seq/ and the authors' git history (read, not copied).
Output: ``retrain_runs_paired.csv`` there; the check of part 2 is printed.

Run from the repo root:
    C:/venvs/cs224w/Scripts/python.exe third_party/graphage_seq_runs_paired.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

AGENT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AGENT_DIR / "src"))
sys.path.insert(0, str(AGENT_DIR / "third_party"))
from config import RESULTS_DIR  # noqa: E402
from graphage_seq_history_metrics import read_csv_at_commit  # noqa: E402
from graphage_seq_retrain_compare import OUT_DIR, boot_se  # noqa: E402


def test_preds(tag: str) -> tuple[pd.DataFrame, pd.Series]:
    """Test predictions (SampleID x checkpoint) and the epoch of each checkpoint, for one run."""
    pred = pd.read_csv(OUT_DIR / f"retrain_predictions_spartan{tag}.csv.gz")
    test = pred[pred.split == "test"]
    return (test.pivot(index="SampleID", columns="checkpoint", values="pred"),
            test.drop_duplicates("checkpoint").set_index("checkpoint")["epoch"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs=2, default=["", "_r2"], help="tags of the two reruns")
    args = ap.parse_args()
    base = pd.read_csv(RESULTS_DIR / "graphage_split" / "predictions_main.csv.gz")
    base["sample"] = base["sample"].astype(str)
    rows = base.drop_duplicates("sample").set_index("sample")
    (p1, e1), (p2, e2) = (test_preds(t) for t in args.runs)
    ids = p1.index
    if set(ids) != set(p2.index) or set(ids) != set(rows.index):
        raise RuntimeError("test rows differ between the runs or from our baselines")
    age, study = rows["age"].reindex(ids).to_numpy(), rows["dataset"].reindex(ids).to_numpy()

    # 1. Run A vs run B at the same checkpoint rule: our two reruns, and each rerun vs the authors'
    #    checkpoint chosen by the same rule (scored with our code, --tag _authorsckpt).
    pa, ea = test_preds("_authorsckpt")
    runs = {"run1": (p1, e1), "run2": (p2, e2), "authors": (pa, ea)}
    out = []
    for a, b in (("run1", "run2"), ("authors", "run1"), ("authors", "run2")):
        (pA, eA), (pB, eB) = runs[a], runs[b]
        for ck in [c for c in ("authors_rule", "lowest_test", "last") if c in pA and c in pB]:
            errA, errB = pA[ck].reindex(ids).to_numpy() - age, pB[ck].reindex(ids).to_numpy() - age
            if np.isnan(errA).any() or np.isnan(errB).any():
                raise RuntimeError(f"{a}/{b} {ck}: predictions missing for some test rows")
            out.append({"run_a": a, "run_b": b, "checkpoint": ck, "epoch_a": int(eA[ck]), "epoch_b": int(eB[ck]),
                        "mae_a": np.abs(errA).mean(), "mae_b": np.abs(errB).mean(),
                        "diff_b_minus_a": np.abs(errB).mean() - np.abs(errA).mean(),
                        "paired_se_rows": boot_se(errA, errB), "paired_se_studies": boot_se(errA, errB, study),
                        "corr_errors": np.corrcoef(errA, errB)[0, 1], "mean_abs_pred_diff": np.abs(errB - errA).mean()})
    res = pd.DataFrame(out)
    res.to_csv(OUT_DIR / "retrain_runs_paired.csv", index=False)
    print(res.round(4).to_string(index=False))

    # 2. The authors' checkpoint through our code vs the predictions they released.
    released = read_csv_at_commit("checkpoint_seq_no_CNN/test_predictions.csv")
    released.index = read_csv_at_commit("baselines/altumage_predictions.csv", index_col=0).index.astype(str)
    diff = (pa["lowest_test"].reindex(released.index) - released.predicted_age).abs()
    if diff.isna().any():
        raise RuntimeError("the authors' checkpoint predictions miss some released test rows")
    print(f"authors' checkpoint (epoch {int(ea['lowest_test'])}) through our code vs their released predictions: "
          f"{len(diff)} rows, max |diff| {diff.max():.2e} years, mean {diff.mean():.2e}")


if __name__ == "__main__":
    main()
