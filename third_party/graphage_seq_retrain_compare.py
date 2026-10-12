"""Our retraining of graphage-seq (Li et al.) next to the authors' own run.

Both runs use the authors' training script, split (fold 2, Spartan study order), graph
(4,635,140 edges) and seed. Inputs:

* the authors' per-epoch log and released test predictions, read from their git history
  (commit 7dd72fe, ``graphage_seq_history_metrics.py``; nothing is copied);
* our per-epoch log (``train_log_spartan_authors_metrics.csv``, the authors' CSV format,
  written by ``run_graphage_seq.py --mode train``);
* our per-sample predictions of the retrained checkpoints
  (``retrain_predictions_spartan.csv.gz``, ``run_graphage_seq.py --mode infer``);
* our baselines' predictions on the same 756 test rows
  (``results/graphage_split/predictions_main.csv.gz``, ``src/baselines_graphage_split.py``).

Outputs in results/third_party/graphage_seq/:

* ``retrain_vs_authors_epochs.csv``: the epoch, val MAE and test MAE that each selection rule
  picks in each run, and when the learning rate first drops;
* ``retrain_vs_authors_test.csv``: test metrics of each prediction set (all rows and
  age > 0), and paired differences against the authors' released predictions with a
  bootstrap SE over test rows (2,000 draws) and over studies;
* figure ``figures/fig_graphage_seq_retrain.png``: validation and test MAE per epoch, and
  learning rate, for both runs.

``--tag _r2`` reads a further rerun (``run_graphage_seq.py --tag _r2``) and writes its outputs with
the same suffix.

Run from the repo root:
    C:/venvs/cs224w/Scripts/python.exe third_party/graphage_seq_retrain_compare.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

AGENT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AGENT_DIR / "src"))
sys.path.insert(0, str(AGENT_DIR / "third_party"))
from config import FIGURES_DIR, RESULTS_DIR  # noqa: E402
from graphage_seq_history_metrics import read_csv_at_commit, selection_rules  # noqa: E402

OUT_DIR = RESULTS_DIR / "third_party" / "graphage_seq"
N_BOOT = 2000


def lr_drops(log: pd.DataFrame) -> list[int]:
    """Epochs whose logged learning rate (after the scheduler step) is lower than the epoch before."""
    lr = log.lr.astype(float).to_numpy()
    return [int(e) for e, a, b in zip(log.epoch[1:], lr[:-1], lr[1:]) if b < a]


def boot_se(err_a: np.ndarray, err_b: np.ndarray, groups: np.ndarray | None = None, seed: int = 0) -> float:
    """Bootstrap SE of MAE(b) - MAE(a) on the same rows (rows resampled, or whole groups if given)."""
    rng = np.random.default_rng(seed)
    d = np.abs(err_b) - np.abs(err_a)
    if groups is None:
        idx = rng.integers(0, len(d), (N_BOOT, len(d)))
        return float(d[idx].mean(axis=1).std(ddof=1))
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    stats = [d[np.concatenate([members[j] for j in rng.integers(0, len(members), len(members))])].mean()
             for _ in range(N_BOOT)]
    return float(np.std(stats, ddof=1))


def make_figure(theirs: pd.DataFrame, ours: pd.DataFrame, path: Path) -> None:
    import matplotlib.pyplot as plt

    import plot_style as ps
    ps.apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    runs = [("authors' run (released log)", theirs, ps.INK_2), ("our rerun (same code, split, graph)", ours, ps.ORANGE)]
    for ax, col, title in [(axes[0], "val_mae", "Validation MAE (fold-2 rows)"), (axes[1], "test_mae", "Test MAE (756 rows)")]:
        for label, d, color in runs:
            ax.plot(d.epoch, d[col], color=color, lw=1.4, label=label)
        ax.set_ylim(3.0, 4.6)
        ax.set_xlabel("epoch")
        ax.set_ylabel("years")
        ax.set_title(title, fontsize=10)
    for label, d, color in runs:
        axes[2].semilogy(d.epoch, d.lr.astype(float), color=color, lw=1.4, label=label)
    axes[2].set_xlabel("epoch")
    axes[2].set_title("Learning rate (ReduceLROnPlateau on validation MAE)", fontsize=10)
    axes[0].legend(fontsize=8, loc="upper right")
    fig.suptitle("graphage-seq: two training runs of the authors' script on the same split and graph", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="", help="suffix of a further rerun's files, e.g. _r2")
    tag = ap.parse_args().tag
    theirs = read_csv_at_commit("checkpoint_seq_no_CNN/cv_fold2_all_metrics.csv")
    ours = pd.read_csv(OUT_DIR / f"train_log_spartan{tag}_authors_metrics.csv")

    # 1. Selection rules and learning-rate schedule, per run.
    rows = []
    for run, log in [("authors", theirs), ("ours", ours)]:
        r = selection_rules(log).assign(run=run)
        r["first_lr_drop_epoch"] = lr_drops(log)[0]
        r["train_mae_last_epoch"] = float(log.train_mae.iloc[-1])
        rows.append(r)
    epochs = pd.concat(rows, ignore_index=True)
    epochs.to_csv(OUT_DIR / f"retrain_vs_authors_epochs{tag}.csv", index=False)
    print(epochs.round(4).to_string(index=False))
    m = theirs.merge(ours, on="epoch", suffixes=("_authors", "_ours"))
    first_gap = m.epoch[(m.val_mae_ours - m.val_mae_authors).abs() > 0.1].min()
    print(f"first epoch where val MAE differs by > 0.1 years: {first_gap}; LR drops authors {lr_drops(theirs)[:3]}, "
          f"ours {lr_drops(ours)[:3]}")

    # 2. Per-sample test predictions: the authors' released file vs our checkpoints vs our baselines.
    released = read_csv_at_commit("checkpoint_seq_no_CNN/test_predictions.csv")
    ids = read_csv_at_commit("baselines/altumage_predictions.csv", index_col=0).index.astype(str)
    released.index = ids                                            # same row order (checked in run_graphage_seq.py)
    pred = pd.read_csv(OUT_DIR / f"retrain_predictions_spartan{tag}.csv.gz")
    test = pred[pred.split == "test"].pivot(index="SampleID", columns="checkpoint", values="pred")
    base = pd.read_csv(RESULTS_DIR / "graphage_split" / "predictions_main.csv.gz")
    base["sample"] = base["sample"].astype(str)
    study = base.drop_duplicates("sample").set_index("sample")["dataset"]
    age = base.drop_duplicates("sample").set_index("sample")["age"]
    if set(ids) != set(age.index) or set(ids) != set(test.index):
        raise RuntimeError("test rows differ between the authors' file, our rerun and our baselines")
    if not np.allclose(released.true_age.to_numpy(), age.reindex(ids).to_numpy(), atol=1e-4):
        raise RuntimeError("ages differ between the authors' file and our baselines")

    sets = {"authors' run, released predictions (lowest-test epoch 84)": released.predicted_age}
    epoch_of = pred.drop_duplicates("checkpoint").set_index("checkpoint")["epoch"]
    for name in ["authors_rule", "lowest_test", "last"]:
        sets[f"our rerun, {name} (epoch {epoch_of[name]})"] = test[name]
    for (model, seed), g in base.groupby(["model", "seed"]):
        if model in ("ElasticNet", "LightGBM", "AltumAge-style MLP, seed ensemble") or \
                (model == "AltumAge-style MLP" and seed == 0):
            label = f"our baseline: {model}" + (f" (seed {seed})" if model == "AltumAge-style MLP" else "")
            sets[label + ", all 2,951 training rows"] = g.set_index("sample")["pred"]

    ref_err = released.predicted_age.reindex(ids).to_numpy() - age.reindex(ids).to_numpy()
    g = study.reindex(ids).to_numpy()
    out = []
    for name, p in sets.items():
        err = p.reindex(ids).to_numpy() - age.reindex(ids).to_numpy()
        pos = age.reindex(ids).to_numpy() > 0
        out.append({"predictions": name, "n": len(err), "mae": np.abs(err).mean(), "medae": np.median(np.abs(err)),
                    "bias_median": np.median(err), "mae_age_gt0": np.abs(err[pos]).mean(),
                    "diff_vs_released": np.abs(err).mean() - np.abs(ref_err).mean(),
                    "paired_se_rows": boot_se(ref_err, err), "paired_se_studies": boot_se(ref_err, err, g),
                    "mean_abs_pred_change_vs_released": np.abs(err - ref_err).mean(),
                    "corr_with_released_errors": np.corrcoef(err, ref_err)[0, 1]})
    res = pd.DataFrame(out)
    res.to_csv(OUT_DIR / f"retrain_vs_authors_test{tag}.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_colwidth", 70):
        print(res.round(3).to_string(index=False))
    info = json.loads((OUT_DIR / f"retrain_infer_spartan{tag}.json").read_text())
    print("inference vs training log (max |MAE diff|):",
          max(max(v["val_abs_diff"], v["test_abs_diff"]) for v in info["checkpoints"].values()))
    make_figure(theirs, ours, FIGURES_DIR / f"fig_graphage_seq_retrain{tag}.png")


if __name__ == "__main__":
    main()
