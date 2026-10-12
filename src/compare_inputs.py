"""Paired comparisons for the teammate ideas: cell proportions, probe reliability, sample normalization.

Each comparison is a model and a reference that share the outer folds and the
paired seed (``train_gnn.model_seed``); they differ only in one input setting
(or, for the normalization runs, in the per-sample normalization of the inputs,
which also changes which CpGs are selected). Exception: in the first cell run
(``gnn_pilot_cell``, "v1") ``mlp@cell=1`` drew other initial weights than ``mlp``
(fixed since; the v2 run is paired). For each protocol we report:

- pooled test MAE of both (mean and SD over seeds),
- the paired difference ``reference - model`` (positive = the change helps),
  mean and SD over seeds, and how many outer folds the model wins (a fold
  difference below 1e-4 years is a tie, e.g. when validation picks the null option),
- noise floors: the same neural model and seed twice in one run (GPU training is
  not bit-reproducible), and in two runs (which also used other code versions).
  A change smaller than the matching floor is noise; comparisons whose model and
  reference come from different runs carry the run-to-run floor,
- for focus studies (default GSE147740, the study where GNNs failed under
  leave-study-out), MAE and median signed error (bias) of both.

Outputs: results/input_ideas/{comparisons,focus_studies}.csv and
figures/fig_input_ideas.png. Runs that have not finished are skipped, or read
from ``predictions_partial.csv.gz`` with ``--partial`` (interim look).

Run from ``Agent/``::

    C:\\venvs\\cs224w\\Scripts\\python.exe src/compare_inputs.py
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from config import FIGURES_DIR, RESULTS_DIR

OUT = RESULTS_DIR / "input_ideas"
FOCUS = ("GSE147740",)

# (idea, label, model runs, model, reference runs, reference)
P, LIN, GCN = "gnn_pilot", "gnn_pilot_icc_linear", "gnn_pilot_icc_gcn"
CELL1, CELL, SALAS, QN = "gnn_pilot_cell", "gnn_pilot_cell_v2", "gnn_pilot_cell_salas", "gnn_pilot_qnorm"
QN_SEL, QN_VAL = "gnn_pilot_qnorm_sel", "gnn_pilot_qnorm_val"     # --qnorm-part selection / values
PRIOR = ("gnn_pilot_prior", "gnn_pilot_prior_s12")
TIE = 1e-4                                       # years; smaller fold differences are ties
COMPARISONS = [
    # Noise floors. ElasticNet, LightGBM and (within one code version) the MLP are deterministic;
    # the GCN is not (GPU scatter order), so the same GCN, settings and seed differ between fits.
    # gcn@lr=1e-3 is gcn. The two-run floors also contain code changes since the pilot.
    ("noise", "GCN, same model twice in one run", (GCN,), "gcn@lr=1e-3", (GCN,), "gcn"),
    ("noise", "MLP, same model in two runs", (CELL1,), "mlp", (P,), "mlp"),
    ("noise", "GCN, same model in two runs", (CELL1,), "gcn", (P,), "gcn"),
    # Cell proportions v2: clipped at 3 SD, neural-net pairs init-paired, all in one run.
    ("cell", "ElasticNet + cells", (CELL,), "enet@cell=1", (CELL,), "enet"),
    ("cell", "LightGBM + cells", (CELL,), "lgbm@cell=1", (CELL,), "lgbm"),
    ("cell", "MLP + cells", (CELL,), "mlp@cell=1", (CELL,), "mlp"),
    ("cell", "GCN + cells (node shift + skip)", (CELL,), "gcn@cell=1", (CELL,), "gcn"),
    ("cell", "GCN + cells (skip only)", (CELL,), "gcn@cell=skip", (CELL,), "gcn"),
    ("cell", "ElasticNet + cells (Salas ref.)", (SALAS,), "enet@cell=1", (SALAS,), "enet"),
    ("cell", "LightGBM + cells (Salas ref.)", (SALAS,), "lgbm@cell=1", (SALAS,), "lgbm"),
    # Cell proportions v1 (unclipped; the MLP pair is not init-paired). In the figure only until v2 exists.
    ("cell_v1", "v1: ElasticNet + cells", (CELL1,), "enet@cell=1", (CELL1,), "enet"),
    ("cell_v1", "v1: LightGBM + cells", (CELL1,), "lgbm@cell=1", (CELL1,), "lgbm"),
    ("cell_v1", "v1: MLP + cells (unpaired init)", (CELL1,), "mlp@cell=1", (CELL1,), "mlp"),
    ("cell_v1", "v1: GCN + cells (unclipped)", (CELL1,), "gcn@cell=1", (CELL1,), "gcn"),
    ("icc", "EN, reliability weights vs none", (LIN,), "enet@icc=real", (LIN,), "enet"),
    ("icc", "EN, reliability weights vs shuffled", (LIN,), "enet@icc=real", (LIN,), "enet@icc=shuffled"),
    ("icc", "Smoothed EN vs EN", (LIN,), "senet", (LIN,), "enet"),
    ("icc", "Smoothed EN, real vs rewired graph", (LIN,), "senet", (LIN,), "senet_rewired"),
    ("icc", "Smoothed EN (rel.) vs EN", (LIN,), "senet@icc=real", (LIN,), "enet"),
    ("icc", "Smoothed EN (rel.), real vs shuffled rel.", (LIN,), "senet@icc=real", (LIN,), "senet@icc=shuffled"),
    ("icc", "Smoothed EN (rel.), real vs rewired graph", (LIN,), "senet@icc=real", (LIN,),
     "senet_rewired@icc=real"),
    ("icc", "GCN, reliability gate vs none", (GCN,), "gcn@icc=real", (GCN,), "gcn"),
    ("icc", "GCN, reliability gate vs shuffled", (GCN,), "gcn@icc=real", (GCN,), "gcn@icc=shuffled"),
    # Normalization references: the cell v2 run used the same code as the qnorm run, and its MLP is
    # bit-identical to the v1 MLP (deterministic within one code version), so it is the clean
    # MLP/GCN reference. Rewired and gene/STRING GCN exist only in older-code runs.
    ("qnorm", "ElasticNet, quantile-normalized", (QN,), "enet", (P,), "enet"),
    ("qnorm", "LightGBM, quantile-normalized", (QN,), "lgbm", ("gnn_pilot_linear",), "lgbm"),
    ("qnorm", "MLP, quantile-normalized", (QN,), "mlp", (CELL,), "mlp"),
    ("qnorm", "GCN, quantile-normalized", (QN,), "gcn", (CELL,), "gcn"),
    ("qnorm", "GCN rewired, quantile-normalized", (QN,), "gcn_rewired", (P,), "gcn_rewired"),
    ("qnorm", "GCN gene/STRING, quantile-normalized", (QN,), "gcn_prior", PRIOR, "gcn_prior"),
    # The two parts of normalization: the CpG screen on normalized values with raw model inputs
    # ("screen only"), and the raw screen with normalized inputs ("inputs only"). Same references.
    ("qnorm_part", "ElasticNet, normalized screen only", (QN_SEL,), "enet", (P,), "enet"),
    ("qnorm_part", "ElasticNet, normalized inputs only", (QN_VAL,), "enet", (P,), "enet"),
    ("qnorm_part", "LightGBM, normalized screen only", (QN_SEL,), "lgbm", ("gnn_pilot_linear",), "lgbm"),
    ("qnorm_part", "LightGBM, normalized inputs only", (QN_VAL,), "lgbm", ("gnn_pilot_linear",), "lgbm"),
    ("qnorm_part", "MLP, normalized screen only", (QN_SEL,), "mlp", (CELL,), "mlp"),
    ("qnorm_part", "MLP, normalized inputs only", (QN_VAL,), "mlp", (CELL,), "mlp"),
]
IDEA_LABELS = {"noise": "rerun noise (no change)", "cell": "cell proportions", "cell_v1": "cell proportions (v1)",
               "icc": "probe reliability", "qnorm": "sample normalization",
               "qnorm_part": "normalization, one part only"}


def load_runs(runs, partial: bool):
    """Predictions and fold rows of several runs (None if any run is missing)."""
    preds, folds = [], []
    for run in runs:
        d = RESULTS_DIR / run
        path = d / "predictions.csv.gz"
        if not path.exists() and partial:
            path = d / "predictions_partial.csv.gz"
        if not path.exists() or not (d / "folds.csv").exists():
            return None, None
        preds.append(pd.read_csv(path, usecols=["SampleID", "protocol", "seed", "fold", "model", "pred"]))
        folds.append(pd.read_csv(d / "folds.csv", usecols=["protocol", "seed", "fold", "model", "test_mae"]))
    return pd.concat(preds), pd.concat(folds)


def pooled_mae(pred: pd.DataFrame, age: pd.Series) -> pd.Series:
    """Pooled MAE per (protocol, seed)."""
    err = (pred["pred"] - age.reindex(pred.SampleID).to_numpy()).abs()
    return err.groupby([pred.protocol, pred.seed]).mean()


def compare(samples: pd.DataFrame, partial: bool):
    age, study = samples["Age"], samples["DatasetID"]
    cache, rows, focus = {}, [], []
    for idea, label, mruns, model, rruns, ref in COMPARISONS:
        sides = []
        for runs, name in ((mruns, model), (rruns, ref)):
            if runs not in cache:
                cache[runs] = load_runs(runs, partial)
            pred, folds = cache[runs]
            if pred is None or name not in set(pred.model):
                break
            sides.append((pred[pred.model == name], folds[folds.model == name]))
        if len(sides) < 2:
            continue
        (pm, fm), (pr, fr) = sides
        # only (protocol, seed, fold) units finished on both sides
        units = set(zip(fm.protocol, fm.seed, fm.fold)) & set(zip(fr.protocol, fr.seed, fr.fold))
        keep = lambda d: d[[u in units for u in zip(d.protocol, d.seed, d.fold)]]  # noqa: E731
        pm, pr, fm, fr = keep(pm), keep(pr), keep(fm), keep(fr)
        mae_m, mae_r = pooled_mae(pm, age), pooled_mae(pr, age)
        gap = (fr.set_index(["protocol", "seed", "fold"]).test_mae
               - fm.set_index(["protocol", "seed", "fold"]).test_mae)      # > 0: the model is better on the fold
        for protocol in sorted(set(mae_m.index.get_level_values(0))):
            d = (mae_r[protocol] - mae_m[protocol]).dropna()
            g = gap.xs(protocol, level="protocol")
            rows.append({"idea": idea, "comparison": label, "model": model, "reference": ref,
                         "model_run": "+".join(mruns), "reference_run": "+".join(rruns), "protocol": protocol,
                         "n_seeds": len(d), "n_folds": len(g),
                         "mae_model": mae_m[protocol].mean(), "mae_model_sd": mae_m[protocol].std(),
                         "mae_ref": mae_r[protocol].mean(), "mae_ref_sd": mae_r[protocol].std(),
                         "delta": d.mean(), "delta_sd": d.std(), "fold_wins": int((g > TIE).sum()),
                         "fold_ties": int((g.abs() <= TIE).sum())})
        for side, p in (("model", pm), ("reference", pr)):
            p = p[(p.protocol == "lso") & study.reindex(p.SampleID).isin(FOCUS).to_numpy()]
            if p.empty:
                continue
            err = p["pred"].to_numpy() - age.reindex(p.SampleID).to_numpy()
            g = pd.DataFrame({"study": study.reindex(p.SampleID).to_numpy(), "seed": p.seed.to_numpy(), "err": err})
            for (s, seed), e in g.groupby(["study", "seed"]).err:
                focus.append({"idea": idea, "comparison": label, "side": side,
                              "name": model if side == "model" else ref, "study": s, "seed": seed,
                              "mae": e.abs().mean(), "bias": e.median()})
    comp = pd.DataFrame(rows)
    foc = pd.DataFrame(focus)
    if not foc.empty:
        foc = (foc.groupby(["idea", "comparison", "side", "name", "study"])[["mae", "bias"]]
               .agg(["mean", "std"]).reset_index())
        foc.columns = ["_".join(c).strip("_") for c in foc.columns]
    return comp, foc


def make_figure(comp: pd.DataFrame, foc: pd.DataFrame, path) -> None:
    import matplotlib.pyplot as plt

    import plot_style as ps

    ps.apply_style()
    if (comp.idea == "cell").any():                 # v1 cell rows stay in the table only once v2 exists
        comp = comp[comp.idea != "cell_v1"]
        foc = foc[foc.idea != "cell_v1"] if not foc.empty else foc
    labels = list(dict.fromkeys(comp.comparison))
    colors = {k: c for k, c in {"noise": ps.DEEMPH, "cell": ps.BLUE, "cell_v1": ps.BLUE_RAMP[3],
                                "icc": ps.ORANGE, "qnorm": ps.AQUA,
                                "qnorm_part": ps.YELLOW}.items() if (comp.idea == k).any()}
    fig, axes = plt.subplots(1, 3, figsize=(15, 0.36 * len(labels) + 2.2), sharey=True,
                             gridspec_kw={"wspace": 0.08})
    y = np.arange(len(labels))
    for ax, protocol, title in ((axes[0], "lso", "Leave-study-out"), (axes[1], "random", "Random split")):
        sub = comp[comp.protocol == protocol].set_index("comparison").reindex(labels)
        ax.barh(y, sub.delta, xerr=sub.delta_sd.fillna(0), height=0.6,
                color=[colors.get(i, ps.INK_2) for i in sub.idea], error_kw={"elinewidth": 1, "capsize": 2})
        ax.axvline(0, color=ps.INK, lw=0.8)
        for yi, (v, e, wins, ties, n) in enumerate(zip(sub.delta, sub.delta_sd.fillna(0), sub.fold_wins,
                                                        sub.fold_ties, sub.n_folds)):
            if np.isfinite(v):                          # label just past the error bar
                tied = f", {ties:.0f} tied" if ties else ""
                ax.text(v + e if v >= 0 else v - e, yi, f" {v:+.2f} ({wins:.0f}/{n:.0f}{tied}) ", va="center",
                        ha="left" if v >= 0 else "right", fontsize=7, color=ps.INK_2)
        lo, hi = np.nanmin(sub.delta - sub.delta_sd.fillna(0)), np.nanmax(sub.delta + sub.delta_sd.fillna(0))
        pad = 0.45 * max(hi - lo, 0.1)
        ax.set_xlim(min(lo, 0) - pad, max(hi, 0) + pad)
        ax.set_title(f"{title}: MAE of reference - model (years)")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, labels, fontsize=8)
    axes[0].invert_yaxis()
    ax = axes[2]
    if not foc.empty:
        f = foc[foc.study == FOCUS[0]]
        for side, dy, mk in (("reference", 0.17, "o"), ("model", -0.17, "D")):
            s = f[f.side == side].set_index("comparison").reindex(labels)
            ax.errorbar(s.bias_mean, y + dy, xerr=s.bias_std.fillna(0), fmt=mk, ms=4,
                        color=ps.MUTED if side == "reference" else ps.BLUE_RAMP[6], elinewidth=1, capsize=2,
                        label=f"{side}")
        ax.axvline(0, color=ps.INK, lw=0.8)
        ax.legend(loc="lower right", fontsize=7.5)
    ax.set_title(f"{FOCUS[0]} under LSO: median error (years)")
    ax.grid(axis="y", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors.values()]
    fig.legend(handles, [IDEA_LABELS[k] for k in colors], loc="upper center", ncol=4, fontsize=8,
               bbox_to_anchor=(0.5, 0.0))
    fig.text(0.01, -0.06, "Positive = the change lowers MAE. Bars: mean over seeds (SD); "
             "in brackets: outer folds won.", fontsize=7, color=ps.INK_2)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--partial", action="store_true", help="also read unfinished runs (interim look)")
    args = ap.parse_args()
    from data import load_meta

    samples = load_meta("train")
    comp, foc = compare(samples, args.partial)
    if comp.empty:
        print("no finished comparisons yet")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    comp.to_csv(OUT / "comparisons.csv", index=False)
    foc.to_csv(OUT / "focus_studies.csv", index=False)
    show = comp[["comparison", "protocol", "n_seeds", "n_folds", "mae_ref", "mae_model", "delta", "delta_sd",
                 "fold_wins", "fold_ties"]]
    print(show.round(3).to_string(index=False))
    if not foc.empty:
        print(foc.round(2).to_string(index=False))
    make_figure(comp, foc, FIGURES_DIR / "fig_input_ideas.png")


if __name__ == "__main__":
    main()
