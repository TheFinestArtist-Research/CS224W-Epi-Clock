"""Paired comparisons: does a model on the real graph beat the same model on a control graph?

Within a run, a model and its control see the same CpGs, rows, outer fold, and
initial weights (paired seeds); only the graph differs. For every such pair we
take the per-fold difference in test MAE, ``control - model`` (positive = the
real graph helps), and report the mean, SD, an approximate 95% CI (t over
folds; folds share training rows, so treat it as a rough guide), and how many
folds the real graph wins. Every model is also compared with ElasticNet
(``enet - model``; positive = better than ElasticNet).

Pairs: X_rewired, X_er, X_empty vs X (co-methylation graph); X_prior_rewired vs
X_prior; X_typed_rewired vs X_typed (rgcn = rgcn_typed).

Outputs: results/paired_controls.csv and figures/fig_graph_controls.png.

Run from ``Agent/``::

    C:\\venvs\\cs224w\\Scripts\\python.exe src/analyze_controls.py --runs gnn_pilot gnn_pilot_linear
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy import stats

from config import FIGURES_DIR, RESULTS_DIR
from train_gnn import model_label, parse_model

CONTROL_OF = {"rewired": "comethyl", "er": "comethyl", "empty": "comethyl", "prior_rewired": "prior",
              "typed_rewired": "typed"}


def key(name: str) -> tuple:
    residual, arch, graph = parse_model(name)
    return residual, arch, graph, name.partition("@")[2]


def pairs(models: list[str]) -> list[tuple[str, str, str]]:
    """(model, reference, kind) pairs present in ``models``; kind is 'control' or 'vs_enet'."""
    by_key = {key(m): m for m in models}
    out = []
    for m in models:
        residual, arch, graph, spec = key(m)
        if graph in CONTROL_OF:
            base = by_key.get((residual, arch, CONTROL_OF[graph], spec))
            if base:
                out.append((base, m, "control"))
        if m != "enet" and "enet" in models:
            out.append((m, "enet", "vs_enet"))
    return out


def paired_table(runs: list[str]) -> pd.DataFrame:
    rows = []
    for run in runs:
        folds = pd.read_csv(RESULTS_DIR / run / "folds.csv")
        mae = folds.pivot_table(index=["protocol", "seed", "fold"], columns="model", values="test_mae")
        for model, ref, kind in pairs(list(mae.columns)):
            for protocol, g in mae.groupby(level="protocol"):
                d = (g[ref] - g[model]).dropna().to_numpy()
                if len(d) < 2:
                    continue
                half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
                rows.append({"run": run, "kind": kind, "model": model, "reference": ref, "protocol": protocol,
                             "n_folds": len(d), "mean_diff": d.mean(), "sd_diff": d.std(ddof=1),
                             "ci_low": d.mean() - half, "ci_high": d.mean() + half,
                             "wins": int((d > 0).sum()), "model_mae": g[model].mean(), "ref_mae": g[ref].mean()})
    return pd.DataFrame(rows)


def make_figure(tab: pd.DataFrame, path) -> None:
    """Forest plot of the paired MAE differences, one panel per protocol."""
    import matplotlib.pyplot as plt

    import plot_style as ps

    ps.apply_style()
    t = tab[tab.kind == "control"].copy()
    if t.empty:
        return
    t["label"] = [f"{model_label(m, ' ')}  vs  {model_label(r, ' ').split('(')[-1].rstrip(')')}"
                  f"{'' if run == 'gnn_pilot' else '  [' + run.removeprefix('gnn_pilot_') + ']'}"
                  for m, r, run in zip(t.model, t.reference, t.run)]
    labels = list(dict.fromkeys(t.label))
    protocols = [p for p in ("random", "lso") if p in set(t.protocol)]
    fig, axes = plt.subplots(1, len(protocols), figsize=(6 * len(protocols), 0.42 * len(labels) + 1.4),
                             sharey=True, squeeze=False)
    for ax, protocol in zip(axes[0], protocols):
        s = t[t.protocol == protocol].set_index("label").reindex(labels)
        y = np.arange(len(labels))
        ax.errorbar(s.mean_diff, y, xerr=[s.mean_diff - s.ci_low, s.ci_high - s.mean_diff], fmt="o",
                    color=ps.PROTOCOL_COLORS[protocol], ecolor=ps.INK_2, elinewidth=1, capsize=2.5)
        for yi, (w, n) in enumerate(zip(s.wins, s.n_folds)):
            if pd.notna(n):
                ax.text(1.0, yi, f"{int(w)}/{int(n)}", transform=ax.get_yaxis_transform(), ha="right", va="center",
                        fontsize=7, color=ps.INK_2)
        ax.axvline(0, color=ps.INK, lw=0.8)
        ax.set_yticks(y, labels, fontsize=8)
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("MAE(control) - MAE(real graph), years  (> 0: real graph helps)")
        ax.set_title(f"{ps.PROTOCOL_LABELS[protocol]} (mean, 95% CI over folds; folds won at right)", fontsize=9)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=["gnn_pilot"])
    args = ap.parse_args()
    runs = [r for r in args.runs if (RESULTS_DIR / r / "folds.csv").exists()]
    tab = paired_table(runs)
    tab.to_csv(RESULTS_DIR / "paired_controls.csv", index=False)
    show = tab[["run", "kind", "model", "reference", "protocol", "n_folds", "model_mae", "ref_mae", "mean_diff",
                "ci_low", "ci_high", "wins"]]
    print(show.round(3).to_string(index=False))
    make_figure(tab, FIGURES_DIR / "fig_graph_controls.png")


if __name__ == "__main__":
    main()
