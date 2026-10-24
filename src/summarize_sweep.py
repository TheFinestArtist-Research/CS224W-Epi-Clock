"""Across-cell summary of the GCN graph-construction sweep (protocol_p1.md section 8, sweep entry).

Every cell of the sweep is one ``train_gnn.py`` run analyzed on its own with
``analyze_controls.py --runs <run> --cohort --tag <tag>``. This script only collects those results
next to P1 (the |r| >= 0.45, 10-partner graph): per cell and control, the cohort-level mean d with
its 90% and 95% CIs, the Holm p, the cell's reading (section 4 rule; all cohorts and each
subset), GCN vs ElasticNet, and the size of the real and control graphs from the run's
``folds.csv``. It adds no test and no correction across cells (the protocol entry says how cells
are read).

Outputs: results/sweep<tag>.csv and figures/fig_sweep<tag>.png.

Run from the repo root::

    python src/summarize_sweep.py --cells 0.45:3:_lk_p7_sweep_t045_k03 0.8:10:_lk_p7_sweep_t080_k10 \\
        0.45:30:_lk_p7_sweep_t045_k30 --reference 0.45:10:_p1:gnn_pilot_p1 --tag _lk_p7_sweep
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from analyze_controls import verdicts
from config import FIGURES_DIR, RESULTS_DIR

CONTROLS = ("gcn_rewired", "gcn_er", "gcn_empty")
MODELS = ("enet", "gcn") + CONTROLS
SEEDS = list(range(10))


def parse_cell(spec: str) -> dict:
    """'0.45:3:_lk_p7_sweep_t045_k03' -> threshold, cap, analysis tag, run folder (default gnn_pilot<tag>)."""
    parts = spec.split(":")
    t, k, tag = float(parts[0]), int(parts[1]), parts[2]
    return {"threshold": t, "cap": k, "tag": tag, "run": parts[3] if len(parts) > 3 else f"gnn_pilot{tag}"}


def check_run(cell: dict, folds: pd.DataFrame, tab: pd.DataFrame) -> None:
    """Stop unless the run is the cell it is labeled as, and complete (protocol sweep entry)."""
    cfg = json.loads((RESULTS_DIR / cell["run"] / "config.json").read_text())
    want = {"threshold": cell["threshold"], "max_degree": cell["cap"], "seeds": SEEDS, "protocols": ["lso"]}
    got = {k: cfg.get(k) for k in want}
    if got != want or not set(MODELS) <= set(cfg.get("models", [])):
        raise ValueError(f"{cell['run']}: config.json {got} (models {cfg.get('models')}) is not the cell {want}")
    lso = folds[(folds.protocol == "lso") & folds.model.isin(MODELS)]
    units = lso.groupby("model")[["seed", "fold"]].apply(lambda g: len(g.drop_duplicates()))
    if not (units.reindex(list(MODELS)) == 50).all():
        raise ValueError(f"{cell['run']}: not all 50 (seed, fold) units have all five models: {units.to_dict()}")
    real = lso[lso.model == "gcn"].set_index(["seed", "fold"]).n_edges
    rewired = lso[lso.model == "gcn_rewired"].set_index(["seed", "fold"]).n_edges
    if not real.equals(rewired.reindex(real.index)):
        raise ValueError(f"{cell['run']}: the rewired graph does not keep the real graph's edge count")
    rows = tab[(tab.model == "gcn") & (tab.kind == "control")]
    if not (rows.n_seeds == len(SEEDS)).all():
        raise ValueError(f"{cell['run']}: the cohort table does not use all {len(SEEDS)} seeds")


def cell_rows(cell: dict, reference: bool) -> list[dict]:
    """Rows of the summary for one cell: each control and ElasticNet vs the real-graph GCN.

    The reference cell (P1) is a merged analysis of P1's runs, so its config is not checked here.
    """
    tab = pd.read_csv(RESULTS_DIR / f"paired_controls_cohort{cell['tag']}.csv")
    tab = tab[(tab.run == cell["run"]) | tab.run.str.split("+").str[0].eq(cell["run"])]
    folds = pd.read_csv(RESULTS_DIR / cell["run"] / "folds.csv")
    if not reference:
        check_run(cell, folds, tab)
    size = folds[folds.protocol == "lso"].groupby("model")[["n_edges", "mean_degree", "n_isolated"]].mean()
    v = verdicts(tab)
    v = dict(zip(v[v.model == "gcn"].subset, v[v.model == "gcn"].verdict))
    out = []
    for subset, g in tab[tab.model == "gcn"].groupby("subset"):
        base = {**{k: cell[k] for k in ("threshold", "cap", "run")}, "reference_cell": reference,
                "subset": subset, "reading_all_cohorts": v.get("all", "not computed"),
                "reading_subset": v.get(subset, "not computed"),
                "real_n_edges": size.loc["gcn", "n_edges"], "real_mean_degree": size.loc["gcn", "mean_degree"],
                "real_n_isolated": size.loc["gcn", "n_isolated"]}
        for _, r in g.iterrows():
            if r.reference not in CONTROLS + ("enet",):
                continue
            ctrl_size = size.loc[r.reference] if r.reference in size.index else pd.Series(dtype=float)
            out.append({**base, "reference": r.reference, "seeds": r.n_seeds, "mean_diff": r.mean_diff,
                        "ci90_low": r.ci90_low, "ci90_high": r.ci90_high, "ci95_low": r.ci95_low,
                        "ci95_high": r.ci95_high, "p_holm": r.p_holm, "equivalent": r.equivalent,
                        "ref_n_edges": ctrl_size.get("n_edges", np.nan),
                        "ref_n_isolated": ctrl_size.get("n_isolated", np.nan)})
    return out


def make_figure(tab: pd.DataFrame, path, margin: float, tag: str = "") -> None:
    """One panel per control (no edges first): each cell's mean d with 90% (thick) and 95% (thin) CIs.

    All cohorts. Each row names the cell's graph, size, reading and GCN vs ElasticNet; each bar its
    Holm p and whether its 90% CI is inside the margin. The sensitivity subset is in the CSV only.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    import plot_style as ps

    ps.apply_style()
    t = tab[tab.subset == "all"]
    key = ["threshold", "cap", "reference_cell"]
    info = t.drop_duplicates(key).set_index(key)
    cells = sorted(info.index, key=lambda c: info.loc[c, "real_mean_degree"])     # sparse to dense
    enet = t[t.reference == "enet"].set_index(key)

    def label(c):
        th, k, ref = c
        r = info.loc[c]
        return (f"|r| >= {th:g}, top {k} partners per CpG" + ("\nP1 = reference cell (not rerun)" if ref else "")
                + f"\nmean degree {r.real_mean_degree:.1f}; {r.real_n_isolated:.1f} isolated CpGs (mean over folds)"
                + f"\nreading: {r.reading_all_cohorts}"
                + f"\nGCN vs ElasticNet: {enet.loc[c, 'mean_diff']:+.2f} years")

    def p_fmt(x):                                     # 3 digits near 0.05, so 0.0496 does not show as 0.05
        return f"{x:.3f}" if abs(x - 0.05) < 0.005 else f"{x:.2f}"

    def bound(x):                                     # one more digit when 3 digits would show the margin
        return f"{x:+.4f}" if abs(abs(round(x, 3)) - margin) < 1e-9 else f"{x:+.3f}"

    names = {"gcn_rewired": "rewired (same degrees)", "gcn_er": "Erdos-Renyi (same edge count)",
             "gcn_empty": "no edges"}
    order = ("gcn_empty", "gcn_rewired", "gcn_er")    # no edges first: a control can be worse than no graph
    fig, axes = plt.subplots(1, len(order), figsize=(4.6 * len(order), 1.05 * len(cells) + 2.4),
                             sharey=True, sharex=True, squeeze=False)
    y = np.arange(len(cells))
    for ax, ctrl in zip(axes[0], order):
        s = t[t.reference == ctrl].set_index(key).reindex(cells)
        ax.axvspan(-margin, margin, color=ps.GRID, alpha=0.6, lw=0)
        ax.axvline(0, color=ps.INK, lw=0.8)
        ax.hlines(y, s.ci95_low, s.ci95_high, color=ps.ORANGE, lw=1)
        ax.hlines(y, s.ci90_low, s.ci90_high, color=ps.ORANGE, lw=3.2)
        ax.plot(s.mean_diff, y, "o", ms=6, color=ps.ORANGE)
        for yi, (_, r) in zip(y, s.iterrows()):
            ax.text(0.02, yi + 0.34, f"Holm p = {p_fmt(r.p_holm)}; 90% CI {bound(r.ci90_low)} to {bound(r.ci90_high)}: "
                    f"{'inside' if r.equivalent else 'not inside'} ±{margin:g}", transform=ax.get_yaxis_transform(),
                    fontsize=6.5, color=ps.INK_2, va="center", bbox=dict(fc=ps.SURFACE, ec="none", pad=0.5))
        ax.set_yticks(y, [label(c) for c in cells], fontsize=7.5)
        ax.set_ylim(len(cells) - 0.4, -0.6)
        ax.grid(axis="y", visible=False)
        ax.set_title(f"GCN: real graph vs {names[ctrl]}", fontsize=9)
        ax.set_xlabel("MAE(control) - MAE(real graph), years\n(> 0: the real graph has the lower error)", fontsize=8)
    handles = [Patch(color=ps.GRID, alpha=0.6, label=f"±{margin:g} years (equivalence margin)"),
               Line2D([], [], color=ps.ORANGE, lw=3.2, label="90% CI (equivalence test)"),
               Line2D([], [], color=ps.ORANGE, lw=1, label="95% CI (not Holm-adjusted)")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, fontsize=7, frameon=False)
    fig.suptitle("GCN graph-construction sweep (protocol_p1.md section 8): LSO, all cohorts, 10 seeds, cohort-mean "
                 "MAE, mean over (seed, cohort) pairs\nEach cell is read on its own by the section 4 rule (Holm over "
                 "its 3 controls; 'the graph helps' needs all 3 with Holm p < 0.05 and d > 0).\nNo correction across "
                 f"the 3 new cells x 3 controls. Sensitivity without GSE147740: results/sweep{tag}.csv.", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


def main() -> None:
    """Collect the cells next to P1, write the table and the figure."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cells", nargs="+", required=True, help="threshold:cap:analysis_tag[:run]")
    ap.add_argument("--reference", required=True, help="the P1 cell, threshold:cap:analysis_tag:run")
    ap.add_argument("--margin", type=float, default=0.3)
    ap.add_argument("--tag", required=True, help="suffix of the output files")
    args = ap.parse_args()
    rows = cell_rows(parse_cell(args.reference), True)
    for spec in args.cells:
        rows += cell_rows(parse_cell(spec), False)
    tab = pd.DataFrame(rows)
    tab.to_csv(RESULTS_DIR / f"sweep{args.tag}.csv", index=False)
    show = tab[(tab.subset == "all")][["threshold", "cap", "reference", "seeds", "mean_diff", "ci90_low",
                                       "ci90_high", "p_holm", "reading_all_cohorts", "real_mean_degree",
                                       "real_n_isolated"]]
    print(show.round(3).to_string(index=False))
    make_figure(tab, FIGURES_DIR / f"fig_sweep{args.tag}.png", args.margin, args.tag)


if __name__ == "__main__":
    main()
