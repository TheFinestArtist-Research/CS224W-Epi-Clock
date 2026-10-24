"""Across-cell summary of the GCN graph-construction sweep (protocol_p1.md section 8, sweep entry).

Every cell of the sweep is one ``train_gnn.py`` run analyzed on its own with
``analyze_controls.py --runs <run> --cohort --tag <tag>``. This script only collects those results
next to P1 (the |r| >= 0.45, 10-partner graph): per cell and control, the cohort-level mean d with
its 90% and 95% CIs, the Holm p, the cell's reading (section 4 rule, all cohorts), GCN vs
ElasticNet, and the size of the real and control graphs from the run's ``folds.csv``. It adds no
test and no correction across cells (the protocol entry says how cells are read).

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
    reading = v[(v.model == "gcn") & (v.subset == "all")].verdict
    out = []
    for subset, g in tab[tab.model == "gcn"].groupby("subset"):
        base = {**{k: cell[k] for k in ("threshold", "cap", "run")}, "reference_cell": reference,
                "subset": subset, "reading_all_cohorts": reading.iloc[0] if len(reading) else "not computed",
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


def make_figure(tab: pd.DataFrame, path, margin: float) -> None:
    """One panel per control: each cell's mean d with 90% (thick) and 95% (thin) CIs, all cohorts."""
    import matplotlib.pyplot as plt

    import plot_style as ps

    ps.apply_style()
    t = tab[tab.subset == "all"]
    cells = list(dict.fromkeys(zip(t.threshold, t.cap, t.reference_cell)))
    labels = [f"|r| >= {th:g}, {k} partners" + (" (P1)" if ref else "") for th, k, ref in cells]
    fig, axes = plt.subplots(1, len(CONTROLS), figsize=(4.2 * len(CONTROLS), 0.55 * len(cells) + 1.6),
                             sharey=True, squeeze=False)
    names = {"gcn_rewired": "rewired", "gcn_er": "Erdos-Renyi", "gcn_empty": "no edges"}
    for ax, ctrl in zip(axes[0], CONTROLS):
        s = t[t.reference == ctrl].set_index(["threshold", "cap", "reference_cell"]).reindex(cells)
        y = np.arange(len(cells))
        ax.axvspan(-margin, margin, color=ps.GRID, alpha=0.6, lw=0)
        ax.axvline(0, color=ps.INK, lw=0.8)
        ax.hlines(y, s.ci95_low, s.ci95_high, color=ps.ORANGE, lw=1)
        ax.hlines(y, s.ci90_low, s.ci90_high, color=ps.ORANGE, lw=3.2)
        ax.plot(s.mean_diff, y, "o", ms=6, color=ps.ORANGE)
        ax.set_yticks(y, labels, fontsize=8)
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        ax.set_title(f"GCN: real graph vs {names[ctrl]}", fontsize=9)
        ax.set_xlabel("MAE(control) - MAE(real), years (> 0: real graph helps)", fontsize=8)
    fig.suptitle(f"Mean over seed x cohort cells, 90% / 95% CI; band: +-{margin:g} years", fontsize=9)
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
    make_figure(tab, FIGURES_DIR / f"fig_sweep{args.tag}.png", args.margin)


if __name__ == "__main__":
    main()
