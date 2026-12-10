"""Read the fits of ``win_checks_fit_lk.py``: checks C2 step 1 and C3, and blends with ensembles.

The checks and their stop rules are in ``reports/plan/gnn_win_ideas.md`` section 8; their details
were fixed in ``log/2026-11-14_lk_gnn_win_checks.md`` before the fits ran. Everything is on the
scoring rows of the 15 inner units (development; no outer-test row). Scale: mean-unit cohort MAE.

  C2 step 1   Does a rotation ensemble (models stopped on different cohort groups) help a GCN more
              than it helps ElasticNet, and more than the same number of model seeds?
  Blends      The C1 rule on blends of the rotation-0 ElasticNet with ensembles of each network.
  C3          Three cheap forms of the ElasticNet-anchored head (K1, K2, K3) against ElasticNet.

Clocks built from the member columns (``arm|r<rotation>|s<rep>``):

  <arm>@r<k>     single-rotation clock: mean of reps 0-2 of rotation k (ElasticNet: its fit)
  <arm>@seeds9   seed ensemble: mean of reps 0-8 of rotation 0
  <arm>@rot      rotation ensemble: mean of the three single-rotation clocks

Outputs in <fit folder>/analysis/. Run from the repo root::

    python src/win_checks_read_lk.py --fit-tag _lk_fit
"""

from __future__ import annotations

import argparse
import json
import re
import sys

import numpy as np
import pandas as pd

from config import RESULTS_DIR
from win_checks_saved_lk import (GAIN_BEST, GAIN_ENET, GRID, LINEAR_SHARE, blend_table, fitted_weights, git_commit,
                                 pair_stats, unit_maes, units_of)

NETS = ("mlp_S", "gcn_S", "gcn_rewired_S", "gcn_empty_S")
G_STOP, D_STOP, C3_GAIN, K1_GRAPH = 0.10, 0.05, 0.05, 0.02       # stop lines of section 8
TIE = 1e-9                                                       # unit differences below this count as ties


def load_fit(folder) -> tuple[pd.DataFrame, pd.DataFrame]:
    """All units of a fit folder: (wide predictions indexed by seed, fold, SampleID; info rows)."""
    frames, infos = [], []
    for path in sorted(folder.glob("pred_s*_f*.csv.gz")):
        seed, fold = map(int, re.fullmatch(r"pred_s(\d+)_f(\d+)\.csv\.gz", path.name).groups())
        df = pd.read_csv(path)
        df.insert(0, "seed", seed)
        df.insert(1, "fold", fold)
        frames.append(df)
        infos.append(pd.read_csv(folder / f"info_s{seed}_f{fold}.csv"))
    wide = pd.concat(frames, ignore_index=True).set_index(["seed", "fold", "SampleID"]).sort_index()
    assert not wide.isna().any().any(), "a unit misses a member column"
    return wide, pd.concat(infos, ignore_index=True)


def add_clocks(wide: pd.DataFrame, n_reps: int, n_reps_rot0: int) -> pd.DataFrame:
    """Add the ensemble clocks (see the module docstring) and the K3 mean to the member columns."""
    out = {}
    for r in range(3):
        out[f"enet@r{r}"] = wide[f"enet|r{r}"]
        for arm in NETS:
            out[f"{arm}@r{r}"] = wide[[f"{arm}|r{r}|s{s}" for s in range(n_reps)]].mean(axis=1)
    for arm in ("enet",) + NETS:
        out[f"{arm}@rot"] = sum(out[f"{arm}@r{r}"] for r in range(3)) / 3
    for arm in NETS:
        out[f"{arm}@seeds9"] = wide[[f"{arm}|r0|s{s}" for s in range(n_reps_rot0)]].mean(axis=1)
    out["k3_enet+mlp_S@r0"] = wide[[f"k3_enet+mlp_S|r0|s{s}" for s in range(n_reps)]].mean(axis=1)
    return pd.concat([wide, pd.DataFrame(out)], axis=1)


def by_seed(per_unit: pd.Series) -> dict:
    """Mean of a per-unit series in each fold-seed group: {"s0": ..., "s1": ..., "s2": ...}."""
    seeds = np.array([u[0] for u in per_unit.index])
    return {f"s{s}": float(per_unit[seeds == s].mean()) for s in sorted(set(seeds))}


def check_c2(wide: pd.DataFrame, n_reps: int) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """C2 step 1. Returns (one row per model, per-unit rows, the rule's reading)."""
    rows, unit_rows, G = [], [], {}
    for arm in ("enet",) + NETS:
        singles = pd.concat([unit_maes(wide, f"{arm}@r{r}") for r in range(3)], axis=1)
        m_rot = unit_maes(wide, f"{arm}@rot")
        g = singles.mean(axis=1) - m_rot
        G[arm] = g
        row = {"model": arm, "mae_clock_r0": singles[0].mean(), "mae_clock_r1": singles[1].mean(),
               "mae_clock_r2": singles[2].mean(), "mae_rotation_ensemble": m_rot.mean(), "G": g.mean(),
               **{f"G_{k}": v for k, v in by_seed(g).items()}}
        unit = pd.DataFrame({"model": arm, "mae_clock_r0": singles[0], "mae_clock_r1": singles[1],
                             "mae_clock_r2": singles[2], "mae_rotation_ensemble": m_rot, "G": g})
        if arm != "enet":
            fits = pd.concat([unit_maes(wide, f"{arm}|r0|s{s}") for s in range(n_reps)], axis=1).mean(axis=1)
            m_seed = unit_maes(wide, f"{arm}@seeds9")
            d = m_seed - m_rot
            row.update(mae_single_fit_r0=fits.mean(), mae_seed_ensemble=m_seed.mean(), D=d.mean(),
                       **{f"D_{k}": v for k, v in by_seed(d).items()})
            unit = unit.assign(mae_single_fit_r0=fits, mae_seed_ensemble=m_seed, D=d)
        rows.append(row)
        unit_rows.append(unit.rename_axis(["seed", "fold"]).reset_index())
    table = pd.DataFrame(rows)
    diff = G["gcn_S"] - G["enet"]
    parts = by_seed(diff)
    d_gcn = float(table.loc[table.model == "gcn_S", "D"].iloc[0])
    reasons = []
    if diff.mean() < G_STOP:
        reasons.append(f"G(GCN on S) - G(ElasticNet) = {diff.mean():.3f} is under {G_STOP}")
    if len({np.sign(v) for v in parts.values()}) > 1:
        reasons.append("G(GCN on S) - G(ElasticNet) changes sign between the fold-seed groups")
    if d_gcn < D_STOP:
        reasons.append(f"D(GCN on S) = {d_gcn:.3f} is under {D_STOP}")
    reading = {"G_gcn_minus_G_enet": float(diff.mean()), "by_fold_seed": parts, "D_gcn_S": d_gcn,
               "c2_rule": "stop W2" if reasons else "go on", "reasons": reasons}
    return table, pd.concat(unit_rows, ignore_index=True), reading


def check_blends(wide: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The C1 rule for blends of ``enet@r0`` with each clock. Returns (pair rows, per-unit rows)."""
    enet = "enet@r0"
    partners = {f"{arm}@{kind}": "neural" for arm in NETS for kind in ("r0", "seeds9", "rot")}
    partners.update({"enet@rot": "linear", "enet_S|r0": "linear", "k2_basis|r0": "linear"})
    pairs, unit_rows = [], []
    for name, kind in partners.items():
        table = blend_table(wide, enet, name)
        table.index = pd.MultiIndex.from_tuples(list(table.index), names=["seed", "fold"])
        m_en, m_p = table[0.0], table[1.0]
        w_fit = fitted_weights(table)
        fit = pd.Series([table.loc[u, w_fit[u[0]]] for u in table.index], index=table.index)
        best = m_en if m_en.mean() <= m_p.mean() else m_p
        stats = pd.DataFrame([pair_stats(g, enet, name) for _, g in units_of(wide)]).mean()
        row = {"partner": name, "kind": kind, "mae_enet": m_en.mean(), "mae_partner": m_p.mean(),
               "mae_blend_w025": table[0.25].mean(), "mae_blend_w050": table[0.5].mean(),
               "mae_blend_fitted": fit.mean(), "gain_enet_fitted": (m_en - fit).mean(),
               "gain_best_fitted": (best - fit).mean(), "gain_enet_w050": (m_en - table[0.5]).mean(),
               **{f"w_fit_{k}": w_fit[int(k[1:])] for k in by_seed(m_en)},
               **{f"gain_enet_{k}": v for k, v in by_seed(m_en - fit).items()},
               **{f"gain_best_{k}": v for k, v in by_seed(best - fit).items()},
               **{f"gain_enet_w050_{k}": v for k, v in by_seed(m_en - table[0.5]).items()}, **stats.to_dict()}
        pairs.append(row)
        unit_rows.append(pd.DataFrame({"partner": name, "mae_enet": m_en, "mae_partner": m_p,
                                       "mae_blend_w050": table[0.5], "mae_blend_fitted": fit}).reset_index())
    pairs = pd.DataFrame(pairs)
    lin_gain = pairs.loc[pairs.kind == "linear", "gain_enet_fitted"].max()
    seeds = sorted(c.split("_")[-1] for c in pairs.columns if c.startswith("w_fit_"))
    ok_en = np.all([pairs[f"gain_enet_{s}"] >= GAIN_ENET for s in seeds], axis=0)
    ok_best = np.all([pairs[f"gain_best_{s}"] >= GAIN_BEST for s in seeds], axis=0)
    pairs["best_linear_gain"] = lin_gain
    pairs["linear_share"] = np.where(pairs["gain_enet_fitted"] > 0, lin_gain / pairs["gain_enet_fitted"], np.inf)
    pairs["c1_rule"] = np.where((pairs.kind == "neural") & ok_en & ok_best & (pairs["linear_share"] < LINEAR_SHARE),
                                "go on", "stop")
    pairs.loc[pairs.kind == "linear", "c1_rule"] = "control"
    return pairs, pd.concat(unit_rows, ignore_index=True)


def three_way(wide: pd.DataFrame) -> pd.DataFrame:
    """Fixed-weight blends of ElasticNet, the MLP on S and a GCN on S (description only).

    Added after C1 was read and before the fits were read. Weights are fixed in advance: equal
    thirds, and one half for ElasticNet with one quarter for each network. Each row also gives the
    two-member blend of ElasticNet and the MLP with the same ElasticNet weight, so the last columns
    say what the GCN adds to an ElasticNet-MLP blend.
    """
    m_en = unit_maes(wide, "enet@r0")
    rows = []
    for kind in ("r0", "seeds9", "rot"):
        for w_en, label in ((1 / 3, "thirds"), (0.5, "half-quarter-quarter")):
            w = (1 - w_en) / 2
            two = wide[["age", "cohort"]].assign(p=w_en * wide["enet@r0"] + (1 - w_en) * wide[f"mlp_S@{kind}"])
            m_two = unit_maes(two, "p")
            for gcn in ("gcn_S", "gcn_rewired_S", "gcn_empty_S"):
                mix = wide[["age", "cohort"]].assign(
                    p=w_en * wide["enet@r0"] + w * wide[f"mlp_S@{kind}"] + w * wide[f"{gcn}@{kind}"])
                m = unit_maes(mix, "p")
                rows.append({"clock": kind, "weights": label, "gcn_arm": gcn, "mae_enet": m_en.mean(),
                             "mae_enet_mlp": m_two.mean(), "mae_three_way": m.mean(), "gain_on_enet": (m_en - m).mean(),
                             **{f"gain_on_enet_{k}": v for k, v in by_seed(m_en - m).items()},
                             "gain_on_enet_mlp": (m_two - m).mean(),
                             **{f"gain_on_enet_mlp_{k}": v for k, v in by_seed(m_two - m).items()}})
    return pd.DataFrame(rows)


def graph_arms(wide: pd.DataFrame, blend_units: pd.DataFrame) -> pd.DataFrame:
    """GCN on S against its controls, alone and inside the blend (paired per unit; description only)."""
    rows = []
    for kind in ("r0", "seeds9", "rot"):
        for scope in ("alone", "blend w=0.5", "blend fitted w"):
            def mae(arm):
                if scope == "alone":
                    return unit_maes(wide, f"{arm}@{kind}")
                col = "mae_blend_w050" if scope == "blend w=0.5" else "mae_blend_fitted"
                u = blend_units[blend_units.partner == f"{arm}@{kind}"].set_index(["seed", "fold"])[col]
                return u
            real = mae("gcn_S")
            for other in ("gcn_rewired_S", "gcn_empty_S", "mlp_S"):
                d = (real - mae(other)).dropna()
                rows.append({"clock": kind, "scope": scope, "comparison": f"gcn_S - {other}", "mean_diff": d.mean(),
                             "sd_diff": d.std(), "units_real_better": int((d < -TIE).sum()), "n_units": len(d),
                             **{f"diff_{k}": v for k, v in by_seed(d).items()}})
    return pd.DataFrame(rows)


def check_c3(wide: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """C3: the K arms against the rotation-0 ElasticNet. Returns (rows, per-unit rows, reading)."""
    m_en = unit_maes(wide, "enet@r0")
    arms = {"enet_S|r0": "ElasticNet refit on S", "k2_basis|r0": "K2 basis ElasticNet on S",
            "k3_enet+mlp_S@r0": "K3 residual MLP on S (3 seeds)", "k1_none|r0": "K1 node terms",
            "k1_real|r0": "K1 real graph", "k1_rew0|r0": "K1 rewired 0", "k1_rew1|r0": "K1 rewired 1"}
    rows, unit_rows, maes = [], [], {}
    for col, label in arms.items():
        m = unit_maes(wide, col)
        maes[col] = m
        gain = m_en - m
        rows.append({"arm": label, "column": col, "mae_enet": m_en.mean(), "mae_arm": m.mean(), "gain": gain.mean(),
                     "sd_gain": gain.std(), "units_better": int((gain > TIE).sum()),
                     "units_tied": int((gain.abs() <= TIE).sum()),
                     **{f"gain_{k}": v for k, v in by_seed(gain).items()}})
        unit_rows.append(pd.DataFrame({"column": col, "mae_enet": m_en, "mae_arm": m})
                         .rename_axis(["seed", "fold"]).reset_index())
    table = pd.DataFrame(rows)
    seed_cols = [c for c in table.columns if re.fullmatch(r"gain_s\d", c)]
    table["passes"] = (table["gain"] >= C3_GAIN) & (table[seed_cols] > 0).all(axis=1)
    passing = set(table.loc[table["passes"], "column"])
    # Arms of the anchored head itself. K2 is a model of ElasticNet's class: its gain raises the
    # ElasticNet bar (section 8). The rewired K1 arms are controls for the graph reading only.
    w1 = sorted(passing & {"k1_none|r0", "k1_real|r0", "k3_enet+mlp_S@r0"})
    k2 = "k2_basis|r0" in passing
    rule = "go on" if w1 else ("stop W1 (only K2 passes: it raises the ElasticNet bar)" if k2 else "stop W1")
    graph = maes["k1_real|r0"] - (maes["k1_rew0|r0"] + maes["k1_rew1|r0"]) / 2      # negative: real is better
    parts = by_seed(graph)
    graph_stop = (-graph.mean() < K1_GRAPH) or len({np.sign(v) for v in parts.values()}) > 1
    vs_k2 = {col: float((maes["k2_basis|r0"] - maes[col]).mean())
             for col in ("k1_none|r0", "k1_real|r0", "k3_enet+mlp_S@r0")}
    reading = {"arms_passing": sorted(passing), "w1_arms_passing": w1, "k2_passes": k2, "c3_rule": rule,
               "gain_of_w1_arms_on_k2": vs_k2, "k1_real_minus_rewired": float(graph.mean()),
               "k1_by_fold_seed": parts, "k1_graph_rule": "stop the graph claim" if graph_stop else "go on"}
    return table, pd.concat(unit_rows, ignore_index=True), reading


def main() -> None:
    """Load the fit folder, run the readouts and write the tables."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fit-tag", required=True, help="suffix of the fit folder, e.g. _lk_fit")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--reps-rot0", type=int, default=9)
    opts = ap.parse_args()
    folder = RESULTS_DIR / f"win_checks{opts.fit_tag}"
    out = folder / "analysis"
    out.mkdir(exist_ok=True)

    wide, info = load_fit(folder)
    n_units = wide.groupby(level=["seed", "fold"]).ngroups
    wide = add_clocks(wide, opts.reps, opts.reps_rot0)
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.float_format", "{:.3f}".format)
    print(f"{n_units} units, {len(wide)} scoring rows")

    c2, c2_units, c2_reading = check_c2(wide, opts.reps)
    pairs, blend_units = check_blends(wide)
    arms = graph_arms(wide, blend_units)
    three = three_way(wide)
    c3, c3_units, c3_reading = check_c3(wide)
    fit_info = (info.groupby(["arm", "rotation"], sort=False)
                .agg(fits=("arm", "size"), fit_s=("fit_s", "mean"), best_epoch=("best_epoch", "mean"),
                     no_training_chosen=("best_epoch", lambda s: int((s == -1).sum())), n_S=("n_S", "mean"))
                .reset_index())
    for name, table in (("c2_step1", c2), ("c2_step1_units", c2_units), ("blend_pairs", pairs),
                        ("blend_units", blend_units), ("graph_arms", arms), ("three_way", three), ("c3", c3),
                        ("c3_units", c3_units), ("fit_info", fit_info)):
        table.round(4).to_csv(out / f"{name}.csv", index=False)
    k3 = info[info.arm == "k3_enet+mlp_S"]
    c3_reading["units_lco_refit_other_alpha"] = int((~k3.groupby(["seed", "fold"])["lco_same_alpha"].first()
                                                      .astype(bool)).sum())
    (out / "readings.json").write_text(json.dumps(
        {"n_units": n_units, "c2_step1": c2_reading, "c3": c3_reading,
         "blend_rule": pairs.set_index("partner")["c1_rule"].to_dict(),
         "command": " ".join([sys.executable, *sys.argv]), "commit": git_commit(), "grid": GRID.tolist()}, indent=2))

    print("\nC2 step 1 (mean-unit cohort MAE, development)")
    print(c2.to_string(index=False))
    print(json.dumps(c2_reading, indent=1))
    show = ["partner", "kind", "mae_enet", "mae_partner", "mae_blend_w050", "mae_blend_fitted", "gain_enet_fitted",
            "gain_enet_s0", "gain_enet_s1", "gain_enet_s2", "gain_best_fitted", "linear_share", "rho_samples",
            "rho_cohort_means", "c1_rule"]
    print("\nBlends with the rotation-0 ElasticNet")
    print(pairs[show].to_string(index=False))
    print("\nGCN on S against its controls (negative: the real graph has the lower error)")
    print(arms.to_string(index=False))
    print("\nThree-way blends with fixed weights (description only)")
    print(three.to_string(index=False))
    print("\nC3")
    print(c3.to_string(index=False))
    print(json.dumps(c3_reading, indent=1))
    print("\nFits")
    print(fit_info.to_string(index=False))


if __name__ == "__main__":
    main()
