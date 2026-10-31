"""Paired comparisons: does a model on the real graph beat the same model on a control graph?

Within a run, a model and its control see the same CpGs, rows, outer fold, and
initial weights (paired seeds); only the graph differs. For every such pair we
take the per-fold difference in test MAE, ``control - model`` (positive = the
real graph helps), and report the mean, SD, an approximate 95% CI (t over
folds; folds share training rows, so treat it as a rough guide), and how many
folds the real graph wins. Every model is also compared with ElasticNet
(``enet - model``; positive = better than ElasticNet).

Pairs: X_rewired, X_er, X_empty vs X (co-methylation graph); X_prior_rewired vs
X_prior; X_typed_rewired, X_typed_er, X_typed_empty vs X_typed (rgcn = rgcn_typed). X_typed_shuffled
vs X_typed is a secondary control (kind ``control_secondary``): reported with the same statistics,
but outside the Holm family and the reading rule (protocol_p1.md section 8, 2026-10-23 23:25).
The push's secondary graphs (S0 C7) pair the same way: X_signed_rewired, X_signed_er,
X_signed_empty vs X_signed (X_signed_shuffled: secondary), and X_ageadj_rewired, X_ageadj_er,
X_ageadj_empty vs X_ageadj.

Cohort-level test (``--cohort``; the primary test of reports/plan/protocol_p1.md section 4).
Under LSO every cohort (the LSO unit, ``data.study_groups``) is in the test fold once per seed.
For each pair we take d = MAE(reference) - MAE(model) of every (seed, cohort) cell and average
over all cells (= the mean over cohorts of the seed-averaged difference; positive = the model,
e.g. the real graph, is better). The cells are not independent: in one seed, the cohorts of an
outer test fold share one fitted model pair and one control-graph draw, and a cohort recurs in
every seed. So the primary SE is two-way cluster-robust (clusters: (seed, fold) units and
cohorts) with a t reference distribution (df = min(#units, #cohorts) - 1). p-values are
Holm-corrected within each family of real-vs-control pairs, and equivalence is a TOST (the 90%
CI inside +-``--margin`` years). Also reported: a sign-flip test over (seed, fold) units (Monte
Carlo, 100,000 draws), and the Wilcoxon test and bootstrap over cohorts. The last two treat cohorts as independent and are
anti-conservative: in the pilot, gcn vs gcn_er gave Wilcoxon p = 0.005 but p = 0.21 when whole
(seed, fold) units were flipped. Also: cohorts won and the sample-weighted mean. ``--merge``
treats the runs as one (models from runs on the same outer folds; checked), so they can be
compared (``--extra``); a model name present in several runs is taken from the first.

Outputs: results/paired_controls<tag>.csv and figures/fig_graph_controls<tag>.png; with
``--cohort``, results/paired_controls_cohort<tag>.csv (``--tag``, default empty).

Run from ``Agent/``::

    C:\\venvs\\cs224w\\Scripts\\python.exe src/analyze_controls.py --runs gnn_pilot gnn_pilot_linear
    C:\\venvs\\cs224w\\Scripts\\python.exe src/analyze_controls.py --runs gnn_pilot_p1 gnn_pilot_p1_linear \\
        --cohort --merge --extra gcn:mlp gcn:lgbm mlp:lgbm --tag _p1
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from scipy import stats

from config import FIGURES_DIR, RESULTS_DIR
from data import study_groups
from train_gnn import graph_desc, model_label, parse_model

DOMINANT_COHORT = "GSE147740"   # 1,024 samples; dominates the LSO error (sensitivity analysis)

CONTROL_OF = {"rewired": "comethyl", "er": "comethyl", "empty": "comethyl", "prior_rewired": "prior",
              "typed_rewired": "typed", "typed_er": "typed", "typed_empty": "typed", "typed_shuffled": "typed",
              "signed_rewired": "signed", "signed_er": "signed", "signed_empty": "signed",
              "signed_shuffled": "signed", "ageadj_rewired": "ageadj", "ageadj_er": "ageadj",
              "ageadj_empty": "ageadj"}
SECONDARY_CONTROLS = {"typed_shuffled", "signed_shuffled"}   # reported, but not in the Holm family or the reading
PRIMARY_KINDS = ("rewired", "er", "empty")      # the three controls of the reading rule (family prefix dropped)


def key(name: str) -> tuple:
    residual, arch, graph = parse_model(name)
    return residual, arch, graph, name.partition("@")[2]


def pairs(models: list[str]) -> list[tuple[str, str, str]]:
    """(model, reference, kind) pairs present in ``models``.

    kind is 'control', 'control_secondary' (``SECONDARY_CONTROLS``) or 'vs_enet'.
    """
    by_key = {key(m): m for m in models}
    out = []
    for m in models:
        residual, arch, graph, spec = key(m)
        if graph in CONTROL_OF:
            base = by_key.get((residual, arch, CONTROL_OF[graph], spec))
            if base:
                out.append((base, m, "control_secondary" if graph in SECONDARY_CONTROLS else "control"))
        if m != "enet" and "enet" in models:
            out.append((m, "enet", "vs_enet"))
    return out


def paired_table(runs: list[str], seeds: list[int] | None = None) -> pd.DataFrame:
    rows = []
    for run in runs:
        folds = pd.read_csv(RESULTS_DIR / run / "folds.csv")
        if seeds is not None:
            folds = folds[folds.seed.isin(seeds)]
        if not np.isfinite(folds.test_mae).all():     # NaN would be dropped silently below
            raise ValueError(f"{run}: non-finite test_mae in folds.csv")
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


def cohort_mae(runs: list[str], merge: bool,
               seeds: list[int] | None = None) -> dict[str, tuple[pd.DataFrame, pd.Series, pd.Series, dict]]:
    """Per run (or one merged entry ``'+'.join(runs)``), under LSO (only ``seeds`` if given):

    * per-seed cohort MAE: rows (seed, cohort), one column per model;
    * the outer fold of each (seed, cohort) (the fitted model pair that scored it);
    * samples per cohort; seeds per model.
    """
    out = {}
    for run in runs:
        pred = pd.read_csv(RESULTS_DIR / run / "predictions.csv.gz")
        pred = pred[(pred.protocol == "lso") & (True if seeds is None else pred.seed.isin(seeds))].copy()
        if not np.isfinite(pred.pred).all():           # NaN would be dropped silently by the means below
            raise ValueError(f"{run}: non-finite predictions in predictions.csv.gz")
        pred["cohort"] = study_groups(pred)
        pred["err"] = (pred.pred - pred.age).abs()
        per_seed = pred.groupby(["seed", "cohort", "model"]).err.mean().unstack("model")
        fold = pred.groupby(["seed", "cohort"]).fold.agg(["min", "max"])
        if (fold["min"] != fold["max"]).any():
            raise ValueError(f"{run}: a cohort is split across outer folds")
        n = pred.drop_duplicates("SampleID").groupby("cohort").size()
        out[run] = (per_seed, fold["min"].rename("fold"), n, pred.groupby("model").seed.nunique().to_dict())
    if merge and len(out) > 1:
        parts = list(out.values())
        merged, fold, n, seeds = parts[0][0], parts[0][1], parts[0][2], dict(parts[0][3])
        for tab, fold2, n2, s2 in parts[1:]:
            common = fold.index.intersection(fold2.index)
            if not n2.equals(n) or not fold.loc[common].equals(fold2.loc[common]):
                raise ValueError("runs have different cohorts, samples or outer folds; cannot merge")
            new = [m for m in tab.columns if m not in merged.columns]
            merged = merged.join(tab[new], how="outer")
            fold = pd.concat([fold, fold2.drop(common)]).sort_index()
            seeds.update({m: s2[m] for m in new})
        out = {"+".join(runs): (merged.reindex(fold.index), fold, n, seeds)}
    return out


def holm(p: np.ndarray) -> np.ndarray:
    """Holm-adjusted p-values."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def twoway_cluster_mean(d: np.ndarray, unit: np.ndarray, cohort: np.ndarray) -> tuple[float, float, int]:
    """Mean of the cells ``d`` and its two-way cluster-robust SE (Cameron, Gelbach and Miller 2011).

    Cells are (seed, cohort). Clusters: the (seed, fold) unit, whose cohorts share one fitted model
    pair and one control-graph draw, and the cohort, which recurs in every seed. V = V_unit +
    V_cohort - V_cell, each with a G / (G - 1) small-sample factor; if V <= 0, the larger one-way
    variance is used. Returns (mean, se, df) with df = min(G_unit, G_cohort) - 1.
    """
    n = len(d)
    psi = (d - d.mean()) / n

    def v(groups):
        sums = pd.Series(psi).groupby(np.asarray(groups)).sum().to_numpy()
        g = len(sums)
        return g / (g - 1) * float((sums ** 2).sum()), g

    (vu, gu), (vc, gc), (vi, _) = v(unit), v(cohort), v(np.arange(n))
    var = vu + vc - vi
    if var <= 0:
        var = max(vu, vc)
    return float(d.mean()), float(np.sqrt(var)), min(gu, gc) - 1


def unit_signflip_p(d: np.ndarray, unit: np.ndarray, n_perm: int = 100_000, seed: int = 0) -> float:
    """Two-sided sign-flip p for the mean of ``d``; all cells of one (seed, fold) unit flip together."""
    codes, uniq = pd.factorize(np.asarray(unit))
    sums = np.bincount(codes, weights=d, minlength=len(uniq))
    obs, rng, hits = abs(sums.sum()), np.random.default_rng(seed), 0
    for start in range(0, n_perm, 10_000):
        flips = rng.choice([-1.0, 1.0], size=(min(10_000, n_perm - start), len(uniq)))
        hits += int((np.abs(flips @ sums) >= obs - 1e-12).sum())
    return (1 + hits) / (1 + n_perm)


def cohort_stats(D: pd.Series, fold: pd.Series, w: pd.Series, margin: float, n_boot: int = 10_000) -> dict:
    """Paired statistics of the per-seed cohort differences ``D`` (index (seed, cohort)).

    Primary (protocol_p1.md section 4): the mean over all (seed, cohort) cells, which equals the
    mean over cohorts of the seed-averaged difference, with a two-way cluster-robust t test and
    CIs. Secondary: sign-flip test over (seed, fold) units; Wilcoxon and bootstrap over cohorts
    (both treat cohorts as independent, which they are not); the sample-weighted mean.
    ``fold``: outer fold per (seed, cohort); ``w``: samples per cohort.
    """
    D = D.dropna()
    seeds, cohorts = D.index.get_level_values("seed"), D.index.get_level_values("cohort")
    unit = np.array([f"{s}-{f}" for s, f in zip(seeds, fold.reindex(D.index).to_numpy())])
    mean, se, df = twoway_cluster_mean(D.to_numpy(), unit, np.asarray(cohorts))
    t95, t90 = stats.t.ppf(0.975, df), stats.t.ppf(0.95, df)
    dc = D.groupby(level="cohort").mean()                      # seed-averaged difference per cohort
    boot = np.random.default_rng(0).choice(dc.to_numpy(), size=(n_boot, len(dc)), replace=True).mean(axis=1)
    lo90, hi90 = mean - t90 * se, mean + t90 * se
    return {"n_cohorts": len(dc), "n_seeds": len(np.unique(seeds)), "n_units": len(np.unique(unit)),
            "mean_diff": mean, "se_cluster": se, "df": df,
            "p_cluster": float(2 * stats.t.sf(abs(mean) / se, df)) if se > 0 else 1.0,
            "ci95_low": mean - t95 * se, "ci95_high": mean + t95 * se, "ci90_low": lo90, "ci90_high": hi90,
            "equivalent": bool(lo90 > -margin and hi90 < margin),
            "p_signflip_units": unit_signflip_p(D.to_numpy(), unit),
            "p_wilcoxon_cohorts": float(stats.wilcoxon(dc).pvalue) if np.any(dc != 0) else 1.0,
            "boot95_low_cohorts": np.quantile(boot, 0.025), "boot95_high_cohorts": np.quantile(boot, 0.975),
            "median_diff": float(dc.median()), "wins": int((dc > 0).sum()),
            "weighted_mean_diff": float(np.average(dc, weights=w.reindex(dc.index)))}


def cohort_table(runs: list[str], merge: bool, extra: list[str], margin: float,
                 seeds: list[int] | None = None) -> pd.DataFrame:
    """Cohort-level paired tests for every pair of ``pairs`` (+ ``extra`` 'model:reference' pairs)."""
    rows = []
    for run, (tab, fold, n, seeds) in cohort_mae(runs, merge, seeds).items():
        models = list(tab.columns)
        wanted = [tuple(e.split(":", 1)) for e in extra]
        dropped = [f"{m}:{r}" for m, r in wanted if m not in models or r not in models]
        if dropped:
            print(f"WARNING [{run}]: --extra pairs not computed (model missing): {dropped}")
        todo = pairs(models) + [(m, r, "extra") for m, r in wanted if m in models and r in models]
        cohorts = tab.index.get_level_values("cohort")
        for subset, keep in (("all", np.ones(len(tab), bool)),
                             (f"without {DOMINANT_COHORT}", cohorts != DOMINANT_COHORT)):
            t = tab[keep]
            for model, ref, kind in todo:
                if seeds.get(model) != seeds.get(ref):
                    print(f"WARNING [{run}]: {model} has {seeds.get(model)} seeds, {ref} {seeds.get(ref)}; "
                          "using the seeds both have")
                both = t[[model, ref]].dropna()
                cm = both.groupby(level="cohort").mean()
                rows.append({"run": run, "subset": subset, "kind": kind, "model": model, "reference": ref,
                             "seeds_model": seeds.get(model), "seeds_ref": seeds.get(ref),
                             "model_mae_cohort_mean": cm[model].mean(), "ref_mae_cohort_mean": cm[ref].mean(),
                             **cohort_stats(both[ref] - both[model], fold, n, margin)})
    out = pd.DataFrame(rows)
    out["p_holm"] = np.nan
    ctrl = out.kind == "control"
    for _, idx in out[ctrl].groupby(["run", "subset", "model"]).groups.items():  # family: one real-graph model
        out.loc[idx, "p_holm"] = holm(out.loc[idx, "p_cluster"].to_numpy())
    return out


def verdicts(tab: pd.DataFrame) -> pd.DataFrame:
    """Reading rule of protocol_p1.md section 4 for every real-graph model with all three controls.

    Significance is checked before equivalence, in both directions; a significant effect whose 90%
    CIs also lie inside the margin is marked as smaller than the margin.
    """
    rows = []
    t = tab[tab.kind == "control"]
    for (run, subset, model), g in t.groupby(["run", "subset", "model"]):
        kinds = [parse_model(r)[2].removeprefix("typed_").removeprefix("signed_").removeprefix("ageadj_")
                 for r in g.reference]
        if not set(PRIMARY_KINDS) <= set(kinds):
            continue
        g = g[[k in PRIMARY_KINDS for k in kinds]]
        sig = g.p_holm < 0.05
        small = " (smaller than the equivalence margin)" if g.equivalent.all() else ""
        if (sig & (g.mean_diff > 0)).all():
            v = "the graph helps" + small
        elif (sig & (g.mean_diff < 0)).all():
            v = "the graph hurts" + small
        elif g.equivalent.all():
            v = "no useful graph effect"
        else:
            v = "inconclusive"
        rows.append({"run": run, "subset": subset, "model": model, "verdict": v})
    return pd.DataFrame(rows)


def graph_note(runs: list[str]) -> str:
    """The co-methylation graph settings of the runs (from their config.json), for figure scope lines."""
    notes = []
    for run in runs:
        path = RESULTS_DIR / run / "config.json"
        if not path.exists():
            continue
        gd = graph_desc(json.loads(path.read_text()))
        if gd:
            notes.append(gd)
    return "; ".join(dict.fromkeys(notes))


def make_figure(tab: pd.DataFrame, path, note: str = "") -> None:
    """Forest plot of the paired MAE differences, one panel per protocol; ``note`` goes above."""
    import matplotlib.pyplot as plt

    import plot_style as ps

    ps.apply_style()
    t = tab[tab.kind.str.startswith("control")].copy()
    if t.empty:
        return
    t["label"] = [f"{model_label(m, ' ')}  vs  {model_label(r, ' ').split('(')[-1].rstrip(')')}"
                  f"{'' if run == 'gnn_pilot' else '  [' + run.removeprefix('gnn_pilot_') + ']'}"
                  f"{'  (secondary)' if kind == 'control_secondary' else ''}"
                  for m, r, run, kind in zip(t.model, t.reference, t.run, t.kind)]
    labels = list(dict.fromkeys(t.label))
    protocols = [p for p in ("random", "lso") if p in set(t.protocol)]
    fig, axes = plt.subplots(1, len(protocols), figsize=(6 * len(protocols), 0.42 * len(labels) + 1.4),
                             sharey=True, squeeze=False)
    for ax, protocol in zip(axes[0], protocols):
        s = t[t.protocol == protocol].set_index("label").reindex(labels)
        y = np.arange(len(labels))
        sec = s.kind.eq("control_secondary").to_numpy()
        mid, lo, hi = (s[c].to_numpy(dtype=float) for c in ("mean_diff", "ci_low", "ci_high"))
        for mask, color in ((~sec, ps.PROTOCOL_COLORS[protocol]), (sec, ps.INK_2)):   # secondary in grey
            if mask.any():
                ax.errorbar(mid[mask], y[mask], xerr=[(mid - lo)[mask], (hi - mid)[mask]], fmt="o", color=color,
                            ecolor=ps.INK_2, elinewidth=1, capsize=2.5)
        for yi, (w, n) in enumerate(zip(s.wins, s.n_folds)):
            if pd.notna(n):                                    # outside the axes, clear of the CI caps
                ax.text(1.01, yi, f"{int(w)}/{int(n)}", transform=ax.get_yaxis_transform(), ha="left", va="center",
                        fontsize=7, color=ps.INK_2, clip_on=False)
        ax.axvline(0, color=ps.INK, lw=0.8)
        ax.set_yticks(y, labels, fontsize=8)
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("MAE(control) - MAE(real graph), years  (> 0: the real graph has the lower error)")
        ax.set_title(f"{ps.PROTOCOL_LABELS[protocol]}: per-fold pairs, a rough guide, not the primary test\n"
                     "(mean and rough 95% t CI over (seed, fold) units;\n"
                     "at right: units where the real graph has the lower MAE)", fontsize=9)
    if note:
        fig.suptitle(note, fontsize=9)
        fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


def cohort_note(tab: pd.DataFrame, runs: list[str], seeds: list[int] | None) -> str:
    """Scope lines above the cohort figure; the readings only when the run's seeds are all used.

    The reading is the one for all cohorts; the other subsets' readings are shown as sensitivity.
    """
    t = tab[tab.subset == "all"]
    gn = graph_note(runs)
    scope = (f"{' + '.join(runs)}{'; ' + gn if gn else ''}\nLSO; {int(t.n_cohorts.max())} cohorts; "
             f"{int(t.n_units.max())} (seed, fold) units")
    if seeds:
        return f"{scope}; seeds {', '.join(map(str, seeds))} only: a sensitivity check, not the reading"
    lines = [f"{scope}; {int(t.n_seeds.max())} seeds"]
    v = verdicts(tab)
    for subset in sorted(set(v.subset), key=lambda s: s != "all"):
        g = v[v.subset == subset]
        reading = "; ".join(f"{model_label(m, ' ')}: {r}" for m, r in zip(g.model, g.verdict))
        lines.append(f"Reading (section 4, all cohorts): {reading}" if subset == "all"
                     else f"{subset} (sensitivity, does not decide): {reading}")
    return "\n".join(lines)


def make_cohort_figure(tab: pd.DataFrame, path, margin: float, note: str = "") -> None:
    """Forest plot of the cohort-level test (``--cohort``).

    Left: real graph vs each control (the primary test), with the 90% CI (thick; the equivalence
    test), the 95% CI (thin; not Holm-adjusted) from the two-way cluster-robust SE, the Holm p of
    each control (all cohorts) and the +-margin band. Right: each model vs ElasticNet. Filled
    markers: all cohorts; open markers: without GSE147740 (sensitivity). A secondary control is
    grey in both panels. ``note`` (scope and reading; see ``cohort_note``) goes above the panels.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    import plot_style as ps

    ps.apply_style()
    panels = [("control", "MAE(control) - MAE(real graph), years  (> 0: the real graph has the lower error)",
               "Real graph vs control graph"),
              ("vs_enet", "MAE(ElasticNet) - MAE(model), years  (> 0: better than ElasticNet)",
               "Each model vs ElasticNet")]
    subsets = list(dict.fromkeys(tab.subset))
    of_kind = {k: tab[tab.kind.str.startswith(k)] for k, _, _ in panels}     # 'control' includes the secondary
    rows = {k: list(dict.fromkeys(zip(t.model, t.reference))) for k, t in of_kind.items()}
    sec = tab[tab.kind == "control_secondary"]
    secondary = set(zip(sec.model, sec.reference)) | {(r, "enet") for r in sec.reference}
    prim = tab[(tab.kind == "control") & (tab.subset == "all")].set_index(["model", "reference"])

    def p_fmt(x):                                     # 3 digits near 0.05, so 0.0496 does not show as 0.05
        return f"{x:.3f}" if abs(x - 0.05) < 0.005 else f"{x:.2f}"

    def bound(x):                                     # one more digit when 3 digits would show the margin
        return f"{x:+.4f}" if abs(abs(round(x, 3)) - margin) < 1e-9 else f"{x:+.3f}"

    def row_label(m, r):
        label = f"{model_label(m, ' ')} vs {model_label(r, ' ')}"
        if (m, r) in secondary:
            return label + "\n(secondary, not in the reading)"
        if (m, r) not in prim.index:
            return label
        p = prim.loc[(m, r)]
        return (label + f"\nall cohorts: Holm p = {p_fmt(p.p_holm)}\n90% CI {bound(p.ci90_low)} to "
                f"{bound(p.ci90_high)}: {'inside' if p.equivalent else 'not inside'} ±{margin:g}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 0.62 * max(len(r) for r in rows.values()) + 1.9), squeeze=False)
    for ax, (kind, xlabel, title) in zip(axes[0], panels):
        t = of_kind[kind]
        pairs_k = rows[kind]
        if kind == "control":
            ax.axvspan(-margin, margin, color=ps.GRID, alpha=0.6, lw=0)
        ax.axvline(0, color=ps.INK, lw=0.8)
        for j, subset in enumerate(subsets):
            s = t[t.subset == subset].set_index(["model", "reference"]).reindex(pairs_k)
            y = np.arange(len(pairs_k)) + (0.18 * j if len(subsets) > 1 else 0)
            color = np.array([ps.INK_2 if pr in secondary else ps.ORANGE if kind == "control" else ps.BLUE
                              for pr in pairs_k], dtype=object)
            ax.hlines(y, s.ci95_low, s.ci95_high, color=list(color), lw=1)
            ax.hlines(y, s.ci90_low, s.ci90_high, color=list(color), lw=3.2)
            for yi, x, c in zip(y, s.mean_diff, color):
                ax.plot(x, yi, "o", ms=6, mfc=c if j == 0 else ps.SURFACE, mec=c, mew=1.4)
        ax.set_yticks(np.arange(len(pairs_k)), [row_label(m, r) for m, r in pairs_k], fontsize=8)
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        ax.set_xlabel(xlabel, fontsize=8)
        ax.set_title(f"{title} (mean over seed x cohort cells)", fontsize=9)
    handles = [Patch(color=ps.GRID, alpha=0.6, label=f"±{margin:g} years (equivalence margin)"),
               Line2D([], [], color=ps.INK_2, lw=3.2, label="90% CI (equivalence test)"),
               Line2D([], [], color=ps.INK_2, lw=1, label="95% CI (not Holm-adjusted)")]
    handles += [Line2D([], [], ls="", marker="o", ms=6, mfc=ps.INK_2 if j == 0 else ps.SURFACE, mec=ps.INK_2,
                       mew=1.4, label="all cohorts" if subset == "all" else f"{subset} (sensitivity)")
                for j, subset in enumerate(subsets)]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=len(handles), fontsize=7,
               frameon=False)                                     # below the panels, off the data
    if note:
        fig.suptitle(note, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=["gnn_pilot"])
    ap.add_argument("--cohort", action="store_true", help="cohort-level paired tests (LSO) only")
    ap.add_argument("--merge", action="store_true", help="--cohort: treat the runs as one (same folds)")
    ap.add_argument("--extra", nargs="*", default=[], help="--cohort: more 'model:reference' pairs")
    ap.add_argument("--margin", type=float, default=0.3, help="--cohort: equivalence margin in years")
    ap.add_argument("--tag", default="", help="suffix of the output files (both modes)")
    ap.add_argument("--seeds", nargs="+", type=int, help="use only these seeds (sensitivity checks)")
    args = ap.parse_args()
    runs = [r for r in args.runs if (RESULTS_DIR / r / "folds.csv").exists()]
    missing = sorted(set(args.runs) - set(runs))
    if missing:
        print("skipped (no folds.csv):", missing)
    if args.cohort and missing:
        raise SystemExit(f"--cohort needs every run in --runs; no folds.csv for {missing}")
    if args.cohort:
        tab = cohort_table(runs, args.merge, args.extra, args.margin, args.seeds)
        tab.to_csv(RESULTS_DIR / f"paired_controls_cohort{args.tag}.csv", index=False)
        show = tab[["subset", "kind", "model", "reference", "model_mae_cohort_mean", "ref_mae_cohort_mean",
                    "mean_diff", "se_cluster", "ci95_low", "ci95_high", "p_cluster", "p_holm", "equivalent",
                    "p_signflip_units", "p_wilcoxon_cohorts", "wins", "n_seeds"]]
        print(show.round(4).to_string(index=False))
        v = verdicts(tab)
        if len(v):
            print(v.to_string(index=False))
        make_cohort_figure(tab, FIGURES_DIR / f"fig_graph_controls_cohort{args.tag}.png", args.margin,
                           cohort_note(tab, runs, args.seeds))
        return
    tab = paired_table(runs, args.seeds)
    tab.to_csv(RESULTS_DIR / f"paired_controls{args.tag}.csv", index=False)
    show = tab[["run", "kind", "model", "reference", "protocol", "n_folds", "model_mae", "ref_mae", "mean_diff",
                "ci_low", "ci_high", "wins"]]
    print(show.round(3).to_string(index=False))
    gn = graph_note(runs)
    make_figure(tab, FIGURES_DIR / f"fig_graph_controls{args.tag}.png", " + ".join(runs) + (f"; {gn}" if gn else ""))


if __name__ == "__main__":
    main()
