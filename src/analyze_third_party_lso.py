"""P3-P5 analysis: the published GNN clocks under leave-study-out, by graph arm, next to P6.

reports/plan/protocol_p1.md sections 6 and 8 fix the rules. Each published model was trained once
per (outer fold, graph arm) on the Kaggle GraphAge data, with the epoch chosen on validation
studies only. The P6 baselines were fitted on the same inner-train rows and chosen on the same
validation rows. This script only reads finished runs; it fits nothing.

Runs (``--run``):
  graphage_lso          P3, GraphAge (arms real, rewired, none)
  relage_lso            P4, RelAge-GNN (arms real, none)
  graphage_seq_lso      P5, graphage-seq (arms real, none)
  relage_lso_p10        P10: the P4 folder with its rewired arm (arms real, rewired, none, read as P3)
  graphage_seq_lso_p10  P10: the P5 folder with its rewired arm (arms real, rewired, none, read as P3)
The P10 keys (protocol section 8, "P10 run rules", 2026-10-31) write to analysis_p10/ and
figures/fig_<key>.png, so the P4 and P5 readings in analysis/ do not change.

Inputs:
  results/third_party/<run>/predictions_f<F>_<arm>.csv.gz   sample, dataset, age, pred, split
  results/third_party/<run>/summary_f<F>_<arm>.json         chosen epoch, stop reason, ...
  results/graphage_lso_baselines/predictions.csv.gz         P6: ElasticNet, LightGBM (seed 0),
                                                            AltumAge-style MLP (seeds 0-2)
  results/graphage_lso_baselines/splits.csv                 the rows of every outer fold
  results/graphage_split/predictions_cv.csv.gz              our earlier ElasticNet (outer-train
                                                            rows, inner CV, refit; seed-0 LSO)

Checks (a failure stops the script): every run's validation and test rows equal P6's rows for
its fold, the ages agree, every test sample has exactly one finite prediction per model, and a
run's validation and test MAE equal its summary's. A fold rerun under a tag is read with
``--fold-tag F=TAG`` (all arms of that fold). ``--arm-tag F:ARM=TAG`` (repeatable) reads only that
arm of that fold from its tagged files, e.g. a P10 cap-200 rerun (``0:none=_cap200``); the other
arms stay untagged. It needs ``--out-suffix NAME``, which writes to analysis_<NAME>/ (or
analysis_p10_<NAME>/) and figures/fig_<run>_<NAME>.png, so a tagged reading never goes to analysis/.
A tagged arm with no files under its tag, or with no summary yet, stops the script before it
writes anything (a wrong tag must not quietly drop the fold).

Comparisons use the folds that every compared model finished (``n_folds`` in the outputs). A
fold whose run stalled or is missing is listed in runs.csv and left out of every comparison. A
pair with no such fold (e.g. an arm that stalled in every fold) still gets a row in paired.csv,
with n_folds 0 and a "not computed" reading, and the figure lists the arm with its status.

Paired statistics (one run per arm, so descriptive): for a pair (model, reference), d_s =
MAE_s(reference) - MAE_s(model) for each test study s (positive = the model is better), averaged
over studies, with ``analyze_controls.cohort_stats`` (seed 0 only: the two-way cluster SE reduces
to clustering by outer fold, df = folds - 1). Also the difference in pooled MAE over all test
samples and per fold. The "reading" column applies the section 8 rule (see ``reading``).

Outputs (results/third_party/<run>/analysis/, or for a P10 key or with ``--out-suffix`` the folder
named above):
  runs.csv            one row per (fold, arm): status (finished, not trained (stall rule), started
                      with no summary, missing), chosen epoch, epochs run, stop reason, possibly
                      capped, validation and test MAE; for a stall, train_r2_epochs = the number
                      of training R2 values the rule saw (epochs_run counts epochs with a
                      validation pass, so it can be one less)
  metrics.csv         pooled test metrics per model over the common folds, and study-macro MAE
  metrics_by_study.csv  per-study n, MAE and bias per model
  paired.csv          one row per pair: cohort-level statistics, pooled and per-fold differences
                      (no sample-weighted mean: with one run it equals the pooled difference)
And figures/fig_<run>.png (fig_<run>_<NAME>.png with --out-suffix).

Run from the repo root::

    C:/venvs/cs224w/Scripts/python.exe src/analyze_third_party_lso.py --run graphage_lso
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_controls import cohort_stats
from baselines_graphage_split import metrics_row
from config import FIGURES_DIR, RESULTS_DIR

RUNS = {"graphage_lso": ("GraphAge", ("real", "rewired", "none")),
        "relage_lso": ("RelAge-GNN", ("real", "none")),
        "graphage_seq_lso": ("graphage-seq", ("real", "none")),
        "relage_lso_p10": ("RelAge-GNN", ("real", "rewired", "none")),
        "graphage_seq_lso_p10": ("graphage-seq", ("real", "rewired", "none"))}
# P10 keys (protocol section 8, "P10 run rules", 2026-10-31): the P4 and P5 run folders with their
# rewired arm, read as P3. They write to analysis_p10/, so analysis/ keeps the P4 and P5 readings.
P10_FOLDERS = {"relage_lso_p10": "relage_lso", "graphage_seq_lso_p10": "graphage_seq_lso"}
FOLDS = range(5)
P6 = RESULTS_DIR / "graphage_lso_baselines"
CV_PRED = RESULTS_DIR / "graphage_split" / "predictions_cv.csv.gz"
ENET, LGBM, MLP = "ElasticNet", "LightGBM", "AltumAge-style MLP, seed ensemble"
ENET_REFIT = "ElasticNet (outer-train rows, inner 5-fold CV, refit)"
BASELINES = (ENET, LGBM, MLP, ENET_REFIT)

# Reading rule (protocol_p1.md section 8): a difference counts only if its 95% CI over the outer
# folds excludes 0 AND the pooled-MAE difference is larger than NOISE_YEARS. The other outcome
# is "no clear difference" (one run per arm cannot show equivalence).
NOISE_YEARS = 0.35
# A run whose chosen epoch is this late may have been cut short by the 100-epoch cap (protocol
# 08:51: report it). Same values as the runners' CAPPED_EPOCH and LSO_MAX_EPOCHS.
CAPPED_EPOCH, MAX_EPOCHS = 90, 100
ARM_TAG = re.compile(r"^(\d+):([a-z]+)=(\S+)$")              # --arm-tag F:ARM=TAG
OUT_SUFFIX = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")     # --out-suffix NAME (a folder name part)


def arm_name(label: str, arm: str) -> str:
    return f"{label} ({'real graph' if arm == 'real' else 'rewired graph' if arm == 'rewired' else 'no edges'})"


def run_folder(run: str) -> Path:
    """results/third_party/<folder> of a run key (a P10 key reads its P4 or P5 folder)."""
    return RESULTS_DIR / "third_party" / P10_FOLDERS.get(run, run)


def output_paths(run: str, suffix: str | None = None) -> tuple[Path, Path]:
    """The analysis folder and the figure of a run key.

    analysis/ (P3-P5) or analysis_p10/ (P10 keys) in the run folder, and figures/fig_<run>.png;
    with ``--out-suffix NAME``: analysis_<NAME>/ or analysis_p10_<NAME>/, and fig_<run>_<NAME>.png.
    """
    end = f"_{suffix}" if suffix else ""
    base = "analysis_p10" if run in P10_FOLDERS else "analysis"
    return run_folder(run) / f"{base}{end}", FIGURES_DIR / f"fig_{run}{end}.png"


def parse_arm_tags(values: list[str], arms: tuple, fold_tags: dict[int, str]) -> dict[tuple[int, str], str]:
    """``--arm-tag F:ARM=TAG`` values -> {(fold, arm): tag}. ValueError for a malformed value, an
    unknown fold or arm, a (fold, arm) given twice, or a fold that ``--fold-tag`` already tags."""
    out = {}
    for v in values:
        m = ARM_TAG.match(v)
        if not m:
            raise ValueError(f"--arm-tag {v!r}: expected F:ARM=TAG, for example 0:none=_cap200")
        f, arm, tag = int(m.group(1)), m.group(2), m.group(3)
        if f not in FOLDS or arm not in arms:
            raise ValueError(f"--arm-tag {v!r}: the fold must be 0-4 and the arm one of {', '.join(arms)}")
        if (f, arm) in out:
            raise ValueError(f"--arm-tag: fold {f} {arm} is given twice")
        if f in fold_tags:
            raise ValueError(f"--arm-tag {v!r}: --fold-tag already tags every arm of fold {f}")
        out[(f, arm)] = tag
    return out


def load_runs(run: str, fold_tags: dict[int, str] | None = None,
              arm_tags: dict[tuple[int, str], str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Test and validation predictions of every finished (fold, arm), and one status row per (fold, arm).

    ``fold_tags``: {fold: tag} for a fold rerun under a tag (needs a protocol section 8 entry);
    every arm of that fold is then read from its tagged files. ``arm_tags``: {(fold, arm): tag}
    reads only that arm of that fold from its tagged files (``--arm-tag``). Status: ``finished``;
    ``not trained (stall rule)`` (P5 writes stalled_<name>.json); ``started, no summary`` (a train
    log or predictions without a summary: stopped by the queue's stall rule, killed, or still
    running; the log itself is not read); ``missing``. A finished run's validation and test MAE
    must equal its summary's.
    """
    label, arms = RUNS[run]
    run_dir = run_folder(run)
    fold_tags, arm_tags = fold_tags or {}, arm_tags or {}
    preds, info, used = [], [], set()
    for f in FOLDS:
        for arm in arms:
            tag = arm_tags.get((f, arm), fold_tags.get(f, ""))
            name = f"f{f}_{arm}{tag}"
            s_path, p_path = run_dir / f"summary_{name}.json", run_dir / f"predictions_{name}.csv.gz"
            row = {"fold": f, "arm": arm, "tag": tag, "model": arm_name(label, arm), "status": "missing"}
            if s_path.exists() and p_path.exists():
                s = json.loads(s_path.read_text())
                row.update({k: s.get(k) for k in ("chosen_epoch", "epochs_run", "stop_reason", "possibly_capped",
                                                  "val_mae", "test_mae")})
                if row["possibly_capped"] is None and row["chosen_epoch"] is not None:
                    row["possibly_capped"] = bool(row["chosen_epoch"] >= CAPPED_EPOCH)
                row["status"] = "finished"
                p = pd.read_csv(p_path, float_precision="round_trip")
                p["sample"] = p["sample"].astype(str)
                for split, key in (("val", "val_mae"), ("test", "test_mae")):
                    g = p[p.split == split]
                    if s.get(key) is not None and not abs(float(np.mean(np.abs(g.pred - g.age))) - s[key]) < 1e-5:
                        raise RuntimeError(f"{p_path.name}: {split} MAE differs from {s_path.name}")
                preds.append(p.assign(fold=f, model=row["model"])[["sample", "dataset", "age", "fold", "split",
                                                                    "model", "pred"]])
                used.add(p_path.name)
            elif (run_dir / f"stalled_{name}.json").exists():
                s = json.loads((run_dir / f"stalled_{name}.json").read_text())
                row.update(status=s.get("result", "not trained (stall rule)"), stop_reason=s.get("stop_reason"),
                           epochs_run=s.get("epochs_run"), train_r2_epochs=len(s.get("train_r2") or []))
            elif any((run_dir / f"{k}_{name}{ext}").exists() for k, ext in
                     (("train_log", ".csv"), ("summary", ".json"), ("predictions", ".csv.gz"))):
                row["status"] = "started, no summary (stopped by the stall rule, killed, or running)"
            info.append(row)
    skipped = sorted({x.name for x in run_dir.glob("predictions_f*.csv.gz")} - used)
    if skipped:
        print("note: prediction files not read (other tags, or no summary):", ", ".join(skipped))
    if not preds:
        raise SystemExit(f"{run}: no finished runs yet")
    return pd.concat(preds, ignore_index=True), pd.DataFrame(info)


def load_baselines() -> pd.DataFrame:
    """P6 predictions (val and test; the MLP as its seed ensemble) and the refit ElasticNet (test)."""
    b = pd.read_csv(P6 / "predictions.csv.gz", float_precision="round_trip")
    b["sample"] = b["sample"].astype(str)
    mlp = b[b.model == "AltumAge-style MLP"]
    if sorted(mlp.seed.unique()) != [0, 1, 2]:
        raise RuntimeError("P6: expected MLP seeds 0-2")
    ens = (mlp.groupby(["sample", "fold", "split"], as_index=False)
           .agg(dataset=("dataset", "first"), age=("age", "first"), pred=("pred", "mean")).assign(model=MLP))
    single = b[b.model.isin([ENET, LGBM]) & (b.seed == 0)]
    ref = pd.read_csv(CV_PRED, float_precision="round_trip")
    ref = ref[(ref.model == "ElasticNet") & (ref.protocol == "lso") & (ref.seed == 0)]
    ref = ref.assign(sample=ref["sample"].astype(str), model=ENET_REFIT, split="test")
    cols = ["sample", "dataset", "age", "fold", "split", "model", "pred"]
    return pd.concat([single[cols], ens[cols], ref[cols]], ignore_index=True)


def check_rows(preds: pd.DataFrame, base: pd.DataFrame) -> None:
    """Every model's val/test rows per fold equal P6's splits.csv rows; ages agree; no duplicates;
    every prediction and age is finite."""
    sp = pd.read_csv(P6 / "splits.csv")
    sp["sample"] = sp["sample"].astype(str)
    allp = pd.concat([preds, base], ignore_index=True)
    if allp.duplicated(["sample", "fold", "split", "model"]).any():
        raise RuntimeError("duplicate predictions")
    bad = ~(np.isfinite(allp.pred.to_numpy(float)) & np.isfinite(allp.age.to_numpy(float)))
    if bad.any():
        raise RuntimeError(f"non-finite predictions or ages: {sorted(set(zip(allp.model[bad], allp.fold[bad])))}")
    for (m, f, split), g in allp.groupby(["model", "fold", "split"]):
        want = set(sp.loc[(sp.fold == f) & (sp.role == split), "sample"])
        if set(g["sample"]) != want:
            raise RuntimeError(f"{m} fold {f} {split}: rows differ from P6 ({len(g)} vs {len(want)})")
    ages = allp.groupby("sample")["age"].agg(["min", "max"])
    if not np.allclose(ages["min"], ages["max"], atol=1e-6):
        raise RuntimeError("ages differ between models for the same sample")


def common_folds(test: pd.DataFrame, models: list[str]) -> list[int]:
    have = [set(test.loc[test.model == m, "fold"]) for m in models]
    return sorted(set.intersection(*have)) if have else []


def pooled_metrics(test: pd.DataFrame, models: list[str], folds: list[int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, by_study = [], []
    for m in models:
        g = test[(test.model == m) & test.fold.isin(folds)]
        e = g.assign(abs_err=(g.pred - g.age).abs(), err=g.pred - g.age)
        st = e.groupby("dataset").agg(n=("age", "size"), mae=("abs_err", "mean"), bias=("err", "median"))
        rows.append({"model": m, "n_folds": len(folds), **metrics_row(g["age"], g["pred"]),
                     "study_macro_mae": float(st.mae.mean()), "n_studies": len(st),
                     "folds": ",".join(map(str, folds))})
        by_study.append(st.reset_index().assign(model=m))
    return pd.DataFrame(rows), pd.concat(by_study, ignore_index=True)


def reading(row: dict) -> str:
    """Section 8 rule for one pair: CI over folds excludes 0 and |pooled difference| > NOISE_YEARS."""
    if row["n_folds"] < 2:
        return "too few folds"
    big = abs(row["pooled_diff"]) > NOISE_YEARS
    if row["ci95_low"] > 0 and big and row["pooled_diff"] > 0:
        return "model better"
    if row["ci95_high"] < 0 and big and row["pooled_diff"] < 0:
        return "model worse"
    return "no clear difference"


def paired_rows(test: pd.DataFrame, pairs: list[tuple[str, str, str]]) -> pd.DataFrame:
    out = []
    for model, ref, kind in pairs:
        folds = common_folds(test, [model, ref])
        if not folds:                              # keep the pair visible (protocol 19:44)
            gone = [m for m in (model, ref) if m not in set(test.model)]
            why = f"{' and '.join(gone)} has no finished run" if gone else "no fold where both finished"
            out.append({"kind": kind, "model": model, "reference": ref, "n_folds": 0, "n_samples": 0,
                        "reading": f"not computed: {why}"})
            continue
        a = test[(test.model == model) & test.fold.isin(folds)].set_index("sample")
        b = test[(test.model == ref) & test.fold.isin(folds)].set_index("sample").reindex(a.index)
        err_a, err_b = (a.pred - a.age).abs(), (b.pred - b.age).abs()
        cell = pd.DataFrame({"cohort": a.dataset, "fold": a.fold, "d": err_b - err_a})
        per = cell.groupby("cohort").agg(d=("d", "mean"), fold=("fold", "first"), n=("d", "size"))
        idx = pd.MultiIndex.from_arrays([np.zeros(len(per), int), per.index], names=["seed", "cohort"])
        D, fold = pd.Series(per.d.to_numpy(), index=idx), pd.Series(per.fold.to_numpy(), index=idx)
        if len(folds) >= 2:
            st = cohort_stats(D, fold, per.n, margin=NOISE_YEARS)
            st.pop("equivalent")                   # one run per arm: no equivalence claim
            st.pop("weighted_mean_diff")           # one seed: always equal to pooled_diff
        else:                                      # one fold: no SE over folds
            st = {"n_cohorts": len(per), "mean_diff": float(per.d.mean()), "ci95_low": np.nan, "ci95_high": np.nan,
                  "wins": int((per.d > 0).sum())}
        by_fold = cell.groupby("fold").d.mean()
        row = {"kind": kind, "model": model, "reference": ref, "n_folds": len(folds), "n_samples": len(cell),
               "mae_model": float(err_a.mean()), "mae_reference": float(err_b.mean()),
               "pooled_diff": float(err_b.mean() - err_a.mean()), **st,
               "folds_won": int((by_fold > 0).sum()),
               "per_fold_diff": ";".join(f"{f}:{v:+.3f}" for f, v in by_fold.items())}
        row["reading"] = reading(row)
        out.append(row)
    return pd.DataFrame(out)


SHORT_A = {ENET_REFIT: "ElasticNet\n(refit, inner CV)", MLP: "MLP, 3-seed ensemble\n(AltumAge-style)"}
SHORT_B = {ENET_REFIT: "ElasticNet (refit)", MLP: "MLP ensemble"}


def short_name(m: str, label: str, short: dict[str, str] = SHORT_B) -> str:
    """'GraphAge (real graph)' -> 'real graph'; long baseline names -> ``short``."""
    return m[len(label) + 2:-1] if m.startswith(f"{label} (") else short.get(m, m)


def make_figure(test: pd.DataFrame, rows: list[str], folds: list[int], paired: pd.DataFrame, info: pd.DataFrame,
                path: Path, title: str, title_note: str | None = None, cap_text: str | None = None) -> None:
    """(a) Pooled test MAE per model (bar) and each outer fold's MAE (dots); an arm with no finished
    run gets its status instead of a bar; a possibly capped run's dot is hollow. (b) Paired
    differences: the study mean with its fold-clustered 95% CI (dot and line) and the pooled
    difference (hollow diamond, no CI). ``title_note`` (e.g. which runs are tagged reruns) goes
    under panel (a)'s title; ``cap_text`` replaces the hollow-dot note."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    import plot_style as ps

    ps.apply_style()
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11, "xtick.labelsize": 10.5,
                         "ytick.labelsize": 10.5, "legend.fontsize": 10})   # readable at blog width
    n1, n2 = len(rows), max(len(paired), 1)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.2, 0.45 * n1 + 0.62 * n2 + 3.4),
                                   gridspec_kw={"height_ratios": [0.45 * n1 + 1.0, 0.62 * n2 + 1.0]})
    nf = info.fold.nunique()
    jitter = {f: (k - (len(folds) - 1) / 2) * 0.08 for k, f in enumerate(folds)}   # keeps close dots apart
    labels, any_capped = [], False
    for i, m in enumerate(rows):
        color = ps.BLUE if m in BASELINES else ps.ORANGE
        st = info[info.model == m]
        not_done = st[st.status != "finished"]
        g = test[(test.model == m) & test.fold.isin(folds)]
        if g.empty:                                # e.g. the no-edges arm stalled in every fold
            why = "; ".join(f"{s} in {k} of {nf} folds" for s, k in not_done.status.value_counts().items())
            why = why.replace("not trained (stall rule)", "did not train")
            rule = "\n(training R² ≤ 0 in the first epochs: the stall rule)" if "did not train" in why else ""
            ax1.text(0.15, i, f"no result: {why}{rule}", va="center", fontsize=10, color=ps.INK_2, style="italic")
        else:
            per_fold = g.assign(e=(g.pred - g.age).abs()).groupby("fold").e.mean()
            capped = set(st.fold[st["possibly_capped"].eq(True)]) if "possibly_capped" in st else set()
            any_capped |= bool(capped & set(per_fold.index))
            ax1.barh(i, (g.pred - g.age).abs().mean(), color=color, alpha=0.35, height=0.62)
            for f, v in per_fold.items():
                ax1.plot(v, i + jitter[f], "o", ms=4.5, color=color, mew=1.2,
                         mfc=ps.SURFACE if f in capped else color)
        lab = short_name(m, title, SHORT_A) if m in BASELINES else m
        if len(not_done) and not g.empty:
            lab += f"\n(no result in fold{'s' if len(not_done) > 1 else ''} {', '.join(map(str, not_done.fold))})"
        labels.append(lab)
    ax1.set_yticks(np.arange(n1), labels)
    ax1.set_ylim(n1 - 0.5, -0.5)
    cap_text = cap_text or (f"hollow dot: chosen epoch ≥ {CAPPED_EPOCH} of {MAX_EPOCHS}, so the epoch cap may "
                            "have cut training short")
    cap_note = f"\n({cap_text})" if any_capped else ""
    ax1.set_xlabel("Test MAE, years\n(bar: all test samples pooled; dots: one per outer fold, fold 0 on top)"
                   + cap_note)
    which = f"{len(folds)} outer folds" if len(folds) == nf else f"outer folds {', '.join(map(str, folds))}"
    ax1.set_title(f"{title} under leave-study-out: test MAE ({which})" + (f"\n{title_note}" if title_note else ""))
    ax1.grid(axis="y", visible=False)
    ps.panel_label(ax1, "a")

    yy = np.arange(len(paired))
    ax2.axvline(0, color=ps.INK, lw=0.8)
    ax2.axvspan(-NOISE_YEARS, NOISE_YEARS, color=ps.DEEMPH, alpha=0.35, lw=0)
    done = paired.n_folds > 0
    colors = np.array([ps.ORANGE if k == "control" else ps.BLUE for k in paired.kind])
    if done.any():
        p = paired[done]
        ax2.hlines(yy[done], p.ci95_low, p.ci95_high, color=colors[done], lw=1.4)
        ax2.scatter(p.mean_diff, yy[done], color=colors[done], s=26, zorder=4)
        ax2.scatter(p.pooled_diff, yy[done] + 0.24, marker="D", facecolor=ps.SURFACE, edgecolor=colors[done],
                    linewidths=1.3, s=30, zorder=3)
    for y0, (_, r) in zip(yy, paired.iterrows()):
        if r.n_folds > 0:                          # each pair uses its own common folds
            txt = {"model better": "first model better", "model worse": "first model worse"}.get(r.reading, r.reading)
            txt = txt if r.n_folds == nf else f"{txt}\n({int(r.n_folds)} of {nf} folds)"
            ax2.text(1.02, y0, txt, transform=ax2.get_yaxis_transform(), va="center", fontsize=10,
                     color=ps.INK_2)
        else:
            gone = [short_name(m, title) for m in (r.model, r.reference) if m not in set(test.model)]
            note = (f"not computed: the {' and '.join(gone)} arm has no finished run" if gone
                    else "not computed: no fold where both finished")
            if r.reference == arm_name(title, "none") and r.reference not in set(test.model):   # protocol 19:44
                note = (f"not computed: {title} did not train without\nedges under the authors' settings; "
                        "no conclusion\nabout the graph's value")
            ax2.text(0.02, y0, note, transform=ax2.get_yaxis_transform(), ha="left", va="center", fontsize=10,
                     color=ps.INK_2, style="italic", zorder=5,
                     bbox={"facecolor": ps.SURFACE, "edgecolor": "none", "pad": 2})
    ax2.set_yticks(yy, [f"{short_name(m, title)}\nvs {short_name(r, title)}"
                        for m, r in zip(paired.model, paired.reference)])
    ax2.set_ylim(len(paired) - 0.45, -0.55)
    ax2.grid(axis="y", visible=False)
    ax2.set_xlabel("MAE(second) − MAE(first), years\n(> 0: the first model has lower error)")
    ax2.set_title("Paired differences in test MAE\n(one training run per arm, so descriptive only)")
    ps.panel_label(ax2, "b")
    handles = [Line2D([0], [0], color=ps.INK_2, lw=1.4, marker="o", ms=5),
               Line2D([0], [0], ls="none", marker="D", mfc=ps.SURFACE, mec=ps.INK_2, mew=1.3, ms=5.5),
               Patch(color=ps.DEEMPH, alpha=0.35),
               Line2D([0], [0], ls="none", marker="s", color=ps.ORANGE, ms=6),
               Line2D([0], [0], ls="none", marker="s", color=ps.BLUE, ms=6)]
    names = ["mean over test studies, 95% CI over folds", "pooled over all test samples (no CI)",
             f"±{NOISE_YEARS:g} years: a pooled difference this small never counts",
             "real graph vs a graph control", f"{title} vs a non-graph baseline"]
    rule = (f"A difference counts only if the 95% CI excludes 0 and the pooled\ndifference is beyond "
            f"±{NOISE_YEARS:g} years in the same direction. Otherwise the reading\nis \"no clear "
            "difference\", which does not mean the models are equal.")
    ax2.legend(handles, names, loc="upper left", bbox_to_anchor=(-0.02, -0.2), ncol=1, handlelength=1.6,
               title=rule, title_fontsize=10, alignment="left")
    fig.tight_layout(h_pad=2.0)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", choices=sorted(RUNS), default="graphage_lso")
    ap.add_argument("--no-figure", action="store_true")
    ap.add_argument("--fold-tag", action="append", default=[], metavar="F=TAG",
                    help="read every arm of fold F from its files with this tag (a rerun; see protocol section 8)")
    ap.add_argument("--arm-tag", action="append", default=[], metavar="F:ARM=TAG",
                    help="read only arm ARM of fold F from its files with this tag, e.g. 0:none=_cap200 (a P10 "
                         "rerun); the other arms of the fold stay untagged. Needs --out-suffix")
    ap.add_argument("--out-suffix", default=None, metavar="NAME",
                    help="write to analysis_<NAME>/ (analysis_p10_<NAME>/ for a P10 key) and "
                         "figures/fig_<run>_<NAME>.png instead of analysis/ and fig_<run>.png")
    args = ap.parse_args()
    fold_tags = {int(k): v for k, v in (x.split("=", 1) for x in args.fold_tag)}

    label, arms = RUNS[args.run]
    try:
        arm_tags = parse_arm_tags(args.arm_tag, arms, fold_tags)
    except ValueError as e:
        ap.error(str(e))
    if arm_tags and not args.out_suffix:
        ap.error("--arm-tag needs --out-suffix NAME: a reading with tagged arms never goes to analysis/")
    if args.out_suffix is not None and not OUT_SUFFIX.match(args.out_suffix):
        ap.error(f"--out-suffix {args.out_suffix!r}: use letters, digits, '_' and '-' (a letter or digit first)")
    if args.out_suffix is not None and args.out_suffix.lower().startswith("p10"):
        ap.error("--out-suffix: names that start with p10 would collide with the P10 keys' analysis_p10/")
    preds, info = load_runs(args.run, fold_tags, arm_tags)
    # A tagged arm is read to swap in that one rerun: without its files, the fold would quietly drop out instead.
    status = info.set_index(["fold", "arm"]).status
    for (f, a), t in sorted(arm_tags.items()):
        if status[(f, a)] == "missing" or status[(f, a)].startswith("started"):
            raise SystemExit(f"--arm-tag {f}:{a}={t}: {status[(f, a)]} (no finished run or stall record with "
                             f"this tag); nothing written")
    base = load_baselines()
    base = base[base.fold.isin(preds.fold.unique())]
    check_rows(preds, base)
    test = pd.concat([preds, base], ignore_index=True)
    test = test[test.split == "test"]

    out, fig_path = output_paths(args.run, args.out_suffix)
    if arm_tags and out.name == "analysis":
        raise RuntimeError("a reading with tagged arms must not write to analysis/")
    out.mkdir(parents=True, exist_ok=True)
    info.to_csv(out / "runs.csv", index=False)
    print(info.to_string(index=False))

    gnn = [arm_name(label, a) for a in arms if arm_name(label, a) in set(test.model)]
    models = gnn + list(BASELINES)
    folds = common_folds(test, models)
    met, by_study = pooled_metrics(test, models, folds)
    met.to_csv(out / "metrics.csv", index=False)
    by_study.to_csv(out / "metrics_by_study.csv", index=False)

    # Pairs fixed in protocol section 8 (13:14); a pair with no finished fold gets a "not computed" row.
    real, every = arm_name(label, "real"), [arm_name(label, a) for a in arms]
    pairs = [(real, m, "control") for m in every[1:]]
    pairs += [(m, ENET, "vs_baseline") for m in every] + [(real, b, "vs_baseline") for b in BASELINES[1:]]
    paired = paired_rows(test, pairs)
    paired.to_csv(out / "paired.csv", index=False)
    print(f"folds used for metrics: {folds}")
    if len(paired):
        print(paired.reindex(columns=["model", "reference", "n_folds", "pooled_diff", "mean_diff", "ci95_low",
                                      "ci95_high", "folds_won", "reading"]).round(3).to_string(index=False))
    if not args.no_figure and folds:
        note = cap_text = None
        if arm_tags:     # say which runs are tagged reruns; their cap may differ from 100
            note = ("sensitivity analysis, not the primary reading; tagged reruns: "
                    + ", ".join(f"fold {f} {short_name(arm_name(label, a), label)} ({t})"
                                for (f, a), t in sorted(arm_tags.items())))
            cap_text = ("hollow dot: chosen epoch ≥ that run's epoch cap − 10, so the cap may have cut "
                        "training short")
        make_figure(test, every + list(BASELINES), folds, paired, info, fig_path, label, note, cap_text)


if __name__ == "__main__":
    main()
