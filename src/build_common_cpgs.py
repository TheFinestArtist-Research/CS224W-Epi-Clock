"""Step 4: common-CpG set across the training studies and a missing-value report.

Definitions
  * A CpG is *present* (measured) in a study if the study's parquet file has a
    row for it (a plain ``cg`` name, or EPICv2 replicates collapsed to the
    ``cg`` name) AND at least one sample of every platform in that study has a
    non-NaN value for it. The second condition matters for the mixed 450K+EPIC
    study GSE142512, where many rows are NaN for all samples of one platform.
  * *Common set* = CpGs present in all 46 training studies (strict intersection).
  * Inside the common set, values can still be NaN (for example, probes that
    failed a detection p-value filter in some samples). We report these NaNs
    per study, per sample, and per CpG.

Leakage note: the common set uses only which probes each study measured. It
uses no beta values and no ages, so it cannot leak labels. All value-based
choices (missing-rate filters, imputation, feature selection) happen inside the
training folds of each experiment.

Outputs
  ../Data/processed/train_common_betas.npy             float32, samples x CpGs
  ../Data/processed/train_common_cpgs.txt              CpG names (column order)
  ../Data/processed/train_common_samples.tsv           sample meta (row order)
  ../Data/processed/train_common_nan_by_study.parquet  NaN fraction, CpG x study
  ../Data/processed/train_cpg_presence.parquet         every cg seen: studies present
  results/cpg/summary.json, missing_by_study.csv, missing_by_sample.csv,
  results/cpg/presence_curve.csv, cpg_nan_distribution.csv, missing_report.md
  figures/fig_cpg_missingness.png

Run from ``Agent/`` (about 5-10 minutes; ``--force`` rebuilds the processed files)::

    C:\\venvs\\cs224w\\Scripts\\python.exe src/build_common_cpgs.py
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import plot_style as ps
from config import EXCLUDED_SAMPLES, FIGURES_DIR, PLATFORM_ORDER, PROCESSED_DIR, RESULTS_DIR
from data import SUFFIX, cpg_row_map, load_meta, read_probe_ids, read_study_matrix, row_observed_counts, study_files
from meta_summary import to_markdown

OUT = RESULTS_DIR / "cpg"
BETAS = PROCESSED_DIR / "train_common_betas.npy"
CPGS = PROCESSED_DIR / "train_common_cpgs.txt"
SAMPLES = PROCESSED_DIR / "train_common_samples.tsv"
NAN_BY_STUDY = PROCESSED_DIR / "train_common_nan_by_study.parquet"
PRESENCE = PROCESSED_DIR / "train_cpg_presence.parquet"


def load_common_matrix(mmap: bool = False) -> tuple[np.ndarray, list[str], pd.DataFrame]:
    """Load the processed common-CpG matrix.

    Returns:
        X: float32 array (n_samples, n_cpgs); NaN = missing.
        cpgs: CpG names for the columns of X.
        samples: meta table (indexed by GEO sample ID) for the rows of X.
    """
    X = np.load(BETAS, mmap_mode="r" if mmap else None)
    cpgs = CPGS.read_text().split()
    samples = pd.read_csv(SAMPLES, sep="\t", index_col=0)
    if X.shape != (len(samples), len(cpgs)):
        raise RuntimeError("processed files are out of sync; rerun build_common_cpgs.py --force")
    if not processed_matches_meta(samples):
        raise RuntimeError("processed samples differ from load_meta('train') (did EXCLUDED_SAMPLES change?); "
                           "rerun build_common_cpgs.py --force")
    return X, cpgs, samples


def processed_matches_meta(samples: pd.DataFrame | None = None) -> bool:
    """True if the processed matrix holds exactly the samples of load_meta('train')."""
    if samples is None:
        if not SAMPLES.exists():
            return False
        samples = pd.read_csv(SAMPLES, sep="\t", index_col=0)
    return set(samples.index) == set(load_meta("train").index)


def compute() -> None:
    """Read every training study once and write the processed files and tables."""
    t0 = time.time()
    meta = load_meta("train")
    files = study_files("train")
    if set(files) != set(meta.DatasetID):
        raise SystemExit(f"missing study files: {sorted(set(meta.DatasetID) - set(files))}")
    study_platform = meta.groupby("DatasetID").Platform.agg(
        lambda s: "+".join(sorted(s.unique(), key=PLATFORM_ORDER.index)))

    # ---- Pass 1: which CpGs each study actually measured ---------------------
    # A CpG counts for a study only if the file has a row for it AND at least one
    # sample of EVERY platform in that study has a non-NaN value there. (In the
    # mixed 450K+EPIC study GSE142512, thousands of rows are NaN for all samples
    # of one platform; a row alone would wrongly count as "present".)
    in_file: dict[str, set[str]] = {}    # row exists in the parquet file
    presence: dict[str, set[str]] = {}   # measured (row exists and observed on every platform)
    from_replicates: dict[str, set[str]] = {}  # CpGs that exist only as EPICv2 replicates
    probes = {}
    for ds, path in files.items():
        ids = read_probe_ids(path)
        rows = cpg_row_map(ids)
        names, row_lists = list(rows), list(rows.values())
        first = np.fromiter((r[0] for r in row_lists), dtype=np.int64, count=len(row_lists))
        multi = [j for j, r in enumerate(row_lists) if len(r) > 1]
        groups = {p: list(g.index) for p, g in meta[meta.DatasetID == ds].groupby("Platform")}
        observed = row_observed_counts(path, groups)
        measured = np.ones(len(names), dtype=bool)
        unmeasured_by_platform = {}
        for p, cnt in observed.items():
            got = cnt[first] > 0
            for j in multi:  # a replicate set counts if any of its rows was observed
                got[j] = cnt[row_lists[j]].sum() > 0
            unmeasured_by_platform[p] = int((~got).sum())
            measured &= got
        in_file[ds] = set(names)
        presence[ds] = {c for c, m in zip(names, measured) if m}
        from_replicates[ds] = {c for c, r in rows.items() if SUFFIX.search(ids[r[0]])}
        probes[ds] = {
            "n_rows_total": len(ids),
            "n_cg_rows": sum(p.startswith("cg") for p in ids),
            "n_ch_rows": sum(p.startswith("ch") for p in ids),
            "n_rs_rows": sum(p.startswith("rs") for p in ids),
            "n_other_rows": sum(not p.startswith(("cg", "ch", "rs")) for p in ids),
            "n_cg_suffixed_rows": sum(p.startswith("cg") and bool(SUFFIX.search(p)) for p in ids),
            "n_cpg_in_file": len(rows),
            "n_cpg_present": len(presence[ds]),  # measured on every platform of the study
            "n_cpg_in_file_unmeasured": len(rows) - len(presence[ds]),
            "unmeasured_by_platform": ";".join(f"{p}:{n}" for p, n in unmeasured_by_platform.items()),
            # CpGs that exist only as EPICv2 replicates (we average them)
            "n_cpg_from_replicates": len(from_replicates[ds]),
        }
        print(f"pass 1: {ds} measured {len(presence[ds]):,} of {len(rows):,} CpGs in file "
              f"({time.time() - t0:.0f}s)", flush=True)
    n_studies = len(files)
    counts = Counter()
    for s in presence.values():
        counts.update(s)
    counts_file = Counter()
    for s in in_file.values():
        counts_file.update(s)
    common = sorted(c for c, k in counts.items() if k == n_studies)
    n_common_rows_only = sum(k == n_studies for k in counts_file.values())
    print(f"pass 1 done in {time.time() - t0:.0f}s: union {len(counts):,} CpGs, common {len(common):,} "
          f"(rows in every file: {n_common_rows_only:,})")

    # Array-level view: union over single-platform studies, then intersect platforms.
    pure = {p: [ds for ds, sp in study_platform.items() if sp == p] for p in PLATFORM_ORDER}
    pure = {p: v for p, v in pure.items() if v}
    platform_union = {p: set().union(*(presence[d] for d in v)) for p, v in pure.items()}
    platform_inter = {p: set.intersection(*(presence[d] for d in v)) for p, v in pure.items()}
    array_common = set.intersection(*platform_union.values())

    pres = pd.DataFrame({"n_studies": pd.Series(counts)})
    for p, v in pure.items():
        cnt_p = Counter()
        for d in v:
            cnt_p.update(presence[d])
        pres[f"n_{p}_studies"] = pres.index.map(lambda c: cnt_p.get(c, 0))
    # CpGs missing from exactly one study: used to see which study blocks them.
    near_common = [c for c, k in counts.items() if k == n_studies - 1]
    pres.index.name = "cpg"
    pres.sort_index().to_parquet(PRESENCE)

    # ---- Pass 2: beta values of the common CpGs ------------------------------
    n_total = len(meta)
    X = np.empty((n_total, len(common)), dtype=np.float32)
    nan_by_study = {}
    sample_rows, study_rows = [], []
    r0 = 0
    for k, (ds, path) in enumerate(files.items(), 1):
        cols = [c for c in pq.ParquetFile(path).schema_arrow.names if c != "index"]
        keep = [c for c in cols if c in meta.index]  # drops excluded samples
        qc: dict = {}
        Xs, _ = read_study_matrix(path, common, keep, qc=qc)
        X[r0:r0 + len(keep)] = Xs
        nan = np.isnan(Xs)
        cpg_nan = nan.mean(axis=0)
        nan_by_study[ds] = cpg_nan.astype(np.float32)
        s_nan_common = nan.mean(axis=1)
        s_nan_all = qc["sample_nan_all_cg"] / qc["n_cg_rows"]
        for sid, a, b in zip(keep, s_nan_common, s_nan_all):
            sample_rows.append({"SampleID": sid, "DatasetID": ds, "Platform": meta.at[sid, "Platform"],
                                "nan_frac_common": a, "nan_frac_all_cg": b})
        study_rows.append({
            "DatasetID": ds, "platform": study_platform[ds], "n_samples": len(keep),
            "n_excluded_samples": len(cols) - len(keep), **probes[ds],
            "n_cg_rows_all_nan": int((qc["cg_row_nan"] == len(keep)).sum()),
            "nan_frac_all_cg": float(qc["cg_row_nan"].sum() / (qc["n_cg_rows"] * len(keep))),
            "nan_frac_common": float(nan.mean()),
            "n_common_any_nan": int((cpg_nan > 0).sum()),
            "n_common_nan_gt_10pct": int((cpg_nan > 0.10).sum()),
            "n_common_all_nan": int((cpg_nan == 1).sum()),
            "max_sample_nan_frac_common": float(s_nan_common.max()),
            "n_samples_nan_gt_5pct_common": int((s_nan_common > 0.05).sum()),
            "n_out_of_range_values": qc["n_out_of_range"], "n_inf_values": qc["n_inf"],
            # CpGs present in every OTHER study but missing here: how much this
            # study alone shrinks the strict intersection.
            "n_cpg_blocking_common": sum(c not in presence[ds] for c in near_common),
        })
        r0 += len(keep)
        print(f"[{k}/{n_studies}] {ds}: {len(keep)} samples, NaN (common) {nan.mean():.2e}, "
              f"{time.time() - t0:.0f}s", flush=True)
    assert r0 == n_total, (r0, n_total)

    sample_df = pd.DataFrame(sample_rows).set_index("SampleID")
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    np.save(BETAS, X)
    CPGS.write_text("\n".join(common) + "\n")
    meta.loc[sample_df.index].to_csv(SAMPLES, sep="\t")
    pd.DataFrame(nan_by_study, index=pd.Index(common, name="cpg")).to_parquet(NAN_BY_STUDY)

    # ---- Tables for results/ -------------------------------------------------
    OUT.mkdir(parents=True, exist_ok=True)
    study_df = pd.DataFrame(study_rows).set_index("DatasetID").sort_values("n_cpg_present")
    study_df.to_csv(OUT / "missing_by_study.csv")
    sample_df.to_csv(OUT / "missing_by_sample.csv")

    curve = pd.DataFrame({"min_studies": np.arange(1, n_studies + 1)})
    vals = np.array(list(counts.values()))
    curve["n_cpgs"] = [(vals >= k).sum() for k in curve.min_studies]
    curve.to_csv(OUT / "presence_curve.csv", index=False)

    overall = np.isnan(X).mean(axis=0)  # per-CpG NaN fraction over all samples
    nan_mat = pd.DataFrame(nan_by_study, index=common)
    max_study = nan_mat.max(axis=1).to_numpy()
    edges = [(0, 0), (0, 0.001), (0.001, 0.01), (0.01, 0.05), (0.05, 0.10), (0.10, 0.20), (0.20, 0.50), (0.50, 1.0)]
    dist = []
    for lo, hi in edges:
        sel_o = (overall == 0) if hi == 0 else (overall > lo) & (overall <= hi)
        sel_m = (max_study == 0) if hi == 0 else (max_study > lo) & (max_study <= hi)
        dist.append({"nan_frac_bin": "0" if hi == 0 else f"({lo:g}, {hi:g}]",
                     "n_cpgs_by_overall_nan": int(sel_o.sum()), "n_cpgs_by_worst_study_nan": int(sel_m.sum())})
    pd.DataFrame(dist).to_csv(OUT / "cpg_nan_distribution.csv", index=False)
    np.save(PROCESSED_DIR / "train_common_cpg_nan_overall.npy", overall.astype(np.float32))

    summary = {
        "n_samples": int(n_total), "n_studies": int(n_studies),
        "excluded_samples": EXCLUDED_SAMPLES,
        "n_cpg_union": len(counts),
        "n_cpg_common_all_studies": len(common),
        "n_cpg_rows_in_every_file": int(n_common_rows_only),
        "n_cpg_in_file_but_unmeasured": {ds: v["n_cpg_in_file_unmeasured"] for ds, v in probes.items()
                                         if v["n_cpg_in_file_unmeasured"]},
        "n_cpg_present_in_at_least": {str(k): int((vals >= k).sum()) for k in (46, 45, 44, 43, 42, 40, 35, 30, 23)},
        "platform_studies_single_platform": {p: len(v) for p, v in pure.items()},
        "platform_union_cpgs": {p: len(v) for p, v in platform_union.items()},
        "platform_intersection_cpgs": {p: len(v) for p, v in platform_inter.items()},
        "array_level_common_cpgs": len(array_common),
        "n_common_from_epicv2_replicates": {ds: len(set(common) & v) for ds, v in from_replicates.items() if v},
        "matrix_shape": list(X.shape), "matrix_gb_float32": round(X.nbytes / 1e9, 2),
        "nan_frac_overall": float(np.isnan(X).mean()),
        "n_common_cpgs_no_nan": int((overall == 0).sum()),
        "n_common_cpgs_nan_gt_1pct": int((overall > 0.01).sum()),
        "n_common_cpgs_nan_gt_5pct": int((overall > 0.05).sum()),
        "n_common_cpgs_nan_gt_10pct": int((overall > 0.10).sum()),
        "n_common_cpgs_all_nan_in_some_study": int((max_study == 1).sum()),
        "n_samples_nan_gt_1pct": int((sample_df.nan_frac_common > 0.01).sum()),
        "n_samples_nan_gt_5pct": int((sample_df.nan_frac_common > 0.05).sum()),
        "max_sample_nan_frac": float(sample_df.nan_frac_common.max()),
        "n_out_of_range_values": int(study_df.n_out_of_range_values.sum()),
        "n_inf_values": int(study_df.n_inf_values.sum()),
        "runtime_s": round(time.time() - t0, 1),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def make_figure() -> None:
    """Four panels: presence curve, cg probes per study, NaN per study, NaN per CpG."""
    summary = json.loads((OUT / "summary.json").read_text())
    study = pd.read_csv(OUT / "missing_by_study.csv", index_col=0)
    curve = pd.read_csv(OUT / "presence_curve.csv")
    overall = np.load(PROCESSED_DIR / "train_common_cpg_nan_overall.npy")
    ps.apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.6), gridspec_kw={"hspace": 0.55, "wspace": 0.28})
    n_studies = summary["n_studies"]
    n_common = summary["n_cpg_common_all_studies"]
    bbox = dict(boxstyle="round,pad=0.25", fc=ps.SURFACE, ec="none")

    # (a) How many CpGs are present in at least k studies.
    ax = axes[0, 0]
    ax.plot(curve.min_studies, curve.n_cpgs / 1e3, color=ps.BLUE, marker="o", markersize=3.5,
            markeredgecolor=ps.SURFACE, markeredgewidth=0.8)
    notes = {n_studies: (f"{n_common:,} CpGs in all {n_studies} studies", (25, 110)),
             n_studies - 1: (None, (21, 250))}
    for k, (text, xy_text) in notes.items():
        v = int(curve.loc[curve.min_studies == k, "n_cpgs"].iloc[0])
        text = text or f"{v:,} CpGs in at least {k} studies"
        ax.annotate(text, (k, v / 1e3), xytext=xy_text, textcoords="data", ha="left", va="center",
                    fontsize=8, color=ps.INK_2, arrowprops=dict(arrowstyle="-", color=ps.MUTED, lw=0.7))
    ax.set_xlabel(f"Minimum number of training studies with the CpG (of {n_studies})")
    ax.set_ylabel("CpGs present (thousands)")
    ax.set_title("CpGs shared by at least k studies")
    ax.set_ylim(0, curve.n_cpgs.max() / 1e3 * 1.08)
    ps.panel_label(ax, "a")

    # (b) cg probes per study (sorted), colored by platform; line = common set size.
    ax = axes[0, 1]
    s = study.sort_values("n_cpg_present")
    x = np.arange(len(s))
    colors = [ps.PLATFORM_COLORS.get(p.split("+")[-1], ps.DEEMPH) for p in s.platform]
    ax.bar(x, s.n_cpg_present / 1e3, width=0.72, color=colors)
    ax.axhline(n_common / 1e3, color=ps.INK, lw=1)
    ax.text(0.5, n_common / 1e3, f"common set: {n_common:,}", ha="left", va="center", fontsize=8,
            color=ps.INK, bbox=bbox)
    ax.set_xticks(x, s.index, rotation=90, fontsize=6)
    ax.set_xlim(-0.8, len(s) - 0.2)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("CpGs measured (thousands)")
    ax.set_title("CpGs measured per training study (sorted)")
    mixed = [d for d, p in study.platform.items() if "+" in p]
    handles = [plt.Rectangle((0, 0), 1, 1, color=ps.PLATFORM_COLORS[p]) for p in ("450K", "EPIC", "EPICv2")]
    epic_label = "EPIC" + (f" (incl. {', '.join(mixed)}: 450K+EPIC)" if mixed else "")
    ax.legend(handles, ["450K", epic_label, "EPICv2"], loc="upper left")
    ps.panel_label(ax, "b")

    # (c) NaN fraction inside the common set, only for studies that have any NaN.
    ax = axes[1, 0]
    s = study[study.nan_frac_common > 0].sort_values("nan_frac_common")
    n_zero = int((study.nan_frac_common == 0).sum())
    y = np.arange(len(s))
    colors = [ps.PLATFORM_COLORS.get(p.split("+")[-1], ps.DEEMPH) for p in s.platform]
    xmin = 10 ** np.floor(np.log10(s.nan_frac_common.min()))
    ax.hlines(y, xmin, s.nan_frac_common, color=ps.GRID, lw=1.5, zorder=1)
    ax.scatter(s.nan_frac_common, y, s=28, c=colors, edgecolors=ps.SURFACE, linewidths=1, zorder=2)
    ax.set_xscale("log")
    ax.set_xlim(xmin, 0.2)
    ax.set_yticks(y, [f"{d} (n={n})" for d, n in zip(s.index, s.n_samples)], fontsize=6.5)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Fraction of missing (NaN) values in the common set (log scale)")
    ax.set_title(f"Missing values per study ({len(s)} studies with any NaN; {n_zero} with none)")
    shown = [k for k, p in enumerate(("450K", "EPIC", "EPICv2")) if s.platform.str.contains(p).any()]
    ax.legend([handles[k] for k in shown], [["450K", epic_label, "EPICv2"][k] for k in shown], loc="lower right")
    ps.panel_label(ax, "c")

    # (d) Complementary CDF: number of CpGs whose NaN fraction exceeds x.
    ax = axes[1, 1]
    xs = np.logspace(-4.2, 0, 400)
    srt = np.sort(overall)
    above = len(srt) - np.searchsorted(srt, xs, side="right")
    ax.plot(xs, np.maximum(above, 0.8), color=ps.BLUE, lw=2, drawstyle="steps-post")
    for thr in (0.01, 0.05, 0.10):
        n_above = int((overall > thr).sum())
        if n_above == 0:  # nothing to mark on a log axis
            continue
        ax.scatter([thr], [n_above], s=30, color=ps.BLUE, edgecolors=ps.SURFACE, linewidths=1, zorder=3)
        ax.annotate(f"{n_above:,} CpG{'s' if n_above != 1 else ''} > {thr:.0%}", (thr, n_above), xytext=(8, 6),
                    textcoords="offset points", fontsize=8, color=ps.INK_2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(10 ** -4.2, 1)
    ax.set_ylim(0.8, len(overall) * 2)
    ax.set_xlabel("Missing-value fraction across all samples, x (log scale)")
    ax.set_ylabel("CpGs with missing fraction > x (log scale)")
    ax.set_title(f"Missingness per CpG ({int((overall == 0).sum()):,} of {len(overall):,} CpGs have no NaN)")
    ps.panel_label(ax, "d")

    fig.savefig(FIGURES_DIR / "fig_cpg_missingness.png")
    plt.close(fig)
    print("wrote", FIGURES_DIR / "fig_cpg_missingness.png")


def write_report() -> None:
    """Short Markdown report with the key numbers and the worst studies."""
    s = json.loads((OUT / "summary.json").read_text())
    study = pd.read_csv(OUT / "missing_by_study.csv", index_col=0)
    dist = pd.read_csv(OUT / "cpg_nan_distribution.csv").set_index("nan_frac_bin")
    lines = [
        "# Common-CpG set and missing-value report (ComputAgeBench training data)", "",
        f"- Samples: {s['n_samples']:,} from {s['n_studies']} studies "
        f"(excluded: {', '.join(f'{k} ({v})' for k, v in s['excluded_samples'].items())}).",
        f"- CpGs measured in at least one study: {s['n_cpg_union']:,}.",
        "- 'Measured' = the file has a row for the CpG and every platform in the study has at least one "
        "non-NaN value for it.",
        f"- Array-level common set (union per platform, then intersect 450K/EPIC/EPICv2): "
        f"{s['array_level_common_cpgs']:,}.",
        f"- **Strict common set (measured in all {s['n_studies']} studies): {s['n_cpg_common_all_studies']:,} CpGs.**",
        f"- For comparison, CpGs with a row in every file: {s['n_cpg_rows_in_every_file']:,}. Rows that exist but "
        f"are all-NaN for one platform of a study: "
        f"{', '.join(f'{k} ({v:,})' for k, v in s['n_cpg_in_file_but_unmeasured'].items()) or 'none'}.",
        f"- Present in >= 45 studies: {s['n_cpg_present_in_at_least']['45']:,}; >= 44: "
        f"{s['n_cpg_present_in_at_least']['44']:,}; >= 40: {s['n_cpg_present_in_at_least']['40']:,}.",
        f"- Matrix: {s['matrix_shape'][0]:,} samples x {s['matrix_shape'][1]:,} CpGs, float32, "
        f"{s['matrix_gb_float32']} GB.",
        f"- NaN fraction in the matrix: {s['nan_frac_overall']:.2e}. CpGs with no NaN: {s['n_common_cpgs_no_nan']:,}; "
        f"> 1% NaN: {s['n_common_cpgs_nan_gt_1pct']:,}; > 5%: {s['n_common_cpgs_nan_gt_5pct']:,}; "
        f"> 10%: {s['n_common_cpgs_nan_gt_10pct']:,}; all-NaN in at least one study: "
        f"{s['n_common_cpgs_all_nan_in_some_study']:,}.",
        f"- Samples with > 1% NaN: {s['n_samples_nan_gt_1pct']:,}; > 5%: {s['n_samples_nan_gt_5pct']:,}; "
        f"worst sample: {s['max_sample_nan_frac']:.2%}.",
        f"- Values outside [0, 1]: {s['n_out_of_range_values']}; infinite values: {s['n_inf_values']}.", "",
        "## Studies that limit the strict intersection", "",
        "`n_cpg_blocking_common` = CpGs present in every other study but missing in this one.", "",
        to_markdown(study.sort_values("n_cpg_blocking_common", ascending=False)
                    [["platform", "n_samples", "n_cpg_present", "n_cpg_blocking_common"]].head(8)),
        "## Studies with the most missing values inside the common set", "",
        to_markdown(study.sort_values("nan_frac_common", ascending=False)
                    [["platform", "n_samples", "nan_frac_common", "n_common_nan_gt_10pct", "n_common_all_nan",
                      "max_sample_nan_frac_common"]].head(8)),
        "## Per-CpG NaN fraction (common set)", "",
        to_markdown(dist),
    ]
    (OUT / "missing_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("wrote", OUT / "missing_report.md")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="rebuild processed files even if they exist")
    ap.add_argument("--plot-only", action="store_true", help="only redraw the figure and report")
    args = ap.parse_args()
    stale = not BETAS.exists() or not (OUT / "summary.json").exists() or not processed_matches_meta()
    if not args.plot_only and (args.force or stale):
        compute()
    make_figure()
    write_report()


if __name__ == "__main__":
    main()
