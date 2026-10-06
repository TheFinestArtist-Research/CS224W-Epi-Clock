"""Step 3: summarize the ComputAgeBench train and benchmark meta tables.

Outputs:
  results/meta/overview.csv, overview.md   one table comparing the two splits
  results/meta/studies_train.csv           one row per training study
  results/meta/studies_benchmark.csv       one row per benchmark study
  results/meta/benchmark_conditions.csv    samples per condition class and condition
  figures/fig_meta_overview.png            ages, platforms, classes, study sizes

Run from ``Agent/``::

    C:\\venvs\\cs224w\\Scripts\\python.exe src/meta_summary.py
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import plot_style as ps
from config import EXCLUDED_SAMPLES, FIGURES_DIR, PLATFORM_ORDER, RESULTS_DIR
from data import load_meta

OUT = RESULTS_DIR / "meta"

# Condition classes defined by ComputAgeBench (aging-accelerating conditions, AAC).
CLASS_NAMES = {
    "HC": "Healthy controls",
    "ISD": "Immune system diseases",
    "NDD": "Neurodegenerative diseases",
    "CVD": "Cardiovascular diseases",
    "MSD": "Musculoskeletal diseases",
    "MBD": "Metabolic diseases",
    "RSD": "Respiratory diseases",
    "PGS": "Progeroid syndromes",
}
CLASS_SHORT = {
    "HC": "Healthy controls", "ISD": "Immune", "NDD": "Neurodegenerative", "CVD": "Cardiovascular",
    "MSD": "Musculoskeletal", "MBD": "Metabolic", "RSD": "Respiratory", "PGS": "Progeroid",
}
BULK_CELL_TYPES = {"Whole blood", "PBMC", "PBL", "Buffy coat", "Unknown", "Saliva"}


def to_markdown(df: pd.DataFrame) -> str:
    """Render a DataFrame as a GitHub Markdown table (no extra dependency)."""
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join([df.index.name or ""] + cols) + " |",
             "|" + "---|" * (len(cols) + 1)]
    for idx, row in df.iterrows():
        lines.append("| " + " | ".join([str(idx)] + [str(v) for v in row.values]) + " |")
    return "\n".join(lines) + "\n"


def age_text(age: pd.Series) -> str:
    q1, med, q3 = age.quantile([0.25, 0.5, 0.75])
    return f"{med:.0f} [{q1:.0f}-{q3:.0f}], range {age.min():.2f}-{age.max():.0f}"


def overview_table(meta: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Rows = attributes, columns = splits. Counts are 'samples (studies)'."""
    rows: dict[str, dict[str, str]] = {}
    for split, m in meta.items():
        col = {}
        col["Samples"] = f"{len(m):,}"
        col["Studies"] = f"{m.DatasetID.nunique()}"
        for p in PLATFORM_ORDER:
            sub = m[m.Platform == p]
            col[f"Platform {p}"] = f"{len(sub):,} ({sub.DatasetID.nunique()})" if len(sub) else "0"
        for t in sorted(set(pd.concat([x.Tissue for x in meta.values()]))):
            sub = m[m.Tissue == t]
            col[f"Tissue {t}"] = f"{len(sub):,} ({sub.DatasetID.nunique()})" if len(sub) else "0"
        bulk = m.CellType.isin(BULK_CELL_TYPES)
        for ct in ["Whole blood", "PBMC", "PBL", "Buffy coat", "Unknown"]:
            col[f"Cell type {ct}"] = f"{(m.CellType == ct).sum():,}"
        col["Cell type sorted populations"] = f"{(~bulk).sum():,} ({m.loc[~bulk, 'CellType'].nunique()} types)"
        col["Age, median [IQR], range"] = age_text(m.Age)
        col["Age < 18"] = f"{(m.Age < 18).sum():,} ({(m.Age < 18).mean():.1%})"
        col["Age >= 65"] = f"{(m.Age >= 65).sum():,} ({(m.Age >= 65).mean():.1%})"
        sex = m.Gender.value_counts()
        col["Sex F / M / unknown"] = f"{sex.get('F', 0):,} / {sex.get('M', 0):,} / {sex.get('U', 0) + sex.get('O', 0):,}"
        col["Healthy controls (HC)"] = f"{(m.Class == 'HC').sum():,}"
        col["Aging-accelerating conditions (AAC)"] = f"{(m.Class != 'HC').sum():,}"
        col["AAC classes / conditions"] = (f"{m.loc[m.Class != 'HC', 'Class'].nunique()} / "
                                           f"{m.loc[m.Class != 'HC', 'Condition'].nunique()}")
        for split_name in col:
            rows.setdefault(split_name, {})[split] = col[split_name]
    out = pd.DataFrame(rows).T
    out.index.name = "Attribute"
    return out


def study_table(m: pd.DataFrame) -> pd.DataFrame:
    """One row per study: platform, size, tissue, cell types, ages, sex, conditions."""
    def summarize(g: pd.DataFrame) -> pd.Series:
        ct = g.CellType.value_counts()
        return pd.Series({
            "platform": "+".join(sorted(g.Platform.unique(), key=PLATFORM_ORDER.index)),
            "platform_ids": "+".join(sorted(g.PlatformID.unique())),
            "n_samples": len(g),
            "tissue": "+".join(sorted(g.Tissue.unique())),
            "cell_types": "; ".join(f"{k} ({v})" for k, v in ct.items()),
            "age_min": round(g.Age.min(), 2),
            "age_median": round(g.Age.median(), 1),
            "age_max": round(g.Age.max(), 1),
            # share of females among samples with known sex (NaN if none is known)
            "pct_female_known": round(100 * (g.Gender == "F").sum() / max((g.Gender.isin(["F", "M"])).sum(), 1), 1)
            if g.Gender.isin(["F", "M"]).any() else np.nan,
            "n_sex_unknown": int((~g.Gender.isin(["F", "M"])).sum()),
            "n_HC": int((g.Class == "HC").sum()),
            "n_AAC": int((g.Class != "HC").sum()),
            "conditions": "; ".join(f"{k} ({v})" for k, v in g.Condition.value_counts().items()),
        })
    tab = m.groupby("DatasetID").apply(summarize, include_groups=False)
    return tab.sort_values("n_samples", ascending=False)


def make_figure(meta: dict[str, pd.DataFrame], path) -> None:
    """Four panels: age histograms, platforms, benchmark classes, train study sizes."""
    ps.apply_style()
    fig = plt.figure(figsize=(12, 7.4))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.2, 1, 1.1], hspace=0.45, wspace=0.45)
    split_color = {"train": ps.BLUE, "benchmark": ps.ORANGE}
    split_label = {"train": "Train (healthy only)", "benchmark": "Benchmark (HC + AAC)"}

    # (a) Age distribution: step outlines plus a light wash.
    ax = fig.add_subplot(gs[0, 0])
    bins = np.arange(0, 110, 5)  # last bin [100, 105) keeps the oldest samples
    peak = 0
    for split, m in meta.items():
        counts, _ = np.histogram(m.Age.clip(upper=104.9), bins=bins)
        ax.stairs(counts, bins, color=split_color[split], linewidth=2, label=f"{split.capitalize()}, n={len(m):,}")
        ax.stairs(counts, bins, color=split_color[split], fill=True, alpha=0.10)
        peak = max(peak, counts.max())
    ax.set_ylim(0, peak * 1.3)  # headroom so the legend sits above the data
    ax.set_xlabel("Chronological age (years, 5-year bins)")
    ax.set_ylabel("Samples")
    ax.set_xlim(0, 105)
    ax.set_title("Age distribution")
    ax.legend(loc="upper right")
    ps.panel_label(ax, "a")

    # (b) Samples per platform, grouped horizontal bars with values at the tips.
    ax = fig.add_subplot(gs[0, 1])
    plats = [p for p in PLATFORM_ORDER if any((m.Platform == p).any() for m in meta.values())]
    y = np.arange(len(plats))
    h = 0.36
    xmax = 0
    for k, (split, m) in enumerate(meta.items()):
        vals = [int((m.Platform == p).sum()) for p in plats]
        xmax = max(xmax, max(vals))
        ax.barh(y + (k - 0.5) * (h + 0.04), vals, height=h, color=split_color[split], label=split_label[split])
        for yi, v in zip(y + (k - 0.5) * (h + 0.04), vals):
            if v:  # no label for empty bars
                ax.text(v + 60, yi, f"{v:,}", va="center", fontsize=7.5, color=ps.INK_2)
    ax.set_yticks(y, plats)
    ax.invert_yaxis()
    ax.set_xlim(0, xmax * 1.25)
    ax.set_xlabel("Samples")
    ax.grid(axis="y", visible=False)
    ax.set_title("Array platform")
    ax.legend(loc="upper right")
    ps.panel_label(ax, "b")

    # (c) Benchmark samples by condition class (AAC in one hue, HC in gray for context).
    ax = fig.add_subplot(gs[0, 2])
    b = meta["benchmark"]
    cls = b.Class.value_counts()
    order = ["HC"] + [c for c in cls.index if c != "HC"]
    vals = [int(cls[c]) for c in order]
    colors = [ps.DEEMPH if c == "HC" else ps.ORANGE for c in order]
    yy = np.arange(len(order))
    ax.barh(yy, vals, height=0.6, color=colors)
    for yi, v in zip(yy, vals):
        ax.text(v + 40, yi, f"{v:,}", va="center", fontsize=7.5, color=ps.INK_2)
    ax.set_yticks(yy, [f"{CLASS_SHORT.get(c, c)} ({c})" for c in order])
    ax.invert_yaxis()
    ax.set_xlim(0, max(vals) * 1.22)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Benchmark samples")
    ax.set_title("Benchmark condition classes")
    ps.panel_label(ax, "c")

    # (d) Training study sizes, stacked by platform (one study has 450K + EPIC samples).
    ax = fig.add_subplot(gs[1, :])
    t = meta["train"]
    ct = pd.crosstab(t.DatasetID, t.Platform).reindex(columns=[p for p in PLATFORM_ORDER if p in set(t.Platform)],
                                                       fill_value=0)
    ct = ct.loc[ct.sum(axis=1).sort_values(ascending=False).index]
    x = np.arange(len(ct))
    bottom = np.zeros(len(ct))
    for p in ct.columns:
        ax.bar(x, ct[p].values, bottom=bottom, width=0.7, color=ps.PLATFORM_COLORS[p],
               label=f"{p} ({ct[p].sum():,} samples, {(ct[p] > 0).sum()} "
                     f"{'study' if (ct[p] > 0).sum() == 1 else 'studies'})")
        bottom += ct[p].values
    ax.set_xticks(x, ct.index, rotation=90, fontsize=6.5)
    ax.set_xlim(-0.8, len(ct) - 0.2)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Samples")
    ax.set_ylim(0, bottom.max() * 1.12)
    ax.set_title(f"Training studies by size ({len(ct)} studies, {len(t):,} samples, all blood)")
    ax.legend(loc="upper right")
    for i in range(3):  # label the three largest studies at the bar top
        ax.text(x[i], bottom[i] + 15, f"{int(bottom[i]):,}", ha="center", va="bottom", fontsize=7, color=ps.INK_2)
    ps.panel_label(ax, "d")

    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    meta = {"train": load_meta("train"), "benchmark": load_meta("benchmark")}
    print(f"excluded from train: {list(EXCLUDED_SAMPLES)}")

    ov = overview_table(meta)
    ov.to_csv(OUT / "overview.csv")
    (OUT / "overview.md").write_text(to_markdown(ov), encoding="utf-8")
    print(to_markdown(ov))

    for split, m in meta.items():
        st = study_table(m)
        st.to_csv(OUT / f"studies_{split}.csv")
        print(f"{split}: {len(st)} studies, sizes {st.n_samples.min()}-{st.n_samples.max()}")

    b = meta["benchmark"]
    cond = (b.groupby(["Class", "Condition"]).agg(n_samples=("Age", "size"), n_studies=("DatasetID", "nunique"),
                                                   age_median=("Age", "median"))
            .reset_index().sort_values(["Class", "n_samples"], ascending=[True, False]))
    cond.insert(1, "class_name", cond.Class.map(CLASS_NAMES))
    cond.to_csv(OUT / "benchmark_conditions.csv", index=False)

    make_figure(meta, FIGURES_DIR / "fig_meta_overview.png")
    print("wrote", FIGURES_DIR / "fig_meta_overview.png")


if __name__ == "__main__":
    main()
