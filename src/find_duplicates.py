"""QC: find samples that come from the same person (within and across studies).

Why: a person measured twice (technical replicates, repeat visits, several
sorted cell types, a twin, or the same cohort deposited as two GEO series) must
not be split between training and test, or the test error is too optimistic.
Code review found such cases: GSE125105/GSE128235 and GSE116378/GSE77445 share
most of their people, and GSE174422 has replicate pairs.

Method (a methylation "fingerprint", following the reviewer's check):
  1. Take 24,000 CpGs (4 blocks of 6,000 columns of the common set).
  2. Fill NaN with the CpG mean, subtract each study's mean per CpG (removes
     batch effects), and divide by the CpG's SD.
  3. Center and normalize each sample's profile, so dot products are Pearson r.
  4. Two samples are linked when each is the other's most similar sample
     (mutual best), r > --min-r (0.3), and r beats the second-best match by
     more than --min-margin (0.10) for both. A plain threshold on r does not
     work: samples with typical blood composition correlate with many others.
     The lead over the second-best match carries the signal: linked pairs are
     96-100% same-sex in every r bin down to 0.3 (random pairs: about 50%),
     see ``precision_by_r_bin`` in summary.json. Pairs with r around 0.3-0.6
     and a few years of age difference are probably siblings or repeat visits.
  5. Donor groups = connected components of the links, plus the (study, age,
     sex) proxy in multi-cell-type studies. Studies that share at least
     --min-shared linked pairs are merged into one cohort for leave-study-out.
  Sanity checks reported: linked pairs should almost always have the same sex
  and small age differences.

Outputs (results/qc/):
  duplicate_links.csv   linked pairs: samples, studies, r, margin, ages, sexes
  donor_groups.csv      SampleID -> donor group (only samples in groups of size > 1)
  study_links.csv       pairs of studies that share people, with counts
  cohorts.json          DatasetID -> cohort label used for leave-study-out
  summary.json
figures/fig_duplicate_qc.png

Run from ``Agent/`` after build_common_cpgs.py::

    C:\venvs\cs224w\Scripts\python.exe src/find_duplicates.py
"""

from __future__ import annotations

import argparse
import json
from collections import Counter

import numpy as np
import pandas as pd
import torch

import plot_style as ps
from build_common_cpgs import load_common_matrix
from config import FIGURES_DIR, MULTI_CELLTYPE_DONOR_STUDIES, RESULTS_DIR
from data import proxy_donor_ids

OUT = RESULTS_DIR / "qc"


def fingerprints(X: np.ndarray, samples: pd.DataFrame, n_blocks: int = 4, block: int = 6000) -> np.ndarray:
    """Study-centered, scaled, row-normalized profiles on n_blocks x block CpGs (float32)."""
    p = X.shape[1]
    starts = np.linspace(block, p - 2 * block, n_blocks).astype(int)
    cols = np.concatenate([np.arange(a, a + block) for a in starts])
    B = np.asarray(X[:, cols], dtype=np.float32)
    B = np.where(np.isnan(B), np.nanmean(B, axis=0), B)
    study = samples["DatasetID"].to_numpy()
    for d in np.unique(study):
        m = study == d
        B[m] -= B[m].mean(axis=0)
    B /= B.std(axis=0) + 1e-6
    B -= B.mean(axis=1, keepdims=True)
    B /= np.linalg.norm(B, axis=1, keepdims=True)
    print(f"fingerprints on {len(cols):,} CpGs (blocks starting at {starts.tolist()})")
    return B


def precision_table(links: pd.DataFrame) -> list[dict]:
    """Same-sex and same-study rates of links per r bin (random pairs: about 0.5 same-sex)."""
    rows = []
    known = links.sex_a.isin(["F", "M"]) & links.sex_b.isin(["F", "M"])
    for lo, hi in [(0.3, 0.45), (0.45, 0.6), (0.6, 0.8), (0.8, 1.0)]:
        m = (links.r > lo) & (links.r <= hi)
        k = m & known
        rows.append({"r_bin": f"({lo}, {hi}]", "n_links": int(m.sum()),
                     "same_sex": round(float((links.sex_a[k] == links.sex_b[k]).mean()), 3) if k.any() else None,
                     "same_study": round(float(links.same_study[m].mean()), 3) if m.any() else None,
                     "median_age_diff": round(float(links.age_diff[m].median()), 2) if m.any() else None})
    return rows


def components(n: int, edges: list[tuple[int, int]]) -> np.ndarray:
    """Connected-component label for each of n nodes (union-find)."""
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    return np.array([find(i) for i in range(n)])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--min-r", type=float, default=0.3, help="minimum fingerprint correlation of a link")
    ap.add_argument("--min-margin", type=float, default=0.10, help="minimum lead over the second-best match")
    ap.add_argument("--min-shared", type=int, default=5, help="linked pairs needed to merge two studies")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    X, _, samples = load_common_matrix(mmap=True)
    Z = fingerprints(X, samples)
    n = len(samples)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    Zt = torch.as_tensor(Z, device=dev)
    R = Zt @ Zt.T                                # Pearson r between fingerprints
    R.fill_diagonal_(-2.0)
    top = torch.topk(R, 2, dim=1)
    best = top.indices[:, 0].cpu().numpy()
    r1, r2 = top.values[:, 0].cpu().numpy(), top.values[:, 1].cpu().numpy()
    del R, Zt
    margin = r1 - r2
    mutual = best[best] == np.arange(n)
    ok = mutual & (r1 > args.min_r) & (margin > args.min_margin)
    ii = np.flatnonzero(ok & (np.arange(n) < best))          # each pair once
    jj = best[ii]
    ok_pair = ok[jj]                                          # both directions pass the margin rule
    ii, jj = ii[ok_pair], jj[ok_pair]

    meta = samples
    links = pd.DataFrame({
        "sample_a": meta.index[ii], "sample_b": meta.index[jj], "r": r1[ii],
        "margin": np.minimum(margin[ii], margin[jj]),
        "study_a": meta.DatasetID.to_numpy()[ii], "study_b": meta.DatasetID.to_numpy()[jj],
        "cell_a": meta.CellType.to_numpy()[ii], "cell_b": meta.CellType.to_numpy()[jj],
        "age_a": meta.Age.to_numpy()[ii], "age_b": meta.Age.to_numpy()[jj],
        "sex_a": meta.Gender.to_numpy()[ii], "sex_b": meta.Gender.to_numpy()[jj],
    }).sort_values("r", ascending=False)
    links["same_study"] = links.study_a == links.study_b
    links["age_diff"] = (links.age_a - links.age_b).abs()
    links["sex_conflict"] = (links.sex_a != links.sex_b) & links.sex_a.isin(["F", "M"]) & links.sex_b.isin(["F", "M"])
    links.to_csv(OUT / "duplicate_links.csv", index=False)

    # Donor groups: fingerprint links + (study, age, sex) proxy in multi-cell-type studies.
    edges = list(zip(ii.tolist(), jj.tolist()))
    proxy = proxy_donor_ids(meta)
    multi = meta.DatasetID.isin(MULTI_CELLTYPE_DONOR_STUDIES).to_numpy()
    first_of = {}
    for i in np.flatnonzero(multi):
        if proxy[i] in first_of:
            edges.append((first_of[proxy[i]], i))
        else:
            first_of[proxy[i]] = i
    comp = components(n, edges)
    sizes = Counter(comp)
    grouped = np.array([sizes[c] > 1 for c in comp])
    donor = pd.DataFrame({"SampleID": meta.index, "DatasetID": meta.DatasetID.to_numpy(),
                          "donor_group": [f"D{c}" for c in comp]})[grouped]
    donor.to_csv(OUT / "donor_groups.csv", index=False)

    # Studies that share people -> cohorts for leave-study-out.
    cross = links[~links.same_study]
    pair_counts = Counter()
    for a, b, sa, sb in zip(cross.sample_a, cross.sample_b, cross.study_a, cross.study_b):
        pair_counts[tuple(sorted((sa, sb)))] += 1
    study_links = []
    for (sa, sb), k in sorted(pair_counts.items(), key=lambda t: -t[1]):
        sub = cross[((cross.study_a == sa) & (cross.study_b == sb)) | ((cross.study_a == sb) & (cross.study_b == sa))]
        n_a = len(set(sub.sample_a[sub.study_a == sa]) | set(sub.sample_b[sub.study_b == sa]))
        n_b = len(set(sub.sample_a[sub.study_a == sb]) | set(sub.sample_b[sub.study_b == sb]))
        study_links.append({"study_a": sa, "study_b": sb, "n_links": k, "n_samples_a": n_a, "n_samples_b": n_b,
                            "size_a": int((meta.DatasetID == sa).sum()), "size_b": int((meta.DatasetID == sb).sum()),
                            "median_r": float(sub.r.median()), "median_age_diff": float(sub.age_diff.median()),
                            "merged": bool(min(n_a, n_b) >= args.min_shared)})
    study_links = pd.DataFrame(study_links)
    study_links.to_csv(OUT / "study_links.csv", index=False)
    studies = sorted(meta.DatasetID.unique())
    s_idx = {s: i for i, s in enumerate(studies)}
    merged = [(s_idx[r.study_a], s_idx[r.study_b]) for r in study_links.itertuples() if r.merged] \
        if len(study_links) else []
    s_comp = components(len(studies), merged)
    cohort = {}
    for c in set(s_comp):
        members = [studies[i] for i in np.flatnonzero(s_comp == c)]
        for s in members:
            cohort[s] = "+".join(members)
    (OUT / "cohorts.json").write_text(json.dumps(cohort, indent=2))

    summary = {
        "min_r": args.min_r, "min_margin": args.min_margin, "min_shared": args.min_shared,
        "n_samples": int(n), "best_partner_r_median": float(np.median(r1)),
        "best_partner_margin_median": float(np.median(margin)),
        "best_partner_r_q99": float(np.quantile(r1, 0.99)),
        "n_links": int(len(links)), "n_links_within_study": int(links.same_study.sum()),
        "n_links_cross_study": int((~links.same_study).sum()),
        "n_links_sex_conflict": int(links.sex_conflict.sum()),
        "link_age_diff_median": float(links.age_diff.median()) if len(links) else None,
        "precision_by_r_bin": precision_table(links),
        "links_by_study_pair": {k: int(v) for k, v in Counter(
            "|".join(sorted((a, b))) for a, b in zip(links.study_a, links.study_b)).most_common()},
        "n_samples_in_donor_groups": int(grouped.sum()), "n_donor_groups": int(len(set(comp[grouped]))),
        "largest_donor_group": int(max(sizes.values())),
        "merged_cohorts": sorted({v for v in cohort.values() if "+" in v}),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(study_links.to_string(index=False) if len(study_links) else "no cross-study links")
    in_link = np.zeros(n, dtype=bool)
    in_link[ii] = True
    in_link[jj] = True
    make_figure(r1, margin, in_link, args.min_r, args.min_margin)


def make_figure(r1: np.ndarray, margin: np.ndarray, linked: np.ndarray, min_r: float, min_margin: float) -> None:
    """Best-match correlation vs margin over the second best; linked samples highlighted."""
    import matplotlib.pyplot as plt

    ps.apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), gridspec_kw={"wspace": 0.3})
    ax = axes[0]
    bins = np.linspace(min(0, r1.min()), 1, 81)
    ax.hist(r1[~linked], bins=bins, color=ps.DEEMPH, label="no link")
    ax.hist(r1[linked], bins=bins, color=ps.ORANGE, label="linked (same person)")
    ax.set_yscale("log")
    ax.set_xlabel("Correlation with the most similar other sample (fingerprint)")
    ax.set_ylabel("Samples (log scale)")
    ax.set_title(f"{int(linked.sum()):,} of {len(r1):,} samples are linked to another sample")
    ax.legend(loc="upper left")
    ps.panel_label(ax, "a")
    ax = axes[1]
    ax.scatter(r1[~linked], margin[~linked], s=4, color=ps.DEEMPH, linewidths=0, rasterized=True, label="no link")
    ax.scatter(r1[linked], margin[linked], s=8, color=ps.ORANGE, linewidths=0, rasterized=True, label="linked")
    ax.axvline(min_r, color=ps.INK, lw=0.8)
    ax.axhline(min_margin, color=ps.INK, lw=0.8)
    ax.set_xlabel("Best-match correlation")
    ax.set_ylabel("Lead over the second-best match")
    ax.set_title(f"Rule: mutual best, r > {min_r}, lead > {min_margin}")
    ax.legend(loc="upper left")
    ps.panel_label(ax, "b")
    fig.savefig(FIGURES_DIR / "fig_duplicate_qc.png")
    plt.close(fig)
    print("wrote", FIGURES_DIR / "fig_duplicate_qc.png")


if __name__ == "__main__":
    main()
