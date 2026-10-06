"""QC: find samples that come from the same person (within and across studies).

Why: a person measured twice (technical replicates, repeat visits, several
sorted cell types, a twin, or the same cohort deposited as two GEO series) must
not be split between training and test, or the test error is too optimistic.
Code review found such cases: GSE125105/GSE128235 and GSE116378/GSE77445 share
most of their people, and GSE174422 has replicate pairs.

Method (genotype-like fingerprint from methylation):
  1. Take ~40,000 CpGs (8 evenly spaced blocks of the common set).
  2. Impute and center each CpG within (study, cell type, platform) groups, which
     removes batch, cell-type, and platform means. Drop CpGs strongly tied to sex.
  3. z-score each CpG, then normalize each sample's residual profile.
     What is left is mostly person-specific (for example genetic) variation.
  4. Correlate all pairs of samples on the GPU. Two samples are linked when
     r >= --threshold (default 0.6). The background best-partner r is about 0.4.
  5. Donor groups = connected components of the links (plus the (study, age,
     sex) proxy in multi-cell-type studies). Studies that share at least
     --min-shared linked samples are merged into one cohort for leave-study-out.

Outputs (results/qc/):
  duplicate_links.csv   every linked pair: samples, studies, r, ages, sexes
  donor_groups.csv      SampleID -> donor group (only samples in groups of size > 1)
  study_links.csv       pairs of studies that share people, with counts
  cohorts.json          DatasetID -> cohort label used for leave-study-out
  summary.json
figures/fig_duplicate_qc.png

Run from ``Agent/`` after build_common_cpgs.py::

    C:\\venvs\\cs224w\\Scripts\\python.exe src/find_duplicates.py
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

OUT = RESULTS_DIR / "qc"


def residual_profiles(X: np.ndarray, samples: pd.DataFrame, n_blocks: int = 8, block: int = 5000,
                      sex_r_max: float = 0.3) -> np.ndarray:
    """Group-centered, z-scored, row-normalized methylation profiles (float32)."""
    p = X.shape[1]
    starts = np.linspace(0, p - block, n_blocks).astype(int)
    cols = np.concatenate([np.arange(s, s + block) for s in starts])
    A = np.asarray(X[:, cols], dtype=np.float64)
    group = (samples["DatasetID"] + "|" + samples["CellType"] + "|" + samples["Platform"]).to_numpy()
    for g in np.unique(group):
        idx = np.flatnonzero(group == g)
        sub = A[idx]
        m = np.nanmean(sub, axis=0)
        m = np.where(np.isnan(m), 0.0, m)
        sub = np.where(np.isnan(sub), m, sub) - m   # impute with group mean, then center
        A[idx] = sub
    # Drop CpGs tied to sex (X/Y-linked): they would make all same-sex pairs look alike.
    known = samples["Gender"].isin(["F", "M"]).to_numpy()
    sex = (samples["Gender"].to_numpy()[known] == "F").astype(float)
    sex = (sex - sex.mean()) / sex.std()
    Ak = A[known]
    sd = Ak.std(axis=0)
    r_sex = np.where(sd > 0, (Ak * sex[:, None]).mean(axis=0) / np.where(sd > 0, sd, 1), 0.0)
    keep = (np.abs(r_sex) <= sex_r_max) & (A.std(axis=0) > 0)
    A = A[:, keep]
    A /= A.std(axis=0)
    A -= A.mean(axis=1, keepdims=True)
    A /= np.linalg.norm(A, axis=1, keepdims=True)
    print(f"residual profiles: {A.shape[1]:,} CpGs kept of {len(cols):,} ({(~keep).sum():,} dropped, sex-linked or constant)")
    return A.astype(np.float32)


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
    ap.add_argument("--threshold", type=float, default=0.6, help="residual correlation that links two samples")
    ap.add_argument("--min-shared", type=int, default=5, help="linked samples needed to merge two studies")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    X, _, samples = load_common_matrix(mmap=True)
    Z = residual_profiles(X, samples)
    n = len(samples)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    Zt = torch.as_tensor(Z, device=dev)
    R = (Zt @ Zt.T).cpu().numpy()                # cosine similarity of centered profiles = Pearson r
    np.fill_diagonal(R, -np.inf)
    best = R.argmax(axis=1)
    r1 = R[np.arange(n), best]
    R2 = R.copy()
    R2[np.arange(n), best] = -np.inf
    r2 = R2.max(axis=1)
    del R2

    ii, jj = np.nonzero(np.triu(R >= args.threshold, k=1))
    meta = samples
    links = pd.DataFrame({
        "sample_a": meta.index[ii], "sample_b": meta.index[jj], "r": R[ii, jj],
        "study_a": meta.DatasetID.to_numpy()[ii], "study_b": meta.DatasetID.to_numpy()[jj],
        "cell_a": meta.CellType.to_numpy()[ii], "cell_b": meta.CellType.to_numpy()[jj],
        "age_a": meta.Age.to_numpy()[ii], "age_b": meta.Age.to_numpy()[jj],
        "sex_a": meta.Gender.to_numpy()[ii], "sex_b": meta.Gender.to_numpy()[jj],
    }).sort_values("r", ascending=False)
    links["same_study"] = links.study_a == links.study_b
    links["age_diff"] = (links.age_a - links.age_b).abs()
    links["sex_conflict"] = (links.sex_a != links.sex_b) & links.sex_a.isin(["F", "M"]) & links.sex_b.isin(["F", "M"])
    links.to_csv(OUT / "duplicate_links.csv", index=False)

    # Donor groups: residual links + (study, age, sex) proxy in multi-cell-type studies.
    edges = list(zip(ii.tolist(), jj.tolist()))
    proxy = (meta.DatasetID + "|" + meta.Age.astype(str) + "|" + meta.Gender).to_numpy()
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
        "threshold": args.threshold, "min_shared": args.min_shared,
        "n_samples": int(n), "best_partner_r_median": float(np.median(r1)),
        "best_partner_r_q99": float(np.quantile(r1, 0.99)),
        "n_links": int(len(links)), "n_links_within_study": int(links.same_study.sum()),
        "n_links_cross_study": int((~links.same_study).sum()),
        "n_links_sex_conflict": int(links.sex_conflict.sum()),
        "n_samples_in_donor_groups": int(grouped.sum()), "n_donor_groups": int(len(set(comp[grouped]))),
        "largest_donor_group": int(max(sizes.values())),
        "links_by_study": {s: int(k) for s, k in Counter(list(links.study_a) + list(links.study_b)).most_common()},
        "merged_cohorts": sorted({v for v in cohort.values() if "+" in v}),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(study_links.to_string(index=False) if len(study_links) else "no cross-study links")
    make_figure(r1, r2, args.threshold)


def make_figure(r1: np.ndarray, r2: np.ndarray, threshold: float) -> None:
    """Best-partner correlation per sample, and margin over the second best."""
    import matplotlib.pyplot as plt

    ps.apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"wspace": 0.3})
    ax = axes[0]
    bins = np.linspace(min(0, r1.min()), 1, 81)
    ax.hist(r1, bins=bins, color=ps.BLUE)
    ax.axvline(threshold, color=ps.INK, lw=1)
    ax.text(threshold + 0.01, ax.get_ylim()[1] * 0.9, f"link threshold r = {threshold}", fontsize=8, color=ps.INK_2)
    ax.set_yscale("log")
    ax.set_xlabel("Correlation with the most similar other sample (residual profile)")
    ax.set_ylabel("Samples (log scale)")
    ax.set_title(f"{(r1 >= threshold).sum():,} of {len(r1):,} samples have a near-duplicate")
    ps.panel_label(ax, "a")
    ax = axes[1]
    linked = r1 >= threshold
    ax.scatter(r1[~linked], (r1 - r2)[~linked], s=4, color=ps.DEEMPH, linewidths=0, rasterized=True, label="no link")
    ax.scatter(r1[linked], (r1 - r2)[linked], s=6, color=ps.ORANGE, linewidths=0, rasterized=True, label="linked")
    ax.axvline(threshold, color=ps.INK, lw=1)
    ax.set_xlabel("Best-partner correlation")
    ax.set_ylabel("Margin over second-best partner")
    ax.set_title("Linked samples stand out from the background")
    ax.legend(loc="upper left")
    ps.panel_label(ax, "b")
    fig.savefig(FIGURES_DIR / "fig_duplicate_qc.png")
    plt.close(fig)
    print("wrote", FIGURES_DIR / "fig_duplicate_qc.png")


if __name__ == "__main__":
    main()
