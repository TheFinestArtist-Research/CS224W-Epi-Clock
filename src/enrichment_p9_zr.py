"""P9 GenAge / CellAge enrichment of the P9 integrated-gradient CpG rankings (descriptive).

For each (seed, model) of an ``explain_p9_zr.py`` output, CpG importances (mean |IG| on the
bundle's validation rows; |coef| for ElasticNet) are mapped to genes (max over a gene's CpGs,
``results/explain`` convention), and the top-N genes are tested for GenAge (human) and CellAge
genes with a one-sided hypergeometric test. The gene universe is the genes of that seed's
selected CpGs, so every model of one seed shares it. Benjamini-Hochberg is applied over every
test in the table. Each real-graph model is also compared with its controls: the difference
in hits and in fold enrichment, per seed, then mean and SD over seeds.

No reading rule exists for P9 in ``protocol_p1.md``; this is descriptive and exploratory.
Per-seed only: the selected CpGs differ between seeds, so no seed aggregate is formed.

Usage::

    py -3.11 -B src/enrichment_p9_zr.py --explain explain_zr_p9 --run gnn_final_zr_p9 --out-tag _p9

writes ``results/enrichment_zr<tag>/``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess

import numpy as np
import pandas as pd

from analyze_controls import CONTROL_OF
from explain_enrichment_zr import bh, enrich, gene_rank
from train_gnn import parse_model

TOPS = (25, 50, 100, 200, 500)


def genes_of_cpgs(cpgs, ann: pd.Series) -> dict[str, list[str]]:
    """{CpG: sorted gene symbols} from the ``genes`` column of ``cpg_gene_map.parquet``."""
    return {c: sorted({g.strip() for g in str(ann.get(c, "")).split(";")
                       if g.strip() and g.strip() not in ("nan", "NA")}) for c in cpgs}


def enrichment_table(scores: pd.DataFrame, ann: pd.Series, gene_sets: dict[str, set]) -> pd.DataFrame:
    """One row per (seed, model, gene set, top N); ``scores`` has columns seed, model, cpg, score."""
    rows = []
    for seed, g in scores.groupby("seed"):
        genes_of = genes_of_cpgs(g.cpg.unique(), ann)
        universe = None
        for model, x in g.groupby("model"):
            ranked, best = gene_rank(x.set_index("cpg").score.to_dict(), genes_of)
            if universe is None:
                universe = set(ranked)
            elif set(ranked) != universe:                  # same CpGs per seed -> same universe
                raise ValueError(f"seed {seed}: {model} ranks other genes than the other models")
            for top in TOPS:
                for name, genes in gene_sets.items():
                    r = enrich(ranked, best, universe, genes, top)
                    rows.append({"seed": int(seed), "model": model, "gene_set": name, **r})
    out = pd.DataFrame(rows)
    out["q_bh_all"] = bh(out.p)
    return out


def control_pairs(enr: pd.DataFrame) -> pd.DataFrame:
    """Real-graph model minus each control: hits and fold enrichment, mean and SD over seeds."""
    rows = []
    key = ["seed", "gene_set", "top_requested"]
    for model in sorted(enr.model.unique()):
        residual, arch, gkind = parse_model(model)
        real_kind = CONTROL_OF.get(gkind)
        if residual or real_kind is None:
            continue
        real = next((m for m in enr.model.unique()
                     if parse_model(m)[1] == arch and parse_model(m)[2] == real_kind and not parse_model(m)[0]), None)
        if real is None:
            continue
        a = enr[enr.model == real].set_index(key)
        b = enr[enr.model == model].set_index(key).reindex(a.index)
        d = pd.DataFrame({"d_hits": a.hits - b.hits, "d_fold": a.fold_enrichment - b.fold_enrichment}).reset_index()
        for (gs, top), x in d.groupby(["gene_set", "top_requested"]):
            rows.append({"real_model": real, "control": model, "gene_set": gs, "top_requested": top,
                         "n_seeds": len(x), "d_hits_mean": x.d_hits.mean(), "d_hits_sd": x.d_hits.std(ddof=1),
                         "d_fold_mean": x.d_fold.mean(), "d_fold_sd": x.d_fold.std(ddof=1),
                         "seeds_real_more_hits": int((x.d_hits > 0).sum())})
    return pd.DataFrame(rows)


def sha(path) -> str:
    """sha256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    """Read one P9 explanation folder and its bundles; write the enrichment tables."""
    from config import EXTERNAL_DIR, PROCESSED_DIR, RESULTS_DIR
    from gene_graph import aging_gene_sets
    from train_gnn import load_bundle

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--explain", required=True, help="a results/explain_zr<tag>/ folder from explain_p9_zr.py")
    ap.add_argument("--run", required=True, help="the results/gnn_final<tag>/ folder it explained (ElasticNet coef)")
    ap.add_argument("--out-tag", required=True, help="writes results/enrichment_zr<tag>/")
    args = ap.parse_args()
    out = RESULTS_DIR / f"enrichment_zr{args.out_tag}"
    if out.exists():
        raise SystemExit(f"{out} exists; pick a new --out-tag")
    ig_path = RESULTS_DIR / args.explain / "cpg_ig_zr.csv.gz"
    ig = pd.read_csv(ig_path).rename(columns={"ig": "score"})
    enet, bundles = [], {}
    for seed in sorted(ig.seed.unique()):
        path = RESULTS_DIR / args.run / f"models_s{seed}.pt"
        b = load_bundle(path)                            # weights_only=True
        bundles[str(path.relative_to(RESULTS_DIR.parent))] = sha(path)
        if set(b["cpgs"]) != set(ig[ig.seed == seed].cpg):
            raise ValueError(f"seed {seed}: the explanation's CpGs differ from the bundle's")
        enet.append(pd.DataFrame({"seed": seed, "model": "enet", "cpg": b["cpgs"],
                                  "score": np.abs(np.asarray(b["models"]["enet"]["coef"]))}))
    scores = pd.concat([ig[["seed", "model", "cpg", "score"]], *enet], ignore_index=True)
    ann_path = PROCESSED_DIR / "cpg_gene_map.parquet"
    ann = pd.read_parquet(ann_path)["genes"]
    enr = enrichment_table(scores, ann, aging_gene_sets())
    summ = (enr.groupby(["model", "gene_set", "top_requested"])
            .agg(n_seeds=("seed", "size"), hits_mean=("hits", "mean"), hits_sd=("hits", "std"),
                 expected_mean=("expected", "mean"), fold_mean=("fold_enrichment", "mean"),
                 fold_sd=("fold_enrichment", "std"), min_q=("q_bh_all", "min")).reset_index())
    out.mkdir(parents=True)
    enr.to_csv(out / "enrichment_zr.csv", index=False, lineterminator="\n")
    summ.to_csv(out / "summary_zr.csv", index=False, lineterminator="\n")
    control_pairs(enr).to_csv(out / "control_pairs_zr.csv", index=False, lineterminator="\n")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    (out / "manifest_zr.json").write_text(json.dumps({
        "script": "src/enrichment_p9_zr.py", "commit": commit, "explain": args.explain, "run": args.run,
        "tops": TOPS, "bh_family": len(enr), "universe": "genes of each seed's selected CpGs",
        "inputs_sha256": {str(ig_path.relative_to(RESULTS_DIR.parent)): sha(ig_path), **bundles,
                          "processed/cpg_gene_map.parquet": sha(ann_path),
                          "external/genage/human_genes.zip": sha(EXTERNAL_DIR / "genage" / "human_genes.zip"),
                          "external/cellage/cellAge.zip": sha(EXTERNAL_DIR / "cellage" / "cellAge.zip")},
        "status": "descriptive, exploratory; no reading rule"}, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {out}: {len(enr)} tests")


if __name__ == "__main__":
    main()
