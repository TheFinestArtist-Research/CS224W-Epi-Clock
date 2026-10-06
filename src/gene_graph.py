"""Prior-knowledge CpG graphs from gene annotation and STRING, plus aging gene sets.

A CpG is mapped to the genes it lies near (GENCODE v36 genes from the Zhou lab
Infinium annotation for 450K and EPIC). Two CpGs are connected when
  * they map to the same gene ("same_gene" edges), or
  * their genes interact in STRING v12 with combined_score >= ``min_score``
    ("string" edges).
Unlike co-methylation edges, these use no methylation data at all, so they
cannot leak information from test samples.

Cached tables (built on first use) in ../Data/processed:
  cpg_gene_map.parquet   cpg, chrom, pos, genes ("A;B")
  string_gene_edges.parquet   gene_a, gene_b, score (score >= 400, gene_a < gene_b)

Aging gene sets for explanation checks: :func:`aging_gene_sets` (GenAge human,
CellAge).
"""

from __future__ import annotations

import io
import zipfile
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from torch_geometric.utils import to_undirected

from config import EXTERNAL_DIR, PROCESSED_DIR

CPG_MAP = PROCESSED_DIR / "cpg_gene_map.parquet"
STRING_EDGES = PROCESSED_DIR / "string_gene_edges.parquet"


def cpg_gene_map() -> pd.DataFrame:
    """CpG -> genes table (union of the 450K and EPIC annotations), indexed by CpG."""
    if CPG_MAP.exists():
        return pd.read_parquet(CPG_MAP)
    frames = []
    for name in ("HM450.hg38.manifest.gencode.v36.tsv.gz", "EPIC.hg38.manifest.gencode.v36.tsv.gz"):
        df = pd.read_csv(EXTERNAL_DIR / "infinium" / name, sep="\t",
                         usecols=["probeID", "CpG_chrm", "CpG_beg", "genesUniq"], dtype=str)
        frames.append(df)
    df = pd.concat(frames).drop_duplicates("probeID").rename(
        columns={"probeID": "cpg", "CpG_chrm": "chrom", "CpG_beg": "pos", "genesUniq": "genes"})
    df = df[df.cpg.str.startswith("cg")]
    df["pos"] = pd.to_numeric(df.pos, errors="coerce")
    df["genes"] = df.genes.where(df.genes.notna() & (df.genes != "NA"), "")
    df = df.set_index("cpg")
    df.to_parquet(CPG_MAP)
    return df


def string_gene_edges(min_score: int = 700) -> pd.DataFrame:
    """STRING v12 human interactions as gene-symbol pairs with combined_score >= min_score."""
    if not STRING_EDGES.exists():
        info = pd.read_csv(EXTERNAL_DIR / "string" / "9606.protein.info.v12.0.txt.gz", sep="\t",
                           usecols=[0, 1], names=["protein", "gene"], header=0)
        to_gene = dict(zip(info.protein, info.gene))
        links = pd.read_csv(EXTERNAL_DIR / "string" / "9606.protein.links.v12.0.txt.gz", sep=" ")
        links = links[links.combined_score >= 400]
        a, b = links.protein1.map(to_gene), links.protein2.map(to_gene)
        e = pd.DataFrame({"gene_a": np.minimum(a, b), "gene_b": np.maximum(a, b), "score": links.combined_score})
        e = e[e.gene_a != e.gene_b].groupby(["gene_a", "gene_b"], as_index=False).score.max()
        e.to_parquet(STRING_EDGES)
    e = pd.read_parquet(STRING_EDGES)
    return e[e.score >= min_score]


def knowledge_graph(cpgs: list[str], min_score: int = 700, max_degree: int = 10,
                    kinds: tuple[str, ...] = ("same_gene", "string")) -> tuple[torch.Tensor, dict]:
    """CpG-CpG edges from gene annotation (same gene) and STRING (linked genes).

    Each CpG keeps at most ``max_degree`` partners: same-gene partners first
    (closest in genomic position), then STRING partners (highest score), so big
    genes and hub genes do not dominate. Returns an undirected ``edge_index`` over
    positions in ``cpgs`` and a small stats dict.
    """
    ann = cpg_gene_map().reindex(cpgs)
    genes = [set(g.split(";")) - {""} if isinstance(g, str) else set() for g in ann.genes]
    pos = ann.pos.to_numpy()
    chrom = ann.chrom.to_numpy()
    by_gene = defaultdict(list)
    for i, gs in enumerate(genes):
        for g in gs:
            by_gene[g].append(i)

    cand: dict[int, list[tuple[float, int]]] = defaultdict(list)    # node -> [(priority, partner)]
    if "same_gene" in kinds:
        for members in by_gene.values():
            for i in members:
                for j in members:
                    if i != j and chrom[i] == chrom[j]:
                        cand[i].append((-1e9 + abs(pos[i] - pos[j]), j))   # same gene ranks first, nearest first
    if "string" in kinds:
        e = string_gene_edges(min_score)
        present = set(by_gene)
        e = e[e.gene_a.isin(present) & e.gene_b.isin(present)]
        for ga, gb, sc in zip(e.gene_a, e.gene_b, e.score):
            for i in by_gene[ga]:
                for j in by_gene[gb]:
                    if i != j:
                        cand[i].append((-float(sc), j))
                        cand[j].append((-float(sc), i))
    src, dst = [], []
    for i, lst in cand.items():
        seen = set()
        for _, j in sorted(lst):
            if j in seen:
                continue
            seen.add(j)
            src.append(i)
            dst.append(j)
            if len(seen) >= max_degree:
                break
    n = len(cpgs)
    if src:
        edge_index = to_undirected(torch.tensor([src, dst], dtype=torch.long), num_nodes=n)
    else:
        edge_index = torch.empty(2, 0, dtype=torch.long)
    stats = {"annotated_frac": float(np.mean([len(g) > 0 for g in genes])),
             "n_genes": len(by_gene)}
    return edge_index, stats


def aging_gene_sets() -> dict[str, set[str]]:
    """GenAge (human) and CellAge gene symbols."""
    sets = {}
    with zipfile.ZipFile(EXTERNAL_DIR / "genage" / "human_genes.zip") as z:
        sets["genage"] = set(pd.read_csv(io.BytesIO(z.read("genage_human.csv"))).symbol.dropna())
    with zipfile.ZipFile(EXTERNAL_DIR / "cellage" / "cellAge.zip") as z:
        sets["cellage"] = set(pd.read_csv(io.BytesIO(z.read("cellage3.tsv")), sep="\t")["Gene symbol"].dropna())
    return sets
