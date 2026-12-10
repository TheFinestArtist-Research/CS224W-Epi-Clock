"""Which genes do the clocks rely on, and are they known aging genes?

Uses the models saved by ``train_gnn.py --final`` (``results/gnn_final<tag>/models_s<seed>.pt``).

* CpG importance. Linear models (enet, genet): |coefficient| (inputs are
  standardized, so coefficients are comparable). Neural models: mean
  |integrated gradients| (Sundararajan et al., 2017) over training samples,
  baseline = the training mean (0 after standardization), 64 steps.
  ElasticNet corrections ("enet+") are skipped: they explain a residual.
* Gene importance: the largest importance among the gene's CpGs (CpG -> gene
  from the Infinium annotation; a CpG can map to several genes).
* Enrichment: the top-N genes vs GenAge (human) and CellAge, one-sided
  hypergeometric test. Universe = genes of the K screened CpGs, so the test asks
  whether the model's ranking (not the age screening) favors aging genes.
  ``screened`` rows compare the screened genes with all genes on the 180k CpGs.
  Importances are averaged over seeds before ranking.

Outputs: results/explain/cpg_importance.csv, gene_importance.csv,
gene_enrichment.csv.

Run from the repo root::

    C:\\venvs\\cs224w\\Scripts\\python.exe src/explain.py --run gnn_final
"""

from __future__ import annotations

import argparse
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from scipy import stats
from torch_geometric.utils import degree

from baseline_elasticnet import prepare_design
from build_bench_matrix import gather_columns
from build_common_cpgs import load_common_matrix
from config import RESULTS_DIR
from gene_graph import aging_gene_sets, cpg_gene_map
from gnn_models import GNNClock, MLPClock
from train_gnn import PNA_DEG_FROM, load_bundle, mlp_widths, parse_model

OUT = RESULTS_DIR / "explain"


def integrated_gradients(model, A: torch.Tensor, graph, steps: int = 64, batch: int = 64) -> torch.Tensor:
    """Mean |IG| per input feature over the rows of A (baseline 0 = training mean)."""
    model.eval()
    total = torch.zeros(A.shape[1], device=A.device)
    alphas = (torch.arange(steps, device=A.device) + 0.5) / steps          # midpoint rule
    for i in range(0, len(A), batch):
        x = A[i:i + batch]
        grads = torch.zeros_like(x)
        for a in alphas:
            xi = (a * x).requires_grad_(True)
            out = model(xi, *graph).sum()
            grads += torch.autograd.grad(out, xi)[0]
        total += (x * grads / steps).abs().sum(dim=0)
    return (total / len(A)).cpu()


def rebuild_model(bundle: dict, name: str):
    """The fitted MLP or GNN ``name`` of a bundle, with its saved weights (on the CPU).

    The model is built from its saved settings. Bundles written before the GNN push have no
    mlp_width, mlp_depth, rank or readout_hidden; those take the pilot's values (256, 2, 0, 0).
    Covariate and reliability inputs are not rebuilt (loading such weights fails).
    GNNs with Laplacian node encodings (lap_pe) or relational convs (signed graphs) cannot be
    rebuilt yet: they raise NotImplementedError. The MLP ignores lap_pe (a run-level --lap-pe
    still lands in its settings), so it is rebuilt as usual.

    Returns:
        (model, graph): graph is (edge_index, edge_type) of the model's graph kind, or (None, None)
        for the MLP.
    """
    m = bundle["models"][name]
    st, state = m["settings"], m["state_dict"]
    _, arch, gkind = parse_model(name)
    if arch != "mlp" and (st.get("lap_pe", 0) or "pe" in state or (gkind or "").startswith("signed")):
        raise NotImplementedError(f"{name}: explain.py does not rebuild models with Laplacian node encodings "
                                  "(lap_pe) or relational convs (signed graphs)")
    n = len(bundle["cpgs"])
    if arch == "mlp":
        model = MLPClock(n, hidden=mlp_widths(st.get("mlp_width", 256), st.get("mlp_depth", 2)),
                         dropout=st["dropout"])
        graph = (None, None)
    else:
        graph = bundle["graphs"][gkind]
        deg = None
        if arch == "pna":   # as train_gnn.build_model
            ref = bundle["graphs"][PNA_DEG_FROM.get(gkind, gkind)][0]
            deg = torch.bincount(degree(ref[1], n, dtype=torch.long))
        model = GNNClock(n, arch, hidden=st["hidden"], num_layers=st["layers"], dropout=st["dropout"],
                         heads=st["heads"], deg=deg, readout_rank=st.get("rank", 0),
                         readout_hidden=st.get("readout_hidden", 0))
    model.load_state_dict(state)
    return model, graph


def cpg_importance(bundle: dict, A_tr: torch.Tensor, n_ig: int) -> dict[str, np.ndarray]:
    """{model name: importance per CpG of the bundle}."""
    out = {}
    for name, m in bundle["models"].items():
        if "coef" in m:
            out[name] = m["coef"].abs().numpy()
            continue
        residual, arch, _ = parse_model(name)
        if residual or arch == "pna":
            continue
        model, (e, t) = rebuild_model(bundle, name)
        graph = (None, None) if e is None else (e.to(A_tr.device), None if t is None else t.to(A_tr.device))
        model.to(A_tr.device)
        rows = torch.randperm(len(A_tr), generator=torch.Generator().manual_seed(0))[:n_ig]
        out[name] = integrated_gradients(model, A_tr[rows.to(A_tr.device)], graph).numpy()
    return out


def enrichment(ranked_genes: list[str], universe: set[str], sets: dict[str, set[str]], top: int) -> list[dict]:
    """Hypergeometric test of the top genes against each gene set, within the universe."""
    chosen = set(ranked_genes[:top]) & universe
    rows = []
    for name, genes in sets.items():
        g = genes & universe
        k = len(chosen & g)
        p = stats.hypergeom.sf(k - 1, len(universe), len(g), len(chosen))
        rows.append({"set": name, "universe": len(universe), "set_in_universe": len(g), "top": len(chosen),
                     "hits": k, "expected": len(chosen) * len(g) / len(universe), "p": p,
                     "hit_genes": ";".join(sorted(chosen & g))})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="gnn_final")
    ap.add_argument("--top", type=int, default=100, help="top genes tested for enrichment")
    ap.add_argument("--n-ig", type=int, default=1000, help="training samples used for integrated gradients")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    run_dir = RESULTS_DIR / args.run
    bundles = sorted(run_dir.glob("models_s*.pt"))
    if not bundles:
        raise SystemExit(f"no saved models in {run_dir}; run train_gnn.py --final first")

    X, all_cpgs, _ = load_common_matrix(mmap=True)
    col_of = {c: j for j, c in enumerate(all_cpgs)}
    gmap = cpg_gene_map()["genes"]
    genes_of = {c: [g for g in str(gmap.get(c, "")).split(";") if g and g != "nan"] for c in all_cpgs}
    all_genes = set().union(*genes_of.values())
    sets = aging_gene_sets()

    imp_rows = []
    for path in bundles:
        b = load_bundle(path)   # weights_only: the tracked .pt files cannot run code when loaded
        seed = int(path.stem.split("_s")[-1])
        cols = np.array([col_of[c] for c in b["cpgs"]])
        raw = gather_columns(X, cols)[b["train_rows"]]          # columns first: rows of X are 180k wide
        A = prepare_design(raw, np.arange(len(raw)), np.arange(len(cols)), b["fill"], b["center"], b["scale"])[0]
        A_tr = torch.as_tensor(A, dtype=torch.float32, device=args.device)
        for name, imp in cpg_importance(b, A_tr, args.n_ig).items():
            imp_rows.append(pd.DataFrame({"model": name, "seed": seed, "cpg": b["cpgs"], "importance": imp}))
        print(f"seed {seed}: {len(b['models'])} models explained", flush=True)
    imp = pd.concat(imp_rows, ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    imp.to_csv(OUT / "cpg_importance.csv.gz", index=False)

    # Importance per CpG averaged over seeds (a CpG missing from a seed's screen counts as 0).
    n_seeds = imp.seed.nunique()
    cpg_mean = imp.groupby(["model", "cpg"]).importance.sum().div(n_seeds).reset_index()
    gene_rows, enr_rows = [], []
    screened = set(imp.cpg)
    universe = set().union(*[genes_of[c] for c in screened])
    for model, g in cpg_mean.groupby("model"):
        best = defaultdict(float)
        for c, v in zip(g.cpg, g.importance):
            for gene in genes_of[c]:
                best[gene] = max(best[gene], v)
        ranked = sorted(best, key=lambda k: -best[k])
        gene_rows += [{"model": model, "gene": k, "importance": best[k], "rank": r + 1} for r, k in enumerate(ranked)]
        enr_rows += [{"model": model, **row} for row in enrichment(ranked, universe, sets, args.top)]
    enr_rows += [{"model": "screened", **row} for row in enrichment(sorted(universe), all_genes, sets, len(universe))]
    pd.DataFrame(gene_rows).to_csv(OUT / "gene_importance.csv.gz", index=False)
    enr = pd.DataFrame(enr_rows)
    enr.to_csv(OUT / "gene_enrichment.csv", index=False)
    print(enr.drop(columns="hit_genes").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
