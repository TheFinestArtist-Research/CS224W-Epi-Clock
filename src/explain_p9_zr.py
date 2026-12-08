"""P9 explanations of the final GNN fits, for each GNN and its graph controls.

Uses the models saved by ``train_gnn.py --final`` (``results/gnn_final<tag>/models_s<seed>.pt``),
for example a run with ``--models enet gat gat_rewired gat_er gat_empty ...``. Every neural
model in the bundles is explained; ElasticNet corrections ("enet+") and MLPs are skipped.

Explanation rows: ``--n-rows`` of the bundle's validation rows (whole held-out cohorts inside
the training studies; never benchmark or test rows). Per (seed, model):

1. Graph reliance: mean |age(graph) - age(no edges)| in years, the same fitted weights with the
   edge list emptied. It is 0 for the no-edge arm by construction, and says how much a fitted
   model's predictions use message passing at all.
2. GNNExplainer (Ying et al., 2019) with one soft mask over the edges of the shared CpG graph,
   learned on all explanation rows together (a global mask; PyG's ``GNNExplainer`` learns one
   mask per input graph). The mask is applied with PyG's ``set_masks``. Objective: MSE between
   the masked and unmasked model output (standardized target scale) + ``EDGE_SIZE`` * mean mask
   + ``EDGE_ENT`` * mean mask entropy (PyG's default coefficients with ``edge_reduction='mean'``;
   with 'sum' the size term outweighs the MSE on graphs with ~10^4 edges). Fidelity: mean |age
   change| in years when only the top ``KEEP`` share of edges by mask is kept, against keeping a
   random share of the same size (``fid_random``, 20 draws). A mask that finds the edges the model
   uses has fid_top < fid_random.
3. Integrated gradients per CpG, as in ``explain.py`` (64 steps, baseline 0 = training mean).
   Summaries: top-100 CpG overlap (Jaccard) of each control with its real-graph model, and
   Spearman correlation with |ElasticNet coefficient| of the same bundle.

Status: descriptive and exploratory. protocol_p1.md fixes no reading rule for explanations; no
test is run, and no explanation result is evidence of a graph effect on accuracy.

Outputs (new folder; refuses to overwrite): results/explain_zr<tag>/ with reliance_zr.csv,
gnnexplainer_zr.csv, cpg_ig_zr.csv.gz, edge_masks_zr.csv.gz (real-graph models only),
ig_overlap_zr.csv and manifest_zr.json.

Run from the repo root (``CS224W_DATA`` set)::

    python -B src/explain_p9_zr.py --run gnn_final_lk_p9 --out-tag _p9
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from argparse import Namespace

import numpy as np
import pandas as pd
import torch
from scipy import stats
from torch_geometric.explain.algorithm.utils import clear_masks, set_masks

from analyze_controls import CONTROL_OF
from config import RESULTS_DIR, default_device
from data import horvath_inverse
from explain import integrated_gradients
from train_gnn import build_model, load_bundle, parse_model

EDGE_SIZE, EDGE_ENT = 0.005, 1.0      # PyG GNNExplainer defaults
# PyG's defaults (100 epochs, lr 0.01) left the mask at 0.5. Chosen on validation rows of the
# seed-0 GAT smoke bundle (mask fitted on 64 rows, scored on 128 others; lowest fid_top among
# 100/300 epochs x lr 0.01 and 100/300/1000 epochs x lr 0.1): log/2026-11-29_zr_p9_start.md.
EPOCHS, LR = 1000, 0.1
KEEP = 0.10                           # share of edges kept in the fidelity check
N_RANDOM = 20                         # random edge subsets for the fidelity reference
TOP_CPGS = 100
# Layers PyG's explain hook can mask. RGCNConv propagates once per relation on a subset of the
# edges, so a mask over all edges does not line up with its messages; RGCN gets reliance and IG
# only. For GAT the mask scales messages after the attention softmax, so a mask of 0 is not the
# same as removing the edge (the fidelity check below removes edges for real).
MASKABLE = {"gcn", "sage", "gin", "graphconv", "gat"}


def fresh_graph(model) -> None:
    """Forget every cached edge list, so the next forward pass uses the graph it is given.

    Training gives each model one fixed graph, so the caches are safe there. Here one model sees
    several graphs, and both caches can return a stale graph:
    - ``GNNClock._disjoint`` keys its cache on (batch size, data_ptr, edge count). Edge subsets of
      the same size often reuse a freed tensor's address, so a new subset can hit the old entry.
    - ``GCNConv(cached=True)`` keeps its first normalized graph and ignores later edge lists.
    """
    model._batched = {}
    for m in model.modules():
        if hasattr(m, "_cached_edge_index"):
            m._cached_edge_index = None
        if hasattr(m, "_cached_adj_t"):
            m._cached_adj_t = None


def years(model, A, graph, y_mean: float, y_sd: float, batch: int = 128) -> np.ndarray:
    """Predicted age in years (the same transform as ``train_gnn.fit_nn``)."""
    model.eval()
    fresh_graph(model)                                 # ``graph`` may differ from the last call's
    with torch.no_grad():
        z = torch.cat([model(A[i:i + batch], *graph) for i in range(0, len(A), batch)]).cpu().numpy()
    return horvath_inverse(y_mean + z * y_sd)


def drop_edges(graph: tuple, keep: torch.Tensor) -> tuple:
    """The graph with only the edges where ``keep`` is True (edge types follow)."""
    e, t = graph
    return e[:, keep], None if t is None else t[keep]


def graph_reliance(model, A, graph, y_mean, y_sd) -> float:
    """Mean |age(graph) - age(no edges)| in years."""
    full = years(model, A, graph, y_mean, y_sd)
    none = years(model, A, drop_edges(graph, torch.zeros(graph[0].shape[1], dtype=torch.bool)), y_mean, y_sd)
    return float(np.abs(full - none).mean())


def disjoint_pass(self, conv, h, edge_index, edge_type):
    """``GNNClock._message_pass`` without the static-graph shortcut: always B disjoint copies.

    SAGE and GIN normally take x of shape [B, N, H] with the shared [2, E] edge list; their
    messages are then [B, E, H], and PyG's explain hook (which scales messages by an [E'] mask
    along the first axis) cannot apply a mask to them. The disjoint form gives the same output.
    """
    B, N, H = h.shape
    ei, et = self._disjoint(edge_index, edge_type, B, N)
    out = conv(h.reshape(B * N, H), ei) if et is None else conv(h.reshape(B * N, H), ei, et)
    return out.reshape(B, N, -1)


def edge_mask(model, A, graph, epochs: int = EPOCHS, lr: float = LR, seed: int = 0) -> torch.Tensor:
    """One GNNExplainer-style soft edge mask (sigmoid values, [E]) shared by all rows of ``A``."""
    e, t = graph
    B, N, E = len(A), model.num_nodes, e.shape[1]
    torch.manual_seed(seed)
    logits = torch.nn.Parameter(torch.randn(E, device=A.device) * 0.1)   # PyG's init scale for edges
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    fresh_graph(model)
    with torch.no_grad():
        target = model(A, e, t)
    fresh_graph(model)                                 # GCN: the disjoint copies need their own cache
    model._message_pass = disjoint_pass.__get__(model)   # instance override, removed below
    ei, _ = model._disjoint(e, t, B, N)          # the batched edge list the layers see
    opt = torch.optim.Adam([logits], lr=lr)
    try:
        for _ in range(epochs):
            opt.zero_grad()
            set_masks(model, logits.repeat(B), ei, apply_sigmoid=True)
            out = model(A, e, t)
            m = logits.sigmoid()
            ent = -m * torch.log(m + 1e-15) - (1 - m) * torch.log(1 - m + 1e-15)
            loss = torch.mean((out - target) ** 2) + EDGE_SIZE * m.mean() + EDGE_ENT * ent.mean()
            loss.backward()
            opt.step()
    finally:
        clear_masks(model)
        del model._message_pass                    # back to the class method
        fresh_graph(model)
        for p in model.parameters():
            p.requires_grad_(True)
    return logits.detach().sigmoid()


def fidelity(model, A, graph, mask: torch.Tensor, y_mean, y_sd, seed: int = 0) -> dict:
    """Age change (years) when keeping the top-KEEP edges by mask vs a random KEEP share."""
    E = graph[0].shape[1]
    k = max(1, int(round(KEEP * E)))
    full = years(model, A, graph, y_mean, y_sd)
    top = torch.zeros(E, dtype=torch.bool, device=mask.device)
    top[torch.argsort(mask, descending=True)[:k]] = True
    fid_top = float(np.abs(years(model, A, drop_edges(graph, top), y_mean, y_sd) - full).mean())
    g = torch.Generator().manual_seed(seed)
    rand = []
    for _ in range(N_RANDOM):
        keep = torch.zeros(E, dtype=torch.bool)
        keep[torch.randperm(E, generator=g)[:k]] = True
        rand.append(np.abs(years(model, A, drop_edges(graph, keep.to(mask.device)), y_mean, y_sd) - full).mean())
    return {"n_edges": E, "kept": k, "fid_top": fid_top, "fid_random": float(np.mean(rand)),
            "fid_random_sd": float(np.std(rand, ddof=1)), "mask_mean": float(mask.mean()),
            "mask_frac_gt_half": float((mask > 0.5).float().mean())}


def explain_bundle(b: dict, A_all: torch.Tensor, n_rows: int, steps: int, seed: int) -> dict[str, list]:
    """All P9 explanations of one bundle; ``A_all`` = design rows of the bundle's validation rows."""
    out = {"reliance": [], "gnnexplainer": [], "ig": [], "masks": []}
    n = len(b["cpgs"])
    rows = torch.randperm(len(A_all), generator=torch.Generator().manual_seed(seed))[:n_rows]
    A = A_all[rows.to(A_all.device)]
    for name, m in b["models"].items():
        if "state_dict" not in m:
            continue
        residual, arch, gkind = parse_model(name)
        if residual or arch in ("mlp", "pna"):
            continue
        args = Namespace(**{**b["args"], **m["settings"]})
        model = build_model(arch, n, 0, args, None, b["graphs"], gkind, None)
        model.load_state_dict(m["state_dict"])
        model.to(A.device)
        e, t = b["graphs"][gkind]
        graph = (e.to(A.device), None if t is None else t.to(A.device))
        base = {"seed": seed, "model": name, "arch": arch, "graph": gkind}
        t0 = time.time()
        out["reliance"].append({**base, "reliance_years": graph_reliance(model, A, graph, b["y_mean"], b["y_sd"])})
        if arch not in MASKABLE:
            out["gnnexplainer"].append({**base, "error": f"{arch}: PyG's edge-mask hook does not apply"})
        elif graph[0].shape[1] > 0:
            mask = edge_mask(model, A, graph, seed=seed)
            out["gnnexplainer"].append({**base, **fidelity(model, A, graph, mask, b["y_mean"], b["y_sd"], seed)})
            if gkind not in CONTROL_OF:                   # keep the real graphs' masks only
                ec = graph[0].cpu().numpy()
                out["masks"].append(pd.DataFrame({"seed": seed, "model": name, "src": np.asarray(b["cpgs"])[ec[0]],
                                                  "dst": np.asarray(b["cpgs"])[ec[1]], "mask": mask.cpu().numpy()}))
        fresh_graph(model)
        ig = integrated_gradients(model, A, graph, steps=steps).numpy()
        out["ig"].append(pd.DataFrame({"seed": seed, "model": name, "cpg": b["cpgs"], "ig": ig}))
        print(f"  s{seed} {name:22s} reliance {out['reliance'][-1]['reliance_years']:.3f} y "
              f"({time.time() - t0:.0f}s)", flush=True)
    return out


def ig_overlap(ig: pd.DataFrame, enet: pd.DataFrame) -> pd.DataFrame:
    """Per seed: top-CpG Jaccard of each control with its real-graph model, and Spearman with |ENet coef|."""
    rows = []
    for seed, g in ig.groupby("seed"):
        tops = {m: set(x.nlargest(TOP_CPGS, "ig").cpg) for m, x in g.groupby("model")}
        coef = enet[enet.seed == seed].set_index("cpg").abs_coef
        for m, x in g.groupby("model"):
            _, arch, gkind = parse_model(m)
            real = next((r for r in tops if parse_model(r)[1] == arch and parse_model(r)[2] == CONTROL_OF.get(gkind)),
                        None)
            rho = stats.spearmanr(x.ig, coef.reindex(x.cpg).to_numpy()).statistic
            rows.append({"seed": seed, "model": m, "real_model": real, "spearman_abs_enet": float(rho),
                         f"jaccard_top{TOP_CPGS}_vs_real": (len(tops[m] & tops[real]) / len(tops[m] | tops[real])
                                                            if real else np.nan)})
    return pd.DataFrame(rows)


def main() -> None:
    """Explain every bundle of ``--run`` and write the tables to a new folder."""
    from baseline_elasticnet import prepare_design
    from build_bench_matrix import gather_columns
    from build_common_cpgs import load_common_matrix

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="a results/gnn_final<tag>/ folder with models_s*.pt")
    ap.add_argument("--out-tag", required=True, help="writes results/explain_zr<tag>/")
    ap.add_argument("--seeds", nargs="+", type=int, default=None, help="default: every saved seed")
    ap.add_argument("--n-rows", type=int, default=256, help="validation rows explained per seed")
    ap.add_argument("--ig-steps", type=int, default=64)
    ap.add_argument("--device", default=default_device())
    args = ap.parse_args()
    out_dir = RESULTS_DIR / f"explain_zr{args.out_tag}"
    if out_dir.exists():
        raise SystemExit(f"{out_dir} exists; pick a new --out-tag")
    paths = sorted((RESULTS_DIR / args.run).glob("models_s*.pt"))
    if args.seeds is not None:
        paths = [p for p in paths if int(p.stem.split("_s")[-1]) in args.seeds]
    if not paths:
        raise SystemExit(f"no saved models in results/{args.run}")

    X, all_cpgs, _ = load_common_matrix(mmap=True)
    col_of = {c: j for j, c in enumerate(all_cpgs)}
    parts = {"reliance": [], "gnnexplainer": [], "ig": [], "masks": []}
    enet = []
    t0 = time.time()
    for path in paths:
        b = load_bundle(path)                    # weights_only=True
        seed = int(path.stem.split("_s")[-1])
        cols = np.array([col_of[c] for c in b["cpgs"]])
        raw = gather_columns(X, cols)[b["val_rows"]]
        A = prepare_design(raw, np.arange(len(raw)), np.arange(len(cols)), b["fill"], b["center"], b["scale"])[0]
        A = torch.as_tensor(A, dtype=torch.float32, device=args.device)
        for k, v in explain_bundle(b, A, args.n_rows, args.ig_steps, seed).items():
            parts[k] += v
        enet.append(pd.DataFrame({"seed": seed, "cpg": b["cpgs"],
                                  "abs_coef": np.abs(np.asarray(b["models"]["enet"]["coef"]))}))
    out_dir.mkdir(parents=True)
    ig = pd.concat(parts["ig"], ignore_index=True)
    pd.DataFrame(parts["reliance"]).to_csv(out_dir / "reliance_zr.csv", index=False)
    pd.DataFrame(parts["gnnexplainer"]).to_csv(out_dir / "gnnexplainer_zr.csv", index=False)
    ig.to_csv(out_dir / "cpg_ig_zr.csv.gz", index=False)
    if parts["masks"]:
        pd.concat(parts["masks"], ignore_index=True).to_csv(out_dir / "edge_masks_zr.csv.gz", index=False)
    ig_overlap(ig, pd.concat(enet, ignore_index=True)).to_csv(out_dir / "ig_overlap_zr.csv", index=False)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    (out_dir / "manifest_zr.json").write_text(json.dumps({
        "script": "src/explain_p9_zr.py", "commit": commit, "run": args.run, "seeds": [int(p.stem[8:]) for p in paths],
        "rows": "validation rows of each bundle (val_rows)", "n_rows": args.n_rows, "ig_steps": args.ig_steps,
        "gnnexplainer": {"edge_size": EDGE_SIZE, "edge_ent": EDGE_ENT, "edge_reduction": "mean", "epochs": EPOCHS,
                         "lr": LR, "keep": KEEP, "n_random": N_RANDOM, "mask": "one mask shared by all rows"},
        "status": "descriptive, exploratory; no reading rule", "device": args.device,
        "runtime_min": round((time.time() - t0) / 60, 1)}, indent=2))
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
