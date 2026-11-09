#!/usr/bin/env python3
"""Annotation-only STRING inventory on the15 completed E8 panels; no methylation or fits."""
from __future__ import annotations

import ast
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from torch_geometric.utils import to_undirected

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "src"))
from config import EXTERNAL_DIR, PROCESSED_DIR, RESULTS_DIR

E8_RUN = RESULTS_DIR / "graph_interaction_context_ac_codex_e8_20261108"
E8_AUDIT = REPO / "reports/analysis/ac_graph_interaction_20261108/full_audit/audit.json"
E8_AUDIT_SHA = "1e02710b4121c8abfd5afa8458630bb1166111ed5b64bf98942f41e50cd4cbdd"
REWIRE_SHA = "b1f23e06d2d02440349bb1b9fce0576f4e902b1258268f04a55515eee06657ac"
ARRAY_NAMES = ("screen_cpgs", "support_positions", "outside_positions", "edges_real")


def sha(path):
    """Fingerprint one explicitly named source, annotation or completed-run archive."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array_sha(value):
    """Fingerprint numeric or Unicode shape, dtype and exact contiguous bytes."""
    value = np.ascontiguousarray(value)
    digest = hashlib.sha256(json.dumps([list(value.shape), value.dtype.str], separators=(",", ":")).encode())
    digest.update(value.tobytes())
    return digest.hexdigest()


def source_function(path, name, namespace):
    """Load exactly one existing first-party function without importing training modules."""
    text = Path(path).read_text()
    function = next(node for node in ast.parse(text).body if isinstance(node, ast.FunctionDef) and node.name == name)
    module = ast.Module(body=[function], type_ignores=[])
    exec(compile(module, str(path), "exec"), namespace)
    return namespace[name], hashlib.sha256(ast.get_source_segment(text, function).encode()).hexdigest()


def check_graph(edges, n_total, support):
    """Verify simple outside-to-support edges and return exact source/target degrees."""
    if edges.dtype != np.int64 or edges.ndim != 2 or edges.shape[1] != 2:
        raise ValueError("invalid edge dtype or shape")
    if len(edges) != len(set(map(tuple, edges.tolist()))):
        raise ValueError("duplicate edge")
    if len(edges) and (edges.min() < 0 or edges.max() >= n_total or np.isin(edges[:, 0], support).any() or not np.isin(edges[:, 1], support).all()):
        raise ValueError("invalid bipartite endpoint")
    return np.bincount(edges[:, 0], minlength=n_total), np.bincount(edges[:, 1], minlength=n_total)


def main():
    """Read cached annotations and four approved arrays per unit, then write small evidence."""
    output_files = [HERE / name for name in ("units.csv", "manifest.json")]
    if any(path.exists() for path in output_files):
        raise SystemExit("refusing existing inventory outputs")
    graph_source, rewire_source = REPO / "src/gene_graph.py", REPO / "src/bipartite_gates_ac.py"
    if sha(E8_AUDIT) != E8_AUDIT_SHA or sha(rewire_source) != REWIRE_SHA:
        raise ValueError("completed E8 audit or inherited rewire source drift")
    annotations = {"cpg_gene_map": PROCESSED_DIR / "cpg_gene_map.parquet", "string_gene_edges": PROCESSED_DIR / "string_gene_edges.parquet"}
    provenance = [EXTERNAL_DIR / family / "manifest.json" for family in ("string", "infinium")]
    for path in [*annotations.values(), *provenance]:
        if not path.is_file():
            raise ValueError(f"missing existing annotation input: {path}")
    units, inputs = [], {}
    for seed in range(3):
        for fold in range(5):
            path = E8_RUN / f"artifacts/unit_s{seed}_f{fold}.npz"
            inputs[str(path)] = sha(path)
            with np.load(path, allow_pickle=False) as archive:
                arrays = {name: archive[name].copy() for name in ARRAY_NAMES}
            if len(arrays["screen_cpgs"]) != 2000:
                raise ValueError("unexpected historical panel width")
            units.append((seed, fold, arrays))
    for path in [*annotations.values(), *provenance, E8_AUDIT]:
        inputs[str(path)] = sha(path)
    all_names = sorted({str(name) for _, _, arrays in units for name in arrays["screen_cpgs"]})
    annotation = pd.read_parquet(annotations["cpg_gene_map"], filters=[("cpg", "in", all_names)])
    string_edges = pd.read_parquet(annotations["string_gene_edges"], filters=[("score", ">=", 700)])

    def cached_annotation():
        """Return the read-only annotation subset without rebuilding a shared cache."""
        return annotation

    def cached_string(min_score):
        """Return only cached STRING rows at the function's specified threshold."""
        return string_edges[string_edges.score >= min_score]

    knowledge, graph_function_sha = source_function(graph_source, "knowledge_graph", {
        "np": np, "torch": torch, "defaultdict": defaultdict, "to_undirected": to_undirected,
        "cpg_gene_map": cached_annotation, "string_gene_edges": cached_string})
    rewire, rewire_function_sha = source_function(rewire_source, "rewire_bipartite_outside", {"np": np})
    records = []
    for seed, fold, arrays in units:
        names, support, outside, historical = (arrays[name] for name in ARRAY_NAMES)
        n_total = len(names)
        full, stats = knowledge(names.tolist(), min_score=700, max_degree=10, kinds=("string",))
        full = full.detach().cpu().numpy().astype(np.int64)
        keep = ~np.isin(full[0], support) & np.isin(full[1], support)
        edges = np.unique(full[:, keep].T, axis=0)
        source_degree, target_degree = check_graph(edges, n_total, support)
        real_set, old_set = set(map(tuple, edges.tolist())), set(map(tuple, historical.tolist()))
        used = np.flatnonzero(source_degree)
        ann = annotation.reindex(names)
        gene_sets = [set(g.split(";")) - {""} if isinstance(g, str) else set() for g in ann.genes]
        row = {"seed": seed, "fold": fold, "n_panel": n_total, "n_S": len(support), "n_O": len(outside),
               "annotated_frac": stats["annotated_frac"], "n_genes": stats["n_genes"], "full_undirected_edges": full.shape[1] // 2,
               "outside_to_S_edges": len(edges), "active_anchors": int((target_degree[support] > 0).sum()),
               "isolated_anchors": int((target_degree[support] == 0).sum()), "unique_outside_sources": len(used),
               "max_source_degree": int(source_degree.max()), "max_target_degree": int(target_degree.max()),
               "overlap_raw_E8_edges": len(real_set & old_set), "raw_E8_edge_count": len(old_set),
               "fraction_STRING_edges_in_raw_E8": len(real_set & old_set) / len(edges) if len(edges) else None,
               "cross_chromosome_edges": sum(ann.chrom.iloc[i] != ann.chrom.iloc[j] for i, j in edges),
               "disjoint_gene_assignment_edges": sum(not (gene_sets[i] & gene_sets[j]) for i, j in edges),
               "additive_A_width": len(support) + len(used) + 1, "one_product_per_edge_width": len(edges),
               "joint_A_plus_products_width": len(support) + len(used) + 1 + len(edges),
               "screen_cpgs_sha256": array_sha(names), "support_sha256": array_sha(support), "edges_sha256": array_sha(edges),
               "source_degree_sha256": array_sha(source_degree), "target_degree_sha256": array_sha(target_degree)}
        rewired_sets = []
        for index, base in enumerate((70000, 80000)):
            result, info = rewire(edges, n_total, support, seed=base + 1000 * seed + fold, swaps_per_edge=10)
            src, dst = check_graph(result, n_total, support)
            result_set = set(map(tuple, result.tolist()))
            preserve = np.array_equal(src, source_degree) and np.array_equal(dst, target_degree)
            feasible = len(edges) >= 2 and info["swaps_accepted"] >= 1 and result_set != real_set and preserve
            row.update({f"rew{index}_seed": base + 1000 * seed + fold, f"rew{index}_attempted_swaps": info["swaps_tried"],
                        f"rew{index}_accepted_swaps": info["swaps_accepted"], f"rew{index}_degrees_preserved": bool(preserve),
                        f"rew{index}_simple_distinct_from_real": bool(feasible), f"rew{index}_edges_sha256": array_sha(result),
                        f"rew{index}_real_overlap_fraction": len(result_set & real_set) / len(edges) if len(edges) else None})
            rewired_sets.append(result_set)
        row["rewires_mutually_distinct"] = rewired_sets[0] != rewired_sets[1]
        row["rewire_pair_overlap_fraction"] = len(rewired_sets[0] & rewired_sets[1]) / len(edges) if len(edges) else None
        row["both_fixed_rewires_feasible"] = all(row[f"rew{i}_simple_distinct_from_real"] for i in range(2)) and row["rewires_mutually_distinct"]
        records.append(row)
    if any(sha(path) != expected for path, expected in inputs.items()):
        raise ValueError("annotation or completed artifact drift during inventory")
    table = pd.DataFrame(records)
    table.to_csv(HERE / "units.csv", index=False)
    sources = {str(path): sha(path) for path in (Path(__file__), graph_source, rewire_source, REPO / "src/config.py")}
    manifest = {"created_at": datetime.now(timezone.utc).isoformat(), "scope": "annotation-only feasibility; no methylation values, ages, predictions or model fits loaded",
                "input_sha256": inputs, "source_sha256": sources, "allowed_npz_arrays": list(ARRAY_NAMES),
                "exact_existing_functions": {"knowledge_graph": graph_function_sha, "rewire_bipartite_outside": rewire_function_sha},
                "method": "Exact existing knowledge_graph(kinds=('string',), min_score=700, max_degree=10) on each full 2000-CpG screen; top10 chosen per node before undirected union, then outside-S to S extraction. Cached annotations supplied directly so no cache can be rebuilt. Existing bipartite rewire function,10E attempts, seeds70000/80000+1000*seed+fold; no retries or redraws.",
                "qualification": "STRING associations are not cell-specific regulatory edges. Low edge overlap does not establish low methylation correlation or complementary age information. Top10 before symmetrization does not bound final degree at10.",
                "license": {"STRING": "CC BY4.0; https://version-12.string-db.org/cgi/access", "CpG_annotation": "Existing project Zhou/GENCODE annotation; explicit redistribution license not verified from cached source manifest or upstream repository. This inventory only reads the existing internal cache."},
                "units": len(records), "both_fixed_rewires_feasible_units": int(table.both_fixed_rewires_feasible.sum()),
                "max_additive_A_width": int(table.additive_A_width.max()), "max_one_product_per_edge_width": int(table.one_product_per_edge_width.max()),
                "max_joint_A_plus_products_width": int(table.joint_A_plus_products_width.max()),
                "output_sha256": {"units.csv": sha(HERE / "units.csv")}, "environment": {"python": sys.version, "numpy": np.__version__, "pandas": pd.__version__, "torch": torch.__version__}}
    (HERE / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: manifest[key] for key in ("units", "both_fixed_rewires_feasible_units", "max_additive_A_width", "max_one_product_per_edge_width", "max_joint_A_plus_products_width")}, indent=2))


if __name__ == "__main__":
    main()
