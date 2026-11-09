"""E12 cached STRING graphs, separate products and fixed convex correction paths.

The CLI runs generated checks only. Production readers require exact existing
annotation/inventory pins and never build or download a cache.
"""
from __future__ import annotations

import argparse
import ast
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.utils import to_undirected
from threadpoolctl import threadpool_limits

import graph_interaction_context_ac as e8
import composition_ridge_ac as solver
from config import EXTERNAL_DIR, PROCESSED_DIR

ROOT = Path(__file__).resolve().parents[1]
PLAN_RELATIVE = "reports/analysis/ac_string_products_20261108/PLAN.md"
PLAN_SHA = "1a7053695a9dd781c6346dc083edaf9ea029ac805943b2472b55976657846a15"
INVENTORY_RELATIVE = "reports/analysis/ac_string_feasibility_20261108"
MANIFEST_SHA = "f3e7673ab39a6b0448116df1d1a268bc884e1457a82aeb1ffd8745305078b0dd"
TABLE_SHA = "6939f2afd4492abc2f68b2d168366fd80ddc8b52b6b44102a853d30950a971e5"
SOURCE_PINS = {
    "gene_graph.py": "7cc026e4ccab77cae5fd6d32bdce07a67178c05dcb6746c9f5578772793676d7",
    "bipartite_gates_ac.py": "b1f23e06d2d02440349bb1b9fce0576f4e902b1258268f04a55515eee06657ac",
    "config.py": "23ecb2aa9c1d57dcdb917de11f7dc55c6a81b87b39680cb24ebf948d0ff64bf7",
    "composition_ridge_ac.py": "e42b7c6e4f01c961c5d7336162dbeef8afaf30655e1e7452f1313289f345c189",
    "graph_interaction_context_ac.py": "cf9eaad931e25f32af504ed635d85db664d0d6602cd9120f14de3e3dd1c86849",
}
FUNCTION_PINS = {
    "knowledge_graph": "261c71359ff25ab3b2eb61bd1a2b7106a9b158f116545bcab9fa34354595fa68",
    "rewire_bipartite_outside": "1b7aafa9650432115be6d726c18d326929a7c256e59c7445124c23f5d42fa3f4",
}
INPUT_PINS = {
    "cpg_gene_map.parquet": "a00d1a8af1545f26ed413f69951a27f7175e97a8a322b6d92f52f149b8206a2c",
    "string_gene_edges.parquet": "67d7b315667877c7fcd3a16e401018e11ab2d668051b1ac51548a64056292fbe",
    "string/manifest.json": "147f1a71e1bf9fd5570d7a4286019de30377a2a079c17cbea9f0ae910dc0c53b",
    "infinium/manifest.json": "b0638135a19598450627e15ddb6b65cd938a9b635bd3ddc1f1f9bd166b27b332",
}
BLOCK_KINDS = ("additive", "real", "rew0", "rew1", "endpoint_squares", "within_s")
EXTENSION_KINDS = BLOCK_KINDS[1:]
PAIR_KINDS = ("real", "rew0", "rew1", "within_s")
ROLES = ("fit", "val", "score")
REWIRE_SEED_BASES = (70000, 80000)
WITHIN_SEED_BASE = 99000
RIDGE_GRID = e8.RIDGE_GRID


def pinned_paths():
    """Resolve every pre-fit source/input pin without opening project data."""
    result = {"src/" + name: (ROOT / "src" / name, value) for name, value in SOURCE_PINS.items()}
    result.update({name: ((PROCESSED_DIR if name.endswith(".parquet") else EXTERNAL_DIR) / name, value)
                   for name, value in INPUT_PINS.items()})
    result.update({PLAN_RELATIVE: (ROOT / PLAN_RELATIVE, PLAN_SHA),
                   INVENTORY_RELATIVE + "/manifest.json": (ROOT / INVENTORY_RELATIVE / "manifest.json", MANIFEST_SHA),
                   INVENTORY_RELATIVE + "/units.csv": (ROOT / INVENTORY_RELATIVE / "units.csv", TABLE_SHA),
                   INVENTORY_RELATIVE + "/inventory.py": (ROOT / INVENTORY_RELATIVE / "inventory.py",
                        "d8982f5fd9ab9a9da5cd85ac07ac8c8b7c68c0c62e674232774f844f999ed410")})
    return result


def check_pins():
    """Refuse missing or changed cached inputs, sources and prior inventory files."""
    actual = {}
    for name, (path, expected) in pinned_paths().items():
        if not path.is_file() or e8.sha256(path) != expected:
            raise ValueError("frozen E12 input/source missing or changed: " + name)
        actual[name] = expected
    return actual


def extract_function(path, name, namespace):
    """Compile one exactly pinned first-party function with injected dependencies."""
    text = Path(path).read_text()
    nodes = [node for node in ast.parse(text).body if isinstance(node, ast.FunctionDef) and node.name == name]
    if len(nodes) != 1 or hashlib.sha256(ast.get_source_segment(text, nodes[0]).encode()).hexdigest() != FUNCTION_PINS[name]:
        raise ValueError("frozen function segment changed: " + name)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace[name]


def table_hash(frame):
    """Detect in-process mutation of the loaded cached STRING table."""
    return e8.mapping_hash({"columns": list(map(str, frame.columns)),
                            "rows": e8.array_hash(pd.util.hash_pandas_object(frame, index=True).to_numpy())})


def load_annotation_inputs():
    """Verify fixed caches before fits; load STRING and inventory without rebuilding."""
    hashes = check_pins()
    manifest = json.loads((ROOT / INVENTORY_RELATIVE / "manifest.json").read_text())
    table = pd.read_csv(ROOT / INVENTORY_RELATIVE / "units.csv")
    if (len(table) != 15 or table.duplicated(["seed", "fold"]).any()
            or set(zip(table.seed, table.fold)) != {(s, f) for s in range(3) for f in range(5)}
            or not (table.n_panel == 2000).all() or manifest["output_sha256"]["units.csv"] != TABLE_SHA
            or manifest["exact_existing_functions"] != FUNCTION_PINS):
        raise ValueError("fixed inventory coverage or function identities changed")
    edges = pd.read_parquet(PROCESSED_DIR / "string_gene_edges.parquet", filters=[("score", ">=", 700)])
    if (not edges.columns.is_unique or not {"gene_a", "gene_b", "score"} <= set(edges.columns)
            or edges[["gene_a", "gene_b", "score"]].isna().any().any()
            or not np.isfinite(edges.score.to_numpy(dtype=np.float64)).all() or not (edges.score >= 700).all()):
        raise ValueError("invalid cached STRING table")
    provenance = {"input_sha256": hashes, "input_paths": {name: str(path) for name, (path, _) in pinned_paths().items()},
                  "function_sha256": dict(FUNCTION_PINS), "inventory_manifest_sha256": MANIFEST_SHA,
                  "inventory_units_sha256": TABLE_SHA, "plan_sha256": PLAN_SHA, "cached_only": True}
    inputs = {"inventory": {(int(row.seed), int(row.fold)): row._asdict() for row in table.itertuples(index=False)},
              "string_edges": edges, "string_table_sha256": table_hash(edges), "input_sha256": hashes,
              "provenance": provenance}
    verify_annotation_inputs(inputs)
    return inputs


def verify_annotation_inputs(inputs):
    """Recheck frozen files and the in-memory cached table after execution."""
    actual = check_pins()
    if actual != inputs["input_sha256"] or table_hash(inputs["string_edges"]) != inputs["string_table_sha256"]:
        raise ValueError("annotation inputs changed during execution")
    return actual


def read_annotation_rows(names):
    """Read only existing cache rows for the supplied complete screened panel."""
    frame = pd.read_parquet(PROCESSED_DIR / "cpg_gene_map.parquet", filters=[("cpg", "in", list(map(str, names)))])
    if not frame.index.is_unique or not frame.columns.is_unique or not {"genes", "chrom", "pos"} <= set(frame.columns):
        raise ValueError("invalid cached CpG annotation schema")
    return frame


def graph_functions(annotation, string_edges):
    """Inject cached data so the original cache-building readers cannot execute."""
    def cached_annotation():
        """Return only the already read annotation rows."""
        return annotation

    def cached_string(min_score):
        """Filter the already read STRING cache without opening another input."""
        return string_edges[string_edges.score >= min_score]

    knowledge = extract_function(ROOT / "src/gene_graph.py", "knowledge_graph", {
        "np": np, "torch": torch, "defaultdict": defaultdict, "to_undirected": to_undirected,
        "cpg_gene_map": cached_annotation, "string_gene_edges": cached_string})
    rewire = extract_function(ROOT / "src/bipartite_gates_ac.py", "rewire_bipartite_outside", {"np": np})
    return knowledge, rewire


def within_pairs(support, edge_count, seed, fold):
    """Sample the fixed number of unique unordered S pairs without redraws."""
    support = np.asarray(support, dtype=np.int64)
    if support.ndim != 1 or not len(support) or (np.diff(support) <= 0).any():
        raise ValueError("support must retain strictly increasing inherited panel positions")
    left, right = np.triu_indices(len(support), k=1)
    if edge_count < 1 or edge_count > len(left):
        raise ValueError("fixed within-S pair budget is infeasible")
    selected = np.sort(np.random.default_rng(WITHIN_SEED_BASE + 1000 * int(seed) + int(fold)).choice(len(left), size=edge_count, replace=False))
    return np.column_stack((support[left[selected]], support[right[selected]])).astype(np.int64), selected.astype(np.int64)


def annotation_arrays(annotation, names, pair_blocks):
    """Record gene sets, multiple assignments and chromosome metadata for every pair."""
    aligned = annotation.reindex(names)
    gene_sets = [set(value.split(";")) - {""} if isinstance(value, str) else set() for value in aligned.genes]
    gene_names = np.asarray([";".join(sorted(values)) for values in gene_sets], dtype=str)
    chromosomes = np.asarray(["" if pd.isna(value) else str(value) for value in aligned.chrom], dtype=str)
    multi = np.asarray([len(values) > 1 for values in gene_sets], dtype=np.uint8)
    arrays = {"annotation_genes": gene_names, "annotation_chromosomes": chromosomes,
              "annotation_multi_gene": multi, "annotation_gene_count": np.asarray(list(map(len, gene_sets)), dtype=np.int64)}
    summaries = {}
    for kind, pairs in pair_blocks.items():
        shared = np.asarray([";".join(sorted(gene_sets[a] & gene_sets[b])) for a, b in pairs], dtype=str)
        defined = (chromosomes[pairs[:, 0]] != "") & (chromosomes[pairs[:, 1]] != "")
        cross = defined & (chromosomes[pairs[:, 0]] != chromosomes[pairs[:, 1]])
        arrays.update({kind + "__shared_genes": shared, kind + "__chromosome_defined": defined.astype(np.uint8),
                       kind + "__cross_chromosome": cross.astype(np.uint8),
                       kind + "__source_multi_gene": multi[pairs[:, 0]], kind + "__target_multi_gene": multi[pairs[:, 1]]})
        summaries[kind] = {"pairs_with_shared_gene": int(np.count_nonzero(shared != "")),
                           "pairs_with_multigene_endpoint": int(np.count_nonzero(multi[pairs[:, 0]] | multi[pairs[:, 1]])),
                           "cross_chromosome_pairs": int(cross.sum()), "undefined_chromosome_pairs": int((~defined).sum())}
    return arrays, summaries


def construct_topology(names, support, annotation, string_edges, seed, fold):
    """Construct the full STRING graph before bipartite extraction and fixed rewires."""
    names = np.asarray(names, dtype=str)
    support = np.asarray(support, dtype=np.int64)
    n_total = len(names)
    if (names.ndim != 1 or len(set(names.tolist())) != n_total or not len(support)
            or (np.diff(support) <= 0).any() or support.min() < 0 or support.max() >= n_total):
        raise ValueError("invalid inherited panel or support order")
    knowledge, rewire = graph_functions(annotation, string_edges)
    full, stats = knowledge(names.tolist(), min_score=700, max_degree=10, kinds=("string",))
    directed = full.detach().cpu().numpy().astype(np.int64)
    keep = ~np.isin(directed[0], support) & np.isin(directed[1], support)
    real = np.unique(directed[:, keep].T, axis=0)
    source_degree, target_degree = e8.validate_edges(real, n_total, support)
    if len(real) < 2:
        raise ValueError("fixed STRING graph cannot support required rewires")
    graphs, info = {"real": real}, {"real": {"rewire_seed": -1, "swaps_tried": 0, "swaps_accepted": 0}}
    for repeat, base in enumerate(REWIRE_SEED_BASES):
        kind, actual_seed = f"rew{repeat}", base + 1000 * int(seed) + int(fold)
        graphs[kind], details = rewire(real, n_total, support, seed=actual_seed, swaps_per_edge=10)
        info[kind] = {**details, "rewire_seed": actual_seed}
    real_set = set(map(tuple, real.tolist()))
    arrays, records = {}, []
    for kind, edges in graphs.items():
        src, dst = e8.validate_edges(edges, n_total, support)
        if not np.array_equal(edges, np.unique(edges, axis=0)):
            raise ValueError("edge order is not canonical")
        if not np.array_equal(src, source_degree) or not np.array_equal(dst, target_degree):
            raise ValueError("control endpoint degrees differ")
        overlap = len(real_set & set(map(tuple, edges.tolist()))) / len(real)
        if kind != "real" and (info[kind]["swaps_accepted"] < 1 or overlap == 1):
            raise ValueError("fixed rewire did not change graph; no redraw")
        arrays.update({"edges_" + kind: edges, "source_degree_" + kind: src, "target_degree_" + kind: dst})
        records.append({"seed": int(seed), "fold": int(fold), "graph_kind": kind, **info[kind],
                        "edge_count": len(edges), "distinct_pairs": len(edges), "duplicate_fraction": 0.0,
                        "source_usage_preserved": True, "target_degree_preserved": True,
                        "real_edge_overlap_frac": overlap, "isolated_anchors": int((dst[support] == 0).sum()),
                        "edges_sha256": e8.array_hash(edges), "source_degree_sha256": e8.array_hash(src),
                        "target_degree_sha256": e8.array_hash(dst)})
    overlap_controls = len(set(map(tuple, graphs['rew0'].tolist())) & set(map(tuple, graphs['rew1'].tolist()))) / len(real)
    if overlap_controls == 1:
        raise ValueError("fixed controls coincide; no redraw")
    for record in records:
        record["rew0_rew1_overlap_frac"] = overlap_controls
        record["graph_construction"] = "STRING score>=700; top10 before full-panel undirected union; outside-S to S"
    arrays["full_string_edges"] = np.unique(np.sort(directed.T, axis=1), axis=0)
    arrays["full_string_degree"] = np.bincount(directed[0], minlength=n_total).astype(np.int64)
    outside = np.flatnonzero(source_degree).astype(np.int64)
    identity = {"n_panel": n_total, "n_S": len(support), "n_O": n_total - len(support),
                "annotated_frac": stats["annotated_frac"], "n_genes": stats["n_genes"],
                "full_undirected_edges": len(arrays["full_string_edges"]), "outside_to_S_edges": len(real),
                "active_anchors": int((target_degree[support] > 0).sum()),
                "isolated_anchors": int((target_degree[support] == 0).sum()), "unique_outside_sources": len(outside),
                "max_source_degree": int(source_degree.max()), "max_target_degree": int(target_degree.max()),
                "additive_A_width": len(support) + len(outside) + 1, "one_product_per_edge_width": len(real),
                "joint_A_plus_products_width": len(support) + len(outside) + 1 + len(real),
                "screen_cpgs_sha256": e8.array_hash(names), "support_sha256": e8.array_hash(support),
                "edges_sha256": e8.array_hash(real), "source_degree_sha256": e8.array_hash(source_degree),
                "target_degree_sha256": e8.array_hash(target_degree), "rewire_pair_overlap_fraction": overlap_controls,
                "rewires_mutually_distinct": True, "both_fixed_rewires_feasible": True}
    for repeat, record in enumerate(records[1:]):
        prefix = f"rew{repeat}_"
        identity.update({prefix + "seed": record["rewire_seed"], prefix + "attempted_swaps": record["swaps_tried"],
                         prefix + "accepted_swaps": record["swaps_accepted"], prefix + "degrees_preserved": True,
                         prefix + "simple_distinct_from_real": True, prefix + "edges_sha256": record["edges_sha256"],
                         prefix + "real_overlap_fraction": record["real_edge_overlap_frac"]})
    return graphs, arrays, records, identity


def build_graphs(screen_cpgs, support, seed, fold, annotation_inputs):
    """Require exact prior inventory identities before any new correction is fitted."""
    names, support = np.asarray(screen_cpgs, dtype=str), np.asarray(support, dtype=np.int64)
    annotation = read_annotation_rows(names)
    graphs, arrays, records, identity = construct_topology(names, support, annotation, annotation_inputs["string_edges"], seed, fold)
    expected = annotation_inputs["inventory"][int(seed), int(fold)]
    for key, value in identity.items():
        if isinstance(value, float):
            if not np.isfinite(expected[key]) or not np.isclose(value, expected[key], atol=1e-15, rtol=0):
                raise ValueError("STRING inventory mismatch: " + key)
        elif value != expected[key]:
            raise ValueError("STRING inventory mismatch: " + key)
    outside = np.flatnonzero(arrays["source_degree_real"]).astype(np.int64)
    pairs, indices = within_pairs(support, len(graphs["real"]), seed, fold)
    arrays.update({"string_outside_sources": outside, "within_s_pairs": pairs,
                   "within_s_selected_pair_indices": indices})
    annotations, annotation_summary = annotation_arrays(annotation, names, {**graphs, "within_s": pairs})
    arrays.update(annotations)
    diagnostics = {**identity, "inventory_identity_verified": True, "inventory_manifest_sha256": MANIFEST_SHA,
                   "inventory_units_sha256": TABLE_SHA, "within_s_seed": WITHIN_SEED_BASE + 1000 * int(seed) + int(fold),
                   "within_s_candidate_pairs": len(support) * (len(support) - 1) // 2,
                   "within_s_pairs_sha256": e8.array_hash(pairs), "within_s_selected_pair_indices_sha256": e8.array_hash(indices),
                   "outside_sources_sha256": e8.array_hash(outside), "annotation_pair_summaries": annotation_summary,
                   "full_string_edges_sha256": e8.array_hash(arrays["full_string_edges"]),
                   "full_string_degree_sha256": e8.array_hash(arrays["full_string_degree"])}
    return {"screen_cpgs": names, "support": support.copy(), "graphs": graphs, "outside_sources": outside,
            "within_pairs": pairs, "arrays": arrays, "graph_records": records, "diagnostics": diagnostics}


def pair_correlations(fit, pairs, kind):
    """Describe fitting Pearson correlations; undefined pairs have no numeric substitute."""
    x = solver.finite_array(fit, 2, "correlation fitting inputs")
    center = x.mean(axis=0)
    constant = np.all(x == x[0], axis=0)
    center[constant] = x[0, constant]
    centered = x - center
    norms = np.linalg.norm(centered, axis=0)
    defined = (~constant[pairs[:, 0]] & ~constant[pairs[:, 1]]
               & (norms[pairs[:, 0]] > 0) & (norms[pairs[:, 1]] > 0))
    eligible = pairs[defined]
    values = np.sum(centered[:, eligible[:, 0]] * centered[:, eligible[:, 1]], axis=0) / (norms[eligible[:, 0]] * norms[eligible[:, 1]])
    if not np.isfinite(values).all() or (np.abs(values) > 1 + 1e-12).any():
        raise FloatingPointError("invalid defined Pearson correlation")
    absolute = np.abs(values)
    quantiles = np.quantile(absolute, [0, .25, .5, .75, 1], method="linear") if len(values) else [None] * 5
    record = {"pair_block": kind, "rows": "fitting only", "n_pairs": len(pairs),
              "defined_pairs": int(defined.sum()), "undefined_pairs": int((~defined).sum()),
              "mean_abs_r": float(absolute.mean()) if len(values) else None,
              **{name: None if value is None else float(value) for name, value in zip(("min_abs_r", "q25_abs_r", "median_abs_r", "q75_abs_r", "max_abs_r"), quantiles)},
              "quantile_method": "linear", "used_for_selection": False,
              "defined_sha256": e8.array_hash(defined.astype(np.uint8)), "values_sha256": e8.array_hash(values)}
    return {kind + "__corr_defined": defined.astype(np.uint8), kind + "__corr_values": values}, record


@threadpool_limits.wrap(limits=e8.BLAS_THREADS, user_api="blas")
def build_features(designs, bases, support, discovery):
    """Fit shared additive and five unscaled extension transforms on fitting rows only."""
    xs = tuple(solver.finite_array(x, 2, "prepared CpGs") for x in designs)
    bs = tuple(solver.finite_array(b, 1, "transformed backbone") for b in bases)
    support = np.asarray(support, dtype=np.int64)
    if (len(xs) != 3 or len(bs) != 3 or any(x.shape[1] != len(discovery["screen_cpgs"]) or len(x) != len(b) for x, b in zip(xs, bs))
            or not np.array_equal(support, discovery["support"])):
        raise ValueError("misaligned prepared features or support")
    used = discovery["outside_sources"]
    endpoints = np.concatenate((support, used))
    if not np.array_equal(used, np.unique(used)) or np.isin(used, support).any():
        raise ValueError("outside sources must be unique ordered panel positions")
    raw = {"additive": tuple(np.column_stack((x[:, endpoints], b)) for x, b in zip(xs, bs)),
           "endpoint_squares": tuple(x[:, endpoints] ** 2 for x in xs)}
    names = discovery["screen_cpgs"]
    arrays = {"additive__feature_positions": np.concatenate((endpoints, [-1])).astype(np.int64),
              "additive__feature_ids": np.concatenate((names[endpoints], ["__frozen_transformed_B__"])),
              "endpoint_squares__feature_positions": endpoints, "endpoint_squares__feature_ids": names[endpoints]}
    correlations = []
    for kind, pairs in {**discovery["graphs"], "within_s": discovery["within_pairs"]}.items():
        raw[kind] = tuple(x[:, pairs[:, 0]] * x[:, pairs[:, 1]] for x in xs)
        arrays[kind + "__feature_pairs"] = pairs.copy()
        corr_arrays, corr_record = pair_correlations(xs[0], pairs, kind)
        arrays.update(corr_arrays)
        correlations.append(corr_record)
    blocks, records = {}, []
    for kind in BLOCK_KINDS:
        blocks[kind], record, transform = solver.standardize(raw[kind], kind, output_scale=1.0)
        record.update({"feature_construction": "shared X_S,X_U,B" if kind == "additive" else
                       "unique endpoint squares X_S^2,X_U^2" if kind == "endpoint_squares" else "separate raw pair products; no projection",
                       "n_additive_features": len(endpoints) + 1, "n_selected_outside_sources": len(used)})
        arrays.update({kind + "__" + key: value for key, value in transform.items()})
        records.append(record)
    diagnostics = {"pair_correlations": correlations, "additive_width": len(endpoints) + 1,
                   "extension_widths": {kind: blocks[kind][0].shape[1] for kind in EXTENSION_KINDS},
                   "joint_widths": {kind: len(endpoints) + 1 + blocks[kind][0].shape[1] for kind in EXTENSION_KINDS},
                   "product_output_scale": 1.0}
    for role, x, b in zip(ROLES, xs, bs):
        diagnostics["prepared_" + role + "_sha256"] = e8.array_hash(x)
        diagnostics["backbone_" + role + "_sha256"] = e8.array_hash(b)
    return blocks, records, arrays, diagnostics


@threadpool_limits.wrap(limits=e8.BLAS_THREADS, user_api="blas")
def fit_joint_paths(blocks, residual, base_val, age_val, y_sd, off_val):
    """Fit A once and select five expansions from off, cached A and joint candidates."""
    if set(blocks) != set(BLOCK_KINDS) or not np.isfinite(y_sd) or y_sd <= 0:
        raise ValueError("invalid E12 blocks or target scale")
    residual, base_val, age_val, off_val = (solver.finite_array(value, 1, name) for value, name in (
        (residual, "fitting residual"), (base_val, "validation backbone"),
        (age_val, "validation ages"), (off_val, "cached validation ages")))
    if not (base_val.shape == age_val.shape == off_val.shape):
        raise ValueError("validation alignment differs")
    cache = {}
    width_a = blocks["additive"][0].shape[1]
    for kind in BLOCK_KINDS:
        fit, val = (blocks[kind][role] if kind == "additive" else
                    np.column_stack((blocks["additive"][role], blocks[kind][role])) for role in (0, 1))
        if fit.shape[0] != len(residual) or val.shape[0] != len(age_val) or fit.shape[1] != val.shape[1]:
            raise ValueError("misaligned primitive design")
        cache[kind] = solver.primitive_path(fit, residual, val, base_val, age_val, y_sd, off_val)
    choices, records, arrays = {}, [], {}
    for kind in BLOCK_KINDS:
        width = cache[kind]["coefficients"].shape[1]
        candidates = [("off", 0)] + [("additive", i) for i in range(1, 10)]
        if kind != "additive":
            candidates += [(kind, i) for i in range(1, 10)]
        coefficients = np.zeros((len(candidates), width), dtype=np.float64)
        predictions, nested = [], []
        for position, (primitive, index) in enumerate(candidates):
            source = cache["additive"] if primitive == "off" else cache[primitive]
            beta, row = source["coefficients"][index], dict(source["records"][index])
            coefficients[position, :len(beta)] = beta
            family = "off" if primitive == "off" else "additive" if primitive == "additive" else "joint"
            name = "off" if primitive == "off" else row["candidate"] if kind == "additive" else family + "_" + row["candidate"]
            row.update({"candidate_index": position, "candidate": name, "candidate_family": family,
                        "primitive_kind": primitive, "source_candidate_index": index,
                        "stationarity_space": "none" if primitive == "off" else family, "context_kind": kind,
                        "design_width": width, "selected_fitted_parameters": 0 if primitive == "off" else len(beta),
                        "n_additive_features": width_a, "n_extension_features": width - width_a})
            if primitive == "off":
                row["solver_mode"] = "off"
            nested.append(row)
            predictions.append(source["predictions"][index])
        predictions = np.asarray(predictions)
        actual = np.abs(predictions - age_val).mean(axis=1)
        if not np.array_equal(actual, [row["val_mae_pooled"] for row in nested]):
            raise ValueError("cached primitive validation MAE changed")
        selected = int(np.argmin(actual))
        for position, row in enumerate(nested):
            row["selected"] = position == selected
        primitive, index = candidates[selected]
        source = cache["additive"] if primitive == "off" else cache[primitive]
        beta = coefficients[selected].copy()
        choices[kind] = {"beta": beta, "record": dict(nested[selected]), "selected_index": selected,
                         "val_predictions": predictions[selected].copy(), "coefficient_path": coefficients,
                         "val_prediction_path": predictions, "primitive_coefficient_path": cache[kind]["coefficients"],
                         "fit_correction": source["fit_corrections"][index].copy(),
                         "val_correction": source["val_corrections"][index].copy(),
                         "design_width": width, "n_additive_features": width_a, "n_extension_features": width - width_a,
                         "selected_fitted_parameters": nested[selected]["selected_fitted_parameters"]}
        records.extend(nested)
        arrays.update({kind + "__coefficient_path": coefficients, kind + "__selected_coefficients": beta,
                       kind + "__validation_prediction_path": predictions,
                       "primitive_" + kind + "__coefficient_path": cache[kind]["coefficients"],
                       "primitive_" + kind + "__validation_prediction_path": cache[kind]["predictions"]})
    if len(records) != 105:
        raise AssertionError("fixed E12 path coverage changed")
    return choices, records, arrays


@threadpool_limits.wrap(limits=e8.BLAS_THREADS, user_api="blas")
def predict_choices(choices, blocks, base_score, y_sd, off_score):
    """Evaluate only selected candidates, caching exact shared off/A score predictions."""
    if set(choices) != set(BLOCK_KINDS) or not np.isfinite(y_sd) or y_sd <= 0:
        raise ValueError("all six choices must be fixed before scoring")
    base, off = solver.finite_array(base_score, 1, "scoring backbone"), solver.finite_array(off_score, 1, "cached scoring prediction")
    if base.shape != off.shape or blocks["additive"][2].shape[0] != len(base):
        raise ValueError("scoring alignment differs")
    cached = {0: (off.copy(), np.zeros(len(off), dtype=np.float64))}
    predictions, corrections = {}, {}
    for kind in BLOCK_KINDS:
        choice, row = choices[kind], choices[kind]["record"]
        if row["candidate_family"] in ("off", "additive"):
            index = row["source_candidate_index"]
            if index not in cached:
                correction = blocks["additive"][2] @ choices["additive"]["coefficient_path"][index]
                cached[index] = (e8.horvath_inverse(base + y_sd * correction), correction)
            prediction, correction = cached[index]
        else:
            z = np.column_stack((blocks["additive"][2], blocks[kind][2]))
            correction = z @ choice["beta"]
            prediction = e8.horvath_inverse(base + y_sd * correction)
        if not np.isfinite(prediction).all() or not np.isfinite(correction).all():
            raise FloatingPointError("nonfinite selected score correction")
        predictions[kind], corrections[kind] = prediction.copy(), correction.copy()
    return predictions, corrections


def generated_annotation_inputs(names, support, seed=0, fold=0):
    """Create a pure generated cache fixture; production code has no fixture fallback."""
    names, support = np.asarray(names, dtype=str), np.asarray(support, dtype=np.int64)
    outside = np.setdiff1d(np.arange(len(names)), support)
    if len(support) < 6 or len(outside) < 2 * len(support):
        raise ValueError("generated fixture requires six anchors and two outside sources per anchor")
    genes = [f"generated_gene_{i}" for i in range(len(names))]
    annotation = pd.DataFrame({"genes": genes, "chrom": [str(i % 3 + 1) for i in range(len(names))],
                               "pos": np.arange(len(names)) * 100}, index=pd.Index(names, name="cpg"))
    links = [(genes[int(target)], genes[int(outside[2 * i + j])], 800 + j)
             for i, target in enumerate(support) for j in range(2)]
    # A second annotation creates a shared gene without changing the intended links.
    annotation.loc[names[outside[0]], "genes"] += ";generated_extra"
    annotation.loc[names[support[0]], "genes"] += ";generated_extra"
    edges = pd.DataFrame(links, columns=["gene_a", "gene_b", "score"])
    _, _, _, identity = construct_topology(names, support, annotation, edges, seed, fold)
    inputs = {"inventory": {(int(seed), int(fold)): identity}, "string_edges": edges,
              "string_table_sha256": table_hash(edges), "input_sha256": {},
              "provenance": {"generated_only": True, "inventory_manifest_sha256": MANIFEST_SHA,
                             "inventory_units_sha256": TABLE_SHA, "function_sha256": dict(FUNCTION_PINS)}}
    return inputs, annotation


def expect_error(function, *args, **kwargs):
    """Require a generated invalid input to fail instead of changing the recipe."""
    try:
        function(*args, **kwargs)
    except (ValueError, FloatingPointError):
        return
    raise AssertionError("invalid generated input was accepted")


def loader_checks():
    """Exercise real loader ordering using only temporary generated cache files."""
    import tempfile
    from unittest.mock import patch
    import sys
    module = sys.modules[__name__]
    with tempfile.TemporaryDirectory(prefix="e12_cache_generated_") as temporary:
        root = Path(temporary)
        processed = root / "processed"
        processed.mkdir()
        folder = root / INVENTORY_RELATIVE
        folder.mkdir(parents=True)
        rows = pd.DataFrame([{"seed": s, "fold": f, "n_panel": 2000} for s in range(3) for f in range(5)])
        rows.to_csv(folder / "units.csv", index=False)
        digest = e8.sha256(folder / "units.csv")
        (folder / "manifest.json").write_text(json.dumps({"output_sha256": {"units.csv": digest}, "exact_existing_functions": FUNCTION_PINS}))
        links = pd.DataFrame({"gene_a": ["generated_a"], "gene_b": ["generated_b"], "score": [800]})
        links.to_parquet(processed / "string_gene_edges.parquet")
        paths = {name: (path, e8.sha256(path)) for name, path in {
            "inventory": folder / "units.csv", "manifest": folder / "manifest.json",
            "string": processed / "string_gene_edges.parquet"}.items()}
        with patch.object(module, "ROOT", root), patch.object(module, "PROCESSED_DIR", processed), \
                patch.object(module, "TABLE_SHA", digest), patch.object(module, "pinned_paths", return_value=paths):
            inputs = load_annotation_inputs()
            assert len(inputs["inventory"]) == 15
            assert verify_annotation_inputs(inputs) == {name: value[1] for name, value in paths.items()}
            inputs["string_edges"].loc[0, "score"] = 900
            expect_error(verify_annotation_inputs, inputs)
            (folder / "units.csv").write_text("changed generated table")
            with patch.object(pd, "read_parquet", side_effect=AssertionError("cache reader ran before pins")):
                expect_error(load_annotation_inputs)
    return {"temporary_cached_reader_roundtrip_and_prefit_drift_gate": True}


def self_check():
    """Verify graph, feature, solver and cache behavior on generated arrays only."""
    from unittest.mock import patch
    import sys
    checks = loader_checks()
    module = sys.modules[__name__]
    rng = np.random.default_rng(20261109)
    names = np.asarray([f"generated_cg_{i:03d}" for i in range(40)])
    support = np.arange(8, dtype=np.int64)
    inputs, annotation = generated_annotation_inputs(names, support, 0, 0)
    with patch.object(module, "read_annotation_rows", return_value=annotation):
        discovery = build_graphs(names, support, 0, 0, inputs)
        repeated = build_graphs(names, support, 0, 0, inputs)
        assert all(np.array_equal(value, repeated["arrays"][key]) for key, value in discovery["arrays"].items())
        changed_inputs = {**inputs, "inventory": {(0, 0): {**inputs["inventory"][0, 0], "edges_sha256": "0" * 64}}}
        expect_error(build_graphs, names, support, 0, 0, changed_inputs)
    expected = np.asarray([(8 + 2 * i + j, i) for i in range(8) for j in range(2)], dtype=np.int64)
    np.testing.assert_array_equal(discovery["graphs"]["real"], expected)
    assert discovery["arrays"]["real__shared_genes"][0] == "generated_extra"
    assert all(r["swaps_accepted"] > 0 for r in discovery["graph_records"][1:])
    for kind in ("rew0", "rew1"):
        np.testing.assert_array_equal(discovery["arrays"]["source_degree_" + kind], discovery["arrays"]["source_degree_real"])
        np.testing.assert_array_equal(discovery["arrays"]["target_degree_" + kind], discovery["arrays"]["target_degree_real"])
    pairs, selected = within_pairs(support, len(expected), 0, 0)
    left, right = np.triu_indices(8, k=1)
    chosen = np.sort(np.random.default_rng(99000).choice(len(left), size=len(expected), replace=False))
    np.testing.assert_array_equal(selected, chosen)
    np.testing.assert_array_equal(pairs, np.column_stack((support[left[chosen]], support[right[chosen]])))
    assert len(set(map(tuple, pairs))) == len(expected) and (pairs[:, 0] < pairs[:, 1]).all()
    expect_error(within_pairs, support, 29, 0, 0)
    duplicate = np.concatenate((expected, expected[:1]))
    expect_error(e8.validate_edges, duplicate, len(names), support)
    wrong = expected.copy(); wrong[0, 0] = 0
    expect_error(e8.validate_edges, wrong, len(names), support)
    checks.update({"cached_exact_function_and_canonical_inventory_graphs": True,
                   "degree_preserving_distinct_rewires_and_invalid_edge_rejection": True,
                   "within_S_uniform_pair_order_and_fixed_budget_failure": True})

    # The full-panel rule includes an outside node that is absent from an S-only build.
    knowledge, _ = graph_functions(annotation, inputs["string_edges"])
    full, _ = knowledge(names.tolist(), kinds=("string",), min_score=700, max_degree=10)
    reduced, _ = knowledge(names[support].tolist(), kinds=("string",), min_score=700, max_degree=10)
    assert full.shape[1] == 2 * len(expected) and reduced.shape[1] == 0
    # Equal-score top-ten truncation follows partner panel position before union.
    tie_names = np.asarray([f"tie_{i}" for i in range(14)])
    tie_ann = pd.DataFrame({"genes": ["hub"] + ["partner"] * 13, "chrom": ["1"] * 14, "pos": np.arange(14)}, index=tie_names)
    tie_links = pd.DataFrame({"gene_a": ["hub"], "gene_b": ["partner"], "score": [800]})
    tie_function, _ = graph_functions(tie_ann, tie_links)
    tied, _ = tie_function(tie_names.tolist(), kinds=("string",), min_score=700, max_degree=10)
    # Partner-to-hub choices restore every edge under union, so the hub degree exceeds ten.
    assert int((tied[0] == 0).sum()) == 13
    checks["full_panel_then_extraction_and_union_degree_above_ten"] = True

    sizes = (90, 23, 19)
    xs = tuple(rng.normal(size=(n, len(names))) for n in sizes)
    xs[0][:, 7] = 0.1
    bs = tuple(.2 * x[:, 0] ** 2 + .1 * x[:, 1] for x in xs)
    blocks, contexts, arrays, diagnostics = build_features(xs, bs, support, discovery)
    endpoints = np.concatenate((support, discovery["outside_sources"]))
    np.testing.assert_array_equal(arrays["additive__feature_positions"], np.concatenate((endpoints, [-1])))
    for i, (source, target) in enumerate(expected):
        raw = xs[0][:, source] * xs[0][:, target]
        value = (raw - arrays["real__column_center"][i]) / arrays["real__column_scale"][i]
        np.testing.assert_allclose(blocks["real"][0][:, i], value, rtol=0, atol=0)
    assert all(np.array_equal(arrays[k + "__output_scale"], [1.0]) for k in BLOCK_KINDS)
    assert all(np.count_nonzero(x[:, 7]) == 0 for x in blocks["additive"])
    changed_xs = (xs[0], xs[1] * 4 + 8, xs[2] * 3 - 5)
    changed_bs = (bs[0], bs[1] + 3, bs[2] - 6)
    changed = build_features(changed_xs, changed_bs, support, discovery)
    assert diagnostics["pair_correlations"] == changed[3]["pair_correlations"]
    for kind in BLOCK_KINDS:
        np.testing.assert_array_equal(blocks[kind][0], changed[0][kind][0])
        for field in ("column_center", "column_raw_sd", "column_scale", "column_constant"):
            np.testing.assert_array_equal(arrays[kind + "__" + field], changed[2][kind + "__" + field])
    valid = arrays["real__corr_defined"].astype(bool)
    assert valid.sum() == len(expected) - 2
    for value, (a, b) in zip(arrays["real__corr_values"], expected[valid]):
        np.testing.assert_allclose(value, np.corrcoef(xs[0][:, a], xs[0][:, b])[0, 1], atol=1e-15, rtol=1e-13)
    undefined, summary = pair_correlations(np.ones((5, 3)), np.array([[0, 1], [1, 2]]), "all_constant")
    assert len(undefined["all_constant__corr_values"]) == 0 and summary["mean_abs_r"] is None
    checks.update({"fit_only_shared_A_and_unscaled_separate_products": True,
                   "robust_exact_constants_and_no_held_transform_refit": True,
                   "valid_Pearson_defined_masks_and_linear_quantiles": True})

    for shape in ((60, 9), (13, 41), (35, 18)):
        z = rng.normal(size=shape)
        if shape == (35, 18):
            z[:, -4:] = z[:, :4]
        residual = rng.normal(size=len(z))
        primal, _, _ = solver.ridge_coefficients(z, residual, "primal")
        dual, _, _ = solver.ridge_coefficients(z, residual, "dual")
        for index, penalty in enumerate(RIDGE_GRID[1:], 1):
            direct = np.linalg.solve(z.T @ z + len(z) * penalty * np.eye(z.shape[1]), z.T @ residual)
            np.testing.assert_allclose(z @ primal[index], z @ direct, rtol=1e-8, atol=1e-9)
            np.testing.assert_allclose(z @ dual[index], z @ direct, rtol=1e-8, atol=1e-9)
            gradient = z.T @ (z @ dual[index] - residual) / len(z) + penalty * dual[index]
            assert np.linalg.norm(gradient) / np.linalg.norm(z.T @ residual / len(z)) <= 1e-7
    checks["frozen_primal_dual_scaling_direct_solve_and_rank_deficiency"] = True

    residual = .15 * rng.normal(size=sizes[0])
    off = e8.horvath_inverse(bs[1])
    age_val = off + rng.normal(size=sizes[1])
    choices, paths, path_arrays = fit_joint_paths(blocks, residual, bs[1], age_val, .7, off)
    assert len(choices) == 6 and len(paths) == 105
    for kind in BLOCK_KINDS:
        assert len(choices[kind]["coefficient_path"]) == (10 if kind == "additive" else 19)
        np.testing.assert_array_equal(path_arrays[kind + "__validation_prediction_path"][:10], path_arrays["additive__validation_prediction_path"])
        assert choices[kind]["selected_index"] == int(np.argmin(np.abs(choices[kind]["val_prediction_path"] - age_val).mean(axis=1)))
    target = path_arrays["primitive_additive__validation_prediction_path"][4]
    fallback, _, _ = fit_joint_paths(blocks, residual, bs[1], target, .7, off)
    predictions, corrections = predict_choices(fallback, blocks, bs[2], .7, e8.horvath_inverse(bs[2]))
    assert all(choice["record"]["candidate_family"] == "additive" for choice in fallback.values())
    assert all(np.array_equal(predictions[k], predictions["additive"]) for k in BLOCK_KINDS)
    assert all(np.array_equal(corrections[k], corrections["additive"]) for k in BLOCK_KINDS)
    target = path_arrays["primitive_real__validation_prediction_path"][4]
    joint, _, _ = fit_joint_paths(blocks, residual, bs[1], target, .7, off)
    assert joint["real"]["record"]["candidate_family"] == "joint" and joint["real"]["record"]["source_candidate_index"] == 4
    off_choices, _, _ = fit_joint_paths(blocks, residual, bs[1], off, .7, off)
    off_score = e8.horvath_inverse(bs[2])
    predictions, _ = predict_choices(off_choices, blocks, bs[2], .7, off_score)
    assert all(c["selected_index"] == 0 for c in off_choices.values())
    assert all(np.array_equal(p, off_score) for p in predictions.values())
    checks["all_off_additive_joint_modes_and_exact_cached_fallbacks"] = True
    import tempfile
    with tempfile.TemporaryDirectory(prefix="e12_arrays_generated_") as tmp:
        path = Path(tmp) / "arrays.npz"
        saved = {**discovery["arrays"], **arrays, **path_arrays}
        np.savez_compressed(path, **saved)
        with np.load(path, allow_pickle=False) as loaded:
            assert all(np.array_equal(loaded[key], value) for key, value in saved.items())
        json.dumps({"graphs": discovery["graph_records"], "discovery": discovery["diagnostics"],
                    "features": diagnostics, "contexts": contexts, "paths": paths}, allow_nan=False)
    checks["finite_json_and_allow_pickle_false_array_roundtrip"] = True
    return {"valid": True, "generated_data_only": True, "checks": checks,
            "new_outputs": 6, "new_path_rows": len(paths), "script_sha256": e8.sha256(__file__)}


def main(argv=None):
    """Expose generated checks without a project-data execution command."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-check-only", action="store_true", required=True)
    parser.parse_args(argv)
    print(json.dumps(self_check(), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
