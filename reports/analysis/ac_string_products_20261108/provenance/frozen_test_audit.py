"""Generated-only E12 artifact-audit tests; no project methylation or model fitting."""
import copy
import importlib.util
import json
from pathlib import Path
import statistics
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

_spec = importlib.util.spec_from_file_location("e12_audit_under_test", Path(__file__).with_name("audit.py"))
a = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(a)


def graph_fixture():
    """Create independent simple graphs, a full graph and an exact prior identity row."""
    support = np.arange(8, dtype=np.int64)
    names = np.asarray([f"cg{i:05d}" for i in range(2000)])
    sources = np.arange(8, 24, dtype=np.int64)
    target = np.repeat(support, 2)
    graphs = {"real": np.column_stack((sources, target)),
              "rew0": np.column_stack((sources, (target + 1) % 8)),
              "rew1": np.column_stack((sources, (target + 2) % 8))}
    arrays = {"screen_cpgs": names, "support_positions": support,
              "selected_outside_sources": sources.copy(), "string_outside_sources": sources.copy(),
              "edges_raw_e8": graphs["real"][:3].copy()}
    records = []
    for i, (kind, edges) in enumerate(graphs.items()):
        src, dst = np.bincount(edges[:, 0], minlength=2000), np.bincount(edges[:, 1], minlength=2000)
        arrays.update({"edges_" + kind: edges, "source_degree_" + kind: src, "target_degree_" + kind: dst})
        records.append({"seed": 0, "fold": 0, "graph_kind": kind, "edge_count": 16, "distinct_pairs": 16,
                        "duplicate_fraction": 0, "isolated_anchors": 0, "source_usage_preserved": True,
                        "target_degree_preserved": True, "edges_sha256": a.e8.array_hash(edges),
                        "source_degree_sha256": a.e8.array_hash(src), "target_degree_sha256": a.e8.array_hash(dst),
                        "real_edge_overlap_frac": 1 if i == 0 else 0, "rew0_rew1_overlap_frac": 0,
                        "rewire_seed": -1 if i == 0 else 60000 + i * 10000,
                        "swaps_tried": 0 if i == 0 else 160, "swaps_accepted": 0 if i == 0 else 80})
    l, r = np.triu_indices(len(support), k=1)
    chosen = np.sort(np.random.default_rng(99000).choice(len(l), size=16, replace=False)).astype(np.int64)
    arrays.update({"within_s_pairs": np.column_stack((support[l[chosen]], support[r[chosen]])),
                   "within_s_selected_pair_indices": chosen})
    real = graphs["real"]
    inventory = {"seed": "0", "fold": "0", "n_panel": 2000, "n_S": 8, "n_O": 1992,
                 "screen_cpgs_sha256": a.e8.array_hash(names), "support_sha256": a.e8.array_hash(support),
                 "outside_to_S_edges": 16, "unique_outside_sources": 16, "active_anchors": 8, "isolated_anchors": 0,
                 "max_source_degree": 1, "max_target_degree": 2, "additive_A_width": 25, "one_product_per_edge_width": 16,
                 "joint_A_plus_products_width": 41, "edges_sha256": a.e8.array_hash(real),
                 "source_degree_sha256": a.e8.array_hash(arrays["source_degree_real"]),
                 "target_degree_sha256": a.e8.array_hash(arrays["target_degree_real"]),
                 "rewire_pair_overlap_fraction": 0, "overlap_raw_E8_edges": 3, "raw_E8_edge_count": 3,
                 "fraction_STRING_edges_in_raw_E8": 3 / 16}
    for kind, row in zip(("rew0", "rew1"), records[1:]):
        inventory.update({kind + "_edges_sha256": row["edges_sha256"], kind + "_seed": row["rewire_seed"],
                          kind + "_attempted_swaps": 160, kind + "_accepted_swaps": 80, kind + "_real_overlap_fraction": 0})
    return arrays, records, support, inventory


def nested_fixture(kind="real", mode="joint"):
    """Generate complete cached primitives and nested choices without running any solver."""
    widths = {"additive": 3, **{name: 2 for name in a.EXTENSIONS}}
    total = 3 if kind == "additive" else 5
    age, off = np.asarray([10., 20.]), np.asarray([13., 23.])
    arrays = {"validation_age": age, "validation_base_age": off}
    primitive_coef, primitive_pred = {}, {}
    for name in a.KINDS:
        width = 3 if name == "additive" else 5
        coef = np.zeros((10, width))
        coef[1:, 0] = np.arange(1, 10) / 100
        improvement = np.asarray([0, .1, .2, 1., .4, .3, .2, .1, .05, .01])
        if name != "additive":
            improvement *= .5
            if mode == "joint": improvement[2] = 2.0
        if mode == "off": improvement *= -1
        pred = off[None, :] - improvement[:, None]
        primitive_coef[name], primitive_pred[name] = coef, pred
        arrays["primitive_" + name + "__coefficient_path"] = coef
        arrays["primitive_" + name + "__validation_prediction_path"] = pred
    expected = a.hierarchy(kind)
    coefficients = np.zeros((len(expected), total))
    cache, path = [], []
    for i, (family, primitive, source) in enumerate(expected):
        actual_primitive = "additive" if not i else primitive
        beta, prediction = primitive_coef[actual_primitive][source], primitive_pred[actual_primitive][source]
        coefficients[i, :len(beta)] = beta
        cache.append(prediction)
        lam = a.e8.LAMBDAS[source]
        penalty = 0 if lam is None else lam * float(np.square(beta).sum()) / 2
        name = "off" if not i else ("" if kind == "additive" else family + "_") + f"ridge_{lam:g}"
        width = len(beta)
        path.append({"candidate_index": i, "candidate": name, "candidate_family": family, "primitive_kind": primitive,
                     "source_candidate_index": source, "stationarity_space": "none" if not i else family,
                     "context_kind": kind, "design_width": total, "selected_fitted_parameters": 0 if not i else width,
                     "solver_mode": "off" if not i else "primal" if width <= 4 else "dual",
                     "solver_dimension": min(4, width), "primitive_design_width": width,
                     "n_additive_features": 3, "n_extension_features": total - 3, "ridge_lambda": lam,
                     "val_mae_pooled": float(np.abs(prediction - age).mean()),
                     "stationarity_relative_l2": None if not i else 0., "stationarity_max_abs": None if not i else 0.,
                     "coefficient_l2": float(np.linalg.norm(beta)), "fit_penalty": penalty,
                     "fit_data_loss": 1., "fit_objective": 1. + penalty,
                     "fit_correction_rms": 0. if not i else .1, "val_correction_rms": 0. if not i else .1,
                     "gram_min_eigenvalue": 0., "gram_max_eigenvalue": 1., "residual_fit_mean": 0.})
    cache = np.asarray(cache)
    chosen = int(np.argmin(np.abs(cache - age).mean(axis=1)))
    for i, record in enumerate(path): record["selected"] = i == chosen
    arrays.update({kind + "__coefficient_path": coefficients, kind + "__selected_coefficients": coefficients[chosen].copy(),
                   kind + "__validation_prediction_path": cache})
    context = {"context_kind": kind, "selected_candidate_index": chosen,
               "coefficient_path_sha256": a.e8.array_hash(coefficients),
               "selected_coefficients_sha256": a.e8.array_hash(coefficients[chosen]),
               "validation_prediction_path_sha256": a.e8.array_hash(cache)}
    record = path[chosen]
    change = float(np.abs(cache[chosen] - off).mean())
    row = {**record, "ridge_candidate_index": chosen, "correction_enabled": chosen != 0,
           "val_mae": record["val_mae_pooled"], "val_mae_cohort": record["val_mae_pooled"],
           "val_prediction_change_mae_years": change, "score_prediction_change_mae_years": change,
           "score_prediction_change_max_abs_years": change, "score_correction_rms": 0 if not chosen else .1}
    baseline = {"val_mae_pooled": 3.}
    before = dict(zip(("first", "second"), off.tolist()))
    predictions = dict(zip(before, cache[chosen].tolist()))
    member = {"fit_rows": [0, 1, 2, 3], "validation_rows": [4, 5], "validation_cohorts": ["v", "v"]}
    return arrays, context, path, row, baseline, predictions, before, widths, member


def feature_fixture():
    """Build explicit feature identities and finite transform certificates on generated columns."""
    arrays, _, support, _ = graph_fixture()
    names, used = arrays["screen_cpgs"], arrays["selected_outside_sources"]
    endpoints = np.concatenate((support, used))
    arrays.update({"additive__feature_positions": np.concatenate((endpoints, [-1])),
                   "additive__feature_ids": np.concatenate((names[endpoints], ["__frozen_transformed_B__"])),
                   "endpoint_squares__feature_positions": endpoints, "endpoint_squares__feature_ids": names[endpoints]})
    for kind in ("real", "rew0", "rew1", "within_s"):
        arrays[kind + "__feature_pairs"] = (arrays["within_s_pairs"] if kind == "within_s" else arrays["edges_" + kind]).copy()
    widths = {"additive": 25, "endpoint_squares": 24, "square": 8, **{k: 16 for k in ("real", "rew0", "rew1", "within_s")}}
    contexts = {}
    for kind, width in widths.items():
        raw_sd = np.ones(width)
        raw_sd[0] = 0
        values = {"column_center": np.zeros(width), "column_raw_sd": raw_sd,
                  "column_scale": np.maximum(raw_sd, 1e-6), "column_constant": (raw_sd == 0).astype(np.uint8),
                  "column_floored": (raw_sd < 1e-6).astype(np.uint8)}
        if kind != "square": values["output_scale"] = np.asarray([1.])
        arrays.update({kind + "__" + k: value for k, value in values.items()})
        contexts[kind] = {"context_kind": kind, "source_dim": width, "constant_columns": 1, "floored_columns": 1,
                          "projection": "none", "output_scale": 1., "n_additive_features": 25, "n_selected_outside_sources": 16,
                          "fit_features_sha256": "a" * 64, "fit_score_max_abs_mean": 0.,
                          "transform_sha256": a.e8.mapping_hash({k: a.e8.array_hash(v) for k, v in values.items()})}
    return arrays, contexts, support


def metric_fixture():
    """Generate all180 outputs with intentionally unequal cohort and sample weights."""
    predictions, units, summaries, paired = [], [], [], []
    for seed in range(3):
        for fold in range(5):
            for index, arm in enumerate(a.ARMS):
                shift = index / 100 + seed / 10 + fold / 1000
                for i, error in enumerate((1 + shift, 1 + shift, 4 + shift)):
                    predictions.append({"seed": seed, "fold": fold, "arm": arm, "SampleID": str(i), "cohort": "small" if i == 2 else "large", "age": 20 + i, "pred": 20 + i + error})
                units.append({"seed": seed, "fold": fold, "arm": arm, "score_mae": 2 + shift, "score_mae_cohort": 2.5 + shift, "n_score": 3, "n_score_cohorts": 2})
    for arm in a.ARMS:
        rows = [r for r in units if r["arm"] == arm]
        summary = {"arm": arm, "n_units": 15}
        for metric in ("score_mae", "score_mae_cohort"):
            values = [r[metric] for r in rows]
            summary.update({metric + "_mean": statistics.fmean(values), metric + "_std": statistics.stdev(values)})
        summaries.append(summary)
    lookup = {(r["arm"], r["seed"], r["fold"]): r for r in units}
    axes = [(s, f) for s in range(3) for f in range(5)]
    for reference in a.ARMS:
        if reference == a.PRIMARY:
            continue
        for metric in ("score_mae", "score_mae_cohort"):
            deltas = [lookup[a.PRIMARY, *unit][metric] - lookup[reference, *unit][metric] for unit in axes]
            means = [statistics.fmean(d for unit, d in zip(axes, deltas) if unit[0] == seed) for seed in range(3)]
            paired.append({"arm": a.PRIMARY, "reference": reference, "scale": metric, "n_units": 15, "mean_diff": statistics.fmean(deltas),
                           "median_diff": statistics.median(deltas), "sd_diff": statistics.stdev(deltas), "units_arm_better": sum(d < 0 for d in deltas),
                           "units_exact_tie": sum(d == 0 for d in deltas), "sd_across_seed_means": statistics.stdev(means),
                           **{f"seed_{i}_mean_diff": mean for i, mean in enumerate(means)}})
    return {"arms": list(a.ARMS), "seeds": [0, 1, 2], "folds": list(range(5))}, (predictions, units, summaries), paired


def provenance_fixture(root):
    """Create explicit harmless source/completion documents without prediction files."""
    source = root / "src"; source.mkdir()
    sources = {}
    for name in ("graph_interaction_context_ac.py", "outside_pc_context_ac.py", "selection_metric_ac.py"):
        (source / name).write_bytes((a.e8.REPO / "src" / name).read_bytes())
        sources[name] = a.sha(source / name)
    for name in ("string_graph_context_ac.py", "string_products_ac.py"):
        (source / name).write_text("# Generated provenance fixture; never executed.\n")
        sources[name] = a.sha(source / name)
    for name in a.SOURCE_PINS:
        (source / name).write_bytes((a.e8.REPO / "src" / name).read_bytes())
        sources[name] = a.sha(source / name)
    launcher = root / "gpu_job.py"; launcher.write_text("# Generated launcher fixture; never executed.\n")
    run = root / "string_graph_context_ac_generated"; run.mkdir()
    command = ["python", str(source / "string_graph_context_ac.py"), "--out-tag", "_ac_generated"]
    config = {"status": "complete", "script_sha256": sources["string_graph_context_ac.py"], "source_sha256": sources,
              "helper_sha256": sources["string_products_ac.py"], "command": a.shlex.join(command), "out_tag": "_ac_generated",
              "created_at": "2026-11-08T23:00:01+00:00", "completed_at": "2026-11-08T23:00:02+00:00",
              "seeds": [0], "folds": [0], "arms": list(a.ARMS), "output_arms": list(a.ARMS), "completed_arm_units": 12,
              "ridge_path_rows": 115, "prediction_rows": 9900, "plan_sha256": a.PLAN_SHA, "e8_runner_sha256": a.E8_RUNNER_SHA,
              "k": 2000, "blas_threads": 4, "column_scale_floor": 1e-6, "ridge_grid": list(a.e8.LAMBDAS),
              "primary_arm": a.PRIMARY, "primary_selector": "sel_pooled", "neural_trajectories_per_unit": 1,
              "string_min_score": 700, "string_max_degree": 10, "string_kinds": ["string"],
              "within_pair_seed_base": 99000, "feature_output_scale": 1.0, "rewire_seed_bases": [70000, 80000], "swaps_per_edge": 10,
              "minimum_accepted_swaps": 1, "require_mutually_distinct_graphs": True, "ridge_path_rows_per_unit": 115,
              "context_records_per_unit": 7, "discovery_rows": 1, "environment": {"generated": True},
              "dependencies_sha256": a.e8.mapping_hash({k: v for k, v in sources.items() if k != "string_graph_context_ac.py"})}
    (run / "config.json").write_text(json.dumps(config))
    status = root / "status.json"
    status.write_text(json.dumps({"state": "completed", "returncode": 0, "timed_out": False, "command": command,
                                 "started_at": "2026-11-08T23:00:00+00:00", "finished_at": "2026-11-08T23:00:03+00:00",
                                 "deadline": "2026-11-09T00:00:00+00:00", "elapsed_seconds": 3.0}))
    manifest = root / "manifest.json"
    manifest.write_text(json.dumps({"files": {"src/" + k: v for k, v in sources.items()}, "launcher_sha256": a.sha(launcher)}))
    return SimpleNamespace(run=run, scope="smoke", launcher_status=status, launcher_status_sha256=a.sha(status),
                           source_manifest=manifest, source_manifest_sha256=a.sha(manifest), source_root=source,
                           launcher_source=launcher, expected_script_sha256=sources["string_graph_context_ac.py"])


class E12AuditTests(unittest.TestCase):
    """Reject changed graphs, primitive caches, metrics, selection and completion identities."""

    def test_exact_inventory_and_pair_replay(self):
        """Accept generated identities and reject degree, ordering, identity and pair drift."""
        arrays, records, support, inventory = graph_fixture()
        self.assertEqual(len(a.e8.graph_checks(arrays, records, support, "0", "0")), 3)
        self.assertEqual(a.inventory_checks(arrays, records, support, "0", "0", inventory)["joint_endpoint_square_width"], 49)
        for defect in ("edge", "order", "degree", "inventory", "source_repeat", "pair", "pair_index", "raw_overlap"):
            with self.subTest(defect=defect):
                aa, rr, ss, ii = copy.deepcopy((arrays, records, support, inventory))
                if defect == "edge": aa["edges_real"][0] = aa["edges_real"][1]
                elif defect == "order": aa["edges_rew0"] = aa["edges_rew0"][::-1].copy()
                elif defect == "degree": aa["source_degree_rew1"][0] += 1
                elif defect == "inventory": ii["edges_sha256"] = "0" * 64
                elif defect == "source_repeat": aa["selected_outside_sources"][0] = aa["selected_outside_sources"][1]
                elif defect == "pair": aa["within_s_pairs"][0] = aa["within_s_pairs"][1]
                elif defect == "pair_index": aa["within_s_selected_pair_indices"][0] += 1
                elif defect == "raw_overlap": ii["overlap_raw_E8_edges"] = 2
                with self.assertRaises(a.AuditError):
                    a.e8.graph_checks(aa, rr, ss, "0", "0")
                    a.inventory_checks(aa, rr, ss, "0", "0", ii)

    def test_nested_modes_and_solver_dimensions(self):
        """Accept off, exact A fallback and joint choices with both primal and dual certificates."""
        for kind in a.KINDS:
            for mode in ("off", "additive", "joint"):
                with self.subTest(kind=kind, mode=mode):
                    result = a.nested_path_checks(*nested_fixture(kind, mode))
                    expected = "off" if mode == "off" else "additive" if kind == "additive" or mode == "additive" else "joint"
                    self.assertEqual(result["candidate_family"], expected)

    def test_shared_feature_order_and_unscaled_transforms(self):
        """Reject duplicated endpoints, wrong edge products, scaling and constant flags."""
        original = feature_fixture()
        self.assertEqual(a.feature_checks(*original)["endpoint_squares"], 24)
        for defect in ("A_repeat", "A_B", "square", "product", "scale", "constant", "floor", "hash"):
            with self.subTest(defect=defect):
                arrays, contexts, support = copy.deepcopy(original)
                if defect == "A_repeat": arrays["additive__feature_positions"][0] = 1
                elif defect == "A_B": arrays["additive__feature_ids"][-1] = "wrong"
                elif defect == "square": arrays["endpoint_squares__feature_positions"] = arrays["endpoint_squares__feature_positions"][::-1]
                elif defect == "product": arrays["real__feature_pairs"][0] = arrays["real__feature_pairs"][1]
                elif defect == "scale": arrays["real__output_scale"][0] = 1 / np.sqrt(5)
                elif defect == "constant": arrays["real__column_constant"][0] = 0
                elif defect == "floor": arrays["real__column_scale"][0] = 1e-5
                elif defect == "hash": contexts["real"]["transform_sha256"] = "0" * 64
                with self.assertRaises(a.AuditError): a.feature_checks(arrays, contexts, support)

    def test_nested_corruptions(self):
        """Reject silent cache, selected-subspace, lambda, solver and prediction changes."""
        for defect in ("coeff", "prediction", "selected", "lambda", "penalty", "stationarity", "mode", "dimension", "subspace", "score_off"):
            with self.subTest(defect=defect):
                values = list(nested_fixture(mode="off" if defect == "score_off" else "joint"))
                arrays, context, path, row = values[:4]
                if defect == "coeff": arrays["real__coefficient_path"][1, 0] += .001
                elif defect == "prediction": arrays["real__validation_prediction_path"][1, 0] += .001
                elif defect == "selected": path[0]["selected"] = True
                elif defect == "lambda": path[1]["ridge_lambda"] = .7
                elif defect == "penalty": path[1]["fit_penalty"] += 1
                elif defect == "stationarity": path[1]["stationarity_relative_l2"] = 2e-7
                elif defect == "mode": path[-1]["solver_mode"] = "primal"
                elif defect == "dimension": path[-1]["solver_dimension"] = 5
                elif defect == "subspace": path[1]["primitive_kind"] = "real"
                elif defect == "score_off": values[5]["first"] += .01
                with self.assertRaises(a.AuditError): a.nested_path_checks(*values)

    def test_correlation_eligibility_and_summaries(self):
        """Undefined pair values remain absent; counts and linear quantiles are checked."""
        arrays, records, pairs = {}, [], {}
        for index, kind in enumerate(("real", "rew0", "rew1", "within_s")):
            pairs[kind] = np.asarray([[0, 1], [0, 2], [1, 2]], np.int64)
            mask = np.asarray([1, 0, 1] if index else [0, 0, 0], np.uint8)
            values = np.asarray([-.4, .8] if index else [], np.float64)
            arrays[kind + "__corr_defined"], arrays[kind + "__corr_values"] = mask, values
            quantiles = np.quantile(np.abs(values), [0, .25, .5, .75, 1]).tolist() if len(values) else [None] * 5
            records.append({"pair_block": kind, "rows": "fitting only", "n_pairs": 3, "defined_pairs": len(values),
                            "undefined_pairs": 3-len(values), "mean_abs_r": float(np.abs(values).mean()) if len(values) else None,
                            **dict(zip(("min_abs_r", "q25_abs_r", "median_abs_r", "q75_abs_r", "max_abs_r"), quantiles)),
                            "quantile_method": "linear", "used_for_selection": False,
                            "defined_sha256": a.e8.array_hash(mask), "values_sha256": a.e8.array_hash(values)})
        self.assertEqual(a.correlation_checks(arrays, records, pairs)["real_undefined_pairs"], 3)
        for defect in ("mask", "undefined_fill", "mean", "selection", "quantile", "zero_summary"):
            with self.subTest(defect=defect):
                aa, rr = copy.deepcopy((arrays, records))
                if defect == "mask": aa["rew0__corr_defined"][0] = 2
                elif defect == "undefined_fill": aa["rew0__corr_values"] = np.asarray([-.4, 0., .8])
                elif defect == "mean": rr[1]["mean_abs_r"] += .01
                elif defect == "selection": rr[1]["used_for_selection"] = True
                elif defect == "quantile": rr[1]["quantile_method"] = "nearest"
                elif defect == "zero_summary": rr[0]["mean_abs_r"] = 0.
                with self.assertRaises(a.AuditError): a.correlation_checks(aa, rr, pairs)

    def test_annotation_identity_and_pair_semantics(self):
        """Reconstruct exact cached gene sets, shared assignments and missing chromosomes."""
        names = np.asarray(["a", "b", "c", "d"])
        table = pd.DataFrame({"genes": ["G2;G1", "G2", "", None], "chrom": ["1", "2", None, "1"]}, index=names)
        arrays = {"screen_cpgs": names, "annotation_genes": np.asarray(["G1;G2", "G2", "", ""]),
                  "annotation_chromosomes": np.asarray(["1", "2", "", "1"]),
                  "annotation_gene_count": np.asarray([2, 1, 0, 0], np.int64),
                  "annotation_multi_gene": np.asarray([1, 0, 0, 0], np.uint8),
                  "real__shared_genes": np.asarray(["G2", ""]), "real__chromosome_defined": np.asarray([1, 0], np.uint8),
                  "real__cross_chromosome": np.asarray([1, 0], np.uint8),
                  "real__source_multi_gene": np.asarray([1, 0], np.uint8), "real__target_multi_gene": np.asarray([0, 0], np.uint8)}
        pairs = {"real": np.asarray([[0, 1], [2, 3]], np.int64)}
        result = a.annotation_checks(arrays, pairs, table.iloc[::-1])
        self.assertEqual(result["real"], {"pairs_with_shared_gene": 1, "pairs_with_multigene_endpoint": 1,
                                          "cross_chromosome_pairs": 1, "undefined_chromosome_pairs": 1})
        for name in ("annotation_genes", "annotation_gene_count", "real__shared_genes", "real__cross_chromosome", "real__chromosome_defined"):
            changed = copy.deepcopy(arrays)
            changed[name][0] = "bad" if changed[name].dtype.kind == "U" else 0
            with self.subTest(name=name), self.assertRaises(a.AuditError): a.annotation_checks(changed, pairs, table)

    def test_cached_input_gate_and_portable_inventory(self):
        """Bind explicit relocated caches and reject changed cache or historical bytes."""
        with tempfile.TemporaryDirectory(prefix="e12_input_gate_") as temporary:
            root = Path(temporary)
            opts = provenance_fixture(root)
            opts.processed_root, opts.external_root = root / "processed", root / "external"
            opts.inventory_dir, opts.e8_run = root / "inventory", root / "historical"
            opts.inventory_dir.mkdir()
            (opts.e8_run / "artifacts").mkdir(parents=True)
            new_pins, paths = {}, {}
            for relative in a.INPUT_SHA256:
                family, name = relative.split("/", 1)
                path = (opts.processed_root if family == "processed" else opts.external_root) / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("generated immutable input " + relative)
                new_pins[relative], paths[name] = a.sha(path), path
            table = opts.inventory_dir / "units.csv"
            table.write_text("seed,fold\n" + "".join(f"{s},{f}\n" for s in range(3) for f in range(5)))
            historical = {}
            for s in range(3):
                for f in range(5):
                    path = opts.e8_run / "artifacts" / f"unit_s{s}_f{f}.npz"
                    path.write_text("generated historical bytes")
                    historical["/historical/machine/artifacts/" + path.name] = a.sha(path)
            historical["/historical/machine/ac_graph_interaction_20261108/full_audit/audit.json"] = a.E8_AUDIT_SHA
            (opts.inventory_dir / "inventory.py").write_text("# Generated inert inventory source.\n")
            manifest = {"exact_existing_functions": a.FUNCTION_PINS, "output_sha256": {"units.csv": a.sha(table)},
                        "units": 15, "both_fixed_rewires_feasible_units": 15, "input_sha256": historical}
            (opts.inventory_dir / "manifest.json").write_text(json.dumps(manifest))
            inventory_pins = {name: a.sha(opts.inventory_dir / name) for name in a.INVENTORY_SHA256}
            expected = {"reports/analysis/ac_string_products_20261108/PLAN.md": a.PLAN_SHA,
                        **{"src/" + k: v for k, v in {**a.SOURCE_PINS, "graph_interaction_context_ac.py": a.E8_RUNNER_SHA}.items()},
                        **{"reports/analysis/ac_string_feasibility_20261108/" + k: v for k, v in inventory_pins.items()},
                        **{k.split("/", 1)[1]: v for k, v in new_pins.items()}}
            recorded = {"input_sha256": expected, "function_sha256": a.FUNCTION_PINS,
                        "inventory_manifest_sha256": inventory_pins["manifest.json"], "inventory_units_sha256": inventory_pins["units.csv"],
                        "plan_sha256": a.PLAN_SHA, "cached_only": True,
                        "input_paths": {name: "/different/remote/root/" + name for name in expected}}
            config = {"annotation_provenance": recorded}
            with patch.dict(a.INPUT_SHA256, new_pins, clear=True), patch.dict(a.INVENTORY_SHA256, inventory_pins, clear=True):
                self.assertEqual(len(a.input_evidence(opts, config)["inventory"]), 15)
                bad = copy.deepcopy(config); bad["annotation_provenance"]["cached_only"] = False
                with self.assertRaises(a.AuditError): a.input_evidence(opts, bad)
                path = paths["cpg_gene_map.parquet"]
                before = path.read_bytes(); path.write_bytes(before + b" drift")
                with self.assertRaises(a.AuditError): a.input_evidence(opts, config)
                path.write_bytes(before)
                (opts.e8_run / "artifacts/unit_s0_f0.npz").write_text("changed historical bytes")
                with self.assertRaises(a.AuditError): a.input_evidence(opts, config)

    def test_residual_accounting_keeps_negative_remainder(self):
        """The descriptive remainder need not equal absolute cohort bias or be positive."""
        rows = [{"seed": 0, "fold": 0, "arm": "toy", "SampleID": str(i), "cohort": "c", "age": 20., "pred": 20.+e}
                for i, e in enumerate((-1., -1., 4.))]
        result = a.residual_accounting(rows)[0]
        self.assertLess(result["additive_remainder"], 0)
        self.assertAlmostEqual(result["mae"], result["mean_centered_mae"] + result["additive_remainder"])

    def test_complete_metrics_and_weighting(self):
        """Recompute all180 outputs and equal-cohort contributions with unequal cohort sizes."""
        config, tables, reported = metric_fixture()
        metrics, recomputed, _ = a.e8.audit_metrics(config, tables)
        self.assertTrue(metrics["valid"]); self.assertEqual(len(recomputed), 180)
        effects, differences = a.paired_checks(recomputed, reported)
        self.assertEqual(len(differences), 330)
        contributions = a.cohort_contributions(tables[0])
        for effect in effects:
            if effect["scope"] == "all" and effect["metric"] == "score_mae_cohort":
                total = sum(r["overall_mean_unit_contribution"] for r in contributions if r["reference"] == effect["reference"])
                self.assertAlmostEqual(total, effect["mean_difference"], places=12)
        broken = copy.deepcopy(tables); broken[0].pop()
        with self.assertRaises(a.AuditError): a.e8.audit_metrics(config, broken)
        changed = copy.deepcopy(reported); changed[0]["mean_diff"] += 1
        with self.assertRaises(a.AuditError): a.paired_checks(recomputed, changed)

    def test_fixed_six_comparator_screen(self):
        """All six controls and all seeds are mandatory; legacy square is not a seventh."""
        effects = [{"candidate": a.PRIMARY, "reference": reference, "metric": metric, "seed": seed, "mean_difference": -0.1}
                   for reference in a.ARMS if reference != a.PRIMARY for metric in ("score_mae", "score_mae_cohort") for seed in ("all", "0", "1", "2")]
        for row in effects:
            if row["reference"] == a.SQUARE: row["mean_difference"] = 1.0
        result = a.decision_screen(effects, "full")
        self.assertEqual({r["reference"] for r in result}, set(a.COMPARATORS))
        self.assertEqual(len(result), 6)
        self.assertTrue(all(r["candidate_passes_fixed_development_screen"] for r in result))
        self.assertEqual(a.decision_screen(effects, "smoke"), [])
        for reference in a.COMPARATORS:
            changed = copy.deepcopy(effects)
            next(r for r in changed if r["reference"] == reference and r["metric"] == "score_mae_cohort" and r["seed"] == "1")["mean_difference"] = 0.0
            self.assertFalse(any(r["candidate_passes_fixed_development_screen"] for r in a.decision_screen(changed, "full")))
        changed = copy.deepcopy(effects)
        next(r for r in changed if r["reference"] == a.BASELINE and r["metric"] == "score_mae" and r["seed"] == "all")["mean_difference"] = 0.01
        self.assertFalse(any(r["candidate_passes_fixed_development_screen"] for r in a.decision_screen(changed, "full")))

    def test_provenance_completion_and_drift(self):
        """Completion/source/recipe gates work before any prediction reader is called."""
        for defect in (None, "incomplete", "wrong_count", "wrong_threshold", "source_drift", "wrong_command"):
            with self.subTest(defect=defect), tempfile.TemporaryDirectory(prefix="e12_audit_test_") as tmp:
                opts = provenance_fixture(Path(tmp))
                config = json.loads((opts.run / "config.json").read_text())
                if defect == "incomplete": config["status"] = "running"
                elif defect == "wrong_count": config["ridge_path_rows"] = 114
                elif defect == "wrong_threshold": config["string_min_score"] = 701
                elif defect == "source_drift": (opts.source_root / "string_products_ac.py").write_text("# changed\n")
                elif defect == "wrong_command": config["command"] += " --new-option"
                (opts.run / "config.json").write_text(json.dumps(config))
                with patch.object(a, "csv_rows", side_effect=AssertionError("prediction read before completion")):
                    if defect is None:
                        result = a.provenance(opts); self.assertEqual(result[1], {("0", "0")})
                    else:
                        with self.assertRaises(a.AuditError): a.provenance(opts)

    def test_closed_paths_refused(self):
        """The inherited closed-file guards apply before hash/open operations."""
        for name in ("/tmp/Data/runs_with_test_metrics/anything.csv", "/tmp/results/third_party/x/train_log_test.csv", "/tmp/q_hidden.log"):
            with self.subTest(name=name), self.assertRaises(a.AuditError): a.safe_path(name)


if __name__ == "__main__":
    unittest.main()
