#!/usr/bin/env python3
"""Independently audit completed E7 fitting, then separately verify AGE ensembles.

No model imports or fits. First use --mode fitting to emit fitting_audit.json.
Only after that audit may the launcher generate the offline ensemble; use
--mode ensemble with its pinned earlier audit and explicit completed artifacts.
--self-check-only uses generated tables and temporary files, never project data.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import itertools
import json
from pathlib import Path
import shlex
import sys

import numpy as np
import pandas as pd

import audit_e7 as gate_util
from analyze_run import audit as metric_audit, require, REPO, guard_path

ARMS = tuple(gate_util.ARMS)
UNITS = {(s, f) for s in range(3) for f in range(5)}
KEY = ["seed", "fold", "rotation", "arm"]
METRICS = ("score_mae", "score_mae_cohort")
FILES = tuple(gate_util.R0_FILES)
ENSEMBLE_FILES = ("config.json", "units.csv", "predictions.csv.gz", "summary.csv", "paired.csv")
VALIDATION = {0: 0, 1: 2, 2: 3}
FIT_SCHEMA = "e7-completed-fitting-v1"


def utc(value):
    """Parse timezone-bearing provenance timestamps for ordering checks."""
    out = dt.datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    require(out.tzinfo is not None, "Provenance time lacks timezone.")
    return out


def read_json(path, pin=None):
    """Read one guarded JSON and optionally require its explicit content pin."""
    value, descriptor = gate_util.json_file(path)
    require(pin is None or descriptor["sha256"] == pin, "JSON differs from explicit SHA256 pin.")
    return value, descriptor


def read_frame(path):
    """Read CSV identifiers as strings; retain numeric values at round-trip precision."""
    gate_util.safe_file(path)
    return pd.read_csv(path, dtype={"SampleID": str, "cohort": str, "arm": str}, float_precision="round_trip")


def records(frame):
    """Supply existing auditors CSV-like strings without changing input files."""
    return frame.fillna("").astype(str).to_dict("records")


def stage_status(config, status, stage):
    """Require successful immutable launcher completion before any scoring file read."""
    require(config.get("status") == "complete" and config.get("stage") == stage,
            "Stage is incomplete; scoring remains unread.")
    require(status.get("state") == "completed" and type(status.get("returncode")) is int
            and status["returncode"] == 0 and status.get("timed_out") is False,
            "Launcher failed/pending/timed out; scoring remains unread.")
    elapsed = status.get("elapsed_seconds")
    require(isinstance(elapsed, (float, int)) and np.isfinite(elapsed) and elapsed >= 0, "Invalid launcher duration.")
    command = status.get("command")
    stored = config.get("command")
    stored = shlex.split(stored) if isinstance(stored, str) else stored
    normalize = lambda xs: [x for i, x in enumerate(xs) if not (i == 1 and x == "-u")]
    require(isinstance(command, list) and isinstance(stored, list) and normalize(command) == normalize(stored),
            "Launcher/config invocation differs.")
    for flag, value in (("--stage", stage), ("--out-tag", config.get("out_tag"))):
        require(command.count(flag) == 1 and command[command.index(flag) + 1] == value, "Launcher stage/tag differs.")
    start, end, deadline = (utc(status[k]) for k in ("started_at", "finished_at", "deadline"))
    require(start <= utc(config["created_at"]) <= utc(config["completed_at"]) <= end <= deadline,
            "Invalid completion/deadline chronology.")


def verify_gate(args):
    """Bind the reviewed r0 parity gate to current relocated result/evidence bytes."""
    gate, descriptor = read_json(args.r0_gate, args.r0_gate_sha256)
    require(gate.get("schema") == gate_util.SCHEMA and gate.get("valid") is True
            and gate.get("status") == "passed" and gate.get("stage") == "r0", "Invalid r0 parity gate.")
    require(gate.get("coverage") == {"units": 15, "arm_units": 135, "prediction_rows": 133191},
            "Incomplete r0 gate coverage.")
    expected_checks = {"r0_complete", "launcher_completed", "full_15_unit_coverage", "exact_e4_predictions",
                       "exact_available_e4_metadata", "e4_reference_bound", "recomputed_scoring_metrics",
                       "membership_consistent", "all_bound_artifacts_stable"}
    require(set(gate.get("checks", {})) == expected_checks and all(v is True for v in gate["checks"].values()),
            "Failed/missing parity-gate check.")
    require(gate.get("axes") == gate_util.AXES and gate.get("arms") == list(ARMS), "Gate scope changed.")
    roots = {"r0": args.r0_run, "e4": args.e4_run, "evidence": args.r0_gate.parent}
    allowed = {"r0": set(FILES), "e4": set(gate_util.E4_FILES),
               "evidence": {"evidence/r0_launcher_status.json", "evidence/source_manifest.json",
                            "evidence/e4_audit.json", "evidence/e4_manifest.json"}}
    seen, bound = set(), [descriptor]
    for item in gate["artifacts"]:
        scope, name = item["scope"], item["relative_path"]
        require(scope in allowed and name in allowed[scope] and (scope, name) not in seen, "Invalid gate artifact.")
        _, now = gate_util.safe_file(roots[scope] / name)
        require(all(now[k] == item[k] for k in ("sha256", "size_bytes")), "Parity-bound artifact changed.")
        seen.add((scope, name)); bound.append(now)
    require(seen == {(s, n) for s, names in allowed.items() for n in names}, "Incomplete artifact bindings.")
    return gate, bound


def load_fitting(args):
    """Validate both launcher completions and source lineage before reading scores."""
    gate, bound = verify_gate(args)
    c0, d0 = read_json(args.r0_run / "config.json")
    c12, d12 = read_json(args.r12_run / "config.json")
    l0, ld0 = read_json(args.r0_gate.parent / "evidence/r0_launcher_status.json")
    l12, ld12 = read_json(args.r12_status, args.r12_status_sha256)
    manifest, md = read_json(args.source_manifest, args.source_manifest_sha256)
    for config, status, stage, rotations in ((c0, l0, "r0", [0]), (c12, l12, "r12", [1, 2])):
        stage_status(config, status, stage)
        require(config.get("seeds") == [0, 1, 2] and config.get("folds") == list(range(5))
                and config.get("rotations") == rotations, "Changed stage axes.")
        require(config.get("arms") == list(ARMS) and config.get("output_arms") == list(ARMS), "Changed arms.")
        require(config.get("rank_q") == 16 and config.get("k") == 2000
                and config.get("proposal_sha256") == gate_util.PROPOSAL_SHA, "Changed fixed recipe.")
        source = gate_util.source_checks(config, manifest, args.expected_script_sha256)
        require(source == gate["source"], "Source snapshot differs from r0 gate.")
        expected = 135 * len(rotations)
        require(config.get("completed_arm_units") == config.get("fitting_record_count") == expected
                and config.get("ensemble_record_count") == 0, "Incomplete fitting counts.")
    require(c0["environment"] == c12["environment"] == gate["environment"]
            and c0["training_args"] == c12["training_args"], "Recipe/backend changed between stages.")
    require(c0["outer_folds_sha256"] == c12["outer_folds_sha256"], "Outer exclusions changed.")
    require(c12.get("r0_parity_evidence", {}).get("gate_sha256") == args.r0_gate_sha256, "Wrong r12 gate lineage.")
    require(utc(gate["created_at_utc"]) <= utc(l12["started_at"]), "r12 preceded its parity gate.")
    require(l0["deadline"] == l12["deadline"] and l0["elapsed_seconds"] + l12["elapsed_seconds"] <= 3600,
            "Recorded stages exceed shared cap or change deadline.")
    bound.extend([d0, d12, ld0, ld12, md])
    # Current source bytes are checked independently of config/manifest claims.
    for name, digest in c0["source_sha256"].items():
        _, descriptor = gate_util.safe_file(args.source_root / name)
        require(descriptor["sha256"] == digest, "Current fitting source differs from recorded snapshot.")
        bound.append(descriptor)
    frames, configs, memberships, partitions = [], [], [], []
    for folder, config in ((args.r0_run, c0), (args.r12_run, c12)):
        require(folder.resolve().is_relative_to(REPO / "results") and folder.name.startswith("rotation_stability_codex_ac"),
                "Expected an explicitly named E7 AC folder.")
        bound += gate_util.artifact_set(folder, FILES, config["stage"])
        p, u, s = (read_frame(folder / name) for name in ("predictions.csv.gz", "units.csv", "summary.csv"))
        require(len(p) == config.get("prediction_rows"), "Config prediction count differs.")
        audit_frames(p, u, s, config["rotations"])
        frames.append((p, u)); configs.append(config)
        memberships.extend(gate_util.read_jsonl(folder / "memberships.jsonl"))
        partitions.append(gate_util.read_jsonl(folder / "partitions.jsonl"))
    require(partitions[0] == partitions[1], "Six-group membership changed between stages.")
    p = pd.concat([x[0] for x in frames], ignore_index=True)
    u = pd.concat([x[1] for x in frames], ignore_index=True)
    check_coverage(p, u, [0, 1, 2])
    overlap = membership_checks(p, u, memberships, partitions[0])
    gate_util.recheck_artifacts(bound)
    return p, u, configs, bound, overlap


def check_coverage(pred, units, rotations, expected_units=UNITS):
    """Independently require complete finite paired rows across every arm and rotation."""
    expected = {(s, f, r, a) for s, f in expected_units for r in rotations for a in ARMS}
    require(len(units) == len(expected) and not units.duplicated(KEY).any()
            and set(map(tuple, units[KEY].to_numpy())) == expected, "Incomplete/duplicate fitting records.")
    require(set(units.record_kind) == {"rotation_fit"}, "Non-fitting records mixed into rotations.")
    require(not pred.duplicated(KEY + ["SampleID"]).any()
            and set(map(tuple, pred[KEY].drop_duplicates().to_numpy())) == expected, "Incomplete/duplicate predictions.")
    require(np.isfinite(pred[["age", "pred"]].to_numpy()).all(), "Non-finite prediction/age.")
    require(pred[["SampleID", "cohort"]].notna().all().all(), "Missing sample/cohort identifier.")
    for _, group in pred.groupby(["seed", "fold"]):
        baseline = None
        for _, part in group.groupby(["rotation", "arm"]):
            values = part.sort_values("SampleID")[["SampleID", "cohort", "age"]].reset_index(drop=True)
            require(not values.SampleID.eq("").any() and not values.cohort.eq("").any(), "Empty identifier.")
            if baseline is None:
                baseline = values
            require(values.equals(baseline), "Scoring IDs/cohorts/ages differ across rotations/arms.")


def audit_frames(pred, units, summary, rotations):
    """Reuse metric arithmetic per rotation, retaining the runner's rotation summaries."""
    check_coverage(pred, units, rotations)
    selection_metadata(units)
    require(not summary.duplicated(["rotation", "arm"]).any()
            and set(map(tuple, summary[["rotation", "arm"]].to_numpy())) == {(r, a) for r in rotations for a in ARMS},
            "Incomplete/extra rotation summaries.")
    for rotation in rotations:
        selected = [frame[frame.rotation == rotation] for frame in (pred, units, summary)]
        report, _, _ = metric_audit(
            {"arms": list(ARMS), "seeds": [0, 1, 2], "folds": list(range(5)), "rotations": [rotation]},
            tuple(records(frame) for frame in selected), unit_atol=1e-9, summary_atol=1e-9)
        require(report["valid"], "Recomputed fitting metric differs.")


def selection_metadata(units):
    """Require native convergence and checkpoint diagnostics without assuming success."""
    def integer(value, minimum, maximum, label):
        """Accept a finite integral count within its specified inclusive range."""
        require(np.isfinite(value) and value == int(value) and minimum <= value <= maximum, "Invalid "+label)
    for row in units.to_dict("records"):
        if row["arm"].startswith("enet__"):
            require(np.isfinite(row["alpha"]) and row["alpha"] > 0, "Invalid selected native alpha.")
            for field, lower, upper in (("best_alpha_index", 0, 39), ("n_nonzero", 0, 2000),
                                         ("chosen_iters", 0, 2000), ("path_not_converged", 0, 40)):
                integer(row[field], lower, upper, field)
            require(str(row["chosen_converged"]).lower() in {"true", "false"}, "Invalid convergence boolean.")
            require(np.isfinite([row["chosen_rel_gap"], row["path_max_rel_gap"]]).all()
                    and row["chosen_rel_gap"] <= row["path_max_rel_gap"] + 1e-12, "Invalid convergence gap diagnostics.")
            if row["arm"] == "enet__sel_pooled_mse":
                require(row["n_nonzero"] == row["n_S"], "Original native support count differs.")
        else:
            integer(row["epochs_run"], 1, 1000000, "epochs_run")
            for field in ("best_epoch", "best_epoch_pooled", "best_epoch_cohort"):
                integer(row[field], -1, row["epochs_run"]-1, field)
            selected = "best_epoch_pooled" if row["selector"] == "sel_pooled" else "best_epoch_cohort"
            require(row["best_epoch"] == row[selected], "Selected epoch alias differs.")
            require(np.isfinite([row[k] for k in ("val_mae", "val_mae_pooled", "val_mae_cohort")]).all(),
                    "Non-finite validation checkpoint diagnostics.")
    for _, group in units[~units.arm.str.startswith("enet__")].groupby(["seed", "fold", "rotation", "base_model"]):
        for field in ("epochs_run", "best_epoch_pooled", "best_epoch_cohort"):
            require(group[field].nunique() == 1, "Selector trajectory metadata differs.")


def membership_checks(pred, units, memberships, partitions):
    """Check recorded full-refit partitions and CpG sets; report cross-rotation overlaps."""
    parts = {(x["seed"], x["fold"]): x for x in partitions}
    members = {(x["seed"], x["fold"], x["rotation"]): x for x in memberships}
    require(len(parts) == len(partitions) == 15 and set(parts) == UNITS, "Incomplete/duplicate partitions.")
    require(len(members) == len(memberships) == 45 and set(members) == {(s, f, r) for s, f in UNITS for r in range(3)},
            "Incomplete/duplicate memberships.")
    indexed = units.set_index(KEY); sets, overlaps = {}, []
    for (seed, fold), part in parts.items():
        rows, ids, cohorts, hold = (part[k] for k in ("outer_train_rows", "sample_ids", "cohorts", "hold"))
        require(rows == sorted(set(rows)) and len(rows) == len(ids) == len(cohorts) == len(hold)
                and len(set(ids)) == len(ids) and set(hold) == set(range(6)), "Invalid six-group membership.")
        row_meta = dict(zip(rows, zip(ids, cohorts)))
        cohort_group = {}
        for cohort, group in zip(cohorts, hold):
            require(cohort not in cohort_group or cohort_group[cohort] == group, "Cohort crosses groups.")
            cohort_group[cohort] = group
        for rotation in range(3):
            m = members[seed, fold, rotation]
            expected = {"fit_rows": [i for i, g in zip(rows, hold) if g not in (1, VALIDATION[rotation])],
                        "validation_rows": [i for i, g in zip(rows, hold) if g == VALIDATION[rotation]],
                        "scoring_rows": [i for i, g in zip(rows, hold) if g == 1]}
            require(all(m[k] == v and v for k, v in expected.items()), "Incorrect rotation partition.")
            screen, support, outside = (m[k] for k in ("screen_cpgs", "support_positions", "outside_positions"))
            require(len(screen) == len(set(screen)) == len(m["screen_global_columns"]) == 2000, "Screen incomplete.")
            require(len(set(m["screen_global_columns"])) == 2000 and support == sorted(set(support))
                    and outside == sorted(set(outside)) and not set(support) & set(outside)
                    and set(support) | set(outside) == set(range(2000)), "Invalid S/O partition.")
            require(min(len(support), len(outside), len(expected["fit_rows"]) - 1) >= 16, "Unsupported rank16.")
            sets[seed, fold, rotation] = {"screen": set(screen), "S": {screen[i] for i in support}, "O": {screen[i] for i in outside}}
            hashes = {"screen_cpg_sha256": gate_util.ordered_hash(screen),
                      "cpg_sha256_S": gate_util.ordered_hash([screen[i] for i in support])[:16],
                      "cpg_sha256_O": gate_util.ordered_hash([screen[i] for i in outside])[:16],
                      "inner_group_sha256": gate_util.int64_array_hash(itertools.chain.from_iterable(zip(rows, hold)), (len(rows), 2))}
            cf = m["crossfit"]
            require(len(cf) == len(expected["fit_rows"]) and set(cf) == set(range(5)), "Invalid crossfit partition.")
            counts = {"n_fit": len(expected["fit_rows"]), "n_val": len(expected["validation_rows"]),
                      "n_score": len(expected["scoring_rows"]), "n_S": len(support), "n_O": len(outside),
                      "n_val_cohorts": len({row_meta[i][1] for i in expected["validation_rows"]}),
                      "n_score_cohorts": len({row_meta[i][1] for i in expected["scoring_rows"]})}
            require(all(m[k] == value for k, value in counts.items()), "Recorded partition counts differ.")
            hashes["crossfit_sha256"] = gate_util.int64_array_hash(cf, (len(cf),))
            for field, which in (("fit_rows_sha256", "fit_rows"), ("val_rows_sha256", "validation_rows"), ("score_rows_sha256", "scoring_rows")):
                hashes[field] = gate_util.ordered_hash([row_meta[i][0] for i in expected[which]])
            require(all(m[k] == v for k, v in hashes.items()), "Membership hash differs.")
            for field in ("fill_sha256", "center_sha256", "scale_sha256", "alpha_path_sha256"):
                gate_util.sha(m[field], field)
            shared = set(m) - {"seed", "fold", "rotation", "fit_rows", "validation_rows", "scoring_rows", "screen_global_columns",
                               "screen_cpgs", "support_positions", "outside_positions", "crossfit"}
            initial_bases = set()
            for arm in ARMS:
                row = indexed.loc[(seed, fold, rotation, arm)]
                require(all(gate_util.exact_value(row[k], m[k], k) for k in shared), "Units/membership metadata differs.")
                require(row.validation_group == VALIDATION[rotation] and row.scoring_group == 1, "Wrong group labels.")
                require(row.n_S == len(support) and row.n_O == len(outside), "Support counts differ.")
                if not arm.startswith("enet__"):
                    initial_bases.add(row.initial_base_sha256)
                    # The exact seed is checked against rotation zero below; avoid importing a model module.
                    require(row.mseed == indexed.loc[(seed, fold, 0, arm)].mseed, "Model seed changes with rotation.")
                    extra = 0 if arm.startswith("mlp_S__") else 16
                    require(row.q == extra and row.n_inputs == len(support)+extra
                            and row.n_params == 257*len(support)+16770+257*extra, "Changed rank/model capacity.")
                    for field in ("initial_state_sha256", "initial_base_sha256", "selected_state_sha256"):
                        gate_util.sha(row[field], field)
                    if row.best_epoch == -1:
                        require(row.selected_state_sha256 == row.initial_state_sha256, "Initial checkpoint hash changed.")
            require(len(initial_bases) == 1, "Shared base initialization differs within rotation.")
            observed = pred[(pred.seed == seed) & (pred.fold == fold) & (pred.rotation == rotation)]
            actual = observed[["SampleID", "cohort"]].drop_duplicates().set_index("SampleID").cohort.to_dict()
            require(actual == {row_meta[i][0]: row_meta[i][1] for i in expected["scoring_rows"]}, "Scoring membership differs.")
            for trajectory in ("mlp_S", "mlp_S_pc_out", "mlp_S_pc_in"):
                a, b = [indexed.loc[(seed, fold, rotation, trajectory+"__sel_"+selector)] for selector in ("pooled", "cohort")]
                require(a.initial_state_sha256 == b.initial_state_sha256, "Selector initialization differs.")
                if a.best_epoch == b.best_epoch:
                    require(a.selected_state_sha256 == b.selected_state_sha256, "Same-epoch selected states differ.")
                    x, y = [observed[observed.arm == trajectory+"__sel_"+selector].sort_values("SampleID").pred.to_numpy()
                            for selector in ("pooled", "cohort")]
                    require(np.array_equal(x, y), "Same-epoch selected predictions differ.")
        for r1, r2 in itertools.combinations(range(3), 2):
            for subset in ("screen", "S", "O"):
                a, b = sets[seed, fold, r1][subset], sets[seed, fold, r2][subset]
                overlaps.append({"seed": seed, "fold": fold, "rotation_a": r1, "rotation_b": r2,
                                 "subset": subset, "n_a": len(a), "n_b": len(b), "intersection": len(a & b),
                                 "jaccard": len(a & b) / len(a | b), "fraction_a": len(a & b) / len(a), "fraction_b": len(a & b) / len(b)})
    return pd.DataFrame(overlaps)


def recompute(pred):
    """Compute sample and equal-cohort MAE independently from saved age predictions."""
    p = pred.assign(abs_error=(pred.pred - pred.age).abs())
    key = ["seed", "fold", "view", "arm"]
    cohort = p.groupby(key + ["cohort"], sort=False).agg(cohort_mae=("abs_error", "mean"), n_samples=("SampleID", "size")).reset_index()
    units = p.groupby(key, sort=False).agg(score_mae=("abs_error", "mean"), n_score=("SampleID", "size")).reset_index()
    cm = cohort.groupby(key, sort=False).agg(score_mae_cohort=("cohort_mae", "mean"), n_score_cohorts=("cohort", "size")).reset_index()
    return units.merge(cm, on=key, validate="one_to_one"), cohort


def independent_ensemble(pred, units, expected_units=UNITS):
    """Require all rotations, align by identity and average saved AGE predictions only."""
    check_coverage(pred, units, [0, 1, 2], expected_units)
    key = ["seed", "fold", "arm", "SampleID", "cohort", "age"]
    wide = pred.pivot(index=key, columns="rotation", values="pred").sort_index()
    require(list(wide.columns) == [0, 1, 2] and not wide.isna().any().any(), "Missing ensemble constituent.")
    values = wide.to_numpy(dtype=np.float64)
    # Explicit arithmetic gives an implementation independent of the runner's column-stack mean.
    average = (values[:, 0] + values[:, 1] + values[:, 2]) / 3.0
    output = wide.reset_index()[key].assign(pred=average, view="ensemble")
    dispersion = wide.reset_index()[key].assign(prediction_sd=np.std(values, axis=1, ddof=0),
                                                prediction_range=np.ptp(values, axis=1))
    return output, dispersion


def verify_ensemble(pred, units, saved_pred, saved_units, summary, expected_units=UNITS):
    """Compare separate completed ensemble artifacts against independent arithmetic."""
    expected, dispersion = independent_ensemble(pred, units, expected_units)
    key = ["seed", "fold", "arm", "SampleID"]
    require(not saved_pred.duplicated(key).any() and len(saved_pred) == len(expected), "Duplicate/missing ensemble predictions.")
    a, b = (x.set_index(key).sort_index() for x in (expected, saved_pred))
    require(a.index.equals(b.index) and a[["cohort", "age"]].equals(b[["cohort", "age"]]), "Ensemble sample metadata differs.")
    np.testing.assert_allclose(a.pred, b.pred, rtol=0, atol=1e-12)
    require(set(saved_pred.record_kind) == set(saved_units.record_kind) == {"ensemble"}, "Wrong ensemble record kind.")
    require("rotation" not in saved_units and "n_S" not in saved_units and "n_params" not in saved_units,
            "Ensemble incorrectly presents a single fitting rotation/dimension.")
    expected_keys = {(s, f, arm) for s, f in expected_units for arm in ARMS}
    require(not saved_units.duplicated(["seed", "fold", "arm"]).any()
            and set(map(tuple, saved_units[["seed", "fold", "arm"]].to_numpy())) == expected_keys,
            "Incomplete ensemble output records.")
    require((saved_units.constituent_models == 3).all(), "Wrong constituent count.")
    for row in saved_units.itertuples():
        require(json.loads(row.constituent_rotations) == [0, 1, 2], "Wrong constituent rotations.")
        np.testing.assert_allclose(json.loads(row.ensemble_weights), [1/3]*3, rtol=0, atol=0)
        source = units[(units.seed == row.seed) & (units.fold == row.fold) & (units.arm == row.arm)].set_index("rotation")
        for field, original, numeric in (("original_MSE_support_sizes_by_rotation", "n_S", int),
                                         ("parameter_counts_by_rotation", "n_params", int)):
            require(json.loads(getattr(row, field)) == {str(r): numeric(source.loc[r, original]) for r in range(3)},
                    "Ensemble constituent dimensions differ.")
        if row.arm.startswith("enet__"):
            require(json.loads(row.selected_alpha_by_rotation) == {str(r): float(source.loc[r, "alpha"]) for r in range(3)}
                    and json.loads(row.selected_enet_nonzero_by_rotation) == {str(r): int(source.loc[r, "n_nonzero"]) for r in range(3)},
                    "Ensemble native selector metadata differs.")
        else:
            require(json.loads(row.selected_epoch_by_rotation) == {str(r): int(source.loc[r, "best_epoch"]) for r in range(3)},
                    "Ensemble checkpoint metadata differs.")
    recomputed, cohorts = recompute(expected)
    check = saved_units.set_index(["seed", "fold", "arm"]).sort_index()
    actual = recomputed.set_index(["seed", "fold", "arm"]).sort_index()
    np.testing.assert_allclose(check[list(METRICS)], actual[list(METRICS)], rtol=0, atol=1e-9)
    require(check[["n_score", "n_score_cohorts"]].equals(actual[["n_score", "n_score_cohorts"]]), "Ensemble scoring counts differ.")
    for metric in METRICS:
        stats = actual.groupby("arm")[metric].agg(["mean", "std"]).sort_index()
        reported = summary.set_index("arm").sort_index()
        require(reported.index.equals(stats.index) and (reported.n_units == len(expected_units)).all(), "Ensemble summary coverage differs.")
        np.testing.assert_allclose(stats, reported[[metric+"_mean", metric+"_std"]], rtol=0, atol=1e-9)
    return expected, dispersion


def contrasts(unit_metrics, cohorts):
    """Implement fixed matched, historical, ensemble-change and interaction contrasts."""
    specifications = []
    for view in ("r0", "r1", "r2", "ensemble"):
        for selector in ("pooled", "cohort"):
            arm = f"mlp_S_pc_out__sel_{selector}"
            enet = "enet__sel_cohort_mae" if selector == "cohort" else "enet__sel_pooled_mae"
            for reference in (f"mlp_S__sel_{selector}", f"mlp_S_pc_in__sel_{selector}", enet, "enet__sel_pooled_mse"):
                specifications.append(("matched_or_native_reference", view, arm, view, reference))
            specifications.append(("original_pooled_MLP_reference", view, arm, "r0", "mlp_S__sel_pooled"))
        specifications.append(("pooled_MLP_same_view_reference", view, "mlp_S_pc_out__sel_cohort", view, "mlp_S__sel_pooled"))
    for arm in ARMS:
        for view in ("r0", "r1", "r2"):
            specifications.append(("ensemble_minus_constituent", "ensemble", arm, view, arm))
    idx = unit_metrics.set_index(["seed", "fold", "view", "arm"]).sort_index()
    ci = cohorts.set_index(["seed", "fold", "view", "arm", "cohort"]).sort_index()
    paired, contributions = [], []
    for kind, av, arm, bv, ref in specifications:
        for seed, fold in sorted(UNITS):
            a, b = idx.loc[(seed, fold, av, arm)], idx.loc[(seed, fold, bv, ref)]
            info = {"contrast": kind, "arm_view": av, "arm": arm, "reference_view": bv, "reference": ref, "seed": seed, "fold": fold}
            paired.append({**info, **{"delta_"+m: a[m]-b[m] for m in METRICS}})
            ca, cb = ci.loc[(seed, fold, av, arm)], ci.loc[(seed, fold, bv, ref)]
            require(set(ca.index) == set(cb.index), "Paired cohort coverage differs.")
            for cohort in ca.index:
                delta = ca.loc[cohort, "cohort_mae"] - cb.loc[cohort, "cohort_mae"]
                contributions.append({**info, "cohort": cohort, "cohort_mae_difference": delta,
                                      "primary_mean_contribution": delta / (15 * len(ca)),
                                      "within_seed_mean_contribution": delta / (5 * len(ca))})
    paired = pd.DataFrame(paired)
    for selector in ("pooled", "cohort"):
        outside = f"mlp_S_pc_out__sel_{selector}"
        for control in (f"mlp_S__sel_{selector}", f"mlp_S_pc_in__sel_{selector}"):
            for seed, fold in sorted(UNITS):
                def change(arm, metric):
                    """Return a within-unit ensemble-minus-r0 change."""
                    return idx.loc[(seed, fold, "ensemble", arm), metric] - idx.loc[(seed, fold, "r0", arm), metric]
                paired.loc[len(paired)] = {"contrast": "ensemble_change_difference_in_differences", "arm_view": "ensemble-minus-r0",
                                          "arm": outside, "reference_view": "ensemble-minus-r0", "reference": control,
                                          "seed": seed, "fold": fold,
                                          **{"delta_"+m: change(outside, m)-change(control, m) for m in METRICS}}
                ca = ci.loc[(seed, fold, "ensemble", outside)]
                info = paired.iloc[-1][["contrast", "arm_view", "arm", "reference_view", "reference", "seed", "fold"]].to_dict()
                for cohort in ca.index:
                    delta = (ci.loc[(seed, fold, "ensemble", outside, cohort), "cohort_mae"]
                             - ci.loc[(seed, fold, "r0", outside, cohort), "cohort_mae"]
                             - ci.loc[(seed, fold, "ensemble", control, cohort), "cohort_mae"]
                             + ci.loc[(seed, fold, "r0", control, cohort), "cohort_mae"])
                    contributions.append({**info, "cohort": cohort, "cohort_mae_difference": delta,
                                          "primary_mean_contribution": delta/(15*len(ca)), "within_seed_mean_contribution": delta/(5*len(ca))})
    group = ["contrast", "arm_view", "arm", "reference_view", "reference"]
    summaries = []
    for keys, g in paired.groupby(group, sort=False):
        row = dict(zip(group, keys), n_units=len(g))
        for metric in METRICS:
            column = "delta_"+metric
            row[column+"_mean"] = g[column].mean()
            row[column+"_wins"] = int((g[column] < 0).sum())
            row[column+"_losses"] = int((g[column] > 0).sum())
            for seed in range(3): row[column+f"_seed{seed}"] = g[g.seed == seed][column].mean()
        summaries.append(row)
    summaries, contributions = pd.DataFrame(summaries), pd.DataFrame(contributions)
    summed = contributions.groupby(group).primary_mean_contribution.sum().sort_index()
    np.testing.assert_allclose(summed, summaries.set_index(group).sort_index().delta_score_mae_cohort_mean, rtol=0, atol=1e-12)
    return paired, summaries, contributions


def ensemble_chronology(prior, config):
    """Require saved UTC evidence that a passing fitting audit preceded generation."""
    require(prior.get("schema") == FIT_SCHEMA and prior.get("valid") is True and prior.get("fitting_record_count") == 405,
            "Prior full fitting audit did not pass.")
    require(utc(prior["created_at_utc"]) <= utc(config["created_at"]) <= utc(config["completed_at"]),
            "Final fitting-status audit must precede offline ensemble generation.")


def main():
    """Publish an audit only after all guarded evidence and arithmetic checks pass."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("fitting", "ensemble"))
    for flag in ("r0-run", "r12-run", "e4-run", "r0-gate", "r12-status", "source-manifest", "source-root", "output-dir", "ensemble-run", "fitting-audit"):
        parser.add_argument("--"+flag, type=Path)
    for flag in ("r0-gate-sha256", "r12-status-sha256", "source-manifest-sha256", "expected-script-sha256", "fitting-audit-sha256"):
        parser.add_argument("--"+flag)
    parser.add_argument("--self-check-only", action="store_true")
    args = parser.parse_args()
    if args.self_check_only:
        self_check(); return
    required = ("mode", "r0_run", "r12_run", "e4_run", "r0_gate", "r0_gate_sha256", "r12_status", "r12_status_sha256",
                "source_manifest", "source_manifest_sha256", "source_root", "expected_script_sha256", "output_dir")
    require(all(getattr(args, k) is not None for k in required), "Missing explicit completion/provenance inputs.")
    guard_path(args.output_dir)
    require(not args.output_dir.exists() and args.output_dir.resolve().is_relative_to(REPO / "reports"), "Choose a new report directory.")
    prior, prior_descriptor = None, None
    if args.mode == "ensemble":
        require(args.fitting_audit is not None and args.fitting_audit_sha256 and args.ensemble_run is not None, "Need pinned prior fitting audit and ensemble folder.")
        prior, prior_descriptor = read_json(args.fitting_audit, args.fitting_audit_sha256)
        require(prior.get("schema") == FIT_SCHEMA and prior.get("valid") is True
                and prior.get("fitting_record_count") == 405, "Prior full fitting audit did not pass.")
    pred, units, configs, bound, overlap = load_fitting(args)
    report = {"schema": FIT_SCHEMA if args.mode == "fitting" else "e7-completed-ensemble-analysis-v1", "valid": True,
              "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "fitting_record_count": len(units),
              "prediction_rows": len(pred), "bound_artifacts": bound, "source_sha256": configs[0]["source_sha256"],
              "r0_gate_sha256": args.r0_gate_sha256, "auditor_sha256": gate_util.safe_file(__file__)[1]["sha256"],
              "limitations": "Recorded provenance and arithmetic only; overlapping development units; no CIs or new pass rule. Retry budget beyond these two statuses remains the sole launcher's ledger responsibility."}
    auditor_sources = {**gate_util.auditor_hashes(), Path(__file__).name: report["auditor_sha256"]}
    report["auditor_source_sha256"] = auditor_sources
    outputs = {"membership_overlaps.csv": overlap}
    if args.mode == "ensemble":
        require(prior["source_sha256"] == report["source_sha256"] and prior["r0_gate_sha256"] == args.r0_gate_sha256,
                "Prior fitting audit refers to a different source/gate.")
        require(prior.get("auditor_source_sha256") == auditor_sources, "Independent audit code changed between modes.")
        identity = lambda artifacts: sorted((a["sha256"], a["size_bytes"]) for a in artifacts)
        require(identity(prior["bound_artifacts"]) == identity(bound), "Current constituent/evidence/source bytes differ from prior fitting audit.")
        bound.append(prior_descriptor)
        ec, ed = read_json(args.ensemble_run / "config.json")
        require(ec.get("status") == "complete" and ec.get("stage") == "ensemble" and ec.get("new_model_fits") == 0,
                "Ensemble artifact is incomplete or includes fitting.")
        ensemble_chronology(prior, ec)
        require(ec.get("source_sha256") == report["source_sha256"] and ec.get("script_sha256") == args.expected_script_sha256,
                "Ensemble source differs from fitting lineage.")
        require(ec.get("fitting_record_count") == 405 and ec.get("ensemble_record_count") == ec.get("completed_arm_units") == 135,
                "Ensemble coverage differs.")
        require(ec.get("proposal_sha256") == gate_util.PROPOSAL_SHA and ec.get("arms") == list(ARMS)
                and ec.get("constituent_rotations") == [0, 1, 2], "Changed ensemble scope.")
        expected_stage_hashes = [{x["relative_path"]: x["sha256"] for x in bound if x.get("scope") == stage} for stage in ("r0", "r12")]
        require(sorted(ec.get("input_stages", {}).values(), key=lambda x: x["config.json"]) == sorted(expected_stage_hashes, key=lambda x: x["config.json"]),
                "Ensemble inputs differ from currently audited stage bytes.")
        ensemble_bound = gate_util.artifact_set(args.ensemble_run, ENSEMBLE_FILES, "ensemble")
        ep, eu, es = (read_frame(args.ensemble_run / name) for name in ("predictions.csv.gz", "units.csv", "summary.csv"))
        require(len(ep) == ec.get("prediction_rows"), "Ensemble config prediction count differs.")
        calculated, dispersion = verify_ensemble(pred, units, ep, eu, es)
        all_predictions = pd.concat([pred.assign(view="r"+pred.rotation.astype(str)).drop(columns="rotation"), calculated], ignore_index=True)
        metrics, cohorts = recompute(all_predictions)
        pairs, summaries, contributions = contrasts(metrics, cohorts)
        outputs.update({"recomputed_units.csv": metrics, "cohort_errors.csv": cohorts, "paired_units.csv": pairs,
                        "paired_summary.csv": summaries, "cohort_contributions.csv": contributions,
                        "prediction_dispersion.csv": dispersion, "rotation_metadata.csv": units})
        arm_means = metrics.groupby(["view", "arm"])[list(METRICS)].mean().add_suffix("_mean")
        for seed in range(3):
            arm_means = arm_means.join(metrics[metrics.seed == seed].groupby(["view", "arm"])[list(METRICS)].mean().add_suffix(f"_seed{seed}"))
        outputs["arm_summary.csv"] = arm_means.reset_index()
        outputs["dispersion_by_unit.csv"] = dispersion.groupby(["seed", "fold", "arm"])[["prediction_sd", "prediction_range"]].mean().reset_index()
        report.update(ensemble_record_count=len(eu), ensemble_prediction_rows=len(ep), fitting_audit_sha256=args.fitting_audit_sha256,
                      independent_age_ensemble_verified=True)
        bound.extend(ensemble_bound)
    gate_util.recheck_artifacts(bound)
    require(auditor_sources == {**gate_util.auditor_hashes(), Path(__file__).name: gate_util.safe_file(__file__)[1]["sha256"]},
            "Independent auditor sources changed during analysis.")
    args.output_dir.mkdir(parents=True)
    for name, frame in outputs.items(): frame.to_csv(args.output_dir / name, index=False, mode="x")
    name = "fitting_audit.json" if args.mode == "fitting" else "audit.json"
    (args.output_dir / name).write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(json.dumps({"valid": True, "mode": args.mode, "report": str(args.output_dir/name),
                      "sha256": gate_util.safe_file(args.output_dir/name)[1]["sha256"]}))


def synthetic_tables():
    """Generate all 405/135 records with known age-space means and unequal cohorts."""
    predictions, unit_rows, memberships, partitions, ensemble_rows = [], [], [], [], []
    digest = lambda value: hashlib.sha256(str(value).encode()).hexdigest()
    for seed, fold in sorted(UNITS):
        ids = [f"toy_{seed}_{fold}_{i:02d}" for i in range(36)]
        hold = [i//6 for i in range(36)]
        cohorts = [f"c{g}" if g != 1 else ("large" if i < 10 else "small") for i, g in enumerate(hold)]
        partitions.append({"seed": seed, "fold": fold, "outer_train_rows": list(range(36)),
                           "sample_ids": ids, "cohorts": cohorts, "hold": hold})
        for rotation in range(3):
            fit = [i for i, g in enumerate(hold) if g not in (1, VALIDATION[rotation])]
            val, score = [i for i, g in enumerate(hold) if g == VALIDATION[rotation]], list(range(6, 12))
            columns = list(range(10*rotation, 2000+10*rotation))
            screen = [f"cg{i:08d}" for i in columns]
            S, O = list(range(32+rotation)), list(range(32+rotation, 2000))
            cf = [i % 5 for i in range(len(fit))]
            common = {"seed": seed, "fold": fold, "rotation": rotation, "record_kind": "rotation_fit",
                      "validation_group": VALIDATION[rotation], "scoring_group": 1,
                      "n_fit": len(fit), "n_val": len(val), "n_score": len(score), "n_val_cohorts": len({cohorts[i] for i in val}),
                      "n_score_cohorts": 2, "n_S": len(S), "n_O": len(O), "y_mean": 1.0, "y_sd": 2.0,
                      "screen_cpg_sha256": gate_util.ordered_hash(screen),
                      "cpg_sha256_S": gate_util.ordered_hash([screen[i] for i in S])[:16],
                      "cpg_sha256_O": gate_util.ordered_hash([screen[i] for i in O])[:16],
                      "inner_group_sha256": gate_util.int64_array_hash(itertools.chain.from_iterable(zip(range(36), hold)), (36, 2)),
                      "crossfit_sha256": gate_util.int64_array_hash(cf, (len(cf),)),
                      "fit_rows_sha256": gate_util.ordered_hash([ids[i] for i in fit]),
                      "val_rows_sha256": gate_util.ordered_hash([ids[i] for i in val]),
                      "score_rows_sha256": gate_util.ordered_hash([ids[i] for i in score]),
                      **{k: digest((k, seed, fold, rotation)) for k in ("fill_sha256", "center_sha256", "scale_sha256", "alpha_path_sha256")}}
            memberships.append({**common, "fit_rows": fit, "validation_rows": val, "scoring_rows": score,
                                "screen_global_columns": columns, "screen_cpgs": screen, "support_positions": S,
                                "outside_positions": O, "crossfit": cf})
            for a, arm in enumerate(ARMS):
                native = arm.startswith("enet__")
                extra = 0 if native or arm.startswith("mlp_S__") else 16
                trajectory, selector = arm.split("__")
                errors = []
                for i in score:
                    age = float(25+i)
                    bias = .03*a + .02*seed + .001*fold + .01*(i-6)
                    value = age+bias+(-2, 1, 1)[rotation]
                    predictions.append({"seed": seed, "fold": fold, "rotation": rotation, "arm": arm,
                                        "SampleID": ids[i], "cohort": cohorts[i], "age": age, "pred": value})
                    errors.append((cohorts[i], abs(value-age)))
                    if rotation == 0:
                        ensemble_rows.append({"seed": seed, "fold": fold, "arm": arm, "SampleID": ids[i],
                                              "cohort": cohorts[i], "age": age, "pred": age+bias, "record_kind": "ensemble"})
                unit_rows.append({**common, "arm": arm, "base_model": trajectory, "selector": selector,
                                  "n_inputs": 2000 if native else len(S)+extra,
                                  "n_params": 2001 if native else 257*len(S)+16770+257*extra,
                                  "q": extra, "mseed": seed*100+fold, "best_epoch": 2 if selector == "sel_pooled" else 3,
                                  "epochs_run": 5, "best_epoch_pooled": 2, "best_epoch_cohort": 3,
                                  "val_mae": 4.0, "val_mae_pooled": 4.0, "val_mae_cohort": 4.0,
                                  "n_nonzero": len(S), "alpha": .1+.01*a+.001*rotation,
                                  "best_alpha_index": 7, "chosen_iters": 40, "chosen_converged": not (seed == 1 and fold == 2),
                                  "chosen_rel_gap": 1e-5, "path_max_rel_gap": 1e-4, "path_not_converged": 1,
                                  "initial_state_sha256": digest((seed, fold, rotation, trajectory)),
                                  "initial_base_sha256": digest((seed, fold, rotation)),
                                  "selected_state_sha256": digest((seed, fold, rotation, arm)),
                                  "score_mae": np.mean([x[1] for x in errors]),
                                  "score_mae_cohort": np.mean([np.mean([v for c, v in errors if c == cohort]) for cohort in ("large", "small")])})
    p, u, ep = pd.DataFrame(predictions), pd.DataFrame(unit_rows), pd.DataFrame(ensemble_rows)
    summary = u.groupby(["rotation", "arm"])[list(METRICS)].agg(["mean", "std"])
    summary.columns = ["_".join(x) for x in summary.columns]
    summary["n_units"] = 15
    eu, _ = recompute(ep.assign(view="ensemble"))
    eu = eu.drop(columns="view").assign(record_kind="ensemble", constituent_models=3,
                                         constituent_rotations="[0,1,2]", ensemble_weights=json.dumps([1/3]*3))
    for index, row in eu.iterrows():
        source = u[(u.seed == row.seed) & (u.fold == row.fold) & (u.arm == row.arm)].set_index("rotation")
        for field, original, convert in (("original_MSE_support_sizes_by_rotation", "n_S", int),
                                         ("parameter_counts_by_rotation", "n_params", int),
                                         ("selected_alpha_by_rotation", "alpha", float),
                                         ("selected_enet_nonzero_by_rotation", "n_nonzero", int),
                                         ("selected_epoch_by_rotation", "best_epoch", int)):
            eu.loc[index, field] = json.dumps({str(r): convert(source.loc[r, original]) for r in range(3)})
    es = eu.groupby("arm")[list(METRICS)].agg(["mean", "std"])
    es.columns = ["_".join(x) for x in es.columns]; es["n_units"] = 15
    return p, u, summary.reset_index(), memberships, partitions, ep, eu, es.reset_index()


def self_check():
    """Exercise full-shaped pure synthetic arithmetic and reject adverse cases; no fits."""
    import copy
    import tempfile
    p, u, summary, members, parts, ep, eu, es = synthetic_tables()
    audit_frames(p, u, summary, [0, 1, 2])
    overlap = membership_checks(p, u, members, parts)
    require(len(overlap) == 135, "Overlap table coverage differs.")
    example = overlap[(overlap.seed == 0) & (overlap.fold == 0) & (overlap.rotation_a == 0)
                      & (overlap.rotation_b == 1) & (overlap.subset == "S")].iloc[0]
    require(example.intersection == 22 and example.jaccard == 22/43, "Known membership overlap differs.")
    calculated, dispersion = verify_ensemble(p, u, ep, eu, es)
    metrics, cohorts = recompute(pd.concat([p.assign(view="r"+p.rotation.astype(str)).drop(columns="rotation"), calculated]))
    paired, summaries, contributions = contrasts(metrics, cohorts)
    require(len(u) == 405 and len(eu) == 135 and len(calculated) == 810, "Toy coverage differs.")
    require((u.groupby(["seed", "fold", "arm"]).score_mae.mean().to_numpy() >
             eu.set_index(["seed", "fold", "arm"]).sort_index().score_mae.to_numpy()+.5).all(), "Toy fails to distinguish mean errors from prediction averaging.")
    require(len(paired[paired.contrast == "ensemble_change_difference_in_differences"]) == 60, "Missing fixed difference-in-differences.")
    failures = []
    def rejects(label, call):
        """Require each independently introduced corruption to raise."""
        try:
            call()
        except (ValueError, AssertionError, KeyError, TypeError):
            failures.append(label)
        else:
            raise AssertionError("accepted corruption: "+label)
    rejects("missing rotation", lambda: independent_ensemble(p[p.rotation != 2], u[u.rotation != 2]))
    rejects("duplicate fitting record", lambda: check_coverage(p, pd.concat([u, u.iloc[:1]]), [0, 1, 2]))
    rejects("duplicate prediction", lambda: check_coverage(pd.concat([p, p.iloc[:1]]), u, [0, 1, 2]))
    bad = p.copy(); bad.loc[0, "pred"] = np.nan
    rejects("nonfinite prediction", lambda: check_coverage(bad, u, [0, 1, 2]))
    bad = p.copy(); bad.loc[0, "cohort"] = "changed"
    rejects("cohort mismatch", lambda: check_coverage(bad, u, [0, 1, 2]))
    bad = ep.copy(); bad.loc[0, "pred"] += .001
    rejects("incorrect arithmetic ensemble", lambda: verify_ensemble(p, u, bad, eu, es))
    bad = eu.copy(); bad.loc[0, "ensemble_weights"] = "[0.5,0.25,0.25]"
    rejects("unequal ensemble weights", lambda: verify_ensemble(p, u, ep, bad, es))
    bad = eu.copy(); bad.loc[0, "parameter_counts_by_rotation"] = "{}"
    rejects("wrong constituent dimensions", lambda: verify_ensemble(p, u, ep, bad, es))
    bad = eu.copy(); bad.loc[0, "score_mae_cohort"] += .1
    rejects("incorrect ensemble metric", lambda: verify_ensemble(p, u, ep, bad, es))
    rejects("duplicate ensemble record", lambda: verify_ensemble(p, u, ep, pd.concat([eu, eu.iloc[:1]]), es))
    rejects("missing ensemble prediction", lambda: verify_ensemble(p, u, ep.iloc[1:], eu, es))
    wrong = copy.deepcopy(members); wrong[0]["fit_rows"] = wrong[0]["fit_rows"][1:]
    rejects("partial fitting partition", lambda: membership_checks(p, u, wrong, parts))
    wrong = copy.deepcopy(members); wrong[0]["screen_cpgs"][0] = "changed"
    rejects("CpG membership hash drift", lambda: membership_checks(p, u, wrong, parts))
    bad = u.copy(); bad.loc[bad.rotation == 1, "mseed"] += 1
    rejects("rotation seed offset", lambda: membership_checks(p, bad, members, parts))
    rejects("missing native convergence", lambda: selection_metadata(u.drop(columns="chosen_converged")))
    bad = u.copy(); bad.loc[0, "chosen_rel_gap"] = np.inf
    rejects("nonfinite native gap", lambda: selection_metadata(bad))
    bad = u.copy(); bad.loc[~bad.arm.str.startswith("enet__"), "best_epoch"] = 7
    rejects("out-of-trajectory checkpoint", lambda: selection_metadata(bad))
    command = ["python", "draft.py", "--stage", "r12", "--out-tag", "_ac_toy"]
    config = {"status": "complete", "stage": "r12", "command": shlex.join(command), "out_tag": "_ac_toy",
              "created_at": "2020-01-01T00:00:01+00:00", "completed_at": "2020-01-01T00:01:00+00:00"}
    status = {"state": "completed", "returncode": 0, "timed_out": False, "elapsed_seconds": 61., "command": command,
              "started_at": "2020-01-01T00:00:00+00:00", "finished_at": "2020-01-01T00:01:01+00:00",
              "deadline": "2020-01-01T01:00:00+00:00"}
    stage_status(config, status, "r12")
    for field, value in (("state", "running"), ("returncode", 1), ("timed_out", True),
                          ("finished_at", "2019-01-01T00:00:00+00:00")):
        altered = dict(status, **{field: value})
        rejects("launcher "+field, lambda altered=altered: stage_status(config, altered, "r12"))
    rejects("config completion alone", lambda: stage_status(config, {}, "r12"))
    prior = {"schema": FIT_SCHEMA, "valid": True, "fitting_record_count": 405,
             "created_at_utc": "2020-01-01T00:00:00+00:00"}
    ensemble_chronology(prior, config)
    rejects("ensemble predates audit", lambda: ensemble_chronology(dict(prior, created_at_utc="2020-01-01T00:30:00+00:00"), config))
    rejects("failed prior fitting audit", lambda: ensemble_chronology(dict(prior, valid=False), config))
    with tempfile.TemporaryDirectory(prefix="e7_audit_toy_") as directory:
        path = Path(directory)/"artifact.json"; path.write_text("{}")
        _, descriptor = gate_util.safe_file(path)
        gate_util.recheck_artifacts([descriptor])
        path.write_text('{"changed":true}')
        rejects("stale artifact", lambda: gate_util.recheck_artifacts([descriptor]))
    print(json.dumps({"valid": True, "synthetic_only": True, "project_results_read": False, "fits": 0,
                      "fitting_records": len(u), "ensemble_records": len(eu), "paired_contrasts": len(summaries),
                      "unconverged_native_status_preserved": True,
                      "cohort_contributions_reconstruct_primary_means": True, "rejected_corruptions": failures}))


if __name__ == "__main__":
    main()
