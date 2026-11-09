"""E16 resource amendment: unchanged certified active-set reconstruction comparison.

Only the root-owned bounded launcher may run this script on project data.
Preflight reads source/metadata only; generated tests use separate temporary inputs.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import gzip
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import resource
import shlex
import sys
import time

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

REPO = Path(__file__).resolve().parents[1]
PLAN = REPO / "reports/analysis/ac_masked_probe_recovery_active_20261108/PLAN.md"
PLAN_SHA = "cb07f1215e479842b2b4a1e373c654c1d0bd70e78ba36af5ca83acbde20173f9"
RESOURCE_AMENDMENT = REPO / "reports/analysis/ac_masked_probe_recovery_budget_20261108/RESOURCE_WINDOW.md"
RESOURCE_AMENDMENT_SHA = "b0b730a6d510e27cbecc779475e832a62b5f64dddd16793b8066b35d6b4d490d"
PRIOR_RESOURCE_AMENDMENT = REPO / "reports/analysis/ac_masked_probe_recovery_budget_20261108/BUDGET.md"
PRIOR_RESOURCE_AMENDMENT_SHA = "09be63b068fbfe5e134840158b14257caf1409b77a234f507a50c1f4b0c7d449"
CONTINUITY_PARENT_RUNNER_SHA = "32dedb23d2189860c759bbb1e2fb6bf5e50bbe676c2243b5e744a4aaf6d8dbb0"
ACTIVE_HELPER_SHA = "de7115992250a93175cbcac26fe8cbab5df7704693b8999bf599fece5082faa7"
ORIGINAL_PLAN_SHA = "d9fa3e8633430ac9b0da8444dd1cc0be5b5e591ecbac9692f28c569e39631043"
ORIGINAL_RUNNER_SHA = "3b76a97915b0d575d8a4cdfef6aaa3152f654619a97d5d93a2e4f5c6faafa690"
PRIOR_POLISHED_PLAN_SHA = "b69d91ccea9f230d367198d13b34a41d477c362b7126cd0bb414bb255f4d0c18"
PRIOR_POLISHED_HELPER_SHA = "85ed4a8d540e0c26a855fa90a40f6f10b53a86a9f9de00b6d28078a7d6cf742d"
ORIGINAL_HELPER_SHA = "b5588673049a618caa13dfde69ce82221d8310149da8259cc4d79c676a34d0ed"
E14_AUDIT_SHA = "a31014bd9eba227d2dc6391212370ab614458f5866a8744de3df05b245259662"
E14_RUNNER_SHA = "2e4fcb141a04819845d3ea8f5bdf8ab070820c92865ed270e83146173a84c6fa"
E14_HELPER_SHA = "3fcb31102246d81feca19ba278422ff17c24d681f44d644cd4ac3cf16bbfcf9a"
E14_AUDITOR_SHA = "b72e0c07530db9281b47cb8ed3f81505812d0b321c7866f23be9214c463d3768"
E14_PLAN_SHA = "b35d68385e76f005744de4943d75639f4a992e0c8073f05e1655005466a9ae8f"
E14_DEPENDENCIES_SHA = "e70c4caaf2b0fb158c6b208105a52e060daaa01a044b21a116b7c10936092d7c"
INPUT_METADATA_SHA = "77e6aeb1b45e843a064f5f04eba6e2910b20f5d0725009693831c9069353b2c8"
HELPER_NAME = "masked_probe_active_ac"
METHODS = ("real", "rew0", "rew1", "dense", "enet", "pca", "mean")
RIDGE_METHODS = METHODS[:4]
ROLES = ("fit", "validation", "scoring")
N_SCREEN = 2000
N_MASK = 200
EXPECTED_TARGETS = {"full": 2037, "smoke": 277}
EXPECTED_SCORING_VALUES = {"full": 8949640, "smoke": (96 + 86) * 825 * 7}
FILE_NAMES = ("train_common_betas.npy", "train_common_samples.tsv", "train_common_cpgs.txt")


def require(value, message):
    """Stop on a violated structural, provenance or numerical invariant."""
    if not value:
        raise ValueError(message)


def safe_path(value):
    """Reject closed lexical components and symlinks before resolution."""
    path = Path(value).expanduser().absolute()
    require(".." not in path.parts and not {p.lower() for p in path.parts} &
            {"agent", "third_party", "runs_with_test_metrics"} and
            not any(re.fullmatch(r"(?:train_log_.*\.csv|history_.*\.json|q_.*\.log)", p) for p in path.parts),
            "closed or unsafe path")
    require(all(not p.is_symlink() for p in (path, *path.parents)), "symlinked path")
    return path.resolve()


def sha256(path):
    """Hash an explicitly permitted file without retaining its contents."""
    digest = hashlib.sha256()
    with safe_path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def array_hash(value):
    """Bind exact shape, dtype and contiguous bytes, including original NaNs."""
    a = np.ascontiguousarray(value)
    h = hashlib.sha256(json.dumps([list(a.shape), a.dtype.str], separators=(",", ":")).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def mapping_hash(value):
    """Hash canonical finite JSON for source maps and small contracts."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def now():
    """Read the actual UTC time for artifact chronology."""
    return dt.datetime.now(dt.timezone.utc).isoformat()


def write_json(path, value, replace=False):
    """Write finite JSON exclusively, or atomically update owned status files."""
    path = Path(path)
    if replace:
        temporary = path.with_suffix(path.suffix + ".tmp")
        write_json(temporary, value)
        temporary.replace(path)
    else:
        with path.open("x") as f:
            json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
            f.write("\n")


def write_jsonl(path, rows):
    """Create a finite JSON-lines output without replacing earlier evidence."""
    with Path(path).open("x") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")


def write_csv(path, rows):
    """Create one ordered table, optionally compressed, retaining blank metrics."""
    rows = list(rows)
    require(bool(rows), "empty output table: " + str(path))
    fields = list(dict.fromkeys(k for row in rows for k in row))
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "xt", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save_npz(path, arrays, allow_missing=False):
    """Save pickle-free arrays and their exact identities to a new artifact."""
    values = {}
    for key, value in arrays.items():
        require(isinstance(key, str), "non-string array key")
        a = np.asarray(value)
        require(a.dtype.kind in "biufUS", "unsafe array dtype: " + key)
        if a.dtype.kind == "f":
            require(not np.isinf(a).any() and (allow_missing or np.isfinite(a).all()), "invalid array: " + key)
        values[key] = a
    with Path(path).open("xb") as f:
        np.savez_compressed(f, **values)
    return {"path": str(path), "bytes": Path(path).stat().st_size, "sha256": sha256(path),
            "arrays": {k: {"shape": list(a.shape), "dtype": a.dtype.str, "sha256": array_hash(a)} for k, a in values.items()}}


def load_npz(path):
    """Load only numeric or fixed-width string NPZ evidence."""
    with np.load(safe_path(path), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def source_hashes():
    """Bind every scientific dependency, including both immutable prior helpers."""
    original_helper = sha256(Path(__file__).with_name("masked_probe_ac.py"))
    require(original_helper == ORIGINAL_HELPER_SHA, "original E16 helper changed")
    polished_helper = sha256(Path(__file__).with_name("masked_probe_polished_ac.py"))
    require(polished_helper == PRIOR_POLISHED_HELPER_SHA, "prior polished E16 helper changed")
    active_helper = sha256(Path(__file__).with_name(HELPER_NAME + ".py"))
    require(active_helper == ACTIVE_HELPER_SHA, "accepted active E16 helper changed")
    return {Path(__file__).name: sha256(__file__), HELPER_NAME + ".py": active_helper,
            "masked_probe_ac.py": original_helper, "masked_probe_polished_ac.py": polished_helper,
            "config.py": sha256(Path(__file__).with_name("config.py"))}


def axes(scope):
    """Return the complete fixed full scope or unchanged single-unit smoke."""
    return [(0, 0)] if scope == "smoke" else [(s, f) for s in range(3) for f in range(5)]


def candidates(method):
    """Order means first, followed by the scientific numerical grid."""
    return tuple(range(6 if method in RIDGE_METHODS else 1 if method == "mean" else 5))


def expected_parent_files():
    """Enumerate all 25 files covered by the accepted full parent audit."""
    names = {"config.json", "units.csv", "predictions.csv.gz", "summary.csv", "paired.csv", "memberships.jsonl",
             "contexts.jsonl", "discovery.jsonl", "ridge_path.csv", "alpha_path.csv"}
    names.update(f"artifacts/unit_s{s}_f{f}.npz" for s, f in axes("full"))
    return names


def verify_parent(parent):
    """Recheck parent evidence and every bound file without parsing predictions."""
    require(sha256(parent["audit_path"]) == parent["audit_sha256"], "parent audit changed")
    require(sha256(parent["launcher_status_path"]) == parent["launcher_status_sha256"], "parent launcher changed")
    root = Path(parent["runtime_root"])
    for name, expected in parent["input_sha256"].items():
        relative = Path(name)
        require(not relative.is_absolute() and ".." not in relative.parts, "unsafe parent relative path")
        path = safe_path(root / relative)
        require(root in path.parents and sha256(path) == expected, "parent file changed: " + name)


def load_parent(run, audit_path, audit_sha, launcher_path):
    """Gate the completed parent before extracting only membership identities."""
    require(audit_sha == E14_AUDIT_SHA, "exact accepted E14 audit required")
    root, audit_path, launcher_path = [safe_path(p) for p in (run, audit_path, launcher_path)]
    require(sha256(audit_path) == audit_sha, "E14 audit SHA differs")
    audit = json.loads(audit_path.read_text())
    require(audit.get("valid") is True and audit.get("scope") == "full" and audit.get("fixed_screen_evaluated") is True and
            (audit.get("arm_units"), audit.get("prediction_rows"), audit.get("alpha_path_rows"), audit.get("ridge_path_rows")) ==
            (195, 192387, 945, 150) and audit.get("auditor_sha256") == E14_AUDITOR_SHA, "invalid E14 audit")
    provenance = audit["provenance"]
    sources = provenance["source_sha256"]
    require(provenance.get("completed_before_prediction_read") is True and provenance["plan_sha256"] == E14_PLAN_SHA and
            sources.get("sample_retrieval_context_ac.py") == E14_RUNNER_SHA and
            sources.get("sample_retrieval_ac.py") == E14_HELPER_SHA, "E14 frozen provenance differs")
    require(set(audit["input_sha256"]) == expected_parent_files(), "E14 25-file coverage differs")
    require(sha256(launcher_path) == provenance["launcher_status_sha256"], "E14 launcher proof differs")
    launcher = json.loads(launcher_path.read_text())
    require(launcher.get("state") == "completed" and launcher.get("returncode") == 0 and launcher.get("timed_out") is False,
            "E14 launcher incomplete")
    parent = {"runtime_root": str(root), "recorded_root": audit["run"], "audit_path": str(audit_path), "audit_sha256": audit_sha,
              "launcher_status_path": str(launcher_path), "launcher_status_sha256": provenance["launcher_status_sha256"],
              "input_sha256": audit["input_sha256"], "source_sha256": sources, "plan_sha256": E14_PLAN_SHA,
              "explicit_root_relocation": str(root) != audit["run"]}
    verify_parent(parent)
    config = json.loads((root / "config.json").read_text())
    require(config.get("status") == "complete" and config.get("seeds") == [0, 1, 2] and config.get("folds") == list(range(5)) and
            (config.get("completed_arm_units"), config.get("prediction_rows"), config.get("alpha_path_rows"), config.get("ridge_path_rows")) ==
            (195, 192387, 945, 150) and config.get("script_sha256") == E14_RUNNER_SHA and config.get("plan_sha256") == E14_PLAN_SHA and
            config.get("source_sha256") == sources, "E14 complete config differs")
    dependencies = {k: v for k, v in sources.items() if k != "sample_retrieval_context_ac.py"}
    require(config.get("dependencies_sha256") == E14_DEPENDENCIES_SHA == mapping_hash(dependencies), "E14 dependencies differ")
    require([a for a in launcher["command"] if a != "-u"] == [a for a in shlex.split(config["command"]) if a != "-u"], "E14 command differs")
    require(launcher["started_at"] <= config["created_at"] <= config["completed_at"] <= launcher["finished_at"], "E14 chronology differs")
    members = {}
    for line in (root / "memberships.jsonl").read_text().splitlines():
        value = json.loads(line)
        key = int(value["seed"]), int(value["fold"])
        require(key not in members, "duplicate parent unit")
        keep = {k: value[k] for k in ("seed", "fold", "screen_cpgs", "screen_global_columns", "support_positions")}
        keep.update({role + suffix: value[role + suffix] for role in ROLES for suffix in ("_rows", "_sample_ids", "_cohorts")})
        keep["parent_artifact_path"] = value["artifact_path"]
        keep["parent_artifact_sha256"] = value["artifact_sha256"]
        members[key] = keep
    require(set(members) == set(axes("full")), "parent membership coverage differs")
    return parent, members


def validate_inputs(metadata_path, metadata_sha, processed_dir):
    """Check source metadata and indexes while never reading beta values."""
    metadata_path, root = safe_path(metadata_path), safe_path(processed_dir)
    require(metadata_sha == INPUT_METADATA_SHA and sha256(metadata_path) == metadata_sha, "input metadata pin differs")
    saved = json.loads(metadata_path.read_text())
    require(set(saved["files"]) == set(FILE_NAMES), "input file inventory differs")
    actual = {}
    for name in FILE_NAMES:
        path = safe_path(root / name)
        require(root in path.parents, "input path escapes root")
        expected, stat = saved["files"][name], path.stat()
        require(stat.st_size == expected["bytes"], "input size differs: " + name)
        record = {"path": str(path), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns, "device": stat.st_dev, "inode": stat.st_ino}
        if str(path) == expected["path"]:
            require(all(record[k] == expected[k] for k in ("mtime_ns", "device", "inode")), "original input file identity differs")
        if name == FILE_NAMES[0]:
            with path.open("rb") as f:
                record["first_128_bytes_sha256"] = hashlib.sha256(f.read(128)).hexdigest()
                f.seek(0)
                version = np.lib.format.read_magic(f)
                require(version in ((1, 0), (2, 0)), "unsupported NPY version")
                shape, order, dtype = (np.lib.format.read_array_header_1_0(f) if version == (1, 0)
                                       else np.lib.format.read_array_header_2_0(f))
                record.update(shape=list(shape), fortran_order=bool(order), dtype=dtype.str, header_bytes=f.tell())
            require(record["first_128_bytes_sha256"] == expected["first_128_bytes_sha256"], "beta header differs")
            require(len(shape) == 2 and dtype == np.dtype("float32"), "expected original float32 beta matrix")
        else:
            record["sha256"] = sha256(path)
            require(record["sha256"] == expected["sha256"], "input index differs: " + name)
        actual[name] = record
    cpgs = (root / FILE_NAMES[2]).read_text().split()
    with (root / FILE_NAMES[1]).open(newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)
        samples = [row[0] for row in reader]
    require(len(set(cpgs)) == len(cpgs) and len(set(samples)) == len(samples), "nonunique input index")
    require(actual[FILE_NAMES[0]]["shape"] == [len(samples), len(cpgs)], "input shape/index mismatch")
    return {"metadata_path": str(metadata_path), "metadata_sha256": metadata_sha, "runtime_root": str(root),
            "files": actual, "whole_beta_file_sha256_claimed": False}, samples, cpgs


def make_masks(members, scope, samples, cpgs):
    """Validate inherited identities and materialize every fixed omission panel."""
    output = []
    for seed, fold in axes(scope):
        m = members[seed, fold]
        columns = np.asarray(m["screen_global_columns"], dtype=np.int64)
        support = np.asarray(m["support_positions"], dtype=np.int64)
        require(len(columns) == N_SCREEN and len(set(columns.tolist())) == N_SCREEN and (columns >= 0).all() and
                (columns < len(cpgs)).all() and [cpgs[i] for i in columns] == m["screen_cpgs"], "F/index mismatch")
        require(len(support) > 0 and len(set(support.tolist())) == len(support) and (support >= 0).all() and (support < N_SCREEN).all(), "invalid S")
        roles = []
        cohorts = []
        for role in ROLES:
            rows = np.asarray(m[role + "_rows"], dtype=np.int64)
            ids, labels = m[role + "_sample_ids"], m[role + "_cohorts"]
            require(len(rows) > 0 and len(rows) == len(ids) == len(labels) and len(set(rows.tolist())) == len(rows) and
                    (rows >= 0).all() and (rows < len(samples)).all() and [samples[i] for i in rows] == ids, "role/index mismatch")
            roles.append(set(rows.tolist())); cohorts.append(set(labels))
        require(all(not roles[i] & roles[j] and not cohorts[i] & cohorts[j] for i in range(3) for j in range(i)), "role rows/cohorts overlap")
        for b in range(3):
            stream = 251000 + 1000 * seed + 100 * fold + b
            masked = np.random.Generator(np.random.PCG64(stream)).permutation(N_SCREEN)[:N_MASK]
            keep = np.ones(N_SCREEN, dtype=bool); keep[masked] = False
            available, target = np.flatnonzero(keep), support[~keep[support]]
            require(len(target) > 0, "empty masked support panel")
            output.append({"seed": seed, "fold": fold, "panel": b, "role": "validation" if b == 0 else "scoring",
                           "rng_seed": stream, "masked_positions": masked.tolist(), "available_positions": available.tolist(),
                           "target_positions": target.tolist(), "target_global_columns": columns[target].tolist(),
                           "target_cpgs": [m["screen_cpgs"][i] for i in target], "target_count": len(target)})
    require(sum(m["target_count"] for m in output) == EXPECTED_TARGETS[scope], "fixed target scope differs")
    return output


def raw_cache_arrays(raw, member, role):
    """Preserve original observations and an explicit compact observation mask."""
    require(raw.dtype == np.dtype("float32") and raw.ndim == 2 and not np.isinf(raw).any(), "invalid original beta dtype/value")
    observed = np.isfinite(raw)
    require(((raw[observed] >= 0) & (raw[observed] <= 1)).all(), "original beta outside [0,1]")
    return {"raw_beta_F": raw, "observed_packed": np.packbits(observed.reshape(-1), bitorder="little"),
            "observed_shape": np.asarray(raw.shape, dtype=np.int64), "rows": np.asarray(member[role + "_rows"], dtype=np.int64),
            "sample_ids": np.asarray(member[role + "_sample_ids"], dtype=str), "cohorts": np.asarray(member[role + "_cohorts"], dtype=str),
            "screen_global_columns": np.asarray(member["screen_global_columns"], dtype=np.int64)}


def extract_inputs(out, members, scope, input_info):
    """Root-authorized execution only: extract selected cells, never whole rows."""
    matrix = np.load(Path(input_info["runtime_root"]) / FILE_NAMES[0], mmap_mode="r", allow_pickle=False)
    require(isinstance(matrix, np.memmap) and matrix.dtype == np.dtype("float32"), "read-only float32 memmap required")
    records = []
    for seed, fold in axes(scope):
        member = members[seed, fold]
        folder = out / "artifacts" / f"s{seed}_f{fold}"
        folder.mkdir(parents=True)
        columns = np.asarray(member["screen_global_columns"], dtype=np.int64)
        for role in ROLES:
            rows = np.asarray(member[role + "_rows"], dtype=np.int64)
            raw = np.array(matrix[np.ix_(rows, columns)], dtype=np.float32, copy=True, order="C")
            arrays = raw_cache_arrays(raw, member, role)
            evidence = save_npz(folder / f"raw_{role}.npz", arrays, allow_missing=True)
            evidence["path"] = str(Path(evidence["path"]).relative_to(out))
            records.append({"seed": seed, "fold": fold, "role": role, **evidence})
    del matrix
    return records


def verify_selected_inputs(out, members, scope, input_info, input_records):
    """Compare saved original blocks with exactly their permitted source cells."""
    fresh, _, _ = validate_inputs(input_info["metadata_path"], input_info["metadata_sha256"], input_info["runtime_root"])
    require(fresh == input_info, "input metadata changed during execution")
    by_key = {(r["seed"], r["fold"], r["role"]): r for r in input_records}
    matrix = np.load(Path(input_info["runtime_root"]) / FILE_NAMES[0], mmap_mode="r", allow_pickle=False)
    for seed, fold in axes(scope):
        m = members[seed, fold]
        columns = np.asarray(m["screen_global_columns"], dtype=np.int64)
        for role in ROLES:
            record = by_key[seed, fold, role]
            path = out / record["path"]
            require(sha256(path) == record["sha256"], "saved original block changed")
            rows = np.asarray(m[role + "_rows"], dtype=np.int64)
            original = np.array(matrix[np.ix_(rows, columns)], dtype=np.float32, order="C", copy=True)
            require(array_hash(original) == record["arrays"]["raw_beta_F"]["sha256"], "selected original values changed")
    del matrix


def score_panel(truth, prediction, cohorts, target_sd, target_small, identity, detailed=False):
    """Implement the fixed cohort-within-target weighting, retaining empty cells."""
    truth, prediction = np.asarray(truth), np.asarray(prediction, dtype=np.float64)
    require(truth.shape == prediction.shape and truth.ndim == 2 and np.isfinite(prediction).all(), "prediction shape/finite guard")
    labels = np.asarray(cohorts, dtype=str)
    require(len(labels) == len(truth), "cohort length differs")
    observed = np.isfinite(truth)
    clipped = np.clip(prediction, 0., 1.)
    all_cohorts = sorted(set(labels.tolist()))
    coverage, cells, targets = [], [], []
    target_primary, target_unclipped, target_standardized = [], [], []
    total_squared = total_unclipped_squared = 0.
    total_observed = 0
    for j in range(truth.shape[1]):
        base = {**identity, "target_index": j}
        primary, unclip = [], []
        squared_sum = raw_squared_sum = 0.
        count = 0
        standardized_defined = not bool(target_small[j]) and float(target_sd[j]) > 0
        for cohort in all_cohorts:
            rows = labels == cohort
            good = rows & observed[:, j]
            n = int(good.sum())
            cell = {**base, "cohort": cohort, "participant_count": int(rows.sum()), "observed_truth_count": n, "eligible": bool(n)}
            if detailed:
                coverage.append(cell)
            mse = raw_mse = standardized_mse = None
            if n:
                error = clipped[good, j] - truth[good, j]
                raw_error = prediction[good, j] - truth[good, j]
                mse = float(np.mean(error ** 2)); raw_mse = float(np.mean(raw_error ** 2))
                require(np.isfinite(mse) and np.isfinite(raw_mse), "nonfinite reconstruction error")
                primary.append(mse); unclip.append(raw_mse)
                squared_sum += float(np.sum(error ** 2)); raw_squared_sum += float(np.sum(raw_error ** 2)); count += n
                if standardized_defined:
                    standardized_mse = mse / float(target_sd[j]) ** 2
            if detailed:
                outside = (prediction[:, j] < 0) | (prediction[:, j] > 1)
                cells.append({**cell, "clipped_beta_mse": mse, "unclipped_beta_mse": raw_mse,
                              "standardized_defined": standardized_defined, "standardized_mse": standardized_mse,
                              "out_of_range_all_predictions": int((rows & outside).sum()),
                              "out_of_range_observed_truth": int((good & outside).sum())})
        value = float(np.mean(primary)) if primary else None
        raw_value = float(np.mean(unclip)) if unclip else None
        standard = value / float(target_sd[j]) ** 2 if primary and standardized_defined else None
        if primary:
            target_primary.append(value); target_unclipped.append(raw_value)
            if standard is not None:
                target_standardized.append(standard)
        total_squared += squared_sum; total_unclipped_squared += raw_squared_sum; total_observed += count
        if detailed:
            targets.append({**base, "eligible": bool(primary), "eligible_cohorts": len(primary), "total_cohorts": len(all_cohorts),
                            "observed_truth_count": count, "clipped_beta_mse": value, "unclipped_beta_mse": raw_value,
                            "sample_weighted_mse": squared_sum / count if count else None,
                            "standardized_defined": standardized_defined, "standardized_mse": standard,
                            "out_of_range_all_predictions": int(((prediction[:, j] < 0) | (prediction[:, j] > 1)).sum())})
    require(bool(target_primary), "entire role/panel is unscorable")
    summary = {**identity, "primary_mse": float(np.mean(target_primary)), "unclipped_primary_mse": float(np.mean(target_unclipped)),
               "sample_weighted_mse": total_squared / total_observed, "unclipped_sample_weighted_mse": total_unclipped_squared / total_observed,
               "standardized_mse": float(np.mean(target_standardized)) if target_standardized else None,
               "standardized_eligible_targets": len(target_standardized), "participants": len(truth), "targets": truth.shape[1],
               "eligible_targets": len(target_primary), "unscorable_targets": truth.shape[1] - len(target_primary),
               "eligible_participants": int(observed.any(axis=1).sum()), "observed_truth_count": total_observed,
               "out_of_range_all_predictions": int(((prediction < 0) | (prediction > 1)).sum())}
    return summary, coverage, cells, targets


def choose_candidate(rows):
    """Choose the first exact minimum in the fixed means-first ordering."""
    ordered = sorted(rows, key=lambda row: int(row["candidate_index"]))
    values = np.asarray([row["primary_mse"] for row in ordered], dtype=np.float64)
    require(len(ordered) > 0 and np.isfinite(values).all(), "invalid validation path")
    minimum = float(values.min())
    selected = next(row for row in ordered if row["primary_mse"] == minimum)
    return {**selected, "exact_tie_count": int(np.count_nonzero(values == minimum)), "validation_minimum": minimum}


def namespace_query(arrays, index):
    """Keep each validation candidate's query evidence in a separate namespace."""
    return {f"c{index}__{k}": v for k, v in arrays.items()}


def add_target_identities(rows, panel):
    """Attach saved target order and global identities to small result tables."""
    for row in rows:
        index = row["target_index"]
        row.update(target_position=panel["target_positions"][index], target_global_column=panel["target_global_columns"][index],
                   target_cpg=panel["target_cpgs"][index])


def record_artifact(out, path, arrays, allow_missing=False):
    """Save arrays with a run-relative immutable file binding."""
    evidence = save_npz(path, arrays, allow_missing)
    evidence["path"] = str(path.relative_to(out))
    return evidence


def event(out, stage, **payload):
    """Record structural chronology and a performance-free monitor snapshot."""
    stamp = now()
    with (out / "events.jsonl").open("a") as f:
        f.write(json.dumps({"stage": stage, "utc": stamp, **payload}, sort_keys=True, allow_nan=False) + "\n")
        f.flush()
    allowed = ("seed", "fold", "panel", "method", "candidate_index", "unit_index", "unit_count", "target_count",
               "panel_count", "target_panel_count", "selected_role_blocks", "prediction_values")
    progress = {"phase": stage, "utc": stamp, "performance_values_included": False,
                **{key: value for key, value in payload.items() if key in allowed}}
    write_json(out / "progress.json", progress, replace=(out / "progress.json").exists())


def fit_and_select(out, members, masks, scope, helper):
    """Complete every fitting path and validation choice without a scoring call."""
    selections, paths, discoveries = [], [], []
    panels = {(p["seed"], p["fold"], p["panel"]): p for p in masks}
    for unit_index, (seed, fold) in enumerate(axes(scope)):
        folder = out / "artifacts" / f"s{seed}_f{fold}"
        fitting, validation = load_npz(folder / "raw_fit.npz"), load_npz(folder / "raw_validation.npz")
        event(out, "unit_fitting_start", seed=seed, fold=fold, unit_index=unit_index, unit_count=len(axes(scope)))
        reference, ref_arrays, ref_diag = helper.fit_reference(fitting["raw_beta_F"], fitting["screen_global_columns"], fitting["rows"])
        evidence = {"seed": seed, "fold": fold, "reference": record_artifact(out, folder / "reference.npz", ref_arrays),
                    "reference_diagnostics": ref_diag, "panels": [], "validation_predictions": []}
        validation_panel_arrays = None
        for b in range(3):
            p = panels[seed, fold, b]
            event(out, "panel_fitting_start", seed=seed, fold=fold, panel=b, unit_index=unit_index,
                  unit_count=len(axes(scope)), target_count=len(p["target_positions"]))
            _, arrays, diagnostics = reference.fit_panel(np.asarray(p["available_positions"], dtype=np.int64),
                                                         np.asarray(p["target_positions"], dtype=np.int64), seed, fold, b)
            item = record_artifact(out, folder / f"panel_{b}.npz", arrays)
            evidence["panels"].append({"panel": b, **item, "diagnostics": diagnostics})
            event(out, "panel_fitting_complete", seed=seed, fold=fold, panel=b, unit_index=unit_index, unit_count=len(axes(scope)))
            if b == 0:
                validation_panel_arrays = arrays
        del reference, fitting
        p = panels[seed, fold, 0]
        target = np.asarray(p["target_positions"], dtype=np.int64)
        query = np.array(validation["raw_beta_F"][:, p["available_positions"]], dtype=np.float32, order="C", copy=True)
        truth = validation["raw_beta_F"][:, target]
        sd, small = ref_arrays["ref__sd"][target], ref_arrays["ref__small"][target]
        mean, mean_query, mean_diag = helper.predict(ref_arrays, validation_panel_arrays, "mean", 0, query, validation["rows"])
        event(out, "validation_prediction", seed=seed, fold=fold, method="mean", candidate_index=0)
        item = record_artifact(out, folder / "validation_mean.npz", {"candidate_indices": np.asarray([0], dtype=np.int64),
                              "prediction_unclipped": np.asarray(mean, dtype=np.float64)[None], **namespace_query(mean_query, 0)})
        evidence["validation_predictions"].append({"method": "mean", **item, "query_diagnostics": [mean_diag]})
        for method in METHODS:
            method_rows, numeric, query_arrays, query_diagnostics = [], [], {}, []
            for index in candidates(method):
                if index == 0:
                    prediction = mean
                else:
                    prediction, extra, diagnostics = helper.predict(ref_arrays, validation_panel_arrays, method, index, query, validation["rows"])
                    event(out, "validation_prediction", seed=seed, fold=fold, method=method, candidate_index=index)
                    numeric.append(np.asarray(prediction, dtype=np.float64)); query_arrays.update(namespace_query(extra, index)); query_diagnostics.append(diagnostics)
                identity = {"seed": seed, "fold": fold, "panel": 0, "role": "validation", "method": method, "candidate_index": index}
                metrics = score_panel(truth, prediction, validation["cohorts"], sd, small, identity)[0]
                method_rows.append(metrics); paths.append(metrics)
            selected = choose_candidate(method_rows)
            selections.append({"seed": seed, "fold": fold, "method": method, "candidate_index": selected["candidate_index"],
                               "validation_primary_mse": selected["primary_mse"], "exact_tie_count": selected["exact_tie_count"],
                               "candidate_count": len(method_rows), "tie_order": "means_then_listed_numeric_order"})
            if method != "mean":
                item = record_artifact(out, folder / f"validation_{method}.npz", {"candidate_indices": np.asarray(candidates(method)[1:], dtype=np.int64),
                                      "prediction_unclipped": np.stack(numeric), **query_arrays})
                evidence["validation_predictions"].append({"method": method, **item, "query_diagnostics": query_diagnostics})
        discoveries.append(evidence)
        event(out, "unit_validation_choices_complete", seed=seed, fold=fold)
    require(len(paths) == 35 * len(axes(scope)) and len(selections) == 7 * len(axes(scope)), "selection coverage differs")
    write_csv(out / "selection_path.csv", paths)
    write_csv(out / "selections.csv", selections)
    barrier = {"scope": scope, "unit_count": len(axes(scope)), "selection_count": len(selections),
               "selections_sha256": sha256(out / "selections.csv"), "selection_path_sha256": sha256(out / "selection_path.csv"),
               "all_choices_frozen_at": now()}
    write_json(out / "selection_barrier.json", barrier)
    event(out, "global_selection_barrier", **barrier)
    return selections, discoveries, barrier


def scoring_predictions(out, masks, scope, helper, selections, discoveries, barrier):
    """No scoring labels are passed or inspected in this prediction phase."""
    require(sha256(out / "selections.csv") == barrier["selections_sha256"] and
            sha256(out / "selection_path.csv") == barrier["selection_path_sha256"], "frozen selections changed")
    choices = {(r["seed"], r["fold"], r["method"]): r["candidate_index"] for r in selections}
    panel_map = {(p["seed"], p["fold"], p["panel"]): p for p in masks}
    count = 0
    for record in discoveries:
        seed, fold = record["seed"], record["fold"]
        folder = out / "artifacts" / f"s{seed}_f{fold}"
        ref = load_npz(folder / "reference.npz")
        raw = load_npz(folder / "raw_scoring.npz")
        record["scoring_predictions"] = []
        for b in (1, 2):
            panel = panel_map[seed, fold, b]
            arrays = load_npz(folder / f"panel_{b}.npz")
            query = np.array(raw["raw_beta_F"][:, panel["available_positions"]], dtype=np.float32, order="C", copy=True)
            for method in METHODS:
                index = int(choices[seed, fold, method])
                event(out, "scoring_prediction", seed=seed, fold=fold, panel=b, method=method, candidate_index=index)
                prediction, extras, diagnostics = helper.predict(ref, arrays, method, index, query, raw["rows"])
                prediction = np.asarray(prediction, dtype=np.float64)
                require(prediction.shape == (len(raw["rows"]), len(panel["target_positions"])) and np.isfinite(prediction).all(), "invalid scoring prediction")
                saved = {"candidate_index": np.asarray([index], dtype=np.int64), "prediction_unclipped": prediction,
                         "prediction_clipped": np.clip(prediction, 0., 1.), **extras}
                item = record_artifact(out, folder / f"scoring_{b}_{method}.npz", saved)
                record["scoring_predictions"].append({"panel": b, "method": method, "candidate_index": index, **item, "query_diagnostics": diagnostics})
                count += prediction.size
    require(count == EXPECTED_SCORING_VALUES[scope], "scoring prediction coverage differs")
    event(out, "all_scoring_predictions_complete", prediction_values=count)
    return count


def write_metrics(out, masks, scope, selections):
    """Only called after all selected scoring predictions have been serialized."""
    choices = {(r["seed"], r["fold"], r["method"]): int(r["candidate_index"]) for r in selections}
    coverage, cells, targets, panels = [], [], [], []
    for p in masks:
        seed, fold, b = p["seed"], p["fold"], p["panel"]
        folder = out / "artifacts" / f"s{seed}_f{fold}"
        raw, ref = load_npz(folder / f"raw_{p['role']}.npz"), load_npz(folder / "reference.npz")
        target = np.asarray(p["target_positions"], dtype=np.int64)
        truth = raw["raw_beta_F"][:, target]
        for method in METHODS:
            index = choices[seed, fold, method]
            if b == 0:
                name = "mean" if index == 0 else method
                artifact = load_npz(folder / f"validation_{name}.npz")
                position = np.flatnonzero(artifact["candidate_indices"] == index)
                require(len(position) == 1, "selected validation path missing")
                prediction = artifact["prediction_unclipped"][position[0]]
            else:
                artifact = load_npz(folder / f"scoring_{b}_{method}.npz")
                require(int(artifact["candidate_index"][0]) == index, "selected scoring candidate differs")
                prediction = artifact["prediction_unclipped"]
                require(np.array_equal(artifact["prediction_clipped"], np.clip(prediction, 0., 1.)), "saved clipping differs")
            identity = {"seed": seed, "fold": fold, "panel": b, "role": p["role"], "method": method, "candidate_index": index}
            summary, cov, cell, target_rows = score_panel(truth, prediction, raw["cohorts"], ref["ref__sd"][target],
                                                         ref["ref__small"][target], identity, detailed=True)
            add_target_identities(cov, p); add_target_identities(cell, p); add_target_identities(target_rows, p)
            if method == "mean":
                coverage.extend({k: v for k, v in row.items() if k not in ("method", "candidate_index")} for row in cov)
            cells.extend(cell); targets.extend(target_rows); panels.append(summary)
    unit_rows = []
    for seed, fold in axes(scope):
        for method in METHODS:
            scoring = [r for r in panels if r["seed"] == seed and r["fold"] == fold and r["method"] == method and r["role"] == "scoring"]
            require(len(scoring) == 2 and {r["panel"] for r in scoring} == {1, 2}, "two scoring panels required")
            row = {"seed": seed, "fold": fold, "method": method, "candidate_index": choices[seed, fold, method]}
            for name in ("primary_mse", "unclipped_primary_mse", "sample_weighted_mse", "unclipped_sample_weighted_mse"):
                row[name] = float(np.mean([r[name] for r in scoring]))
            row["observed_truth_count"] = sum(r["observed_truth_count"] for r in scoring)
            row["out_of_range_all_predictions"] = sum(r["out_of_range_all_predictions"] for r in scoring)
            unit_rows.append(row)
    summary_rows = []
    for method in METHODS:
        matching = [r for r in unit_rows if r["method"] == method]
        means = {s: float(np.mean([r["primary_mse"] for r in matching if r["seed"] == s])) for s in sorted({r["seed"] for r in matching})}
        row = {"method": method, "unit_count": len(matching), "primary_mse": float(np.mean([r["primary_mse"] for r in matching])),
               "seed_mean_sd": float(np.std(list(means.values()), ddof=1)) if len(means) > 1 else None,
               "descriptive_unit_sd": float(np.std([r["primary_mse"] for r in matching], ddof=1)) if len(matching) > 1 else None,
               "sample_weighted_mse": float(np.mean([r["sample_weighted_mse"] for r in matching])),
               "unclipped_primary_mse": float(np.mean([r["unclipped_primary_mse"] for r in matching]))}
        row.update({f"seed{s}_primary_mse": means.get(s) for s in range(3)})
        summary_rows.append(row)
    summary_map = {r["method"]: r for r in summary_rows}
    primary = summary_map["real"]
    primary_units = {(r["seed"], r["fold"]): r["primary_mse"] for r in unit_rows if r["method"] == "real"}
    paired = []
    for method in METHODS[1:]:
        control = summary_map[method]
        matching = [r for r in unit_rows if r["method"] == method]
        wins = sum(primary_units[r["seed"], r["fold"]] < r["primary_mse"] for r in matching)
        relative = ((control["primary_mse"] - primary["primary_mse"]) / control["primary_mse"]) if control["primary_mse"] > 0 else None
        seed_wins = {s: primary[f"seed{s}_primary_mse"] < control[f"seed{s}_primary_mse"]
                     if primary[f"seed{s}_primary_mse"] is not None else None for s in range(3)}
        passed = bool(primary["primary_mse"] < control["primary_mse"] and relative is not None and relative >= .02 and
                      all(seed_wins[s] is True for s in range(3)) and wins >= 12) if scope == "full" else None
        row = {"primary": "real", "control": method, "primary_minus_control_mse": primary["primary_mse"] - control["primary_mse"],
               "relative_reduction": relative, "relative_reduction_defined": relative is not None,
               "strict_unit_wins": wins, "unit_count": len(matching), "fixed_screen_evaluated": scope == "full", "contrast_passed": passed}
        row.update({f"seed{s}_strict_win": seed_wins[s] for s in range(3)})
        row.update({f"seed{s}_primary_minus_control": primary[f"seed{s}_primary_mse"] - control[f"seed{s}_primary_mse"]
                    if primary[f"seed{s}_primary_mse"] is not None else None for s in range(3)})
        paired.append(row)
    tables = {"coverage.csv.gz": coverage, "target_cohort_metrics.csv.gz": cells, "target_metrics.csv.gz": targets,
              "panel_metrics.csv": panels, "units.csv": unit_rows, "summary.csv": summary_rows, "paired.csv": paired}
    for name, rows in tables.items():
        write_csv(out / name, rows)
    require(len(unit_rows) == len(axes(scope)) * 7 and len(panels) == len(masks) * 7, "metric scope differs")
    return {"table_rows": {name: len(rows) for name, rows in tables.items()}, "fixed_screen_evaluated": scope == "full",
            "fixed_screen_passed": all(row["contrast_passed"] is True for row in paired) if scope == "full" else None}


def environment():
    """Record numerical versions and actual thread limits without loading CUDA."""
    return {"python": platform.python_version(), "platform": platform.platform(),
            "packages": {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "scikit-learn", "threadpoolctl")},
            "threadpools": threadpool_info(), "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"), "device": "cpu", "blas_threads": 4}


def build_parser():
    """Expose explicit provenance pins and distinct metadata-only preflight."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--describe", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--preflight-output", type=Path)
    parser.add_argument("--scope", choices=("smoke", "full"), default="full")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--e14-run", type=Path)
    parser.add_argument("--e14-audit", type=Path)
    parser.add_argument("--e14-audit-sha256", default=E14_AUDIT_SHA)
    parser.add_argument("--e14-launcher-status", type=Path)
    parser.add_argument("--input-metadata", type=Path)
    parser.add_argument("--input-metadata-sha256", default=INPUT_METADATA_SHA)
    parser.add_argument("--processed-dir", type=Path)
    parser.add_argument("--expected-script-sha256")
    parser.add_argument("--expected-dependencies-sha256")
    return parser


def describe():
    """Return fixed scope and current source hashes without inspecting results."""
    sources = source_hashes()
    dependencies = {k: v for k, v in sources.items() if k != Path(__file__).name}
    return {"plan_sha256": PLAN_SHA, "original_plan_sha256": ORIGINAL_PLAN_SHA, "original_runner_sha256": ORIGINAL_RUNNER_SHA,
            "original_helper_sha256": ORIGINAL_HELPER_SHA, "original_e16_complete": False,
            "prior_polished_plan_sha256": PRIOR_POLISHED_PLAN_SHA, "prior_polished_helper_sha256": PRIOR_POLISHED_HELPER_SHA,
            "prior_polished_comparison_complete": False,
            "source_sha256": sources, "dependencies_sha256": mapping_hash(dependencies),
            "parent_e14_audit_sha256": E14_AUDIT_SHA, "input_metadata_sha256": INPUT_METADATA_SHA,
            "methods": list(METHODS), "candidate_indices": {m: list(candidates(m)) for m in METHODS},
            "scope_units": {s: len(axes(s)) for s in ("full", "smoke")}, "target_panel_tasks": EXPECTED_TARGETS,
            "selected_scoring_prediction_values": EXPECTED_SCORING_VALUES,
            "global_all_selections_before_scoring": True, "preflight_reads_beta_values": False,
            "raw_observation_mask_bitorder": "little", "numeric_dtype": "float64", "original_dtype": "float32",
            "standardized_metric": "clipped squared beta error / observed-fitting target SD squared; undefined for constant/SD<1e-6 targets",
            "execution_cap_seconds": 17000, "prior_execution_cap_seconds": 5400,
            "intermediate_execution_cap_seconds": 12000,
            "resource_amendment_sha256": RESOURCE_AMENDMENT_SHA,
            "prior_resource_amendment_sha256": PRIOR_RESOURCE_AMENDMENT_SHA,
            "continuity_parent_runner_sha256": CONTINUITY_PARENT_RUNNER_SHA,
            "execution_budget_includes_original_and_revisions": True,
            "absolute_deadline_utc": "2026-11-09T08:58:46+00:00",
            "enet_solver": "one_1000_sweep_CD_warmup_then_at_most_256_feasible_orthant_active_set_iterations",
            "enet_final_certificate": "independent_direct_full_residual_gap_kkt_intercept",
            "enet_intermediate_reported_gap_is_final_certificate": False}


def execute(args):
    """Enforce provenance, the global selection barrier, and marker-last completion."""
    started = time.monotonic()
    description = describe()
    require(sha256(PLAN) == PLAN_SHA, "frozen numerical amendment differs")
    require(sha256(RESOURCE_AMENDMENT) == RESOURCE_AMENDMENT_SHA, "frozen resource amendment differs")
    require(sha256(PRIOR_RESOURCE_AMENDMENT) == PRIOR_RESOURCE_AMENDMENT_SHA, "frozen prior resource amendment differs")
    require(args.expected_script_sha256 == description["source_sha256"][Path(__file__).name] and
            args.expected_dependencies_sha256 == description["dependencies_sha256"], "explicit frozen runner/dependency pins required")
    for name in ("e14_run", "e14_audit", "e14_launcher_status", "input_metadata", "processed_dir"):
        require(getattr(args, name) is not None, "explicit --" + name.replace("_", "-") + " required")
    parent, members = load_parent(args.e14_run, args.e14_audit, args.e14_audit_sha256, args.e14_launcher_status)
    input_info, samples, cpgs = validate_inputs(args.input_metadata, args.input_metadata_sha256, args.processed_dir)
    masks = make_masks(members, args.scope, samples, cpgs)
    preflight = {"valid": True, "scope": args.scope, "preflight_only": True, "beta_values_extracted": False,
                 "created_at": now(), **description, "parent_e14": parent, "original_input_metadata": input_info,
                 "environment": environment(), "panel_count": len(masks), "target_panel_count": sum(p["target_count"] for p in masks)}
    if args.preflight_only:
        if args.preflight_output is not None:
            write_json(safe_path(args.preflight_output), preflight)
        return preflight
    require(args.out is not None, "explicit fresh --out directory required")
    out = safe_path(args.out)
    require(not out.exists(), "output directory already exists")
    out.mkdir(parents=True, exist_ok=False)
    config = {**preflight, "preflight_only": False, "beta_values_extracted": False, "status": "running", "run": str(out),
              "command": " ".join(shlex.quote(v) for v in [sys.executable, *sys.argv]), "completed_units": 0}
    write_json(out / "config.json", config)
    try:
        write_jsonl(out / "memberships.jsonl", [members[key] for key in axes(args.scope)])
        write_jsonl(out / "masks.jsonl", masks)
        event(out, "all_masks_saved", panel_count=len(masks), target_panel_count=sum(p["target_count"] for p in masks))
        input_records = extract_inputs(out, members, args.scope, input_info)
        write_json(out / "inputs.json", {"original_input_metadata": input_info, "selected_blocks": input_records,
                                        "bitorder": "little", "selected_cells_only": True, "source_equality_independent_audit_required": True})
        event(out, "all_inputs_saved", selected_role_blocks=len(input_records))
        helper = importlib.import_module(HELPER_NAME)
        require(tuple(helper.METHODS) == METHODS and helper.PLAN_SHA == PLAN_SHA, "helper method/plan contract differs")
        selections, discoveries, barrier = fit_and_select(out, members, masks, args.scope, helper)
        prediction_values = scoring_predictions(out, masks, args.scope, helper, selections, discoveries, barrier)
        metrics = write_metrics(out, masks, args.scope, selections)
        write_jsonl(out / "discovery.jsonl", discoveries)
        verify_parent(parent)
        verify_selected_inputs(out, members, args.scope, input_info, input_records)
        require(source_hashes() == description["source_sha256"] and sha256(PLAN) == PLAN_SHA, "source/plan changed during execution")
        require(sha256(RESOURCE_AMENDMENT) == RESOURCE_AMENDMENT_SHA, "resource amendment changed during execution")
        require(sha256(PRIOR_RESOURCE_AMENDMENT) == PRIOR_RESOURCE_AMENDMENT_SHA, "prior resource amendment changed during execution")
        require(sha256(out / "selections.csv") == barrier["selections_sha256"] and
                sha256(out / "selection_path.csv") == barrier["selection_path_sha256"], "selection barrier changed")
        event(out, "completion_checks_passed")
        counts = {"units": len(axes(args.scope)), "panels": len(masks), "target_panel_tasks": sum(p["target_count"] for p in masks),
                  "selection_path_rows": 35 * len(axes(args.scope)), "selections": len(selections),
                  "scoring_prediction_values": prediction_values, **metrics["table_rows"]}
        config.update(status="complete", beta_values_extracted=True, completed_at=now(), completed_units=len(axes(args.scope)),
                      elapsed_seconds=time.monotonic() - started, peak_process_rss_bytes=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024),
                      selection_barrier=barrier, selection_barrier_sha256=sha256(out / "selection_barrier.json"),
                      counts=counts, metrics=metrics, original_selected_inputs_rechecked=True, parent_rechecked=True, source_rechecked=True)
        write_json(out / "config.json", config, replace=True)
        files = {str(p.relative_to(out)): {"sha256": sha256(p), "bytes": p.stat().st_size}
                 for p in sorted(out.rglob("*")) if p.is_file()}
        require(not any(name.endswith(".tmp") for name in files), "unfinished temporary output")
        write_json(out / "manifest.json", {"schema_version": 1, "scope": args.scope, "files": files, "counts": counts})
        completion = {"status": "complete", "scope": args.scope, "completed_at": now(), "counts": counts,
                      "manifest_sha256": sha256(out / "manifest.json"), "config_sha256": sha256(out / "config.json"),
                      "selection_barrier_sha256": sha256(out / "selection_barrier.json"), "plan_sha256": PLAN_SHA,
                      "original_plan_sha256": ORIGINAL_PLAN_SHA,
                      "resource_amendment_sha256": RESOURCE_AMENDMENT_SHA,
                      "prior_resource_amendment_sha256": PRIOR_RESOURCE_AMENDMENT_SHA,
                      "continuity_parent_runner_sha256": CONTINUITY_PARENT_RUNNER_SHA,
                      "execution_cap_seconds": 17000, "prior_execution_cap_seconds": 5400,
                      "intermediate_execution_cap_seconds": 12000,
                      "absolute_deadline_utc": description["absolute_deadline_utc"],
                      "source_sha256": description["source_sha256"]}
        write_json(out / "completion.json", completion)
        return {"run": str(out), "status": "complete", "completion_sha256": sha256(out / "completion.json"), "counts": counts}
    except Exception as error:
        if not (out / "completion.json").exists():
            progress = json.loads((out / "progress.json").read_text()) if (out / "progress.json").exists() else {"phase": "startup"}
            failure = {"status": "failed", "utc": now(), "error_type": type(error).__name__, "short_structural_cause": str(error)[:240],
                       "last_progress": progress, "performance_values_included": False}
            write_json(out / "failure.json", failure)
            write_json(out / "progress.json", {**progress, "status": "failed", "error_type": type(error).__name__,
                       "short_structural_cause": str(error)[:240]}, replace=(out / "progress.json").exists())
        raise


def main(argv=None):
    """Run all numerical work within the four-thread CPU limit."""
    args = build_parser().parse_args(argv)
    with threadpool_limits(limits=4):
        result = describe() if args.describe else execute(args)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return result


if __name__ == "__main__":
    main()
