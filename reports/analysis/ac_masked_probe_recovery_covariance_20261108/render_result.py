"""Render E16 only after a successful completed amended full-audit process.

No scientific source is imported and no model or numerical audit is rerun.
The auditor's three recomputed tables are checked against the corresponding
hash-bound run tables before any result is rendered. Root owns execution.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import io
import json
import math
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
RUN_NAME = "masked_probe_budget_context_ac_codex_e16_full_20261108"
SOURCE_MANIFEST_SHA = "18aba20051392ae40342ac7a64173100a5824f8bccf950c98820d9491e01ede4"
ORIGINAL_AUDITOR_SHA = "18709cb41b993cb3cdb7a1a23bf2a10bb9b2a3ae43fe7fed8472ed80f8faf224"
AUDITOR_SHA = "e010ee820dac15c6ee5fda8ccc7350f1cc951e549ba2a764a31e636ba5fc5c62"
AUDIT_SOURCE_MANIFEST_SHA = "c213b1d415b69d4f106659d123b629e646a7edd5147bb2896176f31f97bc3622"
AMENDMENT_SHA = "9bcdc649d8e523e7119411e8184dd6d72596a7a21e5c7cec464d6625c624f07b"
AMENDMENT_MANIFEST_SHA = "6ffff38de1fc99040ef508a42aa13be5b2c08a48e84f0e7a552f7166828903ab"
PRIOR_FAILED_STATUS_SHA = "a2a44fe47e6d9fda31766a894d488e80e0f7b1d08bdd463bf73240cc2530f42a"
MODEL_LAUNCHER_STATUS_SHA = "1247683be2fe27b9747952b3a2441f36bd318ce6b67c8e95a0fc3b835fd6e6e0"
AMENDMENT_PREFIX = "reports/analysis/ac_masked_probe_recovery_covariance_20261108/"
PLAN_SHA = "cb07f1215e479842b2b4a1e373c654c1d0bd70e78ba36af5ca83acbde20173f9"
RESOURCE_SHA = "b0b730a6d510e27cbecc779475e832a62b5f64dddd16793b8066b35d6b4d490d"
PRIOR_RESOURCE_SHA = "09be63b068fbfe5e134840158b14257caf1409b77a234f507a50c1f4b0c7d449"
SOURCES = {
    "config.py": "23ecb2aa9c1d57dcdb917de11f7dc55c6a81b87b39680cb24ebf948d0ff64bf7",
    "masked_probe_ac.py": "b5588673049a618caa13dfde69ce82221d8310149da8259cc4d79c676a34d0ed",
    "masked_probe_polished_ac.py": "85ed4a8d540e0c26a855fa90a40f6f10b53a86a9f9de00b6d28078a7d6cf742d",
    "masked_probe_active_ac.py": "de7115992250a93175cbcac26fe8cbab5df7704693b8999bf599fece5082faa7",
    "masked_probe_budget_context_ac.py": "0d2a1791276dda0165ddf45f7e65e60e88b019b9f30fcc93976bea699aad652e",
}
METHODS = ("real", "rew0", "rew1", "dense", "enet", "pca", "mean")
LABELS = {"real": "Real graph local ridge", "rew0": "Rewired graph 0", "rew1": "Rewired graph 1",
          "dense": "Dense ridge", "enet": "ElasticNet", "pca": "Conditional PCA16", "mean": "Fitting mean"}
COUNTS = {"units": 15, "panels": 45, "target_panel_tasks": 2037, "selection_path_rows": 525,
          "selections": 105, "scoring_prediction_values": 8949640, "units.csv": 105,
          "panel_metrics.csv": 315, "summary.csv": 7, "paired.csv": 6, "target_metrics.csv.gz": 14259}
AXES = tuple((seed, fold) for seed in range(3) for fold in range(5))


def require(condition, message):
    """Refuse incomplete or changed evidence without producing partial reports."""
    if not condition:
        raise ValueError(message)


def safe_path(value):
    """Reject symlinks and closed lexical paths before resolution."""
    path = Path(value).expanduser().absolute()
    require(".." not in path.parts and not {p.lower() for p in path.parts} &
            {"agent", "third_party", "runs_with_test_metrics"} and
            not any(re.fullmatch(r"(?:train_log_.*\.csv|history_.*\.json|q_.*\.log)", p) for p in path.parts), "unsafe path")
    require(all(not p.is_symlink() for p in (path, *path.parents)), "symlinked evidence path")
    return path.resolve()


def sha(path):
    """Hash an explicit artifact without parsing arrays or prediction records."""
    digest = hashlib.sha256()
    with safe_path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def bound_json(path, expected):
    """Parse only exactly hash-bound final metadata."""
    require(isinstance(expected, str) and re.fullmatch("[0-9a-f]{64}", expected), "missing SHA256 pin")
    require(sha(path) == expected, "JSON hash differs: " + str(path))
    return json.loads(safe_path(path).read_text())


def command_value(command, flag):
    """Read one unambiguous explicit argument from the completed audit command."""
    require(isinstance(command, list) and all(isinstance(value, str) for value in command)
            and command.count(flag) == 1, "missing or repeated audit launch flag: " + flag)
    index = command.index(flag)
    require(index + 1 < len(command), "audit flag has no value: " + flag)
    return command[index + 1]


def utc(value):
    """Require timezone-aware launcher timestamps before report evidence is read."""
    result = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    require(result.utcoffset() is not None, "launcher timestamp lacks a timezone")
    return result.astimezone(dt.timezone.utc)


def terminal_audit_gate(args, root, audit_path):
    """Bind terminal auditor success, both source manifests and the exact amendment."""
    status_path = safe_path(args.audit_launcher_status)
    status = bound_json(status_path, args.audit_launcher_status_sha256)
    require(status.get("state") == "completed" and status.get("returncode") == 0
            and status.get("timed_out") is False and status.get("job_id") == "e16_covariance_full_audit",
            "amended auditor process must have completed successfully")
    snapshot = safe_path(status["snapshot"])
    require(snapshot.name == "codex_e16_covariance_audit_20261108"
            and status_path == snapshot / "job_status/e16_covariance_full_audit/status.json"
            and safe_path(args.audit_source_manifest) == snapshot / "source_manifest.json",
            "amended audit launcher/snapshot path differs")
    source = bound_json(args.audit_source_manifest, AUDIT_SOURCE_MANIFEST_SHA)
    require(status.get("cpu_threads") == 4 and len(status.get("cpu_affinity", [])) == 4
            and 0 < number(status["max_seconds"]) <= 6300
            and 0 <= number(status["elapsed_seconds"]) <= 6300
            and utc(status["started_at"]) <= utc(status["finished_at"]) <= utc(status["deadline"])
            <= utc("2026-11-09T08:58:46Z"), "amended audit resource/completion chronology differs")
    command = [value for value in status.get("command", []) if value != "-u"]
    auditor_path = snapshot / (AMENDMENT_PREFIX + "audit.py")
    require(len(command) > 1 and safe_path(command[1]) == auditor_path,
            "completed process is not the declared amended auditor")
    manifest_path = snapshot / (AMENDMENT_PREFIX + "provenance/amendment_manifest.json")
    document_path = snapshot / (AMENDMENT_PREFIX + "AUDIT_AMENDMENT.md")
    for flag, expected in (("--scope", "full"), ("--source-manifest-sha256", SOURCE_MANIFEST_SHA),
                           ("--expected-script-sha256", SOURCES["masked_probe_budget_context_ac.py"]),
                           ("--audit-amendment-sha256", AMENDMENT_SHA),
                           ("--audit-amendment-manifest-sha256", AMENDMENT_MANIFEST_SHA),
                           ("--prior-audit-status-sha256", PRIOR_FAILED_STATUS_SHA),
                           ("--launcher-status-sha256", MODEL_LAUNCHER_STATUS_SHA)):
        require(command_value(command, flag) == expected, "amended audit launch pin differs: " + flag)
    for flag, expected in (("--run", root), ("--output", audit_path.parent),
                           ("--source-manifest", safe_path(args.source_manifest)),
                           ("--audit-amendment-manifest", manifest_path)):
        require(safe_path(command_value(command, flag)) == expected, "amended audit launch path differs: " + flag)
    require(0 < number(command_value(command, "--max-seconds")) <= number(status["max_seconds"]),
            "amended auditor internal bound exceeds launcher")
    consumed = {str(status_path): args.audit_launcher_status_sha256,
                str(safe_path(args.audit_source_manifest)): AUDIT_SOURCE_MANIFEST_SHA}
    for path, expected in ((auditor_path, AUDITOR_SHA), (document_path, AMENDMENT_SHA),
                           (manifest_path, AMENDMENT_MANIFEST_SHA)):
        require(source.get("files", {}).get(path.relative_to(snapshot).as_posix()) == expected
                and sha(path) == expected, "amended auditor/document/manifest source binding differs")
        consumed[str(path)] = expected
    require("**Status: adopted" in document_path.read_text(), "audit amendment is not adopted")
    amendment = bound_json(manifest_path, AMENDMENT_MANIFEST_SHA)
    require(amendment.get("original_model_source_manifest_sha256") == SOURCE_MANIFEST_SHA
            and amendment.get("original_auditor_sha256") == ORIGINAL_AUDITOR_SHA
            and amendment.get("audit_amendment_sha256") == AMENDMENT_SHA
            and amendment.get("prior_audit_status_sha256") == PRIOR_FAILED_STATUS_SHA,
            "amendment manifest lineage differs")
    prior_path = safe_path(command_value(command, "--prior-audit-status"))
    prior = bound_json(prior_path, PRIOR_FAILED_STATUS_SHA)
    require(prior.get("state") == "failed" and prior.get("returncode") not in (0, None)
            and prior.get("timed_out") is False, "original failed audit evidence differs")
    require(safe_path(command_value(prior["command"], "--run")) == root
            and command_value(prior["command"], "--scope") == "full"
            and safe_path(command_value(prior["command"], "--output")) != audit_path.parent,
            "original failed audit belongs to another run/scope or was overwritten")
    model_status_path = safe_path(command_value(command, "--launcher-status"))
    model_status = bound_json(model_status_path, MODEL_LAUNCHER_STATUS_SHA)
    require(model_status.get("state") == "completed" and model_status.get("returncode") == 0
            and model_status.get("timed_out") is False, "original full model launcher did not complete")
    consumed.update({str(prior_path): PRIOR_FAILED_STATUS_SHA, str(model_status_path): MODEL_LAUNCHER_STATUS_SHA})
    return {"status": status, "source": source, "snapshot": snapshot, "amendment": amendment,
            "manifest_path": manifest_path, "document_path": document_path, "prior_status_path": prior_path}, consumed


def gate(args):
    """Validate final full-audit, source, completion and consumed-artifact bindings."""
    root, audit_path = safe_path(args.run), safe_path(args.audit)
    require(root.name == RUN_NAME and audit_path.name == "audit.json" and audit_path.parent.name == "full_audit"
            and audit_path.parent.parent.name == "ac_masked_probe_recovery_covariance_20261108",
            "declared full run and amended final audit marker required")
    audit_launch, consumed = terminal_audit_gate(args, root, audit_path)
    audit = bound_json(audit_path, args.audit_sha256)
    require(audit.get("valid") is True and audit.get("scope") == "full"
            and audit.get("fixed_screen_evaluated") is True and audit.get("auditor_sha256") == AUDITOR_SHA
            and audit.get("covariance_certificate_amended") is True
            and audit.get("parent_frozen_auditor_sha256") == ORIGINAL_AUDITOR_SHA,
            "successful independent full audit required")
    require(safe_path(audit["run"]) == root, "audit belongs to another run")
    require(audit.get("audit_threads") == 4 and 0 <= number(audit["elapsed_seconds"])
            <= number(audit_launch["status"]["elapsed_seconds"]), "auditor runtime/thread evidence differs")
    proof = audit["provenance"]
    amendment_proof = proof.get("covariance_audit_amendment", {})
    for key, expected in (("document_sha256", AMENDMENT_SHA), ("manifest_sha256", AMENDMENT_MANIFEST_SHA),
                          ("prior_audit_status_sha256", PRIOR_FAILED_STATUS_SHA),
                          ("original_model_source_manifest_sha256", SOURCE_MANIFEST_SHA),
                          ("parent_auditor_sha256", ORIGINAL_AUDITOR_SHA), ("certificate_changed", True),
                          ("original_unit_code_identical", True), ("budget_unit_code_identical", True),
                          ("only_scientific_substitution", "reference_checks"), ("frozen_modules_unmodified", True)):
        require(amendment_proof.get(key) == expected, "amended audit provenance differs: " + key)
    require(safe_path(amendment_proof["manifest_path"]) == audit_launch["manifest_path"]
            and safe_path(amendment_proof["prior_audit_status_path"]) == audit_launch["prior_status_path"]
            and proof.get("launcher_status_sha256") == MODEL_LAUNCHER_STATUS_SHA,
            "audited amendment/model launcher evidence differs")
    closure = proof.get("auditor_import_closure", {})
    require(closure.get(AMENDMENT_PREFIX + "audit.py") == AUDITOR_SHA and bool(closure),
            "amended audit import closure absent")
    for name, expected in closure.items():
        require(audit_launch["source"].get("files", {}).get(name) == expected
                and audit_launch["amendment"].get("files", {}).get(name) == expected,
                "amended audit source closure differs")
    require(proof.get("completed_before_prediction_read") is True and proof.get("source_sha256") == SOURCES
            and proof.get("plan_sha256") == PLAN_SHA and proof.get("resource_amendment_sha256") == RESOURCE_SHA
            and proof.get("prior_resource_amendment_sha256") == PRIOR_RESOURCE_SHA,
            "audited scientific/resource lineage differs")
    source_manifest = bound_json(args.source_manifest, SOURCE_MANIFEST_SHA)
    require(proof.get("source_manifest_sha256") == SOURCE_MANIFEST_SHA, "wrong frozen launch manifest")
    for name, expected in SOURCES.items():
        require(source_manifest.get("files", {}).get("src/" + name) == expected, "frozen scientific source differs")
    prefix = "reports/analysis/ac_masked_probe_recovery_budget_20261108/"
    for name, expected in (("audit.py", ORIGINAL_AUDITOR_SHA), ("RESOURCE_WINDOW.md", RESOURCE_SHA), ("BUDGET.md", PRIOR_RESOURCE_SHA)):
        require(source_manifest.get("files", {}).get(prefix + name) == expected, "frozen audit/resource evidence differs")
    config = bound_json(root / "config.json", proof["config_sha256"])
    completion = bound_json(root / "completion.json", proof["completion_sha256"])
    manifest = bound_json(root / "manifest.json", proof["manifest_sha256"])
    for value in (config, completion):
        require(value.get("status") == "complete" and value.get("scope") == "full"
                and value.get("source_sha256") == SOURCES and value.get("plan_sha256") == PLAN_SHA
                and value.get("resource_amendment_sha256") == RESOURCE_SHA
                and value.get("prior_resource_amendment_sha256") == PRIOR_RESOURCE_SHA, "complete bound run required")
    require(config.get("completed_units") == 15 and config.get("methods") == list(METHODS)
            and config.get("source_rechecked") is True and config.get("parent_rechecked") is True
            and config.get("original_selected_inputs_rechecked") is True, "final full-scope checks missing")
    require(completion.get("manifest_sha256") == proof["manifest_sha256"]
            and completion.get("config_sha256") == proof["config_sha256"], "completion hashes disagree")
    counts = audit.get("counts", {})
    require(counts == config.get("counts") == completion.get("counts") == manifest.get("counts")
            and all(counts.get(k) == v for k, v in COUNTS.items()), "incomplete or inconsistent 15-unit counts")
    files, hashes = manifest.get("files", {}), audit.get("input_sha256", {})
    require(manifest.get("scope") == "full" and manifest.get("schema_version") == 1
            and bool(files) and set(files) == set(hashes), "audited artifact inventory differs")
    require(all(record["sha256"] == hashes[name] for name, record in files.items()), "audit/manifest hash maps disagree")
    for name in ("units.csv", "summary.csv", "paired.csv"):
        path = root / name
        require(name in files and path.stat().st_size == files[name]["bytes"]
                and sha(path) == hashes[name], "consumed audited table changed: " + name)
        consumed[str(path)] = hashes[name]
    return root, audit, config, consumed, audit_launch


def csv_rows(path):
    """Read a small table only after final full-run/audit gates succeed."""
    with safe_path(path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def number(value):
    """Require a finite report value without replacing undefined entries."""
    result = float(value)
    require(math.isfinite(result), "nonfinite report value")
    return result


def boolean(value):
    """Parse explicit runner/auditor CSV booleans."""
    require(value in ("True", "False"), "undefined comparison flag")
    return value == "True"


def same_cell(left, right):
    """Match audit close(actual=bound run, expected=recomputed, tolerance=1e-10)."""
    if left == right:
        return True
    try:
        actual, expected = number(left), number(right)
        return abs(actual - expected) <= 1e-10 * max(1.0, abs(expected))
    except (ValueError, TypeError):
        return False


def recomputed_table(root, audit_dir, name, keys, consumed):
    """Bind recomputed tables by comparing every field against hash-bound run rows."""
    original = csv_rows(root / (name + ".csv"))
    path = audit_dir / ("recomputed_" + name + ".csv")
    digest = sha(path)
    recomputed = csv_rows(path)
    old = {tuple(row[key] for key in keys): row for row in original}
    new = {tuple(row[key] for key in keys): row for row in recomputed}
    require(len(old) == len(original) == len(new) == len(recomputed) and old.keys() == new.keys(), "recomputed row coverage differs")
    for key, row in old.items():
        require(row.keys() == new[key].keys() and all(same_cell(value, new[key][column]) for column, value in row.items()),
                "recomputed table disagrees with bound run: " + name)
    require(sha(path) == digest, "recomputed table changed while reading")
    consumed[str(path)] = digest
    return recomputed


def tables(root, audit_path, audit, consumed):
    """Retain all seven methods, six controls and 15 paired units in fixed order."""
    summary_rows = recomputed_table(root, audit_path.parent, "summary", ("method",), consumed)
    unit_rows = recomputed_table(root, audit_path.parent, "units", ("seed", "fold", "method"), consumed)
    paired_rows = recomputed_table(root, audit_path.parent, "paired", ("control",), consumed)
    summary = {r["method"]: r for r in summary_rows}
    units = {(int(r["seed"]), int(r["fold"]), r["method"]): r for r in unit_rows}
    paired = {r["control"]: r for r in paired_rows}
    require(len(summary) == 7 and set(summary) == set(METHODS), "seven-method scope differs")
    require(len(paired) == 6 and set(paired) == set(METHODS[1:]), "six-control scope differs")
    require(len(units) == 105 and set(units) == {(s, f, m) for s, f in AXES for m in METHODS}, "15-unit scope differs")
    screen = audit["fixed_screen"]
    comparisons = {r["comparator"]: r for r in screen["comparisons"]}
    require(isinstance(screen.get("advance"), bool) and set(comparisons) == set(METHODS[1:]), "full fixed screen absent")
    differences = [{"seed": s, "fold": f, **{"real_minus_" + m:
        number(units[s, f, "real"]["primary_mse"]) - number(units[s, f, m]["primary_mse"]) for m in METHODS[1:]}} for s, f in AXES]
    for method in METHODS:
        require(int(summary[method]["unit_count"]) == 15, "method unit count differs")
        for field in ("primary_mse", "seed_mean_sd", "descriptive_unit_sd", "seed0_primary_mse", "seed1_primary_mse", "seed2_primary_mse"):
            require(number(summary[method][field]) >= 0, "invalid nonnegative descriptive measure")
    for method in METHODS[1:]:
        row, verified = paired[method], comparisons[method]
        require(row["primary"] == "real" and int(row["unit_count"]) == 15 and boolean(row["fixed_screen_evaluated"]), "comparison scope differs")
        wins = sum(r["real_minus_" + method] < 0 for r in differences)
        require(wins == int(row["strict_unit_wins"]) == verified["unit_wins"], "strict paired-win counts disagree")
        require(boolean(row["contrast_passed"]) is verified["passed"], "audited fixed decision differs")
    require(screen["advance"] == all(r["passed"] for r in comparisons.values()), "overall advancement flag differs")
    return summary, paired, differences


def csv_bytes(rows):
    """Serialize full comparison tables in deterministic row/column order."""
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def markdown_table(headers, rows):
    """Format every fixed method/control without selecting favorable entries."""
    return "\n".join(["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
                     + ["| " + " | ".join(row) + " |" for row in rows])


def render(args):
    """Write a new report only after gates and recomputed-table bindings succeed."""
    root, audit, config, consumed, audit_launch = gate(args)
    audit_path = safe_path(args.audit)
    summary, paired, differences = tables(root, audit_path, audit, consumed)
    template = HERE / "REPORT_TEMPLATE.md"
    template_sha, renderer_sha = sha(template), sha(__file__)
    text = template.read_text()
    method_rows = [[LABELS[m], f"{number(summary[m]['primary_mse']):.8g}", f"{number(summary[m]['seed_mean_sd']):.6g}"]
                   + [f"{number(summary[m][f'seed{s}_primary_mse']):.8g}" for s in range(3)] for m in METHODS]
    contrast_rows = []
    for method in METHODS[1:]:
        row = paired[method]
        reduction = f"{number(row['relative_reduction']):+.3%}" if boolean(row["relative_reduction_defined"]) else "undefined"
        contrast_rows.append([LABELS[method], f"{number(row['primary_minus_control_mse']):+.8g}", reduction]
            + [f"{number(row[f'seed{s}_primary_minus_control']):+.8g}" for s in range(3)]
            + [str(int(row["strict_unit_wins"])) + "/15", "Pass" if boolean(row["contrast_passed"]) else "Fail"])
    status = "The fixed advancement screen was met." if audit["fixed_screen"]["advance"] else "The fixed advancement screen was not met."
    replacements = {
        "{{STATUS}}": status + " This conclusion is limited to the specified development reconstruction experiment.",
        "{{METHOD_TABLE}}": markdown_table(["Procedure", "Primary MSE", "SD of 3 seed means", "Seed 0", "Seed 1", "Seed 2"], method_rows),
        "{{CONTRAST_TABLE}}": markdown_table(["Control", "Real − control MSE", "Relative reduction", "Seed 0 Δ", "Seed 1 Δ", "Seed 2 Δ", "Strict unit wins", "Fixed screen"], contrast_rows),
        "{{AUDIT_AMENDMENT_LINKS}}": (f"Evidence: [adopted audit amendment]({audit_launch['document_path']}), "
            f"[amendment manifest]({audit_launch['manifest_path']}), "
            f"[preserved failed original audit status]({audit_launch['prior_status_path']}), "
            f"[successful amended auditor status]({safe_path(args.audit_launcher_status)}), "
            f"and [complete amended audit]({audit_path})."),
        "{{PROVENANCE}}": (f"Completed run: [{root.name}]({root}). Independent full audit: [audit.json]({audit_path}), "
            f"SHA256 `{args.audit_sha256}`. Original model source manifest "
            f"[source_manifest.json]({safe_path(args.source_manifest)}), SHA256 `{SOURCE_MANIFEST_SHA}`. "
            f"Amended auditor snapshot [source_manifest.json]({safe_path(args.audit_source_manifest)}), "
            f"SHA256 `{AUDIT_SOURCE_MANIFEST_SHA}`. Auditor process status SHA256 `{args.audit_launcher_status_sha256}`. "
            f"Runner internal elapsed time: {number(config['elapsed_seconds']):.2f} seconds; audit internal elapsed time: "
            f"{number(audit['elapsed_seconds']):.2f} seconds. Shared launcher accounting is documented separately and is not reconstructed by this renderer. "
            "The renderer checks the three recomputed reporting tables against their bound run tables; it does not repeat numerical or raw-matrix auditing."),
    }
    for key, value in replacements.items():
        require(key in text, "report template placeholder absent")
        text = text.replace(key, value)
    pending_note = ("This template remains unfilled until the complete 15-unit run and independent full audit under the adopted amendment pass, "
                    "and the auditor process finishes successfully. Rendering requires exact final audit, launcher-status, "
                    "model-source and amended-auditor-source bindings.\n\n")
    require(pending_note in text, "pending template note changed")
    text = text.replace(pending_note, "")
    require("{{" not in text, "unfilled report placeholder")
    payloads = {"REPORT.md": text.encode(), "method_summary.csv": csv_bytes([summary[m] for m in METHODS]),
                "fixed_comparisons.csv": csv_bytes([paired[m] for m in METHODS[1:]]),
                "paired_unit_differences.csv": csv_bytes(differences)}
    out = safe_path(args.out)
    require(out != root and root not in out.parents and out != audit_path.parent
            and audit_path.parent not in out.parents, "report output overlaps experiment/audit evidence")
    require(not out.exists(), "fresh report output directory required")
    for path, expected in consumed.items():
        require(sha(path) == expected, "consumed report table changed")
    proof = audit["provenance"]
    for name, expected in (("config.json", proof["config_sha256"]), ("completion.json", proof["completion_sha256"]),
                           ("manifest.json", proof["manifest_sha256"])):
        require(sha(root / name) == expected, "final run binding changed")
    require(sha(args.audit) == args.audit_sha256 and sha(args.source_manifest) == SOURCE_MANIFEST_SHA
            and sha(template) == template_sha and sha(__file__) == renderer_sha, "report evidence/source changed")
    out.mkdir(parents=True)
    for name, payload in payloads.items():
        with (out / name).open("xb") as handle:
            handle.write(payload)
    manifest = {"complete": True, "run": str(root), "audit_sha256": args.audit_sha256,
        "source_manifest_sha256": SOURCE_MANIFEST_SHA, "renderer_sha256": renderer_sha,
        "audit_source_manifest_sha256": AUDIT_SOURCE_MANIFEST_SHA,
        "audit_launcher_status_sha256": args.audit_launcher_status_sha256,
        "audit_amendment_sha256": AMENDMENT_SHA, "audit_amendment_manifest_sha256": AMENDMENT_MANIFEST_SHA,
        "prior_failed_audit_status_sha256": PRIOR_FAILED_STATUS_SHA,
        "model_launcher_status_sha256": MODEL_LAUNCHER_STATUS_SHA,
        "template_sha256": template_sha, "method_order": list(METHODS), "unit_count": 15,
        "consumed_artifact_sha256": consumed,
        "consumed_table_sha256": {path: digest for path, digest in consumed.items() if path.endswith(".csv")},
        "output_sha256": {name: hashlib.sha256(payload).hexdigest() for name, payload in payloads.items()}}
    with (out / "report_manifest.json").open("x") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    return {"complete": True, "output": str(out), "report_manifest_sha256": sha(out / "report_manifest.json")}


def main():
    """Require a final audit pin and explicit fresh local output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--audit-sha256", required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--audit-source-manifest", type=Path, required=True)
    parser.add_argument("--audit-launcher-status", type=Path, required=True)
    parser.add_argument("--audit-launcher-status-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(render(args), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
