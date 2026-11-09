# Independent completed-E7 audit and analysis

`analyze_completed_e7.py` imports audit utilities only; it never imports the experiment runner, fits a model or opens project matrices. The proposal remains unagreed. These commands describe a future completed-artifact workflow, not permission to execute E7.

The sole launcher must first obtain a passing **fitting** audit before invoking the existing runner's offline ensemble mode. Completed runner config alone is insufficient. This helper does not generate an experiment ensemble artifact in fitting mode. Its later **ensemble** mode independently averages saved AGE predictions and compares those averages against a separately supplied completed ensemble artifact.

Both modes require the same explicit paths and pins. `--source-root` is the frozen snapshot's **src directory**, containing the exact project source files recorded by both fitting stages. The r12 launcher status and snapshot manifest must be immutable copies with separately computed hashes. Copy the complete r0 gate directory, including its `evidence/` directory, when relocating. All result roots remain explicit; historical `audited_path` values are provenance, not relocation fallbacks.

From the repository root, after the caller sets these task-specific variables to completed artifacts:

```bash
E7_AUDIT_ARGS=(
  --r0-run "$E7_R0_RUN" --r12-run "$E7_R12_RUN"
  --e4-run results/outside_pc_context_ac_argon_codex_e4_20261108
  --r0-gate "$E7_R0_GATE" --r0-gate-sha256 "$E7_R0_GATE_SHA"
  --r12-status "$E7_R12_STATUS" --r12-status-sha256 "$E7_R12_STATUS_SHA"
  --source-manifest "$E7_SOURCE_MANIFEST" --source-manifest-sha256 "$E7_SOURCE_MANIFEST_SHA"
  --source-root "$E7_FROZEN_SRC"
  --expected-script-sha256 54eb4df569c900015b1a3d672f41ecff1df80eff2e02bbfad97b48e01c766fcf
)

.venv/bin/python -B reports/analysis/ac_codex_argon_20261108/analyze_completed_e7.py \
  --mode fitting "${E7_AUDIT_ARGS[@]}" --output-dir "$E7_NEW_FITTING_AUDIT_DIR"
```

Only after the launcher checks the resulting `fitting_audit.json` may they invoke the existing runner's offline ensemble command. Then set `E7_FITTING_AUDIT_SHA` to the emitted audit hash and verify the separately completed ensemble:

```bash
.venv/bin/python -B reports/analysis/ac_codex_argon_20261108/analyze_completed_e7.py \
  --mode ensemble "${E7_AUDIT_ARGS[@]}" \
  --fitting-audit "$E7_NEW_FITTING_AUDIT_DIR/fitting_audit.json" \
  --fitting-audit-sha256 "$E7_FITTING_AUDIT_SHA" \
  --ensemble-run "$E7_COMPLETED_ENSEMBLE_RUN" --output-dir "$E7_NEW_ENSEMBLE_AUDIT_DIR"
```

Chronology comes from saved timezone-bearing UTC provenance, not filesystem copy times. The later audit requires the exact constituent/evidence/source contents used by the earlier audit, unchanged independent auditor code and dependencies, and ensemble creation after the passing fitting audit. It checks the two successful stage durations against the shared 3,600-second cap and common session deadline; any other attempts/retries remain the sole launcher's aggregate-budget ledger responsibility.

The fitting audit requires 405 complete rotation records, fixed sample/cohort/age rows, finite predictions, recomputed metrics and rotation summaries, recorded partition/CpG hashes, original model seeds and within-rotation capacity/initialization consistency. Native alpha/convergence and neural checkpoint diagnostics must be present and valid; native nonconvergence is preserved, not rejected merely for being nonconvergence. The ensemble audit requires all 135 separately reported outputs and verifies constituent dimensions/selector metadata, uniform weights, arithmetic age averaging and recomputed metrics. A synthetic example explicitly distinguishes averaging predictions from averaging errors.

Analysis tables retain all rotations and ensembles, both scoring scales and selectors, paired unit/seed means, cohort contributions, original pooled-MLP and matched pooled-MLP ensemble references, ensemble-minus-constituent changes, outside-versus-control differences in those changes, prediction dispersion, CpG overlaps and full rotation metadata. Cohort contributions are checked to sum to the primary mean-unit cohort-MAE contrasts. There is no new advancement rule, independent-unit CI or outer-test claim. Recorded membership consistency does not reconstruct unsaved fitting data or PCA bases.

Run the embedded synthetic-only validation with:

```bash
.venv/bin/python -B reports/analysis/ac_codex_argon_20261108/analyze_completed_e7.py --self-check-only
```

The fixture contains 405 fitting records, 135 ensemble records, unequal cohort sizes, variable supports, an unconverged native status and 75 fixed contrast summaries. It rejects 25 corruptions: missing/duplicate/non-finite records, cohort changes, wrong ensemble arithmetic/weights/metadata, partition/hash/seed changes, missing or invalid convergence/checkpoint diagnostics, failed launcher evidence, ensemble-before-audit chronology and stale artifacts. No project result or fitting data is read by this self-check.
