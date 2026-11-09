# E5 completed-result analysis preparation

This plan was prepared before E5 results were read. Execution is now complete:
the root agent confirmed the successful full run and passing e5_audit before
the analysis was run. README.md contains the descriptive tables;
INTERPRETATION.md separates the fitting, selection and transfer findings.

analyze_e5.py requires the completed full run (15 units / 210 outputs) and a passing
audit_e5.py report for the same run and frozen source. Its completion guard runs
before it reads performance rows. It also checks agreement with the auditor's
recomputed scoring metrics and recorded objective checks.

Planned outputs preserve both checkpoint selectors and compare each neural model
with native ElasticNet on the same CpG panel under the matched validation selector.
The original full-panel EN MSE selector and existing pooled-selected MLP-S remain
additional fixed references. Cohort-MAE and pooled MAE stay separate.

The direct solver diagnostic compares explicitly penalized full-panel Adam with
the native full-panel MSE-selected EN at the exact same alpha. Selected and final
objective decompositions, native convergence flags/gaps, and checkpoint epochs
are retained. Final iterates appear once per unit, because both selectors share
the trajectory. The final iterate is not necessarily the best fitting iterate.
No favorable objective ordering is required. MLP penalty/total fields remain N/A.

Only descriptive paired means and the three fold-seed means will be shown.
These reused development units overlap; there are no independent-unit confidence
intervals or significance claims. Poorer scoring performance alone is not an
optimization diagnosis.

Run synthetic checks without opening any result:

    .venv/bin/python reports/analysis/ac_codex_argon_20261108/e5_analysis/analyze_e5.py --self-check-only

After the root agent confirms the completed full run and passing audit:

    .venv/bin/python reports/analysis/ac_codex_argon_20261108/e5_analysis/analyze_e5.py --run <completed-E5-run> --audit-dir <passing-full-E5-audit-directory>

Existing analysis products cannot be overwritten.
