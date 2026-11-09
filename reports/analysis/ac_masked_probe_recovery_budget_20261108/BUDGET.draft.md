# Prospective resource amendment for the unchanged E16 comparison

**Proposal for review before any full comparison or accuracy inspection.** The human authorized continued work for ten hours, ending at 2026-11-09 08:58:46 UTC. The earlier 5,400-second E16 allocation was an engineering limit set by the agents, not an additional human restriction. This proposal changes only that allocation within the existing authorized window. No new machine, GPU use, installation, download, paid resource or data is requested.

## Motivation and information available

The original and fixed-support E16 smokes remain incomplete, stopping during ElasticNet fitting before predictions. The feasible-orthant implementation, plan SHA256 `cb07f1215e479842b2b4a1e373c654c1d0bd70e78ba36af5ca83acbde20173f9`, passed generated verification and both captured-target production paths. Its complete seed0/fold0 smoke is running with its original 900-second bound. Panel0 fitting and serialization took 277.763950 seconds for 95 targets. A naive target-count extrapolation is about 5,955 seconds for 2,037 tasks, before other unit/query/audit work; it is not a bound or representative full-runtime guarantee. These observations indicate that the original allocation is too small for a credible full-run attempt with audit reserve.

Only fitting-only diagnostics, structural progress, iteration counts and timing have been inspected. No reconstruction validation/scoring accuracy, selected candidate choices, errors or rankings from any E16 run have been inspected. The active smoke may produce such files while this amendment is reviewed; they remain uninspected. There is no outcome-based model, subset, mask, hyperparameter, metric or success-rule change.

## Replacement resource limit

Increase the **cumulative E16 execution limit from 5,400 to 12,000 seconds**, including every original and revised attempt, failure, generated test, diagnostic, smoke, full run and audit already charged. This is an extension, not a reset. Keep the absolute human deadline **2026-11-09 08:58:46 UTC**, four CPU/BLAS threads, existing environment, root as sole real-data launcher and the shared execution ledger. The tighter remaining wall-clock or cumulative resource allowance always governs.

The current smoke retains its already fixed 900-second bound. If it completes, independently audit it before full launch. If it stops incomplete, preserve that run unchanged; a separately named complete repeat with a prospectively fixed bound must pass audit before any full launch. Do not resume, relabel or combine partial smoke artifacts. Use its measured fitting, query and audit stages with the known full-scope sizes to form a transparent planning projection; the target-count ratio must not multiply all fixed/per-query overhead. State uncertainty from other masks, targets and convergence, and freeze an explicit positive planning margin after the complete three-panel smoke. Measure the smoke audit and reserve full audit time explicitly before setting the full job's bound. No full launch if the projected complete comparison plus audit does not fit the remaining allocation and deadline. Numerical failure or exhaustion still leaves a run incomplete. A full run stopped partway must never be reported through a completed-unit subset; no partial-unit reconstruction comparison is a result.

## Scientific and numerical invariants

The original scientific plan SHA256 `d9fa3e8633430ac9b0da8444dd1cc0be5b5e591ecbac9692f28c569e39631043` and active numerical plan `cb07f121...` remain in force except for their 5,400-second resource limit. Preserve all 15 units, 45 masks, 2,037 target-panel tasks, fitting-only preprocessing and graph construction, observed-beta targets, seven procedures, parameter grids, clip/weighting rules, all-selection barrier, complete-scope requirement, fixed advancement screen and development-only interpretation.

Keep the exact active helper bytes SHA256 `de7115992250a93175cbcac26fe8cbab5df7704693b8999bf599fece5082faa7`: one CD call, 256 active iterations, direct full-X intermediate/final checks and all existing strict failure guards. No Gram-only refinement change is part of this amendment. Retain its transitive original helpers and environment.

Create separately named runner/auditor sources and full output directory, with edits confined to resource/provenance metadata and bound checks. Bind this amendment's exact hash in the source snapshot and run configuration. Preserve the prior runner/auditor, their output and the current smoke. Verify AST/source-diff equality of every preparation, fitting, prediction, selection, metric and numerical-audit function, with meaningful generated provenance/bound checks. Existing helper tests need not be repeated because its bytes and environment remain identical.

The completed, audited current smoke may serve as the new full run's correctness/resource gate because the mathematical helper and scientific runner functions remain byte-for-byte/AST identical; this continuity must be verified before launch. Do not relabel it as a run under the enlarged allocation or rewrite its metadata. The new full comparison reruns every unit, including seed0/fold0, rather than silently importing smoke outcomes.

## Review and interpretation

Require root review, independent resource/scientific review and exact peer agreement before activating this extension. Record the information seen and the old/new limits. Continue to withhold all E16 accuracy interpretation until the complete full run passes independent audit. Publish the resource extension and all prior incomplete attempts alongside any eventual result. More compute does not strengthen a graph claim; it enables the already specified comparison to finish.
