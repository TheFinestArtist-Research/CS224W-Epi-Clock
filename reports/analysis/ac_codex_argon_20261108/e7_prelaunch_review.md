# E7 draft prelaunch review

Recorded 2026-11-08 02:57:53 PST. **Proposal remains unagreed. No E7 project-data fitting, GPU run or remote staging has occurred.**

The runner implements fixed r0 and r12 fitting stages, per-rotation full refitting, unchanged scoring group 1, retained E4 trajectory order, and a separate offline saved-age prediction ensemble. Root reviewed the partition/fitting and pre-data gate boundaries. An independent scientific reviewer found no recipe blocker. Frozen E2–E5 sources are unchanged.

Reported author CPU checks on generated data passed exact retained E4-function r0 predictions/available metadata, fresh preparation in all three rotations, fixed scoring rows, scoring-label invariance, original model seeds, complete 405 fitting-record / 135 ensemble-record coverage, and per-rotation summaries. This is synthetic function parity, **not yet parity against the actual E4 project results**. That requires the proposed full 15-unit GPU r0 stage and an independent audit.

The independent r0 auditor passed a generated full-schema roundtrip with 15 units, 135 records, 133,191 predictions and 6,615 exact metadata comparisons. Fifty corruption cases were rejected, including incomplete status before score-file access, stale E4 artifacts/audit, missing coverage, prediction/metadata changes, failed launcher, source drift, symlinks and closed paths. An independent static reviewer found no must-fix issue. The runner's separate portable-gate test accepted the valid evidence and rejected 14 altered cases. These are correctness checks, not accuracy results.

The portable gate binds the successful r0 launcher status, source/dependency/launcher identities, all seven r0 artifacts, four E4 reference artifacts, E4 audit and its reviewed manifest. Explicit relocation roots allow use on the GPU only when exact bytes match. RP-only historical fields are excluded as not applicable; unsaved E4 initial weights, row/screen hashes and target normalization are disclosed as historically unavailable. r12 verifies gate evidence before project-data loading and uses the same source and runtime.

Both stages and any retries share the proposed 3,600-second execution cap and existing 18:02:58Z session deadline. The sole launcher records all attempts and subtracts their elapsed execution; the gate does not grant a fresh budget or launch authorization. Successful r12 launcher status/provenance and an independent full-fitting audit are required before offline ensemble generation. The resulting ensemble then receives independent arithmetic/metric checks. A separate completed-run analysis helper is being prepared on synthetic data only.

## Reviewed pins

- `src/rotation_stability_codex_ac.py`: `54eb4df569c900015b1a3d672f41ecff1df80eff2e02bbfad97b48e01c766fcf`.
- `reports/analysis/ac_codex_argon_20261108/audit_e7.py`: `fffa6e031ffca808f1522e022f3ce8ac62141a773b9992688a7cbff0b6c54399`.
- `reports/analysis/ac_codex_argon_20261108/rotation_proposal.md`: `904594b04f4497a8b4ecfd107ac7200fe2818c42f4ac8b876158806c64b36e26`.
- `reports/analysis/ac_codex_argon_20261108/e4_analysis/manifest.json`: `ddac95f4a4f1d25a7a482ac8d69e5a55b84d49deec0000c205cd0003a5525354`.

## Completed-run analysis review — 2026-11-08 03:07:45 PST

`analyze_completed_e7.py` is ready at SHA256 `844f3464160302153ade72dc6e7b7c49c953608699ecfc124cc5b26326b2a446`; the adjacent README documents both modes. Independent review passed the completion/artifact sequence, 405/135 coverage, independent age averaging, matched identities, 75 frozen contrasts, stronger pooled-MLP ensemble reference and cohort weights. Synthetic checks passed 25 corruption rejections, including an explicit distinction between averaging predictions and averaging errors. Valid epoch −1 and unconverged native fits remain reportable. Root reviewed the stage, arithmetic and contribution boundaries. No actual E7 scores or project-data fitting occurred. This supersedes the earlier note that this helper was being prepared; the proposal remains unagreed.
