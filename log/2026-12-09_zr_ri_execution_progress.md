# RI execution progress — 2026-12-09 03:31 PST

The experiment remains active under the user's explicit instruction to continue until stopped.

## Implemented and running

- Integrated `ac/final-gpu-push` by fast-forward in an isolated local branch, preserving all original checkout modifications.
- Initial neural queue: 360 fits across 15 internal development units. TabM/MLP/MSE/Huber/pairwise candidates are frozen before scoring.
- CPU references and a separate validation-only selection/scoring watcher are active.
- RI-03: 360 additional small GCN fits (4 graph arms × 2 learning rates × 3 repetitions × 15 units). Fitting-only co-methylation graph, degree-preserving rewiring, ER, and empty graph. Hidden size 16, one message-passing layer, existing linear skip, same feature support/partitions as the TabM queue. Each graph arm selects its learning rate using validation only.
- RI-21: CPU preparation active, with GPU work waiting for the first neural queue to complete. Three 2000-CpG feature panels: pooled correlation, within-cohort centered correlation, and equal-budget union. Same MLP and TabM candidates (one fixed configuration each), three repetitions, all 15 units: 270 fits. This tests feature screening rather than graph benefit.
- Recovery supervisor monitors the initial neural, CPU, scoring, and graph workers, restarting missing processes with new console logs. RI-21 currently has manual checkpoint restart; add it to supervision during the next supervisor refresh.

## Verification

- Synthetic interruption test: both MLP and TabM recovered the exact final model parameters versus uninterrupted training under deterministic CUDA settings.
- Synthetic RI-21 confounding test: a cohort-only feature has near-perfect pooled age correlation but zero within-cohort correlation; the within-cohort signal remains correlated at 1.0.
- Full repository command: `python -m pytest -m "not thirdparty and not needs_data and not gpu" -q`: 575 passed, 16 failed, 12 skipped, 42 deselected, 7 errors, 10 subtests passed in 276.29 seconds. Several failures/errors are confirmed missing historical result fixtures in the sparse clone, one is confirmed Windows `os.killpg` incompatibility, and others include an existing frozen-source-manifest mismatch and golden output drift. These have not all been independently resolved. No claim that the full repository suite passes. None of these tests imports the new standalone scripts; the new scripts have separate real-data execution and targeted recovery checks.
- GPU observed at 98% utilization, approximately 6.7 GB VRAM used while the initial and graph queues run concurrently. Utilization varies by data preparation/checkpoint phase.
- Input matrix, CpG list, sample table, frozen split and QC files have SHA-256 hashes saved in `input_hashes.json`.

## Interpretation limits

Do not select further configurations based on internal scoring outcomes and then present the same outcomes as independent confirmation. The current results are exploratory internal cohort holdouts, not new outer LSO or benchmark evaluation. RI-19 is only a pairwise-loss-inspired ablation; the histogram boosting reference is not a LightGBM reproduction. RI-03 uses one-layer width-16 GCNs and cannot establish conclusions about every GNN architecture.

## Recovery

Read `reports/plan/ri_continuous_zr_20261209.md` for exact commands, paths and checkpoint layout. For RI-03/RI-21 use `scripts/ri_graph_zr.py` / `scripts/ri21_zr.py` with the same `--run` directory. All workers honor the common run-root `STOP` file. Preserve the frozen manifest and source bytes for the initial neural runner; changes require a separately named run or a documented compatible checkpoint migration.

## Recovery verification and source migration

All five research workers are now supervised, including RI-21. The supervisor itself runs hidden and detached as PID 68128; its lock and stderr/stdout files live in the run directory. An intentional interruption of only the CPU reference worker was automatically recovered at 03:34:45 PST, recorded in supervisor.log. GPU training continued. The scorer was refreshed separately and automatically recovered after adding graph/RI21 JSON outputs to the consolidated summary.

Checkpoint source migration v2 was recorded in checkpoint_migration_v2.json with old/new source SHA-256 values. It only adds atomic retention of the best model inside last.pt and recovery of an already-completed final epoch before done.pt was written; candidate configurations, data partitions and selection rules remain unchanged. Existing live workers keep their loaded code until restart; restarted workers use the hardened implementation and can consume legacy checkpoints with consistency checks. Targeted tests now pass exact recovery for MLP, TabM and GNN, including missing derived best.pt reconstruction and interrupted completion marking.

## Independent artifact audit

The next continuation independently audited prepared units s0_f0 through s0_f4 with scripts/ri_verify_artifacts_zr.py. All five passed: no overlap of rows, merged cohorts, or donor identities across fitting, validation and development scoring; all outer-test rows excluded; age vectors and fitting-only target standardization agree with source metadata. Raw selected methylation values were read only for those three internal roles. Recomputed fitting-only imputation/scaling reproduces all three cached design matrices within the declared 1e-5 tolerance (the first unit maximum absolute difference was about 3.1e-14). preprocessing_verified.npz exports selected CpGs, filling values, centers, scales and transformed-target parameters per unit; integrity_audit.json records checks and artifact hash. The audit does not establish biological generalization or performance significance.
