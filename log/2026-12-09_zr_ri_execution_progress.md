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

## Candidate replay and actual RI-15

Scripts/ri_replay_audit_zr.py independently loaded all eight neural candidate configurations and three model repetitions for each of the first four complete development units. All four passed replay of validation-only configuration selection, exported transformed-age predictions, cohort and pooled MAEs, validation-selected EN blend weights and fixed 50/50 blends. No model choice was changed by this audit.

Actual RI-15 LightGBM is now running as a separate CPU worker, rather than treating the histogram-boosting reference as a reproduction. Its frozen ri15_manifest.json specifies support versus pooled-2000 inputs, leaves 15/31, learning rates .03/.1, three repetitions, 25-tree blocks, at most 40 blocks, four stale validation blocks, cohort-mean validation MAE in years. L2=10, feature and row subsampling=.8, minimum leaf size 20, max_bin=63, eight threads. Block-specific seeds are fixed from the repetition and block indices; both uninterrupted and resumed execution use the same block transitions. Each atomic last.pt stores the current and best LightGBM model strings plus counters/configuration, permitting a complete block restart. verify_ri15_resume_zr.py passed exact model-string equality after interruption and restored a missing completion marker. Three-repetition ensembles select the configuration only on validation before internal scoring. This is 360 additional CPU fits over the 15 planned units.

The detached supervisor now covers all six workers, and completed RI-15 results join the same consolidated summary. These are new exploratory development experiments; no outer-test or benchmark scoring was introduced.

## Parallel CPU continuation

The actual LightGBM worker was split into two deterministic, disjoint unit shards (--shards 2 --shard-index 0/1), each retaining eight CPU threads. The previous single worker was identified by its exact command and stopped; both replacement workers resumed the same checkpoint/configuration format under supervision. Both shard commands and forward boosting-block progress were verified from live Win32 process state and separate console logs. No GPU process was stopped. Model grids, seeds, validation selection and scoring rules are unchanged. The supervisor now manages seven processes (including two LightGBM shards). JSON persistence now uses process-specific temporary filenames to avoid concurrent manifest-write collisions. The previously tested blockwise recovery path is unchanged.

## Runtime scheduling and system availability

The personal machine is an Intel Core i9-14900F (24 cores, 32 logical processors) with the previously recorded RTX 4070. After starting the second LightGBM shard, two short 10-sample GPU observations averaged 70.2% and 73.4% (before and after lowering CPU-worker priority); these brief, phase-dependent samples do not establish a scheduling improvement. Both CPU shards now run at BelowNormal priority, verified from live process state, while GPU training continues at its existing priority. The supervisor preserves that setting after worker recovery and tolerates exit races during priority updates.

The supervisor now issues a process-scoped SetThreadExecutionState system-required request, clearing it on normal exit; Windows also releases it when the requesting process terminates. No permanent power-plan setting was changed. wake_request.json records a successful API return (previous state 2147483648) from supervisor PID 88172. The administrator-only powercfg /requests read was unavailable; no elevation or permanent system change was attempted for it. Seven live research worker processes and their exact shard assignments were verified, and supervisor_v7_stderr.log was empty. RI-21 preparation had reached s1_f1; the first neural queue was training unit 6. No scientific configuration or selection rule changed during these runtime adjustments.

## Ahead-of-training preparation and all-unit audit

A complete progress snapshot corrected the earlier impression from isolated boosting-block lines: LightGBM had already completed all seven available units (168 fits), and its CPU workers were waiting for additional prepared inputs. scripts/ri_status_zr.py now reports verified live process command lines, checkpoint completion markers by RI, available preparations, checkpoint age, GPU snapshot and a deliberately rough initial-queue wall-clock ETA. progress.json is a status artifact, not a scientific result or GPU compute-time estimate.

Prepared inputs are now published immutably by a shared prepare_cache function using the same team preparation calculations. A dedicated reverse-order lookahead producer made all 15 input caches available; it finished normally at 04:03:08 PST and is not repeatedly restarted after completion. The main runner skips completely finished units and consumes the same immutable caches. Checkpoint migration v3 records the scheduling-only source SHA change; scientific grids, partitions, preprocessing calculations, target transforms and selection criteria are unchanged. The main and both CPU workers were deliberately resumed with the new scheduler while GNN training continued. Live process/console checks verified their actual recovery.

LightGBM shard ownership now derives from the stable numerical seed/fold unit identity, rather than the index in a changing directory listing; this prevents unit reassignment as the reverse-order producer creates new directories. All three model exact-recovery tests passed again. verify_cache_publication_zr.py exercised two real Windows processes racing to publish distinct cache payloads: the winning complete payload remained intact, later publication did not change its hash, and temporary files were removed. The full 15-unit integrity audit then passed row, cohort and donor isolation against the outer folds, target standardization and raw-data reconstruction of all cached designs. Verified preprocessing exports and integrity_audits.json cover all 15 units.

At the 04:04 status snapshot, seven research workers remained active after producer completion, RI-21 had prepared 12 panels, and LightGBM had 230 of 360 completion markers. The initial neural queue had eight fully scored units; graph controls had six. Partial counts are progress only and do not support a performance conclusion. No outer-test predictions or new benchmark scoring were introduced.
