# Continuous RI experiments, 2026-12-09

Operator: Zhiyun Ren (zr), assisted by Codex. Personal RTX 4070, 12 GB. All execution and caches live under `C:\Users\zyren\cs224w_ri_runs`, outside synchronized storage. Original dirty research checkout is unchanged.

## Source integration

Isolated branch: `codex/zr-ri18-continuous`. Fast-forwarded main `466b19c` to `origin/ac/final-gpu-push` at `410c093`; this also incorporates `ac/enet-support`. Other branches were inspected and not merged wholesale because they alter unrelated experimental pipelines. No push or shared-document changes are required for local experiments.

## Registered first queue

- 15 internal development units: frozen outer split seeds 0–2, folds 0–4. Outer-test rows are excluded entirely. The remaining cohorts are divided into six groups using the existing team helper: group 0 validates, group 1 scores, groups 2–5 fit. Donor and merged-cohort separation follows the team files.
- Top-2000 screening, imputation/scaling and EN coefficient paths use fitting rows. EN alpha is chosen by inner-validation transformed-age MSE, and the resulting support therefore depends on validation labels. Random training parts generate crossfit predictions, not alpha selection by random CV. Neural checkpoint/LR/mixture selection reuses this validation. Fixed scoring cohorts remain excluded. This reproduces the integrated reference; it is not wholly fitting-only support selection.
- RI-18: official TabM 0.0.3, 2 blocks, width 128, dropout .2, k=8 with lr=.001 and k=16 with lr=.0003. Individual-member MSE is optimized before averaging predictions.
- RI-02 matched MLP reference; RI-05 MLP Huber loss; RI-19 exploratory MLP with a pairwise transformed-age difference penalty of .25. The RI-19 candidate is an inspired ablation, not a complete MAPLE reproduction.
- Each MLP objective has learning rates .001 and .0003. All neural candidates use weight decay .0001, 3 initialization seeds, batch 128, maximum 500 epochs, patience 40, validation cohort-mean MAE in years for checkpoint selection. This is 360 neural fits overall.
- Concurrent CPU references: grouped-CV Ridge on the support, original EN on its 2000-CpG panel, and an exploratory histogram boosting reference (7/15 leaves, 300 iterations). This boosting reference is not a LightGBM reproduction of RI-15.
- Freeze candidate configurations before scoring. For each family, average the 3 fitted seeds per configuration, then choose the configuration on validation only. Report standalone predictions, a fixed 50/50 EN blend, and a validation-selected EN blend with weights {0,.1,...,1}. Internal scoring outcomes never choose configurations or weights. Results are exploratory and must not be described as new independent outer-test confirmation.

## Files and recovery

Run root: `C:\Users\zyren\cs224w_ri_runs\runs\ri18_20261209_a`.

`manifest.json` freezes candidates, epoch cap, units, and runner source SHA256. `events.jsonl` records orchestration. Each unit has an atomic `prepared.pt` with training-only selected features/scalers represented by its prepared designs and selected CpG indices, row partitions, and EN predictions. Each candidate has an epoch `events.jsonl`, atomic `last.pt` (model, optimizer, CPU/CUDA/Python/NumPy RNG, counters), `best.pt`, and `done.pt`. Completed candidates are skipped. CPU results, neural results and selected predictions are stored per unit. The scorer writes `summary.csv` atomically.

On restart set `CS224W_DATA=C:\Users\zyren\cs224w_ri_runs\data` and `PYTHONPATH=C:\Users\zyren\cs224w_ri_runs\dependencies`; run the personal CUDA Python at `C:\Users\zyren\venvs\cs224w-cuda\Scripts\python.exe` from the isolated code checkout:

```powershell
python scripts/ri_continuous_zr.py --run C:\Users\zyren\cs224w_ri_runs\runs\ri18_20261209_a
python scripts/ri_cpu_zr.py --run C:\Users\zyren\cs224w_ri_runs\runs\ri18_20261209_a
python scripts/ri_score_zr.py --run C:\Users\zyren\cs224w_ri_runs\runs\ri18_20261209_a
```

Use the full personal Python path above rather than an arbitrary `python`. Start the three commands in separate processes. A `runner.lock` prevents duplicate GPU queues. If a machine/process crash leaves it behind, verify that its recorded PID is no longer the experiment runner before removing that stale lock. Do not remove a live runner's lock. A `STOP` file in the run root requests an orderly stop at an epoch boundary; remove that file only when resumption is authorized. Maximum-epoch and early-stop checkpoints retain exact optimizer/RNG state, and completed fits need no replay.

`verify_ri_resume_zr.py` passed exact parameter comparisons for uninterrupted versus interrupted/resumed training for both MLP and TabM under deterministic CUDA settings. The production queue uses ordinary CUDA execution, which can have hardware/kernel nondeterminism.

## Current limitations and follow-up

The first queue does not yet run GNN or RI-21 stable feature selection. Run those as separate, frozen follow-up queues; do not relabel this non-graph study as evidence for graph benefit. Add input and dependency hashes to a supplemental provenance file. Check full repository test failures before changing any team source. Preserve all original benchmark/test outcomes and approved protocol files.

## Updated orchestration and recovery

Use scripts/supervise_ri_zr.ps1 from the isolated checkout to supervise the main neural queue, graph queue, CPU references, scorer, RI-21, two disjoint RI-15 LightGBM shards and the finite lookahead preparation producer. The producer exits after all 15 caches exist; the supervisor does not restart completed preparation. Live supervisor identity is recorded in supervisor.lock, and successful temporary system-wake activation is recorded in wake_request.json. Verify the recorded process command before removing any stale lock. A live supervisor must not be started twice.

The supervisor keeps CPU boosting at BelowNormal priority so it can coexist with CUDA launch work. No permanent Windows power-plan change is made. All workers share the same STOP file. The producer publishes immutable prepared.pt inputs atomically without replacing existing caches. Main-runner source migrations v2/v3 are recorded in separate JSON files; both are recovery/scheduling changes, preserving the registered scientific configuration. Do not change the manifest to bypass an unexpected configuration mismatch.

Actual LightGBM is scripts/ri15_lightgbm_zr.py, with --shards 2 --shard-index 0 or 1, supervised separately. It is distinct from the earlier histogram-boosting proxy. Each worker saves complete 25-tree blocks with current/best model text and counters in atomic last.pt files; exact blockwise recovery was tested. Graph and RI-21 recovery commands are unchanged. scripts/ri_status_zr.py --run <run-root> writes progress.json, using real process state and completion markers. Its initial-queue ETA is wall time only and excludes ongoing graph, RI-21 and CPU work.

scripts/ri_verify_artifacts_zr.py audits all prepared inputs and exports fitting-only preprocessing parameters. scripts/ri_replay_audit_zr.py independently replays completed neural candidate choices, blends, predictions and metrics. Both operate only on the registered internal development roles and excluded outer-fold identities.

## CPU follow-up and concurrent RI-21

The actual RI-15 round is complete (15 units, 360 fits); cpu_complete_summary.md in the run root reports only fully completed and replayed CPU families with three split seeds. RI-01/RI-06 follow-up commands use scripts/ri01_enet_zr.py --run <run-root> --shards 4 --shard-index N, N in {0,1,2,3}. The supervisor starts all four shards and applies the existing lower CPU priority. Each shard evaluates four independent panel/weighting paths in parallel. A path covers 48 alpha/ratio configurations; progress markers for RI-01 and RI-06 count completed paths, unlike the single-fit markers for neural/LightGBM experiments. ri01_manifest.json records the full scientific grid. Recovery is at the completed-alpha boundary, preserving warm coefficients and best selected coefficients. Exact recovery and concurrent-versus-serial coefficient agreement were tested.

RI-21 now starts GPU training once every fixed input panel is ready. It runs concurrently with the initial neural and graph queues. The earlier statement that it waits for the initial neural queue is superseded by this scheduling change; the frozen scientific candidates and selection rules are unchanged. scripts/ri15_replay_audit_zr.py audits actual LightGBM predictions and choices. scripts/ri_cpu_summary_zr.py requires complete coverage and replay before summarizing the first CPU round. No incomplete GPU family is mixed into that summary.

## RI-18B and best-checkpoint metadata

RI-18B is independently registered after the complete CPU round and partial initial GPU development results. It compares official piecewise-linear feature embeddings (16 fitting-only quantile bins, 8-dimensional embeddings, width 128) with a wider plain TabM (width 512), each with lr .001/.0003 and three repetitions, on the exact original EN support. Total: 180 fits across 15 fixed units. The supervisor starts scripts/ri18b_embeddings_zr.py --run <run-root>; it waits for the initial 360 fits and then continues the GPU work. ri18b_manifest.json pins its own source and trainer; do not change that manifest to bypass an unexpected mismatch. The control is wider, not parameter-matched. Generic tabular embedding recommendations do not establish a gain for this methylation dataset.

New best.pt snapshots contain validation-selected inference weights and truthful best_epoch metadata; full exact resumption always uses last.pt. Legacy best-epoch labels from a reconstructed snapshot can be recovered from last.pt as epoch minus stale, or checked against the per-epoch validation log. Migration v4 changes metadata only and preserves all training and selected weights.

RI-21 pooled2000 is pairwise-complete screening, unlike the original EN mean-imputed correlation screen. The all-unit panel audit reports 1993-2000 common features out of 2000 and preserves its indices separately. Existing cached panels and results remain as originally registered. Feature-matched support comparisons remain the exact original support; pooled-panel comparisons must disclose the screening difference.

## Current recovery entry point (06:00 PST)

The authoritative code checkout is C:\Users\zyren\cs224w_ri_runs\code and the run root is C:\Users\zyren\cs224w_ri_runs\runs\ri18_20261209_a. Earlier queue descriptions above are historical. The initial neural, GNN, RI21, RI15 and RI18B families are complete; do not start duplicate producers. The supervisor retires each completed family after all 15 unit result files exist. Active work is RI16 on two GPU shards, RI01/RI06 on four CPU shards, RI01B on two CPU shards, and the results collector. All are private exploratory development runs and share the run-root STOP request.

Start only scripts/supervise_ri_zr.ps1 in a hidden PowerShell process after verifying no live supervisor already owns supervisor.lock. It supplies the local data/dependency paths and starts missing workers with exact shard arguments; existing workers are preserved. Verify real process command lines, not a lock file alone. last.pt is the resumable state; best.pt is inference-only. Do not overwrite scientific manifests on mismatch. Source-only approved recovery migrations are separately documented; unexpected scientific mismatches require investigation.

RI16 uses five out-of-fit validation rotations with scoring group 1 never fitted. Four new rotations generate 720 additional fits; original rotation predictions are reused. Each rotation rebuilds fitting-row screening/preprocessing and validation-selected EN support, selects its own neural configuration and EN weight on its own validation, and contributes transformed-age predictions to a fixed final mean. Do not validate the full ensemble on a member's fitting cohort. ri16_integrity_zr.py reconstructs available fitting transforms and checks row/donor/cohort/outer isolation; ri16_replay_audit_zr.py replays completed weights, selection and aggregation. Each audit explicitly reports incomplete coverage until all 15 units are available.

RI01/RI06 path completion does not assert numerical convergence: original selected models can hit 5000 iterations. ri01_replay_audit_zr.py checks saved coefficients, logged selection and cap counts. RI01B is a separate fixed-selected-configuration numerical refinement at tol=1e-6, up to twenty 5000-iteration blocks, with block checkpoints and no new validation search. It does not establish which configuration a fully converged original grid would select. Its result rows distinguish converged versus capped. verify_ri01b_resume_zr.py tests interruption after state publication and before completion publication for both cohort weightings.

ri_extensions_replay_zr.py passed all 15 RI21 and RI18B units with exactly reproduced transformed predictions. complete_family_summary.md/.json include only families with all 15 units; summary.csv is a live per-unit collection and must not be mistaken for a complete aggregate. The initial comparison PNG/SVG and all detailed audit outputs live in the local run root. Full legacy repository tests are not all green; see the execution log for scope and limitations. No shared Google Doc, team result artifact, benchmark evaluation or remote push has been changed by these personal experiments.

## RI16B PLE rotation extension

The supervisor now also runs scripts/ri16b_ple_rotations_zr.py --run <run-root> as a third GPU worker with a .16 per-process CUDA allocation fraction. Its independent ri16b_manifest.json registers 360 additional fits and pins its own source, the common trainer and embedding helper. It consumes only already published RI16 per-rotation prepared caches, preserving all fitting/validation/scoring boundaries, and reuses original RI18B PLE predictions for rotation zero. It never generates a new feature ranking on validation/scoring data. This is a later exploratory combination of numeric embeddings and rotations, registered after previous development results; it is not independent confirmation. The plain RI16 comparison also differs in the second-config ensemble k and parameter count.

The extension saves per-rotation bins, complete neural resume/inference checkpoints, selected predictions and LR choices. Final ri16b_results.json has three methods (five-rotation PLE, per-rotation EN mixture, and original-rotation reference). Validation metadata describes means of each member's own held-out validation, not whole-ensemble validation. verify_ri16b_zr.py checks transformed aggregation, zero-weight identity and no incomplete publication after interruption. Shared STOP and completed-family retirement rules apply unchanged. ri_status_zr.py counts 360 expected additional fits under RI16B.

## CPU refinement scheduling update

RI01B now runs the four independent panel/weighting refinements within each unit in parallel, under the existing two stable CPU shards. Each task has private solver/design arrays and a unique output folder; numerical definitions and block checkpoint boundaries are unchanged. Exact serial/parallel coefficients, intercepts and dual gaps matched for both cohort weightings. The source-only scheduler migration is recorded separately in ri01b_parallel_scheduler_migration.json; unexpected manifest mismatches must still be investigated rather than overwritten. Existing GPU workers were not restarted during this CPU scheduling refresh.

## Six-shard CPU refinement and PLE rotation replay

The current RI01B assignment supersedes the earlier two-shard runtime description: six disjoint shards (--shards 6, --shard-index 0..5), four independent arm tasks each, still two native threads and BelowNormal. The supervisor supplies these arguments. Never run the former modulo-two assignment concurrently with the new assignment. The switch was performed only after verifying the old processes had ended; existing checkpoint paths and scientific definitions remain unchanged. Runtime assignment evidence is ri01b_shard_schedule_v2.json.

ri16b_replay_audit_zr.py verifies available complete PLE rotation units from member weights, independently recomputes fitting-only numerical bins, reproduces validation-selected LR/gates, checks transformed score aggregation and original-parent identity, and records explicit partial coverage. Unchanged hash-bound audits are reusable; changed inputs or relevant source force new replay. First-unit success is not full-family completion. All supervised queues still honor the shared STOP request.

## Checkpoint replacement resilience (I/O migration v5)

The common checkpoint publisher retries transient PermissionError destination locks at most 16 times with bounded backoff, using a PID-specific complete candidate. It logs retry/recovery. If replacement remains denied, it raises without changing the previous complete checkpoint and leaves the candidate for diagnosis; do not delete or automatically trust orphan candidates. The supervisor can recover from the previous registered last.pt. This addresses repeated Windows sharing/antivirus-style locks, not arbitrary permissions or power-loss durability.

verify_checkpoint_retry_zr.py tests synthetic transient/persistent failures and a real Windows no-delete-sharing handle. Exact MLP/TabM/GNN/PLE resume tests passed after the change. checkpoint_migration_v5.json records the active RI16/RI16B trainer-hash update and unchanged scientific definitions. Completed original manifests remain historical. Production writers were refreshed in batches with other GPU work continuing. Use the committed source matching the recorded migration when reproducing a stage; do not silently rewrite historical hashes.

## Preparation selection-boundary audit (description correction)

preparation_selection_boundary_audit.json and scripts/audit_enet_selection_boundary_zr.py document the actual integrated preparation. Top-2000 screening/transforms and EN coefficient paths are fitting-row operations. Alpha is selected by inner-validation transformed-age MSE, and its nonzero support inherits that validation dependence. Random training folds produce crossfit predictions; they are not the alpha selection criterion. Neural checkpoint/LR and blend choices reuse the same validation, while the fixed scoring group remains excluded. Fit-only transform audits condition on the selected columns and do not prove fit-only support selection.

This corrects earlier descriptive shorthand without changing an experiment, historical scientific manifest, selected model or numerical result. Existing per-rotation validation values are selection diagnostics, not untouched evaluation. Future strict OOF residual parents must keep each held cohort's labels out of support and epoch selection as well as coefficient fitting. Passing the OOF part as prepare_fold's va would violate that requirement. The synthetic actual-solver probe demonstrated identical fitted paths but different selected support under validation-target changes. No new crossfit correction-training queue has started.

## RI09-D/RI10-D preparation for the next frozen-parent study

The finite CPU job scripts/ri09d_prepare_zr.py prepares 60 strict fitting-only input maps under each unit's RI09D/full and cf0/cf1/cf2 directories. It is supervised at BelowNormal priority, two native threads, with completion marker ri09d_prepared.json per unit. Current baseline and scoring inputs are not overwritten. Its registration and synthetic boundary tests are separate from the model stage.

See ri09d_crossfit_design_zr_20261209.md for the fresh frozen-MLP recipe, crossfit residual targets in years, graph and MLP correction controls, gate-zero identity, fixed parent epochs, planned 405 neural fits and required verification. Research IDs RI-09-D and RI-10-D are independent of document headings and distinct from a claim to complete the formal outer-LSO weekly plan. The new model driver has not started; only CPU input preparation is active. This fresh parent deliberately avoids the existing validation-selected support, and its future scores must receive a separate baseline label rather than being substituted for RI02.

## Fixed parent model stage and current preparation assignment

scripts/ri09d_parent_zr.py registers 180 fixed-epoch parent fits in ri09d_parent_manifest.json. The two --shards2 workers use --wait-for-ri16, so they wait for current RI16 completion before initializing CUDA. They train each fresh parent for exactly100 epochs, save full optimizer/RNG state each epoch, and publish fixed_epoch_final inference snapshots. Their data interface contains no validation selection. Model source and preparation hashes are pinned; the new full-T parent remains frozen for future correction training. OOF residual ages are read only after prediction and strict coverage checks. Parent metrics are not released as new accuracy results by this stage.

verify_ri09d_parent_zr.py checks full-state intermediate/final interruption recovery, fixed budgets, held-data prohibition, fingerprint guards, inference reconstruction/hashes and transformed-space averaging. verify_ri09d_assembly_zr.py checks row mapping, no premature age access, exact cohort coverage, duplicates and last-fit interruption. Synthetic tests passed before launch. Planned correction-driver implementation and verification remain outstanding; these parent workers do not themselves train GNN/MLP correction branches.

The current CPU preparation assignment supersedes the initial one-process description: four disjoint shards (--shards4, --shard-index0..3), two native threads each at BelowNormal. Its mathematical core was AST-identical during the scheduler-only migration, which also updates the linked parent preparation hash before any parent fits. Never run the older unsharded preparer alongside the new assignment. The supervisor uses completion markers to avoid restarting finished preparation. ri_status_zr.py counts parent fit markers under RI09D, with an expected180, separately from the 60 input caches.

## Completed numerical refinement and finite preparation shard gate

RI01B has completed all60 refinements and all15 unit outputs, with52 converged and8 explicitly capped. All60 passed numerical/prediction replay; complete_family_summary includes all units and per-method convergence counts. This only refines selected configurations and must not be called a converged reranking of the original grid.

The current supervisor checks RI09D preparation completion within each job's modulo-four assignment, so a finite finished shard is not restarted while another shard remains active. Other families retain all15-unit completion gates. Source-pinned parent workers still wait for all15 RI16 outputs; their0/180 marker count is a queued stage, not a failure or completed work.

## Frozen-parent correction stage and current handoff

Current neural stage handoff is per shard, superseding the earlier all15-RI16/all15-parent startup description. Parent shard N starts after its matching RI16 unit assignment completes and the old assigned worker retires; correction shard N similarly replaces a completed parent assignment. Scientific parent/correction recipes are unchanged. ri09d_parent_handoff_migration.json records the pretraining source-only parent scheduler change. All180 parent and225 correction fits have now finished; independent correction-family empirical replay remains outstanding before performance claims.

scripts/ri09d_corrections_zr.py and its source-pinned manifest implement raw-year residual training with zero-output branches and an unchanged complete frozen parent. Real/MLP select validation epochs/gates; graph controls inherit real per-seed epochs and gate. Scoring labels are indexed only after all choices. Per-unit parent and input hashes, graph sizes and actual parameter counts are recorded. MLP32/16 has257 more parameters than one-layer GCN16, about4.5-7 percent on these inputs; this is approximate capacity matching. Graph preflight covers all15 units; ER counts are expected rather than exactly matched. verify_ri09d_corrections_zr.py checks actual gradients/zero identity/freeze/full-state recovery, and verify_ri09d_unit_zr.py checks control/scoring/publication orchestration. Synthetic worsening examples are tests, not real results.

## RI-18-D: paired robust PLE-TabM rotation loss study

scripts/ri18d_robust_rotations_zr.py now runs450 additional fits on the exact existing MSE-PLE inputs, bin maps, architecture, LR grid and model seeds. It changes individual-member MSE to Huber delta1 in normalized transformed-age units, not raw-year delta1. The original rotation is trained afresh for Huber rather than borrowing an MSE prediction. The comparison includes the complete loss recipe, including Huber's half-squared quadratic scaling; it does not isolate tail robustness alone. Legacy validation-selected support and repeated validation selection remain disclosed, while scoring cohorts are never fitted.

Two unit-disjoint GPU shards run at .16 Torch allocation fraction each. Shard0 can begin after RI16B completion; shard1 waits for the correction family to finish, avoiding overlap beyond the current compute budget. Completion retirement is per shard. Outputs are five-rotation Huber-PLE, per-rotation EN mixture and the original-rotation Huber-PLE reference, with explicit separate-rotation validation metadata. verify_ri18d_zr.py passed actual member-wise loss, exact state recovery, aggregation/off identity and last-fit publication tests. Common STOP and checkpoint recovery apply. The new experiment was registered after prior development outcomes and is exploratory; no external confirmation is inferred.

## 2026-12-09 08:22 PST — RI21-B PLE panel extension registered

Registered 135 fits: three fixed existing 2000-CpG panels (pooled, within-cohort, equal-budget union), three replicates and all 15 internal units. Official version-B PLE embeddings (width8, activationFalse, 16 fitting-only bins) feed TabM width128/k8/two blocks/dropout.2, individual-member transformed-age MSE, AdamW .001/weight decay .0001, batch128, max500/patience40. Match RI21 plain TabM learning rate .001 and seeds62000+rep. This is an unequal-parameter-count recipe comparison. Registration occurred after earlier RI21, rotation and frozen-parent results; exploratory, no external-test confirmation.

Actual 2000-feature synthetic CUDA optimization passed exact interrupted/full model, optimizer and RNG recovery and missing-final-member publication protection. Peak allocated CUDA memory in this smoke was 340029952 bytes, not a bound on full-data runtime consumption. Manifest pins source, trainer, embedding helper and all 15 input caches. Two successor shards replace corresponding RI18-D shards only after assigned robust-PLE units finish. Supervisor v23 PID97588 was reloaded; ongoing robust training processes were preserved. Scorer and status include the new family. All publication remains local and original dirty checkout remains untouched.

## 2026-12-09 08:29 PST — robust replay and strict-crossfit linear parents

RI18-D independent inference replay now follows completed units while both GPU shards continue. It checks all 30 member snapshots per unit against full-state checkpoint best models/seeds/configuration, rebuilds fitting-only PLE bins, reproduces validation LR choices and own-rotation EN gates, averages transformed-age predictions and reproduces the separate-own-validation summaries and scoring metrics. Source/input/export fingerprints bind completed audit artifacts. Twelve of fifteen unit audits had passed at the latest observation; do not report a partial-family performance mean. At 08:29:06 robust PLE had completed 382/450 fits, GPU utilization66%, memory6481/12282MiB; RI21-B successor fits were still waiting at0/135.

RI11-D/RI12-D CPU preparation: registered and completed 60 fresh deterministic fixed-penalty linear parents (15 units times full/cf0/cf1/cf2). Refit the fitting-only preparation's fixed EN alpha on its already selected support; f64 cyclic solver, l1_ratio.5,tol1e-5, warm-start blocks2000 iterations, cap20000, atomically persist complete coefficients/intercept/iterations/configuration at every block. This is a distinct two-stage linear recipe, not the original 2000-feature EN parent. Each crossfit parent excludes all held cohorts/donors. No validation labels select penalty/support/iterations and no scoring metric is emitted by preparation. Strict exactly-once OOF coverage and year residuals are assembled after all fixed predictions. Two CPU threads ran alongside continuing GPU training; all60 converged, zero capped. Their independent coefficient/intercept/inference/OOF and convergence dual-gap checks passed. The audit reports KKT residuals and does not assert full-feature screen rederivation. Actual sklearn warm-start serialization, interrupted committed-block recovery, stop guard and changed-input rejection were tested. Solver block ConvergenceWarnings are expected when a nonterminal block continues, and were retained in stderr. All final parents converged.

Artifacts: ri11d_parent_manifest.json, each unit RI11D/part/last.pt and predictions.pt, ri11d_parent_artifacts.pt, ri11d_parent_complete.json, per-unit ri11d_replay_audit.json, run-root ri11d_replay_audits.json. These prepare a frozen-linear-parent correction comparison; correction training has not yet started. Continuous research goal remains active.
