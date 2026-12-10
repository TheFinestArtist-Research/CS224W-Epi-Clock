# CS224W continuous-research handoff

This is a continuing user-authorized research task, not a request to start a new unrelated study. The user authorizes CPU/GPU experiments until stopped, checkpoint recovery, relevant safe code integration, periodic CI, commit and normal push to `zr`, plus conditional fast-forward promotion of the exact successfully tested remote zr SHA to main. A newer conditional instruction requires quota monitoring: below10percent remaining in the actual account-wide300-minute Codex window, refresh this handoff frequently; below2percent, checkpoint and gracefully stop this research, then provide the handoff prompt. Do not close the computer, kill unrelated tasks, force-push, promote an unverified or non-fast-forward main, or automatically resume after a quota reset.

## Authoritative locations

- User's Git destination: `E:\OneDrive\!美国工作生活\!Stanford\2026-2027 Stanford 课程\2026-09~12 CS224W Machine Learning with Graphs\Project\CS224W-Epi-Clock`, branch `zr`. The actual directory has `2026-09~12` as one component, unlike the user's typed separator.
- Private execution clone: `C:\Users\zyren\cs224w_ri_runs\code`. Keep its active experiment source/input hashes stable. Mirror reviewed commits from the original repo; do not independently diverge the two `zr` branches.
- Active run: `C:\Users\zyren\cs224w_ri_runs\runs\ri18_20261209_a`.
- Python: `C:\Users\zyren\venvs\cs224w-cuda\Scripts\python.exe`; local dependencies: `C:\Users\zyren\cs224w_ri_runs\dependencies`; private copied data: `C:\Users\zyren\cs224w_ri_runs\data`.
- Portable latest handoff: `C:\Users\zyren\cs224w_ri_runs\handoff\HANDOFF_CONTEXT_LATEST.md`, `HANDOFF_PROMPT.md`, `runtime_state.json`, `quota_latest.json`, `policy.json`, `maintenance_state.json`. Do not copy account credentials or tokens into these files.

## How to establish actual state

Read this document together with `runtime_state.json`, the session log and current files. Inspect actual host process command lines, not only lock/PID files. Codex's restricted process view can omit live host jobs; use approved host inspection when needed. An observation timeout is not process death. Never start duplicate producers. Use the existing supervisor and exact run path after verifying whether it is actually live.

`scripts/ri_status_zr.py --run <run>` writes metadata-only progress. `scripts/ri_complete_summary_zr.py --run <run>` includes complete15-unit methods only. Check independent replay artifacts separately; completion markers do not themselves prove correct predictions or convergence. The dynamic section below overrides historical counts/PIDs here.

At this handoff's initial creation, supervisor v28 was PID132848. The native GPU training workers were116216 and129336; the CPU continuation worker was101464. These are historical observed identities, not permission to terminate matching future/reused PIDs. Verify command line and run ownership before acting.

## Scientific scope and invariants

These RI runs are exploratory internal cohort-disjoint development studies on15 fixed units (3 split seeds x5 units), not formal independent outer-LSO or benchmark confirmation. Fit transforms/graphs on fitting rows; choose configurations/epochs/gates on own validation only. Never select a method, weight or budget from scoring results. Report only complete15-unit families after independent replay. Summarize five unit-cohort MAEs per split seed, then mean/sample SD over3 seeds. Repeated cohorts and seeds are dependent. Pooled and unit-cohort MAE are different endpoints.

Legacy EN support depends on validation-selected alpha and is not wholly fit-only. Fresh RI09D/RI11D parents use fit-only support/fixed penalty and have separate baseline labels. Whole five-rotation ensemble validation is unavailable; separate-rotation validation summaries are not untouched ensemble validation. Fixed secondary blends have null validation fields.

Read `AGENTS.md` and `reports/plan/protocol_p1.md`. Never open/search per-epoch third-party test logs, histories, queue logs, `Data/runs_with_test_metrics`, or the archived `Projects/Agent` data. Earlier user-authorized historical archive inspection is not permission to reopen it for model selection. Do not run unlicensed authors' code or third_party scripts. Do not change the six hashed P5 modules, protected hooks/workflow/guards, frozen splits/QC/CpG/meta, shared data or protocol. The user's explicit `zr` destination overrides the repository's default main-branch convention. No public PR/publication or team message is authorized by this task.

## Completed evidence and current work

Many initial families are complete and independently replayed: TabM/MLP/HuberMLP, pairwise-loss ablations, GCN controls, feature panels, LightGBM, EN paths, PLE/robust/rotation models, strict frozen-parent corrections and fixed post-hoc ensembles. Details are in `log/2026-12-09_zr_ri_execution_progress.md`, `reports/plan/ri_continuous_zr_20261209.md`, private manifests/audits and `complete_family_summary.json`.

RI04-D completed540 fits and all15 independent replays. Its signed GNN unit-cohort MAE3.80085+/-0.61427 years did not improve over its MLP3.68711+/-0.62627, empty or rewired controls. This is not a universal no-graph-effect/equivalence claim. Graph18961 versus MLP130130 parameters, so not capacity matched. Its raw linear skip is jointly trained, not a preserved frozen baseline. Report and exact provenance: `reports/diagnostics/ri04d_signed_zr_20261209.{md,json}`, commit `d59dc83`.

Active RI05-E/RI06-E compare raw-year Huber3 and fitting-cohort inverse-sqrt weighting across the same signed/unsigned/sign-shuffled/rewired/empty/MLP arms, two LRs and three replicas:540 fits each. Two GPU shards and a following independent auditor are already supervised. Source/input manifests are frozen; do not edit their trainer/model/helpers while running. Do not report partial scoring averages.

Active RI01-C preserves52 converged RI01B fixed EN parents and continues only8 capped configurations, unchanged selected alpha/l1 ratio/weights/tolerance. Each extra5000-iteration block is checkpointed, capped at80 additional blocks. Four private CPU tasks run BelowNormal. New convergence was independently certified on fitting data; do not assume every terminal model converged. Full unit prediction/numerical replay is supervised. It refines selected configurations, not a converged reranking of the original grid. Initial preflight LF/CRLF helper-byte difference was investigated before any fit and explicitly recorded, not silently accepted. See `reports/ci/ri01c_registration_migration_zr_20261209.json`; later registration mismatches remain fatal.

## Pending RI18-F admission at initial handoff

New files implement900 official PLE-TabM fits on the75 existing rotation caches: raw-year Huber3 versus raw-year MAE, paired architecture/bins/seeds/LR budget. Secondary fixed halves reuse unchanged five-rotation HuberMLP predictions; zero weight is exactly the parent, without a nonworsening guarantee for a nonzero blend. Design: `reports/plan/ri18f_year_loss_design_zr_20261209.md` (RI18-F / RI07-F independent IDs).

Actual CUDA intermediate/final full-state recovery and independent member replay passed for both losses. Synthetic complete-unit tests checked60 fits and162 validation operations before scoring, LR/EN gate replay, five-rotation/fixed-half exports, frozen-parent zero identity, last-fit/cache guards and predecessor retirement. Complete checkpoints load with weights_only=True, including tensor-encoded NumPy RNG.

At initial creation the10-file staged tree in the original repo had passed full isolated Linux CI:701 passed,1 skipped,42 deselected,10 subtests passed; exit0. Candidate metadata: `C:\Users\zyren\cs224w_ri_runs\transfers\ri18f_ci_candidate.json`; ref `refs/ci/ri18f-candidate`. The normal `zr` commit and push were still pending. Verify staged tree and parent against that JSON before committing, and inspect newer maintenance/runtime state rather than assuming it is still pending.

After the validated commit is mirrored, run real `ri18f_year_ple_zr.py --run <run> --preflight-only` only from the private execution clone. It must audit all75 bin sets/fitting-age joins/disjoint roles on CPU, without CUDA initialization, and bind `ri18f_input_audit.json` to the exact manifest. Only then reload the supervisor to include the two waiting successors and auditor. Preserve existing CPU/GPU actor identities and source/input hashes. Successor CUDA starts only after all assigned predecessor units and matching old shard processes retire; do not add a third scientific GPU trainer.

## CI, Git and safe continuation

Use the original repo as Git authority. Activate `.githooks` locally. Before normal push to origin zr, fetch/review remote main/zr and safely integrate only compatible changes, preserving active pins; never force-push or silently weaken guards. Do not stage other concurrent tasks' work accidentally. A separate PyG reproduction log was committed by another chat (`2e7ebcc`), and must be preserved. Large P9 .pt files and nested Claude worktrees are kept local/ignored with hashes; do not add them to Git.

Isolated CPU CI is WSL distro `Codex-CS224W-CI`, private clone `/opt/cs224w-ci/repo`, Python `/opt/cs224w-ci/venv/bin/python` (3.11, torch2.14.1+cpu). Run `CI_PYTHON=... CI_JUNIT_XML=... bash scripts/check_ci_zr.sh 466b19c HEAD` on the exact reviewed tree. Preserve unchanged test selection and guards; never run thirdparty/needs_data/gpu pytest subsets or loosen tests. Copy stdout/JUnit to the private Run before terminating only this task-owned distro. Source-only Windows tests fail POSIX assumptions; the complete Linux gate is authoritative for the workflow mirror. No remote Actions status has been claimed without reading it.

Every30 minutes check this task's changes. With changes, run appropriate full CI, commit explicit filenames to original zr and normal push origin zr. No empty commits. Preserve handoff snapshots and pending patch/state before shutdown. `maintenance_state.json` records tested commit/tree, push receipt and any pending work.

## Quota-controlled shutdown and resumption

Native usage must come from `mcp__codex_app__get_usage_limits` or the official account-bound `account/rateLimits/read` App Server method, preferring the Codex300-minute window in rateLimitsByLimitId. Remaining=100-usedPercent; missing is unknown. It is account-wide. Do not infer quota from elapsed time, token guesses or weekly usage. Sanitize away account IDs/credentials before persistence.

Monitor every5 minutes while remaining>=10percent, every1 minute below10percent. Refresh complete handoff frequently below10. Below2percent, persist a stop request in this Run's STOP file and let supervisor/trainers/auditors finish their checkpoint boundaries. Verify actual process exit; do not kill other tasks or the OS. Save final runtime and prompt, pause this heartbeat and research goal, and tell the user. A reset must not automatically remove STOP or restart.

For a new ChatGPT account or Claude on this same computer: first inspect the latest handoff/runtime files, current Git/CI and actual processes. Check that the new authorized account has adequate quota and the user has asked to resume. Resolve any pending CI/commit/push safely. Only after confirming old producers have exited may you archive the quota-stop reason, clear the Run STOP and quota shutdown latch, and start exactly one supervisor from the private execution clone. Never delete checkpoints or bypass a hash mismatch. Refresh quota policy for the new account without carrying tokens or using another account's credentials.

A new provider/account must replace the old quota snapshot with its own verified measurement before clearing a quota stop. A prior Codex quota is not a Claude quota. If the native Codex tool is unavailable, explicitly record quota as unavailable/unknown and maintain portable handoff; do not invent remaining percentages or reuse the previous account value. Configure the new account/provider's authorized monitor and obtain the user's resume instruction.


## Subsequent resolved operations and conditional main promotion

RI18F commit cf4134c was pushed and its remote GitHub tests passed. The real75-cache/bin/fitting-age CPU preflight passed without initializing CUDA; two successors and their auditor are queued. The supervisor was later restored as v30 (historically PID132396). RI01C publication hit a process-global safe-globals context race, fixed in c19ac0b by locking only cache loads. All8 actual continuations converged; all60 pre-fix checkpoint bytes remained unchanged through recovery, and all15 independent unit replays passed. Old source/manifest and the explicit source-only recovery migration are in the private Run. Do not refit completed states.

The user subsequently authorizes main promotion: every5minutes, inspect the exact current origin/zr SHA, its completed successful GitHub tests workflow, successful jobs and executed test steps. Only when origin/main is its ancestor may main fast-forward to that same tested SHA and be pushed normally. Never promote a newer untested SHA, force-push, rebase or create a merge commit for a divergence. An independent local metadata-only GitHub gate implements this without changing the zr worktree. On19:44PST c19ac0b was verified green and both remote and local main fast-forwarded to it; consult current runtime/remote state for later pointers.

A separate first-party CLI App Server quota client reads only initialize/account-rate-limit metadata, with no thread or model turn, and verifies the account against a private native-account hash. It polls every5minutes normally and every1minute below10percent, including during long chat turns; no raw account identifier or credential is stored in handoff. Source quota and GitHub monitor states are adjacent to runtime_state.json. For Claude/provider changes, stop the old Codex quota watcher and set quota_monitor_enabled=false when that quota does not apply; record unknown rather than copying the old account limit, while keeping portable handoff enabled. Archive and clear both shutdown_state.json and shutdown_complete.json only on authorized resumption after old actors exit.
