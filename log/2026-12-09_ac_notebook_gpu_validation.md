# 2026-12-09 ac: notebook GPU validation and portable replay

- Author: Anna Chukaeva (ac), with Codex and delegated validation reviewers.
- Branch: `ac/final-gpu-push`; base commit `410c09335b3d3049b37b00cc0482f5f94a0189b7`.
- Finalization time: 2026-12-09 10:47 PST, read from `date` before writing.

## Changes

The optional full-training path now prepares the same frozen inputs in bounded
column batches and writes the matrix through a memory map. Separate processes
release each preparation phase's memory. Preparation verifies source, sample and
fold order, input hashes and QC before atomically installing the prepared folder
and writing its completion receipt. Frozen training code, candidates, seeds,
stopping rules and article results are unchanged.

The normal saved-result replay retains exact checks for 34 result CSVs. The
remaining correlation audit requires exact schema, order, source values, counts
and decisions, plus all 360 original scientific checks. Only its two recomputed
diagnostic columns allow absolute roundoff of at most 1e-12, with zero relative
tolerance. Both generated and reference hashes remain recorded. The user's
Colab diagnostic hash exactly matched the Haswell replay reproduced locally;
the maximum difference was 4.44e-16. No generated file is replaced by its
reference, and no scientific comparison threshold is relaxed.

The canonical notebook embeds the verified helper updates, preserves the user's
29 cell IDs and 25 unchanged cell sources, and defaults full training to off.
The existing shared Drive bundle is unchanged. A separately tested repair cell
was provided so the user can retain their existing Colab notebook.

The approved private release now serves this exact source as notebook asset
`856761157`; its downloaded bytes were verified before promotion to the current
filename. The prior asset `853630029` remains under
`ac_final_reproduction_20261208_before_memory_portability.ipynb`. Delivery is
recorded in `reports/final/reproduction_checks/notebook_gpu_release_delivery.json`.
No Google Drive file was edited and no temporary public link was generated.

## Validation

- Repository CPU suite: **701 passed, 1 skipped, 42 deselected, 10 subtests
  passed**, in 376.30 seconds. Invocation used the repository's existing
  `MKL_CBWR=COMPATIBLE`, an empty temporary `CS224W_DATA`, and the available `rg`
  directory in PATH, then `.venv/bin/python -m pytest -m "not thirdparty and not
  needs_data and not gpu" -q`. No protected test or guard was changed.
- The 71 focused replay tests passed. Fresh Haswell and Sandybridge replays
  passed with 34 byte-identical CSVs and all 360 correlation audit checks.
- Exact current notebook normal run: fresh Python 3.13 Haswell CPU environment,
  actual anonymous public/Drive downloads, 16 code cells, three frozen model
  fits, two references, six tables and two figures; **90.32 seconds**, no errors.
  This was local execution, not Google Colab.
- Original uploaded notebook: full L4 execution passed in **63.8 minutes**.
  This was the older source hash `969cb811ef03c92cdd7e3915051012d0afc0351f2f6b6d47d85d1ae0954dbc87`.
- Full-input preparation parity under a configured 12 GiB/no-swap limit passed:
  all seven prepared input files matched the original bytes, including the
  7,418 by 180,335 float32 matrix.
- First capped whole-notebook attempt was interrupted by an OS package update
  restarting the service. The journal and package log identify that restart;
  it is not recorded as an OOM failure. Interrupted evidence was exported.
- Current notebook full L4 run passed: source
  `b22f0c16484db549e317f9278c1ee5a91bf28f6dbb882b5c737cdbd899bbd9b7`,
  **29 cells / 16 executed code cells**, no saved errors, **59.70 minutes**,
  all 35 replay CSVs byte-identical on this worker, seven prepared input hashes,
  and nine output hashes plus receipt/DONE for one complete Track 3 seed-0/fold-0
  unit. The kernel and all descendants shared a configured **12 GiB** memory
  limit with swap disabled and zero OOM/OOM-kill events. The kernel recorded a
  transient peak 315,392 bytes above that configured limit; sampled process-tree
  RSS peaked at 8.27 GiB and GPU device memory at 5,682 MiB.
- Success export: all 3,979 archive members / 2,892 regular files verified, then
  independently reviewed. The exact executed notebook and full evidence are
  retained outside git under the review folder below.

## Run provenance and scope

Validation ran on owned GCP worker `cs224w-gpu-regional-ac-2`, project
`icrnaseqquery`, zone `northamerica-northeast2-a`, NVIDIA L4, Python 3.11.18.
The frozen training source is commit
`6758b83300e6d1497be5f8f714946d21373210ad`; the output folder is
`source_primary/results/support_tune_blend_ac_colab_frozen_s0f0` under the owned
`full_training_capped_run01` workspace. The reviewed
`launch_capped_full_notebook_resume.py` launches
`run_full_notebook_gpu_capped_resume.py` with `systemd-run`,
`MemoryMax=12884901888` and `MemorySwapMax=0`. Complete commands and pinned
launch/harness sources are in the retained validation evidence.

The final run reused 49 hash-verified raw inputs through read-only mounts and
performed fresh preprocessing and GPU training in a new preparation stage. It
did not redownload those raw inputs or reuse the old prepared matrix or GPU
unit. All cached files and the interrupted stage were preserved. The worker was
stopped after verified export and independently confirmed `TERMINATED` at
2026-12-09 00:36:23 PST (08:36:23 UTC).

The user subsequently approved deleting the 46 raw scratch downloads to make
room for a fresh run. That deletion is no longer necessary because the guarded
cache reuse succeeded. The stopped worker was not restarted for cleanup. A
later read-only GCloud status query encountered expired reauthentication; the
successful stop receipt remains the last verified worker state.

This validates **one complete training unit on our L4**, not all experiment
grids or a completed Google Colab/T4 full run. No new fit is used to select a
model or revise reported research results. The latest readable shared Colab
snapshot still contains the old replay error; a saved repaired Colab pass
remains to be verified.

## Evidence

Compact committed record: `reports/final/colab_validation_ac_20261209.json`.
Full review root on anna-vm:
`/home/anna_intercellular_ai/DBDS/agent_exchange/reviews/full_notebook_gpu_20261208/`.

- Current full run: `CAPPED_FULL_RUN02_HANDOFF.json` and
  `CAPPED_FULL_RUN02_VALIDATION_SUMMARY.json`.
- Full execution evidence SHA-256:
  `cc51663f01c663d5c1c582e892fbb5ed1100ac338de67ae251c11b1d13108aa7`.
- Executed notebook SHA-256:
  `74eb914db64063e792d8375afd22274aa8108e8f4e8bd21e0e2f743413c16d99`.
- Export archive SHA-256:
  `dfc056b82a6b95e2eb59acbf230c5e4dcadb1f331463aeb72ef1a1c172cb8789`.
- Normal canonical run:
  `normal_replay_failure/canonical_repair_full_flow_Haswell/execution_receipt.json`.
- Required CPU suite: `repo_ci_memory_portable.log` and its JUnit XML.

The Medium article and all 43 original scientific source pins remain unchanged.
This update is for the existing draft PR; it does not merge main or publish the
article.

## Continued: shared Colab replay verified, 2026-12-09 11:54 PST

Time was read from `date` before this entry. The user applied the repair and
shared the saved notebook again. Its downloaded SHA-256 is
`02a15ad5c91ff24d43cda5489c31f67759556bde096ceb02d11a232664697e04`,
with Drive last-modified time 2026-12-09 19:48:02 UTC. The 31-cell snapshot has the
tested repair before replay, followed by successful saved replay output:
35 verified CSVs, 34 byte-identical result tables, all 360 correlation checks,
and maximum diagnostic difference 4.440892098500626e-16. Six HTML result tables
and two PNG figures are saved, with no error outputs anywhere in the notebook.

This is a successful replay rerun in the user's actual Colab CPU session, not
an observed fresh Run All or a full Colab GPU training run. The full-training
checkbox is off and its older launcher has not been executed. Existing code
from the user's uploaded source is unchanged except an AST-identical runtime
formatting edit; the added tested repair and an empty former diagnostic cell
account for the extra code cells. The final display line still says "35 exact"
and should say "35 verified"; the detailed verification lines correctly report
34 exact files and the separately checked diagnostic CSV. The empty former
diagnostic cell retains an obsolete ready message and can be removed.

Both GitHub test workflows also passed for commit
`599e2ecca27c991a96371e153e8c20316f0247ac`: runs `48379028915` and `48379047578`.
Both tests and protected-file guard jobs succeeded. These CI results apply to
that code revision; the subsequent documentation update does not change code.

Shared-run evidence is recorded in
`reports/final/reproduction_checks/shared_colab_portable_replay_success_20261209.json`.
The previous saved failure remains historical evidence. No Google Drive edits,
new training, worker restarts or scratch deletion were performed for this check.
