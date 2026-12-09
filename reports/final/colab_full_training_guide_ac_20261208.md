# Full training in the Colab runner

The notebook always attempts its live public-data comparison and saved-result
replay. Full research training is optional: the delivered notebook's only form
control defaults to **`START_FULL_TRAINING=False`** in the final cell. That cell clearly prints
**OFF** when unchecked and does not launch full data preparation or training.

The unchanged full-training default is **Track 3 tuning, seed 0, fold 0**.
`FULL_TRACK`, `FULL_SEEDS`, `FULL_FOLDS` and `FULL_WORK_DIR` are ordinary code
constants for advanced changes, not extra form widgets. After reviewing those
settings, check `START_FULL_TRAINING` and run the final cell to begin. The
first-party launcher is `src/colab_full_training_ac.py`; its separate command-line
interface still defaults to a read-only plan and requires `--execute` to train.

The current notebook has **29 cells, including 16 code cells**, retains the user's
appendix cell `n23zrykS7BDL`, and is **158,562 bytes**, SHA-256
`b22f0c16484db549e317f9278c1ee5a91bf28f6dbb882b5c737cdbd899bbd9b7`.
Four uploaded cell sources changed: the replay bootstrap and execution cell,
and the full-training introduction and launcher. The other 25 sources and all
cell IDs are preserved. Saved outputs and execution metadata were cleared.

**Current validation:** this exact 29-cell source completed all 16 code cells
and one full Track 3 seed-0/fold-0 unit on our **NVIDIA L4 / Python 3.11** worker in
**59.7 minutes**, with no saved errors. All **35 replay CSVs were byte-identical
on this worker**. The run reused **49 hash-verified inputs through read-only
mounts**, then performed fresh preparation and GPU training. Seven prepared-input
and nine unit-output hashes passed. It did not redownload the full raw dataset.

The harness, notebook kernel and descendants shared a configured **12 GiB memory
limit with swap disabled**; OOM and OOM-kill counters stayed zero. The kernel
recorded a peak of **12,885,217,280 bytes**, **315,392 bytes above** the configured
12,884,901,888-byte limit. This is not evidence of memory headroom or a measured
peak strictly below 12 GiB. The worker was stopped after verified export; its raw
cache and interrupted files remain preserved. The [validation receipt](colab_validation_ac_20261209.json)
pins the source, completed run, memory evidence and exported artifacts.

This verifies one complete unit on our worker, **not an actual Google Colab/T4
full-training run or every research grid**. The [latest saved Colab replay rerun](reproduction_checks/shared_colab_portable_replay_success_20261209.json)
passed: **35 CSVs verified, 34 byte-identical, all 360 correlation checks**, with
six tables, two figures and no saved errors. This is the user's **31-cell variant**,
not a verified fresh Run All or execution of the exact canonical 29-cell source.
Full training is OFF and unexecuted, and its shared launcher is still the older
version. Two reader cleanups remain: replace the final “35 exact” wording with
“35 verified” and remove the empty prior repair cell with stale output.
The earlier uploaded source (`969cb811…`) separately completed its original L4 run in
**63.8 minutes**; that historical result is not the current source's runtime.

**Current normal-run checks:** the exact canonical notebook passed its ordinary
workflow on **Python 3.13 with Haswell CPU dispatch in 90.32 seconds**, with full
training OFF, three frozen-class fits, two references, six tables and two figures.
All **35 CSVs were verified**: 34 result CSVs matched exact bytes, and the
correlation-audit CSV passed all **360 original scientific checks**. Only its two
recomputed diagnostic columns permit **1e-12 absolute roundoff**, with zero
relative tolerance; the largest observed difference was **4.44e-16**. Source
values, row identities, decisions and scientific tolerances remain unchanged.
The **71 focused tests** and required repository CI subset (**701 passed,
1 skipped, 42 deselected; 10 subtests passed**) also passed. These are local
checks, not a current Google Colab execution.

The live/replay path remains independent of that checkbox. A missing Drive download
uses a visibly labelled four-GCN/two-reference live fallback and replay retries the
download. Persistent unavailability is **INCOMPLETE, 0 CSVs verified**. Pin, archive
and audit failures remain hard errors. Missing verified source assets cannot be
bypassed to start full training.

The current notebook also includes the statistical appendix and an explanation
of the small live example's poor held-out transfer. Its original fits,
preprocessing and study split are unchanged: no validation-supported remedy was
established. These live scores remain separate from the reproduced research
results. The article's figure changes replace internal labels only.

## Runnable research tracks

| Selector | Frozen source | What one unit runs |
|---|---|---|
| `t3` | `6758b83300e6d1497be5f8f714946d21373210ad` | The original matched tuning runner: ElasticNet plus five neural arms, four configurations, three model repetitions, validation-selected and fixed blends; k=2,000 and original stopping rules. |
| `t3-rotations` | `80d67afe351f7fad2ef4d537fdd7a20a5ef6c221` | The original `--only-rotations` runner: five fixed validation rotations, config 0/model repetition 0, the prescribed arms and fixed averaging. |

Default seeds `[0]` and folds `[0]` run one complete scientific unit. They do not reduce its data, feature selection, configurations or epochs. Seeds `[0,1,2]` and folds `[0,1,2,3,4]` select all 15 units of that track. A completed grid covers that track only; it does not reproduce the full article or its historical experiments.

A CUDA GPU, such as a T4, is required. There is no TPU or automatic CPU fallback. The launcher verifies dependency imports and CUDA allocation before downloading. Actual end-to-end training on a fresh Colab T4 has not yet been verified; no T4 runtime or memory guarantee is made.

## Data, source and output ownership

Only the verified source-support archive is needed. The saved-results archive is not used for fresh training. The launcher pins `SUPPORT_MANIFEST.json` to SHA-256 `4511850e5c959f0e46ed53bd61d6913d9f8d5fb0bac00a475ecb9f9cfb81f853` and verifies all bytes of the selected frozen source, including its Git identity and frozen split/donor/cohort files. It copies only manifest-listed members into its own working directory. The extracted package remains unchanged.

The final cell embeds its current launcher as `colab_full_training_ac_v3.py`
(39,499 bytes, SHA-256 `fa4ac9adfb6ab0ffa95dcaf3bff6a5cf5a816a8f68166bc57626a93393bd677d`)
and the preparation adapter `colab_low_memory_prep_ac.py`
(26,826 bytes, SHA-256 `ca4ba1c413222afc4b8795fb2246c0193c72d8e3eee642fc9bec0e57dd233248`).
Only after the checkbox is enabled does it decode, verify and write these tools
under `TEACHING_ROOT/full_training_tools_870452d94326fbfb`. It does not replace
the v2 launcher inside the verified package. The existing Drive ZIP remains
143,075,437 bytes, SHA-256
`6d52f31b8d35cc8a21e9d61192d3330cc9063e005c074b0338ce9bbe19757a0b`;
its already configured URL and all six members are unchanged.

The current notebook separately creates the **49,700-byte** portable replay
helper in fresh scratch storage using an embedded compressed line-delta. It first
verifies the original bundled helper SHA-256
`61b9447c285d95a866f95d9220003be6b02f7c84974fa9a546ac3467fd279de1`
and then requires the reconstructed helper SHA-256
`8bd37b674e7a1eb12ca2f5e9556b2319446ba36cf1475089035d8227852b0f98`.
The original helper, verified ZIP and frozen scientific sources stay unchanged.
No bundle re-upload or new Drive configuration is needed.

The unchanged first-party downloader retrieves the public `computage/computage_bench` training split at revision `3cf52681537b303a5b7e21df03a3ae0a94ed497e`, checking the upstream file sizes and hashes. An observed complete download was 18,652,735,961 bytes: 46 training parquet files plus metadata. The preparation adapter uses separate presence/QC and matrix-writing phases with bounded reads and a memory-mapped output. It preserves the original builder's CpG selection, values, replicate arithmetic and ordering, producing the complete 7,418-by-180,335 float32 training matrix. Sample order is checked against the frozen folds before training. Plan for at least 45 GB of free disk for raw data, processed data and outputs. Full tuning can take hours per unit and exceed a Colab session; the launcher does not reduce settings to fit a session.

Choose a new personal scratch folder, for example `/content/cs224w_full_research`. For persistence, use a dedicated personal mounted volume or a new personal Drive folder; do not select shared `Projects/Data`, an existing data directory, or the source-package directory. All data goes inside `<work-dir>/data`, and all experiment outputs go inside the launcher's copied sources. Existing nonempty folders without its ownership marker and paths containing symlinks are refused. The inherited `CS224W_DATA` and `PYTHONPATH` are not used.

Preparation uses a separate staging directory on the same filesystem. After its
hash and alignment checks pass, the six-file `processed/` directory is installed
by an atomic rename, avoiding a second copy of the large matrix. Any prior partial
processed directory is archived; failed attempts and their evidence are retained.

## Commands

Preview one complete unit without downloads, GPU use, or filesystem writes:

```bash
python src/colab_full_training_ac.py \
  --package-root /content/private_source/cs224w_private_reproduction \
  --work-dir /content/cs224w_full_research \
  --track t3 --seeds 0 --folds 0
```

After reviewing the plan, append `--execute`. To run all tuning units after validating the first, use the same owned directory and `--seeds 0 1 2 --folds 0 1 2 3 4 --execute`. For rotation ensembles, set `--track t3-rotations`; the launcher uses a separate frozen source copy and the same verified full training matrix.

The JSON plan displays the source commit, exact preparation and per-unit commands, data/disk expectations, selected coverage and missing prerequisites. The original primary wrapper is invoked with `--device cuda --k 2000 --n-reps 3`. The rotation runner gets `--only-rotations --device cuda --k 2000`. Scientific grids and defaults are not patched.

## Interrupted sessions

Reuse the same owned directory and selector. Completed units have an atomic `DONE.json`; the launcher reruns the frozen validator, checks settings and source identity, and verifies its own output-hash receipt before skipping them. The original wrapper and launcher agree on attempt names: the original unit, `_r1`, then `_r2`. Failed/incomplete folders are preserved. A retry starts the whole unit in a new folder; there is no epoch-level resume. Multiple completed attempts or three exhausted attempts require inspection rather than silently choosing or overwriting an outcome.

Receipts are `<work-dir>/COLAB_TRAINING_OWNER.json`, `DATA_READY.json`, and `receipts/<track>_s<seed>f<fold>.json`. New preparation writes `DATA_READY.json` schema version 2, which pins the processed inputs and the hash of `preparation_receipts/<uuid>.json`. That sidecar records method `frozen-common-cpgs-bounded-memory-v1`, the source support and commit, tool hashes, file inventory, both phase receipts, QC checks and `PROCESSED_PROMOTED.json`. Resume verifies the installed bytes and retained preparation evidence before training. Outputs are new training results, and differences across hardware/library versions must not be presented as exact numerical replay of the original result tables.

The revised notebook streams the helper's stdout/stderr and, on failure, displays
bounded tails of the selected first-party unit's logs. Setup failures identify
their phase and preserve available subprocess output. Diagnostic receipts go to
`TEACHING_ROOT/full_training_diagnostics`, outside the owned training directory;
the frozen research shell, sources and settings remain unchanged, while the
helper and preparation implementation have changed. These diagnostics report a failed
attempt without treating it as a completed experiment.

## Tracks that remain unavailable

`t1`, `t2` and `t4` return prerequisite-only plans and refuse execution. The source archive lacks the external resources below and an approved manifest pinning their historical bytes. Supplying arbitrary files or calculating new hashes would not establish that provenance.

- **Track 1:** GPL8490 probe annotation, AltumAge CpG-list data, the ComputAge 0.1.7 wheel's clock CSVs, and the CpG-to-gene map or its HM450/EPIC Infinium inputs.
- **Track 2:** HM450 CGI/TSS annotation, GenAge and CellAge archives, CpG-to-gene map, and processed STRING gene edges.
- **Track 4:** the Track 1 probe/annotation inputs, gene sets, benchmark matrix/sample metadata, and the ComputAge wheel's `BenchBSB_table.csv`; the frozen two-phase fit/save/reload verification must precede benchmark scoring.

No third-party model code, closed historical training logs, pre-existing model weights, shared Data or cloud GPU provisioning is used by this launcher.

## Validation evidence and scope

The earlier helper validation included eighteen synthetic tests covering exact command plans, all 15 units, unsupported resources, invalid selections, shared-directory and symlink refusal, owned-directory resume, fresh retry folders, immutable receipts, interrupted receipt publication recovery, processed-input corruption, frozen-source tampering, and the CUDA gate. Real-package checks validated both immutable source copies, imported each actual runner through `--help`, checked original wrapper shell syntax, and rechecked source bytes afterward. Those historical checks did not claim a completed full Colab GPU training run.

Current offline checks passed 46 helper tests, two preparation-parity CI tests,
and 12 notebook-diagnostic tests plus two subtests. The full-input capped
preparation comparison is recorded by receipt SHA-256
`9e68fe6f8c97887d8db25cfaaf5dd8e52e1790a2d5d4e8bb41b701700c3afc9a`.
Its seven exact byte comparisons cover the six processed files and the raw-data
manifest; QC schemas and values were also checked, ignoring only summary runtime.
That run used adapter SHA-256
`cdaa7e8c99659a023b5001f7c92ad7b30a469e5b80dee1cb66805c951ef2d28e`;
the embedded adapter differs only in documentation and one progress label.
An AST comparison and fresh synthetic byte-parity checks bind the same algorithm
to the embedded source. The preparation monitor and output comparison ran outside
the cap, and file-cache eviction was advisory. Those preparation-only checks
are historical. The current complete-notebook worker run is recorded above and
in the validation receipt; actual full Colab execution remains unverified.

The [revision receipt](reproduction_checks/colab_polish_revision.json) records two
successful fresh CPU checks of an earlier source: 35 exact CSVs in 96.00 seconds
with real downloads, and a correctly incomplete fallback in 14.70 seconds with
a simulated unavailable bundle. The user subsequently applied the updates in place. Their [saved Colab run](reproduction_checks/shared_colab_in_place_update.json)
completed all 16 code cells with full training OFF in 148.7 seconds. An initial
bundle failure used the inline GCN controls, then replay recovered and verified
all 35 CSVs. This validates the ordinary shared variant, not optional full training.

The [earlier simplified-workflow receipt](reproduction_checks/notebook_simple_flow.json)
records three passing local CPU checks of that earlier source with full research training OFF.
Normal fresh public-data and Drive downloads completed the live comparison and
35 exact CSV checks in 93.20 seconds. An injected persistent download failure
correctly reported INCOMPLETE with 0 CSVs in 17.32 seconds; an injected initial
failure recovered through a real Drive retry and verified all 35 in 89.53 seconds.
The two failure tests used hash-verified cached public data. Twenty focused download
checks also passed. These tests validate the notebook flow, not full GPU training.

The [historical ordinary Colab receipt](reproduction_checks/shared_colab_medium_ready.json)
records 15 ordinary code cells completing on CUDA in **145.7 seconds after runtime
imports**, including three frozen-class fits, two references, 35 exact CSV checks,
six tables and two research figures. A [later saved snapshot](reproduction_checks/shared_colab_optional_attempt.json)
retains those successful outputs but records the optional seed-0/fold-0 attempt
failing with exit status 2. Its underlying child error was not saved.

The user later reported that the ownership, prepared-data and completion markers,
plus all selected-unit status/log files, were absent. Without continuity of the
original runtime, that cannot distinguish a reset from failure before setup
completed. **That historical attempt's cause remains unknown, and full training
remains unverified end-to-end on Colab.** Earlier successful ordinary runs do not establish that the
new source or optional full training has completed there.

The **previous version's 132.2-second** ordinary Colab run is retained in the
[historical saved-run receipt](reproduction_checks/shared_colab_final_success.json).
It predates the control-flow change and did not run full research training.
