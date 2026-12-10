# One notebook: live clock fitting and complete result replay

Open [ac_final_reproduction_20261208.ipynb](ac_final_reproduction_20261208.ipynb)
and run its cells in order. The notebook always attempts the small public-data
comparison and saved-result replay. There is no runner-selection menu. The only
form control is **`START_FULL_TRAINING=False`**, a checkbox in the final cell;
that cell clearly prints **OFF** while it is unchecked.

The [shared Colab link](https://colab.research.google.com/drive/1F10kL-BeEHLPHIPAJ3gGShxuN_vZcYql)
and configured [Drive bundle](https://drive.google.com/file/d/1zKw2WSNLutovp6ITyw9vd9I5ZOJKbVAt/view?usp=sharing)
provide the delivery route without private GitHub access, credentials or a personal
Drive mount. The current repository source adopts the user's **29-cell layout,
including 16 code cells**. It is **158,562 bytes**, SHA-256
`b22f0c16484db549e317f9278c1ee5a91bf28f6dbb882b5c737cdbd899bbd9b7`.
The latest publicly saved shared Colab variant passes the repaired replay.
It still has the older optional full-training launcher; exact canonical-source
Colab execution and full Colab GPU training remain unverified.

The current source includes the [article's statistical details](ac_article_statistical_appendix_20261208.md)
in the user's separate appendix cell, `n23zrykS7BDL`, explains the poor transfer of
the small live example, and retains visible full-training diagnostics. All 29 cell
IDs and 25 cell sources from the uploaded notebook are preserved. Four sources
changed: the replay bootstrap and execution cell, and the full-training
introduction and launcher. Saved outputs, execution counts and execution
metadata were cleared. The original live fitting,
preprocessing and study split remain unchanged. The article's figure edits
replace internal labels; they do not change its plotted results.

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
cache and interrupted files remain preserved. The [validation receipt](../reports/final/colab_validation_ac_20261209.json)
pins the source, completed run, memory evidence and exported artifacts.

This verifies one complete unit on our worker, **not an actual Google Colab/T4
full-training run or every research grid**. The [latest saved Colab replay rerun](../reports/final/reproduction_checks/shared_colab_portable_replay_success_20261209.json)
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

## What the normal run attempts

With the verified reproduction bundle available, the live comparison fits the
actual frozen `GNNClock` with real and rewired edges and `MLPClock`, plus the mean-age
and small ElasticNet references. The saved-result audit then checks all **35 CSVs**.
After successful replay, six expandable tables show the article's cohort/study-equal
endpoints and two regenerated figures appear inline. Every method/control is
retained for each displayed endpoint. These research results remain separate from
the small live-run scores; the display uses artifacts verified by the replay receipt.

If the Drive download is unavailable, the notebook visibly labels its live
fallback and uses the existing four inline GCNs—real, rewired, Erdős–Rényi and empty
edges—plus the same two references. It does not label those models as the imported
frozen-class comparison. The replay step retries the bundle download and can
recover even after the live fallback was used. If the bundle remains unavailable,
replay explicitly reports **INCOMPLETE, 0 CSVs verified**; successful live fitting
is not a successful research replay.

This fallback applies to download unavailability only. Changed hashes, invalid or
unsafe archives, source-pin failures and audit failures remain hard errors. No
failed integrity check is converted into a successful fallback or replay.

## Live example and scientific scope

The fixed run uses 112 people and 64 CpGs. Fitting studies
GSE40005/GSE120307/GSE67490 contain 68 people; validation studies
GSE78743/GSE65638 contain 32; held-out GSE145254 contains 12. Roles respect the
existing seed-0 fold assignment but use only a small subset of those folds. Seven
public files total about 251 MB. Their sizes and SHA-256 identities are checked
against fixed pins from ComputAgeBench revision
`3cf52681537b303a5b7e21df03a3ae0a94ed497e`, licensed CC BY-SA 4.0.

Feature screening, imputation, scaling and graph construction use fitting studies
only. The three frozen-class models use the same 64 inputs, study splits, seed,
width 16 and fixed training budget: at most 60 epochs, patience 8, Adam learning
rate 0.003 and weight decay 0.001. Checkpoint selection uses validation-study MAE;
the held-out study is scored once after selection. The MLP has two hidden layers
of width 16. The two GNNs differ only in real versus degree-preserving rewired
edges. The linear skips are trainable and randomly initialized, not pretrained
ElasticNet clocks.

The references are the arithmetic mean of fitting ages and a **64-CpG ElasticNet**,
separate from the article's full-research ElasticNet. The latter uses the same
standardized features and transformed target, `l1_ratio=0.5`, and 40 penalties
spanning a fitting-derived maximum down to one-thousandth of that value.
Equal-study validation MAE selects the penalty; the test study is scored only after
selection. Reference metadata and scores are saved separately from neural results.

The frozen classes come from the verified
`source_primary/src/gnn_models.py` package member; its identity is checked and
recorded. The five article snippets and visible inline GCN expose the computation
and supply the explicitly labelled download fallback.

**The small live-run scores are excluded from the research results.** One seed,
one held-out study, fewer features and smaller models cannot reproduce the
article's uncertainty, graph equivalence test, full tuning grid or benchmark
transfer. Saved-result replay checks the article's reporting arithmetic; it does
not refit the model campaign or repeat benchmark inference.

The observed neural fits transfer poorly to this small held-out study and score
worse than the fitting-age mean reference. No validation-supported remedy was
established, so this revision retains the original fits, preprocessing and study
split. These outcomes remain visible; they are not evidence for the article's
model comparisons.

## Verified reproduction assets

The configured bundle is `cs224w_reproduction_bundle_20261208.zip`,
**143,075,437 bytes**, SHA-256
`6d52f31b8d35cc8a21e9d61192d3330cc9063e005c074b0338ce9bbe19757a0b`.
It contains exact saved predictions/results, frozen first-party source/support,
the replay helper and the original v2 training launcher. It is not the complete
repository and contains no raw
methylation matrices or model weights. The [Drive delivery guide](../reports/final/drive_delivery_ac_20261208.md)
records the shared files and earlier access checks. A private GitHub release of the
same inner payloads remains available to repository members.

The current final cell separately embeds these full-training tools. It verifies
their decoded sizes and hashes and writes them only when full training is enabled,
under `TEACHING_ROOT/full_training_tools_870452d94326fbfb`:

| Embedded file | Bytes | SHA-256 |
|---|---:|---|
| `colab_full_training_ac_v3.py` | 39,499 | `fa4ac9adfb6ab0ffa95dcaf3bff6a5cf5a816a8f68166bc57626a93393bd677d` |
| `colab_low_memory_prep_ac.py` | 26,826 | `ca4ba1c413222afc4b8795fb2246c0193c72d8e3eee642fc9bec0e57dd233248` |

The launcher corresponds to `src/colab_full_training_ac.py`; the adapter is
`src/colab_low_memory_prep_ac.py`. The verified bundle and its v2 launcher remain
unchanged. No ZIP re-upload or new Drive configuration is required.

The current notebook separately creates the **49,700-byte** portable replay
helper in fresh scratch storage using an embedded compressed line-delta. It first
verifies the original bundled helper SHA-256
`61b9447c285d95a866f95d9220003be6b02f7c84974fa9a546ac3467fd279de1`
and then requires the reconstructed helper SHA-256
`8bd37b674e7a1eb12ca2f5e9556b2319446ba36cf1475089035d8227852b0f98`.
The original helper, verified ZIP and frozen scientific sources stay unchanged.
No bundle re-upload or new Drive configuration is needed.

The transport uses pinned gdown 6.5.2, disables cookies and retains TLS verification.
It caps download size, checks the outer ZIP and all six members, and rejects
unexpected/duplicate names, traversal, links, oversized files and changed hashes.
Inner archives retain their independent hash checks and safe extraction. Missing
dependencies are installed only inside disposable Colab; local execution requires
a prepared environment. An already-imported older gdown requires a runtime restart.

Replay checks its child interpreter and, when needed in Colab, uses NumPy 2.4.6,
pandas 2.3.3 and SciPy 1.17.1 in a separate scratch dependency directory. It checks
the imported versions and locations without replacing the kernel's packages.
Original scientific audit tolerances remain unchanged. The 34 result CSVs still
require exact bytes. The separate correlation-audit CSV keeps its source values,
row order and pass decisions exact while checking only `recomputed` and
`absolute_difference` within the stated roundoff bound. Its receipt preserves
both hashes, the measured difference and the actual byte-identity status.

## Optional full GPU training

Full training remains **OFF** until `START_FULL_TRAINING` is checked in the final
cell. Enable it and run that cell to launch the selected complete frozen units.
The unchanged default is **Track 3 tuning, seed 0, fold 0**. `FULL_TRACK`,
`FULL_SEEDS`, `FULL_FOLDS` and `FULL_WORK_DIR` are ordinary code constants for
advanced changes, not additional form controls.

Choose a CUDA GPU such as T4; TPU is unsupported. `t3` and `t3-rotations` are the
runnable tracks. Seeds 0–2 and folds 0–4 select all 15 units for one track; partial
coverage is labelled. Even a full single-track grid does not reproduce the entire
article. Tracks 1, 2 and 4 print missing-prerequisite plans and refuse execution.

This path preserves the research settings, selection and controls. It downloads
about 18.7 GB of public inputs and needs at least 45 GB free disk plus sufficient
RAM. Full tuning can exceed a Colab session. Use a dedicated `FULL_WORK_DIR`:
completed units are skipped only after their atomic DONE records and hashes pass
verification; interrupted units restart in a fresh attempt. There is no epoch-level
resume. See the [full-training guide](../reports/final/colab_full_training_guide_ac_20261208.md).

**Full training has not been validated end-to-end on Colab.** An earlier saved optional
attempt failed with exit status 2 without saving the underlying child error.
The user subsequently reported that its ownership/data/completion markers and
selected-unit logs were all absent. A reset runtime and an early setup failure
cannot be distinguished from that historical observation; that attempt's cause
remains unknown.

The current launcher cell streams child stdout/stderr and shows bounded tails of
the selected first-party unit's logs on failure. Setup failures identify their
phase. Diagnostic receipts are written under
`TEACHING_ROOT/full_training_diagnostics`, separately from the owned training
directory. The current helper adds bounded-memory preparation and verified atomic
installation of its outputs. The frozen research sources, settings and article
results remain unchanged; the helper and preparation implementation have changed.

## Historical ordinary-run evidence

The [revision receipt](../reports/final/reproduction_checks/colab_polish_revision.json)
records an earlier source's successful CPU checks: all 35 CSVs in 96.00 seconds,
and the correctly incomplete download fallback in 14.70 seconds. The separate
[in-place update receipt](../reports/final/reproduction_checks/shared_colab_in_place_update.json)
records the user's earlier 29-cell Colab variant completing all 16 code cells in
148.7 seconds on CUDA, with full training OFF, no saved errors, six research
tables and two figures. Its initial bundle failure used four inline GCN controls;
replay recovered on retry and verified all 35 CSVs. These receipts are preserved
unchanged and do not attest to the current embedded full-training tools.

The [historical ordinary Colab receipt](../reports/final/reproduction_checks/shared_colab_medium_ready.json)
records 15 ordinary code cells completing on CUDA in **145.7 seconds after runtime
imports**: three frozen-class fits, two references, 35 exact CSV checks, six tables
and two research figures. The [later saved snapshot](../reports/final/reproduction_checks/shared_colab_optional_attempt.json)
retains those outputs and records the failed optional training attempt. Both
predate the current appendix and diagnostic changes.

The [earlier simplified-workflow receipt](../reports/final/reproduction_checks/notebook_simple_flow.json)
records these local CPU checks of that earlier source:

| Scenario | Live comparison | Research replay outcome | Elapsed |
|---|---|---|---:|
| Normal downloads | Three frozen-class models and two references | All 35 CSVs exact; complete | 93.20 s |
| Injected persistent bundle unavailability | Four inline GCN controls and two references | Explicit INCOMPLETE; 0 CSVs verified | 17.32 s |
| Injected initial failure, successful retry | Four inline GCN controls and two references | All 35 CSVs exact after recovery; complete | 89.53 s |

All three tests passed their expected outcomes. The normal test used fresh public
Hugging Face and real Drive downloads without replacing the network client. The
two failure tests used a hash-verified public-data cache and injected bundle
transport failures; the recovering test then made a real Drive download. Twenty
focused download-classification cases also passed, including incomplete-transfer
handling while pin, archive and audit failures remain hard. Full research training
stayed OFF, all kernels shut down, and the source notebook was unchanged.

These timings belong to the earlier source and are not Google Colab runtime
guarantees.

The **previous notebook version** completed all 16 code cells in the saved user-run
Google Colab on CUDA in **132.2 seconds after runtime imports**. Its outputs include
three neural fits, two references, all 35 exact CSV checks, six research tables and
two regenerated figures. The [saved Colab receipt](../reports/final/reproduction_checks/shared_colab_final_success.json)
pins that version and its outputs. It predates the single-checkbox workflow,
download fallback and retry handling.

Earlier evidence is preserved separately:

- [Local combined-run check](../reports/final/reproduction_checks/claude_review_execution.json)
  records the earlier 93.11-second CPU run with real anonymous downloads.
- [Real Drive execution](../reports/final/reproduction_checks/actual_drive_execution.json)
  records the earlier configured-bundle run and unchanged package inputs.
- [Python 3.13 replay](../reports/final/reproduction_checks/python313_replay_execution.json)
  and [dependency-overlay check](../reports/final/reproduction_checks/python313_dependency_overlay.json)
  record the earlier compatibility checks.
- [Earlier notebook delivery](../reports/final/reproduction_checks/notebook_delivery.json)
  retains transport, source-loader and combined-path evidence. The full-training
  launcher separately passed 18 plan/ownership/resume tests; a full training grid
  has not been repeated on a Colab T4.

The original research notebook remains archived separately, SHA-256
`494a4991c140ccc8558f06f4c4a57faa723f51e85bc917f062d66e47ced4495c`.
It is not a second submission notebook. Historical receipts and backups remain
unchanged. This format is Anna's approved working interpretation of the course
requirement; explicit Colab-specific staff approval is not documented. Scientific
results and frozen research settings are unchanged.
